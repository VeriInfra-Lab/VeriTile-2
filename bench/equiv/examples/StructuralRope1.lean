import bench.tritonbench_g.fast_rope_embedding.Kernels
import bench.tritonbench_g.fused_rotary_embedding.Kernels
import bench.tritonbench_g.rbe_triton_transform.Kernels
import bench.tritonbench_g.rope_backward_transform.Kernels
import bench.tritonbench_g.rope_embedding.Kernels
import bench.tritonbench_g.rope_transform.Kernels
import bench.tritonbench_g.rotary_emb.Kernels
import bench.tritonbench_g.rotary_emb_nopad.Kernels
import bench.tritonbench_g.rotary_transform.Kernels
import bench.tritonbench_g.rotary_transform_ops.Kernels
import VeriTile.Triton.Float.Structural
import VeriTile.Triton.Float.StructuralSafety
import VeriTile.Triton.Float.StructuralSafetyLoops
import VeriTile.Triton.Float.Control
import VeriTile.Triton.Float.OrdinaryProgramIO
import VeriTile.Triton.Float.Integer
import VeriTile.Triton.Float.ScatterProjection
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Issue #2694 Batch 2: Structural Opaque-FP Proofs for 10 RoPE / Rotary Triton Kernels

Structural proofs directly on the quoted `ComputeKernel` definitions of the 10
RoPE / rotary embedding rows in `bench/tritonbench_g/`:

1. `fast_rope_embedding` (`FastRopeEmbedding.Kernels.rope`)
2. `fused_rotary_embedding` (`FusedRotaryEmbeddingTileChecked.Source.sourceKernel`)
3. `rbe_triton_transform` (`RbeTritonTransformCheckedLaunch.source`)
4. `rope_backward_transform` (`RopeBackwardTransform.Kernels.sourceKernel`)
5. `rope_embedding` (`RopeEmbedding.Kernels.ropeKernel`)
6. `rope_transform` (`RopeTransform.Kernels.sourceKernel`)
7. `rotary_emb` (`RotaryEmb.Kernels.sourceKernel`)
8. `rotary_emb_nopad` (`RotaryEmbNopad.Kernels.uncachedKernel`, `cachedKernel`)
9. `rotary_transform` (`RotaryTransformTileChecked.originalTensorKernel`, `originalScalarKernel`)
10. `rotary_transform_ops` (`RotaryTransformOps.Kernels.original`)

All floating-point payloads live in an arbitrary opaque carrier `(α : Type) [Inhabited α]`
under an arbitrary `FP.Structural.Algebra α` with zero algebraic or IEEE-754 laws.
Every row establishes:
- Pairwise cross-program write-disjointness and ordinary whole-grid launch existence
  (`FP.Structural.OrdinaryRun`),
- Per-program source access safety (`FP.Structural.TraceSafe`) and masked write framing,
- Active output coverage and read-footprint-tied opaque index mapping,
- A concrete zero-binder non-vacuity witness.
-/

namespace VeriTile.Bench.Equiv.Examples.StructuralRope1

open VeriTile.Triton (ComputeKernel ComputeStmt RegionName RegName FloatDType TileDType TileShape TileIndex
  Op ComputeOp ComputeExpr MemAccess MaskOpt Broadcast ComputeDType Region IndexComputePrecision)
open VeriTile.Triton.FP.Structural

noncomputable section
set_option maxRecDepth 32768
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

/-! ## Section 1: Shared Structural Execution, Safety, Memory Fold, and Grid Helpers -/

/-- `Region.cast` at the same dtype is the identity. -/
private theorem region_cast_same {d : TileDType} (r : Region d) :
    Region.cast (d := d) (d' := d) r = r := by
  cases r; rfl

/-- `Safety.safeOp` on `Op.castFloat` reduces immediately to its operand. -/
private theorem safeOp_castFloat {α : Type} [Inhabited α] (M : Algebra α)
    (p : Option ComputeDType) (bounds : RegionName → Nat) (s : State α)
    {src dst : FloatDType} {sh : TileShape} (e : Op src.toTileDType sh) :
    Safety.safeOp M p bounds s (.castFloat src dst e) ↔ Safety.safeOp M p bounds s e := by
  rw [Safety.safeOp_unfold]

/-- `Safety.safeOp` on `Op.ref` is trivially true. -/
private theorem safeOp_ref {α : Type} [Inhabited α] (M : Algebra α)
    (p : Option ComputeDType) (bounds : RegionName → Nat) (s : State α)
    {d : TileDType} {sh : TileShape} (n : RegName) :
    Safety.safeOp M p bounds s (.ref d sh n) := by
  rw [Safety.safeOp_unfold]; trivial

/-- `Safety.safeOp` on `Op.withPrecision` reduces immediately to its operand. -/
private theorem safeOp_withPrecision {α : Type} [Inhabited α] (M : Algebra α)
    (p : Option ComputeDType) (bounds : RegionName → Nat) (s : State α)
    {d : FloatDType} {sh : TileShape} (prec : IndexComputePrecision) (e : Op d.toTileDType sh) :
    Safety.safeOp M p bounds s (.withPrecision d prec e) ↔
      Safety.safeOp M (some (match prec with | .fp32 => .fp32 | .fp64 => .fp64)) bounds s e := by
  rw [Safety.safeOp_unfold]; exact Iff.rfl

/-- `Safety.safeOp` on `Op.const` is trivially true. -/
private theorem safeOp_const {α : Type} [Inhabited α] (M : Algebra α)
    (p : Option ComputeDType) (bounds : RegionName → Nat) (s : State α) (r : ℝ) :
    Safety.safeOp M p bounds s (.const r) := by
  rw [Safety.safeOp_unfold]; trivial

private theorem safeOp_constFloat {α : Type} [Inhabited α] (M : Algebra α)
    (p : Option ComputeDType) (bounds : RegionName → Nat) (s : State α)
    (d : FloatDType) (r : ℝ) :
    Safety.safeOp M p bounds s (.constFloat d r) := by
  rw [Safety.safeOp_unfold]; trivial

private theorem safeOp_expandDim {α : Type} [Inhabited α] (M : Algebra α)
    (p : Option ComputeDType) (bounds : RegionName → Nat) (s : State α)
    {d : TileDType} {sh : TileShape} (ax : Fin (sh.length + 1)) (e : Op d sh) :
    Safety.safeOp M p bounds s (.expandDim ax e) ↔ Safety.safeOp M p bounds s e := by
  rw [Safety.safeOp_unfold]

private theorem safeOp_arange {α : Type} [Inhabited α] (M : Algebra α)
    (p : Option ComputeDType) (bounds : RegionName → Nat) (s : State α) (n : Nat) :
    Safety.safeOp M p bounds s (.arange n) := by
  rw [Safety.safeOp_unfold]; trivial

private theorem safeOp_broadcast {α : Type} [Inhabited α] (M : Algebra α)
    (p : Option ComputeDType) (bounds : RegionName → Nat) (s : State α)
    {d : TileDType} {sh : TileShape} (e : Op d []) :
    Safety.safeOp M p bounds s (Op.broadcast e sh) ↔ Safety.safeOp M p bounds s e := by
  rw [Safety.safeOp_unfold]

private theorem safeOp_full {α : Type} [Inhabited α] (M : Algebra α)
    (p : Option ComputeDType) (bounds : RegionName → Nat) (s : State α)
    {d : TileDType} (sh : TileShape) (e : Op d []) :
    Safety.safeOp M p bounds s (.full sh e) ↔ Safety.safeOp M p bounds s e := by
  rw [Safety.safeOp_unfold]

private theorem safeOp_castNatToInt {α : Type} [Inhabited α] (M : Algebra α)
    (p : Option ComputeDType) (bounds : RegionName → Nat) (s : State α)
    {sh : TileShape} (e : Op .nat sh) :
    Safety.safeOp M p bounds s (.castNatToInt e) ↔ Safety.safeOp M p bounds s e := by
  rw [Safety.safeOp_unfold]

private theorem safeOp_castIntToNat {α : Type} [Inhabited α] (M : Algebra α)
    (p : Option ComputeDType) (bounds : RegionName → Nat) (s : State α)
    {sh : TileShape} (e : Op .int sh) :
    Safety.safeOp M p bounds s (.castIntToNat e) ↔ Safety.safeOp M p bounds s e := by
  rw [Safety.safeOp_unfold]

private theorem safeOp_negFloat {α : Type} [Inhabited α] (M : Algebra α)
    (p : Option ComputeDType) (bounds : RegionName → Nat) (s : State α)
    {d : FloatDType} {sh : TileShape} (e : Op d.toTileDType sh) :
    Safety.safeOp M p bounds s (.negFloat d e) ↔ Safety.safeOp M p bounds s e := by
  rw [Safety.safeOp_unfold]

/-- Stride-separation injectivity for two-level linear offsets `a * stride + b`. -/
private theorem stride2_inj {a₁ a₂ b₁ b₂ stride : Nat}
    (hb₁ : b₁ < stride) (hb₂ : b₂ < stride)
    (heq : a₁ * stride + b₁ = a₂ * stride + b₂) : a₁ = a₂ ∧ b₁ = b₂ := by
  have ha : a₁ = a₂ := by
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have : (a₁ + 1) * stride ≤ a₂ * stride := Nat.mul_le_mul_right stride hlt
      nlinarith
    · have : (a₂ + 1) * stride ≤ a₁ * stride := Nat.mul_le_mul_right stride hgt
      nlinarith
  exact ⟨ha, by subst ha; omega⟩

/-- Multiplicative monotonicity helper: `a < bound → b < stride → bound * stride ≤ outer → a * stride + b < outer`. -/
private theorem linear2_lt {a bound b stride outer : Nat}
    (ha : a < bound) (hb : b < stride) (houter : bound * stride ≤ outer) :
    a * stride + b < outer := by
  calc a * stride + b
      < a * stride + stride := Nat.add_lt_add_left hb _
    _ = (a + 1) * stride := by ring
    _ ≤ bound * stride := Nat.mul_le_mul_right stride ha
    _ ≤ outer := houter

/-- `Int.toNat` of a nonnegative `Int.ofNat` expression. -/
private theorem int_toNat_ofNat (n : Nat) : (Int.ofNat n).toNat = n := rfl

private theorem int_nonneg_cast (n : Nat) : (0 : Int) ≤ (n : Int) := Int.natCast_nonneg n

private theorem numeric_floatDType {α : Type} (M : Algebra α) (p : Option ComputeDType)
    (op : Binary) (d : FloatDType) (x y : Value α d.toTileDType) :
    numeric M p op d.numericDType x y =
      ofFloat d (M.binary p d op (toFloat d x) (toFloat d y)) := by
  cases d <;> rfl

private theorem ofFloat_toFloat {α : Type} (d : FloatDType) (x : Value α d.toTileDType) :
    ofFloat d (toFloat d x) = x := by cases d <;> rfl

private theorem toFloat_ofFloat {α : Type} (d : FloatDType) (x : α) :
    toFloat d (ofFloat d x) = x := by cases d <;> rfl

/-- Pure memory fold corresponding to a masked `FP.Structural.store`. -/
def memFold {α ι : Type} (xs : List ι) (active : ι → Bool)
    (addr : ι → RegionName × Nat) (val : ι → Cell α)
    (mem : RegionName → Nat → Cell α) : RegionName → Nat → Cell α :=
  xs.foldl (fun m i => if active i = Bool.true then
    fun r o => if r = (addr i).1 ∧ o = (addr i).2 then val i else m r o
    else m) mem

private theorem fold_write_state {α ι : Type} (xs : List ι) (active : ι → Bool)
    (addr : ι → RegionName × Nat) (val : ι → Cell α) (s : State α) :
    xs.foldl (fun t i => if active i = Bool.true then t.write (addr i).1 (addr i).2 (val i) else t) s =
      { s with mem := memFold xs active addr val s.mem } := by
  cases s with
  | mk mem regs pids numPids undef =>
    unfold memFold
    induction xs generalizing mem with
    | nil => rfl
    | cons i rest ih =>
      simp only [List.foldl_cons]
      by_cases h : active i = Bool.true
      · simp only [h, ↓reduceIte, State.write]
        exact ih _
      · rw [if_neg h, if_neg h]
        exact ih _

private theorem memFold_frame {α ι : Type} (xs : List ι) (active : ι → Bool)
    (addr : ι → RegionName × Nat) (val : ι → Cell α)
    (mem : RegionName → Nat → Cell α) (r : RegionName) (o : Nat)
    (hmiss : ∀ i ∈ xs, active i = Bool.true → r ≠ (addr i).1 ∨ o ≠ (addr i).2) :
    memFold xs active addr val mem r o = mem r o := by
  unfold memFold
  induction xs generalizing mem with
  | nil => rfl
  | cons a rest ih =>
    simp only [List.foldl_cons]
    rw [ih _ (fun i hi ha => hmiss i (List.mem_cons_of_mem _ hi) ha)]
    by_cases ha : active a = Bool.true
    · simp only [ha, ↓reduceIte]
      have hm := hmiss a List.mem_cons_self ha
      rw [if_neg (by tauto)]
    · rw [if_neg ha]

private theorem memFold_readback {α ι : Type} (xs : List ι) (active : ι → Bool)
    (addr : ι → RegionName × Nat) (val : ι → Cell α)
    (mem : RegionName → Nat → Cell α)
    (hnd : xs.Nodup) (i : ι) (hi : i ∈ xs) (ha : active i = Bool.true)
    (hinj : ∀ j ∈ xs, active j = Bool.true → addr j = addr i → j = i) :
    memFold xs active addr val mem (addr i).1 (addr i).2 = val i := by
  obtain ⟨before, after, hxs⟩ := List.append_of_mem hi
  subst hxs
  rw [List.nodup_append, List.nodup_cons] at hnd
  obtain ⟨_, ⟨hnot, _⟩, _⟩ := hnd
  unfold memFold
  rw [List.foldl_append, List.foldl_cons]
  have hmiss : ∀ j ∈ after, active j = Bool.true →
      (addr i).1 ≠ (addr j).1 ∨ (addr i).2 ≠ (addr j).2 := by
    intro j hj haj
    by_contra hEq
    push Not at hEq
    have haddr : addr j = addr i := Prod.ext hEq.1.symm hEq.2.symm
    have hji : j = i := hinj j (by simp [hj]) haj haddr
    exact hnot (hji ▸ hj)
  have htail := memFold_frame after active addr val
    (if active i = Bool.true then
      fun r o => if r = (addr i).1 ∧ o = (addr i).2 then val i
        else (before.foldl (fun m k => if active k = Bool.true then
          fun r o => if r = (addr k).1 ∧ o = (addr k).2 then val k else m r o
          else m) mem) r o
     else before.foldl (fun m k => if active k = Bool.true then
      fun r o => if r = (addr k).1 ∧ o = (addr k).2 then val k else m r o
      else m) mem) (addr i).1 (addr i).2 hmiss
  unfold memFold at htail
  rw [htail, if_pos ha, if_pos ⟨rfl, rfl⟩]

private theorem memFold_readback_tile {α : Type} {sh : TileShape} (active : TileIndex sh → Bool)
    (addr : TileIndex sh → RegionName × Nat) (val : TileIndex sh → Cell α)
    (mem : RegionName → Nat → Cell α)
    (i : TileIndex sh) (ha : active i = Bool.true)
    (hinj : ∀ j, active j = Bool.true → addr j = addr i → j = i) :
    memFold (TileShape.allIndices sh) active addr val mem (addr i).1 (addr i).2 = val i :=
  memFold_readback (TileShape.allIndices sh) active addr val mem
    (TileShape.allIndices_nodup sh) i (TileShape.mem_allIndices sh i) ha
    (fun j _ haj hEq => hinj j haj hEq)

/-- Reusable safety lemma for masked region load with `other` fallback. -/
private theorem safeOp_load_region_maskOther {α : Type} [Inhabited α] (M : Algebra α)
    (p : Option ComputeDType) (bounds : RegionName → Nat) (s : State α)
    {d : TileDType} {sh : TileShape} {r : Region d} {off : Op .nat sh}
    {m : Op .bool sh} {other : Op d sh} {pad}
    (hoffSafe : Safety.safeOp M p bounds s off)
    (hmSafe : Safety.safeOp M p bounds s m)
    (hothSafe : Safety.safeOp M p bounds s other)
    {offsets : Values α .nat sh} {active : Values α .bool sh}
    (hoff : evalOp M p off s = some offsets)
    (hm : evalOp M p m s = some active)
    (hb : ∀ i, active i = Bool.true → offsets i < bounds (Region.cast r)) :
    Safety.safeOp M p bounds s (.load d (.region r off) (.maskOther m other) pad) := by
  rw [Safety.safeOp_unfold]
  refine ⟨hoffSafe, ⟨hmSafe, hothSafe⟩, ?_⟩
  intro offsets' hoff' i ⟨act', hact', hi⟩
  have h1 : offsets' = offsets := Option.some.inj (hoff'.symm.trans hoff)
  have h2 : act' = active := Option.some.inj (hact'.symm.trans hm)
  subst h1; subst h2
  exact hb i hi

/-- Reusable safety lemma for masked region load without `other`. -/
private theorem safeOp_load_region_mask {α : Type} [Inhabited α] (M : Algebra α)
    (p : Option ComputeDType) (bounds : RegionName → Nat) (s : State α)
    {d : TileDType} {sh : TileShape} {r : Region d} {off : Op .nat sh}
    {m : Op .bool sh} {pad}
    (hoffSafe : Safety.safeOp M p bounds s off)
    (hmSafe : Safety.safeOp M p bounds s m)
    {offsets : Values α .nat sh} {active : Values α .bool sh}
    (hoff : evalOp M p off s = some offsets)
    (hm : evalOp M p m s = some active)
    (hb : ∀ i, active i = Bool.true → offsets i < bounds (Region.cast r)) :
    Safety.safeOp M p bounds s (.load d (.region r off) (.mask m) pad) := by
  rw [Safety.safeOp_unfold]
  refine ⟨hoffSafe, hmSafe, ?_⟩
  intro offsets' hoff' i ⟨act', hact', hi⟩
  have h1 : offsets' = offsets := Option.some.inj (hoff'.symm.trans hoff)
  have h2 : act' = active := Option.some.inj (hact'.symm.trans hm)
  subst h1; subst h2
  exact hb i hi

/-- Reusable safety lemma for unmasked region load. -/
private theorem safeOp_load_region_none {α : Type} [Inhabited α] (M : Algebra α)
    (p : Option ComputeDType) (bounds : RegionName → Nat) (s : State α)
    {d : TileDType} {sh : TileShape} {r : Region d} {off : Op .nat sh} {pad}
    (hoffSafe : Safety.safeOp M p bounds s off)
    {offsets : Values α .nat sh}
    (hoff : evalOp M p off s = some offsets)
    (hb : ∀ i, offsets i < bounds (Region.cast r)) :
    Safety.safeOp M p bounds s (.load d (.region r off) .none pad) := by
  rw [Safety.safeOp_unfold]
  refine ⟨hoffSafe, trivial, ?_⟩
  intro offsets' hoff' i _
  have h1 : offsets' = offsets := Option.some.inj (hoff'.symm.trans hoff)
  subst h1
  exact hb i

/-- Reusable safety lemma for masked pointer load with `other` fallback. -/
private theorem safeOp_load_ptr_maskOther {α : Type} [Inhabited α] (M : Algebra α)
    (p : Option ComputeDType) (bounds : RegionName → Nat) (s : State α)
    {d : TileDType} {sh : TileShape} {ptr : Op .ptr sh}
    {m : Op .bool sh} {other : Op d sh} {pad}
    (hptrSafe : Safety.safeOp M p bounds s ptr)
    (hmSafe : Safety.safeOp M p bounds s m)
    (hothSafe : Safety.safeOp M p bounds s other)
    {ptrs : Values α .ptr sh} {active : Values α .bool sh}
    (hptr : evalOp M p ptr s = some ptrs)
    (hm : evalOp M p m s = some active)
    (hb : ∀ i, active i = Bool.true → (ptrs i).2 < bounds (ptrs i).1) :
    Safety.safeOp M p bounds s (.load d (.ptr ptr) (.maskOther m other) pad) := by
  rw [Safety.safeOp_unfold]
  refine ⟨hptrSafe, ⟨hmSafe, hothSafe⟩, ?_⟩
  intro ptrs' hptr' i ⟨act', hact', hi⟩
  have h1 : ptrs' = ptrs := Option.some.inj (hptr'.symm.trans hptr)
  have h2 : act' = active := Option.some.inj (hact'.symm.trans hm)
  subst h1; subst h2
  exact hb i hi

/-- Reusable safety lemma for masked pointer load without `other`. -/
private theorem safeOp_load_ptr_mask {α : Type} [Inhabited α] (M : Algebra α)
    (p : Option ComputeDType) (bounds : RegionName → Nat) (s : State α)
    {d : TileDType} {sh : TileShape} {ptr : Op .ptr sh}
    {m : Op .bool sh} {pad}
    (hptrSafe : Safety.safeOp M p bounds s ptr)
    (hmSafe : Safety.safeOp M p bounds s m)
    {ptrs : Values α .ptr sh} {active : Values α .bool sh}
    (hptr : evalOp M p ptr s = some ptrs)
    (hm : evalOp M p m s = some active)
    (hb : ∀ i, active i = Bool.true → (ptrs i).2 < bounds (ptrs i).1) :
    Safety.safeOp M p bounds s (.load d (.ptr ptr) (.mask m) pad) := by
  rw [Safety.safeOp_unfold]
  refine ⟨hptrSafe, hmSafe, ?_⟩
  intro ptrs' hptr' i ⟨act', hact', hi⟩
  have h1 : ptrs' = ptrs := Option.some.inj (hptr'.symm.trans hptr)
  have h2 : act' = active := Option.some.inj (hact'.symm.trans hm)
  subst h1; subst h2
  exact hb i hi

/-- Reusable safety lemma for unmasked pointer load. -/
private theorem safeOp_load_ptr_none {α : Type} [Inhabited α] (M : Algebra α)
    (p : Option ComputeDType) (bounds : RegionName → Nat) (s : State α)
    {d : TileDType} {sh : TileShape} {ptr : Op .ptr sh} {pad}
    (hptrSafe : Safety.safeOp M p bounds s ptr)
    {ptrs : Values α .ptr sh}
    (hptr : evalOp M p ptr s = some ptrs)
    (hb : ∀ i, (ptrs i).2 < bounds (ptrs i).1) :
    Safety.safeOp M p bounds s (.load d (.ptr ptr) .none pad) := by
  rw [Safety.safeOp_unfold]
  refine ⟨hptrSafe, trivial, ?_⟩
  intro ptrs' hptr' i _
  have h1 : ptrs' = ptrs := Option.some.inj (hptr'.symm.trans hptr)
  subst h1
  exact hb i

/-- Reusable safety lemma for masked region store. -/
private theorem stepSafe_store_region_mask {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat) (s : State α)
    {d : TileDType} {sh : TileShape} {r : Region d} {off : Op .nat sh}
    {val : ComputeExpr d sh} {m : Op .bool sh}
    (hoffSafe : Safety.safeOp M none bounds s off)
    (hvalSafe : Safety.safeExpr M bounds s val)
    (hmSafe : Safety.safeOp M none bounds s m)
    {offsets : Values α .nat sh} {active : Values α .bool sh}
    (hoff : evalOp M none off s = some offsets)
    (hm : evalOp M none m s = some active)
    (hb : ∀ i, active i = Bool.true → offsets i < bounds (Region.cast r)) :
    Safety.stepSafe M bounds (.store d sh (.region r off) val (.mask m)) s := by
  rw [Safety.stepSafe_unfold]
  refine ⟨hoffSafe, hvalSafe, hmSafe, ?_⟩
  intro offsets' hoff' i ⟨act', hact', hi⟩
  have h1 : offsets' = offsets := Option.some.inj (hoff'.symm.trans hoff)
  have h2 : act' = active := Option.some.inj (hact'.symm.trans hm)
  subst h1; subst h2
  exact hb i hi

/-- Reusable safety lemma for masked pointer store. -/
private theorem stepSafe_store_ptr_mask {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat) (s : State α)
    {d : TileDType} {sh : TileShape} {ptr : Op .ptr sh}
    {val : ComputeExpr d sh} {m : Op .bool sh}
    (hptrSafe : Safety.safeOp M none bounds s ptr)
    (hvalSafe : Safety.safeExpr M bounds s val)
    (hmSafe : Safety.safeOp M none bounds s m)
    {ptrs : Values α .ptr sh} {active : Values α .bool sh}
    (hptr : evalOp M none ptr s = some ptrs)
    (hm : evalOp M none m s = some active)
    (hb : ∀ i, active i = Bool.true → (ptrs i).2 < bounds (ptrs i).1) :
    Safety.stepSafe M bounds (.store d sh (.ptr ptr) val (.mask m)) s := by
  rw [Safety.stepSafe_unfold]
  refine ⟨hptrSafe, hvalSafe, hmSafe, ?_⟩
  intro ptrs' hptr' i ⟨act', hact', hi⟩
  have h1 : ptrs' = ptrs := Option.some.inj (hptr'.symm.trans hptr)
  have h2 : act' = active := Option.some.inj (hact'.symm.trans hm)
  subst h1; subst h2
  exact hb i hi

/-- Joint `TraceSafe` + execution step for `.assign`, abstracting the computed value `v`. -/
private theorem both_run_cons_assign {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat)
    {d sh} {n : RegName} {e : ComputeExpr d sh} {rest : List ComputeStmt}
    {s : State α} {v : Values α d sh} {P : State α → Prop}
    (hsafe : Safety.safeExpr M bounds s e)
    (hv : evalExpr M e s = some v)
    (hrest : ∀ v' : Values α d sh, v' = v →
      Safety.traceSafeList M bounds rest (s.setReg n d sh v') ∧
      ∃ f, run M rest (s.setReg n d sh v') = some f ∧ P f) :
    Safety.traceSafeList M bounds (.assign d sh n e :: rest) s ∧
    ∃ f, run M (.assign d sh n e :: rest) s = some f ∧ P f := by
  have hstep : step M (.assign d sh n e) s = some (s.setReg n d sh v) := by
    simp only [step, hv, Bind.bind, Option.bind_some, Pure.pure]
  have hstepSafe : Safety.stepSafe M bounds (.assign d sh n e) s := by
    rw [Safety.stepSafe_unfold]; exact hsafe
  obtain ⟨hrSafe, hrRun⟩ := hrest v rfl
  exact ⟨Safety.traceSafeList_cons_of_step hstepSafe hstep hrSafe, by
    simpa only [run, hstep, Bind.bind, Option.bind_some] using hrRun⟩

private theorem evalOp_eq_int_of_eq {α : Type} [Inhabited α] (M : Algebra α) (p : Option ComputeDType)
    {a b c : TileShape} (bc : Broadcast a b c)
    (lhs : Op .int a) (rhs : Op .int b) (s : State α)
    {vl : Values α .int a} {vr : Values α .int b}
    (hl : evalOp M p lhs s = some vl) (hr : evalOp M p rhs s = some vr) :
    evalOp M p (.eq .int bc lhs rhs) s = some (bop (fun x y => decide (x = y)) bc vl vr) := by
  simp only [evalOp, hl, hr, numericEq, Bind.bind, Option.bind, Pure.pure]

private theorem evalOp_add_of_eq {α : Type} [Inhabited α] (M : Algebra α) (p : Option ComputeDType)
    {t : TileDType} {d : VeriTile.Triton.NumericDType t} {a b c : TileShape} (bc : Broadcast a b c)
    (lhs : Op t a) (rhs : Op t b) (s : State α)
    {vl : Values α t a} {vr : Values α t b}
    (hl : evalOp M p lhs s = some vl) (hr : evalOp M p rhs s = some vr) :
    evalOp M p (.add d bc lhs rhs) s = some (bop (numeric M p .add d) bc vl vr) := by
  simp only [evalOp, hl, hr, Bind.bind, Option.bind, Pure.pure]

private theorem evalOp_mul_of_eq {α : Type} [Inhabited α] (M : Algebra α) (p : Option ComputeDType)
    {t : TileDType} {d : VeriTile.Triton.NumericDType t} {a b c : TileShape} (bc : Broadcast a b c)
    (lhs : Op t a) (rhs : Op t b) (s : State α)
    {vl : Values α t a} {vr : Values α t b}
    (hl : evalOp M p lhs s = some vl) (hr : evalOp M p rhs s = some vr) :
    evalOp M p (.mul d bc lhs rhs) s = some (bop (numeric M p .mul d) bc vl vr) := by
  simp only [evalOp, hl, hr, Bind.bind, Option.bind, Pure.pure]

private theorem evalOp_sub_of_eq {α : Type} [Inhabited α] (M : Algebra α) (p : Option ComputeDType)
    {t : TileDType} {d : VeriTile.Triton.NumericDType t} {a b c : TileShape} (bc : Broadcast a b c)
    (lhs : Op t a) (rhs : Op t b) (s : State α)
    {vl : Values α t a} {vr : Values α t b}
    (hl : evalOp M p lhs s = some vl) (hr : evalOp M p rhs s = some vr) :
    evalOp M p (.sub d bc lhs rhs) s = some (bop (numeric M p .sub d) bc vl vr) := by
  simp only [evalOp, hl, hr, Bind.bind, Option.bind, Pure.pure]

private theorem evalOp_load_region_mask {α : Type} [Inhabited α] (M : Algebra α)
    (p : Option ComputeDType) {d : TileDType} {sh : TileShape}
    {r : Region d} {off : Op .nat sh} {m : Op .bool sh} {pad} {s : State α}
    {offs : Values α .nat sh} {act : Values α .bool sh}
    (hoff : evalOp M p off s = some offs)
    (hm : evalOp M p m s = some act) :
    evalOp M p (.load d (.region r off) (.mask m) pad) s =
      some (fun i => if act i = Bool.true then (s.mem r (offs i)).read d else s.undef d r (offs i)) := by
  simp only [evalOp, hoff, hm, Region.cast, Bind.bind, Option.bind, Option.map_some, Pure.pure]

private theorem evalOp_load_region_maskOther {α : Type} [Inhabited α] (M : Algebra α)
    (p : Option ComputeDType) {d : TileDType} {sh : TileShape}
    {r : Region d} {off : Op .nat sh} {m : Op .bool sh} {other : Op d sh} {pad} {s : State α}
    {offs : Values α .nat sh} {act : Values α .bool sh} {oth : Values α d sh}
    (hoff : evalOp M p off s = some offs)
    (hm : evalOp M p m s = some act)
    (hoth : evalOp M p other s = some oth) :
    evalOp M p (.load d (.region r off) (.maskOther m other) pad) s =
      some (fun i => if act i = Bool.true then (s.mem r (offs i)).read d else oth i) := by
  simp only [evalOp, hoff, hm, hoth, Region.cast, Bind.bind, Option.bind, Option.map_some, Pure.pure]

private theorem evalOp_load_region_none {α : Type} [Inhabited α] (M : Algebra α)
    (p : Option ComputeDType) {d : TileDType} {sh : TileShape}
    {r : Region d} {off : Op .nat sh} {pad} {s : State α}
    {offs : Values α .nat sh}
    (hoff : evalOp M p off s = some offs) :
    evalOp M p (.load d (.region r off) .none pad) s =
      some (fun i => (s.mem r (offs i)).read d) := by
  simp only [evalOp, hoff, Region.cast, Bind.bind, Option.bind, Option.map_some, Pure.pure, ↓reduceIte]

private theorem evalOp_load_ptr_maskOther {α : Type} [Inhabited α] (M : Algebra α)
    (p : Option ComputeDType) {d : TileDType} {sh : TileShape}
    {ptr : Op .ptr sh} {m : Op .bool sh} {other : Op d sh} {pad} {s : State α}
    {ptrs : Values α .ptr sh} {act : Values α .bool sh} {oth : Values α d sh}
    (hptr : evalOp M p ptr s = some ptrs)
    (hm : evalOp M p m s = some act)
    (hoth : evalOp M p other s = some oth) :
    evalOp M p (.load d (.ptr ptr) (.maskOther m other) pad) s =
      some (fun i => if act i = Bool.true then (s.mem (ptrs i).1 (ptrs i).2).read d else oth i) := by
  simp only [evalOp, hptr, hm, hoth, Bind.bind, Option.bind, Option.map_some, Pure.pure]

private theorem evalOp_load_ptr_mask {α : Type} [Inhabited α] (M : Algebra α)
    (p : Option ComputeDType) {d : TileDType} {sh : TileShape}
    {ptr : Op .ptr sh} {m : Op .bool sh} {pad} {s : State α}
    {ptrs : Values α .ptr sh} {act : Values α .bool sh}
    (hptr : evalOp M p ptr s = some ptrs)
    (hm : evalOp M p m s = some act) :
    evalOp M p (.load d (.ptr ptr) (.mask m) pad) s =
      some (fun i => if act i = Bool.true then (s.mem (ptrs i).1 (ptrs i).2).read d else s.undef d (ptrs i).1 (ptrs i).2) := by
  simp only [evalOp, hptr, hm, Bind.bind, Option.bind, Option.map_some, Pure.pure]

private theorem safeOp_ref_eq {α : Type} [Inhabited α] (M : Algebra α)
    (p : Option ComputeDType) (bounds : RegionName → Nat) (s : State α)
    {d : TileDType} {sh : TileShape} (n : RegName) :
    Safety.safeOp M p bounds s (.ref d sh n) = True :=
  propext ⟨fun _ => trivial, fun _ => safeOp_ref M p bounds s n⟩

private theorem evalExpr_compute_load_fp32_region_maskOther {α : Type} [Inhabited α] (M : Algebra α)
    {sh : TileShape} {r : Region .real} {off : Op .nat sh} {m : Op .bool sh} {other : Op .real sh}
    {pad} {s : State α} {offs : Values α .nat sh} {act : Values α .bool sh} {oth : Values α .real sh}
    (hoff : evalOp M (some .fp32) off s = some offs)
    (hm : evalOp M (some .fp32) m s = some act)
    (hoth : evalOp M (some .fp32) other s = some oth) :
    evalExpr M (.compute (.load .fp32 (.region r off) (.maskOther m other) pad)) s =
      some (fun i => M.fp32Load (if act i = Bool.true then (s.mem r (offs i)).read .real else oth i)) := by
  simp only [evalExpr, evalComputeOp, evalOp, hoff, hm, hoth, Region.cast, Bind.bind, Option.bind, Option.map_some, Pure.pure]; rfl

private theorem evalExpr_compute_load_fp32_ptr_maskOther {α : Type} [Inhabited α] (M : Algebra α)
    {sh : TileShape} {ptr : Op .ptr sh} {m : Op .bool sh} {other : Op .real sh}
    {pad} {s : State α} {ptrs : Values α .ptr sh} {act : Values α .bool sh} {oth : Values α .real sh}
    (hptr : evalOp M (some .fp32) ptr s = some ptrs)
    (hm : evalOp M (some .fp32) m s = some act)
    (hoth : evalOp M (some .fp32) other s = some oth) :
    evalExpr M (.compute (.load .fp32 (.ptr ptr) (.maskOther m other) pad)) s =
      some (fun i => M.fp32Load (if act i = Bool.true then (s.mem (ptrs i).1 (ptrs i).2).read .real else oth i)) := by
  simp only [evalExpr, evalComputeOp, evalOp, hptr, hm, hoth, Bind.bind, Option.bind, Option.map_some, Pure.pure]; rfl

/-- Pure `step` evaluation lemma for a masked region store, avoiding `s.regs` rewriting inside `{ s with mem := _ }`. -/
private theorem step_store_region_mask_eq {α : Type} [Inhabited α] (M : Algebra α)
    {d : TileDType} {sh : TileShape} {r : Region d} {off : Op .nat sh}
    {val : ComputeExpr d sh} {m : Op .bool sh} {s : State α}
    {offs : Values α .nat sh} {v : Values α d sh} {act : Values α .bool sh}
    (hoff : evalOp M none off s = some offs)
    (hval : evalExpr M val s = some v)
    (hm : evalOp M none m s = some act) :
    step M (.store d sh (.region r off) val (.mask m)) s =
      some { s with mem := memFold (TileShape.allIndices sh) act (fun i => (Region.cast r, offs i)) (fun i => Cell.mk d (v i)) s.mem } := by
  simp only [step, store, hoff, hval, hm, Bind.bind, Option.bind_some, Pure.pure]
  exact congrArg some (fold_write_state _ act (fun i => (Region.cast r, offs i)) (fun i => Cell.mk d (v i)) s)

/-- Pure `step` evaluation lemma for a masked pointer store. -/
private theorem step_store_ptr_mask_eq {α : Type} [Inhabited α] (M : Algebra α)
    {d : TileDType} {sh : TileShape} {ptr : Op .ptr sh}
    {val : ComputeExpr d sh} {m : Op .bool sh} {s : State α}
    {ptrs : Values α .ptr sh} {v : Values α d sh} {act : Values α .bool sh}
    (hptr : evalOp M none ptr s = some ptrs)
    (hval : evalExpr M val s = some v)
    (hm : evalOp M none m s = some act) :
    step M (.store d sh (.ptr ptr) val (.mask m)) s =
      some { s with mem := memFold (TileShape.allIndices sh) act ptrs (fun i => Cell.mk d (v i)) s.mem } := by
  simp only [step, store, hptr, hval, hm, Bind.bind, Option.bind_some, Pure.pure]
  exact congrArg some (fold_write_state _ act ptrs (fun i => Cell.mk d (v i)) s)

/-- Joint `TraceSafe` + execution step for `.store`, abstracting the post-store state `s'` as an
atomic fvar to prevent `4^k` structure-update term blowup across sequential stores. -/
private theorem both_run_cons_store_abs {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat)
    {d sh} {mem : MemAccess d sh} {e : ComputeExpr d sh} {mask : MaskOpt d sh}
    {rest : List ComputeStmt} {s : State α} {m' : RegionName → Nat → Cell α}
    {P : State α → Prop}
    (hsafe : Safety.stepSafe M bounds (.store d sh mem e mask) s)
    (hstep : step M (.store d sh mem e mask) s = some { s with mem := m' })
    (hrest : ∀ (s' : State α) (m : RegionName → Nat → Cell α),
      m = m' → s'.mem = m → s'.regs = s.regs → s'.pids = s.pids → s'.numPids = s.numPids → s'.undef = s.undef →
      Safety.traceSafeList M bounds rest s' ∧ ∃ f, run M rest s' = some f ∧ P f) :
    Safety.traceSafeList M bounds (.store d sh mem e mask :: rest) s ∧
    ∃ f, run M (.store d sh mem e mask :: rest) s = some f ∧ P f := by
  obtain ⟨hrSafe, hrRun⟩ := hrest { s with mem := m' } m' rfl rfl rfl rfl rfl rfl
  exact ⟨Safety.traceSafeList_cons_of_step hsafe hstep hrSafe, by
    simpa only [run, hstep, Bind.bind, Option.bind_some] using hrRun⟩

/-- Joint `TraceSafe` + execution step for `.assign`, abstracting BOTH the computed value `v'`
AND the updated state `s'` as atomic fvars so state term size stays `O(1)`. -/
private theorem both_run_cons_assign_abs {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat)
    {d sh} {n : RegName} {e : ComputeExpr d sh} {rest : List ComputeStmt}
    {s : State α} {v : Values α d sh} {P : State α → Prop}
    (hsafe : Safety.safeExpr M bounds s e)
    (hv : evalExpr M e s = some v)
    (hrest : ∀ (v' : Values α d sh) (s' : State α),
      v' = v →
      s'.mem = s.mem → s'.pids = s.pids → s'.numPids = s.numPids → s'.undef = s.undef →
      s'.regs d sh n = some v' →
      (∀ d' sh' n', n' ≠ n → s'.regs d' sh' n' = s.regs d' sh' n') →
      Safety.traceSafeList M bounds rest s' ∧ ∃ f, run M rest s' = some f ∧ P f) :
    Safety.traceSafeList M bounds (.assign d sh n e :: rest) s ∧
    ∃ f, run M (.assign d sh n e :: rest) s = some f ∧ P f := by
  have hstep : step M (.assign d sh n e) s = some (s.setReg n d sh v) := by
    simp only [step, hv, Bind.bind, Option.bind_some, Pure.pure]
  have hstepSafe : Safety.stepSafe M bounds (.assign d sh n e) s := by
    rw [Safety.stepSafe_unfold]; exact hsafe
  obtain ⟨hrSafe, hrRun⟩ := hrest v (s.setReg n d sh v) rfl rfl rfl rfl rfl
    (State.setReg_same s n d sh v) (fun d' sh' n' hne => State.setReg_ne_name s n n' d d' sh sh' v hne)
  exact ⟨Safety.traceSafeList_cons_of_step hstepSafe hstep hrSafe, by
    simpa only [run, hstep, Bind.bind, Option.bind_some] using hrRun⟩

/-- Joint `TraceSafe` + execution step for `.store`, abstracting only the updated memory `m'`. -/
private theorem both_run_cons_store_mem {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat)
    {d sh} {mem : MemAccess d sh} {e : ComputeExpr d sh} {mask : MaskOpt d sh}
    {rest : List ComputeStmt} {s : State α} {m' : RegionName → Nat → Cell α}
    {P : State α → Prop}
    (hsafe : Safety.stepSafe M bounds (.store d sh mem e mask) s)
    (hstep : step M (.store d sh mem e mask) s = some { s with mem := m' })
    (hrest : ∀ m : RegionName → Nat → Cell α, m = m' →
      Safety.traceSafeList M bounds rest { s with mem := m } ∧
      ∃ f, run M rest { s with mem := m } = some f ∧ P f) :
    Safety.traceSafeList M bounds (.store d sh mem e mask :: rest) s ∧
    ∃ f, run M (.store d sh mem e mask :: rest) s = some f ∧ P f := by
  obtain ⟨hrSafe, hrRun⟩ := hrest m' rfl
  exact ⟨Safety.traceSafeList_cons_of_step hsafe hstep hrSafe, by
    simpa only [run, hstep, Bind.bind, Option.bind_some] using hrRun⟩

/-- Joint `TraceSafe` + execution step for `.effectMarker "tl.debug_barrier"`. -/
private theorem both_run_cons_debugBarrier {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat) {rest : List ComputeStmt} {s : State α} {P : State α → Prop}
    (hrest : Safety.traceSafeList M bounds rest s ∧ ∃ f, run M rest s = some f ∧ P f) :
    Safety.traceSafeList M bounds (.effectMarker "tl.debug_barrier" :: rest) s ∧
    ∃ f, run M (.effectMarker "tl.debug_barrier" :: rest) s = some f ∧ P f := by
  have hstep : step M (.effectMarker "tl.debug_barrier") s = some s := by
    simp only [step]
  have hsafe : Safety.stepSafe M bounds (.effectMarker "tl.debug_barrier") s := by
    rw [Safety.stepSafe_unfold]; trivial
  exact ⟨Safety.traceSafeList_cons_of_step hsafe hstep hrest.1, by
    simpa only [run, hstep, Bind.bind, Option.bind_some] using hrest.2⟩

/-- Joint `TraceSafe` + execution base case for `[]`. -/
private theorem both_run_nil {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat) {s : State α} {P : State α → Prop} (h : P s) :
    Safety.traceSafeList M bounds [] s ∧ ∃ f, run M [] s = some f ∧ P f :=
  ⟨Safety.traceSafeList_nil M bounds s, s, by simp [run], h⟩

/-- Joint `TraceSafe` + execution step for `.ifThen` when the condition evaluates to `c`. -/
private theorem both_run_cons_ifThen {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat) {cond : Op .bool []} {body rest : List ComputeStmt}
    {s : State α} {c : Bool} {P : State α → Prop}
    (hcondSafe : Safety.safeOp M none bounds s cond)
    (hcond : evalOp M none cond s = some (fun _ => c))
    (hbranch : if c = Bool.true then
        Safety.traceSafeList M bounds body s ∧
        ∃ t, run M body s = some t ∧
          Safety.traceSafeList M bounds rest t ∧ ∃ f, run M rest t = some f ∧ P f
      else
        Safety.traceSafeList M bounds rest s ∧ ∃ f, run M rest s = some f ∧ P f) :
    Safety.traceSafeList M bounds (.ifThen cond body :: rest) s ∧
    ∃ f, run M (.ifThen cond body :: rest) s = some f ∧ P f := by
  cases c with
  | «false» =>
    simp only [Bool.false_eq_true, ↓reduceIte] at hbranch
    have hstep : step M (.ifThen cond body) s = some s := by
      simp only [step, hcond, Bind.bind, Option.bind_some, Bool.false_eq_true, ↓reduceIte]
    have hsafe : Safety.stepSafe M bounds (.ifThen cond body) s := by
      rw [Safety.stepSafe_unfold]; simp only [hcond, Bool.false_eq_true, ↓reduceIte]; exact ⟨hcondSafe, trivial⟩
    exact ⟨Safety.traceSafeList_cons_of_step hsafe hstep hbranch.1, by
      simpa only [run, hstep, Bind.bind, Option.bind_some] using hbranch.2⟩
  | «true» =>
    simp only [↓reduceIte] at hbranch
    obtain ⟨hbSafe, t, ht, hrSafe, hrRun⟩ := hbranch
    have hstep : step M (.ifThen cond body) s = some t := by
      simp only [step, hcond, Bind.bind, Option.bind_some, ↓reduceIte, ht]
    have hsafe : Safety.stepSafe M bounds (.ifThen cond body) s := by
      rw [Safety.stepSafe_unfold]; simp only [hcond, ↓reduceIte]; exact ⟨hcondSafe, hbSafe⟩
    exact ⟨Safety.traceSafeList_cons_of_step hsafe hstep hrSafe, by
      simpa only [run, hstep, Bind.bind, Option.bind_some] using hrRun⟩

/-- Joint `TraceSafe` + execution step for `.ifThenElse` when the condition evaluates to `c`. -/
private theorem both_run_cons_ifThenElse {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat) {cond : Op .bool []} {yes no rest : List ComputeStmt}
    {s : State α} {c : Bool} {P : State α → Prop}
    (hcondSafe : Safety.safeOp M none bounds s cond)
    (hcond : evalOp M none cond s = some (fun _ => c))
    (hbranch : if c = Bool.true then
        Safety.traceSafeList M bounds yes s ∧
        ∃ t, run M yes s = some t ∧
          Safety.traceSafeList M bounds rest t ∧ ∃ f, run M rest t = some f ∧ P f
      else
        Safety.traceSafeList M bounds no s ∧
        ∃ t, run M no s = some t ∧
          Safety.traceSafeList M bounds rest t ∧ ∃ f, run M rest t = some f ∧ P f) :
    Safety.traceSafeList M bounds (.ifThenElse cond yes no :: rest) s ∧
    ∃ f, run M (.ifThenElse cond yes no :: rest) s = some f ∧ P f := by
  cases c with
  | «false» =>
    simp only [Bool.false_eq_true, ↓reduceIte] at hbranch
    obtain ⟨hbSafe, t, ht, hrSafe, hrRun⟩ := hbranch
    have hstep : step M (.ifThenElse cond yes no) s = some t := by
      simp only [step, hcond, Bind.bind, Option.bind_some, Bool.false_eq_true, ↓reduceIte, ht]
    have hsafe : Safety.stepSafe M bounds (.ifThenElse cond yes no) s := by
      rw [Safety.stepSafe_unfold]; simp only [hcond, Bool.false_eq_true, ↓reduceIte]; exact ⟨hcondSafe, hbSafe⟩
    exact ⟨Safety.traceSafeList_cons_of_step hsafe hstep hrSafe, by
      simpa only [run, hstep, Bind.bind, Option.bind_some] using hrRun⟩
  | «true» =>
    simp only [↓reduceIte] at hbranch
    obtain ⟨hbSafe, t, ht, hrSafe, hrRun⟩ := hbranch
    have hstep : step M (.ifThenElse cond yes no) s = some t := by
      simp only [step, hcond, Bind.bind, Option.bind_some, ↓reduceIte, ht]
    have hsafe : Safety.stepSafe M bounds (.ifThenElse cond yes no) s := by
      rw [Safety.stepSafe_unfold]; simp only [hcond, ↓reduceIte]; exact ⟨hcondSafe, hbSafe⟩
    exact ⟨Safety.traceSafeList_cons_of_step hsafe hstep hrSafe, by
      simpa only [run, hstep, Bind.bind, Option.bind_some] using hrRun⟩

/-- Joint `TraceSafe` + execution for a stride-1 `forRangeDyn` loop via an invariant `Inv`. -/
private theorem both_run_forRangeDyn_one {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat)
    {idx : RegName} {startOp stopOp strideOp : Op .nat []} {body : List ComputeStmt}
    {s : State α} {a b : Nat} {Inv : Nat → State α → Prop} {P : State α → Prop}
    (haSafe : Safety.safeOp M none bounds s startOp)
    (hbSafe : Safety.safeOp M none bounds s stopOp)
    (hdSafe : Safety.safeOp M none bounds s strideOp)
    (ha : evalOp M none startOp s = some (fun _ => a))
    (hb : evalOp M none stopOp s = some (fun _ => b))
    (hd : evalOp M none strideOp s = some (fun _ => 1))
    (hinit : Inv a s)
    (hbody : ∀ q, q < b → ∀ t, Inv q t →
      Safety.traceSafeList M bounds body (t.setReg idx .nat [] (fun _ => q)) ∧
      ∃ u, run M body (t.setReg idx .nat [] (fun _ => q)) = some u ∧ Inv (q + 1) u)
    (hpost : ∀ last t, b ≤ last → (a ≤ b → last = b) → (b < a → last = a) → Inv last t → P t) :
    Safety.traceSafeList M bounds [.forRangeDyn idx startOp stopOp strideOp body] s ∧
    ∃ f, run M [.forRangeDyn idx startOp stopOp strideOp body] s = some f ∧ P f := by
  have hrangeSafe : Safety.rangeSafe M bounds idx a b 1 body s :=
    Safety.rangeSafe_of_invariant M bounds idx b 1 body Inv
      (fun q hq t ht => (hbody q hq t ht).1)
      (fun q hq t ht u hu => by
        obtain ⟨_, u', hu', hinv'⟩ := hbody q hq t ht
        have hEq : u = u' := Option.some.inj (hu.symm.trans hu')
        exact hEq ▸ hinv')
      a s hinit
  have hstepSafe : Safety.stepSafe M bounds (.forRangeDyn idx startOp stopOp strideOp body) s := by
    rw [Safety.stepSafe_unfold]
    simp only [ha, hb, hd]
    exact ⟨haSafe, hbSafe, hdSafe, hrangeSafe⟩
  by_cases hab : a ≤ b
  · have hloop : ∃ t, range M idx a b 1 body s = some t ∧ Inv b t := by
      have key : ∀ k q, b - q = k → q ≤ b → ∀ t, Inv q t →
          ∃ u, range M idx q b 1 body t = some u ∧ Inv b u := by
        intro k
        induction k with
        | zero =>
          intro q hq hqb t ht
          have heq : q = b := by omega
          subst heq
          exact ⟨t, range_done M idx q q 1 body t (by decide) (le_refl _), ht⟩
        | succ k ih =>
          intro q hq hqb t ht
          have hlt : q < b := by omega
          obtain ⟨_, u, hu, hinvu⟩ := hbody q hlt t ht
          obtain ⟨f, hf, hinvf⟩ := ih (q + 1) (by omega) (by omega) u hinvu
          refine ⟨f, ?_, hinvf⟩
          rw [range_step M idx q b 1 body t (by decide) hlt, hu]
          exact hf
      exact key (b - a) a rfl hab s hinit
    obtain ⟨f, hf, hinvf⟩ := hloop
    have hstep : step M (.forRangeDyn idx startOp stopOp strideOp body) s = some f := by
      simp only [step, ha, hb, hd, Bind.bind, Option.bind_some, hf]
    exact ⟨Safety.traceSafeList_cons_of_step hstepSafe hstep (Safety.traceSafeList_nil M bounds f),
      f, by simp only [run, hstep, Bind.bind, Option.bind_some], hpost b f (le_refl _) (fun _ => rfl) (by omega) hinvf⟩
  · have hdone : range M idx a b 1 body s = some s :=
      range_done M idx a b 1 body s (by decide) (by omega)
    have hstep : step M (.forRangeDyn idx startOp stopOp strideOp body) s = some s := by
      simp only [step, ha, hb, hd, Bind.bind, Option.bind_some, hdone]
    exact ⟨Safety.traceSafeList_cons_of_step hstepSafe hstep (Safety.traceSafeList_nil M bounds s),
      s, by simp only [run, hstep, Bind.bind, Option.bind_some], hpost a s (by omega) (by omega) (fun _ => rfl) hinit⟩

/-- Helper to convert a 1D list of coordinates `List.range n` with `Nodup`. -/
def coords1D (n : Nat) : List Nat := List.range n

private theorem mem_coords1D {n i : Nat} : i ∈ coords1D n ↔ i < n := List.mem_range

private theorem coords1D_nodup (n : Nat) : (coords1D n).Nodup := List.nodup_range

/-- 2D coordinate list `(i, j)` for `i < n0`, `j < n1`. -/
def coords2D (n0 n1 : Nat) : List (Nat × Nat) :=
  (List.range n0).flatMap (fun i => (List.range n1).map (fun j => (i, j)))

private theorem mem_coords2D {n0 n1 i j : Nat} :
    (i, j) ∈ coords2D n0 n1 ↔ i < n0 ∧ j < n1 := by
  simp [coords2D]

private theorem coords2D_nodup (n0 n1 : Nat) : (coords2D n0 n1).Nodup := by
  unfold coords2D
  rw [List.nodup_flatMap]
  refine ⟨fun i _ => (List.nodup_range).map (fun a b h => (Prod.mk.inj h).2), ?_⟩
  refine List.nodup_range.imp (fun {a b} hab => ?_)
  intro p hp₁ hp₂
  simp only [List.mem_map, List.mem_range] at hp₁ hp₂
  rcases hp₁ with ⟨_, _, rfl⟩
  rcases hp₂ with ⟨_, _, hEq⟩
  exact hab (Prod.mk.inj hEq).1.symm

/-- 3D coordinate list `(i, j, k)` for `i < n0`, `j < n1`, `k < n2`. -/
def coords3D (n0 n1 n2 : Nat) : List (Nat × Nat × Nat) :=
  (List.range n0).flatMap (fun i =>
    (List.range n1).flatMap (fun j =>
      (List.range n2).map (fun k => (i, j, k))))

private theorem mem_coords3D {n0 n1 n2 i j k : Nat} :
    (i, j, k) ∈ coords3D n0 n1 n2 ↔ i < n0 ∧ j < n1 ∧ k < n2 := by
  simp [coords3D]

private theorem coords3D_nodup (n0 n1 n2 : Nat) : (coords3D n0 n1 n2).Nodup := by
  unfold coords3D
  rw [List.nodup_flatMap]
  refine ⟨fun i _ => ?_, ?_⟩
  · rw [List.nodup_flatMap]
    refine ⟨fun j _ => (List.nodup_range).map (fun a b h => (Prod.mk.inj (Prod.mk.inj h).2).2), ?_⟩
    refine List.nodup_range.imp (fun {a b} hab => ?_)
    intro p hp₁ hp₂
    simp only [List.mem_map, List.mem_range] at hp₁ hp₂
    rcases hp₁ with ⟨_, _, rfl⟩
    rcases hp₂ with ⟨_, _, hEq⟩
    exact hab (Prod.mk.inj (Prod.mk.inj hEq).2).1.symm
  · refine List.nodup_range.imp (fun {a b} hab => ?_)
    intro p hp₁ hp₂
    simp only [List.mem_flatMap, List.mem_map, List.mem_range] at hp₁ hp₂
    rcases hp₁ with ⟨_, _, _, _, rfl⟩
    rcases hp₂ with ⟨_, _, _, _, hEq⟩
    exact hab (Prod.mk.inj hEq).1.symm

/-- Construct an `Invocation` from a `ComputeKernel`, an opaque `Algebra`, and a `pids` function. -/
def mkInvocation {α : Type} (M : Algebra α) (kernel : ComputeKernel) (pids : Nat → Nat) :
    Invocation α where
  kernel := kernel
  backend := M
  pids := pids

@[simp] theorem mkInvocation_initial_mem {α : Type} (M : Algebra α) (k : ComputeKernel)
    (pids : Nat → Nat) (s : State α) :
    ((mkInvocation M k pids).initial s).mem = s.mem := rfl

@[simp] theorem mkInvocation_initial_pids {α : Type} (M : Algebra α) (k : ComputeKernel)
    (pids : Nat → Nat) (s : State α) :
    ((mkInvocation M k pids).initial s).pids = pids := by
  funext a; simp [mkInvocation, Invocation.initial, bindRegisters]

/-- Opaque unit algebra used for concrete zero-binder non-vacuity witnesses. -/
def unitAlg : Algebra Unit where
  literal := fun _ _ _ => ()
  negInf := ()
  binary := fun _ _ _ _ _ => ()
  unary := fun _ _ _ => ()
  cast := fun _ _ _ _ => ()
  fromNat := fun _ _ => ()
  fromInt := fun _ _ => ()
  fp32Bits := fun _ => ()
  fp32Load := fun _ => ()
  reduceMax := fun _ _ _ _ _ => fun _ => ()
  reduceSum := fun _ _ _ _ _ => fun _ => ()

/-- Default concrete state over `Unit` (all floating cells carry `.real ()`). -/
def unitState (mem : RegionName → Nat → Cell Unit := fun _ _ => .mk .real ()) : State Unit where
  mem := mem
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => defaultValue d

/-- Concrete initial memory for paged-cache RoPE witnesses (`context_lengths[o] = o + 1`, `BLOCK_TABLES[o] = 0`). -/
def pagedWitnessMem (r : RegionName) (o : Nat) : Cell Unit :=
  if r = "context_lengths" then .mk .int (Int.ofNat (o + 1))
  else if r = "BLOCK_TABLES" then .mk .int 0
  else .mk .real ()

private theorem pagedWitnessMem_ctx (o : Nat) :
    (pagedWitnessMem "context_lengths" o).read .int = ((o + 1 : Nat) : Int) := by
  simp [pagedWitnessMem, Cell.read]

private theorem pagedWitnessMem_ctx_sub (o : Nat) :
    ((pagedWitnessMem "context_lengths" o).read .int - 1).toNat = o := by
  simp [pagedWitnessMem, Cell.read]

private theorem pagedWitnessMem_bt (o : Nat) :
    (pagedWitnessMem "BLOCK_TABLES" o).read .int = 0 := by
  simp [pagedWitnessMem, Cell.read]

private theorem safeOp_expand1_ref {α : Type} [Inhabited α] (M : Algebra α)
    (p : Option ComputeDType) (bounds : RegionName → Nat) (s : State α)
    {d : TileDType} {sh : TileShape} (ax : Fin (sh.length + 1)) (n : RegName) :
    Safety.safeOp M p bounds s (.expandDim ax (.ref d sh n)) :=
  (safeOp_expandDim M p bounds s ax (.ref d sh n)).mpr (safeOp_ref M p bounds s n)

private theorem safeOp_expand2_ref {α : Type} [Inhabited α] (M : Algebra α)
    (p : Option ComputeDType) (bounds : RegionName → Nat) (s : State α)
    {d : TileDType} {sh : TileShape} (ax1 : Fin (sh.length + 1))
    (ax2 : Fin ((sh.insertAxis ax1 1).length + 1)) (n : RegName) :
    Safety.safeOp M p bounds s (.expandDim ax2 (.expandDim ax1 (.ref d sh n))) :=
  (safeOp_expandDim M p bounds s ax2 _).mpr (safeOp_expand1_ref M p bounds s ax1 n)

private theorem int_nat_mul_add_toNat (a b c : Nat) :
    ((a : Int) * (b : Int) + (c : Int)).toNat = a * b + c := by
  have : (a : Int) * (b : Int) + (c : Int) = ((a * b + c : Nat) : Int) := by push_cast; ring
  rw [this]; rfl

private theorem int_nat2_toNat (a sa b sb : Nat) :
    ((a : Int) * (sa : Int) + (b : Int) * (sb : Int)).toNat = a * sa + b * sb := by
  have : (a : Int) * (sa : Int) + (b : Int) * (sb : Int) =
      ((a * sa + b * sb : Nat) : Int) := by push_cast; ring
  rw [this]; rfl

private theorem int_nat3_toNat (a sa b sb c sc : Nat) :
    ((a : Int) * (sa : Int) + (b : Int) * (sb : Int) + (c : Int) * (sc : Int)).toNat =
      a * sa + b * sb + c * sc := by
  have : (a : Int) * (sa : Int) + (b : Int) * (sb : Int) + (c : Int) * (sc : Int) =
      ((a * sa + b * sb + c * sc : Nat) : Int) := by push_cast; ring
  rw [this]; rfl

private theorem int_nat4_toNat (a sa b sb c sc d sd : Nat) :
    ((a : Int) * (sa : Int) + (b : Int) * (sb : Int) + (c : Int) * (sc : Int) + (d : Int) * (sd : Int)).toNat =
      a * sa + b * sb + c * sc + d * sd := by
  have : (a : Int) * (sa : Int) + (b : Int) * (sb : Int) + (c : Int) * (sc : Int) + (d : Int) * (sd : Int) =
      ((a * sa + b * sb + c * sc + d * sd : Nat) : Int) := by push_cast; ring
  rw [this]; rfl

/-- Three-level half-split stride injectivity: `t * st + h * sh + d * sd`. -/
private theorem halfSplit3_inj {t1 t2 h1 h2 d1 d2 stride_t stride_h stride_d headBound dimBound : Nat}
    (hsd : 0 < stride_d) (hsh : dimBound * stride_d ≤ stride_h) (hst : headBound * stride_h ≤ stride_t)
    (hh1 : h1 < headBound) (hh2 : h2 < headBound)
    (hd1 : d1 < dimBound) (hd2 : d2 < dimBound)
    (heq : t1 * stride_t + h1 * stride_h + d1 * stride_d =
           t2 * stride_t + h2 * stride_h + d2 * stride_d) :
    t1 = t2 ∧ h1 = h2 ∧ d1 = d2 := by
  have h1d : d1 * stride_d < stride_h :=
    Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hd1 hsd) hsh
  have h2d : d2 * stride_d < stride_h :=
    Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hd2 hsd) hsh
  have h1h : h1 * stride_h + d1 * stride_d < stride_t := linear2_lt hh1 h1d hst
  have h2h : h2 * stride_h + d2 * stride_d < stride_t := linear2_lt hh2 h2d hst
  have ⟨ht, hrest⟩ := stride2_inj h1h h2h
    (by omega : t1 * stride_t + (h1 * stride_h + d1 * stride_d) = t2 * stride_t + (h2 * stride_h + d2 * stride_d))
  have ⟨hh, hdm⟩ := stride2_inj h1d h2d hrest
  exact ⟨ht, hh, Nat.mul_right_cancel hsd hdm⟩

/-- Four-level paged-cache stride injectivity: `b * sb + h * sh + sl * ssl + d * sd`. -/
private theorem pagedCache4_inj {b1 b2 h1 h2 sl1 sl2 d1 d2 sb sh ssl sd headBound blkSize dimBound : Nat}
    (hsd : 0 < sd) (hssl : dimBound * sd ≤ ssl) (hsh : blkSize * ssl ≤ sh) (hsb : headBound * sh ≤ sb)
    (hh1 : h1 < headBound) (hh2 : h2 < headBound)
    (hsl1 : sl1 < blkSize) (hsl2 : sl2 < blkSize)
    (hd1 : d1 < dimBound) (hd2 : d2 < dimBound)
    (heq : b1 * sb + h1 * sh + sl1 * ssl + d1 * sd =
           b2 * sb + h2 * sh + sl2 * ssl + d2 * sd) :
    b1 = b2 ∧ h1 = h2 ∧ sl1 = sl2 ∧ d1 = d2 := by
  have h1d : d1 * sd < ssl := Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hd1 hsd) hssl
  have h2d : d2 * sd < ssl := Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hd2 hsd) hssl
  have h1sl : sl1 * ssl + d1 * sd < sh := linear2_lt hsl1 h1d hsh
  have h2sl : sl2 * ssl + d2 * sd < sh := linear2_lt hsl2 h2d hsh
  have h1h : h1 * sh + (sl1 * ssl + d1 * sd) < sb := linear2_lt hh1 h1sl hsb
  have h2h : h2 * sh + (sl2 * ssl + d2 * sd) < sb := linear2_lt hh2 h2sl hsb
  have ⟨hb, r1⟩ := stride2_inj h1h h2h
    (by omega : b1 * sb + (h1 * sh + (sl1 * ssl + d1 * sd)) = b2 * sb + (h2 * sh + (sl2 * ssl + d2 * sd)))
  have ⟨hh, r2⟩ := stride2_inj h1sl h2sl r1
  have ⟨hsl, hdm⟩ := stride2_inj h1d h2d r2
  exact ⟨hb, hh, hsl, Nat.mul_right_cancel hsd hdm⟩

/-! ## Section 2: Row 1 — `fast_rope_embedding` -/

/-- Active write footprint of one `fast_rope_embedding` program `(row, grp)`. -/
def fastRopeProgramWrites (Q : RegionName)
    (Q_row_stride head_dim n_heads BLOCK_SIZE : Nat) (row grp : Nat)
    (r : RegionName) (o : Nat) : Prop :=
  r = Q ∧ ∃ k col,
    grp * 4 ≤ k ∧ k < min (grp * 4 + 4) n_heads ∧
    col < head_dim / 2 ∧ col < BLOCK_SIZE ∧
    (o = row * Q_row_stride + k * head_dim + col ∨
     o = row * Q_row_stride + k * head_dim + col + head_dim / 2)

/-- Read-footprint-tied opaque output values for `fast_rope_embedding` (no FP value laws). -/
def fastRopeOpaquePair {α : Type} [Inhabited α] (M : Algebra α)
    (Q cos sin : RegionName) (Q_row_stride cos_row_stride sin_row_stride seqlen head_dim : Nat)
    (BACKWARD_PASS : Bool) (initial : State α) (row k col : Nat) : α × α :=
  let sinRaw := M.fp32Load ((initial.mem sin ((row % seqlen) * sin_row_stride + head_dim / 2 * 0 + col)).read .real)
  let cosVal := M.fp32Load ((initial.mem cos ((row % seqlen) * cos_row_stride + head_dim / 2 * 0 + col)).read .real)
  let sinVal := if BACKWARD_PASS then M.unary (some .fp32) (.neg .real) sinRaw else sinRaw
  let q1 := M.cast (some .fp32) .real .real (M.fp32Load ((initial.mem Q (row * Q_row_stride + k * head_dim + col)).read .real))
  let q2 := M.cast (some .fp32) .real .real (M.fp32Load ((initial.mem Q (row * Q_row_stride + k * head_dim + col + head_dim / 2)).read .real))
  (M.binary (some .fp32) .real .sub
      (M.binary (some .fp32) .real .mul q1 cosVal)
      (M.binary (some .fp32) .real .mul q2 sinVal),
   M.binary (some .fp32) .real .add
      (M.binary (some .fp32) .real .mul q2 cosVal)
      (M.binary (some .fp32) .real .mul q1 sinVal))

private theorem fastRope_exec_one {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat)
    (Q cos sin : RegionName)
    (Q_row_stride cos_row_stride sin_row_stride seqlen head_dim n_heads BLOCK_SIZE : Nat)
    (BACKWARD_PASS : Bool) (hseq : 0 < seqlen)
    (s : State α)
    (hSinBounds : ∀ col, col < head_dim / 2 → col < BLOCK_SIZE →
      (s.pids 0 % seqlen) * sin_row_stride + col < bounds sin)
    (hCosBounds : ∀ col, col < head_dim / 2 → col < BLOCK_SIZE →
      (s.pids 0 % seqlen) * cos_row_stride + col < bounds cos)
    (hQBounds : ∀ k col, s.pids 1 * 4 ≤ k → k < min (s.pids 1 * 4 + 4) n_heads →
      col < head_dim / 2 → col < BLOCK_SIZE →
      s.pids 0 * Q_row_stride + k * head_dim + col + head_dim / 2 < bounds Q) :
    TraceSafe M bounds
      (VeriTile.Bench.Repairs.FastRopeEmbedding.Kernels.rope Q cos sin
        Q_row_stride cos_row_stride sin_row_stride seqlen head_dim n_heads BLOCK_SIZE BACKWARD_PASS) s ∧
    ∃ f, exec M
      (VeriTile.Bench.Repairs.FastRopeEmbedding.Kernels.rope Q cos sin
        Q_row_stride cos_row_stride sin_row_stride seqlen head_dim n_heads BLOCK_SIZE BACKWARD_PASS) s = some f ∧
      (∀ r o, ¬ fastRopeProgramWrites Q Q_row_stride head_dim n_heads BLOCK_SIZE (s.pids 0) (s.pids 1) r o →
        f.mem r o = s.mem r o) ∧
      (∀ k col, s.pids 1 * 4 ≤ k → k < min (s.pids 1 * 4 + 4) n_heads →
        col < head_dim / 2 → col < BLOCK_SIZE →
        f.mem Q (s.pids 0 * Q_row_stride + k * head_dim + col) =
          Cell.mk .real (fastRopeOpaquePair M Q cos sin Q_row_stride cos_row_stride sin_row_stride
            seqlen head_dim BACKWARD_PASS s (s.pids 0) k col).1 ∧
        f.mem Q (s.pids 0 * Q_row_stride + k * head_dim + col + head_dim / 2) =
          Cell.mk .real (fastRopeOpaquePair M Q cos sin Q_row_stride cos_row_stride sin_row_stride
            seqlen head_dim BACKWARD_PASS s (s.pids 0) k col).2) := by
  unfold TraceSafe exec
  unfold VeriTile.Bench.Repairs.FastRopeEmbedding.Kernels.rope
  unfold VeriTile.Bench.Repairs.FastRopeEmbedding.Kernels.ropeForKernel
  dsimp only [ComputeKernel.surfaceBody]
  have hseqNe : seqlen ≠ 0 := Nat.ne_of_gt hseq
  -- Step 1..6: ROPE_GROUP_SIZE, row_position, group_head_position, col_offsets, half_head_dim, mask
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp]
  · rfl
  intro v_grp hv_grp
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp]
  · rfl
  intro v_row hv_row
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp]
  · rfl
  intro v_ghp hv_ghp
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp]
  · rfl
  intro v_col hv_col
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, and_self]
  · simp only [evalExpr, evalOp, bop, integralFloorDiv, Bind.bind, Option.bind_some, Pure.pure]; rfl
  intro v_half hv_half
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeOp, and_self]
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name,
      bop, numericLt, natLt, Broadcast.leftIndex, Broadcast.rightIndex,
      Bind.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_mask hv_mask
  -- Compute clean values for v_grp .. v_mask
  have hv_grp' : v_grp PUnit.unit = 4 := by rw [hv_grp]
  have hv_row' : v_row PUnit.unit = s.pids 0 := by rw [hv_row]; rfl
  have hv_ghp' : v_ghp PUnit.unit = s.pids 1 := by rw [hv_ghp]; rfl
  have hv_col' : ∀ i : TileIndex [BLOCK_SIZE], v_col i = i.1.val := fun i => by rw [hv_col]
  have hv_half' : v_half PUnit.unit = head_dim / 2 := by rw [hv_half]; rfl
  have hv_mask' : ∀ i : TileIndex [BLOCK_SIZE], v_mask i = decide (i.1.val < head_dim / 2) := by
    intro i; rw [hv_mask]; simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_col', hv_half']
  -- Step 7: sin1 = tl.load(sin + ...)
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeCompute]
    refine safeOp_load_region_maskOther M (some .fp32) bounds _
      (by simp only [Safety.safeOp, and_self]) (by simp only [Safety.safeOp]) (by simp only [Safety.safeOp])
      (offsets := fun i : TileIndex [BLOCK_SIZE] => (s.pids 0 % seqlen) * sin_row_stride + head_dim / 2 * 0 + i.1.val)
      (active := v_mask) ?_ ?_ ?_
    · simp only [evalOp, State.setReg_same, State.setReg_ne_name,
        bop, numeric, integralMod, numericEq, Broadcast.leftIndex, Broadcast.rightIndex,
        Bind.bind, Option.bind_some, Pure.pure,
        List.all_eq_true, TileShape.mem_allIndices, decide_eq_true_eq, decide_false,
        String.reduceEq, not_false_eq_true, ne_eq, hseqNe, Bool.not_false,
        implies_true, forall_const, ↓reduceIte]
      congr 1; funext i
      simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_row', hv_half', hv_col']
    · simp only [evalOp, State.setReg_same]
    · intro i hi
      rw [hv_mask', decide_eq_true_eq] at hi
      simpa only [Region.cast, Nat.mul_zero, Nat.add_zero] using hSinBounds i.1.val hi i.1.isLt
  · simp only [evalExpr, evalComputeOp, evalOp, State.setReg_same, State.setReg_ne_name, State.setReg_mem,
      bop, numeric, integralMod, numericEq, Broadcast.leftIndex, Broadcast.rightIndex,
      Bind.bind, Option.bind_some, Pure.pure, Option.map_some,
      List.all_eq_true, TileShape.mem_allIndices, decide_eq_true_eq,
      String.reduceEq, not_false_eq_true, ne_eq, hseqNe, Bool.not_false, forall_const, ↓reduceIte]
    rfl
  intro v_sin0 hv_sin0
  -- Step 8: cos1 = tl.load(cos + ...)
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeCompute]
    refine safeOp_load_region_maskOther M (some .fp32) bounds _
      (by simp only [Safety.safeOp, and_self]) (by simp only [Safety.safeOp]) (by simp only [Safety.safeOp])
      (offsets := fun i : TileIndex [BLOCK_SIZE] => (s.pids 0 % seqlen) * cos_row_stride + head_dim / 2 * 0 + i.1.val)
      (active := v_mask) ?_ ?_ ?_
    · simp only [evalOp, State.setReg_same, State.setReg_ne_name,
        bop, numeric, integralMod, numericEq, Broadcast.leftIndex, Broadcast.rightIndex,
        Bind.bind, Option.bind_some, Pure.pure,
        List.all_eq_true, TileShape.mem_allIndices, decide_eq_true_eq, decide_false,
        String.reduceEq, not_false_eq_true, ne_eq, hseqNe, Bool.not_false,
        implies_true, forall_const, ↓reduceIte]
      congr 1; funext i
      simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_row', hv_half', hv_col']
    · simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]
    · intro i hi
      rw [hv_mask', decide_eq_true_eq] at hi
      simpa only [Region.cast, Nat.mul_zero, Nat.add_zero] using hCosBounds i.1.val hi i.1.isLt
  · simp only [evalExpr, evalComputeOp, evalOp, State.setReg_same, State.setReg_ne_name, State.setReg_mem,
      bop, numeric, integralMod, numericEq, Broadcast.leftIndex, Broadcast.rightIndex,
      Bind.bind, Option.bind_some, Pure.pure, Option.map_some,
      List.all_eq_true, TileShape.mem_allIndices, decide_eq_true_eq,
      String.reduceEq, not_false_eq_true, ne_eq, hseqNe, Bool.not_false, forall_const, ↓reduceIte]
    rfl
  intro v_cos hv_cos
  -- Helper lemmas for v_sin0 and v_cos on active lanes
  have hv_sin0_act : ∀ i : TileIndex [BLOCK_SIZE], i.1.val < head_dim / 2 →
      v_sin0 i = M.fp32Load ((s.mem sin ((s.pids 0 % seqlen) * sin_row_stride + head_dim / 2 * 0 + i.1.val)).read .real) := by
    intro i hi
    rw [hv_sin0]
    simp only [hv_mask' i, decide_eq_true hi, ↓reduceIte, bop, Broadcast.leftIndex, Broadcast.rightIndex,
      hv_row', hv_half', hv_col', Region.cast]
  have hv_cos_act : ∀ i : TileIndex [BLOCK_SIZE], i.1.val < head_dim / 2 →
      v_cos i = M.fp32Load ((s.mem cos ((s.pids 0 % seqlen) * cos_row_stride + head_dim / 2 * 0 + i.1.val)).read .real) := by
    intro i hi
    rw [hv_cos]
    simp only [hv_mask' i, decide_eq_true hi, ↓reduceIte, bop, Broadcast.leftIndex, Broadcast.rightIndex,
      hv_row', hv_half', hv_col', Region.cast]
  -- Step 9: if BACKWARD_PASS: sin1 = -sin1
  -- Abstract post-ifThen state with a clean continuation
  suffices hPostIf : ∀ (s1 : State α) (v_sin : Values α .real [BLOCK_SIZE]),
      s1.mem = s.mem → s1.pids = s.pids →
      s1.regs .nat [] "ROPE_GROUP_SIZE" = some v_grp →
      s1.regs .nat [] "row_position" = some v_row →
      s1.regs .nat [] "group_head_position" = some v_ghp →
      s1.regs .nat [BLOCK_SIZE] "col_offsets" = some v_col →
      s1.regs .nat [] "half_head_dim" = some v_half →
      s1.regs .bool [BLOCK_SIZE] "mask" = some v_mask →
      s1.regs .real [BLOCK_SIZE] "sin1" = some v_sin →
      s1.regs .real [BLOCK_SIZE] "cos1" = some v_cos →
      (∀ i : TileIndex [BLOCK_SIZE], i.1.val < head_dim / 2 →
        v_sin i = if BACKWARD_PASS then M.unary (some .fp32) (.neg .real) (v_sin0 i) else v_sin0 i) →
      Safety.traceSafeList M bounds _ s1 ∧ ∃ f, run M _ s1 = some f ∧
        (∀ r o, ¬ fastRopeProgramWrites Q Q_row_stride head_dim n_heads BLOCK_SIZE (s.pids 0) (s.pids 1) r o →
          f.mem r o = s.mem r o) ∧
        (∀ k col, s.pids 1 * 4 ≤ k → k < min (s.pids 1 * 4 + 4) n_heads →
          col < head_dim / 2 → col < BLOCK_SIZE →
          f.mem Q (s.pids 0 * Q_row_stride + k * head_dim + col) =
            Cell.mk .real (fastRopeOpaquePair M Q cos sin Q_row_stride cos_row_stride sin_row_stride
              seqlen head_dim BACKWARD_PASS s (s.pids 0) k col).1 ∧
          f.mem Q (s.pids 0 * Q_row_stride + k * head_dim + col + head_dim / 2) =
            Cell.mk .real (fastRopeOpaquePair M Q cos sin Q_row_stride cos_row_stride sin_row_stride
              seqlen head_dim BACKWARD_PASS s (s.pids 0) k col).2) by
    apply both_run_cons_ifThen M bounds (c := BACKWARD_PASS)
    · simp only [Safety.safeOp]
    · rfl
    · cases BACKWARD_PASS with
      | «false» =>
        simp only [Bool.false_eq_true, ↓reduceIte]
        exact hPostIf _ v_sin0 rfl rfl (by simp [State.setReg_ne_name]) (by simp [State.setReg_ne_name])
          (by simp [State.setReg_ne_name]) (by simp [State.setReg_ne_name])
          (by simp [State.setReg_ne_name]) (by simp [State.setReg_ne_name])
          (by simp [State.setReg_ne_name]) (by simp [State.setReg_same])
          (fun _ _ => rfl)
      | «true» =>
        simp only [↓reduceIte]
        set sPre := (((((((s.setReg "ROPE_GROUP_SIZE" .nat [] v_grp).setReg "row_position" .nat [] v_row).setReg
          "group_head_position" .nat [] v_ghp).setReg "col_offsets" .nat [BLOCK_SIZE] v_col).setReg
          "half_head_dim" .nat [] v_half).setReg "mask" .bool [BLOCK_SIZE] v_mask).setReg
          "sin1" .real [BLOCK_SIZE] v_sin0).setReg "cos1" .real [BLOCK_SIZE] v_cos
        have hNegSafe : Safety.traceSafeList M bounds
            [.assign .real [BLOCK_SIZE] "sin1" (.compute (.alg .fp32 (.negFloat .real (.ref .real [BLOCK_SIZE] "sin1"))))]
            sPre := by
          apply Safety.traceSafeList_cons_of_step
          · rw [Safety.stepSafe_unfold]; simp only [Safety.safeExpr, Safety.safeCompute]
            rw [Safety.safeOp_unfold]; exact safeOp_ref ..
          · simp only [sPre, step, evalExpr, evalComputeOp, evalOp, State.setReg_same, State.setReg_ne_name,
              FloatDType.toTileDType, ofFloat, toFloat, Bind.bind, Option.bind_some, Pure.pure,
              String.reduceEq, not_false_eq_true, ne_eq]; rfl
          · exact Safety.traceSafeList_nil M bounds _
        refine ⟨hNegSafe, sPre.setReg "sin1" .real [BLOCK_SIZE] (fun i => M.unary (some .fp32) (.neg .real) (v_sin0 i)), ?_, ?_⟩
        · simp only [sPre, run, step, evalExpr, evalComputeOp, evalOp, State.setReg_same, State.setReg_ne_name,
            FloatDType.toTileDType, ofFloat, toFloat, Bind.bind, Option.bind_some, Pure.pure,
            String.reduceEq, not_false_eq_true, ne_eq, id_eq]
        · exact hPostIf _ (fun i => M.unary (some .fp32) (.neg .real) (v_sin0 i)) rfl rfl
            (by simp [sPre, State.setReg_ne_name]) (by simp [sPre, State.setReg_ne_name])
            (by simp [sPre, State.setReg_ne_name]) (by simp [sPre, State.setReg_ne_name])
            (by simp [sPre, State.setReg_ne_name]) (by simp [sPre, State.setReg_ne_name])
            (by simp [State.setReg_same]) (by simp [sPre, State.setReg_ne_name, State.setReg_same])
            (fun _ _ => rfl)
  -- Continuation after `if BACKWARD_PASS`: head_start, head_end, forRangeDyn
  intro s1 v_sin hs1_mem hs1_pids hr_grp hr_row hr_ghp hr_col hr_half hr_mask hr_sin hr_cos hv_sin_act
  -- Step 10: head_start = group_head_position * ROPE_GROUP_SIZE
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeOp, and_self]
  · simp only [evalExpr, evalOp, hr_ghp, hr_grp, bop, numeric, Broadcast.leftIndex, Broadcast.rightIndex,
      Bind.bind, Option.bind_some, Pure.pure]; rfl
  intro v_hstart hv_hstart
  have hv_hstart' : v_hstart PUnit.unit = s.pids 1 * 4 := by
    rw [hv_hstart]; simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_ghp', hv_grp']
  -- Step 11: head_end = min (head_start + ROPE_GROUP_SIZE) n_heads
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeOp, and_self]
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, hr_grp,
      bop, numeric, numericLt, natLt, Broadcast.leftIndex, Broadcast.rightIndex,
      Bind.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_hend hv_hend
  have hv_hend' : v_hend PUnit.unit = min (s.pids 1 * 4 + 4) n_heads := by
    rw [hv_hend]
    simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_hstart', hv_grp',
      decide_eq_true_eq, Nat.min_def]
    by_cases hlt : s.pids 1 * 4 + 4 < n_heads
    · simp only [hlt, ↓reduceIte, Nat.le_of_lt hlt]
    · by_cases hle : s.pids 1 * 4 + 4 ≤ n_heads
      · have hEq : s.pids 1 * 4 + 4 = n_heads := by omega
        simp only [hEq, lt_irrefl, le_refl, ↓reduceIte]
      · simp only [hlt, hle, ↓reduceIte]
  -- Step 12: for k in range(head_start, head_end)
  let Inv : Nat → State α → Prop := fun cur t =>
    s.pids 1 * 4 ≤ cur ∧
    t.pids = s.pids ∧
    t.regs .nat [] "row_position" = some v_row ∧
    t.regs .nat [BLOCK_SIZE] "col_offsets" = some v_col ∧
    t.regs .nat [] "half_head_dim" = some v_half ∧
    t.regs .bool [BLOCK_SIZE] "mask" = some v_mask ∧
    t.regs .real [BLOCK_SIZE] "sin1" = some v_sin ∧
    t.regs .real [BLOCK_SIZE] "cos1" = some v_cos ∧
    (∀ r o, (r ≠ Q ∨ ∀ k' col, s.pids 1 * 4 ≤ k' → k' < cur → col < head_dim / 2 → col < BLOCK_SIZE →
      o ≠ s.pids 0 * Q_row_stride + k' * head_dim + col ∧
      o ≠ s.pids 0 * Q_row_stride + k' * head_dim + col + head_dim / 2) →
      t.mem r o = s.mem r o) ∧
    (∀ k' col, s.pids 1 * 4 ≤ k' → k' < cur → col < head_dim / 2 → col < BLOCK_SIZE →
      t.mem Q (s.pids 0 * Q_row_stride + k' * head_dim + col) =
        Cell.mk .real (fastRopeOpaquePair M Q cos sin Q_row_stride cos_row_stride sin_row_stride
          seqlen head_dim BACKWARD_PASS s (s.pids 0) k' col).1 ∧
      t.mem Q (s.pids 0 * Q_row_stride + k' * head_dim + col + head_dim / 2) =
        Cell.mk .real (fastRopeOpaquePair M Q cos sin Q_row_stride cos_row_stride sin_row_stride
          seqlen head_dim BACKWARD_PASS s (s.pids 0) k' col).2)
  apply both_run_forRangeDyn_one M bounds (a := s.pids 1 * 4) (b := min (s.pids 1 * 4 + 4) n_heads) (Inv := Inv)
  · simp only [Safety.safeOp]
  · simp only [Safety.safeOp]
  · simp only [Safety.safeOp]
  · simp only [evalOp, State.setReg_ne_name, State.setReg_same, String.reduceEq, not_false_eq_true, ne_eq]
    exact congrArg some (funext fun _ => hv_hstart')
  · simp only [evalOp, State.setReg_same]
    exact congrArg some (funext fun _ => hv_hend')
  · rfl
  · -- Initial invariant at cur = s.pids 1 * 4
    refine ⟨le_refl _, hs1_pids, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · simp only [State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, hr_row]
    · simp only [State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, hr_col]
    · simp only [State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, hr_half]
    · simp only [State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, hr_mask]
    · simp only [State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, hr_sin]
    · simp only [State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, hr_cos]
    · intro r o _; exact congrFun (congrFun hs1_mem r) o
    · intro k' _ hk1 hk2; omega
  · -- Loop body preservation for q < min (s.pids 1 * 4 + 4) n_heads
    intro q hq t ht
    rcases ht with ⟨hq_ge, ht_pids, ht_row, ht_col, ht_half, ht_mask, ht_sin, ht_cos, ht_frame, ht_read⟩
    · -- Actually reachable iteration: s.pids 1 * 4 ≤ q < min (s.pids 1 * 4 + 4) n_heads
      -- Step body 1: offs_q1
      apply both_run_cons_assign M bounds
      · simp only [Safety.safeExpr, Safety.safeOp, and_self]
      · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, ht_row, ht_col,
          bop, numeric, Broadcast.leftIndex, Broadcast.rightIndex,
          Bind.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
      intro v_oq1 hv_oq1
      have hv_oq1' : ∀ i : TileIndex [BLOCK_SIZE], v_oq1 i = s.pids 0 * Q_row_stride + q * head_dim + i.1.val := by
        intro i; rw [hv_oq1]; simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_row', hv_col']
      -- Step body 2: offs_q2
      apply both_run_cons_assign M bounds
      · simp only [Safety.safeExpr, Safety.safeOp, and_self]
      · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, ht_row, ht_col, ht_half,
          bop, numeric, Broadcast.leftIndex, Broadcast.rightIndex,
          Bind.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
      intro v_oq2 hv_oq2
      have hv_oq2' : ∀ i : TileIndex [BLOCK_SIZE], v_oq2 i = s.pids 0 * Q_row_stride + q * head_dim + i.1.val + head_dim / 2 := by
        intro i; rw [hv_oq2]; simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_row', hv_col', hv_half']
      -- Helper: at iteration q, t.mem Q at offs_q1 and offs_q2 still equals s.mem Q!
      have ht_mem_oq1 : ∀ col, col < head_dim / 2 → col < BLOCK_SIZE →
          t.mem Q (s.pids 0 * Q_row_stride + q * head_dim + col) =
          s.mem Q (s.pids 0 * Q_row_stride + q * head_dim + col) := by
        intro col hcol hblk
        apply ht_frame Q _
        right; intro k' col' _ hk' hcol' _
        have hlt : k' * head_dim + col' + head_dim / 2 < q * head_dim := by
          have : k' + 1 ≤ q := hk'
          have hhd : col' + head_dim / 2 < head_dim := by omega
          calc k' * head_dim + col' + head_dim / 2
              = k' * head_dim + (col' + head_dim / 2) := by omega
            _ < k' * head_dim + head_dim := Nat.add_lt_add_left hhd _
            _ = (k' + 1) * head_dim := by ring
            _ ≤ q * head_dim := Nat.mul_le_mul_right head_dim this
        omega
      have ht_mem_oq2 : ∀ col, col < head_dim / 2 → col < BLOCK_SIZE →
          t.mem Q (s.pids 0 * Q_row_stride + q * head_dim + col + head_dim / 2) =
          s.mem Q (s.pids 0 * Q_row_stride + q * head_dim + col + head_dim / 2) := by
        intro col hcol hblk
        apply ht_frame Q _
        right; intro k' col' _ hk' hcol' _
        have hlt : k' * head_dim + col' + head_dim / 2 < q * head_dim := by
          have : k' + 1 ≤ q := hk'
          have hhd : col' + head_dim / 2 < head_dim := by omega
          calc k' * head_dim + col' + head_dim / 2
              = k' * head_dim + (col' + head_dim / 2) := by omega
            _ < k' * head_dim + head_dim := Nat.add_lt_add_left hhd _
            _ = (k' + 1) * head_dim := by ring
            _ ≤ q * head_dim := Nat.mul_le_mul_right head_dim this
        omega
      -- Step body 3: __veritile_load_0 = tl.load(Q + offs_q1, mask=mask, other=0)
      apply both_run_cons_assign M bounds
      · simp only [Safety.safeExpr, Safety.safeCompute]
        refine safeOp_load_region_maskOther M (some .fp32) bounds _
          (by simp only [Safety.safeOp]) (by simp only [Safety.safeOp]) (by simp only [Safety.safeOp])
          (offsets := v_oq1) (active := v_mask) ?_ ?_ ?_
        · simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]
        · simp only [evalOp, State.setReg_ne_name, ht_mask, String.reduceEq, not_false_eq_true, ne_eq]
        · intro i hi
          rw [hv_mask', decide_eq_true_eq] at hi
          rw [hv_oq1', region_cast_same]
          exact Nat.lt_of_le_of_lt (Nat.le_add_right _ _) (hQBounds q i.1.val hq_ge hq hi i.1.isLt)
      · simp only [evalExpr, evalComputeOp, evalOp, State.setReg_same, State.setReg_ne_name, State.setReg_mem, ht_mask,
          Bind.bind, Option.bind_some, Pure.pure, Option.map_some,
          String.reduceEq, not_false_eq_true, ne_eq]; rfl
      intro v_l0 hv_l0
      -- Step body 4: Q1 = __veritile_load_0.to(sin1.dtype)
      apply both_run_cons_assign M bounds
      · simp only [Safety.safeExpr, Safety.safeCompute]
        exact (safeOp_castFloat ..).mpr (safeOp_ref ..)
      · simp only [evalExpr, evalComputeOp, evalOp, State.setReg_same, FloatDType.toTileDType,
          ofFloat, toFloat, Bind.bind, Option.bind_some, Pure.pure]; rfl
      intro v_q1 hv_q1
      -- Step body 5: __veritile_load_1 = tl.load(Q + offs_q2, mask=mask, other=0)
      apply both_run_cons_assign M bounds
      · simp only [Safety.safeExpr, Safety.safeCompute]
        refine safeOp_load_region_maskOther M (some .fp32) bounds _
          (by simp only [Safety.safeOp]) (by simp only [Safety.safeOp]) (by simp only [Safety.safeOp])
          (offsets := v_oq2) (active := v_mask) ?_ ?_ ?_
        · simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]
        · simp only [evalOp, State.setReg_ne_name, ht_mask, String.reduceEq, not_false_eq_true, ne_eq]
        · intro i hi
          rw [hv_mask', decide_eq_true_eq] at hi
          rw [hv_oq2', region_cast_same]
          exact hQBounds q i.1.val hq_ge hq hi i.1.isLt
      · simp only [evalExpr, evalComputeOp, evalOp, State.setReg_same, State.setReg_ne_name, State.setReg_mem, ht_mask,
          Bind.bind, Option.bind_some, Pure.pure, Option.map_some,
          String.reduceEq, not_false_eq_true, ne_eq]; rfl
      intro v_l1 hv_l1
      -- Step body 6: Q2 = __veritile_load_1.to(sin1.dtype)
      apply both_run_cons_assign M bounds
      · simp only [Safety.safeExpr, Safety.safeCompute]
        exact (safeOp_castFloat ..).mpr (safeOp_ref ..)
      · simp only [evalExpr, evalComputeOp, evalOp, State.setReg_same, FloatDType.toTileDType,
          ofFloat, toFloat, Bind.bind, Option.bind_some, Pure.pure]; rfl
      intro v_q2 hv_q2
      -- Exact values of v_q1 and v_q2 on active lanes
      have hv_q1_act : ∀ i : TileIndex [BLOCK_SIZE], i.1.val < head_dim / 2 →
          v_q1 i = M.cast (some .fp32) .real .real
            (M.fp32Load ((s.mem Q (s.pids 0 * Q_row_stride + q * head_dim + i.1.val)).read .real)) := by
        intro i hi
        rw [hv_q1, hv_l0]
        simp only [hv_mask' i, decide_eq_true hi, ↓reduceIte, hv_oq1', region_cast_same, ht_mem_oq1 i.1.val hi i.1.isLt, id_eq]
      have hv_q2_act : ∀ i : TileIndex [BLOCK_SIZE], i.1.val < head_dim / 2 →
          v_q2 i = M.cast (some .fp32) .real .real
            (M.fp32Load ((s.mem Q (s.pids 0 * Q_row_stride + q * head_dim + i.1.val + head_dim / 2)).read .real)) := by
        intro i hi
        rw [hv_q2, hv_l1]
        simp only [hv_mask' i, decide_eq_true hi, ↓reduceIte, hv_oq2', region_cast_same, ht_mem_oq2 i.1.val hi i.1.isLt, id_eq]
      -- Step body 7: tl.store(Q + offs_q1, Q1*cos1 - Q2*sin1, mask=mask)
      apply both_run_cons_store_mem M bounds
      · refine stepSafe_store_region_mask M bounds _
          (by simp only [Safety.safeOp])
          (by simp only [Safety.safeExpr, Safety.safeCompute, Safety.safeOp, ComputeDType.eraseDType, and_self])
          (by simp only [Safety.safeOp])
          (offsets := v_oq1) (active := v_mask) ?_ ?_ ?_
        · simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]
        · simp only [evalOp, State.setReg_ne_name, ht_mask, String.reduceEq, not_false_eq_true, ne_eq]
        · intro i hi
          rw [hv_mask', decide_eq_true_eq] at hi
          rw [hv_oq1', region_cast_same]
          exact Nat.lt_of_le_of_lt (Nat.le_add_right _ _) (hQBounds q i.1.val hq_ge hq hi i.1.isLt)
      · simp only [step, evalExpr, evalComputeOp, evalOp, store, ComputeDType.eraseDType,
          State.setReg_same, State.setReg_ne_name, State.setReg_mem, ht_mask, ht_cos, ht_sin,
          bop, numeric, Broadcast.leftIndex, Broadcast.rightIndex,
          Bind.bind, Option.bind_some, Pure.pure, Option.map_some,
          String.reduceEq, not_false_eq_true, ne_eq, fold_write_state]
        rfl
      intro m1 hm1
      -- Step body 8: tl.store(Q + offs_q2, Q2*cos1 + Q1*sin1, mask=mask)
      apply both_run_cons_store_mem M bounds
      · refine stepSafe_store_region_mask M bounds _
          (by simp only [Safety.safeOp])
          (by simp only [Safety.safeExpr, Safety.safeCompute, Safety.safeOp, ComputeDType.eraseDType, and_self])
          (by simp only [Safety.safeOp])
          (offsets := v_oq2) (active := v_mask) ?_ ?_ ?_
        · simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]
        · simp only [evalOp, State.setReg_ne_name, ht_mask, String.reduceEq, not_false_eq_true, ne_eq]
        · intro i hi
          rw [hv_mask', decide_eq_true_eq] at hi
          rw [hv_oq2', region_cast_same]
          exact hQBounds q i.1.val hq_ge hq hi i.1.isLt
      · simp only [step, evalExpr, evalComputeOp, evalOp, store, ComputeDType.eraseDType,
          State.setReg_same, State.setReg_ne_name, State.setReg_mem, ht_mask, ht_cos, ht_sin,
          bop, numeric, Broadcast.leftIndex, Broadcast.rightIndex,
          Bind.bind, Option.bind_some, Pure.pure, Option.map_some,
          String.reduceEq, not_false_eq_true, ne_eq, fold_write_state]
        rfl
      intro m2 hm2
      -- End of loop body: prove Inv (q + 1)
      apply both_run_nil M bounds
      refine ⟨by omega, ht_pids, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · simp only [State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, ht_row]
      · simp only [State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, ht_col]
      · simp only [State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, ht_half]
      · simp only [State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, ht_mask]
      · simp only [State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, ht_sin]
      · simp only [State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, ht_cos]
      · -- Frame at q + 1
        intro r o hmiss
        dsimp only
        rw [hm2, memFold_frame]
        · rw [hm1, memFold_frame]
          · apply ht_frame r o
            rcases hmiss with hr | ho
            · exact Or.inl hr
            · exact Or.inr (fun k' col hk1 hk2 hc hb => ho k' col hk1 (by omega) hc hb)
          · intro i _ ha
            rw [hv_mask', decide_eq_true_eq] at ha
            rcases hmiss with hr | ho
            · exact Or.inl hr
            · exact Or.inr (by rw [hv_oq1']; exact (ho q i.1.val hq_ge (by omega) ha i.1.isLt).1)
        · intro i _ ha
          rw [hv_mask', decide_eq_true_eq] at ha
          rcases hmiss with hr | ho
          · exact Or.inl hr
          · exact Or.inr (by rw [hv_oq2']; exact (ho q i.1.val hq_ge (by omega) ha i.1.isLt).2)
      · -- Active output readback at q + 1
        intro k' col hk1 hk2 hcol hblk
        by_cases hkEq : k' = q
        · subst hkEq
          let idx : TileIndex [BLOCK_SIZE] := (⟨col, hblk⟩, PUnit.unit)
          have hact : v_mask idx = Bool.true := by rw [hv_mask', decide_eq_true_eq]; exact hcol
          constructor
          · -- First half written by m1, framed by m2
            dsimp only
            rw [hm2, memFold_frame]
            · rw [hm1]
              have hrb := memFold_readback_tile v_mask (fun i => (Region.cast Q, v_oq1 i))
                (fun i => Cell.mk .real (M.binary (some .fp32) .real .sub
                  (M.binary (some .fp32) .real .mul (v_q1 (i.1, PUnit.unit)) (v_cos (i.1, PUnit.unit)))
                  (M.binary (some .fp32) .real .mul (v_q2 (i.1, PUnit.unit)) (v_sin (i.1, PUnit.unit)))))
                t.mem idx hact (fun j _ hEq => by
                  have h2 := congrArg Prod.snd hEq
                  dsimp only at h2
                  rw [hv_oq1', hv_oq1'] at h2
                  exact Prod.ext (Fin.ext (by omega)) rfl)
              simp only [region_cast_same, hv_oq1' idx, idx] at hrb ⊢
              rw [hrb]
              congr 1
              simp only [fastRopeOpaquePair, hv_q1_act idx hcol, hv_q2_act idx hcol,
                hv_cos_act idx hcol, hv_sin_act idx hcol, hv_sin0_act idx hcol, idx]
            · intro j _ haj
              rw [hv_mask', decide_eq_true_eq] at haj
              right; rw [hv_oq2']; omega
          · -- Second half written by m2
            dsimp only
            rw [hm2]
            have hrb := memFold_readback_tile v_mask (fun i => (Region.cast Q, v_oq2 i))
              (fun i => Cell.mk .real (M.binary (some .fp32) .real .add
                (M.binary (some .fp32) .real .mul (v_q2 (i.1, PUnit.unit)) (v_cos (i.1, PUnit.unit)))
                (M.binary (some .fp32) .real .mul (v_q1 (i.1, PUnit.unit)) (v_sin (i.1, PUnit.unit)))))
              m1 idx hact (fun j _ hEq => by
                have h2 := congrArg Prod.snd hEq
                dsimp only at h2
                rw [hv_oq2', hv_oq2'] at h2
                exact Prod.ext (Fin.ext (by omega)) rfl)
            simp only [region_cast_same, hv_oq2' idx, idx] at hrb ⊢
            rw [hrb]
            congr 1
            simp only [fastRopeOpaquePair, hv_q1_act idx hcol, hv_q2_act idx hcol,
              hv_cos_act idx hcol, hv_sin_act idx hcol, hv_sin0_act idx hcol, idx]
        · -- Previous k' < q: preserved by both m2 and m1
          have hklt : k' < q := by omega
          have hsep : ∀ j : TileIndex [BLOCK_SIZE], j.1.val < head_dim / 2 →
              k' * head_dim + col + head_dim / 2 < q * head_dim + j.1.val := by
            intro j _
            have hhd : col + head_dim / 2 < head_dim := by omega
            calc k' * head_dim + col + head_dim / 2
                = k' * head_dim + (col + head_dim / 2) := by omega
              _ < k' * head_dim + head_dim := Nat.add_lt_add_left hhd _
              _ = (k' + 1) * head_dim := by ring
              _ ≤ q * head_dim := Nat.mul_le_mul_right head_dim hklt
              _ ≤ q * head_dim + j.1.val := Nat.le_add_right _ _
          constructor
          · dsimp only; rw [hm2, memFold_frame, hm1, memFold_frame]
            · exact (ht_read k' col hk1 hklt hcol hblk).1
            · intro j _ haj; rw [hv_mask', decide_eq_true_eq] at haj
              right; rw [hv_oq1']; have := hsep j haj; omega
            · intro j _ haj; rw [hv_mask', decide_eq_true_eq] at haj
              right; rw [hv_oq2']; have := hsep j haj; omega
          · dsimp only; rw [hm2, memFold_frame, hm1, memFold_frame]
            · exact (ht_read k' col hk1 hklt hcol hblk).2
            · intro j _ haj; rw [hv_mask', decide_eq_true_eq] at haj
              right; rw [hv_oq1']; have := hsep j haj; omega
            · intro j _ haj; rw [hv_mask', decide_eq_true_eq] at haj
              right; rw [hv_oq2']; have := hsep j haj; omega
  · -- Post-loop: extract frame and active readback
    intro last t _ hle hgt ht
    rcases ht with ⟨_, _, _, _, _, _, _, _, ht_frame, ht_read⟩
    refine ⟨?_, ?_⟩
    · intro r o hnot
      apply ht_frame r o
      by_cases hr : r = Q
      · right
        intro k' col hk1 hk2 hcol hblk
        by_cases hle' : s.pids 1 * 4 ≤ min (s.pids 1 * 4 + 4) n_heads
        · rw [hle hle'] at hk2
          constructor
          · intro heq; exact hnot ⟨hr, k', col, hk1, hk2, hcol, hblk, Or.inl heq⟩
          · intro heq; exact hnot ⟨hr, k', col, hk1, hk2, hcol, hblk, Or.inr heq⟩
        · rw [hgt (by omega)] at hk2; omega
      · exact Or.inl hr
    · intro k col hk1 hk2 hcol hblk
      have hle' : s.pids 1 * 4 ≤ min (s.pids 1 * 4 + 4) n_heads := by omega
      rw [← hle hle'] at hk2
      exact ht_read k col hk1 hk2 hcol hblk

/-- Whole-grid invocation list for `fast_rope_embedding` over `(row, grp) ∈ [0, n_rows) × [0, n_groups)`. -/
def fastRopeJobs {α : Type} (M : Algebra α) (Q cos sin : RegionName)
    (Q_row_stride cos_row_stride sin_row_stride seqlen head_dim n_heads BLOCK_SIZE : Nat)
    (BACKWARD_PASS : Bool) (n_rows n_groups : Nat) : List (Invocation α) :=
  (coords2D n_rows n_groups).map fun p =>
    mkInvocation M
      (VeriTile.Bench.Repairs.FastRopeEmbedding.Kernels.rope Q cos sin
        Q_row_stride cos_row_stride sin_row_stride seqlen head_dim n_heads BLOCK_SIZE BACKWARD_PASS)
      (fun a => if a = 0 then p.1 else if a = 1 then p.2 else 0)

/-- Per-program write footprint predicate indexed by `Fin (fastRopeJobs ...).length`. -/
def fastRopeGridWrites {α : Type} (M : Algebra α) (Q cos sin : RegionName)
    (Q_row_stride cos_row_stride sin_row_stride seqlen head_dim n_heads BLOCK_SIZE : Nat)
    (BACKWARD_PASS : Bool) (n_rows n_groups : Nat)
    (i : Fin (fastRopeJobs M Q cos sin Q_row_stride cos_row_stride sin_row_stride
      seqlen head_dim n_heads BLOCK_SIZE BACKWARD_PASS n_rows n_groups).length)
    (r : RegionName) (o : Nat) : Prop :=
  let p := (coords2D n_rows n_groups)[i.val]'(by simpa [fastRopeJobs] using i.isLt)
  fastRopeProgramWrites Q Q_row_stride head_dim n_heads BLOCK_SIZE p.1 p.2 r o

/-- **Row 1 (`fast_rope_embedding`):** Whole-grid `OrdinaryRun` existence, pairwise cross-program
write-disjointness, source `TraceSafe` bounds safety, masked write frame, and active output
coverage / read-footprint-tied opaque index map (no FP value laws). -/
theorem fastRopeEmbedding_structural {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat) (Q cos sin : RegionName)
    (Q_row_stride cos_row_stride sin_row_stride seqlen head_dim n_heads BLOCK_SIZE : Nat)
    (BACKWARD_PASS : Bool) (n_rows n_groups : Nat)
    (hseq : 0 < seqlen)
    (hRowStride : n_heads * head_dim ≤ Q_row_stride)
    (hSinBounds : ∀ r col, r < seqlen → col < head_dim / 2 → col < BLOCK_SIZE →
      r * sin_row_stride + col < bounds sin)
    (hCosBounds : ∀ r col, r < seqlen → col < head_dim / 2 → col < BLOCK_SIZE →
      r * cos_row_stride + col < bounds cos)
    (hQBounds : ∀ row k col, row < n_rows → k < n_heads → col < head_dim / 2 → col < BLOCK_SIZE →
      row * Q_row_stride + k * head_dim + col + head_dim / 2 < bounds Q)
    (initial : State α) :
    let jobs := fastRopeJobs M Q cos sin Q_row_stride cos_row_stride sin_row_stride
      seqlen head_dim n_heads BLOCK_SIZE BACKWARD_PASS n_rows n_groups
    let writes := fastRopeGridWrites M Q cos sin Q_row_stride cos_row_stride sin_row_stride
      seqlen head_dim n_heads BLOCK_SIZE BACKWARD_PASS n_rows n_groups
    (∀ i : Fin jobs.length, jobs[i].Safe bounds initial) ∧
    ∃ final, Nonempty (OrdinaryRun jobs writes initial final) ∧
      (∀ r o, (∀ i : Fin jobs.length, ¬ writes i r o) → final.mem r o = initial.mem r o) ∧
      (∀ row k col, row < n_rows → k < n_heads → k / 4 < n_groups →
        col < head_dim / 2 → col < BLOCK_SIZE →
        final.mem Q (row * Q_row_stride + k * head_dim + col) =
          Cell.mk .real (fastRopeOpaquePair M Q cos sin Q_row_stride cos_row_stride sin_row_stride
            seqlen head_dim BACKWARD_PASS initial row k col).1 ∧
        final.mem Q (row * Q_row_stride + k * head_dim + col + head_dim / 2) =
          Cell.mk .real (fastRopeOpaquePair M Q cos sin Q_row_stride cos_row_stride sin_row_stride
            seqlen head_dim BACKWARD_PASS initial row k col).2) := by
  intro jobs writes
  have hlen : jobs.length = (coords2D n_rows n_groups).length := by
    simp only [jobs, fastRopeJobs, List.length_map]
  have hcoord : ∀ i : Fin jobs.length,
      let p := (coords2D n_rows n_groups)[i.val]'(hlen ▸ i.isLt)
      p.1 < n_rows ∧ p.2 < n_groups := fun i =>
    mem_coords2D.mp (List.getElem_mem _)
  have hper : ∀ i : Fin jobs.length,
      let p := (coords2D n_rows n_groups)[i.val]'(hlen ▸ i.isLt)
      jobs[i].Safe bounds initial ∧
      ∃ f, jobs[i].run initial = some f ∧
        (∀ r o, ¬ writes i r o → f.mem r o = initial.mem r o) ∧
        (∀ k col, p.2 * 4 ≤ k → k < min (p.2 * 4 + 4) n_heads →
          col < head_dim / 2 → col < BLOCK_SIZE →
          f.mem Q (p.1 * Q_row_stride + k * head_dim + col) =
            Cell.mk .real (fastRopeOpaquePair M Q cos sin Q_row_stride cos_row_stride sin_row_stride
              seqlen head_dim BACKWARD_PASS initial p.1 k col).1 ∧
          f.mem Q (p.1 * Q_row_stride + k * head_dim + col + head_dim / 2) =
            Cell.mk .real (fastRopeOpaquePair M Q cos sin Q_row_stride cos_row_stride sin_row_stride
              seqlen head_dim BACKWARD_PASS initial p.1 k col).2) := by
    intro i
    have hi : i.val < (coords2D n_rows n_groups).length := hlen ▸ i.isLt
    let p := (coords2D n_rows n_groups)[i.val]'hi
    have hp : p.1 < n_rows ∧ p.2 < n_groups := hcoord i
    have hjob : jobs[i] = mkInvocation M
        (VeriTile.Bench.Repairs.FastRopeEmbedding.Kernels.rope Q cos sin
          Q_row_stride cos_row_stride sin_row_stride seqlen head_dim n_heads BLOCK_SIZE BACKWARD_PASS)
        (fun a => if a = 0 then p.1 else if a = 1 then p.2 else 0) :=
      List.getElem_map _
    rw [hjob]
    have h1 := fastRope_exec_one M bounds Q cos sin Q_row_stride cos_row_stride sin_row_stride
      seqlen head_dim n_heads BLOCK_SIZE BACKWARD_PASS hseq
      ((mkInvocation M
        (VeriTile.Bench.Repairs.FastRopeEmbedding.Kernels.rope Q cos sin
          Q_row_stride cos_row_stride sin_row_stride seqlen head_dim n_heads BLOCK_SIZE BACKWARD_PASS)
        (fun a => if a = 0 then p.1 else if a = 1 then p.2 else 0)).initial initial)
      (fun col hc hb => by
        simpa only [mkInvocation_initial_pids, ↓reduceIte] using
          hSinBounds (p.1 % seqlen) col (Nat.mod_lt _ hseq) hc hb)
      (fun col hc hb => by
        simpa only [mkInvocation_initial_pids, ↓reduceIte] using
          hCosBounds (p.1 % seqlen) col (Nat.mod_lt _ hseq) hc hb)
      (fun k col hk1 hk2 hc hb => by
        simp only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] at hk1 hk2 ⊢
        exact hQBounds p.1 k col hp.1 (Nat.lt_of_lt_of_le hk2 (Nat.min_le_right _ _)) hc hb)
    refine ⟨h1.1, ?_⟩
    obtain ⟨f, hf, hfr, hrb⟩ := h1.2
    refine ⟨f, hf, ?_, ?_⟩
    · intro r o hnot
      have hnot' : ¬ fastRopeProgramWrites Q Q_row_stride head_dim n_heads BLOCK_SIZE p.1 p.2 r o := hnot
      have := hfr r o (by simpa only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using hnot')
      simpa only [mkInvocation_initial_mem] using this
    · intro k col hk1 hk2 hc hb
      have := hrb k col
        (by simpa only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using hk1)
        (by simpa only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using hk2)
        hc hb
      simpa only [mkInvocation_initial_pids, mkInvocation_initial_mem, ↓reduceIte,
        show (1 : Nat) ≠ 0 by decide, fastRopeOpaquePair] using this
  let rows : Fin jobs.length → State α := fun i => Classical.choose (hper i).2
  have hrows_spec : ∀ i, jobs[i].run initial = some (rows i) ∧
      (∀ r o, ¬ writes i r o → (rows i).mem r o = initial.mem r o) ∧
      (∀ k col,
        let p := (coords2D n_rows n_groups)[i.val]'(hlen ▸ i.isLt)
        p.2 * 4 ≤ k → k < min (p.2 * 4 + 4) n_heads →
        col < head_dim / 2 → col < BLOCK_SIZE →
        (rows i).mem Q (p.1 * Q_row_stride + k * head_dim + col) =
          Cell.mk .real (fastRopeOpaquePair M Q cos sin Q_row_stride cos_row_stride sin_row_stride
            seqlen head_dim BACKWARD_PASS initial p.1 k col).1 ∧
        (rows i).mem Q (p.1 * Q_row_stride + k * head_dim + col + head_dim / 2) =
          Cell.mk .real (fastRopeOpaquePair M Q cos sin Q_row_stride cos_row_stride sin_row_stride
            seqlen head_dim BACKWARD_PASS initial p.1 k col).2) :=
    fun i => Classical.choose_spec (hper i).2
  have hdisj : ∀ i j : Fin jobs.length, ∀ r o, writes i r o → writes j r o → i = j := by
    intro i j r o hi hj
    dsimp only [writes, fastRopeGridWrites, fastRopeProgramWrites] at hi hj
    set p₁ := (coords2D n_rows n_groups)[i.val]'(hlen ▸ i.isLt)
    set p₂ := (coords2D n_rows n_groups)[j.val]'(hlen ▸ j.isLt)
    rcases hi with ⟨_, k₁, col₁, hk1a, hk1b, hc1, _, ho1⟩
    rcases hj with ⟨_, k₂, col₂, hk2a, hk2b, hc2, _, ho2⟩
    have hlt1 : k₁ * head_dim + col₁ + head_dim / 2 < Q_row_stride := by
      have hk : k₁ < n_heads := Nat.lt_of_lt_of_le hk1b (Nat.min_le_right _ _)
      have hhd : col₁ + head_dim / 2 < head_dim := by omega
      calc k₁ * head_dim + col₁ + head_dim / 2
          = k₁ * head_dim + (col₁ + head_dim / 2) := by omega
        _ < k₁ * head_dim + head_dim := Nat.add_lt_add_left hhd _
        _ = (k₁ + 1) * head_dim := by ring
        _ ≤ n_heads * head_dim := Nat.mul_le_mul_right head_dim hk
        _ ≤ Q_row_stride := hRowStride
    have hlt2 : k₂ * head_dim + col₂ + head_dim / 2 < Q_row_stride := by
      have hk : k₂ < n_heads := Nat.lt_of_lt_of_le hk2b (Nat.min_le_right _ _)
      have hhd : col₂ + head_dim / 2 < head_dim := by omega
      calc k₂ * head_dim + col₂ + head_dim / 2
          = k₂ * head_dim + (col₂ + head_dim / 2) := by omega
        _ < k₂ * head_dim + head_dim := Nat.add_lt_add_left hhd _
        _ = (k₂ + 1) * head_dim := by ring
        _ ≤ n_heads * head_dim := Nat.mul_le_mul_right head_dim hk
        _ ≤ Q_row_stride := hRowStride
    have hp1_eq : p₁.1 = p₂.1 := by
      have hbound : ∀ r₁ r₂ a₁ a₂, a₁ < Q_row_stride → a₂ < Q_row_stride →
          r₁ * Q_row_stride + a₁ = r₂ * Q_row_stride + a₂ → r₁ = r₂ := by
        intro r₁ r₂ a₁ a₂ ha₁ ha₂ hEq
        by_contra hne
        rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
        · have : (r₁ + 1) * Q_row_stride ≤ r₂ * Q_row_stride := Nat.mul_le_mul_right _ hlt
          nlinarith
        · have : (r₂ + 1) * Q_row_stride ≤ r₁ * Q_row_stride := Nat.mul_le_mul_right _ hgt
          nlinarith
      rcases ho1 with ho1 | ho1 <;> rcases ho2 with ho2 | ho2
      · exact hbound _ _ (k₁ * head_dim + col₁) (k₂ * head_dim + col₂) (by omega) (by omega) (by omega)
      · exact hbound _ _ (k₁ * head_dim + col₁) (k₂ * head_dim + col₂ + head_dim / 2) (by omega) hlt2 (by omega)
      · exact hbound _ _ (k₁ * head_dim + col₁ + head_dim / 2) (k₂ * head_dim + col₂) hlt1 (by omega) (by omega)
      · exact hbound _ _ (k₁ * head_dim + col₁ + head_dim / 2) (k₂ * head_dim + col₂ + head_dim / 2) hlt1 hlt2 (by omega)
    have hk_eq : k₁ = k₂ := by
      have hbound : ∀ a₁ a₂ b₁ b₂, b₁ < head_dim → b₂ < head_dim →
          a₁ * head_dim + b₁ = a₂ * head_dim + b₂ → a₁ = a₂ := by
        intro a₁ a₂ b₁ b₂ hb₁ hb₂ hEq
        by_contra hne
        rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
        · have : (a₁ + 1) * head_dim ≤ a₂ * head_dim := Nat.mul_le_mul_right _ hlt
          nlinarith
        · have : (a₂ + 1) * head_dim ≤ a₁ * head_dim := Nat.mul_le_mul_right _ hgt
          nlinarith
      rcases ho1 with ho1 | ho1 <;> rcases ho2 with ho2 | ho2
      · exact hbound k₁ k₂ col₁ col₂ (by omega) (by omega) (by rw [hp1_eq] at ho1; omega)
      · exact hbound k₁ k₂ col₁ (col₂ + head_dim / 2) (by omega) (by omega) (by rw [hp1_eq] at ho1; omega)
      · exact hbound k₁ k₂ (col₁ + head_dim / 2) col₂ (by omega) (by omega) (by rw [hp1_eq] at ho1; omega)
      · exact hbound k₁ k₂ (col₁ + head_dim / 2) (col₂ + head_dim / 2) (by omega) (by omega) (by rw [hp1_eq] at ho1; omega)
    have hp2_eq : p₁.2 = p₂.2 := by
      have h1 : k₁ < p₁.2 * 4 + 4 := Nat.lt_of_lt_of_le hk1b (Nat.min_le_left _ _)
      have h2 : k₂ < p₂.2 * 4 + 4 := Nat.lt_of_lt_of_le hk2b (Nat.min_le_left _ _)
      omega
    have hp_eq : p₁ = p₂ := Prod.ext hp1_eq hp2_eq
    have hval : i.val = j.val :=
      (List.Nodup.getElem_inj_iff (coords2D_nodup n_rows n_groups)).mp hp_eq
    exact Fin.ext hval
  let ordRun := OrdinaryRun.of_rows jobs writes initial rows
    (fun i => (hrows_spec i).1) (fun i r o h => (hrows_spec i).2.1 r o h) hdisj
  refine ⟨fun i => (hper i).1, OrdinaryRun.merge writes initial rows, ⟨ordRun⟩, ordRun.frame, ?_⟩
  intro row k col hrow hk hgrp hcol hblk
  have hmem : (row, k / 4) ∈ coords2D n_rows n_groups := mem_coords2D.mpr ⟨hrow, hgrp⟩
  obtain ⟨idx, hidx_lt, hidx_eq⟩ := List.mem_iff_getElem.mp hmem
  let i : Fin jobs.length := ⟨idx, hlen.symm ▸ hidx_lt⟩
  have hk_lo : (k / 4) * 4 ≤ k := by omega
  have hk_hi : k < min ((k / 4) * 4 + 4) n_heads := by omega
  have hw1 : writes i Q (row * Q_row_stride + k * head_dim + col) := by
    refine ⟨rfl, k, col, ?_, ?_, hcol, hblk, Or.inl ?_⟩
    · simp only [i, hidx_eq]; exact hk_lo
    · simp only [i, hidx_eq]; exact hk_hi
    · simp only [i, hidx_eq]
  have hw2 : writes i Q (row * Q_row_stride + k * head_dim + col + head_dim / 2) := by
    refine ⟨rfl, k, col, ?_, ?_, hcol, hblk, Or.inr ?_⟩
    · simp only [i, hidx_eq]; exact hk_lo
    · simp only [i, hidx_eq]; exact hk_hi
    · simp only [i, hidx_eq]
  have hrb := (hrows_spec i).2.2 k col
    (by simp only [i, hidx_eq]; exact hk_lo)
    (by simp only [i, hidx_eq]; exact hk_hi) hcol hblk
  simp only [i, hidx_eq] at hrb
  exact ⟨(ordRun.readback i Q _ hw1).trans hrb.1, (ordRun.readback i Q _ hw2).trans hrb.2⟩

/-- **Row 1 concrete zero-binder witness (`fast_rope_embedding`):**
2 rows, 4 heads (1 group), `head_dim = 4`, `BLOCK_SIZE = 2`, forward pass. -/
theorem fastRopeEmbedding_witness :
    let jobs := fastRopeJobs unitAlg "Q" "cos" "sin" 16 4 4 2 4 4 2 Bool.false 2 1
    let writes := fastRopeGridWrites unitAlg "Q" "cos" "sin" 16 4 4 2 4 4 2 Bool.false 2 1
    (∀ i : Fin jobs.length, jobs[i].Safe (fun _ => 64) (unitState)) ∧
    ∃ final, Nonempty (OrdinaryRun jobs writes (unitState) final) ∧
      (∀ r o, (∀ i : Fin jobs.length, ¬ writes i r o) → final.mem r o = (unitState).mem r o) := by
  have h := fastRopeEmbedding_structural unitAlg (fun _ => 64) "Q" "cos" "sin"
    16 4 4 2 4 4 2 Bool.false 2 1 (by omega) (by omega)
    (fun r col hr hc hb => by dsimp only; omega)
    (fun r col hr hc hb => by dsimp only; omega)
    (fun row k col hrow hk hc hb => by dsimp only; omega)
    (unitState)
  exact ⟨h.1, let ⟨final, hrun, hfr, _⟩ := h.2; ⟨final, hrun, hfr⟩⟩

/-! ## Section 3: Row 5 — `rope_embedding` -/

/-- Active write footprint of one `rope_embedding` program `(row, grp)` with configurable `ROPE_GROUP_SIZE`. -/
def ropeEmbeddingProgramWrites (Q : RegionName)
    (Q_row_stride head_dim n_heads BLOCK_SIZE ROPE_GROUP_SIZE : Nat) (row grp : Nat)
    (r : RegionName) (o : Nat) : Prop :=
  r = Q ∧ ∃ k col,
    grp * ROPE_GROUP_SIZE ≤ k ∧ k < min (grp * ROPE_GROUP_SIZE + ROPE_GROUP_SIZE) n_heads ∧
    col < head_dim / 2 ∧ col < BLOCK_SIZE ∧
    (o = row * Q_row_stride + k * head_dim + col ∨
     o = row * Q_row_stride + k * head_dim + col + head_dim / 2)

private theorem ropeEmbedding_exec_one {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat)
    (Q cos sin : RegionName)
    (Q_row_stride cos_row_stride sin_row_stride seqlen head_dim n_heads BLOCK_SIZE : Nat)
    (BACKWARD_PASS : Bool) (ROPE_GROUP_SIZE : Nat) (hseq : 0 < seqlen)
    (s : State α)
    (hSinBounds : ∀ col, col < head_dim / 2 → col < BLOCK_SIZE →
      (s.pids 0 % seqlen) * sin_row_stride + col < bounds sin)
    (hCosBounds : ∀ col, col < head_dim / 2 → col < BLOCK_SIZE →
      (s.pids 0 % seqlen) * cos_row_stride + col < bounds cos)
    (hQBounds : ∀ k col, s.pids 1 * ROPE_GROUP_SIZE ≤ k →
      k < min (s.pids 1 * ROPE_GROUP_SIZE + ROPE_GROUP_SIZE) n_heads →
      col < head_dim / 2 → col < BLOCK_SIZE →
      s.pids 0 * Q_row_stride + k * head_dim + col + head_dim / 2 < bounds Q) :
    TraceSafe M bounds
      (VeriTile.Bench.Repairs.RopeEmbedding.Kernels.ropeKernel Q cos sin
        Q_row_stride cos_row_stride sin_row_stride seqlen head_dim n_heads BLOCK_SIZE
        BACKWARD_PASS ROPE_GROUP_SIZE) s ∧
    ∃ f, exec M
      (VeriTile.Bench.Repairs.RopeEmbedding.Kernels.ropeKernel Q cos sin
        Q_row_stride cos_row_stride sin_row_stride seqlen head_dim n_heads BLOCK_SIZE
        BACKWARD_PASS ROPE_GROUP_SIZE) s = some f ∧
      (∀ r o, ¬ ropeEmbeddingProgramWrites Q Q_row_stride head_dim n_heads BLOCK_SIZE
        ROPE_GROUP_SIZE (s.pids 0) (s.pids 1) r o → f.mem r o = s.mem r o) ∧
      (∀ k col, s.pids 1 * ROPE_GROUP_SIZE ≤ k →
        k < min (s.pids 1 * ROPE_GROUP_SIZE + ROPE_GROUP_SIZE) n_heads →
        col < head_dim / 2 → col < BLOCK_SIZE →
        f.mem Q (s.pids 0 * Q_row_stride + k * head_dim + col) =
          Cell.mk .real (fastRopeOpaquePair M Q cos sin Q_row_stride cos_row_stride sin_row_stride
            seqlen head_dim BACKWARD_PASS s (s.pids 0) k col).1 ∧
        f.mem Q (s.pids 0 * Q_row_stride + k * head_dim + col + head_dim / 2) =
          Cell.mk .real (fastRopeOpaquePair M Q cos sin Q_row_stride cos_row_stride sin_row_stride
            seqlen head_dim BACKWARD_PASS s (s.pids 0) k col).2) := by
  unfold TraceSafe exec
  unfold VeriTile.Bench.Repairs.RopeEmbedding.Kernels.ropeKernel
  dsimp only [ComputeKernel.surfaceBody]
  have hseqNe : seqlen ≠ 0 := Nat.ne_of_gt hseq
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp]
  · rfl
  intro v_row hv_row
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp]
  · rfl
  intro v_ghp hv_ghp
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp]
  · rfl
  intro v_col hv_col
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, and_self]
  · simp only [evalExpr, evalOp, bop, integralFloorDiv, Bind.bind, Option.bind_some, Pure.pure]; rfl
  intro v_half hv_half
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, and_self]
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name,
      bop, numericLt, natLt, Broadcast.leftIndex, Broadcast.rightIndex,
      Bind.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_mask hv_mask
  have hv_row' : v_row PUnit.unit = s.pids 0 := by rw [hv_row]
  have hv_ghp' : v_ghp PUnit.unit = s.pids 1 := by rw [hv_ghp]; rfl
  have hv_col' : ∀ i : TileIndex [BLOCK_SIZE], v_col i = i.1.val := fun i => by rw [hv_col]
  have hv_half' : v_half PUnit.unit = head_dim / 2 := by rw [hv_half]; rfl
  have hv_mask' : ∀ i : TileIndex [BLOCK_SIZE], v_mask i = decide (i.1.val < head_dim / 2) := by
    intro i; rw [hv_mask]; simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_col', hv_half']
  -- sin1
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeCompute]
    refine safeOp_load_region_maskOther M (some .fp32) bounds _
      (by simp only [Safety.safeOp, and_self]) (by simp only [Safety.safeOp]) (by simp only [Safety.safeOp])
      (offsets := fun i : TileIndex [BLOCK_SIZE] => (s.pids 0 % seqlen) * sin_row_stride + head_dim / 2 * 0 + i.1.val)
      (active := v_mask) ?_ ?_ ?_
    · simp only [evalOp, State.setReg_same, State.setReg_ne_name,
        bop, numeric, integralMod, numericEq, Broadcast.leftIndex, Broadcast.rightIndex,
        Bind.bind, Option.bind_some, Pure.pure,
        List.all_eq_true, TileShape.mem_allIndices, decide_eq_true_eq, decide_false,
        String.reduceEq, not_false_eq_true, ne_eq, hseqNe, Bool.not_false,
        implies_true, forall_const, ↓reduceIte]
      congr 1; funext i
      simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_row', hv_half', hv_col']
    · simp only [evalOp, State.setReg_same]
    · intro i hi
      rw [hv_mask', decide_eq_true_eq] at hi
      simpa only [Region.cast, Nat.mul_zero, Nat.add_zero] using hSinBounds i.1.val hi i.1.isLt
  · simp only [evalExpr, evalComputeOp, evalOp, State.setReg_same, State.setReg_ne_name, State.setReg_mem,
      bop, numeric, integralMod, numericEq, Broadcast.leftIndex, Broadcast.rightIndex,
      Bind.bind, Option.bind_some, Pure.pure, Option.map_some,
      List.all_eq_true, TileShape.mem_allIndices, decide_eq_true_eq,
      String.reduceEq, not_false_eq_true, ne_eq, hseqNe, Bool.not_false, forall_const, ↓reduceIte]
    rfl
  intro v_sin0 hv_sin0
  -- cos1
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeCompute]
    refine safeOp_load_region_maskOther M (some .fp32) bounds _
      (by simp only [Safety.safeOp, and_self]) (by simp only [Safety.safeOp]) (by simp only [Safety.safeOp])
      (offsets := fun i : TileIndex [BLOCK_SIZE] => (s.pids 0 % seqlen) * cos_row_stride + head_dim / 2 * 0 + i.1.val)
      (active := v_mask) ?_ ?_ ?_
    · simp only [evalOp, State.setReg_same, State.setReg_ne_name,
        bop, numeric, integralMod, numericEq, Broadcast.leftIndex, Broadcast.rightIndex,
        Bind.bind, Option.bind_some, Pure.pure,
        List.all_eq_true, TileShape.mem_allIndices, decide_eq_true_eq, decide_false,
        String.reduceEq, not_false_eq_true, ne_eq, hseqNe, Bool.not_false,
        implies_true, forall_const, ↓reduceIte]
      congr 1; funext i
      simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_row', hv_half', hv_col']
    · simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]
    · intro i hi
      rw [hv_mask', decide_eq_true_eq] at hi
      simpa only [Region.cast, Nat.mul_zero, Nat.add_zero] using hCosBounds i.1.val hi i.1.isLt
  · simp only [evalExpr, evalComputeOp, evalOp, State.setReg_same, State.setReg_ne_name, State.setReg_mem,
      bop, numeric, integralMod, numericEq, Broadcast.leftIndex, Broadcast.rightIndex,
      Bind.bind, Option.bind_some, Pure.pure, Option.map_some,
      List.all_eq_true, TileShape.mem_allIndices, decide_eq_true_eq,
      String.reduceEq, not_false_eq_true, ne_eq, hseqNe, Bool.not_false, forall_const, ↓reduceIte]
    rfl
  intro v_cos hv_cos
  have hv_sin0_act : ∀ i : TileIndex [BLOCK_SIZE], i.1.val < head_dim / 2 →
      v_sin0 i = M.fp32Load ((s.mem sin ((s.pids 0 % seqlen) * sin_row_stride + head_dim / 2 * 0 + i.1.val)).read .real) := by
    intro i hi; rw [hv_sin0]
    simp only [hv_mask' i, decide_eq_true hi, ↓reduceIte, bop, Broadcast.leftIndex, Broadcast.rightIndex,
      hv_row', hv_half', hv_col', Region.cast]
  have hv_cos_act : ∀ i : TileIndex [BLOCK_SIZE], i.1.val < head_dim / 2 →
      v_cos i = M.fp32Load ((s.mem cos ((s.pids 0 % seqlen) * cos_row_stride + head_dim / 2 * 0 + i.1.val)).read .real) := by
    intro i hi; rw [hv_cos]
    simp only [hv_mask' i, decide_eq_true hi, ↓reduceIte, bop, Broadcast.leftIndex, Broadcast.rightIndex,
      hv_row', hv_half', hv_col', Region.cast]
  suffices hPostIf : ∀ (s1 : State α) (v_sin : Values α .real [BLOCK_SIZE]),
      s1.mem = s.mem → s1.pids = s.pids →
      s1.regs .nat [] "row_position" = some v_row →
      s1.regs .nat [] "group_head_position" = some v_ghp →
      s1.regs .nat [BLOCK_SIZE] "col_offsets" = some v_col →
      s1.regs .nat [] "half_head_dim" = some v_half →
      s1.regs .bool [BLOCK_SIZE] "mask" = some v_mask →
      s1.regs .real [BLOCK_SIZE] "sin1" = some v_sin →
      s1.regs .real [BLOCK_SIZE] "cos1" = some v_cos →
      (∀ i : TileIndex [BLOCK_SIZE], i.1.val < head_dim / 2 →
        v_sin i = if BACKWARD_PASS then M.unary (some .fp32) (.neg .real) (v_sin0 i) else v_sin0 i) →
      Safety.traceSafeList M bounds _ s1 ∧ ∃ f, run M _ s1 = some f ∧
        (∀ r o, ¬ ropeEmbeddingProgramWrites Q Q_row_stride head_dim n_heads BLOCK_SIZE
          ROPE_GROUP_SIZE (s.pids 0) (s.pids 1) r o → f.mem r o = s.mem r o) ∧
        (∀ k col, s.pids 1 * ROPE_GROUP_SIZE ≤ k →
          k < min (s.pids 1 * ROPE_GROUP_SIZE + ROPE_GROUP_SIZE) n_heads →
          col < head_dim / 2 → col < BLOCK_SIZE →
          f.mem Q (s.pids 0 * Q_row_stride + k * head_dim + col) =
            Cell.mk .real (fastRopeOpaquePair M Q cos sin Q_row_stride cos_row_stride sin_row_stride
              seqlen head_dim BACKWARD_PASS s (s.pids 0) k col).1 ∧
          f.mem Q (s.pids 0 * Q_row_stride + k * head_dim + col + head_dim / 2) =
            Cell.mk .real (fastRopeOpaquePair M Q cos sin Q_row_stride cos_row_stride sin_row_stride
              seqlen head_dim BACKWARD_PASS s (s.pids 0) k col).2) by
    apply both_run_cons_ifThen M bounds (c := BACKWARD_PASS)
    · simp only [Safety.safeOp]
    · rfl
    · cases BACKWARD_PASS with
      | «false» =>
        simp only [Bool.false_eq_true, ↓reduceIte]
        exact hPostIf _ v_sin0 rfl rfl (by simp [State.setReg_ne_name])
          (by simp [State.setReg_ne_name]) (by simp [State.setReg_ne_name])
          (by simp [State.setReg_ne_name]) (by simp [State.setReg_ne_name])
          (by simp [State.setReg_ne_name]) (by simp [State.setReg_same])
          (fun _ _ => rfl)
      | «true» =>
        simp only [↓reduceIte]
        set sPre := ((((((s.setReg "row_position" .nat [] v_row).setReg
          "group_head_position" .nat [] v_ghp).setReg "col_offsets" .nat [BLOCK_SIZE] v_col).setReg
          "half_head_dim" .nat [] v_half).setReg "mask" .bool [BLOCK_SIZE] v_mask).setReg
          "sin1" .real [BLOCK_SIZE] v_sin0).setReg "cos1" .real [BLOCK_SIZE] v_cos
        have hNegSafe : Safety.traceSafeList M bounds
            [.assign .real [BLOCK_SIZE] "sin1" (.compute (.alg .fp32 (.negFloat .real (.ref .real [BLOCK_SIZE] "sin1"))))]
            sPre := by
          apply Safety.traceSafeList_cons_of_step
          · rw [Safety.stepSafe_unfold]; simp only [Safety.safeExpr, Safety.safeCompute]
            rw [Safety.safeOp_unfold]; exact safeOp_ref ..
          · simp only [sPre, step, evalExpr, evalComputeOp, evalOp, State.setReg_same, State.setReg_ne_name,
              FloatDType.toTileDType, ofFloat, toFloat, Bind.bind, Option.bind_some, Pure.pure,
              String.reduceEq, not_false_eq_true, ne_eq]; rfl
          · exact Safety.traceSafeList_nil M bounds _
        refine ⟨hNegSafe, sPre.setReg "sin1" .real [BLOCK_SIZE] (fun i => M.unary (some .fp32) (.neg .real) (v_sin0 i)), ?_, ?_⟩
        · simp only [sPre, run, step, evalExpr, evalComputeOp, evalOp, State.setReg_same, State.setReg_ne_name,
            FloatDType.toTileDType, ofFloat, toFloat, Bind.bind, Option.bind_some, Pure.pure,
            String.reduceEq, not_false_eq_true, ne_eq, id_eq]
        · exact hPostIf _ (fun i => M.unary (some .fp32) (.neg .real) (v_sin0 i)) rfl rfl
            (by simp [sPre, State.setReg_ne_name]) (by simp [sPre, State.setReg_ne_name])
            (by simp [sPre, State.setReg_ne_name]) (by simp [sPre, State.setReg_ne_name])
            (by simp [sPre, State.setReg_ne_name]) (by simp [State.setReg_same])
            (by simp [sPre, State.setReg_ne_name, State.setReg_same])
            (fun _ _ => rfl)
  intro s1 v_sin hs1_mem hs1_pids hr_row hr_ghp hr_col hr_half hr_mask hr_sin hr_cos hv_sin_act
  -- head_start
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeOp, and_self]
  · simp only [evalExpr, evalOp, hr_ghp, bop, numeric, Broadcast.leftIndex, Broadcast.rightIndex,
      Bind.bind, Option.bind_some, Pure.pure]; rfl
  intro v_hstart hv_hstart
  have hv_hstart' : v_hstart PUnit.unit = s.pids 1 * ROPE_GROUP_SIZE := by
    rw [hv_hstart]; simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_ghp']
  -- head_end
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeOp, and_self]
  · simp only [evalExpr, evalOp, State.setReg_same,
      bop, numeric, numericLt, natLt, Broadcast.leftIndex, Broadcast.rightIndex,
      Bind.bind, Option.bind_some, Pure.pure]; rfl
  intro v_hend hv_hend
  have hv_hend' : v_hend PUnit.unit = min (s.pids 1 * ROPE_GROUP_SIZE + ROPE_GROUP_SIZE) n_heads := by
    rw [hv_hend]
    simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_hstart', decide_eq_true_eq, Nat.min_def]
    by_cases hlt : s.pids 1 * ROPE_GROUP_SIZE + ROPE_GROUP_SIZE < n_heads
    · simp only [hlt, ↓reduceIte, Nat.le_of_lt hlt]
    · by_cases hle : s.pids 1 * ROPE_GROUP_SIZE + ROPE_GROUP_SIZE ≤ n_heads
      · have hEq : s.pids 1 * ROPE_GROUP_SIZE + ROPE_GROUP_SIZE = n_heads := by omega
        simp only [hEq, lt_irrefl, le_refl, ↓reduceIte]
      · simp only [hlt, hle, ↓reduceIte]
  -- Loop invariant
  let Inv : Nat → State α → Prop := fun cur t =>
    s.pids 1 * ROPE_GROUP_SIZE ≤ cur ∧
    t.pids = s.pids ∧
    t.regs .nat [] "row_position" = some v_row ∧
    t.regs .nat [BLOCK_SIZE] "col_offsets" = some v_col ∧
    t.regs .nat [] "half_head_dim" = some v_half ∧
    t.regs .bool [BLOCK_SIZE] "mask" = some v_mask ∧
    t.regs .real [BLOCK_SIZE] "sin1" = some v_sin ∧
    t.regs .real [BLOCK_SIZE] "cos1" = some v_cos ∧
    (∀ r o, (r ≠ Q ∨ ∀ k' col, s.pids 1 * ROPE_GROUP_SIZE ≤ k' → k' < cur → col < head_dim / 2 → col < BLOCK_SIZE →
      o ≠ s.pids 0 * Q_row_stride + k' * head_dim + col ∧
      o ≠ s.pids 0 * Q_row_stride + k' * head_dim + col + head_dim / 2) →
      t.mem r o = s.mem r o) ∧
    (∀ k' col, s.pids 1 * ROPE_GROUP_SIZE ≤ k' → k' < cur → col < head_dim / 2 → col < BLOCK_SIZE →
      t.mem Q (s.pids 0 * Q_row_stride + k' * head_dim + col) =
        Cell.mk .real (fastRopeOpaquePair M Q cos sin Q_row_stride cos_row_stride sin_row_stride
          seqlen head_dim BACKWARD_PASS s (s.pids 0) k' col).1 ∧
      t.mem Q (s.pids 0 * Q_row_stride + k' * head_dim + col + head_dim / 2) =
        Cell.mk .real (fastRopeOpaquePair M Q cos sin Q_row_stride cos_row_stride sin_row_stride
          seqlen head_dim BACKWARD_PASS s (s.pids 0) k' col).2)
  apply both_run_forRangeDyn_one M bounds
    (a := s.pids 1 * ROPE_GROUP_SIZE) (b := min (s.pids 1 * ROPE_GROUP_SIZE + ROPE_GROUP_SIZE) n_heads) (Inv := Inv)
  · simp only [Safety.safeOp]
  · simp only [Safety.safeOp]
  · simp only [Safety.safeOp]
  · simp only [evalOp, State.setReg_ne_name, State.setReg_same, String.reduceEq, not_false_eq_true, ne_eq]
    exact congrArg some (funext fun _ => hv_hstart')
  · simp only [evalOp, State.setReg_same]
    exact congrArg some (funext fun _ => hv_hend')
  · rfl
  · refine ⟨le_refl _, hs1_pids, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · simp only [State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, hr_row]
    · simp only [State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, hr_col]
    · simp only [State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, hr_half]
    · simp only [State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, hr_mask]
    · simp only [State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, hr_sin]
    · simp only [State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, hr_cos]
    · intro r o _; exact congrFun (congrFun hs1_mem r) o
    · intro k' _ hk1 hk2; omega
  · intro q hq t ht
    rcases ht with ⟨hq_ge, ht_pids, ht_row, ht_col, ht_half, ht_mask, ht_sin, ht_cos, ht_frame, ht_read⟩
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeOp, and_self]
    · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, ht_row, ht_col,
        bop, numeric, Broadcast.leftIndex, Broadcast.rightIndex,
        Bind.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_oq1 hv_oq1
    have hv_oq1' : ∀ i : TileIndex [BLOCK_SIZE], v_oq1 i = s.pids 0 * Q_row_stride + q * head_dim + i.1.val := by
      intro i; rw [hv_oq1]; simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_row', hv_col']
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeOp, and_self]
    · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, ht_row, ht_col, ht_half,
        bop, numeric, Broadcast.leftIndex, Broadcast.rightIndex,
        Bind.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_oq2 hv_oq2
    have hv_oq2' : ∀ i : TileIndex [BLOCK_SIZE], v_oq2 i = s.pids 0 * Q_row_stride + q * head_dim + i.1.val + head_dim / 2 := by
      intro i; rw [hv_oq2]; simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_row', hv_col', hv_half']
    have ht_mem_oq : ∀ delta, (∀ col, col < head_dim / 2 → col < BLOCK_SIZE →
        t.mem Q (s.pids 0 * Q_row_stride + q * head_dim + col + delta) =
        s.mem Q (s.pids 0 * Q_row_stride + q * head_dim + col + delta)) := by
      intro delta col hcol hblk
      apply ht_frame Q _
      right; intro k' col' _ hk' hcol' _
      have hlt : k' * head_dim + col' + head_dim / 2 < q * head_dim := by
        have hhd : col' + head_dim / 2 < head_dim := by omega
        calc k' * head_dim + col' + head_dim / 2
            = k' * head_dim + (col' + head_dim / 2) := by omega
          _ < k' * head_dim + head_dim := Nat.add_lt_add_left hhd _
          _ = (k' + 1) * head_dim := by ring
          _ ≤ q * head_dim := Nat.mul_le_mul_right head_dim hk'
      omega
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute]
      refine safeOp_load_region_maskOther M (some .fp32) bounds _
        (by simp only [Safety.safeOp]) (by simp only [Safety.safeOp]) (by simp only [Safety.safeOp])
        (offsets := v_oq1) (active := v_mask) ?_ ?_ ?_
      · simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]
      · simp only [evalOp, State.setReg_ne_name, ht_mask, String.reduceEq, not_false_eq_true, ne_eq]
      · intro i hi; rw [hv_mask', decide_eq_true_eq] at hi; rw [hv_oq1', region_cast_same]
        exact Nat.lt_of_le_of_lt (Nat.le_add_right _ _) (hQBounds q i.1.val hq_ge hq hi i.1.isLt)
    · simp only [evalExpr, evalComputeOp, evalOp, State.setReg_same, State.setReg_ne_name, State.setReg_mem, ht_mask,
        Bind.bind, Option.bind_some, Pure.pure, Option.map_some,
        String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_l0 hv_l0
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute]; exact (safeOp_castFloat ..).mpr (safeOp_ref ..)
    · simp only [evalExpr, evalComputeOp, evalOp, State.setReg_same, FloatDType.toTileDType,
        ofFloat, toFloat, Bind.bind, Option.bind_some, Pure.pure]; rfl
    intro v_q1 hv_q1
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute]
      refine safeOp_load_region_maskOther M (some .fp32) bounds _
        (by simp only [Safety.safeOp]) (by simp only [Safety.safeOp]) (by simp only [Safety.safeOp])
        (offsets := v_oq2) (active := v_mask) ?_ ?_ ?_
      · simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]
      · simp only [evalOp, State.setReg_ne_name, ht_mask, String.reduceEq, not_false_eq_true, ne_eq]
      · intro i hi; rw [hv_mask', decide_eq_true_eq] at hi; rw [hv_oq2', region_cast_same]
        exact hQBounds q i.1.val hq_ge hq hi i.1.isLt
    · simp only [evalExpr, evalComputeOp, evalOp, State.setReg_same, State.setReg_ne_name, State.setReg_mem, ht_mask,
        Bind.bind, Option.bind_some, Pure.pure, Option.map_some,
        String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_l1 hv_l1
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute]; exact (safeOp_castFloat ..).mpr (safeOp_ref ..)
    · simp only [evalExpr, evalComputeOp, evalOp, State.setReg_same, FloatDType.toTileDType,
        ofFloat, toFloat, Bind.bind, Option.bind_some, Pure.pure]; rfl
    intro v_q2 hv_q2
    have hv_q1_act : ∀ i : TileIndex [BLOCK_SIZE], i.1.val < head_dim / 2 →
        v_q1 i = M.cast (some .fp32) .real .real
          (M.fp32Load ((s.mem Q (s.pids 0 * Q_row_stride + q * head_dim + i.1.val)).read .real)) := by
      intro i hi; rw [hv_q1, hv_l0]
      have hm := ht_mem_oq 0 i.1.val hi i.1.isLt; simp only [Nat.add_zero] at hm
      simp only [hv_mask' i, decide_eq_true hi, ↓reduceIte, hv_oq1', region_cast_same, hm, id_eq]
    have hv_q2_act : ∀ i : TileIndex [BLOCK_SIZE], i.1.val < head_dim / 2 →
        v_q2 i = M.cast (some .fp32) .real .real
          (M.fp32Load ((s.mem Q (s.pids 0 * Q_row_stride + q * head_dim + i.1.val + head_dim / 2)).read .real)) := by
      intro i hi; rw [hv_q2, hv_l1]
      simp only [hv_mask' i, decide_eq_true hi, ↓reduceIte, hv_oq2', region_cast_same,
        ht_mem_oq (head_dim / 2) i.1.val hi i.1.isLt, id_eq]
    apply both_run_cons_store_mem M bounds
    · refine stepSafe_store_region_mask M bounds _
        (by simp only [Safety.safeOp])
        (by simp only [Safety.safeExpr, Safety.safeCompute, Safety.safeOp, ComputeDType.eraseDType, and_self])
        (by simp only [Safety.safeOp])
        (offsets := v_oq1) (active := v_mask) ?_ ?_ ?_
      · simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]
      · simp only [evalOp, State.setReg_ne_name, ht_mask, String.reduceEq, not_false_eq_true, ne_eq]
      · intro i hi; rw [hv_mask', decide_eq_true_eq] at hi; rw [hv_oq1', region_cast_same]
        exact Nat.lt_of_le_of_lt (Nat.le_add_right _ _) (hQBounds q i.1.val hq_ge hq hi i.1.isLt)
    · simp only [step, evalExpr, evalComputeOp, evalOp, store, ComputeDType.eraseDType,
        State.setReg_same, State.setReg_ne_name, State.setReg_mem, ht_mask, ht_cos, ht_sin,
        bop, numeric, Broadcast.leftIndex, Broadcast.rightIndex,
        Bind.bind, Option.bind_some, Pure.pure, Option.map_some,
        String.reduceEq, not_false_eq_true, ne_eq, fold_write_state]
      rfl
    intro m1 hm1
    apply both_run_cons_store_mem M bounds
    · refine stepSafe_store_region_mask M bounds _
        (by simp only [Safety.safeOp])
        (by simp only [Safety.safeExpr, Safety.safeCompute, Safety.safeOp, ComputeDType.eraseDType, and_self])
        (by simp only [Safety.safeOp])
        (offsets := v_oq2) (active := v_mask) ?_ ?_ ?_
      · simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]
      · simp only [evalOp, State.setReg_ne_name, ht_mask, String.reduceEq, not_false_eq_true, ne_eq]
      · intro i hi; rw [hv_mask', decide_eq_true_eq] at hi; rw [hv_oq2', region_cast_same]
        exact hQBounds q i.1.val hq_ge hq hi i.1.isLt
    · simp only [step, evalExpr, evalComputeOp, evalOp, store, ComputeDType.eraseDType,
        State.setReg_same, State.setReg_ne_name, State.setReg_mem, ht_mask, ht_cos, ht_sin,
        bop, numeric, Broadcast.leftIndex, Broadcast.rightIndex,
        Bind.bind, Option.bind_some, Pure.pure, Option.map_some,
        String.reduceEq, not_false_eq_true, ne_eq, fold_write_state]
      rfl
    intro m2 hm2
    apply both_run_nil M bounds
    refine ⟨by omega, ht_pids, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · simp only [State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, ht_row]
    · simp only [State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, ht_col]
    · simp only [State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, ht_half]
    · simp only [State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, ht_mask]
    · simp only [State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, ht_sin]
    · simp only [State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, ht_cos]
    · intro r o hmiss
      dsimp only; rw [hm2, memFold_frame]
      · rw [hm1, memFold_frame]
        · apply ht_frame r o
          rcases hmiss with hr | ho
          · exact Or.inl hr
          · exact Or.inr (fun k' col hk1 hk2 hc hb => ho k' col hk1 (by omega) hc hb)
        · intro i _ ha; rw [hv_mask', decide_eq_true_eq] at ha
          rcases hmiss with hr | ho
          · exact Or.inl hr
          · exact Or.inr (by rw [hv_oq1']; exact (ho q i.1.val hq_ge (by omega) ha i.1.isLt).1)
      · intro i _ ha; rw [hv_mask', decide_eq_true_eq] at ha
        rcases hmiss with hr | ho
        · exact Or.inl hr
        · exact Or.inr (by rw [hv_oq2']; exact (ho q i.1.val hq_ge (by omega) ha i.1.isLt).2)
    · intro k' col hk1 hk2 hcol hblk
      by_cases hkEq : k' = q
      · subst hkEq
        let idx : TileIndex [BLOCK_SIZE] := (⟨col, hblk⟩, PUnit.unit)
        have hact : v_mask idx = Bool.true := by rw [hv_mask', decide_eq_true_eq]; exact hcol
        constructor
        · dsimp only; rw [hm2, memFold_frame]
          · rw [hm1]
            have hrb := memFold_readback_tile v_mask (fun i => (Region.cast Q, v_oq1 i))
              (fun i => Cell.mk .real (M.binary (some .fp32) .real .sub
                (M.binary (some .fp32) .real .mul (v_q1 (i.1, PUnit.unit)) (v_cos (i.1, PUnit.unit)))
                (M.binary (some .fp32) .real .mul (v_q2 (i.1, PUnit.unit)) (v_sin (i.1, PUnit.unit)))))
              t.mem idx hact (fun j _ hEq => by
                have h2 := congrArg Prod.snd hEq; dsimp only at h2
                rw [hv_oq1', hv_oq1'] at h2; exact Prod.ext (Fin.ext (by omega)) rfl)
            simp only [region_cast_same, hv_oq1' idx, idx] at hrb ⊢
            rw [hrb]; congr 1
            simp only [fastRopeOpaquePair, hv_q1_act idx hcol, hv_q2_act idx hcol,
              hv_cos_act idx hcol, hv_sin_act idx hcol, hv_sin0_act idx hcol, idx]
          · intro j _ haj; rw [hv_mask', decide_eq_true_eq] at haj; right; rw [hv_oq2']; omega
        · dsimp only; rw [hm2]
          have hrb := memFold_readback_tile v_mask (fun i => (Region.cast Q, v_oq2 i))
            (fun i => Cell.mk .real (M.binary (some .fp32) .real .add
              (M.binary (some .fp32) .real .mul (v_q2 (i.1, PUnit.unit)) (v_cos (i.1, PUnit.unit)))
              (M.binary (some .fp32) .real .mul (v_q1 (i.1, PUnit.unit)) (v_sin (i.1, PUnit.unit)))))
            m1 idx hact (fun j _ hEq => by
              have h2 := congrArg Prod.snd hEq; dsimp only at h2
              rw [hv_oq2', hv_oq2'] at h2; exact Prod.ext (Fin.ext (by omega)) rfl)
          simp only [region_cast_same, hv_oq2' idx, idx] at hrb ⊢
          rw [hrb]; congr 1
          simp only [fastRopeOpaquePair, hv_q1_act idx hcol, hv_q2_act idx hcol,
            hv_cos_act idx hcol, hv_sin_act idx hcol, hv_sin0_act idx hcol, idx]
      · have hklt : k' < q := by omega
        have hsep : ∀ j : TileIndex [BLOCK_SIZE], j.1.val < head_dim / 2 →
            k' * head_dim + col + head_dim / 2 < q * head_dim + j.1.val := by
          intro j _; have hhd : col + head_dim / 2 < head_dim := by omega
          calc k' * head_dim + col + head_dim / 2
              = k' * head_dim + (col + head_dim / 2) := by omega
            _ < k' * head_dim + head_dim := Nat.add_lt_add_left hhd _
            _ = (k' + 1) * head_dim := by ring
            _ ≤ q * head_dim := Nat.mul_le_mul_right head_dim hklt
            _ ≤ q * head_dim + j.1.val := Nat.le_add_right _ _
        constructor
        · dsimp only; rw [hm2, memFold_frame, hm1, memFold_frame]
          · exact (ht_read k' col hk1 hklt hcol hblk).1
          · intro j _ haj; rw [hv_mask', decide_eq_true_eq] at haj
            right; rw [hv_oq1']; have := hsep j haj; omega
          · intro j _ haj; rw [hv_mask', decide_eq_true_eq] at haj
            right; rw [hv_oq2']; have := hsep j haj; omega
        · dsimp only; rw [hm2, memFold_frame, hm1, memFold_frame]
          · exact (ht_read k' col hk1 hklt hcol hblk).2
          · intro j _ haj; rw [hv_mask', decide_eq_true_eq] at haj
            right; rw [hv_oq1']; have := hsep j haj; omega
          · intro j _ haj; rw [hv_mask', decide_eq_true_eq] at haj
            right; rw [hv_oq2']; have := hsep j haj; omega
  · intro last t _ hle hgt ht
    rcases ht with ⟨_, _, _, _, _, _, _, _, ht_frame, ht_read⟩
    refine ⟨?_, ?_⟩
    · intro r o hnot
      apply ht_frame r o
      by_cases hr : r = Q
      · right; intro k' col hk1 hk2 hcol hblk
        by_cases hle' : s.pids 1 * ROPE_GROUP_SIZE ≤ min (s.pids 1 * ROPE_GROUP_SIZE + ROPE_GROUP_SIZE) n_heads
        · rw [hle hle'] at hk2
          exact ⟨fun heq => hnot ⟨hr, k', col, hk1, hk2, hcol, hblk, Or.inl heq⟩,
                 fun heq => hnot ⟨hr, k', col, hk1, hk2, hcol, hblk, Or.inr heq⟩⟩
        · rw [hgt (by omega)] at hk2; omega
      · exact Or.inl hr
    · intro k col hk1 hk2 hcol hblk
      have hle' : s.pids 1 * ROPE_GROUP_SIZE ≤ min (s.pids 1 * ROPE_GROUP_SIZE + ROPE_GROUP_SIZE) n_heads := by omega
      rw [← hle hle'] at hk2
      exact ht_read k col hk1 hk2 hcol hblk

/-- Whole-grid invocation list for `rope_embedding`. -/
def ropeEmbeddingJobs {α : Type} (M : Algebra α) (Q cos sin : RegionName)
    (Q_row_stride cos_row_stride sin_row_stride seqlen head_dim n_heads BLOCK_SIZE : Nat)
    (BACKWARD_PASS : Bool) (ROPE_GROUP_SIZE n_rows n_groups : Nat) : List (Invocation α) :=
  (coords2D n_rows n_groups).map fun p =>
    mkInvocation M
      (VeriTile.Bench.Repairs.RopeEmbedding.Kernels.ropeKernel Q cos sin
        Q_row_stride cos_row_stride sin_row_stride seqlen head_dim n_heads BLOCK_SIZE
        BACKWARD_PASS ROPE_GROUP_SIZE)
      (fun a => if a = 0 then p.1 else if a = 1 then p.2 else 0)

def ropeEmbeddingGridWrites {α : Type} (M : Algebra α) (Q cos sin : RegionName)
    (Q_row_stride cos_row_stride sin_row_stride seqlen head_dim n_heads BLOCK_SIZE : Nat)
    (BACKWARD_PASS : Bool) (ROPE_GROUP_SIZE n_rows n_groups : Nat)
    (i : Fin (ropeEmbeddingJobs M Q cos sin Q_row_stride cos_row_stride sin_row_stride
      seqlen head_dim n_heads BLOCK_SIZE BACKWARD_PASS ROPE_GROUP_SIZE n_rows n_groups).length)
    (r : RegionName) (o : Nat) : Prop :=
  let p := (coords2D n_rows n_groups)[i.val]'(by simpa [ropeEmbeddingJobs] using i.isLt)
  ropeEmbeddingProgramWrites Q Q_row_stride head_dim n_heads BLOCK_SIZE ROPE_GROUP_SIZE p.1 p.2 r o

/-- **Row 5 (`rope_embedding`):** Whole-grid `OrdinaryRun` existence, pairwise cross-program
write-disjointness, source `TraceSafe` bounds safety, masked write frame, and active output
coverage / read-footprint-tied opaque index map (no FP value laws). -/
theorem ropeEmbedding_structural {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat) (Q cos sin : RegionName)
    (Q_row_stride cos_row_stride sin_row_stride seqlen head_dim n_heads BLOCK_SIZE : Nat)
    (BACKWARD_PASS : Bool) (ROPE_GROUP_SIZE n_rows n_groups : Nat)
    (hseq : 0 < seqlen) (hgrpPos : 0 < ROPE_GROUP_SIZE)
    (hRowStride : n_heads * head_dim ≤ Q_row_stride)
    (hSinBounds : ∀ r col, r < seqlen → col < head_dim / 2 → col < BLOCK_SIZE →
      r * sin_row_stride + col < bounds sin)
    (hCosBounds : ∀ r col, r < seqlen → col < head_dim / 2 → col < BLOCK_SIZE →
      r * cos_row_stride + col < bounds cos)
    (hQBounds : ∀ row k col, row < n_rows → k < n_heads → col < head_dim / 2 → col < BLOCK_SIZE →
      row * Q_row_stride + k * head_dim + col + head_dim / 2 < bounds Q)
    (initial : State α) :
    let jobs := ropeEmbeddingJobs M Q cos sin Q_row_stride cos_row_stride sin_row_stride
      seqlen head_dim n_heads BLOCK_SIZE BACKWARD_PASS ROPE_GROUP_SIZE n_rows n_groups
    let writes := ropeEmbeddingGridWrites M Q cos sin Q_row_stride cos_row_stride sin_row_stride
      seqlen head_dim n_heads BLOCK_SIZE BACKWARD_PASS ROPE_GROUP_SIZE n_rows n_groups
    (∀ i : Fin jobs.length, jobs[i].Safe bounds initial) ∧
    ∃ final, Nonempty (OrdinaryRun jobs writes initial final) ∧
      (∀ r o, (∀ i : Fin jobs.length, ¬ writes i r o) → final.mem r o = initial.mem r o) ∧
      (∀ row k col, row < n_rows → k < n_heads → k / ROPE_GROUP_SIZE < n_groups →
        col < head_dim / 2 → col < BLOCK_SIZE →
        final.mem Q (row * Q_row_stride + k * head_dim + col) =
          Cell.mk .real (fastRopeOpaquePair M Q cos sin Q_row_stride cos_row_stride sin_row_stride
            seqlen head_dim BACKWARD_PASS initial row k col).1 ∧
        final.mem Q (row * Q_row_stride + k * head_dim + col + head_dim / 2) =
          Cell.mk .real (fastRopeOpaquePair M Q cos sin Q_row_stride cos_row_stride sin_row_stride
            seqlen head_dim BACKWARD_PASS initial row k col).2) := by
  intro jobs writes
  have hlen : jobs.length = (coords2D n_rows n_groups).length := by
    simp only [jobs, ropeEmbeddingJobs, List.length_map]
  have hcoord : ∀ i : Fin jobs.length,
      let p := (coords2D n_rows n_groups)[i.val]'(hlen ▸ i.isLt)
      p.1 < n_rows ∧ p.2 < n_groups := fun i => mem_coords2D.mp (List.getElem_mem _)
  have hper : ∀ i : Fin jobs.length,
      let p := (coords2D n_rows n_groups)[i.val]'(hlen ▸ i.isLt)
      jobs[i].Safe bounds initial ∧
      ∃ f, jobs[i].run initial = some f ∧
        (∀ r o, ¬ writes i r o → f.mem r o = initial.mem r o) ∧
        (∀ k col, p.2 * ROPE_GROUP_SIZE ≤ k →
          k < min (p.2 * ROPE_GROUP_SIZE + ROPE_GROUP_SIZE) n_heads →
          col < head_dim / 2 → col < BLOCK_SIZE →
          f.mem Q (p.1 * Q_row_stride + k * head_dim + col) =
            Cell.mk .real (fastRopeOpaquePair M Q cos sin Q_row_stride cos_row_stride sin_row_stride
              seqlen head_dim BACKWARD_PASS initial p.1 k col).1 ∧
          f.mem Q (p.1 * Q_row_stride + k * head_dim + col + head_dim / 2) =
            Cell.mk .real (fastRopeOpaquePair M Q cos sin Q_row_stride cos_row_stride sin_row_stride
              seqlen head_dim BACKWARD_PASS initial p.1 k col).2) := by
    intro i
    have hi : i.val < (coords2D n_rows n_groups).length := hlen ▸ i.isLt
    let p := (coords2D n_rows n_groups)[i.val]'hi
    have hp : p.1 < n_rows ∧ p.2 < n_groups := hcoord i
    have hjob : jobs[i] = mkInvocation M
        (VeriTile.Bench.Repairs.RopeEmbedding.Kernels.ropeKernel Q cos sin
          Q_row_stride cos_row_stride sin_row_stride seqlen head_dim n_heads BLOCK_SIZE
          BACKWARD_PASS ROPE_GROUP_SIZE)
        (fun a => if a = 0 then p.1 else if a = 1 then p.2 else 0) := List.getElem_map _
    rw [hjob]
    have h1 := ropeEmbedding_exec_one M bounds Q cos sin Q_row_stride cos_row_stride sin_row_stride
      seqlen head_dim n_heads BLOCK_SIZE BACKWARD_PASS ROPE_GROUP_SIZE hseq
      ((mkInvocation M
        (VeriTile.Bench.Repairs.RopeEmbedding.Kernels.ropeKernel Q cos sin
          Q_row_stride cos_row_stride sin_row_stride seqlen head_dim n_heads BLOCK_SIZE
          BACKWARD_PASS ROPE_GROUP_SIZE)
        (fun a => if a = 0 then p.1 else if a = 1 then p.2 else 0)).initial initial)
      (fun col hc hb => by
        simpa only [mkInvocation_initial_pids, ↓reduceIte] using
          hSinBounds (p.1 % seqlen) col (Nat.mod_lt _ hseq) hc hb)
      (fun col hc hb => by
        simpa only [mkInvocation_initial_pids, ↓reduceIte] using
          hCosBounds (p.1 % seqlen) col (Nat.mod_lt _ hseq) hc hb)
      (fun k col hk1 hk2 hc hb => by
        simp only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] at hk1 hk2 ⊢
        exact hQBounds p.1 k col hp.1 (Nat.lt_of_lt_of_le hk2 (Nat.min_le_right _ _)) hc hb)
    refine ⟨h1.1, ?_⟩
    obtain ⟨f, hf, hfr, hrb⟩ := h1.2
    refine ⟨f, hf, ?_, ?_⟩
    · intro r o hnot
      have hnot' : ¬ ropeEmbeddingProgramWrites Q Q_row_stride head_dim n_heads BLOCK_SIZE
          ROPE_GROUP_SIZE p.1 p.2 r o := hnot
      have := hfr r o (by simpa only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using hnot')
      simpa only [mkInvocation_initial_mem] using this
    · intro k col hk1 hk2 hc hb
      have := hrb k col
        (by simpa only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using hk1)
        (by simpa only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using hk2)
        hc hb
      simpa only [mkInvocation_initial_pids, mkInvocation_initial_mem, ↓reduceIte,
        show (1 : Nat) ≠ 0 by decide, fastRopeOpaquePair] using this
  let rows : Fin jobs.length → State α := fun i => Classical.choose (hper i).2
  have hrows_spec : ∀ i, jobs[i].run initial = some (rows i) ∧
      (∀ r o, ¬ writes i r o → (rows i).mem r o = initial.mem r o) ∧
      (∀ k col,
        let p := (coords2D n_rows n_groups)[i.val]'(hlen ▸ i.isLt)
        p.2 * ROPE_GROUP_SIZE ≤ k → k < min (p.2 * ROPE_GROUP_SIZE + ROPE_GROUP_SIZE) n_heads →
        col < head_dim / 2 → col < BLOCK_SIZE →
        (rows i).mem Q (p.1 * Q_row_stride + k * head_dim + col) =
          Cell.mk .real (fastRopeOpaquePair M Q cos sin Q_row_stride cos_row_stride sin_row_stride
            seqlen head_dim BACKWARD_PASS initial p.1 k col).1 ∧
        (rows i).mem Q (p.1 * Q_row_stride + k * head_dim + col + head_dim / 2) =
          Cell.mk .real (fastRopeOpaquePair M Q cos sin Q_row_stride cos_row_stride sin_row_stride
            seqlen head_dim BACKWARD_PASS initial p.1 k col).2) :=
    fun i => Classical.choose_spec (hper i).2
  have hdisj : ∀ i j : Fin jobs.length, ∀ r o, writes i r o → writes j r o → i = j := by
    intro i j r o hi hj
    dsimp only [writes, ropeEmbeddingGridWrites, ropeEmbeddingProgramWrites] at hi hj
    set p₁ := (coords2D n_rows n_groups)[i.val]'(hlen ▸ i.isLt)
    set p₂ := (coords2D n_rows n_groups)[j.val]'(hlen ▸ j.isLt)
    rcases hi with ⟨_, k₁, col₁, hk1a, hk1b, hc1, _, ho1⟩
    rcases hj with ⟨_, k₂, col₂, hk2a, hk2b, hc2, _, ho2⟩
    have hlt1 : k₁ * head_dim + col₁ + head_dim / 2 < Q_row_stride := by
      have hk : k₁ < n_heads := Nat.lt_of_lt_of_le hk1b (Nat.min_le_right _ _)
      have hhd : col₁ + head_dim / 2 < head_dim := by omega
      calc k₁ * head_dim + col₁ + head_dim / 2
          = k₁ * head_dim + (col₁ + head_dim / 2) := by omega
        _ < k₁ * head_dim + head_dim := Nat.add_lt_add_left hhd _
        _ = (k₁ + 1) * head_dim := by ring
        _ ≤ n_heads * head_dim := Nat.mul_le_mul_right head_dim hk
        _ ≤ Q_row_stride := hRowStride
    have hlt2 : k₂ * head_dim + col₂ + head_dim / 2 < Q_row_stride := by
      have hk : k₂ < n_heads := Nat.lt_of_lt_of_le hk2b (Nat.min_le_right _ _)
      have hhd : col₂ + head_dim / 2 < head_dim := by omega
      calc k₂ * head_dim + col₂ + head_dim / 2
          = k₂ * head_dim + (col₂ + head_dim / 2) := by omega
        _ < k₂ * head_dim + head_dim := Nat.add_lt_add_left hhd _
        _ = (k₂ + 1) * head_dim := by ring
        _ ≤ n_heads * head_dim := Nat.mul_le_mul_right head_dim hk
        _ ≤ Q_row_stride := hRowStride
    have hp1_eq : p₁.1 = p₂.1 := by
      have hbound : ∀ r₁ r₂ a₁ a₂, a₁ < Q_row_stride → a₂ < Q_row_stride →
          r₁ * Q_row_stride + a₁ = r₂ * Q_row_stride + a₂ → r₁ = r₂ := by
        intro r₁ r₂ a₁ a₂ ha₁ ha₂ hEq
        by_contra hne
        rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
        · have : (r₁ + 1) * Q_row_stride ≤ r₂ * Q_row_stride := Nat.mul_le_mul_right _ hlt
          nlinarith
        · have : (r₂ + 1) * Q_row_stride ≤ r₁ * Q_row_stride := Nat.mul_le_mul_right _ hgt
          nlinarith
      rcases ho1 with ho1 | ho1 <;> rcases ho2 with ho2 | ho2
      · exact hbound _ _ (k₁ * head_dim + col₁) (k₂ * head_dim + col₂) (by omega) (by omega) (by omega)
      · exact hbound _ _ (k₁ * head_dim + col₁) (k₂ * head_dim + col₂ + head_dim / 2) (by omega) hlt2 (by omega)
      · exact hbound _ _ (k₁ * head_dim + col₁ + head_dim / 2) (k₂ * head_dim + col₂) hlt1 (by omega) (by omega)
      · exact hbound _ _ (k₁ * head_dim + col₁ + head_dim / 2) (k₂ * head_dim + col₂ + head_dim / 2) hlt1 hlt2 (by omega)
    have hk_eq : k₁ = k₂ := by
      have hbound : ∀ a₁ a₂ b₁ b₂, b₁ < head_dim → b₂ < head_dim →
          a₁ * head_dim + b₁ = a₂ * head_dim + b₂ → a₁ = a₂ := by
        intro a₁ a₂ b₁ b₂ hb₁ hb₂ hEq
        by_contra hne
        rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
        · have : (a₁ + 1) * head_dim ≤ a₂ * head_dim := Nat.mul_le_mul_right _ hlt
          nlinarith
        · have : (a₂ + 1) * head_dim ≤ a₁ * head_dim := Nat.mul_le_mul_right _ hgt
          nlinarith
      rcases ho1 with ho1 | ho1 <;> rcases ho2 with ho2 | ho2
      · exact hbound k₁ k₂ col₁ col₂ (by omega) (by omega) (by rw [hp1_eq] at ho1; omega)
      · exact hbound k₁ k₂ col₁ (col₂ + head_dim / 2) (by omega) (by omega) (by rw [hp1_eq] at ho1; omega)
      · exact hbound k₁ k₂ (col₁ + head_dim / 2) col₂ (by omega) (by omega) (by rw [hp1_eq] at ho1; omega)
      · exact hbound k₁ k₂ (col₁ + head_dim / 2) (col₂ + head_dim / 2) (by omega) (by omega) (by rw [hp1_eq] at ho1; omega)
    have hp2_eq : p₁.2 = p₂.2 := by
      have h1 : k₁ < p₁.2 * ROPE_GROUP_SIZE + ROPE_GROUP_SIZE := Nat.lt_of_lt_of_le hk1b (Nat.min_le_left _ _)
      have h2 : k₂ < p₂.2 * ROPE_GROUP_SIZE + ROPE_GROUP_SIZE := Nat.lt_of_lt_of_le hk2b (Nat.min_le_left _ _)
      by_contra hne
      rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
      · have : (p₁.2 + 1) * ROPE_GROUP_SIZE ≤ p₂.2 * ROPE_GROUP_SIZE := Nat.mul_le_mul_right _ hlt
        nlinarith
      · have : (p₂.2 + 1) * ROPE_GROUP_SIZE ≤ p₁.2 * ROPE_GROUP_SIZE := Nat.mul_le_mul_right _ hgt
        nlinarith
    have hp_eq : p₁ = p₂ := Prod.ext hp1_eq hp2_eq
    exact Fin.ext ((List.Nodup.getElem_inj_iff (coords2D_nodup n_rows n_groups)).mp hp_eq)
  let ordRun := OrdinaryRun.of_rows jobs writes initial rows
    (fun i => (hrows_spec i).1) (fun i r o h => (hrows_spec i).2.1 r o h) hdisj
  refine ⟨fun i => (hper i).1, OrdinaryRun.merge writes initial rows, ⟨ordRun⟩, ordRun.frame, ?_⟩
  intro row k col hrow hk hgrp hcol hblk
  have hmem : (row, k / ROPE_GROUP_SIZE) ∈ coords2D n_rows n_groups := mem_coords2D.mpr ⟨hrow, hgrp⟩
  obtain ⟨idx, hidx_lt, hidx_eq⟩ := List.mem_iff_getElem.mp hmem
  let i : Fin jobs.length := ⟨idx, hlen.symm ▸ hidx_lt⟩
  have hdiv := Nat.div_add_mod k ROPE_GROUP_SIZE
  have hmod := Nat.mod_lt k hgrpPos
  have hk_lo : (k / ROPE_GROUP_SIZE) * ROPE_GROUP_SIZE ≤ k := by rw [Nat.mul_comm] at hdiv; omega
  have hk_hi : k < min ((k / ROPE_GROUP_SIZE) * ROPE_GROUP_SIZE + ROPE_GROUP_SIZE) n_heads := by
    rw [Nat.mul_comm] at hdiv
    exact Nat.lt_min.mpr ⟨by omega, hk⟩
  have hw1 : writes i Q (row * Q_row_stride + k * head_dim + col) := by
    refine ⟨rfl, k, col, ?_, ?_, hcol, hblk, Or.inl ?_⟩
    · simp only [i, hidx_eq]; exact hk_lo
    · simp only [i, hidx_eq]; exact hk_hi
    · simp only [i, hidx_eq]
  have hw2 : writes i Q (row * Q_row_stride + k * head_dim + col + head_dim / 2) := by
    refine ⟨rfl, k, col, ?_, ?_, hcol, hblk, Or.inr ?_⟩
    · simp only [i, hidx_eq]; exact hk_lo
    · simp only [i, hidx_eq]; exact hk_hi
    · simp only [i, hidx_eq]
  have hrb := (hrows_spec i).2.2 k col
    (by simp only [i, hidx_eq]; exact hk_lo)
    (by simp only [i, hidx_eq]; exact hk_hi) hcol hblk
  simp only [i, hidx_eq] at hrb
  exact ⟨(ordRun.readback i Q _ hw1).trans hrb.1, (ordRun.readback i Q _ hw2).trans hrb.2⟩

/-- **Row 5 concrete zero-binder witness (`rope_embedding`):**
2 rows, 4 heads (2 groups of `ROPE_GROUP_SIZE = 2`), `head_dim = 4`, `BLOCK_SIZE = 2`, backward pass. -/
theorem ropeEmbedding_witness :
    let jobs := ropeEmbeddingJobs unitAlg "Q" "cos" "sin" 16 4 4 2 4 4 2 Bool.true 2 2 2
    let writes := ropeEmbeddingGridWrites unitAlg "Q" "cos" "sin" 16 4 4 2 4 4 2 Bool.true 2 2 2
    (∀ i : Fin jobs.length, jobs[i].Safe (fun _ => 64) (unitState)) ∧
    ∃ final, Nonempty (OrdinaryRun jobs writes (unitState) final) ∧
      (∀ r o, (∀ i : Fin jobs.length, ¬ writes i r o) → final.mem r o = (unitState).mem r o) := by
  have h := ropeEmbedding_structural unitAlg (fun _ => 64) "Q" "cos" "sin"
    16 4 4 2 4 4 2 Bool.true 2 2 2 (by omega) (by omega) (by omega)
    (fun r col hr hc hb => by dsimp only; omega)
    (fun r col hr hc hb => by dsimp only; omega)
    (fun row k col hrow hk hc hb => by dsimp only; omega)
    (unitState)
  exact ⟨h.1, let ⟨final, hrun, hfr, _⟩ := h.2; ⟨final, hrun, hfr⟩⟩


/-! ## Section 4 & 5: Row 4 (`rope_backward_transform`) and Row 6 (`rope_transform`) -/

/-- Extract the statement list of a `ComputeKernel`. -/
def kStmts : ComputeKernel → List ComputeStmt
  | .mk _ _ body => body

/-- Shared opaque output pair for `rope_backward_transform` and `rope_transform`
(parametric over pointer storage `dtype`, cosine/sine `out_dtype`, column strides, and `BACKWARD_PASS`). -/
def ropeTransformOpaquePair {α : Type} [Inhabited α] (M : Algebra α)
    (dtype out_dtype : FloatDType) (ptr cos sin : RegionName)
    (row_stride cos_row_stride sin_row_stride cos_col_stride sin_col_stride
      sl hd : Nat) (BACKWARD_PASS : Bool)
    (s : State α) (pid h col : Nat) : α × α :=
  let o1 := pid * row_stride + h * hd + col
  let o2 := o1 + hd / 2
  let oc := (pid % sl) * cos_row_stride + col * cos_col_stride
  let os := (pid % sl) * sin_row_stride + col * sin_col_stride
  let t1 := M.cast none dtype out_dtype (toFloat dtype ((s.mem ptr o1).read dtype.toTileDType))
  let t2 := M.cast none dtype out_dtype (toFloat dtype ((s.mem ptr o2).read dtype.toTileDType))
  let cv := toFloat out_dtype ((s.mem cos oc).read out_dtype.toTileDType)
  let sv := toFloat out_dtype ((s.mem sin os).read out_dtype.toTileDType)
  let y1 := if BACKWARD_PASS then
      M.binary none out_dtype .add (M.binary none out_dtype .mul t1 cv) (M.binary none out_dtype .mul t2 sv)
    else
      M.binary none out_dtype .sub (M.binary none out_dtype .mul t1 cv) (M.binary none out_dtype .mul t2 sv)
  let y2 := if BACKWARD_PASS then
      M.binary none out_dtype .sub (M.binary none out_dtype .mul t2 cv) (M.binary none out_dtype .mul t1 sv)
    else
      M.binary none out_dtype .add (M.binary none out_dtype .mul t2 cv) (M.binary none out_dtype .mul t1 sv)
  (M.cast none out_dtype dtype y1, M.cast none out_dtype dtype y2)

/-- Per-program write footprint for `rope_backward_transform` and `rope_transform`. -/
def ropeTransformProgramWrites (q_ptr k_ptr : RegionName)
    (q_row_stride k_row_stride n_qh n_kh hd pad_n_qh pad_n_kh pad_hd : Nat)
    (pid : Nat) (r : RegionName) (o : Nat) : Prop :=
  (r = q_ptr ∧ ∃ h col, h < n_qh ∧ h < pad_n_qh ∧ col < hd / 2 ∧ col < pad_hd / 2 ∧
    (o = pid * q_row_stride + h * hd + col ∨
     o = pid * q_row_stride + h * hd + col + hd / 2)) ∨
  (r = k_ptr ∧ ∃ h col, h < n_kh ∧ h < pad_n_kh ∧ col < hd / 2 ∧ col < pad_hd / 2 ∧
    (o = pid * k_row_stride + h * hd + col ∨
     o = pid * k_row_stride + h * hd + col + hd / 2))

/-- Shared statements 10..26 of `RopeBackwardTransform.Kernels.sourceKernel` and
`RopeTransform.Kernels.sourceKernel` (which are definitionally identical). -/
private def ropeTransformSuffix (dtype out_dtype : FloatDType)
    (n_qh n_kh hd pad_n_qh pad_n_kh pad_hd : Nat) (BACKWARD_PASS : Bool) : List ComputeStmt :=
  (kStmts (VeriTile.Bench.Repairs.RopeTransform.Kernels.sourceKernel dtype out_dtype
    "" "" "" "" 0 0 0 0 0 0 n_qh n_kh hd pad_n_qh pad_n_kh pad_hd 0 BACKWARD_PASS)).drop 10

private theorem ropeTransform_suffix_exec {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat)
    (dtype out_dtype : FloatDType) (q_ptr k_ptr : RegionName)
    (q_base k_base n_qh n_kh hd pad_n_qh pad_n_kh pad_hd : Nat)
    (BACKWARD_PASS : Bool) (hqk : q_ptr ≠ k_ptr)
    (st : State α) (sMem : RegionName → Nat → Cell α)
    (v_qptr v_kptr : Values α .ptr [])
    (v_cosrow v_sinrow : Values α out_dtype.toTileDType [pad_hd / 2])
    (hMem : st.mem = sMem)
    (hRq : st.regs .ptr [] "q_ptr" = some v_qptr)
    (hRk : st.regs .ptr [] "k_ptr" = some v_kptr)
    (hRc : st.regs out_dtype.toTileDType [pad_hd / 2] "cos_row" = some v_cosrow)
    (hRs : st.regs out_dtype.toTileDType [pad_hd / 2] "sin_row" = some v_sinrow)
    (hqptr : v_qptr PUnit.unit = (q_ptr, q_base))
    (hkptr : v_kptr PUnit.unit = (k_ptr, k_base))
    (hQB : ∀ h col, h < n_qh → h < pad_n_qh → col < hd / 2 → col < pad_hd / 2 →
      q_base + h * hd + col + hd / 2 < bounds q_ptr)
    (hKB : ∀ h col, h < n_kh → h < pad_n_kh → col < hd / 2 → col < pad_hd / 2 →
      k_base + h * hd + col + hd / 2 < bounds k_ptr) :
    let ss := ropeTransformSuffix dtype out_dtype n_qh n_kh hd pad_n_qh pad_n_kh pad_hd BACKWARD_PASS
    Safety.traceSafeList M bounds ss st ∧
    ∃ f, run M ss st = some f ∧
      (∀ r o,
        (¬ (r = q_ptr ∧ ∃ h col, h < n_qh ∧ h < pad_n_qh ∧ col < hd / 2 ∧ col < pad_hd / 2 ∧
              (o = q_base + h * hd + col ∨ o = q_base + h * hd + col + hd / 2))) →
        (¬ (r = k_ptr ∧ ∃ h col, h < n_kh ∧ h < pad_n_kh ∧ col < hd / 2 ∧ col < pad_hd / 2 ∧
              (o = k_base + h * hd + col ∨ o = k_base + h * hd + col + hd / 2))) →
        f.mem r o = sMem r o) ∧
      (∀ h col (_hh : h < n_qh) (_hph : h < pad_n_qh) (_hc : col < hd / 2) (hpc : col < pad_hd / 2),
        let t1 := M.cast none dtype out_dtype (toFloat dtype ((sMem q_ptr (q_base + h * hd + col)).read dtype.toTileDType))
        let t2 := M.cast none dtype out_dtype (toFloat dtype ((sMem q_ptr (q_base + h * hd + col + hd / 2)).read dtype.toTileDType))
        let cv := toFloat out_dtype (v_cosrow (⟨col, hpc⟩, PUnit.unit))
        let sv := toFloat out_dtype (v_sinrow (⟨col, hpc⟩, PUnit.unit))
        f.mem q_ptr (q_base + h * hd + col) = Cell.mk dtype.toTileDType (ofFloat dtype (M.cast none out_dtype dtype
          (if BACKWARD_PASS then M.binary none out_dtype .add (M.binary none out_dtype .mul t1 cv) (M.binary none out_dtype .mul t2 sv)
           else M.binary none out_dtype .sub (M.binary none out_dtype .mul t1 cv) (M.binary none out_dtype .mul t2 sv)))) ∧
        f.mem q_ptr (q_base + h * hd + col + hd / 2) = Cell.mk dtype.toTileDType (ofFloat dtype (M.cast none out_dtype dtype
          (if BACKWARD_PASS then M.binary none out_dtype .sub (M.binary none out_dtype .mul t2 cv) (M.binary none out_dtype .mul t1 sv)
           else M.binary none out_dtype .add (M.binary none out_dtype .mul t2 cv) (M.binary none out_dtype .mul t1 sv))))) ∧
      (∀ h col (_hh : h < n_kh) (_hph : h < pad_n_kh) (_hc : col < hd / 2) (hpc : col < pad_hd / 2),
        let t1 := M.cast none dtype out_dtype (toFloat dtype ((sMem k_ptr (k_base + h * hd + col)).read dtype.toTileDType))
        let t2 := M.cast none dtype out_dtype (toFloat dtype ((sMem k_ptr (k_base + h * hd + col + hd / 2)).read dtype.toTileDType))
        let cv := toFloat out_dtype (v_cosrow (⟨col, hpc⟩, PUnit.unit))
        let sv := toFloat out_dtype (v_sinrow (⟨col, hpc⟩, PUnit.unit))
        f.mem k_ptr (k_base + h * hd + col) = Cell.mk dtype.toTileDType (ofFloat dtype (M.cast none out_dtype dtype
          (if BACKWARD_PASS then M.binary none out_dtype .add (M.binary none out_dtype .mul t1 cv) (M.binary none out_dtype .mul t2 sv)
           else M.binary none out_dtype .sub (M.binary none out_dtype .mul t1 cv) (M.binary none out_dtype .mul t2 sv)))) ∧
        f.mem k_ptr (k_base + h * hd + col + hd / 2) = Cell.mk dtype.toTileDType (ofFloat dtype (M.cast none out_dtype dtype
          (if BACKWARD_PASS then M.binary none out_dtype .sub (M.binary none out_dtype .mul t2 cv) (M.binary none out_dtype .mul t1 sv)
           else M.binary none out_dtype .add (M.binary none out_dtype .mul t2 cv) (M.binary none out_dtype .mul t1 sv))))) := by
  dsimp only [ropeTransformSuffix, kStmts, VeriTile.Bench.Repairs.RopeTransform.Kernels.sourceKernel, List.drop]
  -- 10: first_half_q_offsets
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeOp, and_self]
    exact ⟨⟨(safeOp_expandDim M none bounds _ _ _).mpr (safeOp_arange M none bounds _ _), trivial⟩,
           (safeOp_expandDim M none bounds _ _ _).mpr (safeOp_arange M none bounds _ _)⟩
  · simp only [evalExpr, evalOp, bop, numeric, Broadcast.leftIndex, Broadcast.rightIndex,
      Bind.bind, Option.bind_some, Pure.pure]; rfl
  intro v_fqoff hv_fqoff
  have hv_fqoff' : ∀ i : TileIndex [pad_n_qh, pad_hd / 2], v_fqoff i = i.1.val * hd + i.2.1.val := by
    intro ⟨h, col, _⟩; rw [hv_fqoff]
    simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, TileShape.insertAxis, TileShape.dropInsertedIndex]
  -- 11: first_half_k_offsets
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeOp, and_self]
    exact ⟨⟨(safeOp_expandDim M none bounds _ _ _).mpr (safeOp_arange M none bounds _ _), trivial⟩,
           (safeOp_expandDim M none bounds _ _ _).mpr (safeOp_arange M none bounds _ _)⟩
  · simp only [evalExpr, evalOp, bop, numeric, Broadcast.leftIndex, Broadcast.rightIndex,
      Bind.bind, Option.bind_some, Pure.pure]; rfl
  intro v_fkoff hv_fkoff
  have hv_fkoff' : ∀ i : TileIndex [pad_n_kh, pad_hd / 2], v_fkoff i = i.1.val * hd + i.2.1.val := by
    intro ⟨h, col, _⟩; rw [hv_fkoff]
    simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, TileShape.insertAxis, TileShape.dropInsertedIndex]
  -- 12: first_q_mask
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeOp, and_self]
    exact ⟨⟨(safeOp_expandDim M none bounds _ _ _).mpr (safeOp_arange M none bounds _ _), trivial⟩,
           ⟨(safeOp_expandDim M none bounds _ _ _).mpr (safeOp_arange M none bounds _ _), trivial⟩⟩
  · simp only [evalExpr, evalOp, bop, numericLt, natLt, integralFloorDiv, Broadcast.leftIndex, Broadcast.rightIndex,
      Bind.bind, Option.bind_some, Pure.pure]; rfl
  intro v_fqmask hv_fqmask
  have hv_fqmask' : ∀ i : TileIndex [pad_n_qh, pad_hd / 2],
      v_fqmask i = (decide (i.1.val < n_qh) && decide (i.2.1.val < hd / 2)) := by
    intro ⟨h, col, _⟩; rw [hv_fqmask]
    simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, TileShape.insertAxis, TileShape.dropInsertedIndex]; rfl
  -- 13: first_k_mask
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeOp, and_self]
    exact ⟨⟨(safeOp_expandDim M none bounds _ _ _).mpr (safeOp_arange M none bounds _ _), trivial⟩,
           ⟨(safeOp_expandDim M none bounds _ _ _).mpr (safeOp_arange M none bounds _ _), trivial⟩⟩
  · simp only [evalExpr, evalOp, bop, numericLt, natLt, integralFloorDiv, Broadcast.leftIndex, Broadcast.rightIndex,
      Bind.bind, Option.bind_some, Pure.pure]; rfl
  intro v_fkmask hv_fkmask
  have hv_fkmask' : ∀ i : TileIndex [pad_n_kh, pad_hd / 2],
      v_fkmask i = (decide (i.1.val < n_kh) && decide (i.2.1.val < hd / 2)) := by
    intro ⟨h, col, _⟩; rw [hv_fkmask]
    simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, TileShape.insertAxis, TileShape.dropInsertedIndex]; rfl
  have hptr2_ev : ∀ (u : State α) (pName oName : RegName) (rName : RegionName)
      (baseOff R C : Nat) (vp : Values α .ptr []) (vo : Values α .nat [R, C]),
      u.regs .ptr [] pName = some vp →
      u.regs .nat [R, C] oName = some vo →
      vp PUnit.unit = (rName, baseOff) →
      evalOp M none (.ptrAdd Broadcast.scalarL (.ref .ptr [] pName) (.ref .nat [R, C] oName)) u =
      some (fun i : TileIndex [R, C] => (rName, baseOff + vo i)) := by
    intro u pName oName rName baseOff R C vp vo h1 h2 hp
    simp only [evalOp, h1, h2, bop, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind_some, Pure.pure]
    congr 1; funext i; simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hp]
  -- 14: __veritile_load_0 (q1)
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr]
    refine safeOp_load_ptr_maskOther M none bounds _
      (by simp only [Safety.safeOp, and_self]) (by simp only [Safety.safeOp])
      (by rw [safeOp_broadcast, safeOp_castFloat]; exact safeOp_const M none bounds _ 0)
      (ptrs := fun i : TileIndex [pad_n_qh, pad_hd / 2] => (q_ptr, q_base + v_fqoff i))
      (active := v_fqmask)
      (hptr2_ev _ "q_ptr" "first_half_q_offsets" q_ptr q_base pad_n_qh (pad_hd / 2) v_qptr v_fqoff
        (by simp only [State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, hRq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]) hqptr)
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]) ?_
    intro ⟨h, col, _⟩ hi
    rw [hv_fqmask', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at hi
    dsimp only at hi ⊢; rw [hv_fqoff']; have hb := hQB h.val col.val hi.1 h.isLt hi.2 col.isLt; dsimp only; omega
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, State.setReg_mem, hRq, hMem,
      bop, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind_some, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_ld0 hv_ld0
  -- 15: q_tile_1
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, safeOp_castFloat, safeOp_withPrecision, safeOp_ref]
  · simp only [evalExpr, evalOp, State.setReg_same, Bind.bind, Option.bind_some, Pure.pure]; rfl
  intro v_qt1 hv_qt1
  have hv_qt1' : ∀ i : TileIndex [pad_n_qh, pad_hd / 2], i.1.val < n_qh → i.2.1.val < hd / 2 →
      v_qt1 i = ofFloat out_dtype (M.cast none dtype out_dtype
        (toFloat dtype ((sMem q_ptr (q_base + i.1.val * hd + i.2.1.val)).read dtype.toTileDType))) := by
    intro ⟨h, col, _⟩ hh hc; rw [hv_qt1, hv_ld0]
    simp only [hv_fqmask', hh, hc, decide_true, Bool.and_self, ↓reduceIte,
      bop, Broadcast.leftIndex, Broadcast.rightIndex, hqptr, hv_fqoff', Nat.add_assoc]
  -- 16: __veritile_load_1 (k1)
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr]
    refine safeOp_load_ptr_maskOther M none bounds _
      (by simp only [Safety.safeOp, and_self]) (by simp only [Safety.safeOp])
      (by rw [safeOp_broadcast, safeOp_castFloat]; exact safeOp_const M none bounds _ 0)
      (ptrs := fun i : TileIndex [pad_n_kh, pad_hd / 2] => (k_ptr, k_base + v_fkoff i))
      (active := v_fkmask)
      (hptr2_ev _ "k_ptr" "first_half_k_offsets" k_ptr k_base pad_n_kh (pad_hd / 2) v_kptr v_fkoff
        (by simp only [State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, hRk])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]) hkptr)
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]) ?_
    intro ⟨h, col, _⟩ hi
    rw [hv_fkmask', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at hi
    dsimp only at hi ⊢; rw [hv_fkoff']; have hb := hKB h.val col.val hi.1 h.isLt hi.2 col.isLt; dsimp only; omega
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, State.setReg_mem, hRk, hMem,
      bop, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind_some, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_ld1 hv_ld1
  -- 17: k_tile_1
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, safeOp_castFloat, safeOp_withPrecision, safeOp_ref]
  · simp only [evalExpr, evalOp, State.setReg_same, Bind.bind, Option.bind_some, Pure.pure]; rfl
  intro v_kt1 hv_kt1
  have hv_kt1' : ∀ i : TileIndex [pad_n_kh, pad_hd / 2], i.1.val < n_kh → i.2.1.val < hd / 2 →
      v_kt1 i = ofFloat out_dtype (M.cast none dtype out_dtype
        (toFloat dtype ((sMem k_ptr (k_base + i.1.val * hd + i.2.1.val)).read dtype.toTileDType))) := by
    intro ⟨h, col, _⟩ hh hc; rw [hv_kt1, hv_ld1]
    simp only [hv_fkmask', hh, hc, decide_true, Bool.and_self, ↓reduceIte,
      bop, Broadcast.leftIndex, Broadcast.rightIndex, hkptr, hv_fkoff', Nat.add_assoc]
  -- 18: second_half_q_offsets
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, and_self]
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric, integralFloorDiv,
      Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind_some, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_sqoff hv_sqoff
  have hv_sqoff' : ∀ i : TileIndex [pad_n_qh, pad_hd / 2], v_sqoff i = i.1.val * hd + i.2.1.val + hd / 2 := by
    intro i; rw [hv_sqoff]; simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_fqoff']
  -- 19: second_half_k_offsets
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, and_self]
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric, integralFloorDiv,
      Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind_some, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_skoff hv_skoff
  have hv_skoff' : ∀ i : TileIndex [pad_n_kh, pad_hd / 2], v_skoff i = i.1.val * hd + i.2.1.val + hd / 2 := by
    intro i; rw [hv_skoff]; simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_fkoff']
  -- 20: second_q_mask
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp]
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_sqmask hv_sqmask
  -- 21: second_k_mask
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp]
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_skmask hv_skmask
  -- 22: __veritile_load_2 (q2)
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr]
    refine safeOp_load_ptr_maskOther M none bounds _
      (by simp only [Safety.safeOp, and_self]) (by simp only [Safety.safeOp])
      (by rw [safeOp_broadcast, safeOp_castFloat]; exact safeOp_const M none bounds _ 0)
      (ptrs := fun i : TileIndex [pad_n_qh, pad_hd / 2] => (q_ptr, q_base + v_sqoff i))
      (active := v_sqmask)
      (hptr2_ev _ "q_ptr" "second_half_q_offsets" q_ptr q_base pad_n_qh (pad_hd / 2) v_qptr v_sqoff
        (by simp only [State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, hRq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]) hqptr)
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]) ?_
    intro ⟨h, col, _⟩ hi
    rw [hv_sqmask, hv_fqmask', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at hi
    dsimp only at hi ⊢; rw [hv_sqoff']; have hb := hQB h.val col.val hi.1 h.isLt hi.2 col.isLt; dsimp only; omega
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, State.setReg_mem, hRq, hMem,
      bop, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind_some, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_ld2 hv_ld2
  -- 23: q_tile_2
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, safeOp_castFloat, safeOp_withPrecision, safeOp_ref]
  · simp only [evalExpr, evalOp, State.setReg_same, Bind.bind, Option.bind_some, Pure.pure]; rfl
  intro v_qt2 hv_qt2
  have hv_qt2' : ∀ i : TileIndex [pad_n_qh, pad_hd / 2], i.1.val < n_qh → i.2.1.val < hd / 2 →
      v_qt2 i = ofFloat out_dtype (M.cast none dtype out_dtype
        (toFloat dtype ((sMem q_ptr (q_base + i.1.val * hd + i.2.1.val + hd / 2)).read dtype.toTileDType))) := by
    intro ⟨h, col, _⟩ hh hc; rw [hv_qt2, hv_ld2]
    simp only [hv_sqmask, hv_fqmask', hh, hc, decide_true, Bool.and_self, ↓reduceIte,
      bop, Broadcast.leftIndex, Broadcast.rightIndex, hqptr, hv_sqoff', Nat.add_assoc]
  -- 24: __veritile_load_3 (k2)
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr]
    refine safeOp_load_ptr_maskOther M none bounds _
      (by simp only [Safety.safeOp, and_self]) (by simp only [Safety.safeOp])
      (by rw [safeOp_broadcast, safeOp_castFloat]; exact safeOp_const M none bounds _ 0)
      (ptrs := fun i : TileIndex [pad_n_kh, pad_hd / 2] => (k_ptr, k_base + v_skoff i))
      (active := v_skmask)
      (hptr2_ev _ "k_ptr" "second_half_k_offsets" k_ptr k_base pad_n_kh (pad_hd / 2) v_kptr v_skoff
        (by simp only [State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, hRk])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]) hkptr)
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]) ?_
    intro ⟨h, col, _⟩ hi
    rw [hv_skmask, hv_fkmask', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at hi
    dsimp only at hi ⊢; rw [hv_skoff']; have hb := hKB h.val col.val hi.1 h.isLt hi.2 col.isLt; dsimp only; omega
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, State.setReg_mem, hRk, hMem,
      bop, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind_some, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_ld3 hv_ld3
  -- 25: k_tile_2
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, safeOp_castFloat, safeOp_withPrecision, safeOp_ref]
  · simp only [evalExpr, evalOp, State.setReg_same, Bind.bind, Option.bind_some, Pure.pure]; rfl
  intro v_kt2 hv_kt2
  have hv_kt2' : ∀ i : TileIndex [pad_n_kh, pad_hd / 2], i.1.val < n_kh → i.2.1.val < hd / 2 →
      v_kt2 i = ofFloat out_dtype (M.cast none dtype out_dtype
        (toFloat dtype ((sMem k_ptr (k_base + i.1.val * hd + i.2.1.val + hd / 2)).read dtype.toTileDType))) := by
    intro ⟨h, col, _⟩ hh hc; rw [hv_kt2, hv_ld3]
    simp only [hv_skmask, hv_fkmask', hh, hc, decide_true, Bool.and_self, ↓reduceIte,
      bop, Broadcast.leftIndex, Broadcast.rightIndex, hkptr, hv_skoff', Nat.add_assoc]
  -- 26: if not BACKWARD_PASS
  apply both_run_cons_ifThenElse M bounds (c := !BACKWARD_PASS)
  · simp only [Safety.safeOp]
  · simp only [evalOp, Bind.bind, Option.bind_some, Pure.pure]
  cases BACKWARD_PASS with
  | «false» =>
    simp only [Bool.not_false, ↓reduceIte]
    -- Y.0..Y.7
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, and_self]
    · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, hRc, hRs,
        bop, Bind.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_nq1 hv_nq1
    apply both_run_cons_store_abs M bounds
    · refine stepSafe_store_ptr_mask M bounds _ (by simp only [Safety.safeOp, and_self])
        (by simp only [Safety.safeExpr, safeOp_castFloat, safeOp_withPrecision, safeOp_ref])
        (by simp only [Safety.safeOp])
        (ptrs := fun i : TileIndex [pad_n_qh, pad_hd / 2] => (q_ptr, q_base + v_fqoff i))
        (active := v_fqmask)
        (hptr2_ev _ "q_ptr" "first_half_q_offsets" q_ptr q_base pad_n_qh (pad_hd / 2) v_qptr v_fqoff
          (by simp only [State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, hRq])
          (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]) hqptr)
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]) ?_
      intro ⟨h, col, _⟩ hi
      rw [hv_fqmask', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at hi
      dsimp only at hi ⊢; rw [hv_fqoff']; have hb := hQB h.val col.val hi.1 h.isLt hi.2 col.isLt; dsimp only; omega
    · simp only [step, store, evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, hRq,
        bop, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind_some, Pure.pure,
        String.reduceEq, not_false_eq_true, ne_eq]
      exact congrArg some (fold_write_state _ _ (fun i => ((v_qptr PUnit.unit).1, (v_qptr PUnit.unit).2 + v_fqoff i)) _ _)
    intro s1 m1 hm1 hs1m hs1r _ _ _
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, and_self]
    · simp only [evalExpr, evalOp, hs1r, State.setReg_same, State.setReg_ne_name, hRc, hRs,
        bop, Bind.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_nq2 hv_nq2
    apply both_run_cons_store_abs M bounds
    · refine stepSafe_store_ptr_mask M bounds _ (by simp only [Safety.safeOp, and_self])
        (by simp only [Safety.safeExpr, safeOp_castFloat, safeOp_withPrecision, safeOp_ref])
        (by simp only [Safety.safeOp])
        (ptrs := fun i : TileIndex [pad_n_qh, pad_hd / 2] => (q_ptr, q_base + v_sqoff i))
        (active := v_sqmask)
        (hptr2_ev _ "q_ptr" "second_half_q_offsets" q_ptr q_base pad_n_qh (pad_hd / 2) v_qptr v_sqoff
          (by simp only [State.setReg_ne_name, hs1r, String.reduceEq, not_false_eq_true, ne_eq, hRq])
          (by simp only [State.setReg_same, State.setReg_ne_name, hs1r, String.reduceEq, not_false_eq_true, ne_eq]) hqptr)
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, hs1r, String.reduceEq, not_false_eq_true, ne_eq]) ?_
      intro ⟨h, col, _⟩ hi
      rw [hv_sqmask, hv_fqmask', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at hi
      dsimp only at hi ⊢; rw [hv_sqoff']; have hb := hQB h.val col.val hi.1 h.isLt hi.2 col.isLt; dsimp only; omega
    · simp only [step, store, evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, hs1r, hRq,
        bop, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind_some, Pure.pure,
        String.reduceEq, not_false_eq_true, ne_eq]
      exact congrArg some (fold_write_state _ _ (fun i => ((v_qptr PUnit.unit).1, (v_qptr PUnit.unit).2 + v_sqoff i)) _ _)
    intro s2 m2 hm2 hs2m hs2r _ _ _
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, and_self]
    · simp only [evalExpr, evalOp, hs2r, State.setReg_same, State.setReg_ne_name, hs1r, hRc, hRs,
        bop, Bind.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_nk1 hv_nk1
    apply both_run_cons_store_abs M bounds
    · refine stepSafe_store_ptr_mask M bounds _ (by simp only [Safety.safeOp, and_self])
        (by simp only [Safety.safeExpr, safeOp_castFloat, safeOp_withPrecision, safeOp_ref])
        (by simp only [Safety.safeOp])
        (ptrs := fun i : TileIndex [pad_n_kh, pad_hd / 2] => (k_ptr, k_base + v_fkoff i))
        (active := v_fkmask)
        (hptr2_ev _ "k_ptr" "first_half_k_offsets" k_ptr k_base pad_n_kh (pad_hd / 2) v_kptr v_fkoff
          (by simp only [State.setReg_ne_name, hs2r, hs1r, String.reduceEq, not_false_eq_true, ne_eq, hRk])
          (by simp only [State.setReg_same, State.setReg_ne_name, hs2r, hs1r, String.reduceEq, not_false_eq_true, ne_eq]) hkptr)
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, hs2r, hs1r, String.reduceEq, not_false_eq_true, ne_eq]) ?_
      intro ⟨h, col, _⟩ hi
      rw [hv_fkmask', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at hi
      dsimp only at hi ⊢; rw [hv_fkoff']; have hb := hKB h.val col.val hi.1 h.isLt hi.2 col.isLt; dsimp only; omega
    · simp only [step, store, evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, hs2r, hs1r, hRk,
        bop, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind_some, Pure.pure,
        String.reduceEq, not_false_eq_true, ne_eq]
      exact congrArg some (fold_write_state _ _ (fun i => ((v_kptr PUnit.unit).1, (v_kptr PUnit.unit).2 + v_fkoff i)) _ _)
    intro s3 m3 hm3 hs3m hs3r _ _ _
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, and_self]
    · simp only [evalExpr, evalOp, hs3r, State.setReg_same, State.setReg_ne_name, hs2r, hs1r, hRc, hRs,
        bop, Bind.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_nk2 hv_nk2
    apply both_run_cons_store_abs M bounds
    · refine stepSafe_store_ptr_mask M bounds _ (by simp only [Safety.safeOp, and_self])
        (by simp only [Safety.safeExpr, safeOp_castFloat, safeOp_withPrecision, safeOp_ref])
        (by simp only [Safety.safeOp])
        (ptrs := fun i : TileIndex [pad_n_kh, pad_hd / 2] => (k_ptr, k_base + v_skoff i))
        (active := v_skmask)
        (hptr2_ev _ "k_ptr" "second_half_k_offsets" k_ptr k_base pad_n_kh (pad_hd / 2) v_kptr v_skoff
          (by simp only [State.setReg_ne_name, hs3r, hs2r, hs1r, String.reduceEq, not_false_eq_true, ne_eq, hRk])
          (by simp only [State.setReg_same, State.setReg_ne_name, hs3r, hs2r, hs1r, String.reduceEq, not_false_eq_true, ne_eq]) hkptr)
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, hs3r, hs2r, hs1r, String.reduceEq, not_false_eq_true, ne_eq]) ?_
      intro ⟨h, col, _⟩ hi
      rw [hv_skmask, hv_fkmask', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at hi
      dsimp only at hi ⊢; rw [hv_skoff']; have hb := hKB h.val col.val hi.1 h.isLt hi.2 col.isLt; dsimp only; omega
    · simp only [step, store, evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, hs3r, hs2r, hs1r, hRk,
        bop, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind_some, Pure.pure,
        String.reduceEq, not_false_eq_true, ne_eq]
      exact congrArg some (fold_write_state _ _ (fun i => ((v_kptr PUnit.unit).1, (v_kptr PUnit.unit).2 + v_skoff i)) _ _)
    intro s4 m4 hm4 hs4m _ _ _ _
    simp only [State.setReg_mem, hs1m, hs2m, hs3m] at hm1 hm2 hm3 hm4
    refine both_run_nil M bounds (both_run_nil M bounds ⟨?_, ?_, ?_⟩)
    · intro r o hnotQ hnotK
      rw [hs4m]
      have hm4_eq : m4 r o = m3 r o := by
        rw [hm4]; apply memFold_frame; intro ⟨h, col, _⟩ _ ha
        rw [hv_skmask, hv_fkmask', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at ha
        dsimp only at ha ⊢; simp only [hkptr, hv_skoff']
        by_contra hc; push Not at hc; apply hnotK
        exact ⟨hc.1, h.val, col.val, ha.1, h.isLt, ha.2, col.isLt, Or.inr (by omega)⟩
      have hm3_eq : m3 r o = m2 r o := by
        rw [hm3]; apply memFold_frame; intro ⟨h, col, _⟩ _ ha
        rw [hv_fkmask', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at ha
        dsimp only at ha ⊢; simp only [hkptr, hv_fkoff']
        by_contra hc; push Not at hc; apply hnotK
        exact ⟨hc.1, h.val, col.val, ha.1, h.isLt, ha.2, col.isLt, Or.inl (by omega)⟩
      have hm2_eq : m2 r o = m1 r o := by
        rw [hm2]; apply memFold_frame; intro ⟨h, col, _⟩ _ ha
        rw [hv_sqmask, hv_fqmask', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at ha
        dsimp only at ha ⊢; simp only [hqptr, hv_sqoff']
        by_contra hc; push Not at hc; apply hnotQ
        exact ⟨hc.1, h.val, col.val, ha.1, h.isLt, ha.2, col.isLt, Or.inr (by omega)⟩
      have hm1_eq : m1 r o = sMem r o := by
        rw [hm1, ← hMem]; apply memFold_frame; intro ⟨h, col, _⟩ _ ha
        rw [hv_fqmask', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at ha
        dsimp only at ha ⊢; simp only [hqptr, hv_fqoff']
        by_contra hc; push Not at hc; apply hnotQ
        exact ⟨hc.1, h.val, col.val, ha.1, h.isLt, ha.2, col.isLt, Or.inl (by omega)⟩
      exact hm4_eq.trans (hm3_eq.trans (hm2_eq.trans hm1_eq))
    · intro h col hh hph hc hpc
      let idx : TileIndex [pad_n_qh, pad_hd / 2] := (⟨h, hph⟩, ⟨col, hpc⟩, PUnit.unit)
      have haq : v_fqmask idx = Bool.true := by simp only [hv_fqmask', idx, hh, hc, decide_true, Bool.and_self]
      have hpass43 : ∀ o, m4 q_ptr o = m2 q_ptr o := fun o => by
        have h4 : m4 q_ptr o = m3 q_ptr o := by
          rw [hm4]; exact memFold_frame _ _ _ _ _ _ _ (fun _ _ _ => Or.inl (by dsimp only; rw [hkptr]; exact hqk))
        have h3 : m3 q_ptr o = m2 q_ptr o := by
          rw [hm3]; exact memFold_frame _ _ _ _ _ _ _ (fun _ _ _ => Or.inl (by dsimp only; rw [hkptr]; exact hqk))
        exact h4.trans h3
      have hrb1 : m1 q_ptr (q_base + h * hd + col) =
          Cell.mk dtype.toTileDType (ofFloat dtype (M.cast none out_dtype dtype (toFloat out_dtype (v_nq1 idx)))) := by
        have h1 := memFold_readback_tile v_fqmask (fun i => ((v_qptr PUnit.unit).1, (v_qptr PUnit.unit).2 + v_fqoff i))
          (fun i => Cell.mk dtype.toTileDType (ofFloat dtype (M.cast none out_dtype dtype (toFloat out_dtype (v_nq1 i)))))
          st.mem idx haq (by
            intro ⟨h', col', _⟩ haj hEq
            rw [hv_fqmask', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at haj; dsimp only at haj
            have hEq2 : h'.val * hd + col'.val = h * hd + col := by
              have := congrArg Prod.snd hEq
              simp only [hqptr, hv_fqoff', idx] at this; omega
            have ⟨hhEq, hcEq⟩ := stride2_inj (by omega : col'.val < hd) (by omega : col < hd) hEq2
            exact Prod.ext (Fin.ext hhEq) (Prod.ext (Fin.ext hcEq) rfl))
        have hr1 : ((v_qptr PUnit.unit).1) = q_ptr := congrArg Prod.fst hqptr
        have ho1 : (v_qptr PUnit.unit).2 + v_fqoff idx = q_base + h * hd + col := by
          simp only [hqptr, hv_fqoff', idx, Nat.add_assoc]
        rw [hm1, ← hr1, ← ho1]; exact h1
      have hrb2 : m2 q_ptr (q_base + h * hd + col + hd / 2) =
          Cell.mk dtype.toTileDType (ofFloat dtype (M.cast none out_dtype dtype (toFloat out_dtype (v_nq2 idx)))) := by
        have h2 := memFold_readback_tile v_sqmask (fun i => ((v_qptr PUnit.unit).1, (v_qptr PUnit.unit).2 + v_sqoff i))
          (fun i => Cell.mk dtype.toTileDType (ofFloat dtype (M.cast none out_dtype dtype (toFloat out_dtype (v_nq2 i)))))
          m1 idx (by rw [hv_sqmask]; exact haq) (by
            intro ⟨h', col', _⟩ haj hEq
            rw [hv_sqmask, hv_fqmask', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at haj; dsimp only at haj
            have hEq2 : h'.val * hd + col'.val = h * hd + col := by
              have := congrArg Prod.snd hEq
              simp only [hqptr, hv_sqoff', idx] at this; omega
            have ⟨hhEq, hcEq⟩ := stride2_inj (by omega : col'.val < hd) (by omega : col < hd) hEq2
            exact Prod.ext (Fin.ext hhEq) (Prod.ext (Fin.ext hcEq) rfl))
        have hr2 : ((v_qptr PUnit.unit).1) = q_ptr := congrArg Prod.fst hqptr
        have ho2 : (v_qptr PUnit.unit).2 + v_sqoff idx = q_base + h * hd + col + hd / 2 := by
          simp only [hqptr, hv_sqoff', idx, Nat.add_assoc]
        rw [hm2, ← hr2, ← ho2]; exact h2
      have h21 : m2 q_ptr (q_base + h * hd + col) = m1 q_ptr (q_base + h * hd + col) := by
        rw [hm2]; apply memFold_frame; intro ⟨h', col', _⟩ _ haj
        rw [hv_sqmask, hv_fqmask', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at haj; dsimp only at haj
        right; simp only [hqptr, hv_sqoff']; intro hEq
        have ⟨_, hcEq⟩ := stride2_inj (by omega : col < hd) (by omega : col'.val + hd / 2 < hd) (by omega : h * hd + col = h'.val * hd + (col'.val + hd / 2))
        omega
      constructor
      · rw [hs4m, hpass43, h21, hrb1]; congr 2
        simp only [Bool.false_eq_true, ↓reduceIte, hv_nq1,
          bop, Broadcast.leftIndex, Broadcast.rightIndex, numeric_floatDType, toFloat_ofFloat,
          hv_qt1' idx hh hc, hv_qt2' idx hh hc, idx]
      · rw [hs4m, hpass43, hrb2]; congr 2
        simp only [Bool.false_eq_true, ↓reduceIte, hv_nq2,
          bop, Broadcast.leftIndex, Broadcast.rightIndex, numeric_floatDType, toFloat_ofFloat,
          hv_qt1' idx hh hc, hv_qt2' idx hh hc, idx]
    · intro h col hh hph hc hpc
      let idx : TileIndex [pad_n_kh, pad_hd / 2] := (⟨h, hph⟩, ⟨col, hpc⟩, PUnit.unit)
      have hak : v_fkmask idx = Bool.true := by simp only [hv_fkmask', idx, hh, hc, decide_true, Bool.and_self]
      have hrb1 : m3 k_ptr (k_base + h * hd + col) =
          Cell.mk dtype.toTileDType (ofFloat dtype (M.cast none out_dtype dtype (toFloat out_dtype (v_nk1 idx)))) := by
        have h1 := memFold_readback_tile v_fkmask (fun i => ((v_kptr PUnit.unit).1, (v_kptr PUnit.unit).2 + v_fkoff i))
          (fun i => Cell.mk dtype.toTileDType (ofFloat dtype (M.cast none out_dtype dtype (toFloat out_dtype (v_nk1 i)))))
          m2 idx hak (by
            intro ⟨h', col', _⟩ haj hEq
            rw [hv_fkmask', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at haj; dsimp only at haj
            have hEq2 : h'.val * hd + col'.val = h * hd + col := by
              have := congrArg Prod.snd hEq
              simp only [hkptr, hv_fkoff', idx] at this; omega
            have ⟨hhEq, hcEq⟩ := stride2_inj (by omega : col'.val < hd) (by omega : col < hd) hEq2
            exact Prod.ext (Fin.ext hhEq) (Prod.ext (Fin.ext hcEq) rfl))
        have hr1 : ((v_kptr PUnit.unit).1) = k_ptr := congrArg Prod.fst hkptr
        have ho1 : (v_kptr PUnit.unit).2 + v_fkoff idx = k_base + h * hd + col := by
          simp only [hkptr, hv_fkoff', idx, Nat.add_assoc]
        rw [hm3, ← hr1, ← ho1]; exact h1
      have hrb2 : m4 k_ptr (k_base + h * hd + col + hd / 2) =
          Cell.mk dtype.toTileDType (ofFloat dtype (M.cast none out_dtype dtype (toFloat out_dtype (v_nk2 idx)))) := by
        have h2 := memFold_readback_tile v_skmask (fun i => ((v_kptr PUnit.unit).1, (v_kptr PUnit.unit).2 + v_skoff i))
          (fun i => Cell.mk dtype.toTileDType (ofFloat dtype (M.cast none out_dtype dtype (toFloat out_dtype (v_nk2 i)))))
          m3 idx (by rw [hv_skmask]; exact hak) (by
            intro ⟨h', col', _⟩ haj hEq
            rw [hv_skmask, hv_fkmask', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at haj; dsimp only at haj
            have hEq2 : h'.val * hd + col'.val = h * hd + col := by
              have := congrArg Prod.snd hEq
              simp only [hkptr, hv_skoff', idx] at this; omega
            have ⟨hhEq, hcEq⟩ := stride2_inj (by omega : col'.val < hd) (by omega : col < hd) hEq2
            exact Prod.ext (Fin.ext hhEq) (Prod.ext (Fin.ext hcEq) rfl))
        have hr2 : ((v_kptr PUnit.unit).1) = k_ptr := congrArg Prod.fst hkptr
        have ho2 : (v_kptr PUnit.unit).2 + v_skoff idx = k_base + h * hd + col + hd / 2 := by
          simp only [hkptr, hv_skoff', idx, Nat.add_assoc]
        rw [hm4, ← hr2, ← ho2]; exact h2
      have h43 : m4 k_ptr (k_base + h * hd + col) = m3 k_ptr (k_base + h * hd + col) := by
        rw [hm4]; apply memFold_frame; intro ⟨h', col', _⟩ _ haj
        rw [hv_skmask, hv_fkmask', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at haj; dsimp only at haj
        right; simp only [hkptr, hv_skoff']; intro hEq
        have ⟨_, hcEq⟩ := stride2_inj (by omega : col < hd) (by omega : col'.val + hd / 2 < hd) (by omega : h * hd + col = h'.val * hd + (col'.val + hd / 2))
        omega
      constructor
      · rw [hs4m, h43, hrb1]; congr 2
        simp only [Bool.false_eq_true, ↓reduceIte, hv_nk1,
          bop, Broadcast.leftIndex, Broadcast.rightIndex, numeric_floatDType, toFloat_ofFloat,
          hv_kt1' idx hh hc, hv_kt2' idx hh hc, idx]
      · rw [hs4m, hrb2]; congr 2
        simp only [Bool.false_eq_true, ↓reduceIte, hv_nk2,
          bop, Broadcast.leftIndex, Broadcast.rightIndex, numeric_floatDType, toFloat_ofFloat,
          hv_kt1' idx hh hc, hv_kt2' idx hh hc, idx]
  | «true» =>
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    -- N.0..N.7
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, and_self]
    · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, hRc, hRs,
        bop, Bind.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_nq1 hv_nq1
    apply both_run_cons_store_abs M bounds
    · refine stepSafe_store_ptr_mask M bounds _ (by simp only [Safety.safeOp, and_self])
        (by simp only [Safety.safeExpr, safeOp_castFloat, safeOp_withPrecision, safeOp_ref])
        (by simp only [Safety.safeOp])
        (ptrs := fun i : TileIndex [pad_n_qh, pad_hd / 2] => (q_ptr, q_base + v_fqoff i))
        (active := v_fqmask)
        (hptr2_ev _ "q_ptr" "first_half_q_offsets" q_ptr q_base pad_n_qh (pad_hd / 2) v_qptr v_fqoff
          (by simp only [State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq, hRq])
          (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]) hqptr)
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]) ?_
      intro ⟨h, col, _⟩ hi
      rw [hv_fqmask', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at hi
      dsimp only at hi ⊢; rw [hv_fqoff']; have hb := hQB h.val col.val hi.1 h.isLt hi.2 col.isLt; dsimp only; omega
    · simp only [step, store, evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, hRq,
        bop, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind_some, Pure.pure,
        String.reduceEq, not_false_eq_true, ne_eq]
      exact congrArg some (fold_write_state _ _ (fun i => ((v_qptr PUnit.unit).1, (v_qptr PUnit.unit).2 + v_fqoff i)) _ _)
    intro s1 m1 hm1 hs1m hs1r _ _ _
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, and_self]
    · simp only [evalExpr, evalOp, hs1r, State.setReg_same, State.setReg_ne_name, hRc, hRs,
        bop, Bind.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_nq2 hv_nq2
    apply both_run_cons_store_abs M bounds
    · refine stepSafe_store_ptr_mask M bounds _ (by simp only [Safety.safeOp, and_self])
        (by simp only [Safety.safeExpr, safeOp_castFloat, safeOp_withPrecision, safeOp_ref])
        (by simp only [Safety.safeOp])
        (ptrs := fun i : TileIndex [pad_n_qh, pad_hd / 2] => (q_ptr, q_base + v_sqoff i))
        (active := v_sqmask)
        (hptr2_ev _ "q_ptr" "second_half_q_offsets" q_ptr q_base pad_n_qh (pad_hd / 2) v_qptr v_sqoff
          (by simp only [State.setReg_ne_name, hs1r, String.reduceEq, not_false_eq_true, ne_eq, hRq])
          (by simp only [State.setReg_same, State.setReg_ne_name, hs1r, String.reduceEq, not_false_eq_true, ne_eq]) hqptr)
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, hs1r, String.reduceEq, not_false_eq_true, ne_eq]) ?_
      intro ⟨h, col, _⟩ hi
      rw [hv_sqmask, hv_fqmask', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at hi
      dsimp only at hi ⊢; rw [hv_sqoff']; have hb := hQB h.val col.val hi.1 h.isLt hi.2 col.isLt; dsimp only; omega
    · simp only [step, store, evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, hs1r, hRq,
        bop, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind_some, Pure.pure,
        String.reduceEq, not_false_eq_true, ne_eq]
      exact congrArg some (fold_write_state _ _ (fun i => ((v_qptr PUnit.unit).1, (v_qptr PUnit.unit).2 + v_sqoff i)) _ _)
    intro s2 m2 hm2 hs2m hs2r _ _ _
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, and_self]
    · simp only [evalExpr, evalOp, hs2r, State.setReg_same, State.setReg_ne_name, hs1r, hRc, hRs,
        bop, Bind.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_nk1 hv_nk1
    apply both_run_cons_store_abs M bounds
    · refine stepSafe_store_ptr_mask M bounds _ (by simp only [Safety.safeOp, and_self])
        (by simp only [Safety.safeExpr, safeOp_castFloat, safeOp_withPrecision, safeOp_ref])
        (by simp only [Safety.safeOp])
        (ptrs := fun i : TileIndex [pad_n_kh, pad_hd / 2] => (k_ptr, k_base + v_fkoff i))
        (active := v_fkmask)
        (hptr2_ev _ "k_ptr" "first_half_k_offsets" k_ptr k_base pad_n_kh (pad_hd / 2) v_kptr v_fkoff
          (by simp only [State.setReg_ne_name, hs2r, hs1r, String.reduceEq, not_false_eq_true, ne_eq, hRk])
          (by simp only [State.setReg_same, State.setReg_ne_name, hs2r, hs1r, String.reduceEq, not_false_eq_true, ne_eq]) hkptr)
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, hs2r, hs1r, String.reduceEq, not_false_eq_true, ne_eq]) ?_
      intro ⟨h, col, _⟩ hi
      rw [hv_fkmask', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at hi
      dsimp only at hi ⊢; rw [hv_fkoff']; have hb := hKB h.val col.val hi.1 h.isLt hi.2 col.isLt; dsimp only; omega
    · simp only [step, store, evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, hs2r, hs1r, hRk,
        bop, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind_some, Pure.pure,
        String.reduceEq, not_false_eq_true, ne_eq]
      exact congrArg some (fold_write_state _ _ (fun i => ((v_kptr PUnit.unit).1, (v_kptr PUnit.unit).2 + v_fkoff i)) _ _)
    intro s3 m3 hm3 hs3m hs3r _ _ _
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, and_self]
    · simp only [evalExpr, evalOp, hs3r, State.setReg_same, State.setReg_ne_name, hs2r, hs1r, hRc, hRs,
        bop, Bind.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_nk2 hv_nk2
    apply both_run_cons_store_abs M bounds
    · refine stepSafe_store_ptr_mask M bounds _ (by simp only [Safety.safeOp, and_self])
        (by simp only [Safety.safeExpr, safeOp_castFloat, safeOp_withPrecision, safeOp_ref])
        (by simp only [Safety.safeOp])
        (ptrs := fun i : TileIndex [pad_n_kh, pad_hd / 2] => (k_ptr, k_base + v_skoff i))
        (active := v_skmask)
        (hptr2_ev _ "k_ptr" "second_half_k_offsets" k_ptr k_base pad_n_kh (pad_hd / 2) v_kptr v_skoff
          (by simp only [State.setReg_ne_name, hs3r, hs2r, hs1r, String.reduceEq, not_false_eq_true, ne_eq, hRk])
          (by simp only [State.setReg_same, State.setReg_ne_name, hs3r, hs2r, hs1r, String.reduceEq, not_false_eq_true, ne_eq]) hkptr)
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, hs3r, hs2r, hs1r, String.reduceEq, not_false_eq_true, ne_eq]) ?_
      intro ⟨h, col, _⟩ hi
      rw [hv_skmask, hv_fkmask', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at hi
      dsimp only at hi ⊢; rw [hv_skoff']; have hb := hKB h.val col.val hi.1 h.isLt hi.2 col.isLt; dsimp only; omega
    · simp only [step, store, evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, hs3r, hs2r, hs1r, hRk,
        bop, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind_some, Pure.pure,
        String.reduceEq, not_false_eq_true, ne_eq]
      exact congrArg some (fold_write_state _ _ (fun i => ((v_kptr PUnit.unit).1, (v_kptr PUnit.unit).2 + v_skoff i)) _ _)
    intro s4 m4 hm4 hs4m _ _ _ _
    simp only [State.setReg_mem, hs1m, hs2m, hs3m] at hm1 hm2 hm3 hm4
    refine both_run_nil M bounds (both_run_nil M bounds ⟨?_, ?_, ?_⟩)
    · intro r o hnotQ hnotK
      rw [hs4m]
      have hm4_eq : m4 r o = m3 r o := by
        rw [hm4]; apply memFold_frame; intro ⟨h, col, _⟩ _ ha
        rw [hv_skmask, hv_fkmask', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at ha
        dsimp only at ha ⊢; simp only [hkptr, hv_skoff']
        by_contra hc; push Not at hc; apply hnotK
        exact ⟨hc.1, h.val, col.val, ha.1, h.isLt, ha.2, col.isLt, Or.inr (by omega)⟩
      have hm3_eq : m3 r o = m2 r o := by
        rw [hm3]; apply memFold_frame; intro ⟨h, col, _⟩ _ ha
        rw [hv_fkmask', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at ha
        dsimp only at ha ⊢; simp only [hkptr, hv_fkoff']
        by_contra hc; push Not at hc; apply hnotK
        exact ⟨hc.1, h.val, col.val, ha.1, h.isLt, ha.2, col.isLt, Or.inl (by omega)⟩
      have hm2_eq : m2 r o = m1 r o := by
        rw [hm2]; apply memFold_frame; intro ⟨h, col, _⟩ _ ha
        rw [hv_sqmask, hv_fqmask', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at ha
        dsimp only at ha ⊢; simp only [hqptr, hv_sqoff']
        by_contra hc; push Not at hc; apply hnotQ
        exact ⟨hc.1, h.val, col.val, ha.1, h.isLt, ha.2, col.isLt, Or.inr (by omega)⟩
      have hm1_eq : m1 r o = sMem r o := by
        rw [hm1, ← hMem]; apply memFold_frame; intro ⟨h, col, _⟩ _ ha
        rw [hv_fqmask', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at ha
        dsimp only at ha ⊢; simp only [hqptr, hv_fqoff']
        by_contra hc; push Not at hc; apply hnotQ
        exact ⟨hc.1, h.val, col.val, ha.1, h.isLt, ha.2, col.isLt, Or.inl (by omega)⟩
      exact hm4_eq.trans (hm3_eq.trans (hm2_eq.trans hm1_eq))
    · intro h col hh hph hc hpc
      let idx : TileIndex [pad_n_qh, pad_hd / 2] := (⟨h, hph⟩, ⟨col, hpc⟩, PUnit.unit)
      have haq : v_fqmask idx = Bool.true := by simp only [hv_fqmask', idx, hh, hc, decide_true, Bool.and_self]
      have hpass43 : ∀ o, m4 q_ptr o = m2 q_ptr o := fun o => by
        have h4 : m4 q_ptr o = m3 q_ptr o := by
          rw [hm4]; exact memFold_frame _ _ _ _ _ _ _ (fun _ _ _ => Or.inl (by dsimp only; rw [hkptr]; exact hqk))
        have h3 : m3 q_ptr o = m2 q_ptr o := by
          rw [hm3]; exact memFold_frame _ _ _ _ _ _ _ (fun _ _ _ => Or.inl (by dsimp only; rw [hkptr]; exact hqk))
        exact h4.trans h3
      have hrb1 : m1 q_ptr (q_base + h * hd + col) =
          Cell.mk dtype.toTileDType (ofFloat dtype (M.cast none out_dtype dtype (toFloat out_dtype (v_nq1 idx)))) := by
        have h1 := memFold_readback_tile v_fqmask (fun i => ((v_qptr PUnit.unit).1, (v_qptr PUnit.unit).2 + v_fqoff i))
          (fun i => Cell.mk dtype.toTileDType (ofFloat dtype (M.cast none out_dtype dtype (toFloat out_dtype (v_nq1 i)))))
          st.mem idx haq (by
            intro ⟨h', col', _⟩ haj hEq
            rw [hv_fqmask', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at haj; dsimp only at haj
            have hEq2 : h'.val * hd + col'.val = h * hd + col := by
              have := congrArg Prod.snd hEq
              simp only [hqptr, hv_fqoff', idx] at this; omega
            have ⟨hhEq, hcEq⟩ := stride2_inj (by omega : col'.val < hd) (by omega : col < hd) hEq2
            exact Prod.ext (Fin.ext hhEq) (Prod.ext (Fin.ext hcEq) rfl))
        have hr1 : ((v_qptr PUnit.unit).1) = q_ptr := congrArg Prod.fst hqptr
        have ho1 : (v_qptr PUnit.unit).2 + v_fqoff idx = q_base + h * hd + col := by
          simp only [hqptr, hv_fqoff', idx, Nat.add_assoc]
        rw [hm1, ← hr1, ← ho1]; exact h1
      have hrb2 : m2 q_ptr (q_base + h * hd + col + hd / 2) =
          Cell.mk dtype.toTileDType (ofFloat dtype (M.cast none out_dtype dtype (toFloat out_dtype (v_nq2 idx)))) := by
        have h2 := memFold_readback_tile v_sqmask (fun i => ((v_qptr PUnit.unit).1, (v_qptr PUnit.unit).2 + v_sqoff i))
          (fun i => Cell.mk dtype.toTileDType (ofFloat dtype (M.cast none out_dtype dtype (toFloat out_dtype (v_nq2 i)))))
          m1 idx (by rw [hv_sqmask]; exact haq) (by
            intro ⟨h', col', _⟩ haj hEq
            rw [hv_sqmask, hv_fqmask', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at haj; dsimp only at haj
            have hEq2 : h'.val * hd + col'.val = h * hd + col := by
              have := congrArg Prod.snd hEq
              simp only [hqptr, hv_sqoff', idx] at this; omega
            have ⟨hhEq, hcEq⟩ := stride2_inj (by omega : col'.val < hd) (by omega : col < hd) hEq2
            exact Prod.ext (Fin.ext hhEq) (Prod.ext (Fin.ext hcEq) rfl))
        have hr2 : ((v_qptr PUnit.unit).1) = q_ptr := congrArg Prod.fst hqptr
        have ho2 : (v_qptr PUnit.unit).2 + v_sqoff idx = q_base + h * hd + col + hd / 2 := by
          simp only [hqptr, hv_sqoff', idx, Nat.add_assoc]
        rw [hm2, ← hr2, ← ho2]; exact h2
      have h21 : m2 q_ptr (q_base + h * hd + col) = m1 q_ptr (q_base + h * hd + col) := by
        rw [hm2]; apply memFold_frame; intro ⟨h', col', _⟩ _ haj
        rw [hv_sqmask, hv_fqmask', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at haj; dsimp only at haj
        right; simp only [hqptr, hv_sqoff']; intro hEq
        have ⟨_, hcEq⟩ := stride2_inj (by omega : col < hd) (by omega : col'.val + hd / 2 < hd) (by omega : h * hd + col = h'.val * hd + (col'.val + hd / 2))
        omega
      constructor
      · rw [hs4m, hpass43, h21, hrb1]; congr 2
        simp only [↓reduceIte, hv_nq1,
          bop, Broadcast.leftIndex, Broadcast.rightIndex, numeric_floatDType, toFloat_ofFloat,
          hv_qt1' idx hh hc, hv_qt2' idx hh hc, idx]
      · rw [hs4m, hpass43, hrb2]; congr 2
        simp only [↓reduceIte, hv_nq2,
          bop, Broadcast.leftIndex, Broadcast.rightIndex, numeric_floatDType, toFloat_ofFloat,
          hv_qt1' idx hh hc, hv_qt2' idx hh hc, idx]
    · intro h col hh hph hc hpc
      let idx : TileIndex [pad_n_kh, pad_hd / 2] := (⟨h, hph⟩, ⟨col, hpc⟩, PUnit.unit)
      have hak : v_fkmask idx = Bool.true := by simp only [hv_fkmask', idx, hh, hc, decide_true, Bool.and_self]
      have hrb1 : m3 k_ptr (k_base + h * hd + col) =
          Cell.mk dtype.toTileDType (ofFloat dtype (M.cast none out_dtype dtype (toFloat out_dtype (v_nk1 idx)))) := by
        have h1 := memFold_readback_tile v_fkmask (fun i => ((v_kptr PUnit.unit).1, (v_kptr PUnit.unit).2 + v_fkoff i))
          (fun i => Cell.mk dtype.toTileDType (ofFloat dtype (M.cast none out_dtype dtype (toFloat out_dtype (v_nk1 i)))))
          m2 idx hak (by
            intro ⟨h', col', _⟩ haj hEq
            rw [hv_fkmask', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at haj; dsimp only at haj
            have hEq2 : h'.val * hd + col'.val = h * hd + col := by
              have := congrArg Prod.snd hEq
              simp only [hkptr, hv_fkoff', idx] at this; omega
            have ⟨hhEq, hcEq⟩ := stride2_inj (by omega : col'.val < hd) (by omega : col < hd) hEq2
            exact Prod.ext (Fin.ext hhEq) (Prod.ext (Fin.ext hcEq) rfl))
        have hr1 : ((v_kptr PUnit.unit).1) = k_ptr := congrArg Prod.fst hkptr
        have ho1 : (v_kptr PUnit.unit).2 + v_fkoff idx = k_base + h * hd + col := by
          simp only [hkptr, hv_fkoff', idx, Nat.add_assoc]
        rw [hm3, ← hr1, ← ho1]; exact h1
      have hrb2 : m4 k_ptr (k_base + h * hd + col + hd / 2) =
          Cell.mk dtype.toTileDType (ofFloat dtype (M.cast none out_dtype dtype (toFloat out_dtype (v_nk2 idx)))) := by
        have h2 := memFold_readback_tile v_skmask (fun i => ((v_kptr PUnit.unit).1, (v_kptr PUnit.unit).2 + v_skoff i))
          (fun i => Cell.mk dtype.toTileDType (ofFloat dtype (M.cast none out_dtype dtype (toFloat out_dtype (v_nk2 i)))))
          m3 idx (by rw [hv_skmask]; exact hak) (by
            intro ⟨h', col', _⟩ haj hEq
            rw [hv_skmask, hv_fkmask', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at haj; dsimp only at haj
            have hEq2 : h'.val * hd + col'.val = h * hd + col := by
              have := congrArg Prod.snd hEq
              simp only [hkptr, hv_skoff', idx] at this; omega
            have ⟨hhEq, hcEq⟩ := stride2_inj (by omega : col'.val < hd) (by omega : col < hd) hEq2
            exact Prod.ext (Fin.ext hhEq) (Prod.ext (Fin.ext hcEq) rfl))
        have hr2 : ((v_kptr PUnit.unit).1) = k_ptr := congrArg Prod.fst hkptr
        have ho2 : (v_kptr PUnit.unit).2 + v_skoff idx = k_base + h * hd + col + hd / 2 := by
          simp only [hkptr, hv_skoff', idx, Nat.add_assoc]
        rw [hm4, ← hr2, ← ho2]; exact h2
      have h43 : m4 k_ptr (k_base + h * hd + col) = m3 k_ptr (k_base + h * hd + col) := by
        rw [hm4]; apply memFold_frame; intro ⟨h', col', _⟩ _ haj
        rw [hv_skmask, hv_fkmask', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at haj; dsimp only at haj
        right; simp only [hkptr, hv_skoff']; intro hEq
        have ⟨_, hcEq⟩ := stride2_inj (by omega : col < hd) (by omega : col'.val + hd / 2 < hd) (by omega : h * hd + col = h'.val * hd + (col'.val + hd / 2))
        omega
      constructor
      · rw [hs4m, h43, hrb1]; congr 2
        simp only [↓reduceIte, hv_nk1,
          bop, Broadcast.leftIndex, Broadcast.rightIndex, numeric_floatDType, toFloat_ofFloat,
          hv_kt1' idx hh hc, hv_kt2' idx hh hc, idx]
      · rw [hs4m, hrb2]; congr 2
        simp only [↓reduceIte, hv_nk2,
          bop, Broadcast.leftIndex, Broadcast.rightIndex, numeric_floatDType, toFloat_ofFloat,
          hv_kt1' idx hh hc, hv_kt2' idx hh hc, idx]

private theorem ropeBackwardTransform_exec_one {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat)
    (dtype out_dtype : FloatDType) (q_ptr k_ptr cos sin : RegionName)
    (q_row_stride k_row_stride cos_row_stride sin_row_stride cos_col_stride sin_col_stride
      sl bs n_qh n_kh hd pad_n_qh pad_n_kh pad_hd BLOCK_SIZE : Nat)
    (BACKWARD_PASS : Bool) (hqk : q_ptr ≠ k_ptr) (hsl : 0 < sl)
    (s : State α)
    (hCosB : ∀ col, col < hd / 2 → col < pad_hd / 2 →
      (s.pids 0 % sl) * cos_row_stride + col * cos_col_stride < bounds cos)
    (hSinB : ∀ col, col < hd / 2 → col < pad_hd / 2 →
      (s.pids 0 % sl) * sin_row_stride + col * sin_col_stride < bounds sin)
    (hQB : ∀ h col, h < n_qh → h < pad_n_qh → col < hd / 2 → col < pad_hd / 2 →
      s.pids 0 * q_row_stride + h * hd + col + hd / 2 < bounds q_ptr)
    (hKB : ∀ h col, h < n_kh → h < pad_n_kh → col < hd / 2 → col < pad_hd / 2 →
      s.pids 0 * k_row_stride + h * hd + col + hd / 2 < bounds k_ptr) :
    let k := VeriTile.Bench.Repairs.RopeBackwardTransform.Kernels.sourceKernel dtype out_dtype
      q_ptr k_ptr cos sin q_row_stride k_row_stride cos_row_stride sin_row_stride
      cos_col_stride sin_col_stride sl bs n_qh n_kh hd pad_n_qh pad_n_kh pad_hd BLOCK_SIZE BACKWARD_PASS
    TraceSafe M bounds k s ∧
    ∃ f, exec M k s = some f ∧
      (∀ r o, ¬ ropeTransformProgramWrites q_ptr k_ptr q_row_stride k_row_stride n_qh n_kh hd
          pad_n_qh pad_n_kh pad_hd (s.pids 0) r o → f.mem r o = s.mem r o) ∧
      (∀ h col, h < n_qh → h < pad_n_qh → col < hd / 2 → col < pad_hd / 2 →
        f.mem q_ptr (s.pids 0 * q_row_stride + h * hd + col) =
          Cell.mk dtype.toTileDType (ofFloat dtype
            (ropeTransformOpaquePair M dtype out_dtype q_ptr cos sin q_row_stride
              cos_row_stride sin_row_stride cos_col_stride sin_col_stride sl hd BACKWARD_PASS
              s (s.pids 0) h col).1) ∧
        f.mem q_ptr (s.pids 0 * q_row_stride + h * hd + col + hd / 2) =
          Cell.mk dtype.toTileDType (ofFloat dtype
            (ropeTransformOpaquePair M dtype out_dtype q_ptr cos sin q_row_stride
              cos_row_stride sin_row_stride cos_col_stride sin_col_stride sl hd BACKWARD_PASS
              s (s.pids 0) h col).2)) ∧
      (∀ h col, h < n_kh → h < pad_n_kh → col < hd / 2 → col < pad_hd / 2 →
        f.mem k_ptr (s.pids 0 * k_row_stride + h * hd + col) =
          Cell.mk dtype.toTileDType (ofFloat dtype
            (ropeTransformOpaquePair M dtype out_dtype k_ptr cos sin k_row_stride
              cos_row_stride sin_row_stride cos_col_stride sin_col_stride sl hd BACKWARD_PASS
              s (s.pids 0) h col).1) ∧
        f.mem k_ptr (s.pids 0 * k_row_stride + h * hd + col + hd / 2) =
          Cell.mk dtype.toTileDType (ofFloat dtype
            (ropeTransformOpaquePair M dtype out_dtype k_ptr cos sin k_row_stride
              cos_row_stride sin_row_stride cos_col_stride sin_col_stride sl hd BACKWARD_PASS
              s (s.pids 0) h col).2)) := by
  dsimp only [VeriTile.Bench.Repairs.RopeBackwardTransform.Kernels.sourceKernel, TraceSafe, exec]
  have hslNe : sl ≠ 0 := Nat.ne_of_gt hsl
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp]
  · rfl
  intro v_pid hv_pid
  have hv_pid' : v_pid PUnit.unit = s.pids 0 := by rw [hv_pid]
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, and_self]
  · simp only [evalExpr, evalOp, State.setReg_same, bop, numeric, Broadcast.nil, Bind.bind, Option.bind_some, Pure.pure]; rfl
  intro v_qptr hv_qptr
  have hv_qptr' : v_qptr PUnit.unit = (q_ptr, s.pids 0 * q_row_stride) := by
    rw [hv_qptr]; simp only [bop, Broadcast.nil, hv_pid', Nat.zero_add]; rfl
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, and_self]
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric, Broadcast.nil,
      Bind.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_kptr hv_kptr
  have hv_kptr' : v_kptr PUnit.unit = (k_ptr, s.pids 0 * k_row_stride) := by
    rw [hv_kptr]; simp only [bop, Broadcast.nil, hv_pid', Nat.zero_add]; rfl
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, and_self]
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, integralMod,
      numericEq, TileShape.allIndices, List.all_cons, List.all_nil, hslNe,
      decide_false, Bool.not_false, Bool.and_true, ↓reduceIte, Broadcast.nil,
      Bind.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_cri hv_cri
  have hv_cri' : v_cri PUnit.unit = s.pids 0 % sl := by
    rw [hv_cri]; simp only [bop, Broadcast.nil, hv_pid']
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, and_self]
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric, Broadcast.nil,
      Bind.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_cosptr hv_cosptr
  have hv_cosptr' : v_cosptr PUnit.unit = (cos, (s.pids 0 % sl) * cos_row_stride) := by
    rw [hv_cosptr]; simp only [bop, Broadcast.nil, hv_cri', Nat.zero_add]; rfl
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, and_self]
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric, Broadcast.nil,
      Bind.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_sinptr hv_sinptr
  have hv_sinptr' : v_sinptr PUnit.unit = (sin, (s.pids 0 % sl) * sin_row_stride) := by
    rw [hv_sinptr]; simp only [bop, Broadcast.nil, hv_cri', Nat.zero_add]; rfl
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp]
  · rfl
  intro v_coff hv_coff
  have hv_coff' : ∀ i : TileIndex [pad_hd / 2], v_coff i = i.1.val := fun i => by rw [hv_coff]
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, and_self]
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numericLt, natLt, integralFloorDiv,
      Broadcast.scalarR, Broadcast.leftIndex, Broadcast.rightIndex,
      Bind.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_cmask hv_cmask
  have hv_cmask' : ∀ i : TileIndex [pad_hd / 2], v_cmask i = decide (i.1.val < hd / 2) := fun i => by
    rw [hv_cmask]; simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_coff']
  -- 8: cos_row
  have hcos_ptr_ev : ∀ st : State α,
      st.regs .ptr [] "cos" = some v_cosptr → st.regs .nat [pad_hd / 2] "cos_offsets" = some v_coff →
      evalOp M none (.ptrAdd Broadcast.scalarL (.ref .ptr [] "cos")
        (.mul .nat Broadcast.scalarR (.ref .nat [pad_hd / 2] "cos_offsets") (.constNat cos_col_stride))) st =
      some (fun i : TileIndex [pad_hd / 2] => (cos, (s.pids 0 % sl) * cos_row_stride + i.1.val * cos_col_stride)) := by
    intro st h1 h2
    simp only [evalOp, h1, h2, bop, numeric, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind_some, Pure.pure]
    congr 1; funext i; simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_cosptr', hv_coff']
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr]
    refine safeOp_load_ptr_maskOther M none bounds _
      (by simp only [Safety.safeOp, and_self]) (by simp only [Safety.safeOp])
      (by rw [safeOp_broadcast, safeOp_castFloat]; exact safeOp_const M none bounds _ 0)
      (ptrs := fun i : TileIndex [pad_hd / 2] => (cos, (s.pids 0 % sl) * cos_row_stride + i.1.val * cos_col_stride))
      (active := v_cmask)
      (hcos_ptr_ev _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
      (by simp only [evalOp, State.setReg_same]) ?_
    intro i hi; rw [hv_cmask', decide_eq_true_eq] at hi; exact hCosB i.1.val hi i.1.isLt
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, State.setReg_mem,
      bop, numeric, Broadcast.leftIndex, Broadcast.rightIndex,
      Bind.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_cosrow hv_cosrow
  have hv_cosrow' : ∀ i : TileIndex [pad_hd / 2], i.1.val < hd / 2 →
      v_cosrow i = (s.mem cos ((s.pids 0 % sl) * cos_row_stride + i.1.val * cos_col_stride)).read out_dtype.toTileDType := by
    intro i hi; rw [hv_cosrow]
    simp only [hv_cmask', hi, decide_true, ↓reduceIte, bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_cosptr', hv_coff']
  -- 9: sin_row
  have hsin_ptr_ev : ∀ st : State α,
      st.regs .ptr [] "sin" = some v_sinptr → st.regs .nat [pad_hd / 2] "cos_offsets" = some v_coff →
      evalOp M none (.ptrAdd Broadcast.scalarL (.ref .ptr [] "sin")
        (.mul .nat Broadcast.scalarR (.ref .nat [pad_hd / 2] "cos_offsets") (.constNat sin_col_stride))) st =
      some (fun i : TileIndex [pad_hd / 2] => (sin, (s.pids 0 % sl) * sin_row_stride + i.1.val * sin_col_stride)) := by
    intro st h1 h2
    simp only [evalOp, h1, h2, bop, numeric, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind_some, Pure.pure]
    congr 1; funext i; simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_sinptr', hv_coff']
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr]
    refine safeOp_load_ptr_maskOther M none bounds _
      (by simp only [Safety.safeOp, and_self]) (by simp only [Safety.safeOp])
      (by rw [safeOp_broadcast, safeOp_castFloat]; exact safeOp_const M none bounds _ 0)
      (ptrs := fun i : TileIndex [pad_hd / 2] => (sin, (s.pids 0 % sl) * sin_row_stride + i.1.val * sin_col_stride))
      (active := v_cmask)
      (hsin_ptr_ev _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]) ?_
    intro i hi; rw [hv_cmask', decide_eq_true_eq] at hi; exact hSinB i.1.val hi i.1.isLt
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, State.setReg_mem,
      bop, numeric, Broadcast.leftIndex, Broadcast.rightIndex,
      Bind.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_sinrow hv_sinrow
  have hv_sinrow' : ∀ i : TileIndex [pad_hd / 2], i.1.val < hd / 2 →
      v_sinrow i = (s.mem sin ((s.pids 0 % sl) * sin_row_stride + i.1.val * sin_col_stride)).read out_dtype.toTileDType := by
    intro i hi; rw [hv_sinrow]
    simp only [hv_cmask', hi, decide_true, ↓reduceIte, bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_sinptr', hv_coff']
  -- 10..26 via shared suffix!
  refine (fun hsuf => ⟨hsuf.1, ?_⟩) (ropeTransform_suffix_exec M bounds dtype out_dtype q_ptr k_ptr
    (s.pids 0 * q_row_stride) (s.pids 0 * k_row_stride) n_qh n_kh hd pad_n_qh pad_n_kh pad_hd BACKWARD_PASS hqk
    ((((((((((s.setReg "pid" .nat [] v_pid).setReg "q_ptr" .ptr [] v_qptr).setReg "k_ptr" .ptr [] v_kptr).setReg
      "cos_row_idx" .nat [] v_cri).setReg "cos" .ptr [] v_cosptr).setReg "sin" .ptr [] v_sinptr).setReg
      "cos_offsets" .nat [pad_hd / 2] v_coff).setReg "cos_mask" .bool [pad_hd / 2] v_cmask).setReg
      "cos_row" out_dtype.toTileDType [pad_hd / 2] v_cosrow).setReg
      "sin_row" out_dtype.toTileDType [pad_hd / 2] v_sinrow)
    s.mem v_qptr v_kptr v_cosrow v_sinrow rfl
    (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
    (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
    (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
    (by simp only [State.setReg_same])
    hv_qptr' hv_kptr' hQB hKB)
  obtain ⟨f, hf, hfr, hrq, hrk⟩ := hsuf.2
  refine ⟨f, hf, ?_, ?_, ?_⟩
  · intro r o hnot
    exact hfr r o (fun h => hnot (Or.inl h)) (fun h => hnot (Or.inr h))
  · intro h col hh hph hc hpc
    have h1 := hrq h col hh hph hc hpc
    simp only [hv_cosrow' (⟨col, hpc⟩, PUnit.unit) hc, hv_sinrow' (⟨col, hpc⟩, PUnit.unit) hc] at h1
    exact h1
  · intro h col hh hph hc hpc
    have h1 := hrk h col hh hph hc hpc
    simp only [hv_cosrow' (⟨col, hpc⟩, PUnit.unit) hc, hv_sinrow' (⟨col, hpc⟩, PUnit.unit) hc] at h1
    exact h1

/-- Whole-grid invocations for `rope_backward_transform` over 1D grid `[0, n_rows)`. -/
def ropeBackwardTransformJobs {α : Type} [Inhabited α] (M : Algebra α)
    (dtype out_dtype : FloatDType) (q_ptr k_ptr cos sin : RegionName)
    (q_row_stride k_row_stride cos_row_stride sin_row_stride cos_col_stride sin_col_stride
      sl bs n_qh n_kh hd pad_n_qh pad_n_kh pad_hd BLOCK_SIZE : Nat)
    (BACKWARD_PASS : Bool) (n_rows : Nat) : List (Invocation α) :=
  (coords1D n_rows).map fun p =>
    mkInvocation M (VeriTile.Bench.Repairs.RopeBackwardTransform.Kernels.sourceKernel dtype out_dtype
      q_ptr k_ptr cos sin q_row_stride k_row_stride cos_row_stride sin_row_stride
      cos_col_stride sin_col_stride sl bs n_qh n_kh hd pad_n_qh pad_n_kh pad_hd BLOCK_SIZE BACKWARD_PASS)
      (fun a => if a = 0 then p else 0)

def ropeBackwardTransformGridWrites {α : Type} [Inhabited α] (M : Algebra α)
    (dtype out_dtype : FloatDType) (q_ptr k_ptr cos sin : RegionName)
    (q_row_stride k_row_stride cos_row_stride sin_row_stride cos_col_stride sin_col_stride
      sl bs n_qh n_kh hd pad_n_qh pad_n_kh pad_hd BLOCK_SIZE : Nat)
    (BACKWARD_PASS : Bool) (n_rows : Nat) :
    Fin (ropeBackwardTransformJobs M dtype out_dtype q_ptr k_ptr cos sin
      q_row_stride k_row_stride cos_row_stride sin_row_stride cos_col_stride sin_col_stride
      sl bs n_qh n_kh hd pad_n_qh pad_n_kh pad_hd BLOCK_SIZE BACKWARD_PASS n_rows).length →
    RegionName → Nat → Prop :=
  fun i r o =>
    have hlen : (ropeBackwardTransformJobs M dtype out_dtype q_ptr k_ptr cos sin
      q_row_stride k_row_stride cos_row_stride sin_row_stride cos_col_stride sin_col_stride
      sl bs n_qh n_kh hd pad_n_qh pad_n_kh pad_hd BLOCK_SIZE BACKWARD_PASS n_rows).length =
      (coords1D n_rows).length := List.length_map _
    let p := (coords1D n_rows)[i.val]'(hlen ▸ i.isLt)
    ropeTransformProgramWrites q_ptr k_ptr q_row_stride k_row_stride n_qh n_kh hd
      pad_n_qh pad_n_kh pad_hd p r o

/-- **Row 4 (`rope_backward_transform`) whole-grid structural theorem:**
Directly on `RopeBackwardTransform.Kernels.sourceKernel` under arbitrary opaque `Algebra α`. -/
theorem ropeBackwardTransform_structural {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat)
    (dtype out_dtype : FloatDType) (q_ptr k_ptr cos sin : RegionName)
    (q_row_stride k_row_stride cos_row_stride sin_row_stride cos_col_stride sin_col_stride
      sl bs n_qh n_kh hd pad_n_qh pad_n_kh pad_hd BLOCK_SIZE : Nat)
    (BACKWARD_PASS : Bool) (n_rows : Nat)
    (hqk : q_ptr ≠ k_ptr) (hsl : 0 < sl)
    (hQStride : n_qh * hd ≤ q_row_stride) (hKStride : n_kh * hd ≤ k_row_stride)
    (hCosB : ∀ r col, r < sl → col < hd / 2 → col < pad_hd / 2 →
      r * cos_row_stride + col * cos_col_stride < bounds cos)
    (hSinB : ∀ r col, r < sl → col < hd / 2 → col < pad_hd / 2 →
      r * sin_row_stride + col * sin_col_stride < bounds sin)
    (hQB : ∀ row h col, row < n_rows → h < n_qh → h < pad_n_qh → col < hd / 2 → col < pad_hd / 2 →
      row * q_row_stride + h * hd + col + hd / 2 < bounds q_ptr)
    (hKB : ∀ row h col, row < n_rows → h < n_kh → h < pad_n_kh → col < hd / 2 → col < pad_hd / 2 →
      row * k_row_stride + h * hd + col + hd / 2 < bounds k_ptr)
    (initial : State α) :
    let jobs := ropeBackwardTransformJobs M dtype out_dtype q_ptr k_ptr cos sin
      q_row_stride k_row_stride cos_row_stride sin_row_stride cos_col_stride sin_col_stride
      sl bs n_qh n_kh hd pad_n_qh pad_n_kh pad_hd BLOCK_SIZE BACKWARD_PASS n_rows
    let writes := ropeBackwardTransformGridWrites M dtype out_dtype q_ptr k_ptr cos sin
      q_row_stride k_row_stride cos_row_stride sin_row_stride cos_col_stride sin_col_stride
      sl bs n_qh n_kh hd pad_n_qh pad_n_kh pad_hd BLOCK_SIZE BACKWARD_PASS n_rows
    (∀ i : Fin jobs.length, jobs[i].Safe bounds initial) ∧
    ∃ final, Nonempty (OrdinaryRun jobs writes initial final) ∧
      (∀ r o, (∀ i : Fin jobs.length, ¬ writes i r o) → final.mem r o = initial.mem r o) ∧
      (∀ row h col, row < n_rows → h < n_qh → h < pad_n_qh → col < hd / 2 → col < pad_hd / 2 →
        final.mem q_ptr (row * q_row_stride + h * hd + col) =
          Cell.mk dtype.toTileDType (ofFloat dtype
            (ropeTransformOpaquePair M dtype out_dtype q_ptr cos sin q_row_stride
              cos_row_stride sin_row_stride cos_col_stride sin_col_stride sl hd BACKWARD_PASS
              initial row h col).1) ∧
        final.mem q_ptr (row * q_row_stride + h * hd + col + hd / 2) =
          Cell.mk dtype.toTileDType (ofFloat dtype
            (ropeTransformOpaquePair M dtype out_dtype q_ptr cos sin q_row_stride
              cos_row_stride sin_row_stride cos_col_stride sin_col_stride sl hd BACKWARD_PASS
              initial row h col).2)) ∧
      (∀ row h col, row < n_rows → h < n_kh → h < pad_n_kh → col < hd / 2 → col < pad_hd / 2 →
        final.mem k_ptr (row * k_row_stride + h * hd + col) =
          Cell.mk dtype.toTileDType (ofFloat dtype
            (ropeTransformOpaquePair M dtype out_dtype k_ptr cos sin k_row_stride
              cos_row_stride sin_row_stride cos_col_stride sin_col_stride sl hd BACKWARD_PASS
              initial row h col).1) ∧
        final.mem k_ptr (row * k_row_stride + h * hd + col + hd / 2) =
          Cell.mk dtype.toTileDType (ofFloat dtype
            (ropeTransformOpaquePair M dtype out_dtype k_ptr cos sin k_row_stride
              cos_row_stride sin_row_stride cos_col_stride sin_col_stride sl hd BACKWARD_PASS
              initial row h col).2)) := by
  intro jobs writes
  have hlen : jobs.length = (coords1D n_rows).length := List.length_map _
  have hper : ∀ i : Fin jobs.length,
      let p := (coords1D n_rows)[i.val]'(hlen ▸ i.isLt)
      jobs[i].Safe bounds initial ∧
      ∃ f, jobs[i].run initial = some f ∧
        (∀ r o, ¬ writes i r o → f.mem r o = initial.mem r o) ∧
        (∀ h col, h < n_qh → h < pad_n_qh → col < hd / 2 → col < pad_hd / 2 →
          f.mem q_ptr (p * q_row_stride + h * hd + col) =
            Cell.mk dtype.toTileDType (ofFloat dtype
              (ropeTransformOpaquePair M dtype out_dtype q_ptr cos sin q_row_stride
                cos_row_stride sin_row_stride cos_col_stride sin_col_stride sl hd BACKWARD_PASS
                initial p h col).1) ∧
          f.mem q_ptr (p * q_row_stride + h * hd + col + hd / 2) =
            Cell.mk dtype.toTileDType (ofFloat dtype
              (ropeTransformOpaquePair M dtype out_dtype q_ptr cos sin q_row_stride
                cos_row_stride sin_row_stride cos_col_stride sin_col_stride sl hd BACKWARD_PASS
                initial p h col).2)) ∧
        (∀ h col, h < n_kh → h < pad_n_kh → col < hd / 2 → col < pad_hd / 2 →
          f.mem k_ptr (p * k_row_stride + h * hd + col) =
            Cell.mk dtype.toTileDType (ofFloat dtype
              (ropeTransformOpaquePair M dtype out_dtype k_ptr cos sin k_row_stride
                cos_row_stride sin_row_stride cos_col_stride sin_col_stride sl hd BACKWARD_PASS
                initial p h col).1) ∧
          f.mem k_ptr (p * k_row_stride + h * hd + col + hd / 2) =
            Cell.mk dtype.toTileDType (ofFloat dtype
              (ropeTransformOpaquePair M dtype out_dtype k_ptr cos sin k_row_stride
                cos_row_stride sin_row_stride cos_col_stride sin_col_stride sl hd BACKWARD_PASS
                initial p h col).2)) := by
    intro i
    let p := (coords1D n_rows)[i.val]'(hlen ▸ i.isLt)
    have hp : p < n_rows := mem_coords1D.mp (List.getElem_mem _)
    have hjob : jobs[i] = mkInvocation M (VeriTile.Bench.Repairs.RopeBackwardTransform.Kernels.sourceKernel dtype out_dtype
      q_ptr k_ptr cos sin q_row_stride k_row_stride cos_row_stride sin_row_stride
      cos_col_stride sin_col_stride sl bs n_qh n_kh hd pad_n_qh pad_n_kh pad_hd BLOCK_SIZE BACKWARD_PASS)
      (fun a => if a = 0 then p else 0) := List.getElem_map _
    rw [hjob]
    have h1 := ropeBackwardTransform_exec_one M bounds dtype out_dtype q_ptr k_ptr cos sin
      q_row_stride k_row_stride cos_row_stride sin_row_stride cos_col_stride sin_col_stride
      sl bs n_qh n_kh hd pad_n_qh pad_n_kh pad_hd BLOCK_SIZE BACKWARD_PASS hqk hsl
      ((mkInvocation M (VeriTile.Bench.Repairs.RopeBackwardTransform.Kernels.sourceKernel dtype out_dtype
        q_ptr k_ptr cos sin q_row_stride k_row_stride cos_row_stride sin_row_stride
        cos_col_stride sin_col_stride sl bs n_qh n_kh hd pad_n_qh pad_n_kh pad_hd BLOCK_SIZE BACKWARD_PASS)
        (fun a => if a = 0 then p else 0)).initial initial)
      (fun col hc hpc => by simpa only [mkInvocation_initial_pids, ↓reduceIte] using hCosB (p % sl) col (Nat.mod_lt _ hsl) hc hpc)
      (fun col hc hpc => by simpa only [mkInvocation_initial_pids, ↓reduceIte] using hSinB (p % sl) col (Nat.mod_lt _ hsl) hc hpc)
      (fun h col hh hph hc hpc => by simpa only [mkInvocation_initial_pids, ↓reduceIte] using hQB p h col hp hh hph hc hpc)
      (fun h col hh hph hc hpc => by simpa only [mkInvocation_initial_pids, ↓reduceIte] using hKB p h col hp hh hph hc hpc)
    refine ⟨h1.1, ?_⟩
    obtain ⟨f, hf, hfr, hrq, hrk⟩ := h1.2
    refine ⟨f, hf, ?_, ?_, ?_⟩
    · intro r o hnot
      have := hfr r o (by simpa only [mkInvocation_initial_pids, ↓reduceIte] using hnot)
      simpa only [mkInvocation_initial_mem] using this
    · intro h col hh hph hc hpc
      simpa only [mkInvocation_initial_pids, mkInvocation_initial_mem, ↓reduceIte, ropeTransformOpaquePair] using
        hrq h col hh hph hc hpc
    · intro h col hh hph hc hpc
      simpa only [mkInvocation_initial_pids, mkInvocation_initial_mem, ↓reduceIte, ropeTransformOpaquePair] using
        hrk h col hh hph hc hpc
  let rows : Fin jobs.length → State α := fun i => Classical.choose (hper i).2
  have hrows_spec : ∀ i : Fin jobs.length,
      let p := (coords1D n_rows)[i.val]'(hlen ▸ i.isLt)
      jobs[i].run initial = some (rows i) ∧
        (∀ r o, ¬ writes i r o → (rows i).mem r o = initial.mem r o) ∧
        (∀ h col, h < n_qh → h < pad_n_qh → col < hd / 2 → col < pad_hd / 2 →
          (rows i).mem q_ptr (p * q_row_stride + h * hd + col) =
            Cell.mk dtype.toTileDType (ofFloat dtype
              (ropeTransformOpaquePair M dtype out_dtype q_ptr cos sin q_row_stride
                cos_row_stride sin_row_stride cos_col_stride sin_col_stride sl hd BACKWARD_PASS
                initial p h col).1) ∧
          (rows i).mem q_ptr (p * q_row_stride + h * hd + col + hd / 2) =
            Cell.mk dtype.toTileDType (ofFloat dtype
              (ropeTransformOpaquePair M dtype out_dtype q_ptr cos sin q_row_stride
                cos_row_stride sin_row_stride cos_col_stride sin_col_stride sl hd BACKWARD_PASS
                initial p h col).2)) ∧
        (∀ h col, h < n_kh → h < pad_n_kh → col < hd / 2 → col < pad_hd / 2 →
          (rows i).mem k_ptr (p * k_row_stride + h * hd + col) =
            Cell.mk dtype.toTileDType (ofFloat dtype
              (ropeTransformOpaquePair M dtype out_dtype k_ptr cos sin k_row_stride
                cos_row_stride sin_row_stride cos_col_stride sin_col_stride sl hd BACKWARD_PASS
                initial p h col).1) ∧
          (rows i).mem k_ptr (p * k_row_stride + h * hd + col + hd / 2) =
            Cell.mk dtype.toTileDType (ofFloat dtype
              (ropeTransformOpaquePair M dtype out_dtype k_ptr cos sin k_row_stride
                cos_row_stride sin_row_stride cos_col_stride sin_col_stride sl hd BACKWARD_PASS
                initial p h col).2)) :=
    fun i => Classical.choose_spec (hper i).2
  have hdisj : ∀ i j : Fin jobs.length, ∀ r o, writes i r o → writes j r o → i = j := by
    intro i j r o hi hj
    dsimp only [writes, ropeBackwardTransformGridWrites, ropeTransformProgramWrites] at hi hj
    set p₁ := (coords1D n_rows)[i.val]'(hlen ▸ i.isLt)
    set p₂ := (coords1D n_rows)[j.val]'(hlen ▸ j.isLt)
    have hp_eq : p₁ = p₂ := by
      rcases hi with ⟨hr1, h1, c1, hh1, _, hc1, _, ho1⟩ | ⟨hr1, h1, c1, hh1, _, hc1, _, ho1⟩ <;>
      rcases hj with ⟨hr2, h2, c2, hh2, _, hc2, _, ho2⟩ | ⟨hr2, h2, c2, hh2, _, hc2, _, ho2⟩
      · have hb1 : h1 * hd + c1 + hd / 2 < q_row_stride := by
          have : h1 * hd + (c1 + hd / 2) < q_row_stride := linear2_lt hh1 (by omega) hQStride; omega
        have hb2 : h2 * hd + c2 + hd / 2 < q_row_stride := by
          have : h2 * hd + (c2 + hd / 2) < q_row_stride := linear2_lt hh2 (by omega) hQStride; omega
        rcases ho1 with ho1 | ho1 <;> rcases ho2 with ho2 | ho2
        · exact (stride2_inj (by omega : h1 * hd + c1 < q_row_stride) (by omega : h2 * hd + c2 < q_row_stride) (by omega)).1
        · exact (stride2_inj (by omega : h1 * hd + c1 < q_row_stride) hb2 (by omega)).1
        · exact (stride2_inj hb1 (by omega : h2 * hd + c2 < q_row_stride) (by omega)).1
        · exact (stride2_inj hb1 hb2 (by omega)).1
      · exact absurd (hr1.symm.trans hr2) hqk
      · exact absurd (hr2.symm.trans hr1) hqk
      · have hb1 : h1 * hd + c1 + hd / 2 < k_row_stride := by
          have : h1 * hd + (c1 + hd / 2) < k_row_stride := linear2_lt hh1 (by omega) hKStride; omega
        have hb2 : h2 * hd + c2 + hd / 2 < k_row_stride := by
          have : h2 * hd + (c2 + hd / 2) < k_row_stride := linear2_lt hh2 (by omega) hKStride; omega
        rcases ho1 with ho1 | ho1 <;> rcases ho2 with ho2 | ho2
        · exact (stride2_inj (by omega : h1 * hd + c1 < k_row_stride) (by omega : h2 * hd + c2 < k_row_stride) (by omega)).1
        · exact (stride2_inj (by omega : h1 * hd + c1 < k_row_stride) hb2 (by omega)).1
        · exact (stride2_inj hb1 (by omega : h2 * hd + c2 < k_row_stride) (by omega)).1
        · exact (stride2_inj hb1 hb2 (by omega)).1
    exact Fin.ext ((List.Nodup.getElem_inj_iff (coords1D_nodup n_rows)).mp hp_eq)
  let ordRun := OrdinaryRun.of_rows jobs writes initial rows
    (fun i => (hrows_spec i).1) (fun i r o h => (hrows_spec i).2.1 r o h) hdisj
  refine ⟨fun i => (hper i).1, OrdinaryRun.merge writes initial rows, ⟨ordRun⟩, ordRun.frame, ?_, ?_⟩
  · intro row h col hrow hh hph hc hpc
    obtain ⟨idx, hidx_lt, hidx_eq⟩ := List.mem_iff_getElem.mp (mem_coords1D.mpr hrow)
    let i : Fin jobs.length := ⟨idx, hlen.symm ▸ hidx_lt⟩
    have hw1 : writes i q_ptr (row * q_row_stride + h * hd + col) :=
      Or.inl ⟨rfl, h, col, hh, hph, hc, hpc, Or.inl (by simp only [i, hidx_eq])⟩
    have hw2 : writes i q_ptr (row * q_row_stride + h * hd + col + hd / 2) :=
      Or.inl ⟨rfl, h, col, hh, hph, hc, hpc, Or.inr (by simp only [i, hidx_eq])⟩
    have hrb := (hrows_spec i).2.2.1 h col hh hph hc hpc
    simp only [i, hidx_eq] at hrb
    exact ⟨(ordRun.readback i q_ptr _ hw1).trans hrb.1, (ordRun.readback i q_ptr _ hw2).trans hrb.2⟩
  · intro row h col hrow hh hph hc hpc
    obtain ⟨idx, hidx_lt, hidx_eq⟩ := List.mem_iff_getElem.mp (mem_coords1D.mpr hrow)
    let i : Fin jobs.length := ⟨idx, hlen.symm ▸ hidx_lt⟩
    have hw1 : writes i k_ptr (row * k_row_stride + h * hd + col) :=
      Or.inr ⟨rfl, h, col, hh, hph, hc, hpc, Or.inl (by simp only [i, hidx_eq])⟩
    have hw2 : writes i k_ptr (row * k_row_stride + h * hd + col + hd / 2) :=
      Or.inr ⟨rfl, h, col, hh, hph, hc, hpc, Or.inr (by simp only [i, hidx_eq])⟩
    have hrb := (hrows_spec i).2.2.2 h col hh hph hc hpc
    simp only [i, hidx_eq] at hrb
    exact ⟨(ordRun.readback i k_ptr _ hw1).trans hrb.1, (ordRun.readback i k_ptr _ hw2).trans hrb.2⟩

/-- **Row 4 concrete zero-binder witness (`rope_backward_transform`):**
`fp16` storage with `fp32` cos/sin, 2 rows, 2 Q heads, 1 K head, `hd = 4`, backward pass. -/
theorem ropeBackwardTransform_witness :
    let jobs := ropeBackwardTransformJobs unitAlg .fp16 .fp32 "q_ptr" "k_ptr" "cos" "sin"
      8 4 2 2 1 1 2 1 2 1 4 2 2 4 4 Bool.true 2
    let writes := ropeBackwardTransformGridWrites unitAlg .fp16 .fp32 "q_ptr" "k_ptr" "cos" "sin"
      8 4 2 2 1 1 2 1 2 1 4 2 2 4 4 Bool.true 2
    (∀ i : Fin jobs.length, jobs[i].Safe (fun _ => 64) unitState) ∧
    ∃ final, Nonempty (OrdinaryRun jobs writes unitState final) ∧
      (∀ r o, (∀ i : Fin jobs.length, ¬ writes i r o) → final.mem r o = unitState.mem r o) := by
  have h := ropeBackwardTransform_structural unitAlg (fun _ => 64) .fp16 .fp32
    "q_ptr" "k_ptr" "cos" "sin" 8 4 2 2 1 1 2 1 2 1 4 2 2 4 4 Bool.true 2
    (by decide) (by omega) (by omega) (by omega)
    (fun r col hr hc hpc => by dsimp only; omega)
    (fun r col hr hc hpc => by dsimp only; omega)
    (fun row h col hrow hh hph hc hpc => by dsimp only; omega)
    (fun row h col hrow hh hph hc hpc => by dsimp only; omega)
    unitState
  exact ⟨h.1, let ⟨final, hrun, hfr, _, _⟩ := h.2; ⟨final, hrun, hfr⟩⟩

/-! ### Row 6 (`rope_transform`) — `RopeTransform.Kernels.sourceKernel` -/

private theorem ropeTransform_exec_one {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat)
    (dtype out_dtype : FloatDType) (q_ptr k_ptr cos sin : RegionName)
    (q_row_stride k_row_stride cos_row_stride sin_row_stride
      sl bs n_qh n_kh hd pad_n_qh pad_n_kh pad_hd BLOCK_SIZE : Nat)
    (BACKWARD_PASS : Bool) (hqk : q_ptr ≠ k_ptr) (hsl : 0 < sl)
    (s : State α)
    (hCosB : ∀ col, col < hd / 2 → col < pad_hd / 2 →
      (s.pids 0 % sl) * cos_row_stride + col < bounds cos)
    (hSinB : ∀ col, col < hd / 2 → col < pad_hd / 2 →
      (s.pids 0 % sl) * sin_row_stride + col < bounds sin)
    (hQB : ∀ h col, h < n_qh → h < pad_n_qh → col < hd / 2 → col < pad_hd / 2 →
      s.pids 0 * q_row_stride + h * hd + col + hd / 2 < bounds q_ptr)
    (hKB : ∀ h col, h < n_kh → h < pad_n_kh → col < hd / 2 → col < pad_hd / 2 →
      s.pids 0 * k_row_stride + h * hd + col + hd / 2 < bounds k_ptr) :
    let k := VeriTile.Bench.Repairs.RopeTransform.Kernels.sourceKernel dtype out_dtype
      q_ptr k_ptr cos sin q_row_stride k_row_stride cos_row_stride sin_row_stride
      sl bs n_qh n_kh hd pad_n_qh pad_n_kh pad_hd BLOCK_SIZE BACKWARD_PASS
    TraceSafe M bounds k s ∧
    ∃ f, exec M k s = some f ∧
      (∀ r o, ¬ ropeTransformProgramWrites q_ptr k_ptr q_row_stride k_row_stride n_qh n_kh hd
          pad_n_qh pad_n_kh pad_hd (s.pids 0) r o → f.mem r o = s.mem r o) ∧
      (∀ h col, h < n_qh → h < pad_n_qh → col < hd / 2 → col < pad_hd / 2 →
        f.mem q_ptr (s.pids 0 * q_row_stride + h * hd + col) =
          Cell.mk dtype.toTileDType (ofFloat dtype
            (ropeTransformOpaquePair M dtype out_dtype q_ptr cos sin q_row_stride
              cos_row_stride sin_row_stride 1 1 sl hd BACKWARD_PASS s (s.pids 0) h col).1) ∧
        f.mem q_ptr (s.pids 0 * q_row_stride + h * hd + col + hd / 2) =
          Cell.mk dtype.toTileDType (ofFloat dtype
            (ropeTransformOpaquePair M dtype out_dtype q_ptr cos sin q_row_stride
              cos_row_stride sin_row_stride 1 1 sl hd BACKWARD_PASS s (s.pids 0) h col).2)) ∧
      (∀ h col, h < n_kh → h < pad_n_kh → col < hd / 2 → col < pad_hd / 2 →
        f.mem k_ptr (s.pids 0 * k_row_stride + h * hd + col) =
          Cell.mk dtype.toTileDType (ofFloat dtype
            (ropeTransformOpaquePair M dtype out_dtype k_ptr cos sin k_row_stride
              cos_row_stride sin_row_stride 1 1 sl hd BACKWARD_PASS s (s.pids 0) h col).1) ∧
        f.mem k_ptr (s.pids 0 * k_row_stride + h * hd + col + hd / 2) =
          Cell.mk dtype.toTileDType (ofFloat dtype
            (ropeTransformOpaquePair M dtype out_dtype k_ptr cos sin k_row_stride
              cos_row_stride sin_row_stride 1 1 sl hd BACKWARD_PASS s (s.pids 0) h col).2)) := by
  dsimp only [VeriTile.Bench.Repairs.RopeTransform.Kernels.sourceKernel, TraceSafe, exec]
  have hslNe : sl ≠ 0 := Nat.ne_of_gt hsl
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp]
  · rfl
  intro v_pid hv_pid
  have hv_pid' : v_pid PUnit.unit = s.pids 0 := by rw [hv_pid]
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, and_self]
  · simp only [evalExpr, evalOp, State.setReg_same, bop, numeric, Broadcast.nil, Bind.bind, Option.bind_some, Pure.pure]; rfl
  intro v_qptr hv_qptr
  have hv_qptr' : v_qptr PUnit.unit = (q_ptr, s.pids 0 * q_row_stride) := by
    rw [hv_qptr]; simp only [bop, Broadcast.nil, hv_pid', Nat.zero_add]; rfl
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, and_self]
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric, Broadcast.nil,
      Bind.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_kptr hv_kptr
  have hv_kptr' : v_kptr PUnit.unit = (k_ptr, s.pids 0 * k_row_stride) := by
    rw [hv_kptr]; simp only [bop, Broadcast.nil, hv_pid', Nat.zero_add]; rfl
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, and_self]
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, integralMod,
      numericEq, TileShape.allIndices, List.all_cons, List.all_nil, hslNe,
      decide_false, Bool.not_false, Bool.and_true, ↓reduceIte, Broadcast.nil,
      Bind.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_cri hv_cri
  have hv_cri' : v_cri PUnit.unit = s.pids 0 % sl := by
    rw [hv_cri]; simp only [bop, Broadcast.nil, hv_pid']
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, and_self]
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric, Broadcast.nil,
      Bind.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_cosptr hv_cosptr
  have hv_cosptr' : v_cosptr PUnit.unit = (cos, (s.pids 0 % sl) * cos_row_stride) := by
    rw [hv_cosptr]; simp only [bop, Broadcast.nil, hv_cri', Nat.zero_add]; rfl
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, and_self]
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric, Broadcast.nil,
      Bind.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_sinptr hv_sinptr
  have hv_sinptr' : v_sinptr PUnit.unit = (sin, (s.pids 0 % sl) * sin_row_stride) := by
    rw [hv_sinptr]; simp only [bop, Broadcast.nil, hv_cri', Nat.zero_add]; rfl
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp]
  · rfl
  intro v_coff hv_coff
  have hv_coff' : ∀ i : TileIndex [pad_hd / 2], v_coff i = i.1.val := fun i => by rw [hv_coff]
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, and_self]
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numericLt, natLt, integralFloorDiv,
      Broadcast.scalarR, Broadcast.leftIndex, Broadcast.rightIndex,
      Bind.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_cmask hv_cmask
  have hv_cmask' : ∀ i : TileIndex [pad_hd / 2], v_cmask i = decide (i.1.val < hd / 2) := fun i => by
    rw [hv_cmask]; simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_coff']
  -- 8: cos_row
  have hcos_ptr_ev : ∀ st : State α,
      st.regs .ptr [] "cos" = some v_cosptr → st.regs .nat [pad_hd / 2] "cos_offsets" = some v_coff →
      evalOp M none (.ptrAdd Broadcast.scalarL (.ref .ptr [] "cos") (.ref .nat [pad_hd / 2] "cos_offsets")) st =
      some (fun i : TileIndex [pad_hd / 2] => (cos, (s.pids 0 % sl) * cos_row_stride + i.1.val)) := by
    intro st h1 h2
    simp only [evalOp, h1, h2, bop, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind_some, Pure.pure]
    congr 1; funext i; simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_cosptr', hv_coff']
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr]
    refine safeOp_load_ptr_maskOther M none bounds _
      (by simp only [Safety.safeOp, and_self]) (by simp only [Safety.safeOp])
      (by rw [safeOp_broadcast, safeOp_castFloat]; exact safeOp_const M none bounds _ 0)
      (ptrs := fun i : TileIndex [pad_hd / 2] => (cos, (s.pids 0 % sl) * cos_row_stride + i.1.val))
      (active := v_cmask)
      (hcos_ptr_ev _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
      (by simp only [evalOp, State.setReg_same]) ?_
    intro i hi; rw [hv_cmask', decide_eq_true_eq] at hi; exact hCosB i.1.val hi i.1.isLt
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, State.setReg_mem,
      bop, Broadcast.leftIndex, Broadcast.rightIndex,
      Bind.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_cosrow hv_cosrow
  have hv_cosrow' : ∀ i : TileIndex [pad_hd / 2], i.1.val < hd / 2 →
      v_cosrow i = (s.mem cos ((s.pids 0 % sl) * cos_row_stride + i.1.val)).read out_dtype.toTileDType := by
    intro i hi; rw [hv_cosrow]
    simp only [hv_cmask', hi, decide_true, ↓reduceIte, bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_cosptr', hv_coff']
  -- 9: sin_row
  have hsin_ptr_ev : ∀ st : State α,
      st.regs .ptr [] "sin" = some v_sinptr → st.regs .nat [pad_hd / 2] "cos_offsets" = some v_coff →
      evalOp M none (.ptrAdd Broadcast.scalarL (.ref .ptr [] "sin") (.ref .nat [pad_hd / 2] "cos_offsets")) st =
      some (fun i : TileIndex [pad_hd / 2] => (sin, (s.pids 0 % sl) * sin_row_stride + i.1.val)) := by
    intro st h1 h2
    simp only [evalOp, h1, h2, bop, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind_some, Pure.pure]
    congr 1; funext i; simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_sinptr', hv_coff']
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr]
    refine safeOp_load_ptr_maskOther M none bounds _
      (by simp only [Safety.safeOp, and_self]) (by simp only [Safety.safeOp])
      (by rw [safeOp_broadcast, safeOp_castFloat]; exact safeOp_const M none bounds _ 0)
      (ptrs := fun i : TileIndex [pad_hd / 2] => (sin, (s.pids 0 % sl) * sin_row_stride + i.1.val))
      (active := v_cmask)
      (hsin_ptr_ev _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]) ?_
    intro i hi; rw [hv_cmask', decide_eq_true_eq] at hi; exact hSinB i.1.val hi i.1.isLt
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, State.setReg_mem,
      bop, Broadcast.leftIndex, Broadcast.rightIndex,
      Bind.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_sinrow hv_sinrow
  have hv_sinrow' : ∀ i : TileIndex [pad_hd / 2], i.1.val < hd / 2 →
      v_sinrow i = (s.mem sin ((s.pids 0 % sl) * sin_row_stride + i.1.val)).read out_dtype.toTileDType := by
    intro i hi; rw [hv_sinrow]
    simp only [hv_cmask', hi, decide_true, ↓reduceIte, bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_sinptr', hv_coff']
  -- 10..26 via shared suffix!
  refine (fun hsuf => ⟨hsuf.1, ?_⟩) (ropeTransform_suffix_exec M bounds dtype out_dtype q_ptr k_ptr
    (s.pids 0 * q_row_stride) (s.pids 0 * k_row_stride) n_qh n_kh hd pad_n_qh pad_n_kh pad_hd BACKWARD_PASS hqk
    ((((((((((s.setReg "pid" .nat [] v_pid).setReg "q_ptr" .ptr [] v_qptr).setReg "k_ptr" .ptr [] v_kptr).setReg
      "cos_row_idx" .nat [] v_cri).setReg "cos" .ptr [] v_cosptr).setReg "sin" .ptr [] v_sinptr).setReg
      "cos_offsets" .nat [pad_hd / 2] v_coff).setReg "cos_mask" .bool [pad_hd / 2] v_cmask).setReg
      "cos_row" out_dtype.toTileDType [pad_hd / 2] v_cosrow).setReg
      "sin_row" out_dtype.toTileDType [pad_hd / 2] v_sinrow)
    s.mem v_qptr v_kptr v_cosrow v_sinrow rfl
    (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
    (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
    (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
    (by simp only [State.setReg_same])
    hv_qptr' hv_kptr' hQB hKB)
  obtain ⟨f, hf, hfr, hrq, hrk⟩ := hsuf.2
  refine ⟨f, hf, ?_, ?_, ?_⟩
  · intro r o hnot
    exact hfr r o (fun h => hnot (Or.inl h)) (fun h => hnot (Or.inr h))
  · intro h col hh hph hc hpc
    have h1 := hrq h col hh hph hc hpc
    simp only [hv_cosrow' (⟨col, hpc⟩, PUnit.unit) hc, hv_sinrow' (⟨col, hpc⟩, PUnit.unit) hc] at h1
    simpa only [ropeTransformOpaquePair, Nat.mul_one] using h1
  · intro h col hh hph hc hpc
    have h1 := hrk h col hh hph hc hpc
    simp only [hv_cosrow' (⟨col, hpc⟩, PUnit.unit) hc, hv_sinrow' (⟨col, hpc⟩, PUnit.unit) hc] at h1
    simpa only [ropeTransformOpaquePair, Nat.mul_one] using h1

/-- Whole-grid invocations for `rope_transform` over 1D grid `[0, n_rows)`. -/
def ropeTransformJobs {α : Type} [Inhabited α] (M : Algebra α)
    (dtype out_dtype : FloatDType) (q_ptr k_ptr cos sin : RegionName)
    (q_row_stride k_row_stride cos_row_stride sin_row_stride
      sl bs n_qh n_kh hd pad_n_qh pad_n_kh pad_hd BLOCK_SIZE : Nat)
    (BACKWARD_PASS : Bool) (n_rows : Nat) : List (Invocation α) :=
  (coords1D n_rows).map fun p =>
    mkInvocation M (VeriTile.Bench.Repairs.RopeTransform.Kernels.sourceKernel dtype out_dtype
      q_ptr k_ptr cos sin q_row_stride k_row_stride cos_row_stride sin_row_stride
      sl bs n_qh n_kh hd pad_n_qh pad_n_kh pad_hd BLOCK_SIZE BACKWARD_PASS)
      (fun a => if a = 0 then p else 0)

def ropeTransformGridWrites {α : Type} [Inhabited α] (M : Algebra α)
    (dtype out_dtype : FloatDType) (q_ptr k_ptr cos sin : RegionName)
    (q_row_stride k_row_stride cos_row_stride sin_row_stride
      sl bs n_qh n_kh hd pad_n_qh pad_n_kh pad_hd BLOCK_SIZE : Nat)
    (BACKWARD_PASS : Bool) (n_rows : Nat) :
    Fin (ropeTransformJobs M dtype out_dtype q_ptr k_ptr cos sin
      q_row_stride k_row_stride cos_row_stride sin_row_stride
      sl bs n_qh n_kh hd pad_n_qh pad_n_kh pad_hd BLOCK_SIZE BACKWARD_PASS n_rows).length →
    RegionName → Nat → Prop :=
  fun i r o =>
    have hlen : (ropeTransformJobs M dtype out_dtype q_ptr k_ptr cos sin
      q_row_stride k_row_stride cos_row_stride sin_row_stride
      sl bs n_qh n_kh hd pad_n_qh pad_n_kh pad_hd BLOCK_SIZE BACKWARD_PASS n_rows).length =
      (coords1D n_rows).length := List.length_map _
    let p := (coords1D n_rows)[i.val]'(hlen ▸ i.isLt)
    ropeTransformProgramWrites q_ptr k_ptr q_row_stride k_row_stride n_qh n_kh hd
      pad_n_qh pad_n_kh pad_hd p r o

/-- **Row 6 (`rope_transform`) whole-grid structural theorem:**
Directly on `RopeTransform.Kernels.sourceKernel` under arbitrary opaque `Algebra α`. -/
theorem ropeTransform_structural {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat)
    (dtype out_dtype : FloatDType) (q_ptr k_ptr cos sin : RegionName)
    (q_row_stride k_row_stride cos_row_stride sin_row_stride
      sl bs n_qh n_kh hd pad_n_qh pad_n_kh pad_hd BLOCK_SIZE : Nat)
    (BACKWARD_PASS : Bool) (n_rows : Nat)
    (hqk : q_ptr ≠ k_ptr) (hsl : 0 < sl)
    (hQStride : n_qh * hd ≤ q_row_stride) (hKStride : n_kh * hd ≤ k_row_stride)
    (hCosB : ∀ r col, r < sl → col < hd / 2 → col < pad_hd / 2 →
      r * cos_row_stride + col < bounds cos)
    (hSinB : ∀ r col, r < sl → col < hd / 2 → col < pad_hd / 2 →
      r * sin_row_stride + col < bounds sin)
    (hQB : ∀ row h col, row < n_rows → h < n_qh → h < pad_n_qh → col < hd / 2 → col < pad_hd / 2 →
      row * q_row_stride + h * hd + col + hd / 2 < bounds q_ptr)
    (hKB : ∀ row h col, row < n_rows → h < n_kh → h < pad_n_kh → col < hd / 2 → col < pad_hd / 2 →
      row * k_row_stride + h * hd + col + hd / 2 < bounds k_ptr)
    (initial : State α) :
    let jobs := ropeTransformJobs M dtype out_dtype q_ptr k_ptr cos sin
      q_row_stride k_row_stride cos_row_stride sin_row_stride
      sl bs n_qh n_kh hd pad_n_qh pad_n_kh pad_hd BLOCK_SIZE BACKWARD_PASS n_rows
    let writes := ropeTransformGridWrites M dtype out_dtype q_ptr k_ptr cos sin
      q_row_stride k_row_stride cos_row_stride sin_row_stride
      sl bs n_qh n_kh hd pad_n_qh pad_n_kh pad_hd BLOCK_SIZE BACKWARD_PASS n_rows
    (∀ i : Fin jobs.length, jobs[i].Safe bounds initial) ∧
    ∃ final, Nonempty (OrdinaryRun jobs writes initial final) ∧
      (∀ r o, (∀ i : Fin jobs.length, ¬ writes i r o) → final.mem r o = initial.mem r o) ∧
      (∀ row h col, row < n_rows → h < n_qh → h < pad_n_qh → col < hd / 2 → col < pad_hd / 2 →
        final.mem q_ptr (row * q_row_stride + h * hd + col) =
          Cell.mk dtype.toTileDType (ofFloat dtype
            (ropeTransformOpaquePair M dtype out_dtype q_ptr cos sin q_row_stride
              cos_row_stride sin_row_stride 1 1 sl hd BACKWARD_PASS initial row h col).1) ∧
        final.mem q_ptr (row * q_row_stride + h * hd + col + hd / 2) =
          Cell.mk dtype.toTileDType (ofFloat dtype
            (ropeTransformOpaquePair M dtype out_dtype q_ptr cos sin q_row_stride
              cos_row_stride sin_row_stride 1 1 sl hd BACKWARD_PASS initial row h col).2)) ∧
      (∀ row h col, row < n_rows → h < n_kh → h < pad_n_kh → col < hd / 2 → col < pad_hd / 2 →
        final.mem k_ptr (row * k_row_stride + h * hd + col) =
          Cell.mk dtype.toTileDType (ofFloat dtype
            (ropeTransformOpaquePair M dtype out_dtype k_ptr cos sin k_row_stride
              cos_row_stride sin_row_stride 1 1 sl hd BACKWARD_PASS initial row h col).1) ∧
        final.mem k_ptr (row * k_row_stride + h * hd + col + hd / 2) =
          Cell.mk dtype.toTileDType (ofFloat dtype
            (ropeTransformOpaquePair M dtype out_dtype k_ptr cos sin k_row_stride
              cos_row_stride sin_row_stride 1 1 sl hd BACKWARD_PASS initial row h col).2)) := by
  intro jobs writes
  have hlen : jobs.length = (coords1D n_rows).length := List.length_map _
  have hper : ∀ i : Fin jobs.length,
      let p := (coords1D n_rows)[i.val]'(hlen ▸ i.isLt)
      jobs[i].Safe bounds initial ∧
      ∃ f, jobs[i].run initial = some f ∧
        (∀ r o, ¬ writes i r o → f.mem r o = initial.mem r o) ∧
        (∀ h col, h < n_qh → h < pad_n_qh → col < hd / 2 → col < pad_hd / 2 →
          f.mem q_ptr (p * q_row_stride + h * hd + col) =
            Cell.mk dtype.toTileDType (ofFloat dtype
              (ropeTransformOpaquePair M dtype out_dtype q_ptr cos sin q_row_stride
                cos_row_stride sin_row_stride 1 1 sl hd BACKWARD_PASS initial p h col).1) ∧
          f.mem q_ptr (p * q_row_stride + h * hd + col + hd / 2) =
            Cell.mk dtype.toTileDType (ofFloat dtype
              (ropeTransformOpaquePair M dtype out_dtype q_ptr cos sin q_row_stride
                cos_row_stride sin_row_stride 1 1 sl hd BACKWARD_PASS initial p h col).2)) ∧
        (∀ h col, h < n_kh → h < pad_n_kh → col < hd / 2 → col < pad_hd / 2 →
          f.mem k_ptr (p * k_row_stride + h * hd + col) =
            Cell.mk dtype.toTileDType (ofFloat dtype
              (ropeTransformOpaquePair M dtype out_dtype k_ptr cos sin k_row_stride
                cos_row_stride sin_row_stride 1 1 sl hd BACKWARD_PASS initial p h col).1) ∧
          f.mem k_ptr (p * k_row_stride + h * hd + col + hd / 2) =
            Cell.mk dtype.toTileDType (ofFloat dtype
              (ropeTransformOpaquePair M dtype out_dtype k_ptr cos sin k_row_stride
                cos_row_stride sin_row_stride 1 1 sl hd BACKWARD_PASS initial p h col).2)) := by
    intro i
    let p := (coords1D n_rows)[i.val]'(hlen ▸ i.isLt)
    have hp : p < n_rows := mem_coords1D.mp (List.getElem_mem _)
    have hjob : jobs[i] = mkInvocation M (VeriTile.Bench.Repairs.RopeTransform.Kernels.sourceKernel dtype out_dtype
      q_ptr k_ptr cos sin q_row_stride k_row_stride cos_row_stride sin_row_stride
      sl bs n_qh n_kh hd pad_n_qh pad_n_kh pad_hd BLOCK_SIZE BACKWARD_PASS)
      (fun a => if a = 0 then p else 0) := List.getElem_map _
    rw [hjob]
    have h1 := ropeTransform_exec_one M bounds dtype out_dtype q_ptr k_ptr cos sin
      q_row_stride k_row_stride cos_row_stride sin_row_stride
      sl bs n_qh n_kh hd pad_n_qh pad_n_kh pad_hd BLOCK_SIZE BACKWARD_PASS hqk hsl
      ((mkInvocation M (VeriTile.Bench.Repairs.RopeTransform.Kernels.sourceKernel dtype out_dtype
        q_ptr k_ptr cos sin q_row_stride k_row_stride cos_row_stride sin_row_stride
        sl bs n_qh n_kh hd pad_n_qh pad_n_kh pad_hd BLOCK_SIZE BACKWARD_PASS)
        (fun a => if a = 0 then p else 0)).initial initial)
      (fun col hc hpc => by simpa only [mkInvocation_initial_pids, ↓reduceIte] using hCosB (p % sl) col (Nat.mod_lt _ hsl) hc hpc)
      (fun col hc hpc => by simpa only [mkInvocation_initial_pids, ↓reduceIte] using hSinB (p % sl) col (Nat.mod_lt _ hsl) hc hpc)
      (fun h col hh hph hc hpc => by simpa only [mkInvocation_initial_pids, ↓reduceIte] using hQB p h col hp hh hph hc hpc)
      (fun h col hh hph hc hpc => by simpa only [mkInvocation_initial_pids, ↓reduceIte] using hKB p h col hp hh hph hc hpc)
    refine ⟨h1.1, ?_⟩
    obtain ⟨f, hf, hfr, hrq, hrk⟩ := h1.2
    refine ⟨f, hf, ?_, ?_, ?_⟩
    · intro r o hnot
      have := hfr r o (by simpa only [mkInvocation_initial_pids, ↓reduceIte] using hnot)
      simpa only [mkInvocation_initial_mem] using this
    · intro h col hh hph hc hpc
      simpa only [mkInvocation_initial_pids, mkInvocation_initial_mem, ↓reduceIte, ropeTransformOpaquePair] using
        hrq h col hh hph hc hpc
    · intro h col hh hph hc hpc
      simpa only [mkInvocation_initial_pids, mkInvocation_initial_mem, ↓reduceIte, ropeTransformOpaquePair] using
        hrk h col hh hph hc hpc
  let rows : Fin jobs.length → State α := fun i => Classical.choose (hper i).2
  have hrows_spec : ∀ i : Fin jobs.length,
      let p := (coords1D n_rows)[i.val]'(hlen ▸ i.isLt)
      jobs[i].run initial = some (rows i) ∧
        (∀ r o, ¬ writes i r o → (rows i).mem r o = initial.mem r o) ∧
        (∀ h col, h < n_qh → h < pad_n_qh → col < hd / 2 → col < pad_hd / 2 →
          (rows i).mem q_ptr (p * q_row_stride + h * hd + col) =
            Cell.mk dtype.toTileDType (ofFloat dtype
              (ropeTransformOpaquePair M dtype out_dtype q_ptr cos sin q_row_stride
                cos_row_stride sin_row_stride 1 1 sl hd BACKWARD_PASS initial p h col).1) ∧
          (rows i).mem q_ptr (p * q_row_stride + h * hd + col + hd / 2) =
            Cell.mk dtype.toTileDType (ofFloat dtype
              (ropeTransformOpaquePair M dtype out_dtype q_ptr cos sin q_row_stride
                cos_row_stride sin_row_stride 1 1 sl hd BACKWARD_PASS initial p h col).2)) ∧
        (∀ h col, h < n_kh → h < pad_n_kh → col < hd / 2 → col < pad_hd / 2 →
          (rows i).mem k_ptr (p * k_row_stride + h * hd + col) =
            Cell.mk dtype.toTileDType (ofFloat dtype
              (ropeTransformOpaquePair M dtype out_dtype k_ptr cos sin k_row_stride
                cos_row_stride sin_row_stride 1 1 sl hd BACKWARD_PASS initial p h col).1) ∧
          (rows i).mem k_ptr (p * k_row_stride + h * hd + col + hd / 2) =
            Cell.mk dtype.toTileDType (ofFloat dtype
              (ropeTransformOpaquePair M dtype out_dtype k_ptr cos sin k_row_stride
                cos_row_stride sin_row_stride 1 1 sl hd BACKWARD_PASS initial p h col).2)) :=
    fun i => Classical.choose_spec (hper i).2
  have hdisj : ∀ i j : Fin jobs.length, ∀ r o, writes i r o → writes j r o → i = j := by
    intro i j r o hi hj
    dsimp only [writes, ropeTransformGridWrites, ropeTransformProgramWrites] at hi hj
    set p₁ := (coords1D n_rows)[i.val]'(hlen ▸ i.isLt)
    set p₂ := (coords1D n_rows)[j.val]'(hlen ▸ j.isLt)
    have hp_eq : p₁ = p₂ := by
      rcases hi with ⟨hr1, h1, c1, hh1, _, hc1, _, ho1⟩ | ⟨hr1, h1, c1, hh1, _, hc1, _, ho1⟩ <;>
      rcases hj with ⟨hr2, h2, c2, hh2, _, hc2, _, ho2⟩ | ⟨hr2, h2, c2, hh2, _, hc2, _, ho2⟩
      · have hb1 : h1 * hd + c1 + hd / 2 < q_row_stride := by
          have : h1 * hd + (c1 + hd / 2) < q_row_stride := linear2_lt hh1 (by omega) hQStride; omega
        have hb2 : h2 * hd + c2 + hd / 2 < q_row_stride := by
          have : h2 * hd + (c2 + hd / 2) < q_row_stride := linear2_lt hh2 (by omega) hQStride; omega
        rcases ho1 with ho1 | ho1 <;> rcases ho2 with ho2 | ho2
        · exact (stride2_inj (by omega : h1 * hd + c1 < q_row_stride) (by omega : h2 * hd + c2 < q_row_stride) (by omega)).1
        · exact (stride2_inj (by omega : h1 * hd + c1 < q_row_stride) hb2 (by omega)).1
        · exact (stride2_inj hb1 (by omega : h2 * hd + c2 < q_row_stride) (by omega)).1
        · exact (stride2_inj hb1 hb2 (by omega)).1
      · exact absurd (hr1.symm.trans hr2) hqk
      · exact absurd (hr2.symm.trans hr1) hqk
      · have hb1 : h1 * hd + c1 + hd / 2 < k_row_stride := by
          have : h1 * hd + (c1 + hd / 2) < k_row_stride := linear2_lt hh1 (by omega) hKStride; omega
        have hb2 : h2 * hd + c2 + hd / 2 < k_row_stride := by
          have : h2 * hd + (c2 + hd / 2) < k_row_stride := linear2_lt hh2 (by omega) hKStride; omega
        rcases ho1 with ho1 | ho1 <;> rcases ho2 with ho2 | ho2
        · exact (stride2_inj (by omega : h1 * hd + c1 < k_row_stride) (by omega : h2 * hd + c2 < k_row_stride) (by omega)).1
        · exact (stride2_inj (by omega : h1 * hd + c1 < k_row_stride) hb2 (by omega)).1
        · exact (stride2_inj hb1 (by omega : h2 * hd + c2 < k_row_stride) (by omega)).1
        · exact (stride2_inj hb1 hb2 (by omega)).1
    exact Fin.ext ((List.Nodup.getElem_inj_iff (coords1D_nodup n_rows)).mp hp_eq)
  let ordRun := OrdinaryRun.of_rows jobs writes initial rows
    (fun i => (hrows_spec i).1) (fun i r o h => (hrows_spec i).2.1 r o h) hdisj
  refine ⟨fun i => (hper i).1, OrdinaryRun.merge writes initial rows, ⟨ordRun⟩, ordRun.frame, ?_, ?_⟩
  · intro row h col hrow hh hph hc hpc
    obtain ⟨idx, hidx_lt, hidx_eq⟩ := List.mem_iff_getElem.mp (mem_coords1D.mpr hrow)
    let i : Fin jobs.length := ⟨idx, hlen.symm ▸ hidx_lt⟩
    have hw1 : writes i q_ptr (row * q_row_stride + h * hd + col) :=
      Or.inl ⟨rfl, h, col, hh, hph, hc, hpc, Or.inl (by simp only [i, hidx_eq])⟩
    have hw2 : writes i q_ptr (row * q_row_stride + h * hd + col + hd / 2) :=
      Or.inl ⟨rfl, h, col, hh, hph, hc, hpc, Or.inr (by simp only [i, hidx_eq])⟩
    have hrb := (hrows_spec i).2.2.1 h col hh hph hc hpc
    simp only [i, hidx_eq] at hrb
    exact ⟨(ordRun.readback i q_ptr _ hw1).trans hrb.1, (ordRun.readback i q_ptr _ hw2).trans hrb.2⟩
  · intro row h col hrow hh hph hc hpc
    obtain ⟨idx, hidx_lt, hidx_eq⟩ := List.mem_iff_getElem.mp (mem_coords1D.mpr hrow)
    let i : Fin jobs.length := ⟨idx, hlen.symm ▸ hidx_lt⟩
    have hw1 : writes i k_ptr (row * k_row_stride + h * hd + col) :=
      Or.inr ⟨rfl, h, col, hh, hph, hc, hpc, Or.inl (by simp only [i, hidx_eq])⟩
    have hw2 : writes i k_ptr (row * k_row_stride + h * hd + col + hd / 2) :=
      Or.inr ⟨rfl, h, col, hh, hph, hc, hpc, Or.inr (by simp only [i, hidx_eq])⟩
    have hrb := (hrows_spec i).2.2.2 h col hh hph hc hpc
    simp only [i, hidx_eq] at hrb
    exact ⟨(ordRun.readback i k_ptr _ hw1).trans hrb.1, (ordRun.readback i k_ptr _ hw2).trans hrb.2⟩

/-- **Row 6 concrete zero-binder witness (`rope_transform`):**
`bf16` storage with `fp32` cos/sin, 2 rows, 2 Q heads, 1 K head, `hd = 4`, forward pass. -/
theorem ropeTransform_witness :
    let jobs := ropeTransformJobs unitAlg .bf16 .fp32 "q_ptr" "k_ptr" "cos" "sin"
      8 4 2 2 2 1 2 1 4 2 2 4 4 Bool.false 2
    let writes := ropeTransformGridWrites unitAlg .bf16 .fp32 "q_ptr" "k_ptr" "cos" "sin"
      8 4 2 2 2 1 2 1 4 2 2 4 4 Bool.false 2
    (∀ i : Fin jobs.length, jobs[i].Safe (fun _ => 64) unitState) ∧
    ∃ final, Nonempty (OrdinaryRun jobs writes unitState final) ∧
      (∀ r o, (∀ i : Fin jobs.length, ¬ writes i r o) → final.mem r o = unitState.mem r o) := by
  have h := ropeTransform_structural unitAlg (fun _ => 64) .bf16 .fp32
    "q_ptr" "k_ptr" "cos" "sin" 8 4 2 2 2 1 2 1 4 2 2 4 4 Bool.false 2
    (by decide) (by omega) (by omega) (by omega)
    (fun r col hr hc hpc => by dsimp only; omega)
    (fun r col hr hc hpc => by dsimp only; omega)
    (fun row h col hrow hh hph hc hpc => by dsimp only; omega)
    (fun row h col hrow hh hph hc hpc => by dsimp only; omega)
    unitState
  exact ⟨h.1, let ⟨final, hrun, hfr, _, _⟩ := h.2; ⟨final, hrun, hfr⟩⟩


/-! ## Section 6: Row 7 (`rotary_emb`) — `RotaryEmb.Kernels.sourceKernel` -/

/-- Opaque output pair for `rotary_emb` (`Q` or `K` at `(seq, head, d)`). -/
def rotaryEmbOpaquePair {α : Type} [Inhabited α] (M : Algebra α)
    (R Cos Sin : RegionName)
    (stride_rbs stride_rh stride_rd stride_cosbs stride_cosd stride_sinbs stride_sind : Nat)
    (s : State α) (seq head d : Nat) : α × α :=
  let r0 := M.fp32Load ((s.mem R (seq * stride_rbs + head * stride_rh + (2 * d) * stride_rd)).read .real)
  let r1 := M.fp32Load ((s.mem R (seq * stride_rbs + head * stride_rh + (2 * d + 1) * stride_rd)).read .real)
  let c0 := M.fp32Load ((s.mem Cos (seq * stride_cosbs + (2 * d) * stride_cosd)).read .real)
  let s0 := M.fp32Load ((s.mem Sin (seq * stride_sinbs + (2 * d) * stride_sind)).read .real)
  let c1 := M.fp32Load ((s.mem Cos (seq * stride_cosbs + (2 * d + 1) * stride_cosd)).read .real)
  let s1 := M.fp32Load ((s.mem Sin (seq * stride_sinbs + (2 * d + 1) * stride_sind)).read .real)
  (M.binary (some .fp32) .real .sub (M.binary (some .fp32) .real .mul r0 c0) (M.binary (some .fp32) .real .mul r1 s0),
   M.binary (some .fp32) .real .add (M.binary (some .fp32) .real .mul r0 s1) (M.binary (some .fp32) .real .mul r1 c1))

/-- Per-program write footprint for `rotary_emb` at 2D pid `(headBlk, seqBlk)`. -/
def rotaryEmbProgramWrites (p : VeriTile.Bench.Repairs.RotaryEmb.Kernels.Layout)
    (headBlk seqBlk : Nat) (r : RegionName) (o : Nat) : Prop :=
  (r = p.Q ∧ ∃ si hi di, si < p.BLOCK_SEQ ∧ hi < p.BLOCK_HEAD ∧ di < p.BLOCK_PAIRS ∧
    seqBlk * p.BLOCK_SEQ + si < p.max_total_len ∧
    headBlk * p.BLOCK_HEAD + hi < p.HEAD_Q ∧
    2 * di + 1 < p.ROTARY_DIM ∧
    (o = (seqBlk * p.BLOCK_SEQ + si) * p.stride_qbs + (headBlk * p.BLOCK_HEAD + hi) * p.stride_qh + (2 * di) * p.stride_qd ∨
     o = (seqBlk * p.BLOCK_SEQ + si) * p.stride_qbs + (headBlk * p.BLOCK_HEAD + hi) * p.stride_qh + (2 * di + 1) * p.stride_qd)) ∨
  (r = p.K ∧ ∃ si hi di, si < p.BLOCK_SEQ ∧ hi < p.BLOCK_HEAD ∧ di < p.BLOCK_PAIRS ∧
    seqBlk * p.BLOCK_SEQ + si < p.max_total_len ∧
    headBlk * p.BLOCK_HEAD + hi < p.HEAD_K ∧
    2 * di + 1 < p.ROTARY_DIM ∧
    (o = (seqBlk * p.BLOCK_SEQ + si) * p.stride_kbs + (headBlk * p.BLOCK_HEAD + hi) * p.stride_kh + (2 * di) * p.stride_kd ∨
     o = (seqBlk * p.BLOCK_SEQ + si) * p.stride_kbs + (headBlk * p.BLOCK_HEAD + hi) * p.stride_kh + (2 * di + 1) * p.stride_kd))

/-- Three-level stride-separation injectivity for `rotary_emb`. -/
private theorem rotaryEmb_offset_inj {s1 s2 h1 h2 d1 d2 b1 b2 stride_bs stride_h stride_d headBound rotDim : Nat}
    (hsd : 0 < stride_d) (hsh : rotDim * stride_d ≤ stride_h) (hsbs : headBound * stride_h ≤ stride_bs)
    (hh1 : h1 < headBound) (hh2 : h2 < headBound)
    (hd1 : 2 * d1 + 1 < rotDim) (hd2 : 2 * d2 + 1 < rotDim)
    (hb1 : b1 ≤ 1) (hb2 : b2 ≤ 1)
    (heq : s1 * stride_bs + h1 * stride_h + (2 * d1 + b1) * stride_d =
           s2 * stride_bs + h2 * stride_h + (2 * d2 + b2) * stride_d) :
    s1 = s2 ∧ h1 = h2 ∧ d1 = d2 ∧ b1 = b2 := by
  have h1d : (2 * d1 + b1) * stride_d < stride_h := by
    have : 2 * d1 + b1 < rotDim := by omega
    calc (2 * d1 + b1) * stride_d < rotDim * stride_d := Nat.mul_lt_mul_of_pos_right this hsd
      _ ≤ stride_h := hsh
  have h2d : (2 * d2 + b2) * stride_d < stride_h := by
    have : 2 * d2 + b2 < rotDim := by omega
    calc (2 * d2 + b2) * stride_d < rotDim * stride_d := Nat.mul_lt_mul_of_pos_right this hsd
      _ ≤ stride_h := hsh
  have h1h : h1 * stride_h + (2 * d1 + b1) * stride_d < stride_bs := linear2_lt hh1 h1d hsbs
  have h2h : h2 * stride_h + (2 * d2 + b2) * stride_d < stride_bs := linear2_lt hh2 h2d hsbs
  have ⟨hs, hrest⟩ := stride2_inj h1h h2h
    (by omega : s1 * stride_bs + (h1 * stride_h + (2 * d1 + b1) * stride_d) =
                s2 * stride_bs + (h2 * stride_h + (2 * d2 + b2) * stride_d))
  have ⟨hh, hd_mul⟩ := stride2_inj h1d h2d hrest
  have hd_eq : 2 * d1 + b1 = 2 * d2 + b2 := Nat.mul_right_cancel hsd hd_mul
  exact ⟨hs, hh, by omega, by omega⟩

private theorem rotaryEmb_exec_one {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat)
    (p : VeriTile.Bench.Repairs.RotaryEmb.Kernels.Layout)
    (hqk : p.Q ≠ p.K) (hqc : p.Q ≠ p.Cos) (hqs : p.Q ≠ p.Sin)
    (hqd : 0 < p.stride_qd) (hqh : p.ROTARY_DIM * p.stride_qd ≤ p.stride_qh) (hqbs : p.HEAD_Q * p.stride_qh ≤ p.stride_qbs)
    (hkd : 0 < p.stride_kd) (hkh : p.ROTARY_DIM * p.stride_kd ≤ p.stride_kh) (hkbs : p.HEAD_K * p.stride_kh ≤ p.stride_kbs)
    (s : State α)
    (hQB : ∀ si hi di, si < p.BLOCK_SEQ → hi < p.BLOCK_HEAD → di < p.BLOCK_PAIRS →
      s.pids 1 * p.BLOCK_SEQ + si < p.max_total_len → s.pids 0 * p.BLOCK_HEAD + hi < p.HEAD_Q → 2 * di + 1 < p.ROTARY_DIM →
      (s.pids 1 * p.BLOCK_SEQ + si) * p.stride_qbs + (s.pids 0 * p.BLOCK_HEAD + hi) * p.stride_qh + (2 * di + 1) * p.stride_qd < bounds p.Q)
    (hKB : ∀ si hi di, si < p.BLOCK_SEQ → hi < p.BLOCK_HEAD → di < p.BLOCK_PAIRS →
      s.pids 1 * p.BLOCK_SEQ + si < p.max_total_len → s.pids 0 * p.BLOCK_HEAD + hi < p.HEAD_K → 2 * di + 1 < p.ROTARY_DIM →
      (s.pids 1 * p.BLOCK_SEQ + si) * p.stride_kbs + (s.pids 0 * p.BLOCK_HEAD + hi) * p.stride_kh + (2 * di + 1) * p.stride_kd < bounds p.K)
    (hCosB : ∀ si di, si < p.BLOCK_SEQ → di < p.BLOCK_PAIRS →
      s.pids 1 * p.BLOCK_SEQ + si < p.max_total_len → 2 * di + 1 < p.ROTARY_DIM →
      (s.pids 1 * p.BLOCK_SEQ + si) * p.stride_cosbs + (2 * di + 1) * p.stride_cosd < bounds p.Cos)
    (hSinB : ∀ si di, si < p.BLOCK_SEQ → di < p.BLOCK_PAIRS →
      s.pids 1 * p.BLOCK_SEQ + si < p.max_total_len → 2 * di + 1 < p.ROTARY_DIM →
      (s.pids 1 * p.BLOCK_SEQ + si) * p.stride_sinbs + (2 * di + 1) * p.stride_sind < bounds p.Sin) :
    let k := VeriTile.Bench.Repairs.RotaryEmb.Kernels.sourceKernel p
    TraceSafe M bounds k s ∧
    ∃ f, exec M k s = some f ∧
      (∀ r o, ¬ rotaryEmbProgramWrites p (s.pids 0) (s.pids 1) r o → f.mem r o = s.mem r o) ∧
      (∀ si hi di, si < p.BLOCK_SEQ → hi < p.BLOCK_HEAD → di < p.BLOCK_PAIRS →
        s.pids 1 * p.BLOCK_SEQ + si < p.max_total_len → s.pids 0 * p.BLOCK_HEAD + hi < p.HEAD_Q → 2 * di + 1 < p.ROTARY_DIM →
        f.mem p.Q ((s.pids 1 * p.BLOCK_SEQ + si) * p.stride_qbs + (s.pids 0 * p.BLOCK_HEAD + hi) * p.stride_qh + (2 * di) * p.stride_qd) =
          Cell.mk .real (rotaryEmbOpaquePair M p.Q p.Cos p.Sin p.stride_qbs p.stride_qh p.stride_qd
            p.stride_cosbs p.stride_cosd p.stride_sinbs p.stride_sind s (s.pids 1 * p.BLOCK_SEQ + si) (s.pids 0 * p.BLOCK_HEAD + hi) di).1 ∧
        f.mem p.Q ((s.pids 1 * p.BLOCK_SEQ + si) * p.stride_qbs + (s.pids 0 * p.BLOCK_HEAD + hi) * p.stride_qh + (2 * di + 1) * p.stride_qd) =
          Cell.mk .real (rotaryEmbOpaquePair M p.Q p.Cos p.Sin p.stride_qbs p.stride_qh p.stride_qd
            p.stride_cosbs p.stride_cosd p.stride_sinbs p.stride_sind s (s.pids 1 * p.BLOCK_SEQ + si) (s.pids 0 * p.BLOCK_HEAD + hi) di).2) ∧
      (∀ si hi di, si < p.BLOCK_SEQ → hi < p.BLOCK_HEAD → di < p.BLOCK_PAIRS →
        s.pids 1 * p.BLOCK_SEQ + si < p.max_total_len → s.pids 0 * p.BLOCK_HEAD + hi < p.HEAD_K → 2 * di + 1 < p.ROTARY_DIM →
        f.mem p.K ((s.pids 1 * p.BLOCK_SEQ + si) * p.stride_kbs + (s.pids 0 * p.BLOCK_HEAD + hi) * p.stride_kh + (2 * di) * p.stride_kd) =
          Cell.mk .real (rotaryEmbOpaquePair M p.K p.Cos p.Sin p.stride_kbs p.stride_kh p.stride_kd
            p.stride_cosbs p.stride_cosd p.stride_sinbs p.stride_sind s (s.pids 1 * p.BLOCK_SEQ + si) (s.pids 0 * p.BLOCK_HEAD + hi) di).1 ∧
        f.mem p.K ((s.pids 1 * p.BLOCK_SEQ + si) * p.stride_kbs + (s.pids 0 * p.BLOCK_HEAD + hi) * p.stride_kh + (2 * di + 1) * p.stride_kd) =
          Cell.mk .real (rotaryEmbOpaquePair M p.K p.Cos p.Sin p.stride_kbs p.stride_kh p.stride_kd
            p.stride_cosbs p.stride_cosd p.stride_sinbs p.stride_sind s (s.pids 1 * p.BLOCK_SEQ + si) (s.pids 0 * p.BLOCK_HEAD + hi) di).2) := by
  dsimp only [VeriTile.Bench.Repairs.RotaryEmb.Kernels.sourceKernel, TraceSafe, exec]
  -- 0: cur_head_index
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, safeOp_castNatToInt, Safety.safeOp]
  · simp only [evalExpr, evalOp, Bind.bind, Option.bind, Option.bind_some, Pure.pure]; rfl
  intro v_hi hv_hi
  have hv_hi' : v_hi PUnit.unit = (s.pids 0 : Int) := by rw [hv_hi]; rfl
  -- 1: cur_seq_index
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, safeOp_castNatToInt, Safety.safeOp]
  · simp only [evalExpr, evalOp, State.setReg_pids, Bind.bind, Option.bind, Option.bind_some, Pure.pure]; rfl
  intro v_si hv_si
  have hv_si' : v_si PUnit.unit = (s.pids 1 : Int) := by rw [hv_si]; rfl
  -- 2: cur_head_range
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeOp, safeOp_castNatToInt, safeOp_arange, and_self]
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
      Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Option.bind_some, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_hr hv_hr
  have hv_hr' : ∀ i : TileIndex [p.BLOCK_HEAD], v_hr i = ((s.pids 0 * p.BLOCK_HEAD + i.1.val : Nat) : Int) := by
    intro ⟨h, _⟩; rw [hv_hr]
    simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_hi', Int.ofNat_eq_natCast]; push_cast; ring
  -- 3: cur_seq_range
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeOp, safeOp_castNatToInt, safeOp_arange, and_self]
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
      Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Option.bind_some, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_sr hv_sr
  have hv_sr' : ∀ i : TileIndex [p.BLOCK_SEQ], v_sr i = ((s.pids 1 * p.BLOCK_SEQ + i.1.val : Nat) : Int) := by
    intro ⟨sq, _⟩; rw [hv_sr]
    simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_si', Int.ofNat_eq_natCast]; push_cast; ring
  -- 4: dim_range0
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_arange, and_self]
  · simp only [evalExpr, evalOp, bop, numeric, Broadcast.leftIndex, Broadcast.rightIndex,
      Bind.bind, Option.bind, Option.bind_some, Pure.pure]; rfl
  intro v_d0 hv_d0
  have hv_d0' : ∀ i : TileIndex [p.BLOCK_PAIRS], v_d0 i = 2 * i.1.val := by
    intro ⟨d, _⟩; rw [hv_d0]; simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex]; exact Nat.mul_comm _ _
  -- 5: dim_range1
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_arange, and_self]
  · simp only [evalExpr, evalOp, bop, numeric, Broadcast.leftIndex, Broadcast.rightIndex,
      Bind.bind, Option.bind, Option.bind_some, Pure.pure]; rfl
  intro v_d1 hv_d1
  have hv_d1' : ∀ i : TileIndex [p.BLOCK_PAIRS], v_d1 i = 2 * i.1.val + 1 := by
    intro ⟨d, _⟩; rw [hv_d1]; simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex]
    exact congrArg (· + 1) (Nat.mul_comm _ _)
  -- Helper for 3D offset safety
  have hsafe_off3 : ∀ (u : State α) (dName : RegName) (c1 c2 c3 : Int)
      {bc1 : Broadcast [p.BLOCK_SEQ, 1, 1] [1, p.BLOCK_HEAD, 1] [p.BLOCK_SEQ, p.BLOCK_HEAD, 1]}
      {bc2 : Broadcast [p.BLOCK_SEQ, p.BLOCK_HEAD, 1] [1, 1, p.BLOCK_PAIRS] [p.BLOCK_SEQ, p.BLOCK_HEAD, p.BLOCK_PAIRS]},
      Safety.safeOp M none bounds u
        (.add .int bc2
          (.add .int bc1
            (.mul .int Broadcast.scalarR (.expandDim ⟨2, by simp⟩ (.expandDim ⟨1, by simp⟩ (.ref .int [p.BLOCK_SEQ] "cur_seq_range"))) (.constInt c1))
            (.mul .int Broadcast.scalarR (.expandDim ⟨2, by simp⟩ (.expandDim ⟨0, by simp⟩ (.ref .int [p.BLOCK_HEAD] "cur_head_range"))) (.constInt c2)))
          (.mul .int Broadcast.scalarR (.castNatToInt (.expandDim ⟨0, by simp⟩ (.expandDim ⟨0, by simp⟩ (.ref .nat [p.BLOCK_PAIRS] dName)))) (.constInt c3))) := by
    intro u dName c1 c2 c3 bc1 bc2
    simp only [Safety.safeOp, safeOp_castNatToInt, and_self]
    exact ⟨⟨⟨safeOp_expand2_ref M none bounds u _ _ _, trivial⟩, ⟨safeOp_expand2_ref M none bounds u _ _ _, trivial⟩⟩,
           ⟨safeOp_expand2_ref M none bounds u _ _ _, trivial⟩⟩
  have hsafe_offcs : ∀ (u : State α) (dName : RegName) (c1 c2 : Int)
      {bc : Broadcast [p.BLOCK_SEQ, 1, 1] [1, 1, p.BLOCK_PAIRS] [p.BLOCK_SEQ, 1, p.BLOCK_PAIRS]},
      Safety.safeOp M none bounds u
        (.add .int bc
          (.mul .int Broadcast.scalarR (.expandDim ⟨2, by simp⟩ (.expandDim ⟨1, by simp⟩ (.ref .int [p.BLOCK_SEQ] "cur_seq_range"))) (.constInt c1))
          (.mul .int Broadcast.scalarR (.castNatToInt (.expandDim ⟨0, by simp⟩ (.expandDim ⟨0, by simp⟩ (.ref .nat [p.BLOCK_PAIRS] dName)))) (.constInt c2))) := by
    intro u dName c1 c2 bc
    simp only [Safety.safeOp, safeOp_castNatToInt, and_self]
    exact ⟨⟨safeOp_expand2_ref M none bounds u _ _ _, trivial⟩,
           ⟨safeOp_expand2_ref M none bounds u _ _ _, trivial⟩⟩
  -- 6: off_q0
  apply both_run_cons_assign M bounds; · exact hsafe_off3 _ "dim_range0" _ _ _
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
      Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Option.bind_some, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_oq0 hv_oq0
  have hv_oq0' : ∀ i : TileIndex [p.BLOCK_SEQ, p.BLOCK_HEAD, p.BLOCK_PAIRS],
      (v_oq0 i).toNat = (s.pids 1 * p.BLOCK_SEQ + i.1.val) * p.stride_qbs +
        (s.pids 0 * p.BLOCK_HEAD + i.2.1.val) * p.stride_qh + (2 * i.2.2.1.val) * p.stride_qd := by
    intro ⟨sq, h, d, _⟩; rw [hv_oq0]
    simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, TileShape.insertAxis, TileShape.dropInsertedIndex,
      hv_sr', hv_hr', hv_d0']
    exact int_nat3_toNat _ _ _ _ _ _
  -- 7: off_q1
  apply both_run_cons_assign M bounds; · exact hsafe_off3 _ "dim_range1" _ _ _
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
      Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Option.bind_some, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_oq1 hv_oq1
  have hv_oq1' : ∀ i : TileIndex [p.BLOCK_SEQ, p.BLOCK_HEAD, p.BLOCK_PAIRS],
      (v_oq1 i).toNat = (s.pids 1 * p.BLOCK_SEQ + i.1.val) * p.stride_qbs +
        (s.pids 0 * p.BLOCK_HEAD + i.2.1.val) * p.stride_qh + (2 * i.2.2.1.val + 1) * p.stride_qd := by
    intro ⟨sq, h, d, _⟩; rw [hv_oq1]
    simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, TileShape.insertAxis, TileShape.dropInsertedIndex,
      hv_sr', hv_hr', hv_d1']
    exact int_nat3_toNat _ _ _ _ _ _
  -- 8..11: off_dimcos_sin0, off_dimcos_sin1, off_sin0, off_sin1
  apply both_run_cons_assign M bounds; · exact hsafe_offcs _ "dim_range0" _ _
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
      Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Option.bind_some, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_oc0 hv_oc0
  have hv_oc0' : ∀ i : TileIndex [p.BLOCK_SEQ, 1, p.BLOCK_PAIRS],
      (v_oc0 i).toNat = (s.pids 1 * p.BLOCK_SEQ + i.1.val) * p.stride_cosbs + (2 * i.2.2.1.val) * p.stride_cosd := by
    intro ⟨sq, _, d, _⟩; rw [hv_oc0]
    simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, TileShape.insertAxis, TileShape.dropInsertedIndex,
      hv_sr', hv_d0']
    exact int_nat2_toNat _ _ _ _
  apply both_run_cons_assign M bounds; · exact hsafe_offcs _ "dim_range1" _ _
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
      Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Option.bind_some, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_oc1 hv_oc1
  have hv_oc1' : ∀ i : TileIndex [p.BLOCK_SEQ, 1, p.BLOCK_PAIRS],
      (v_oc1 i).toNat = (s.pids 1 * p.BLOCK_SEQ + i.1.val) * p.stride_cosbs + (2 * i.2.2.1.val + 1) * p.stride_cosd := by
    intro ⟨sq, _, d, _⟩; rw [hv_oc1]
    simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, TileShape.insertAxis, TileShape.dropInsertedIndex,
      hv_sr', hv_d1']
    exact int_nat2_toNat _ _ _ _
  apply both_run_cons_assign M bounds; · exact hsafe_offcs _ "dim_range0" _ _
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
      Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Option.bind_some, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_os0 hv_os0
  have hv_os0' : ∀ i : TileIndex [p.BLOCK_SEQ, 1, p.BLOCK_PAIRS],
      (v_os0 i).toNat = (s.pids 1 * p.BLOCK_SEQ + i.1.val) * p.stride_sinbs + (2 * i.2.2.1.val) * p.stride_sind := by
    intro ⟨sq, _, d, _⟩; rw [hv_os0]
    simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, TileShape.insertAxis, TileShape.dropInsertedIndex,
      hv_sr', hv_d0']
    exact int_nat2_toNat _ _ _ _
  apply both_run_cons_assign M bounds; · exact hsafe_offcs _ "dim_range1" _ _
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
      Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Option.bind_some, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_os1 hv_os1
  have hv_os1' : ∀ i : TileIndex [p.BLOCK_SEQ, 1, p.BLOCK_PAIRS],
      (v_os1 i).toNat = (s.pids 1 * p.BLOCK_SEQ + i.1.val) * p.stride_sinbs + (2 * i.2.2.1.val + 1) * p.stride_sind := by
    intro ⟨sq, _, d, _⟩; rw [hv_os1]
    simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, TileShape.insertAxis, TileShape.dropInsertedIndex,
      hv_sr', hv_d1']
    exact int_nat2_toNat _ _ _ _
  -- Mask helpers
  let maskQ : Values α .bool [p.BLOCK_SEQ, p.BLOCK_HEAD, p.BLOCK_PAIRS] := fun i =>
    (decide (s.pids 1 * p.BLOCK_SEQ + i.1.val < p.max_total_len) &&
     decide (s.pids 0 * p.BLOCK_HEAD + i.2.1.val < p.HEAD_Q)) &&
    decide (2 * i.2.2.1.val + 1 < p.ROTARY_DIM)
  let maskK : Values α .bool [p.BLOCK_SEQ, p.BLOCK_HEAD, p.BLOCK_PAIRS] := fun i =>
    (decide (s.pids 1 * p.BLOCK_SEQ + i.1.val < p.max_total_len) &&
     decide (s.pids 0 * p.BLOCK_HEAD + i.2.1.val < p.HEAD_K)) &&
    decide (2 * i.2.2.1.val + 1 < p.ROTARY_DIM)
  let maskCS : Values α .bool [p.BLOCK_SEQ, 1, p.BLOCK_PAIRS] := fun i =>
    decide (s.pids 1 * p.BLOCK_SEQ + i.1.val < p.max_total_len) &&
    decide (2 * i.2.2.1.val + 1 < p.ROTARY_DIM)
  have hmaskQ_ev : ∀ (u : State α) (pr : Option ComputeDType),
      u.regs .int [p.BLOCK_SEQ] "cur_seq_range" = some v_sr →
      u.regs .int [p.BLOCK_HEAD] "cur_head_range" = some v_hr →
      u.regs .nat [p.BLOCK_PAIRS] "dim_range1" = some v_d1 →
      evalOp M pr
        (.boolAnd (.consR (.consR (.consL .nil)))
          (.boolAnd (.consR (.consL (.consSame .nil)))
            (.lt .int Broadcast.scalarR (.expandDim ⟨2, by simp⟩ (.expandDim ⟨1, by simp⟩ (.ref .int [p.BLOCK_SEQ] "cur_seq_range"))) (.constInt p.max_total_len))
            (.lt .int Broadcast.scalarR (.expandDim ⟨2, by simp⟩ (.expandDim ⟨0, by simp⟩ (.ref .int [p.BLOCK_HEAD] "cur_head_range"))) (.constInt p.HEAD_Q)))
          (.lt .int Broadcast.scalarR (.castNatToInt (.expandDim ⟨0, by simp⟩ (.expandDim ⟨0, by simp⟩ (.ref .nat [p.BLOCK_PAIRS] "dim_range1")))) (.constInt p.ROTARY_DIM))) u =
      some maskQ := by
    intro u pr h1 h2 h3
    simp only [evalOp, h1, h2, h3, bop, numericLt, Broadcast.leftIndex, Broadcast.rightIndex,
      Bind.bind, Option.bind, Option.bind_some, Pure.pure]
    congr 1; funext ⟨sq, h, d, _⟩
    simp only [maskQ, bop, Broadcast.leftIndex_consR, Broadcast.leftIndex_consL, Broadcast.leftIndex_consSame, Broadcast.leftIndex_nil, Broadcast.leftIndex_scalarR, Broadcast.rightIndex_consR, Broadcast.rightIndex_consL, Broadcast.rightIndex_consSame, Broadcast.rightIndex_nil, Broadcast.rightIndex_scalarR, TileShape.insertAxis, TileShape.dropInsertedIndex, hv_sr', hv_hr', hv_d1', Int.ofNat_eq_natCast, Int.ofNat_lt]
  have hmaskK_ev : ∀ (u : State α) (pr : Option ComputeDType),
      u.regs .int [p.BLOCK_SEQ] "cur_seq_range" = some v_sr →
      u.regs .int [p.BLOCK_HEAD] "cur_head_range" = some v_hr →
      u.regs .nat [p.BLOCK_PAIRS] "dim_range1" = some v_d1 →
      evalOp M pr
        (.boolAnd (.consR (.consR (.consL .nil)))
          (.boolAnd (.consR (.consL (.consSame .nil)))
            (.lt .int Broadcast.scalarR (.expandDim ⟨2, by simp⟩ (.expandDim ⟨1, by simp⟩ (.ref .int [p.BLOCK_SEQ] "cur_seq_range"))) (.constInt p.max_total_len))
            (.lt .int Broadcast.scalarR (.expandDim ⟨2, by simp⟩ (.expandDim ⟨0, by simp⟩ (.ref .int [p.BLOCK_HEAD] "cur_head_range"))) (.constInt p.HEAD_K)))
          (.lt .int Broadcast.scalarR (.castNatToInt (.expandDim ⟨0, by simp⟩ (.expandDim ⟨0, by simp⟩ (.ref .nat [p.BLOCK_PAIRS] "dim_range1")))) (.constInt p.ROTARY_DIM))) u =
      some maskK := by
    intro u pr h1 h2 h3
    simp only [evalOp, h1, h2, h3, bop, numericLt, Broadcast.leftIndex, Broadcast.rightIndex,
      Bind.bind, Option.bind, Option.bind_some, Pure.pure]
    congr 1; funext ⟨sq, h, d, _⟩
    simp only [maskK, bop, Broadcast.leftIndex_consR, Broadcast.leftIndex_consL, Broadcast.leftIndex_consSame, Broadcast.leftIndex_nil, Broadcast.leftIndex_scalarR, Broadcast.rightIndex_consR, Broadcast.rightIndex_consL, Broadcast.rightIndex_consSame, Broadcast.rightIndex_nil, Broadcast.rightIndex_scalarR, TileShape.insertAxis, TileShape.dropInsertedIndex, hv_sr', hv_hr', hv_d1', Int.ofNat_eq_natCast, Int.ofNat_lt]
  have hmaskCS_ev : ∀ (u : State α) (pr : Option ComputeDType),
      u.regs .int [p.BLOCK_SEQ] "cur_seq_range" = some v_sr →
      u.regs .nat [p.BLOCK_PAIRS] "dim_range1" = some v_d1 →
      evalOp M pr
        (.boolAnd (.consR (.consSame (.consL .nil)))
          (.lt .int Broadcast.scalarR (.expandDim ⟨2, by simp⟩ (.expandDim ⟨1, by simp⟩ (.ref .int [p.BLOCK_SEQ] "cur_seq_range"))) (.constInt p.max_total_len))
          (.lt .int Broadcast.scalarR (.castNatToInt (.expandDim ⟨0, by simp⟩ (.expandDim ⟨0, by simp⟩ (.ref .nat [p.BLOCK_PAIRS] "dim_range1")))) (.constInt p.ROTARY_DIM))) u =
      some maskCS := by
    intro u pr h1 h2
    simp only [evalOp, h1, h2, bop, numericLt, Broadcast.leftIndex, Broadcast.rightIndex,
      Bind.bind, Option.bind, Option.bind_some, Pure.pure]
    congr 1; funext ⟨sq, _, d, _⟩
    simp only [maskCS, bop, Broadcast.leftIndex_consR, Broadcast.leftIndex_consL, Broadcast.leftIndex_consSame, Broadcast.leftIndex_nil, Broadcast.leftIndex_scalarR, Broadcast.rightIndex_consR, Broadcast.rightIndex_consL, Broadcast.rightIndex_consSame, Broadcast.rightIndex_nil, Broadcast.rightIndex_scalarR, TileShape.insertAxis, TileShape.dropInsertedIndex, hv_sr', hv_d1', Int.ofNat_eq_natCast, Int.ofNat_lt]
  have hsafe_m3 : ∀ (u : State α) (pr : Option ComputeDType) (hb : Int)
      {bc1 : Broadcast [p.BLOCK_SEQ, 1, 1] [1, p.BLOCK_HEAD, 1] [p.BLOCK_SEQ, p.BLOCK_HEAD, 1]}
      {bc2 : Broadcast [p.BLOCK_SEQ, p.BLOCK_HEAD, 1] [1, 1, p.BLOCK_PAIRS] [p.BLOCK_SEQ, p.BLOCK_HEAD, p.BLOCK_PAIRS]},
      Safety.safeOp M pr bounds u
        (.boolAnd bc2
          (.boolAnd bc1
            (.lt .int Broadcast.scalarR (.expandDim ⟨2, by simp⟩ (.expandDim ⟨1, by simp⟩ (.ref .int [p.BLOCK_SEQ] "cur_seq_range"))) (.constInt p.max_total_len))
            (.lt .int Broadcast.scalarR (.expandDim ⟨2, by simp⟩ (.expandDim ⟨0, by simp⟩ (.ref .int [p.BLOCK_HEAD] "cur_head_range"))) (.constInt hb)))
          (.lt .int Broadcast.scalarR (.castNatToInt (.expandDim ⟨0, by simp⟩ (.expandDim ⟨0, by simp⟩ (.ref .nat [p.BLOCK_PAIRS] "dim_range1")))) (.constInt p.ROTARY_DIM))) := by
    intro u pr hb bc1 bc2
    simp only [Safety.safeOp, safeOp_castNatToInt, and_self]
    exact ⟨⟨⟨safeOp_expand2_ref M pr bounds u _ _ _, trivial⟩, ⟨safeOp_expand2_ref M pr bounds u _ _ _, trivial⟩⟩,
           ⟨safeOp_expand2_ref M pr bounds u _ _ _, trivial⟩⟩
  have hsafe_mcs : ∀ (u : State α) (pr : Option ComputeDType)
      {bc : Broadcast [p.BLOCK_SEQ, 1, 1] [1, 1, p.BLOCK_PAIRS] [p.BLOCK_SEQ, 1, p.BLOCK_PAIRS]},
      Safety.safeOp M pr bounds u
        (.boolAnd bc
          (.lt .int Broadcast.scalarR (.expandDim ⟨2, by simp⟩ (.expandDim ⟨1, by simp⟩ (.ref .int [p.BLOCK_SEQ] "cur_seq_range"))) (.constInt p.max_total_len))
          (.lt .int Broadcast.scalarR (.castNatToInt (.expandDim ⟨0, by simp⟩ (.expandDim ⟨0, by simp⟩ (.ref .nat [p.BLOCK_PAIRS] "dim_range1")))) (.constInt p.ROTARY_DIM))) := by
    intro u pr bc
    simp only [Safety.safeOp, safeOp_castNatToInt, and_self]
    exact ⟨⟨safeOp_expand2_ref M pr bounds u _ _ _, trivial⟩,
           ⟨safeOp_expand2_ref M pr bounds u _ _ _, trivial⟩⟩
  -- 12: q0
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeCompute]
    refine safeOp_load_region_maskOther M (some .fp32) bounds _
      (by rw [safeOp_castIntToNat]; exact safeOp_ref ..) (hsafe_m3 _ _ _)
      (by rw [safeOp_broadcast]; exact safeOp_const ..)
      (offsets := fun i => (v_oq0 i).toNat) (active := maskQ)
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
      (hmaskQ_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
    intro ⟨sq, h, d, _⟩ hi
    simp only [maskQ, Bool.and_eq_true, decide_eq_true_eq] at hi
    dsimp only; rw [hv_oq0']; dsimp only; have hb := hQB sq.val h.val d.val sq.isLt h.isLt d.isLt hi.1.1 hi.1.2 hi.2
    have hle : (2 * d.val) * p.stride_qd ≤ (2 * d.val + 1) * p.stride_qd := Nat.mul_le_mul_right _ (by omega)
    change _ < bounds p.Q; omega
  · exact evalExpr_compute_load_fp32_region_maskOther M
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (hmaskQ_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
      (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
  intro v_q0 hv_q0
  -- 13: q1
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeCompute]
    refine safeOp_load_region_maskOther M (some .fp32) bounds _
      (by rw [safeOp_castIntToNat]; exact safeOp_ref ..) (hsafe_m3 _ _ _)
      (by rw [safeOp_broadcast]; exact safeOp_const ..)
      (offsets := fun i => (v_oq1 i).toNat) (active := maskQ)
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
      (hmaskQ_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
    intro ⟨sq, h, d, _⟩ hi
    simp only [maskQ, Bool.and_eq_true, decide_eq_true_eq] at hi
    dsimp only; rw [hv_oq1']; dsimp only; exact hQB sq.val h.val d.val sq.isLt h.isLt d.isLt hi.1.1 hi.1.2 hi.2
  · exact evalExpr_compute_load_fp32_region_maskOther M
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (hmaskQ_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
      (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
  intro v_q1 hv_q1
  -- 14..17: cos0, sin0, cos1, sin1
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeCompute]
    refine safeOp_load_region_maskOther M (some .fp32) bounds _
      (by rw [safeOp_castIntToNat]; exact safeOp_ref ..) (hsafe_mcs _ _)
      (by rw [safeOp_broadcast]; exact safeOp_const ..)
      (offsets := fun i => (v_oc0 i).toNat) (active := maskCS)
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
      (hmaskCS_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
    intro ⟨sq, _, d, _⟩ hi
    simp only [maskCS, Bool.and_eq_true, decide_eq_true_eq] at hi
    dsimp only; rw [hv_oc0']; dsimp only; have hb := hCosB sq.val d.val sq.isLt d.isLt hi.1 hi.2
    have hle : (2 * d.val) * p.stride_cosd ≤ (2 * d.val + 1) * p.stride_cosd := Nat.mul_le_mul_right _ (by omega)
    change _ < bounds p.Cos; omega
  · exact evalExpr_compute_load_fp32_region_maskOther M
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (hmaskCS_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
      (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
  intro v_c0 hv_c0
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeCompute]
    refine safeOp_load_region_maskOther M (some .fp32) bounds _
      (by rw [safeOp_castIntToNat]; exact safeOp_ref ..) (hsafe_mcs _ _)
      (by rw [safeOp_broadcast]; exact safeOp_const ..)
      (offsets := fun i => (v_os0 i).toNat) (active := maskCS)
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
      (hmaskCS_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
    intro ⟨sq, _, d, _⟩ hi
    simp only [maskCS, Bool.and_eq_true, decide_eq_true_eq] at hi
    dsimp only; rw [hv_os0']; dsimp only; have hb := hSinB sq.val d.val sq.isLt d.isLt hi.1 hi.2
    have hle : (2 * d.val) * p.stride_sind ≤ (2 * d.val + 1) * p.stride_sind := Nat.mul_le_mul_right _ (by omega)
    change _ < bounds p.Sin; omega
  · exact evalExpr_compute_load_fp32_region_maskOther M
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (hmaskCS_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
      (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
  intro v_s0 hv_s0
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeCompute]
    refine safeOp_load_region_maskOther M (some .fp32) bounds _
      (by rw [safeOp_castIntToNat]; exact safeOp_ref ..) (hsafe_mcs _ _)
      (by rw [safeOp_broadcast]; exact safeOp_const ..)
      (offsets := fun i => (v_oc1 i).toNat) (active := maskCS)
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
      (hmaskCS_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
    intro ⟨sq, _, d, _⟩ hi
    simp only [maskCS, Bool.and_eq_true, decide_eq_true_eq] at hi
    dsimp only; rw [hv_oc1']; dsimp only; exact hCosB sq.val d.val sq.isLt d.isLt hi.1 hi.2
  · exact evalExpr_compute_load_fp32_region_maskOther M
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (hmaskCS_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
      (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
  intro v_c1 hv_c1
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeCompute]
    refine safeOp_load_region_maskOther M (some .fp32) bounds _
      (by rw [safeOp_castIntToNat]; exact safeOp_ref ..) (hsafe_mcs _ _)
      (by rw [safeOp_broadcast]; exact safeOp_const ..)
      (offsets := fun i => (v_os1 i).toNat) (active := maskCS)
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
      (hmaskCS_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
    intro ⟨sq, _, d, _⟩ hi
    simp only [maskCS, Bool.and_eq_true, decide_eq_true_eq] at hi
    dsimp only; rw [hv_os1']; dsimp only; exact hSinB sq.val d.val sq.isLt d.isLt hi.1 hi.2
  · exact evalExpr_compute_load_fp32_region_maskOther M
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (hmaskCS_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
      (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
  intro v_s1 hv_s1
  -- 18, 19: out0, out1
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeCompute, Safety.safeOp]; exact ⟨⟨safeOp_ref .., safeOp_ref ..⟩, ⟨safeOp_ref .., safeOp_ref ..⟩⟩
  · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, State.setReg_same, State.setReg_ne_name,
      bop, numeric, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_out0 hv_out0
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeCompute, Safety.safeOp]; exact ⟨⟨safeOp_ref .., safeOp_ref ..⟩, ⟨safeOp_ref .., safeOp_ref ..⟩⟩
  · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, State.setReg_same, State.setReg_ne_name,
      bop, numeric, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_out1 hv_out1
  -- 20, 21: store Q0, Q1
  apply both_run_cons_store_abs M bounds
  · refine stepSafe_store_region_mask M bounds _ (by rw [safeOp_castIntToNat]; exact safeOp_ref ..)
      (by simp only [Safety.safeExpr, Safety.safeCompute]; exact safeOp_ref ..) (hsafe_m3 _ _ _)
      (offsets := fun i => (v_oq0 i).toNat) (active := maskQ)
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
      (hmaskQ_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
    intro ⟨sq, h, d, _⟩ hi
    simp only [maskQ, Bool.and_eq_true, decide_eq_true_eq] at hi
    dsimp only; rw [hv_oq0']; dsimp only; have hb := hQB sq.val h.val d.val sq.isLt h.isLt d.isLt hi.1.1 hi.1.2 hi.2
    have hle : (2 * d.val) * p.stride_qd ≤ (2 * d.val + 1) * p.stride_qd := Nat.mul_le_mul_right _ (by omega)
    change _ < bounds p.Q; omega
  · exact step_store_region_mask_eq M
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (by simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (hmaskQ_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
  intro s1 m1 hm1 hs1m hs1r _ _ _
  apply both_run_cons_store_abs M bounds
  · refine stepSafe_store_region_mask M bounds _ (by rw [safeOp_castIntToNat]; exact safeOp_ref ..)
      (by simp only [Safety.safeExpr, Safety.safeCompute]; exact safeOp_ref ..) (hsafe_m3 _ _ _)
      (offsets := fun i => (v_oq1 i).toNat) (active := maskQ)
      (by simp only [evalOp, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
      (hmaskQ_ev _ _ (by simp only [hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
    intro ⟨sq, h, d, _⟩ hi
    simp only [maskQ, Bool.and_eq_true, decide_eq_true_eq] at hi
    dsimp only; rw [hv_oq1']; dsimp only; exact hQB sq.val h.val d.val sq.isLt h.isLt d.isLt hi.1.1 hi.1.2 hi.2
  · exact step_store_region_mask_eq M
      (by simp only [evalOp, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (by simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (hmaskQ_ev _ _ (by simp only [hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
  intro s2 m2 hm2 hs2m hs2r _ _ _
  simp only [State.setReg_mem] at hm1
  simp only [hs1m] at hm2
  -- Frame of m2 on any region != p.Q
  have hm2_neQ : ∀ r o, r ≠ p.Q → m2 r o = s.mem r o := fun r o hne => by
    have h2 : m2 r o = m1 r o := by rw [hm2]; exact memFold_frame _ _ _ _ _ _ _ (fun _ _ _ => Or.inl hne)
    have h1 : m1 r o = s.mem r o := by rw [hm1]; exact memFold_frame _ _ _ _ _ _ _ (fun _ _ _ => Or.inl hne)
    exact h2.trans h1
  -- 22..25: off_k0, off_k1, off_dimcos_sin0, off_dimcos_sin1
  apply both_run_cons_assign M bounds; · exact hsafe_off3 _ "dim_range0" _ _ _
  · simp only [evalExpr, evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, bop, numeric,
      Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Option.bind_some, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_ok0 hv_ok0
  have hv_ok0' : ∀ i : TileIndex [p.BLOCK_SEQ, p.BLOCK_HEAD, p.BLOCK_PAIRS],
      (v_ok0 i).toNat = (s.pids 1 * p.BLOCK_SEQ + i.1.val) * p.stride_kbs +
        (s.pids 0 * p.BLOCK_HEAD + i.2.1.val) * p.stride_kh + (2 * i.2.2.1.val) * p.stride_kd := by
    intro ⟨sq, h, d, _⟩; rw [hv_ok0]
    simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, TileShape.insertAxis, TileShape.dropInsertedIndex,
      hv_sr', hv_hr', hv_d0']
    exact int_nat3_toNat _ _ _ _ _ _
  apply both_run_cons_assign M bounds; · exact hsafe_off3 _ "dim_range1" _ _ _
  · simp only [evalExpr, evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, bop, numeric,
      Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Option.bind_some, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_ok1 hv_ok1
  have hv_ok1' : ∀ i : TileIndex [p.BLOCK_SEQ, p.BLOCK_HEAD, p.BLOCK_PAIRS],
      (v_ok1 i).toNat = (s.pids 1 * p.BLOCK_SEQ + i.1.val) * p.stride_kbs +
        (s.pids 0 * p.BLOCK_HEAD + i.2.1.val) * p.stride_kh + (2 * i.2.2.1.val + 1) * p.stride_kd := by
    intro ⟨sq, h, d, _⟩; rw [hv_ok1]
    simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, TileShape.insertAxis, TileShape.dropInsertedIndex,
      hv_sr', hv_hr', hv_d1']
    exact int_nat3_toNat _ _ _ _ _ _
  apply both_run_cons_assign M bounds; · exact hsafe_offcs _ "dim_range0" _ _
  · simp only [evalExpr, evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, bop, numeric,
      Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Option.bind_some, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_oc0b hv_oc0b
  have hv_oc0b' : ∀ i : TileIndex [p.BLOCK_SEQ, 1, p.BLOCK_PAIRS],
      (v_oc0b i).toNat = (s.pids 1 * p.BLOCK_SEQ + i.1.val) * p.stride_cosbs + (2 * i.2.2.1.val) * p.stride_cosd := by
    intro ⟨sq, _, d, _⟩; rw [hv_oc0b]
    simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, TileShape.insertAxis, TileShape.dropInsertedIndex,
      hv_sr', hv_d0']
    exact int_nat2_toNat _ _ _ _
  apply both_run_cons_assign M bounds; · exact hsafe_offcs _ "dim_range1" _ _
  · simp only [evalExpr, evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, bop, numeric,
      Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Option.bind_some, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_oc1b hv_oc1b
  have hv_oc1b' : ∀ i : TileIndex [p.BLOCK_SEQ, 1, p.BLOCK_PAIRS],
      (v_oc1b i).toNat = (s.pids 1 * p.BLOCK_SEQ + i.1.val) * p.stride_cosbs + (2 * i.2.2.1.val + 1) * p.stride_cosd := by
    intro ⟨sq, _, d, _⟩; rw [hv_oc1b]
    simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, TileShape.insertAxis, TileShape.dropInsertedIndex,
      hv_sr', hv_d1']
    exact int_nat2_toNat _ _ _ _
  -- 26..31: k0, k1, cos0, sin0, cos1, sin1
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeCompute]
    refine safeOp_load_region_maskOther M (some .fp32) bounds _
      (by rw [safeOp_castIntToNat]; exact safeOp_ref ..) (hsafe_m3 _ _ _)
      (by rw [safeOp_broadcast]; exact safeOp_const ..)
      (offsets := fun i => (v_ok0 i).toNat) (active := maskK)
      (by simp only [evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
      (hmaskK_ev _ _ (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
    intro ⟨sq, h, d, _⟩ hi
    simp only [maskK, Bool.and_eq_true, decide_eq_true_eq] at hi
    dsimp only; rw [hv_ok0']; dsimp only; have hb := hKB sq.val h.val d.val sq.isLt h.isLt d.isLt hi.1.1 hi.1.2 hi.2
    have hle : (2 * d.val) * p.stride_kd ≤ (2 * d.val + 1) * p.stride_kd := Nat.mul_le_mul_right _ (by omega)
    change _ < bounds p.K; omega
  · exact evalExpr_compute_load_fp32_region_maskOther M
      (by simp only [evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (hmaskK_ev _ _ (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
      (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
  intro v_k0 hv_k0
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeCompute]
    refine safeOp_load_region_maskOther M (some .fp32) bounds _
      (by rw [safeOp_castIntToNat]; exact safeOp_ref ..) (hsafe_m3 _ _ _)
      (by rw [safeOp_broadcast]; exact safeOp_const ..)
      (offsets := fun i => (v_ok1 i).toNat) (active := maskK)
      (by simp only [evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
      (hmaskK_ev _ _ (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
    intro ⟨sq, h, d, _⟩ hi
    simp only [maskK, Bool.and_eq_true, decide_eq_true_eq] at hi
    dsimp only; rw [hv_ok1']; dsimp only; exact hKB sq.val h.val d.val sq.isLt h.isLt d.isLt hi.1.1 hi.1.2 hi.2
  · exact evalExpr_compute_load_fp32_region_maskOther M
      (by simp only [evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (hmaskK_ev _ _ (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
      (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
  intro v_k1 hv_k1
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeCompute]
    refine safeOp_load_region_maskOther M (some .fp32) bounds _
      (by rw [safeOp_castIntToNat]; exact safeOp_ref ..) (hsafe_mcs _ _)
      (by rw [safeOp_broadcast]; exact safeOp_const ..)
      (offsets := fun i => (v_oc0b i).toNat) (active := maskCS)
      (by simp only [evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
      (hmaskCS_ev _ _ (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
    intro ⟨sq, _, d, _⟩ hi
    simp only [maskCS, Bool.and_eq_true, decide_eq_true_eq] at hi
    dsimp only; rw [hv_oc0b']; dsimp only; have hb := hCosB sq.val d.val sq.isLt d.isLt hi.1 hi.2
    have hle : (2 * d.val) * p.stride_cosd ≤ (2 * d.val + 1) * p.stride_cosd := Nat.mul_le_mul_right _ (by omega)
    change _ < bounds p.Cos; omega
  · exact evalExpr_compute_load_fp32_region_maskOther M
      (by simp only [evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (hmaskCS_ev _ _ (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
      (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
  intro v_c0b hv_c0b
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeCompute]
    refine safeOp_load_region_maskOther M (some .fp32) bounds _
      (by rw [safeOp_castIntToNat]; exact safeOp_ref ..) (hsafe_mcs _ _)
      (by rw [safeOp_broadcast]; exact safeOp_const ..)
      (offsets := fun i => (v_os0 i).toNat) (active := maskCS)
      (by simp only [evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
      (hmaskCS_ev _ _ (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
    intro ⟨sq, _, d, _⟩ hi
    simp only [maskCS, Bool.and_eq_true, decide_eq_true_eq] at hi
    dsimp only; rw [hv_os0']; dsimp only; have hb := hSinB sq.val d.val sq.isLt d.isLt hi.1 hi.2
    have hle : (2 * d.val) * p.stride_sind ≤ (2 * d.val + 1) * p.stride_sind := Nat.mul_le_mul_right _ (by omega)
    change _ < bounds p.Sin; omega
  · exact evalExpr_compute_load_fp32_region_maskOther M
      (by simp only [evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (hmaskCS_ev _ _ (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
      (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
  intro v_s0b hv_s0b
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeCompute]
    refine safeOp_load_region_maskOther M (some .fp32) bounds _
      (by rw [safeOp_castIntToNat]; exact safeOp_ref ..) (hsafe_mcs _ _)
      (by rw [safeOp_broadcast]; exact safeOp_const ..)
      (offsets := fun i => (v_oc1b i).toNat) (active := maskCS)
      (by simp only [evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
      (hmaskCS_ev _ _ (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
    intro ⟨sq, _, d, _⟩ hi
    simp only [maskCS, Bool.and_eq_true, decide_eq_true_eq] at hi
    dsimp only; rw [hv_oc1b']; dsimp only; exact hCosB sq.val d.val sq.isLt d.isLt hi.1 hi.2
  · exact evalExpr_compute_load_fp32_region_maskOther M
      (by simp only [evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (hmaskCS_ev _ _ (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
      (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
  intro v_c1b hv_c1b
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeCompute]
    refine safeOp_load_region_maskOther M (some .fp32) bounds _
      (by rw [safeOp_castIntToNat]; exact safeOp_ref ..) (hsafe_mcs _ _)
      (by rw [safeOp_broadcast]; exact safeOp_const ..)
      (offsets := fun i => (v_os1 i).toNat) (active := maskCS)
      (by simp only [evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
      (hmaskCS_ev _ _ (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
    intro ⟨sq, _, d, _⟩ hi
    simp only [maskCS, Bool.and_eq_true, decide_eq_true_eq] at hi
    dsimp only; rw [hv_os1']; dsimp only; exact hSinB sq.val d.val sq.isLt d.isLt hi.1 hi.2
  · exact evalExpr_compute_load_fp32_region_maskOther M
      (by simp only [evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (hmaskCS_ev _ _ (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
      (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
  intro v_s1b hv_s1b
  -- 32, 33: out_k0, out_k1
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeCompute, Safety.safeOp]; exact ⟨⟨safeOp_ref .., safeOp_ref ..⟩, ⟨safeOp_ref .., safeOp_ref ..⟩⟩
  · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, State.setReg_same, State.setReg_ne_name,
      bop, numeric, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_ok_out0 hv_ok_out0
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeCompute, Safety.safeOp]; exact ⟨⟨safeOp_ref .., safeOp_ref ..⟩, ⟨safeOp_ref .., safeOp_ref ..⟩⟩
  · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, State.setReg_same, State.setReg_ne_name,
      bop, numeric, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_ok_out1 hv_ok_out1
  -- 34, 35: store K0, K1
  apply both_run_cons_store_abs M bounds
  · refine stepSafe_store_region_mask M bounds _ (by rw [safeOp_castIntToNat]; exact safeOp_ref ..)
      (by simp only [Safety.safeExpr, Safety.safeCompute]; exact safeOp_ref ..) (hsafe_m3 _ _ _)
      (offsets := fun i => (v_ok0 i).toNat) (active := maskK)
      (by simp only [evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
      (hmaskK_ev _ _ (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
    intro ⟨sq, h, d, _⟩ hi
    simp only [maskK, Bool.and_eq_true, decide_eq_true_eq] at hi
    dsimp only; rw [hv_ok0']; dsimp only; have hb := hKB sq.val h.val d.val sq.isLt h.isLt d.isLt hi.1.1 hi.1.2 hi.2
    have hle : (2 * d.val) * p.stride_kd ≤ (2 * d.val + 1) * p.stride_kd := Nat.mul_le_mul_right _ (by omega)
    change _ < bounds p.K; omega
  · exact step_store_region_mask_eq M
      (by simp only [evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (by simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (hmaskK_ev _ _ (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
  intro s3 m3 hm3 hs3m hs3r _ _ _
  apply both_run_cons_store_abs M bounds
  · refine stepSafe_store_region_mask M bounds _ (by rw [safeOp_castIntToNat]; exact safeOp_ref ..)
      (by simp only [Safety.safeExpr, Safety.safeCompute]; exact safeOp_ref ..) (hsafe_m3 _ _ _)
      (offsets := fun i => (v_ok1 i).toNat) (active := maskK)
      (by simp only [evalOp, hs3r, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
      (hmaskK_ev _ _ (by simp only [hs3r, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [hs3r, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [hs3r, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
    intro ⟨sq, h, d, _⟩ hi
    simp only [maskK, Bool.and_eq_true, decide_eq_true_eq] at hi
    dsimp only; rw [hv_ok1']; dsimp only; exact hKB sq.val h.val d.val sq.isLt h.isLt d.isLt hi.1.1 hi.1.2 hi.2
  · exact step_store_region_mask_eq M
      (by simp only [evalOp, hs3r, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (by simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, hs3r, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (hmaskK_ev _ _ (by simp only [hs3r, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [hs3r, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [hs3r, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
  intro s4 m4 hm4 hs4m _ _ _ _
  simp only [State.setReg_mem, hs2m] at hm3
  simp only [hs3m] at hm4
  refine both_run_nil M bounds ⟨?_, ?_, ?_⟩
  · -- frame
    intro r o hnot
    rw [hs4m]
    have h4 : m4 r o = m3 r o := by
      rw [hm4]; apply memFold_frame; intro ⟨sq, h, d, _⟩ _ ha
      simp only [maskK, Bool.and_eq_true, decide_eq_true_eq] at ha
      by_contra hc; push Not at hc; apply hnot; right
      refine ⟨hc.1, sq.val, h.val, d.val, sq.isLt, h.isLt, d.isLt, ha.1.1, ha.1.2, ha.2, Or.inr ?_⟩
      rw [hc.2, hv_ok1']
    have h3 : m3 r o = m2 r o := by
      rw [hm3]; apply memFold_frame; intro ⟨sq, h, d, _⟩ _ ha
      simp only [maskK, Bool.and_eq_true, decide_eq_true_eq] at ha
      by_contra hc; push Not at hc; apply hnot; right
      refine ⟨hc.1, sq.val, h.val, d.val, sq.isLt, h.isLt, d.isLt, ha.1.1, ha.1.2, ha.2, Or.inl ?_⟩
      rw [hc.2, hv_ok0']
    have h2 : m2 r o = m1 r o := by
      rw [hm2]; apply memFold_frame; intro ⟨sq, h, d, _⟩ _ ha
      simp only [maskQ, Bool.and_eq_true, decide_eq_true_eq] at ha
      by_contra hc; push Not at hc; apply hnot; left
      refine ⟨hc.1, sq.val, h.val, d.val, sq.isLt, h.isLt, d.isLt, ha.1.1, ha.1.2, ha.2, Or.inr ?_⟩
      rw [hc.2, hv_oq1']
    have h1 : m1 r o = s.mem r o := by
      rw [hm1]; apply memFold_frame; intro ⟨sq, h, d, _⟩ _ ha
      simp only [maskQ, Bool.and_eq_true, decide_eq_true_eq] at ha
      by_contra hc; push Not at hc; apply hnot; left
      refine ⟨hc.1, sq.val, h.val, d.val, sq.isLt, h.isLt, d.isLt, ha.1.1, ha.1.2, ha.2, Or.inl ?_⟩
      rw [hc.2, hv_oq0']
    exact h4.trans (h3.trans (h2.trans h1))
  · -- Q readback
    intro si hi di hsi hhi hdi hseq hhq hrot
    let idx : TileIndex [p.BLOCK_SEQ, p.BLOCK_HEAD, p.BLOCK_PAIRS] := (⟨si, hsi⟩, ⟨hi, hhi⟩, ⟨di, hdi⟩, PUnit.unit)
    have haq : maskQ idx = Bool.true := by simp only [maskQ, idx, hseq, hhq, hrot, decide_true, Bool.and_self]
    have hpass43 : ∀ o, m4 p.Q o = m2 p.Q o := fun o =>
      (by rw [hm4]; exact memFold_frame _ _ _ _ _ _ _ (fun _ _ _ => Or.inl hqk) : m4 p.Q o = m3 p.Q o).trans
      (by rw [hm3]; exact memFold_frame _ _ _ _ _ _ _ (fun _ _ _ => Or.inl hqk))
    have hrb1 : m1 p.Q ((s.pids 1 * p.BLOCK_SEQ + si) * p.stride_qbs + (s.pids 0 * p.BLOCK_HEAD + hi) * p.stride_qh + (2 * di) * p.stride_qd) =
        Cell.mk .real (v_out0 idx) := by
      have h1 := memFold_readback_tile maskQ (fun i => (p.Q, (v_oq0 i).toNat)) (fun i => Cell.mk .real (v_out0 i)) s.mem idx haq (by
        intro ⟨sq', h', d', _⟩ haj hEq
        simp only [maskQ, Bool.and_eq_true, decide_eq_true_eq] at haj
        have hEq2 := congrArg Prod.snd hEq; dsimp only [idx] at hEq2; rw [hv_oq0', hv_oq0'] at hEq2; dsimp only at hEq2
        have hEq2' : (s.pids 1 * p.BLOCK_SEQ + sq'.val) * p.stride_qbs + (s.pids 0 * p.BLOCK_HEAD + h'.val) * p.stride_qh + (2 * d'.val + 0) * p.stride_qd = (s.pids 1 * p.BLOCK_SEQ + si) * p.stride_qbs + (s.pids 0 * p.BLOCK_HEAD + hi) * p.stride_qh + (2 * di + 0) * p.stride_qd := by simpa only [Nat.add_zero] using hEq2
        have ⟨hs, hh, hd, _⟩ := rotaryEmb_offset_inj (b1 := 0) (b2 := 0) hqd hqh hqbs haj.1.2 hhq haj.2 hrot (by omega) (by omega) hEq2'
        exact Prod.ext (Fin.ext (by dsimp only [idx]; omega)) (Prod.ext (Fin.ext (by dsimp only [idx]; omega)) (Prod.ext (Fin.ext (by dsimp only [idx]; exact hd)) rfl)))
      dsimp only at h1; rw [hv_oq0'] at h1; rw [hm1]; exact h1
    have hrb2 : m2 p.Q ((s.pids 1 * p.BLOCK_SEQ + si) * p.stride_qbs + (s.pids 0 * p.BLOCK_HEAD + hi) * p.stride_qh + (2 * di + 1) * p.stride_qd) =
        Cell.mk .real (v_out1 idx) := by
      have h2 := memFold_readback_tile maskQ (fun i => (p.Q, (v_oq1 i).toNat)) (fun i => Cell.mk .real (v_out1 i)) m1 idx haq (by
        intro ⟨sq', h', d', _⟩ haj hEq
        simp only [maskQ, Bool.and_eq_true, decide_eq_true_eq] at haj
        have hEq2 := congrArg Prod.snd hEq; dsimp only [idx] at hEq2; rw [hv_oq1', hv_oq1'] at hEq2; dsimp only at hEq2
        have ⟨hs, hh, hd, _⟩ := rotaryEmb_offset_inj (b1 := 1) (b2 := 1) hqd hqh hqbs haj.1.2 hhq haj.2 hrot (by omega) (by omega) hEq2
        exact Prod.ext (Fin.ext (by dsimp only [idx]; omega)) (Prod.ext (Fin.ext (by dsimp only [idx]; omega)) (Prod.ext (Fin.ext (by dsimp only [idx]; exact hd)) rfl)))
      dsimp only at h2; rw [hv_oq1'] at h2; rw [hm2]; exact h2
    have h21 : m2 p.Q ((s.pids 1 * p.BLOCK_SEQ + si) * p.stride_qbs + (s.pids 0 * p.BLOCK_HEAD + hi) * p.stride_qh + (2 * di) * p.stride_qd) =
        m1 p.Q ((s.pids 1 * p.BLOCK_SEQ + si) * p.stride_qbs + (s.pids 0 * p.BLOCK_HEAD + hi) * p.stride_qh + (2 * di) * p.stride_qd) := by
      rw [hm2]; apply memFold_frame; intro ⟨sq', h', d', _⟩ _ haj
      simp only [maskQ, Bool.and_eq_true, decide_eq_true_eq] at haj
      right; dsimp only; rw [hv_oq1']; dsimp only; intro hEq
      have hEq' : (s.pids 1 * p.BLOCK_SEQ + si) * p.stride_qbs + (s.pids 0 * p.BLOCK_HEAD + hi) * p.stride_qh + (2 * di + 0) * p.stride_qd = (s.pids 1 * p.BLOCK_SEQ + sq'.val) * p.stride_qbs + (s.pids 0 * p.BLOCK_HEAD + h'.val) * p.stride_qh + (2 * d'.val + 1) * p.stride_qd := by simpa only [Nat.add_zero] using hEq
      have ⟨_, _, _, hb⟩ := rotaryEmb_offset_inj (b1 := 0) (b2 := 1) hqd hqh hqbs hhq haj.1.2 hrot haj.2 (by omega) (by omega) hEq'
      omega
    constructor
    · rw [hs4m, hpass43, h21, hrb1]; congr 1
      simp only [rotaryEmbOpaquePair, hv_out0, hv_q0, hv_q1, hv_c0, hv_s0,
        bop, Broadcast.leftIndex_consR, Broadcast.leftIndex_consL, Broadcast.leftIndex_consSame, Broadcast.leftIndex_nil, Broadcast.rightIndex_consR, Broadcast.rightIndex_consL, Broadcast.rightIndex_consSame, Broadcast.rightIndex_nil, maskQ, maskCS, idx,
        hseq, hhq, hrot, decide_true, Bool.and_self, ↓reduceIte, State.setReg_mem, hv_oq0', hv_oq1', hv_oc0', hv_os0']
    · rw [hs4m, hpass43, hrb2]; congr 1
      simp only [rotaryEmbOpaquePair, hv_out1, hv_q0, hv_q1, hv_c1, hv_s1,
        bop, Broadcast.leftIndex_consR, Broadcast.leftIndex_consL, Broadcast.leftIndex_consSame, Broadcast.leftIndex_nil, Broadcast.rightIndex_consR, Broadcast.rightIndex_consL, Broadcast.rightIndex_consSame, Broadcast.rightIndex_nil, maskQ, maskCS, idx,
        hseq, hhq, hrot, decide_true, Bool.and_self, ↓reduceIte, State.setReg_mem, hv_oq0', hv_oq1', hv_oc1', hv_os1']
  · -- K readback
    intro si hi di hsi hhi hdi hseq hhk hrot
    let idx : TileIndex [p.BLOCK_SEQ, p.BLOCK_HEAD, p.BLOCK_PAIRS] := (⟨si, hsi⟩, ⟨hi, hhi⟩, ⟨di, hdi⟩, PUnit.unit)
    have hak : maskK idx = Bool.true := by simp only [maskK, idx, hseq, hhk, hrot, decide_true, Bool.and_self]
    have hrb1 : m3 p.K ((s.pids 1 * p.BLOCK_SEQ + si) * p.stride_kbs + (s.pids 0 * p.BLOCK_HEAD + hi) * p.stride_kh + (2 * di) * p.stride_kd) =
        Cell.mk .real (v_ok_out0 idx) := by
      have h1 := memFold_readback_tile maskK (fun i => (p.K, (v_ok0 i).toNat)) (fun i => Cell.mk .real (v_ok_out0 i)) m2 idx hak (by
        intro ⟨sq', h', d', _⟩ haj hEq
        simp only [maskK, Bool.and_eq_true, decide_eq_true_eq] at haj
        have hEq2 := congrArg Prod.snd hEq; dsimp only [idx] at hEq2; rw [hv_ok0', hv_ok0'] at hEq2; dsimp only at hEq2
        have hEq2' : (s.pids 1 * p.BLOCK_SEQ + sq'.val) * p.stride_kbs + (s.pids 0 * p.BLOCK_HEAD + h'.val) * p.stride_kh + (2 * d'.val + 0) * p.stride_kd = (s.pids 1 * p.BLOCK_SEQ + si) * p.stride_kbs + (s.pids 0 * p.BLOCK_HEAD + hi) * p.stride_kh + (2 * di + 0) * p.stride_kd := by simpa only [Nat.add_zero] using hEq2
        have ⟨hs, hh, hd, _⟩ := rotaryEmb_offset_inj (b1 := 0) (b2 := 0) hkd hkh hkbs haj.1.2 hhk haj.2 hrot (by omega) (by omega) hEq2'
        exact Prod.ext (Fin.ext (by dsimp only [idx]; omega)) (Prod.ext (Fin.ext (by dsimp only [idx]; omega)) (Prod.ext (Fin.ext (by dsimp only [idx]; exact hd)) rfl)))
      dsimp only at h1; rw [hv_ok0'] at h1; rw [hm3]; exact h1
    have hrb2 : m4 p.K ((s.pids 1 * p.BLOCK_SEQ + si) * p.stride_kbs + (s.pids 0 * p.BLOCK_HEAD + hi) * p.stride_kh + (2 * di + 1) * p.stride_kd) =
        Cell.mk .real (v_ok_out1 idx) := by
      have h2 := memFold_readback_tile maskK (fun i => (p.K, (v_ok1 i).toNat)) (fun i => Cell.mk .real (v_ok_out1 i)) m3 idx hak (by
        intro ⟨sq', h', d', _⟩ haj hEq
        simp only [maskK, Bool.and_eq_true, decide_eq_true_eq] at haj
        have hEq2 := congrArg Prod.snd hEq; dsimp only [idx] at hEq2; rw [hv_ok1', hv_ok1'] at hEq2; dsimp only at hEq2
        have ⟨hs, hh, hd, _⟩ := rotaryEmb_offset_inj (b1 := 1) (b2 := 1) hkd hkh hkbs haj.1.2 hhk haj.2 hrot (by omega) (by omega) hEq2
        exact Prod.ext (Fin.ext (by dsimp only [idx]; omega)) (Prod.ext (Fin.ext (by dsimp only [idx]; omega)) (Prod.ext (Fin.ext (by dsimp only [idx]; exact hd)) rfl)))
      dsimp only at h2; rw [hv_ok1'] at h2; rw [hm4]; exact h2
    have h43 : m4 p.K ((s.pids 1 * p.BLOCK_SEQ + si) * p.stride_kbs + (s.pids 0 * p.BLOCK_HEAD + hi) * p.stride_kh + (2 * di) * p.stride_kd) =
        m3 p.K ((s.pids 1 * p.BLOCK_SEQ + si) * p.stride_kbs + (s.pids 0 * p.BLOCK_HEAD + hi) * p.stride_kh + (2 * di) * p.stride_kd) := by
      rw [hm4]; apply memFold_frame; intro ⟨sq', h', d', _⟩ _ haj
      simp only [maskK, Bool.and_eq_true, decide_eq_true_eq] at haj
      right; dsimp only; rw [hv_ok1']; dsimp only; intro hEq
      have hEq' : (s.pids 1 * p.BLOCK_SEQ + si) * p.stride_kbs + (s.pids 0 * p.BLOCK_HEAD + hi) * p.stride_kh + (2 * di + 0) * p.stride_kd = (s.pids 1 * p.BLOCK_SEQ + sq'.val) * p.stride_kbs + (s.pids 0 * p.BLOCK_HEAD + h'.val) * p.stride_kh + (2 * d'.val + 1) * p.stride_kd := by simpa only [Nat.add_zero] using hEq
      have ⟨_, _, _, hb⟩ := rotaryEmb_offset_inj (b1 := 0) (b2 := 1) hkd hkh hkbs hhk haj.1.2 hrot haj.2 (by omega) (by omega) hEq'
      omega
    constructor
    · rw [hs4m, h43, hrb1]; congr 1
      simp only [rotaryEmbOpaquePair, hv_ok_out0, hv_k0, hv_k1, hv_c0b, hv_s0b,
        bop, Broadcast.leftIndex_consR, Broadcast.leftIndex_consL, Broadcast.leftIndex_consSame, Broadcast.leftIndex_nil, Broadcast.rightIndex_consR, Broadcast.rightIndex_consL, Broadcast.rightIndex_consSame, Broadcast.rightIndex_nil, maskK, maskCS, idx,
        hseq, hhk, hrot, decide_true, Bool.and_self, ↓reduceIte, State.setReg_mem, hs2m, hv_ok0', hv_ok1', hv_oc0b', hv_os0',
        hm2_neQ p.K _ hqk.symm, hm2_neQ p.Cos _ hqc.symm, hm2_neQ p.Sin _ hqs.symm]
    · rw [hs4m, hrb2]; congr 1
      simp only [rotaryEmbOpaquePair, hv_ok_out1, hv_k0, hv_k1, hv_c1b, hv_s1b,
        bop, Broadcast.leftIndex_consR, Broadcast.leftIndex_consL, Broadcast.leftIndex_consSame, Broadcast.leftIndex_nil, Broadcast.rightIndex_consR, Broadcast.rightIndex_consL, Broadcast.rightIndex_consSame, Broadcast.rightIndex_nil, maskK, maskCS, idx,
        hseq, hhk, hrot, decide_true, Bool.and_self, ↓reduceIte, State.setReg_mem, hs2m, hv_ok0', hv_ok1', hv_oc1b', hv_os1',
        hm2_neQ p.K _ hqk.symm, hm2_neQ p.Cos _ hqc.symm, hm2_neQ p.Sin _ hqs.symm]

/-- Whole-grid invocations for `rotary_emb` over 2D grid `(n_head_blocks, n_seq_blocks)`. -/
def rotaryEmbJobs {α : Type} [Inhabited α] (M : Algebra α)
    (p : VeriTile.Bench.Repairs.RotaryEmb.Kernels.Layout)
    (n_head_blocks n_seq_blocks : Nat) : List (Invocation α) :=
  (coords2D n_head_blocks n_seq_blocks).map fun c =>
    mkInvocation M (VeriTile.Bench.Repairs.RotaryEmb.Kernels.sourceKernel p)
      (fun a => if a = 0 then c.1 else if a = 1 then c.2 else 0)

def rotaryEmbGridWrites {α : Type} [Inhabited α] (M : Algebra α)
    (p : VeriTile.Bench.Repairs.RotaryEmb.Kernels.Layout)
    (n_head_blocks n_seq_blocks : Nat) :
    Fin (rotaryEmbJobs M p n_head_blocks n_seq_blocks).length → RegionName → Nat → Prop :=
  fun i r o =>
    have hlen : (rotaryEmbJobs M p n_head_blocks n_seq_blocks).length =
      (coords2D n_head_blocks n_seq_blocks).length := List.length_map _
    let c := (coords2D n_head_blocks n_seq_blocks)[i.val]'(hlen ▸ i.isLt)
    rotaryEmbProgramWrites p c.1 c.2 r o

/-- **Row 7 (`rotary_emb`) whole-grid structural theorem:**
Directly on `RotaryEmb.Kernels.sourceKernel` under arbitrary opaque `Algebra α`. -/
theorem rotaryEmb_structural {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat)
    (p : VeriTile.Bench.Repairs.RotaryEmb.Kernels.Layout)
    (n_head_blocks n_seq_blocks : Nat)
    (hqk : p.Q ≠ p.K) (hqc : p.Q ≠ p.Cos) (hqs : p.Q ≠ p.Sin)
    (hBH : 0 < p.BLOCK_HEAD) (hBS : 0 < p.BLOCK_SEQ)
    (hqd : 0 < p.stride_qd) (hqh : p.ROTARY_DIM * p.stride_qd ≤ p.stride_qh) (hqbs : p.HEAD_Q * p.stride_qh ≤ p.stride_qbs)
    (hkd : 0 < p.stride_kd) (hkh : p.ROTARY_DIM * p.stride_kd ≤ p.stride_kh) (hkbs : p.HEAD_K * p.stride_kh ≤ p.stride_kbs)
    (hQB : ∀ seq head d, seq < p.max_total_len → head < p.HEAD_Q → 2 * d + 1 < p.ROTARY_DIM → d < p.BLOCK_PAIRS →
      seq * p.stride_qbs + head * p.stride_qh + (2 * d + 1) * p.stride_qd < bounds p.Q)
    (hKB : ∀ seq head d, seq < p.max_total_len → head < p.HEAD_K → 2 * d + 1 < p.ROTARY_DIM → d < p.BLOCK_PAIRS →
      seq * p.stride_kbs + head * p.stride_kh + (2 * d + 1) * p.stride_kd < bounds p.K)
    (hCosB : ∀ seq d, seq < p.max_total_len → 2 * d + 1 < p.ROTARY_DIM → d < p.BLOCK_PAIRS →
      seq * p.stride_cosbs + (2 * d + 1) * p.stride_cosd < bounds p.Cos)
    (hSinB : ∀ seq d, seq < p.max_total_len → 2 * d + 1 < p.ROTARY_DIM → d < p.BLOCK_PAIRS →
      seq * p.stride_sinbs + (2 * d + 1) * p.stride_sind < bounds p.Sin)
    (initial : State α) :
    let jobs := rotaryEmbJobs M p n_head_blocks n_seq_blocks
    let writes := rotaryEmbGridWrites M p n_head_blocks n_seq_blocks
    (∀ i : Fin jobs.length, jobs[i].Safe bounds initial) ∧
    ∃ final, Nonempty (OrdinaryRun jobs writes initial final) ∧
      (∀ r o, (∀ i : Fin jobs.length, ¬ writes i r o) → final.mem r o = initial.mem r o) ∧
      (∀ seq head d, seq < p.max_total_len → seq / p.BLOCK_SEQ < n_seq_blocks →
        head < p.HEAD_Q → head / p.BLOCK_HEAD < n_head_blocks →
        2 * d + 1 < p.ROTARY_DIM → d < p.BLOCK_PAIRS →
        final.mem p.Q (seq * p.stride_qbs + head * p.stride_qh + (2 * d) * p.stride_qd) =
          Cell.mk .real (rotaryEmbOpaquePair M p.Q p.Cos p.Sin p.stride_qbs p.stride_qh p.stride_qd
            p.stride_cosbs p.stride_cosd p.stride_sinbs p.stride_sind initial seq head d).1 ∧
        final.mem p.Q (seq * p.stride_qbs + head * p.stride_qh + (2 * d + 1) * p.stride_qd) =
          Cell.mk .real (rotaryEmbOpaquePair M p.Q p.Cos p.Sin p.stride_qbs p.stride_qh p.stride_qd
            p.stride_cosbs p.stride_cosd p.stride_sinbs p.stride_sind initial seq head d).2) ∧
      (∀ seq head d, seq < p.max_total_len → seq / p.BLOCK_SEQ < n_seq_blocks →
        head < p.HEAD_K → head / p.BLOCK_HEAD < n_head_blocks →
        2 * d + 1 < p.ROTARY_DIM → d < p.BLOCK_PAIRS →
        final.mem p.K (seq * p.stride_kbs + head * p.stride_kh + (2 * d) * p.stride_kd) =
          Cell.mk .real (rotaryEmbOpaquePair M p.K p.Cos p.Sin p.stride_kbs p.stride_kh p.stride_kd
            p.stride_cosbs p.stride_cosd p.stride_sinbs p.stride_sind initial seq head d).1 ∧
        final.mem p.K (seq * p.stride_kbs + head * p.stride_kh + (2 * d + 1) * p.stride_kd) =
          Cell.mk .real (rotaryEmbOpaquePair M p.K p.Cos p.Sin p.stride_kbs p.stride_kh p.stride_kd
            p.stride_cosbs p.stride_cosd p.stride_sinbs p.stride_sind initial seq head d).2) := by
  intro jobs writes
  have hlen : jobs.length = (coords2D n_head_blocks n_seq_blocks).length := List.length_map _
  have hper : ∀ i : Fin jobs.length,
      let c := (coords2D n_head_blocks n_seq_blocks)[i.val]'(hlen ▸ i.isLt)
      jobs[i].Safe bounds initial ∧
      ∃ f, jobs[i].run initial = some f ∧
        (∀ r o, ¬ writes i r o → f.mem r o = initial.mem r o) ∧
        (∀ si hi di, si < p.BLOCK_SEQ → hi < p.BLOCK_HEAD → di < p.BLOCK_PAIRS →
          c.2 * p.BLOCK_SEQ + si < p.max_total_len → c.1 * p.BLOCK_HEAD + hi < p.HEAD_Q → 2 * di + 1 < p.ROTARY_DIM →
          f.mem p.Q ((c.2 * p.BLOCK_SEQ + si) * p.stride_qbs + (c.1 * p.BLOCK_HEAD + hi) * p.stride_qh + (2 * di) * p.stride_qd) =
            Cell.mk .real (rotaryEmbOpaquePair M p.Q p.Cos p.Sin p.stride_qbs p.stride_qh p.stride_qd
              p.stride_cosbs p.stride_cosd p.stride_sinbs p.stride_sind initial (c.2 * p.BLOCK_SEQ + si) (c.1 * p.BLOCK_HEAD + hi) di).1 ∧
          f.mem p.Q ((c.2 * p.BLOCK_SEQ + si) * p.stride_qbs + (c.1 * p.BLOCK_HEAD + hi) * p.stride_qh + (2 * di + 1) * p.stride_qd) =
            Cell.mk .real (rotaryEmbOpaquePair M p.Q p.Cos p.Sin p.stride_qbs p.stride_qh p.stride_qd
              p.stride_cosbs p.stride_cosd p.stride_sinbs p.stride_sind initial (c.2 * p.BLOCK_SEQ + si) (c.1 * p.BLOCK_HEAD + hi) di).2) ∧
        (∀ si hi di, si < p.BLOCK_SEQ → hi < p.BLOCK_HEAD → di < p.BLOCK_PAIRS →
          c.2 * p.BLOCK_SEQ + si < p.max_total_len → c.1 * p.BLOCK_HEAD + hi < p.HEAD_K → 2 * di + 1 < p.ROTARY_DIM →
          f.mem p.K ((c.2 * p.BLOCK_SEQ + si) * p.stride_kbs + (c.1 * p.BLOCK_HEAD + hi) * p.stride_kh + (2 * di) * p.stride_kd) =
            Cell.mk .real (rotaryEmbOpaquePair M p.K p.Cos p.Sin p.stride_kbs p.stride_kh p.stride_kd
              p.stride_cosbs p.stride_cosd p.stride_sinbs p.stride_sind initial (c.2 * p.BLOCK_SEQ + si) (c.1 * p.BLOCK_HEAD + hi) di).1 ∧
          f.mem p.K ((c.2 * p.BLOCK_SEQ + si) * p.stride_kbs + (c.1 * p.BLOCK_HEAD + hi) * p.stride_kh + (2 * di + 1) * p.stride_kd) =
            Cell.mk .real (rotaryEmbOpaquePair M p.K p.Cos p.Sin p.stride_kbs p.stride_kh p.stride_kd
              p.stride_cosbs p.stride_cosd p.stride_sinbs p.stride_sind initial (c.2 * p.BLOCK_SEQ + si) (c.1 * p.BLOCK_HEAD + hi) di).2) := by
    intro i
    let c := (coords2D n_head_blocks n_seq_blocks)[i.val]'(hlen ▸ i.isLt)
    have hjob : jobs[i] = mkInvocation M (VeriTile.Bench.Repairs.RotaryEmb.Kernels.sourceKernel p)
        (fun a => if a = 0 then c.1 else if a = 1 then c.2 else 0) := List.getElem_map _
    rw [hjob]
    have h1 := rotaryEmb_exec_one M bounds p hqk hqc hqs hqd hqh hqbs hkd hkh hkbs
      ((mkInvocation M (VeriTile.Bench.Repairs.RotaryEmb.Kernels.sourceKernel p) (fun a => if a = 0 then c.1 else if a = 1 then c.2 else 0)).initial initial)
      (fun si hi di hsi hhi hdi hseq hhq hrot => by
        simp only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] at hseq hhq ⊢
        exact hQB _ _ _ hseq hhq hrot hdi)
      (fun si hi di hsi hhi hdi hseq hhk hrot => by
        simp only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] at hseq hhk ⊢
        exact hKB _ _ _ hseq hhk hrot hdi)
      (fun si di hsi hdi hseq hrot => by
        simp only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] at hseq ⊢
        exact hCosB _ _ hseq hrot hdi)
      (fun si di hsi hdi hseq hrot => by
        simp only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] at hseq ⊢
        exact hSinB _ _ hseq hrot hdi)
    refine ⟨h1.1, ?_⟩
    obtain ⟨f, hf, hfr, hrq, hrk⟩ := h1.2
    refine ⟨f, hf, ?_, ?_, ?_⟩
    · intro r o hnot
      have := hfr r o (by simpa only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using hnot)
      simpa only [mkInvocation_initial_mem] using this
    · intro si hi di hsi hhi hdi hseq hhq hrot
      simpa only [mkInvocation_initial_pids, mkInvocation_initial_mem, ↓reduceIte, show (1 : Nat) ≠ 0 by decide, rotaryEmbOpaquePair] using
        hrq si hi di hsi hhi hdi (by simpa only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using hseq)
          (by simpa only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using hhq) hrot
    · intro si hi di hsi hhi hdi hseq hhk hrot
      simpa only [mkInvocation_initial_pids, mkInvocation_initial_mem, ↓reduceIte, show (1 : Nat) ≠ 0 by decide, rotaryEmbOpaquePair] using
        hrk si hi di hsi hhi hdi (by simpa only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using hseq)
          (by simpa only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using hhk) hrot
  let rows : Fin jobs.length → State α := fun i => Classical.choose (hper i).2
  have hrows_spec : ∀ i : Fin jobs.length,
      let c := (coords2D n_head_blocks n_seq_blocks)[i.val]'(hlen ▸ i.isLt)
      jobs[i].run initial = some (rows i) ∧
        (∀ r o, ¬ writes i r o → (rows i).mem r o = initial.mem r o) ∧
        (∀ si hi di, si < p.BLOCK_SEQ → hi < p.BLOCK_HEAD → di < p.BLOCK_PAIRS →
          c.2 * p.BLOCK_SEQ + si < p.max_total_len → c.1 * p.BLOCK_HEAD + hi < p.HEAD_Q → 2 * di + 1 < p.ROTARY_DIM →
          (rows i).mem p.Q ((c.2 * p.BLOCK_SEQ + si) * p.stride_qbs + (c.1 * p.BLOCK_HEAD + hi) * p.stride_qh + (2 * di) * p.stride_qd) =
            Cell.mk .real (rotaryEmbOpaquePair M p.Q p.Cos p.Sin p.stride_qbs p.stride_qh p.stride_qd
              p.stride_cosbs p.stride_cosd p.stride_sinbs p.stride_sind initial (c.2 * p.BLOCK_SEQ + si) (c.1 * p.BLOCK_HEAD + hi) di).1 ∧
          (rows i).mem p.Q ((c.2 * p.BLOCK_SEQ + si) * p.stride_qbs + (c.1 * p.BLOCK_HEAD + hi) * p.stride_qh + (2 * di + 1) * p.stride_qd) =
            Cell.mk .real (rotaryEmbOpaquePair M p.Q p.Cos p.Sin p.stride_qbs p.stride_qh p.stride_qd
              p.stride_cosbs p.stride_cosd p.stride_sinbs p.stride_sind initial (c.2 * p.BLOCK_SEQ + si) (c.1 * p.BLOCK_HEAD + hi) di).2) ∧
        (∀ si hi di, si < p.BLOCK_SEQ → hi < p.BLOCK_HEAD → di < p.BLOCK_PAIRS →
          c.2 * p.BLOCK_SEQ + si < p.max_total_len → c.1 * p.BLOCK_HEAD + hi < p.HEAD_K → 2 * di + 1 < p.ROTARY_DIM →
          (rows i).mem p.K ((c.2 * p.BLOCK_SEQ + si) * p.stride_kbs + (c.1 * p.BLOCK_HEAD + hi) * p.stride_kh + (2 * di) * p.stride_kd) =
            Cell.mk .real (rotaryEmbOpaquePair M p.K p.Cos p.Sin p.stride_kbs p.stride_kh p.stride_kd
              p.stride_cosbs p.stride_cosd p.stride_sinbs p.stride_sind initial (c.2 * p.BLOCK_SEQ + si) (c.1 * p.BLOCK_HEAD + hi) di).1 ∧
          (rows i).mem p.K ((c.2 * p.BLOCK_SEQ + si) * p.stride_kbs + (c.1 * p.BLOCK_HEAD + hi) * p.stride_kh + (2 * di + 1) * p.stride_kd) =
            Cell.mk .real (rotaryEmbOpaquePair M p.K p.Cos p.Sin p.stride_kbs p.stride_kh p.stride_kd
              p.stride_cosbs p.stride_cosd p.stride_sinbs p.stride_sind initial (c.2 * p.BLOCK_SEQ + si) (c.1 * p.BLOCK_HEAD + hi) di).2) :=
    fun i => Classical.choose_spec (hper i).2
  have hdisj : ∀ i j : Fin jobs.length, ∀ r o, writes i r o → writes j r o → i = j := by
    intro i j r o hi hj
    dsimp only [writes, rotaryEmbGridWrites, rotaryEmbProgramWrites] at hi hj
    set c₁ := (coords2D n_head_blocks n_seq_blocks)[i.val]'(hlen ▸ i.isLt)
    set c₂ := (coords2D n_head_blocks n_seq_blocks)[j.val]'(hlen ▸ j.isLt)
    have hc_eq : c₁ = c₂ := by
      rcases hi with ⟨hr1, s1, h1, d1, hs1, hh1, _, hsq1, hhq1, hr1d, ho1⟩ | ⟨hr1, s1, h1, d1, hs1, hh1, _, hsq1, hhk1, hr1d, ho1⟩ <;>
      rcases hj with ⟨hr2, s2, h2, d2, hs2, hh2, _, hsq2, hhq2, hr2d, ho2⟩ | ⟨hr2, s2, h2, d2, hs2, hh2, _, hsq2, hhk2, hr2d, ho2⟩
      · have ⟨hseqEq, hheadEq, _, _⟩ :
            c₁.2 * p.BLOCK_SEQ + s1 = c₂.2 * p.BLOCK_SEQ + s2 ∧
            c₁.1 * p.BLOCK_HEAD + h1 = c₂.1 * p.BLOCK_HEAD + h2 ∧ d1 = d2 ∧ True := by
          rcases ho1 with ho1 | ho1 <;> rcases ho2 with ho2 | ho2
          · have ⟨a, b, c, _⟩ := rotaryEmb_offset_inj (s1 := c₁.2 * p.BLOCK_SEQ + s1) (s2 := c₂.2 * p.BLOCK_SEQ + s2) (b1 := 0) (b2 := 0) hqd hqh hqbs hhq1 hhq2 hr1d hr2d (by omega) (by omega) (by rw [ho1] at ho2; simpa using ho2)
            exact ⟨a, b, c, trivial⟩
          · have ⟨a, b, c, _⟩ := rotaryEmb_offset_inj (s1 := c₁.2 * p.BLOCK_SEQ + s1) (s2 := c₂.2 * p.BLOCK_SEQ + s2) (b1 := 0) (b2 := 1) hqd hqh hqbs hhq1 hhq2 hr1d hr2d (by omega) (by omega) (by rw [ho1] at ho2; simpa using ho2)
            exact ⟨a, b, c, trivial⟩
          · have ⟨a, b, c, _⟩ := rotaryEmb_offset_inj (s1 := c₁.2 * p.BLOCK_SEQ + s1) (s2 := c₂.2 * p.BLOCK_SEQ + s2) (b1 := 1) (b2 := 0) hqd hqh hqbs hhq1 hhq2 hr1d hr2d (by omega) (by omega) (by rw [ho1] at ho2; simpa using ho2)
            exact ⟨a, b, c, trivial⟩
          · have ⟨a, b, c, _⟩ := rotaryEmb_offset_inj (s1 := c₁.2 * p.BLOCK_SEQ + s1) (s2 := c₂.2 * p.BLOCK_SEQ + s2) (b1 := 1) (b2 := 1) hqd hqh hqbs hhq1 hhq2 hr1d hr2d (by omega) (by omega) (by rw [ho1] at ho2; simpa using ho2)
            exact ⟨a, b, c, trivial⟩
        exact Prod.ext (stride2_inj hh1 hh2 hheadEq).1 (stride2_inj hs1 hs2 hseqEq).1
      · exact absurd (hr1.symm.trans hr2) hqk
      · exact absurd (hr2.symm.trans hr1) hqk
      · have ⟨hseqEq, hheadEq, _, _⟩ :
            c₁.2 * p.BLOCK_SEQ + s1 = c₂.2 * p.BLOCK_SEQ + s2 ∧
            c₁.1 * p.BLOCK_HEAD + h1 = c₂.1 * p.BLOCK_HEAD + h2 ∧ d1 = d2 ∧ True := by
          rcases ho1 with ho1 | ho1 <;> rcases ho2 with ho2 | ho2
          · have ⟨a, b, c, _⟩ := rotaryEmb_offset_inj (s1 := c₁.2 * p.BLOCK_SEQ + s1) (s2 := c₂.2 * p.BLOCK_SEQ + s2) (b1 := 0) (b2 := 0) hkd hkh hkbs hhk1 hhk2 hr1d hr2d (by omega) (by omega) (by rw [ho1] at ho2; simpa using ho2)
            exact ⟨a, b, c, trivial⟩
          · have ⟨a, b, c, _⟩ := rotaryEmb_offset_inj (s1 := c₁.2 * p.BLOCK_SEQ + s1) (s2 := c₂.2 * p.BLOCK_SEQ + s2) (b1 := 0) (b2 := 1) hkd hkh hkbs hhk1 hhk2 hr1d hr2d (by omega) (by omega) (by rw [ho1] at ho2; simpa using ho2)
            exact ⟨a, b, c, trivial⟩
          · have ⟨a, b, c, _⟩ := rotaryEmb_offset_inj (s1 := c₁.2 * p.BLOCK_SEQ + s1) (s2 := c₂.2 * p.BLOCK_SEQ + s2) (b1 := 1) (b2 := 0) hkd hkh hkbs hhk1 hhk2 hr1d hr2d (by omega) (by omega) (by rw [ho1] at ho2; simpa using ho2)
            exact ⟨a, b, c, trivial⟩
          · have ⟨a, b, c, _⟩ := rotaryEmb_offset_inj (s1 := c₁.2 * p.BLOCK_SEQ + s1) (s2 := c₂.2 * p.BLOCK_SEQ + s2) (b1 := 1) (b2 := 1) hkd hkh hkbs hhk1 hhk2 hr1d hr2d (by omega) (by omega) (by rw [ho1] at ho2; simpa using ho2)
            exact ⟨a, b, c, trivial⟩
        exact Prod.ext (stride2_inj hh1 hh2 hheadEq).1 (stride2_inj hs1 hs2 hseqEq).1
    exact Fin.ext ((List.Nodup.getElem_inj_iff (coords2D_nodup n_head_blocks n_seq_blocks)).mp hc_eq)
  let ordRun := OrdinaryRun.of_rows jobs writes initial rows
    (fun i => (hrows_spec i).1) (fun i r o h => (hrows_spec i).2.1 r o h) hdisj
  refine ⟨fun i => (hper i).1, OrdinaryRun.merge writes initial rows, ⟨ordRun⟩, ordRun.frame, ?_, ?_⟩
  · intro seq head d hseq hsblk hhq hhblk hrot hd
    obtain ⟨idx, hidx_lt, hidx_eq⟩ := List.mem_iff_getElem.mp (mem_coords2D.mpr ⟨hhblk, hsblk⟩)
    let i : Fin jobs.length := ⟨idx, hlen.symm ▸ hidx_lt⟩
    have hsd : seq / p.BLOCK_SEQ * p.BLOCK_SEQ + seq % p.BLOCK_SEQ = seq := by
      have := Nat.div_add_mod seq p.BLOCK_SEQ; rw [Nat.mul_comm] at this; exact this
    have hhd : head / p.BLOCK_HEAD * p.BLOCK_HEAD + head % p.BLOCK_HEAD = head := by
      have := Nat.div_add_mod head p.BLOCK_HEAD; rw [Nat.mul_comm] at this; exact this
    have hw1 : writes i p.Q (seq * p.stride_qbs + head * p.stride_qh + (2 * d) * p.stride_qd) :=
      Or.inl ⟨rfl, seq % p.BLOCK_SEQ, head % p.BLOCK_HEAD, d, Nat.mod_lt _ hBS, Nat.mod_lt _ hBH, hd,
        by simp only [i, hidx_eq, hsd]; exact hseq, by simp only [i, hidx_eq, hhd]; exact hhq, hrot,
        Or.inl (by simp only [i, hidx_eq, hsd, hhd])⟩
    have hw2 : writes i p.Q (seq * p.stride_qbs + head * p.stride_qh + (2 * d + 1) * p.stride_qd) :=
      Or.inl ⟨rfl, seq % p.BLOCK_SEQ, head % p.BLOCK_HEAD, d, Nat.mod_lt _ hBS, Nat.mod_lt _ hBH, hd,
        by simp only [i, hidx_eq, hsd]; exact hseq, by simp only [i, hidx_eq, hhd]; exact hhq, hrot,
        Or.inr (by simp only [i, hidx_eq, hsd, hhd])⟩
    have hrb := (hrows_spec i).2.2.1 (seq % p.BLOCK_SEQ) (head % p.BLOCK_HEAD) d
      (Nat.mod_lt _ hBS) (Nat.mod_lt _ hBH) hd (by simp only [i, hidx_eq, hsd]; exact hseq)
      (by simp only [i, hidx_eq, hhd]; exact hhq) hrot
    simp only [i, hidx_eq, hsd, hhd] at hrb
    exact ⟨(ordRun.readback i p.Q _ hw1).trans hrb.1, (ordRun.readback i p.Q _ hw2).trans hrb.2⟩
  · intro seq head d hseq hsblk hhk hhblk hrot hd
    obtain ⟨idx, hidx_lt, hidx_eq⟩ := List.mem_iff_getElem.mp (mem_coords2D.mpr ⟨hhblk, hsblk⟩)
    let i : Fin jobs.length := ⟨idx, hlen.symm ▸ hidx_lt⟩
    have hsd : seq / p.BLOCK_SEQ * p.BLOCK_SEQ + seq % p.BLOCK_SEQ = seq := by
      have := Nat.div_add_mod seq p.BLOCK_SEQ; rw [Nat.mul_comm] at this; exact this
    have hhd : head / p.BLOCK_HEAD * p.BLOCK_HEAD + head % p.BLOCK_HEAD = head := by
      have := Nat.div_add_mod head p.BLOCK_HEAD; rw [Nat.mul_comm] at this; exact this
    have hw1 : writes i p.K (seq * p.stride_kbs + head * p.stride_kh + (2 * d) * p.stride_kd) :=
      Or.inr ⟨rfl, seq % p.BLOCK_SEQ, head % p.BLOCK_HEAD, d, Nat.mod_lt _ hBS, Nat.mod_lt _ hBH, hd,
        by simp only [i, hidx_eq, hsd]; exact hseq, by simp only [i, hidx_eq, hhd]; exact hhk, hrot,
        Or.inl (by simp only [i, hidx_eq, hsd, hhd])⟩
    have hw2 : writes i p.K (seq * p.stride_kbs + head * p.stride_kh + (2 * d + 1) * p.stride_kd) :=
      Or.inr ⟨rfl, seq % p.BLOCK_SEQ, head % p.BLOCK_HEAD, d, Nat.mod_lt _ hBS, Nat.mod_lt _ hBH, hd,
        by simp only [i, hidx_eq, hsd]; exact hseq, by simp only [i, hidx_eq, hhd]; exact hhk, hrot,
        Or.inr (by simp only [i, hidx_eq, hsd, hhd])⟩
    have hrb := (hrows_spec i).2.2.2 (seq % p.BLOCK_SEQ) (head % p.BLOCK_HEAD) d
      (Nat.mod_lt _ hBS) (Nat.mod_lt _ hBH) hd (by simp only [i, hidx_eq, hsd]; exact hseq)
      (by simp only [i, hidx_eq, hhd]; exact hhk) hrot
    simp only [i, hidx_eq, hsd, hhd] at hrb
    exact ⟨(ordRun.readback i p.K _ hw1).trans hrb.1, (ordRun.readback i p.K _ hw2).trans hrb.2⟩

/-- **Row 7 concrete zero-binder witness (`rotary_emb`):**
2 sequences, 2 Q heads, 1 K head, `ROTARY_DIM = 4`, `BLOCK_HEAD = 2`, `BLOCK_SEQ = 2`, `BLOCK_PAIRS = 2`. -/
theorem rotaryEmb_witness :
    let lay : VeriTile.Bench.Repairs.RotaryEmb.Kernels.Layout :=
      ⟨"Q", "K", "Cos", "Sin", 8, 4, 1, 4, 4, 1, 4, 1, 4, 1, 2, 4, 2, 1, 2, 2, 2⟩
    let jobs := rotaryEmbJobs unitAlg lay 1 1
    let writes := rotaryEmbGridWrites unitAlg lay 1 1
    (∀ i : Fin jobs.length, jobs[i].Safe (fun _ => 64) unitState) ∧
    ∃ final, Nonempty (OrdinaryRun jobs writes unitState final) ∧
      (∀ r o, (∀ i : Fin jobs.length, ¬ writes i r o) → final.mem r o = unitState.mem r o) := by
  let lay : VeriTile.Bench.Repairs.RotaryEmb.Kernels.Layout :=
    ⟨"Q", "K", "Cos", "Sin", 8, 4, 1, 4, 4, 1, 4, 1, 4, 1, 2, 4, 2, 1, 2, 2, 2⟩
  have h := rotaryEmb_structural unitAlg (fun _ => 64) lay 1 1
    (by decide) (by decide) (by decide) (by dsimp only [lay]; omega) (by dsimp only [lay]; omega)
    (by dsimp only [lay]; omega) (by dsimp only [lay]; omega) (by dsimp only [lay]; omega)
    (by dsimp only [lay]; omega) (by dsimp only [lay]; omega) (by dsimp only [lay]; omega)
    (fun seq head d h1 h2 h3 h4 => by dsimp only [lay] at *; omega)
    (fun seq head d h1 h2 h3 h4 => by dsimp only [lay] at *; omega)
    (fun seq d h1 h2 h3 => by dsimp only [lay] at *; omega)
    (fun seq d h1 h2 h3 => by dsimp only [lay] at *; omega)
    unitState
  exact ⟨h.1, let ⟨final, hrun, hfr, _, _⟩ := h.2; ⟨final, hrun, hfr⟩⟩


/-! ## Section 7: Row 8 (`rotary_emb_nopad`) — `uncachedKernel` and `cachedKernel` -/

/-- Opaque output pair for `rotary_emb_nopad` (`uncachedKernel` and `cachedKernel`), half-split RoPE. -/
def rotaryNopadOpaquePair {α : Type} [Inhabited α] (M : Algebra α)
    (R cos sin : RegionName)
    (tok_stride head_stride dim_stride cos_tok_stride cos_stride sin_tok_stride sin_stride
      half_dim : Nat)
    (s : State α) (tok head d : Nat) : α × α :=
  let r0 := M.fp32Load ((s.mem R (tok * tok_stride + head * head_stride + d * dim_stride)).read .real)
  let r1 := M.fp32Load ((s.mem R (tok * tok_stride + head * head_stride + (d + half_dim) * dim_stride)).read .real)
  let cv := M.fp32Load ((s.mem cos (tok * cos_tok_stride + d * cos_stride)).read .real)
  let sv := M.fp32Load ((s.mem sin (tok * sin_tok_stride + d * sin_stride)).read .real)
  (M.binary (some .fp32) .real .sub (M.binary (some .fp32) .real .mul r0 cv) (M.binary (some .fp32) .real .mul r1 sv),
   M.binary (some .fp32) .real .add (M.binary (some .fp32) .real .mul r0 sv) (M.binary (some .fp32) .real .mul r1 cv))

/-- Per-program write footprint for `rotary_emb_nopad.uncachedKernel` at 2D pid `(head, tokBlk)`. -/
def rotaryNopadUncachedProgramWrites (p : VeriTile.Bench.Repairs.RotaryEmbNopad.Kernels.UncachedLayout)
    (head tokBlk : Nat) (r : RegionName) (o : Nat) : Prop :=
  (r = p.q ∧ head < p.Q_HEAD_NUM ∧ ∃ ti di, ti < p.BLOCK_TOKENS ∧ di < p.BLOCK_PAIRS ∧
    tokBlk * p.BLOCK_TOKENS + ti < p.q_total_tokens ∧ di < p.HEAD_DIM / 2 ∧
    (o = (tokBlk * p.BLOCK_TOKENS + ti) * p.q_token_stride + head * p.q_head_stride + di * p.head_dim_stride ∨
     o = (tokBlk * p.BLOCK_TOKENS + ti) * p.q_token_stride + head * p.q_head_stride + (di + p.HEAD_DIM / 2) * p.head_dim_stride)) ∨
  (r = p.k ∧ head % p.KV_GROUP_NUM = 0 ∧ ∃ ti di, ti < p.BLOCK_TOKENS ∧ di < p.BLOCK_PAIRS ∧
    tokBlk * p.BLOCK_TOKENS + ti < p.q_total_tokens ∧ di < p.HEAD_DIM / 2 ∧
    (o = (tokBlk * p.BLOCK_TOKENS + ti) * p.k_token_stride + (head / p.KV_GROUP_NUM) * p.k_head_stride + di * p.head_dim_stride ∨
     o = (tokBlk * p.BLOCK_TOKENS + ti) * p.k_token_stride + (head / p.KV_GROUP_NUM) * p.k_head_stride + (di + p.HEAD_DIM / 2) * p.head_dim_stride))

/-- Per-program write footprint for `rotary_emb_nopad.cachedKernel` at 2D pid `(head, tok)`. -/
def rotaryNopadCachedProgramWrites {α : Type} [Inhabited α]
    (p : VeriTile.Bench.Repairs.RotaryEmbNopad.Kernels.CachedLayout)
    (initial : State α) (head tok : Nat) (r : RegionName) (o : Nat) : Prop :=
  head < p.Q_HEAD_NUM ∧ (
    (r = p.q ∧ ∃ di, di < p.BLOCK_PAIRS ∧ di < p.HEAD_DIM / 2 ∧
      (o = tok * p.q_token_stride + head * p.q_head_stride + di * p.head_dim_stride ∨
       o = tok * p.q_token_stride + head * p.q_head_stride + (di + p.HEAD_DIM / 2) * p.head_dim_stride)) ∨
    (r = p.kv_cache ∧ head < p.K_HEAD_NUM ∧ ∃ di, di < p.BLOCK_PAIRS ∧ di < p.HEAD_DIM / 2 ∧
      let past := ((initial.mem p.context_lengths tok).read .int - 1).toNat
      let blkId := ((initial.mem p.BLOCK_TABLES (tok * p.bts_stride + (past / p.block_size) * p.btb_stride)).read .int).toNat
      let slot := past % p.block_size
      (o = blkId * p.cacheb_stride + head * p.cacheh_stride + slot * p.cachebs_stride + di * p.cached_stride ∨
       o = blkId * p.cacheb_stride + head * p.cacheh_stride + slot * p.cachebs_stride + (di + p.HEAD_DIM / 2) * p.cached_stride)))

private theorem rotaryNopadUncached_exec_one {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat)
    (p : VeriTile.Bench.Repairs.RotaryEmbNopad.Kernels.UncachedLayout)
    (hqk : p.q ≠ p.k) (hkvg : 0 < p.KV_GROUP_NUM)
    (hds : 0 < p.head_dim_stride)
    (hqh : p.HEAD_DIM * p.head_dim_stride ≤ p.q_head_stride) (hqt : p.Q_HEAD_NUM * p.q_head_stride ≤ p.q_token_stride)
    (hkh : p.HEAD_DIM * p.head_dim_stride ≤ p.k_head_stride)
    (s : State α)
    (hkhead_stride : s.pids 0 % p.KV_GROUP_NUM = 0 → (s.pids 0 / p.KV_GROUP_NUM + 1) * p.k_head_stride ≤ p.k_token_stride)
    (hCosB : ∀ ti di, ti < p.BLOCK_TOKENS → di < p.BLOCK_PAIRS →
      s.pids 1 * p.BLOCK_TOKENS + ti < p.q_total_tokens → di < p.HEAD_DIM / 2 →
      (s.pids 1 * p.BLOCK_TOKENS + ti) * p.cos_token_stride + di * p.cos_stride < bounds p.cos)
    (hSinB : ∀ ti di, ti < p.BLOCK_TOKENS → di < p.BLOCK_PAIRS →
      s.pids 1 * p.BLOCK_TOKENS + ti < p.q_total_tokens → di < p.HEAD_DIM / 2 →
      (s.pids 1 * p.BLOCK_TOKENS + ti) * p.sin_token_stride + di * p.sin_stride < bounds p.sin)
    (hQB : ∀ ti di, ti < p.BLOCK_TOKENS → di < p.BLOCK_PAIRS →
      s.pids 0 < p.Q_HEAD_NUM → s.pids 1 * p.BLOCK_TOKENS + ti < p.q_total_tokens → di < p.HEAD_DIM / 2 →
      (s.pids 1 * p.BLOCK_TOKENS + ti) * p.q_token_stride + s.pids 0 * p.q_head_stride + (di + p.HEAD_DIM / 2) * p.head_dim_stride < bounds p.q)
    (hKB : ∀ ti di, ti < p.BLOCK_TOKENS → di < p.BLOCK_PAIRS →
      s.pids 0 % p.KV_GROUP_NUM = 0 → s.pids 1 * p.BLOCK_TOKENS + ti < p.q_total_tokens → di < p.HEAD_DIM / 2 →
      (s.pids 1 * p.BLOCK_TOKENS + ti) * p.k_token_stride + (s.pids 0 / p.KV_GROUP_NUM) * p.k_head_stride + (di + p.HEAD_DIM / 2) * p.head_dim_stride < bounds p.k) :
    let k := VeriTile.Bench.Repairs.RotaryEmbNopad.Kernels.uncachedKernel p
    TraceSafe M bounds k s ∧
    ∃ f, exec M k s = some f ∧
      (∀ r o, ¬ rotaryNopadUncachedProgramWrites p (s.pids 0) (s.pids 1) r o → f.mem r o = s.mem r o) ∧
      (∀ ti di, ti < p.BLOCK_TOKENS → di < p.BLOCK_PAIRS →
        s.pids 0 < p.Q_HEAD_NUM → s.pids 1 * p.BLOCK_TOKENS + ti < p.q_total_tokens → di < p.HEAD_DIM / 2 →
        f.mem p.q ((s.pids 1 * p.BLOCK_TOKENS + ti) * p.q_token_stride + s.pids 0 * p.q_head_stride + di * p.head_dim_stride) =
          Cell.mk .real (rotaryNopadOpaquePair M p.q p.cos p.sin p.q_token_stride p.q_head_stride p.head_dim_stride
            p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) s (s.pids 1 * p.BLOCK_TOKENS + ti) (s.pids 0) di).1 ∧
        f.mem p.q ((s.pids 1 * p.BLOCK_TOKENS + ti) * p.q_token_stride + s.pids 0 * p.q_head_stride + (di + p.HEAD_DIM / 2) * p.head_dim_stride) =
          Cell.mk .real (rotaryNopadOpaquePair M p.q p.cos p.sin p.q_token_stride p.q_head_stride p.head_dim_stride
            p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) s (s.pids 1 * p.BLOCK_TOKENS + ti) (s.pids 0) di).2) ∧
      (∀ ti di, ti < p.BLOCK_TOKENS → di < p.BLOCK_PAIRS →
        s.pids 0 % p.KV_GROUP_NUM = 0 → s.pids 1 * p.BLOCK_TOKENS + ti < p.q_total_tokens → di < p.HEAD_DIM / 2 →
        f.mem p.k ((s.pids 1 * p.BLOCK_TOKENS + ti) * p.k_token_stride + (s.pids 0 / p.KV_GROUP_NUM) * p.k_head_stride + di * p.head_dim_stride) =
          Cell.mk .real (rotaryNopadOpaquePair M p.k p.cos p.sin p.k_token_stride p.k_head_stride p.head_dim_stride
            p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) s (s.pids 1 * p.BLOCK_TOKENS + ti) (s.pids 0 / p.KV_GROUP_NUM) di).1 ∧
        f.mem p.k ((s.pids 1 * p.BLOCK_TOKENS + ti) * p.k_token_stride + (s.pids 0 / p.KV_GROUP_NUM) * p.k_head_stride + (di + p.HEAD_DIM / 2) * p.head_dim_stride) =
          Cell.mk .real (rotaryNopadOpaquePair M p.k p.cos p.sin p.k_token_stride p.k_head_stride p.head_dim_stride
            p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) s (s.pids 1 * p.BLOCK_TOKENS + ti) (s.pids 0 / p.KV_GROUP_NUM) di).2) := by
  dsimp only [VeriTile.Bench.Repairs.RotaryEmbNopad.Kernels.uncachedKernel, TraceSafe, exec]
  -- 0..4: cur_head_idx, cur_token_block_idx, tokens_range, dim_range0, dim_range1
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, safeOp_castNatToInt, Safety.safeOp]
  · simp only [evalExpr, evalOp, Bind.bind, Option.bind, Option.bind_some, Pure.pure]; rfl
  intro v_hi hv_hi
  have hv_hi' : v_hi PUnit.unit = (s.pids 0 : Int) := by rw [hv_hi]; rfl
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, safeOp_castNatToInt, Safety.safeOp]
  · simp only [evalExpr, evalOp, State.setReg_pids, Bind.bind, Option.bind, Option.bind_some, Pure.pure]; rfl
  intro v_tbi hv_tbi
  have hv_tbi' : v_tbi PUnit.unit = (s.pids 1 : Int) := by rw [hv_tbi]; rfl
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeOp, safeOp_castNatToInt, safeOp_arange, and_self]
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
      Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Option.bind_some, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_tr hv_tr
  have hv_tr' : ∀ i : TileIndex [p.BLOCK_TOKENS], v_tr i = ((s.pids 1 * p.BLOCK_TOKENS + i.1.val : Nat) : Int) := by
    intro ⟨ti, _⟩; rw [hv_tr]
    simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_tbi', Int.ofNat_eq_natCast]; push_cast; ring
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, safeOp_castNatToInt, safeOp_arange]
  · simp only [evalExpr, evalOp, Bind.bind, Option.bind, Option.bind_some, Pure.pure]; rfl
  intro v_d0 hv_d0
  have hv_d0' : ∀ i : TileIndex [p.BLOCK_PAIRS], v_d0 i = (i.1.val : Int) := fun ⟨d, _⟩ => by rw [hv_d0]; rfl
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_castNatToInt, and_self]
  · simp only [evalExpr, evalOp, State.setReg_same, bop, numeric, integralFloorDiv,
      Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Option.bind_some, Pure.pure]; rfl
  intro v_d1 hv_d1
  have hv_d1' : ∀ i : TileIndex [p.BLOCK_PAIRS], v_d1 i = ((i.1.val + p.HEAD_DIM / 2 : Nat) : Int) := by
    intro ⟨d, _⟩; rw [hv_d1]
    simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_d0', Int.ofNat_eq_natCast]; push_cast; ring
  -- 5..8: off_cos_sin, loaded_cos, off_sin, loaded_sin
  let mask2 : Values α .bool [p.BLOCK_TOKENS, p.BLOCK_PAIRS] := fun i =>
    decide (s.pids 1 * p.BLOCK_TOKENS + i.1.val < p.q_total_tokens) && decide (i.2.1.val < p.HEAD_DIM / 2)
  let maskQ : Values α .bool [p.BLOCK_TOKENS, 1, p.BLOCK_PAIRS] := fun i =>
    (decide (s.pids 0 < p.Q_HEAD_NUM) && decide (s.pids 1 * p.BLOCK_TOKENS + i.1.val < p.q_total_tokens)) &&
    decide (i.2.2.1.val < p.HEAD_DIM / 2)
  let maskK : Values α .bool [p.BLOCK_TOKENS, 1, p.BLOCK_PAIRS] := fun i =>
    decide (s.pids 1 * p.BLOCK_TOKENS + i.1.val < p.q_total_tokens) && decide (i.2.2.1.val < p.HEAD_DIM / 2)
  have hsafe_off2 : ∀ (u : State α) (c1 c2 : Int)
      {bc : Broadcast [p.BLOCK_TOKENS, 1] [1, p.BLOCK_PAIRS] [p.BLOCK_TOKENS, p.BLOCK_PAIRS]},
      Safety.safeOp M none bounds u
        (.add .int bc
          (.mul .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [p.BLOCK_TOKENS] "tokens_range")) (.constInt c1))
          (.mul .int Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.ref .int [p.BLOCK_PAIRS] "dim_range0")) (.constInt c2))) := by
    intro u c1 c2 bc; simp only [Safety.safeOp, and_self]
    exact ⟨⟨safeOp_expand1_ref M none bounds u _ _, trivial⟩, ⟨safeOp_expand1_ref M none bounds u _ _, trivial⟩⟩
  have hsafe_m2 : ∀ (u : State α) (pr : Option ComputeDType)
      {bc : Broadcast [p.BLOCK_TOKENS, 1] [1, p.BLOCK_PAIRS] [p.BLOCK_TOKENS, p.BLOCK_PAIRS]},
      Safety.safeOp M pr bounds u
        (.boolAnd bc
          (.lt .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [p.BLOCK_TOKENS] "tokens_range")) (.constInt p.q_total_tokens))
          (.lt .int Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.ref .int [p.BLOCK_PAIRS] "dim_range0"))
            (.castNatToInt (.floorDiv .nat Broadcast.nil (.constNat p.HEAD_DIM) (.constNat 2))))) := by
    intro u pr bc; simp only [Safety.safeOp, safeOp_castNatToInt, and_self]
    exact ⟨⟨safeOp_expand1_ref M pr bounds u _ _, trivial⟩, ⟨safeOp_expand1_ref M pr bounds u _ _, trivial⟩⟩
  have hm2_ev : ∀ (u : State α) (pr : Option ComputeDType),
      u.regs .int [p.BLOCK_TOKENS] "tokens_range" = some v_tr →
      u.regs .int [p.BLOCK_PAIRS] "dim_range0" = some v_d0 →
      evalOp M pr
        (.boolAnd (.consR (.consL .nil))
          (.lt .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [p.BLOCK_TOKENS] "tokens_range")) (.constInt p.q_total_tokens))
          (.lt .int Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.ref .int [p.BLOCK_PAIRS] "dim_range0"))
            (.castNatToInt (.floorDiv .nat Broadcast.nil (.constNat p.HEAD_DIM) (.constNat 2))))) u =
      some mask2 := by
    intro u pr h1 h2
    simp only [evalOp, h1, h2, bop, numericLt, integralFloorDiv, Broadcast.leftIndex, Broadcast.rightIndex,
      Bind.bind, Option.bind, Option.bind_some, Pure.pure]
    congr 1; funext ⟨ti, di, _⟩
    simp only [mask2, bop, Broadcast.leftIndex_consR, Broadcast.leftIndex_consL, Broadcast.leftIndex_consSame, Broadcast.leftIndex_nil, Broadcast.leftIndex_scalarL, Broadcast.leftIndex_scalarR, Broadcast.rightIndex_consR, Broadcast.rightIndex_consL, Broadcast.rightIndex_consSame, Broadcast.rightIndex_nil, Broadcast.rightIndex_scalarL, Broadcast.rightIndex_scalarR, TileShape.insertAxis, TileShape.dropInsertedIndex, hv_tr', hv_d0', Int.ofNat_eq_natCast, Int.ofNat_lt]
  -- 5: off_cos_sin
  apply both_run_cons_assign M bounds; · exact hsafe_off2 _ _ _
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
      Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Option.bind_some, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_ocs hv_ocs
  have hv_ocs' : ∀ i : TileIndex [p.BLOCK_TOKENS, p.BLOCK_PAIRS],
      (v_ocs i).toNat = (s.pids 1 * p.BLOCK_TOKENS + i.1.val) * p.cos_token_stride + i.2.1.val * p.cos_stride := by
    intro ⟨ti, di, _⟩; rw [hv_ocs]
    simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, TileShape.insertAxis, TileShape.dropInsertedIndex, hv_tr', hv_d0']
    exact int_nat2_toNat _ _ _ _
  -- 6: loaded_cos
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeCompute]
    refine safeOp_load_region_maskOther M (some .fp32) bounds _
      (by rw [safeOp_castIntToNat]; exact safeOp_ref ..) (hsafe_m2 _ _)
      (by rw [safeOp_broadcast]; exact safeOp_const ..)
      (offsets := fun i => (v_ocs i).toNat) (active := mask2)
      (by simp only [evalOp, State.setReg_same, Bind.bind, Option.bind, Option.bind_some, Pure.pure])
      (hm2_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
    intro ⟨ti, di, _⟩ hi; simp only [mask2, Bool.and_eq_true, decide_eq_true_eq] at hi
    dsimp only; rw [hv_ocs']; dsimp only; exact hCosB ti.val di.val ti.isLt di.isLt hi.1 hi.2
  · exact evalExpr_compute_load_fp32_region_maskOther M
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (hm2_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
      (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
  intro v_cos hv_cos
  -- 7: off_sin
  apply both_run_cons_assign M bounds; · exact hsafe_off2 _ _ _
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
      Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Option.bind_some, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_os hv_os
  have hv_os' : ∀ i : TileIndex [p.BLOCK_TOKENS, p.BLOCK_PAIRS],
      (v_os i).toNat = (s.pids 1 * p.BLOCK_TOKENS + i.1.val) * p.sin_token_stride + i.2.1.val * p.sin_stride := by
    intro ⟨ti, di, _⟩; rw [hv_os]
    simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, TileShape.insertAxis, TileShape.dropInsertedIndex, hv_tr', hv_d0']
    exact int_nat2_toNat _ _ _ _
  -- 8: loaded_sin
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeCompute]
    refine safeOp_load_region_maskOther M (some .fp32) bounds _
      (by rw [safeOp_castIntToNat]; exact safeOp_ref ..) (hsafe_m2 _ _)
      (by rw [safeOp_broadcast]; exact safeOp_const ..)
      (offsets := fun i => (v_os i).toNat) (active := mask2)
      (by simp only [evalOp, State.setReg_same, Bind.bind, Option.bind, Option.bind_some, Pure.pure])
      (hm2_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
    intro ⟨ti, di, _⟩ hi; simp only [mask2, Bool.and_eq_true, decide_eq_true_eq] at hi
    dsimp only; rw [hv_os']; dsimp only; exact hSinB ti.val di.val ti.isLt di.isLt hi.1 hi.2
  · exact evalExpr_compute_load_fp32_region_maskOther M
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (hm2_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
      (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
  intro v_sin hv_sin
  -- Helpers for 3D Q/K offsets and masks
  have hsafe_off3 : ∀ (u : State α) (hName dName : RegName) (c1 c2 c3 : Int)
      {bc : Broadcast [p.BLOCK_TOKENS, 1, 1] [1, 1, p.BLOCK_PAIRS] [p.BLOCK_TOKENS, 1, p.BLOCK_PAIRS]},
      Safety.safeOp M none bounds u
        (.add .int bc
          (.add .int Broadcast.scalarR
            (.mul .int Broadcast.scalarR (.expandDim ⟨2, by simp⟩ (.expandDim ⟨1, by simp⟩ (.ref .int [p.BLOCK_TOKENS] "tokens_range"))) (.constInt c1))
            (.mul .int Broadcast.nil (.ref .int [] hName) (.constInt c2)))
          (.mul .int Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.expandDim ⟨0, by simp⟩ (.ref .int [p.BLOCK_PAIRS] dName))) (.constInt c3))) := by
    intro u hName dName c1 c2 c3 bc; simp only [Safety.safeOp, and_self]
    exact ⟨⟨⟨safeOp_expand2_ref M none bounds u _ _ _, trivial⟩, trivial⟩,
           ⟨safeOp_expand2_ref M none bounds u _ _ _, trivial⟩⟩
  have hsafe_mQ : ∀ (u : State α) (pr : Option ComputeDType)
      {bc : Broadcast [p.BLOCK_TOKENS, 1, 1] [1, 1, p.BLOCK_PAIRS] [p.BLOCK_TOKENS, 1, p.BLOCK_PAIRS]},
      Safety.safeOp M pr bounds u
        (.boolAnd bc
          (.boolAnd Broadcast.scalarL
            (.lt .int Broadcast.nil (.ref .int [] "cur_head_idx") (.castNatToInt (.constNat p.Q_HEAD_NUM)))
            (.lt .int Broadcast.scalarR (.expandDim ⟨2, by simp⟩ (.expandDim ⟨1, by simp⟩ (.ref .int [p.BLOCK_TOKENS] "tokens_range"))) (.constInt p.q_total_tokens)))
          (.lt .int Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.expandDim ⟨0, by simp⟩ (.ref .int [p.BLOCK_PAIRS] "dim_range0")))
            (.castNatToInt (.floorDiv .nat Broadcast.nil (.constNat p.HEAD_DIM) (.constNat 2))))) := by
    intro u pr bc; simp only [Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, and_self]
    exact ⟨⟨trivial, ⟨safeOp_expand2_ref M pr bounds u _ _ _, trivial⟩⟩,
           ⟨safeOp_expand2_ref M pr bounds u _ _ _, trivial⟩⟩
  have hmQ_ev : ∀ (u : State α) (pr : Option ComputeDType),
      u.regs .int [] "cur_head_idx" = some v_hi →
      u.regs .int [p.BLOCK_TOKENS] "tokens_range" = some v_tr →
      u.regs .int [p.BLOCK_PAIRS] "dim_range0" = some v_d0 →
      evalOp M pr
        (.boolAnd (.consR (.consSame (.consL .nil)))
          (.boolAnd Broadcast.scalarL
            (.lt .int Broadcast.nil (.ref .int [] "cur_head_idx") (.castNatToInt (.constNat p.Q_HEAD_NUM)))
            (.lt .int Broadcast.scalarR (.expandDim ⟨2, by simp⟩ (.expandDim ⟨1, by simp⟩ (.ref .int [p.BLOCK_TOKENS] "tokens_range"))) (.constInt p.q_total_tokens)))
          (.lt .int Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.expandDim ⟨0, by simp⟩ (.ref .int [p.BLOCK_PAIRS] "dim_range0")))
            (.castNatToInt (.floorDiv .nat Broadcast.nil (.constNat p.HEAD_DIM) (.constNat 2))))) u =
      some maskQ := by
    intro u pr h1 h2 h3
    simp only [evalOp, h1, h2, h3, bop, numericLt, integralFloorDiv, Broadcast.leftIndex, Broadcast.rightIndex,
      Bind.bind, Option.bind, Option.bind_some, Pure.pure]
    congr 1; funext ⟨ti, _, di, _⟩
    simp only [maskQ, bop, Broadcast.leftIndex_consR, Broadcast.leftIndex_consL, Broadcast.leftIndex_consSame, Broadcast.leftIndex_nil, Broadcast.leftIndex_scalarL, Broadcast.leftIndex_scalarR, Broadcast.rightIndex_consR, Broadcast.rightIndex_consL, Broadcast.rightIndex_consSame, Broadcast.rightIndex_nil, Broadcast.rightIndex_scalarL, Broadcast.rightIndex_scalarR, TileShape.insertAxis, TileShape.dropInsertedIndex, hv_hi', hv_tr', hv_d0', Int.ofNat_eq_natCast, Int.ofNat_lt]
  -- 9, 10: off_q0, off_q1
  apply both_run_cons_assign M bounds; · exact hsafe_off3 _ _ _ _ _ _
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
      Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Option.bind_some, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_oq0 hv_oq0
  have hv_oq0' : ∀ i : TileIndex [p.BLOCK_TOKENS, 1, p.BLOCK_PAIRS],
      (v_oq0 i).toNat = (s.pids 1 * p.BLOCK_TOKENS + i.1.val) * p.q_token_stride +
        s.pids 0 * p.q_head_stride + i.2.2.1.val * p.head_dim_stride := by
    intro ⟨ti, _, di, _⟩; rw [hv_oq0]
    simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, TileShape.insertAxis, TileShape.dropInsertedIndex, hv_tr', hv_hi', hv_d0']
    exact int_nat3_toNat _ _ _ _ _ _
  apply both_run_cons_assign M bounds; · exact hsafe_off3 _ _ _ _ _ _
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
      Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Option.bind_some, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_oq1 hv_oq1
  have hv_oq1' : ∀ i : TileIndex [p.BLOCK_TOKENS, 1, p.BLOCK_PAIRS],
      (v_oq1 i).toNat = (s.pids 1 * p.BLOCK_TOKENS + i.1.val) * p.q_token_stride +
        s.pids 0 * p.q_head_stride + (i.2.2.1.val + p.HEAD_DIM / 2) * p.head_dim_stride := by
    intro ⟨ti, _, di, _⟩; rw [hv_oq1]
    simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, TileShape.insertAxis, TileShape.dropInsertedIndex, hv_tr', hv_hi', hv_d1']
    exact int_nat3_toNat _ _ _ _ _ _
  -- 11, 12: loaded_q0, loaded_q1
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeCompute]
    refine safeOp_load_region_maskOther M (some .fp32) bounds _
      (by rw [safeOp_castIntToNat]; exact safeOp_ref ..) (hsafe_mQ _ _)
      (by rw [safeOp_broadcast]; exact safeOp_const ..)
      (offsets := fun i => (v_oq0 i).toNat) (active := maskQ)
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
      (hmQ_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
    intro ⟨ti, _, di, _⟩ hi; simp only [maskQ, Bool.and_eq_true, decide_eq_true_eq] at hi
    dsimp only; rw [hv_oq0']; dsimp only; have hb := hQB ti.val di.val ti.isLt di.isLt hi.1.1 hi.1.2 hi.2
    have hle : di.val * p.head_dim_stride ≤ (di.val + p.HEAD_DIM / 2) * p.head_dim_stride := Nat.mul_le_mul_right _ (by omega)
    change _ < bounds p.q; omega
  · exact evalExpr_compute_load_fp32_region_maskOther M
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (hmQ_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
      (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
  intro v_lq0 hv_lq0
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeCompute]
    refine safeOp_load_region_maskOther M (some .fp32) bounds _
      (by rw [safeOp_castIntToNat]; exact safeOp_ref ..) (hsafe_mQ _ _)
      (by rw [safeOp_broadcast]; exact safeOp_const ..)
      (offsets := fun i => (v_oq1 i).toNat) (active := maskQ)
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
      (hmQ_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
    intro ⟨ti, _, di, _⟩ hi; simp only [maskQ, Bool.and_eq_true, decide_eq_true_eq] at hi
    dsimp only; rw [hv_oq1']; dsimp only; exact hQB ti.val di.val ti.isLt di.isLt hi.1.1 hi.1.2 hi.2
  · exact evalExpr_compute_load_fp32_region_maskOther M
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (hmQ_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
      (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
  intro v_lq1 hv_lq1
  -- 13, 14: out_q0, out_q1
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeCompute, Safety.safeOp, safeOp_ref, and_self]
    exact ⟨⟨safeOp_ref .., safeOp_expand1_ref M (some .fp32) bounds _ _ _⟩,
           ⟨safeOp_ref .., safeOp_expand1_ref M (some .fp32) bounds _ _ _⟩⟩
  · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, State.setReg_same, State.setReg_ne_name,
      bop, numeric, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_oq_out0 hv_oq_out0
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeCompute, Safety.safeOp, safeOp_ref, and_self]
    exact ⟨⟨safeOp_ref .., safeOp_expand1_ref M (some .fp32) bounds _ _ _⟩,
           ⟨safeOp_ref .., safeOp_expand1_ref M (some .fp32) bounds _ _ _⟩⟩
  · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, State.setReg_same, State.setReg_ne_name,
      bop, numeric, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_oq_out1 hv_oq_out1
  -- 15, 16: store q0, q1 (using both_run_cons_store_abs!)
  apply both_run_cons_store_abs M bounds
  · refine stepSafe_store_region_mask M bounds _ (by rw [safeOp_castIntToNat]; exact safeOp_ref ..)
      (by simp only [Safety.safeExpr, Safety.safeCompute]; exact safeOp_ref ..) (hsafe_mQ _ _)
      (offsets := fun i => (v_oq0 i).toNat) (active := maskQ)
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
      (hmQ_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
    intro ⟨ti, _, di, _⟩ hi; simp only [maskQ, Bool.and_eq_true, decide_eq_true_eq] at hi
    dsimp only; rw [hv_oq0']; dsimp only; have hb := hQB ti.val di.val ti.isLt di.isLt hi.1.1 hi.1.2 hi.2
    have hle : di.val * p.head_dim_stride ≤ (di.val + p.HEAD_DIM / 2) * p.head_dim_stride := Nat.mul_le_mul_right _ (by omega)
    change _ < bounds p.q; omega
  · exact step_store_region_mask_eq M
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (by simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (hmQ_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
  intro s1 m1 hm1 hs1m hs1r _ _ _
  apply both_run_cons_store_abs M bounds
  · refine stepSafe_store_region_mask M bounds _ (by rw [safeOp_castIntToNat]; exact safeOp_ref ..)
      (by simp only [Safety.safeExpr, Safety.safeCompute]; exact safeOp_ref ..) (hsafe_mQ _ _)
      (offsets := fun i => (v_oq1 i).toNat) (active := maskQ)
      (by simp only [evalOp, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
      (hmQ_ev _ _ (by simp only [hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
    intro ⟨ti, _, di, _⟩ hi; simp only [maskQ, Bool.and_eq_true, decide_eq_true_eq] at hi
    dsimp only; rw [hv_oq1']; dsimp only; exact hQB ti.val di.val ti.isLt di.isLt hi.1.1 hi.1.2 hi.2
  · exact step_store_region_mask_eq M
      (by simp only [evalOp, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (by simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (hmQ_ev _ _ (by simp only [hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
  intro s2 m2 hm2 hs2m hs2r _ _ _
  simp only [State.setReg_mem] at hm1
  simp only [hs1m] at hm2
  -- Q readback & frame helpers on m2
  have hm2_frame : ∀ r o,
      ¬ (r = p.q ∧ s.pids 0 < p.Q_HEAD_NUM ∧ ∃ ti di, ti < p.BLOCK_TOKENS ∧ di < p.BLOCK_PAIRS ∧
        s.pids 1 * p.BLOCK_TOKENS + ti < p.q_total_tokens ∧ di < p.HEAD_DIM / 2 ∧
        (o = (s.pids 1 * p.BLOCK_TOKENS + ti) * p.q_token_stride + s.pids 0 * p.q_head_stride + di * p.head_dim_stride ∨
         o = (s.pids 1 * p.BLOCK_TOKENS + ti) * p.q_token_stride + s.pids 0 * p.q_head_stride + (di + p.HEAD_DIM / 2) * p.head_dim_stride)) →
      m2 r o = s.mem r o := by
    intro r o hnot
    have h2 : m2 r o = m1 r o := by
      rw [hm2]; apply memFold_frame; intro ⟨ti, _, di, _⟩ _ ha
      simp only [maskQ, Bool.and_eq_true, decide_eq_true_eq] at ha
      by_contra hc; push Not at hc; apply hnot
      exact ⟨hc.1, ha.1.1, ti.val, di.val, ti.isLt, di.isLt, ha.1.2, ha.2, Or.inr (by rw [hc.2, hv_oq1'])⟩
    have h1 : m1 r o = s.mem r o := by
      rw [hm1]; apply memFold_frame; intro ⟨ti, _, di, _⟩ _ ha
      simp only [maskQ, Bool.and_eq_true, decide_eq_true_eq] at ha
      by_contra hc; push Not at hc; apply hnot
      exact ⟨hc.1, ha.1.1, ti.val, di.val, ti.isLt, di.isLt, ha.1.2, ha.2, Or.inl (by rw [hc.2, hv_oq0'])⟩
    exact h2.trans h1
  have hm2_qrb : ∀ ti di, ti < p.BLOCK_TOKENS → di < p.BLOCK_PAIRS →
      s.pids 0 < p.Q_HEAD_NUM → s.pids 1 * p.BLOCK_TOKENS + ti < p.q_total_tokens → di < p.HEAD_DIM / 2 →
      m2 p.q ((s.pids 1 * p.BLOCK_TOKENS + ti) * p.q_token_stride + s.pids 0 * p.q_head_stride + di * p.head_dim_stride) =
        Cell.mk .real (rotaryNopadOpaquePair M p.q p.cos p.sin p.q_token_stride p.q_head_stride p.head_dim_stride
          p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) s (s.pids 1 * p.BLOCK_TOKENS + ti) (s.pids 0) di).1 ∧
      m2 p.q ((s.pids 1 * p.BLOCK_TOKENS + ti) * p.q_token_stride + s.pids 0 * p.q_head_stride + (di + p.HEAD_DIM / 2) * p.head_dim_stride) =
        Cell.mk .real (rotaryNopadOpaquePair M p.q p.cos p.sin p.q_token_stride p.q_head_stride p.head_dim_stride
          p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) s (s.pids 1 * p.BLOCK_TOKENS + ti) (s.pids 0) di).2 := by
    intro ti di hti hdi hhq htok hd
    let idx : TileIndex [p.BLOCK_TOKENS, 1, p.BLOCK_PAIRS] := (⟨ti, hti⟩, ⟨0, Nat.zero_lt_one⟩, ⟨di, hdi⟩, PUnit.unit)
    have haq : maskQ idx = Bool.true := by simp only [maskQ, idx, hhq, htok, hd, decide_true, Bool.and_self]
    have hrb1 : m1 p.q ((s.pids 1 * p.BLOCK_TOKENS + ti) * p.q_token_stride + s.pids 0 * p.q_head_stride + di * p.head_dim_stride) =
        Cell.mk .real (v_oq_out0 idx) := by
      have h1 := memFold_readback_tile maskQ (fun i => (p.q, (v_oq0 i).toNat)) (fun i => Cell.mk .real (v_oq_out0 i)) s.mem idx haq (by
        intro ⟨ti', u', di', _⟩ haj hEq
        simp only [maskQ, Bool.and_eq_true, decide_eq_true_eq] at haj
        have hEq2 := congrArg Prod.snd hEq; dsimp only [idx] at hEq2; rw [hv_oq0', hv_oq0'] at hEq2; dsimp only at hEq2
        have ⟨ht, _, hdeq⟩ := halfSplit3_inj hds hqh hqt hhq hhq (by omega : di'.val < p.HEAD_DIM) (by omega : di < p.HEAD_DIM) hEq2
        exact Prod.ext (Fin.ext (by dsimp only [idx]; omega)) (Prod.ext (Fin.ext (by dsimp only [idx]; omega)) (Prod.ext (Fin.ext (by dsimp only [idx]; exact hdeq)) rfl)))
      dsimp only at h1; rw [hv_oq0'] at h1; rw [hm1]; exact h1
    have hrb2 : m2 p.q ((s.pids 1 * p.BLOCK_TOKENS + ti) * p.q_token_stride + s.pids 0 * p.q_head_stride + (di + p.HEAD_DIM / 2) * p.head_dim_stride) =
        Cell.mk .real (v_oq_out1 idx) := by
      have h2 := memFold_readback_tile maskQ (fun i => (p.q, (v_oq1 i).toNat)) (fun i => Cell.mk .real (v_oq_out1 i)) m1 idx haq (by
        intro ⟨ti', u', di', _⟩ haj hEq
        simp only [maskQ, Bool.and_eq_true, decide_eq_true_eq] at haj
        have hEq2 := congrArg Prod.snd hEq; dsimp only [idx] at hEq2; rw [hv_oq1', hv_oq1'] at hEq2; dsimp only at hEq2
        have ⟨ht, _, hdeq⟩ := halfSplit3_inj hds hqh hqt hhq hhq (by omega : di'.val + p.HEAD_DIM / 2 < p.HEAD_DIM) (by omega : di + p.HEAD_DIM / 2 < p.HEAD_DIM) hEq2
        exact Prod.ext (Fin.ext (by dsimp only [idx]; omega)) (Prod.ext (Fin.ext (by dsimp only [idx]; omega)) (Prod.ext (Fin.ext (by dsimp only [idx]; omega)) rfl)))
      dsimp only at h2; rw [hv_oq1'] at h2; rw [hm2]; exact h2
    have h21 : m2 p.q ((s.pids 1 * p.BLOCK_TOKENS + ti) * p.q_token_stride + s.pids 0 * p.q_head_stride + di * p.head_dim_stride) =
        m1 p.q ((s.pids 1 * p.BLOCK_TOKENS + ti) * p.q_token_stride + s.pids 0 * p.q_head_stride + di * p.head_dim_stride) := by
      rw [hm2]; apply memFold_frame; intro ⟨ti', _, di', _⟩ _ haj
      simp only [maskQ, Bool.and_eq_true, decide_eq_true_eq] at haj
      right; dsimp only; rw [hv_oq1']; dsimp only; intro hEq
      have ⟨_, _, hdeq⟩ := halfSplit3_inj hds hqh hqt hhq hhq (by omega : di < p.HEAD_DIM) (by omega : di'.val + p.HEAD_DIM / 2 < p.HEAD_DIM) hEq
      omega
    constructor
    · rw [h21, hrb1]; congr 1
      simp only [rotaryNopadOpaquePair, hv_oq_out0, hv_lq0, hv_lq1, hv_cos, hv_sin,
        bop, Broadcast.leftIndex_consR, Broadcast.leftIndex_consL, Broadcast.leftIndex_consSame, Broadcast.leftIndex_nil, Broadcast.rightIndex_consR, Broadcast.rightIndex_consL, Broadcast.rightIndex_consSame, Broadcast.rightIndex_nil, TileShape.insertAxis, TileShape.dropInsertedIndex,
        maskQ, mask2, idx, hhq, htok, hd, decide_true, Bool.and_self, ↓reduceIte, State.setReg_mem, hv_oq0', hv_oq1', hv_ocs', hv_os']
    · rw [hrb2]; congr 1
      simp only [rotaryNopadOpaquePair, hv_oq_out1, hv_lq0, hv_lq1, hv_cos, hv_sin,
        bop, Broadcast.leftIndex_consR, Broadcast.leftIndex_consL, Broadcast.leftIndex_consSame, Broadcast.leftIndex_nil, Broadcast.rightIndex_consR, Broadcast.rightIndex_consL, Broadcast.rightIndex_consSame, Broadcast.rightIndex_nil, TileShape.insertAxis, TileShape.dropInsertedIndex,
        maskQ, mask2, idx, hhq, htok, hd, decide_true, Bool.and_self, ↓reduceIte, State.setReg_mem, hv_oq0', hv_oq1', hv_ocs', hv_os']
  -- 17: handle_kv = cur_head_idx % KV_GROUP_NUM == 0
  have hkvgNe : (p.KV_GROUP_NUM : Int) ≠ 0 := by omega
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, and_self]
  · dsimp only [evalExpr]
    exact evalOp_eq_int_of_eq M none Broadcast.nil _ _ _
      (eval_truncMod_of_eq M none Broadcast.nil (.ref .int [] "cur_head_idx")
        (.intRequire (.ne .int Broadcast.nil (.castNatToInt (.constNat p.KV_GROUP_NUM)) (.constInt 0))
          (.castNatToInt (.constNat p.KV_GROUP_NUM))) _
        v_hi (fun _ => Int.ofNat p.KV_GROUP_NUM)
        (by simp only [evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [evalOp, bop, numericEq, TileShape.allIndices, List.all_cons, List.all_nil,
          Int.ofNat_eq_natCast, hkvgNe, decide_false, Bool.not_false, Bool.and_true, ↓reduceIte,
          Bind.bind, Option.bind, Option.bind_some, Pure.pure]))
      (vr := fun _ => (0 : Int)) (by simp only [evalOp])
  intro v_hkv hv_hkv
  have hv_hkv' : v_hkv PUnit.unit = decide (s.pids 0 % p.KV_GROUP_NUM = 0) := by
    rw [hv_hkv]; simp only [bop, Broadcast.nil, hv_hi', Int.ofNat_eq_natCast]
    have htmod : Int.tmod (s.pids 0 : Int) (p.KV_GROUP_NUM : Int) = ((s.pids 0 % p.KV_GROUP_NUM : Nat) : Int) := by
      exact (Int.ofNat_tmod (s.pids 0) p.KV_GROUP_NUM).symm
    rw [htmod]; simp only [Int.natCast_eq_zero]
  -- 18: if handle_kv
  apply both_run_cons_ifThen M bounds (c := decide (s.pids 0 % p.KV_GROUP_NUM = 0))
  · simp only [Safety.safeOp]
  · simp only [evalOp, State.setReg_same]; congr 1; funext u; cases u; exact hv_hkv'
  by_cases hmod0 : s.pids 0 % p.KV_GROUP_NUM = 0
  · simp only [hmod0, decide_true, ↓reduceIte]
    -- T.0: k_head_idx = cur_head_idx // KV_GROUP_NUM
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, and_self]
    · dsimp only [evalExpr]
      exact eval_truncDiv_of_eq M none Broadcast.nil (.ref .int [] "cur_head_idx")
        (.intRequire (.ne .int Broadcast.nil (.castNatToInt (.constNat p.KV_GROUP_NUM)) (.constInt 0))
          (.castNatToInt (.constNat p.KV_GROUP_NUM))) _
        v_hi (fun _ => Int.ofNat p.KV_GROUP_NUM)
        (by simp only [evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [evalOp, bop, numericEq, TileShape.allIndices, List.all_cons, List.all_nil,
          Int.ofNat_eq_natCast, hkvgNe, decide_false, Bool.not_false, Bool.and_true, ↓reduceIte,
          Bind.bind, Option.bind, Pure.pure])
    intro v_khi hv_khi
    have hv_khi' : v_khi PUnit.unit = ((s.pids 0 / p.KV_GROUP_NUM : Nat) : Int) := by
      rw [hv_khi]; simp only [bop, Broadcast.nil, hv_hi', Int.ofNat_eq_natCast]
      exact (Int.ofNat_tdiv (s.pids 0) p.KV_GROUP_NUM).symm
    -- T.1, T.2: off_k0, off_k1
    apply both_run_cons_assign M bounds; · exact hsafe_off3 _ _ _ _ _ _
    · simp only [evalExpr, evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, bop, numeric,
        Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Option.bind_some, Pure.pure,
        String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_ok0 hv_ok0
    have hv_ok0' : ∀ i : TileIndex [p.BLOCK_TOKENS, 1, p.BLOCK_PAIRS],
        (v_ok0 i).toNat = (s.pids 1 * p.BLOCK_TOKENS + i.1.val) * p.k_token_stride +
          (s.pids 0 / p.KV_GROUP_NUM) * p.k_head_stride + i.2.2.1.val * p.head_dim_stride := by
      intro ⟨ti, _, di, _⟩; rw [hv_ok0]
      simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, TileShape.insertAxis, TileShape.dropInsertedIndex, hv_tr', hv_khi', hv_d0']
      exact int_nat3_toNat _ _ _ _ _ _
    apply both_run_cons_assign M bounds; · exact hsafe_off3 _ _ _ _ _ _
    · simp only [evalExpr, evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, bop, numeric,
        Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Option.bind_some, Pure.pure,
        String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_ok1 hv_ok1
    have hv_ok1' : ∀ i : TileIndex [p.BLOCK_TOKENS, 1, p.BLOCK_PAIRS],
        (v_ok1 i).toNat = (s.pids 1 * p.BLOCK_TOKENS + i.1.val) * p.k_token_stride +
          (s.pids 0 / p.KV_GROUP_NUM) * p.k_head_stride + (i.2.2.1.val + p.HEAD_DIM / 2) * p.head_dim_stride := by
      intro ⟨ti, _, di, _⟩; rw [hv_ok1]
      simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, TileShape.insertAxis, TileShape.dropInsertedIndex, hv_tr', hv_khi', hv_d1']
      exact int_nat3_toNat _ _ _ _ _ _
    have hsafe_mK : ∀ (u : State α) (pr : Option ComputeDType)
        {bc : Broadcast [p.BLOCK_TOKENS, 1, 1] [1, 1, p.BLOCK_PAIRS] [p.BLOCK_TOKENS, 1, p.BLOCK_PAIRS]},
        Safety.safeOp M pr bounds u
          (.boolAnd bc
            (.lt .int Broadcast.scalarR (.expandDim ⟨2, by simp⟩ (.expandDim ⟨1, by simp⟩ (.ref .int [p.BLOCK_TOKENS] "tokens_range"))) (.constInt p.q_total_tokens))
            (.lt .int Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.expandDim ⟨0, by simp⟩ (.ref .int [p.BLOCK_PAIRS] "dim_range0")))
              (.castNatToInt (.floorDiv .nat Broadcast.nil (.constNat p.HEAD_DIM) (.constNat 2))))) := by
      intro u pr bc; simp only [Safety.safeOp, safeOp_castNatToInt, and_self]
      exact ⟨⟨safeOp_expand2_ref M pr bounds u _ _ _, trivial⟩, ⟨safeOp_expand2_ref M pr bounds u _ _ _, trivial⟩⟩
    have hmK_ev : ∀ (u : State α) (pr : Option ComputeDType),
        u.regs .int [p.BLOCK_TOKENS] "tokens_range" = some v_tr →
        u.regs .int [p.BLOCK_PAIRS] "dim_range0" = some v_d0 →
        evalOp M pr
          (.boolAnd (.consR (.consSame (.consL .nil)))
            (.lt .int Broadcast.scalarR (.expandDim ⟨2, by simp⟩ (.expandDim ⟨1, by simp⟩ (.ref .int [p.BLOCK_TOKENS] "tokens_range"))) (.constInt p.q_total_tokens))
            (.lt .int Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.expandDim ⟨0, by simp⟩ (.ref .int [p.BLOCK_PAIRS] "dim_range0")))
              (.castNatToInt (.floorDiv .nat Broadcast.nil (.constNat p.HEAD_DIM) (.constNat 2))))) u =
        some maskK := by
      intro u pr h1 h2
      simp only [evalOp, h1, h2, bop, numericLt, integralFloorDiv, Broadcast.leftIndex, Broadcast.rightIndex,
        Bind.bind, Option.bind, Option.bind_some, Pure.pure]
      congr 1; funext ⟨ti, _, di, _⟩
      simp only [maskK, bop, Broadcast.leftIndex_consR, Broadcast.leftIndex_consL, Broadcast.leftIndex_consSame, Broadcast.leftIndex_nil, Broadcast.leftIndex_scalarL, Broadcast.leftIndex_scalarR, Broadcast.rightIndex_consR, Broadcast.rightIndex_consL, Broadcast.rightIndex_consSame, Broadcast.rightIndex_nil, Broadcast.rightIndex_scalarL, Broadcast.rightIndex_scalarR, TileShape.insertAxis, TileShape.dropInsertedIndex, hv_tr', hv_d0', Int.ofNat_eq_natCast, Int.ofNat_lt]
    -- T.3, T.4: loaded_k0, loaded_k1
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute]
      refine safeOp_load_region_maskOther M (some .fp32) bounds _
        (by rw [safeOp_castIntToNat]; exact safeOp_ref ..) (hsafe_mK _ _)
        (by rw [safeOp_broadcast]; exact safeOp_const ..)
        (offsets := fun i => (v_ok0 i).toNat) (active := maskK)
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
        (hmK_ev _ _ (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
      intro ⟨ti, _, di, _⟩ hi; simp only [maskK, Bool.and_eq_true, decide_eq_true_eq] at hi
      dsimp only; rw [hv_ok0']; dsimp only; have hb := hKB ti.val di.val ti.isLt di.isLt hmod0 hi.1 hi.2
      have hle : di.val * p.head_dim_stride ≤ (di.val + p.HEAD_DIM / 2) * p.head_dim_stride := Nat.mul_le_mul_right _ (by omega)
      change _ < bounds p.k; omega
    · exact evalExpr_compute_load_fp32_region_maskOther M
        (by simp only [evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (hmK_ev _ _ (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
        (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
    intro v_lk0 hv_lk0
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute]
      refine safeOp_load_region_maskOther M (some .fp32) bounds _
        (by rw [safeOp_castIntToNat]; exact safeOp_ref ..) (hsafe_mK _ _)
        (by rw [safeOp_broadcast]; exact safeOp_const ..)
        (offsets := fun i => (v_ok1 i).toNat) (active := maskK)
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
        (hmK_ev _ _ (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
      intro ⟨ti, _, di, _⟩ hi; simp only [maskK, Bool.and_eq_true, decide_eq_true_eq] at hi
      dsimp only; rw [hv_ok1']; dsimp only; exact hKB ti.val di.val ti.isLt di.isLt hmod0 hi.1 hi.2
    · exact evalExpr_compute_load_fp32_region_maskOther M
        (by simp only [evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (hmK_ev _ _ (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
        (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
    intro v_lk1 hv_lk1
    -- T.5, T.6: out_k0, out_k1
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute, Safety.safeOp, safeOp_ref, and_self]
      exact ⟨⟨safeOp_ref .., safeOp_expand1_ref M (some .fp32) bounds _ _ _⟩,
             ⟨safeOp_ref .., safeOp_expand1_ref M (some .fp32) bounds _ _ _⟩⟩
    · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, hs2r, hs1r, State.setReg_same, State.setReg_ne_name,
        bop, numeric, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_ok_out0 hv_ok_out0
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute, Safety.safeOp, safeOp_ref, and_self]
      exact ⟨⟨safeOp_ref .., safeOp_expand1_ref M (some .fp32) bounds _ _ _⟩,
             ⟨safeOp_ref .., safeOp_expand1_ref M (some .fp32) bounds _ _ _⟩⟩
    · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, hs2r, hs1r, State.setReg_same, State.setReg_ne_name,
        bop, numeric, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_ok_out1 hv_ok_out1
    -- T.7, T.8: store k0, k1
    apply both_run_cons_store_abs M bounds
    · refine stepSafe_store_region_mask M bounds _ (by rw [safeOp_castIntToNat]; exact safeOp_ref ..)
        (by simp only [Safety.safeExpr, Safety.safeCompute]; exact safeOp_ref ..) (hsafe_mK _ _)
        (offsets := fun i => (v_ok0 i).toNat) (active := maskK)
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
        (hmK_ev _ _ (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
      intro ⟨ti, _, di, _⟩ hi; simp only [maskK, Bool.and_eq_true, decide_eq_true_eq] at hi
      dsimp only; rw [hv_ok0']; dsimp only; have hb := hKB ti.val di.val ti.isLt di.isLt hmod0 hi.1 hi.2
      have hle : di.val * p.head_dim_stride ≤ (di.val + p.HEAD_DIM / 2) * p.head_dim_stride := Nat.mul_le_mul_right _ (by omega)
      change _ < bounds p.k; omega
    · exact step_store_region_mask_eq M
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (by simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (hmK_ev _ _ (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
    intro s3 m3 hm3 hs3m hs3r _ _ _
    apply both_run_cons_store_abs M bounds
    · refine stepSafe_store_region_mask M bounds _ (by rw [safeOp_castIntToNat]; exact safeOp_ref ..)
        (by simp only [Safety.safeExpr, Safety.safeCompute]; exact safeOp_ref ..) (hsafe_mK _ _)
        (offsets := fun i => (v_ok1 i).toNat) (active := maskK)
        (by simp only [evalOp, hs3r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
        (hmK_ev _ _ (by simp only [hs3r, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [hs3r, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
      intro ⟨ti, _, di, _⟩ hi; simp only [maskK, Bool.and_eq_true, decide_eq_true_eq] at hi
      dsimp only; rw [hv_ok1']; dsimp only; exact hKB ti.val di.val ti.isLt di.isLt hmod0 hi.1 hi.2
    · exact step_store_region_mask_eq M
        (by simp only [evalOp, hs3r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (by simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, hs3r, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (hmK_ev _ _ (by simp only [hs3r, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [hs3r, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
    intro s4 m4 hm4 hs4m _ _ _ _
    simp only [State.setReg_mem, hs2m] at hm3
    simp only [hs3m] at hm4
    refine both_run_nil M bounds (both_run_nil M bounds ⟨?_, ?_, ?_⟩)
    · intro r o hnot
      rw [hs4m]
      have h4 : m4 r o = m3 r o := by
        rw [hm4]; apply memFold_frame; intro ⟨ti, _, di, _⟩ _ ha
        simp only [maskK, Bool.and_eq_true, decide_eq_true_eq] at ha
        by_contra hc; push Not at hc; apply hnot; right
        exact ⟨hc.1, hmod0, ti.val, di.val, ti.isLt, di.isLt, ha.1, ha.2, Or.inr (by rw [hc.2, hv_ok1'])⟩
      have h3 : m3 r o = m2 r o := by
        rw [hm3]; apply memFold_frame; intro ⟨ti, _, di, _⟩ _ ha
        simp only [maskK, Bool.and_eq_true, decide_eq_true_eq] at ha
        by_contra hc; push Not at hc; apply hnot; right
        exact ⟨hc.1, hmod0, ti.val, di.val, ti.isLt, di.isLt, ha.1, ha.2, Or.inl (by rw [hc.2, hv_ok0'])⟩
      exact h4.trans (h3.trans (hm2_frame r o (fun h => hnot (Or.inl h))))
    · intro ti di hti hdi hhq htok hd
      have hpass43 : ∀ o, m4 p.q o = m2 p.q o := fun o =>
        (by rw [hm4]; exact memFold_frame _ _ _ _ _ _ _ (fun _ _ _ => Or.inl hqk) : m4 p.q o = m3 p.q o).trans
        (by rw [hm3]; exact memFold_frame _ _ _ _ _ _ _ (fun _ _ _ => Or.inl hqk))
      rw [hs4m, hpass43, hpass43]; exact hm2_qrb ti di hti hdi hhq htok hd
    · intro ti di hti hdi _ htok hd
      let idx : TileIndex [p.BLOCK_TOKENS, 1, p.BLOCK_PAIRS] := (⟨ti, hti⟩, ⟨0, Nat.zero_lt_one⟩, ⟨di, hdi⟩, PUnit.unit)
      have hak : maskK idx = Bool.true := by simp only [maskK, idx, htok, hd, decide_true, Bool.and_self]
      have hkt := hkhead_stride hmod0
      have hm2_k : ∀ o, m2 p.k o = s.mem p.k o := fun o => hm2_frame p.k o (fun h => hqk h.1.symm)
      have hrb1 : m3 p.k ((s.pids 1 * p.BLOCK_TOKENS + ti) * p.k_token_stride + (s.pids 0 / p.KV_GROUP_NUM) * p.k_head_stride + di * p.head_dim_stride) =
          Cell.mk .real (v_ok_out0 idx) := by
        have h1 := memFold_readback_tile maskK (fun i => (p.k, (v_ok0 i).toNat)) (fun i => Cell.mk .real (v_ok_out0 i)) m2 idx hak (by
          intro ⟨ti', u', di', _⟩ haj hEq
          simp only [maskK, Bool.and_eq_true, decide_eq_true_eq] at haj
          have hEq2 := congrArg Prod.snd hEq; dsimp only [idx] at hEq2; rw [hv_ok0', hv_ok0'] at hEq2; dsimp only at hEq2
          have ⟨ht, _, hdeq⟩ := halfSplit3_inj hds hkh hkt (Nat.lt_succ_self _) (Nat.lt_succ_self _) (by omega : di'.val < p.HEAD_DIM) (by omega : di < p.HEAD_DIM) hEq2
          exact Prod.ext (Fin.ext (by dsimp only [idx]; omega)) (Prod.ext (Fin.ext (by dsimp only [idx]; omega)) (Prod.ext (Fin.ext (by dsimp only [idx]; exact hdeq)) rfl)))
        dsimp only at h1; rw [hv_ok0'] at h1; rw [hm3]; exact h1
      have hrb2 : m4 p.k ((s.pids 1 * p.BLOCK_TOKENS + ti) * p.k_token_stride + (s.pids 0 / p.KV_GROUP_NUM) * p.k_head_stride + (di + p.HEAD_DIM / 2) * p.head_dim_stride) =
          Cell.mk .real (v_ok_out1 idx) := by
        have h2 := memFold_readback_tile maskK (fun i => (p.k, (v_ok1 i).toNat)) (fun i => Cell.mk .real (v_ok_out1 i)) m3 idx hak (by
          intro ⟨ti', u', di', _⟩ haj hEq
          simp only [maskK, Bool.and_eq_true, decide_eq_true_eq] at haj
          have hEq2 := congrArg Prod.snd hEq; dsimp only [idx] at hEq2; rw [hv_ok1', hv_ok1'] at hEq2; dsimp only at hEq2
          have ⟨ht, _, hdeq⟩ := halfSplit3_inj hds hkh hkt (Nat.lt_succ_self _) (Nat.lt_succ_self _) (by omega : di'.val + p.HEAD_DIM / 2 < p.HEAD_DIM) (by omega : di + p.HEAD_DIM / 2 < p.HEAD_DIM) hEq2
          exact Prod.ext (Fin.ext (by dsimp only [idx]; omega)) (Prod.ext (Fin.ext (by dsimp only [idx]; omega)) (Prod.ext (Fin.ext (by dsimp only [idx]; omega)) rfl)))
        dsimp only at h2; rw [hv_ok1'] at h2; rw [hm4]; exact h2
      have h43 : m4 p.k ((s.pids 1 * p.BLOCK_TOKENS + ti) * p.k_token_stride + (s.pids 0 / p.KV_GROUP_NUM) * p.k_head_stride + di * p.head_dim_stride) =
          m3 p.k ((s.pids 1 * p.BLOCK_TOKENS + ti) * p.k_token_stride + (s.pids 0 / p.KV_GROUP_NUM) * p.k_head_stride + di * p.head_dim_stride) := by
        rw [hm4]; apply memFold_frame; intro ⟨ti', _, di', _⟩ _ haj
        simp only [maskK, Bool.and_eq_true, decide_eq_true_eq] at haj
        right; dsimp only; rw [hv_ok1']; dsimp only; intro hEq
        have ⟨_, _, hdeq⟩ := halfSplit3_inj hds hkh hkt (Nat.lt_succ_self _) (Nat.lt_succ_self _) (by omega : di < p.HEAD_DIM) (by omega : di'.val + p.HEAD_DIM / 2 < p.HEAD_DIM) hEq
        omega
      constructor
      · rw [hs4m, h43, hrb1]; congr 1
        simp only [rotaryNopadOpaquePair, hv_ok_out0, hv_lk0, hv_lk1, hv_cos, hv_sin,
          bop, Broadcast.leftIndex_consR, Broadcast.leftIndex_consL, Broadcast.leftIndex_consSame, Broadcast.leftIndex_nil, Broadcast.rightIndex_consR, Broadcast.rightIndex_consL, Broadcast.rightIndex_consSame, Broadcast.rightIndex_nil, TileShape.insertAxis, TileShape.dropInsertedIndex,
          maskK, mask2, idx, htok, hd, decide_true, Bool.and_self, ↓reduceIte, State.setReg_mem, hs2m, hv_ok0', hv_ok1', hv_ocs', hv_os', hm2_k]
      · rw [hs4m, hrb2]; congr 1
        simp only [rotaryNopadOpaquePair, hv_ok_out1, hv_lk0, hv_lk1, hv_cos, hv_sin,
          bop, Broadcast.leftIndex_consR, Broadcast.leftIndex_consL, Broadcast.leftIndex_consSame, Broadcast.leftIndex_nil, Broadcast.rightIndex_consR, Broadcast.rightIndex_consL, Broadcast.rightIndex_consSame, Broadcast.rightIndex_nil, TileShape.insertAxis, TileShape.dropInsertedIndex,
          maskK, mask2, idx, htok, hd, decide_true, Bool.and_self, ↓reduceIte, State.setReg_mem, hs2m, hv_ok0', hv_ok1', hv_ocs', hv_os', hm2_k]
  · simp only [hmod0, decide_false, Bool.false_eq_true, ↓reduceIte]
    refine both_run_nil M bounds ⟨?_, ?_, ?_⟩
    · intro r o hnot; simp only [State.setReg_mem, hs2m]
      exact hm2_frame r o (fun h => hnot (Or.inl h))
    · intro ti di hti hdi hhq htok hd; simp only [State.setReg_mem, hs2m]
      exact hm2_qrb ti di hti hdi hhq htok hd
    · intro _ _ _ _ h; exact False.elim h


/-- Whole-grid invocations for `rotary_emb_nopad.uncachedKernel` over 2D grid `(n_head_blocks, n_tok_blocks)`. -/
def rotaryNopadUncachedJobs {α : Type} [Inhabited α] (M : Algebra α)
    (p : VeriTile.Bench.Repairs.RotaryEmbNopad.Kernels.UncachedLayout)
    (n_head_blocks n_tok_blocks : Nat) : List (Invocation α) :=
  (coords2D n_head_blocks n_tok_blocks).map fun c =>
    mkInvocation M (VeriTile.Bench.Repairs.RotaryEmbNopad.Kernels.uncachedKernel p)
      (fun a => if a = 0 then c.1 else if a = 1 then c.2 else 0)

def rotaryNopadUncachedGridWrites {α : Type} [Inhabited α] (M : Algebra α)
    (p : VeriTile.Bench.Repairs.RotaryEmbNopad.Kernels.UncachedLayout)
    (n_head_blocks n_tok_blocks : Nat) :
    Fin (rotaryNopadUncachedJobs M p n_head_blocks n_tok_blocks).length → RegionName → Nat → Prop :=
  fun i r o =>
    have hlen : (rotaryNopadUncachedJobs M p n_head_blocks n_tok_blocks).length =
      (coords2D n_head_blocks n_tok_blocks).length := List.length_map _
    let c := (coords2D n_head_blocks n_tok_blocks)[i.val]'(hlen ▸ i.isLt)
    rotaryNopadUncachedProgramWrites p c.1 c.2 r o

/-- **Row 8a (`rotary_emb_nopad.uncachedKernel`) whole-grid structural theorem:**
Directly on `RotaryEmbNopad.Kernels.uncachedKernel` under arbitrary opaque `Algebra α`. -/
theorem rotaryNopadUncached_structural {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat)
    (p : VeriTile.Bench.Repairs.RotaryEmbNopad.Kernels.UncachedLayout)
    (n_head_blocks n_tok_blocks : Nat)
    (hqk : p.q ≠ p.k) (hkvg : 0 < p.KV_GROUP_NUM) (hBT : 0 < p.BLOCK_TOKENS)
    (hds : 0 < p.head_dim_stride)
    (hqh : p.HEAD_DIM * p.head_dim_stride ≤ p.q_head_stride)
    (hqt : p.Q_HEAD_NUM * p.q_head_stride ≤ p.q_token_stride)
    (hkh : p.HEAD_DIM * p.head_dim_stride ≤ p.k_head_stride)
    (hkt : ((n_head_blocks - 1) / p.KV_GROUP_NUM + 1) * p.k_head_stride ≤ p.k_token_stride)
    (hCosB : ∀ tok d, tok < p.q_total_tokens → d < p.BLOCK_PAIRS → d < p.HEAD_DIM / 2 →
      tok * p.cos_token_stride + d * p.cos_stride < bounds p.cos)
    (hSinB : ∀ tok d, tok < p.q_total_tokens → d < p.BLOCK_PAIRS → d < p.HEAD_DIM / 2 →
      tok * p.sin_token_stride + d * p.sin_stride < bounds p.sin)
    (hQB : ∀ tok head d, tok < p.q_total_tokens → head < p.Q_HEAD_NUM → d < p.BLOCK_PAIRS → d < p.HEAD_DIM / 2 →
      tok * p.q_token_stride + head * p.q_head_stride + (d + p.HEAD_DIM / 2) * p.head_dim_stride < bounds p.q)
    (hKB : ∀ tok head d, tok < p.q_total_tokens → head < n_head_blocks → head % p.KV_GROUP_NUM = 0 →
      d < p.BLOCK_PAIRS → d < p.HEAD_DIM / 2 →
      tok * p.k_token_stride + (head / p.KV_GROUP_NUM) * p.k_head_stride + (d + p.HEAD_DIM / 2) * p.head_dim_stride < bounds p.k)
    (initial : State α) :
    let jobs := rotaryNopadUncachedJobs M p n_head_blocks n_tok_blocks
    let writes := rotaryNopadUncachedGridWrites M p n_head_blocks n_tok_blocks
    (∀ i : Fin jobs.length, jobs[i].Safe bounds initial) ∧
    ∃ final, Nonempty (OrdinaryRun jobs writes initial final) ∧
      (∀ r o, (∀ i : Fin jobs.length, ¬ writes i r o) → final.mem r o = initial.mem r o) ∧
      (∀ tok head d, tok < p.q_total_tokens → tok / p.BLOCK_TOKENS < n_tok_blocks →
        head < p.Q_HEAD_NUM → head < n_head_blocks → d < p.BLOCK_PAIRS → d < p.HEAD_DIM / 2 →
        final.mem p.q (tok * p.q_token_stride + head * p.q_head_stride + d * p.head_dim_stride) =
          Cell.mk .real (rotaryNopadOpaquePair M p.q p.cos p.sin p.q_token_stride p.q_head_stride p.head_dim_stride
            p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial tok head d).1 ∧
        final.mem p.q (tok * p.q_token_stride + head * p.q_head_stride + (d + p.HEAD_DIM / 2) * p.head_dim_stride) =
          Cell.mk .real (rotaryNopadOpaquePair M p.q p.cos p.sin p.q_token_stride p.q_head_stride p.head_dim_stride
            p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial tok head d).2) ∧
      (∀ tok head d, tok < p.q_total_tokens → tok / p.BLOCK_TOKENS < n_tok_blocks →
        head < n_head_blocks → head % p.KV_GROUP_NUM = 0 → d < p.BLOCK_PAIRS → d < p.HEAD_DIM / 2 →
        final.mem p.k (tok * p.k_token_stride + (head / p.KV_GROUP_NUM) * p.k_head_stride + d * p.head_dim_stride) =
          Cell.mk .real (rotaryNopadOpaquePair M p.k p.cos p.sin p.k_token_stride p.k_head_stride p.head_dim_stride
            p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial tok (head / p.KV_GROUP_NUM) d).1 ∧
        final.mem p.k (tok * p.k_token_stride + (head / p.KV_GROUP_NUM) * p.k_head_stride + (d + p.HEAD_DIM / 2) * p.head_dim_stride) =
          Cell.mk .real (rotaryNopadOpaquePair M p.k p.cos p.sin p.k_token_stride p.k_head_stride p.head_dim_stride
            p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial tok (head / p.KV_GROUP_NUM) d).2) := by
  intro jobs writes
  have hlen : jobs.length = (coords2D n_head_blocks n_tok_blocks).length := List.length_map _
  let kHeadBound := (n_head_blocks - 1) / p.KV_GROUP_NUM + 1
  have hkdiv_lt : ∀ h, h < n_head_blocks → h / p.KV_GROUP_NUM < kHeadBound := fun h hh => by
    have : h / p.KV_GROUP_NUM ≤ (n_head_blocks - 1) / p.KV_GROUP_NUM := Nat.div_le_div_right (by omega)
    omega
  have hper : ∀ i : Fin jobs.length,
      let c := (coords2D n_head_blocks n_tok_blocks)[i.val]'(hlen ▸ i.isLt)
      jobs[i].Safe bounds initial ∧
      ∃ f, jobs[i].run initial = some f ∧
        (∀ r o, ¬ writes i r o → f.mem r o = initial.mem r o) ∧
        (∀ ti di, ti < p.BLOCK_TOKENS → di < p.BLOCK_PAIRS →
          c.1 < p.Q_HEAD_NUM → c.2 * p.BLOCK_TOKENS + ti < p.q_total_tokens → di < p.HEAD_DIM / 2 →
          f.mem p.q ((c.2 * p.BLOCK_TOKENS + ti) * p.q_token_stride + c.1 * p.q_head_stride + di * p.head_dim_stride) =
            Cell.mk .real (rotaryNopadOpaquePair M p.q p.cos p.sin p.q_token_stride p.q_head_stride p.head_dim_stride
              p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial (c.2 * p.BLOCK_TOKENS + ti) c.1 di).1 ∧
          f.mem p.q ((c.2 * p.BLOCK_TOKENS + ti) * p.q_token_stride + c.1 * p.q_head_stride + (di + p.HEAD_DIM / 2) * p.head_dim_stride) =
            Cell.mk .real (rotaryNopadOpaquePair M p.q p.cos p.sin p.q_token_stride p.q_head_stride p.head_dim_stride
              p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial (c.2 * p.BLOCK_TOKENS + ti) c.1 di).2) ∧
        (∀ ti di, ti < p.BLOCK_TOKENS → di < p.BLOCK_PAIRS →
          c.1 % p.KV_GROUP_NUM = 0 → c.2 * p.BLOCK_TOKENS + ti < p.q_total_tokens → di < p.HEAD_DIM / 2 →
          f.mem p.k ((c.2 * p.BLOCK_TOKENS + ti) * p.k_token_stride + (c.1 / p.KV_GROUP_NUM) * p.k_head_stride + di * p.head_dim_stride) =
            Cell.mk .real (rotaryNopadOpaquePair M p.k p.cos p.sin p.k_token_stride p.k_head_stride p.head_dim_stride
              p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial (c.2 * p.BLOCK_TOKENS + ti) (c.1 / p.KV_GROUP_NUM) di).1 ∧
          f.mem p.k ((c.2 * p.BLOCK_TOKENS + ti) * p.k_token_stride + (c.1 / p.KV_GROUP_NUM) * p.k_head_stride + (di + p.HEAD_DIM / 2) * p.head_dim_stride) =
            Cell.mk .real (rotaryNopadOpaquePair M p.k p.cos p.sin p.k_token_stride p.k_head_stride p.head_dim_stride
              p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial (c.2 * p.BLOCK_TOKENS + ti) (c.1 / p.KV_GROUP_NUM) di).2) := by
    intro i
    let c := (coords2D n_head_blocks n_tok_blocks)[i.val]'(hlen ▸ i.isLt)
    have hc : c.1 < n_head_blocks ∧ c.2 < n_tok_blocks := mem_coords2D.mp (List.getElem_mem _)
    have hjob : jobs[i] = mkInvocation M (VeriTile.Bench.Repairs.RotaryEmbNopad.Kernels.uncachedKernel p)
        (fun a => if a = 0 then c.1 else if a = 1 then c.2 else 0) := List.getElem_map _
    rw [hjob]
    have h1 := rotaryNopadUncached_exec_one M bounds p hqk hkvg hds hqh hqt hkh
      ((mkInvocation M (VeriTile.Bench.Repairs.RotaryEmbNopad.Kernels.uncachedKernel p) (fun a => if a = 0 then c.1 else if a = 1 then c.2 else 0)).initial initial)
      (fun _ => by
        simp only [mkInvocation_initial_pids, ↓reduceIte]
        have hlt := hkdiv_lt c.1 hc.1
        calc (c.1 / p.KV_GROUP_NUM + 1) * p.k_head_stride ≤ kHeadBound * p.k_head_stride := Nat.mul_le_mul_right _ hlt
          _ ≤ p.k_token_stride := hkt)
      (fun ti di hti hdi htok hd => by
        simp only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] at htok ⊢
        exact hCosB _ _ htok hdi hd)
      (fun ti di hti hdi htok hd => by
        simp only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] at htok ⊢
        exact hSinB _ _ htok hdi hd)
      (fun ti di hti hdi hhq htok hd => by
        simp only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] at hhq htok ⊢
        exact hQB _ _ _ htok hhq hdi hd)
      (fun ti di hti hdi hmod htok hd => by
        simp only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] at hmod htok ⊢
        exact hKB _ _ _ htok hc.1 hmod hdi hd)
    refine ⟨h1.1, ?_⟩
    obtain ⟨f, hf, hfr, hrq, hrk⟩ := h1.2
    refine ⟨f, hf, ?_, ?_, ?_⟩
    · intro r o hnot
      have := hfr r o (by simpa only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using hnot)
      simpa only [mkInvocation_initial_mem] using this
    · intro ti di hti hdi hhq htok hd
      simpa only [mkInvocation_initial_pids, mkInvocation_initial_mem, ↓reduceIte, show (1 : Nat) ≠ 0 by decide, rotaryNopadOpaquePair] using
        hrq ti di hti hdi (by simpa only [mkInvocation_initial_pids, ↓reduceIte] using hhq)
          (by simpa only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using htok) hd
    · intro ti di hti hdi hmod htok hd
      simpa only [mkInvocation_initial_pids, mkInvocation_initial_mem, ↓reduceIte, show (1 : Nat) ≠ 0 by decide, rotaryNopadOpaquePair] using
        hrk ti di hti hdi (by simpa only [mkInvocation_initial_pids, ↓reduceIte] using hmod)
          (by simpa only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using htok) hd
  let rows : Fin jobs.length → State α := fun i => Classical.choose (hper i).2
  have hrows_spec : ∀ i : Fin jobs.length,
      let c := (coords2D n_head_blocks n_tok_blocks)[i.val]'(hlen ▸ i.isLt)
      jobs[i].run initial = some (rows i) ∧
        (∀ r o, ¬ writes i r o → (rows i).mem r o = initial.mem r o) ∧
        (∀ ti di, ti < p.BLOCK_TOKENS → di < p.BLOCK_PAIRS →
          c.1 < p.Q_HEAD_NUM → c.2 * p.BLOCK_TOKENS + ti < p.q_total_tokens → di < p.HEAD_DIM / 2 →
          (rows i).mem p.q ((c.2 * p.BLOCK_TOKENS + ti) * p.q_token_stride + c.1 * p.q_head_stride + di * p.head_dim_stride) =
            Cell.mk .real (rotaryNopadOpaquePair M p.q p.cos p.sin p.q_token_stride p.q_head_stride p.head_dim_stride
              p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial (c.2 * p.BLOCK_TOKENS + ti) c.1 di).1 ∧
          (rows i).mem p.q ((c.2 * p.BLOCK_TOKENS + ti) * p.q_token_stride + c.1 * p.q_head_stride + (di + p.HEAD_DIM / 2) * p.head_dim_stride) =
            Cell.mk .real (rotaryNopadOpaquePair M p.q p.cos p.sin p.q_token_stride p.q_head_stride p.head_dim_stride
              p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial (c.2 * p.BLOCK_TOKENS + ti) c.1 di).2) ∧
        (∀ ti di, ti < p.BLOCK_TOKENS → di < p.BLOCK_PAIRS →
          c.1 % p.KV_GROUP_NUM = 0 → c.2 * p.BLOCK_TOKENS + ti < p.q_total_tokens → di < p.HEAD_DIM / 2 →
          (rows i).mem p.k ((c.2 * p.BLOCK_TOKENS + ti) * p.k_token_stride + (c.1 / p.KV_GROUP_NUM) * p.k_head_stride + di * p.head_dim_stride) =
            Cell.mk .real (rotaryNopadOpaquePair M p.k p.cos p.sin p.k_token_stride p.k_head_stride p.head_dim_stride
              p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial (c.2 * p.BLOCK_TOKENS + ti) (c.1 / p.KV_GROUP_NUM) di).1 ∧
          (rows i).mem p.k ((c.2 * p.BLOCK_TOKENS + ti) * p.k_token_stride + (c.1 / p.KV_GROUP_NUM) * p.k_head_stride + (di + p.HEAD_DIM / 2) * p.head_dim_stride) =
            Cell.mk .real (rotaryNopadOpaquePair M p.k p.cos p.sin p.k_token_stride p.k_head_stride p.head_dim_stride
              p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial (c.2 * p.BLOCK_TOKENS + ti) (c.1 / p.KV_GROUP_NUM) di).2) :=
    fun i => Classical.choose_spec (hper i).2
  have hdisj : ∀ i j : Fin jobs.length, ∀ r o, writes i r o → writes j r o → i = j := by
    intro i j r o hi hj
    dsimp only [writes, rotaryNopadUncachedGridWrites, rotaryNopadUncachedProgramWrites] at hi hj
    set c₁ := (coords2D n_head_blocks n_tok_blocks)[i.val]'(hlen ▸ i.isLt)
    set c₂ := (coords2D n_head_blocks n_tok_blocks)[j.val]'(hlen ▸ j.isLt)
    have hc1 : c₁.1 < n_head_blocks := (mem_coords2D.mp (List.getElem_mem _)).1
    have hc2 : c₂.1 < n_head_blocks := (mem_coords2D.mp (List.getElem_mem _)).1
    have hc_eq : c₁ = c₂ := by
      rcases hi with ⟨hr1, hhq1, t1, d1, ht1, _, _, hd1, ho1⟩ | ⟨hr1, hmod1, t1, d1, ht1, _, _, hd1, ho1⟩ <;>
      rcases hj with ⟨hr2, hhq2, t2, d2, ht2, _, _, hd2, ho2⟩ | ⟨hr2, hmod2, t2, d2, ht2, _, _, hd2, ho2⟩
      · have ⟨htEq, hhEq⟩ : c₁.2 * p.BLOCK_TOKENS + t1 = c₂.2 * p.BLOCK_TOKENS + t2 ∧ c₁.1 = c₂.1 := by
          rcases ho1 with ho1 | ho1 <;> rcases ho2 with ho2 | ho2
          · have ⟨a, b, _⟩ := halfSplit3_inj (t1 := c₁.2 * p.BLOCK_TOKENS + t1) (t2 := c₂.2 * p.BLOCK_TOKENS + t2) (h1 := c₁.1) (h2 := c₂.1) hds hqh hqt hhq1 hhq2 (by omega : d1 < p.HEAD_DIM) (by omega : d2 < p.HEAD_DIM) (by omega); exact ⟨a, b⟩
          · have ⟨a, b, _⟩ := halfSplit3_inj (t1 := c₁.2 * p.BLOCK_TOKENS + t1) (t2 := c₂.2 * p.BLOCK_TOKENS + t2) (h1 := c₁.1) (h2 := c₂.1) hds hqh hqt hhq1 hhq2 (by omega : d1 < p.HEAD_DIM) (by omega : d2 + p.HEAD_DIM / 2 < p.HEAD_DIM) (by omega); exact ⟨a, b⟩
          · have ⟨a, b, _⟩ := halfSplit3_inj (t1 := c₁.2 * p.BLOCK_TOKENS + t1) (t2 := c₂.2 * p.BLOCK_TOKENS + t2) (h1 := c₁.1) (h2 := c₂.1) hds hqh hqt hhq1 hhq2 (by omega : d1 + p.HEAD_DIM / 2 < p.HEAD_DIM) (by omega : d2 < p.HEAD_DIM) (by omega); exact ⟨a, b⟩
          · have ⟨a, b, _⟩ := halfSplit3_inj (t1 := c₁.2 * p.BLOCK_TOKENS + t1) (t2 := c₂.2 * p.BLOCK_TOKENS + t2) (h1 := c₁.1) (h2 := c₂.1) hds hqh hqt hhq1 hhq2 (by omega : d1 + p.HEAD_DIM / 2 < p.HEAD_DIM) (by omega : d2 + p.HEAD_DIM / 2 < p.HEAD_DIM) (by omega); exact ⟨a, b⟩
        exact Prod.ext hhEq (stride2_inj ht1 ht2 htEq).1
      · exact absurd (hr1.symm.trans hr2) hqk
      · exact absurd (hr2.symm.trans hr1) hqk
      · have hk1 := hkdiv_lt c₁.1 hc1
        have hk2 := hkdiv_lt c₂.1 hc2
        have ⟨htEq, hkdEq⟩ : c₁.2 * p.BLOCK_TOKENS + t1 = c₂.2 * p.BLOCK_TOKENS + t2 ∧ c₁.1 / p.KV_GROUP_NUM = c₂.1 / p.KV_GROUP_NUM := by
          rcases ho1 with ho1 | ho1 <;> rcases ho2 with ho2 | ho2
          · have ⟨a, b, _⟩ := halfSplit3_inj (t1 := c₁.2 * p.BLOCK_TOKENS + t1) (t2 := c₂.2 * p.BLOCK_TOKENS + t2) (h1 := c₁.1 / p.KV_GROUP_NUM) (h2 := c₂.1 / p.KV_GROUP_NUM) hds hkh hkt hk1 hk2 (by omega : d1 < p.HEAD_DIM) (by omega : d2 < p.HEAD_DIM) (by omega); exact ⟨a, b⟩
          · have ⟨a, b, _⟩ := halfSplit3_inj (t1 := c₁.2 * p.BLOCK_TOKENS + t1) (t2 := c₂.2 * p.BLOCK_TOKENS + t2) (h1 := c₁.1 / p.KV_GROUP_NUM) (h2 := c₂.1 / p.KV_GROUP_NUM) hds hkh hkt hk1 hk2 (by omega : d1 < p.HEAD_DIM) (by omega : d2 + p.HEAD_DIM / 2 < p.HEAD_DIM) (by omega); exact ⟨a, b⟩
          · have ⟨a, b, _⟩ := halfSplit3_inj (t1 := c₁.2 * p.BLOCK_TOKENS + t1) (t2 := c₂.2 * p.BLOCK_TOKENS + t2) (h1 := c₁.1 / p.KV_GROUP_NUM) (h2 := c₂.1 / p.KV_GROUP_NUM) hds hkh hkt hk1 hk2 (by omega : d1 + p.HEAD_DIM / 2 < p.HEAD_DIM) (by omega : d2 < p.HEAD_DIM) (by omega); exact ⟨a, b⟩
          · have ⟨a, b, _⟩ := halfSplit3_inj (t1 := c₁.2 * p.BLOCK_TOKENS + t1) (t2 := c₂.2 * p.BLOCK_TOKENS + t2) (h1 := c₁.1 / p.KV_GROUP_NUM) (h2 := c₂.1 / p.KV_GROUP_NUM) hds hkh hkt hk1 hk2 (by omega : d1 + p.HEAD_DIM / 2 < p.HEAD_DIM) (by omega : d2 + p.HEAD_DIM / 2 < p.HEAD_DIM) (by omega); exact ⟨a, b⟩
        have hhEq : c₁.1 = c₂.1 := by
          have e1 := Nat.div_add_mod c₁.1 p.KV_GROUP_NUM
          have e2 := Nat.div_add_mod c₂.1 p.KV_GROUP_NUM
          rw [hmod1] at e1; rw [hmod2] at e2; rw [hkdEq] at e1; omega
        exact Prod.ext hhEq (stride2_inj ht1 ht2 htEq).1
    exact Fin.ext ((List.Nodup.getElem_inj_iff (coords2D_nodup n_head_blocks n_tok_blocks)).mp hc_eq)
  let ordRun := OrdinaryRun.of_rows jobs writes initial rows
    (fun i => (hrows_spec i).1) (fun i r o h => (hrows_spec i).2.1 r o h) hdisj
  refine ⟨fun i => (hper i).1, OrdinaryRun.merge writes initial rows, ⟨ordRun⟩, ordRun.frame, ?_, ?_⟩
  · intro tok head d htok htblk hhq hhblk hd1 hd2
    obtain ⟨idx, hidx_lt, hidx_eq⟩ := List.mem_iff_getElem.mp (mem_coords2D.mpr ⟨hhblk, htblk⟩)
    let i : Fin jobs.length := ⟨idx, hlen.symm ▸ hidx_lt⟩
    have htd : tok / p.BLOCK_TOKENS * p.BLOCK_TOKENS + tok % p.BLOCK_TOKENS = tok := by
      have := Nat.div_add_mod tok p.BLOCK_TOKENS; rw [Nat.mul_comm] at this; exact this
    have hw1 : writes i p.q (tok * p.q_token_stride + head * p.q_head_stride + d * p.head_dim_stride) :=
      Or.inl ⟨rfl, by simp only [i, hidx_eq]; exact hhq, tok % p.BLOCK_TOKENS, d, Nat.mod_lt _ hBT, hd1,
        by simp only [i, hidx_eq, htd]; exact htok, hd2, Or.inl (by simp only [i, hidx_eq, htd])⟩
    have hw2 : writes i p.q (tok * p.q_token_stride + head * p.q_head_stride + (d + p.HEAD_DIM / 2) * p.head_dim_stride) :=
      Or.inl ⟨rfl, by simp only [i, hidx_eq]; exact hhq, tok % p.BLOCK_TOKENS, d, Nat.mod_lt _ hBT, hd1,
        by simp only [i, hidx_eq, htd]; exact htok, hd2, Or.inr (by simp only [i, hidx_eq, htd])⟩
    have hrb := (hrows_spec i).2.2.1 (tok % p.BLOCK_TOKENS) d (Nat.mod_lt _ hBT) hd1
      (by simp only [i, hidx_eq]; exact hhq) (by simp only [i, hidx_eq, htd]; exact htok) hd2
    simp only [i, hidx_eq, htd] at hrb
    exact ⟨(ordRun.readback i p.q _ hw1).trans hrb.1, (ordRun.readback i p.q _ hw2).trans hrb.2⟩
  · intro tok head d htok htblk hhblk hmod hd1 hd2
    obtain ⟨idx, hidx_lt, hidx_eq⟩ := List.mem_iff_getElem.mp (mem_coords2D.mpr ⟨hhblk, htblk⟩)
    let i : Fin jobs.length := ⟨idx, hlen.symm ▸ hidx_lt⟩
    have htd : tok / p.BLOCK_TOKENS * p.BLOCK_TOKENS + tok % p.BLOCK_TOKENS = tok := by
      have := Nat.div_add_mod tok p.BLOCK_TOKENS; rw [Nat.mul_comm] at this; exact this
    have hw1 : writes i p.k (tok * p.k_token_stride + (head / p.KV_GROUP_NUM) * p.k_head_stride + d * p.head_dim_stride) :=
      Or.inr ⟨rfl, by simp only [i, hidx_eq]; exact hmod, tok % p.BLOCK_TOKENS, d, Nat.mod_lt _ hBT, hd1,
        by simp only [i, hidx_eq, htd]; exact htok, hd2, Or.inl (by simp only [i, hidx_eq, htd])⟩
    have hw2 : writes i p.k (tok * p.k_token_stride + (head / p.KV_GROUP_NUM) * p.k_head_stride + (d + p.HEAD_DIM / 2) * p.head_dim_stride) :=
      Or.inr ⟨rfl, by simp only [i, hidx_eq]; exact hmod, tok % p.BLOCK_TOKENS, d, Nat.mod_lt _ hBT, hd1,
        by simp only [i, hidx_eq, htd]; exact htok, hd2, Or.inr (by simp only [i, hidx_eq, htd])⟩
    have hrb := (hrows_spec i).2.2.2 (tok % p.BLOCK_TOKENS) d (Nat.mod_lt _ hBT) hd1
      (by simp only [i, hidx_eq]; exact hmod) (by simp only [i, hidx_eq, htd]; exact htok) hd2
    simp only [i, hidx_eq, htd] at hrb
    exact ⟨(ordRun.readback i p.k _ hw1).trans hrb.1, (ordRun.readback i p.k _ hw2).trans hrb.2⟩

/-- **Row 8a concrete zero-binder witness (`rotary_emb_nopad.uncachedKernel`):**
2 tokens, 2 Q heads, 1 K head (`KV_GROUP_NUM = 2`), `HEAD_DIM = 4`, `BLOCK_PAIRS = 2`, `BLOCK_TOKENS = 2`. -/
theorem rotaryNopadUncached_witness :
    let lay : VeriTile.Bench.Repairs.RotaryEmbNopad.Kernels.UncachedLayout :=
      ⟨"q", "k", "cos", "sin", 8, 4, 4, 4, 1, 2, 1, 2, 1, 2, 2, 2, 4, 2, 2⟩
    let jobs := rotaryNopadUncachedJobs unitAlg lay 2 1
    let writes := rotaryNopadUncachedGridWrites unitAlg lay 2 1
    (∀ i : Fin jobs.length, jobs[i].Safe (fun _ => 64) unitState) ∧
    ∃ final, Nonempty (OrdinaryRun jobs writes unitState final) ∧
      (∀ r o, (∀ i : Fin jobs.length, ¬ writes i r o) → final.mem r o = unitState.mem r o) := by
  let lay : VeriTile.Bench.Repairs.RotaryEmbNopad.Kernels.UncachedLayout :=
    ⟨"q", "k", "cos", "sin", 8, 4, 4, 4, 1, 2, 1, 2, 1, 2, 2, 2, 4, 2, 2⟩
  have h := rotaryNopadUncached_structural unitAlg (fun _ => 64) lay 2 1
    (by decide) (by dsimp only [lay]; omega) (by dsimp only [lay]; omega) (by dsimp only [lay]; omega)
    (by dsimp only [lay]; omega) (by dsimp only [lay]; omega) (by dsimp only [lay]; omega) (by dsimp only [lay]; omega)
    (fun tok d h1 h2 h3 => by dsimp only [lay] at *; omega)
    (fun tok d h1 h2 h3 => by dsimp only [lay] at *; omega)
    (fun tok head d h1 h2 h3 h4 => by dsimp only [lay] at *; omega)
    (fun tok head d h1 h2 h3 h4 h5 => by dsimp only [lay] at *; omega)
    unitState
  exact ⟨h.1, let ⟨final, hrun, hfr, _, _⟩ := h.2; ⟨final, hrun, hfr⟩⟩


/-! ### Row 8b (`rotary_emb_nopad.cachedKernel`) -/

/-- Helper computing `(block_id, slot)` for a token in `rotary_emb_nopad.cachedKernel`. -/
def rotaryNopadCachedLoc {α : Type} [Inhabited α]
    (p : VeriTile.Bench.Repairs.RotaryEmbNopad.Kernels.CachedLayout)
    (s : State α) (tok : Nat) : Nat × Nat :=
  let past := ((s.mem p.context_lengths tok).read .int - 1).toNat
  let blkId := ((s.mem p.BLOCK_TABLES (tok * p.bts_stride + (past / p.block_size) * p.btb_stride)).read .int).toNat
  (blkId, past % p.block_size)

private theorem rotaryNopadCached_exec_one {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat)
    (p : VeriTile.Bench.Repairs.RotaryEmbNopad.Kernels.CachedLayout)
    (hqkv : p.q ≠ p.kv_cache) (hbs : 0 < p.block_size)
    (hds : 0 < p.head_dim_stride) (hcds : 0 < p.cached_stride)
    (s : State α)
    (htok_lt : s.pids 0 < p.Q_HEAD_NUM → s.pids 1 < p.q_total_tokens)
    (hQB : ∀ d, s.pids 0 < p.Q_HEAD_NUM → d < p.BLOCK_PAIRS → d < p.HEAD_DIM / 2 →
      s.pids 1 * p.q_token_stride + s.pids 0 * p.q_head_stride + (d + p.HEAD_DIM / 2) * p.head_dim_stride < bounds p.q)
    (hKB : ∀ d, s.pids 0 < p.Q_HEAD_NUM → s.pids 0 < p.K_HEAD_NUM → d < p.BLOCK_PAIRS → d < p.HEAD_DIM / 2 →
      s.pids 1 * p.k_token_stride + s.pids 0 * p.k_head_stride + (d + p.HEAD_DIM / 2) * p.head_dim_stride < bounds p.k)
    (hCosB : ∀ d, s.pids 0 < p.Q_HEAD_NUM → d < p.BLOCK_PAIRS → d < p.HEAD_DIM / 2 →
      s.pids 1 * p.cos_token_stride + d * p.cos_stride < bounds p.cos)
    (hSinB : ∀ d, s.pids 0 < p.Q_HEAD_NUM → d < p.BLOCK_PAIRS → d < p.HEAD_DIM / 2 →
      s.pids 1 * p.sin_token_stride + d * p.sin_stride < bounds p.sin)
    (hCtxB : s.pids 0 < p.Q_HEAD_NUM → s.pids 1 < bounds p.context_lengths)
    (hCtxPos : s.pids 0 < p.Q_HEAD_NUM → 1 ≤ (s.mem p.context_lengths (s.pids 1)).read .int)
    (hBTB : s.pids 0 < p.Q_HEAD_NUM →
      let past := ((s.mem p.context_lengths (s.pids 1)).read .int - 1).toNat
      s.pids 1 * p.bts_stride + (past / p.block_size) * p.btb_stride < bounds p.BLOCK_TABLES)
    (hBTNonneg : s.pids 0 < p.Q_HEAD_NUM →
      let past := ((s.mem p.context_lengths (s.pids 1)).read .int - 1).toNat
      0 ≤ (s.mem p.BLOCK_TABLES (s.pids 1 * p.bts_stride + (past / p.block_size) * p.btb_stride)).read .int)
    (hKVCB : ∀ d, s.pids 0 < p.Q_HEAD_NUM → s.pids 0 < p.K_HEAD_NUM → d < p.BLOCK_PAIRS → d < p.HEAD_DIM / 2 →
      let loc := rotaryNopadCachedLoc p s (s.pids 1)
      loc.1 * p.cacheb_stride + s.pids 0 * p.cacheh_stride + loc.2 * p.cachebs_stride +
        (d + p.HEAD_DIM / 2) * p.cached_stride < bounds p.kv_cache) :
    let k := VeriTile.Bench.Repairs.RotaryEmbNopad.Kernels.cachedKernel p
    TraceSafe M bounds k s ∧
    ∃ f, exec M k s = some f ∧
      (∀ r o, ¬ rotaryNopadCachedProgramWrites p s (s.pids 0) (s.pids 1) r o → f.mem r o = s.mem r o) ∧
      (∀ d, s.pids 0 < p.Q_HEAD_NUM → d < p.BLOCK_PAIRS → d < p.HEAD_DIM / 2 →
        f.mem p.q (s.pids 1 * p.q_token_stride + s.pids 0 * p.q_head_stride + d * p.head_dim_stride) =
          Cell.mk .real (rotaryNopadOpaquePair M p.q p.cos p.sin p.q_token_stride p.q_head_stride p.head_dim_stride
            p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) s (s.pids 1) (s.pids 0) d).1 ∧
        f.mem p.q (s.pids 1 * p.q_token_stride + s.pids 0 * p.q_head_stride + (d + p.HEAD_DIM / 2) * p.head_dim_stride) =
          Cell.mk .real (rotaryNopadOpaquePair M p.q p.cos p.sin p.q_token_stride p.q_head_stride p.head_dim_stride
            p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) s (s.pids 1) (s.pids 0) d).2) ∧
      (∀ d, s.pids 0 < p.Q_HEAD_NUM → s.pids 0 < p.K_HEAD_NUM → d < p.BLOCK_PAIRS → d < p.HEAD_DIM / 2 →
        let loc := rotaryNopadCachedLoc p s (s.pids 1)
        f.mem p.kv_cache (loc.1 * p.cacheb_stride + s.pids 0 * p.cacheh_stride + loc.2 * p.cachebs_stride + d * p.cached_stride) =
          Cell.mk .real (rotaryNopadOpaquePair M p.k p.cos p.sin p.k_token_stride p.k_head_stride p.head_dim_stride
            p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) s (s.pids 1) (s.pids 0) d).1 ∧
        f.mem p.kv_cache (loc.1 * p.cacheb_stride + s.pids 0 * p.cacheh_stride + loc.2 * p.cachebs_stride + (d + p.HEAD_DIM / 2) * p.cached_stride) =
          Cell.mk .real (rotaryNopadOpaquePair M p.k p.cos p.sin p.k_token_stride p.k_head_stride p.head_dim_stride
            p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) s (s.pids 1) (s.pids 0) d).2) := by
  dsimp only [VeriTile.Bench.Repairs.RotaryEmbNopad.Kernels.cachedKernel, TraceSafe, exec]
  -- 0: block_head_index
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, safeOp_castNatToInt, Safety.safeOp]
  · simp only [evalExpr, evalOp, Bind.bind, Option.bind, Pure.pure]; rfl
  intro v_hi hv_hi
  have hv_hi' : v_hi PUnit.unit = (s.pids 0 : Int) := by rw [hv_hi]; rfl
  -- 1: if not (block_head_index >= Q_HEAD_NUM)
  apply both_run_cons_ifThen M bounds (c := decide (s.pids 0 < p.Q_HEAD_NUM))
  · simp only [Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, and_self]
  · simp only [evalOp, State.setReg_same, bop, numericLe, Broadcast.nil, Bind.bind, Option.bind, Pure.pure]
    congr 1; funext u; cases u; simp only [hv_hi', Int.ofNat_eq_natCast, Int.ofNat_le]; by_cases h : s.pids 0 < p.Q_HEAD_NUM <;> simp [h]; omega
  by_cases hhq : s.pids 0 < p.Q_HEAD_NUM
  · simp only [hhq, decide_true, ↓reduceIte]
    have htok : s.pids 1 < p.q_total_tokens := htok_lt hhq
    have hbsNe : (p.block_size : Int) ≠ 0 := by omega
    -- 2..4: block_token_index, dim_range0, dim_range1
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, safeOp_castNatToInt, Safety.safeOp]
    · simp only [evalExpr, evalOp, State.setReg_pids, Bind.bind, Option.bind, Pure.pure]; rfl
    intro v_ti hv_ti
    have hv_ti' : v_ti PUnit.unit = (s.pids 1 : Int) := by rw [hv_ti]; rfl
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, safeOp_castNatToInt, safeOp_arange]
    · simp only [evalExpr, evalOp, Bind.bind, Option.bind, Pure.pure]; rfl
    intro v_d0 hv_d0
    have hv_d0' : ∀ i : TileIndex [p.BLOCK_PAIRS], v_d0 i = (i.1.val : Int) := fun ⟨_, _⟩ => by rw [hv_d0]; rfl
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, and_self]
    · simp only [evalExpr, evalOp, State.setReg_same, bop, numeric, integralFloorDiv,
        Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure]; rfl
    intro v_d1 hv_d1
    have hv_d1' : ∀ i : TileIndex [p.BLOCK_PAIRS], v_d1 i = ((i.1.val + p.HEAD_DIM / 2 : Nat) : Int) := by
      intro ⟨d, _⟩; rw [hv_d1]
      simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_d0', Int.ofNat_eq_natCast]; push_cast; ring
    -- 5..8: off_q0, off_q1, off_k0, off_k1
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
    · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
        Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
        String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_oq0 hv_oq0
    have hv_oq0' : ∀ i : TileIndex [p.BLOCK_PAIRS],
        (v_oq0 i).toNat = s.pids 1 * p.q_token_stride + s.pids 0 * p.q_head_stride + i.1.val * p.head_dim_stride := by
      intro ⟨d, _⟩; rw [hv_oq0]; simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_ti', hv_hi', hv_d0']
      exact int_nat3_toNat _ _ _ _ _ _
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
    · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
        Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
        String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_oq1 hv_oq1
    have hv_oq1' : ∀ i : TileIndex [p.BLOCK_PAIRS],
        (v_oq1 i).toNat = s.pids 1 * p.q_token_stride + s.pids 0 * p.q_head_stride + (i.1.val + p.HEAD_DIM / 2) * p.head_dim_stride := by
      intro ⟨d, _⟩; rw [hv_oq1]; simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_ti', hv_hi', hv_d1']
      exact int_nat3_toNat _ _ _ _ _ _
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
    · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
        Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
        String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_ok0 hv_ok0
    have hv_ok0' : ∀ i : TileIndex [p.BLOCK_PAIRS],
        (v_ok0 i).toNat = s.pids 1 * p.k_token_stride + s.pids 0 * p.k_head_stride + i.1.val * p.head_dim_stride := by
      intro ⟨d, _⟩; rw [hv_ok0]; simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_ti', hv_hi', hv_d0']
      exact int_nat3_toNat _ _ _ _ _ _
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
    · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
        Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
        String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_ok1 hv_ok1
    have hv_ok1' : ∀ i : TileIndex [p.BLOCK_PAIRS],
        (v_ok1 i).toNat = s.pids 1 * p.k_token_stride + s.pids 0 * p.k_head_stride + (i.1.val + p.HEAD_DIM / 2) * p.head_dim_stride := by
      intro ⟨d, _⟩; rw [hv_ok1]; simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_ti', hv_hi', hv_d1']
      exact int_nat3_toNat _ _ _ _ _ _
    -- Mask helpers
    let maskD : Values α .bool [p.BLOCK_PAIRS] := fun i => decide (i.1.val < p.HEAD_DIM / 2)
    let maskK : Values α .bool [p.BLOCK_PAIRS] := fun i => decide (s.pids 0 < p.K_HEAD_NUM) && decide (i.1.val < p.HEAD_DIM / 2)
    let maskCS : Values α .bool [p.BLOCK_PAIRS] := fun i => decide (s.pids 1 < p.q_total_tokens) && decide (i.1.val < p.HEAD_DIM / 2)
    have hmD_ev : ∀ (u : State α) (pr : Option ComputeDType), u.regs .int [p.BLOCK_PAIRS] "dim_range0" = some v_d0 →
        evalOp M pr (.lt .int Broadcast.scalarR (.ref .int [p.BLOCK_PAIRS] "dim_range0")
          (.castNatToInt (.floorDiv .nat Broadcast.nil (.constNat p.HEAD_DIM) (.constNat 2)))) u = some maskD := by
      intro u pr h1; simp only [evalOp, h1, bop, numericLt, integralFloorDiv, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure]
      congr 1; funext ⟨d, _⟩; simp only [maskD, bop, Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR, hv_d0', Int.ofNat_eq_natCast, Int.ofNat_lt]
    have hmK_ev : ∀ (u : State α) (pr : Option ComputeDType),
        u.regs .int [] "block_head_index" = some v_hi → u.regs .int [p.BLOCK_PAIRS] "dim_range0" = some v_d0 →
        evalOp M pr (.boolAnd Broadcast.scalarL
          (.lt .int Broadcast.nil (.ref .int [] "block_head_index") (.castNatToInt (.constNat p.K_HEAD_NUM)))
          (.lt .int Broadcast.scalarR (.ref .int [p.BLOCK_PAIRS] "dim_range0")
            (.castNatToInt (.floorDiv .nat Broadcast.nil (.constNat p.HEAD_DIM) (.constNat 2))))) u = some maskK := by
      intro u pr h1 h2; simp only [evalOp, h1, h2, bop, numericLt, integralFloorDiv, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure]
      congr 1; funext ⟨d, _⟩; simp only [maskK, bop, Broadcast.leftIndex_scalarL, Broadcast.rightIndex_scalarL, Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil, hv_hi', hv_d0', Int.ofNat_eq_natCast, Int.ofNat_lt]
    have hmCS_ev : ∀ (u : State α) (pr : Option ComputeDType),
        u.regs .int [] "block_token_index" = some v_ti → u.regs .int [p.BLOCK_PAIRS] "dim_range0" = some v_d0 →
        evalOp M pr (.boolAnd Broadcast.scalarL
          (.lt .int Broadcast.nil (.ref .int [] "block_token_index") (.constInt p.q_total_tokens))
          (.lt .int Broadcast.scalarR (.ref .int [p.BLOCK_PAIRS] "dim_range0")
            (.castNatToInt (.floorDiv .nat Broadcast.nil (.constNat p.HEAD_DIM) (.constNat 2))))) u = some maskCS := by
      intro u pr h1 h2; simp only [evalOp, h1, h2, bop, numericLt, integralFloorDiv, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure]
      congr 1; funext ⟨d, _⟩; simp only [maskCS, bop, Broadcast.leftIndex_scalarL, Broadcast.rightIndex_scalarL, Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil, hv_ti', hv_d0', Int.ofNat_eq_natCast, Int.ofNat_lt]
    -- 9..12: loaded_q0, loaded_q1, loaded_k0, loaded_k1
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute]
      refine safeOp_load_region_maskOther M (some .fp32) bounds _
        (by rw [safeOp_castIntToNat]; exact safeOp_ref ..)
        (by simp only [Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, and_self])
        (by rw [safeOp_broadcast]; exact safeOp_const ..)
        (offsets := fun i => (v_oq0 i).toNat) (active := maskD)
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
        (hmD_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
      intro ⟨d, _⟩ hi; simp only [maskD, decide_eq_true_eq] at hi
      dsimp only; rw [hv_oq0']; dsimp only; have hb := hQB d.val hhq d.isLt hi
      have hle : d.val * p.head_dim_stride ≤ (d.val + p.HEAD_DIM / 2) * p.head_dim_stride := Nat.mul_le_mul_right _ (by omega)
      change _ < bounds p.q; omega
    · exact evalExpr_compute_load_fp32_region_maskOther M
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (hmD_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
        (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
    intro v_lq0 hv_lq0
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute]
      refine safeOp_load_region_maskOther M (some .fp32) bounds _
        (by rw [safeOp_castIntToNat]; exact safeOp_ref ..)
        (by simp only [Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, and_self])
        (by rw [safeOp_broadcast]; exact safeOp_const ..)
        (offsets := fun i => (v_oq1 i).toNat) (active := maskD)
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
        (hmD_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
      intro ⟨d, _⟩ hi; simp only [maskD, decide_eq_true_eq] at hi
      dsimp only; rw [hv_oq1']; dsimp only; exact hQB d.val hhq d.isLt hi
    · exact evalExpr_compute_load_fp32_region_maskOther M
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (hmD_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
        (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
    intro v_lq1 hv_lq1
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute]
      refine safeOp_load_region_maskOther M (some .fp32) bounds _
        (by rw [safeOp_castIntToNat]; exact safeOp_ref ..)
        (by simp only [Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, and_self])
        (by rw [safeOp_broadcast]; exact safeOp_const ..)
        (offsets := fun i => (v_ok0 i).toNat) (active := maskK)
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
        (hmK_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
      intro ⟨d, _⟩ hi; simp only [maskK, Bool.and_eq_true, decide_eq_true_eq] at hi
      dsimp only; rw [hv_ok0']; dsimp only; have hb := hKB d.val hhq hi.1 d.isLt hi.2
      have hle : d.val * p.head_dim_stride ≤ (d.val + p.HEAD_DIM / 2) * p.head_dim_stride := Nat.mul_le_mul_right _ (by omega)
      change _ < bounds p.k; omega
    · exact evalExpr_compute_load_fp32_region_maskOther M
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (hmK_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
        (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
    intro v_lk0 hv_lk0
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute]
      refine safeOp_load_region_maskOther M (some .fp32) bounds _
        (by rw [safeOp_castIntToNat]; exact safeOp_ref ..)
        (by simp only [Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, and_self])
        (by rw [safeOp_broadcast]; exact safeOp_const ..)
        (offsets := fun i => (v_ok1 i).toNat) (active := maskK)
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
        (hmK_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
      intro ⟨d, _⟩ hi; simp only [maskK, Bool.and_eq_true, decide_eq_true_eq] at hi
      dsimp only; rw [hv_ok1']; dsimp only; exact hKB d.val hhq hi.1 d.isLt hi.2
    · exact evalExpr_compute_load_fp32_region_maskOther M
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (hmK_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
        (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
    intro v_lk1 hv_lk1
    -- 13..16: off_cos_sin, loaded_cos, off_sin, loaded_sin
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
    · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
        Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
        String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_ocos hv_ocos
    have hv_ocos' : ∀ i : TileIndex [p.BLOCK_PAIRS],
        (v_ocos i).toNat = s.pids 1 * p.cos_token_stride + i.1.val * p.cos_stride := by
      intro ⟨d, _⟩; rw [hv_ocos]; simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_ti', hv_d0']
      exact int_nat2_toNat _ _ _ _
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute]
      refine safeOp_load_region_maskOther M (some .fp32) bounds _
        (by rw [safeOp_castIntToNat]; exact safeOp_ref ..)
        (by simp only [Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, and_self])
        (by rw [safeOp_broadcast]; exact safeOp_const ..)
        (offsets := fun i => (v_ocos i).toNat) (active := maskCS)
        (by simp only [evalOp, State.setReg_same, Bind.bind, Option.bind, Pure.pure])
        (hmCS_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
      intro ⟨d, _⟩ hi; simp only [maskCS, Bool.and_eq_true, decide_eq_true_eq] at hi
      dsimp only; rw [hv_ocos']; dsimp only; exact hCosB d.val hhq d.isLt hi.2
    · exact evalExpr_compute_load_fp32_region_maskOther M
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (hmCS_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
        (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
    intro v_cos hv_cos
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
    · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
        Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
        String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_osin hv_osin
    have hv_osin' : ∀ i : TileIndex [p.BLOCK_PAIRS],
        (v_osin i).toNat = s.pids 1 * p.sin_token_stride + i.1.val * p.sin_stride := by
      intro ⟨d, _⟩; rw [hv_osin]; simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_ti', hv_d0']
      exact int_nat2_toNat _ _ _ _
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute]
      refine safeOp_load_region_maskOther M (some .fp32) bounds _
        (by rw [safeOp_castIntToNat]; exact safeOp_ref ..)
        (by simp only [Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, and_self])
        (by rw [safeOp_broadcast]; exact safeOp_const ..)
        (offsets := fun i => (v_osin i).toNat) (active := maskCS)
        (by simp only [evalOp, State.setReg_same, Bind.bind, Option.bind, Pure.pure])
        (hmCS_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
      intro ⟨d, _⟩ hi; simp only [maskCS, Bool.and_eq_true, decide_eq_true_eq] at hi
      dsimp only; rw [hv_osin']; dsimp only; exact hSinB d.val hhq d.isLt hi.2
    · exact evalExpr_compute_load_fp32_region_maskOther M
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (hmCS_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
        (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
    intro v_sin hv_sin
    -- 17..20: out_q0, out_q1, out_k0, out_k1
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeCompute, Safety.safeOp]; exact ⟨⟨safeOp_ref .., safeOp_ref ..⟩, ⟨safeOp_ref .., safeOp_ref ..⟩⟩
    · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, State.setReg_same, State.setReg_ne_name,
        bop, numeric, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_oq_out0 hv_oq_out0
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeCompute, Safety.safeOp]; exact ⟨⟨safeOp_ref .., safeOp_ref ..⟩, ⟨safeOp_ref .., safeOp_ref ..⟩⟩
    · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, State.setReg_same, State.setReg_ne_name,
        bop, numeric, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_oq_out1 hv_oq_out1
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeCompute, Safety.safeOp]; exact ⟨⟨safeOp_ref .., safeOp_ref ..⟩, ⟨safeOp_ref .., safeOp_ref ..⟩⟩
    · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, State.setReg_same, State.setReg_ne_name,
        bop, numeric, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_ok_out0 hv_ok_out0
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeCompute, Safety.safeOp]; exact ⟨⟨safeOp_ref .., safeOp_ref ..⟩, ⟨safeOp_ref .., safeOp_ref ..⟩⟩
    · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, State.setReg_same, State.setReg_ne_name,
        bop, numeric, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_ok_out1 hv_ok_out1
    -- 21a: __veritile_load_0 = tl.load(context_lengths + block_token_index)
    let past : Nat := ((s.mem p.context_lengths (s.pids 1)).read .int - 1).toNat
    have hpast_int : (s.mem p.context_lengths (s.pids 1)).read .int - 1 = (past : Int) := by
      exact (Int.toNat_of_nonneg (Int.sub_nonneg.mpr (hCtxPos hhq))).symm
    have hctx_off : ∀ (u : State α), u.regs .int [] "block_token_index" = some v_ti →
        evalOp M none (.castIntToNat (.ref .int [] "block_token_index")) u = some (fun _ => s.pids 1) := by
      intro u hu; simp only [evalOp, hu, Bind.bind, Option.bind, Pure.pure]
      congr 1; funext _; rw [hv_ti']; rfl
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr]
      refine safeOp_load_region_none M none bounds _
        (by rw [safeOp_castIntToNat]; exact safeOp_ref ..)
        (hctx_off _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
        (fun _ => hCtxB hhq)
    · dsimp only [evalExpr]
      exact evalOp_load_region_none M none (r := ({ name := p.context_lengths.name } : Region .int))
        (hctx_off _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
    intro v_ctx hv_ctx
    -- 21b: past_kv_seq_len = __veritile_load_0 - 1
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
    · simp only [evalExpr, evalOp, State.setReg_same, bop, numeric, Broadcast.nil,
        Bind.bind, Option.bind, Pure.pure]; rfl
    intro v_past hv_past
    have hv_past' : v_past PUnit.unit = (past : Int) := by
      rw [hv_past, hv_ctx]; simp only [bop, numeric, Broadcast.nil, State.setReg_mem, Region.cast]; exact hpast_int
    -- 22: last_block_idx
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
    · dsimp only [evalExpr]
      exact eval_truncDiv_of_eq M none Broadcast.nil (.ref .int [] "past_kv_seq_len")
        (.intRequire (.ne .int Broadcast.nil (.constInt p.block_size) (.constInt 0)) (.constInt p.block_size)) _
        v_past (fun _ => (p.block_size : Int))
        (by simp only [evalOp, State.setReg_same])
        (by simp only [evalOp, bop, numericEq, TileShape.allIndices, List.all_cons, List.all_nil,
          hbsNe, decide_false, Bool.not_false, Bool.and_true, ↓reduceIte, Bind.bind, Option.bind, Pure.pure])
    intro v_lbi hv_lbi
    have hv_lbi' : v_lbi PUnit.unit = ((past / p.block_size : Nat) : Int) := by
      rw [hv_lbi]; simp only [bop, Broadcast.nil, hv_past']; exact (Int.ofNat_tdiv past p.block_size).symm
    -- 23: block_table_ptr = BLOCK_TABLES + block_token_index * bts_stride
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, safeOp_castIntToNat, and_self]
    · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric, Broadcast.nil,
        Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_btp hv_btp
    have hv_btp' : v_btp PUnit.unit = (p.BLOCK_TABLES, s.pids 1 * p.bts_stride) := by
      rw [hv_btp]; simp only [bop, Broadcast.nil, hv_ti', Nat.zero_add]
      have : ((s.pids 1 : Int) * (p.bts_stride : Int)).toNat = s.pids 1 * p.bts_stride := by
        have h : (s.pids 1 : Int) * (p.bts_stride : Int) = ((s.pids 1 * p.bts_stride : Nat) : Int) := by push_cast; ring
        rw [h]; rfl
      exact Prod.ext rfl this
    -- 24: block_ids = tl.load(block_table_ptr + last_block_idx * btb_stride, mask=(block_token_index < q_total_tokens))
    let blkId : Nat := ((s.mem p.BLOCK_TABLES (s.pids 1 * p.bts_stride + (past / p.block_size) * p.btb_stride)).read .int).toNat
    have hblk_int : (s.mem p.BLOCK_TABLES (s.pids 1 * p.bts_stride + (past / p.block_size) * p.btb_stride)).read .int = (blkId : Int) :=
      (Int.toNat_of_nonneg (hBTNonneg hhq)).symm
    have hbt_ptr_ev : ∀ (u : State α),
        u.regs .ptr [] "block_table_ptr" = some v_btp → u.regs .int [] "last_block_idx" = some v_lbi →
        evalOp M none (.ptrAdd Broadcast.nil (.ref .ptr [] "block_table_ptr")
          (.castIntToNat (.mul .int Broadcast.nil (.ref .int [] "last_block_idx") (.constInt p.btb_stride)))) u =
        some (fun _ => (p.BLOCK_TABLES, s.pids 1 * p.bts_stride + (past / p.block_size) * p.btb_stride)) := by
      intro u h1 h2; simp only [evalOp, h1, h2, bop, numeric, Broadcast.nil, Bind.bind, Option.bind, Pure.pure]
      congr 1; funext x; cases x
      simp only [bop, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil]; rw [hv_btp', hv_lbi']
      have : (((past / p.block_size : Nat) : Int) * (p.btb_stride : Int)).toNat = (past / p.block_size) * p.btb_stride := by
        have h : ((past / p.block_size : Nat) : Int) * (p.btb_stride : Int) = (((past / p.block_size) * p.btb_stride : Nat) : Int) := by push_cast; ring
        rw [h]; rfl
      exact Prod.ext rfl (congrArg (s.pids 1 * p.bts_stride + ·) this)
    have hbt_mask_ev : ∀ (u : State α), u.regs .int [] "block_token_index" = some v_ti →
        evalOp M none (.lt .int Broadcast.nil (.ref .int [] "block_token_index") (.constInt p.q_total_tokens)) u =
        some (fun _ => Bool.true) := by
      intro u h1; simp only [evalOp, h1, bop, numericLt, Broadcast.nil, Bind.bind, Option.bind, Pure.pure]
      congr 1; funext x; cases x
      simp only [bop, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil, hv_ti', Int.ofNat_lt, htok, decide_true]
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr]
      refine safeOp_load_ptr_mask M none bounds _
        (by simp only [Safety.safeOp, safeOp_ref_eq, safeOp_castIntToNat, and_self])
        (by simp only [Safety.safeOp, safeOp_ref_eq, and_self])
        (hbt_ptr_ev _ (by simp only [State.setReg_same]) (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
        (hbt_mask_ev _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
        (fun _ _ => hBTB hhq)
    · dsimp only [evalExpr]
      exact evalOp_load_ptr_mask M none
        (hbt_ptr_ev _ (by simp only [State.setReg_same]) (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
        (hbt_mask_ev _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
    intro v_blk hv_blk
    have hv_blk' : v_blk PUnit.unit = (blkId : Int) := by
      rw [hv_blk]; simp only [State.setReg_mem, ↓reduceIte]; exact hblk_int
    -- 25: offsets_in_last_block = (past_kv_seq_len % block_size) * cachebs_stride
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
    · dsimp only [evalExpr]
      exact evalOp_mul_of_eq M none Broadcast.nil _ _ _
        (eval_truncMod_of_eq M none Broadcast.nil (.ref .int [] "past_kv_seq_len")
          (.intRequire (.ne .int Broadcast.nil (.constInt p.block_size) (.constInt 0)) (.constInt p.block_size)) _
          v_past (fun _ => (p.block_size : Int))
          (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [evalOp, bop, numericEq, TileShape.allIndices, List.all_cons, List.all_nil,
            hbsNe, decide_false, Bool.not_false, Bool.and_true, ↓reduceIte, Bind.bind, Option.bind, Pure.pure]))
        (vr := fun _ => (p.cachebs_stride : Int)) (by simp only [evalOp])
    intro v_offlb hv_offlb
    have hv_offlb' : v_offlb PUnit.unit = (((past % p.block_size) * p.cachebs_stride : Nat) : Int) := by
      rw [hv_offlb]; simp only [bop, numeric, Broadcast.nil, hv_past']
      rw [(Int.ofNat_tmod past p.block_size).symm]; push_cast; ring
    -- 26, 27: kv_range0, kv_range1
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
    · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
        Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
        String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_kvr0 hv_kvr0
    have hv_kvr0' : ∀ i : TileIndex [p.BLOCK_PAIRS],
        (v_kvr0 i).toNat = blkId * p.cacheb_stride + s.pids 0 * p.cacheh_stride + (past % p.block_size) * p.cachebs_stride + i.1.val * p.cached_stride := by
      intro ⟨d, _⟩; rw [hv_kvr0]; simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_blk', hv_hi', hv_offlb', hv_d0']
      have : ((blkId : Int) * (p.cacheb_stride : Int) + (s.pids 0 : Int) * (p.cacheh_stride : Int) +
              (((past % p.block_size) * p.cachebs_stride : Nat) : Int) + (d.val : Int) * (p.cached_stride : Int)) =
             (((blkId * p.cacheb_stride + s.pids 0 * p.cacheh_stride + (past % p.block_size) * p.cachebs_stride + d.val * p.cached_stride : Nat) : Int)) := by push_cast; ring
      exact congrArg Int.toNat this
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
    · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
        Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
        String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_kvr1 hv_kvr1
    have hv_kvr1' : ∀ i : TileIndex [p.BLOCK_PAIRS],
        (v_kvr1 i).toNat = blkId * p.cacheb_stride + s.pids 0 * p.cacheh_stride + (past % p.block_size) * p.cachebs_stride + (i.1.val + p.HEAD_DIM / 2) * p.cached_stride := by
      intro ⟨d, _⟩; rw [hv_kvr1]; simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_blk', hv_hi', hv_offlb', hv_d1']
      have : ((blkId : Int) * (p.cacheb_stride : Int) + (s.pids 0 : Int) * (p.cacheh_stride : Int) +
              (((past % p.block_size) * p.cachebs_stride : Nat) : Int) + ((d.val + p.HEAD_DIM / 2 : Nat) : Int) * (p.cached_stride : Int)) =
             (((blkId * p.cacheb_stride + s.pids 0 * p.cacheh_stride + (past % p.block_size) * p.cachebs_stride + (d.val + p.HEAD_DIM / 2) * p.cached_stride : Nat) : Int)) := by push_cast; ring
      exact congrArg Int.toNat this
    -- 28..31: store kv_cache 0, 1, store q 0, 1
    apply both_run_cons_store_abs M bounds
    · refine stepSafe_store_region_mask M bounds _ (by rw [safeOp_castIntToNat]; exact safeOp_ref ..)
        (by simp only [Safety.safeExpr, Safety.safeCompute]; exact safeOp_ref ..)
        (by simp only [Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, and_self])
        (offsets := fun i => (v_kvr0 i).toNat) (active := maskK)
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
        (hmK_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
      intro ⟨d, _⟩ hi; simp only [maskK, Bool.and_eq_true, decide_eq_true_eq] at hi
      dsimp only; rw [hv_kvr0']; dsimp only; have hb := hKVCB d.val hhq hi.1 d.isLt hi.2
      dsimp only [rotaryNopadCachedLoc] at hb
      have hle : d.val * p.cached_stride ≤ (d.val + p.HEAD_DIM / 2) * p.cached_stride := Nat.mul_le_mul_right _ (by omega)
      have hb' : blkId * p.cacheb_stride + s.pids 0 * p.cacheh_stride + (past % p.block_size) * p.cachebs_stride + (d.val + p.HEAD_DIM / 2) * p.cached_stride < bounds p.kv_cache := hb
      change _ < bounds p.kv_cache; omega
    · exact step_store_region_mask_eq M
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (by simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (hmK_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
    intro s1 m1 hm1 hs1m hs1r _ _ _
    apply both_run_cons_store_abs M bounds
    · refine stepSafe_store_region_mask M bounds _ (by rw [safeOp_castIntToNat]; exact safeOp_ref ..)
        (by simp only [Safety.safeExpr, Safety.safeCompute]; exact safeOp_ref ..)
        (by simp only [Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, and_self])
        (offsets := fun i => (v_kvr1 i).toNat) (active := maskK)
        (by simp only [evalOp, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
        (hmK_ev _ _ (by simp only [hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
      intro ⟨d, _⟩ hi; simp only [maskK, Bool.and_eq_true, decide_eq_true_eq] at hi
      dsimp only; rw [hv_kvr1']; dsimp only; exact hKVCB d.val hhq hi.1 d.isLt hi.2
    · exact step_store_region_mask_eq M
        (by simp only [evalOp, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (by simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (hmK_ev _ _ (by simp only [hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
    intro s2 m2 hm2 hs2m hs2r _ _ _
    apply both_run_cons_store_abs M bounds
    · refine stepSafe_store_region_mask M bounds _ (by rw [safeOp_castIntToNat]; exact safeOp_ref ..)
        (by simp only [Safety.safeExpr, Safety.safeCompute]; exact safeOp_ref ..)
        (by simp only [Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, and_self])
        (offsets := fun i => (v_oq0 i).toNat) (active := maskD)
        (by simp only [evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
        (hmD_ev _ _ (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
      intro ⟨d, _⟩ hi; simp only [maskD, decide_eq_true_eq] at hi
      dsimp only; rw [hv_oq0']; dsimp only; have hb := hQB d.val hhq d.isLt hi
      have hle : d.val * p.head_dim_stride ≤ (d.val + p.HEAD_DIM / 2) * p.head_dim_stride := Nat.mul_le_mul_right _ (by omega)
      change _ < bounds p.q; omega
    · exact step_store_region_mask_eq M
        (by simp only [evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (by simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (hmD_ev _ _ (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
    intro s3 m3 hm3 hs3m hs3r _ _ _
    apply both_run_cons_store_abs M bounds
    · refine stepSafe_store_region_mask M bounds _ (by rw [safeOp_castIntToNat]; exact safeOp_ref ..)
        (by simp only [Safety.safeExpr, Safety.safeCompute]; exact safeOp_ref ..)
        (by simp only [Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, and_self])
        (offsets := fun i => (v_oq1 i).toNat) (active := maskD)
        (by simp only [evalOp, hs3r, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
        (hmD_ev _ _ (by simp only [hs3r, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
      intro ⟨d, _⟩ hi; simp only [maskD, decide_eq_true_eq] at hi
      dsimp only; rw [hv_oq1']; dsimp only; exact hQB d.val hhq d.isLt hi
    · exact step_store_region_mask_eq M
        (by simp only [evalOp, hs3r, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (by simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, hs3r, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (hmD_ev _ _ (by simp only [hs3r, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
    intro s4 m4 hm4 hs4m _ _ _ _
    simp only [State.setReg_mem] at hm1
    simp only [hs1m] at hm2
    simp only [hs2m] at hm3
    simp only [hs3m] at hm4
    refine both_run_nil M bounds (both_run_nil M bounds ⟨?_, ?_, ?_⟩)
    · -- frame
      intro r o hnot; rw [hs4m]
      have h4 : m4 r o = m3 r o := by
        rw [hm4]; apply memFold_frame; intro ⟨d, _⟩ _ ha; simp only [maskD, decide_eq_true_eq] at ha
        by_contra hc; push Not at hc; simp only [Region.cast] at hc; apply hnot; exact ⟨hhq, Or.inl ⟨hc.1, d.val, d.isLt, ha, Or.inr (by rw [hc.2, hv_oq1'])⟩⟩
      have h3 : m3 r o = m2 r o := by
        rw [hm3]; apply memFold_frame; intro ⟨d, _⟩ _ ha; simp only [maskD, decide_eq_true_eq] at ha
        by_contra hc; push Not at hc; simp only [Region.cast] at hc; apply hnot; exact ⟨hhq, Or.inl ⟨hc.1, d.val, d.isLt, ha, Or.inl (by rw [hc.2, hv_oq0'])⟩⟩
      have h2 : m2 r o = m1 r o := by
        rw [hm2]; apply memFold_frame; intro ⟨d, _⟩ _ ha; simp only [maskK, Bool.and_eq_true, decide_eq_true_eq] at ha
        by_contra hc; push Not at hc; simp only [Region.cast] at hc; apply hnot; exact ⟨hhq, Or.inr ⟨hc.1, ha.1, d.val, d.isLt, ha.2, Or.inr (by rw [hc.2, hv_kvr1'])⟩⟩
      have h1 : m1 r o = s.mem r o := by
        rw [hm1]; apply memFold_frame; intro ⟨d, _⟩ _ ha; simp only [maskK, Bool.and_eq_true, decide_eq_true_eq] at ha
        by_contra hc; push Not at hc; simp only [Region.cast] at hc; apply hnot; exact ⟨hhq, Or.inr ⟨hc.1, ha.1, d.val, d.isLt, ha.2, Or.inl (by rw [hc.2, hv_kvr0'])⟩⟩
      exact h4.trans (h3.trans (h2.trans h1))
    · -- q readback
      intro d _ hd1 hd2
      let idx : TileIndex [p.BLOCK_PAIRS] := (⟨d, hd1⟩, PUnit.unit)
      have ha : maskD idx = Bool.true := by simp only [maskD, idx, hd2, decide_true]
      have hrb1 : m3 p.q (s.pids 1 * p.q_token_stride + s.pids 0 * p.q_head_stride + d * p.head_dim_stride) =
          Cell.mk .real (v_oq_out0 idx) := by
        have h1 := memFold_readback_tile maskD (fun i => (p.q, (v_oq0 i).toNat)) (fun i => Cell.mk .real (v_oq_out0 i)) m2 idx ha (by
          intro ⟨d', _⟩ _ hEq
          have hEq2 := congrArg Prod.snd hEq; dsimp only [idx] at hEq2; rw [hv_oq0', hv_oq0'] at hEq2; dsimp only at hEq2
          have : d'.val * p.head_dim_stride = d * p.head_dim_stride := Nat.add_left_cancel hEq2
          exact Prod.ext (Fin.ext (by dsimp only [idx]; exact Nat.mul_right_cancel hds this)) rfl)
        dsimp only at h1; rw [hv_oq0'] at h1; rw [hm3]; exact h1
      have hrb2 : m4 p.q (s.pids 1 * p.q_token_stride + s.pids 0 * p.q_head_stride + (d + p.HEAD_DIM / 2) * p.head_dim_stride) =
          Cell.mk .real (v_oq_out1 idx) := by
        have h2 := memFold_readback_tile maskD (fun i => (p.q, (v_oq1 i).toNat)) (fun i => Cell.mk .real (v_oq_out1 i)) m3 idx ha (by
          intro ⟨d', _⟩ _ hEq
          have hEq2 := congrArg Prod.snd hEq; dsimp only [idx] at hEq2; rw [hv_oq1', hv_oq1'] at hEq2; dsimp only at hEq2
          have : (d'.val + p.HEAD_DIM / 2) * p.head_dim_stride = (d + p.HEAD_DIM / 2) * p.head_dim_stride := Nat.add_left_cancel hEq2
          have := Nat.mul_right_cancel hds this
          exact Prod.ext (Fin.ext (by dsimp only [idx]; omega)) rfl)
        dsimp only at h2; rw [hv_oq1'] at h2; rw [hm4]; exact h2
      have h43 : m4 p.q (s.pids 1 * p.q_token_stride + s.pids 0 * p.q_head_stride + d * p.head_dim_stride) =
          m3 p.q (s.pids 1 * p.q_token_stride + s.pids 0 * p.q_head_stride + d * p.head_dim_stride) := by
        rw [hm4]; apply memFold_frame; intro ⟨d', _⟩ _ haj; simp only [maskD, decide_eq_true_eq] at haj
        right; dsimp only; rw [hv_oq1']; dsimp only; intro hEq
        have : d * p.head_dim_stride = (d'.val + p.HEAD_DIM / 2) * p.head_dim_stride := Nat.add_left_cancel hEq
        have := Nat.mul_right_cancel hds this; omega
      constructor
      · rw [hs4m, h43, hrb1]; congr 1
        simp only [rotaryNopadOpaquePair, hv_oq_out0, hv_lq0, hv_lq1, hv_cos, hv_sin,
          bop, Broadcast.leftIndex_consSame, Broadcast.leftIndex_nil, Broadcast.rightIndex_consSame, Broadcast.rightIndex_nil, maskD, maskCS, idx, htok, hd2, decide_true, Bool.and_self, ↓reduceIte,
          State.setReg_mem, hv_oq0', hv_oq1', hv_ocos', hv_osin']
      · rw [hs4m, hrb2]; congr 1
        simp only [rotaryNopadOpaquePair, hv_oq_out1, hv_lq0, hv_lq1, hv_cos, hv_sin,
          bop, Broadcast.leftIndex_consSame, Broadcast.leftIndex_nil, Broadcast.rightIndex_consSame, Broadcast.rightIndex_nil, maskD, maskCS, idx, htok, hd2, decide_true, Bool.and_self, ↓reduceIte,
          State.setReg_mem, hv_oq0', hv_oq1', hv_ocos', hv_osin']
    · -- kv_cache readback
      intro d _ hhk hd1 hd2
      let idx : TileIndex [p.BLOCK_PAIRS] := (⟨d, hd1⟩, PUnit.unit)
      have ha : maskK idx = Bool.true := by simp only [maskK, idx, hhk, hd2, decide_true, Bool.and_self]
      have hpass43 : ∀ o, m4 p.kv_cache o = m2 p.kv_cache o := fun o =>
        (by rw [hm4]; exact memFold_frame _ _ _ _ _ _ _ (fun _ _ _ => Or.inl hqkv.symm) : m4 p.kv_cache o = m3 p.kv_cache o).trans
        (by rw [hm3]; exact memFold_frame _ _ _ _ _ _ _ (fun _ _ _ => Or.inl hqkv.symm))
      have hrb1 : m1 p.kv_cache (blkId * p.cacheb_stride + s.pids 0 * p.cacheh_stride + (past % p.block_size) * p.cachebs_stride + d * p.cached_stride) =
          Cell.mk .real (v_ok_out0 idx) := by
        have h1 := memFold_readback_tile maskK (fun i => (p.kv_cache, (v_kvr0 i).toNat)) (fun i => Cell.mk .real (v_ok_out0 i)) s.mem idx ha (by
          intro ⟨d', _⟩ _ hEq
          have hEq2 := congrArg Prod.snd hEq; dsimp only [idx] at hEq2; rw [hv_kvr0', hv_kvr0'] at hEq2; dsimp only at hEq2
          have : d'.val * p.cached_stride = d * p.cached_stride := Nat.add_left_cancel hEq2
          exact Prod.ext (Fin.ext (by dsimp only [idx]; exact Nat.mul_right_cancel hcds this)) rfl)
        dsimp only at h1; rw [hv_kvr0'] at h1; rw [hm1]; exact h1
      have hrb2 : m2 p.kv_cache (blkId * p.cacheb_stride + s.pids 0 * p.cacheh_stride + (past % p.block_size) * p.cachebs_stride + (d + p.HEAD_DIM / 2) * p.cached_stride) =
          Cell.mk .real (v_ok_out1 idx) := by
        have h2 := memFold_readback_tile maskK (fun i => (p.kv_cache, (v_kvr1 i).toNat)) (fun i => Cell.mk .real (v_ok_out1 i)) m1 idx ha (by
          intro ⟨d', _⟩ _ hEq
          have hEq2 := congrArg Prod.snd hEq; dsimp only [idx] at hEq2; rw [hv_kvr1', hv_kvr1'] at hEq2; dsimp only at hEq2
          have : (d'.val + p.HEAD_DIM / 2) * p.cached_stride = (d + p.HEAD_DIM / 2) * p.cached_stride := Nat.add_left_cancel hEq2
          have := Nat.mul_right_cancel hcds this
          exact Prod.ext (Fin.ext (by dsimp only [idx]; omega)) rfl)
        dsimp only at h2; rw [hv_kvr1'] at h2; rw [hm2]; exact h2
      have h21 : m2 p.kv_cache (blkId * p.cacheb_stride + s.pids 0 * p.cacheh_stride + (past % p.block_size) * p.cachebs_stride + d * p.cached_stride) =
          m1 p.kv_cache (blkId * p.cacheb_stride + s.pids 0 * p.cacheh_stride + (past % p.block_size) * p.cachebs_stride + d * p.cached_stride) := by
        rw [hm2]; apply memFold_frame; intro ⟨d', _⟩ _ haj; simp only [maskK, Bool.and_eq_true, decide_eq_true_eq] at haj
        right; dsimp only; rw [hv_kvr1']; dsimp only; intro hEq
        have : d * p.cached_stride = (d'.val + p.HEAD_DIM / 2) * p.cached_stride := Nat.add_left_cancel hEq
        have := Nat.mul_right_cancel hcds this; omega
      constructor
      · dsimp only [rotaryNopadCachedLoc]; rw [hs4m, hpass43, h21, hrb1]; congr 1
        simp only [rotaryNopadOpaquePair, hv_ok_out0, hv_lk0, hv_lk1, hv_cos, hv_sin,
          bop, Broadcast.leftIndex_consSame, Broadcast.leftIndex_nil, Broadcast.rightIndex_consSame, Broadcast.rightIndex_nil, maskK, maskCS, idx, hhk, htok, hd2, decide_true, Bool.and_self, ↓reduceIte,
          State.setReg_mem, hv_ok0', hv_ok1', hv_ocos', hv_osin']
      · dsimp only [rotaryNopadCachedLoc]; rw [hs4m, hpass43, hrb2]; congr 1
        simp only [rotaryNopadOpaquePair, hv_ok_out1, hv_lk0, hv_lk1, hv_cos, hv_sin,
          bop, Broadcast.leftIndex_consSame, Broadcast.leftIndex_nil, Broadcast.rightIndex_consSame, Broadcast.rightIndex_nil, maskK, maskCS, idx, hhk, htok, hd2, decide_true, Bool.and_self, ↓reduceIte,
          State.setReg_mem, hv_ok0', hv_ok1', hv_ocos', hv_osin']
  · simp only [hhq, decide_false, Bool.false_eq_true, ↓reduceIte]
    refine both_run_nil M bounds ⟨?_, ?_, ?_⟩
    · intro _ _ _; rfl
    · intro _ h; exact False.elim h
    · intro _ h; exact False.elim h


/-- Whole-grid invocations for `rotary_emb_nopad.cachedKernel` over 2D grid `(n_heads, n_tokens)`. -/
def rotaryNopadCachedJobs {α : Type} [Inhabited α] (M : Algebra α)
    (p : VeriTile.Bench.Repairs.RotaryEmbNopad.Kernels.CachedLayout)
    (n_heads n_tokens : Nat) : List (Invocation α) :=
  (coords2D n_heads n_tokens).map fun c =>
    mkInvocation M (VeriTile.Bench.Repairs.RotaryEmbNopad.Kernels.cachedKernel p)
      (fun a => if a = 0 then c.1 else if a = 1 then c.2 else 0)

def rotaryNopadCachedGridWrites {α : Type} [Inhabited α] (M : Algebra α)
    (p : VeriTile.Bench.Repairs.RotaryEmbNopad.Kernels.CachedLayout)
    (initial : State α) (n_heads n_tokens : Nat) :
    Fin (rotaryNopadCachedJobs M p n_heads n_tokens).length → RegionName → Nat → Prop :=
  fun i r o =>
    have hlen : (rotaryNopadCachedJobs M p n_heads n_tokens).length =
      (coords2D n_heads n_tokens).length := List.length_map _
    let c := (coords2D n_heads n_tokens)[i.val]'(hlen ▸ i.isLt)
    rotaryNopadCachedProgramWrites p initial c.1 c.2 r o

/-- **Row 8b (`rotary_emb_nopad.cachedKernel`) whole-grid structural theorem:**
Directly on `RotaryEmbNopad.Kernels.cachedKernel` under arbitrary opaque `Algebra α`. -/
theorem rotaryNopadCached_structural {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat)
    (p : VeriTile.Bench.Repairs.RotaryEmbNopad.Kernels.CachedLayout)
    (n_heads n_tokens : Nat)
    (hqkv : p.q ≠ p.kv_cache) (hbs : 0 < p.block_size)
    (hds : 0 < p.head_dim_stride) (hqh : p.HEAD_DIM * p.head_dim_stride ≤ p.q_head_stride)
    (hqt : p.Q_HEAD_NUM * p.q_head_stride ≤ p.q_token_stride)
    (hcds : 0 < p.cached_stride) (hcbs : p.HEAD_DIM * p.cached_stride ≤ p.cachebs_stride)
    (hch : p.block_size * p.cachebs_stride ≤ p.cacheh_stride)
    (hcb : p.K_HEAD_NUM * p.cacheh_stride ≤ p.cacheb_stride)
    (htok_le : n_tokens ≤ p.q_total_tokens)
    (initial : State α)
    (hLocInj : ∀ t1 t2, t1 < n_tokens → t2 < n_tokens →
      rotaryNopadCachedLoc p initial t1 = rotaryNopadCachedLoc p initial t2 → t1 = t2)
    (hQB : ∀ tok head d, tok < n_tokens → head < p.Q_HEAD_NUM → d < p.BLOCK_PAIRS → d < p.HEAD_DIM / 2 →
      tok * p.q_token_stride + head * p.q_head_stride + (d + p.HEAD_DIM / 2) * p.head_dim_stride < bounds p.q)
    (hKB : ∀ tok head d, tok < n_tokens → head < p.Q_HEAD_NUM → head < p.K_HEAD_NUM → d < p.BLOCK_PAIRS → d < p.HEAD_DIM / 2 →
      tok * p.k_token_stride + head * p.k_head_stride + (d + p.HEAD_DIM / 2) * p.head_dim_stride < bounds p.k)
    (hCosB : ∀ tok d, tok < n_tokens → d < p.BLOCK_PAIRS → d < p.HEAD_DIM / 2 →
      tok * p.cos_token_stride + d * p.cos_stride < bounds p.cos)
    (hSinB : ∀ tok d, tok < n_tokens → d < p.BLOCK_PAIRS → d < p.HEAD_DIM / 2 →
      tok * p.sin_token_stride + d * p.sin_stride < bounds p.sin)
    (hCtxB : ∀ tok, tok < n_tokens → tok < bounds p.context_lengths)
    (hCtxPos : ∀ tok, tok < n_tokens → 1 ≤ (initial.mem p.context_lengths tok).read .int)
    (hBTB : ∀ tok, tok < n_tokens →
      let past := ((initial.mem p.context_lengths tok).read .int - 1).toNat
      tok * p.bts_stride + (past / p.block_size) * p.btb_stride < bounds p.BLOCK_TABLES)
    (hBTNonneg : ∀ tok, tok < n_tokens →
      let past := ((initial.mem p.context_lengths tok).read .int - 1).toNat
      0 ≤ (initial.mem p.BLOCK_TABLES (tok * p.bts_stride + (past / p.block_size) * p.btb_stride)).read .int)
    (hKVCB : ∀ tok head d, tok < n_tokens → head < p.Q_HEAD_NUM → head < p.K_HEAD_NUM →
      d < p.BLOCK_PAIRS → d < p.HEAD_DIM / 2 →
      let loc := rotaryNopadCachedLoc p initial tok
      loc.1 * p.cacheb_stride + head * p.cacheh_stride + loc.2 * p.cachebs_stride +
        (d + p.HEAD_DIM / 2) * p.cached_stride < bounds p.kv_cache) :
    let jobs := rotaryNopadCachedJobs M p n_heads n_tokens
    let writes := rotaryNopadCachedGridWrites M p initial n_heads n_tokens
    (∀ i : Fin jobs.length, jobs[i].Safe bounds initial) ∧
    ∃ final, Nonempty (OrdinaryRun jobs writes initial final) ∧
      (∀ r o, (∀ i : Fin jobs.length, ¬ writes i r o) → final.mem r o = initial.mem r o) ∧
      (∀ tok head d, tok < n_tokens → head < n_heads → head < p.Q_HEAD_NUM → d < p.BLOCK_PAIRS → d < p.HEAD_DIM / 2 →
        final.mem p.q (tok * p.q_token_stride + head * p.q_head_stride + d * p.head_dim_stride) =
          Cell.mk .real (rotaryNopadOpaquePair M p.q p.cos p.sin p.q_token_stride p.q_head_stride p.head_dim_stride
            p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial tok head d).1 ∧
        final.mem p.q (tok * p.q_token_stride + head * p.q_head_stride + (d + p.HEAD_DIM / 2) * p.head_dim_stride) =
          Cell.mk .real (rotaryNopadOpaquePair M p.q p.cos p.sin p.q_token_stride p.q_head_stride p.head_dim_stride
            p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial tok head d).2) ∧
      (∀ tok head d, tok < n_tokens → head < n_heads → head < p.Q_HEAD_NUM → head < p.K_HEAD_NUM →
        d < p.BLOCK_PAIRS → d < p.HEAD_DIM / 2 →
        let loc := rotaryNopadCachedLoc p initial tok
        final.mem p.kv_cache (loc.1 * p.cacheb_stride + head * p.cacheh_stride + loc.2 * p.cachebs_stride + d * p.cached_stride) =
          Cell.mk .real (rotaryNopadOpaquePair M p.k p.cos p.sin p.k_token_stride p.k_head_stride p.head_dim_stride
            p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial tok head d).1 ∧
        final.mem p.kv_cache (loc.1 * p.cacheb_stride + head * p.cacheh_stride + loc.2 * p.cachebs_stride + (d + p.HEAD_DIM / 2) * p.cached_stride) =
          Cell.mk .real (rotaryNopadOpaquePair M p.k p.cos p.sin p.k_token_stride p.k_head_stride p.head_dim_stride
            p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial tok head d).2) := by
  intro jobs writes
  have hlen : jobs.length = (coords2D n_heads n_tokens).length := List.length_map _
  have hper : ∀ i : Fin jobs.length,
      let c := (coords2D n_heads n_tokens)[i.val]'(hlen ▸ i.isLt)
      jobs[i].Safe bounds initial ∧
      ∃ f, jobs[i].run initial = some f ∧
        (∀ r o, ¬ writes i r o → f.mem r o = initial.mem r o) ∧
        (∀ d, c.1 < p.Q_HEAD_NUM → d < p.BLOCK_PAIRS → d < p.HEAD_DIM / 2 →
          f.mem p.q (c.2 * p.q_token_stride + c.1 * p.q_head_stride + d * p.head_dim_stride) =
            Cell.mk .real (rotaryNopadOpaquePair M p.q p.cos p.sin p.q_token_stride p.q_head_stride p.head_dim_stride
              p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial c.2 c.1 d).1 ∧
          f.mem p.q (c.2 * p.q_token_stride + c.1 * p.q_head_stride + (d + p.HEAD_DIM / 2) * p.head_dim_stride) =
            Cell.mk .real (rotaryNopadOpaquePair M p.q p.cos p.sin p.q_token_stride p.q_head_stride p.head_dim_stride
              p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial c.2 c.1 d).2) ∧
        (∀ d, c.1 < p.Q_HEAD_NUM → c.1 < p.K_HEAD_NUM → d < p.BLOCK_PAIRS → d < p.HEAD_DIM / 2 →
          let loc := rotaryNopadCachedLoc p initial c.2
          f.mem p.kv_cache (loc.1 * p.cacheb_stride + c.1 * p.cacheh_stride + loc.2 * p.cachebs_stride + d * p.cached_stride) =
            Cell.mk .real (rotaryNopadOpaquePair M p.k p.cos p.sin p.k_token_stride p.k_head_stride p.head_dim_stride
              p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial c.2 c.1 d).1 ∧
          f.mem p.kv_cache (loc.1 * p.cacheb_stride + c.1 * p.cacheh_stride + loc.2 * p.cachebs_stride + (d + p.HEAD_DIM / 2) * p.cached_stride) =
            Cell.mk .real (rotaryNopadOpaquePair M p.k p.cos p.sin p.k_token_stride p.k_head_stride p.head_dim_stride
              p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial c.2 c.1 d).2) := by
    intro i
    let c := (coords2D n_heads n_tokens)[i.val]'(hlen ▸ i.isLt)
    have hc : c.1 < n_heads ∧ c.2 < n_tokens := mem_coords2D.mp (List.getElem_mem _)
    have hjob : jobs[i] = mkInvocation M (VeriTile.Bench.Repairs.RotaryEmbNopad.Kernels.cachedKernel p)
        (fun a => if a = 0 then c.1 else if a = 1 then c.2 else 0) := List.getElem_map _
    rw [hjob]
    have h1 := rotaryNopadCached_exec_one M bounds p hqkv hbs hds hcds
      ((mkInvocation M (VeriTile.Bench.Repairs.RotaryEmbNopad.Kernels.cachedKernel p)
        (fun a => if a = 0 then c.1 else if a = 1 then c.2 else 0)).initial initial)
      (fun _ => by simp only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide]; omega)
      (fun d hhq hd1 hd2 => by
        simp only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] at hhq ⊢
        exact hQB c.2 c.1 d hc.2 hhq hd1 hd2)
      (fun d hhq hhk hd1 hd2 => by
        simp only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] at hhq hhk ⊢
        exact hKB c.2 c.1 d hc.2 hhq hhk hd1 hd2)
      (fun d _ hd1 hd2 => by simpa only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using hCosB c.2 d hc.2 hd1 hd2)
      (fun d _ hd1 hd2 => by simpa only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using hSinB c.2 d hc.2 hd1 hd2)
      (fun _ => by simpa only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using hCtxB c.2 hc.2)
      (fun _ => by simpa only [mkInvocation_initial_pids, mkInvocation_initial_mem, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using hCtxPos c.2 hc.2)
      (fun _ => by simpa only [mkInvocation_initial_pids, mkInvocation_initial_mem, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using hBTB c.2 hc.2)
      (fun _ => by simpa only [mkInvocation_initial_pids, mkInvocation_initial_mem, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using hBTNonneg c.2 hc.2)
      (fun d hhq hhk hd1 hd2 => by
        simp only [mkInvocation_initial_pids, mkInvocation_initial_mem, ↓reduceIte, show (1 : Nat) ≠ 0 by decide, rotaryNopadCachedLoc] at hhq hhk ⊢
        exact hKVCB c.2 c.1 d hc.2 hhq hhk hd1 hd2)
    refine ⟨h1.1, ?_⟩
    obtain ⟨f, hf, hfr, hrq, hrkv⟩ := h1.2
    refine ⟨f, hf, ?_, ?_, ?_⟩
    · intro r o hnot
      have := hfr r o (by simpa only [mkInvocation_initial_pids, mkInvocation_initial_mem, ↓reduceIte, show (1 : Nat) ≠ 0 by decide, rotaryNopadCachedProgramWrites] using hnot)
      simpa only [mkInvocation_initial_mem] using this
    · intro d hhq hd1 hd2
      simpa only [mkInvocation_initial_pids, mkInvocation_initial_mem, ↓reduceIte, show (1 : Nat) ≠ 0 by decide, rotaryNopadOpaquePair] using
        hrq d (by simpa only [mkInvocation_initial_pids, ↓reduceIte] using hhq) hd1 hd2
    · intro d hhq hhk hd1 hd2
      simpa only [mkInvocation_initial_pids, mkInvocation_initial_mem, ↓reduceIte, show (1 : Nat) ≠ 0 by decide, rotaryNopadOpaquePair, rotaryNopadCachedLoc] using
        hrkv d (by simpa only [mkInvocation_initial_pids, ↓reduceIte] using hhq) (by simpa only [mkInvocation_initial_pids, ↓reduceIte] using hhk) hd1 hd2
  let rows : Fin jobs.length → State α := fun i => Classical.choose (hper i).2
  have hrows_spec : ∀ i : Fin jobs.length,
      let c := (coords2D n_heads n_tokens)[i.val]'(hlen ▸ i.isLt)
      jobs[i].run initial = some (rows i) ∧
        (∀ r o, ¬ writes i r o → (rows i).mem r o = initial.mem r o) ∧
        (∀ d, c.1 < p.Q_HEAD_NUM → d < p.BLOCK_PAIRS → d < p.HEAD_DIM / 2 →
          (rows i).mem p.q (c.2 * p.q_token_stride + c.1 * p.q_head_stride + d * p.head_dim_stride) =
            Cell.mk .real (rotaryNopadOpaquePair M p.q p.cos p.sin p.q_token_stride p.q_head_stride p.head_dim_stride
              p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial c.2 c.1 d).1 ∧
          (rows i).mem p.q (c.2 * p.q_token_stride + c.1 * p.q_head_stride + (d + p.HEAD_DIM / 2) * p.head_dim_stride) =
            Cell.mk .real (rotaryNopadOpaquePair M p.q p.cos p.sin p.q_token_stride p.q_head_stride p.head_dim_stride
              p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial c.2 c.1 d).2) ∧
        (∀ d, c.1 < p.Q_HEAD_NUM → c.1 < p.K_HEAD_NUM → d < p.BLOCK_PAIRS → d < p.HEAD_DIM / 2 →
          let loc := rotaryNopadCachedLoc p initial c.2
          (rows i).mem p.kv_cache (loc.1 * p.cacheb_stride + c.1 * p.cacheh_stride + loc.2 * p.cachebs_stride + d * p.cached_stride) =
            Cell.mk .real (rotaryNopadOpaquePair M p.k p.cos p.sin p.k_token_stride p.k_head_stride p.head_dim_stride
              p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial c.2 c.1 d).1 ∧
          (rows i).mem p.kv_cache (loc.1 * p.cacheb_stride + c.1 * p.cacheh_stride + loc.2 * p.cachebs_stride + (d + p.HEAD_DIM / 2) * p.cached_stride) =
            Cell.mk .real (rotaryNopadOpaquePair M p.k p.cos p.sin p.k_token_stride p.k_head_stride p.head_dim_stride
              p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial c.2 c.1 d).2) :=
    fun i => Classical.choose_spec (hper i).2
  have hdisj : ∀ i j : Fin jobs.length, ∀ r o, writes i r o → writes j r o → i = j := by
    intro i j r o hi hj
    dsimp only [writes, rotaryNopadCachedGridWrites, rotaryNopadCachedProgramWrites] at hi hj
    set c₁ := (coords2D n_heads n_tokens)[i.val]'(hlen ▸ i.isLt)
    set c₂ := (coords2D n_heads n_tokens)[j.val]'(hlen ▸ j.isLt)
    have hc1 : c₁.1 < n_heads ∧ c₁.2 < n_tokens := mem_coords2D.mp (List.getElem_mem _)
    have hc2 : c₂.1 < n_heads ∧ c₂.2 < n_tokens := mem_coords2D.mp (List.getElem_mem _)
    obtain ⟨hhq1, hi⟩ := hi; obtain ⟨hhq2, hj⟩ := hj
    have hc_eq : c₁ = c₂ := by
      rcases hi with ⟨hr1, d1, _, hd1, ho1⟩ | ⟨hr1, hhk1, d1, _, hd1, ho1⟩ <;>
      rcases hj with ⟨hr2, d2, _, hd2, ho2⟩ | ⟨hr2, hhk2, d2, _, hd2, ho2⟩
      · rcases ho1 with ho1 | ho1 <;> rcases ho2 with ho2 | ho2
        · have ⟨ht, hh, _⟩ := halfSplit3_inj (t1 := c₁.2) (t2 := c₂.2) (h1 := c₁.1) (h2 := c₂.1) hds hqh hqt hhq1 hhq2 (by omega : d1 < p.HEAD_DIM) (by omega : d2 < p.HEAD_DIM) (by rw [ho1] at ho2; exact ho2)
          exact Prod.ext hh ht
        · have ⟨ht, hh, _⟩ := halfSplit3_inj (t1 := c₁.2) (t2 := c₂.2) (h1 := c₁.1) (h2 := c₂.1) hds hqh hqt hhq1 hhq2 (by omega : d1 < p.HEAD_DIM) (by omega : d2 + p.HEAD_DIM / 2 < p.HEAD_DIM) (by rw [ho1] at ho2; exact ho2)
          exact Prod.ext hh ht
        · have ⟨ht, hh, _⟩ := halfSplit3_inj (t1 := c₁.2) (t2 := c₂.2) (h1 := c₁.1) (h2 := c₂.1) hds hqh hqt hhq1 hhq2 (by omega : d1 + p.HEAD_DIM / 2 < p.HEAD_DIM) (by omega : d2 < p.HEAD_DIM) (by rw [ho1] at ho2; exact ho2)
          exact Prod.ext hh ht
        · have ⟨ht, hh, _⟩ := halfSplit3_inj (t1 := c₁.2) (t2 := c₂.2) (h1 := c₁.1) (h2 := c₂.1) hds hqh hqt hhq1 hhq2 (by omega : d1 + p.HEAD_DIM / 2 < p.HEAD_DIM) (by omega : d2 + p.HEAD_DIM / 2 < p.HEAD_DIM) (by rw [ho1] at ho2; exact ho2)
          exact Prod.ext hh ht
      · exact absurd (hr1.symm.trans hr2) hqkv
      · exact absurd (hr2.symm.trans hr1) hqkv
      · have hsl1 : (rotaryNopadCachedLoc p initial c₁.2).2 < p.block_size := Nat.mod_lt _ hbs
        have hsl2 : (rotaryNopadCachedLoc p initial c₂.2).2 < p.block_size := Nat.mod_lt _ hbs
        have ⟨hb, hh, hsl⟩ : (rotaryNopadCachedLoc p initial c₁.2).1 = (rotaryNopadCachedLoc p initial c₂.2).1 ∧
            c₁.1 = c₂.1 ∧ (rotaryNopadCachedLoc p initial c₁.2).2 = (rotaryNopadCachedLoc p initial c₂.2).2 := by
          rcases ho1 with ho1 | ho1 <;> rcases ho2 with ho2 | ho2
          · have ⟨a, b, c, _⟩ := pagedCache4_inj (b1 := (rotaryNopadCachedLoc p initial c₁.2).1) (b2 := (rotaryNopadCachedLoc p initial c₂.2).1) (h1 := c₁.1) (h2 := c₂.1) (sl1 := (rotaryNopadCachedLoc p initial c₁.2).2) (sl2 := (rotaryNopadCachedLoc p initial c₂.2).2) hcds hcbs hch hcb hhk1 hhk2 hsl1 hsl2 (by omega : d1 < p.HEAD_DIM) (by omega : d2 < p.HEAD_DIM) (by rw [ho1] at ho2; exact ho2); exact ⟨a, b, c⟩
          · have ⟨a, b, c, _⟩ := pagedCache4_inj (b1 := (rotaryNopadCachedLoc p initial c₁.2).1) (b2 := (rotaryNopadCachedLoc p initial c₂.2).1) (h1 := c₁.1) (h2 := c₂.1) (sl1 := (rotaryNopadCachedLoc p initial c₁.2).2) (sl2 := (rotaryNopadCachedLoc p initial c₂.2).2) hcds hcbs hch hcb hhk1 hhk2 hsl1 hsl2 (by omega : d1 < p.HEAD_DIM) (by omega : d2 + p.HEAD_DIM / 2 < p.HEAD_DIM) (by rw [ho1] at ho2; exact ho2); exact ⟨a, b, c⟩
          · have ⟨a, b, c, _⟩ := pagedCache4_inj (b1 := (rotaryNopadCachedLoc p initial c₁.2).1) (b2 := (rotaryNopadCachedLoc p initial c₂.2).1) (h1 := c₁.1) (h2 := c₂.1) (sl1 := (rotaryNopadCachedLoc p initial c₁.2).2) (sl2 := (rotaryNopadCachedLoc p initial c₂.2).2) hcds hcbs hch hcb hhk1 hhk2 hsl1 hsl2 (by omega : d1 + p.HEAD_DIM / 2 < p.HEAD_DIM) (by omega : d2 < p.HEAD_DIM) (by rw [ho1] at ho2; exact ho2); exact ⟨a, b, c⟩
          · have ⟨a, b, c, _⟩ := pagedCache4_inj (b1 := (rotaryNopadCachedLoc p initial c₁.2).1) (b2 := (rotaryNopadCachedLoc p initial c₂.2).1) (h1 := c₁.1) (h2 := c₂.1) (sl1 := (rotaryNopadCachedLoc p initial c₁.2).2) (sl2 := (rotaryNopadCachedLoc p initial c₂.2).2) hcds hcbs hch hcb hhk1 hhk2 hsl1 hsl2 (by omega : d1 + p.HEAD_DIM / 2 < p.HEAD_DIM) (by omega : d2 + p.HEAD_DIM / 2 < p.HEAD_DIM) (by rw [ho1] at ho2; exact ho2); exact ⟨a, b, c⟩
        exact Prod.ext hh (hLocInj c₁.2 c₂.2 hc1.2 hc2.2 (Prod.ext hb hsl))
    exact Fin.ext ((List.Nodup.getElem_inj_iff (coords2D_nodup n_heads n_tokens)).mp hc_eq)
  let ordRun := OrdinaryRun.of_rows jobs writes initial rows
    (fun i => (hrows_spec i).1) (fun i r o h => (hrows_spec i).2.1 r o h) hdisj
  refine ⟨fun i => (hper i).1, OrdinaryRun.merge writes initial rows, ⟨ordRun⟩, ordRun.frame, ?_, ?_⟩
  · intro tok head d htok hhead hhq hd1 hd2
    obtain ⟨idx, hidx_lt, hidx_eq⟩ := List.mem_iff_getElem.mp (mem_coords2D.mpr ⟨hhead, htok⟩)
    let i : Fin jobs.length := ⟨idx, hlen.symm ▸ hidx_lt⟩
    have hw1 : writes i p.q (tok * p.q_token_stride + head * p.q_head_stride + d * p.head_dim_stride) :=
      ⟨by simp only [i, hidx_eq]; exact hhq, Or.inl ⟨rfl, d, hd1, hd2, Or.inl (by simp only [i, hidx_eq])⟩⟩
    have hw2 : writes i p.q (tok * p.q_token_stride + head * p.q_head_stride + (d + p.HEAD_DIM / 2) * p.head_dim_stride) :=
      ⟨by simp only [i, hidx_eq]; exact hhq, Or.inl ⟨rfl, d, hd1, hd2, Or.inr (by simp only [i, hidx_eq])⟩⟩
    have hrb := (hrows_spec i).2.2.1 d (by simp only [i, hidx_eq]; exact hhq) hd1 hd2
    simp only [i, hidx_eq] at hrb
    exact ⟨(ordRun.readback i p.q _ hw1).trans hrb.1, (ordRun.readback i p.q _ hw2).trans hrb.2⟩
  · intro tok head d htok hhead hhq hhk hd1 hd2
    obtain ⟨idx, hidx_lt, hidx_eq⟩ := List.mem_iff_getElem.mp (mem_coords2D.mpr ⟨hhead, htok⟩)
    let i : Fin jobs.length := ⟨idx, hlen.symm ▸ hidx_lt⟩
    let loc := rotaryNopadCachedLoc p initial tok
    have hw1 : writes i p.kv_cache (loc.1 * p.cacheb_stride + head * p.cacheh_stride + loc.2 * p.cachebs_stride + d * p.cached_stride) :=
      ⟨by simp only [i, hidx_eq]; exact hhq, Or.inr ⟨rfl, by simp only [i, hidx_eq]; exact hhk, d, hd1, hd2, Or.inl (by simp only [i, hidx_eq, loc, rotaryNopadCachedLoc])⟩⟩
    have hw2 : writes i p.kv_cache (loc.1 * p.cacheb_stride + head * p.cacheh_stride + loc.2 * p.cachebs_stride + (d + p.HEAD_DIM / 2) * p.cached_stride) :=
      ⟨by simp only [i, hidx_eq]; exact hhq, Or.inr ⟨rfl, by simp only [i, hidx_eq]; exact hhk, d, hd1, hd2, Or.inr (by simp only [i, hidx_eq, loc, rotaryNopadCachedLoc])⟩⟩
    have hrb := (hrows_spec i).2.2.2 d (by simp only [i, hidx_eq]; exact hhq) (by simp only [i, hidx_eq]; exact hhk) hd1 hd2
    simp only [i, hidx_eq] at hrb
    exact ⟨(ordRun.readback i p.kv_cache _ hw1).trans hrb.1, (ordRun.readback i p.kv_cache _ hw2).trans hrb.2⟩

/-- **Row 8b concrete zero-binder witness (`rotary_emb_nopad.cachedKernel`):**
2 tokens (`context_lengths = [1, 2]`, `BLOCK_TABLES = [0, 0]`), 2 Q heads, 1 K head, `HEAD_DIM = 4`, `block_size = 2`. -/
theorem rotaryNopadCached_witness :
    let lay : VeriTile.Bench.Repairs.RotaryEmbNopad.Kernels.CachedLayout :=
      ⟨"q", "k", "cos", "sin", "kv_cache", "BLOCK_TABLES", "context_lengths",
       8, 4, 4, 4, 1, 2, 1, 2, 1, 8, 8, 4, 1, 1, 1, 2, 2, 2, 1, 4, 2⟩
    let initSt : State Unit := unitState pagedWitnessMem
    let jobs := rotaryNopadCachedJobs unitAlg lay 2 2
    let writes := rotaryNopadCachedGridWrites unitAlg lay initSt 2 2
    (∀ i : Fin jobs.length, jobs[i].Safe (fun _ => 64) initSt) ∧
    ∃ final, Nonempty (OrdinaryRun jobs writes initSt final) ∧
      (∀ r o, (∀ i : Fin jobs.length, ¬ writes i r o) → final.mem r o = initSt.mem r o) := by
  let lay : VeriTile.Bench.Repairs.RotaryEmbNopad.Kernels.CachedLayout :=
    ⟨"q", "k", "cos", "sin", "kv_cache", "BLOCK_TABLES", "context_lengths",
     8, 4, 4, 4, 1, 2, 1, 2, 1, 8, 8, 4, 1, 1, 1, 2, 2, 2, 1, 4, 2⟩
  let initSt : State Unit := unitState pagedWitnessMem
  have h := rotaryNopadCached_structural unitAlg (fun _ => 64) lay 2 2
    (by decide) (by dsimp only [lay]; omega) (by dsimp only [lay]; omega) (by dsimp only [lay]; omega)
    (by dsimp only [lay]; omega) (by dsimp only [lay]; omega) (by dsimp only [lay]; omega)
    (by dsimp only [lay]; omega) (by dsimp only [lay]; omega) (by dsimp only [lay]; omega)
    initSt
    (fun t1 t2 ht1 ht2 hEq => by
      have h2 := congrArg Prod.snd hEq
      simp [rotaryNopadCachedLoc, initSt, unitState, lay, pagedWitnessMem, Cell.read] at h2
      omega)
    (fun tok head d h1 h2 h3 h4 => by dsimp only [lay] at *; omega)
    (fun tok head d h1 h2 h3 h4 h5 => by dsimp only [lay] at *; omega)
    (fun tok d h1 h2 h3 => by dsimp only [lay] at *; omega)
    (fun tok d h1 h2 h3 => by dsimp only [lay] at *; omega)
    (fun tok h1 => by dsimp only [lay] at *; omega)
    (fun tok h1 => by simp [initSt, unitState, lay, pagedWitnessMem, Cell.read])
    (fun tok h1 => by simp [initSt, unitState, lay, pagedWitnessMem, Cell.read]; omega)
    (fun tok h1 => by simp [initSt, unitState, lay, pagedWitnessMem, Cell.read])
    (fun tok head d h1 h2 h3 h4 h5 => by
      simp [rotaryNopadCachedLoc, initSt, unitState, lay, pagedWitnessMem, Cell.read] at *
      omega)
  exact ⟨h.1, let ⟨final, hrun, hfr, _, _⟩ := h.2; ⟨final, hrun, hfr⟩⟩


/-! ## Section 8: Row 2 (`fused_rotary_embedding`) — `FusedRotaryEmbeddingTileChecked.Source.sourceKernel` -/

/-- Five-level vLLM split-x K-cache stride injectivity:
`b * sb + h * sh + sl * ssl + (d / x) * ssplit + (d % x) * sd`. -/
private theorem kCacheSplit5_inj {b1 b2 h1 h2 sl1 sl2 d1 d2 sb sh ssplit ssl sd x headBound numSplits blkSize : Nat}
    (hx : 0 < x) (hsd : 0 < sd)
    (hssl : x * sd ≤ ssl) (hssplit : blkSize * ssl ≤ ssplit)
    (hsh : numSplits * ssplit ≤ sh) (hsb : headBound * sh ≤ sb)
    (hh1 : h1 < headBound) (hh2 : h2 < headBound)
    (hsl1 : sl1 < blkSize) (hsl2 : sl2 < blkSize)
    (hd1 : d1 / x < numSplits) (hd2 : d2 / x < numSplits)
    (heq : b1 * sb + h1 * sh + sl1 * ssl + (d1 / x) * ssplit + (d1 % x) * sd =
           b2 * sb + h2 * sh + sl2 * ssl + (d2 / x) * ssplit + (d2 % x) * sd) :
    b1 = b2 ∧ h1 = h2 ∧ sl1 = sl2 ∧ d1 = d2 := by
  have h1m : (d1 % x) * sd < ssl := Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right (Nat.mod_lt d1 hx) hsd) hssl
  have h2m : (d2 % x) * sd < ssl := Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right (Nat.mod_lt d2 hx) hsd) hssl
  have h1sl : sl1 * ssl + (d1 % x) * sd < ssplit := linear2_lt hsl1 h1m hssplit
  have h2sl : sl2 * ssl + (d2 % x) * sd < ssplit := linear2_lt hsl2 h2m hssplit
  have h1sp : (d1 / x) * ssplit + (sl1 * ssl + (d1 % x) * sd) < sh := linear2_lt hd1 h1sl hsh
  have h2sp : (d2 / x) * ssplit + (sl2 * ssl + (d2 % x) * sd) < sh := linear2_lt hd2 h2sl hsh
  have h1h : h1 * sh + ((d1 / x) * ssplit + (sl1 * ssl + (d1 % x) * sd)) < sb := linear2_lt hh1 h1sp hsb
  have h2h : h2 * sh + ((d2 / x) * ssplit + (sl2 * ssl + (d2 % x) * sd)) < sb := linear2_lt hh2 h2sp hsb
  have ⟨hb, r1⟩ := stride2_inj h1h h2h
    (by omega : b1 * sb + (h1 * sh + ((d1 / x) * ssplit + (sl1 * ssl + (d1 % x) * sd))) =
                b2 * sb + (h2 * sh + ((d2 / x) * ssplit + (sl2 * ssl + (d2 % x) * sd))))
  have ⟨hh, r2⟩ := stride2_inj h1sp h2sp r1
  have ⟨hsp, r3⟩ := stride2_inj h1sl h2sl r2
  have ⟨hsl, hmd⟩ := stride2_inj h1m h2m r3
  have hmod : d1 % x = d2 % x := Nat.mul_right_cancel hsd hmd
  have hd : d1 = d2 := by
    have e1 := Nat.div_add_mod d1 x
    have e2 := Nat.div_add_mod d2 x
    rw [hsp, hmod] at e1; omega
  exact ⟨hb, hh, hsl, hd⟩

/-- Opaque output pair for `fused_rotary_embedding` (`q` or `k` at `(tok, head, d)`). -/
def fusedRopeOpaquePair {α : Type} [Inhabited α] (M : Algebra α)
    (R : RegionName) (tok_stride head_stride dim_stride cos_tok_stride cos_stride sin_tok_stride sin_stride half_dim : Nat)
    (s : State α) (tok head d : Nat) : α × α :=
  let r0 := M.fp32Load ((s.mem R (tok * tok_stride + head * head_stride + d * dim_stride)).read .real)
  let r1 := M.fp32Load ((s.mem R (tok * tok_stride + head * head_stride + (d + half_dim) * dim_stride)).read .real)
  let cv := M.fp32Load ((s.mem "cos" (tok * cos_tok_stride + d * cos_stride)).read .real)
  let sv := M.fp32Load ((s.mem "sin" (tok * sin_tok_stride + d * sin_stride)).read .real)
  (M.binary (some .fp32) .real .sub (M.binary (some .fp32) .real .mul r0 cv) (M.binary (some .fp32) .real .mul r1 sv),
   M.binary (some .fp32) .real .add (M.binary (some .fp32) .real .mul r0 sv) (M.binary (some .fp32) .real .mul r1 cv))

/-- Helper computing `(past_kv_seq_len, block_id, slot)` for a token in `fused_rotary_embedding`. -/
def fusedRopeCacheLoc {α : Type} [Inhabited α]
    (p : VeriTile.Bench.Repairs.FusedRotaryEmbeddingTileChecked.Source.Parameters)
    (s : State α) (tok : Nat) : Nat × Nat :=
  let past := ((s.mem "context_lengths" (tok * p.length_stride)).read .int - 1).toNat
  let blkId := ((s.mem "BLOCK_TABLES" (tok * p.bts_stride + (past / p.block_size) * p.btb_stride)).read .int).toNat
  (blkId, past % p.block_size)

/-- Per-program write footprint for `fused_rotary_embedding` at 2D pid `(head, tok)`. -/
def fusedRopeProgramWrites {α : Type} [Inhabited α]
    (p : VeriTile.Bench.Repairs.FusedRotaryEmbeddingTileChecked.Source.Parameters)
    (initial : State α) (head tok : Nat) (r : RegionName) (o : Nat) : Prop :=
  (r = "q" ∧ ∃ d, d < p.BLOCK_HALF ∧ d < p.HEAD_DIM / 2 ∧
    (o = tok * p.q_token_stride + head * p.q_head_stride + d * p.q_dim_stride ∨
     o = tok * p.q_token_stride + head * p.q_head_stride + (d + p.HEAD_DIM / 2) * p.q_dim_stride)) ∨
  (head % p.KV_GROUP_NUM = 0 ∧
    let loc := fusedRopeCacheLoc p initial tok
    let kh := head / p.KV_GROUP_NUM
    (r = "k_cache" ∧ ∃ d, d < p.BLOCK_HALF ∧ d < p.HEAD_DIM / 2 ∧
      (o = loc.1 * p.kcb_stride + kh * p.kch_stride + loc.2 * p.kcs_stride +
            (d / p.x) * p.kcsplit_x_stride + (d % p.x) * p.kcd_stride ∨
       o = loc.1 * p.kcb_stride + kh * p.kch_stride + loc.2 * p.kcs_stride +
            ((d + p.HEAD_DIM / 2) / p.x) * p.kcsplit_x_stride + ((d + p.HEAD_DIM / 2) % p.x) * p.kcd_stride)) ∨
    (r = "v_cache" ∧ ∃ d, d < p.BLOCK_DIM ∧ d < p.HEAD_DIM ∧
      o = loc.1 * p.vcb_stride + kh * p.vch_stride + loc.2 * p.vcs_stride + d * p.vcd_stride))

private theorem fusedRope_exec_one {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat)
    (p : VeriTile.Bench.Repairs.FusedRotaryEmbeddingTileChecked.Source.Parameters)
    (hx : 0 < p.x) (hbs : 0 < p.block_size) (hkvg : 0 < p.KV_GROUP_NUM)
    (hqd : 0 < p.q_dim_stride) (hkcd : 0 < p.kcd_stride) (hvcd : 0 < p.vcd_stride)
    (hkcs : p.x * p.kcd_stride ≤ p.kcs_stride)
    (hkcsplit : p.block_size * p.kcs_stride ≤ p.kcsplit_x_stride)
    (s : State α)
    (hQB : ∀ d, d < p.BLOCK_HALF → d < p.HEAD_DIM / 2 →
      s.pids 1 * p.q_token_stride + s.pids 0 * p.q_head_stride + (d + p.HEAD_DIM / 2) * p.q_dim_stride < bounds "q")
    (hCosB : ∀ d, d < p.BLOCK_HALF → d < p.HEAD_DIM / 2 →
      s.pids 1 * p.cos_token_stride + d * p.cos_stride < bounds "cos")
    (hSinB : ∀ d, d < p.BLOCK_HALF → d < p.HEAD_DIM / 2 →
      s.pids 1 * p.sin_token_stride + d * p.sin_stride < bounds "sin")
    (hKB : ∀ d, s.pids 0 % p.KV_GROUP_NUM = 0 → d < p.BLOCK_HALF → d < p.HEAD_DIM / 2 →
      s.pids 1 * p.k_token_stride + (s.pids 0 / p.KV_GROUP_NUM) * p.k_head_stride + (d + p.HEAD_DIM / 2) * p.k_dim_stride < bounds "k")
    (hVB : ∀ d, s.pids 0 % p.KV_GROUP_NUM = 0 → d < p.BLOCK_DIM → d < p.HEAD_DIM →
      s.pids 1 * p.v_token_stride + (s.pids 0 / p.KV_GROUP_NUM) * p.v_head_stride + d * p.v_dim_stride < bounds "v")
    (hCtxB : s.pids 0 % p.KV_GROUP_NUM = 0 → s.pids 1 * p.length_stride < bounds "context_lengths")
    (hCtxPos : s.pids 0 % p.KV_GROUP_NUM = 0 → 1 ≤ (s.mem "context_lengths" (s.pids 1 * p.length_stride)).read .int)
    (hBTB : s.pids 0 % p.KV_GROUP_NUM = 0 →
      let past := ((s.mem "context_lengths" (s.pids 1 * p.length_stride)).read .int - 1).toNat
      s.pids 1 * p.bts_stride + (past / p.block_size) * p.btb_stride < bounds "BLOCK_TABLES")
    (hBTNonneg : s.pids 0 % p.KV_GROUP_NUM = 0 →
      let past := ((s.mem "context_lengths" (s.pids 1 * p.length_stride)).read .int - 1).toNat
      0 ≤ (s.mem "BLOCK_TABLES" (s.pids 1 * p.bts_stride + (past / p.block_size) * p.btb_stride)).read .int)
    (hKCB : ∀ d, s.pids 0 % p.KV_GROUP_NUM = 0 → d < p.BLOCK_HALF → d < p.HEAD_DIM / 2 →
      let loc := fusedRopeCacheLoc p s (s.pids 1)
      let kh := s.pids 0 / p.KV_GROUP_NUM
      loc.1 * p.kcb_stride + kh * p.kch_stride + loc.2 * p.kcs_stride +
        (d / p.x) * p.kcsplit_x_stride + (d % p.x) * p.kcd_stride < bounds "k_cache" ∧
      loc.1 * p.kcb_stride + kh * p.kch_stride + loc.2 * p.kcs_stride +
        ((d + p.HEAD_DIM / 2) / p.x) * p.kcsplit_x_stride + ((d + p.HEAD_DIM / 2) % p.x) * p.kcd_stride < bounds "k_cache")
    (hVCB : ∀ d, s.pids 0 % p.KV_GROUP_NUM = 0 → d < p.BLOCK_DIM → d < p.HEAD_DIM →
      let loc := fusedRopeCacheLoc p s (s.pids 1)
      let kh := s.pids 0 / p.KV_GROUP_NUM
      loc.1 * p.vcb_stride + kh * p.vch_stride + loc.2 * p.vcs_stride + d * p.vcd_stride < bounds "v_cache") :
    let k := VeriTile.Bench.Repairs.FusedRotaryEmbeddingTileChecked.Source.sourceKernel p
    TraceSafe M bounds k s ∧
    ∃ f, exec M k s = some f ∧
      (∀ r o, ¬ fusedRopeProgramWrites p s (s.pids 0) (s.pids 1) r o → f.mem r o = s.mem r o) ∧
      (∀ d, d < p.BLOCK_HALF → d < p.HEAD_DIM / 2 →
        f.mem "q" (s.pids 1 * p.q_token_stride + s.pids 0 * p.q_head_stride + d * p.q_dim_stride) =
          Cell.mk .real (fusedRopeOpaquePair M "q" p.q_token_stride p.q_head_stride p.q_dim_stride
            p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) s (s.pids 1) (s.pids 0) d).1 ∧
        f.mem "q" (s.pids 1 * p.q_token_stride + s.pids 0 * p.q_head_stride + (d + p.HEAD_DIM / 2) * p.q_dim_stride) =
          Cell.mk .real (fusedRopeOpaquePair M "q" p.q_token_stride p.q_head_stride p.q_dim_stride
            p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) s (s.pids 1) (s.pids 0) d).2) ∧
      (s.pids 0 % p.KV_GROUP_NUM = 0 →
        let loc := fusedRopeCacheLoc p s (s.pids 1)
        let kh := s.pids 0 / p.KV_GROUP_NUM
        (∀ d, d < p.BLOCK_HALF → d < p.HEAD_DIM / 2 →
          f.mem "k_cache" (loc.1 * p.kcb_stride + kh * p.kch_stride + loc.2 * p.kcs_stride +
            (d / p.x) * p.kcsplit_x_stride + (d % p.x) * p.kcd_stride) =
            Cell.mk .real (fusedRopeOpaquePair M "k" p.k_token_stride p.k_head_stride p.k_dim_stride
              p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) s (s.pids 1) kh d).1 ∧
          f.mem "k_cache" (loc.1 * p.kcb_stride + kh * p.kch_stride + loc.2 * p.kcs_stride +
            ((d + p.HEAD_DIM / 2) / p.x) * p.kcsplit_x_stride + ((d + p.HEAD_DIM / 2) % p.x) * p.kcd_stride) =
            Cell.mk .real (fusedRopeOpaquePair M "k" p.k_token_stride p.k_head_stride p.k_dim_stride
              p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) s (s.pids 1) kh d).2) ∧
        (∀ d, d < p.BLOCK_DIM → d < p.HEAD_DIM →
          f.mem "v_cache" (loc.1 * p.vcb_stride + kh * p.vch_stride + loc.2 * p.vcs_stride + d * p.vcd_stride) =
            Cell.mk .real (M.fp32Load ((s.mem "v" (s.pids 1 * p.v_token_stride + kh * p.v_head_stride + d * p.v_dim_stride)).read .real)))) := by
  dsimp only [VeriTile.Bench.Repairs.FusedRotaryEmbeddingTileChecked.Source.sourceKernel, TraceSafe, exec]
  -- 0..5: cur_head_idx, cur_token_idx, dim_range, dim_range0, dim_range1, pair_mask
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, safeOp_castNatToInt, Safety.safeOp]
  · simp only [evalExpr, evalOp, Bind.bind, Option.bind, Option.bind_some, Pure.pure]; rfl
  intro v_hi hv_hi
  have hv_hi' : v_hi PUnit.unit = (s.pids 0 : Int) := by rw [hv_hi]; rfl
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, safeOp_castNatToInt, Safety.safeOp]
  · simp only [evalExpr, evalOp, State.setReg_pids, Bind.bind, Option.bind, Option.bind_some, Pure.pure]; rfl
  intro v_ti hv_ti
  have hv_ti' : v_ti PUnit.unit = (s.pids 1 : Int) := by rw [hv_ti]; rfl
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, safeOp_castNatToInt, safeOp_arange]
  · simp only [evalExpr, evalOp, Bind.bind, Option.bind, Option.bind_some, Pure.pure]; rfl
  intro v_dr hv_dr
  have hv_dr' : ∀ i : TileIndex [p.BLOCK_DIM], v_dr i = (i.1.val : Int) := fun ⟨_, _⟩ => by rw [hv_dr]; rfl
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, safeOp_castNatToInt, safeOp_arange]
  · simp only [evalExpr, evalOp, Bind.bind, Option.bind, Option.bind_some, Pure.pure]; rfl
  intro v_d0 hv_d0
  have hv_d0' : ∀ i : TileIndex [p.BLOCK_HALF], v_d0 i = (i.1.val : Int) := fun ⟨_, _⟩ => by rw [hv_d0]; rfl
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, and_self]
  · simp only [evalExpr, evalOp, State.setReg_same, bop, numeric, integralFloorDiv,
      Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Option.bind_some, Pure.pure]; rfl
  intro v_d1 hv_d1
  have hv_d1' : ∀ i : TileIndex [p.BLOCK_HALF], v_d1 i = ((i.1.val + p.HEAD_DIM / 2 : Nat) : Int) := by
    intro ⟨d, _⟩; rw [hv_d1]
    simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_d0', Int.ofNat_eq_natCast]; push_cast; ring
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, and_self]
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numericLt, integralFloorDiv,
      Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Option.bind_some, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_pm hv_pm
  have hv_pm' : ∀ i : TileIndex [p.BLOCK_HALF], v_pm i = decide (i.1.val < p.HEAD_DIM / 2) := by
    intro ⟨d, _⟩; rw [hv_pm]
    simp only [bop, numericLt, Broadcast.leftIndex, Broadcast.rightIndex, hv_d0', Int.ofNat_eq_natCast, Int.ofNat_lt]
  -- 6..8: off_q, off_q0, off_q1
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric, Broadcast.nil,
      Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_oq hv_oq
  have hv_oq' : v_oq PUnit.unit = ((s.pids 1 * p.q_token_stride + s.pids 0 * p.q_head_stride : Nat) : Int) := by
    rw [hv_oq]; simp only [bop, Broadcast.nil, hv_ti', hv_hi']; push_cast; ring
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
      Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Option.bind_some, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_oq0 hv_oq0
  have hv_oq0' : ∀ i : TileIndex [p.BLOCK_HALF],
      (v_oq0 i).toNat = s.pids 1 * p.q_token_stride + s.pids 0 * p.q_head_stride + i.1.val * p.q_dim_stride := by
    intro ⟨d, _⟩; rw [hv_oq0]
    simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_oq', hv_d0']
    have : (((s.pids 1 * p.q_token_stride + s.pids 0 * p.q_head_stride : Nat) : Int) + (d.val : Int) * (p.q_dim_stride : Int)) =
           (((s.pids 1 * p.q_token_stride + s.pids 0 * p.q_head_stride + d.val * p.q_dim_stride : Nat) : Int)) := by push_cast; ring
    exact congrArg Int.toNat this
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
      Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Option.bind_some, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_oq1 hv_oq1
  have hv_oq1' : ∀ i : TileIndex [p.BLOCK_HALF],
      (v_oq1 i).toNat = s.pids 1 * p.q_token_stride + s.pids 0 * p.q_head_stride + (i.1.val + p.HEAD_DIM / 2) * p.q_dim_stride := by
    intro ⟨d, _⟩; rw [hv_oq1]
    simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_oq', hv_d1']
    have : (((s.pids 1 * p.q_token_stride + s.pids 0 * p.q_head_stride : Nat) : Int) + ((d.val + p.HEAD_DIM / 2 : Nat) : Int) * (p.q_dim_stride : Int)) =
           (((s.pids 1 * p.q_token_stride + s.pids 0 * p.q_head_stride + (d.val + p.HEAD_DIM / 2) * p.q_dim_stride : Nat) : Int)) := by push_cast; ring
    exact congrArg Int.toNat this
  -- 9, 10: loaded_q0, loaded_q1
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeCompute]
    refine safeOp_load_region_maskOther M (some .fp32) bounds _
      (by rw [safeOp_castIntToNat]; exact safeOp_ref ..) (safeOp_ref ..)
      (by rw [safeOp_broadcast]; exact safeOp_const ..)
      (offsets := fun i => (v_oq0 i).toNat) (active := v_pm)
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]) ?_
    intro ⟨d, _⟩ hi; rw [hv_pm', decide_eq_true_eq] at hi
    dsimp only; rw [hv_oq0']; dsimp only; have hb := hQB d.val d.isLt hi
    have hle : d.val * p.q_dim_stride ≤ (d.val + p.HEAD_DIM / 2) * p.q_dim_stride := Nat.mul_le_mul_right _ (by omega)
    change _ < bounds "q"; omega
  · exact evalExpr_compute_load_fp32_region_maskOther M
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
  intro v_lq0 hv_lq0
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeCompute]
    refine safeOp_load_region_maskOther M (some .fp32) bounds _
      (by rw [safeOp_castIntToNat]; exact safeOp_ref ..) (safeOp_ref ..)
      (by rw [safeOp_broadcast]; exact safeOp_const ..)
      (offsets := fun i => (v_oq1 i).toNat) (active := v_pm)
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]) ?_
    intro ⟨d, _⟩ hi; rw [hv_pm', decide_eq_true_eq] at hi
    dsimp only; rw [hv_oq1']; dsimp only; exact hQB d.val d.isLt hi
  · exact evalExpr_compute_load_fp32_region_maskOther M
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
  intro v_lq1 hv_lq1
  -- 11..14: off_cos, off_sin, loaded_cos, loaded_sin
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
      Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Option.bind_some, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_ocos hv_ocos
  have hv_ocos' : ∀ i : TileIndex [p.BLOCK_HALF],
      (v_ocos i).toNat = s.pids 1 * p.cos_token_stride + i.1.val * p.cos_stride := by
    intro ⟨d, _⟩; rw [hv_ocos]
    simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_ti', hv_d0']
    exact int_nat2_toNat _ _ _ _
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
      Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Option.bind_some, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_osin hv_osin
  have hv_osin' : ∀ i : TileIndex [p.BLOCK_HALF],
      (v_osin i).toNat = s.pids 1 * p.sin_token_stride + i.1.val * p.sin_stride := by
    intro ⟨d, _⟩; rw [hv_osin]
    simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_ti', hv_d0']
    exact int_nat2_toNat _ _ _ _
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeCompute]
    refine safeOp_load_region_maskOther M (some .fp32) bounds _
      (by rw [safeOp_castIntToNat]; exact safeOp_ref ..) (safeOp_ref ..)
      (by rw [safeOp_broadcast]; exact safeOp_const ..)
      (offsets := fun i => (v_ocos i).toNat) (active := v_pm)
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]) ?_
    intro ⟨d, _⟩ hi; rw [hv_pm', decide_eq_true_eq] at hi
    dsimp only; rw [hv_ocos']; dsimp only; exact hCosB d.val d.isLt hi
  · exact evalExpr_compute_load_fp32_region_maskOther M
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
  intro v_lcos hv_lcos
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeCompute]
    refine safeOp_load_region_maskOther M (some .fp32) bounds _
      (by rw [safeOp_castIntToNat]; exact safeOp_ref ..) (safeOp_ref ..)
      (by rw [safeOp_broadcast]; exact safeOp_const ..)
      (offsets := fun i => (v_osin i).toNat) (active := v_pm)
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]) ?_
    intro ⟨d, _⟩ hi; rw [hv_pm', decide_eq_true_eq] at hi
    dsimp only; rw [hv_osin']; dsimp only; exact hSinB d.val d.isLt hi
  · exact evalExpr_compute_load_fp32_region_maskOther M
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
  intro v_lsin hv_lsin
  -- 15, 16: out_q0, out_q1
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeCompute, Safety.safeOp]; exact ⟨⟨safeOp_ref .., safeOp_ref ..⟩, ⟨safeOp_ref .., safeOp_ref ..⟩⟩
  · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, State.setReg_same, State.setReg_ne_name,
      bop, numeric, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_oq_out0 hv_oq_out0
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeCompute, Safety.safeOp]; exact ⟨⟨safeOp_ref .., safeOp_ref ..⟩, ⟨safeOp_ref .., safeOp_ref ..⟩⟩
  · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, State.setReg_same, State.setReg_ne_name,
      bop, numeric, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_oq_out1 hv_oq_out1
  -- 17, 18: store q0, q1
  apply both_run_cons_store_abs M bounds
  · refine stepSafe_store_region_mask M bounds _ (by rw [safeOp_castIntToNat]; exact safeOp_ref ..)
      (by simp only [Safety.safeExpr, Safety.safeCompute]; exact safeOp_ref ..) (safeOp_ref ..)
      (offsets := fun i => (v_oq0 i).toNat) (active := v_pm)
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]) ?_
    intro ⟨d, _⟩ hi; rw [hv_pm', decide_eq_true_eq] at hi
    dsimp only; rw [hv_oq0']; dsimp only; have hb := hQB d.val d.isLt hi
    have hle : d.val * p.q_dim_stride ≤ (d.val + p.HEAD_DIM / 2) * p.q_dim_stride := Nat.mul_le_mul_right _ (by omega)
    change _ < bounds "q"; omega
  · exact step_store_region_mask_eq M
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (by simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
  intro s1 m1 hm1 hs1m hs1r _ _ _
  apply both_run_cons_store_abs M bounds
  · refine stepSafe_store_region_mask M bounds _ (by rw [safeOp_castIntToNat]; exact safeOp_ref ..)
      (by simp only [Safety.safeExpr, Safety.safeCompute]; exact safeOp_ref ..) (safeOp_ref ..)
      (offsets := fun i => (v_oq1 i).toNat) (active := v_pm)
      (by simp only [evalOp, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
      (by simp only [evalOp, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]) ?_
    intro ⟨d, _⟩ hi; rw [hv_pm', decide_eq_true_eq] at hi
    dsimp only; rw [hv_oq1']; dsimp only; exact hQB d.val d.isLt hi
  · exact step_store_region_mask_eq M
      (by simp only [evalOp, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (by simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, hs1r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (by simp only [evalOp, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
  intro s2 m2 hm2 hs2m hs2r _ _ _
  simp only [State.setReg_mem] at hm1
  simp only [hs1m] at hm2
  have hm2_frame : ∀ (r : RegionName) (o : Nat),
      ¬ (r = ("q" : RegionName) ∧ ∃ d, d < p.BLOCK_HALF ∧ d < p.HEAD_DIM / 2 ∧
        (o = s.pids 1 * p.q_token_stride + s.pids 0 * p.q_head_stride + d * p.q_dim_stride ∨
         o = s.pids 1 * p.q_token_stride + s.pids 0 * p.q_head_stride + (d + p.HEAD_DIM / 2) * p.q_dim_stride)) →
      m2 r o = s.mem r o := by
    intro r o hnot
    have h2 : m2 r o = m1 r o := by
      rw [hm2]; apply memFold_frame; intro ⟨d, _⟩ _ ha; rw [hv_pm', decide_eq_true_eq] at ha
      by_contra hc; push Not at hc; apply hnot; exact ⟨hc.1, d.val, d.isLt, ha, Or.inr (by rw [hc.2, hv_oq1'])⟩
    have h1 : m1 r o = s.mem r o := by
      rw [hm1]; apply memFold_frame; intro ⟨d, _⟩ _ ha; rw [hv_pm', decide_eq_true_eq] at ha
      by_contra hc; push Not at hc; apply hnot; exact ⟨hc.1, d.val, d.isLt, ha, Or.inl (by rw [hc.2, hv_oq0'])⟩
    exact h2.trans h1
  have hm2_neQ : ∀ (r : RegionName) (o : Nat), r ≠ ("q" : RegionName) → m2 r o = s.mem r o :=
    fun r o hne => hm2_frame r o (fun h => hne h.1)
  have hm2_qrb : ∀ d, d < p.BLOCK_HALF → d < p.HEAD_DIM / 2 →
      m2 "q" (s.pids 1 * p.q_token_stride + s.pids 0 * p.q_head_stride + d * p.q_dim_stride) =
        Cell.mk .real (fusedRopeOpaquePair M "q" p.q_token_stride p.q_head_stride p.q_dim_stride
          p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) s (s.pids 1) (s.pids 0) d).1 ∧
      m2 "q" (s.pids 1 * p.q_token_stride + s.pids 0 * p.q_head_stride + (d + p.HEAD_DIM / 2) * p.q_dim_stride) =
        Cell.mk .real (fusedRopeOpaquePair M "q" p.q_token_stride p.q_head_stride p.q_dim_stride
          p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) s (s.pids 1) (s.pids 0) d).2 := by
    intro d hd1 hd2
    let idx : TileIndex [p.BLOCK_HALF] := (⟨d, hd1⟩, PUnit.unit)
    have haq : v_pm idx = Bool.true := by rw [hv_pm']; exact decide_eq_true hd2
    have hrb1 : m1 "q" (s.pids 1 * p.q_token_stride + s.pids 0 * p.q_head_stride + d * p.q_dim_stride) =
        Cell.mk .real (v_oq_out0 idx) := by
      have h1 := memFold_readback_tile v_pm (fun i => ("q", (v_oq0 i).toNat)) (fun i => Cell.mk .real (v_oq_out0 i)) s.mem idx haq (by
        intro ⟨d', _⟩ _ hEq
        have hEq2 := congrArg Prod.snd hEq; dsimp only at hEq2; rw [hv_oq0', hv_oq0'] at hEq2
        have : d'.val * p.q_dim_stride = d * p.q_dim_stride := by simpa [idx] using Nat.add_left_cancel hEq2
        exact Prod.ext (Fin.ext (by dsimp only [idx]; exact Nat.mul_right_cancel hqd this)) rfl)
      dsimp only at h1; rw [hv_oq0'] at h1; rw [hm1]; exact h1
    have hrb2 : m2 "q" (s.pids 1 * p.q_token_stride + s.pids 0 * p.q_head_stride + (d + p.HEAD_DIM / 2) * p.q_dim_stride) =
        Cell.mk .real (v_oq_out1 idx) := by
      have h2 := memFold_readback_tile v_pm (fun i => ("q", (v_oq1 i).toNat)) (fun i => Cell.mk .real (v_oq_out1 i)) m1 idx haq (by
        intro ⟨d', _⟩ _ hEq
        have hEq2 := congrArg Prod.snd hEq; dsimp only [idx] at hEq2; rw [hv_oq1', hv_oq1'] at hEq2; dsimp only at hEq2
        have : (d'.val + p.HEAD_DIM / 2) * p.q_dim_stride = (d + p.HEAD_DIM / 2) * p.q_dim_stride := Nat.add_left_cancel hEq2
        have := Nat.mul_right_cancel hqd this
        exact Prod.ext (Fin.ext (by dsimp only [idx]; omega)) rfl)
      dsimp only at h2; rw [hv_oq1'] at h2; rw [hm2]; exact h2
    have h21 : m2 "q" (s.pids 1 * p.q_token_stride + s.pids 0 * p.q_head_stride + d * p.q_dim_stride) =
        m1 "q" (s.pids 1 * p.q_token_stride + s.pids 0 * p.q_head_stride + d * p.q_dim_stride) := by
      rw [hm2]; apply memFold_frame; intro ⟨d', _⟩ _ haj; rw [hv_pm', decide_eq_true_eq] at haj
      right; dsimp only; rw [hv_oq1']; dsimp only; intro hEq
      have : d * p.q_dim_stride = (d'.val + p.HEAD_DIM / 2) * p.q_dim_stride := Nat.add_left_cancel hEq
      have := Nat.mul_right_cancel hqd this; omega
    constructor
    · rw [h21, hrb1]; congr 1
      simp only [fusedRopeOpaquePair, hv_oq_out0, hv_lq0, hv_lq1, hv_lcos, hv_lsin,
        bop, Broadcast.leftIndex_consSame, Broadcast.leftIndex_nil, Broadcast.rightIndex_consSame, Broadcast.rightIndex_nil, hv_pm', idx, hd2, decide_true, ↓reduceIte,
        State.setReg_mem, hv_oq0', hv_oq1', hv_ocos', hv_osin']
    · rw [hrb2]; congr 1
      simp only [fusedRopeOpaquePair, hv_oq_out1, hv_lq0, hv_lq1, hv_lcos, hv_lsin,
        bop, Broadcast.leftIndex_consSame, Broadcast.leftIndex_nil, Broadcast.rightIndex_consSame, Broadcast.rightIndex_nil, hv_pm', idx, hd2, decide_true, ↓reduceIte,
        State.setReg_mem, hv_oq0', hv_oq1', hv_ocos', hv_osin']
  -- 19: handle_kv
  have hkvgNe : (p.KV_GROUP_NUM : Int) ≠ 0 := by omega
  have hbsNe : (p.block_size : Int) ≠ 0 := by omega
  have hxNe : (p.x : Int) ≠ 0 := by omega
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, and_self]
  · dsimp only [evalExpr]
    exact evalOp_eq_int_of_eq M none Broadcast.nil _ _ _
      (eval_truncMod_of_eq M none Broadcast.nil (.ref .int [] "cur_head_idx")
        (.intRequire (.ne .int Broadcast.nil (.castNatToInt (.constNat p.KV_GROUP_NUM)) (.constInt 0))
          (.castNatToInt (.constNat p.KV_GROUP_NUM))) _
        v_hi (fun _ => Int.ofNat p.KV_GROUP_NUM)
        (by simp only [evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [evalOp, bop, numericEq, TileShape.allIndices, List.all_cons, List.all_nil,
          Int.ofNat_eq_natCast, hkvgNe, decide_false, Bool.not_false, Bool.and_true, ↓reduceIte,
          Bind.bind, Option.bind, Pure.pure]))
      (vr := fun _ => (0 : Int)) (by simp only [evalOp])
  intro v_hkv hv_hkv
  have hv_hkv' : v_hkv PUnit.unit = decide (s.pids 0 % p.KV_GROUP_NUM = 0) := by
    rw [hv_hkv]; simp only [bop, Broadcast.nil, hv_hi', Int.ofNat_eq_natCast]
    rw [(Int.ofNat_tmod (s.pids 0) p.KV_GROUP_NUM).symm]; simp only [Int.natCast_eq_zero]
  -- 20: if handle_kv
  apply both_run_cons_ifThen M bounds (c := decide (s.pids 0 % p.KV_GROUP_NUM = 0))
  · simp only [Safety.safeOp]
  · simp only [evalOp, State.setReg_same]; congr 1; funext u; cases u; exact hv_hkv'
  by_cases hmod0 : s.pids 0 % p.KV_GROUP_NUM = 0
  · simp only [hmod0, decide_true, ↓reduceIte]
    -- T.0: cur_k_head_idx
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, and_self]
    · dsimp only [evalExpr]
      exact eval_truncDiv_of_eq M none Broadcast.nil (.ref .int [] "cur_head_idx")
        (.intRequire (.ne .int Broadcast.nil (.castNatToInt (.constNat p.KV_GROUP_NUM)) (.constInt 0))
          (.castNatToInt (.constNat p.KV_GROUP_NUM))) _
        v_hi (fun _ => Int.ofNat p.KV_GROUP_NUM)
        (by simp only [evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [evalOp, bop, numericEq, TileShape.allIndices, List.all_cons, List.all_nil,
          Int.ofNat_eq_natCast, hkvgNe, decide_false, Bool.not_false, Bool.and_true, ↓reduceIte,
          Bind.bind, Option.bind, Pure.pure])
    intro v_khi hv_khi
    have hv_khi' : v_khi PUnit.unit = ((s.pids 0 / p.KV_GROUP_NUM : Nat) : Int) := by
      rw [hv_khi]; simp only [bop, Broadcast.nil, hv_hi', Int.ofNat_eq_natCast]
      exact (Int.ofNat_tdiv (s.pids 0) p.KV_GROUP_NUM).symm
    -- T.1..T.3: off_k, off_k0, off_k1
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
    · simp only [evalExpr, evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, bop, numeric, Broadcast.nil,
        Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_ok hv_ok
    have hv_ok' : v_ok PUnit.unit = ((s.pids 1 * p.k_token_stride + (s.pids 0 / p.KV_GROUP_NUM) * p.k_head_stride : Nat) : Int) := by
      rw [hv_ok]; simp only [bop, Broadcast.nil, hv_ti', hv_khi']; push_cast; ring
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
    · simp only [evalExpr, evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, bop, numeric,
        Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Option.bind_some, Pure.pure,
        String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_ok0 hv_ok0
    have hv_ok0' : ∀ i : TileIndex [p.BLOCK_HALF],
        (v_ok0 i).toNat = s.pids 1 * p.k_token_stride + (s.pids 0 / p.KV_GROUP_NUM) * p.k_head_stride + i.1.val * p.k_dim_stride := by
      intro ⟨d, _⟩; rw [hv_ok0]
      simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_ok', hv_d0']
      have : (((s.pids 1 * p.k_token_stride + (s.pids 0 / p.KV_GROUP_NUM) * p.k_head_stride : Nat) : Int) + (d.val : Int) * (p.k_dim_stride : Int)) =
             (((s.pids 1 * p.k_token_stride + (s.pids 0 / p.KV_GROUP_NUM) * p.k_head_stride + d.val * p.k_dim_stride : Nat) : Int)) := by push_cast; ring
      exact congrArg Int.toNat this
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
    · simp only [evalExpr, evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, bop, numeric,
        Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Option.bind_some, Pure.pure,
        String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_ok1 hv_ok1
    have hv_ok1' : ∀ i : TileIndex [p.BLOCK_HALF],
        (v_ok1 i).toNat = s.pids 1 * p.k_token_stride + (s.pids 0 / p.KV_GROUP_NUM) * p.k_head_stride + (i.1.val + p.HEAD_DIM / 2) * p.k_dim_stride := by
      intro ⟨d, _⟩; rw [hv_ok1]
      simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_ok', hv_d1']
      have : (((s.pids 1 * p.k_token_stride + (s.pids 0 / p.KV_GROUP_NUM) * p.k_head_stride : Nat) : Int) + ((d.val + p.HEAD_DIM / 2 : Nat) : Int) * (p.k_dim_stride : Int)) =
             (((s.pids 1 * p.k_token_stride + (s.pids 0 / p.KV_GROUP_NUM) * p.k_head_stride + (d.val + p.HEAD_DIM / 2) * p.k_dim_stride : Nat) : Int)) := by push_cast; ring
      exact congrArg Int.toNat this
    -- T.4, T.5: loaded_k0, loaded_k1
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute]
      refine safeOp_load_region_maskOther M (some .fp32) bounds _
        (by rw [safeOp_castIntToNat]; exact safeOp_ref ..) (safeOp_ref ..)
        (by rw [safeOp_broadcast]; exact safeOp_const ..)
        (offsets := fun i => (v_ok0 i).toNat) (active := v_pm)
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]) ?_
      intro ⟨d, _⟩ hi; rw [hv_pm', decide_eq_true_eq] at hi
      dsimp only; rw [hv_ok0']; dsimp only; have hb := hKB d.val hmod0 d.isLt hi
      have hle : d.val * p.k_dim_stride ≤ (d.val + p.HEAD_DIM / 2) * p.k_dim_stride := Nat.mul_le_mul_right _ (by omega)
      change _ < bounds "k"; omega
    · exact evalExpr_compute_load_fp32_region_maskOther M
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (by simp only [evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
    intro v_lk0 hv_lk0
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute]
      refine safeOp_load_region_maskOther M (some .fp32) bounds _
        (by rw [safeOp_castIntToNat]; exact safeOp_ref ..) (safeOp_ref ..)
        (by rw [safeOp_broadcast]; exact safeOp_const ..)
        (offsets := fun i => (v_ok1 i).toNat) (active := v_pm)
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]) ?_
      intro ⟨d, _⟩ hi; rw [hv_pm', decide_eq_true_eq] at hi
      dsimp only; rw [hv_ok1']; dsimp only; exact hKB d.val hmod0 d.isLt hi
    · exact evalExpr_compute_load_fp32_region_maskOther M
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (by simp only [evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
    intro v_lk1 hv_lk1
    -- T.6, T.7: out_k0, out_k1
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeCompute, Safety.safeOp]; exact ⟨⟨safeOp_ref .., safeOp_ref ..⟩, ⟨safeOp_ref .., safeOp_ref ..⟩⟩
    · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, hs2r, hs1r, State.setReg_same, State.setReg_ne_name,
        bop, numeric, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_ok_out0 hv_ok_out0
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeCompute, Safety.safeOp]; exact ⟨⟨safeOp_ref .., safeOp_ref ..⟩, ⟨safeOp_ref .., safeOp_ref ..⟩⟩
    · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, hs2r, hs1r, State.setReg_same, State.setReg_ne_name,
        bop, numeric, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_ok_out1 hv_ok_out1
    -- T.8: past_kv_seq_len
    let past : Nat := ((s.mem "context_lengths" (s.pids 1 * p.length_stride)).read .int - 1).toNat
    have hpast_int : (s.mem "context_lengths" (s.pids 1 * p.length_stride)).read .int - 1 = (past : Int) :=
      (Int.toNat_of_nonneg (Int.sub_nonneg.mpr (hCtxPos hmod0))).symm
    have hctx_off : ∀ (u : State α), u.regs .int [] "cur_token_idx" = some v_ti →
        evalOp M none (.castIntToNat (.mul .int Broadcast.nil (.ref .int [] "cur_token_idx") (.constInt p.length_stride))) u =
        some (fun _ => s.pids 1 * p.length_stride) := by
      intro u hu; simp only [evalOp, hu, bop, numeric, Broadcast.nil, Bind.bind, Option.bind, Option.bind_some, Pure.pure]
      congr 1; funext _; rw [hv_ti']; have : (s.pids 1 : Int) * (p.length_stride : Int) = ((s.pids 1 * p.length_stride : Nat) : Int) := by push_cast; ring
      exact congrArg Int.toNat this
    apply both_run_cons_assign M bounds
    · rw [Safety.safeExpr, Safety.safeOp_unfold]
      refine ⟨?_, by simp only [Safety.safeOp]⟩
      refine safeOp_load_region_none M none bounds _
        (by rw [safeOp_castIntToNat]; simp only [Safety.safeOp, safeOp_ref_eq, and_self])
        (hctx_off _ (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
        (fun _ => hCtxB hmod0)
    · dsimp only [evalExpr]
      exact evalOp_sub_of_eq M none Broadcast.nil _ _ _
        (evalOp_load_region_none M none (r := ({ name := "context_lengths" } : Region .int)) 
          (hctx_off _ (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])))
        (vr := fun _ => (1 : Int)) (by simp only [evalOp])
    intro v_past hv_past
    have hv_past' : v_past PUnit.unit = (past : Int) := by
      rw [hv_past]; simp only [bop, numeric, Broadcast.nil, State.setReg_mem, hs2m, Region.cast, hm2_neQ "context_lengths" _ (by decide)]; exact hpast_int
    -- T.9: last_block_idx = past_kv_seq_len // block_size
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
    · dsimp only [evalExpr]
      exact eval_truncDiv_of_eq M none Broadcast.nil (.ref .int [] "past_kv_seq_len")
        (.intRequire (.ne .int Broadcast.nil (.constInt p.block_size) (.constInt 0)) (.constInt p.block_size)) _
        v_past (fun _ => (p.block_size : Int))
        (by simp only [evalOp, State.setReg_same])
        (by simp only [evalOp, bop, numericEq, TileShape.allIndices, List.all_cons, List.all_nil,
          hbsNe, decide_false, Bool.not_false, Bool.and_true, ↓reduceIte,
          Bind.bind, Option.bind, Pure.pure])
    intro v_lbi hv_lbi
    have hv_lbi' : v_lbi PUnit.unit = ((past / p.block_size : Nat) : Int) := by
      rw [hv_lbi]; simp only [bop, Broadcast.nil, hv_past']; exact (Int.ofNat_tdiv past p.block_size).symm
    -- T.10: block_ids
    let blkId : Nat := ((s.mem "BLOCK_TABLES" (s.pids 1 * p.bts_stride + (past / p.block_size) * p.btb_stride)).read .int).toNat
    have hblk_int : (s.mem "BLOCK_TABLES" (s.pids 1 * p.bts_stride + (past / p.block_size) * p.btb_stride)).read .int = (blkId : Int) := by
      exact (Int.toNat_of_nonneg (hBTNonneg hmod0)).symm
    have hbt_off : ∀ (u : State α), u.regs .int [] "cur_token_idx" = some v_ti → u.regs .int [] "last_block_idx" = some v_lbi →
        evalOp M none (.castIntToNat (.add .int Broadcast.nil
          (.mul .int Broadcast.nil (.ref .int [] "cur_token_idx") (.constInt p.bts_stride))
          (.mul .int Broadcast.nil (.ref .int [] "last_block_idx") (.constInt p.btb_stride)))) u =
        some (fun _ => s.pids 1 * p.bts_stride + (past / p.block_size) * p.btb_stride) := by
      intro u h1 h2; simp only [evalOp, h1, h2, bop, numeric, Broadcast.nil, Bind.bind, Option.bind, Option.bind_some, Pure.pure]
      congr 1; funext _; rw [hv_ti', hv_lbi']; exact int_nat2_toNat _ _ _ _
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr]
      refine safeOp_load_region_none M none bounds _
        (by rw [safeOp_castIntToNat]; simp only [Safety.safeOp, safeOp_ref_eq, and_self])
        (hbt_off _ (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_same]))
        (fun _ => hBTB hmod0)
    · dsimp only [evalExpr]
      exact evalOp_load_region_none M none (r := ({ name := "BLOCK_TABLES" } : Region .int)) 
        (hbt_off _ (by simp only [hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_same]))
    intro v_blk hv_blk
    have hv_blk' : v_blk PUnit.unit = (blkId : Int) := by
      rw [hv_blk]; simp only [State.setReg_mem, hs2m, Region.cast, hm2_neQ "BLOCK_TABLES" _ (by decide)]; exact hblk_int
    -- T.11: offsets_in_last_block = past_kv_seq_len % block_size
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
    · dsimp only [evalExpr]
      exact eval_truncMod_of_eq M none Broadcast.nil (.ref .int [] "past_kv_seq_len")
        (.intRequire (.ne .int Broadcast.nil (.constInt p.block_size) (.constInt 0)) (.constInt p.block_size)) _
        v_past (fun _ => (p.block_size : Int))
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [evalOp, bop, numericEq, TileShape.allIndices, List.all_cons, List.all_nil,
          hbsNe, decide_false, Bool.not_false, Bool.and_true, ↓reduceIte,
          Bind.bind, Option.bind, Pure.pure])
    intro v_slot hv_slot
    have hv_slot' : v_slot PUnit.unit = ((past % p.block_size : Nat) : Int) := by
      rw [hv_slot]; simp only [bop, Broadcast.nil, hv_past']; exact (Int.ofNat_tmod past p.block_size).symm
    -- T.12: offsets_cache_base
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
    · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric, Broadcast.nil,
        Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_cb hv_cb
    have hv_cb' : v_cb PUnit.unit = ((blkId * p.kcb_stride + (s.pids 0 / p.KV_GROUP_NUM) * p.kch_stride : Nat) : Int) := by
      rw [hv_cb]; simp only [bop, Broadcast.nil, hv_blk', hv_khi']; push_cast; ring
    -- T.13, T.14: k_range0, k_range1
    have hreq_x : ∀ (u : State α),
        evalOp M none (.intRequire (.ne .int Broadcast.nil (.constInt p.x) (.constInt 0)) (.constInt p.x)) u =
        some (fun _ => (p.x : Int)) := fun u => by
      simp only [evalOp, bop, numericEq, TileShape.allIndices, List.all_cons, List.all_nil,
        hxNe, decide_false, Bool.not_false, Bool.and_true, ↓reduceIte, Bind.bind, Option.bind, Pure.pure]
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
    · dsimp only [evalExpr]
      exact evalOp_add_of_eq M none (Broadcast.consSame Broadcast.nil) _ _ _
        (evalOp_add_of_eq M none Broadcast.scalarL _ _ _
          (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric, Broadcast.nil,
                Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
          (evalOp_mul_of_eq M none Broadcast.scalarR _ _ _
            (eval_truncDiv_of_eq M none Broadcast.scalarR (.ref .int [p.BLOCK_HALF] "dim_range0")
              (.intRequire (.ne .int Broadcast.nil (.constInt p.x) (.constInt 0)) (.constInt p.x)) _
              v_d0 (fun _ => (p.x : Int))
              (by simp only [evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
              (hreq_x _))
            (vr := fun _ => (p.kcsplit_x_stride : Int)) (by simp only [evalOp])))
        (evalOp_mul_of_eq M none Broadcast.scalarR _ _ _
          (eval_truncMod_of_eq M none Broadcast.scalarR (.ref .int [p.BLOCK_HALF] "dim_range0")
            (.intRequire (.ne .int Broadcast.nil (.constInt p.x) (.constInt 0)) (.constInt p.x)) _
            v_d0 (fun _ => (p.x : Int))
            (by simp only [evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
            (hreq_x _))
          (vr := fun _ => (p.kcd_stride : Int)) (by simp only [evalOp]))
    intro v_kr0 hv_kr0
    have hv_kr0' : ∀ i : TileIndex [p.BLOCK_HALF],
        (v_kr0 i).toNat = blkId * p.kcb_stride + (s.pids 0 / p.KV_GROUP_NUM) * p.kch_stride +
          (past % p.block_size) * p.kcs_stride + (i.1.val / p.x) * p.kcsplit_x_stride + (i.1.val % p.x) * p.kcd_stride := by
      intro ⟨d, _⟩; rw [hv_kr0]
      simp only [bop, numeric, Broadcast.leftIndex, Broadcast.rightIndex, hv_cb', hv_slot', hv_d0']
      rw [(Int.ofNat_tdiv d.val p.x).symm, (Int.ofNat_tmod d.val p.x).symm]
      have : (((blkId * p.kcb_stride + (s.pids 0 / p.KV_GROUP_NUM) * p.kch_stride : Nat) : Int) +
              ((past % p.block_size : Nat) : Int) * (p.kcs_stride : Int) +
              ((d.val / p.x : Nat) : Int) * (p.kcsplit_x_stride : Int) +
              ((d.val % p.x : Nat) : Int) * (p.kcd_stride : Int)) =
             (((blkId * p.kcb_stride + (s.pids 0 / p.KV_GROUP_NUM) * p.kch_stride +
              (past % p.block_size) * p.kcs_stride + (d.val / p.x) * p.kcsplit_x_stride + (d.val % p.x) * p.kcd_stride : Nat) : Int)) := by push_cast; ring
      exact congrArg Int.toNat this
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
    · dsimp only [evalExpr]
      exact evalOp_add_of_eq M none (Broadcast.consSame Broadcast.nil) _ _ _
        (evalOp_add_of_eq M none Broadcast.scalarL _ _ _
          (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric, Broadcast.nil,
                Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
          (evalOp_mul_of_eq M none Broadcast.scalarR _ _ _
            (eval_truncDiv_of_eq M none Broadcast.scalarR (.ref .int [p.BLOCK_HALF] "dim_range1")
              (.intRequire (.ne .int Broadcast.nil (.constInt p.x) (.constInt 0)) (.constInt p.x)) _
              v_d1 (fun _ => (p.x : Int))
              (by simp only [evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
              (hreq_x _))
            (vr := fun _ => (p.kcsplit_x_stride : Int)) (by simp only [evalOp])))
        (evalOp_mul_of_eq M none Broadcast.scalarR _ _ _
          (eval_truncMod_of_eq M none Broadcast.scalarR (.ref .int [p.BLOCK_HALF] "dim_range1")
            (.intRequire (.ne .int Broadcast.nil (.constInt p.x) (.constInt 0)) (.constInt p.x)) _
            v_d1 (fun _ => (p.x : Int))
            (by simp only [evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
            (hreq_x _))
          (vr := fun _ => (p.kcd_stride : Int)) (by simp only [evalOp]))
    intro v_kr1 hv_kr1
    have hv_kr1' : ∀ i : TileIndex [p.BLOCK_HALF],
        (v_kr1 i).toNat = blkId * p.kcb_stride + (s.pids 0 / p.KV_GROUP_NUM) * p.kch_stride +
          (past % p.block_size) * p.kcs_stride + ((i.1.val + p.HEAD_DIM / 2) / p.x) * p.kcsplit_x_stride +
          ((i.1.val + p.HEAD_DIM / 2) % p.x) * p.kcd_stride := by
      intro ⟨d, _⟩; rw [hv_kr1]
      simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_cb', hv_slot', hv_d1']
      rw [(Int.ofNat_tdiv (d.val + p.HEAD_DIM / 2) p.x).symm, (Int.ofNat_tmod (d.val + p.HEAD_DIM / 2) p.x).symm]
      have : (((blkId * p.kcb_stride + (s.pids 0 / p.KV_GROUP_NUM) * p.kch_stride : Nat) : Int) +
              ((past % p.block_size : Nat) : Int) * (p.kcs_stride : Int) +
              (((d.val + p.HEAD_DIM / 2) / p.x : Nat) : Int) * (p.kcsplit_x_stride : Int) +
              (((d.val + p.HEAD_DIM / 2) % p.x : Nat) : Int) * (p.kcd_stride : Int)) =
             (((blkId * p.kcb_stride + (s.pids 0 / p.KV_GROUP_NUM) * p.kch_stride +
              (past % p.block_size) * p.kcs_stride + ((d.val + p.HEAD_DIM / 2) / p.x) * p.kcsplit_x_stride +
              ((d.val + p.HEAD_DIM / 2) % p.x) * p.kcd_stride : Nat) : Int)) := by push_cast; ring
      exact congrArg Int.toNat this
    -- T.15, T.16: store k_cache 0, 1
    apply both_run_cons_store_abs M bounds
    · refine stepSafe_store_region_mask M bounds _ (by rw [safeOp_castIntToNat]; exact safeOp_ref ..)
        (by simp only [Safety.safeExpr, Safety.safeCompute]; exact safeOp_ref ..) (safeOp_ref ..)
        (offsets := fun i => (v_kr0 i).toNat) (active := v_pm)
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]) ?_
      intro ⟨d, _⟩ hi; rw [hv_pm', decide_eq_true_eq] at hi
      dsimp only; rw [hv_kr0']; dsimp only; exact (hKCB d.val hmod0 d.isLt hi).1
    · exact step_store_region_mask_eq M
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (by simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (by simp only [evalOp, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
    intro s3 m3 hm3 hs3m hs3r _ _ _
    apply both_run_cons_store_abs M bounds
    · refine stepSafe_store_region_mask M bounds _ (by rw [safeOp_castIntToNat]; exact safeOp_ref ..)
        (by simp only [Safety.safeExpr, Safety.safeCompute]; exact safeOp_ref ..) (safeOp_ref ..)
        (offsets := fun i => (v_kr1 i).toNat) (active := v_pm)
        (by simp only [evalOp, hs3r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq])
        (by simp only [evalOp, hs3r, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]) ?_
      intro ⟨d, _⟩ hi; rw [hv_pm', decide_eq_true_eq] at hi
      dsimp only; rw [hv_kr1']; dsimp only; exact (hKCB d.val hmod0 d.isLt hi).2
    · exact step_store_region_mask_eq M
        (by simp only [evalOp, hs3r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (by simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, hs3r, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (by simp only [evalOp, hs3r, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
    intro s4 m4 hm4 hs4m hs4r _ _ _
    simp only [State.setReg_mem, hs2m] at hm3
    simp only [hs3m] at hm4
    -- T.17..T.20: off_v, loaded_v, v_range, store v_cache
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
    · simp only [evalExpr, evalOp, hs4r, hs3r, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, bop, numeric,
        Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Option.bind_some, Pure.pure,
        String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_ov hv_ov
    have hv_ov' : ∀ i : TileIndex [p.BLOCK_DIM],
        (v_ov i).toNat = s.pids 1 * p.v_token_stride + (s.pids 0 / p.KV_GROUP_NUM) * p.v_head_stride + i.1.val * p.v_dim_stride := by
      intro ⟨d, _⟩; rw [hv_ov]
      simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_ti', hv_khi', hv_dr']
      exact int_nat3_toNat _ _ _ _ _ _
    let maskV : Values α .bool [p.BLOCK_DIM] := fun i => decide (i.1.val < p.HEAD_DIM)
    have hmV_ev : ∀ (u : State α) (pr : Option ComputeDType), u.regs .int [p.BLOCK_DIM] "dim_range" = some v_dr →
        evalOp M pr (.lt .int Broadcast.scalarR (.ref .int [p.BLOCK_DIM] "dim_range") (.castNatToInt (.constNat p.HEAD_DIM))) u =
        some maskV := by
      intro u pr hu; simp only [evalOp, hu, bop, numericLt, Broadcast.leftIndex, Broadcast.rightIndex,
        Bind.bind, Option.bind, Option.bind_some, Pure.pure]
      congr 1; funext ⟨d, _⟩; simp only [maskV, bop, Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR, hv_dr', Int.ofNat_eq_natCast, Int.ofNat_lt]
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute]
      refine safeOp_load_region_maskOther M (some .fp32) bounds _
        (by rw [safeOp_castIntToNat]; exact safeOp_ref ..)
        (by simp only [Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, and_self])
        (by rw [safeOp_broadcast]; exact safeOp_const ..)
        (offsets := fun i => (v_ov i).toNat) (active := maskV)
        (by simp only [evalOp, State.setReg_same, Bind.bind, Option.bind, Option.bind_some, Pure.pure])
        (hmV_ev _ _ (by simp only [hs4r, hs3r, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
      intro ⟨d, _⟩ hi; simp only [maskV, decide_eq_true_eq] at hi
      dsimp only; rw [hv_ov']; dsimp only; exact hVB d.val hmod0 d.isLt hi
    · exact evalExpr_compute_load_fp32_region_maskOther M
        (by simp only [evalOp, State.setReg_same, Bind.bind, Option.bind, Pure.pure]; rfl)
        (hmV_ev _ _ (by simp only [hs4r, hs3r, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
        (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
    intro v_lv hv_lv
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
    · simp only [evalExpr, evalOp, hs4r, hs3r, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, bop, numeric,
        Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Option.bind_some, Pure.pure,
        String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_vr hv_vr
    have hv_vr' : ∀ i : TileIndex [p.BLOCK_DIM],
        (v_vr i).toNat = blkId * p.vcb_stride + (s.pids 0 / p.KV_GROUP_NUM) * p.vch_stride +
          (past % p.block_size) * p.vcs_stride + i.1.val * p.vcd_stride := by
      intro ⟨d, _⟩; rw [hv_vr]
      simp only [bop, Broadcast.leftIndex, Broadcast.rightIndex, hv_blk', hv_khi', hv_slot', hv_dr']
      exact int_nat4_toNat _ _ _ _ _ _ _ _
    apply both_run_cons_store_abs M bounds
    · refine stepSafe_store_region_mask M bounds _ (by rw [safeOp_castIntToNat]; exact safeOp_ref ..)
        (by simp only [Safety.safeExpr, Safety.safeCompute]; exact safeOp_ref ..)
        (by simp only [Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, and_self])
        (offsets := fun i => (v_vr i).toNat) (active := maskV)
        (by simp only [evalOp, State.setReg_same, Bind.bind, Option.bind, Option.bind_some, Pure.pure])
        (hmV_ev _ _ (by simp only [hs4r, hs3r, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])) ?_
      intro ⟨d, _⟩ hi; simp only [maskV, decide_eq_true_eq] at hi
      dsimp only; rw [hv_vr']; dsimp only; exact hVCB d.val hmod0 d.isLt hi
    · exact step_store_region_mask_eq M
        (by simp only [evalOp, State.setReg_same, Bind.bind, Option.bind, Option.bind_some, Pure.pure]; rfl)
        (by simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, State.setReg_same, State.setReg_ne_name, Bind.bind, Option.bind, Option.bind_some, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (hmV_ev _ _ (by simp only [hs4r, hs3r, hs2r, hs1r, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
    intro s5 m5 hm5 hs5m _ _ _ _
    simp only [State.setReg_mem, hs4m] at hm5
    have h4_neKC : ∀ (r : RegionName) (o : Nat), r ≠ "k_cache" → m4 r o = m2 r o := fun r o hne =>
      (by rw [hm4]; exact memFold_frame _ _ _ _ _ _ _ (fun _ _ _ => Or.inl (by simpa only [Region.cast] using hne)) : m4 r o = m3 r o).trans
      (by rw [hm3]; exact memFold_frame _ _ _ _ _ _ _ (fun _ _ _ => Or.inl (by simpa only [Region.cast] using hne)))
    have h5_neVC : ∀ (r : RegionName) (o : Nat), r ≠ "v_cache" → m5 r o = m4 r o := fun r o hne => by
      rw [hm5]; exact memFold_frame _ _ _ _ _ _ _ (fun _ _ _ => Or.inl (by simpa only [Region.cast] using hne))
    refine both_run_nil M bounds (both_run_nil M bounds ⟨?_, ?_, ?_⟩)
    · -- frame
      intro r o hnot
      rw [hs5m]
      have h5 : m5 r o = m4 r o := by
        rw [hm5]; apply memFold_frame; intro ⟨d, _⟩ _ ha; simp only [maskV, decide_eq_true_eq] at ha
        by_contra hc; push Not at hc; simp only [Region.cast] at hc; apply hnot; right
        exact ⟨hmod0, Or.inr ⟨hc.1, d.val, d.isLt, ha, by rw [hc.2, hv_vr']; rfl⟩⟩
      have h4 : m4 r o = m3 r o := by
        rw [hm4]; apply memFold_frame; intro ⟨d, _⟩ _ ha; rw [hv_pm', decide_eq_true_eq] at ha
        by_contra hc; push Not at hc; simp only [Region.cast] at hc; apply hnot; right
        exact ⟨hmod0, Or.inl ⟨hc.1, d.val, d.isLt, ha, Or.inr (by rw [hc.2, hv_kr1']; rfl)⟩⟩
      have h3 : m3 r o = m2 r o := by
        rw [hm3]; apply memFold_frame; intro ⟨d, _⟩ _ ha; rw [hv_pm', decide_eq_true_eq] at ha
        by_contra hc; push Not at hc; simp only [Region.cast] at hc; apply hnot; right
        exact ⟨hmod0, Or.inl ⟨hc.1, d.val, d.isLt, ha, Or.inl (by rw [hc.2, hv_kr0']; rfl)⟩⟩
      exact h5.trans (h4.trans (h3.trans (hm2_frame r o (fun h => hnot (Or.inl h)))))
    · -- q readback
      intro d hd1 hd2
      rw [hs5m, h5_neVC "q" _ (by decide), h4_neKC "q" _ (by decide),
          h5_neVC "q" _ (by decide), h4_neKC "q" _ (by decide)]
      exact hm2_qrb d hd1 hd2
    · -- k_cache & v_cache readback
      intro _
      have h_split_inj : ∀ d1 d2 : Nat,
          (d1 / p.x) * p.kcsplit_x_stride + (d1 % p.x) * p.kcd_stride =
          (d2 / p.x) * p.kcsplit_x_stride + (d2 % p.x) * p.kcd_stride → d1 = d2 := by
        intro d1 d2 heq
        have h1m : (d1 % p.x) * p.kcd_stride < p.kcsplit_x_stride := by
          have : (d1 % p.x) * p.kcd_stride < p.kcs_stride :=
            Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right (Nat.mod_lt d1 hx) hkcd) hkcs
          have hle : p.kcs_stride ≤ p.kcsplit_x_stride := by
            calc p.kcs_stride = 1 * p.kcs_stride := (Nat.one_mul _).symm
              _ ≤ p.block_size * p.kcs_stride := Nat.mul_le_mul_right _ hbs
              _ ≤ p.kcsplit_x_stride := hkcsplit
          omega
        have h2m : (d2 % p.x) * p.kcd_stride < p.kcsplit_x_stride := by
          have : (d2 % p.x) * p.kcd_stride < p.kcs_stride :=
            Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right (Nat.mod_lt d2 hx) hkcd) hkcs
          have hle : p.kcs_stride ≤ p.kcsplit_x_stride := by
            calc p.kcs_stride = 1 * p.kcs_stride := (Nat.one_mul _).symm
              _ ≤ p.block_size * p.kcs_stride := Nat.mul_le_mul_right _ hbs
              _ ≤ p.kcsplit_x_stride := hkcsplit
          omega
        have ⟨hq, hm⟩ := stride2_inj h1m h2m heq
        have hmod := Nat.mul_right_cancel hkcd hm
        have e1 := Nat.div_add_mod d1 p.x
        have e2 := Nat.div_add_mod d2 p.x
        rw [hq, hmod] at e1; omega
      constructor
      · intro d hd1 hd2
        let idx : TileIndex [p.BLOCK_HALF] := (⟨d, hd1⟩, PUnit.unit)
        have ha : v_pm idx = Bool.true := by rw [hv_pm']; exact decide_eq_true hd2
        have hrb1 : m3 "k_cache" (blkId * p.kcb_stride + (s.pids 0 / p.KV_GROUP_NUM) * p.kch_stride +
            (past % p.block_size) * p.kcs_stride + (d / p.x) * p.kcsplit_x_stride + (d % p.x) * p.kcd_stride) =
            Cell.mk .real (v_ok_out0 idx) := by
          have h1 := memFold_readback_tile v_pm (fun i => ("k_cache", (v_kr0 i).toNat)) (fun i => Cell.mk .real (v_ok_out0 i)) m2 idx ha (by
            intro ⟨d', _⟩ _ hEq
            have hEq2 := congrArg Prod.snd hEq; dsimp only [idx] at hEq2; rw [hv_kr0', hv_kr0'] at hEq2; dsimp only at hEq2
            have heq' : (d'.val / p.x) * p.kcsplit_x_stride + (d'.val % p.x) * p.kcd_stride =
                        (d / p.x) * p.kcsplit_x_stride + (d % p.x) * p.kcd_stride := by omega
            exact Prod.ext (Fin.ext (by dsimp only [idx]; exact h_split_inj _ _ heq')) rfl)
          dsimp only at h1; rw [hv_kr0'] at h1; rw [hm3]; exact h1
        have hrb2 : m4 "k_cache" (blkId * p.kcb_stride + (s.pids 0 / p.KV_GROUP_NUM) * p.kch_stride +
            (past % p.block_size) * p.kcs_stride + ((d + p.HEAD_DIM / 2) / p.x) * p.kcsplit_x_stride +
            ((d + p.HEAD_DIM / 2) % p.x) * p.kcd_stride) = Cell.mk .real (v_ok_out1 idx) := by
          have h2 := memFold_readback_tile v_pm (fun i => ("k_cache", (v_kr1 i).toNat)) (fun i => Cell.mk .real (v_ok_out1 i)) m3 idx ha (by
            intro ⟨d', _⟩ _ hEq
            have hEq2 := congrArg Prod.snd hEq; dsimp only [idx] at hEq2; rw [hv_kr1', hv_kr1'] at hEq2; dsimp only at hEq2
            have heq' : ((d'.val + p.HEAD_DIM / 2) / p.x) * p.kcsplit_x_stride + ((d'.val + p.HEAD_DIM / 2) % p.x) * p.kcd_stride =
                        ((d + p.HEAD_DIM / 2) / p.x) * p.kcsplit_x_stride + ((d + p.HEAD_DIM / 2) % p.x) * p.kcd_stride := by omega
            have := h_split_inj _ _ heq'
            exact Prod.ext (Fin.ext (by dsimp only [idx]; omega)) rfl)
          dsimp only at h2; rw [hv_kr1'] at h2; rw [hm4]; exact h2
        have h43 : m4 "k_cache" (blkId * p.kcb_stride + (s.pids 0 / p.KV_GROUP_NUM) * p.kch_stride +
            (past % p.block_size) * p.kcs_stride + (d / p.x) * p.kcsplit_x_stride + (d % p.x) * p.kcd_stride) =
            m3 "k_cache" (blkId * p.kcb_stride + (s.pids 0 / p.KV_GROUP_NUM) * p.kch_stride +
            (past % p.block_size) * p.kcs_stride + (d / p.x) * p.kcsplit_x_stride + (d % p.x) * p.kcd_stride) := by
          rw [hm4]; apply memFold_frame; intro ⟨d', _⟩ _ haj; rw [hv_pm', decide_eq_true_eq] at haj
          right; dsimp only; rw [hv_kr1']; dsimp only; intro hEq
          have heq' : (d / p.x) * p.kcsplit_x_stride + (d % p.x) * p.kcd_stride =
                      ((d'.val + p.HEAD_DIM / 2) / p.x) * p.kcsplit_x_stride + ((d'.val + p.HEAD_DIM / 2) % p.x) * p.kcd_stride := by omega
          have := h_split_inj _ _ heq'; omega
        constructor
        · dsimp only [fusedRopeCacheLoc]; rw [hs5m, h5_neVC "k_cache" _ (by decide), h43, hrb1]; congr 1
          simp only [fusedRopeOpaquePair, hv_ok_out0, hv_lk0, hv_lk1, hv_lcos, hv_lsin,
            bop, Broadcast.leftIndex_consSame, Broadcast.leftIndex_nil, Broadcast.rightIndex_consSame, Broadcast.rightIndex_nil, hv_pm', idx, hd2, decide_true, ↓reduceIte,
            State.setReg_mem, hs2m, hv_ok0', hv_ok1', hv_ocos', hv_osin', hm2_neQ "k" _ (by decide)]
        · dsimp only [fusedRopeCacheLoc]; rw [hs5m, h5_neVC "k_cache" _ (by decide), hrb2]; congr 1
          simp only [fusedRopeOpaquePair, hv_ok_out1, hv_lk0, hv_lk1, hv_lcos, hv_lsin,
            bop, Broadcast.leftIndex_consSame, Broadcast.leftIndex_nil, Broadcast.rightIndex_consSame, Broadcast.rightIndex_nil, hv_pm', idx, hd2, decide_true, ↓reduceIte,
            State.setReg_mem, hs2m, hv_ok0', hv_ok1', hv_ocos', hv_osin', hm2_neQ "k" _ (by decide)]
      · intro d hd1 hd2
        let idx : TileIndex [p.BLOCK_DIM] := (⟨d, hd1⟩, PUnit.unit)
        have ha : maskV idx = Bool.true := by simp only [maskV, idx, hd2, decide_true]
        have hrbv : m5 "v_cache" (blkId * p.vcb_stride + (s.pids 0 / p.KV_GROUP_NUM) * p.vch_stride +
            (past % p.block_size) * p.vcs_stride + d * p.vcd_stride) = Cell.mk .real (v_lv idx) := by
          have hv := memFold_readback_tile maskV (fun i => ("v_cache", (v_vr i).toNat)) (fun i => Cell.mk .real (v_lv i)) m4 idx ha (by
            intro ⟨d', _⟩ _ hEq
            have hEq2 := congrArg Prod.snd hEq; dsimp only [idx] at hEq2; rw [hv_vr', hv_vr'] at hEq2; dsimp only at hEq2
            have : d'.val * p.vcd_stride = d * p.vcd_stride := Nat.add_left_cancel hEq2
            exact Prod.ext (Fin.ext (by dsimp only [idx]; exact Nat.mul_right_cancel hvcd this)) rfl)
          dsimp only at hv; rw [hv_vr'] at hv; rw [hm5]; exact hv
        dsimp only [fusedRopeCacheLoc]; rw [hs5m, hrbv]; congr 1
        simp only [hv_lv, maskV, idx, hd2, decide_true, ↓reduceIte, State.setReg_mem, hs4m, hv_ov',
          h4_neKC "v" _ (by decide), hm2_neQ "v" _ (by decide)]
  · simp only [hmod0, decide_false, Bool.false_eq_true, ↓reduceIte]
    refine both_run_nil M bounds ⟨?_, ?_, ?_⟩
    · intro r o hnot; simp only [State.setReg_mem, hs2m]; exact hm2_frame r o (fun h => hnot (Or.inl h))
    · intro d hd1 hd2; simp only [State.setReg_mem, hs2m]; exact hm2_qrb d hd1 hd2
    · intro h; exact False.elim h


/-- Whole-grid invocations for `fused_rotary_embedding` over 2D grid `(n_heads, n_tokens)`. -/
def fusedRopeJobs {α : Type} [Inhabited α] (M : Algebra α)
    (p : VeriTile.Bench.Repairs.FusedRotaryEmbeddingTileChecked.Source.Parameters)
    (n_heads n_tokens : Nat) : List (Invocation α) :=
  (coords2D n_heads n_tokens).map fun c =>
    mkInvocation M (VeriTile.Bench.Repairs.FusedRotaryEmbeddingTileChecked.Source.sourceKernel p)
      (fun a => if a = 0 then c.1 else if a = 1 then c.2 else 0)

def fusedRopeGridWrites {α : Type} [Inhabited α] (M : Algebra α)
    (p : VeriTile.Bench.Repairs.FusedRotaryEmbeddingTileChecked.Source.Parameters)
    (initial : State α) (n_heads n_tokens : Nat) :
    Fin (fusedRopeJobs M p n_heads n_tokens).length → RegionName → Nat → Prop :=
  fun i r o =>
    have hlen : (fusedRopeJobs M p n_heads n_tokens).length =
      (coords2D n_heads n_tokens).length := List.length_map _
    let c := (coords2D n_heads n_tokens)[i.val]'(hlen ▸ i.isLt)
    fusedRopeProgramWrites p initial c.1 c.2 r o

/-- **Row 2 (`fused_rotary_embedding`) whole-grid structural theorem:**
Directly on `FusedRotaryEmbeddingTileChecked.Source.sourceKernel` under arbitrary opaque `Algebra α`. -/
theorem fusedRope_structural {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat)
    (p : VeriTile.Bench.Repairs.FusedRotaryEmbeddingTileChecked.Source.Parameters)
    (n_heads n_tokens : Nat)
    (hx : 0 < p.x) (hbs : 0 < p.block_size) (hkvg : 0 < p.KV_GROUP_NUM)
    (hqd : 0 < p.q_dim_stride) (hqh : p.HEAD_DIM * p.q_dim_stride ≤ p.q_head_stride)
    (hqt : n_heads * p.q_head_stride ≤ p.q_token_stride)
    (hkcd : 0 < p.kcd_stride) (hkcs : p.x * p.kcd_stride ≤ p.kcs_stride)
    (hkcsplit : p.block_size * p.kcs_stride ≤ p.kcsplit_x_stride)
    (hkch : ((p.HEAD_DIM - 1) / p.x + 1) * p.kcsplit_x_stride ≤ p.kch_stride)
    (hkcb : ((n_heads - 1) / p.KV_GROUP_NUM + 1) * p.kch_stride ≤ p.kcb_stride)
    (hvcd : 0 < p.vcd_stride) (hvcs : p.HEAD_DIM * p.vcd_stride ≤ p.vcs_stride)
    (hvch : p.block_size * p.vcs_stride ≤ p.vch_stride)
    (hvcb : ((n_heads - 1) / p.KV_GROUP_NUM + 1) * p.vch_stride ≤ p.vcb_stride)
    (initial : State α)
    (hLocInj : ∀ t1 t2, t1 < n_tokens → t2 < n_tokens →
      fusedRopeCacheLoc p initial t1 = fusedRopeCacheLoc p initial t2 → t1 = t2)
    (hQB : ∀ tok head d, tok < n_tokens → head < n_heads → d < p.BLOCK_HALF → d < p.HEAD_DIM / 2 →
      tok * p.q_token_stride + head * p.q_head_stride + (d + p.HEAD_DIM / 2) * p.q_dim_stride < bounds "q")
    (hCosB : ∀ tok d, tok < n_tokens → d < p.BLOCK_HALF → d < p.HEAD_DIM / 2 →
      tok * p.cos_token_stride + d * p.cos_stride < bounds "cos")
    (hSinB : ∀ tok d, tok < n_tokens → d < p.BLOCK_HALF → d < p.HEAD_DIM / 2 →
      tok * p.sin_token_stride + d * p.sin_stride < bounds "sin")
    (hKB : ∀ tok head d, tok < n_tokens → head < n_heads → head % p.KV_GROUP_NUM = 0 →
      d < p.BLOCK_HALF → d < p.HEAD_DIM / 2 →
      tok * p.k_token_stride + (head / p.KV_GROUP_NUM) * p.k_head_stride + (d + p.HEAD_DIM / 2) * p.k_dim_stride < bounds "k")
    (hVB : ∀ tok head d, tok < n_tokens → head < n_heads → head % p.KV_GROUP_NUM = 0 →
      d < p.BLOCK_DIM → d < p.HEAD_DIM →
      tok * p.v_token_stride + (head / p.KV_GROUP_NUM) * p.v_head_stride + d * p.v_dim_stride < bounds "v")
    (hCtxB : ∀ tok, tok < n_tokens → tok * p.length_stride < bounds "context_lengths")
    (hCtxPos : ∀ tok, tok < n_tokens → 1 ≤ (initial.mem "context_lengths" (tok * p.length_stride)).read .int)
    (hBTB : ∀ tok, tok < n_tokens →
      let past := ((initial.mem "context_lengths" (tok * p.length_stride)).read .int - 1).toNat
      tok * p.bts_stride + (past / p.block_size) * p.btb_stride < bounds "BLOCK_TABLES")
    (hBTNonneg : ∀ tok, tok < n_tokens →
      let past := ((initial.mem "context_lengths" (tok * p.length_stride)).read .int - 1).toNat
      0 ≤ (initial.mem "BLOCK_TABLES" (tok * p.bts_stride + (past / p.block_size) * p.btb_stride)).read .int)
    (hKCB : ∀ tok head d, tok < n_tokens → head < n_heads → head % p.KV_GROUP_NUM = 0 →
      d < p.BLOCK_HALF → d < p.HEAD_DIM / 2 →
      let loc := fusedRopeCacheLoc p initial tok
      let kh := head / p.KV_GROUP_NUM
      loc.1 * p.kcb_stride + kh * p.kch_stride + loc.2 * p.kcs_stride +
        (d / p.x) * p.kcsplit_x_stride + (d % p.x) * p.kcd_stride < bounds "k_cache" ∧
      loc.1 * p.kcb_stride + kh * p.kch_stride + loc.2 * p.kcs_stride +
        ((d + p.HEAD_DIM / 2) / p.x) * p.kcsplit_x_stride + ((d + p.HEAD_DIM / 2) % p.x) * p.kcd_stride < bounds "k_cache")
    (hVCB : ∀ tok head d, tok < n_tokens → head < n_heads → head % p.KV_GROUP_NUM = 0 →
      d < p.BLOCK_DIM → d < p.HEAD_DIM →
      let loc := fusedRopeCacheLoc p initial tok
      let kh := head / p.KV_GROUP_NUM
      loc.1 * p.vcb_stride + kh * p.vch_stride + loc.2 * p.vcs_stride + d * p.vcd_stride < bounds "v_cache") :
    let jobs := fusedRopeJobs M p n_heads n_tokens
    let writes := fusedRopeGridWrites M p initial n_heads n_tokens
    (∀ i : Fin jobs.length, jobs[i].Safe bounds initial) ∧
    ∃ final, Nonempty (OrdinaryRun jobs writes initial final) ∧
      (∀ r o, (∀ i : Fin jobs.length, ¬ writes i r o) → final.mem r o = initial.mem r o) ∧
      (∀ tok head d, tok < n_tokens → head < n_heads → d < p.BLOCK_HALF → d < p.HEAD_DIM / 2 →
        final.mem "q" (tok * p.q_token_stride + head * p.q_head_stride + d * p.q_dim_stride) =
          Cell.mk .real (fusedRopeOpaquePair M "q" p.q_token_stride p.q_head_stride p.q_dim_stride
            p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial tok head d).1 ∧
        final.mem "q" (tok * p.q_token_stride + head * p.q_head_stride + (d + p.HEAD_DIM / 2) * p.q_dim_stride) =
          Cell.mk .real (fusedRopeOpaquePair M "q" p.q_token_stride p.q_head_stride p.q_dim_stride
            p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial tok head d).2) ∧
      (∀ tok head d, tok < n_tokens → head < n_heads → head % p.KV_GROUP_NUM = 0 →
        d < p.BLOCK_HALF → d < p.HEAD_DIM / 2 →
        let loc := fusedRopeCacheLoc p initial tok
        let kh := head / p.KV_GROUP_NUM
        final.mem "k_cache" (loc.1 * p.kcb_stride + kh * p.kch_stride + loc.2 * p.kcs_stride +
          (d / p.x) * p.kcsplit_x_stride + (d % p.x) * p.kcd_stride) =
          Cell.mk .real (fusedRopeOpaquePair M "k" p.k_token_stride p.k_head_stride p.k_dim_stride
            p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial tok kh d).1 ∧
        final.mem "k_cache" (loc.1 * p.kcb_stride + kh * p.kch_stride + loc.2 * p.kcs_stride +
          ((d + p.HEAD_DIM / 2) / p.x) * p.kcsplit_x_stride + ((d + p.HEAD_DIM / 2) % p.x) * p.kcd_stride) =
          Cell.mk .real (fusedRopeOpaquePair M "k" p.k_token_stride p.k_head_stride p.k_dim_stride
            p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial tok kh d).2) ∧
      (∀ tok head d, tok < n_tokens → head < n_heads → head % p.KV_GROUP_NUM = 0 →
        d < p.BLOCK_DIM → d < p.HEAD_DIM →
        let loc := fusedRopeCacheLoc p initial tok
        let kh := head / p.KV_GROUP_NUM
        final.mem "v_cache" (loc.1 * p.vcb_stride + kh * p.vch_stride + loc.2 * p.vcs_stride + d * p.vcd_stride) =
          Cell.mk .real (M.fp32Load ((initial.mem "v" (tok * p.v_token_stride + kh * p.v_head_stride + d * p.v_dim_stride)).read .real))) := by
  intro jobs writes
  have hlen : jobs.length = (coords2D n_heads n_tokens).length := List.length_map _
  have hper : ∀ i : Fin jobs.length,
      let c := (coords2D n_heads n_tokens)[i.val]'(hlen ▸ i.isLt)
      jobs[i].Safe bounds initial ∧
      ∃ f, jobs[i].run initial = some f ∧
        (∀ r o, ¬ writes i r o → f.mem r o = initial.mem r o) ∧
        (∀ d, d < p.BLOCK_HALF → d < p.HEAD_DIM / 2 →
          f.mem "q" (c.2 * p.q_token_stride + c.1 * p.q_head_stride + d * p.q_dim_stride) =
            Cell.mk .real (fusedRopeOpaquePair M "q" p.q_token_stride p.q_head_stride p.q_dim_stride
              p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial c.2 c.1 d).1 ∧
          f.mem "q" (c.2 * p.q_token_stride + c.1 * p.q_head_stride + (d + p.HEAD_DIM / 2) * p.q_dim_stride) =
            Cell.mk .real (fusedRopeOpaquePair M "q" p.q_token_stride p.q_head_stride p.q_dim_stride
              p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial c.2 c.1 d).2) ∧
        (c.1 % p.KV_GROUP_NUM = 0 →
          let loc := fusedRopeCacheLoc p initial c.2
          let kh := c.1 / p.KV_GROUP_NUM
          (∀ d, d < p.BLOCK_HALF → d < p.HEAD_DIM / 2 →
            f.mem "k_cache" (loc.1 * p.kcb_stride + kh * p.kch_stride + loc.2 * p.kcs_stride +
              (d / p.x) * p.kcsplit_x_stride + (d % p.x) * p.kcd_stride) =
              Cell.mk .real (fusedRopeOpaquePair M "k" p.k_token_stride p.k_head_stride p.k_dim_stride
                p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial c.2 kh d).1 ∧
            f.mem "k_cache" (loc.1 * p.kcb_stride + kh * p.kch_stride + loc.2 * p.kcs_stride +
              ((d + p.HEAD_DIM / 2) / p.x) * p.kcsplit_x_stride + ((d + p.HEAD_DIM / 2) % p.x) * p.kcd_stride) =
              Cell.mk .real (fusedRopeOpaquePair M "k" p.k_token_stride p.k_head_stride p.k_dim_stride
                p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial c.2 kh d).2) ∧
          (∀ d, d < p.BLOCK_DIM → d < p.HEAD_DIM →
            f.mem "v_cache" (loc.1 * p.vcb_stride + kh * p.vch_stride + loc.2 * p.vcs_stride + d * p.vcd_stride) =
              Cell.mk .real (M.fp32Load ((initial.mem "v" (c.2 * p.v_token_stride + kh * p.v_head_stride + d * p.v_dim_stride)).read .real)))) := by
    intro i
    let c := (coords2D n_heads n_tokens)[i.val]'(hlen ▸ i.isLt)
    have hc : c.1 < n_heads ∧ c.2 < n_tokens := mem_coords2D.mp (List.getElem_mem _)
    have hjob : jobs[i] = mkInvocation M (VeriTile.Bench.Repairs.FusedRotaryEmbeddingTileChecked.Source.sourceKernel p)
        (fun a => if a = 0 then c.1 else if a = 1 then c.2 else 0) := List.getElem_map _
    rw [hjob]
    have h1 := fusedRope_exec_one M bounds p hx hbs hkvg hqd hkcd hvcd hkcs hkcsplit
      ((mkInvocation M (VeriTile.Bench.Repairs.FusedRotaryEmbeddingTileChecked.Source.sourceKernel p)
        (fun a => if a = 0 then c.1 else if a = 1 then c.2 else 0)).initial initial)
      (fun d hd1 hd2 => by simpa only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using hQB c.2 c.1 d hc.2 hc.1 hd1 hd2)
      (fun d hd1 hd2 => by simpa only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using hCosB c.2 d hc.2 hd1 hd2)
      (fun d hd1 hd2 => by simpa only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using hSinB c.2 d hc.2 hd1 hd2)
      (fun d hmod hd1 hd2 => by
        simp only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] at hmod ⊢
        exact hKB c.2 c.1 d hc.2 hc.1 hmod hd1 hd2)
      (fun d hmod hd1 hd2 => by
        simp only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] at hmod ⊢
        exact hVB c.2 c.1 d hc.2 hc.1 hmod hd1 hd2)
      (fun _ => by simpa only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using hCtxB c.2 hc.2)
      (fun _ => by simpa only [mkInvocation_initial_pids, mkInvocation_initial_mem, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using hCtxPos c.2 hc.2)
      (fun _ => by simpa only [mkInvocation_initial_pids, mkInvocation_initial_mem, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using hBTB c.2 hc.2)
      (fun _ => by simpa only [mkInvocation_initial_pids, mkInvocation_initial_mem, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using hBTNonneg c.2 hc.2)
      (fun d hmod hd1 hd2 => by
        simp only [mkInvocation_initial_pids, mkInvocation_initial_mem, ↓reduceIte, show (1 : Nat) ≠ 0 by decide, fusedRopeCacheLoc] at hmod ⊢
        exact hKCB c.2 c.1 d hc.2 hc.1 hmod hd1 hd2)
      (fun d hmod hd1 hd2 => by
        simp only [mkInvocation_initial_pids, mkInvocation_initial_mem, ↓reduceIte, show (1 : Nat) ≠ 0 by decide, fusedRopeCacheLoc] at hmod ⊢
        exact hVCB c.2 c.1 d hc.2 hc.1 hmod hd1 hd2)
    refine ⟨h1.1, ?_⟩
    obtain ⟨f, hf, hfr, hrq, hrkv⟩ := h1.2
    refine ⟨f, hf, ?_, ?_, ?_⟩
    · intro r o hnot
      have := hfr r o (by simpa only [mkInvocation_initial_pids, mkInvocation_initial_mem, ↓reduceIte, show (1 : Nat) ≠ 0 by decide, fusedRopeProgramWrites, fusedRopeCacheLoc] using hnot)
      simpa only [mkInvocation_initial_mem] using this
    · intro d hd1 hd2
      simpa only [mkInvocation_initial_pids, mkInvocation_initial_mem, ↓reduceIte, show (1 : Nat) ≠ 0 by decide, fusedRopeOpaquePair] using hrq d hd1 hd2
    · intro hmod
      simpa only [mkInvocation_initial_pids, mkInvocation_initial_mem, ↓reduceIte, show (1 : Nat) ≠ 0 by decide, fusedRopeOpaquePair, fusedRopeCacheLoc] using
        hrkv (by simpa only [mkInvocation_initial_pids, ↓reduceIte] using hmod)
  let rows : Fin jobs.length → State α := fun i => Classical.choose (hper i).2
  have hrows_spec : ∀ i : Fin jobs.length,
      let c := (coords2D n_heads n_tokens)[i.val]'(hlen ▸ i.isLt)
      jobs[i].run initial = some (rows i) ∧
        (∀ r o, ¬ writes i r o → (rows i).mem r o = initial.mem r o) ∧
        (∀ d, d < p.BLOCK_HALF → d < p.HEAD_DIM / 2 →
          (rows i).mem "q" (c.2 * p.q_token_stride + c.1 * p.q_head_stride + d * p.q_dim_stride) =
            Cell.mk .real (fusedRopeOpaquePair M "q" p.q_token_stride p.q_head_stride p.q_dim_stride
              p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial c.2 c.1 d).1 ∧
          (rows i).mem "q" (c.2 * p.q_token_stride + c.1 * p.q_head_stride + (d + p.HEAD_DIM / 2) * p.q_dim_stride) =
            Cell.mk .real (fusedRopeOpaquePair M "q" p.q_token_stride p.q_head_stride p.q_dim_stride
              p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial c.2 c.1 d).2) ∧
        (c.1 % p.KV_GROUP_NUM = 0 →
          let loc := fusedRopeCacheLoc p initial c.2
          let kh := c.1 / p.KV_GROUP_NUM
          (∀ d, d < p.BLOCK_HALF → d < p.HEAD_DIM / 2 →
            (rows i).mem "k_cache" (loc.1 * p.kcb_stride + kh * p.kch_stride + loc.2 * p.kcs_stride +
              (d / p.x) * p.kcsplit_x_stride + (d % p.x) * p.kcd_stride) =
              Cell.mk .real (fusedRopeOpaquePair M "k" p.k_token_stride p.k_head_stride p.k_dim_stride
                p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial c.2 kh d).1 ∧
            (rows i).mem "k_cache" (loc.1 * p.kcb_stride + kh * p.kch_stride + loc.2 * p.kcs_stride +
              ((d + p.HEAD_DIM / 2) / p.x) * p.kcsplit_x_stride + ((d + p.HEAD_DIM / 2) % p.x) * p.kcd_stride) =
              Cell.mk .real (fusedRopeOpaquePair M "k" p.k_token_stride p.k_head_stride p.k_dim_stride
                p.cos_token_stride p.cos_stride p.sin_token_stride p.sin_stride (p.HEAD_DIM / 2) initial c.2 kh d).2) ∧
          (∀ d, d < p.BLOCK_DIM → d < p.HEAD_DIM →
            (rows i).mem "v_cache" (loc.1 * p.vcb_stride + kh * p.vch_stride + loc.2 * p.vcs_stride + d * p.vcd_stride) =
              Cell.mk .real (M.fp32Load ((initial.mem "v" (c.2 * p.v_token_stride + kh * p.v_head_stride + d * p.v_dim_stride)).read .real)))) :=
    fun i => Classical.choose_spec (hper i).2
  have hdisj : ∀ i j : Fin jobs.length, ∀ r o, writes i r o → writes j r o → i = j := by
    intro i j r o hi hj
    dsimp only [writes, fusedRopeGridWrites, fusedRopeProgramWrites] at hi hj
    set c₁ := (coords2D n_heads n_tokens)[i.val]'(hlen ▸ i.isLt)
    set c₂ := (coords2D n_heads n_tokens)[j.val]'(hlen ▸ j.isLt)
    have hc1 : c₁.1 < n_heads ∧ c₁.2 < n_tokens := mem_coords2D.mp (List.getElem_mem _)
    have hc2 : c₂.1 < n_heads ∧ c₂.2 < n_tokens := mem_coords2D.mp (List.getElem_mem _)
    have hkdiv_lt : ∀ h, h < n_heads → h / p.KV_GROUP_NUM < (n_heads - 1) / p.KV_GROUP_NUM + 1 := fun h hh => by
      have := Nat.div_le_div_right (c := p.KV_GROUP_NUM) (by omega : h ≤ n_heads - 1); omega
    have hsplit_lt : ∀ d, d < p.HEAD_DIM → d / p.x < (p.HEAD_DIM - 1) / p.x + 1 := fun d hd => by
      have := Nat.div_le_div_right (c := p.x) (by omega : d ≤ p.HEAD_DIM - 1); omega
    have hc_eq : c₁ = c₂ := by
      rcases hi with ⟨hr1, d1, _, hd1, ho1⟩ | ⟨hmod1, ⟨hr1, d1, _, hd1, ho1⟩ | ⟨hr1, d1, _, hd1, ho1⟩⟩ <;>
      rcases hj with ⟨hr2, d2, _, hd2, ho2⟩ | ⟨hmod2, ⟨hr2, d2, _, hd2, ho2⟩ | ⟨hr2, d2, _, hd2, ho2⟩⟩
      · rcases ho1 with ho1 | ho1 <;> rcases ho2 with ho2 | ho2
        · have ⟨ht, hh, _⟩ := halfSplit3_inj (t1 := c₁.2) (t2 := c₂.2) (h1 := c₁.1) (h2 := c₂.1) hqd hqh hqt hc1.1 hc2.1 (by omega : d1 < p.HEAD_DIM) (by omega : d2 < p.HEAD_DIM) (by rw [ho1] at ho2; exact ho2)
          exact Prod.ext hh ht
        · have ⟨ht, hh, _⟩ := halfSplit3_inj (t1 := c₁.2) (t2 := c₂.2) (h1 := c₁.1) (h2 := c₂.1) hqd hqh hqt hc1.1 hc2.1 (by omega : d1 < p.HEAD_DIM) (by omega : d2 + p.HEAD_DIM / 2 < p.HEAD_DIM) (by rw [ho1] at ho2; exact ho2)
          exact Prod.ext hh ht
        · have ⟨ht, hh, _⟩ := halfSplit3_inj (t1 := c₁.2) (t2 := c₂.2) (h1 := c₁.1) (h2 := c₂.1) hqd hqh hqt hc1.1 hc2.1 (by omega : d1 + p.HEAD_DIM / 2 < p.HEAD_DIM) (by omega : d2 < p.HEAD_DIM) (by rw [ho1] at ho2; exact ho2)
          exact Prod.ext hh ht
        · have ⟨ht, hh, _⟩ := halfSplit3_inj (t1 := c₁.2) (t2 := c₂.2) (h1 := c₁.1) (h2 := c₂.1) hqd hqh hqt hc1.1 hc2.1 (by omega : d1 + p.HEAD_DIM / 2 < p.HEAD_DIM) (by omega : d2 + p.HEAD_DIM / 2 < p.HEAD_DIM) (by rw [ho1] at ho2; exact ho2)
          exact Prod.ext hh ht
      · exact absurd (hr1.symm.trans hr2) (by decide)
      · exact absurd (hr1.symm.trans hr2) (by decide)
      · exact absurd (hr1.symm.trans hr2) (by decide)
      · have hkh1 := hkdiv_lt c₁.1 hc1.1; have hkh2 := hkdiv_lt c₂.1 hc2.1
        have hsl1 : (fusedRopeCacheLoc p initial c₁.2).2 < p.block_size := Nat.mod_lt _ hbs
        have hsl2 : (fusedRopeCacheLoc p initial c₂.2).2 < p.block_size := Nat.mod_lt _ hbs
        have ⟨hb, hkh, hsl⟩ : (fusedRopeCacheLoc p initial c₁.2).1 = (fusedRopeCacheLoc p initial c₂.2).1 ∧
            c₁.1 / p.KV_GROUP_NUM = c₂.1 / p.KV_GROUP_NUM ∧
            (fusedRopeCacheLoc p initial c₁.2).2 = (fusedRopeCacheLoc p initial c₂.2).2 := by
          rcases ho1 with ho1 | ho1 <;> rcases ho2 with ho2 | ho2
          · have ⟨a, b, c, _⟩ := kCacheSplit5_inj (b1 := (fusedRopeCacheLoc p initial c₁.2).1) (b2 := (fusedRopeCacheLoc p initial c₂.2).1) (h1 := c₁.1 / p.KV_GROUP_NUM) (h2 := c₂.1 / p.KV_GROUP_NUM) (sl1 := (fusedRopeCacheLoc p initial c₁.2).2) (sl2 := (fusedRopeCacheLoc p initial c₂.2).2) (d1 := d1) (d2 := d2) hx hkcd hkcs hkcsplit hkch hkcb hkh1 hkh2 hsl1 hsl2 (hsplit_lt d1 (by omega)) (hsplit_lt d2 (by omega)) (by rw [ho1] at ho2; exact ho2); exact ⟨a, b, c⟩
          · have ⟨a, b, c, _⟩ := kCacheSplit5_inj (b1 := (fusedRopeCacheLoc p initial c₁.2).1) (b2 := (fusedRopeCacheLoc p initial c₂.2).1) (h1 := c₁.1 / p.KV_GROUP_NUM) (h2 := c₂.1 / p.KV_GROUP_NUM) (sl1 := (fusedRopeCacheLoc p initial c₁.2).2) (sl2 := (fusedRopeCacheLoc p initial c₂.2).2) (d1 := d1) (d2 := d2 + p.HEAD_DIM / 2) hx hkcd hkcs hkcsplit hkch hkcb hkh1 hkh2 hsl1 hsl2 (hsplit_lt d1 (by omega)) (hsplit_lt (d2 + p.HEAD_DIM / 2) (by omega)) (by rw [ho1] at ho2; exact ho2); exact ⟨a, b, c⟩
          · have ⟨a, b, c, _⟩ := kCacheSplit5_inj (b1 := (fusedRopeCacheLoc p initial c₁.2).1) (b2 := (fusedRopeCacheLoc p initial c₂.2).1) (h1 := c₁.1 / p.KV_GROUP_NUM) (h2 := c₂.1 / p.KV_GROUP_NUM) (sl1 := (fusedRopeCacheLoc p initial c₁.2).2) (sl2 := (fusedRopeCacheLoc p initial c₂.2).2) (d1 := d1 + p.HEAD_DIM / 2) (d2 := d2) hx hkcd hkcs hkcsplit hkch hkcb hkh1 hkh2 hsl1 hsl2 (hsplit_lt (d1 + p.HEAD_DIM / 2) (by omega)) (hsplit_lt d2 (by omega)) (by rw [ho1] at ho2; exact ho2); exact ⟨a, b, c⟩
          · have ⟨a, b, c, _⟩ := kCacheSplit5_inj (b1 := (fusedRopeCacheLoc p initial c₁.2).1) (b2 := (fusedRopeCacheLoc p initial c₂.2).1) (h1 := c₁.1 / p.KV_GROUP_NUM) (h2 := c₂.1 / p.KV_GROUP_NUM) (sl1 := (fusedRopeCacheLoc p initial c₁.2).2) (sl2 := (fusedRopeCacheLoc p initial c₂.2).2) (d1 := d1 + p.HEAD_DIM / 2) (d2 := d2 + p.HEAD_DIM / 2) hx hkcd hkcs hkcsplit hkch hkcb hkh1 hkh2 hsl1 hsl2 (hsplit_lt (d1 + p.HEAD_DIM / 2) (by omega)) (hsplit_lt (d2 + p.HEAD_DIM / 2) (by omega)) (by rw [ho1] at ho2; exact ho2); exact ⟨a, b, c⟩
        have htEq : c₁.2 = c₂.2 := hLocInj c₁.2 c₂.2 hc1.2 hc2.2 (Prod.ext hb hsl)
        have hhEq : c₁.1 = c₂.1 := by
          have e1 := Nat.div_add_mod c₁.1 p.KV_GROUP_NUM; have e2 := Nat.div_add_mod c₂.1 p.KV_GROUP_NUM
          rw [hmod1] at e1; rw [hmod2] at e2; rw [hkh] at e1; omega
        exact Prod.ext hhEq htEq
      · exact absurd (hr1.symm.trans hr2) (by decide)
      · exact absurd (hr1.symm.trans hr2) (by decide)
      · exact absurd (hr1.symm.trans hr2) (by decide)
      · have hkh1 := hkdiv_lt c₁.1 hc1.1; have hkh2 := hkdiv_lt c₂.1 hc2.1
        have hsl1 : (fusedRopeCacheLoc p initial c₁.2).2 < p.block_size := Nat.mod_lt _ hbs
        have hsl2 : (fusedRopeCacheLoc p initial c₂.2).2 < p.block_size := Nat.mod_lt _ hbs
        have ⟨hb, hkh, hsl, _⟩ := pagedCache4_inj (b1 := (fusedRopeCacheLoc p initial c₁.2).1) (b2 := (fusedRopeCacheLoc p initial c₂.2).1) (h1 := c₁.1 / p.KV_GROUP_NUM) (h2 := c₂.1 / p.KV_GROUP_NUM) (sl1 := (fusedRopeCacheLoc p initial c₁.2).2) (sl2 := (fusedRopeCacheLoc p initial c₂.2).2) (d1 := d1) (d2 := d2) hvcd hvcs hvch hvcb hkh1 hkh2 hsl1 hsl2 hd1 hd2 (by rw [ho1] at ho2; exact ho2)
        have htEq : c₁.2 = c₂.2 := hLocInj c₁.2 c₂.2 hc1.2 hc2.2 (Prod.ext hb hsl)
        have hhEq : c₁.1 = c₂.1 := by
          have e1 := Nat.div_add_mod c₁.1 p.KV_GROUP_NUM; have e2 := Nat.div_add_mod c₂.1 p.KV_GROUP_NUM
          rw [hmod1] at e1; rw [hmod2] at e2; rw [hkh] at e1; omega
        exact Prod.ext hhEq htEq
    exact Fin.ext ((List.Nodup.getElem_inj_iff (coords2D_nodup n_heads n_tokens)).mp hc_eq)
  let ordRun := OrdinaryRun.of_rows jobs writes initial rows
    (fun i => (hrows_spec i).1) (fun i r o h => (hrows_spec i).2.1 r o h) hdisj
  refine ⟨fun i => (hper i).1, OrdinaryRun.merge writes initial rows, ⟨ordRun⟩, ordRun.frame, ?_, ?_, ?_⟩
  · intro tok head d htok hhead hd1 hd2
    obtain ⟨idx, hidx_lt, hidx_eq⟩ := List.mem_iff_getElem.mp (mem_coords2D.mpr ⟨hhead, htok⟩)
    let i : Fin jobs.length := ⟨idx, hlen.symm ▸ hidx_lt⟩
    have hw1 : writes i "q" (tok * p.q_token_stride + head * p.q_head_stride + d * p.q_dim_stride) :=
      Or.inl ⟨rfl, d, hd1, hd2, Or.inl (by simp only [i, hidx_eq])⟩
    have hw2 : writes i "q" (tok * p.q_token_stride + head * p.q_head_stride + (d + p.HEAD_DIM / 2) * p.q_dim_stride) :=
      Or.inl ⟨rfl, d, hd1, hd2, Or.inr (by simp only [i, hidx_eq])⟩
    have hrb := (hrows_spec i).2.2.1 d hd1 hd2
    simp only [i, hidx_eq] at hrb
    exact ⟨(ordRun.readback i "q" _ hw1).trans hrb.1, (ordRun.readback i "q" _ hw2).trans hrb.2⟩
  · intro tok head d htok hhead hmod hd1 hd2
    obtain ⟨idx, hidx_lt, hidx_eq⟩ := List.mem_iff_getElem.mp (mem_coords2D.mpr ⟨hhead, htok⟩)
    let i : Fin jobs.length := ⟨idx, hlen.symm ▸ hidx_lt⟩
    let loc := fusedRopeCacheLoc p initial tok
    let kh := head / p.KV_GROUP_NUM
    have hw1 : writes i "k_cache" (loc.1 * p.kcb_stride + kh * p.kch_stride + loc.2 * p.kcs_stride + (d / p.x) * p.kcsplit_x_stride + (d % p.x) * p.kcd_stride) :=
      Or.inr ⟨by simp only [i, hidx_eq]; exact hmod, Or.inl ⟨rfl, d, hd1, hd2, Or.inl (by simp only [i, hidx_eq, loc, kh])⟩⟩
    have hw2 : writes i "k_cache" (loc.1 * p.kcb_stride + kh * p.kch_stride + loc.2 * p.kcs_stride + ((d + p.HEAD_DIM / 2) / p.x) * p.kcsplit_x_stride + ((d + p.HEAD_DIM / 2) % p.x) * p.kcd_stride) :=
      Or.inr ⟨by simp only [i, hidx_eq]; exact hmod, Or.inl ⟨rfl, d, hd1, hd2, Or.inr (by simp only [i, hidx_eq, loc, kh])⟩⟩
    have hrb := ((hrows_spec i).2.2.2 (by simp only [i, hidx_eq]; exact hmod)).1 d hd1 hd2
    simp only [i, hidx_eq] at hrb
    exact ⟨(ordRun.readback i "k_cache" _ hw1).trans hrb.1, (ordRun.readback i "k_cache" _ hw2).trans hrb.2⟩
  · intro tok head d htok hhead hmod hd1 hd2
    obtain ⟨idx, hidx_lt, hidx_eq⟩ := List.mem_iff_getElem.mp (mem_coords2D.mpr ⟨hhead, htok⟩)
    let i : Fin jobs.length := ⟨idx, hlen.symm ▸ hidx_lt⟩
    let loc := fusedRopeCacheLoc p initial tok
    let kh := head / p.KV_GROUP_NUM
    have hw : writes i "v_cache" (loc.1 * p.vcb_stride + kh * p.vch_stride + loc.2 * p.vcs_stride + d * p.vcd_stride) :=
      Or.inr ⟨by simp only [i, hidx_eq]; exact hmod, Or.inr ⟨rfl, d, hd1, hd2, by simp only [i, hidx_eq, loc, kh]⟩⟩
    have hrb := ((hrows_spec i).2.2.2 (by simp only [i, hidx_eq]; exact hmod)).2 d hd1 hd2
    simp only [i, hidx_eq] at hrb
    exact (ordRun.readback i "v_cache" _ hw).trans hrb

/-- **Row 2 concrete zero-binder witness (`fused_rotary_embedding`):**
2 tokens (`context_lengths = [1, 2]`, `BLOCK_TABLES = [0, 0]`), 2 Q heads, 1 KV head (`KV_GROUP_NUM = 2`),
`HEAD_DIM = 4`, `x = 2`, `block_size = 2`. -/
theorem fusedRope_witness :
    let params : VeriTile.Bench.Repairs.FusedRotaryEmbeddingTileChecked.Source.Parameters :=
      ⟨2, 8, 4, 1, 4, 4, 1, 4, 4, 1, 2, 1, 2, 1, 1, 8, 8, 4, 2, 1, 8, 8, 4, 1, 1, 1, 2, 2, 4, 2, 4⟩
    let initSt : State Unit := unitState pagedWitnessMem
    let jobs := fusedRopeJobs unitAlg params 2 2
    let writes := fusedRopeGridWrites unitAlg params initSt 2 2
    (∀ i : Fin jobs.length, jobs[i].Safe (fun _ => 64) initSt) ∧
    ∃ final, Nonempty (OrdinaryRun jobs writes initSt final) ∧
      (∀ r o, (∀ i : Fin jobs.length, ¬ writes i r o) → final.mem r o = initSt.mem r o) := by
  let params : VeriTile.Bench.Repairs.FusedRotaryEmbeddingTileChecked.Source.Parameters :=
    ⟨2, 8, 4, 1, 4, 4, 1, 4, 4, 1, 2, 1, 2, 1, 1, 8, 8, 4, 2, 1, 8, 8, 4, 1, 1, 1, 2, 2, 4, 2, 4⟩
  let initSt : State Unit := unitState pagedWitnessMem
  have h := fusedRope_structural unitAlg (fun _ => 64) params 2 2
    (by dsimp only [params]; omega) (by dsimp only [params]; omega) (by dsimp only [params]; omega)
    (by dsimp only [params]; omega) (by dsimp only [params]; omega) (by dsimp only [params]; omega)
    (by dsimp only [params]; omega) (by dsimp only [params]; omega) (by dsimp only [params]; omega)
    (by dsimp only [params]; omega) (by dsimp only [params]; omega)
    (by dsimp only [params]; omega) (by dsimp only [params]; omega) (by dsimp only [params]; omega)
    (by dsimp only [params]; omega)
    initSt
    (fun t1 t2 ht1 ht2 hEq => by
      have h2 := congrArg Prod.snd hEq
      simp [fusedRopeCacheLoc, initSt, unitState, params, pagedWitnessMem, Cell.read] at h2
      omega)
    (fun tok head d h1 h2 h3 h4 => by dsimp only [params] at *; omega)
    (fun tok d h1 h2 h3 => by dsimp only [params] at *; omega)
    (fun tok d h1 h2 h3 => by dsimp only [params] at *; omega)
    (fun tok head d h1 h2 h3 h4 h5 => by dsimp only [params] at *; omega)
    (fun tok head d h1 h2 h3 h4 h5 => by dsimp only [params] at *; omega)
    (fun tok h1 => by dsimp only [params] at *; omega)
    (fun tok h1 => by simp [initSt, unitState, params, pagedWitnessMem, Cell.read])
    (fun tok h1 => by simp [initSt, unitState, params, pagedWitnessMem, Cell.read]; omega)
    (fun tok h1 => by simp [initSt, unitState, params, pagedWitnessMem, Cell.read])
    (fun tok head d h1 h2 h3 h4 h5 => by
      simp [fusedRopeCacheLoc, initSt, unitState, params, pagedWitnessMem, Cell.read] at *
      have h2' : head / 2 = 0 := by omega
      constructor <;> omega)
    (fun tok head d h1 h2 h3 h4 h5 => by
      simp [fusedRopeCacheLoc, initSt, unitState, params, pagedWitnessMem, Cell.read] at *
      have h2' : head / 2 = 0 := by omega
      omega)
  exact ⟨h.1, let ⟨final, hrun, hfr, _, _, _⟩ := h.2; ⟨final, hrun, hfr⟩⟩

/-! ## Section 9: Row 3 — `rbe_triton_transform` -/

/-- Ceiling division `tl.cdiv(K, BLOCK_K)` for positive `BLOCK_K`. -/
private def rbeCdiv (K blockK : Nat) : Nat := (K + blockK - 1) / blockK

/-- Opaque `(cos, sin)` frequency pair for `rbe_triton_transform` at `(row, colEven)`.
Every FP value comes purely from the opaque `Algebra α` operations with zero arithmetic laws. -/
private def rbeOpaqueCosSin {α : Type} [Inhabited α] (M : Algebra α)
    (theta : ℝ) (startToken : Int) (row colEven : Nat) : α × α :=
  let f0 : Int := (colEven : Int).tmod 128
  let f1 : α := M.binary (some .fp32) .real .div
    (M.fromInt (some .fp32) f0) (M.fromNat (some .fp32) 128)
  let f2 : α := M.binary (some .fp32) .real .pow
    (M.literal (some .fp32) .real theta) f1
  let f3 : α := M.binary (some .fp32) .real .div
    (M.fromInt (some .fp32) (startToken + (row : Int))) f2
  (M.unary (some .fp32) .cos f3, M.unary (some .fp32) .sin f3)

/-- Opaque FP output pair `(out_real, out_imag)` for `rbe_triton_transform` at `(b, row, colEven)`. -/
private def rbeOpaquePair {α : Type} [Inhabited α] (M : Algebra α)
    (p : VeriTile.Bench.Repairs.RbeTritonTransform.Source.Parameters)
    (s : State α) (b row colEven : Nat) : α × α :=
  let cs := rbeOpaqueCosSin M p.theta p.startToken row colEven
  let zero32 : α := M.cast none .real .fp32 (M.literal none .real 0.0)
  let rawR : α :=
    if row < p.rows ∧ colEven < p.columns then
      (s.mem p.input (b * p.inputBatchStride + row * p.inputRowStride + colEven * p.inputColumnStride)).read .fp32
    else zero32
  let rawI : α :=
    if row < p.rows ∧ colEven + 1 < p.columns then
      (s.mem p.input (b * p.inputBatchStride + row * p.inputRowStride + (colEven + 1) * p.inputColumnStride)).read .fp32
    else zero32
  let rR : α := M.cast (some .fp32) .fp32 .real rawR
  let rI : α := M.cast (some .fp32) .fp32 .real rawI
  let oR : α := M.binary (some .fp32) .real .sub
    (M.binary (some .fp32) .real .mul rR cs.1)
    (M.binary (some .fp32) .real .mul rI cs.2)
  let oI : α := M.binary (some .fp32) .real .add
    (M.binary (some .fp32) .real .mul rR cs.2)
    (M.binary (some .fp32) .real .mul rI cs.1)
  (M.cast none .real .fp32 oR, M.cast none .real .fp32 oI)

/-- Per-program write footprint for `rbe_triton_transform` at `(pid_batch, pid)`. -/
private def rbeProgramWrites (p : VeriTile.Bench.Repairs.RbeTritonTransform.Source.Parameters)
    (pidBatch pid : Nat) : RegionName → Nat → Prop :=
  let cdiv := rbeCdiv p.columns p.blockColumns
  let pidM := pid / cdiv
  let pidN := pid % cdiv
  fun r o =>
    r = p.output ∧
    ∃ mi ni, mi < p.blockRows ∧ ni < p.blockColumns / 2 ∧
      pidM * p.blockRows + mi < p.rows ∧
      ((pidN * p.blockColumns + 2 * ni < p.columns ∧
        o = pidBatch * p.outputBatchStride + (pidM * p.blockRows + mi) * p.outputRowStride +
            (pidN * p.blockColumns + 2 * ni) * p.outputColumnStride) ∨
       (1 + (pidN * p.blockColumns + 2 * ni) < p.columns ∧
        o = pidBatch * p.outputBatchStride + (pidM * p.blockRows + mi) * p.outputRowStride +
            (pidN * p.blockColumns + 2 * ni + 1) * p.outputColumnStride))

def rbeJobs {α : Type} [Inhabited α] (M : Algebra α)
    (p : VeriTile.Bench.Repairs.RbeTritonTransform.Source.Parameters)
    (numBatches numTiles : Nat) : List (Invocation α) :=
  (coords2D numBatches numTiles).map fun c =>
    mkInvocation M (VeriTile.Bench.Repairs.RbeTritonTransformCheckedLaunch.source p)
      (fun a => if a = 0 then c.1 else if a = 1 then c.2 else 0)

def rbeGridWrites {α : Type} [Inhabited α] (M : Algebra α)
    (p : VeriTile.Bench.Repairs.RbeTritonTransform.Source.Parameters)
    (numBatches numTiles : Nat) :
    Fin (rbeJobs M p numBatches numTiles).length → RegionName → Nat → Prop :=
  fun i r o =>
    have hlen : (rbeJobs M p numBatches numTiles).length =
      (coords2D numBatches numTiles).length := List.length_map _
    let c := (coords2D numBatches numTiles)[i.val]'(hlen ▸ i.isLt)
    rbeProgramWrites p c.1 c.2 r o

private theorem rbe_exec {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat)
    (p : VeriTile.Bench.Repairs.RbeTritonTransform.Source.Parameters)
    (hK : 0 < p.columns) (hbk : 0 < p.blockColumns) (hbkEven : p.blockColumns % 2 = 0)
    (hocs : 0 < p.outputColumnStride)
    (hors : p.columns * p.outputColumnStride ≤ p.outputRowStride)
    (hobs : p.rows * p.outputRowStride ≤ p.outputBatchStride)
    (s : State α)
    (hXB : ∀ mi ni, mi < p.blockRows → ni < p.blockColumns / 2 →
      let cdiv := rbeCdiv p.columns p.blockColumns
      let row := (s.pids 1 / cdiv) * p.blockRows + mi
      let col := (s.pids 1 % cdiv) * p.blockColumns + 2 * ni
      row < p.rows →
      (col < p.columns →
        s.pids 0 * p.inputBatchStride + row * p.inputRowStride + col * p.inputColumnStride < bounds p.input) ∧
      (col + 1 < p.columns →
        s.pids 0 * p.inputBatchStride + row * p.inputRowStride + (col + 1) * p.inputColumnStride < bounds p.input))
    (hOutB : ∀ mi ni, mi < p.blockRows → ni < p.blockColumns / 2 →
      let cdiv := rbeCdiv p.columns p.blockColumns
      let row := (s.pids 1 / cdiv) * p.blockRows + mi
      let col := (s.pids 1 % cdiv) * p.blockColumns + 2 * ni
      row < p.rows →
      (col < p.columns →
        s.pids 0 * p.outputBatchStride + row * p.outputRowStride + col * p.outputColumnStride < bounds p.output) ∧
      (col + 1 < p.columns →
        s.pids 0 * p.outputBatchStride + row * p.outputRowStride + (col + 1) * p.outputColumnStride < bounds p.output)) :
    let k := VeriTile.Bench.Repairs.RbeTritonTransformCheckedLaunch.source p
    let cdiv := rbeCdiv p.columns p.blockColumns
    let pidM := s.pids 1 / cdiv
    let pidN := s.pids 1 % cdiv
    Safety.traceSafeList M bounds k.surfaceBody s ∧
    ∃ f, run M k.surfaceBody s = some f ∧
      (∀ r o, ¬ rbeProgramWrites p (s.pids 0) (s.pids 1) r o → f.mem r o = s.mem r o) ∧
      (∀ mi ni, mi < p.blockRows → ni < p.blockColumns / 2 →
        pidM * p.blockRows + mi < p.rows → pidN * p.blockColumns + 2 * ni < p.columns →
        f.mem p.output (s.pids 0 * p.outputBatchStride + (pidM * p.blockRows + mi) * p.outputRowStride +
          (pidN * p.blockColumns + 2 * ni) * p.outputColumnStride) =
          Cell.mk .fp32 (rbeOpaquePair M p s (s.pids 0) (pidM * p.blockRows + mi) (pidN * p.blockColumns + 2 * ni)).1) ∧
      (∀ mi ni, mi < p.blockRows → ni < p.blockColumns / 2 →
        pidM * p.blockRows + mi < p.rows → 1 + (pidN * p.blockColumns + 2 * ni) < p.columns →
        f.mem p.output (s.pids 0 * p.outputBatchStride + (pidM * p.blockRows + mi) * p.outputRowStride +
          (pidN * p.blockColumns + 2 * ni + 1) * p.outputColumnStride) =
          Cell.mk .fp32 (rbeOpaquePair M p s (s.pids 0) (pidM * p.blockRows + mi) (pidN * p.blockColumns + 2 * ni)).2) := by
  dsimp only [VeriTile.Bench.Repairs.RbeTritonTransformCheckedLaunch.source,
    VeriTile.Bench.Repairs.RbeTritonTransformCheckedLaunch.typedKernel,
    VeriTile.Bench.Repairs.RbeTritonTransformCheckedLaunch.callSignature,
    VeriTile.Bench.Repairs.RbeTritonTransformCheckedLaunch.frequencySource,
    ComputeKernel.surfaceBody]
  let cdiv := rbeCdiv p.columns p.blockColumns
  have hcdivPos : 0 < cdiv := by
    dsimp only [cdiv, rbeCdiv]; exact Nat.div_pos (by omega) hbk
  have hcdivNe : (cdiv : Int) ≠ 0 := by omega
  have hbkNe : (p.blockColumns : Int) ≠ 0 := by omega
  -- 0..8: 9 scalar int64 casts (M, K, stride_x_*, stride_out_*, start_token_position)
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, safeOp_castNatToInt, Safety.safeOp]
  · simp only [evalExpr, evalOp, Bind.bind, Option.bind, Pure.pure]; rfl
  intro v_M hv_M
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, safeOp_castNatToInt, Safety.safeOp]
  · simp only [evalExpr, evalOp, Bind.bind, Option.bind, Pure.pure]; rfl
  intro v_K hv_K
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, safeOp_castNatToInt, Safety.safeOp]
  · simp only [evalExpr, evalOp, Bind.bind, Option.bind, Pure.pure]; rfl
  intro v_sxb hv_sxb
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, safeOp_castNatToInt, Safety.safeOp]
  · simp only [evalExpr, evalOp, Bind.bind, Option.bind, Pure.pure]; rfl
  intro v_sxm hv_sxm
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, safeOp_castNatToInt, Safety.safeOp]
  · simp only [evalExpr, evalOp, Bind.bind, Option.bind, Pure.pure]; rfl
  intro v_sxn hv_sxn
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, safeOp_castNatToInt, Safety.safeOp]
  · simp only [evalExpr, evalOp, Bind.bind, Option.bind, Pure.pure]; rfl
  intro v_sob hv_sob
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, safeOp_castNatToInt, Safety.safeOp]
  · simp only [evalExpr, evalOp, Bind.bind, Option.bind, Pure.pure]; rfl
  intro v_som hv_som
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, safeOp_castNatToInt, Safety.safeOp]
  · simp only [evalExpr, evalOp, Bind.bind, Option.bind, Pure.pure]; rfl
  intro v_son hv_son
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp]
  · simp only [evalExpr, evalOp, Bind.bind, Option.bind, Pure.pure]; rfl
  intro v_stp hv_stp
  -- 9, 10: pid_batch, pid
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, safeOp_castNatToInt, Safety.safeOp]
  · simp only [evalExpr, evalOp, State.setReg_pids, Bind.bind, Option.bind, Pure.pure]; rfl
  intro v_pb hv_pb
  have hv_pb' : v_pb PUnit.unit = (s.pids 0 : Int) := by rw [hv_pb]; rfl
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, safeOp_castNatToInt, Safety.safeOp]
  · simp only [evalExpr, evalOp, State.setReg_pids, Bind.bind, Option.bind, Pure.pure]; rfl
  intro v_pid hv_pid
  have hv_pid' : v_pid PUnit.unit = (s.pids 1 : Int) := by rw [hv_pid]; rfl
  -- Helper for cdiv expression evaluation & safety
  let cdivOp : Op .int [] :=
    .tritonDiv .int Broadcast.nil
      (.add .int Broadcast.nil (.castNatToInt (.constNat p.columns))
        (.sub .int Broadcast.nil (.castNatToInt (.constNat p.blockColumns)) (.constInt 1)))
      (.castNatToInt (.constNat p.blockColumns))
  have hcdiv_ev : ∀ (u : State α), evalOp M none cdivOp u = some (fun _ => (cdiv : Int)) := by
    intro u
    have hnum : evalOp M none (.add .int Broadcast.nil (.castNatToInt (.constNat p.columns))
        (.sub .int Broadcast.nil (.castNatToInt (.constNat p.blockColumns)) (.constInt 1))) u =
        some (fun _ => ((p.columns + p.blockColumns - 1 : Nat) : Int)) := by
      simp only [evalOp, bop, numeric, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil, Bind.bind, Option.bind, Pure.pure]
      congr 1; funext _; change (p.columns : Int) + ((p.blockColumns : Int) - 1) = ((p.columns + p.blockColumns - 1 : Nat) : Int); omega
    have hden : evalOp M none (.castNatToInt (.constNat p.blockColumns)) u =
        some (fun _ => (p.blockColumns : Int)) := by
      simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl
    exact eval_truncDiv_of_eq M none Broadcast.nil _ _ u _ _ hnum hden
  have hcdiv_req_ev : ∀ (u : State α),
      evalOp M none (.intRequire (.ne .int Broadcast.nil cdivOp (.constInt 0)) cdivOp) u =
      some (fun _ => (cdiv : Int)) := by
    intro u
    have hc := hcdiv_ev u
    dsimp only [evalOp]
    rw [hc]
    simp only [bop, numericEq, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil,
      TileShape.allIndices, List.all_cons, List.all_nil, hcdivNe, decide_false, Bool.not_false,
      Bool.and_true, ↓reduceIte, Bind.bind, Option.bind, Pure.pure]
  have hcdiv_safe : ∀ (u : State α), Safety.safeOp M none bounds u cdivOp := by
    intro u; simp only [cdivOp, Op.tritonDiv, Safety.safeOp, safeOp_castNatToInt, and_self]
  -- 11: pid_m = pid // tl.cdiv(K, BLOCK_SIZE_K)
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, hcdiv_safe, and_self]
  · dsimp only [evalExpr]
    exact eval_truncDiv_of_eq M none Broadcast.nil (.ref .int [] "pid") _ _ v_pid (fun _ => (cdiv : Int))
      (by simp only [evalOp, State.setReg_same]) (hcdiv_req_ev _)
  intro v_pidm hv_pidm
  have hv_pidm' : v_pidm PUnit.unit = ((s.pids 1 / cdiv : Nat) : Int) := by
    rw [hv_pidm]; simp only [bop, Broadcast.nil, hv_pid']; exact (Int.ofNat_tdiv (s.pids 1) cdiv).symm
  -- 12: pid_n = pid % tl.cdiv(K, BLOCK_SIZE_K)
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, hcdiv_safe, and_self]
  · dsimp only [evalExpr]
    exact eval_truncMod_of_eq M none Broadcast.nil (.ref .int [] "pid") _ _ v_pid (fun _ => (cdiv : Int))
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
      (hcdiv_req_ev _)
  intro v_pidn hv_pidn
  have hv_pidn' : v_pidn PUnit.unit = ((s.pids 1 % cdiv : Nat) : Int) := by
    rw [hv_pidn]; simp only [bop, Broadcast.nil, hv_pid']; exact (Int.ofNat_tmod (s.pids 1) cdiv).symm
  -- 13, 14: offs_m, offs_n
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, safeOp_arange, and_self]
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
      Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_om hv_om
  have hv_om' : ∀ i : TileIndex [p.blockRows],
      v_om i = (((s.pids 1 / cdiv) * p.blockRows + i.1.val : Nat) : Int) := by
    intro ⟨mi, _⟩; rw [hv_om]
    simp only [bop, Broadcast.leftIndex_scalarL, Broadcast.rightIndex_scalarL, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil,
      hv_pidm', Int.ofNat_eq_natCast]; push_cast; ring
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, safeOp_arange, and_self]
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
      Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_on hv_on
  have hv_on' : ∀ i : TileIndex [p.blockColumns / 2],
      v_on i = (((s.pids 1 % cdiv) * p.blockColumns + 2 * i.1.val : Nat) : Int) := by
    intro ⟨ni, _⟩; rw [hv_on]
    simp only [bop, Broadcast.leftIndex_scalarL, Broadcast.rightIndex_scalarL, Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR,
      Broadcast.leftIndex_nil, Broadcast.rightIndex_nil, hv_pidn', Int.ofNat_eq_natCast]; push_cast; ring
  -- 15: x_ptrs
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, safeOp_castIntToNat]
    exact ⟨trivial, ⟨⟨⟨trivial, trivial⟩, ⟨trivial, safeOp_expand1_ref ..⟩⟩, ⟨trivial, safeOp_expand1_ref ..⟩⟩⟩
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
      Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_xptrs hv_xptrs
  have hv_xptrs' : ∀ i : TileIndex [p.blockRows, p.blockColumns / 2],
      v_xptrs i = (p.input, s.pids 0 * p.inputBatchStride +
        ((s.pids 1 / cdiv) * p.blockRows + i.1.val) * p.inputRowStride +
        ((s.pids 1 % cdiv) * p.blockColumns + 2 * i.2.1.val) * p.inputColumnStride) := by
    intro ⟨mi, ni, _⟩; rw [hv_xptrs]
    simp only [bop, Broadcast.leftIndex_scalarL, Broadcast.rightIndex_scalarL, Broadcast.leftIndex_consR, Broadcast.rightIndex_consR,
      Broadcast.leftIndex_consL, Broadcast.rightIndex_consL, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil,
      TileShape.insertAxis, TileShape.dropInsertedIndex, hv_pb', hv_om', hv_on', Nat.zero_add, Int.ofNat_eq_natCast]
    have hnat : ((s.pids 0 : Int) * (p.inputBatchStride : Int) +
        (p.inputRowStride : Int) * (((s.pids 1 / cdiv) * p.blockRows + mi.val : Nat) : Int) +
        (p.inputColumnStride : Int) * (((s.pids 1 % cdiv) * p.blockColumns + 2 * ni.val : Nat) : Int)).toNat =
        s.pids 0 * p.inputBatchStride + ((s.pids 1 / cdiv) * p.blockRows + mi.val) * p.inputRowStride +
        ((s.pids 1 % cdiv) * p.blockColumns + 2 * ni.val) * p.inputColumnStride := by
      have h : (s.pids 0 : Int) * (p.inputBatchStride : Int) +
          (p.inputRowStride : Int) * (((s.pids 1 / cdiv) * p.blockRows + mi.val : Nat) : Int) +
          (p.inputColumnStride : Int) * (((s.pids 1 % cdiv) * p.blockColumns + 2 * ni.val : Nat) : Int) =
          ((s.pids 0 * p.inputBatchStride + ((s.pids 1 / cdiv) * p.blockRows + mi.val) * p.inputRowStride +
            ((s.pids 1 % cdiv) * p.blockColumns + 2 * ni.val) * p.inputColumnStride : Nat) : Int) := by push_cast; ring
      rw [h]; rfl
    exact Prod.ext rfl hnat
  -- 16: x_real_mask
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt]
    exact ⟨⟨safeOp_expand1_ref .., trivial⟩, ⟨safeOp_expand1_ref .., trivial⟩⟩
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numericLt,
      Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_xrm hv_xrm
  have hv_xrm' : ∀ i : TileIndex [p.blockRows, p.blockColumns / 2],
      v_xrm i = (decide ((s.pids 1 / cdiv) * p.blockRows + i.1.val < p.rows) &&
        decide ((s.pids 1 % cdiv) * p.blockColumns + 2 * i.2.1.val < p.columns)) := by
    intro ⟨mi, ni, _⟩; rw [hv_xrm]
    simp only [bop, Broadcast.leftIndex_consR, Broadcast.rightIndex_consR, Broadcast.leftIndex_consL, Broadcast.rightIndex_consL,
      Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil,
      TileShape.insertAxis, TileShape.dropInsertedIndex, hv_om', hv_on', Int.ofNat_eq_natCast, Int.ofNat_lt]
  -- 17: real = tl.load(x_ptrs, mask=x_real_mask, other=0.0)
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr]
    refine safeOp_load_ptr_maskOther M none bounds _ (safeOp_ref ..) (safeOp_ref ..)
      (by rw [safeOp_broadcast, safeOp_castFloat]; exact safeOp_const ..)
      (ptrs := v_xptrs) (active := v_xrm)
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
      (by simp only [evalOp, State.setReg_same]) ?_
    intro ⟨mi, ni, _⟩ hi; rw [hv_xrm', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at hi
    rw [hv_xptrs']; exact (hXB mi.val ni.val mi.isLt ni.isLt hi.1).1 hi.2
  · dsimp only [evalExpr]
    exact evalOp_load_ptr_maskOther M none
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (by simp only [evalOp, State.setReg_same]; rfl)
      (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
  intro v_real hv_real
  -- 18: x_imag_mask
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt]
    exact ⟨⟨safeOp_expand1_ref .., trivial⟩, ⟨⟨trivial, safeOp_expand1_ref ..⟩, trivial⟩⟩
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric, numericLt,
      Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_xim hv_xim
  have hv_xim' : ∀ i : TileIndex [p.blockRows, p.blockColumns / 2],
      v_xim i = (decide ((s.pids 1 / cdiv) * p.blockRows + i.1.val < p.rows) &&
        decide ((s.pids 1 % cdiv) * p.blockColumns + 2 * i.2.1.val + 1 < p.columns)) := by
    intro ⟨mi, ni, _⟩; rw [hv_xim]
    simp only [bop, Broadcast.leftIndex_consR, Broadcast.rightIndex_consR, Broadcast.leftIndex_consL, Broadcast.rightIndex_consL,
      Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR, Broadcast.leftIndex_scalarL, Broadcast.rightIndex_scalarL,
      Broadcast.leftIndex_nil, Broadcast.rightIndex_nil,
      TileShape.insertAxis, TileShape.dropInsertedIndex, hv_om', hv_on', Int.ofNat_eq_natCast, Int.ofNat_lt]
    congr 1
    have hadd : (1 : Int) + (((s.pids 1 % cdiv) * p.blockColumns + 2 * ni.val : Nat) : Int) =
        (((s.pids 1 % cdiv) * p.blockColumns + 2 * ni.val + 1 : Nat) : Int) := by push_cast; ring
    simp only [hadd, Int.ofNat_lt]
  -- 19: imag = tl.load(x_ptrs + stride_x_n, mask=x_imag_mask, other=0.0)
  have hxim_ptr_ev : ∀ (u : State α), u.regs .ptr [p.blockRows, p.blockColumns / 2] "x_ptrs" = some v_xptrs →
      evalOp M none (.ptrAdd Broadcast.scalarR (.ref .ptr [p.blockRows, p.blockColumns / 2] "x_ptrs") (.constNat p.inputColumnStride)) u =
      some (fun i : TileIndex [p.blockRows, p.blockColumns / 2] =>
        (p.input, s.pids 0 * p.inputBatchStride +
          ((s.pids 1 / cdiv) * p.blockRows + i.1.val) * p.inputRowStride +
          ((s.pids 1 % cdiv) * p.blockColumns + 2 * i.2.1.val + 1) * p.inputColumnStride)) := by
    intro u hu; simp only [evalOp, hu, bop, Broadcast.scalarR, Bind.bind, Option.bind, Pure.pure]
    congr 1; funext ⟨mi, ni, _⟩
    simp only [bop, Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR, hv_xptrs']
    exact Prod.ext rfl (by ring)
  apply both_run_cons_assign_abs M bounds
  · simp only [Safety.safeExpr]
    refine safeOp_load_ptr_maskOther M none bounds _
      (by simp only [Safety.safeOp, safeOp_ref_eq, and_self]) (safeOp_ref ..)
      (by rw [safeOp_broadcast, safeOp_castFloat]; exact safeOp_const ..)
      (active := v_xim)
      (hxim_ptr_ev _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
      (by simp only [evalOp, State.setReg_same]) ?_
    intro ⟨mi, ni, _⟩ hi; rw [hv_xim', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at hi
    exact (hXB mi.val ni.val mi.isLt ni.isLt hi.1).2 hi.2
  · dsimp only [evalExpr]
    exact evalOp_load_ptr_maskOther M none
      (hxim_ptr_ev _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
      (by simp only [evalOp, State.setReg_same]; rfl)
      (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
  intro v_imag sA hv_imag hsAm _ _ _ hsA_imag hsAr_ne
  have hsA_pb : sA.regs .int [] "pid_batch" = some v_pb := by
    rw [hsAr_ne _ _ _ (by decide)]; simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]
  have hsA_pidm : sA.regs .int [] "pid_m" = some v_pidm := by
    rw [hsAr_ne _ _ _ (by decide)]; simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]
  have hsA_om : sA.regs .int [p.blockRows] "offs_m" = some v_om := by
    rw [hsAr_ne _ _ _ (by decide)]; simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]
  have hsA_on : sA.regs .int [p.blockColumns / 2] "offs_n" = some v_on := by
    rw [hsAr_ne _ _ _ (by decide)]; simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]
  have hsA_real : sA.regs FloatDType.fp32.toTileDType [p.blockRows, p.blockColumns / 2] "real" = some v_real := by
    rw [hsAr_ne _ _ _ (by decide)]; simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]
  -- 20: tl.debug_barrier()
  apply both_run_cons_debugBarrier M bounds
  -- 21: start_block = start_token_position + pid_m * BLOCK_SIZE_M
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
  · simp only [evalExpr, evalOp, hsA_pidm, bop, numeric, Broadcast.nil, Bind.bind, Option.bind, Pure.pure]; rfl
  intro v_sb hv_sb
  have hv_sb' : v_sb PUnit.unit = p.startToken + (((s.pids 1 / cdiv) * p.blockRows : Nat) : Int) := by
    rw [hv_sb]; simp only [bop, Broadcast.nil, hv_pidm', Int.ofNat_eq_natCast]; push_cast; ring
  -- 22..29: inlined frequencySource (__veritile_statement_jit_0..5)
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, safeOp_ref_eq]
  · simp only [evalExpr, evalOp, State.setReg_ne_name, hsA_on, String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_j0 hv_j0
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, safeOp_ref_eq]
  · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_j1 hv_j1
  -- 24: __veritile_statement_jit_3 (int) = offs_cn % 128
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
  · dsimp only [evalExpr]
    exact eval_truncMod_of_eq M none Broadcast.scalarR (.ref .int [p.blockColumns / 2] "__veritile_statement_jit_0")
      (.intRequire (.ne .int Broadcast.nil (.constInt (Int.ofNat 128)) (.constInt 0)) (.constInt (Int.ofNat 128))) _
      v_j0 (fun _ => (128 : Int))
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
      (by simp only [evalOp, bop, numericEq, TileShape.allIndices, List.all_cons, List.all_nil,
        Bind.bind, Option.bind, Pure.pure]; rfl)
  intro v_f0 hv_f0
  have hv_f0' : ∀ i : TileIndex [p.blockColumns / 2],
      v_f0 i = ((((s.pids 1 % cdiv) * p.blockColumns + 2 * i.1.val : Nat) : Int)).tmod 128 := by
    intro ⟨ni, _⟩; rw [hv_f0, hv_j0]
    simp only [bop, Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR, hv_on']
  -- 25: __veritile_statement_jit_3 (real) = freqs.to(float32) / 128
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeCompute, Safety.safeOp, ComputeDType.eraseDType, and_self]
  · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, State.setReg_same, State.setReg_ne_name,
      bop, numeric, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_f1 hv_f1
  -- 26: __veritile_statement_jit_3 (real) = pow(THETA, freqs)
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeCompute, Safety.safeOp, ComputeDType.eraseDType, and_self]
  · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, State.setReg_same,
      bop, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure]; rfl
  intro v_f2 hv_f2
  -- 27: __veritile_statement_jit_3 (real [M, K/2]) = (arange(0, M) + starting_idx)[:, None] / freqs[None, :]
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeCompute, Safety.safeOp, ComputeDType.eraseDType]
    exact ⟨(safeOp_expandDim ..).mpr (by rw [Safety.safeOp_unfold]; exact ⟨(safeOp_castNatToInt ..).mpr (safeOp_arange ..), safeOp_ref ..⟩),
           (safeOp_expandDim ..).mpr (safeOp_ref ..)⟩
  · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, State.setReg_same, State.setReg_ne_name,
      bop, numeric, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_f3 hv_f3
  -- 28, 29: __veritile_statement_jit_4 (cos), __veritile_statement_jit_5 (sin)
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeCompute, Safety.safeOp, ComputeDType.eraseDType]
  · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, State.setReg_same,
      Bind.bind, Option.bind, Pure.pure]; rfl
  intro v_j4 hv_j4
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeCompute, Safety.safeOp, ComputeDType.eraseDType]
  · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, State.setReg_same, State.setReg_ne_name,
      Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_j5 hv_j5
  -- 30, 31: cos, sin
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeCompute]; exact safeOp_ref ..
  · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, State.setReg_same, State.setReg_ne_name,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_cos hv_cos
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeCompute]; exact safeOp_ref ..
  · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, State.setReg_same, State.setReg_ne_name,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_sin hv_sin
  -- 32, 33: out_real, out_imag
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeCompute, Safety.safeOp]
    exact ⟨⟨(safeOp_castFloat ..).mpr (safeOp_ref ..), safeOp_ref ..⟩,
           ⟨(safeOp_castFloat ..).mpr (safeOp_ref ..), safeOp_ref ..⟩⟩
  · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, State.setReg_same, State.setReg_ne_name,
      hsA_real, hsA_imag, bop, numeric, ofFloat, toFloat, Bind.bind, Option.bind, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_or hv_or
  apply both_run_cons_assign_abs M bounds
  · simp only [Safety.safeExpr, Safety.safeCompute, Safety.safeOp]
    exact ⟨⟨(safeOp_castFloat ..).mpr (safeOp_ref ..), safeOp_ref ..⟩,
           ⟨(safeOp_castFloat ..).mpr (safeOp_ref ..), safeOp_ref ..⟩⟩
  · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, State.setReg_same, State.setReg_ne_name,
      hsA_real, hsA_imag, bop, numeric, ofFloat, toFloat, Bind.bind, Option.bind, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_oi sB hv_oi hsBm _ _ _ hsB_oi hsBr_ne
  have hsB_pb : sB.regs .int [] "pid_batch" = some v_pb := by
    rw [hsBr_ne _ _ _ (by decide)]; simp only [State.setReg_ne_name, hsA_pb, String.reduceEq, not_false_eq_true, ne_eq]
  have hsB_om : sB.regs .int [p.blockRows] "offs_m" = some v_om := by
    rw [hsBr_ne _ _ _ (by decide)]; simp only [State.setReg_ne_name, hsA_om, String.reduceEq, not_false_eq_true, ne_eq]
  have hsB_on : sB.regs .int [p.blockColumns / 2] "offs_n" = some v_on := by
    rw [hsBr_ne _ _ _ (by decide)]; simp only [State.setReg_ne_name, hsA_on, String.reduceEq, not_false_eq_true, ne_eq]
  have hsB_or : sB.regs .real [p.blockRows, p.blockColumns / 2] "out_real" = some v_or := by
    rw [hsBr_ne _ _ _ (by decide)]; simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]
  -- 34: tl.debug_barrier()
  apply both_run_cons_debugBarrier M bounds
  -- 35: out_ptrs
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, safeOp_castIntToNat]
    exact ⟨trivial, ⟨⟨⟨trivial, trivial⟩, ⟨trivial, safeOp_expand1_ref ..⟩⟩, ⟨trivial, safeOp_expand1_ref ..⟩⟩⟩
  · simp only [evalExpr, evalOp, hsB_pb, hsB_om, hsB_on, bop, numeric,
      Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure]; rfl
  intro v_optrs hv_optrs
  have hv_optrs' : ∀ i : TileIndex [p.blockRows, p.blockColumns / 2],
      v_optrs i = (p.output, s.pids 0 * p.outputBatchStride +
        ((s.pids 1 / cdiv) * p.blockRows + i.1.val) * p.outputRowStride +
        ((s.pids 1 % cdiv) * p.blockColumns + 2 * i.2.1.val) * p.outputColumnStride) := by
    intro ⟨mi, ni, _⟩; rw [hv_optrs]
    simp only [bop, Broadcast.leftIndex_scalarL, Broadcast.rightIndex_scalarL, Broadcast.leftIndex_consR, Broadcast.rightIndex_consR,
      Broadcast.leftIndex_consL, Broadcast.rightIndex_consL, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil,
      TileShape.insertAxis, TileShape.dropInsertedIndex, hv_pb', hv_om', hv_on', Nat.zero_add, Int.ofNat_eq_natCast]
    have hnat : ((s.pids 0 : Int) * (p.outputBatchStride : Int) +
        (p.outputRowStride : Int) * (((s.pids 1 / cdiv) * p.blockRows + mi.val : Nat) : Int) +
        (p.outputColumnStride : Int) * (((s.pids 1 % cdiv) * p.blockColumns + 2 * ni.val : Nat) : Int)).toNat =
        s.pids 0 * p.outputBatchStride + ((s.pids 1 / cdiv) * p.blockRows + mi.val) * p.outputRowStride +
        ((s.pids 1 % cdiv) * p.blockColumns + 2 * ni.val) * p.outputColumnStride := by
      have h : (s.pids 0 : Int) * (p.outputBatchStride : Int) +
          (p.outputRowStride : Int) * (((s.pids 1 / cdiv) * p.blockRows + mi.val : Nat) : Int) +
          (p.outputColumnStride : Int) * (((s.pids 1 % cdiv) * p.blockColumns + 2 * ni.val : Nat) : Int) =
          ((s.pids 0 * p.outputBatchStride + ((s.pids 1 / cdiv) * p.blockRows + mi.val) * p.outputRowStride +
            ((s.pids 1 % cdiv) * p.blockColumns + 2 * ni.val) * p.outputColumnStride : Nat) : Int) := by push_cast; ring
      rw [h]; rfl
    exact Prod.ext rfl hnat
  -- 36: out_real_mask
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt]
    exact ⟨⟨safeOp_expand1_ref .., trivial⟩, ⟨safeOp_expand1_ref .., trivial⟩⟩
  · simp only [evalExpr, evalOp, State.setReg_ne_name, hsB_om, hsB_on, bop, numericLt,
      Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_orm hv_orm
  have hv_orm' : ∀ i : TileIndex [p.blockRows, p.blockColumns / 2],
      v_orm i = (decide ((s.pids 1 / cdiv) * p.blockRows + i.1.val < p.rows) &&
        decide ((s.pids 1 % cdiv) * p.blockColumns + 2 * i.2.1.val < p.columns)) := by
    intro ⟨mi, ni, _⟩; rw [hv_orm]
    simp only [bop, Broadcast.leftIndex_consR, Broadcast.rightIndex_consR, Broadcast.leftIndex_consL, Broadcast.rightIndex_consL,
      Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil,
      TileShape.insertAxis, TileShape.dropInsertedIndex, hv_om', hv_on', Int.ofNat_eq_natCast, Int.ofNat_lt]
  -- 37: store out_real
  apply both_run_cons_store_abs M bounds
  · refine stepSafe_store_ptr_mask M bounds _ (safeOp_ref ..)
      (by simp only [Safety.safeExpr, safeOp_castFloat, safeOp_withPrecision]; exact safeOp_ref ..)
      (safeOp_ref ..) (ptrs := v_optrs) (active := v_orm)
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
      (by simp only [evalOp, State.setReg_same]) ?_
    intro ⟨mi, ni, _⟩ hi; rw [hv_orm', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at hi
    rw [hv_optrs']; exact (hOutB mi.val ni.val mi.isLt ni.isLt hi.1).1 hi.2
  · exact step_store_ptr_mask_eq M
      (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (by simp only [evalExpr, evalOp, State.setReg_ne_name, FloatDType.toTileDType, hsB_or, ofFloat, toFloat,
        Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (by simp only [evalOp, State.setReg_same]; rfl)
  intro s1 m1 hm1 hs1m hs1r _ _ _
  -- 38: out_imag_mask
  apply both_run_cons_assign M bounds
  · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt]
    exact ⟨⟨safeOp_expand1_ref .., trivial⟩, ⟨⟨trivial, safeOp_expand1_ref ..⟩, trivial⟩⟩
  · simp only [evalExpr, evalOp, hs1r, State.setReg_ne_name, hsB_om, hsB_on, bop, numeric, numericLt,
      Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
      String.reduceEq, not_false_eq_true, ne_eq]; rfl
  intro v_oim hv_oim
  have hv_oim' : ∀ i : TileIndex [p.blockRows, p.blockColumns / 2],
      v_oim i = (decide ((s.pids 1 / cdiv) * p.blockRows + i.1.val < p.rows) &&
        decide ((s.pids 1 % cdiv) * p.blockColumns + 2 * i.2.1.val + 1 < p.columns)) := by
    intro ⟨mi, ni, _⟩; rw [hv_oim]
    simp only [bop, Broadcast.leftIndex_consR, Broadcast.rightIndex_consR, Broadcast.leftIndex_consL, Broadcast.rightIndex_consL,
      Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR, Broadcast.leftIndex_scalarL, Broadcast.rightIndex_scalarL,
      Broadcast.leftIndex_nil, Broadcast.rightIndex_nil,
      TileShape.insertAxis, TileShape.dropInsertedIndex, hv_om', hv_on', Int.ofNat_eq_natCast, Int.ofNat_lt]
    congr 1
    have hadd : (1 : Int) + (((s.pids 1 % cdiv) * p.blockColumns + 2 * ni.val : Nat) : Int) =
        (((s.pids 1 % cdiv) * p.blockColumns + 2 * ni.val + 1 : Nat) : Int) := by push_cast; ring
    simp only [hadd, Int.ofNat_lt]
  -- 39: store out_imag
  have hoim_ptr_ev : ∀ (u : State α), u.regs .ptr [p.blockRows, p.blockColumns / 2] "out_ptrs" = some v_optrs →
      evalOp M none (.ptrAdd Broadcast.scalarR (.ref .ptr [p.blockRows, p.blockColumns / 2] "out_ptrs") (.constNat p.outputColumnStride)) u =
      some (fun i : TileIndex [p.blockRows, p.blockColumns / 2] =>
        (p.output, s.pids 0 * p.outputBatchStride +
          ((s.pids 1 / cdiv) * p.blockRows + i.1.val) * p.outputRowStride +
          ((s.pids 1 % cdiv) * p.blockColumns + 2 * i.2.1.val + 1) * p.outputColumnStride)) := by
    intro u hu; simp only [evalOp, hu, bop, Broadcast.scalarR, Bind.bind, Option.bind, Pure.pure]
    congr 1; funext ⟨mi, ni, _⟩
    simp only [bop, Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR, hv_optrs']
    exact Prod.ext rfl (by ring)
  apply both_run_cons_store_abs M bounds
  · refine stepSafe_store_ptr_mask M bounds _
      (by simp only [Safety.safeOp, safeOp_ref_eq, and_self])
      (by simp only [Safety.safeExpr, safeOp_castFloat, safeOp_withPrecision]; exact safeOp_ref ..)
      (safeOp_ref ..) (active := v_oim)
      (hoim_ptr_ev _ (by simp only [State.setReg_same, State.setReg_ne_name, hs1r, String.reduceEq, not_false_eq_true, ne_eq]))
      (by simp only [evalOp, State.setReg_same]) ?_
    intro ⟨mi, ni, _⟩ hi; rw [hv_oim', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at hi
    exact (hOutB mi.val ni.val mi.isLt ni.isLt hi.1).2 hi.2
  · exact step_store_ptr_mask_eq M
      (hoim_ptr_ev _ (by simp only [State.setReg_same, State.setReg_ne_name, hs1r, String.reduceEq, not_false_eq_true, ne_eq]))
      (by simp only [evalExpr, evalOp, hs1r, State.setReg_ne_name, FloatDType.toTileDType, hsB_oi, ofFloat, toFloat,
        Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      (by simp only [evalOp, State.setReg_same]; rfl)
  intro s2 m2 hm2 hs2m _ _ _ _
  simp only [State.setReg_mem, hsBm, hsAm] at hm1
  simp only [State.setReg_mem, hs1m] at hm2
  -- Helper showing cos/sin values match rbeOpaqueCosSin
  have hcs_eq : ∀ (mi : Fin p.blockRows) (ni : Fin (p.blockColumns / 2)),
      let idx : TileIndex [p.blockRows, p.blockColumns / 2] := (mi, ni, PUnit.unit)
      v_cos idx = (rbeOpaqueCosSin M p.theta p.startToken ((s.pids 1 / cdiv) * p.blockRows + mi.val)
        ((s.pids 1 % cdiv) * p.blockColumns + 2 * ni.val)).1 ∧
      v_sin idx = (rbeOpaqueCosSin M p.theta p.startToken ((s.pids 1 / cdiv) * p.blockRows + mi.val)
        ((s.pids 1 % cdiv) * p.blockColumns + 2 * ni.val)).2 := by
    intro mi ni
    have hrow : (mi.val : Int) + (p.startToken + (((s.pids 1 / cdiv) * p.blockRows : Nat) : Int)) =
        p.startToken + ((((s.pids 1 / cdiv) * p.blockRows + mi.val : Nat) : Int)) := by push_cast; ring
    constructor
    · simp only [rbeOpaqueCosSin, hv_cos, hv_j4, hv_f3, hv_f2, hv_f1, hv_j1, Function.comp,
        bop, Broadcast.leftIndex_consR, Broadcast.rightIndex_consR, Broadcast.leftIndex_consL, Broadcast.rightIndex_consL,
        Broadcast.leftIndex_scalarL, Broadcast.rightIndex_scalarL, Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR,
        Broadcast.leftIndex_nil, Broadcast.rightIndex_nil, TileShape.insertAxis, TileShape.dropInsertedIndex,
        hv_f0', hv_sb', Int.ofNat_eq_natCast, hrow]
    · simp only [rbeOpaqueCosSin, hv_sin, hv_j5, hv_f3, hv_f2, hv_f1, hv_j1, Function.comp,
        bop, Broadcast.leftIndex_consR, Broadcast.rightIndex_consR, Broadcast.leftIndex_consL, Broadcast.rightIndex_consL,
        Broadcast.leftIndex_scalarL, Broadcast.rightIndex_scalarL, Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR,
        Broadcast.leftIndex_nil, Broadcast.rightIndex_nil, TileShape.insertAxis, TileShape.dropInsertedIndex,
        hv_f0', hv_sb', Int.ofNat_eq_natCast, hrow]
  refine both_run_nil M bounds ⟨?_, ?_, ?_⟩
  · -- Frame
    intro r o hnot; rw [hs2m]
    have h2 : m2 r o = m1 r o := by
      rw [hm2]; apply memFold_frame; intro ⟨mi, ni, _⟩ _ ha
      rw [hv_oim', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at ha
      by_contra hc; push Not at hc; apply hnot
      exact ⟨hc.1, mi.val, ni.val, mi.isLt, ni.isLt, ha.1, Or.inr ⟨by dsimp only [cdiv] at ha; omega, hc.2⟩⟩
    have h1 : m1 r o = s.mem r o := by
      rw [hm1]; apply memFold_frame; intro ⟨mi, ni, _⟩ _ ha
      rw [hv_orm', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at ha
      by_contra hc; push Not at hc; apply hnot
      rw [hv_optrs'] at hc
      exact ⟨hc.1, mi.val, ni.val, mi.isLt, ni.isLt, ha.1, Or.inl ⟨ha.2, hc.2⟩⟩
    exact h2.trans h1
  · -- Real readback
    intro mi ni hmi hni hrow hcol
    change (s.pids 1 / cdiv) * p.blockRows + mi < p.rows at hrow
    change (s.pids 1 % cdiv) * p.blockColumns + 2 * ni < p.columns at hcol
    let idx : TileIndex [p.blockRows, p.blockColumns / 2] := (⟨mi, hmi⟩, ⟨ni, hni⟩, PUnit.unit)
    have ha : v_orm idx = Bool.true := by rw [hv_orm']; simp only [idx, hrow, hcol, decide_true, Bool.and_self]
    have hrb1 : m1 p.output (s.pids 0 * p.outputBatchStride + ((s.pids 1 / cdiv) * p.blockRows + mi) * p.outputRowStride +
        ((s.pids 1 % cdiv) * p.blockColumns + 2 * ni) * p.outputColumnStride) =
        Cell.mk .fp32 (M.cast none .real .fp32 (v_or idx)) := by
      have h1 := memFold_readback_tile v_orm v_optrs (fun i => Cell.mk .fp32 (M.cast none .real .fp32 (v_or i))) s.mem idx ha (by
        intro ⟨mi', ni', _⟩ haj hEq
        rw [hv_orm', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at haj; dsimp only at haj
        have hEq2 := congrArg Prod.snd hEq; dsimp only [idx] at hEq2; rw [hv_optrs', hv_optrs'] at hEq2; dsimp only at hEq2
        have ⟨_, hmr, hcr⟩ := halfSplit3_inj hocs hors hobs haj.1 hrow haj.2 hcol hEq2
        exact Prod.ext (Fin.ext (by dsimp only [idx]; omega)) (Prod.ext (Fin.ext (by dsimp only [idx]; omega)) rfl))
      dsimp only at h1; rw [hv_optrs'] at h1; rw [hm1]; exact h1
    have h21 : m2 p.output (s.pids 0 * p.outputBatchStride + ((s.pids 1 / cdiv) * p.blockRows + mi) * p.outputRowStride +
        ((s.pids 1 % cdiv) * p.blockColumns + 2 * ni) * p.outputColumnStride) =
        m1 p.output (s.pids 0 * p.outputBatchStride + ((s.pids 1 / cdiv) * p.blockRows + mi) * p.outputRowStride +
        ((s.pids 1 % cdiv) * p.blockColumns + 2 * ni) * p.outputColumnStride) := by
      rw [hm2]; apply memFold_frame; intro ⟨mi', ni', _⟩ _ haj
      rw [hv_oim', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at haj; dsimp only at haj
      right; dsimp only; intro hEq
      have ⟨_, _, hcr⟩ := halfSplit3_inj hocs hors hobs hrow haj.1 hcol haj.2 hEq
      omega
    rw [hs2m, h21, hrb1]; congr 1
    have hcs := hcs_eq ⟨mi, hmi⟩ ⟨ni, hni⟩
    have hrea : v_real idx = (s.mem p.input (s.pids 0 * p.inputBatchStride +
        ((s.pids 1 / cdiv) * p.blockRows + mi) * p.inputRowStride +
        ((s.pids 1 % cdiv) * p.blockColumns + 2 * ni) * p.inputColumnStride)).read .fp32 := by
      rw [hv_real]; simp only [idx, State.setReg_mem, hv_xrm', hv_xptrs', hrow, hcol, decide_true, Bool.and_self, ↓reduceIte, FloatDType.toTileDType]
    have hima : v_imag idx = if (s.pids 1 % cdiv) * p.blockColumns + 2 * ni + 1 < p.columns then
        (s.mem p.input (s.pids 0 * p.inputBatchStride + ((s.pids 1 / cdiv) * p.blockRows + mi) * p.inputRowStride +
          ((s.pids 1 % cdiv) * p.blockColumns + 2 * ni + 1) * p.inputColumnStride)).read .fp32
        else M.cast none .real .fp32 (M.literal none .real 0.0) := by
      rw [hv_imag]; simp only [idx, State.setReg_mem, hv_xim', hrow, decide_true, Bool.true_and, ofFloat, toFloat, id_eq, FloatDType.toTileDType]
      by_cases hc : (s.pids 1 % cdiv) * p.blockColumns + 2 * ni + 1 < p.columns
      · simp only [hc, decide_true, ↓reduceIte]
      · simp only [hc, decide_false, Bool.false_eq_true, ↓reduceIte]
    change M.cast none .real .fp32 (v_or idx) =
      (rbeOpaquePair M p s (s.pids 0) ((s.pids 1 / cdiv) * p.blockRows + mi) ((s.pids 1 % cdiv) * p.blockColumns + 2 * ni)).1
    simp only [rbeOpaquePair, hv_or, bop, Broadcast.leftIndex_consSame, Broadcast.leftIndex_nil,
      Broadcast.rightIndex_consSame, Broadcast.rightIndex_nil, id_eq, hrow, hcol, and_self, ↓reduceIte]
    rw [hrea, hima, hcs.1, hcs.2]
    by_cases hc : (s.pids 1 % cdiv) * p.blockColumns + 2 * ni + 1 < p.columns
    · simp only [hc, true_and, ↓reduceIte]
    · simp only [hc, and_false, ↓reduceIte]
  · -- Imag readback
    intro mi ni hmi hni hrow hcol
    change (s.pids 1 / cdiv) * p.blockRows + mi < p.rows at hrow
    change 1 + ((s.pids 1 % cdiv) * p.blockColumns + 2 * ni) < p.columns at hcol
    let idx : TileIndex [p.blockRows, p.blockColumns / 2] := (⟨mi, hmi⟩, ⟨ni, hni⟩, PUnit.unit)
    have hcol' : (s.pids 1 % cdiv) * p.blockColumns + 2 * ni + 1 < p.columns := by omega
    have hcol0 : (s.pids 1 % cdiv) * p.blockColumns + 2 * ni < p.columns := by omega
    have ha : v_oim idx = Bool.true := by rw [hv_oim']; simp only [idx, hrow, hcol', decide_true, Bool.and_self]
    have hrb2 : m2 p.output (s.pids 0 * p.outputBatchStride + ((s.pids 1 / cdiv) * p.blockRows + mi) * p.outputRowStride +
        ((s.pids 1 % cdiv) * p.blockColumns + 2 * ni + 1) * p.outputColumnStride) =
        Cell.mk .fp32 (M.cast none .real .fp32 (v_oi idx)) := by
      have h2 := memFold_readback_tile v_oim
        (fun i : TileIndex [p.blockRows, p.blockColumns / 2] =>
          (p.output, s.pids 0 * p.outputBatchStride + ((s.pids 1 / cdiv) * p.blockRows + i.1.val) * p.outputRowStride +
            ((s.pids 1 % cdiv) * p.blockColumns + 2 * i.2.1.val + 1) * p.outputColumnStride))
        (fun i => Cell.mk .fp32 (M.cast none .real .fp32 (v_oi i))) m1 idx ha (by
          intro ⟨mi', ni', _⟩ haj hEq
          rw [hv_oim', Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at haj; dsimp only at haj
          have hEq2 := congrArg Prod.snd hEq; dsimp only [idx] at hEq2
          have ⟨_, hmr, hcr⟩ := halfSplit3_inj hocs hors hobs haj.1 hrow haj.2 hcol' hEq2
          exact Prod.ext (Fin.ext (by dsimp only [idx]; omega)) (Prod.ext (Fin.ext (by dsimp only [idx]; omega)) rfl))
      dsimp only at h2; rw [hm2]; exact h2
    rw [hs2m, hrb2]; congr 1
    have hcs := hcs_eq ⟨mi, hmi⟩ ⟨ni, hni⟩
    have hrea : v_real idx = (s.mem p.input (s.pids 0 * p.inputBatchStride +
        ((s.pids 1 / cdiv) * p.blockRows + mi) * p.inputRowStride +
        ((s.pids 1 % cdiv) * p.blockColumns + 2 * ni) * p.inputColumnStride)).read .fp32 := by
      rw [hv_real]; simp only [idx, State.setReg_mem, hv_xrm', hv_xptrs', hrow, hcol0, decide_true, Bool.and_self, ↓reduceIte, FloatDType.toTileDType]
    have hima : v_imag idx = (s.mem p.input (s.pids 0 * p.inputBatchStride +
        ((s.pids 1 / cdiv) * p.blockRows + mi) * p.inputRowStride +
        ((s.pids 1 % cdiv) * p.blockColumns + 2 * ni + 1) * p.inputColumnStride)).read .fp32 := by
      rw [hv_imag]; simp only [idx, State.setReg_mem, hv_xim', hrow, hcol', decide_true, Bool.and_self, ↓reduceIte, FloatDType.toTileDType]
    change M.cast none .real .fp32 (v_oi idx) =
      (rbeOpaquePair M p s (s.pids 0) ((s.pids 1 / cdiv) * p.blockRows + mi) ((s.pids 1 % cdiv) * p.blockColumns + 2 * ni)).2
    simp only [rbeOpaquePair, hv_oi, bop, Broadcast.leftIndex_consSame, Broadcast.leftIndex_nil,
      Broadcast.rightIndex_consSame, Broadcast.rightIndex_nil, id_eq, hrow, hcol0, hcol', and_self, ↓reduceIte]
    rw [hrea, hima, hcs.1, hcs.2]

/-- **Row 3 (`rbe_triton_transform`):** structural opaque-FP theorem directly on
`RbeTritonTransformCheckedLaunch.source`. -/
theorem rbeTritonTransform_structural {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat)
    (p : VeriTile.Bench.Repairs.RbeTritonTransform.Source.Parameters)
    (numBatches numTiles : Nat)
    (hK : 0 < p.columns) (hbk : 0 < p.blockColumns) (hbkEven : p.blockColumns % 2 = 0)
    (hocs : 0 < p.outputColumnStride)
    (hors : p.columns * p.outputColumnStride ≤ p.outputRowStride)
    (hobs : p.rows * p.outputRowStride ≤ p.outputBatchStride)
    (s : State α)
    (hXB : ∀ b pid mi ni, b < numBatches → pid < numTiles → mi < p.blockRows → ni < p.blockColumns / 2 →
      let cdiv := rbeCdiv p.columns p.blockColumns
      let row := (pid / cdiv) * p.blockRows + mi
      let col := (pid % cdiv) * p.blockColumns + 2 * ni
      row < p.rows →
      (col < p.columns → b * p.inputBatchStride + row * p.inputRowStride + col * p.inputColumnStride < bounds p.input) ∧
      (col + 1 < p.columns → b * p.inputBatchStride + row * p.inputRowStride + (col + 1) * p.inputColumnStride < bounds p.input))
    (hOutB : ∀ b pid mi ni, b < numBatches → pid < numTiles → mi < p.blockRows → ni < p.blockColumns / 2 →
      let cdiv := rbeCdiv p.columns p.blockColumns
      let row := (pid / cdiv) * p.blockRows + mi
      let col := (pid % cdiv) * p.blockColumns + 2 * ni
      row < p.rows →
      (col < p.columns → b * p.outputBatchStride + row * p.outputRowStride + col * p.outputColumnStride < bounds p.output) ∧
      (col + 1 < p.columns → b * p.outputBatchStride + row * p.outputRowStride + (col + 1) * p.outputColumnStride < bounds p.output)) :
    let jobs := rbeJobs M p numBatches numTiles
    let writes := rbeGridWrites M p numBatches numTiles
    (∀ i : Fin jobs.length, jobs[i].Safe bounds s) ∧
    ∃ final, Nonempty (OrdinaryRun jobs writes s final) ∧
      (∀ r o, (∀ i : Fin jobs.length, ¬ writes i r o) → final.mem r o = s.mem r o) ∧
      (∀ b pid mi ni, b < numBatches → pid < numTiles → mi < p.blockRows → ni < p.blockColumns / 2 →
        (pid / rbeCdiv p.columns p.blockColumns) * p.blockRows + mi < p.rows →
        (pid % rbeCdiv p.columns p.blockColumns) * p.blockColumns + 2 * ni < p.columns →
        final.mem p.output (b * p.outputBatchStride +
          ((pid / rbeCdiv p.columns p.blockColumns) * p.blockRows + mi) * p.outputRowStride +
          ((pid % rbeCdiv p.columns p.blockColumns) * p.blockColumns + 2 * ni) * p.outputColumnStride) =
          Cell.mk .fp32 (rbeOpaquePair M p s b
            ((pid / rbeCdiv p.columns p.blockColumns) * p.blockRows + mi)
            ((pid % rbeCdiv p.columns p.blockColumns) * p.blockColumns + 2 * ni)).1) ∧
      (∀ b pid mi ni, b < numBatches → pid < numTiles → mi < p.blockRows → ni < p.blockColumns / 2 →
        (pid / rbeCdiv p.columns p.blockColumns) * p.blockRows + mi < p.rows →
        (pid % rbeCdiv p.columns p.blockColumns) * p.blockColumns + 2 * ni + 1 < p.columns →
        final.mem p.output (b * p.outputBatchStride +
          ((pid / rbeCdiv p.columns p.blockColumns) * p.blockRows + mi) * p.outputRowStride +
          ((pid % rbeCdiv p.columns p.blockColumns) * p.blockColumns + 2 * ni + 1) * p.outputColumnStride) =
          Cell.mk .fp32 (rbeOpaquePair M p s b
            ((pid / rbeCdiv p.columns p.blockColumns) * p.blockRows + mi)
            ((pid % rbeCdiv p.columns p.blockColumns) * p.blockColumns + 2 * ni)).2) := by
  intro jobs writes
  let cdiv := rbeCdiv p.columns p.blockColumns
  have hcdivPos : 0 < cdiv := Nat.div_pos (by omega) hbk
  have hlen : jobs.length = (coords2D numBatches numTiles).length := List.length_map _
  have hper : ∀ i : Fin jobs.length,
      let c := (coords2D numBatches numTiles)[i.val]'(hlen ▸ i.isLt)
      jobs[i].Safe bounds s ∧
      ∃ f, jobs[i].run s = some f ∧
        (∀ r o, ¬ writes i r o → f.mem r o = s.mem r o) ∧
        (∀ mi ni, mi < p.blockRows → ni < p.blockColumns / 2 →
          (c.2 / cdiv) * p.blockRows + mi < p.rows → (c.2 % cdiv) * p.blockColumns + 2 * ni < p.columns →
          f.mem p.output (c.1 * p.outputBatchStride + ((c.2 / cdiv) * p.blockRows + mi) * p.outputRowStride +
            ((c.2 % cdiv) * p.blockColumns + 2 * ni) * p.outputColumnStride) =
            Cell.mk .fp32 (rbeOpaquePair M p s c.1 ((c.2 / cdiv) * p.blockRows + mi) ((c.2 % cdiv) * p.blockColumns + 2 * ni)).1) ∧
        (∀ mi ni, mi < p.blockRows → ni < p.blockColumns / 2 →
          (c.2 / cdiv) * p.blockRows + mi < p.rows → 1 + ((c.2 % cdiv) * p.blockColumns + 2 * ni) < p.columns →
          f.mem p.output (c.1 * p.outputBatchStride + ((c.2 / cdiv) * p.blockRows + mi) * p.outputRowStride +
            ((c.2 % cdiv) * p.blockColumns + 2 * ni + 1) * p.outputColumnStride) =
            Cell.mk .fp32 (rbeOpaquePair M p s c.1 ((c.2 / cdiv) * p.blockRows + mi) ((c.2 % cdiv) * p.blockColumns + 2 * ni)).2) := by
    intro i
    let c := (coords2D numBatches numTiles)[i.val]'(hlen ▸ i.isLt)
    have hcmem : c ∈ coords2D numBatches numTiles := List.getElem_mem _
    have ⟨hb_lt, hp_lt⟩ := mem_coords2D.mp hcmem
    have hjob : jobs[i] = mkInvocation M (VeriTile.Bench.Repairs.RbeTritonTransformCheckedLaunch.source p)
        (fun a => if a = 0 then c.1 else if a = 1 then c.2 else 0) := List.getElem_map _
    rw [hjob]
    have h1 := rbe_exec M bounds p hK hbk hbkEven hocs hors hobs
      ((mkInvocation M (VeriTile.Bench.Repairs.RbeTritonTransformCheckedLaunch.source p)
        (fun a => if a = 0 then c.1 else if a = 1 then c.2 else 0)).initial s)
      (fun mi ni hmi hni hrow => by
        simp only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] at hrow ⊢
        exact hXB c.1 c.2 mi ni hb_lt hp_lt hmi hni hrow)
      (fun mi ni hmi hni hrow => by
        simp only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] at hrow ⊢
        exact hOutB c.1 c.2 mi ni hb_lt hp_lt hmi hni hrow)
    refine ⟨h1.1, ?_⟩
    obtain ⟨f, hf, hfr, hrbR, hrbI⟩ := h1.2
    refine ⟨f, hf, ?_, ?_, ?_⟩
    · intro r o hnot
      have := hfr r o (by simpa only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using hnot)
      simpa only [mkInvocation_initial_mem] using this
    · intro mi ni hmi hni hrow hcol
      simpa only [mkInvocation_initial_pids, mkInvocation_initial_mem, ↓reduceIte, show (1 : Nat) ≠ 0 by decide, rbeOpaquePair] using
        hrbR mi ni hmi hni (by simpa only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using hrow)
          (by simpa only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using hcol)
    · intro mi ni hmi hni hrow hcol
      simpa only [mkInvocation_initial_pids, mkInvocation_initial_mem, ↓reduceIte, show (1 : Nat) ≠ 0 by decide, rbeOpaquePair] using
        hrbI mi ni hmi hni (by simpa only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using hrow)
          (by simpa only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using hcol)
  have hdisj : ∀ i j : Fin jobs.length, ∀ r o, writes i r o → writes j r o → i = j := by
    intro i j r o wi wj
    dsimp only [writes, rbeGridWrites, rbeProgramWrites] at wi wj
    set c₁ := (coords2D numBatches numTiles)[i.val]'(hlen ▸ i.isLt)
    set c₂ := (coords2D numBatches numTiles)[j.val]'(hlen ▸ j.isLt)
    obtain ⟨_, mi1, ni1, hmi1, hni1, hr1, hc1⟩ := wi
    obtain ⟨_, mi2, ni2, hmi2, hni2, hr2, hc2⟩ := wj
    have hci : ∀ (col1 col2 : Nat), col1 < p.columns → col2 < p.columns →
        c₁.1 * p.outputBatchStride + (c₁.2 / cdiv * p.blockRows + mi1) * p.outputRowStride + col1 * p.outputColumnStride =
        c₂.1 * p.outputBatchStride + (c₂.2 / cdiv * p.blockRows + mi2) * p.outputRowStride + col2 * p.outputColumnStride →
        c₁.1 = c₂.1 ∧ c₁.2 / cdiv = c₂.2 / cdiv ∧ col1 = col2 := by
      intro col1 col2 h1 h2 heq
      have ⟨hb, hr, hc⟩ := halfSplit3_inj hocs hors hobs hr1 hr2 h1 h2 heq
      exact ⟨hb, (stride2_inj hmi1 hmi2 hr).1, hc⟩
    have hc_eq : c₁ = c₂ := by
      have hpar : ∀ a k, (a * p.blockColumns + 2 * k) % 2 = 0 := fun a k => by
        rw [Nat.add_mod, Nat.mul_mod, hbkEven]; omega
      have hpar1 : ∀ a k, (a * p.blockColumns + 2 * k + 1) % 2 = 1 := fun a k => by
        rw [Nat.add_mod, hpar]
      rcases hc1 with ⟨h1, ho1⟩ | ⟨h1, ho1⟩ <;> rcases hc2 with ⟨h2, ho2⟩ | ⟨h2, ho2⟩
      · have ⟨hb, hm, hc⟩ := hci _ _ h1 h2 (ho1.symm.trans ho2)
        have hmod : c₁.2 % cdiv = c₂.2 % cdiv :=
          (stride2_inj (by omega : 2 * ni1 < p.blockColumns) (by omega : 2 * ni2 < p.blockColumns) hc).1
        exact Prod.ext hb (by rw [← Nat.div_add_mod c₁.2 cdiv, ← Nat.div_add_mod c₂.2 cdiv, hm, hmod])
      · have ⟨_, _, hc⟩ := hci _ _ h1 (by omega) (ho1.symm.trans ho2)
        have h2p := congrArg (· % 2) hc; dsimp only at h2p; rw [hpar, hpar1] at h2p; omega
      · have ⟨_, _, hc⟩ := hci _ _ (by omega) h2 (ho1.symm.trans ho2)
        have h2p := congrArg (· % 2) hc; dsimp only at h2p; rw [hpar1, hpar] at h2p; omega
      · have ⟨hb, hm, hc⟩ := hci _ _ (by omega) (by omega) (ho1.symm.trans ho2)
        have hmod : c₁.2 % cdiv = c₂.2 % cdiv :=
          (stride2_inj (by omega : 2 * ni1 + 1 < p.blockColumns) (by omega : 2 * ni2 + 1 < p.blockColumns)
            (by omega : c₁.2 % cdiv * p.blockColumns + (2 * ni1 + 1) = c₂.2 % cdiv * p.blockColumns + (2 * ni2 + 1))).1
        exact Prod.ext hb (by rw [← Nat.div_add_mod c₁.2 cdiv, ← Nat.div_add_mod c₂.2 cdiv, hm, hmod])
    exact Fin.ext ((List.Nodup.getElem_inj_iff (coords2D_nodup numBatches numTiles)).mp hc_eq)
  let rows : Fin jobs.length → State α := fun i => Classical.choose (hper i).2
  have hrows_spec : ∀ i : Fin jobs.length,
      let c := (coords2D numBatches numTiles)[i.val]'(hlen ▸ i.isLt)
      jobs[i].run s = some (rows i) ∧
      (∀ r o, ¬ writes i r o → (rows i).mem r o = s.mem r o) ∧
      (∀ mi ni, mi < p.blockRows → ni < p.blockColumns / 2 →
        (c.2 / cdiv) * p.blockRows + mi < p.rows → (c.2 % cdiv) * p.blockColumns + 2 * ni < p.columns →
        (rows i).mem p.output (c.1 * p.outputBatchStride + ((c.2 / cdiv) * p.blockRows + mi) * p.outputRowStride +
          ((c.2 % cdiv) * p.blockColumns + 2 * ni) * p.outputColumnStride) =
          Cell.mk .fp32 (rbeOpaquePair M p s c.1 ((c.2 / cdiv) * p.blockRows + mi) ((c.2 % cdiv) * p.blockColumns + 2 * ni)).1) ∧
      (∀ mi ni, mi < p.blockRows → ni < p.blockColumns / 2 →
        (c.2 / cdiv) * p.blockRows + mi < p.rows → 1 + ((c.2 % cdiv) * p.blockColumns + 2 * ni) < p.columns →
        (rows i).mem p.output (c.1 * p.outputBatchStride + ((c.2 / cdiv) * p.blockRows + mi) * p.outputRowStride +
          ((c.2 % cdiv) * p.blockColumns + 2 * ni + 1) * p.outputColumnStride) =
          Cell.mk .fp32 (rbeOpaquePair M p s c.1 ((c.2 / cdiv) * p.blockRows + mi) ((c.2 % cdiv) * p.blockColumns + 2 * ni)).2) :=
    fun i => Classical.choose_spec (hper i).2
  let ordRun := OrdinaryRun.of_rows jobs writes s rows
    (fun i => (hrows_spec i).1) (fun i r o h => (hrows_spec i).2.1 r o h) hdisj
  refine ⟨fun i => (hper i).1, OrdinaryRun.merge writes s rows, ⟨ordRun⟩, ordRun.frame, ?_, ?_⟩
  · intro b pid mi ni hb hp hmi hni hrow hcol
    obtain ⟨idx, hidx_lt, hidx_eq⟩ := List.mem_iff_getElem.mp (mem_coords2D.mpr ⟨hb, hp⟩)
    let i : Fin jobs.length := ⟨idx, hlen.symm ▸ hidx_lt⟩
    have hw : writes i p.output (b * p.outputBatchStride + ((pid / cdiv) * p.blockRows + mi) * p.outputRowStride +
        ((pid % cdiv) * p.blockColumns + 2 * ni) * p.outputColumnStride) := by
      dsimp only [writes, rbeGridWrites, rbeProgramWrites]; rw [hidx_eq]
      exact ⟨rfl, mi, ni, hmi, hni, hrow, Or.inl ⟨hcol, rfl⟩⟩
    have hrb := (hrows_spec i).2.2.1 mi ni hmi hni (by rw [hidx_eq]; exact hrow) (by rw [hidx_eq]; exact hcol)
    simp only [i, hidx_eq] at hrb
    exact (ordRun.readback i p.output _ hw).trans hrb
  · intro b pid mi ni hb hp hmi hni hrow hcol
    obtain ⟨idx, hidx_lt, hidx_eq⟩ := List.mem_iff_getElem.mp (mem_coords2D.mpr ⟨hb, hp⟩)
    let i : Fin jobs.length := ⟨idx, hlen.symm ▸ hidx_lt⟩
    have hw : writes i p.output (b * p.outputBatchStride + ((pid / cdiv) * p.blockRows + mi) * p.outputRowStride +
        ((pid % cdiv) * p.blockColumns + 2 * ni + 1) * p.outputColumnStride) := by
      dsimp only [writes, rbeGridWrites, rbeProgramWrites]; rw [hidx_eq]
      exact ⟨rfl, mi, ni, hmi, hni, hrow, Or.inr ⟨by dsimp only; omega, rfl⟩⟩
    have hrb := (hrows_spec i).2.2.2 mi ni hmi hni (by rw [hidx_eq]; exact hrow) (by rw [hidx_eq]; dsimp only [cdiv]; omega)
    simp only [i, hidx_eq] at hrb
    exact (ordRun.readback i p.output _ hw).trans hrb

/-- **Row 3 concrete zero-binder witness (`rbe_triton_transform`):**
2 batches × 2 tiles (rows = 4, cols = 4, blockRows = 2, blockCols = 4). -/
theorem rbeTritonTransform_witness :
    let params : VeriTile.Bench.Repairs.RbeTritonTransform.Source.Parameters :=
      ⟨"x", "out", 4, 4, 16, 4, 1, 16, 4, 1, 0, 10000, 2, 4⟩
    let initSt : State Unit := unitState (fun _ _ => .mk .fp32 ())
    let jobs := rbeJobs unitAlg params 2 2
    let writes := rbeGridWrites unitAlg params 2 2
    (∀ i : Fin jobs.length, jobs[i].Safe (fun _ => 64) initSt) ∧
    ∃ final, Nonempty (OrdinaryRun jobs writes initSt final) ∧
      (∀ r o, (∀ i : Fin jobs.length, ¬ writes i r o) → final.mem r o = initSt.mem r o) := by
  let params : VeriTile.Bench.Repairs.RbeTritonTransform.Source.Parameters :=
    ⟨"x", "out", 4, 4, 16, 4, 1, 16, 4, 1, 0, 10000, 2, 4⟩
  let initSt : State Unit := unitState (fun _ _ => .mk .fp32 ())
  have h := rbeTritonTransform_structural unitAlg (fun _ => 64) params 2 2
    (by dsimp only [params]; omega)
    (by dsimp only [params]; omega) (by decide)
    (by dsimp only [params]; omega) (by dsimp only [params]; omega)
    (by dsimp only [params]; omega) initSt
    (fun b pid mi ni hb hp hmi hni hrow => by
      dsimp only [params, rbeCdiv] at *; exact ⟨fun _ => by omega, fun _ => by omega⟩)
    (fun b pid mi ni hb hp hmi hni hrow => by
      dsimp only [params, rbeCdiv] at *; exact ⟨fun _ => by omega, fun _ => by omega⟩)
  exact ⟨h.1, let ⟨final, hrun, hfr, _, _⟩ := h.2; ⟨final, hrun, hfr⟩⟩

/-! ## Section 10: Row 9 (`rotary_transform`) & Row 10 (`rotary_transform_ops`) -/


private theorem both_run_cons_step {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat) {st : ComputeStmt} {rest : List ComputeStmt}
    {s s' : State α} {P : State α → Prop}
    (hsafe : Safety.stepSafe M bounds st s)
    (hstep : step M st s = some s')
    (hrest : Safety.traceSafeList M bounds rest s' ∧ ∃ f, run M rest s' = some f ∧ P f) :
    Safety.traceSafeList M bounds (st :: rest) s ∧ ∃ f, run M (st :: rest) s = some f ∧ P f := by
  refine ⟨?_, ?_⟩
  · rw [Safety.traceSafeList_cons]
    refine ⟨hsafe, ?_⟩
    intro s'' hs''
    have heq : s'' = s' := Option.some.inj (hs''.symm.trans hstep)
    subst heq; exact hrest.1
  · obtain ⟨f, hf, hP⟩ := hrest.2
    exact ⟨f, by simp only [run, hstep, Bind.bind, Option.bind, Pure.pure]; exact hf, hP⟩

/-- Interleaved adjacent-partner index `k + ((k + 1) % 2) * 2 - 1`. -/
private def rtSwapIdx (k : Nat) : Nat := k + ((k + 1) % 2) * 2 - 1

private theorem rtSwapIdx_ge_one (k : Nat) : 1 ≤ k + ((k + 1) % 2) * 2 := by omega

/-- Opaque FP output pair for non-interleaved `rotary_transform` (`INTERLEAVED = Bool.false`). -/
private def rtNonInterleavedOpaquePair {α : Type} [Inhabited α] (M : Algebra α)
    (X COS SIN : RegionName) (rotary_dim seqlen_ro stride_x_seqlen stride_x_headdim : Nat)
    (CONJUGATE : Bool) (s : State α) (xBase seqOffset m k : Nat) : α × α :=
  let rdh := rotary_dim / 2
  let csRow := m + seqOffset
  let rawCos := if csRow < seqlen_ro then
    M.fp32Load ((s.mem COS (csRow * rdh + k)).read .real)
  else M.fp32Load (M.literal (some .fp32) .real 1.0)
  let rawSin := if csRow < seqlen_ro then
    M.fp32Load ((s.mem SIN (csRow * rdh + k)).read .real)
  else M.fp32Load (M.literal (some .fp32) .real 0.0)
  let c := M.cast (some .fp32) .real .real rawCos
  let s0 := M.cast (some .fp32) .real .real rawSin
  let sn := if CONJUGATE then M.unary (some .fp32) (.neg .real) s0 else s0
  let x0 := M.cast (some .fp32) .real .real
    (M.fp32Load ((s.mem X (xBase + (m * stride_x_seqlen + k * stride_x_headdim))).read .real))
  let x1 := M.cast (some .fp32) .real .real
    (M.fp32Load ((s.mem X (xBase + (m * stride_x_seqlen + k * stride_x_headdim) + rdh * stride_x_headdim)).read .real))
  (M.binary (some .fp32) .real .sub (M.binary (some .fp32) .real .mul x0 c) (M.binary (some .fp32) .real .mul x1 sn),
   M.binary (some .fp32) .real .add (M.binary (some .fp32) .real .mul x0 sn) (M.binary (some .fp32) .real .mul x1 c))

/-- Opaque FP output element for interleaved `rotary_transform` (`INTERLEAVED = Bool.true`). -/
private def rtInterleavedOpaque {α : Type} [Inhabited α] (M : Algebra α)
    (X COS SIN : RegionName) (rotary_dim seqlen_ro stride_x_seqlen stride_x_headdim : Nat)
    (CONJUGATE : Bool) (s : State α) (xBase seqOffset m k : Nat) : α :=
  let rdh := rotary_dim / 2
  let csRow := m + seqOffset
  let kRep := k / 2
  let kSw := rtSwapIdx k
  let rawCos := if csRow < seqlen_ro ∧ kRep < rdh then
    M.fp32Load ((s.mem COS (csRow * rdh + kRep)).read .real)
  else M.fp32Load (M.literal (some .fp32) .real 1.0)
  let rawSin := if csRow < seqlen_ro ∧ kRep < rdh then
    M.fp32Load ((s.mem SIN (csRow * rdh + kRep)).read .real)
  else M.fp32Load (M.literal (some .fp32) .real 0.0)
  let c := M.cast (some .fp32) .real .real rawCos
  let s0 := M.cast (some .fp32) .real .real rawSin
  let sn := if CONJUGATE then M.unary (some .fp32) (.neg .real) s0 else s0
  let x0 := M.cast (some .fp32) .real .real
    (M.fp32Load ((s.mem X (xBase + (m * stride_x_seqlen + k * stride_x_headdim))).read .real))
  let rawX1 := if kSw < rotary_dim then
    M.fp32Load ((s.mem X (xBase + (m * stride_x_seqlen + kSw * stride_x_headdim))).read .real)
  else M.fp32Load (M.literal (some .fp32) .real 0.0)
  let x1 := M.cast (some .fp32) .real .real rawX1
  let x0c := M.binary (some .fp32) .real .mul x0 c
  let x1s := M.binary (some .fp32) .real .mul x1 sn
  if k % 2 = 0 then M.binary (some .fp32) .real .sub x0c x1s
  else M.binary (some .fp32) .real .add x0c x1s

/-- Effective sequence length for batch `b` (constant `seqlen.toNat` or varlen `CU[b+1] - CU[b]`). -/
private def rtEffSeqlen {α : Type} [Inhabited α] (CU_SEQLENS : RegionName) (seqlen : Int) (IS_VARLEN : Bool)
    (s : State α) (b : Nat) : Nat :=
  if IS_VARLEN then ((s.mem CU_SEQLENS (b + 1)).read .int - (s.mem CU_SEQLENS b).read .int).toNat
  else seqlen.toNat

/-- Effective `X` base offset for `(b, h)`. -/
private def rtXBase {α : Type} [Inhabited α] (CU_SEQLENS : RegionName)
    (stride_x_batch stride_x_seqlen stride_x_nheads : Nat) (IS_VARLEN : Bool)
    (s : State α) (b h : Nat) : Nat :=
  if IS_VARLEN then ((s.mem CU_SEQLENS b).read .int).toNat * stride_x_seqlen + h * stride_x_nheads
  else b * stride_x_batch + h * stride_x_nheads

/-- Effective `OUT` base offset for `(b, h)`. -/
private def rtOutBase {α : Type} [Inhabited α] (CU_SEQLENS : RegionName)
    (stride_out_batch stride_out_seqlen stride_out_nheads : Nat) (IS_VARLEN : Bool)
    (s : State α) (b h : Nat) : Nat :=
  if IS_VARLEN then ((s.mem CU_SEQLENS b).read .int).toNat * stride_out_seqlen + h * stride_out_nheads
  else b * stride_out_batch + h * stride_out_nheads

/-- Per-program write footprint for `rotary_transform` at 3D pid `(pidM, pidB, pidH)`. -/
private def rtProgramWrites {α : Type} [Inhabited α] (OUT CU_SEQLENS : RegionName) (seqlen : Int)
    (rotary_dim stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
      BLOCK_K BLOCK_M : Nat)
    (IS_VARLEN INTERLEAVED : Bool) (s : State α) (pidM pidB pidH : Nat)
    (r : RegionName) (o : Nat) : Prop :=
  let effLen := rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s pidB
  let outBase := rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s pidB pidH
  r = OUT ∧ pidM * BLOCK_M < effLen ∧
  if !INTERLEAVED then
    ∃ mi ki, mi < BLOCK_M ∧ ki < BLOCK_K / 2 ∧
      pidM * BLOCK_M + mi < effLen ∧ ki < rotary_dim / 2 ∧
      (o = outBase + ((pidM * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim) ∨
       o = outBase + ((pidM * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim) + (rotary_dim / 2) * stride_out_headdim)
  else
    ∃ mi ki, mi < BLOCK_M ∧ ki < BLOCK_K ∧
      pidM * BLOCK_M + mi < effLen ∧ ki < rotary_dim ∧
      o = outBase + ((pidM * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim)

/-- Hoisted load register name helper: tensor-offset kernel has an extra hoisted load (`__veritile_load_1`)
before the shared suffix, shifting suffix load indices by 1 relative to the scalar-offset kernel. -/
private def rtLoadName (hasOff : Bool) (k : Nat) : RegName :=
  if hasOff then
    match k with
    | 0 => "__veritile_load_2" | 1 => "__veritile_load_3" | 2 => "__veritile_load_4" | 3 => "__veritile_load_5"
    | 4 => "__veritile_load_6" | 5 => "__veritile_load_7" | 6 => "__veritile_load_8" | _ => "__veritile_load_9"
  else
    match k with
    | 0 => "__veritile_load_1" | 1 => "__veritile_load_2" | 2 => "__veritile_load_3" | 3 => "__veritile_load_4"
    | 4 => "__veritile_load_5" | 5 => "__veritile_load_6" | 6 => "__veritile_load_7" | _ => "__veritile_load_8"

private theorem rtLoadName_ne_all (b : Bool) (k : Nat) :
    ("X" ≠ rtLoadName b k) ∧ ("X0" ≠ rtLoadName b k) ∧ ("X1" ≠ rtLoadName b k) ∧
    ("COS" ≠ rtLoadName b k) ∧ ("SIN" ≠ rtLoadName b k) ∧ ("OUT" ≠ rtLoadName b k) ∧
    ("rm" ≠ rtLoadName b k) ∧ ("rm_cs" ≠ rtLoadName b k) ∧ ("rk" ≠ rtLoadName b k) ∧
    ("rk_half" ≠ rtLoadName b k) ∧ ("rk_swap" ≠ rtLoadName b k) ∧ ("rk_repeat" ≠ rtLoadName b k) ∧
    ("seqlen" ≠ rtLoadName b k) ∧ ("rotary_dim_half" ≠ rtLoadName b k) ∧
    ("cos" ≠ rtLoadName b k) ∧ ("sin" ≠ rtLoadName b k) ∧ ("x0" ≠ rtLoadName b k) ∧ ("x1" ≠ rtLoadName b k) := by
  cases b <;> match k with
  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | _ + 7 => simp only [rtLoadName]; decide

/-- Shared post-`rm_cs` body statements of `rotary_transform` (identical across Tensor/Scalar & Ops). -/
private def rtSuffixBody (hasOff : Bool) (COS SIN : RegionName)
    (rotary_dim seqlen_ro stride_out_seqlen stride_out_headdim stride_x_seqlen stride_x_headdim
      BLOCK_K BLOCK_M : Nat) (INTERLEAVED CONJUGATE : Bool) : List ComputeStmt :=
  [ComputeStmt.assign .nat [BLOCK_K] "rk" (.alg (.arange BLOCK_K)),
   ComputeStmt.assign .nat [BLOCK_K / 2] "rk_half" (.alg (.arange (BLOCK_K / 2))),
   ComputeStmt.ifThenElse (.boolNot (.constBool INTERLEAVED))
     [ComputeStmt.assign .ptr [BLOCK_M, BLOCK_K / 2] "X"
        (.alg (.ptrAdd Broadcast.scalarL (.ref .ptr [] "X")
          (.add .nat Broadcast.nil.consL.consR
            (.mul .nat Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .nat [BLOCK_M] "rm")) (.constNat stride_x_seqlen))
            (.mul .nat Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.ref .nat [BLOCK_K / 2] "rk_half")) (.constNat stride_x_headdim))))),
      ComputeStmt.assign .ptr [BLOCK_M, BLOCK_K / 2] "COS"
        (.alg (.ptrAdd Broadcast.scalarL (.ptrBase COS)
          (.castIntToNat (.add .int Broadcast.nil.consL.consR
            (.mul .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [BLOCK_M] "rm_cs"))
              (.castNatToInt (.ref .nat [] "rotary_dim_half")))
            (.castNatToInt (.expandDim ⟨0, by simp⟩ (.ref .nat [BLOCK_K / 2] "rk_half"))))))),
      ComputeStmt.assign .ptr [BLOCK_M, BLOCK_K / 2] "SIN"
        (.alg (.ptrAdd Broadcast.scalarL (.ptrBase SIN)
          (.castIntToNat (.add .int Broadcast.nil.consL.consR
            (.mul .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [BLOCK_M] "rm_cs"))
              (.castNatToInt (.ref .nat [] "rotary_dim_half")))
            (.castNatToInt (.expandDim ⟨0, by simp⟩ (.ref .nat [BLOCK_K / 2] "rk_half"))))))),
      ComputeStmt.assign .real [BLOCK_M, BLOCK_K / 2] (rtLoadName hasOff 0)
        (.compute (.load .fp32 (.ptr (.ref .ptr [BLOCK_M, BLOCK_K / 2] "COS"))
          (.maskOther
            (.boolAnd Broadcast.nil.consL.consR
              (.lt .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [BLOCK_M] "rm_cs")) (.castNatToInt (.constNat seqlen_ro)))
              (.lt .nat Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.ref .nat [BLOCK_K / 2] "rk_half")) (.ref .nat [] "rotary_dim_half")))
            ((Op.const 1.0).broadcast [BLOCK_M, BLOCK_K / 2])))),
      ComputeStmt.assign .real [BLOCK_M, BLOCK_K / 2] "cos"
        (.compute (.alg .fp32 (.castFloat .real .real (.ref .real [BLOCK_M, BLOCK_K / 2] (rtLoadName hasOff 0))))),
      ComputeStmt.assign .real [BLOCK_M, BLOCK_K / 2] (rtLoadName hasOff 1)
        (.compute (.load .fp32 (.ptr (.ref .ptr [BLOCK_M, BLOCK_K / 2] "SIN"))
          (.maskOther
            (.boolAnd Broadcast.nil.consL.consR
              (.lt .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [BLOCK_M] "rm_cs")) (.castNatToInt (.constNat seqlen_ro)))
              (.lt .nat Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.ref .nat [BLOCK_K / 2] "rk_half")) (.ref .nat [] "rotary_dim_half")))
            ((Op.const 0.0).broadcast [BLOCK_M, BLOCK_K / 2])))),
      ComputeStmt.assign .real [BLOCK_M, BLOCK_K / 2] "sin"
        (.compute (.alg .fp32 (.castFloat .real .real (.ref .real [BLOCK_M, BLOCK_K / 2] (rtLoadName hasOff 1))))),
      ComputeStmt.assign .real [BLOCK_M, BLOCK_K / 2] (rtLoadName hasOff 2)
        (.compute (.load .fp32 (.ptr (.ref .ptr [BLOCK_M, BLOCK_K / 2] "X"))
          (.maskOther
            (.boolAnd Broadcast.nil.consL.consR
              (.lt .int Broadcast.scalarR (.castNatToInt (.expandDim ⟨1, by simp⟩ (.ref .nat [BLOCK_M] "rm"))) (.ref .int [] "seqlen"))
              (.lt .nat Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.ref .nat [BLOCK_K / 2] "rk_half")) (.ref .nat [] "rotary_dim_half")))
            ((Op.const 0.0).broadcast [BLOCK_M, BLOCK_K / 2])))),
      ComputeStmt.assign .real [BLOCK_M, BLOCK_K / 2] "x0"
        (.compute (.alg .fp32 (.castFloat .real .real (.ref .real [BLOCK_M, BLOCK_K / 2] (rtLoadName hasOff 2))))),
      ComputeStmt.assign .real [BLOCK_M, BLOCK_K / 2] (rtLoadName hasOff 3)
        (.compute (.load .fp32
          (.ptr (.ptrAdd Broadcast.scalarR (.ref .ptr [BLOCK_M, BLOCK_K / 2] "X")
            (.mul .nat Broadcast.nil (.ref .nat [] "rotary_dim_half") (.constNat stride_x_headdim))))
          (.maskOther
            (.boolAnd Broadcast.nil.consL.consR
              (.lt .int Broadcast.scalarR (.castNatToInt (.expandDim ⟨1, by simp⟩ (.ref .nat [BLOCK_M] "rm"))) (.ref .int [] "seqlen"))
              (.lt .nat Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.ref .nat [BLOCK_K / 2] "rk_half")) (.ref .nat [] "rotary_dim_half")))
            ((Op.const 0.0).broadcast [BLOCK_M, BLOCK_K / 2])))),
      ComputeStmt.assign .real [BLOCK_M, BLOCK_K / 2] "x1"
        (.compute (.alg .fp32 (.castFloat .real .real (.ref .real [BLOCK_M, BLOCK_K / 2] (rtLoadName hasOff 3))))),
      ComputeStmt.ifThen (.constBool CONJUGATE)
        [ComputeStmt.assign .real [BLOCK_M, BLOCK_K / 2] "sin"
          (.compute (.alg .fp32 (.negFloat .real (.ref .real [BLOCK_M, BLOCK_K / 2] "sin"))))],
      ComputeStmt.assign .real [BLOCK_M, BLOCK_K / 2] "o0"
        (.compute (.alg .fp32 (.sub .real Broadcast.nil.consSame.consSame
          (.mul .real Broadcast.nil.consSame.consSame (.ref .real [BLOCK_M, BLOCK_K / 2] "x0") (.ref .real [BLOCK_M, BLOCK_K / 2] "cos"))
          (.mul .real Broadcast.nil.consSame.consSame (.ref .real [BLOCK_M, BLOCK_K / 2] "x1") (.ref .real [BLOCK_M, BLOCK_K / 2] "sin"))))),
      ComputeStmt.assign .real [BLOCK_M, BLOCK_K / 2] "o1"
        (.compute (.alg .fp32 (.add .real Broadcast.nil.consSame.consSame
          (.mul .real Broadcast.nil.consSame.consSame (.ref .real [BLOCK_M, BLOCK_K / 2] "x0") (.ref .real [BLOCK_M, BLOCK_K / 2] "sin"))
          (.mul .real Broadcast.nil.consSame.consSame (.ref .real [BLOCK_M, BLOCK_K / 2] "x1") (.ref .real [BLOCK_M, BLOCK_K / 2] "cos"))))),
      ComputeStmt.assign .ptr [BLOCK_M, BLOCK_K / 2] "OUT"
        (.alg (.ptrAdd Broadcast.scalarL (.ref .ptr [] "OUT")
          (.add .nat Broadcast.nil.consL.consR
            (.mul .nat Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .nat [BLOCK_M] "rm")) (.constNat stride_out_seqlen))
            (.mul .nat Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.ref .nat [BLOCK_K / 2] "rk_half")) (.constNat stride_out_headdim))))),
      ComputeStmt.store .real [BLOCK_M, BLOCK_K / 2]
        (.ptr (.ref .ptr [BLOCK_M, BLOCK_K / 2] "OUT"))
        (.compute (.alg .fp32 (.ref .real [BLOCK_M, BLOCK_K / 2] "o0")))
        (.mask (.boolAnd Broadcast.nil.consL.consR
          (.lt .int Broadcast.scalarR (.castNatToInt (.expandDim ⟨1, by simp⟩ (.ref .nat [BLOCK_M] "rm"))) (.ref .int [] "seqlen"))
          (.lt .nat Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.ref .nat [BLOCK_K / 2] "rk_half")) (.ref .nat [] "rotary_dim_half")))),
      ComputeStmt.store .real [BLOCK_M, BLOCK_K / 2]
        (.ptr (.ptrAdd Broadcast.scalarR (.ref .ptr [BLOCK_M, BLOCK_K / 2] "OUT")
          (.mul .nat Broadcast.nil (.ref .nat [] "rotary_dim_half") (.constNat stride_out_headdim))))
        (.compute (.alg .fp32 (.ref .real [BLOCK_M, BLOCK_K / 2] "o1")))
        (.mask (.boolAnd Broadcast.nil.consL.consR
          (.lt .int Broadcast.scalarR (.castNatToInt (.expandDim ⟨1, by simp⟩ (.ref .nat [BLOCK_M] "rm"))) (.ref .int [] "seqlen"))
          (.lt .nat Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.ref .nat [BLOCK_K / 2] "rk_half")) (.ref .nat [] "rotary_dim_half"))))]
     [ComputeStmt.assign .nat [BLOCK_K] "rk_swap"
        (.alg (.natRequire
          (.ge .nat Broadcast.scalarR
            (.add .nat Broadcast.nil.consSame (.ref .nat [BLOCK_K] "rk")
              (.mul .nat Broadcast.scalarR (.mod .nat Broadcast.scalarR (.add .nat Broadcast.scalarR (.ref .nat [BLOCK_K] "rk") (.constNat 1)) (.constNat 2)) (.constNat 2)))
            (.constNat 1))
          (.sub .nat Broadcast.scalarR
            (.add .nat Broadcast.nil.consSame (.ref .nat [BLOCK_K] "rk")
              (.mul .nat Broadcast.scalarR (.mod .nat Broadcast.scalarR (.add .nat Broadcast.scalarR (.ref .nat [BLOCK_K] "rk") (.constNat 1)) (.constNat 2)) (.constNat 2)))
            (.constNat 1)))),
      ComputeStmt.assign .nat [BLOCK_K] "rk_repeat"
        (.alg (.floorDiv .nat Broadcast.scalarR (.arange BLOCK_K) (.constNat 2))),
      ComputeStmt.assign .ptr [BLOCK_M, BLOCK_K] "X0"
        (.alg (.ptrAdd Broadcast.scalarL (.ref .ptr [] "X")
          (.add .nat Broadcast.nil.consL.consR
            (.mul .nat Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .nat [BLOCK_M] "rm")) (.constNat stride_x_seqlen))
            (.mul .nat Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.ref .nat [BLOCK_K] "rk")) (.constNat stride_x_headdim))))),
      ComputeStmt.assign .ptr [BLOCK_M, BLOCK_K] "X1"
        (.alg (.ptrAdd Broadcast.scalarL (.ref .ptr [] "X")
          (.add .nat Broadcast.nil.consL.consR
            (.mul .nat Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .nat [BLOCK_M] "rm")) (.constNat stride_x_seqlen))
            (.mul .nat Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.ref .nat [BLOCK_K] "rk_swap")) (.constNat stride_x_headdim))))),
      ComputeStmt.assign .ptr [BLOCK_M, BLOCK_K] "COS"
        (.alg (.ptrAdd Broadcast.scalarL (.ptrBase COS)
          (.castIntToNat (.add .int Broadcast.nil.consL.consR
            (.mul .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [BLOCK_M] "rm_cs"))
              (.castNatToInt (.ref .nat [] "rotary_dim_half")))
            (.castNatToInt (.expandDim ⟨0, by simp⟩ (.ref .nat [BLOCK_K] "rk_repeat"))))))),
      ComputeStmt.assign .ptr [BLOCK_M, BLOCK_K] "SIN"
        (.alg (.ptrAdd Broadcast.scalarL (.ptrBase SIN)
          (.castIntToNat (.add .int Broadcast.nil.consL.consR
            (.mul .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [BLOCK_M] "rm_cs"))
              (.castNatToInt (.ref .nat [] "rotary_dim_half")))
            (.castNatToInt (.expandDim ⟨0, by simp⟩ (.ref .nat [BLOCK_K] "rk_repeat"))))))),
      ComputeStmt.assign .real [BLOCK_M, BLOCK_K] (rtLoadName hasOff 4)
        (.compute (.load .fp32 (.ptr (.ref .ptr [BLOCK_M, BLOCK_K] "COS"))
          (.maskOther
            (.boolAnd Broadcast.nil.consL.consR
              (.lt .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [BLOCK_M] "rm_cs")) (.castNatToInt (.constNat seqlen_ro)))
              (.lt .nat Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.ref .nat [BLOCK_K] "rk_repeat")) (.ref .nat [] "rotary_dim_half")))
            ((Op.const 1.0).broadcast [BLOCK_M, BLOCK_K])))),
      ComputeStmt.assign .real [BLOCK_M, BLOCK_K] "cos"
        (.compute (.alg .fp32 (.castFloat .real .real (.ref .real [BLOCK_M, BLOCK_K] (rtLoadName hasOff 4))))),
      ComputeStmt.assign .real [BLOCK_M, BLOCK_K] (rtLoadName hasOff 5)
        (.compute (.load .fp32 (.ptr (.ref .ptr [BLOCK_M, BLOCK_K] "SIN"))
          (.maskOther
            (.boolAnd Broadcast.nil.consL.consR
              (.lt .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [BLOCK_M] "rm_cs")) (.castNatToInt (.constNat seqlen_ro)))
              (.lt .nat Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.ref .nat [BLOCK_K] "rk_repeat")) (.ref .nat [] "rotary_dim_half")))
            ((Op.const 0.0).broadcast [BLOCK_M, BLOCK_K])))),
      ComputeStmt.assign .real [BLOCK_M, BLOCK_K] "sin"
        (.compute (.alg .fp32 (.castFloat .real .real (.ref .real [BLOCK_M, BLOCK_K] (rtLoadName hasOff 5))))),
      ComputeStmt.assign .real [BLOCK_M, BLOCK_K] (rtLoadName hasOff 6)
        (.compute (.load .fp32 (.ptr (.ref .ptr [BLOCK_M, BLOCK_K] "X0"))
          (.maskOther
            (.boolAnd Broadcast.nil.consL.consR
              (.lt .int Broadcast.scalarR (.castNatToInt (.expandDim ⟨1, by simp⟩ (.ref .nat [BLOCK_M] "rm"))) (.ref .int [] "seqlen"))
              (.lt .nat Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.ref .nat [BLOCK_K] "rk")) (.constNat rotary_dim)))
            ((Op.const 0.0).broadcast [BLOCK_M, BLOCK_K])))),
      ComputeStmt.assign .real [BLOCK_M, BLOCK_K] "x0"
        (.compute (.alg .fp32 (.castFloat .real .real (.ref .real [BLOCK_M, BLOCK_K] (rtLoadName hasOff 6))))),
      ComputeStmt.assign .real [BLOCK_M, BLOCK_K] (rtLoadName hasOff 7)
        (.compute (.load .fp32 (.ptr (.ref .ptr [BLOCK_M, BLOCK_K] "X1"))
          (.maskOther
            (.boolAnd Broadcast.nil.consL.consR
              (.lt .int Broadcast.scalarR (.castNatToInt (.expandDim ⟨1, by simp⟩ (.ref .nat [BLOCK_M] "rm"))) (.ref .int [] "seqlen"))
              (.lt .nat Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.ref .nat [BLOCK_K] "rk_swap")) (.constNat rotary_dim)))
            ((Op.const 0.0).broadcast [BLOCK_M, BLOCK_K])))),
      ComputeStmt.assign .real [BLOCK_M, BLOCK_K] "x1"
        (.compute (.alg .fp32 (.castFloat .real .real (.ref .real [BLOCK_M, BLOCK_K] (rtLoadName hasOff 7))))),
      ComputeStmt.ifThen (.constBool CONJUGATE)
        [ComputeStmt.assign .real [BLOCK_M, BLOCK_K] "sin"
          (.compute (.alg .fp32 (.negFloat .real (.ref .real [BLOCK_M, BLOCK_K] "sin"))))],
      ComputeStmt.assign .real [BLOCK_M, BLOCK_K] "x0_cos"
        (.compute (.alg .fp32 (.mul .real Broadcast.nil.consSame.consSame (.ref .real [BLOCK_M, BLOCK_K] "x0") (.ref .real [BLOCK_M, BLOCK_K] "cos")))),
      ComputeStmt.assign .real [BLOCK_M, BLOCK_K] "x1_sin"
        (.compute (.alg .fp32 (.mul .real Broadcast.nil.consSame.consSame (.ref .real [BLOCK_M, BLOCK_K] "x1") (.ref .real [BLOCK_M, BLOCK_K] "sin")))),
      ComputeStmt.assign .real [BLOCK_M, BLOCK_K] "out"
        (.compute (.alg .fp32 (.where
          (.remap [BLOCK_M, BLOCK_K] Broadcast.nil.consSame.consL.leftIndex
            (.eq .nat Broadcast.scalarR (.tritonMod .nat Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.ref .nat [BLOCK_K] "rk")) (.constNat 2)) (.constNat 0)))
          (.sub .real Broadcast.nil.consSame.consSame (.ref .real [BLOCK_M, BLOCK_K] "x0_cos") (.ref .real [BLOCK_M, BLOCK_K] "x1_sin"))
          (.add .real Broadcast.nil.consSame.consSame (.ref .real [BLOCK_M, BLOCK_K] "x0_cos") (.ref .real [BLOCK_M, BLOCK_K] "x1_sin"))))),
      ComputeStmt.assign .ptr [BLOCK_M, BLOCK_K] "OUT"
        (.alg (.ptrAdd Broadcast.scalarL (.ref .ptr [] "OUT")
          (.add .nat Broadcast.nil.consL.consR
            (.mul .nat Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .nat [BLOCK_M] "rm")) (.constNat stride_out_seqlen))
            (.mul .nat Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.ref .nat [BLOCK_K] "rk")) (.constNat stride_out_headdim))))),
      ComputeStmt.store .real [BLOCK_M, BLOCK_K]
        (.ptr (.ref .ptr [BLOCK_M, BLOCK_K] "OUT"))
        (.compute (.alg .fp32 (.ref .real [BLOCK_M, BLOCK_K] "out")))
        (.mask (.boolAnd Broadcast.nil.consL.consR
          (.lt .int Broadcast.scalarR (.castNatToInt (.expandDim ⟨1, by simp⟩ (.ref .nat [BLOCK_M] "rm"))) (.ref .int [] "seqlen"))
          (.lt .nat Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.ref .nat [BLOCK_K] "rk")) (.constNat rotary_dim))))]]

/-- Shared execution & safety proof for the post-`rm_cs` suffix of `rotary_transform`. -/
private theorem rotaryTransform_suffix_exec {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat) (hasOff : Bool)
    (OUT X COS SIN : RegionName)
    (rotary_dim seqlen_ro stride_out_seqlen stride_out_headdim stride_x_seqlen stride_x_headdim
      BLOCK_K BLOCK_M : Nat)
    (INTERLEAVED CONJUGATE : Bool)
    (hod : 0 < stride_out_headdim)
    (hos : rotary_dim * stride_out_headdim ≤ stride_out_seqlen)
    (s u : State α)
    (effLen xBase outBase seqOffset pidM : Nat)
    (hum : u.mem = s.mem)
    (hu_rdh : u.regs .nat [] "rotary_dim_half" = some (fun _ => rotary_dim / 2))
    (hu_sl : u.regs .int [] "seqlen" = some (fun _ => (effLen : Int)))
    (hu_X : u.regs .ptr [] "X" = some (fun _ => (X, xBase)))
    (hu_OUT : u.regs .ptr [] "OUT" = some (fun _ => (OUT, outBase)))
    (hu_rm : u.regs .nat [BLOCK_M] "rm" = some (fun i => pidM * BLOCK_M + i.1.val))
    (hu_rmcs : u.regs .int [BLOCK_M] "rm_cs" = some (fun i => ((pidM * BLOCK_M + i.1.val + seqOffset : Nat) : Int)))
    (hCosB : ∀ mi k, mi < BLOCK_M → pidM * BLOCK_M + mi + seqOffset < seqlen_ro → k < rotary_dim / 2 →
      (pidM * BLOCK_M + mi + seqOffset) * (rotary_dim / 2) + k < bounds COS)
    (hSinB : ∀ mi k, mi < BLOCK_M → pidM * BLOCK_M + mi + seqOffset < seqlen_ro → k < rotary_dim / 2 →
      (pidM * BLOCK_M + mi + seqOffset) * (rotary_dim / 2) + k < bounds SIN)
    (hXB : ∀ mi k, mi < BLOCK_M → pidM * BLOCK_M + mi < effLen → k < rotary_dim →
      xBase + ((pidM * BLOCK_M + mi) * stride_x_seqlen + k * stride_x_headdim) < bounds X)
    (hOutB : ∀ mi k, mi < BLOCK_M → pidM * BLOCK_M + mi < effLen → k < rotary_dim →
      outBase + ((pidM * BLOCK_M + mi) * stride_out_seqlen + k * stride_out_headdim) < bounds OUT) :
    Safety.traceSafeList M bounds
      (rtSuffixBody hasOff COS SIN rotary_dim seqlen_ro stride_out_seqlen stride_out_headdim
        stride_x_seqlen stride_x_headdim BLOCK_K BLOCK_M INTERLEAVED CONJUGATE) u ∧
    ∃ f, run M (rtSuffixBody hasOff COS SIN rotary_dim seqlen_ro stride_out_seqlen stride_out_headdim
        stride_x_seqlen stride_x_headdim BLOCK_K BLOCK_M INTERLEAVED CONJUGATE) u = some f ∧
      (∀ r o, ¬ (r = OUT ∧
        if !INTERLEAVED then
          ∃ mi ki, mi < BLOCK_M ∧ ki < BLOCK_K / 2 ∧
            pidM * BLOCK_M + mi < effLen ∧ ki < rotary_dim / 2 ∧
            (o = outBase + ((pidM * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim) ∨
             o = outBase + ((pidM * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim) + (rotary_dim / 2) * stride_out_headdim)
        else
          ∃ mi ki, mi < BLOCK_M ∧ ki < BLOCK_K ∧
            pidM * BLOCK_M + mi < effLen ∧ ki < rotary_dim ∧
            o = outBase + ((pidM * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim)) →
        f.mem r o = s.mem r o) ∧
      (INTERLEAVED = Bool.false → ∀ mi ki, mi < BLOCK_M → ki < BLOCK_K / 2 →
        pidM * BLOCK_M + mi < effLen → ki < rotary_dim / 2 →
        f.mem OUT (outBase + ((pidM * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim)) =
          Cell.mk .real (rtNonInterleavedOpaquePair M X COS SIN rotary_dim seqlen_ro stride_x_seqlen stride_x_headdim CONJUGATE s xBase seqOffset (pidM * BLOCK_M + mi) ki).1 ∧
        f.mem OUT (outBase + ((pidM * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim) + (rotary_dim / 2) * stride_out_headdim) =
          Cell.mk .real (rtNonInterleavedOpaquePair M X COS SIN rotary_dim seqlen_ro stride_x_seqlen stride_x_headdim CONJUGATE s xBase seqOffset (pidM * BLOCK_M + mi) ki).2) ∧
      (INTERLEAVED = Bool.true → ∀ mi ki, mi < BLOCK_M → ki < BLOCK_K →
        pidM * BLOCK_M + mi < effLen → ki < rotary_dim →
        f.mem OUT (outBase + ((pidM * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim)) =
          Cell.mk .real (rtInterleavedOpaque M X COS SIN rotary_dim seqlen_ro stride_x_seqlen stride_x_headdim CONJUGATE s xBase seqOffset (pidM * BLOCK_M + mi) ki)) := by
  dsimp only [rtSuffixBody]
  -- rk, rk_half
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, safeOp_arange]
  · simp only [evalExpr, evalOp]; rfl
  intro v_rk hv_rk
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, safeOp_arange]
  · simp only [evalExpr, evalOp]; rfl
  intro v_rkh hv_rkh
  apply both_run_cons_ifThenElse M bounds
  · simp only [Safety.safeOp]
  · simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl
  cases INTERLEAVED
  · -- Non-interleaved (`INTERLEAVED = Bool.false`)
    simp only [Bool.not_false, ↓reduceIte]
    -- X, COS, SIN ptrs
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq]
      exact ⟨trivial, ⟨⟨safeOp_expand1_ref .., trivial⟩, ⟨safeOp_expand1_ref .., trivial⟩⟩⟩
    · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, hu_X, hu_rm,
        bop, numeric, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
        String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_X hv_X
    have hv_X' : ∀ i : TileIndex [BLOCK_M, BLOCK_K / 2],
        v_X i = (X, xBase + ((pidM * BLOCK_M + i.1.val) * stride_x_seqlen + i.2.1.val * stride_x_headdim)) := by
      intro ⟨mi, ki, _⟩; rw [hv_X, hv_rkh]
      simp only [bop, Broadcast.leftIndex_scalarL, Broadcast.rightIndex_scalarL, Broadcast.leftIndex_consR, Broadcast.rightIndex_consR,
        Broadcast.leftIndex_consL, Broadcast.rightIndex_consL, Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR,
        Broadcast.leftIndex_nil, Broadcast.rightIndex_nil, TileShape.insertAxis, TileShape.dropInsertedIndex]
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, safeOp_castIntToNat]
      exact ⟨trivial, ⟨⟨safeOp_expand1_ref .., trivial⟩, safeOp_expand1_ref ..⟩⟩
    · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, hu_rmcs, hu_rdh,
        bop, numeric, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
        String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_COS hv_COS
    have hv_COS' : ∀ i : TileIndex [BLOCK_M, BLOCK_K / 2],
        v_COS i = (COS, (pidM * BLOCK_M + i.1.val + seqOffset) * (rotary_dim / 2) + i.2.1.val) := by
      intro ⟨mi, ki, _⟩; rw [hv_COS, hv_rkh]
      simp only [bop, Broadcast.leftIndex_scalarL, Broadcast.rightIndex_scalarL, Broadcast.leftIndex_consR, Broadcast.rightIndex_consR,
        Broadcast.leftIndex_consL, Broadcast.rightIndex_consL, Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR,
        Broadcast.leftIndex_nil, Broadcast.rightIndex_nil, TileShape.insertAxis, TileShape.dropInsertedIndex, Nat.zero_add, Int.ofNat_eq_natCast]
      exact Prod.ext rfl (int_nat_mul_add_toNat _ _ _)
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, safeOp_castIntToNat]
      exact ⟨trivial, ⟨⟨safeOp_expand1_ref .., trivial⟩, safeOp_expand1_ref ..⟩⟩
    · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, hu_rmcs, hu_rdh,
        bop, numeric, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
        String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_SIN hv_SIN
    have hv_SIN' : ∀ i : TileIndex [BLOCK_M, BLOCK_K / 2],
        v_SIN i = (SIN, (pidM * BLOCK_M + i.1.val + seqOffset) * (rotary_dim / 2) + i.2.1.val) := by
      intro ⟨mi, ki, _⟩; rw [hv_SIN, hv_rkh]
      simp only [bop, Broadcast.leftIndex_scalarL, Broadcast.rightIndex_scalarL, Broadcast.leftIndex_consR, Broadcast.rightIndex_consR,
        Broadcast.leftIndex_consL, Broadcast.rightIndex_consL, Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR,
        Broadcast.leftIndex_nil, Broadcast.rightIndex_nil, TileShape.insertAxis, TileShape.dropInsertedIndex, Nat.zero_add, Int.ofNat_eq_natCast]
      exact Prod.ext rfl (int_nat_mul_add_toNat _ _ _)
    -- Mask helpers for non-interleaved
    let maskCS : Values α .bool [BLOCK_M, BLOCK_K / 2] := fun i =>
      decide (pidM * BLOCK_M + i.1.val + seqOffset < seqlen_ro) && decide (i.2.1.val < rotary_dim / 2)
    let maskX : Values α .bool [BLOCK_M, BLOCK_K / 2] := fun i =>
      decide (pidM * BLOCK_M + i.1.val < effLen) && decide (i.2.1.val < rotary_dim / 2)
    have hmCS_ev : ∀ (w : State α) (pr : Option ComputeDType),
        w.regs .int [BLOCK_M] "rm_cs" = some (fun i => ((pidM * BLOCK_M + i.1.val + seqOffset : Nat) : Int)) →
        w.regs .nat [BLOCK_K / 2] "rk_half" = some v_rkh →
        w.regs .nat [] "rotary_dim_half" = some (fun _ => rotary_dim / 2) →
        evalOp M pr (.boolAnd Broadcast.nil.consL.consR
          (.lt .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [BLOCK_M] "rm_cs")) (.castNatToInt (.constNat seqlen_ro)))
          (.lt .nat Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.ref .nat [BLOCK_K / 2] "rk_half")) (.ref .nat [] "rotary_dim_half"))) w =
        some maskCS := by
      intro w pr h1 h2 h3; simp only [evalOp, h1, h2, h3, bop, numericLt, natLt, Broadcast.leftIndex, Broadcast.rightIndex,
        Bind.bind, Option.bind, Pure.pure]
      congr 1; funext ⟨mi, ki, _⟩
      simp only [maskCS, hv_rkh, bop, Broadcast.leftIndex_consR, Broadcast.rightIndex_consR, Broadcast.leftIndex_consL, Broadcast.rightIndex_consL,
        Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil,
        TileShape.insertAxis, TileShape.dropInsertedIndex, Int.ofNat_eq_natCast, Int.ofNat_lt]
    have hmX_ev : ∀ (w : State α) (pr : Option ComputeDType),
        w.regs .nat [BLOCK_M] "rm" = some (fun i => pidM * BLOCK_M + i.1.val) →
        w.regs .int [] "seqlen" = some (fun _ => (effLen : Int)) →
        w.regs .nat [BLOCK_K / 2] "rk_half" = some v_rkh →
        w.regs .nat [] "rotary_dim_half" = some (fun _ => rotary_dim / 2) →
        evalOp M pr (.boolAnd Broadcast.nil.consL.consR
          (.lt .int Broadcast.scalarR (.castNatToInt (.expandDim ⟨1, by simp⟩ (.ref .nat [BLOCK_M] "rm"))) (.ref .int [] "seqlen"))
          (.lt .nat Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.ref .nat [BLOCK_K / 2] "rk_half")) (.ref .nat [] "rotary_dim_half"))) w =
        some maskX := by
      intro w pr h1 h2 h3 h4; simp only [evalOp, h1, h2, h3, h4, bop, numericLt, natLt, Broadcast.leftIndex, Broadcast.rightIndex,
        Bind.bind, Option.bind, Pure.pure]
      congr 1; funext ⟨mi, ki, _⟩
      simp only [maskX, hv_rkh, bop, Broadcast.leftIndex_consR, Broadcast.rightIndex_consR, Broadcast.leftIndex_consL, Broadcast.rightIndex_consL,
        Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil,
        TileShape.insertAxis, TileShape.dropInsertedIndex, Int.ofNat_eq_natCast, Int.ofNat_lt]
    have hmCS_safe : ∀ (w : State α) (pr : Option ComputeDType),
        Safety.safeOp M pr bounds w (.boolAnd Broadcast.nil.consL.consR
          (.lt .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [BLOCK_M] "rm_cs")) (.castNatToInt (.constNat seqlen_ro)))
          (.lt .nat Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.ref .nat [BLOCK_K / 2] "rk_half")) (.ref .nat [] "rotary_dim_half"))) := by
      intro w pr; simp only [Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt]
      exact ⟨⟨safeOp_expand1_ref .., trivial⟩, ⟨safeOp_expand1_ref .., trivial⟩⟩
    have hmX_safe : ∀ (w : State α) (pr : Option ComputeDType),
        Safety.safeOp M pr bounds w (.boolAnd Broadcast.nil.consL.consR
          (.lt .int Broadcast.scalarR (.castNatToInt (.expandDim ⟨1, by simp⟩ (.ref .nat [BLOCK_M] "rm"))) (.ref .int [] "seqlen"))
          (.lt .nat Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.ref .nat [BLOCK_K / 2] "rk_half")) (.ref .nat [] "rotary_dim_half"))) := by
      intro w pr; simp only [Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt]
      exact ⟨⟨safeOp_expand1_ref .., trivial⟩, ⟨safeOp_expand1_ref .., trivial⟩⟩
    -- Load cos, cast cos, load sin, cast sin
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute]
      refine safeOp_load_ptr_maskOther M (some .fp32) bounds _ (safeOp_ref ..) (hmCS_safe ..)
        (by rw [safeOp_broadcast]; exact safeOp_const ..)
        (ptrs := v_COS) (active := maskCS)
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (hmCS_ev _ _ (by simp only [State.setReg_ne_name, hu_rmcs, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_ne_name, hu_rdh, String.reduceEq, not_false_eq_true, ne_eq])) ?_
      intro ⟨mi, ki, _⟩ hi; simp only [maskCS, Bool.and_eq_true, decide_eq_true_eq] at hi
      rw [hv_COS']; exact hCosB mi.val ki.val mi.isLt hi.1 hi.2
    · exact evalExpr_compute_load_fp32_ptr_maskOther M
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (hmCS_ev _ _ (by simp only [State.setReg_ne_name, hu_rmcs, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_ne_name, hu_rdh, String.reduceEq, not_false_eq_true, ne_eq]))
        (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
    intro v_lcos hv_lcos
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute, ComputeDType.eraseDType]; exact (safeOp_castFloat ..).mpr (safeOp_ref ..)
    · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, FloatDType.toTileDType, State.setReg_same, ofFloat, toFloat,
        Bind.bind, Option.bind, Pure.pure]; rfl
    intro v_cos hv_cos
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute]
      refine safeOp_load_ptr_maskOther M (some .fp32) bounds _ (safeOp_ref ..) (hmCS_safe ..)
        (by rw [safeOp_broadcast]; exact safeOp_const ..)
        (ptrs := v_SIN) (active := maskCS)
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, rtLoadName_ne_all, String.reduceEq, not_false_eq_true, ne_eq])
        (hmCS_ev _ _ (by simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_rmcs, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_same, State.setReg_ne_name, rtLoadName_ne_all, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_rdh, String.reduceEq, not_false_eq_true, ne_eq])) ?_
      intro ⟨mi, ki, _⟩ hi; simp only [maskCS, Bool.and_eq_true, decide_eq_true_eq] at hi
      rw [hv_SIN']; exact hSinB mi.val ki.val mi.isLt hi.1 hi.2
    · exact evalExpr_compute_load_fp32_ptr_maskOther M
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, rtLoadName_ne_all, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (hmCS_ev _ _ (by simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_rmcs, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_same, State.setReg_ne_name, rtLoadName_ne_all, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_rdh, String.reduceEq, not_false_eq_true, ne_eq]))
        (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
    intro v_lsin hv_lsin
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute, ComputeDType.eraseDType]; exact (safeOp_castFloat ..).mpr (safeOp_ref ..)
    · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, FloatDType.toTileDType, State.setReg_same, ofFloat, toFloat,
        Bind.bind, Option.bind, Pure.pure]; rfl
    intro v_sin hv_sin
    -- Load x0, cast x0, load x1, cast x1 (abstract at x1!)
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute]
      refine safeOp_load_ptr_maskOther M (some .fp32) bounds _ (safeOp_ref ..) (hmX_safe ..)
        (by rw [safeOp_broadcast]; exact safeOp_const ..)
        (ptrs := v_X) (active := maskX)
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, rtLoadName_ne_all, String.reduceEq, not_false_eq_true, ne_eq])
        (hmX_ev _ _ (by simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_rm, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_sl, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_same, State.setReg_ne_name, rtLoadName_ne_all, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_rdh, String.reduceEq, not_false_eq_true, ne_eq])) ?_
      intro ⟨mi, ki, _⟩ hi; simp only [maskX, Bool.and_eq_true, decide_eq_true_eq] at hi
      rw [hv_X']; exact hXB mi.val ki.val mi.isLt hi.1 (by omega)
    · exact evalExpr_compute_load_fp32_ptr_maskOther M
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, rtLoadName_ne_all, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (hmX_ev _ _ (by simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_rm, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_sl, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_same, State.setReg_ne_name, rtLoadName_ne_all, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_rdh, String.reduceEq, not_false_eq_true, ne_eq]))
        (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
    intro v_lx0 hv_lx0
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute, ComputeDType.eraseDType]; exact (safeOp_castFloat ..).mpr (safeOp_ref ..)
    · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, FloatDType.toTileDType, State.setReg_same, ofFloat, toFloat,
        Bind.bind, Option.bind, Pure.pure]; rfl
    intro v_x0 hv_x0
    have hx1_ptr_ev : ∀ (w : State α) (pr : Option ComputeDType),
        w.regs .ptr [BLOCK_M, BLOCK_K / 2] "X" = some v_X →
        w.regs .nat [] "rotary_dim_half" = some (fun _ => rotary_dim / 2) →
        evalOp M pr (.ptrAdd Broadcast.scalarR (.ref .ptr [BLOCK_M, BLOCK_K / 2] "X")
          (.mul .nat Broadcast.nil (.ref .nat [] "rotary_dim_half") (.constNat stride_x_headdim))) w =
        some (fun i : TileIndex [BLOCK_M, BLOCK_K / 2] =>
          (X, xBase + ((pidM * BLOCK_M + i.1.val) * stride_x_seqlen + i.2.1.val * stride_x_headdim) + (rotary_dim / 2) * stride_x_headdim)) := by
      intro w pr h1 h2; simp only [evalOp, h1, h2, bop, numeric, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure]
      congr 1; funext ⟨mi, ki, _⟩
      simp only [bop, Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil, hv_X']
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute]
      refine safeOp_load_ptr_maskOther M (some .fp32) bounds _
        (by simp only [Safety.safeOp, safeOp_ref_eq, and_self]) (hmX_safe ..)
        (by rw [safeOp_broadcast]; exact safeOp_const ..)
        (active := maskX)
        (hx1_ptr_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, rtLoadName_ne_all, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_rdh, String.reduceEq, not_false_eq_true, ne_eq]))
        (hmX_ev _ _ (by simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_rm, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_sl, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_same, State.setReg_ne_name, rtLoadName_ne_all, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_rdh, String.reduceEq, not_false_eq_true, ne_eq])) ?_
      intro ⟨mi, ki, _⟩ hi; simp only [maskX, Bool.and_eq_true, decide_eq_true_eq] at hi
      dsimp only
      have hxb := hXB mi.val (ki.val + rotary_dim / 2) mi.isLt hi.1 (by omega)
      have heq : xBase + ((pidM * BLOCK_M + mi.val) * stride_x_seqlen + ki.val * stride_x_headdim) + (rotary_dim / 2) * stride_x_headdim =
          xBase + ((pidM * BLOCK_M + mi.val) * stride_x_seqlen + (ki.val + rotary_dim / 2) * stride_x_headdim) := by ring
      rw [heq]; exact hxb
    · exact evalExpr_compute_load_fp32_ptr_maskOther M
        (hx1_ptr_ev _ _ (by simp only [State.setReg_same, State.setReg_ne_name, rtLoadName_ne_all, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_rdh, String.reduceEq, not_false_eq_true, ne_eq]))
        (hmX_ev _ _ (by simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_rm, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_sl, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_same, State.setReg_ne_name, rtLoadName_ne_all, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_rdh, String.reduceEq, not_false_eq_true, ne_eq]))
        (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
    intro v_lx1 hv_lx1
    apply both_run_cons_assign_abs M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute, ComputeDType.eraseDType]; exact (safeOp_castFloat ..).mpr (safeOp_ref ..)
    · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, FloatDType.toTileDType, State.setReg_same, ofFloat, toFloat,
        Bind.bind, Option.bind, Pure.pure]; rfl
    intro v_x1 sA hv_x1 hsAm _ _ _ hsA_x1 hsAr_ne
    have hsA_cos : sA.regs .real [BLOCK_M, BLOCK_K / 2] "cos" = some v_cos := by
      rw [hsAr_ne _ _ _ (by decide)]; simp only [State.setReg_same, State.setReg_ne_name, rtLoadName_ne_all, String.reduceEq, not_false_eq_true, ne_eq]
    have hsA_sin : sA.regs .real [BLOCK_M, BLOCK_K / 2] "sin" = some v_sin := by
      rw [hsAr_ne _ _ _ (by decide)]; simp only [State.setReg_same, State.setReg_ne_name, rtLoadName_ne_all, String.reduceEq, not_false_eq_true, ne_eq]
    have hsA_x0 : sA.regs .real [BLOCK_M, BLOCK_K / 2] "x0" = some v_x0 := by
      rw [hsAr_ne _ _ _ (by decide)]; simp only [State.setReg_same, State.setReg_ne_name, rtLoadName_ne_all, String.reduceEq, not_false_eq_true, ne_eq]
    have hsA_OUT : sA.regs .ptr [] "OUT" = some (fun _ => (OUT, outBase)) := by
      rw [hsAr_ne _ _ _ (by decide)]; simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_OUT, String.reduceEq, not_false_eq_true, ne_eq]
    have hsA_rm : sA.regs .nat [BLOCK_M] "rm" = some (fun i => pidM * BLOCK_M + i.1.val) := by
      rw [hsAr_ne _ _ _ (by decide)]; simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_rm, String.reduceEq, not_false_eq_true, ne_eq]
    have hsA_rkh : sA.regs .nat [BLOCK_K / 2] "rk_half" = some v_rkh := by
      rw [hsAr_ne _ _ _ (by decide)]; simp only [State.setReg_same, State.setReg_ne_name, rtLoadName_ne_all, String.reduceEq, not_false_eq_true, ne_eq]
    have hsA_sl : sA.regs .int [] "seqlen" = some (fun _ => (effLen : Int)) := by
      rw [hsAr_ne _ _ _ (by decide)]; simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_sl, String.reduceEq, not_false_eq_true, ne_eq]
    have hsA_rdh : sA.regs .nat [] "rotary_dim_half" = some (fun _ => rotary_dim / 2) := by
      rw [hsAr_ne _ _ _ (by decide)]; simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_rdh, String.reduceEq, not_false_eq_true, ne_eq]
    -- if CONJUGATE: sin = -sin (handle uniformly via step!)
    let v_sin_eff : Values α .real [BLOCK_M, BLOCK_K / 2] :=
      if CONJUGATE then fun i => M.unary (some .fp32) (.neg .real) (v_sin i) else v_sin
    let sB : State α := if CONJUGATE then sA.setReg "sin" .real [BLOCK_M, BLOCK_K / 2] v_sin_eff else sA
    have hconj_step : step M (.ifThen (.constBool CONJUGATE)
        [.assign .real [BLOCK_M, BLOCK_K / 2] "sin" (.compute (.alg .fp32 (.negFloat .real (.ref .real [BLOCK_M, BLOCK_K / 2] "sin"))))]) sA = some sB := by
      cases CONJUGATE
      · simp only [step, evalOp, sB, Bool.false_eq_true, ↓reduceIte, Bind.bind, Option.bind, Pure.pure]
      · simp only [step, evalOp, run, evalExpr, evalComputeOp, ComputeDType.eraseDType, FloatDType.toTileDType, hsA_sin, ofFloat, toFloat,
          id_eq, sB, v_sin_eff, ↓reduceIte, Bind.bind, Option.bind, Pure.pure]
    have hconj_safe : Safety.stepSafe M bounds (.ifThen (.constBool CONJUGATE)
        [.assign .real [BLOCK_M, BLOCK_K / 2] "sin" (.compute (.alg .fp32 (.negFloat .real (.ref .real [BLOCK_M, BLOCK_K / 2] "sin"))))]) sA := by
      rw [Safety.stepSafe_unfold]; refine ⟨by simp only [Safety.safeOp], ?_⟩
      simp only [evalOp]
      cases CONJUGATE
      · simp only [Bool.false_eq_true, ↓reduceIte]
      · simp only [↓reduceIte]; rw [Safety.traceSafeList_cons]
        refine ⟨by rw [Safety.stepSafe_unfold]; simp only [Safety.safeExpr, Safety.safeCompute, ComputeDType.eraseDType]; rw [Safety.safeOp_unfold]; exact safeOp_ref .., fun _ _ => Safety.traceSafeList_nil ..⟩
    have hsBm : sB.mem = s.mem := by cases CONJUGATE <;> simp only [sB, State.setReg_mem, hsAm, hum, Bool.false_eq_true, ↓reduceIte]
    have hsB_sin : sB.regs .real [BLOCK_M, BLOCK_K / 2] "sin" = some v_sin_eff := by
      cases CONJUGATE <;> simp only [sB, v_sin_eff, State.setReg_same, hsA_sin, Bool.false_eq_true, ↓reduceIte]
    have hsB_cos : sB.regs .real [BLOCK_M, BLOCK_K / 2] "cos" = some v_cos := by
      cases CONJUGATE <;> simp only [sB, State.setReg_ne_name, Bool.false_eq_true, hsA_cos, ↓reduceIte, String.reduceEq, not_false_eq_true, ne_eq]
    have hsB_x0 : sB.regs .real [BLOCK_M, BLOCK_K / 2] "x0" = some v_x0 := by
      cases CONJUGATE <;> simp only [sB, State.setReg_ne_name, Bool.false_eq_true, hsA_x0, ↓reduceIte, String.reduceEq, not_false_eq_true, ne_eq]
    have hsB_x1 : sB.regs .real [BLOCK_M, BLOCK_K / 2] "x1" = some v_x1 := by
      cases CONJUGATE <;> simp only [sB, State.setReg_ne_name, Bool.false_eq_true, hsA_x1, ↓reduceIte, String.reduceEq, not_false_eq_true, ne_eq]
    have hsB_OUT : sB.regs .ptr [] "OUT" = some (fun _ => (OUT, outBase)) := by
      cases CONJUGATE <;> simp only [sB, State.setReg_ne_name, Bool.false_eq_true, hsA_OUT, ↓reduceIte, String.reduceEq, not_false_eq_true, ne_eq]
    have hsB_rm : sB.regs .nat [BLOCK_M] "rm" = some (fun i => pidM * BLOCK_M + i.1.val) := by
      cases CONJUGATE <;> simp only [sB, State.setReg_ne_name, Bool.false_eq_true, hsA_rm, ↓reduceIte, String.reduceEq, not_false_eq_true, ne_eq]
    have hsB_rkh : sB.regs .nat [BLOCK_K / 2] "rk_half" = some v_rkh := by
      cases CONJUGATE <;> simp only [sB, State.setReg_ne_name, Bool.false_eq_true, hsA_rkh, ↓reduceIte, String.reduceEq, not_false_eq_true, ne_eq]
    have hsB_sl : sB.regs .int [] "seqlen" = some (fun _ => (effLen : Int)) := by
      cases CONJUGATE <;> simp only [sB, State.setReg_ne_name, Bool.false_eq_true, hsA_sl, ↓reduceIte, String.reduceEq, not_false_eq_true, ne_eq]
    have hsB_rdh : sB.regs .nat [] "rotary_dim_half" = some (fun _ => rotary_dim / 2) := by
      cases CONJUGATE <;> simp only [sB, State.setReg_ne_name, Bool.false_eq_true, hsA_rdh, ↓reduceIte, String.reduceEq, not_false_eq_true, ne_eq]
    apply both_run_cons_step M bounds hconj_safe hconj_step
    -- o0, o1, OUT
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute, Safety.safeOp, ComputeDType.eraseDType, and_self]
    · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, hsB_x0, hsB_x1, hsB_cos, hsB_sin,
        bop, numeric, Bind.bind, Option.bind, Pure.pure]; rfl
    intro v_o0 hv_o0
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute, Safety.safeOp, ComputeDType.eraseDType, and_self]
    · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, State.setReg_ne_name,
        hsB_x0, hsB_x1, hsB_cos, hsB_sin, bop, numeric, Bind.bind, Option.bind, Pure.pure,
        String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_o1 hv_o1
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq]
      exact ⟨trivial, ⟨⟨safeOp_expand1_ref .., trivial⟩, ⟨safeOp_expand1_ref .., trivial⟩⟩⟩
    · simp only [evalExpr, evalOp, State.setReg_ne_name, hsB_OUT, hsB_rm, hsB_rkh,
        bop, numeric, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
        String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_OUT hv_OUT
    have hv_OUT' : ∀ i : TileIndex [BLOCK_M, BLOCK_K / 2],
        v_OUT i = (OUT, outBase + ((pidM * BLOCK_M + i.1.val) * stride_out_seqlen + i.2.1.val * stride_out_headdim)) := by
      intro ⟨mi, ki, _⟩; rw [hv_OUT, hv_rkh]
      simp only [bop, Broadcast.leftIndex_scalarL, Broadcast.rightIndex_scalarL, Broadcast.leftIndex_consR, Broadcast.rightIndex_consR,
        Broadcast.leftIndex_consL, Broadcast.rightIndex_consL, Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR,
        Broadcast.leftIndex_nil, Broadcast.rightIndex_nil, TileShape.insertAxis, TileShape.dropInsertedIndex]
    -- Store o0
    apply both_run_cons_store_abs M bounds
    · refine stepSafe_store_ptr_mask M bounds _ (safeOp_ref ..)
        (by simp only [Safety.safeExpr, Safety.safeCompute, ComputeDType.eraseDType]; exact safeOp_ref ..)
        (hmX_safe ..) (ptrs := v_OUT) (active := maskX)
        (by simp only [evalOp, State.setReg_same])
        (hmX_ev _ _ (by simp only [State.setReg_ne_name, hsB_rm, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_ne_name, hsB_sl, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_ne_name, hsB_rkh, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_ne_name, hsB_rdh, String.reduceEq, not_false_eq_true, ne_eq])) ?_
      intro ⟨mi, ki, _⟩ hi; simp only [maskX, Bool.and_eq_true, decide_eq_true_eq] at hi
      rw [hv_OUT']; exact hOutB mi.val ki.val mi.isLt hi.1 (by omega)
    · exact step_store_ptr_mask_eq M
        (by simp only [evalOp, State.setReg_same]; rfl)
        (by simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, State.setReg_same, State.setReg_ne_name,
          String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (hmX_ev _ _ (by simp only [State.setReg_ne_name, hsB_rm, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_ne_name, hsB_sl, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_ne_name, hsB_rkh, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_ne_name, hsB_rdh, String.reduceEq, not_false_eq_true, ne_eq]))
    intro s1 m1 hm1 hs1m hs1r _ _ _
    -- Store o1
    have hout1_ptr_ev : ∀ (w : State α),
        w.regs .ptr [BLOCK_M, BLOCK_K / 2] "OUT" = some v_OUT →
        w.regs .nat [] "rotary_dim_half" = some (fun _ => rotary_dim / 2) →
        evalOp M none (.ptrAdd Broadcast.scalarR (.ref .ptr [BLOCK_M, BLOCK_K / 2] "OUT")
          (.mul .nat Broadcast.nil (.ref .nat [] "rotary_dim_half") (.constNat stride_out_headdim))) w =
        some (fun i : TileIndex [BLOCK_M, BLOCK_K / 2] =>
          (OUT, outBase + ((pidM * BLOCK_M + i.1.val) * stride_out_seqlen + i.2.1.val * stride_out_headdim) + (rotary_dim / 2) * stride_out_headdim)) := by
      intro w h1 h2; simp only [evalOp, h1, h2, bop, numeric, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure]
      congr 1; funext ⟨mi, ki, _⟩
      simp only [bop, Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil, hv_OUT']
    apply both_run_cons_store_abs M bounds
    · refine stepSafe_store_ptr_mask M bounds _
        (by simp only [Safety.safeOp, safeOp_ref_eq, and_self])
        (by simp only [Safety.safeExpr, Safety.safeCompute, ComputeDType.eraseDType]; exact safeOp_ref ..)
        (hmX_safe ..) (active := maskX)
        (hout1_ptr_ev _ (by simp only [hs1r, State.setReg_same])
          (by simp only [hs1r, State.setReg_ne_name, hsB_rdh, String.reduceEq, not_false_eq_true, ne_eq]))
        (hmX_ev _ _ (by simp only [hs1r, State.setReg_ne_name, hsB_rm, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [hs1r, State.setReg_ne_name, hsB_sl, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [hs1r, State.setReg_ne_name, hsB_rkh, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [hs1r, State.setReg_ne_name, hsB_rdh, String.reduceEq, not_false_eq_true, ne_eq])) ?_
      intro ⟨mi, ki, _⟩ hi; simp only [maskX, Bool.and_eq_true, decide_eq_true_eq] at hi
      dsimp only
      have hob := hOutB mi.val (ki.val + rotary_dim / 2) mi.isLt hi.1 (by omega)
      have heq : outBase + ((pidM * BLOCK_M + mi.val) * stride_out_seqlen + ki.val * stride_out_headdim) + (rotary_dim / 2) * stride_out_headdim =
          outBase + ((pidM * BLOCK_M + mi.val) * stride_out_seqlen + (ki.val + rotary_dim / 2) * stride_out_headdim) := by ring
      rw [heq]; exact hob
    · exact step_store_ptr_mask_eq M
        (hout1_ptr_ev _ (by simp only [hs1r, State.setReg_same])
          (by simp only [hs1r, State.setReg_ne_name, hsB_rdh, String.reduceEq, not_false_eq_true, ne_eq]))
        (by simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, hs1r, State.setReg_same, State.setReg_ne_name,
          String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (hmX_ev _ _ (by simp only [hs1r, State.setReg_ne_name, hsB_rm, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [hs1r, State.setReg_ne_name, hsB_sl, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [hs1r, State.setReg_ne_name, hsB_rkh, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [hs1r, State.setReg_ne_name, hsB_rdh, String.reduceEq, not_false_eq_true, ne_eq]))
    intro s2 m2 hm2 hs2m _ _ _ _
    simp only [State.setReg_mem, hsBm] at hm1
    simp only [hs1m] at hm2
    apply both_run_nil M bounds; apply both_run_nil M bounds
    refine ⟨?_, ?_, fun h => absurd h (by decide)⟩
    · intro r o hnot; rw [hs2m]
      have h2 : m2 r o = m1 r o := by
        rw [hm2]; apply memFold_frame; intro ⟨mi, ki, _⟩ _ ha
        simp only [maskX, Bool.and_eq_true, decide_eq_true_eq] at ha
        by_contra hc; push Not at hc; apply hnot
        exact ⟨hc.1, mi.val, ki.val, mi.isLt, ki.isLt, ha.1, ha.2, Or.inr hc.2⟩
      have h1 : m1 r o = s.mem r o := by
        rw [hm1]; apply memFold_frame; intro ⟨mi, ki, _⟩ _ ha
        simp only [maskX, Bool.and_eq_true, decide_eq_true_eq] at ha
        by_contra hc; push Not at hc; apply hnot; rw [hv_OUT'] at hc
        exact ⟨hc.1, mi.val, ki.val, mi.isLt, ki.isLt, ha.1, ha.2, Or.inl hc.2⟩
      exact h2.trans h1
    · intro _ mi ki hmi hki hm_lt hk_lt
      let idx : TileIndex [BLOCK_M, BLOCK_K / 2] := (⟨mi, hmi⟩, ⟨ki, hki⟩, PUnit.unit)
      have ha : maskX idx = Bool.true := by simp only [maskX, idx, hm_lt, hk_lt, decide_true, Bool.and_self]
      have hinj : ∀ (m1' m2' d1' d2' : Nat), d1' < rotary_dim → d2' < rotary_dim →
          outBase + (m1' * stride_out_seqlen + d1' * stride_out_headdim) =
          outBase + (m2' * stride_out_seqlen + d2' * stride_out_headdim) →
          m1' = m2' ∧ d1' = d2' := by
        intro m1' m2' d1' d2' hd1 hd2 heq
        have h1 := Nat.add_left_cancel heq
        have hd1' : d1' * stride_out_headdim < stride_out_seqlen := Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hd1 hod) hos
        have hd2' : d2' * stride_out_headdim < stride_out_seqlen := Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hd2 hod) hos
        have ⟨hm, hd⟩ := stride2_inj hd1' hd2' h1
        exact ⟨hm, Nat.mul_right_cancel hod hd⟩
      have hrb1 : m1 OUT (outBase + ((pidM * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim)) =
          Cell.mk .real (v_o0 idx) := by
        have h1 := memFold_readback_tile maskX v_OUT (fun i => Cell.mk .real (v_o0 i)) s.mem idx ha (by
          intro ⟨mi', ki', _⟩ haj hEq
          simp only [maskX, Bool.and_eq_true, decide_eq_true_eq] at haj
          have hEq2 := congrArg Prod.snd hEq; dsimp only [idx] at hEq2; rw [hv_OUT', hv_OUT'] at hEq2; dsimp only at hEq2
          have ⟨hm, hk⟩ := hinj _ _ _ _ (by omega) (by omega) hEq2
          exact Prod.ext (Fin.ext (by dsimp only [idx]; omega)) (Prod.ext (Fin.ext (by dsimp only [idx]; exact hk)) rfl))
        dsimp only at h1; rw [hv_OUT'] at h1; rw [hm1]; exact h1
      have hrb2 : m2 OUT (outBase + ((pidM * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim) + (rotary_dim / 2) * stride_out_headdim) =
          Cell.mk .real (v_o1 idx) := by
        have h2 := memFold_readback_tile maskX
          (fun i : TileIndex [BLOCK_M, BLOCK_K / 2] =>
            (OUT, outBase + ((pidM * BLOCK_M + i.1.val) * stride_out_seqlen + i.2.1.val * stride_out_headdim) + (rotary_dim / 2) * stride_out_headdim))
          (fun i => Cell.mk .real (v_o1 i)) m1 idx ha (by
          intro ⟨mi', ki', _⟩ haj hEq
          simp only [maskX, Bool.and_eq_true, decide_eq_true_eq] at haj
          have hEq2 := congrArg Prod.snd hEq; dsimp only [idx] at hEq2
          have hEq2' : outBase + ((pidM * BLOCK_M + mi'.val) * stride_out_seqlen + (ki'.val + rotary_dim / 2) * stride_out_headdim) =
              outBase + ((pidM * BLOCK_M + mi) * stride_out_seqlen + (ki + rotary_dim / 2) * stride_out_headdim) := by
            have := hEq2; ring_nf at this ⊢; exact this
          have ⟨hm, hk⟩ := hinj _ _ _ _ (by omega) (by omega) hEq2'
          exact Prod.ext (Fin.ext (by dsimp only [idx]; omega)) (Prod.ext (Fin.ext (by dsimp only [idx]; omega)) rfl))
        dsimp only at h2; rw [hm2]; exact h2
      have h21 : m2 OUT (outBase + ((pidM * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim)) =
          m1 OUT (outBase + ((pidM * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim)) := by
        rw [hm2]; apply memFold_frame; intro ⟨mi', ki', _⟩ _ haj
        simp only [maskX, Bool.and_eq_true, decide_eq_true_eq] at haj
        right; dsimp only; intro hEq
        have hEq' : outBase + ((pidM * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim) =
            outBase + ((pidM * BLOCK_M + mi'.val) * stride_out_seqlen + (ki'.val + rotary_dim / 2) * stride_out_headdim) := by
          have := hEq; ring_nf at this ⊢; exact this
        have ⟨_, hk⟩ := hinj _ _ _ _ (by omega) (by omega) hEq'; omega
      have hv_cos_idx : v_cos idx = M.cast (some .fp32) .real .real (if pidM * BLOCK_M + mi + seqOffset < seqlen_ro then
          M.fp32Load ((s.mem COS ((pidM * BLOCK_M + mi + seqOffset) * (rotary_dim / 2) + ki)).read .real)
          else M.fp32Load (M.literal (some .fp32) .real 1.0)) := by
        rw [hv_cos, hv_lcos]; simp only [idx, maskCS, State.setReg_mem, hum, hv_COS', hk_lt, decide_true, Bool.and_true, id_eq]
        by_cases hcs : pidM * BLOCK_M + mi + seqOffset < seqlen_ro
        · simp only [hcs, decide_true, ↓reduceIte]
        · simp only [hcs, decide_false, Bool.false_eq_true, ↓reduceIte]
      have hv_sin_idx : v_sin idx = M.cast (some .fp32) .real .real (if pidM * BLOCK_M + mi + seqOffset < seqlen_ro then
          M.fp32Load ((s.mem SIN ((pidM * BLOCK_M + mi + seqOffset) * (rotary_dim / 2) + ki)).read .real)
          else M.fp32Load (M.literal (some .fp32) .real 0.0)) := by
        rw [hv_sin, hv_lsin]; simp only [idx, maskCS, State.setReg_mem, hum, hv_SIN', hk_lt, decide_true, Bool.and_true, id_eq]
        by_cases hcs : pidM * BLOCK_M + mi + seqOffset < seqlen_ro
        · simp only [hcs, decide_true, ↓reduceIte]
        · simp only [hcs, decide_false, Bool.false_eq_true, ↓reduceIte]
      have hv_sineff_idx : v_sin_eff idx = if CONJUGATE then M.unary (some .fp32) (.neg .real) (v_sin idx) else v_sin idx := by
        cases CONJUGATE <;> rfl
      have hv_x0_idx : v_x0 idx = M.cast (some .fp32) .real .real
          (M.fp32Load ((s.mem X (xBase + ((pidM * BLOCK_M + mi) * stride_x_seqlen + ki * stride_x_headdim))).read .real)) := by
        rw [hv_x0, hv_lx0]; simp only [idx, maskX, State.setReg_mem, hum, hv_X', hm_lt, hk_lt, decide_true, Bool.and_self, ↓reduceIte, id_eq]
      have hv_x1_idx : v_x1 idx = M.cast (some .fp32) .real .real
          (M.fp32Load ((s.mem X (xBase + ((pidM * BLOCK_M + mi) * stride_x_seqlen + ki * stride_x_headdim) + (rotary_dim / 2) * stride_x_headdim)).read .real)) := by
        rw [hv_x1, hv_lx1]; simp only [idx, maskX, State.setReg_mem, hum, hm_lt, hk_lt, decide_true, Bool.and_self, ↓reduceIte, id_eq]
      constructor
      · rw [hs2m, h21, hrb1]; congr 1
        simp only [rtNonInterleavedOpaquePair, hv_o0, bop, Broadcast.leftIndex_consSame, Broadcast.leftIndex_nil,
          Broadcast.rightIndex_consSame, Broadcast.rightIndex_nil, hv_x0_idx, hv_x1_idx, hv_sineff_idx, hv_cos_idx, hv_sin_idx]
      · rw [hs2m, hrb2]; congr 1
        simp only [rtNonInterleavedOpaquePair, hv_o1, bop, Broadcast.leftIndex_consSame, Broadcast.leftIndex_nil,
          Broadcast.rightIndex_consSame, Broadcast.rightIndex_nil, hv_x0_idx, hv_x1_idx, hv_sineff_idx, hv_cos_idx, hv_sin_idx]
  · -- Interleaved (`INTERLEAVED = Bool.true`)
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    -- rk_swap
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
    · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric, numericLe, natLe, integralMod,
        Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
        String.reduceEq, not_false_eq_true, ne_eq]
      rw [if_pos (by
        rw [List.all_eq_true]; intro ⟨k, _⟩ _
        simp only [hv_rk, bop, Broadcast.leftIndex, Broadcast.rightIndex, decide_eq_true_eq]
        exact rtSwapIdx_ge_one k.val)]
    intro v_rkswap hv_rkswap
    have hv_rkswap' : ∀ i : TileIndex [BLOCK_K], v_rkswap i = rtSwapIdx i.1.val := by
      intro ⟨k, _⟩; rw [hv_rkswap, hv_rk]
      simp only [rtSwapIdx, bop, Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR,
        Broadcast.leftIndex_consSame, Broadcast.rightIndex_consSame, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil]
    -- rk_repeat
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_arange, and_self]
    · simp only [evalExpr, evalOp, bop, integralFloorDiv, Broadcast.leftIndex, Broadcast.rightIndex,
        Bind.bind, Option.bind, Pure.pure]; rfl
    intro v_rkrep hv_rkrep
    have hv_rkrep' : ∀ i : TileIndex [BLOCK_K], v_rkrep i = i.1.val / 2 := by
      intro ⟨k, _⟩; rw [hv_rkrep]
      simp only [bop, Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR]
    -- X0, X1, COS, SIN ptrs
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq]
      exact ⟨trivial, ⟨⟨safeOp_expand1_ref .., trivial⟩, ⟨safeOp_expand1_ref .., trivial⟩⟩⟩
    · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, hu_X, hu_rm,
        bop, numeric, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
        String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_X0 hv_X0
    have hv_X0' : ∀ i : TileIndex [BLOCK_M, BLOCK_K],
        v_X0 i = (X, xBase + ((pidM * BLOCK_M + i.1.val) * stride_x_seqlen + i.2.1.val * stride_x_headdim)) := by
      intro ⟨mi, ki, _⟩; rw [hv_X0, hv_rk]
      simp only [bop, Broadcast.leftIndex_scalarL, Broadcast.rightIndex_scalarL, Broadcast.leftIndex_consR, Broadcast.rightIndex_consR,
        Broadcast.leftIndex_consL, Broadcast.rightIndex_consL, Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR,
        Broadcast.leftIndex_nil, Broadcast.rightIndex_nil, TileShape.insertAxis, TileShape.dropInsertedIndex]
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq]
      exact ⟨trivial, ⟨⟨safeOp_expand1_ref .., trivial⟩, ⟨safeOp_expand1_ref .., trivial⟩⟩⟩
    · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, hu_X, hu_rm,
        bop, numeric, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
        String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_X1 hv_X1
    have hv_X1' : ∀ i : TileIndex [BLOCK_M, BLOCK_K],
        v_X1 i = (X, xBase + ((pidM * BLOCK_M + i.1.val) * stride_x_seqlen + rtSwapIdx i.2.1.val * stride_x_headdim)) := by
      intro ⟨mi, ki, _⟩; rw [hv_X1]
      simp only [bop, Broadcast.leftIndex_scalarL, Broadcast.rightIndex_scalarL, Broadcast.leftIndex_consR, Broadcast.rightIndex_consR,
        Broadcast.leftIndex_consL, Broadcast.rightIndex_consL, Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR,
        Broadcast.leftIndex_nil, Broadcast.rightIndex_nil, TileShape.insertAxis, TileShape.dropInsertedIndex, hv_rkswap']
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, safeOp_castIntToNat]
      exact ⟨trivial, ⟨⟨safeOp_expand1_ref .., trivial⟩, safeOp_expand1_ref ..⟩⟩
    · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, hu_rmcs, hu_rdh,
        bop, numeric, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
        String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_COS hv_COS
    have hv_COS' : ∀ i : TileIndex [BLOCK_M, BLOCK_K],
        v_COS i = (COS, (pidM * BLOCK_M + i.1.val + seqOffset) * (rotary_dim / 2) + i.2.1.val / 2) := by
      intro ⟨mi, ki, _⟩; rw [hv_COS]
      simp only [bop, Broadcast.leftIndex_scalarL, Broadcast.rightIndex_scalarL, Broadcast.leftIndex_consR, Broadcast.rightIndex_consR,
        Broadcast.leftIndex_consL, Broadcast.rightIndex_consL, Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR,
        Broadcast.leftIndex_nil, Broadcast.rightIndex_nil, TileShape.insertAxis, TileShape.dropInsertedIndex, hv_rkrep', Nat.zero_add, Int.ofNat_eq_natCast]
      exact Prod.ext rfl (int_nat_mul_add_toNat _ _ _)
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, safeOp_castIntToNat]
      exact ⟨trivial, ⟨⟨safeOp_expand1_ref .., trivial⟩, safeOp_expand1_ref ..⟩⟩
    · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, hu_rmcs, hu_rdh,
        bop, numeric, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
        String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_SIN hv_SIN
    have hv_SIN' : ∀ i : TileIndex [BLOCK_M, BLOCK_K],
        v_SIN i = (SIN, (pidM * BLOCK_M + i.1.val + seqOffset) * (rotary_dim / 2) + i.2.1.val / 2) := by
      intro ⟨mi, ki, _⟩; rw [hv_SIN]
      simp only [bop, Broadcast.leftIndex_scalarL, Broadcast.rightIndex_scalarL, Broadcast.leftIndex_consR, Broadcast.rightIndex_consR,
        Broadcast.leftIndex_consL, Broadcast.rightIndex_consL, Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR,
        Broadcast.leftIndex_nil, Broadcast.rightIndex_nil, TileShape.insertAxis, TileShape.dropInsertedIndex, hv_rkrep', Nat.zero_add, Int.ofNat_eq_natCast]
      exact Prod.ext rfl (int_nat_mul_add_toNat _ _ _)
    -- Mask helpers for interleaved
    let maskCS : Values α .bool [BLOCK_M, BLOCK_K] := fun i =>
      decide (pidM * BLOCK_M + i.1.val + seqOffset < seqlen_ro) && decide (i.2.1.val / 2 < rotary_dim / 2)
    let maskX0 : Values α .bool [BLOCK_M, BLOCK_K] := fun i =>
      decide (pidM * BLOCK_M + i.1.val < effLen) && decide (i.2.1.val < rotary_dim)
    let maskX1 : Values α .bool [BLOCK_M, BLOCK_K] := fun i =>
      decide (pidM * BLOCK_M + i.1.val < effLen) && decide (rtSwapIdx i.2.1.val < rotary_dim)
    have hmCS_ev : ∀ (w : State α) (pr : Option ComputeDType),
        w.regs .int [BLOCK_M] "rm_cs" = some (fun i => ((pidM * BLOCK_M + i.1.val + seqOffset : Nat) : Int)) →
        w.regs .nat [BLOCK_K] "rk_repeat" = some v_rkrep →
        w.regs .nat [] "rotary_dim_half" = some (fun _ => rotary_dim / 2) →
        evalOp M pr (.boolAnd Broadcast.nil.consL.consR
          (.lt .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [BLOCK_M] "rm_cs")) (.castNatToInt (.constNat seqlen_ro)))
          (.lt .nat Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.ref .nat [BLOCK_K] "rk_repeat")) (.ref .nat [] "rotary_dim_half"))) w =
        some maskCS := by
      intro w pr h1 h2 h3; simp only [evalOp, h1, h2, h3, bop, numericLt, natLt, Broadcast.leftIndex, Broadcast.rightIndex,
        Bind.bind, Option.bind, Pure.pure]
      congr 1; funext ⟨mi, ki, _⟩
      simp only [maskCS, hv_rkrep', bop, Broadcast.leftIndex_consR, Broadcast.rightIndex_consR, Broadcast.leftIndex_consL, Broadcast.rightIndex_consL,
        Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil,
        TileShape.insertAxis, TileShape.dropInsertedIndex, Int.ofNat_eq_natCast, Int.ofNat_lt]
    have hmX0_ev : ∀ (w : State α) (pr : Option ComputeDType),
        w.regs .nat [BLOCK_M] "rm" = some (fun i => pidM * BLOCK_M + i.1.val) →
        w.regs .int [] "seqlen" = some (fun _ => (effLen : Int)) →
        w.regs .nat [BLOCK_K] "rk" = some v_rk →
        evalOp M pr (.boolAnd Broadcast.nil.consL.consR
          (.lt .int Broadcast.scalarR (.castNatToInt (.expandDim ⟨1, by simp⟩ (.ref .nat [BLOCK_M] "rm"))) (.ref .int [] "seqlen"))
          (.lt .nat Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.ref .nat [BLOCK_K] "rk")) (.constNat rotary_dim))) w =
        some maskX0 := by
      intro w pr h1 h2 h3; simp only [evalOp, h1, h2, h3, bop, numericLt, natLt, Broadcast.leftIndex, Broadcast.rightIndex,
        Bind.bind, Option.bind, Pure.pure]
      congr 1; funext ⟨mi, ki, _⟩
      simp only [maskX0, hv_rk, bop, Broadcast.leftIndex_consR, Broadcast.rightIndex_consR, Broadcast.leftIndex_consL, Broadcast.rightIndex_consL,
        Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil,
        TileShape.insertAxis, TileShape.dropInsertedIndex, Int.ofNat_eq_natCast, Int.ofNat_lt]
    have hmX1_ev : ∀ (w : State α) (pr : Option ComputeDType),
        w.regs .nat [BLOCK_M] "rm" = some (fun i => pidM * BLOCK_M + i.1.val) →
        w.regs .int [] "seqlen" = some (fun _ => (effLen : Int)) →
        w.regs .nat [BLOCK_K] "rk_swap" = some v_rkswap →
        evalOp M pr (.boolAnd Broadcast.nil.consL.consR
          (.lt .int Broadcast.scalarR (.castNatToInt (.expandDim ⟨1, by simp⟩ (.ref .nat [BLOCK_M] "rm"))) (.ref .int [] "seqlen"))
          (.lt .nat Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.ref .nat [BLOCK_K] "rk_swap")) (.constNat rotary_dim))) w =
        some maskX1 := by
      intro w pr h1 h2 h3; simp only [evalOp, h1, h2, h3, bop, numericLt, natLt, Broadcast.leftIndex, Broadcast.rightIndex,
        Bind.bind, Option.bind, Pure.pure]
      congr 1; funext ⟨mi, ki, _⟩
      simp only [maskX1, hv_rkswap', bop, Broadcast.leftIndex_consR, Broadcast.rightIndex_consR, Broadcast.leftIndex_consL, Broadcast.rightIndex_consL,
        Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil,
        TileShape.insertAxis, TileShape.dropInsertedIndex, Int.ofNat_eq_natCast, Int.ofNat_lt]
    have hmCS_safe : ∀ (w : State α) (pr : Option ComputeDType),
        Safety.safeOp M pr bounds w (.boolAnd Broadcast.nil.consL.consR
          (.lt .int Broadcast.scalarR (.expandDim ⟨1, by simp⟩ (.ref .int [BLOCK_M] "rm_cs")) (.castNatToInt (.constNat seqlen_ro)))
          (.lt .nat Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.ref .nat [BLOCK_K] "rk_repeat")) (.ref .nat [] "rotary_dim_half"))) := by
      intro w pr; simp only [Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt]
      exact ⟨⟨safeOp_expand1_ref .., trivial⟩, ⟨safeOp_expand1_ref .., trivial⟩⟩
    have hmX0_safe : ∀ (w : State α) (pr : Option ComputeDType),
        Safety.safeOp M pr bounds w (.boolAnd Broadcast.nil.consL.consR
          (.lt .int Broadcast.scalarR (.castNatToInt (.expandDim ⟨1, by simp⟩ (.ref .nat [BLOCK_M] "rm"))) (.ref .int [] "seqlen"))
          (.lt .nat Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.ref .nat [BLOCK_K] "rk")) (.constNat rotary_dim))) := by
      intro w pr; simp only [Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt]
      exact ⟨⟨safeOp_expand1_ref .., trivial⟩, ⟨safeOp_expand1_ref .., trivial⟩⟩
    have hmX1_safe : ∀ (w : State α) (pr : Option ComputeDType),
        Safety.safeOp M pr bounds w (.boolAnd Broadcast.nil.consL.consR
          (.lt .int Broadcast.scalarR (.castNatToInt (.expandDim ⟨1, by simp⟩ (.ref .nat [BLOCK_M] "rm"))) (.ref .int [] "seqlen"))
          (.lt .nat Broadcast.scalarR (.expandDim ⟨0, by simp⟩ (.ref .nat [BLOCK_K] "rk_swap")) (.constNat rotary_dim))) := by
      intro w pr; simp only [Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt]
      exact ⟨⟨safeOp_expand1_ref .., trivial⟩, ⟨safeOp_expand1_ref .., trivial⟩⟩
    -- Load cos, sin, x0, x1 (abstract at x1!)
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute]
      refine safeOp_load_ptr_maskOther M (some .fp32) bounds _ (safeOp_ref ..) (hmCS_safe ..)
        (by rw [safeOp_broadcast]; exact safeOp_const ..) (ptrs := v_COS) (active := maskCS)
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
        (hmCS_ev _ _ (by simp only [State.setReg_ne_name, hu_rmcs, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_ne_name, hu_rdh, String.reduceEq, not_false_eq_true, ne_eq])) ?_
      intro ⟨mi, ki, _⟩ hi; simp only [maskCS, Bool.and_eq_true, decide_eq_true_eq] at hi
      rw [hv_COS']; exact hCosB mi.val (ki.val / 2) mi.isLt hi.1 hi.2
    · exact evalExpr_compute_load_fp32_ptr_maskOther M
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (hmCS_ev _ _ (by simp only [State.setReg_ne_name, hu_rmcs, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_ne_name, hu_rdh, String.reduceEq, not_false_eq_true, ne_eq]))
        (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
    intro v_lcos hv_lcos
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute, ComputeDType.eraseDType]; exact (safeOp_castFloat ..).mpr (safeOp_ref ..)
    · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, FloatDType.toTileDType, State.setReg_same, ofFloat, toFloat,
        Bind.bind, Option.bind, Pure.pure]; rfl
    intro v_cos hv_cos
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute]
      refine safeOp_load_ptr_maskOther M (some .fp32) bounds _ (safeOp_ref ..) (hmCS_safe ..)
        (by rw [safeOp_broadcast]; exact safeOp_const ..) (ptrs := v_SIN) (active := maskCS)
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, rtLoadName_ne_all, String.reduceEq, not_false_eq_true, ne_eq])
        (hmCS_ev _ _ (by simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_rmcs, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_same, State.setReg_ne_name, rtLoadName_ne_all, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_rdh, String.reduceEq, not_false_eq_true, ne_eq])) ?_
      intro ⟨mi, ki, _⟩ hi; simp only [maskCS, Bool.and_eq_true, decide_eq_true_eq] at hi
      rw [hv_SIN']; exact hSinB mi.val (ki.val / 2) mi.isLt hi.1 hi.2
    · exact evalExpr_compute_load_fp32_ptr_maskOther M
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, rtLoadName_ne_all, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (hmCS_ev _ _ (by simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_rmcs, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_same, State.setReg_ne_name, rtLoadName_ne_all, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_rdh, String.reduceEq, not_false_eq_true, ne_eq]))
        (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
    intro v_lsin hv_lsin
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute, ComputeDType.eraseDType]; exact (safeOp_castFloat ..).mpr (safeOp_ref ..)
    · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, FloatDType.toTileDType, State.setReg_same, ofFloat, toFloat,
        Bind.bind, Option.bind, Pure.pure]; rfl
    intro v_sin hv_sin
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute]
      refine safeOp_load_ptr_maskOther M (some .fp32) bounds _ (safeOp_ref ..) (hmX0_safe ..)
        (by rw [safeOp_broadcast]; exact safeOp_const ..) (ptrs := v_X0) (active := maskX0)
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, rtLoadName_ne_all, String.reduceEq, not_false_eq_true, ne_eq])
        (hmX0_ev _ _ (by simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_rm, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_sl, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_same, State.setReg_ne_name, rtLoadName_ne_all, String.reduceEq, not_false_eq_true, ne_eq])) ?_
      intro ⟨mi, ki, _⟩ hi; simp only [maskX0, Bool.and_eq_true, decide_eq_true_eq] at hi
      rw [hv_X0']; exact hXB mi.val ki.val mi.isLt hi.1 hi.2
    · exact evalExpr_compute_load_fp32_ptr_maskOther M
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, rtLoadName_ne_all, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (hmX0_ev _ _ (by simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_rm, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_sl, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_same, State.setReg_ne_name, rtLoadName_ne_all, String.reduceEq, not_false_eq_true, ne_eq]))
        (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
    intro v_lx0 hv_lx0
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute, ComputeDType.eraseDType]; exact (safeOp_castFloat ..).mpr (safeOp_ref ..)
    · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, FloatDType.toTileDType, State.setReg_same, ofFloat, toFloat,
        Bind.bind, Option.bind, Pure.pure]; rfl
    intro v_x0 hv_x0
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute]
      refine safeOp_load_ptr_maskOther M (some .fp32) bounds _ (safeOp_ref ..) (hmX1_safe ..)
        (by rw [safeOp_broadcast]; exact safeOp_const ..) (ptrs := v_X1) (active := maskX1)
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, rtLoadName_ne_all, String.reduceEq, not_false_eq_true, ne_eq])
        (hmX1_ev _ _ (by simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_rm, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_sl, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_same, State.setReg_ne_name, rtLoadName_ne_all, String.reduceEq, not_false_eq_true, ne_eq])) ?_
      intro ⟨mi, ki, _⟩ hi; simp only [maskX1, Bool.and_eq_true, decide_eq_true_eq] at hi
      rw [hv_X1']; exact hXB mi.val (rtSwapIdx ki.val) mi.isLt hi.1 hi.2
    · exact evalExpr_compute_load_fp32_ptr_maskOther M
        (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, rtLoadName_ne_all, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (hmX1_ev _ _ (by simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_rm, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_sl, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_same, State.setReg_ne_name, rtLoadName_ne_all, String.reduceEq, not_false_eq_true, ne_eq]))
        (by simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl)
    intro v_lx1 hv_lx1
    apply both_run_cons_assign_abs M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute, ComputeDType.eraseDType]; exact (safeOp_castFloat ..).mpr (safeOp_ref ..)
    · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, FloatDType.toTileDType, State.setReg_same, ofFloat, toFloat,
        Bind.bind, Option.bind, Pure.pure]; rfl
    intro v_x1 sA hv_x1 hsAm _ _ _ hsA_x1 hsAr_ne
    have hsA_cos : sA.regs .real [BLOCK_M, BLOCK_K] "cos" = some v_cos := by
      rw [hsAr_ne _ _ _ (by decide)]; simp only [State.setReg_same, State.setReg_ne_name, rtLoadName_ne_all, String.reduceEq, not_false_eq_true, ne_eq]
    have hsA_sin : sA.regs .real [BLOCK_M, BLOCK_K] "sin" = some v_sin := by
      rw [hsAr_ne _ _ _ (by decide)]; simp only [State.setReg_same, State.setReg_ne_name, rtLoadName_ne_all, String.reduceEq, not_false_eq_true, ne_eq]
    have hsA_x0 : sA.regs .real [BLOCK_M, BLOCK_K] "x0" = some v_x0 := by
      rw [hsAr_ne _ _ _ (by decide)]; simp only [State.setReg_same, State.setReg_ne_name, rtLoadName_ne_all, String.reduceEq, not_false_eq_true, ne_eq]
    have hsA_OUT : sA.regs .ptr [] "OUT" = some (fun _ => (OUT, outBase)) := by
      rw [hsAr_ne _ _ _ (by decide)]; simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_OUT, String.reduceEq, not_false_eq_true, ne_eq]
    have hsA_rm : sA.regs .nat [BLOCK_M] "rm" = some (fun i => pidM * BLOCK_M + i.1.val) := by
      rw [hsAr_ne _ _ _ (by decide)]; simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_rm, String.reduceEq, not_false_eq_true, ne_eq]
    have hsA_rk : sA.regs .nat [BLOCK_K] "rk" = some v_rk := by
      rw [hsAr_ne _ _ _ (by decide)]; simp only [State.setReg_same, State.setReg_ne_name, rtLoadName_ne_all, String.reduceEq, not_false_eq_true, ne_eq]
    have hsA_sl : sA.regs .int [] "seqlen" = some (fun _ => (effLen : Int)) := by
      rw [hsAr_ne _ _ _ (by decide)]; simp only [State.setReg_ne_name, rtLoadName_ne_all, hu_sl, String.reduceEq, not_false_eq_true, ne_eq]
    -- if CONJUGATE: sin = -sin
    let v_sin_eff : Values α .real [BLOCK_M, BLOCK_K] :=
      if CONJUGATE then fun i => M.unary (some .fp32) (.neg .real) (v_sin i) else v_sin
    let sB : State α := if CONJUGATE then sA.setReg "sin" .real [BLOCK_M, BLOCK_K] v_sin_eff else sA
    have hconj_step : step M (.ifThen (.constBool CONJUGATE)
        [.assign .real [BLOCK_M, BLOCK_K] "sin" (.compute (.alg .fp32 (.negFloat .real (.ref .real [BLOCK_M, BLOCK_K] "sin"))))]) sA = some sB := by
      cases CONJUGATE
      · simp only [step, evalOp, sB, Bool.false_eq_true, ↓reduceIte, Bind.bind, Option.bind, Pure.pure]
      · simp only [step, evalOp, run, evalExpr, evalComputeOp, ComputeDType.eraseDType, FloatDType.toTileDType, hsA_sin, ofFloat, toFloat,
          id_eq, sB, v_sin_eff, ↓reduceIte, Bind.bind, Option.bind, Pure.pure]
    have hconj_safe : Safety.stepSafe M bounds (.ifThen (.constBool CONJUGATE)
        [.assign .real [BLOCK_M, BLOCK_K] "sin" (.compute (.alg .fp32 (.negFloat .real (.ref .real [BLOCK_M, BLOCK_K] "sin"))))]) sA := by
      rw [Safety.stepSafe_unfold]; refine ⟨by simp only [Safety.safeOp], ?_⟩
      simp only [evalOp]
      cases CONJUGATE
      · simp only [Bool.false_eq_true, ↓reduceIte]
      · simp only [↓reduceIte]; rw [Safety.traceSafeList_cons]
        refine ⟨by rw [Safety.stepSafe_unfold]; simp only [Safety.safeExpr, Safety.safeCompute, ComputeDType.eraseDType]; rw [Safety.safeOp_unfold]; exact safeOp_ref .., fun _ _ => Safety.traceSafeList_nil ..⟩
    have hsBm : sB.mem = s.mem := by cases CONJUGATE <;> simp only [sB, State.setReg_mem, hsAm, hum, Bool.false_eq_true, ↓reduceIte]
    have hsB_sin : sB.regs .real [BLOCK_M, BLOCK_K] "sin" = some v_sin_eff := by
      cases CONJUGATE <;> simp only [sB, v_sin_eff, State.setReg_same, hsA_sin, Bool.false_eq_true, ↓reduceIte]
    have hsB_cos : sB.regs .real [BLOCK_M, BLOCK_K] "cos" = some v_cos := by
      cases CONJUGATE <;> simp only [sB, State.setReg_ne_name, Bool.false_eq_true, hsA_cos, ↓reduceIte, String.reduceEq, not_false_eq_true, ne_eq]
    have hsB_x0 : sB.regs .real [BLOCK_M, BLOCK_K] "x0" = some v_x0 := by
      cases CONJUGATE <;> simp only [sB, State.setReg_ne_name, Bool.false_eq_true, hsA_x0, ↓reduceIte, String.reduceEq, not_false_eq_true, ne_eq]
    have hsB_x1 : sB.regs .real [BLOCK_M, BLOCK_K] "x1" = some v_x1 := by
      cases CONJUGATE <;> simp only [sB, State.setReg_ne_name, Bool.false_eq_true, hsA_x1, ↓reduceIte, String.reduceEq, not_false_eq_true, ne_eq]
    have hsB_OUT : sB.regs .ptr [] "OUT" = some (fun _ => (OUT, outBase)) := by
      cases CONJUGATE <;> simp only [sB, State.setReg_ne_name, Bool.false_eq_true, hsA_OUT, ↓reduceIte, String.reduceEq, not_false_eq_true, ne_eq]
    have hsB_rm : sB.regs .nat [BLOCK_M] "rm" = some (fun i => pidM * BLOCK_M + i.1.val) := by
      cases CONJUGATE <;> simp only [sB, State.setReg_ne_name, Bool.false_eq_true, hsA_rm, ↓reduceIte, String.reduceEq, not_false_eq_true, ne_eq]
    have hsB_rk : sB.regs .nat [BLOCK_K] "rk" = some v_rk := by
      cases CONJUGATE <;> simp only [sB, State.setReg_ne_name, Bool.false_eq_true, hsA_rk, ↓reduceIte, String.reduceEq, not_false_eq_true, ne_eq]
    have hsB_sl : sB.regs .int [] "seqlen" = some (fun _ => (effLen : Int)) := by
      cases CONJUGATE <;> simp only [sB, State.setReg_ne_name, Bool.false_eq_true, hsA_sl, ↓reduceIte, String.reduceEq, not_false_eq_true, ne_eq]
    apply both_run_cons_step M bounds hconj_safe hconj_step
    -- x0_cos, x1_sin, out, OUT, store
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute, Safety.safeOp, ComputeDType.eraseDType, and_self]
    · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, hsB_x0, hsB_cos,
        bop, numeric, Bind.bind, Option.bind, Pure.pure]; rfl
    intro v_x0c hv_x0c
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute, Safety.safeOp, ComputeDType.eraseDType, and_self]
    · simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, State.setReg_ne_name, hsB_x1, hsB_sin,
        bop, numeric, Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_x1s hv_x1s
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Op.tritonMod, ComputeDType.eraseDType, safeOp_ref_eq]
      exact ⟨⟨⟨safeOp_expand1_ref .., trivial⟩, trivial⟩, ⟨trivial, trivial⟩, ⟨trivial, trivial⟩⟩
    · simp only [evalExpr, evalComputeOp, evalOp, Op.tritonMod, ComputeDType.eraseDType, State.setReg_same, State.setReg_ne_name,
        hsB_rk, bop, numeric, numericEq, integralMod, Broadcast.leftIndex, Broadcast.rightIndex,
        Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_out hv_out
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq]
      exact ⟨trivial, ⟨⟨safeOp_expand1_ref .., trivial⟩, ⟨safeOp_expand1_ref .., trivial⟩⟩⟩
    · simp only [evalExpr, evalOp, State.setReg_ne_name, hsB_OUT, hsB_rm, hsB_rk,
        bop, numeric, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
        String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_OUT hv_OUT
    have hv_OUT' : ∀ i : TileIndex [BLOCK_M, BLOCK_K],
        v_OUT i = (OUT, outBase + ((pidM * BLOCK_M + i.1.val) * stride_out_seqlen + i.2.1.val * stride_out_headdim)) := by
      intro ⟨mi, ki, _⟩; rw [hv_OUT, hv_rk]
      simp only [bop, Broadcast.leftIndex_scalarL, Broadcast.rightIndex_scalarL, Broadcast.leftIndex_consR, Broadcast.rightIndex_consR,
        Broadcast.leftIndex_consL, Broadcast.rightIndex_consL, Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR,
        Broadcast.leftIndex_nil, Broadcast.rightIndex_nil, TileShape.insertAxis, TileShape.dropInsertedIndex]
    apply both_run_cons_store_abs M bounds
    · refine stepSafe_store_ptr_mask M bounds _ (safeOp_ref ..)
        (by simp only [Safety.safeExpr, Safety.safeCompute, ComputeDType.eraseDType]; exact safeOp_ref ..)
        (hmX0_safe ..) (ptrs := v_OUT) (active := maskX0)
        (by simp only [evalOp, State.setReg_same])
        (hmX0_ev _ _ (by simp only [State.setReg_ne_name, hsB_rm, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_ne_name, hsB_sl, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_ne_name, hsB_rk, String.reduceEq, not_false_eq_true, ne_eq])) ?_
      intro ⟨mi, ki, _⟩ hi; simp only [maskX0, Bool.and_eq_true, decide_eq_true_eq] at hi
      rw [hv_OUT']; exact hOutB mi.val ki.val mi.isLt hi.1 hi.2
    · exact step_store_ptr_mask_eq M
        (by simp only [evalOp, State.setReg_same]; rfl)
        (by simp only [evalExpr, evalComputeOp, evalOp, ComputeDType.eraseDType, State.setReg_same, State.setReg_ne_name,
          String.reduceEq, not_false_eq_true, ne_eq]; rfl)
        (hmX0_ev _ _ (by simp only [State.setReg_ne_name, hsB_rm, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_ne_name, hsB_sl, String.reduceEq, not_false_eq_true, ne_eq])
          (by simp only [State.setReg_ne_name, hsB_rk, String.reduceEq, not_false_eq_true, ne_eq]))
    intro s1 m1 hm1 hs1m _ _ _ _
    simp only [State.setReg_mem, hsBm] at hm1
    apply both_run_nil M bounds; apply both_run_nil M bounds
    refine ⟨?_, fun h => absurd h (by decide), ?_⟩
    · intro r o hnot; rw [hs1m, hm1]; apply memFold_frame; intro ⟨mi, ki, _⟩ _ ha
      simp only [maskX0, Bool.and_eq_true, decide_eq_true_eq] at ha
      by_contra hc; push Not at hc; apply hnot; rw [hv_OUT'] at hc
      exact ⟨hc.1, mi.val, ki.val, mi.isLt, ki.isLt, ha.1, ha.2, hc.2⟩
    · intro _ mi ki hmi hki hm_lt hk_lt
      let idx : TileIndex [BLOCK_M, BLOCK_K] := (⟨mi, hmi⟩, ⟨ki, hki⟩, PUnit.unit)
      have ha : maskX0 idx = Bool.true := by simp only [maskX0, idx, hm_lt, hk_lt, decide_true, Bool.and_self]
      have hrb : m1 OUT (outBase + ((pidM * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim)) =
          Cell.mk .real (v_out idx) := by
        have h1 := memFold_readback_tile maskX0 v_OUT (fun i => Cell.mk .real (v_out i)) s.mem idx ha (by
          intro ⟨mi', ki', _⟩ haj hEq
          simp only [maskX0, Bool.and_eq_true, decide_eq_true_eq] at haj
          have hEq2 := congrArg Prod.snd hEq; dsimp only [idx] at hEq2; rw [hv_OUT', hv_OUT'] at hEq2; dsimp only at hEq2
          have h1 := Nat.add_left_cancel hEq2
          have hd1' : ki'.val * stride_out_headdim < stride_out_seqlen := Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right haj.2 hod) hos
          have hd2' : ki * stride_out_headdim < stride_out_seqlen := Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hk_lt hod) hos
          have ⟨hm, hd⟩ := stride2_inj hd1' hd2' h1
          have hk := Nat.mul_right_cancel hod hd
          exact Prod.ext (Fin.ext (by dsimp only [idx]; omega)) (Prod.ext (Fin.ext (by dsimp only [idx]; exact hk)) rfl))
        dsimp only at h1; rw [hv_OUT'] at h1; rw [hm1]; exact h1
      rw [hs1m, hrb]; congr 1
      have hv_cos_idx : v_cos idx = M.cast (some .fp32) .real .real (if pidM * BLOCK_M + mi + seqOffset < seqlen_ro ∧ ki / 2 < rotary_dim / 2 then
          M.fp32Load ((s.mem COS ((pidM * BLOCK_M + mi + seqOffset) * (rotary_dim / 2) + ki / 2)).read .real)
          else M.fp32Load (M.literal (some .fp32) .real 1.0)) := by
        rw [hv_cos, hv_lcos]; simp only [idx, maskCS, State.setReg_mem, hum, hv_COS', id_eq]
        by_cases hc : pidM * BLOCK_M + mi + seqOffset < seqlen_ro ∧ ki / 2 < rotary_dim / 2
        · simp only [hc, hc.1, hc.2, and_self, decide_true, Bool.and_self, ↓reduceIte]
        · have hf : (decide (pidM * BLOCK_M + mi + seqOffset < seqlen_ro) && decide (ki / 2 < rotary_dim / 2)) = Bool.false := by
            by_cases h1 : pidM * BLOCK_M + mi + seqOffset < seqlen_ro
            · have h2 : ¬ (ki / 2 < rotary_dim / 2) := fun h2 => hc ⟨h1, h2⟩
              simp only [h1, h2, decide_true, decide_false, Bool.true_and]
            · simp only [h1, decide_false, Bool.false_and]
          simp only [hc, hf, Bool.false_eq_true, ↓reduceIte]
      have hv_sin_idx : v_sin idx = M.cast (some .fp32) .real .real (if pidM * BLOCK_M + mi + seqOffset < seqlen_ro ∧ ki / 2 < rotary_dim / 2 then
          M.fp32Load ((s.mem SIN ((pidM * BLOCK_M + mi + seqOffset) * (rotary_dim / 2) + ki / 2)).read .real)
          else M.fp32Load (M.literal (some .fp32) .real 0.0)) := by
        rw [hv_sin, hv_lsin]; simp only [idx, maskCS, State.setReg_mem, hum, hv_SIN', id_eq]
        by_cases hc : pidM * BLOCK_M + mi + seqOffset < seqlen_ro ∧ ki / 2 < rotary_dim / 2
        · simp only [hc, hc.1, hc.2, and_self, decide_true, Bool.and_self, ↓reduceIte]
        · have hf : (decide (pidM * BLOCK_M + mi + seqOffset < seqlen_ro) && decide (ki / 2 < rotary_dim / 2)) = Bool.false := by
            by_cases h1 : pidM * BLOCK_M + mi + seqOffset < seqlen_ro
            · have h2 : ¬ (ki / 2 < rotary_dim / 2) := fun h2 => hc ⟨h1, h2⟩
              simp only [h1, h2, decide_true, decide_false, Bool.true_and]
            · simp only [h1, decide_false, Bool.false_and]
          simp only [hc, hf, Bool.false_eq_true, ↓reduceIte]
      have hv_sineff_idx : v_sin_eff idx = if CONJUGATE then M.unary (some .fp32) (.neg .real) (v_sin idx) else v_sin idx := by
        cases CONJUGATE <;> rfl
      have hv_x0_idx : v_x0 idx = M.cast (some .fp32) .real .real
          (M.fp32Load ((s.mem X (xBase + ((pidM * BLOCK_M + mi) * stride_x_seqlen + ki * stride_x_headdim))).read .real)) := by
        rw [hv_x0, hv_lx0]; simp only [idx, maskX0, State.setReg_mem, hum, hv_X0', hm_lt, hk_lt, decide_true, Bool.and_self, ↓reduceIte, id_eq]
      have hv_x1_idx : v_x1 idx = M.cast (some .fp32) .real .real (if rtSwapIdx ki < rotary_dim then
          M.fp32Load ((s.mem X (xBase + ((pidM * BLOCK_M + mi) * stride_x_seqlen + rtSwapIdx ki * stride_x_headdim))).read .real)
          else M.fp32Load (M.literal (some .fp32) .real 0.0)) := by
        rw [hv_x1, hv_lx1]; simp only [idx, maskX1, State.setReg_mem, hum, hv_X1', hm_lt, decide_true, Bool.true_and, id_eq]
        by_cases hs : rtSwapIdx ki < rotary_dim
        · simp only [hs, decide_true, ↓reduceIte]
        · simp only [hs, decide_false, Bool.false_eq_true, ↓reduceIte]
      simp only [rtInterleavedOpaque, hv_out, hv_x0c, hv_x1s, hv_rk, bop,
        Broadcast.leftIndex_consSame, Broadcast.rightIndex_consSame, Broadcast.leftIndex_consL, Broadcast.rightIndex_consL,
        Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil,
        TileShape.insertAxis, TileShape.dropInsertedIndex, idx, hv_x0_idx, hv_x1_idx, hv_sineff_idx, hv_cos_idx, hv_sin_idx]
      by_cases hpar : ki % 2 = 0
      · simp only [hpar, decide_true, ↓reduceIte]
      · simp only [hpar, decide_false, Bool.false_eq_true, ↓reduceIte]

/-- Metadata-width invariance (`wideCu`, `wideOffset`) for `originalTensorKernel`. -/
private theorem rt_tensor_wide_eq (wideCu wideOffset : Bool)
    (OUT X COS SIN CU_SEQLENS SEQLEN_OFFSETS : RegionName) (seqlen : Int)
    (nheads rotary_dim seqlen_ro CACHE_KEY_SEQLEN stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
      stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M : Nat)
    (IS_VARLEN INTERLEAVED CONJUGATE : Bool) :
    VeriTile.Bench.Repairs.RotaryTransformTileChecked.originalTensorKernel wideCu wideOffset
      OUT X COS SIN CU_SEQLENS SEQLEN_OFFSETS seqlen nheads rotary_dim seqlen_ro CACHE_KEY_SEQLEN
      stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
      stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M IS_VARLEN INTERLEAVED CONJUGATE =
    VeriTile.Bench.Repairs.RotaryTransformTileChecked.originalTensorKernel Bool.false Bool.false
      OUT X COS SIN CU_SEQLENS SEQLEN_OFFSETS seqlen nheads rotary_dim seqlen_ro CACHE_KEY_SEQLEN
      stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
      stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M IS_VARLEN INTERLEAVED CONJUGATE := by
  cases wideCu <;> cases wideOffset <;> rfl

/-- Metadata-width invariance (`wideCu`, `wideOffset`) for `originalScalarKernel`. -/
private theorem rt_scalar_wide_eq (wideCu wideOffset : Bool)
    (OUT X COS SIN CU_SEQLENS : RegionName) (SEQLEN_OFFSETS seqlen : Int)
    (nheads rotary_dim seqlen_ro CACHE_KEY_SEQLEN stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
      stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M : Nat)
    (IS_VARLEN INTERLEAVED CONJUGATE : Bool) :
    VeriTile.Bench.Repairs.RotaryTransformTileChecked.originalScalarKernel wideCu wideOffset
      OUT X COS SIN CU_SEQLENS SEQLEN_OFFSETS seqlen nheads rotary_dim seqlen_ro CACHE_KEY_SEQLEN
      stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
      stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M IS_VARLEN INTERLEAVED CONJUGATE =
    VeriTile.Bench.Repairs.RotaryTransformTileChecked.originalScalarKernel Bool.false Bool.false
      OUT X COS SIN CU_SEQLENS SEQLEN_OFFSETS seqlen nheads rotary_dim seqlen_ro CACHE_KEY_SEQLEN
      stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
      stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M IS_VARLEN INTERLEAVED CONJUGATE := by
  cases wideCu <;> cases wideOffset <;> rfl

/-- Definitional bridge: `opsOriginalTensorKernel` = `originalTensorKernel` (with dummy unused args). -/
private theorem rt_ops_tensor_eq (wideCu wideOffset : Bool)
    (OUT X COS SIN CU_SEQLENS SEQLEN_OFFSETS : RegionName) (seqlen : Int)
    (rotary_dim seqlen_ro stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
      stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M : Nat)
    (IS_VARLEN INTERLEAVED CONJUGATE : Bool) :
    VeriTile.Bench.Repairs.RotaryTransformTileChecked.opsOriginalTensorKernel wideCu wideOffset
      OUT X COS SIN CU_SEQLENS SEQLEN_OFFSETS seqlen rotary_dim seqlen_ro
      stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
      stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M IS_VARLEN INTERLEAVED CONJUGATE =
    VeriTile.Bench.Repairs.RotaryTransformTileChecked.originalTensorKernel wideCu wideOffset
      OUT X COS SIN CU_SEQLENS SEQLEN_OFFSETS seqlen 0 rotary_dim seqlen_ro 0
      stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
      stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M IS_VARLEN INTERLEAVED CONJUGATE := by
  cases wideCu <;> cases wideOffset <;> rfl

/-- Definitional bridge: `opsOriginalScalarKernel` = `originalScalarKernel` (with dummy unused args). -/
private theorem rt_ops_scalar_eq (wideCu wideOffset : Bool)
    (OUT X COS SIN CU_SEQLENS : RegionName) (SEQLEN_OFFSETS seqlen : Int)
    (rotary_dim seqlen_ro stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
      stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M : Nat)
    (IS_VARLEN INTERLEAVED CONJUGATE : Bool) :
    VeriTile.Bench.Repairs.RotaryTransformTileChecked.opsOriginalScalarKernel wideCu wideOffset
      OUT X COS SIN CU_SEQLENS SEQLEN_OFFSETS seqlen rotary_dim seqlen_ro
      stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
      stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M IS_VARLEN INTERLEAVED CONJUGATE =
    VeriTile.Bench.Repairs.RotaryTransformTileChecked.originalScalarKernel wideCu wideOffset
      OUT X COS SIN CU_SEQLENS SEQLEN_OFFSETS seqlen 0 rotary_dim seqlen_ro 0
      stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
      stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M IS_VARLEN INTERLEAVED CONJUGATE := by
  cases wideCu <;> cases wideOffset <;> rfl

/-- Monotonicity helper for `CU_SEQLENS` in varlen mode: `b1 ≤ b2 → CU[b1] ≤ CU[b2]`. -/
private theorem cu_seqlen_mono {α : Type} [Inhabited α] (CU : RegionName) (s : State α) (nBatch : Nat)
    (hmono : ∀ b, b < nBatch → (s.mem CU b).read .int ≤ (s.mem CU (b + 1)).read .int)
    {b1 b2 : Nat} (hle : b1 ≤ b2) (hb2 : b2 ≤ nBatch) :
    (s.mem CU b1).read .int ≤ (s.mem CU b2).read .int := by
  induction b2 with
  | zero =>
    have : b1 = 0 := Nat.le_zero.mp hle
    subst this; exact le_refl _
  | succ k ih =>
    rcases Nat.eq_or_lt_of_le hle with rfl | hlt
    · exact le_refl _
    · exact le_trans (ih (Nat.lt_succ_iff.mp hlt) (Nat.le_of_succ_le hb2)) (hmono k (Nat.lt_of_succ_le hb2))

/-- Pairwise 3D grid disjointness for `rotary_transform` (shared by Tensor, Scalar, and Ops). -/
private theorem rt_grid_disjoint {α : Type} [Inhabited α]
    (OUT CU_SEQLENS : RegionName) (seqlen : Int)
    (rotary_dim stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
      BLOCK_K BLOCK_M nM nBatch nHeads : Nat)
    (IS_VARLEN INTERLEAVED : Bool) (s : State α)
    (_hBM : 0 < BLOCK_M) (hod : 0 < stride_out_headdim)
    (hoh : rotary_dim * stride_out_headdim ≤ stride_out_nheads)
    (hos : nHeads * stride_out_nheads ≤ stride_out_seqlen)
    (hob : IS_VARLEN = Bool.false → seqlen.toNat * stride_out_seqlen ≤ stride_out_batch)
    (hCuNN : IS_VARLEN = Bool.true → ∀ b, b ≤ nBatch → 0 ≤ (s.mem CU_SEQLENS b).read .int)
    (hCuMono : IS_VARLEN = Bool.true → ∀ b, b < nBatch → (s.mem CU_SEQLENS b).read .int ≤ (s.mem CU_SEQLENS (b + 1)).read .int)
    {c1 c2 : Nat × Nat × Nat}
    (hc1 : c1 ∈ coords3D nM nBatch nHeads) (hc2 : c2 ∈ coords3D nM nBatch nHeads)
    {r : RegionName} {o : Nat}
    (w1 : rtProgramWrites OUT CU_SEQLENS seqlen rotary_dim stride_out_batch stride_out_seqlen
      stride_out_nheads stride_out_headdim BLOCK_K BLOCK_M IS_VARLEN INTERLEAVED s c1.1 c1.2.1 c1.2.2 r o)
    (w2 : rtProgramWrites OUT CU_SEQLENS seqlen rotary_dim stride_out_batch stride_out_seqlen
      stride_out_nheads stride_out_headdim BLOCK_K BLOCK_M IS_VARLEN INTERLEAVED s c2.1 c2.2.1 c2.2.2 r o) :
    c1 = c2 := by
  have ⟨_, hb1, hh1⟩ := mem_coords3D.mp hc1
  have ⟨_, hb2, hh2⟩ := mem_coords3D.mp hc2
  dsimp only [rtProgramWrites] at w1 w2
  -- Extract (mi1, d1) and (mi2, d2) with d < rotary_dim and identical offset form
  have hextract : ∀ (c : Nat × Nat × Nat),
      (if !INTERLEAVED then
        ∃ mi ki, mi < BLOCK_M ∧ ki < BLOCK_K / 2 ∧
          c.1 * BLOCK_M + mi < rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s c.2.1 ∧ ki < rotary_dim / 2 ∧
          (o = rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s c.2.1 c.2.2 +
              ((c.1 * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim) ∨
           o = rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s c.2.1 c.2.2 +
              ((c.1 * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim) + (rotary_dim / 2) * stride_out_headdim)
      else
        ∃ mi ki, mi < BLOCK_M ∧ ki < BLOCK_K ∧
          c.1 * BLOCK_M + mi < rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s c.2.1 ∧ ki < rotary_dim ∧
          o = rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s c.2.1 c.2.2 +
              ((c.1 * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim)) →
      ∃ mi d, mi < BLOCK_M ∧ c.1 * BLOCK_M + mi < rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s c.2.1 ∧ d < rotary_dim ∧
        o = rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s c.2.1 c.2.2 +
            (c.1 * BLOCK_M + mi) * stride_out_seqlen + d * stride_out_headdim := by
    intro c hw
    cases INTERLEAVED
    · simp only [Bool.not_false, ↓reduceIte] at hw
      obtain ⟨mi, ki, hmi, _, hm, hk, ho | ho⟩ := hw
      · exact ⟨mi, ki, hmi, hm, by omega, by omega⟩
      · exact ⟨mi, ki + rotary_dim / 2, hmi, hm, by omega, by rw [ho]; ring⟩
    · simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hw
      obtain ⟨mi, ki, hmi, _, hm, hk, ho⟩ := hw
      exact ⟨mi, ki, hmi, hm, hk, by omega⟩
  obtain ⟨mi1, d1, hmi1, hm1, hd1, ho1⟩ := hextract c1 w1.2.2
  obtain ⟨mi2, d2, hmi2, hm2, hd2, ho2⟩ := hextract c2 w2.2.2
  have hoEq := ho1.symm.trans ho2
  cases IS_VARLEN
  · -- Non-varlen: 4-level pagedCache4_inj on (b, m, h, d)
    simp only [rtEffSeqlen, rtOutBase, Bool.false_eq_true, ↓reduceIte] at hm1 hm2 hoEq
    have h4 : c1.2.1 * stride_out_batch + (c1.1 * BLOCK_M + mi1) * stride_out_seqlen + c1.2.2 * stride_out_nheads + d1 * stride_out_headdim =
        c2.2.1 * stride_out_batch + (c2.1 * BLOCK_M + mi2) * stride_out_seqlen + c2.2.2 * stride_out_nheads + d2 * stride_out_headdim := by
      omega
    have ⟨hbeq, hmeq, hheq, _⟩ := pagedCache4_inj hod hoh hos (hob rfl) hm1 hm2 hh1 hh2 hd1 hd2 h4
    have hpm := (stride2_inj hmi1 hmi2 hmeq).1
    exact Prod.ext hpm (Prod.ext hbeq hheq)
  · -- Varlen: 3-level halfSplit3_inj on (start + m, h, d) + CU_SEQLENS monotonicity
    simp only [rtEffSeqlen, rtOutBase, ↓reduceIte] at hm1 hm2 hoEq
    set st1 := ((s.mem CU_SEQLENS c1.2.1).read .int).toNat
    set st2 := ((s.mem CU_SEQLENS c2.2.1).read .int).toNat
    have h3 : (st1 + (c1.1 * BLOCK_M + mi1)) * stride_out_seqlen + c1.2.2 * stride_out_nheads + d1 * stride_out_headdim =
        (st2 + (c2.1 * BLOCK_M + mi2)) * stride_out_seqlen + c2.2.2 * stride_out_nheads + d2 * stride_out_headdim := by
      have := hoEq; ring_nf at this ⊢; exact this
    have ⟨htok, hheq, _⟩ := halfSplit3_inj hod hoh hos hh1 hh2 hd1 hd2 h3
    have hnn1 := hCuNN rfl c1.2.1 (Nat.le_of_lt hb1)
    have hnn1' := hCuNN rfl (c1.2.1 + 1) hb1
    have hnn2 := hCuNN rfl c2.2.1 (Nat.le_of_lt hb2)
    have hnn2' := hCuNN rfl (c2.2.1 + 1) hb2
    have hst1_lt : st1 + (c1.1 * BLOCK_M + mi1) < ((s.mem CU_SEQLENS (c1.2.1 + 1)).read .int).toNat := by
      have hm1' := hCuMono rfl c1.2.1 hb1
      have : (st1 : Int) = (s.mem CU_SEQLENS c1.2.1).read .int := Int.toNat_of_nonneg hnn1
      have : (((s.mem CU_SEQLENS (c1.2.1 + 1)).read .int).toNat : Int) = (s.mem CU_SEQLENS (c1.2.1 + 1)).read .int := Int.toNat_of_nonneg hnn1'
      omega
    have hst2_lt : st2 + (c2.1 * BLOCK_M + mi2) < ((s.mem CU_SEQLENS (c2.2.1 + 1)).read .int).toNat := by
      have hm2' := hCuMono rfl c2.2.1 hb2
      have : (st2 : Int) = (s.mem CU_SEQLENS c2.2.1).read .int := Int.toNat_of_nonneg hnn2
      have : (((s.mem CU_SEQLENS (c2.2.1 + 1)).read .int).toNat : Int) = (s.mem CU_SEQLENS (c2.2.1 + 1)).read .int := Int.toNat_of_nonneg hnn2'
      omega
    have hbeq : c1.2.1 = c2.2.1 := by
      rcases Nat.lt_trichotomy c1.2.1 c2.2.1 with hlt | heq | hgt
      · have hle := cu_seqlen_mono CU_SEQLENS s nBatch (hCuMono rfl) (Nat.succ_le_of_lt hlt) (Nat.le_of_lt hb2)
        have h1 : (((s.mem CU_SEQLENS (c1.2.1 + 1)).read .int).toNat : Int) = (s.mem CU_SEQLENS (c1.2.1 + 1)).read .int := Int.toNat_of_nonneg hnn1'
        have h2 : (st2 : Int) = (s.mem CU_SEQLENS c2.2.1).read .int := Int.toNat_of_nonneg hnn2
        have hleN : ((s.mem CU_SEQLENS (c1.2.1 + 1)).read .int).toNat ≤ st2 := Int.ofNat_le.mp (by rw [h1, h2]; exact hle)
        omega
      · exact heq
      · have hle := cu_seqlen_mono CU_SEQLENS s nBatch (hCuMono rfl) (Nat.succ_le_of_lt hgt) (Nat.le_of_lt hb1)
        have h1 : (((s.mem CU_SEQLENS (c2.2.1 + 1)).read .int).toNat : Int) = (s.mem CU_SEQLENS (c2.2.1 + 1)).read .int := Int.toNat_of_nonneg hnn2'
        have h2 : (st1 : Int) = (s.mem CU_SEQLENS c1.2.1).read .int := Int.toNat_of_nonneg hnn1
        have hleN : ((s.mem CU_SEQLENS (c2.2.1 + 1)).read .int).toNat ≤ st1 := Int.ofNat_le.mp (by rw [h1, h2]; exact hle)
        omega
    have hst_eq : st1 = st2 := by simp only [st1, st2, hbeq]
    have hmeq : c1.1 * BLOCK_M + mi1 = c2.1 * BLOCK_M + mi2 := by omega
    exact Prod.ext (stride2_inj hmi1 hmi2 hmeq).1 (Prod.ext hbeq hheq)

/-- Prefix execution helper for `originalTensorKernel` (`wideCu = false, wideOffset = false`). -/
private theorem rt_tensor_exec {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat)
    (OUT X COS SIN CU_SEQLENS SEQLEN_OFFSETS : RegionName) (seqlen : Int)
    (nheads rotary_dim seqlen_ro CACHE_KEY_SEQLEN stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
      stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M : Nat)
    (IS_VARLEN INTERLEAVED CONJUGATE : Bool)
    (hod : 0 < stride_out_headdim) (hos : rotary_dim * stride_out_headdim ≤ stride_out_seqlen)
    (s : State α)
    (hSlNN : IS_VARLEN = Bool.false → 0 ≤ seqlen)
    (hCuB : IS_VARLEN = Bool.true → s.pids 1 < bounds CU_SEQLENS ∧ s.pids 1 + 1 < bounds CU_SEQLENS)
    (hCuNN : IS_VARLEN = Bool.true → 0 ≤ (s.mem CU_SEQLENS (s.pids 1)).read .int ∧
      (s.mem CU_SEQLENS (s.pids 1)).read .int ≤ (s.mem CU_SEQLENS (s.pids 1 + 1)).read .int)
    (hOffB : s.pids 0 * BLOCK_M < rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s (s.pids 1) → s.pids 1 < bounds SEQLEN_OFFSETS)
    (hOffNN : s.pids 0 * BLOCK_M < rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s (s.pids 1) → 0 ≤ (s.mem SEQLEN_OFFSETS (s.pids 1)).read .int)
    (hCosB : ∀ mi k, mi < BLOCK_M →
      s.pids 0 * BLOCK_M + mi + ((s.mem SEQLEN_OFFSETS (s.pids 1)).read .int).toNat < seqlen_ro → k < rotary_dim / 2 →
      (s.pids 0 * BLOCK_M + mi + ((s.mem SEQLEN_OFFSETS (s.pids 1)).read .int).toNat) * (rotary_dim / 2) + k < bounds COS)
    (hSinB : ∀ mi k, mi < BLOCK_M →
      s.pids 0 * BLOCK_M + mi + ((s.mem SEQLEN_OFFSETS (s.pids 1)).read .int).toNat < seqlen_ro → k < rotary_dim / 2 →
      (s.pids 0 * BLOCK_M + mi + ((s.mem SEQLEN_OFFSETS (s.pids 1)).read .int).toNat) * (rotary_dim / 2) + k < bounds SIN)
    (hXB : ∀ mi k, mi < BLOCK_M → s.pids 0 * BLOCK_M + mi < rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s (s.pids 1) → k < rotary_dim →
      rtXBase CU_SEQLENS stride_x_batch stride_x_seqlen stride_x_nheads IS_VARLEN s (s.pids 1) (s.pids 2) +
        ((s.pids 0 * BLOCK_M + mi) * stride_x_seqlen + k * stride_x_headdim) < bounds X)
    (hOutB : ∀ mi k, mi < BLOCK_M → s.pids 0 * BLOCK_M + mi < rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s (s.pids 1) → k < rotary_dim →
      rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s (s.pids 1) (s.pids 2) +
        ((s.pids 0 * BLOCK_M + mi) * stride_out_seqlen + k * stride_out_headdim) < bounds OUT) :
    let k := VeriTile.Bench.Repairs.RotaryTransformTileChecked.originalTensorKernel Bool.false Bool.false
      OUT X COS SIN CU_SEQLENS SEQLEN_OFFSETS seqlen nheads rotary_dim seqlen_ro CACHE_KEY_SEQLEN
      stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
      stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M IS_VARLEN INTERLEAVED CONJUGATE
    let effLen := rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s (s.pids 1)
    let xBase := rtXBase CU_SEQLENS stride_x_batch stride_x_seqlen stride_x_nheads IS_VARLEN s (s.pids 1) (s.pids 2)
    let outBase := rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s (s.pids 1) (s.pids 2)
    let seqOff := ((s.mem SEQLEN_OFFSETS (s.pids 1)).read .int).toNat
    Safety.traceSafeList M bounds k.surfaceBody s ∧
    ∃ f, run M k.surfaceBody s = some f ∧
      (∀ r o, ¬ rtProgramWrites OUT CU_SEQLENS seqlen rotary_dim stride_out_batch stride_out_seqlen
        stride_out_nheads stride_out_headdim BLOCK_K BLOCK_M IS_VARLEN INTERLEAVED s (s.pids 0) (s.pids 1) (s.pids 2) r o →
        f.mem r o = s.mem r o) ∧
      (INTERLEAVED = Bool.false → ∀ mi ki, mi < BLOCK_M → ki < BLOCK_K / 2 →
        s.pids 0 * BLOCK_M + mi < effLen → ki < rotary_dim / 2 →
        f.mem OUT (outBase + ((s.pids 0 * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim)) =
          Cell.mk .real (rtNonInterleavedOpaquePair M X COS SIN rotary_dim seqlen_ro stride_x_seqlen stride_x_headdim CONJUGATE s xBase seqOff (s.pids 0 * BLOCK_M + mi) ki).1 ∧
        f.mem OUT (outBase + ((s.pids 0 * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim) + (rotary_dim / 2) * stride_out_headdim) =
          Cell.mk .real (rtNonInterleavedOpaquePair M X COS SIN rotary_dim seqlen_ro stride_x_seqlen stride_x_headdim CONJUGATE s xBase seqOff (s.pids 0 * BLOCK_M + mi) ki).2) ∧
      (INTERLEAVED = Bool.true → ∀ mi ki, mi < BLOCK_M → ki < BLOCK_K →
        s.pids 0 * BLOCK_M + mi < effLen → ki < rotary_dim →
        f.mem OUT (outBase + ((s.pids 0 * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim)) =
          Cell.mk .real (rtInterleavedOpaque M X COS SIN rotary_dim seqlen_ro stride_x_seqlen stride_x_headdim CONJUGATE s xBase seqOff (s.pids 0 * BLOCK_M + mi) ki)) := by
  dsimp only [VeriTile.Bench.Repairs.RotaryTransformTileChecked.originalTensorKernel,
    VeriTile.Bench.Repairs.RotaryTransformTileChecked.tensorSignature,
    VeriTile.Triton.ComputeKernel.withScalarArguments, VeriTile.Triton.ScalarArgument.statement,
    VeriTile.Triton.ScalarArgument.integer,
    List.map, List.append, ComputeKernel.surfaceBody]
  let effLen := rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s (s.pids 1)
  let xBase := rtXBase CU_SEQLENS stride_x_batch stride_x_seqlen stride_x_nheads IS_VARLEN s (s.pids 1) (s.pids 2)
  let outBase := rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s (s.pids 1) (s.pids 2)
  let seqOff := ((s.mem SEQLEN_OFFSETS (s.pids 1)).read .int).toNat
  -- seqlen, pid_m, pid_batch, pid_head, rotary_dim_half
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp]
  · simp only [evalExpr, evalOp]; rfl
  intro v_sl0 hv_sl0
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp]
  · simp only [evalExpr, evalOp, State.setReg_pids]; rfl
  intro v_pm hv_pm
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp]
  · simp only [evalExpr, evalOp, State.setReg_pids]; rfl
  intro v_pb hv_pb
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp]
  · simp only [evalExpr, evalOp, State.setReg_pids]; rfl
  intro v_ph hv_ph
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, and_self]
  · simp only [evalExpr, evalOp, bop, integralFloorDiv, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure]; rfl
  intro v_rdh hv_rdh
  have hv_rdh' : v_rdh = fun _ => rotary_dim / 2 := by rw [hv_rdh]; funext _; rfl
  -- if not IS_VARLEN: compute X, OUT, seqlen uniformly into sV
  let varlenStmt : ComputeStmt :=
    ComputeStmt.ifThenElse (.boolNot (.constBool IS_VARLEN))
      [ComputeStmt.assign .ptr [] "X" (.alg (.ptrAdd Broadcast.nil (.ptrBase X)
        (.add .nat Broadcast.nil (.mul .nat Broadcast.nil (.ref .nat [] "pid_batch") (.constNat stride_x_batch))
          (.mul .nat Broadcast.nil (.ref .nat [] "pid_head") (.constNat stride_x_nheads))))),
       ComputeStmt.assign .ptr [] "OUT" (.alg (.ptrAdd Broadcast.nil (.ptrBase OUT)
        (.add .nat Broadcast.nil (.mul .nat Broadcast.nil (.ref .nat [] "pid_batch") (.constNat stride_out_batch))
          (.mul .nat Broadcast.nil (.ref .nat [] "pid_head") (.constNat stride_out_nheads)))))]
      [ComputeStmt.assign .int [] "start_idx" (.alg (.load .int (.region CU_SEQLENS.cast (.ref .nat [] "pid_batch")) .none)),
       ComputeStmt.assign .int [] "__veritile_load_0" (.alg (.load .int (.region CU_SEQLENS.cast (.add .nat Broadcast.nil (.ref .nat [] "pid_batch") (.constNat 1))) .none)),
       ComputeStmt.assign .int [] "seqlen" (.alg (.sub .int Broadcast.nil (.ref .int [] "__veritile_load_0") (.ref .int [] "start_idx"))),
       ComputeStmt.assign .ptr [] "X" (.alg (.ptrAdd Broadcast.nil (.ptrBase X)
        (.castIntToNat (.add .int Broadcast.nil (.mul .int Broadcast.nil (.ref .int [] "start_idx") (.castNatToInt (.constNat stride_x_seqlen)))
          (.castNatToInt (.mul .nat Broadcast.nil (.ref .nat [] "pid_head") (.constNat stride_x_nheads))))))),
       ComputeStmt.assign .ptr [] "OUT" (.alg (.ptrAdd Broadcast.nil (.ptrBase OUT)
        (.castIntToNat (.add .int Broadcast.nil (.mul .int Broadcast.nil (.ref .int [] "start_idx") (.castNatToInt (.constNat stride_out_seqlen)))
          (.castNatToInt (.mul .nat Broadcast.nil (.ref .nat [] "pid_head") (.constNat stride_out_nheads)))))))]
  let s0 : State α :=
    (((((s.setReg "seqlen" .int [] v_sl0).setReg "pid_m" .nat [] v_pm).setReg "pid_batch" .nat [] v_pb).setReg "pid_head" .nat [] v_ph).setReg "rotary_dim_half" .nat [] v_rdh)
  have hvarlen : ∀ (rest : List ComputeStmt) (P : State α → Prop),
      (∀ (sV : State α),
        sV.mem = s.mem →
        sV.regs .nat [] "pid_m" = some (fun _ => s.pids 0) →
        sV.regs .nat [] "pid_batch" = some (fun _ => s.pids 1) →
        sV.regs .nat [] "rotary_dim_half" = some (fun _ => rotary_dim / 2) →
        sV.regs .int [] "seqlen" = some (fun _ => (effLen : Int)) →
        sV.regs .ptr [] "X" = some (fun _ => (X, xBase)) →
        sV.regs .ptr [] "OUT" = some (fun _ => (OUT, outBase)) →
        Safety.traceSafeList M bounds rest sV ∧ ∃ f, run M rest sV = some f ∧ P f) →
      Safety.traceSafeList M bounds (varlenStmt :: rest) s0 ∧
      ∃ f, run M (varlenStmt :: rest) s0 = some f ∧ P f := by
    intro rest P hcont
    dsimp only [varlenStmt, s0]
    apply both_run_cons_ifThenElse M bounds
    · simp only [Safety.safeOp]
    · simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl
    cases IS_VARLEN
    · simp only [Bool.not_false, ↓reduceIte]
      apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
      · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
          Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
          String.reduceEq, not_false_eq_true, ne_eq]; rfl
      intro v_X0 hv_X0
      apply both_run_cons_assign_abs M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
      · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
          Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
          String.reduceEq, not_false_eq_true, ne_eq]; rfl
      intro v_OUT0 sV hv_OUT0 hsVm _ _ _ hsV_OUT hsVr_ne
      apply both_run_nil M bounds
      apply hcont sV
      · simp only [hsVm, State.setReg_mem]
      · rw [hsVr_ne _ _ _ (by decide)]; simp only [State.setReg_same, State.setReg_ne_name, hv_pm, String.reduceEq, not_false_eq_true, ne_eq]
      · rw [hsVr_ne _ _ _ (by decide)]; simp only [State.setReg_same, State.setReg_ne_name, hv_pb, String.reduceEq, not_false_eq_true, ne_eq]
      · rw [hsVr_ne _ _ _ (by decide)]; simp only [State.setReg_same, State.setReg_ne_name, hv_rdh', String.reduceEq, not_false_eq_true, ne_eq]
      · rw [hsVr_ne _ _ _ (by decide)]; simp only [State.setReg_same, State.setReg_ne_name, hv_sl0, String.reduceEq, not_false_eq_true, ne_eq]
        congr 1; funext _; dsimp only [effLen, rtEffSeqlen]; simp only [Bool.false_eq_true, ↓reduceIte]
        exact (Int.toNat_of_nonneg (hSlNN rfl)).symm
      · rw [hsVr_ne _ _ _ (by decide)]; simp only [State.setReg_same, hv_X0, hv_pb, hv_ph]
        congr 1; funext _; simp only [xBase, rtXBase, Bool.false_eq_true, ↓reduceIte, bop, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil, Nat.zero_add]; rfl
      · rw [hsV_OUT, hv_OUT0, hv_pb, hv_ph]
        congr 1; funext _; simp only [outBase, rtOutBase, Bool.false_eq_true, ↓reduceIte, bop, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil, Nat.zero_add]; rfl
    · simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      have ⟨hcu0, hcu1⟩ := hCuB rfl
      have ⟨hnn0, hle01⟩ := hCuNN rfl
      -- start_idx
      apply both_run_cons_assign M bounds
      · simp only [Safety.safeExpr]
        refine safeOp_load_region_none M none bounds _ (safeOp_ref ..)
          (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, hv_pb, String.reduceEq, not_false_eq_true, ne_eq])
          (fun _ => hcu0)
      · dsimp only [evalExpr]
        exact evalOp_load_region_none M none (r := ({ name := CU_SEQLENS.name } : Region .int))
          (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, hv_pb, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      intro v_st hv_st
      -- __veritile_load_0
      have hpb1_ev : ∀ (w : State α), w.regs .nat [] "pid_batch" = some v_pb →
          evalOp M none (.add .nat Broadcast.nil (.ref .nat [] "pid_batch") (.constNat 1)) w =
          some (fun _ => s.pids 1 + 1) := by
        intro w hw; simp only [evalOp, hw, hv_pb, bop, numeric, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil,
          Bind.bind, Option.bind, Pure.pure]; rfl
      apply both_run_cons_assign M bounds
      · simp only [Safety.safeExpr]
        refine safeOp_load_region_none M none bounds _
          (by simp only [Safety.safeOp, safeOp_ref_eq, and_self])
          (hpb1_ev _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
          (fun _ => hcu1)
      · dsimp only [evalExpr]
        exact evalOp_load_region_none M none (r := ({ name := CU_SEQLENS.name } : Region .int))
          (hpb1_ev _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
      intro v_ed hv_ed
      -- seqlen
      apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
      · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric, Broadcast.nil,
          Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
      intro v_sl1 hv_sl1
      -- X, OUT
      apply both_run_cons_assign M bounds
      · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, safeOp_castIntToNat, and_self]
      · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
          Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
          String.reduceEq, not_false_eq_true, ne_eq]; rfl
      intro v_X1 hv_X1
      apply both_run_cons_assign_abs M bounds
      · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, safeOp_castIntToNat, and_self]
      · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
          Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
          String.reduceEq, not_false_eq_true, ne_eq]; rfl
      intro v_OUT1 sV hv_OUT1 hsVm _ _ _ hsV_OUT hsVr_ne
      apply both_run_nil M bounds
      apply hcont sV
      · simp only [hsVm, State.setReg_mem]
      · rw [hsVr_ne _ _ _ (by decide)]; simp only [State.setReg_same, State.setReg_ne_name, hv_pm, String.reduceEq, not_false_eq_true, ne_eq]
      · rw [hsVr_ne _ _ _ (by decide)]; simp only [State.setReg_same, State.setReg_ne_name, hv_pb, String.reduceEq, not_false_eq_true, ne_eq]
      · rw [hsVr_ne _ _ _ (by decide)]; simp only [State.setReg_same, State.setReg_ne_name, hv_rdh', String.reduceEq, not_false_eq_true, ne_eq]
      · rw [hsVr_ne _ _ _ (by decide)]; simp only [State.setReg_same, State.setReg_ne_name, hv_sl1, hv_ed, hv_st, String.reduceEq, not_false_eq_true, ne_eq]
        congr 1; funext _; simp only [bop, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil, State.setReg_mem, Region.cast, effLen, rtEffSeqlen, ↓reduceIte]
        exact (Int.toNat_of_nonneg (Int.sub_nonneg.mpr hle01)).symm
      · rw [hsVr_ne _ _ _ (by decide)]; simp only [State.setReg_same, hv_X1, hv_st, hv_ph]
        congr 1; funext _; simp only [bop, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil, State.setReg_mem, Region.cast, xBase, rtXBase, ↓reduceIte, Nat.zero_add, Int.ofNat_eq_natCast]
        have hst : (s.mem CU_SEQLENS (s.pids 1)).read .int = (((s.mem CU_SEQLENS (s.pids 1)).read .int).toNat : Int) :=
          (Int.toNat_of_nonneg hnn0).symm
        rw [hst]; exact Prod.ext rfl (int_nat_mul_add_toNat _ _ _)
      · rw [hsV_OUT, hv_OUT1, hv_st, hv_ph]
        congr 1; funext _; simp only [bop, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil, State.setReg_mem, Region.cast, outBase, rtOutBase, ↓reduceIte, Nat.zero_add, Int.ofNat_eq_natCast]
        have hst : (s.mem CU_SEQLENS (s.pids 1)).read .int = (((s.mem CU_SEQLENS (s.pids 1)).read .int).toNat : Int) :=
          (Int.toNat_of_nonneg hnn0).symm
        rw [hst]; exact Prod.ext rfl (int_nat_mul_add_toNat _ _ _)
  apply hvarlen
  intro sV hsVm hsV_pm hsV_pb hsV_rdh hsV_sl hsV_X hsV_OUT
  -- if not (pid_m * BLOCK_M >= seqlen)
  have hcond_ev : evalOp M none (.boolNot (.ge .int Broadcast.nil
      (.castNatToInt (.mul .nat Broadcast.nil (.ref .nat [] "pid_m") (.constNat BLOCK_M)))
      (.ref .int [] "seqlen"))) sV =
      some (fun _ => decide (s.pids 0 * BLOCK_M < effLen)) := by
    simp only [evalOp, hsV_pm, hsV_sl, bop, numeric, numericLe, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil,
      Bind.bind, Option.bind, Pure.pure]
    congr 1; funext _; simp only [Int.ofNat_eq_natCast, Int.ofNat_le]; by_cases h : s.pids 0 * BLOCK_M < effLen
    · have h2 : ¬ (effLen ≤ s.pids 0 * BLOCK_M) := by omega
      simp only [h, h2, decide_true, decide_false, Bool.not_false]
    · have h2 : effLen ≤ s.pids 0 * BLOCK_M := by omega
      simp only [h, h2, decide_true, decide_false, Bool.not_true]
  apply both_run_cons_ifThen M bounds
  · simp only [Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, and_self]
  · exact hcond_ev
  by_cases hact : s.pids 0 * BLOCK_M < effLen
  · simp only [hact, decide_true, ↓reduceIte]
    -- rm, __veritile_load_1, rm_cs -> delegate to rotaryTransform_suffix_exec!
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, safeOp_arange, and_self]
    · simp only [evalExpr, evalOp, hsV_pm, bop, numeric, Broadcast.leftIndex, Broadcast.rightIndex,
        Bind.bind, Option.bind, Pure.pure]; rfl
    intro v_rm hv_rm
    have hv_rm' : v_rm = fun i : TileIndex [BLOCK_M] => s.pids 0 * BLOCK_M + i.1.val := by
      funext ⟨mi, _⟩; rw [hv_rm]
      simp only [bop, Broadcast.leftIndex_scalarL, Broadcast.rightIndex_scalarL, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil]
    apply both_run_cons_assign M bounds
    · simp only [Safety.safeExpr]
      refine safeOp_load_region_none M none bounds _ (safeOp_ref ..)
        (by simp only [evalOp, State.setReg_ne_name, hsV_pb, String.reduceEq, not_false_eq_true, ne_eq])
        (fun _ => hOffB hact)
    · dsimp only [evalExpr]
      exact evalOp_load_region_none M none (r := ({ name := SEQLEN_OFFSETS.name } : Region .int))
        (by simp only [evalOp, State.setReg_ne_name, hsV_pb, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
    intro v_off hv_off
    apply both_run_cons_assign_abs M bounds
    · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, and_self]
    · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
        Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
        String.reduceEq, not_false_eq_true, ne_eq]; rfl
    intro v_rmcs u hv_rmcs hum _ _ _ hu_rmcs hur_ne
    have hsuf := rotaryTransform_suffix_exec M bounds Bool.true OUT X COS SIN rotary_dim seqlen_ro
      stride_out_seqlen stride_out_headdim stride_x_seqlen stride_x_headdim BLOCK_K BLOCK_M
      INTERLEAVED CONJUGATE hod hos s u effLen xBase outBase seqOff (s.pids 0)
      (by simp only [hum, State.setReg_mem, hsVm])
      (by rw [hur_ne _ _ _ (by decide)]; simp only [State.setReg_ne_name, hsV_rdh, String.reduceEq, not_false_eq_true, ne_eq])
      (by rw [hur_ne _ _ _ (by decide)]; simp only [State.setReg_ne_name, hsV_sl, String.reduceEq, not_false_eq_true, ne_eq])
      (by rw [hur_ne _ _ _ (by decide)]; simp only [State.setReg_ne_name, hsV_X, String.reduceEq, not_false_eq_true, ne_eq])
      (by rw [hur_ne _ _ _ (by decide)]; simp only [State.setReg_ne_name, hsV_OUT, String.reduceEq, not_false_eq_true, ne_eq])
      (by rw [hur_ne _ _ _ (by decide)]; simp only [State.setReg_same, State.setReg_ne_name, hv_rm', String.reduceEq, not_false_eq_true, ne_eq])
      (by rw [hu_rmcs, hv_rmcs, hv_rm', hv_off]; congr 1; funext ⟨mi, _⟩
          simp only [bop, Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR, State.setReg_mem, hsVm, Region.cast, Int.ofNat_eq_natCast]
          have hoff : (s.mem SEQLEN_OFFSETS (s.pids 1)).read .int = (seqOff : Int) := (Int.toNat_of_nonneg (hOffNN hact)).symm
          rw [hoff]; push_cast; ring)
      hCosB hSinB hXB hOutB
    refine ⟨hsuf.1, ?_⟩
    obtain ⟨f, hrun, hfr, hni, hi⟩ := hsuf.2
    refine ⟨f, hrun, both_run_nil M bounds ⟨?_, hni, hi⟩⟩
    intro r o hnot; apply hfr; intro h; apply hnot
    exact ⟨h.1, hact, h.2⟩
  · -- Early return (`pid_m * BLOCK_M >= effLen`)
    simp only [hact, decide_false, Bool.false_eq_true, ↓reduceIte]
    apply both_run_nil M bounds; refine ⟨?_, ?_, ?_⟩
    · intro r o _; exact congrFun (congrFun hsVm r) o
    · intro _ mi _ _ _ hm _; exact absurd (Nat.lt_of_le_of_lt (Nat.le_add_right _ _) hm) hact
    · intro _ mi _ _ _ hm _; exact absurd (Nat.lt_of_le_of_lt (Nat.le_add_right _ _) hm) hact

/-- Prefix execution helper for `originalScalarKernel` (`wideCu = false, wideOffset = false`). -/
private theorem rt_scalar_exec {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat)
    (OUT X COS SIN CU_SEQLENS : RegionName) (SEQLEN_OFFSETS seqlen : Int)
    (nheads rotary_dim seqlen_ro CACHE_KEY_SEQLEN stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
      stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M : Nat)
    (IS_VARLEN INTERLEAVED CONJUGATE : Bool)
    (hod : 0 < stride_out_headdim) (hos : rotary_dim * stride_out_headdim ≤ stride_out_seqlen)
    (hOffNN : 0 ≤ SEQLEN_OFFSETS)
    (s : State α)
    (hSlNN : IS_VARLEN = Bool.false → 0 ≤ seqlen)
    (hCuB : IS_VARLEN = Bool.true → s.pids 1 < bounds CU_SEQLENS ∧ s.pids 1 + 1 < bounds CU_SEQLENS)
    (hCuNN : IS_VARLEN = Bool.true → 0 ≤ (s.mem CU_SEQLENS (s.pids 1)).read .int ∧
      (s.mem CU_SEQLENS (s.pids 1)).read .int ≤ (s.mem CU_SEQLENS (s.pids 1 + 1)).read .int)
    (hCosB : ∀ mi k, mi < BLOCK_M →
      s.pids 0 * BLOCK_M + mi + SEQLEN_OFFSETS.toNat < seqlen_ro → k < rotary_dim / 2 →
      (s.pids 0 * BLOCK_M + mi + SEQLEN_OFFSETS.toNat) * (rotary_dim / 2) + k < bounds COS)
    (hSinB : ∀ mi k, mi < BLOCK_M →
      s.pids 0 * BLOCK_M + mi + SEQLEN_OFFSETS.toNat < seqlen_ro → k < rotary_dim / 2 →
      (s.pids 0 * BLOCK_M + mi + SEQLEN_OFFSETS.toNat) * (rotary_dim / 2) + k < bounds SIN)
    (hXB : ∀ mi k, mi < BLOCK_M → s.pids 0 * BLOCK_M + mi < rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s (s.pids 1) → k < rotary_dim →
      rtXBase CU_SEQLENS stride_x_batch stride_x_seqlen stride_x_nheads IS_VARLEN s (s.pids 1) (s.pids 2) +
        ((s.pids 0 * BLOCK_M + mi) * stride_x_seqlen + k * stride_x_headdim) < bounds X)
    (hOutB : ∀ mi k, mi < BLOCK_M → s.pids 0 * BLOCK_M + mi < rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s (s.pids 1) → k < rotary_dim →
      rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s (s.pids 1) (s.pids 2) +
        ((s.pids 0 * BLOCK_M + mi) * stride_out_seqlen + k * stride_out_headdim) < bounds OUT) :
    let k := VeriTile.Bench.Repairs.RotaryTransformTileChecked.originalScalarKernel Bool.false Bool.false
      OUT X COS SIN CU_SEQLENS SEQLEN_OFFSETS seqlen nheads rotary_dim seqlen_ro CACHE_KEY_SEQLEN
      stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
      stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M IS_VARLEN INTERLEAVED CONJUGATE
    let effLen := rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s (s.pids 1)
    let xBase := rtXBase CU_SEQLENS stride_x_batch stride_x_seqlen stride_x_nheads IS_VARLEN s (s.pids 1) (s.pids 2)
    let outBase := rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s (s.pids 1) (s.pids 2)
    let seqOff := SEQLEN_OFFSETS.toNat
    Safety.traceSafeList M bounds k.surfaceBody s ∧
    ∃ f, run M k.surfaceBody s = some f ∧
      (∀ r o, ¬ rtProgramWrites OUT CU_SEQLENS seqlen rotary_dim stride_out_batch stride_out_seqlen
        stride_out_nheads stride_out_headdim BLOCK_K BLOCK_M IS_VARLEN INTERLEAVED s (s.pids 0) (s.pids 1) (s.pids 2) r o →
        f.mem r o = s.mem r o) ∧
      (INTERLEAVED = Bool.false → ∀ mi ki, mi < BLOCK_M → ki < BLOCK_K / 2 →
        s.pids 0 * BLOCK_M + mi < effLen → ki < rotary_dim / 2 →
        f.mem OUT (outBase + ((s.pids 0 * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim)) =
          Cell.mk .real (rtNonInterleavedOpaquePair M X COS SIN rotary_dim seqlen_ro stride_x_seqlen stride_x_headdim CONJUGATE s xBase seqOff (s.pids 0 * BLOCK_M + mi) ki).1 ∧
        f.mem OUT (outBase + ((s.pids 0 * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim) + (rotary_dim / 2) * stride_out_headdim) =
          Cell.mk .real (rtNonInterleavedOpaquePair M X COS SIN rotary_dim seqlen_ro stride_x_seqlen stride_x_headdim CONJUGATE s xBase seqOff (s.pids 0 * BLOCK_M + mi) ki).2) ∧
      (INTERLEAVED = Bool.true → ∀ mi ki, mi < BLOCK_M → ki < BLOCK_K →
        s.pids 0 * BLOCK_M + mi < effLen → ki < rotary_dim →
        f.mem OUT (outBase + ((s.pids 0 * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim)) =
          Cell.mk .real (rtInterleavedOpaque M X COS SIN rotary_dim seqlen_ro stride_x_seqlen stride_x_headdim CONJUGATE s xBase seqOff (s.pids 0 * BLOCK_M + mi) ki)) := by
  dsimp only [VeriTile.Bench.Repairs.RotaryTransformTileChecked.originalScalarKernel,
    VeriTile.Bench.Repairs.RotaryTransformTileChecked.scalarSignature,
    VeriTile.Triton.ComputeKernel.withScalarArguments, VeriTile.Triton.ScalarArgument.statement,
    VeriTile.Triton.ScalarArgument.integer,
    List.map, List.append, ComputeKernel.surfaceBody]
  let effLen := rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s (s.pids 1)
  let xBase := rtXBase CU_SEQLENS stride_x_batch stride_x_seqlen stride_x_nheads IS_VARLEN s (s.pids 1) (s.pids 2)
  let outBase := rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s (s.pids 1) (s.pids 2)
  let seqOff := SEQLEN_OFFSETS.toNat
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp]
  · simp only [evalExpr, evalOp]; rfl
  intro v_sl0 hv_sl0
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp]
  · simp only [evalExpr, evalOp, State.setReg_pids]; rfl
  intro v_pm hv_pm
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp]
  · simp only [evalExpr, evalOp, State.setReg_pids]; rfl
  intro v_pb hv_pb
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp]
  · simp only [evalExpr, evalOp, State.setReg_pids]; rfl
  intro v_ph hv_ph
  apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, and_self]
  · simp only [evalExpr, evalOp, bop, integralFloorDiv, Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure]; rfl
  intro v_rdh hv_rdh
  have hv_rdh' : v_rdh = fun _ => rotary_dim / 2 := by rw [hv_rdh]; funext _; rfl
  let varlenStmt : ComputeStmt :=
    ComputeStmt.ifThenElse (.boolNot (.constBool IS_VARLEN))
      [ComputeStmt.assign .ptr [] "X" (.alg (.ptrAdd Broadcast.nil (.ptrBase X)
        (.add .nat Broadcast.nil (.mul .nat Broadcast.nil (.ref .nat [] "pid_batch") (.constNat stride_x_batch))
          (.mul .nat Broadcast.nil (.ref .nat [] "pid_head") (.constNat stride_x_nheads))))),
       ComputeStmt.assign .ptr [] "OUT" (.alg (.ptrAdd Broadcast.nil (.ptrBase OUT)
        (.add .nat Broadcast.nil (.mul .nat Broadcast.nil (.ref .nat [] "pid_batch") (.constNat stride_out_batch))
          (.mul .nat Broadcast.nil (.ref .nat [] "pid_head") (.constNat stride_out_nheads)))))]
      [ComputeStmt.assign .int [] "start_idx" (.alg (.load .int (.region CU_SEQLENS.cast (.ref .nat [] "pid_batch")) .none)),
       ComputeStmt.assign .int [] "__veritile_load_0" (.alg (.load .int (.region CU_SEQLENS.cast (.add .nat Broadcast.nil (.ref .nat [] "pid_batch") (.constNat 1))) .none)),
       ComputeStmt.assign .int [] "seqlen" (.alg (.sub .int Broadcast.nil (.ref .int [] "__veritile_load_0") (.ref .int [] "start_idx"))),
       ComputeStmt.assign .ptr [] "X" (.alg (.ptrAdd Broadcast.nil (.ptrBase X)
        (.castIntToNat (.add .int Broadcast.nil (.mul .int Broadcast.nil (.ref .int [] "start_idx") (.castNatToInt (.constNat stride_x_seqlen)))
          (.castNatToInt (.mul .nat Broadcast.nil (.ref .nat [] "pid_head") (.constNat stride_x_nheads))))))),
       ComputeStmt.assign .ptr [] "OUT" (.alg (.ptrAdd Broadcast.nil (.ptrBase OUT)
        (.castIntToNat (.add .int Broadcast.nil (.mul .int Broadcast.nil (.ref .int [] "start_idx") (.castNatToInt (.constNat stride_out_seqlen)))
          (.castNatToInt (.mul .nat Broadcast.nil (.ref .nat [] "pid_head") (.constNat stride_out_nheads)))))))]
  let s0 : State α :=
    (((((s.setReg "seqlen" .int [] v_sl0).setReg "pid_m" .nat [] v_pm).setReg "pid_batch" .nat [] v_pb).setReg "pid_head" .nat [] v_ph).setReg "rotary_dim_half" .nat [] v_rdh)
  have hvarlen : ∀ (rest : List ComputeStmt) (P : State α → Prop),
      (∀ (sV : State α),
        sV.mem = s.mem →
        sV.regs .nat [] "pid_m" = some (fun _ => s.pids 0) →
        sV.regs .nat [] "rotary_dim_half" = some (fun _ => rotary_dim / 2) →
        sV.regs .int [] "seqlen" = some (fun _ => (effLen : Int)) →
        sV.regs .ptr [] "X" = some (fun _ => (X, xBase)) →
        sV.regs .ptr [] "OUT" = some (fun _ => (OUT, outBase)) →
        Safety.traceSafeList M bounds rest sV ∧ ∃ f, run M rest sV = some f ∧ P f) →
      Safety.traceSafeList M bounds (varlenStmt :: rest) s0 ∧
      ∃ f, run M (varlenStmt :: rest) s0 = some f ∧ P f := by
    intro rest P hcont
    dsimp only [varlenStmt, s0]
    apply both_run_cons_ifThenElse M bounds
    · simp only [Safety.safeOp]
    · simp only [evalOp, Bind.bind, Option.bind, Pure.pure]; rfl
    cases IS_VARLEN
    · simp only [Bool.not_false, ↓reduceIte]
      apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
      · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
          Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
          String.reduceEq, not_false_eq_true, ne_eq]; rfl
      intro v_X0 hv_X0
      apply both_run_cons_assign_abs M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
      · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
          Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
          String.reduceEq, not_false_eq_true, ne_eq]; rfl
      intro v_OUT0 sV hv_OUT0 hsVm _ _ _ hsV_OUT hsVr_ne
      apply both_run_nil M bounds
      apply hcont sV
      · simp only [hsVm, State.setReg_mem]
      · rw [hsVr_ne _ _ _ (by decide)]; simp only [State.setReg_same, State.setReg_ne_name, hv_pm, String.reduceEq, not_false_eq_true, ne_eq]
      · rw [hsVr_ne _ _ _ (by decide)]; simp only [State.setReg_same, State.setReg_ne_name, hv_rdh', String.reduceEq, not_false_eq_true, ne_eq]
      · rw [hsVr_ne _ _ _ (by decide)]; simp only [State.setReg_same, State.setReg_ne_name, hv_sl0, String.reduceEq, not_false_eq_true, ne_eq]
        congr 1; funext _; dsimp only [effLen, rtEffSeqlen]; simp only [Bool.false_eq_true, ↓reduceIte]
        exact (Int.toNat_of_nonneg (hSlNN rfl)).symm
      · rw [hsVr_ne _ _ _ (by decide)]; simp only [State.setReg_same, hv_X0, hv_pb, hv_ph]
        congr 1; funext _; simp only [xBase, rtXBase, Bool.false_eq_true, ↓reduceIte, bop, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil, Nat.zero_add]; rfl
      · rw [hsV_OUT, hv_OUT0, hv_pb, hv_ph]
        congr 1; funext _; simp only [outBase, rtOutBase, Bool.false_eq_true, ↓reduceIte, bop, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil, Nat.zero_add]; rfl
    · simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      have ⟨hcu0, hcu1⟩ := hCuB rfl
      have ⟨hnn0, hle01⟩ := hCuNN rfl
      apply both_run_cons_assign M bounds
      · simp only [Safety.safeExpr]
        refine safeOp_load_region_none M none bounds _ (safeOp_ref ..)
          (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, hv_pb, String.reduceEq, not_false_eq_true, ne_eq])
          (fun _ => hcu0)
      · dsimp only [evalExpr]
        exact evalOp_load_region_none M none (r := ({ name := CU_SEQLENS.name } : Region .int))
          (by simp only [evalOp, State.setReg_same, State.setReg_ne_name, hv_pb, String.reduceEq, not_false_eq_true, ne_eq]; rfl)
      intro v_st hv_st
      have hpb1_ev : ∀ (w : State α), w.regs .nat [] "pid_batch" = some v_pb →
          evalOp M none (.add .nat Broadcast.nil (.ref .nat [] "pid_batch") (.constNat 1)) w =
          some (fun _ => s.pids 1 + 1) := by
        intro w hw; simp only [evalOp, hw, hv_pb, bop, numeric, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil,
          Bind.bind, Option.bind, Pure.pure]; rfl
      apply both_run_cons_assign M bounds
      · simp only [Safety.safeExpr]
        refine safeOp_load_region_none M none bounds _
          (by simp only [Safety.safeOp, safeOp_ref_eq, and_self])
          (hpb1_ev _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
          (fun _ => hcu1)
      · dsimp only [evalExpr]
        exact evalOp_load_region_none M none (r := ({ name := CU_SEQLENS.name } : Region .int))
          (hpb1_ev _ (by simp only [State.setReg_same, State.setReg_ne_name, String.reduceEq, not_false_eq_true, ne_eq]))
      intro v_ed hv_ed
      apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, and_self]
      · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric, Broadcast.nil,
          Bind.bind, Option.bind, Pure.pure, String.reduceEq, not_false_eq_true, ne_eq]; rfl
      intro v_sl1 hv_sl1
      apply both_run_cons_assign M bounds
      · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, safeOp_castIntToNat, and_self]
      · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
          Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
          String.reduceEq, not_false_eq_true, ne_eq]; rfl
      intro v_X1 hv_X1
      apply both_run_cons_assign_abs M bounds
      · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, safeOp_castIntToNat, and_self]
      · simp only [evalExpr, evalOp, State.setReg_same, State.setReg_ne_name, bop, numeric,
          Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure,
          String.reduceEq, not_false_eq_true, ne_eq]; rfl
      intro v_OUT1 sV hv_OUT1 hsVm _ _ _ hsV_OUT hsVr_ne
      apply both_run_nil M bounds
      apply hcont sV
      · simp only [hsVm, State.setReg_mem]
      · rw [hsVr_ne _ _ _ (by decide)]; simp only [State.setReg_same, State.setReg_ne_name, hv_pm, String.reduceEq, not_false_eq_true, ne_eq]
      · rw [hsVr_ne _ _ _ (by decide)]; simp only [State.setReg_same, State.setReg_ne_name, hv_rdh', String.reduceEq, not_false_eq_true, ne_eq]
      · rw [hsVr_ne _ _ _ (by decide)]; simp only [State.setReg_same, State.setReg_ne_name, hv_sl1, hv_ed, hv_st, String.reduceEq, not_false_eq_true, ne_eq]
        congr 1; funext _; simp only [bop, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil, State.setReg_mem, Region.cast, effLen, rtEffSeqlen, ↓reduceIte]
        exact (Int.toNat_of_nonneg (Int.sub_nonneg.mpr hle01)).symm
      · rw [hsVr_ne _ _ _ (by decide)]; simp only [State.setReg_same, hv_X1, hv_st, hv_ph]
        congr 1; funext _; simp only [bop, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil, State.setReg_mem, Region.cast, xBase, rtXBase, ↓reduceIte, Nat.zero_add, Int.ofNat_eq_natCast]
        have hst : (s.mem CU_SEQLENS (s.pids 1)).read .int = (((s.mem CU_SEQLENS (s.pids 1)).read .int).toNat : Int) :=
          (Int.toNat_of_nonneg hnn0).symm
        rw [hst]; exact Prod.ext rfl (int_nat_mul_add_toNat _ _ _)
      · rw [hsV_OUT, hv_OUT1, hv_st, hv_ph]
        congr 1; funext _; simp only [bop, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil, State.setReg_mem, Region.cast, outBase, rtOutBase, ↓reduceIte, Nat.zero_add, Int.ofNat_eq_natCast]
        have hst : (s.mem CU_SEQLENS (s.pids 1)).read .int = (((s.mem CU_SEQLENS (s.pids 1)).read .int).toNat : Int) :=
          (Int.toNat_of_nonneg hnn0).symm
        rw [hst]; exact Prod.ext rfl (int_nat_mul_add_toNat _ _ _)
  apply hvarlen
  intro sV hsVm hsV_pm hsV_rdh hsV_sl hsV_X hsV_OUT
  have hcond_ev : evalOp M none (.boolNot (.ge .int Broadcast.nil
      (.castNatToInt (.mul .nat Broadcast.nil (.ref .nat [] "pid_m") (.constNat BLOCK_M)))
      (.ref .int [] "seqlen"))) sV =
      some (fun _ => decide (s.pids 0 * BLOCK_M < effLen)) := by
    simp only [evalOp, hsV_pm, hsV_sl, bop, numeric, numericLe, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil,
      Bind.bind, Option.bind, Pure.pure]
    congr 1; funext _; simp only [Int.ofNat_eq_natCast, Int.ofNat_le]; by_cases h : s.pids 0 * BLOCK_M < effLen
    · have h2 : ¬ (effLen ≤ s.pids 0 * BLOCK_M) := by omega
      simp only [h, h2, decide_true, decide_false, Bool.not_false]
    · have h2 : effLen ≤ s.pids 0 * BLOCK_M := by omega
      simp only [h, h2, decide_true, decide_false, Bool.not_true]
  apply both_run_cons_ifThen M bounds
  · simp only [Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, and_self]
  · exact hcond_ev
  by_cases hact : s.pids 0 * BLOCK_M < effLen
  · simp only [hact, decide_true, ↓reduceIte]
    apply both_run_cons_assign M bounds; · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, safeOp_arange, and_self]
    · simp only [evalExpr, evalOp, hsV_pm, bop, numeric, Broadcast.leftIndex, Broadcast.rightIndex,
        Bind.bind, Option.bind, Pure.pure]; rfl
    intro v_rm hv_rm
    have hv_rm' : v_rm = fun i : TileIndex [BLOCK_M] => s.pids 0 * BLOCK_M + i.1.val := by
      funext ⟨mi, _⟩; rw [hv_rm]
      simp only [bop, Broadcast.leftIndex_scalarL, Broadcast.rightIndex_scalarL, Broadcast.leftIndex_nil, Broadcast.rightIndex_nil]
    apply both_run_cons_assign_abs M bounds
    · simp only [Safety.safeExpr, Safety.safeOp, safeOp_ref_eq, safeOp_castNatToInt, and_self]
    · simp only [evalExpr, evalOp, State.setReg_same, bop, numeric,
        Broadcast.leftIndex, Broadcast.rightIndex, Bind.bind, Option.bind, Pure.pure]; rfl
    intro v_rmcs u hv_rmcs hum _ _ _ hu_rmcs hur_ne
    have hsuf := rotaryTransform_suffix_exec M bounds Bool.false OUT X COS SIN rotary_dim seqlen_ro
      stride_out_seqlen stride_out_headdim stride_x_seqlen stride_x_headdim BLOCK_K BLOCK_M
      INTERLEAVED CONJUGATE hod hos s u effLen xBase outBase seqOff (s.pids 0)
      (by simp only [hum, State.setReg_mem, hsVm])
      (by rw [hur_ne _ _ _ (by decide)]; simp only [State.setReg_ne_name, hsV_rdh, String.reduceEq, not_false_eq_true, ne_eq])
      (by rw [hur_ne _ _ _ (by decide)]; simp only [State.setReg_ne_name, hsV_sl, String.reduceEq, not_false_eq_true, ne_eq])
      (by rw [hur_ne _ _ _ (by decide)]; simp only [State.setReg_ne_name, hsV_X, String.reduceEq, not_false_eq_true, ne_eq])
      (by rw [hur_ne _ _ _ (by decide)]; simp only [State.setReg_ne_name, hsV_OUT, String.reduceEq, not_false_eq_true, ne_eq])
      (by rw [hur_ne _ _ _ (by decide)]; simp only [State.setReg_same, hv_rm'])
      (by rw [hu_rmcs, hv_rmcs, hv_rm']; congr 1; funext ⟨mi, _⟩
          simp only [bop, Broadcast.leftIndex_scalarR, Broadcast.rightIndex_scalarR, Int.ofNat_eq_natCast]
          have hoff : SEQLEN_OFFSETS = (seqOff : Int) := (Int.toNat_of_nonneg hOffNN).symm
          rw [hoff]; push_cast; ring)
      hCosB hSinB hXB hOutB
    refine ⟨hsuf.1, ?_⟩
    obtain ⟨f, hrun, hfr, hni, hi⟩ := hsuf.2
    refine ⟨f, hrun, both_run_nil M bounds ⟨?_, hni, hi⟩⟩
    intro r o hnot; apply hfr; intro h; apply hnot
    exact ⟨h.1, hact, h.2⟩
  · simp only [hact, decide_false, Bool.false_eq_true, ↓reduceIte]
    apply both_run_nil M bounds; refine ⟨?_, ?_, ?_⟩
    · intro r o _; exact congrFun (congrFun hsVm r) o
    · intro _ mi _ _ _ hm _; exact absurd (Nat.lt_of_le_of_lt (Nat.le_add_right _ _) hm) hact
    · intro _ mi _ _ _ hm _; exact absurd (Nat.lt_of_le_of_lt (Nat.le_add_right _ _) hm) hact

/-- 3D grid invocations for `rotary_transform` (tensor offsets). -/
def rtTensorJobs {α : Type} [Inhabited α] (M : Algebra α)
    (wideCu wideOffset : Bool) (OUT X COS SIN CU_SEQLENS SEQLEN_OFFSETS : RegionName) (seqlen : Int)
    (nheads rotary_dim seqlen_ro CACHE_KEY_SEQLEN stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
      stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M : Nat)
    (IS_VARLEN INTERLEAVED CONJUGATE : Bool) (nM nBatch nHeads : Nat) : List (Invocation α) :=
  (coords3D nM nBatch nHeads).map fun c =>
    mkInvocation M
      (VeriTile.Bench.Repairs.RotaryTransformTileChecked.originalTensorKernel wideCu wideOffset
        OUT X COS SIN CU_SEQLENS SEQLEN_OFFSETS seqlen nheads rotary_dim seqlen_ro CACHE_KEY_SEQLEN
        stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
        stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M IS_VARLEN INTERLEAVED CONJUGATE)
      (fun a => if a = 0 then c.1 else if a = 1 then c.2.1 else if a = 2 then c.2.2 else 0)

/-- 3D grid write footprints for `rotary_transform` (shared by Tensor, Scalar, and Ops). -/
def rtGridWrites {α : Type} [Inhabited α] (OUT CU_SEQLENS : RegionName) (seqlen : Int)
    (rotary_dim stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim BLOCK_K BLOCK_M : Nat)
    (IS_VARLEN INTERLEAVED : Bool) (s : State α) (nM nBatch nHeads : Nat) {n : Nat}
    (hlen : n = (coords3D nM nBatch nHeads).length) : Fin n → RegionName → Nat → Prop :=
  fun i r o =>
    let c := (coords3D nM nBatch nHeads)[i.val]'(hlen ▸ i.isLt)
    rtProgramWrites OUT CU_SEQLENS seqlen rotary_dim stride_out_batch stride_out_seqlen
      stride_out_nheads stride_out_headdim BLOCK_K BLOCK_M IS_VARLEN INTERLEAVED s c.1 c.2.1 c.2.2 r o

/-- **Row 9a (`rotary_transform` tensor-offset kernel):** structural opaque-FP theorem directly on
`RotaryTransformTileChecked.originalTensorKernel` for all `wideCu`, `wideOffset`, `IS_VARLEN`, `INTERLEAVED`, `CONJUGATE`. -/
theorem rotaryTransformTensor_structural {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat)
    (wideCu wideOffset : Bool) (OUT X COS SIN CU_SEQLENS SEQLEN_OFFSETS : RegionName) (seqlen : Int)
    (nheads rotary_dim seqlen_ro CACHE_KEY_SEQLEN stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
      stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M : Nat)
    (IS_VARLEN INTERLEAVED CONJUGATE : Bool) (nM nBatch nHeads : Nat)
    (hBM : 0 < BLOCK_M) (hnh : 0 < nHeads) (hod : 0 < stride_out_headdim)
    (hoh : rotary_dim * stride_out_headdim ≤ stride_out_nheads)
    (hos : nHeads * stride_out_nheads ≤ stride_out_seqlen)
    (hob : IS_VARLEN = Bool.false → seqlen.toNat * stride_out_seqlen ≤ stride_out_batch)
    (s : State α)
    (hSlNN : IS_VARLEN = Bool.false → 0 ≤ seqlen)
    (hCuB : IS_VARLEN = Bool.true → ∀ b, b ≤ nBatch → b < bounds CU_SEQLENS)
    (hCuNN : IS_VARLEN = Bool.true → ∀ b, b ≤ nBatch → 0 ≤ (s.mem CU_SEQLENS b).read .int)
    (hCuMono : IS_VARLEN = Bool.true → ∀ b, b < nBatch → (s.mem CU_SEQLENS b).read .int ≤ (s.mem CU_SEQLENS (b + 1)).read .int)
    (hOffB : ∀ b, b < nBatch → b < bounds SEQLEN_OFFSETS)
    (hOffNN : ∀ b, b < nBatch → 0 ≤ (s.mem SEQLEN_OFFSETS b).read .int)
    (hCosB : ∀ b pm mi k, b < nBatch → pm < nM → mi < BLOCK_M →
      pm * BLOCK_M + mi + ((s.mem SEQLEN_OFFSETS b).read .int).toNat < seqlen_ro → k < rotary_dim / 2 →
      (pm * BLOCK_M + mi + ((s.mem SEQLEN_OFFSETS b).read .int).toNat) * (rotary_dim / 2) + k < bounds COS)
    (hSinB : ∀ b pm mi k, b < nBatch → pm < nM → mi < BLOCK_M →
      pm * BLOCK_M + mi + ((s.mem SEQLEN_OFFSETS b).read .int).toNat < seqlen_ro → k < rotary_dim / 2 →
      (pm * BLOCK_M + mi + ((s.mem SEQLEN_OFFSETS b).read .int).toNat) * (rotary_dim / 2) + k < bounds SIN)
    (hXB : ∀ b h pm mi k, b < nBatch → h < nHeads → pm < nM → mi < BLOCK_M →
      pm * BLOCK_M + mi < rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s b → k < rotary_dim →
      rtXBase CU_SEQLENS stride_x_batch stride_x_seqlen stride_x_nheads IS_VARLEN s b h +
        ((pm * BLOCK_M + mi) * stride_x_seqlen + k * stride_x_headdim) < bounds X)
    (hOutB : ∀ b h pm mi k, b < nBatch → h < nHeads → pm < nM → mi < BLOCK_M →
      pm * BLOCK_M + mi < rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s b → k < rotary_dim →
      rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s b h +
        ((pm * BLOCK_M + mi) * stride_out_seqlen + k * stride_out_headdim) < bounds OUT) :
    let jobs := rtTensorJobs M wideCu wideOffset OUT X COS SIN CU_SEQLENS SEQLEN_OFFSETS seqlen
      nheads rotary_dim seqlen_ro CACHE_KEY_SEQLEN stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
      stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M IS_VARLEN INTERLEAVED CONJUGATE nM nBatch nHeads
    let writes := rtGridWrites OUT CU_SEQLENS seqlen rotary_dim stride_out_batch stride_out_seqlen
      stride_out_nheads stride_out_headdim BLOCK_K BLOCK_M IS_VARLEN INTERLEAVED s nM nBatch nHeads (List.length_map _)
    (∀ i : Fin jobs.length, jobs[i].Safe bounds s) ∧
    ∃ final, Nonempty (OrdinaryRun jobs writes s final) ∧
      (∀ r o, (∀ i : Fin jobs.length, ¬ writes i r o) → final.mem r o = s.mem r o) ∧
      (INTERLEAVED = Bool.false → ∀ b h pm mi ki, b < nBatch → h < nHeads → pm < nM → mi < BLOCK_M → ki < BLOCK_K / 2 →
        pm * BLOCK_M + mi < rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s b → ki < rotary_dim / 2 →
        final.mem OUT (rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s b h +
          ((pm * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim)) =
          Cell.mk .real (rtNonInterleavedOpaquePair M X COS SIN rotary_dim seqlen_ro stride_x_seqlen stride_x_headdim CONJUGATE s
            (rtXBase CU_SEQLENS stride_x_batch stride_x_seqlen stride_x_nheads IS_VARLEN s b h)
            ((s.mem SEQLEN_OFFSETS b).read .int).toNat (pm * BLOCK_M + mi) ki).1 ∧
        final.mem OUT (rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s b h +
          ((pm * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim) + (rotary_dim / 2) * stride_out_headdim) =
          Cell.mk .real (rtNonInterleavedOpaquePair M X COS SIN rotary_dim seqlen_ro stride_x_seqlen stride_x_headdim CONJUGATE s
            (rtXBase CU_SEQLENS stride_x_batch stride_x_seqlen stride_x_nheads IS_VARLEN s b h)
            ((s.mem SEQLEN_OFFSETS b).read .int).toNat (pm * BLOCK_M + mi) ki).2) ∧
      (INTERLEAVED = Bool.true → ∀ b h pm mi ki, b < nBatch → h < nHeads → pm < nM → mi < BLOCK_M → ki < BLOCK_K →
        pm * BLOCK_M + mi < rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s b → ki < rotary_dim →
        final.mem OUT (rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s b h +
          ((pm * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim)) =
          Cell.mk .real (rtInterleavedOpaque M X COS SIN rotary_dim seqlen_ro stride_x_seqlen stride_x_headdim CONJUGATE s
            (rtXBase CU_SEQLENS stride_x_batch stride_x_seqlen stride_x_nheads IS_VARLEN s b h)
            ((s.mem SEQLEN_OFFSETS b).read .int).toNat (pm * BLOCK_M + mi) ki)) := by
  intro jobs writes
  have hos_rot : rotary_dim * stride_out_headdim ≤ stride_out_seqlen :=
    Nat.le_trans hoh (Nat.le_trans (Nat.le_mul_of_pos_left _ hnh) hos)
  have hlen : jobs.length = (coords3D nM nBatch nHeads).length := List.length_map _
  have hper : ∀ i : Fin jobs.length,
      let c := (coords3D nM nBatch nHeads)[i.val]'(hlen ▸ i.isLt)
      jobs[i].Safe bounds s ∧
      ∃ f, jobs[i].run s = some f ∧
        (∀ r o, ¬ writes i r o → f.mem r o = s.mem r o) ∧
        (INTERLEAVED = Bool.false → ∀ mi ki, mi < BLOCK_M → ki < BLOCK_K / 2 →
          c.1 * BLOCK_M + mi < rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s c.2.1 → ki < rotary_dim / 2 →
          f.mem OUT (rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s c.2.1 c.2.2 +
            ((c.1 * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim)) =
            Cell.mk .real (rtNonInterleavedOpaquePair M X COS SIN rotary_dim seqlen_ro stride_x_seqlen stride_x_headdim CONJUGATE s
              (rtXBase CU_SEQLENS stride_x_batch stride_x_seqlen stride_x_nheads IS_VARLEN s c.2.1 c.2.2)
              ((s.mem SEQLEN_OFFSETS c.2.1).read .int).toNat (c.1 * BLOCK_M + mi) ki).1 ∧
          f.mem OUT (rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s c.2.1 c.2.2 +
            ((c.1 * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim) + (rotary_dim / 2) * stride_out_headdim) =
            Cell.mk .real (rtNonInterleavedOpaquePair M X COS SIN rotary_dim seqlen_ro stride_x_seqlen stride_x_headdim CONJUGATE s
              (rtXBase CU_SEQLENS stride_x_batch stride_x_seqlen stride_x_nheads IS_VARLEN s c.2.1 c.2.2)
              ((s.mem SEQLEN_OFFSETS c.2.1).read .int).toNat (c.1 * BLOCK_M + mi) ki).2) ∧
        (INTERLEAVED = Bool.true → ∀ mi ki, mi < BLOCK_M → ki < BLOCK_K →
          c.1 * BLOCK_M + mi < rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s c.2.1 → ki < rotary_dim →
          f.mem OUT (rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s c.2.1 c.2.2 +
            ((c.1 * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim)) =
            Cell.mk .real (rtInterleavedOpaque M X COS SIN rotary_dim seqlen_ro stride_x_seqlen stride_x_headdim CONJUGATE s
              (rtXBase CU_SEQLENS stride_x_batch stride_x_seqlen stride_x_nheads IS_VARLEN s c.2.1 c.2.2)
              ((s.mem SEQLEN_OFFSETS c.2.1).read .int).toNat (c.1 * BLOCK_M + mi) ki)) := by
    intro i
    let c := (coords3D nM nBatch nHeads)[i.val]'(hlen ▸ i.isLt)
    have ⟨hpm, hb, hh⟩ := mem_coords3D.mp (List.getElem_mem (l := coords3D nM nBatch nHeads) (n := i.val) (hlen ▸ i.isLt))
    have hjob : jobs[i] = mkInvocation M
        (VeriTile.Bench.Repairs.RotaryTransformTileChecked.originalTensorKernel Bool.false Bool.false
          OUT X COS SIN CU_SEQLENS SEQLEN_OFFSETS seqlen nheads rotary_dim seqlen_ro CACHE_KEY_SEQLEN
          stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
          stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M IS_VARLEN INTERLEAVED CONJUGATE)
        (fun a => if a = 0 then c.1 else if a = 1 then c.2.1 else if a = 2 then c.2.2 else 0) := by
      calc jobs[i]
        _ = mkInvocation M
              (VeriTile.Bench.Repairs.RotaryTransformTileChecked.originalTensorKernel wideCu wideOffset
                OUT X COS SIN CU_SEQLENS SEQLEN_OFFSETS seqlen nheads rotary_dim seqlen_ro CACHE_KEY_SEQLEN
                stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
                stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M IS_VARLEN INTERLEAVED CONJUGATE)
              (fun a => if a = 0 then c.1 else if a = 1 then c.2.1 else if a = 2 then c.2.2 else 0) := List.getElem_map _
        _ = _ := by rw [rt_tensor_wide_eq]
    rw [hjob]
    have h1 := rt_tensor_exec M bounds OUT X COS SIN CU_SEQLENS SEQLEN_OFFSETS seqlen nheads rotary_dim seqlen_ro CACHE_KEY_SEQLEN
      stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
      stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M IS_VARLEN INTERLEAVED CONJUGATE
      hod hos_rot
      ((mkInvocation M (VeriTile.Bench.Repairs.RotaryTransformTileChecked.originalTensorKernel Bool.false Bool.false
          OUT X COS SIN CU_SEQLENS SEQLEN_OFFSETS seqlen nheads rotary_dim seqlen_ro CACHE_KEY_SEQLEN
          stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
          stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M IS_VARLEN INTERLEAVED CONJUGATE)
        (fun a => if a = 0 then c.1 else if a = 1 then c.2.1 else if a = 2 then c.2.2 else 0)).initial s)
      hSlNN
      (fun hv => by simp only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide]; exact ⟨hCuB hv c.2.1 (Nat.le_of_lt hb), hCuB hv (c.2.1 + 1) hb⟩)
      (fun hv => by simp only [mkInvocation_initial_pids, mkInvocation_initial_mem, ↓reduceIte, show (1 : Nat) ≠ 0 by decide]; exact ⟨hCuNN hv c.2.1 (Nat.le_of_lt hb), hCuMono hv c.2.1 hb⟩)
      (fun _ => by simp only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide]; exact hOffB c.2.1 hb)
      (fun _ => by simp only [mkInvocation_initial_pids, mkInvocation_initial_mem, ↓reduceIte, show (1 : Nat) ≠ 0 by decide]; exact hOffNN c.2.1 hb)
      (fun mi k hmi hcs hk => by
        simp only [mkInvocation_initial_pids, mkInvocation_initial_mem, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] at hcs ⊢
        exact hCosB c.2.1 c.1 mi k hb hpm hmi hcs hk)
      (fun mi k hmi hcs hk => by
        simp only [mkInvocation_initial_pids, mkInvocation_initial_mem, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] at hcs ⊢
        exact hSinB c.2.1 c.1 mi k hb hpm hmi hcs hk)
      (fun mi k hmi hm hk => by
        simp only [mkInvocation_initial_pids, mkInvocation_initial_mem, rtEffSeqlen, rtXBase, ↓reduceIte, show (1 : Nat) ≠ 0 by decide, show (2 : Nat) ≠ 0 by decide, show (2 : Nat) ≠ 1 by decide] at hm ⊢
        exact hXB c.2.1 c.2.2 c.1 mi k hb hh hpm hmi hm hk)
      (fun mi k hmi hm hk => by
        simp only [mkInvocation_initial_pids, mkInvocation_initial_mem, rtEffSeqlen, rtOutBase, ↓reduceIte, show (1 : Nat) ≠ 0 by decide, show (2 : Nat) ≠ 0 by decide, show (2 : Nat) ≠ 1 by decide] at hm ⊢
        exact hOutB c.2.1 c.2.2 c.1 mi k hb hh hpm hmi hm hk)
    refine ⟨h1.1, ?_⟩
    obtain ⟨f, hf, hfr, hni, hi⟩ := h1.2
    refine ⟨f, hf, ?_, ?_, ?_⟩
    · intro r o hnot
      have := hfr r o (by simpa only [mkInvocation_initial_pids, mkInvocation_initial_mem, rtProgramWrites, rtEffSeqlen, rtOutBase, ↓reduceIte, show (1 : Nat) ≠ 0 by decide, show (2 : Nat) ≠ 0 by decide, show (2 : Nat) ≠ 1 by decide] using hnot)
      simpa only [mkInvocation_initial_mem] using this
    · intro hni_b mi ki hmi hki hm hk
      simpa only [mkInvocation_initial_pids, mkInvocation_initial_mem, rtEffSeqlen, rtXBase, rtOutBase, rtNonInterleavedOpaquePair, ↓reduceIte, show (1 : Nat) ≠ 0 by decide, show (2 : Nat) ≠ 0 by decide, show (2 : Nat) ≠ 1 by decide] using
        hni hni_b mi ki hmi hki (by simpa only [mkInvocation_initial_pids, mkInvocation_initial_mem, rtEffSeqlen, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using hm) hk
    · intro hi_b mi ki hmi hki hm hk
      simpa only [mkInvocation_initial_pids, mkInvocation_initial_mem, rtEffSeqlen, rtXBase, rtOutBase, rtInterleavedOpaque, ↓reduceIte, show (1 : Nat) ≠ 0 by decide, show (2 : Nat) ≠ 0 by decide, show (2 : Nat) ≠ 1 by decide] using
        hi hi_b mi ki hmi hki (by simpa only [mkInvocation_initial_pids, mkInvocation_initial_mem, rtEffSeqlen, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using hm) hk
  have hdisj : ∀ i j : Fin jobs.length, ∀ r o, writes i r o → writes j r o → i = j := fun i j r o wi wj =>
    Fin.ext ((List.Nodup.getElem_inj_iff (coords3D_nodup nM nBatch nHeads)).mp
      (rt_grid_disjoint OUT CU_SEQLENS seqlen rotary_dim stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
        BLOCK_K BLOCK_M nM nBatch nHeads IS_VARLEN INTERLEAVED s hBM hod hoh hos hob hCuNN hCuMono
        (List.getElem_mem _) (List.getElem_mem _) wi wj))
  let rows : Fin jobs.length → State α := fun i => Classical.choose (hper i).2
  have hrows_spec : ∀ i : Fin jobs.length,
      let c := (coords3D nM nBatch nHeads)[i.val]'(hlen ▸ i.isLt)
      jobs[i].run s = some (rows i) ∧
      (∀ r o, ¬ writes i r o → (rows i).mem r o = s.mem r o) ∧
      (INTERLEAVED = Bool.false → ∀ mi ki, mi < BLOCK_M → ki < BLOCK_K / 2 →
        c.1 * BLOCK_M + mi < rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s c.2.1 → ki < rotary_dim / 2 →
        (rows i).mem OUT (rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s c.2.1 c.2.2 +
          ((c.1 * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim)) =
          Cell.mk .real (rtNonInterleavedOpaquePair M X COS SIN rotary_dim seqlen_ro stride_x_seqlen stride_x_headdim CONJUGATE s
            (rtXBase CU_SEQLENS stride_x_batch stride_x_seqlen stride_x_nheads IS_VARLEN s c.2.1 c.2.2)
            ((s.mem SEQLEN_OFFSETS c.2.1).read .int).toNat (c.1 * BLOCK_M + mi) ki).1 ∧
        (rows i).mem OUT (rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s c.2.1 c.2.2 +
          ((c.1 * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim) + (rotary_dim / 2) * stride_out_headdim) =
          Cell.mk .real (rtNonInterleavedOpaquePair M X COS SIN rotary_dim seqlen_ro stride_x_seqlen stride_x_headdim CONJUGATE s
            (rtXBase CU_SEQLENS stride_x_batch stride_x_seqlen stride_x_nheads IS_VARLEN s c.2.1 c.2.2)
            ((s.mem SEQLEN_OFFSETS c.2.1).read .int).toNat (c.1 * BLOCK_M + mi) ki).2) ∧
      (INTERLEAVED = Bool.true → ∀ mi ki, mi < BLOCK_M → ki < BLOCK_K →
        c.1 * BLOCK_M + mi < rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s c.2.1 → ki < rotary_dim →
        (rows i).mem OUT (rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s c.2.1 c.2.2 +
          ((c.1 * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim)) =
          Cell.mk .real (rtInterleavedOpaque M X COS SIN rotary_dim seqlen_ro stride_x_seqlen stride_x_headdim CONJUGATE s
            (rtXBase CU_SEQLENS stride_x_batch stride_x_seqlen stride_x_nheads IS_VARLEN s c.2.1 c.2.2)
            ((s.mem SEQLEN_OFFSETS c.2.1).read .int).toNat (c.1 * BLOCK_M + mi) ki)) :=
    fun i => Classical.choose_spec (hper i).2
  let ordRun := OrdinaryRun.of_rows jobs writes s rows
    (fun i => (hrows_spec i).1) (fun i r o h => (hrows_spec i).2.1 r o h) hdisj
  refine ⟨fun i => (hper i).1, OrdinaryRun.merge writes s rows, ⟨ordRun⟩, ordRun.frame, ?_, ?_⟩
  · intro hni b h pm mi ki hb hh hpm hmi hki hm hk
    obtain ⟨idx, hidx_lt, hidx_eq⟩ := List.mem_iff_getElem.mp (mem_coords3D.mpr ⟨hpm, hb, hh⟩)
    let i : Fin jobs.length := ⟨idx, hlen.symm ▸ hidx_lt⟩
    have hact : pm * BLOCK_M < rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s b := Nat.lt_of_le_of_lt (Nat.le_add_right _ _) hm
    have hw1 : writes i OUT (rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s b h +
        ((pm * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim)) := by
      dsimp only [writes, rtGridWrites, rtProgramWrites]; rw [hidx_eq]; simp only [hni, Bool.not_false, ↓reduceIte]
      exact ⟨trivial, hact, mi, ki, hmi, hki, hm, hk, Or.inl rfl⟩
    have hw2 : writes i OUT (rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s b h +
        ((pm * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim) + (rotary_dim / 2) * stride_out_headdim) := by
      dsimp only [writes, rtGridWrites, rtProgramWrites]; rw [hidx_eq]; simp only [hni, Bool.not_false, ↓reduceIte]
      exact ⟨trivial, hact, mi, ki, hmi, hki, hm, hk, Or.inr rfl⟩
    have hrb := (hrows_spec i).2.2.1 hni mi ki hmi hki (by rw [hidx_eq]; exact hm) hk
    simp only [i, hidx_eq] at hrb
    exact ⟨(ordRun.readback i OUT _ hw1).trans hrb.1, (ordRun.readback i OUT _ hw2).trans hrb.2⟩
  · intro hi b h pm mi ki hb hh hpm hmi hki hm hk
    obtain ⟨idx, hidx_lt, hidx_eq⟩ := List.mem_iff_getElem.mp (mem_coords3D.mpr ⟨hpm, hb, hh⟩)
    let i : Fin jobs.length := ⟨idx, hlen.symm ▸ hidx_lt⟩
    have hact : pm * BLOCK_M < rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s b := Nat.lt_of_le_of_lt (Nat.le_add_right _ _) hm
    have hw : writes i OUT (rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s b h +
        ((pm * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim)) := by
      dsimp only [writes, rtGridWrites, rtProgramWrites]; rw [hidx_eq]; simp only [hi, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      exact ⟨trivial, hact, mi, ki, hmi, hki, hm, hk, rfl⟩
    have hrb := (hrows_spec i).2.2.2 hi mi ki hmi hki (by rw [hidx_eq]; exact hm) hk
    simp only [i, hidx_eq] at hrb
    exact (ordRun.readback i OUT _ hw).trans hrb

/-- 3D grid invocations for `rotary_transform` (scalar offset). -/
def rtScalarJobs {α : Type} [Inhabited α] (M : Algebra α)
    (wideCu wideOffset : Bool) (OUT X COS SIN CU_SEQLENS : RegionName) (SEQLEN_OFFSETS seqlen : Int)
    (nheads rotary_dim seqlen_ro CACHE_KEY_SEQLEN stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
      stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M : Nat)
    (IS_VARLEN INTERLEAVED CONJUGATE : Bool) (nM nBatch nHeads : Nat) : List (Invocation α) :=
  (coords3D nM nBatch nHeads).map fun c =>
    mkInvocation M
      (VeriTile.Bench.Repairs.RotaryTransformTileChecked.originalScalarKernel wideCu wideOffset
        OUT X COS SIN CU_SEQLENS SEQLEN_OFFSETS seqlen nheads rotary_dim seqlen_ro CACHE_KEY_SEQLEN
        stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
        stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M IS_VARLEN INTERLEAVED CONJUGATE)
      (fun a => if a = 0 then c.1 else if a = 1 then c.2.1 else if a = 2 then c.2.2 else 0)

/-- **Row 9b (`rotary_transform` scalar-offset kernel):** structural opaque-FP theorem directly on
`RotaryTransformTileChecked.originalScalarKernel` for all `wideCu`, `wideOffset`, `IS_VARLEN`, `INTERLEAVED`, `CONJUGATE`. -/
theorem rotaryTransformScalar_structural {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat)
    (wideCu wideOffset : Bool) (OUT X COS SIN CU_SEQLENS : RegionName) (SEQLEN_OFFSETS seqlen : Int)
    (nheads rotary_dim seqlen_ro CACHE_KEY_SEQLEN stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
      stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M : Nat)
    (IS_VARLEN INTERLEAVED CONJUGATE : Bool) (nM nBatch nHeads : Nat)
    (hBM : 0 < BLOCK_M) (hnh : 0 < nHeads) (hod : 0 < stride_out_headdim)
    (hoh : rotary_dim * stride_out_headdim ≤ stride_out_nheads)
    (hos : nHeads * stride_out_nheads ≤ stride_out_seqlen)
    (hob : IS_VARLEN = Bool.false → seqlen.toNat * stride_out_seqlen ≤ stride_out_batch)
    (hOffNN : 0 ≤ SEQLEN_OFFSETS)
    (s : State α)
    (hSlNN : IS_VARLEN = Bool.false → 0 ≤ seqlen)
    (hCuB : IS_VARLEN = Bool.true → ∀ b, b ≤ nBatch → b < bounds CU_SEQLENS)
    (hCuNN : IS_VARLEN = Bool.true → ∀ b, b ≤ nBatch → 0 ≤ (s.mem CU_SEQLENS b).read .int)
    (hCuMono : IS_VARLEN = Bool.true → ∀ b, b < nBatch → (s.mem CU_SEQLENS b).read .int ≤ (s.mem CU_SEQLENS (b + 1)).read .int)
    (hCosB : ∀ pm mi k, pm < nM → mi < BLOCK_M →
      pm * BLOCK_M + mi + SEQLEN_OFFSETS.toNat < seqlen_ro → k < rotary_dim / 2 →
      (pm * BLOCK_M + mi + SEQLEN_OFFSETS.toNat) * (rotary_dim / 2) + k < bounds COS)
    (hSinB : ∀ pm mi k, pm < nM → mi < BLOCK_M →
      pm * BLOCK_M + mi + SEQLEN_OFFSETS.toNat < seqlen_ro → k < rotary_dim / 2 →
      (pm * BLOCK_M + mi + SEQLEN_OFFSETS.toNat) * (rotary_dim / 2) + k < bounds SIN)
    (hXB : ∀ b h pm mi k, b < nBatch → h < nHeads → pm < nM → mi < BLOCK_M →
      pm * BLOCK_M + mi < rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s b → k < rotary_dim →
      rtXBase CU_SEQLENS stride_x_batch stride_x_seqlen stride_x_nheads IS_VARLEN s b h +
        ((pm * BLOCK_M + mi) * stride_x_seqlen + k * stride_x_headdim) < bounds X)
    (hOutB : ∀ b h pm mi k, b < nBatch → h < nHeads → pm < nM → mi < BLOCK_M →
      pm * BLOCK_M + mi < rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s b → k < rotary_dim →
      rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s b h +
        ((pm * BLOCK_M + mi) * stride_out_seqlen + k * stride_out_headdim) < bounds OUT) :
    let jobs := rtScalarJobs M wideCu wideOffset OUT X COS SIN CU_SEQLENS SEQLEN_OFFSETS seqlen
      nheads rotary_dim seqlen_ro CACHE_KEY_SEQLEN stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
      stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M IS_VARLEN INTERLEAVED CONJUGATE nM nBatch nHeads
    let writes := rtGridWrites OUT CU_SEQLENS seqlen rotary_dim stride_out_batch stride_out_seqlen
      stride_out_nheads stride_out_headdim BLOCK_K BLOCK_M IS_VARLEN INTERLEAVED s nM nBatch nHeads (List.length_map _)
    (∀ i : Fin jobs.length, jobs[i].Safe bounds s) ∧
    ∃ final, Nonempty (OrdinaryRun jobs writes s final) ∧
      (∀ r o, (∀ i : Fin jobs.length, ¬ writes i r o) → final.mem r o = s.mem r o) ∧
      (INTERLEAVED = Bool.false → ∀ b h pm mi ki, b < nBatch → h < nHeads → pm < nM → mi < BLOCK_M → ki < BLOCK_K / 2 →
        pm * BLOCK_M + mi < rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s b → ki < rotary_dim / 2 →
        final.mem OUT (rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s b h +
          ((pm * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim)) =
          Cell.mk .real (rtNonInterleavedOpaquePair M X COS SIN rotary_dim seqlen_ro stride_x_seqlen stride_x_headdim CONJUGATE s
            (rtXBase CU_SEQLENS stride_x_batch stride_x_seqlen stride_x_nheads IS_VARLEN s b h)
            SEQLEN_OFFSETS.toNat (pm * BLOCK_M + mi) ki).1 ∧
        final.mem OUT (rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s b h +
          ((pm * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim) + (rotary_dim / 2) * stride_out_headdim) =
          Cell.mk .real (rtNonInterleavedOpaquePair M X COS SIN rotary_dim seqlen_ro stride_x_seqlen stride_x_headdim CONJUGATE s
            (rtXBase CU_SEQLENS stride_x_batch stride_x_seqlen stride_x_nheads IS_VARLEN s b h)
            SEQLEN_OFFSETS.toNat (pm * BLOCK_M + mi) ki).2) ∧
      (INTERLEAVED = Bool.true → ∀ b h pm mi ki, b < nBatch → h < nHeads → pm < nM → mi < BLOCK_M → ki < BLOCK_K →
        pm * BLOCK_M + mi < rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s b → ki < rotary_dim →
        final.mem OUT (rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s b h +
          ((pm * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim)) =
          Cell.mk .real (rtInterleavedOpaque M X COS SIN rotary_dim seqlen_ro stride_x_seqlen stride_x_headdim CONJUGATE s
            (rtXBase CU_SEQLENS stride_x_batch stride_x_seqlen stride_x_nheads IS_VARLEN s b h)
            SEQLEN_OFFSETS.toNat (pm * BLOCK_M + mi) ki)) := by
  intro jobs writes
  have hos_rot : rotary_dim * stride_out_headdim ≤ stride_out_seqlen :=
    Nat.le_trans hoh (Nat.le_trans (Nat.le_mul_of_pos_left _ hnh) hos)
  have hlen : jobs.length = (coords3D nM nBatch nHeads).length := List.length_map _
  have hper : ∀ i : Fin jobs.length,
      let c := (coords3D nM nBatch nHeads)[i.val]'(hlen ▸ i.isLt)
      jobs[i].Safe bounds s ∧
      ∃ f, jobs[i].run s = some f ∧
        (∀ r o, ¬ writes i r o → f.mem r o = s.mem r o) ∧
        (INTERLEAVED = Bool.false → ∀ mi ki, mi < BLOCK_M → ki < BLOCK_K / 2 →
          c.1 * BLOCK_M + mi < rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s c.2.1 → ki < rotary_dim / 2 →
          f.mem OUT (rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s c.2.1 c.2.2 +
            ((c.1 * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim)) =
            Cell.mk .real (rtNonInterleavedOpaquePair M X COS SIN rotary_dim seqlen_ro stride_x_seqlen stride_x_headdim CONJUGATE s
              (rtXBase CU_SEQLENS stride_x_batch stride_x_seqlen stride_x_nheads IS_VARLEN s c.2.1 c.2.2)
              SEQLEN_OFFSETS.toNat (c.1 * BLOCK_M + mi) ki).1 ∧
          f.mem OUT (rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s c.2.1 c.2.2 +
            ((c.1 * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim) + (rotary_dim / 2) * stride_out_headdim) =
            Cell.mk .real (rtNonInterleavedOpaquePair M X COS SIN rotary_dim seqlen_ro stride_x_seqlen stride_x_headdim CONJUGATE s
              (rtXBase CU_SEQLENS stride_x_batch stride_x_seqlen stride_x_nheads IS_VARLEN s c.2.1 c.2.2)
              SEQLEN_OFFSETS.toNat (c.1 * BLOCK_M + mi) ki).2) ∧
        (INTERLEAVED = Bool.true → ∀ mi ki, mi < BLOCK_M → ki < BLOCK_K →
          c.1 * BLOCK_M + mi < rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s c.2.1 → ki < rotary_dim →
          f.mem OUT (rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s c.2.1 c.2.2 +
            ((c.1 * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim)) =
            Cell.mk .real (rtInterleavedOpaque M X COS SIN rotary_dim seqlen_ro stride_x_seqlen stride_x_headdim CONJUGATE s
              (rtXBase CU_SEQLENS stride_x_batch stride_x_seqlen stride_x_nheads IS_VARLEN s c.2.1 c.2.2)
              SEQLEN_OFFSETS.toNat (c.1 * BLOCK_M + mi) ki)) := by
    intro i
    let c := (coords3D nM nBatch nHeads)[i.val]'(hlen ▸ i.isLt)
    have ⟨hpm, hb, hh⟩ := mem_coords3D.mp (List.getElem_mem (l := coords3D nM nBatch nHeads) (n := i.val) (hlen ▸ i.isLt))
    have hjob : jobs[i] = mkInvocation M
        (VeriTile.Bench.Repairs.RotaryTransformTileChecked.originalScalarKernel Bool.false Bool.false
          OUT X COS SIN CU_SEQLENS SEQLEN_OFFSETS seqlen nheads rotary_dim seqlen_ro CACHE_KEY_SEQLEN
          stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
          stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M IS_VARLEN INTERLEAVED CONJUGATE)
        (fun a => if a = 0 then c.1 else if a = 1 then c.2.1 else if a = 2 then c.2.2 else 0) := by
      calc jobs[i]
        _ = mkInvocation M
              (VeriTile.Bench.Repairs.RotaryTransformTileChecked.originalScalarKernel wideCu wideOffset
                OUT X COS SIN CU_SEQLENS SEQLEN_OFFSETS seqlen nheads rotary_dim seqlen_ro CACHE_KEY_SEQLEN
                stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
                stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M IS_VARLEN INTERLEAVED CONJUGATE)
              (fun a => if a = 0 then c.1 else if a = 1 then c.2.1 else if a = 2 then c.2.2 else 0) := List.getElem_map _
        _ = _ := by rw [rt_scalar_wide_eq]
    rw [hjob]
    have h1 := rt_scalar_exec M bounds OUT X COS SIN CU_SEQLENS SEQLEN_OFFSETS seqlen nheads rotary_dim seqlen_ro CACHE_KEY_SEQLEN
      stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
      stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M IS_VARLEN INTERLEAVED CONJUGATE
      hod hos_rot hOffNN
      ((mkInvocation M (VeriTile.Bench.Repairs.RotaryTransformTileChecked.originalScalarKernel Bool.false Bool.false
          OUT X COS SIN CU_SEQLENS SEQLEN_OFFSETS seqlen nheads rotary_dim seqlen_ro CACHE_KEY_SEQLEN
          stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
          stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M IS_VARLEN INTERLEAVED CONJUGATE)
        (fun a => if a = 0 then c.1 else if a = 1 then c.2.1 else if a = 2 then c.2.2 else 0)).initial s)
      hSlNN
      (fun hv => by simp only [mkInvocation_initial_pids, ↓reduceIte, show (1 : Nat) ≠ 0 by decide]; exact ⟨hCuB hv c.2.1 (Nat.le_of_lt hb), hCuB hv (c.2.1 + 1) hb⟩)
      (fun hv => by simp only [mkInvocation_initial_pids, mkInvocation_initial_mem, ↓reduceIte, show (1 : Nat) ≠ 0 by decide]; exact ⟨hCuNN hv c.2.1 (Nat.le_of_lt hb), hCuMono hv c.2.1 hb⟩)
      (fun mi k hmi hcs hk => by
        simp only [mkInvocation_initial_pids, ↓reduceIte] at hcs ⊢
        exact hCosB c.1 mi k hpm hmi hcs hk)
      (fun mi k hmi hcs hk => by
        simp only [mkInvocation_initial_pids, ↓reduceIte] at hcs ⊢
        exact hSinB c.1 mi k hpm hmi hcs hk)
      (fun mi k hmi hm hk => by
        simp only [mkInvocation_initial_pids, mkInvocation_initial_mem, rtEffSeqlen, rtXBase, ↓reduceIte, show (1 : Nat) ≠ 0 by decide, show (2 : Nat) ≠ 0 by decide, show (2 : Nat) ≠ 1 by decide] at hm ⊢
        exact hXB c.2.1 c.2.2 c.1 mi k hb hh hpm hmi hm hk)
      (fun mi k hmi hm hk => by
        simp only [mkInvocation_initial_pids, mkInvocation_initial_mem, rtEffSeqlen, rtOutBase, ↓reduceIte, show (1 : Nat) ≠ 0 by decide, show (2 : Nat) ≠ 0 by decide, show (2 : Nat) ≠ 1 by decide] at hm ⊢
        exact hOutB c.2.1 c.2.2 c.1 mi k hb hh hpm hmi hm hk)
    refine ⟨h1.1, ?_⟩
    obtain ⟨f, hf, hfr, hni, hi⟩ := h1.2
    refine ⟨f, hf, ?_, ?_, ?_⟩
    · intro r o hnot
      have := hfr r o (by simpa only [mkInvocation_initial_pids, mkInvocation_initial_mem, rtProgramWrites, rtEffSeqlen, rtOutBase, ↓reduceIte, show (1 : Nat) ≠ 0 by decide, show (2 : Nat) ≠ 0 by decide, show (2 : Nat) ≠ 1 by decide] using hnot)
      simpa only [mkInvocation_initial_mem] using this
    · intro hni_b mi ki hmi hki hm hk
      simpa only [mkInvocation_initial_pids, mkInvocation_initial_mem, rtEffSeqlen, rtXBase, rtOutBase, rtNonInterleavedOpaquePair, ↓reduceIte, show (1 : Nat) ≠ 0 by decide, show (2 : Nat) ≠ 0 by decide, show (2 : Nat) ≠ 1 by decide] using
        hni hni_b mi ki hmi hki (by simpa only [mkInvocation_initial_pids, mkInvocation_initial_mem, rtEffSeqlen, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using hm) hk
    · intro hi_b mi ki hmi hki hm hk
      simpa only [mkInvocation_initial_pids, mkInvocation_initial_mem, rtEffSeqlen, rtXBase, rtOutBase, rtInterleavedOpaque, ↓reduceIte, show (1 : Nat) ≠ 0 by decide, show (2 : Nat) ≠ 0 by decide, show (2 : Nat) ≠ 1 by decide] using
        hi hi_b mi ki hmi hki (by simpa only [mkInvocation_initial_pids, mkInvocation_initial_mem, rtEffSeqlen, ↓reduceIte, show (1 : Nat) ≠ 0 by decide] using hm) hk
  have hdisj : ∀ i j : Fin jobs.length, ∀ r o, writes i r o → writes j r o → i = j := fun i j r o wi wj =>
    Fin.ext ((List.Nodup.getElem_inj_iff (coords3D_nodup nM nBatch nHeads)).mp
      (rt_grid_disjoint OUT CU_SEQLENS seqlen rotary_dim stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
        BLOCK_K BLOCK_M nM nBatch nHeads IS_VARLEN INTERLEAVED s hBM hod hoh hos hob hCuNN hCuMono
        (List.getElem_mem _) (List.getElem_mem _) wi wj))
  let rows : Fin jobs.length → State α := fun i => Classical.choose (hper i).2
  have hrows_spec : ∀ i : Fin jobs.length,
      let c := (coords3D nM nBatch nHeads)[i.val]'(hlen ▸ i.isLt)
      jobs[i].run s = some (rows i) ∧
      (∀ r o, ¬ writes i r o → (rows i).mem r o = s.mem r o) ∧
      (INTERLEAVED = Bool.false → ∀ mi ki, mi < BLOCK_M → ki < BLOCK_K / 2 →
        c.1 * BLOCK_M + mi < rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s c.2.1 → ki < rotary_dim / 2 →
        (rows i).mem OUT (rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s c.2.1 c.2.2 +
          ((c.1 * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim)) =
          Cell.mk .real (rtNonInterleavedOpaquePair M X COS SIN rotary_dim seqlen_ro stride_x_seqlen stride_x_headdim CONJUGATE s
            (rtXBase CU_SEQLENS stride_x_batch stride_x_seqlen stride_x_nheads IS_VARLEN s c.2.1 c.2.2)
            SEQLEN_OFFSETS.toNat (c.1 * BLOCK_M + mi) ki).1 ∧
        (rows i).mem OUT (rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s c.2.1 c.2.2 +
          ((c.1 * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim) + (rotary_dim / 2) * stride_out_headdim) =
          Cell.mk .real (rtNonInterleavedOpaquePair M X COS SIN rotary_dim seqlen_ro stride_x_seqlen stride_x_headdim CONJUGATE s
            (rtXBase CU_SEQLENS stride_x_batch stride_x_seqlen stride_x_nheads IS_VARLEN s c.2.1 c.2.2)
            SEQLEN_OFFSETS.toNat (c.1 * BLOCK_M + mi) ki).2) ∧
      (INTERLEAVED = Bool.true → ∀ mi ki, mi < BLOCK_M → ki < BLOCK_K →
        c.1 * BLOCK_M + mi < rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s c.2.1 → ki < rotary_dim →
        (rows i).mem OUT (rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s c.2.1 c.2.2 +
          ((c.1 * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim)) =
          Cell.mk .real (rtInterleavedOpaque M X COS SIN rotary_dim seqlen_ro stride_x_seqlen stride_x_headdim CONJUGATE s
            (rtXBase CU_SEQLENS stride_x_batch stride_x_seqlen stride_x_nheads IS_VARLEN s c.2.1 c.2.2)
            SEQLEN_OFFSETS.toNat (c.1 * BLOCK_M + mi) ki)) :=
    fun i => Classical.choose_spec (hper i).2
  let ordRun := OrdinaryRun.of_rows jobs writes s rows
    (fun i => (hrows_spec i).1) (fun i r o h => (hrows_spec i).2.1 r o h) hdisj
  refine ⟨fun i => (hper i).1, OrdinaryRun.merge writes s rows, ⟨ordRun⟩, ordRun.frame, ?_, ?_⟩
  · intro hni b h pm mi ki hb hh hpm hmi hki hm hk
    obtain ⟨idx, hidx_lt, hidx_eq⟩ := List.mem_iff_getElem.mp (mem_coords3D.mpr ⟨hpm, hb, hh⟩)
    let i : Fin jobs.length := ⟨idx, hlen.symm ▸ hidx_lt⟩
    have hact : pm * BLOCK_M < rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s b := Nat.lt_of_le_of_lt (Nat.le_add_right _ _) hm
    have hw1 : writes i OUT (rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s b h +
        ((pm * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim)) := by
      dsimp only [writes, rtGridWrites, rtProgramWrites]; rw [hidx_eq]; simp only [hni, Bool.not_false, ↓reduceIte]
      exact ⟨trivial, hact, mi, ki, hmi, hki, hm, hk, Or.inl rfl⟩
    have hw2 : writes i OUT (rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s b h +
        ((pm * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim) + (rotary_dim / 2) * stride_out_headdim) := by
      dsimp only [writes, rtGridWrites, rtProgramWrites]; rw [hidx_eq]; simp only [hni, Bool.not_false, ↓reduceIte]
      exact ⟨trivial, hact, mi, ki, hmi, hki, hm, hk, Or.inr rfl⟩
    have hrb := (hrows_spec i).2.2.1 hni mi ki hmi hki (by rw [hidx_eq]; exact hm) hk
    simp only [i, hidx_eq] at hrb
    exact ⟨(ordRun.readback i OUT _ hw1).trans hrb.1, (ordRun.readback i OUT _ hw2).trans hrb.2⟩
  · intro hi b h pm mi ki hb hh hpm hmi hki hm hk
    obtain ⟨idx, hidx_lt, hidx_eq⟩ := List.mem_iff_getElem.mp (mem_coords3D.mpr ⟨hpm, hb, hh⟩)
    let i : Fin jobs.length := ⟨idx, hlen.symm ▸ hidx_lt⟩
    have hact : pm * BLOCK_M < rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s b := Nat.lt_of_le_of_lt (Nat.le_add_right _ _) hm
    have hw : writes i OUT (rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s b h +
        ((pm * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim)) := by
      dsimp only [writes, rtGridWrites, rtProgramWrites]; rw [hidx_eq]; simp only [hi, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      exact ⟨trivial, hact, mi, ki, hmi, hki, hm, hk, rfl⟩
    have hrb := (hrows_spec i).2.2.2 hi mi ki hmi hki (by rw [hidx_eq]; exact hm) hk
    simp only [i, hidx_eq] at hrb
    exact (ordRun.readback i OUT _ hw).trans hrb

/-- **Row 9a concrete zero-binder witness (`rotary_transform` tensor-offset kernel):**
2×2×2 grid (`BLOCK_M = 2, BLOCK_K = 4, rotary_dim = 4, seqlen = 4`, non-varlen, non-interleaved). -/
theorem rotaryTransformTensor_witness :
    let initSt : State Unit := unitState (fun r _ => if r = "OFF" then .mk .int 0 else .mk .real ())
    let jobs := rtTensorJobs unitAlg Bool.false Bool.false "OUT" "X" "COS" "SIN" "CU" "OFF"
      4 2 4 4 4 32 8 4 1 32 8 4 1 4 2 Bool.false Bool.false Bool.false 2 2 2
    let writes := rtGridWrites "OUT" "CU" 4 4 32 8 4 1 4 2 Bool.false Bool.false initSt 2 2 2 (List.length_map _)
    (∀ i : Fin jobs.length, jobs[i].Safe (fun _ => 128) initSt) ∧
    ∃ final, Nonempty (OrdinaryRun jobs writes initSt final) ∧
      (∀ r o, (∀ i : Fin jobs.length, ¬ writes i r o) → final.mem r o = initSt.mem r o) := by
  let initSt : State Unit := unitState (fun r _ => if r = "OFF" then .mk .int 0 else .mk .real ())
  have h := rotaryTransformTensor_structural unitAlg (fun _ => 128) Bool.false Bool.false
    "OUT" "X" "COS" "SIN" "CU" "OFF" 4 2 4 4 4 32 8 4 1 32 8 4 1 4 2 Bool.false Bool.false Bool.false 2 2 2
    (by omega) (by omega) (by omega) (by omega) (by omega) (fun _ => by omega) initSt
    (fun _ => by omega) (fun h => absurd h (by decide)) (fun h => absurd h (by decide)) (fun h => absurd h (by decide))
    (fun _ _ => by dsimp only; omega) (fun _ _ => by simp [initSt, unitState, Cell.read])
    (fun _ _ _ _ _ _ _ hcs _ => by simp [initSt, unitState, Cell.read] at hcs ⊢; omega)
    (fun _ _ _ _ _ _ _ hcs _ => by simp [initSt, unitState, Cell.read] at hcs ⊢; omega)
    (fun _ _ _ _ _ _ _ _ _ hm _ => by simp [rtEffSeqlen, rtXBase] at hm ⊢; omega)
    (fun _ _ _ _ _ _ _ _ _ hm _ => by simp [rtEffSeqlen, rtOutBase] at hm ⊢; omega)
  exact ⟨h.1, let ⟨final, hrun, hfr, _, _⟩ := h.2; ⟨final, hrun, hfr⟩⟩

/-- **Row 9b concrete zero-binder witness (`rotary_transform` scalar-offset kernel):**
2×2×2 grid (`BLOCK_M = 2, BLOCK_K = 4, rotary_dim = 4, seqlen = 4`, interleaved, conjugate). -/
theorem rotaryTransformScalar_witness :
    let initSt : State Unit := unitState (fun _ _ => .mk .real ())
    let jobs := rtScalarJobs unitAlg Bool.false Bool.false "OUT" "X" "COS" "SIN" "CU" 0
      4 2 4 4 4 32 8 4 1 32 8 4 1 4 2 Bool.false Bool.true Bool.true 2 2 2
    let writes := rtGridWrites "OUT" "CU" 4 4 32 8 4 1 4 2 Bool.false Bool.true initSt 2 2 2 (List.length_map _)
    (∀ i : Fin jobs.length, jobs[i].Safe (fun _ => 128) initSt) ∧
    ∃ final, Nonempty (OrdinaryRun jobs writes initSt final) ∧
      (∀ r o, (∀ i : Fin jobs.length, ¬ writes i r o) → final.mem r o = initSt.mem r o) := by
  let initSt : State Unit := unitState (fun _ _ => .mk .real ())
  have h := rotaryTransformScalar_structural unitAlg (fun _ => 128) Bool.false Bool.false
    "OUT" "X" "COS" "SIN" "CU" 0 4 2 4 4 4 32 8 4 1 32 8 4 1 4 2 Bool.false Bool.true Bool.true 2 2 2
    (by omega) (by omega) (by omega) (by omega) (by omega) (fun _ => by omega) (by omega) initSt
    (fun _ => by omega) (fun h => absurd h (by decide)) (fun h => absurd h (by decide)) (fun h => absurd h (by decide))
    (fun _ _ _ _ _ hcs _ => by dsimp only at hcs ⊢; omega)
    (fun _ _ _ _ _ hcs _ => by dsimp only at hcs ⊢; omega)
    (fun _ _ _ _ _ _ _ _ _ hm _ => by simp [rtEffSeqlen, rtXBase] at hm ⊢; omega)
    (fun _ _ _ _ _ _ _ _ _ hm _ => by simp [rtEffSeqlen, rtOutBase] at hm ⊢; omega)
  exact ⟨h.1, let ⟨final, hrun, hfr, _, _⟩ := h.2; ⟨final, hrun, hfr⟩⟩

/-- 3D grid invocations for Row 10 (`rotary_transform_ops`: `RotaryTransformOps.Kernels.original`). -/
def rtOpsJobs {α : Type} [Inhabited α] (M : Algebra α)
    (cumulative64 offsets64 : Bool) (OUT X COS SIN CU_SEQLENS SEQLEN_OFFSETS : RegionName)
    (SEQLEN_OFFSETS_SCALAR seqlen : Int)
    (rotary_dim seqlen_ro stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
      stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M : Nat)
    (IS_SEQLEN_OFFSETS_TENSOR IS_VARLEN INTERLEAVED CONJUGATE : Bool) (nM nBatch nHeads : Nat) : List (Invocation α) :=
  (coords3D nM nBatch nHeads).map fun c =>
    mkInvocation M
      (VeriTile.Bench.Repairs.RotaryTransformOps.Kernels.original cumulative64 offsets64
        OUT X COS SIN CU_SEQLENS SEQLEN_OFFSETS SEQLEN_OFFSETS_SCALAR seqlen rotary_dim seqlen_ro
        stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
        stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M
        IS_SEQLEN_OFFSETS_TENSOR IS_VARLEN INTERLEAVED CONJUGATE)
      (fun a => if a = 0 then c.1 else if a = 1 then c.2.1 else if a = 2 then c.2.2 else 0)

/-- **Row 10 (`rotary_transform_ops`):** structural opaque-FP theorem directly on
`RotaryTransformOps.Kernels.original` across all metadata width, offset-mode, varlen, interleaved, and conjugate flags. -/
theorem rotaryTransformOps_structural {α : Type} [Inhabited α] (M : Algebra α)
    (bounds : RegionName → Nat)
    (cumulative64 offsets64 : Bool) (OUT X COS SIN CU_SEQLENS SEQLEN_OFFSETS : RegionName)
    (SEQLEN_OFFSETS_SCALAR seqlen : Int)
    (rotary_dim seqlen_ro stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
      stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M : Nat)
    (IS_SEQLEN_OFFSETS_TENSOR IS_VARLEN INTERLEAVED CONJUGATE : Bool) (nM nBatch nHeads : Nat)
    (hBM : 0 < BLOCK_M) (hnh : 0 < nHeads) (hod : 0 < stride_out_headdim)
    (hoh : rotary_dim * stride_out_headdim ≤ stride_out_nheads)
    (hos : nHeads * stride_out_nheads ≤ stride_out_seqlen)
    (hob : IS_VARLEN = Bool.false → seqlen.toNat * stride_out_seqlen ≤ stride_out_batch)
    (s : State α)
    (hSlNN : IS_VARLEN = Bool.false → 0 ≤ seqlen)
    (hCuB : IS_VARLEN = Bool.true → ∀ b, b ≤ nBatch → b < bounds CU_SEQLENS)
    (hCuNN : IS_VARLEN = Bool.true → ∀ b, b ≤ nBatch → 0 ≤ (s.mem CU_SEQLENS b).read .int)
    (hCuMono : IS_VARLEN = Bool.true → ∀ b, b < nBatch → (s.mem CU_SEQLENS b).read .int ≤ (s.mem CU_SEQLENS (b + 1)).read .int)
    (hOffBT : IS_SEQLEN_OFFSETS_TENSOR = Bool.true → ∀ b, b < nBatch → b < bounds SEQLEN_OFFSETS)
    (hOffNNT : IS_SEQLEN_OFFSETS_TENSOR = Bool.true → ∀ b, b < nBatch → 0 ≤ (s.mem SEQLEN_OFFSETS b).read .int)
    (hOffNNS : IS_SEQLEN_OFFSETS_TENSOR = Bool.false → 0 ≤ SEQLEN_OFFSETS_SCALAR)
    (hCosB : ∀ b pm mi k, b < nBatch → pm < nM → mi < BLOCK_M →
      let off := if IS_SEQLEN_OFFSETS_TENSOR then ((s.mem SEQLEN_OFFSETS b).read .int).toNat else SEQLEN_OFFSETS_SCALAR.toNat
      pm * BLOCK_M + mi + off < seqlen_ro → k < rotary_dim / 2 →
      (pm * BLOCK_M + mi + off) * (rotary_dim / 2) + k < bounds COS)
    (hSinB : ∀ b pm mi k, b < nBatch → pm < nM → mi < BLOCK_M →
      let off := if IS_SEQLEN_OFFSETS_TENSOR then ((s.mem SEQLEN_OFFSETS b).read .int).toNat else SEQLEN_OFFSETS_SCALAR.toNat
      pm * BLOCK_M + mi + off < seqlen_ro → k < rotary_dim / 2 →
      (pm * BLOCK_M + mi + off) * (rotary_dim / 2) + k < bounds SIN)
    (hXB : ∀ b h pm mi k, b < nBatch → h < nHeads → pm < nM → mi < BLOCK_M →
      pm * BLOCK_M + mi < rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s b → k < rotary_dim →
      rtXBase CU_SEQLENS stride_x_batch stride_x_seqlen stride_x_nheads IS_VARLEN s b h +
        ((pm * BLOCK_M + mi) * stride_x_seqlen + k * stride_x_headdim) < bounds X)
    (hOutB : ∀ b h pm mi k, b < nBatch → h < nHeads → pm < nM → mi < BLOCK_M →
      pm * BLOCK_M + mi < rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s b → k < rotary_dim →
      rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s b h +
        ((pm * BLOCK_M + mi) * stride_out_seqlen + k * stride_out_headdim) < bounds OUT)
    (hnb : 0 < nBatch) :
    let jobs := rtOpsJobs M cumulative64 offsets64 OUT X COS SIN CU_SEQLENS SEQLEN_OFFSETS
      SEQLEN_OFFSETS_SCALAR seqlen rotary_dim seqlen_ro stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
      stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M
      IS_SEQLEN_OFFSETS_TENSOR IS_VARLEN INTERLEAVED CONJUGATE nM nBatch nHeads
    let writes := rtGridWrites OUT CU_SEQLENS seqlen rotary_dim stride_out_batch stride_out_seqlen
      stride_out_nheads stride_out_headdim BLOCK_K BLOCK_M IS_VARLEN INTERLEAVED s nM nBatch nHeads (List.length_map _)
    (∀ i : Fin jobs.length, jobs[i].Safe bounds s) ∧
    ∃ final, Nonempty (OrdinaryRun jobs writes s final) ∧
      (∀ r o, (∀ i : Fin jobs.length, ¬ writes i r o) → final.mem r o = s.mem r o) ∧
      (INTERLEAVED = Bool.false → ∀ b h pm mi ki, b < nBatch → h < nHeads → pm < nM → mi < BLOCK_M → ki < BLOCK_K / 2 →
        pm * BLOCK_M + mi < rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s b → ki < rotary_dim / 2 →
        let off := if IS_SEQLEN_OFFSETS_TENSOR then ((s.mem SEQLEN_OFFSETS b).read .int).toNat else SEQLEN_OFFSETS_SCALAR.toNat
        final.mem OUT (rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s b h +
          ((pm * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim)) =
          Cell.mk .real (rtNonInterleavedOpaquePair M X COS SIN rotary_dim seqlen_ro stride_x_seqlen stride_x_headdim CONJUGATE s
            (rtXBase CU_SEQLENS stride_x_batch stride_x_seqlen stride_x_nheads IS_VARLEN s b h) off (pm * BLOCK_M + mi) ki).1 ∧
        final.mem OUT (rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s b h +
          ((pm * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim) + (rotary_dim / 2) * stride_out_headdim) =
          Cell.mk .real (rtNonInterleavedOpaquePair M X COS SIN rotary_dim seqlen_ro stride_x_seqlen stride_x_headdim CONJUGATE s
            (rtXBase CU_SEQLENS stride_x_batch stride_x_seqlen stride_x_nheads IS_VARLEN s b h) off (pm * BLOCK_M + mi) ki).2) ∧
      (INTERLEAVED = Bool.true → ∀ b h pm mi ki, b < nBatch → h < nHeads → pm < nM → mi < BLOCK_M → ki < BLOCK_K →
        pm * BLOCK_M + mi < rtEffSeqlen CU_SEQLENS seqlen IS_VARLEN s b → ki < rotary_dim →
        let off := if IS_SEQLEN_OFFSETS_TENSOR then ((s.mem SEQLEN_OFFSETS b).read .int).toNat else SEQLEN_OFFSETS_SCALAR.toNat
        final.mem OUT (rtOutBase CU_SEQLENS stride_out_batch stride_out_seqlen stride_out_nheads IS_VARLEN s b h +
          ((pm * BLOCK_M + mi) * stride_out_seqlen + ki * stride_out_headdim)) =
          Cell.mk .real (rtInterleavedOpaque M X COS SIN rotary_dim seqlen_ro stride_x_seqlen stride_x_headdim CONJUGATE s
            (rtXBase CU_SEQLENS stride_x_batch stride_x_seqlen stride_x_nheads IS_VARLEN s b h) off (pm * BLOCK_M + mi) ki)) := by
  cases IS_SEQLEN_OFFSETS_TENSOR
  · simp only [Bool.false_eq_true, ↓reduceIte] at hCosB hSinB ⊢
    cases cumulative64 <;> cases offsets64 <;>
      exact rotaryTransformScalar_structural M bounds Bool.false Bool.false OUT X COS SIN CU_SEQLENS
        SEQLEN_OFFSETS_SCALAR seqlen 0 rotary_dim seqlen_ro 0 stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
        stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M IS_VARLEN INTERLEAVED CONJUGATE nM nBatch nHeads
        hBM hnh hod hoh hos hob (hOffNNS rfl) s hSlNN hCuB hCuNN hCuMono
        (fun pm mi k hpm hmi hcs hk => hCosB 0 pm mi k hnb hpm hmi hcs hk)
        (fun pm mi k hpm hmi hcs hk => hSinB 0 pm mi k hnb hpm hmi hcs hk) hXB hOutB
  · simp only [↓reduceIte] at hCosB hSinB ⊢
    cases cumulative64 <;> cases offsets64 <;>
      exact rotaryTransformTensor_structural M bounds Bool.false Bool.false OUT X COS SIN CU_SEQLENS SEQLEN_OFFSETS
        seqlen 0 rotary_dim seqlen_ro 0 stride_out_batch stride_out_seqlen stride_out_nheads stride_out_headdim
        stride_x_batch stride_x_seqlen stride_x_nheads stride_x_headdim BLOCK_K BLOCK_M IS_VARLEN INTERLEAVED CONJUGATE nM nBatch nHeads
        hBM hnh hod hoh hos hob s hSlNN hCuB hCuNN hCuMono (hOffBT rfl) (hOffNNT rfl) hCosB hSinB hXB hOutB

/-- **Row 10 concrete zero-binder witness (`rotary_transform_ops`):**
2×2×2 grid (`cumulative64 = true, offsets64 = true`, varlen-false, tensor-offsets, interleaved). -/
theorem rotaryTransformOps_witness :
    let initSt : State Unit := unitState (fun r _ => if r = "OFF" then .mk .int 0 else .mk .real ())
    let jobs := rtOpsJobs unitAlg Bool.true Bool.true "OUT" "X" "COS" "SIN" "CU" "OFF" 0 4
      4 4 32 8 4 1 32 8 4 1 4 2 Bool.true Bool.false Bool.true Bool.false 2 2 2
    let writes := rtGridWrites "OUT" "CU" 4 4 32 8 4 1 4 2 Bool.false Bool.true initSt 2 2 2 (List.length_map _)
    (∀ i : Fin jobs.length, jobs[i].Safe (fun _ => 128) initSt) ∧
    ∃ final, Nonempty (OrdinaryRun jobs writes initSt final) ∧
      (∀ r o, (∀ i : Fin jobs.length, ¬ writes i r o) → final.mem r o = initSt.mem r o) := by
  let initSt : State Unit := unitState (fun r _ => if r = "OFF" then .mk .int 0 else .mk .real ())
  have h := rotaryTransformOps_structural unitAlg (fun _ => 128) Bool.true Bool.true
    "OUT" "X" "COS" "SIN" "CU" "OFF" 0 4 4 4 32 8 4 1 32 8 4 1 4 2 Bool.true Bool.false Bool.true Bool.false 2 2 2
    (by omega) (by omega) (by omega) (by omega) (by omega) (fun _ => by omega) initSt
    (fun _ => by omega) (fun h => absurd h (by decide)) (fun h => absurd h (by decide)) (fun h => absurd h (by decide))
    (fun _ _ _ => by dsimp only; omega) (fun _ _ _ => by simp [initSt, unitState, Cell.read]) (fun h => absurd h (by decide))
    (fun _ _ _ _ _ _ _ hcs _ => by simp [initSt, unitState, Cell.read] at hcs ⊢; omega)
    (fun _ _ _ _ _ _ _ hcs _ => by simp [initSt, unitState, Cell.read] at hcs ⊢; omega)
    (fun _ _ _ _ _ _ _ _ _ hm _ => by simp [rtEffSeqlen, rtXBase] at hm ⊢; omega)
    (fun _ _ _ _ _ _ _ _ _ hm _ => by simp [rtEffSeqlen, rtOutBase] at hm ⊢; omega)
    (by omega)
  exact ⟨h.1, let ⟨final, hrun, hfr, _, _⟩ := h.2; ⟨final, hrun, hfr⟩⟩

/-! ## Section 11: Axiom and Trust-Assumption Audits -/

#axiomsClean fastRopeEmbedding_structural
#axiomsClean fastRopeEmbedding_witness
#axiomsClean ropeEmbedding_structural
#axiomsClean ropeEmbedding_witness
#axiomsClean ropeBackwardTransform_structural
#axiomsClean ropeBackwardTransform_witness
#axiomsClean ropeTransform_structural
#axiomsClean ropeTransform_witness
#axiomsClean rotaryEmb_structural
#axiomsClean rotaryEmb_witness
#axiomsClean rotaryNopadUncached_structural
#axiomsClean rotaryNopadUncached_witness
#axiomsClean rotaryNopadCached_structural
#axiomsClean rotaryNopadCached_witness
#axiomsClean fusedRope_structural
#axiomsClean fusedRope_witness
#axiomsClean rbeTritonTransform_structural
#axiomsClean rbeTritonTransform_witness
#axiomsClean rotaryTransformTensor_structural
#axiomsClean rotaryTransformTensor_witness
#axiomsClean rotaryTransformScalar_structural
#axiomsClean rotaryTransformScalar_witness
#axiomsClean rotaryTransformOps_structural
#axiomsClean rotaryTransformOps_witness

/--
info: Trust assumptions used by fastRopeEmbedding_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions fastRopeEmbedding_structural

/--
info: Trust assumptions used by fastRopeEmbedding_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions fastRopeEmbedding_witness

/--
info: Trust assumptions used by ropeEmbedding_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions ropeEmbedding_structural

/--
info: Trust assumptions used by ropeEmbedding_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions ropeEmbedding_witness

/--
info: Trust assumptions used by ropeBackwardTransform_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions ropeBackwardTransform_structural

/--
info: Trust assumptions used by ropeBackwardTransform_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions ropeBackwardTransform_witness

/--
info: Trust assumptions used by ropeTransform_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions ropeTransform_structural

/--
info: Trust assumptions used by ropeTransform_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions ropeTransform_witness

/--
info: Trust assumptions used by rotaryEmb_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions rotaryEmb_structural

/--
info: Trust assumptions used by rotaryEmb_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions rotaryEmb_witness

/--
info: Trust assumptions used by rotaryNopadUncached_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions rotaryNopadUncached_structural

/--
info: Trust assumptions used by rotaryNopadUncached_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions rotaryNopadUncached_witness

/--
info: Trust assumptions used by rotaryNopadCached_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions rotaryNopadCached_structural

/--
info: Trust assumptions used by rotaryNopadCached_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions rotaryNopadCached_witness

/--
info: Trust assumptions used by fusedRope_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions fusedRope_structural

/--
info: Trust assumptions used by fusedRope_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions fusedRope_witness

/--
info: Trust assumptions used by rbeTritonTransform_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions rbeTritonTransform_structural

/--
info: Trust assumptions used by rbeTritonTransform_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions rbeTritonTransform_witness

/--
info: Trust assumptions used by rotaryTransformTensor_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions rotaryTransformTensor_structural

/--
info: Trust assumptions used by rotaryTransformTensor_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions rotaryTransformTensor_witness

/--
info: Trust assumptions used by rotaryTransformScalar_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions rotaryTransformScalar_structural

/--
info: Trust assumptions used by rotaryTransformScalar_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions rotaryTransformScalar_witness

/--
info: Trust assumptions used by rotaryTransformOps_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions rotaryTransformOps_structural

/--
info: Trust assumptions used by rotaryTransformOps_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions rotaryTransformOps_witness

end
end VeriTile.Bench.Equiv.Examples.StructuralRope1
