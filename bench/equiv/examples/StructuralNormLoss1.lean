import VeriTile.Triton
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.tritonbench_g.rmsnorm_fused.Kernels
import bench.tritonbench_g.rmsnorm_fused_llama.Kernels
import bench.tritonbench_g.rmsnorm_implementation.Kernels
import bench.tritonbench_g.l2_norm_triton1.Kernels
import bench.tritonbench_g.l2_norm_triton2.Kernels
import bench.tritonbench_g.l2_norm_bwd.Kernels
import bench.tritonbench_g.cross_entropy1.Kernels
import bench.tritonbench_g.cross_entropy2.Kernels
import bench.tritonbench_g.cross_entropy_ops.Kernels
import bench.tritonbench_g.fast_ce_loss.Kernels

/-! # Structural RMSNorm, L2-Norm, and Cross-Entropy Triton Proofs (Batch 3)

Purely structural proofs with opaque floating-point payloads for 10 supplemental
Triton rows (`rmsnorm_fused`, `rmsnorm_fused_llama`, `rmsnorm_implementation`,
`l2_norm_triton1`, `l2_norm_triton2`, `l2_norm_bwd`, `cross_entropy1`,
`cross_entropy2`, `cross_entropy_ops`, `fast_ce_loss`).

For every row we prove directly on the quoted `ComputeKernel`:
1. Exact algorithm projection (`ck.toAlgorithm? = Except.ok ck.toAlgKernel`),
2. Pairwise cross-program write-disjointness (`Kernel.GridWritesDisjoint`),
3. Existence of an ordinary whole-grid launch (`Kernel.GridLaunchedOrdinary`),
4. Exterior masked/in-bounds write-frame preservation (`F.mem r o = s.mem r o`
   for every cell outside the active output footprint),
5. Read-domain locality (`Kernel.TraceSafe`, per-program `exec_agreeOn`, and
   whole-grid merged agreement across states agreeing on `bounds.Window`).

Zero floating-point arithmetic value, rounding, NaN, or tie claims are made.
-/

namespace VeriTile.Bench.Equiv.Examples.StructuralNormLoss1

open VeriTile.Triton

section Helpers

attribute [local simp] ComputeKernel.toAlgKernel ComputeKernel.toAlgorithm?
  ComputeStmt.listToAlgorithm? ComputeStmt.toAlgorithm? ComputeExpr.toAlgorithm?
  ComputeOp.toAlgorithm? ComputeDType.eraseDType Except.bind bind
  ComputeKernel.withScalarArguments ScalarArgument.statement
  ScalarArgument.fp32 ScalarArgument.integer ComputeKernel.inputs ComputeKernel.outputs
  ComputeKernel.surfaceBody

/-! ### 1D and 2D grid indexing helpers -/

/-- One-dimensional Triton launch grid with `G` programs along axis 0. -/
def grid1D (G : Nat) : Grid := ⟨[G]⟩

/-- Program index along axis 0 of a 1D launch grid. -/
def pid0 {G : Nat} (idx : GridIndex (grid1D G)) : Fin G :=
  idx ⟨0, Nat.lt_succ_self 0⟩

private theorem pid0_injective {G : Nat} {i₁ i₂ : GridIndex (grid1D G)}
    (h : pid0 i₁ = pid0 i₂) : i₁ = i₂ := by
  funext ax
  have hax : ax = ⟨0, Nat.lt_succ_self 0⟩ := by
    apply Fin.ext
    have hlt := ax.isLt
    change ax.val < 1 at hlt
    change ax.val = 0
    omega
  subst hax
  exact h

private theorem withGridIndex_pids_zero {G : Nat} (s : BlockState)
    (idx : GridIndex (grid1D G)) :
    (s.withGridIndex idx).pids 0 = (pid0 idx).val := by
  simpa [pid0] using BlockState.withGridIndex_pids_in_rank s idx ⟨0, Nat.lt_succ_self 0⟩

/-- Two-dimensional Triton launch grid with `G0` programs on axis 0 and `G1` on axis 1. -/
def grid2D (G0 G1 : Nat) : Grid := ⟨[G0, G1]⟩

/-- Program index along axis 0 of a 2D launch grid. -/
def pid2D0 {G0 G1 : Nat} (idx : GridIndex (grid2D G0 G1)) : Fin G0 :=
  idx ⟨0, Nat.zero_lt_succ 1⟩

/-- Program index along axis 1 of a 2D launch grid. -/
def pid2D1 {G0 G1 : Nat} (idx : GridIndex (grid2D G0 G1)) : Fin G1 :=
  idx ⟨1, Nat.lt_succ_self 1⟩

private theorem pid2D_injective {G0 G1 : Nat} {i₁ i₂ : GridIndex (grid2D G0 G1)}
    (h0 : pid2D0 i₁ = pid2D0 i₂) (h1 : pid2D1 i₁ = pid2D1 i₂) : i₁ = i₂ := by
  funext ax
  have hlt := ax.isLt
  change ax.val < 2 at hlt
  match ax with
  | ⟨0, _⟩ => exact h0
  | ⟨1, _⟩ => exact h1

private theorem withGridIndex_pids2D_zero {G0 G1 : Nat} (s : BlockState)
    (idx : GridIndex (grid2D G0 G1)) :
    (s.withGridIndex idx).pids 0 = (pid2D0 idx).val := by
  simpa [pid2D0] using BlockState.withGridIndex_pids_in_rank s idx ⟨0, Nat.zero_lt_succ 1⟩

private theorem withGridIndex_pids2D_one {G0 G1 : Nat} (s : BlockState)
    (idx : GridIndex (grid2D G0 G1)) :
    (s.withGridIndex idx).pids 1 = (pid2D1 idx).val := by
  simpa [pid2D1] using BlockState.withGridIndex_pids_in_rank s idx ⟨1, Nat.lt_succ_self 1⟩

/-! ### Typed-store fold helpers -/

private theorem writeMemTyped_mem_other (s : BlockState) (d : TileDType)
    (r : RegionName) (o : Nat) (v : TileCarrier d) (r' : RegionName) (o' : Nat)
    (hne : ¬ (r' = r ∧ o' = o)) :
    (s.writeMemTyped d r o v).mem r' o' = s.mem r' o' := by
  cases d <;> simp [BlockState.writeMemTyped, BlockState.writeMemAs, hne]

private theorem foldl_writeMemTyped_preserve {α : Type} (l : List α)
    (P : α → Prop) [DecidablePred P] (d : TileDType)
    (r : RegionName) (f : α → Nat) (v : α → TileCarrier d)
    (r' : RegionName) (o : Nat)
    (h : ∀ i ∈ l, P i → ¬ (r' = r ∧ o = f i)) (s : BlockState) :
    (l.foldl (fun acc i => if P i then acc.writeMemTyped d r (f i) (v i) else acc) s).mem r' o =
      s.mem r' o := by
  induction l generalizing s with
  | nil => rfl
  | cons a rest ih =>
    rw [List.foldl_cons, ih (fun i hi => h i (List.mem_cons_of_mem a hi))]
    by_cases hP : P a
    · rw [if_pos hP, writeMemTyped_mem_other _ _ _ _ _ _ _ (h a List.mem_cons_self hP)]
    · rw [if_neg hP]

private theorem foldl_writeMemTyped_regs {α : Type} (l : List α)
    (P : α → Prop) [DecidablePred P] (d : TileDType)
    (r : RegionName) (f : α → Nat) (v : α → TileCarrier d)
    (dt : TileDType) (sh : TileShape) (name : RegName) (s : BlockState) :
    (l.foldl (fun acc i => if P i then acc.writeMemTyped d r (f i) (v i) else acc) s).regs dt sh name =
      s.regs dt sh name := by
  induction l generalizing s with
  | nil => rfl
  | cons a rest ih =>
    rw [List.foldl_cons, ih]
    by_cases hP : P a
    · rw [if_pos hP, BlockState.writeMemTyped_regs]
    · rw [if_neg hP]

private theorem writeMem_mem_other (s : BlockState) (r : RegionName) (o : Nat) (v : ℝ)
    (r' : RegionName) (o' : Nat) (hne : ¬ (r' = r ∧ o' = o)) :
    (s.writeMem r o v).mem r' o' = s.mem r' o' := by
  simp [BlockState.writeMem, hne]

@[local simp ↓] private theorem writeMem_regs_pre (s : BlockState) (r : RegionName) (o : Nat) (v : ℝ)
    (dt : TileDType) (sh : TileShape) (nm : RegName) :
    (s.writeMem r o v).regs dt sh nm = s.regs dt sh nm := rfl

@[local simp ↓] private theorem setReg_mem_pre (s : BlockState) (nm : RegName)
    (d : TileDType) (sh : TileShape) (v : Tile d sh) :
    (s.setReg nm d sh v).mem = s.mem := rfl

@[local simp ↓] private theorem setReg_regs_same_pre (s : BlockState) (nm : RegName)
    (d : TileDType) (sh : TileShape) (v : Tile d sh) :
    (s.setReg nm d sh v).regs d sh nm = some v :=
  BlockState.setReg_same s nm d sh v

@[local simp ↓] private theorem setReg_regs_other_nm_pre (s : BlockState) (nm nm' : RegName)
    (d d' : TileDType) (sh sh' : TileShape) (v : Tile d sh)
    (hne : nm' ≠ nm) :
    (s.setReg nm d sh v).regs d' sh' nm' = s.regs d' sh' nm' := by
  simp [BlockState.setReg, hne]

private theorem int_natCast_mul_toNat (a b : Nat) : ((a : Int) * (b : Int)).toNat = a * b := by
  rw [← Int.natCast_mul, Int.toNat_natCast]

private theorem int_natCast_add_toNat (a b : Nat) : ((a : Int) + (b : Int)).toNat = a + b := by
  rw [← Int.natCast_add, Int.toNat_natCast]

private theorem int_natCast_add_mul_toNat (a b c : Nat) :
    ((a : Int) + (b : Int) * (c : Int)).toNat = a + b * c := by
  rw [← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast]

private theorem int_natCast_mul_add_toNat (a b c : Nat) :
    ((a : Int) * (b : Int) + (c : Int)).toNat = a * b + c := by
  rw [← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast]

private theorem int_natCast_add_mul_add_toNat (a b c d : Nat) :
    ((a : Int) + (b : Int) * (c : Int) + (d : Int)).toNat = a + b * c + d := by
  rw [← Int.natCast_mul, ← Int.natCast_add, ← Int.natCast_add, Int.toNat_natCast]

private theorem int_natCast_mul_add_lt {a b c d : Nat}
    (h : (a : Int) * (b : Int) + (c : Int) < (d : Int)) : a * b + c < d := by
  rw [← Int.natCast_mul, ← Int.natCast_add] at h
  exact Int.ofNat_lt.mp h

private theorem evalOp_castFloat_eq {sh : TileShape} (src dst : FloatDType)
    (a : Op src.toTileDType sh) (s : BlockState) :
    evalOp (Op.castFloat src dst a) s =
      (evalOp a s).bind fun va => some ⟨fun i => src.cast dst (va.data i)⟩ := by
  conv_lhs => rw [evalOp.eq_def]
  rfl

private theorem safeAt_castFloat_eq {sh : TileShape} (bounds : RegionBounds) (s : BlockState)
    (src dst : FloatDType) (a : Op src.toTileDType sh) :
    (Op.castFloat src dst a).SafeAt bounds s = a.SafeAt bounds s := by
  conv_lhs => rw [Op.SafeAt.eq_def]

private theorem evalOp_castFloat_real {sh : TileShape} (a : Op .real sh) (s : BlockState) :
    @evalOp .real sh (Op.castFloat .real .real a) s =
      (evalOp a s).bind fun va => some ⟨fun i => FloatDType.cast .real .real (va.data i)⟩ :=
  evalOp_castFloat_eq .real .real a s

private theorem safeAt_castFloat_real {sh : TileShape} (bounds : RegionBounds) (s : BlockState)
    (a : Op .real sh) :
    @Op.SafeAt .real sh bounds s (Op.castFloat .real .real a) = a.SafeAt bounds s :=
  safeAt_castFloat_eq bounds s .real .real a

private theorem evalOp_castFloat_real_fp16 {sh : TileShape} (a : Op .real sh) (s : BlockState) :
    @evalOp .fp16 sh (Op.castFloat .real .fp16 a) s =
      (evalOp a s).bind fun va => some ⟨fun i => FloatDType.cast .real .fp16 (va.data i)⟩ :=
  evalOp_castFloat_eq .real .fp16 a s

private theorem safeAt_castFloat_real_fp16 {sh : TileShape} (bounds : RegionBounds) (s : BlockState)
    (a : Op .real sh) :
    @Op.SafeAt .fp16 sh bounds s (Op.castFloat .real .fp16 a) = a.SafeAt bounds s :=
  safeAt_castFloat_eq bounds s .real .fp16 a

private theorem evalOp_castFloat_fp16_real {sh : TileShape} (a : Op .fp16 sh) (s : BlockState) :
    @evalOp .real sh (Op.castFloat .fp16 .real a) s =
      (evalOp a s).bind fun va => some ⟨fun i => FloatDType.cast .fp16 .real (va.data i)⟩ :=
  evalOp_castFloat_eq .fp16 .real a s

private theorem safeAt_castFloat_fp16_real {sh : TileShape} (bounds : RegionBounds) (s : BlockState)
    (a : Op .fp16 sh) :
    @Op.SafeAt .real sh bounds s (Op.castFloat .fp16 .real a) = a.SafeAt bounds s :=
  safeAt_castFloat_eq bounds s .fp16 .real a

private theorem evalOp_reduceSum_eq {sh : TileShape} (ax : Fin sh.length) (keep : Bool)
    (a : Op .real sh) (s : BlockState) :
    evalOp (Op.reduceSum ax keep a) s =
      (evalOp a s).bind fun va => some (Tile.reduceSum ax keep va) := by
  conv_lhs => rw [evalOp.eq_def]
  rfl

private theorem safeAt_reduceSum_eq {sh : TileShape} (ax : Fin sh.length) (keep : Bool)
    (bounds : RegionBounds) (s : BlockState) (a : Op .real sh) :
    (Op.reduceSum ax keep a).SafeAt bounds s = a.SafeAt bounds s := by
  conv_lhs => rw [Op.SafeAt.eq_def]

private theorem evalOp_reduceSum_1d {B : Nat} (h : 0 < [B].length)
    (a : Op .real [B]) (s : BlockState) :
    @evalOp .real [] (Op.reduceSum (shape := [B]) ⟨0, h⟩ Bool.false a) s =
      (evalOp a s).bind fun va =>
        some (⟨fun _ => (Tile.reduceSumDrop (shape := [B]) ⟨0, h⟩ va).data PUnit.unit⟩ : Tile .real []) := by
  conv_lhs => rw [evalOp.eq_def]
  dsimp only
  cases evalOp a s with
  | none => rfl
  | some va =>
    simp only [bind, Option.bind, Tile.reduceSum]
    cases hEq : Tile.reduceSumDrop (shape := [B]) ⟨0, h⟩ va
    rfl

private theorem evalOp_reduceSum_1d_zero {B : Nat}
    (a : Op .real [B]) (s : BlockState) :
    @evalOp .real [] (Op.reduceSum (shape := [B]) (0 : Fin 1) Bool.false a) s =
      (evalOp a s).bind fun va =>
        some (⟨fun _ => (Tile.reduceSumDrop (shape := [B]) (0 : Fin 1) va).data PUnit.unit⟩ : Tile .real []) := by
  conv_lhs => rw [evalOp.eq_def]
  dsimp only
  cases evalOp a s with
  | none => rfl
  | some va =>
    simp only [bind, Option.bind, Tile.reduceSum]
    cases hEq : Tile.reduceSumDrop (shape := [B]) (0 : Fin 1) va
    rfl

private theorem safeAt_reduceSum_1d {B : Nat} (h : 0 < [B].length) (bounds : RegionBounds)
    (s : BlockState) (a : Op .real [B]) :
    @Op.SafeAt .real [] bounds s (Op.reduceSum (shape := [B]) ⟨0, h⟩ Bool.false a) =
      a.SafeAt bounds s :=
  safeAt_reduceSum_eq (sh := [B]) ⟨0, h⟩ Bool.false bounds s a

private theorem safeAt_reduceSum_1d_zero {B : Nat} (bounds : RegionBounds)
    (s : BlockState) (a : Op .real [B]) :
    @Op.SafeAt .real [] bounds s (Op.reduceSum (shape := [B]) (0 : Fin 1) Bool.false a) =
      a.SafeAt bounds s := by
  conv_lhs => rw [Op.SafeAt.eq_def]

private theorem evalOp_reduceMax_1d_zero {B : Nat} (hB : 0 < B)
    (a : Op .real [B]) (s : BlockState) {va : Tile .real [B]} (ha : evalOp a s = some va) :
    ∃ v, @evalOp .real [] (Op.reduceMax (shape := [B]) (0 : Fin 1) Bool.false a) s = some v := by
  have hdim : 0 < TileShape.axisDim [B] (0 : Fin 1) := hB
  refine ⟨⟨fun outIdx =>
    (Finset.univ : Finset (Fin (TileShape.axisDim [B] (0 : Fin 1)))).sup'
      ⟨⟨0, hdim⟩, Finset.mem_univ _⟩
      (fun k => va.data (TileShape.insertAxisIndex [B] (0 : Fin 1) outIdx k))⟩, ?_⟩
  conv_lhs => rw [evalOp.eq_def]
  dsimp only
  rw [ha]
  simp only [bind, Option.bind, Tile.reduceMax, Tile.reduceMaxDrop]
  rw [dif_pos hdim]
  rfl

private theorem safeAt_reduceMax_eq {sh : TileShape} (ax : Fin sh.length) (keep : Bool)
    (bounds : RegionBounds) (s : BlockState) (a : Op .real sh) :
    (Op.reduceMax ax keep a).SafeAt bounds s = a.SafeAt bounds s := by
  conv_lhs => rw [Op.SafeAt.eq_def]

private theorem safeAt_reduceMax_1d {B : Nat} (h : 0 < [B].length) (bounds : RegionBounds)
    (s : BlockState) (a : Op .real [B]) :
    @Op.SafeAt .real [] bounds s (Op.reduceMax (shape := [B]) ⟨0, h⟩ Bool.false a) =
      a.SafeAt bounds s :=
  safeAt_reduceMax_eq (sh := [B]) ⟨0, h⟩ Bool.false bounds s a

private theorem safeAt_reduceMax_1d_zero {B : Nat} (bounds : RegionBounds)
    (s : BlockState) (a : Op .real [B]) :
    @Op.SafeAt .real [] bounds s (Op.reduceMax (shape := [B]) (0 : Fin 1) Bool.false a) =
      a.SafeAt bounds s := by
  conv_lhs => rw [Op.SafeAt.eq_def]

attribute [local simp] evalOp_castFloat_eq safeAt_castFloat_eq
  evalOp_castFloat_real safeAt_castFloat_real
  evalOp_castFloat_real_fp16 safeAt_castFloat_real_fp16
  evalOp_castFloat_fp16_real safeAt_castFloat_fp16_real
  evalOp_reduceSum_eq safeAt_reduceSum_eq
  evalOp_reduceSum_1d evalOp_reduceSum_1d_zero
  safeAt_reduceSum_1d safeAt_reduceSum_1d_zero
  safeAt_reduceMax_eq safeAt_reduceMax_1d safeAt_reduceMax_1d_zero
  int_natCast_mul_toNat int_natCast_add_toNat
  int_natCast_add_mul_toNat int_natCast_mul_add_toNat int_natCast_add_mul_add_toNat Tile.ptrAdd
  memAccessActiveAddressSafe Op.PointerAddressesSafeOn Op.MemorySafe

/-! ### Generic per-program read-domain locality and `StepFull` combinators -/

private theorem agreeOn_mono {P Q : RegionName → Nat → Prop} {s₁ s₂ : BlockState}
    (hPQ : ∀ r o, P r o → Q r o) (h : s₁.AgreeOn Q s₂) : s₁.AgreeOn P s₂ :=
  ⟨fun r o hp => h.1 r o (hPQ r o hp), h.2.1, h.2.2.1, h.2.2.2.1, h.2.2.2.2⟩

private theorem writeMemTyped_mem_same (s₁ s₂ : BlockState) (d : TileDType)
    (r : RegionName) (o : Nat) (v : TileCarrier d) :
    (s₁.writeMemTyped d r o v).mem r o = (s₂.writeMemTyped d r o v).mem r o := by
  cases d <;> simp [BlockState.writeMemTyped, BlockState.writeMemAs]

private theorem foldl_writeMemTyped_mem_congr {α : Type} (d : TileDType)
    (rFn : α → RegionName) (oFn : α → Nat) (vFn : α → TileCarrier d) (act : α → Bool)
    (r : RegionName) (o : Nat) :
    ∀ (l : List α) (s₁ s₂ : BlockState), s₁.mem r o = s₂.mem r o →
      (l.foldl (fun acc i => if act i then acc.writeMemTyped d (rFn i) (oFn i) (vFn i) else acc) s₁).mem r o =
      (l.foldl (fun acc i => if act i then acc.writeMemTyped d (rFn i) (oFn i) (vFn i) else acc) s₂).mem r o
  | [], _, _, h => h
  | a :: rest, s₁, s₂, h => by
    rw [List.foldl_cons, List.foldl_cons]
    by_cases ha : act a = Bool.true
    · rw [if_pos ha, if_pos ha]
      exact foldl_writeMemTyped_mem_congr d rFn oFn vFn act r o rest _ _
        (BlockState.writeMemTyped_mem_congr d (rFn a) (oFn a) (vFn a) h)
    · rw [if_neg ha, if_neg ha]
      exact foldl_writeMemTyped_mem_congr d rFn oFn vFn act r o rest _ _ h

private theorem foldl_writeMemTyped_hit_eq {α : Type} (d : TileDType)
    (rFn : α → RegionName) (oFn : α → Nat) (vFn : α → TileCarrier d) (act : α → Bool)
    (r : RegionName) (o : Nat) :
    ∀ (l : List α) (s₁ s₂ : BlockState),
      (∃ i ∈ l, act i = Bool.true ∧ rFn i = r ∧ oFn i = o) →
      (l.foldl (fun acc i => if act i then acc.writeMemTyped d (rFn i) (oFn i) (vFn i) else acc) s₁).mem r o =
      (l.foldl (fun acc i => if act i then acc.writeMemTyped d (rFn i) (oFn i) (vFn i) else acc) s₂).mem r o
  | [], _, _, ⟨_, hi, _⟩ => nomatch hi
  | a :: rest, s₁, s₂, ⟨i, hi, hact, hr, ho⟩ => by
    rw [List.foldl_cons, List.foldl_cons]
    rcases List.mem_cons.mp hi with rfl | hrest
    · rw [if_pos hact, if_pos hact, hr, ho]
      exact foldl_writeMemTyped_mem_congr d rFn oFn vFn act r o rest _ _
        (writeMemTyped_mem_same s₁ s₂ d r o (vFn i))
    · by_cases ha : act a = Bool.true
      · rw [if_pos ha, if_pos ha]
        exact foldl_writeMemTyped_hit_eq d rFn oFn vFn act r o rest _ _ ⟨i, hrest, hact, hr, ho⟩
      · rw [if_neg ha, if_neg ha]
        exact foldl_writeMemTyped_hit_eq d rFn oFn vFn act r o rest _ _ ⟨i, hrest, hact, hr, ho⟩

private theorem foldl_writeMemTyped_agreeOn_hit {α : Type} (d : TileDType)
    (rFn : α → RegionName) (oFn : α → Nat) (vFn : α → TileCarrier d) (act : α → Bool)
    (P W : RegionName → Nat → Prop) (l : List α) (s₁ s₂ : BlockState)
    (hAg : s₁.AgreeOn P s₂)
    (hW : ∀ r o, W r o → ∃ i ∈ l, act i = Bool.true ∧ rFn i = r ∧ oFn i = o) :
    (l.foldl (fun acc i => if act i then acc.writeMemTyped d (rFn i) (oFn i) (vFn i) else acc) s₁).AgreeOn
      (fun r o => P r o ∨ W r o)
      (l.foldl (fun acc i => if act i then acc.writeMemTyped d (rFn i) (oFn i) (vFn i) else acc) s₂) := by
  have hP := foldl_writeMemTyped_agreeOn d rFn oFn vFn act P l s₁ s₂ hAg
  refine ⟨fun r o hPW => ?_, hP.regs, hP.pids, hP.undef, hP.numPids⟩
  rcases hPW with hp | hw
  · exact hP.mem hp
  · exact foldl_writeMemTyped_hit_eq d rFn oFn vFn act r o l s₁ s₂ (hW r o hw)

/-- Expression `e` evaluates identically on any state agreeing with `s` on memory domain `R`
(and all non-memory state components). -/
private def opReadsOnly (R : RegionName → Nat → Prop) {d : TileDType} {sh : TileShape}
    (e : Op d sh) (s : BlockState) : Prop :=
  ∀ s', s.AgreeOn R s' → evalOp e s' = evalOp e s

private theorem readsOnly_of_safeAt_zero {R : RegionName → Nat → Prop}
    {d : TileDType} {sh : TileShape} {e : Op d sh} {s : BlockState}
    (hs : e.SafeAt (fun _ => 0) s) :
    opReadsOnly R e s :=
  fun s' hAg =>
    (evalOp_agreeOn (fun _ => 0) e s s'
      ⟨fun _ _ h => absurd h (Nat.not_lt_zero _), hAg.regs, hAg.pids, hAg.undef, hAg.numPids⟩
      hs).symm

private theorem readsOnly_load_ptr_none {R : RegionName → Nat → Prop} {d : TileDType} {sh : TileShape}
    {addr : Op .ptr sh} {pad : PaddingOption} {s : BlockState}
    (hAddr : ∀ b : RegionBounds, addr.SafeAt b s)
    (hMem : ∀ vAddr, evalOp addr s = some vAddr →
      ∀ i : TileIndex sh, R (vAddr.data i).1 (vAddr.data i).2) :
    opReadsOnly R (Op.load d (.ptr addr) .none pad) s := by
  intro s' hAg
  have IHp := (readsOnly_of_safeAt_zero (hAddr (fun _ => 0)) s' hAg).symm
  cases hps : evalOp addr s with
  | none => simp [evalOp, ← IHp, hps]
  | some ps =>
    simp only [evalOp, ← IHp, hps]
    refine congrArg some (Tile.ext fun i => ?_)
    exact (BlockState.readMemValue_congr d (hAg.mem (hMem ps hps i))).symm

private theorem readsOnly_load_region_none {R : RegionName → Nat → Prop} {d : TileDType} {sh : TileShape}
    {reg : Region d} {off : Op .nat sh} {pad : PaddingOption} {s : BlockState}
    (hOff : ∀ b : RegionBounds, off.SafeAt b s)
    (hMem : ∀ vOff, evalOp off s = some vOff →
      ∀ i : TileIndex sh, R reg.cast (vOff.data i)) :
    opReadsOnly R (Op.load d (.region reg off) .none pad) s := by
  intro s' hAg
  have IHo := (readsOnly_of_safeAt_zero (hOff (fun _ => 0)) s' hAg).symm
  cases hos : evalOp off s with
  | none => simp [evalOp, ← IHo, hos]
  | some os =>
    simp only [evalOp, ← IHo, hos]
    refine congrArg some (Tile.ext fun i => ?_)
    exact (BlockState.readMemValue_congr d (hAg.mem (hMem os hos i))).symm

private theorem readsOnly_load_region_mask {R : RegionName → Nat → Prop} {d : TileDType} {sh : TileShape}
    {reg : Region d} {off : Op .nat sh} {m : Op .bool sh} {pad : PaddingOption} {s : BlockState}
    (hOff : ∀ b : RegionBounds, off.SafeAt b s)
    (hM : ∀ b : RegionBounds, m.SafeAt b s)
    (hMem : ∀ vOff vm, evalOp off s = some vOff → evalOp m s = some vm →
      ∀ i : TileIndex sh, vm.data i = Bool.true → R reg.cast (vOff.data i)) :
    opReadsOnly R (Op.load d (.region reg off) (.mask m) pad) s := by
  intro s' hAg
  have IHo := (readsOnly_of_safeAt_zero (hOff (fun _ => 0)) s' hAg).symm
  have IHm := (readsOnly_of_safeAt_zero (hM (fun _ => 0)) s' hAg).symm
  cases hos : evalOp off s with
  | none => simp [evalOp, ← IHo, hos]
  | some os =>
    cases hm : evalOp m s with
    | none => simp [evalOp, ← IHo, hos, ← IHm, hm]
    | some ms =>
      simp only [evalOp, ← IHo, hos, ← IHm, hm]
      refine congrArg some (Tile.ext fun i => ?_)
      by_cases hact : ms.data i = Bool.true
      · simp only [hact, if_true]
        exact (BlockState.readMemValue_congr d (hAg.mem (hMem os ms hos hm i hact))).symm
      · simp only [Bool.not_eq_true] at hact
        simp only [hact, Bool.false_eq_true, if_false]
        cases d <;> simp [hAg.undef]

private theorem readsOnly_load_region_maskOther {R : RegionName → Nat → Prop} {d : TileDType} {sh : TileShape}
    {reg : Region d} {off : Op .nat sh} {m : Op .bool sh} {other : Op d sh} {pad : PaddingOption}
    {s : BlockState}
    (hOff : ∀ b : RegionBounds, off.SafeAt b s)
    (hM : ∀ b : RegionBounds, m.SafeAt b s)
    (hO : ∀ b : RegionBounds, other.SafeAt b s)
    (hMem : ∀ vOff vm, evalOp off s = some vOff → evalOp m s = some vm →
      ∀ i : TileIndex sh, vm.data i = Bool.true → R reg.cast (vOff.data i)) :
    opReadsOnly R (Op.load d (.region reg off) (.maskOther m other) pad) s := by
  intro s' hAg
  have IHo := (readsOnly_of_safeAt_zero (hOff (fun _ => 0)) s' hAg).symm
  have IHm := (readsOnly_of_safeAt_zero (hM (fun _ => 0)) s' hAg).symm
  have IHe := (readsOnly_of_safeAt_zero (hO (fun _ => 0)) s' hAg).symm
  cases hos : evalOp off s with
  | none => simp [evalOp, ← IHo, hos]
  | some os =>
    cases hm : evalOp m s with
    | none => simp [evalOp, ← IHo, hos, ← IHm, hm]
    | some ms =>
      cases he : evalOp other s with
      | none => simp [evalOp, ← IHo, hos, ← IHm, hm, ← IHe, he]
      | some es =>
        simp only [evalOp, ← IHo, hos, ← IHm, hm, ← IHe, he]
        refine congrArg some (Tile.ext fun i => ?_)
        by_cases hact : ms.data i = Bool.true
        · simp only [hact, if_true]
          exact (BlockState.readMemValue_congr d (hAg.mem (hMem os ms hos hm i hact))).symm
        · simp only [Bool.not_eq_true] at hact
          simp only [hact, Bool.false_eq_true, if_false]

private theorem readsOnly_load_ptr_mask {R : RegionName → Nat → Prop} {d : TileDType} {sh : TileShape}
    {addr : Op .ptr sh} {m : Op .bool sh} {pad : PaddingOption} {s : BlockState}
    (hAddr : ∀ b : RegionBounds, addr.SafeAt b s)
    (hM : ∀ b : RegionBounds, m.SafeAt b s)
    (hMem : ∀ vAddr vm, evalOp addr s = some vAddr → evalOp m s = some vm →
      ∀ i : TileIndex sh, vm.data i = Bool.true → R (vAddr.data i).1 (vAddr.data i).2) :
    opReadsOnly R (Op.load d (.ptr addr) (.mask m) pad) s := by
  intro s' hAg
  have IHp := (readsOnly_of_safeAt_zero (hAddr (fun _ => 0)) s' hAg).symm
  have IHm := (readsOnly_of_safeAt_zero (hM (fun _ => 0)) s' hAg).symm
  cases hps : evalOp addr s with
  | none => simp [evalOp, ← IHp, hps]
  | some ps =>
    cases hm : evalOp m s with
    | none => simp [evalOp, ← IHp, hps, ← IHm, hm]
    | some ms =>
      simp only [evalOp, ← IHp, hps, ← IHm, hm]
      refine congrArg some (Tile.ext fun i => ?_)
      by_cases hact : ms.data i = Bool.true
      · simp only [hact, if_true]
        exact (BlockState.readMemValue_congr d (hAg.mem (hMem ps ms hps hm i hact))).symm
      · simp only [Bool.not_eq_true] at hact
        simp only [hact, Bool.false_eq_true, if_false]
        cases d <;> simp [hAg.undef]

private theorem readsOnly_load_ptr_maskOther {R : RegionName → Nat → Prop} {d : TileDType} {sh : TileShape}
    {addr : Op .ptr sh} {m : Op .bool sh} {other : Op d sh} {pad : PaddingOption} {s : BlockState}
    (hAddr : ∀ b : RegionBounds, addr.SafeAt b s)
    (hM : ∀ b : RegionBounds, m.SafeAt b s)
    (hO : ∀ b : RegionBounds, other.SafeAt b s)
    (hMem : ∀ vAddr vm, evalOp addr s = some vAddr → evalOp m s = some vm →
      ∀ i : TileIndex sh, vm.data i = Bool.true → R (vAddr.data i).1 (vAddr.data i).2) :
    opReadsOnly R (Op.load d (.ptr addr) (.maskOther m other) pad) s := by
  intro s' hAg
  have IHp := (readsOnly_of_safeAt_zero (hAddr (fun _ => 0)) s' hAg).symm
  have IHm := (readsOnly_of_safeAt_zero (hM (fun _ => 0)) s' hAg).symm
  have IHo := (readsOnly_of_safeAt_zero (hO (fun _ => 0)) s' hAg).symm
  cases hps : evalOp addr s with
  | none => simp [evalOp, ← IHp, hps]
  | some ps =>
    cases hm : evalOp m s with
    | none => simp [evalOp, ← IHp, hps, ← IHm, hm]
    | some ms =>
      cases ho : evalOp other s with
      | none => simp [evalOp, ← IHp, hps, ← IHm, hm, ← IHo, ho]
      | some os =>
        simp only [evalOp, ← IHp, hps, ← IHm, hm, ← IHo, ho]
        refine congrArg some (Tile.ext fun i => ?_)
        by_cases hact : ms.data i = Bool.true
        · simp only [hact, if_true]
          exact (BlockState.readMemValue_congr d (hAg.mem (hMem ps ms hps hm i hact))).symm
        · simp only [Bool.not_eq_true] at hact
          simp only [hact, Bool.false_eq_true, if_false]

/-- Combined single-pass structural execution bundle:
1. `stepStmts stmts s = some F` satisfying `Post F`,
2. For any `P ⊇ R` and `s'` with `s.AgreeOn P s'`, `stepStmts stmts s' = some F'` with
   `F.AgreeOn (fun r o => P r o ∨ W r o) F'`,
3. `Stmt.TraceSafeList bounds stmts s`. -/
private def StepFull (R : RegionName → Nat → Prop) (bounds : RegionBounds)
    (stmts : List Stmt) (s : BlockState)
    (Post : BlockState → Prop) (W : RegionName → Nat → Prop) : Prop :=
  (∃ F, stepStmts stmts s = some F ∧ Post F ∧
    ∀ P : RegionName → Nat → Prop, (∀ r o, R r o → P r o) →
      ∀ s', s.AgreeOn P s' →
        ∃ F', stepStmts stmts s' = some F' ∧ F.AgreeOn (fun r o => P r o ∨ W r o) F') ∧
  Stmt.TraceSafeList bounds stmts s

private theorem stepFull_nil {R : RegionName → Nat → Prop} {bounds : RegionBounds}
    {s : BlockState} {Post : BlockState → Prop} (h : Post s) :
    StepFull R bounds [] s Post (fun _ _ => False) :=
  ⟨⟨s, stepStmts.nil, h, fun _ _ s' hAg =>
      ⟨s', stepStmts.nil, agreeOn_mono (fun _ _ hPW => hPW.elim id False.elim) hAg⟩⟩,
    Stmt.TraceSafeList.nil_intro⟩

private theorem stepFull_weaken_W {R W₁ W₂ : RegionName → Nat → Prop} {bounds : RegionBounds}
    {stmts : List Stmt} {s : BlockState} {Post : BlockState → Prop}
    (h : StepFull R bounds stmts s Post W₁)
    (hW : ∀ r o, W₂ r o → W₁ r o) :
    StepFull R bounds stmts s Post W₂ := by
  obtain ⟨⟨F, hEx, hPost, hLoc⟩, hSafe⟩ := h
  refine ⟨⟨F, hEx, hPost, fun P hRP s' hAg => ?_⟩, hSafe⟩
  obtain ⟨F', hEx', hAg'⟩ := hLoc P hRP s' hAg
  exact ⟨F', hEx', agreeOn_mono (fun r o hPW => hPW.elim Or.inl (fun hw => Or.inr (hW r o hw))) hAg'⟩

private theorem stepFull_abstract_state {R W : RegionName → Nat → Prop} {bounds : RegionBounds}
    {stmts : List Stmt} {s : BlockState} {Pre Post : BlockState → Prop}
    (hPre : Pre s)
    (hRest : ∀ st : BlockState, Pre st → StepFull R bounds stmts st Post W) :
    StepFull R bounds stmts s Post W :=
  hRest s hPre

private theorem stepFull_assign_pure_gen {R W : RegionName → Nat → Prop} {bounds : RegionBounds}
    {d : TileDType} {sh : TileShape} {nm : RegName} {e : Op d sh} {rest : List Stmt}
    {s : BlockState} {v : Tile d sh} {Post : BlockState → Prop}
    (he : evalOp e s = some v) (hs : e.SafeAt bounds s) (hR : opReadsOnly R e s)
    (hrest : StepFull R bounds rest (s.setReg nm d sh v) Post W) :
    StepFull R bounds (.assign d sh nm e :: rest) s Post W := by
  have h1 : stepStmt (.assign d sh nm e) s = some (s.setReg nm d sh v) := by simp [stepStmt, he]
  obtain ⟨⟨F, hEx, hPost, hLoc⟩, hSafe⟩ := hrest
  refine ⟨⟨F, ?_, hPost, fun P hRP s' hAg => ?_⟩,
    Stmt.TraceSafeList.cons_intro (by simpa [Stmt.TraceSafe] using hs) (fun t ht => ?_)⟩
  · rw [stepStmts.cons_some h1]; exact hEx
  · have he' : evalOp e s' = some v := (hR s' (agreeOn_mono hRP hAg)).trans he
    have h1' : stepStmt (.assign d sh nm e) s' = some (s'.setReg nm d sh v) := by simp [stepStmt, he']
    obtain ⟨F', hEx', hAg'⟩ := hLoc P hRP (s'.setReg nm d sh v) (hAg.setReg nm d sh v)
    refine ⟨F', ?_, hAg'⟩
    rw [stepStmts.cons_some h1']; exact hEx'
  · rw [h1, Option.some.injEq] at ht; subst ht; exact hSafe

private theorem stepFull_assign_pure {R W : RegionName → Nat → Prop} {bounds : RegionBounds}
    {d : TileDType} {sh : TileShape} {nm : RegName} {e : Op d sh} {rest : List Stmt}
    {s : BlockState} {v : Tile d sh} {Post : BlockState → Prop}
    (he : evalOp e s = some v) (hs : ∀ b : RegionBounds, e.SafeAt b s)
    (hrest : StepFull R bounds rest (s.setReg nm d sh v) Post W) :
    StepFull R bounds (.assign d sh nm e :: rest) s Post W :=
  stepFull_assign_pure_gen he (hs bounds) (readsOnly_of_safeAt_zero (hs (fun _ => 0))) hrest

private theorem stepFull_assign_opaque {R W : RegionName → Nat → Prop} {bounds : RegionBounds}
    {d : TileDType} {sh : TileShape} {nm : RegName} {e : Op d sh} {rest : List Stmt}
    {s : BlockState} {Post : BlockState → Prop}
    (he : ∃ v, evalOp e s = some v) (hs : ∀ b : RegionBounds, e.SafeAt b s)
    (hrest : ∀ v, StepFull R bounds rest (s.setReg nm d sh v) Post W) :
    StepFull R bounds (.assign d sh nm e :: rest) s Post W := by
  obtain ⟨v, hv⟩ := he
  exact stepFull_assign_pure hv hs (hrest v)

private theorem stepFull_assign_load {R W : RegionName → Nat → Prop} {bounds : RegionBounds}
    {d : TileDType} {sh : TileShape} {nm : RegName} {e : Op d sh} {rest : List Stmt}
    {s : BlockState} {Post : BlockState → Prop}
    (he : ∃ v, evalOp e s = some v) (hs : e.SafeAt bounds s) (hR : opReadsOnly R e s)
    (hrest : ∀ v, StepFull R bounds rest (s.setReg nm d sh v) Post W) :
    StepFull R bounds (.assign d sh nm e :: rest) s Post W := by
  obtain ⟨v, hv⟩ := he
  exact stepFull_assign_pure_gen hv hs hR (hrest v)

private theorem stepFull_store_ptr_none {R W₁ W₂ : RegionName → Nat → Prop} {bounds : RegionBounds}
    {d : TileDType} {sh : TileShape} {addr : Op .ptr sh} {val : Op d sh}
    {rest : List Stmt} {s s₁ : BlockState} {Post : BlockState → Prop}
    (h1 : stepStmt (.store d sh (.ptr addr) val .none) s = some s₁)
    (hs1 : (Stmt.store d sh (.ptr addr) val .none).TraceSafe bounds s)
    (hAddr0 : ∀ b : RegionBounds, addr.SafeAt b s)
    (hVal0 : ∀ b : RegionBounds, val.SafeAt b s)
    (hHit : ∀ vAddr, evalOp addr s = some vAddr →
      ∀ r o, W₁ r o → ∃ i : TileIndex sh, vAddr.data i = (r, o))
    (hrest : StepFull R bounds rest s₁ Post W₂) :
    StepFull R bounds (.store d sh (.ptr addr) val .none :: rest) s Post
      (fun r o => W₁ r o ∨ W₂ r o) := by
  obtain ⟨⟨F, hEx, hPost, hLoc⟩, hSafe⟩ := hrest
  refine ⟨⟨F, ?_, hPost, fun P hRP s' hAg => ?_⟩,
    Stmt.TraceSafeList.cons_intro hs1 (fun t ht => ?_)⟩
  · rw [stepStmts.cons_some h1]; exact hEx
  · have IHp : evalOp addr s' = evalOp addr s :=
      readsOnly_of_safeAt_zero (hAddr0 (fun _ => 0)) s' (agreeOn_mono hRP hAg)
    have IHv : evalOp val s' = evalOp val s :=
      readsOnly_of_safeAt_zero (hVal0 (fun _ => 0)) s' (agreeOn_mono hRP hAg)
    have h1Copy := h1
    simp only [stepStmt] at h1Copy
    cases hv : evalOp val s with
    | none => simp [hv] at h1Copy
    | some vv =>
      cases hp : evalOp addr s with
      | none => simp [hv, hp] at h1Copy
      | some vp =>
        simp only [hv, hp, bind, Option.bind, Option.some.injEq] at h1Copy
        have h1' : stepStmt (.store d sh (.ptr addr) val .none) s' =
            some ((TileShape.allIndices sh).foldl
              (fun acc i => acc.writeMemTyped d (vp.data i).1 (vp.data i).2 (vv.data i)) s') := by
          simp [stepStmt, IHv, hv, IHp, hp]
        have hAg1 : s₁.AgreeOn (fun r o => P r o ∨ W₁ r o)
            ((TileShape.allIndices sh).foldl
              (fun acc i => acc.writeMemTyped d (vp.data i).1 (vp.data i).2 (vv.data i)) s') := by
          rw [← h1Copy]
          exact foldl_writeMemTyped_agreeOn_hit d (fun i => (vp.data i).1) (fun i => (vp.data i).2)
            (fun i => vv.data i) (fun _ => Bool.true) P W₁ (TileShape.allIndices sh) s s' hAg
            (fun r o hw => by
              obtain ⟨i, hi⟩ := hHit vp hp r o hw
              exact ⟨i, TileShape.mem_allIndices sh i, rfl, congrArg Prod.fst hi, congrArg Prod.snd hi⟩)
        obtain ⟨F', hEx', hAg'⟩ := hLoc (fun r o => P r o ∨ W₁ r o)
          (fun r o hr => Or.inl (hRP r o hr)) _ hAg1
        refine ⟨F', ?_, agreeOn_mono (fun r o h => ?_) hAg'⟩
        · rw [stepStmts.cons_some h1']; exact hEx'
        · rcases h with hp | hw1 | hw2
          · exact Or.inl (Or.inl hp)
          · exact Or.inl (Or.inr hw1)
          · exact Or.inr hw2
  · rw [h1, Option.some.injEq] at ht; subst ht; exact hSafe

private theorem stepFull_store_ptr_mask {R W₁ W₂ : RegionName → Nat → Prop} {bounds : RegionBounds}
    {d : TileDType} {sh : TileShape} {addr : Op .ptr sh} {val : Op d sh} {m : Op .bool sh}
    {rest : List Stmt} {s s₁ : BlockState} {Post : BlockState → Prop}
    (h1 : stepStmt (.store d sh (.ptr addr) val (.mask m)) s = some s₁)
    (hs1 : (Stmt.store d sh (.ptr addr) val (.mask m)).TraceSafe bounds s)
    (hAddr0 : ∀ b : RegionBounds, addr.SafeAt b s)
    (hVal0 : ∀ b : RegionBounds, val.SafeAt b s)
    (hM0 : ∀ b : RegionBounds, m.SafeAt b s)
    (hHit : ∀ vAddr vm, evalOp addr s = some vAddr → evalOp m s = some vm →
      ∀ r o, W₁ r o → ∃ i : TileIndex sh, vm.data i = Bool.true ∧ vAddr.data i = (r, o))
    (hrest : StepFull R bounds rest s₁ Post W₂) :
    StepFull R bounds (.store d sh (.ptr addr) val (.mask m) :: rest) s Post
      (fun r o => W₁ r o ∨ W₂ r o) := by
  obtain ⟨⟨F, hEx, hPost, hLoc⟩, hSafe⟩ := hrest
  refine ⟨⟨F, ?_, hPost, fun P hRP s' hAg => ?_⟩,
    Stmt.TraceSafeList.cons_intro hs1 (fun t ht => ?_)⟩
  · rw [stepStmts.cons_some h1]; exact hEx
  · have IHp : evalOp addr s' = evalOp addr s :=
      readsOnly_of_safeAt_zero (hAddr0 (fun _ => 0)) s' (agreeOn_mono hRP hAg)
    have IHv : evalOp val s' = evalOp val s :=
      readsOnly_of_safeAt_zero (hVal0 (fun _ => 0)) s' (agreeOn_mono hRP hAg)
    have IHm : evalOp m s' = evalOp m s :=
      readsOnly_of_safeAt_zero (hM0 (fun _ => 0)) s' (agreeOn_mono hRP hAg)
    have h1Copy := h1
    simp only [stepStmt] at h1Copy
    cases hv : evalOp val s with
    | none => simp [hv] at h1Copy
    | some vv =>
      cases hm : evalOp m s with
      | none => simp [hv, hm] at h1Copy
      | some vm =>
        cases hp : evalOp addr s with
        | none => simp [hv, hm, hp] at h1Copy
        | some vp =>
          have h1Eq : ((TileShape.allIndices sh).foldl
              (fun acc i => if vm.data i then acc.writeMemTyped d (vp.data i).1 (vp.data i).2 (vv.data i) else acc) s) = s₁ := by
            simpa [stepStmt, hv, hm, hp] using h1
          have h1' : stepStmt (.store d sh (.ptr addr) val (.mask m)) s' =
              some ((TileShape.allIndices sh).foldl
                (fun acc i => if vm.data i then acc.writeMemTyped d (vp.data i).1 (vp.data i).2 (vv.data i) else acc) s') := by
            simp [stepStmt, IHv, hv, IHm, hm, IHp, hp]
          have hAg1 : s₁.AgreeOn (fun r o => P r o ∨ W₁ r o)
              ((TileShape.allIndices sh).foldl
                (fun acc i => if vm.data i then acc.writeMemTyped d (vp.data i).1 (vp.data i).2 (vv.data i) else acc) s') := by
            rw [← h1Eq]
            exact foldl_writeMemTyped_agreeOn_hit d (fun i => (vp.data i).1) (fun i => (vp.data i).2)
              (fun i => vv.data i) (fun i => vm.data i) P W₁ (TileShape.allIndices sh) s s' hAg
              (fun r o hw => by
                obtain ⟨i, hact, hi⟩ := hHit vp vm hp hm r o hw
                exact ⟨i, TileShape.mem_allIndices sh i, hact, congrArg Prod.fst hi, congrArg Prod.snd hi⟩)
          obtain ⟨F', hEx', hAg'⟩ := hLoc (fun r o => P r o ∨ W₁ r o)
            (fun r o hr => Or.inl (hRP r o hr)) _ hAg1
          refine ⟨F', ?_, agreeOn_mono (fun r o h => ?_) hAg'⟩
          · rw [stepStmts.cons_some h1']; exact hEx'
          · rcases h with hp | hw1 | hw2
            · exact Or.inl (Or.inl hp)
            · exact Or.inl (Or.inr hw1)
            · exact Or.inr hw2
  · rw [h1, Option.some.injEq] at ht; subst ht; exact hSafe

private theorem stepFull_store_region_none {R W₁ W₂ : RegionName → Nat → Prop} {bounds : RegionBounds}
    {d : TileDType} {sh : TileShape} {reg : Region d} {off : Op .nat sh} {val : Op d sh}
    {rest : List Stmt} {s s₁ : BlockState} {Post : BlockState → Prop}
    (h1 : stepStmt (.store d sh (.region reg off) val .none) s = some s₁)
    (hs1 : (Stmt.store d sh (.region reg off) val .none).TraceSafe bounds s)
    (hOff0 : ∀ b : RegionBounds, off.SafeAt b s)
    (hVal0 : ∀ b : RegionBounds, val.SafeAt b s)
    (hHit : ∀ vOff, evalOp off s = some vOff →
      ∀ r o, W₁ r o → ∃ i : TileIndex sh, reg.cast = r ∧ vOff.data i = o)
    (hrest : StepFull R bounds rest s₁ Post W₂) :
    StepFull R bounds (.store d sh (.region reg off) val .none :: rest) s Post
      (fun r o => W₁ r o ∨ W₂ r o) := by
  obtain ⟨⟨F, hEx, hPost, hLoc⟩, hSafe⟩ := hrest
  refine ⟨⟨F, ?_, hPost, fun P hRP s' hAg => ?_⟩,
    Stmt.TraceSafeList.cons_intro hs1 (fun t ht => ?_)⟩
  · rw [stepStmts.cons_some h1]; exact hEx
  · have IHo : evalOp off s' = evalOp off s :=
      readsOnly_of_safeAt_zero (hOff0 (fun _ => 0)) s' (agreeOn_mono hRP hAg)
    have IHv : evalOp val s' = evalOp val s :=
      readsOnly_of_safeAt_zero (hVal0 (fun _ => 0)) s' (agreeOn_mono hRP hAg)
    have h1Copy := h1
    simp only [stepStmt] at h1Copy
    cases hv : evalOp val s with
    | none => simp [hv] at h1Copy
    | some vv =>
      cases ho : evalOp off s with
      | none => simp [hv, ho] at h1Copy
      | some vo =>
        have h1Eq : ((TileShape.allIndices sh).foldl
            (fun acc i => acc.writeMemTyped d reg.cast (vo.data i) (vv.data i)) s) = s₁ := by
          simpa [stepStmt, hv, ho] using h1
        have h1' : stepStmt (.store d sh (.region reg off) val .none) s' =
            some ((TileShape.allIndices sh).foldl
              (fun acc i => acc.writeMemTyped d reg.cast (vo.data i) (vv.data i)) s') := by
          simp [stepStmt, IHv, hv, IHo, ho]
        have hAg1 : s₁.AgreeOn (fun r o => P r o ∨ W₁ r o)
            ((TileShape.allIndices sh).foldl
              (fun acc i => acc.writeMemTyped d reg.cast (vo.data i) (vv.data i)) s') := by
          rw [← h1Eq]
          exact foldl_writeMemTyped_agreeOn_hit d (fun _ => reg.cast) (fun i => vo.data i)
            (fun i => vv.data i) (fun _ => Bool.true) P W₁ (TileShape.allIndices sh) s s' hAg
            (fun r o hw => by
              obtain ⟨i, hr, hi⟩ := hHit vo ho r o hw
              exact ⟨i, TileShape.mem_allIndices sh i, rfl, hr, hi⟩)
        obtain ⟨F', hEx', hAg'⟩ := hLoc (fun r o => P r o ∨ W₁ r o)
          (fun r o hr => Or.inl (hRP r o hr)) _ hAg1
        refine ⟨F', ?_, agreeOn_mono (fun r o h => ?_) hAg'⟩
        · rw [stepStmts.cons_some h1']; exact hEx'
        · rcases h with hp | hw1 | hw2
          · exact Or.inl (Or.inl hp)
          · exact Or.inl (Or.inr hw1)
          · exact Or.inr hw2
  · rw [h1, Option.some.injEq] at ht; subst ht; exact hSafe

private theorem stepFull_store_region_mask {R W₁ W₂ : RegionName → Nat → Prop} {bounds : RegionBounds}
    {d : TileDType} {sh : TileShape} {reg : Region d} {off : Op .nat sh} {val : Op d sh} {m : Op .bool sh}
    {rest : List Stmt} {s s₁ : BlockState} {Post : BlockState → Prop}
    (h1 : stepStmt (.store d sh (.region reg off) val (.mask m)) s = some s₁)
    (hs1 : (Stmt.store d sh (.region reg off) val (.mask m)).TraceSafe bounds s)
    (hOff0 : ∀ b : RegionBounds, off.SafeAt b s)
    (hVal0 : ∀ b : RegionBounds, val.SafeAt b s)
    (hM0 : ∀ b : RegionBounds, m.SafeAt b s)
    (hHit : ∀ vOff vm, evalOp off s = some vOff → evalOp m s = some vm →
      ∀ r o, W₁ r o → ∃ i : TileIndex sh, vm.data i = Bool.true ∧ reg.cast = r ∧ vOff.data i = o)
    (hrest : StepFull R bounds rest s₁ Post W₂) :
    StepFull R bounds (.store d sh (.region reg off) val (.mask m) :: rest) s Post
      (fun r o => W₁ r o ∨ W₂ r o) := by
  obtain ⟨⟨F, hEx, hPost, hLoc⟩, hSafe⟩ := hrest
  refine ⟨⟨F, ?_, hPost, fun P hRP s' hAg => ?_⟩,
    Stmt.TraceSafeList.cons_intro hs1 (fun t ht => ?_)⟩
  · rw [stepStmts.cons_some h1]; exact hEx
  · have IHo : evalOp off s' = evalOp off s :=
      readsOnly_of_safeAt_zero (hOff0 (fun _ => 0)) s' (agreeOn_mono hRP hAg)
    have IHv : evalOp val s' = evalOp val s :=
      readsOnly_of_safeAt_zero (hVal0 (fun _ => 0)) s' (agreeOn_mono hRP hAg)
    have IHm : evalOp m s' = evalOp m s :=
      readsOnly_of_safeAt_zero (hM0 (fun _ => 0)) s' (agreeOn_mono hRP hAg)
    have h1Copy := h1
    simp only [stepStmt] at h1Copy
    cases hv : evalOp val s with
    | none => simp [hv] at h1Copy
    | some vv =>
      cases hm : evalOp m s with
      | none => simp [hv, hm] at h1Copy
      | some vm =>
        cases ho : evalOp off s with
        | none => simp [hv, hm, ho] at h1Copy
        | some vo =>
          have h1Eq : ((TileShape.allIndices sh).foldl
              (fun acc i => if vm.data i then acc.writeMemTyped d reg.cast (vo.data i) (vv.data i) else acc) s) = s₁ := by
            simpa [stepStmt, hv, hm, ho] using h1
          have h1' : stepStmt (.store d sh (.region reg off) val (.mask m)) s' =
              some ((TileShape.allIndices sh).foldl
                (fun acc i => if vm.data i then acc.writeMemTyped d reg.cast (vo.data i) (vv.data i) else acc) s') := by
            simp [stepStmt, IHv, hv, IHm, hm, IHo, ho]
          have hAg1 : s₁.AgreeOn (fun r o => P r o ∨ W₁ r o)
              ((TileShape.allIndices sh).foldl
                (fun acc i => if vm.data i then acc.writeMemTyped d reg.cast (vo.data i) (vv.data i) else acc) s') := by
            rw [← h1Eq]
            exact foldl_writeMemTyped_agreeOn_hit d (fun _ => reg.cast) (fun i => vo.data i)
              (fun i => vv.data i) (fun i => vm.data i) P W₁ (TileShape.allIndices sh) s s' hAg
              (fun r o hw => by
                obtain ⟨i, hact, hr, hi⟩ := hHit vo vm ho hm r o hw
                exact ⟨i, TileShape.mem_allIndices sh i, hact, hr, hi⟩)
          obtain ⟨F', hEx', hAg'⟩ := hLoc (fun r o => P r o ∨ W₁ r o)
            (fun r o hr => Or.inl (hRP r o hr)) _ hAg1
          refine ⟨F', ?_, agreeOn_mono (fun r o h => ?_) hAg'⟩
          · rw [stepStmts.cons_some h1']; exact hEx'
          · rcases h with hp | hw1 | hw2
            · exact Or.inl (Or.inl hp)
            · exact Or.inl (Or.inr hw1)
            · exact Or.inr hw2
  · rw [h1, Option.some.injEq] at ht; subst ht; exact hSafe

private theorem stepFull_ifThen_join {R W_br W_rest : RegionName → Nat → Prop}
    {bounds : RegionBounds} {cond : Op .bool []} {body rest : List Stmt}
    {s : BlockState} {b : Bool} {Post P : BlockState → Prop}
    (hc : evalOp cond s = some (Tile.scalar b))
    (hsC : ∀ bnd : RegionBounds, cond.SafeAt bnd s)
    (hTrue : b = Bool.true → StepFull R bounds body s Post W_br)
    (hFalse : b = Bool.false → Post s ∧ ∀ r o, ¬ W_br r o)
    (hrest : ∀ s₁, Post s₁ → StepFull R bounds rest s₁ P W_rest) :
    StepFull R bounds (.ifThen cond body :: rest) s P (fun r o => W_br r o ∨ W_rest r o) := by
  cases b
  · obtain ⟨hPost, hNoBr⟩ := hFalse rfl
    obtain ⟨⟨F, hEx, hP, hLoc⟩, hSafeRest⟩ := hrest s hPost
    have h1 : stepStmt (.ifThen cond body) s = some s := by
      simp [stepStmt, hc, Tile.scalar, -Tile.scalar_eta]
    have hs1 : (Stmt.ifThen cond body).TraceSafe bounds s := by
      simp [Stmt.TraceSafe, hsC bounds, hc, Tile.scalar, -Tile.scalar_eta]
    refine ⟨⟨F, ?_, hP, fun Q hRQ s' hAg => ?_⟩,
      Stmt.TraceSafeList.cons_intro hs1 (fun t ht => by rw [h1, Option.some.injEq] at ht; subst ht; exact hSafeRest)⟩
    · rw [stepStmts.cons_some h1]; exact hEx
    · have hc' : evalOp cond s' = some (Tile.scalar Bool.false) :=
        (readsOnly_of_safeAt_zero (hsC (fun _ => 0)) s' (agreeOn_mono hRQ hAg)).trans hc
      have h1' : stepStmt (.ifThen cond body) s' = some s' := by
        simp [stepStmt, hc', Tile.scalar, -Tile.scalar_eta]
      obtain ⟨F', hEx', hAg'⟩ := hLoc Q hRQ s' hAg
      refine ⟨F', ?_, agreeOn_mono (fun r o h => ?_) hAg'⟩
      · rw [stepStmts.cons_some h1']; exact hEx'
      · rcases h with hq | hwbr | hwrest
        · exact Or.inl hq
        · exact absurd hwbr (hNoBr r o)
        · exact Or.inr hwrest
  · obtain ⟨⟨s₁, hBody, hPost, hLocBody⟩, hSafeBody⟩ := hTrue rfl
    obtain ⟨⟨F, hEx, hP, hLocRest⟩, hSafeRest⟩ := hrest s₁ hPost
    have h1 : stepStmt (.ifThen cond body) s = some s₁ := by
      simp [stepStmt, hc, Tile.scalar, -Tile.scalar_eta, hBody]
    have hs1 : (Stmt.ifThen cond body).TraceSafe bounds s := by
      simp [Stmt.TraceSafe, hsC bounds, hc, Tile.scalar, -Tile.scalar_eta, hSafeBody]
    refine ⟨⟨F, ?_, hP, fun Q hRQ s' hAg => ?_⟩,
      Stmt.TraceSafeList.cons_intro hs1 (fun t ht => by rw [h1, Option.some.injEq] at ht; subst ht; exact hSafeRest)⟩
    · rw [stepStmts.cons_some h1]; exact hEx
    · have hc' : evalOp cond s' = some (Tile.scalar Bool.true) :=
        (readsOnly_of_safeAt_zero (hsC (fun _ => 0)) s' (agreeOn_mono hRQ hAg)).trans hc
      obtain ⟨s₁', hBody', hAg1⟩ := hLocBody Q hRQ s' hAg
      have h1' : stepStmt (.ifThen cond body) s' = some s₁' := by
        simp [stepStmt, hc', Tile.scalar, -Tile.scalar_eta, hBody']
      obtain ⟨F', hEx', hAg'⟩ := hLocRest (fun r o => Q r o ∨ W_br r o)
        (fun r o hr => Or.inl (hRQ r o hr)) s₁' hAg1
      refine ⟨F', ?_, agreeOn_mono (fun r o h => ?_) hAg'⟩
      · rw [stepStmts.cons_some h1']; exact hEx'
      · rcases h with hq | hwbr | hwrest
        · exact Or.inl (Or.inl hq)
        · exact Or.inl (Or.inr hwbr)
        · exact Or.inr hwrest

private theorem stepFull_ifThen_join_pure {R W_rest : RegionName → Nat → Prop}
    {bounds : RegionBounds} {cond : Op .bool []} {body rest : List Stmt}
    {s : BlockState} {b : Bool} {Post P : BlockState → Prop}
    (hc : evalOp cond s = some (Tile.scalar b))
    (hsC : ∀ bnd : RegionBounds, cond.SafeAt bnd s)
    (hTrue : b = Bool.true → StepFull R bounds body s Post (fun _ _ => False))
    (hFalse : b = Bool.false → Post s)
    (hrest : ∀ s₁, Post s₁ → StepFull R bounds rest s₁ P W_rest) :
    StepFull R bounds (.ifThen cond body :: rest) s P W_rest :=
  stepFull_weaken_W
    (stepFull_ifThen_join hc hsC hTrue (fun hf => ⟨hFalse hf, fun _ _ h => h⟩) hrest)
    (fun _ _ h => Or.inr h)

private theorem stepFull_ifThenElse_join_pure {R W_rest : RegionName → Nat → Prop}
    {bounds : RegionBounds} {cond : Op .bool []} {tb eb rest : List Stmt}
    {s : BlockState} {b : Bool} {Post P : BlockState → Prop}
    (hc : evalOp cond s = some (Tile.scalar b))
    (hsC : ∀ bnd : RegionBounds, cond.SafeAt bnd s)
    (hTrue : b = Bool.true → StepFull R bounds tb s Post (fun _ _ => False))
    (hFalse : b = Bool.false → StepFull R bounds eb s Post (fun _ _ => False))
    (hrest : ∀ s₁, Post s₁ → StepFull R bounds rest s₁ P W_rest) :
    StepFull R bounds (.ifThenElse cond tb eb :: rest) s P W_rest := by
  cases b
  · obtain ⟨⟨s₁, hBody, hPost, hLocBody⟩, hSafeBody⟩ := hFalse rfl
    obtain ⟨⟨F, hEx, hP, hLocRest⟩, hSafeRest⟩ := hrest s₁ hPost
    have h1 : stepStmt (.ifThenElse cond tb eb) s = some s₁ := by
      simp [stepStmt, hc, Tile.scalar, -Tile.scalar_eta, hBody]
    have hs1 : (Stmt.ifThenElse cond tb eb).TraceSafe bounds s := by
      simp [Stmt.TraceSafe, hsC bounds, hc, Tile.scalar, -Tile.scalar_eta, hSafeBody]
    refine ⟨⟨F, ?_, hP, fun Q hRQ s' hAg => ?_⟩,
      Stmt.TraceSafeList.cons_intro hs1 (fun t ht => by rw [h1, Option.some.injEq] at ht; subst ht; exact hSafeRest)⟩
    · rw [stepStmts.cons_some h1]; exact hEx
    · have hc' : evalOp cond s' = some (Tile.scalar Bool.false) :=
        (readsOnly_of_safeAt_zero (hsC (fun _ => 0)) s' (agreeOn_mono hRQ hAg)).trans hc
      obtain ⟨s₁', hBody', hAg1⟩ := hLocBody Q hRQ s' hAg
      have h1' : stepStmt (.ifThenElse cond tb eb) s' = some s₁' := by
        simp [stepStmt, hc', Tile.scalar, -Tile.scalar_eta, hBody']
      obtain ⟨F', hEx', hAg'⟩ := hLocRest Q hRQ s₁'
        (agreeOn_mono (fun _ _ h => Or.inl h) hAg1)
      refine ⟨F', ?_, hAg'⟩
      rw [stepStmts.cons_some h1']; exact hEx'
  · obtain ⟨⟨s₁, hBody, hPost, hLocBody⟩, hSafeBody⟩ := hTrue rfl
    obtain ⟨⟨F, hEx, hP, hLocRest⟩, hSafeRest⟩ := hrest s₁ hPost
    have h1 : stepStmt (.ifThenElse cond tb eb) s = some s₁ := by
      simp [stepStmt, hc, Tile.scalar, -Tile.scalar_eta, hBody]
    have hs1 : (Stmt.ifThenElse cond tb eb).TraceSafe bounds s := by
      simp [Stmt.TraceSafe, hsC bounds, hc, Tile.scalar, -Tile.scalar_eta, hSafeBody]
    refine ⟨⟨F, ?_, hP, fun Q hRQ s' hAg => ?_⟩,
      Stmt.TraceSafeList.cons_intro hs1 (fun t ht => by rw [h1, Option.some.injEq] at ht; subst ht; exact hSafeRest)⟩
    · rw [stepStmts.cons_some h1]; exact hEx
    · have hc' : evalOp cond s' = some (Tile.scalar Bool.true) :=
        (readsOnly_of_safeAt_zero (hsC (fun _ => 0)) s' (agreeOn_mono hRQ hAg)).trans hc
      obtain ⟨s₁', hBody', hAg1⟩ := hLocBody Q hRQ s' hAg
      have h1' : stepStmt (.ifThenElse cond tb eb) s' = some s₁' := by
        simp [stepStmt, hc', Tile.scalar, -Tile.scalar_eta, hBody']
      obtain ⟨F', hEx', hAg'⟩ := hLocRest Q hRQ s₁'
        (agreeOn_mono (fun _ _ h => Or.inl h) hAg1)
      refine ⟨F', ?_, hAg'⟩
      rw [stepStmts.cons_some h1']; exact hEx'

private theorem stepForRangeAux_full {R : RegionName → Nat → Prop} {idx : RegName}
    {cur stop step : Nat} {body : List Stmt} {bounds : RegionBounds}
    {Inv : BlockState → Prop} {fp : WriteFootprint} {W_iter : Nat → RegionName → Nat → Prop}
    (hstep : 0 < step)
    (hbody : ∀ c st, c < stop → Inv st →
      StepFull R bounds body (st.setReg idx .nat [] (Tile.scalar c))
        (fun s' => Inv s' ∧ ∀ r o, ¬ fp (r, o) → s'.mem r o = st.mem r o) (W_iter c))
    (s : BlockState) (hInv : Inv s) :
    (∃ F, stepForRangeAux idx cur stop step body s = some F ∧
      Inv F ∧ (∀ r o, ¬ fp (r, o) → F.mem r o = s.mem r o) ∧
      ∀ P : RegionName → Nat → Prop, (∀ r o, R r o → P r o) →
        ∀ s', s.AgreeOn P s' →
          ∃ F', stepForRangeAux idx cur stop step body s' = some F' ∧
            F.AgreeOn (fun r o => P r o ∨ ∃ k, cur + k * step < stop ∧ W_iter (cur + k * step) r o) F') ∧
    Stmt.forRangeTraceSafe bounds idx cur stop step body s := by
  have hne : step ≠ 0 := Nat.ne_of_gt hstep
  by_cases hlt : cur < stop
  · obtain ⟨⟨s₁, hStep1, ⟨hInv1, hPres1⟩, hLoc1⟩, hSafe1⟩ := hbody cur s hlt hInv
    obtain ⟨⟨F, hRec, hInvF, hPresRec, hLocRec⟩, hSafeRec⟩ :=
      stepForRangeAux_full (R := R) (idx := idx) (cur := cur + step) (stop := stop) (step := step)
        (body := body) (bounds := bounds) (Inv := Inv) (fp := fp) (W_iter := W_iter) hstep hbody s₁ hInv1
    refine ⟨⟨F, ?_, hInvF, fun r o hnot => (hPresRec r o hnot).trans (hPres1 r o hnot),
      fun P hRP s' hAg => ?_⟩, ?_⟩
    · unfold stepForRangeAux
      rw [if_neg hne, if_pos hlt, hStep1]
      exact hRec
    · obtain ⟨s₁', hStep1', hAg1⟩ := hLoc1 P hRP (s'.setReg idx .nat [] (Tile.scalar cur))
        (hAg.setReg idx .nat [] (Tile.scalar cur))
      obtain ⟨F', hRec', hAgF⟩ := hLocRec (fun r o => P r o ∨ W_iter cur r o)
        (fun r o hr => Or.inl (hRP r o hr)) s₁' hAg1
      refine ⟨F', ?_, agreeOn_mono (fun r o h => ?_) hAgF⟩
      · unfold stepForRangeAux
        rw [if_neg hne, if_pos hlt, hStep1']
        exact hRec'
      · rcases h with hp | ⟨k, hklt, hwk⟩
        · exact Or.inl (Or.inl hp)
        · cases k with
          | zero =>
            simp only [Nat.zero_mul, Nat.add_zero] at hwk
            exact Or.inl (Or.inr hwk)
          | succ k' =>
            have hEq : cur + (k' + 1) * step = (cur + step) + k' * step := by
              rw [Nat.add_mul, Nat.one_mul]; omega
            rw [hEq] at hklt hwk
            exact Or.inr ⟨k', hklt, hwk⟩
    · unfold Stmt.forRangeTraceSafe
      rw [if_neg hne, if_pos hlt]
      refine ⟨hSafe1, ?_⟩
      rw [hStep1]
      exact hSafeRec
  · refine ⟨⟨s, ?_, hInv, fun _ _ _ => rfl, fun P _ s' hAg => ?_⟩, ?_⟩
    · unfold stepForRangeAux
      rw [if_neg hne, if_neg hlt]
    · refine ⟨s', ?_, agreeOn_mono (fun r o h => ?_) hAg⟩
      · unfold stepForRangeAux
        rw [if_neg hne, if_neg hlt]
      · rcases h with hp | ⟨k, hklt, _⟩
        · exact hp
        · omega
    · unfold Stmt.forRangeTraceSafe
      rw [if_neg hne, if_neg hlt]
      trivial
termination_by stop - cur
decreasing_by omega

private theorem stepFull_forRange {R W_rest : RegionName → Nat → Prop} {bounds : RegionBounds}
    {idx : RegName} {start stop step : Nat} {body rest : List Stmt} {s : BlockState}
    {Inv : BlockState → Prop} {fp : WriteFootprint} {W_iter : Nat → RegionName → Nat → Prop}
    {P : BlockState → Prop}
    (hstep : 0 < step) (hInv : Inv s)
    (hbody : ∀ c st, c < stop → Inv st →
      StepFull R bounds body (st.setReg idx .nat [] (Tile.scalar c))
        (fun s' => Inv s' ∧ ∀ r o, ¬ fp (r, o) → s'.mem r o = st.mem r o) (W_iter c))
    (hrest : ∀ s₁, Inv s₁ → (∀ r o, ¬ fp (r, o) → s₁.mem r o = s.mem r o) →
      StepFull R bounds rest s₁ P W_rest) :
    StepFull R bounds (.forRange idx start stop step body :: rest) s P
      (fun r o => (∃ k, start + k * step < stop ∧ W_iter (start + k * step) r o) ∨ W_rest r o) := by
  obtain ⟨⟨s₁, hLoop, hInv1, hPres1, hLocLoop⟩, hSafeLoop⟩ :=
    stepForRangeAux_full (R := R) (idx := idx) (cur := start) (stop := stop) (step := step)
      (body := body) (bounds := bounds) (Inv := Inv) (fp := fp) (W_iter := W_iter) hstep hbody s hInv
  obtain ⟨⟨F, hEx, hP, hLocRest⟩, hSafeRest⟩ := hrest s₁ hInv1 hPres1
  have h1 : stepStmt (.forRange idx start stop step body) s = some s₁ := by
    simpa [stepStmt] using hLoop
  have hs1 : (Stmt.forRange idx start stop step body).TraceSafe bounds s := by
    simpa [Stmt.TraceSafe] using hSafeLoop
  refine ⟨⟨F, ?_, hP, fun Q hRQ s' hAg => ?_⟩,
    Stmt.TraceSafeList.cons_intro hs1 (fun t ht => by rw [h1, Option.some.injEq] at ht; subst ht; exact hSafeRest)⟩
  · rw [stepStmts.cons_some h1]; exact hEx
  · obtain ⟨s₁', hLoop', hAg1⟩ := hLocLoop Q hRQ s' hAg
    have h1' : stepStmt (.forRange idx start stop step body) s' = some s₁' := by
      simpa [stepStmt] using hLoop'
    obtain ⟨F', hEx', hAg'⟩ := hLocRest
      (fun r o => Q r o ∨ ∃ k, start + k * step < stop ∧ W_iter (start + k * step) r o)
      (fun r o hr => Or.inl (hRQ r o hr)) s₁' hAg1
    refine ⟨F', ?_, agreeOn_mono (fun r o h => ?_) hAg'⟩
    · rw [stepStmts.cons_some h1']; exact hEx'
    · rcases h with hq | hwl | hwr
      · exact Or.inl (Or.inl hq)
      · exact Or.inl (Or.inr hwl)
      · exact Or.inr hwr

/-! ### Generic whole-grid `GridStructural` bundle -/

/-- Purely structural whole-grid verification bundle for a `ComputeKernel` over a
launch grid `g` with per-program write footprints `fp`, per-program read domains
`readDom`, and region bounds `bounds`.
Makes zero floating-point value, rounding, NaN, or tie claims. -/
structure GridStructural (ck : ComputeKernel) (g : Grid)
    (fp : GridIndex g → WriteFootprint)
    (readDom : GridIndex g → RegionName → Nat → Prop)
    (bounds : RegionBounds) (s : BlockState) : Prop where
  toAlgorithm_ok : ck.toAlgorithm? = Except.ok ck.toAlgKernel
  launch_exists : ∃ F, Nonempty (Kernel.GridLaunchedOrdinary ck.toAlgKernel g s F)
  writes_disjoint : ∀ i₁ i₂ : GridIndex g, i₁ ≠ i₂ → WriteFootprint.disjoint (fp i₁) (fp i₂)
  frame_outside : ∀ F, Kernel.GridLaunchedOrdinary ck.toAlgKernel g s F →
    ∀ r o, (∀ i : GridIndex g, ¬ fp i (r, o)) → F.mem r o = s.mem r o
  trace_safe : ∀ i : GridIndex g, ck.toAlgKernel.TraceSafe bounds (s.withGridIndex i)
  exec_locality : ∀ i : GridIndex g, ∀ s', s.AgreeOn bounds.Window s' →
    OptionRel (BlockState.AgreeOn bounds.Window)
      (exec ck.toAlgKernel (s.withGridIndex i))
      (exec ck.toAlgKernel (s'.withGridIndex i))
  merged_locality : ∀ F s' F',
    Kernel.GridLaunchedOrdinary ck.toAlgKernel g s F →
    Kernel.GridLaunchedOrdinary ck.toAlgKernel g s' F' →
    s.AgreeOn bounds.Window s' →
    ∀ r o, bounds.Window r o → F.mem r o = F'.mem r o
  read_locality : ∀ i : GridIndex g, ∀ s', s.AgreeOn (readDom i) s' →
    ∃ F F', exec ck.toAlgKernel (s.withGridIndex i) = some F ∧
      exec ck.toAlgKernel (s'.withGridIndex i) = some F' ∧
      ∀ r o, fp i (r, o) → F.mem r o = F'.mem r o
  merged_read_locality : ∀ i : GridIndex g, ∀ F s' F',
    Kernel.GridLaunchedOrdinary ck.toAlgKernel g s F →
    Kernel.GridLaunchedOrdinary ck.toAlgKernel g s' F' →
    s.AgreeOn (readDom i) s' →
    ∀ r o, fp i (r, o) → F.mem r o = F'.mem r o

private theorem agreeOn_withGridIndex {P : RegionName → Nat → Prop} {g : Grid}
    {s₁ s₂ : BlockState} (h : s₁.AgreeOn P s₂) (idx : GridIndex g) :
    (s₁.withGridIndex idx).AgreeOn P (s₂.withGridIndex idx) := by
  obtain ⟨hmem, hregs, _, hundef, _⟩ := h
  exact ⟨hmem, hregs, rfl, hundef, rfl⟩

private noncomputable def mkGridFrames {k : Kernel} {g : Grid} {s : BlockState}
    (fp : GridIndex g → WriteFootprint)
    (hExec : ∀ i : GridIndex g,
      ∃ F, exec k (s.withGridIndex i) = some F ∧
        ∀ r o, ¬ fp i (r, o) → F.mem r o = s.mem r o) :
    Kernel.GridFrames k g s :=
  fun i =>
    { final := (hExec i).choose
      writes := fp i
      h_exec := (hExec i).choose_spec.1
      h_writeWithin := fun r o hnot => ((hExec i).choose_spec.2 r o hnot).symm }

private theorem ordinary_frame_outside {k : Kernel} {g : Grid} {s F : BlockState}
    (fp : GridIndex g → WriteFootprint)
    (hExec : ∀ i : GridIndex g,
      ∃ F', exec k (s.withGridIndex i) = some F' ∧
        ∀ r o, ¬ fp i (r, o) → F'.mem r o = s.mem r o)
    (hL : Kernel.GridLaunchedOrdinary k g s F)
    {r : RegionName} {o : Nat}
    (hout : ∀ i : GridIndex g, ¬ fp i (r, o)) :
    F.mem r o = s.mem r o := by
  by_cases hfp : Kernel.GridWriteFootprint hL.frames (r, o)
  · obtain ⟨m, hm⟩ := hfp
    obtain ⟨Fm, hExm, hPresm⟩ := hExec m
    have hEq := (hL.frames m).h_exec
    rw [hExm, Option.some.injEq] at hEq
    rw [hL.observeOrdinaryCell m r o hm, ← hEq, hPresm r o (hout m)]
  · exact hL.observeUnwrittenCell r o hfp

private theorem ordinary_observe_active_cell {k : Kernel} {g : Grid} {s F : BlockState}
    {r : RegionName} {o : Nat} (i : GridIndex g)
    (hL : Kernel.GridLaunchedOrdinary k g s F)
    (hOther : ∀ m : GridIndex g, m ≠ i → (hL.frames m).final.mem r o = s.mem r o) :
    F.mem r o = (hL.frames i).final.mem r o := by
  by_cases hw : (hL.frames i).writes (r, o)
  · exact hL.observeOrdinaryCell i r o hw
  · have hEqS : s.mem r o = (hL.frames i).final.mem r o :=
      (Kernel.execFrame_mem_eq_initial_of_not_writes i (hL.frames i) r o hw).symm
    by_cases hfp : Kernel.GridWriteFootprint hL.frames (r, o)
    · obtain ⟨m, hm⟩ := hfp
      have hmi : m ≠ i := fun h => hw (h ▸ hm)
      rw [hL.observeOrdinaryCell m r o hm, hOther m hmi, hEqS]
    · rw [hL.observeUnwrittenCell r o hfp, hEqS]

private theorem mkGridStructural {ck : ComputeKernel} {g : Grid}
    {fp : GridIndex g → WriteFootprint}
    {readDom : GridIndex g → RegionName → Nat → Prop}
    {bounds : RegionBounds} {s : BlockState}
    (hAlg : ck.toAlgorithm? = Except.ok ck.toAlgKernel)
    (hDisj : ∀ i₁ i₂ : GridIndex g, i₁ ≠ i₂ → WriteFootprint.disjoint (fp i₁) (fp i₂))
    (hFramesAll : ∀ s' : BlockState, s'.regs = s.regs →
      ∀ m : GridIndex g, ∃ Fm', exec ck.toAlgKernel (s'.withGridIndex m) = some Fm' ∧
        ∀ r o, ¬ fp m (r, o) → Fm'.mem r o = s'.mem r o)
    (hStep : ∀ i : GridIndex g,
      StepFull (readDom i) bounds ck.toAlgKernel.body (s.withGridIndex i)
        (fun F => ∀ r o, ¬ fp i (r, o) → F.mem r o = s.mem r o)
        (fun r o => fp i (r, o))) :
    GridStructural ck g fp readDom bounds s := by
  have hExec : ∀ i : GridIndex g,
      ∃ F, exec ck.toAlgKernel (s.withGridIndex i) = some F ∧
        ∀ r o, ¬ fp i (r, o) → F.mem r o = s.mem r o := fun i => by
    obtain ⟨F, hEx, hPres, _⟩ := (hStep i).1
    exact ⟨F, hEx, hPres⟩
  have hSafe : ∀ i : GridIndex g, ck.toAlgKernel.TraceSafe bounds (s.withGridIndex i) :=
    fun i => (hStep i).2
  have hReadLoc : ∀ i : GridIndex g, ∀ s', s.AgreeOn (readDom i) s' →
      ∃ F F', exec ck.toAlgKernel (s.withGridIndex i) = some F ∧
        exec ck.toAlgKernel (s'.withGridIndex i) = some F' ∧
        ∀ r o, fp i (r, o) → F.mem r o = F'.mem r o := by
    intro i s' hAg
    obtain ⟨F, hEx, _, hLoc⟩ := (hStep i).1
    obtain ⟨F', hEx', hAg'⟩ := hLoc (readDom i) (fun _ _ h => h) (s'.withGridIndex i)
      (agreeOn_withGridIndex hAg i)
    exact ⟨F, F', hEx, hEx', fun r o hfp => hAg'.mem (Or.inr hfp)⟩
  refine
    { toAlgorithm_ok := hAlg
      launch_exists := ⟨_, ⟨⟨mkGridFrames fp hExec, hDisj, rfl⟩⟩⟩
      writes_disjoint := hDisj
      frame_outside := fun F hL r o hout => ordinary_frame_outside fp hExec hL hout
      trace_safe := hSafe
      exec_locality := fun i s' hAg =>
        exec_agreeOn bounds ck.toAlgKernel (s.withGridIndex i) (s'.withGridIndex i)
          (hSafe i) (agreeOn_withGridIndex hAg i)
      merged_locality := ?_
      read_locality := hReadLoc
      merged_read_locality := ?_ }
  · intro F s' F' hL hL' hAg r o hW
    have hMatch (m : GridIndex g) :
        (hL.frames m).final.mem r o = (hL'.frames m).final.mem r o := by
      have hRel := exec_agreeOn bounds ck.toAlgKernel (s.withGridIndex m) (s'.withGridIndex m)
        (hSafe m) (agreeOn_withGridIndex hAg m)
      rw [(hL.frames m).h_exec, (hL'.frames m).h_exec] at hRel
      cases hRel with
      | some hFinalAg => exact hFinalAg.mem hW
    by_cases hex : ∃ i : GridIndex g, fp i (r, o)
    · obtain ⟨i, hi⟩ := hex
      have hOtherS : ∀ m : GridIndex g, m ≠ i → (hL.frames m).final.mem r o = s.mem r o := by
        intro m hmi
        obtain ⟨Fm, hExm, hPresm⟩ := hExec m
        have hEq := (hL.frames m).h_exec
        rw [hExm, Option.some.injEq] at hEq
        rw [← hEq]
        exact hPresm r o (fun hfm => hDisj m i hmi (r, o) hfm hi)
      have hOtherS' : ∀ m : GridIndex g, m ≠ i → (hL'.frames m).final.mem r o = s'.mem r o := by
        intro m hmi
        rw [← hMatch m, hOtherS m hmi, hAg.mem hW]
      have hObsS := ordinary_observe_active_cell i hL hOtherS
      have hObsS' := ordinary_observe_active_cell i hL' hOtherS'
      rw [hObsS, hObsS', hMatch i]
    · have hAllNot : ∀ m : GridIndex g, ¬ fp m (r, o) := fun m hm => hex ⟨m, hm⟩
      have hFS : F.mem r o = s.mem r o := ordinary_frame_outside fp hExec hL hAllNot
      have hFS' : F'.mem r o = s'.mem r o := by
        by_cases hfp' : Kernel.GridWriteFootprint hL'.frames (r, o)
        · obtain ⟨m, hm⟩ := hfp'
          obtain ⟨Fm, hExm, hPresm⟩ := hExec m
          have hEq := (hL.frames m).h_exec
          rw [hExm, Option.some.injEq] at hEq
          rw [hL'.observeOrdinaryCell m r o hm, ← hMatch m, ← hEq, hPresm r o (hAllNot m), hAg.mem hW]
        · exact hL'.observeUnwrittenCell r o hfp'
      rw [hFS, hFS', hAg.mem hW]
  · intro i F s' F' hL hL' hAg r o hfp
    obtain ⟨Fi, Fi', hExi, hExi', hEqCell⟩ := hReadLoc i s' hAg
    have hOtherS : ∀ m : GridIndex g, m ≠ i → (hL.frames m).final.mem r o = s.mem r o := by
      intro m hmi
      obtain ⟨Fm, hExm, hPresm⟩ := hExec m
      have hEq := (hL.frames m).h_exec
      rw [hExm, Option.some.injEq] at hEq
      rw [← hEq]
      exact hPresm r o (fun hfm => hDisj m i hmi (r, o) hfm hfp)
    have hOtherS' : ∀ m : GridIndex g, m ≠ i → (hL'.frames m).final.mem r o = s'.mem r o := by
      intro m hmi
      obtain ⟨Fm', hExm', hPresm'⟩ := hFramesAll s' hAg.regs.symm m
      have hEq := (hL'.frames m).h_exec
      rw [hExm', Option.some.injEq] at hEq
      rw [← hEq]
      exact hPresm' r o (fun hfm => hDisj m i hmi (r, o) hfm hfp)
    have hObsS := ordinary_observe_active_cell i hL hOtherS
    have hObsS' := ordinary_observe_active_cell i hL' hOtherS'
    have hEqI := (hL.frames i).h_exec
    rw [hExi, Option.some.injEq] at hEqI
    have hEqI' := (hL'.frames i).h_exec
    rw [hExi', Option.some.injEq] at hEqI'
    rw [hObsS, hObsS', ← hEqI, ← hEqI']
    exact hEqCell r o hfp

/-! ### Reusable arithmetic disjointness helpers -/

private theorem div_mod_unique {M a₁ b₁ a₂ b₂ : Nat}
    (hb₁ : b₁ < M) (hb₂ : b₂ < M) (h : a₁ * M + b₁ = a₂ * M + b₂) :
    a₁ = a₂ ∧ b₁ = b₂ := by
  have hM : 0 < M := Nat.lt_of_le_of_lt (Nat.zero_le _) hb₁
  have hdiv := congrArg (· / M) h
  dsimp only at hdiv
  rw [Nat.mul_comm a₁ M, Nat.mul_comm a₂ M, Nat.mul_add_div hM, Nat.mul_add_div hM,
    Nat.div_eq_of_lt hb₁, Nat.div_eq_of_lt hb₂, Nat.add_zero, Nat.add_zero] at hdiv
  exact ⟨hdiv, by subst hdiv; omega⟩

private theorem forRange_covers_all {N B : Nat} (hB : 0 < B) {col : Nat} (hcol : col < N) :
    ∃ k : Nat, 0 + k * B < N ∧ ∃ j : Fin B, 0 + k * B + j.val < N ∧ 0 + k * B + j.val = col := by
  refine ⟨col / B, ?_, ⟨col % B, Nat.mod_lt col hB⟩, ?_, ?_⟩
  · have hmul : (col / B) * B ≤ col := Nat.div_mul_le_self col B
    omega
  · dsimp only
    have hdiv := Nat.div_add_mod col B
    rw [Nat.mul_comm] at hdiv
    omega
  · dsimp only
    have hdiv := Nat.div_add_mod col B
    rw [Nat.mul_comm] at hdiv
    omega

/-! ### Row 1: `rmsnorm_fused` -/

/-- Active write footprint of one row program in `rmsnorm_fused` and `rmsnorm_fused_llama`:
region `Y` at offsets `row * stride + col` for `col < N`. -/
def rmsnormRowFootprint (Y : RegionName) (stride N row : Nat) : WriteFootprint :=
  fun a => a.1 = Y ∧ ∃ col : Nat, col < N ∧ a.2 = row * stride + col

/-- Per-program read domain of one row program in `rmsnorm_fused` and `rmsnorm_fused_llama`:
row `row` of `X` (`row * stride + col` for `col < N`) and the weight vector `W[0..N-1]`. -/
def rmsnormRowReadDom (X W : RegionName) (stride N row : Nat) (r : RegionName) (o : Nat) : Prop :=
  (r = X ∧ ∃ col : Nat, col < N ∧ o = row * stride + col) ∨ (r = W ∧ o < N)

private theorem rmsnormRowFootprint_disjoint {rows : Nat} (Y : RegionName)
    (stride N : Nat) (hStride : N ≤ stride) :
    ∀ i₁ i₂ : GridIndex (grid1D rows), i₁ ≠ i₂ →
      WriteFootprint.disjoint
        (rmsnormRowFootprint Y stride N (pid0 i₁).val)
        (rmsnormRowFootprint Y stride N (pid0 i₂).val) := by
  intro i₁ i₂ hne ⟨r, o⟩ ⟨_, c₁, hc₁, h₁⟩ ⟨_, c₂, hc₂, h₂⟩
  have ⟨hrow, _⟩ := div_mod_unique (Nat.lt_of_lt_of_le hc₁ hStride)
    (Nat.lt_of_lt_of_le hc₂ hStride) (h₁.symm.trans h₂)
  exact hne (pid0_injective (Fin.ext hrow))

private theorem rmsnorm_fused_toAlgorithm_ok (X Y W : RegionName) (N B : Nat) :
    (VeriTile.Bench.Repairs.RmsnormFused.sourceKernel X Y W N B).toAlgorithm? =
      Except.ok (VeriTile.Bench.Repairs.RmsnormFused.sourceKernel X Y W N B).toAlgKernel := by
  simp [VeriTile.Bench.Repairs.RmsnormFused.sourceKernel]

private theorem rmsnorm_fused_step (X Y W : RegionName) (N B : Nat) (bounds : RegionBounds)
    (hB : 0 < B) (s : BlockState)
    (hEps : ∃ v, s.regs .real [] "eps" = some v)
    (hBoundsX : ∀ col, col < N → s.pids 0 * N + col < bounds X)
    (hBoundsW : ∀ col, col < N → col < bounds W)
    (hBoundsY : ∀ col, col < N → s.pids 0 * N + col < bounds Y) :
    StepFull (rmsnormRowReadDom X W N N (s.pids 0)) bounds
      (VeriTile.Bench.Repairs.RmsnormFused.sourceKernel X Y W N B).toAlgKernel.body s
      (fun F => ∀ r o, ¬ rmsnormRowFootprint Y N N (s.pids 0) (r, o) → F.mem r o = s.mem r o)
      (fun r o => rmsnormRowFootprint Y N N (s.pids 0) (r, o)) := by
  obtain ⟨veps, hveps⟩ := hEps
  simp only [VeriTile.Bench.Repairs.RmsnormFused.sourceKernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeDType.eraseDType, Except.bind, bind]
  -- row, Y, X, _var
  refine stepFull_assign_pure (by simp [evalOp, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.bop, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.bop, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun v0 => ?_
  let Inv1 (st : BlockState) : Prop :=
    st.regs .ptr [] "X" = some (Tile.scalar (X, s.pids 0 * N)) ∧
    st.regs .ptr [] "Y" = some (Tile.scalar (Y, s.pids 0 * N)) ∧
    st.regs .real [] "eps" = some veps ∧
    (∃ vvar, st.regs .real [B] "_var" = some vvar)
  refine stepFull_weaken_W
    (stepFull_forRange (Inv := Inv1) (fp := fun _ => False) (W_iter := fun _ _ _ => False) hB
      ⟨by simp [Tile.scalar, -Tile.scalar_eta], by simp [Tile.scalar, -Tile.scalar_eta],
       by simpa using hveps, ⟨v0, by simp⟩⟩ ?_ ?_)
    (fun _ _ h => Or.inr h)
  · intro c st _ ⟨hX, hY, hE, vvar, hV⟩
    refine stepFull_assign_pure (by simp [Tile.bop, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, Tile.vec]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
    refine stepFull_assign_load (by simp [evalOp, hX]) ?_ ?_ fun _ => ?_
    · simp [Op.SafeAt, MaskOpt.Active, evalOp, hX, Tile.cop,
        ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
      intro i hlt
      exact hBoundsX (c + i.val) hlt
    · refine readsOnly_load_ptr_maskOther (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt])
        (fun _ => by simp [Op.SafeAt]) fun vAddr vm hA hM i hAct => ?_
      simp [evalOp, hX, Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
        Tile.scalar, -Tile.scalar_eta] at hA hM
      subst hA; subst hM
      exact Or.inl ⟨rfl, c + i.1.val, by simpa using hAct, rfl⟩
    refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
    refine stepFull_assign_opaque (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
    refine stepFull_assign_opaque (by simp [hV]) (fun _ => by simp [Op.SafeAt]) fun vnew => ?_
    exact stepFull_nil ⟨⟨by simpa using hX, by simpa using hY, by simpa using hE, ⟨vnew, by simp⟩⟩,
      fun _ _ _ => rfl⟩
  · intro s2 ⟨hX2, hY2, hE2, vvar2, hV2⟩ hPresL1
    refine stepFull_assign_opaque (by simp [hV2]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
    refine stepFull_assign_opaque (by simp [evalOp, hE2]) (fun _ => by simp [Op.SafeAt]) fun vr0 => ?_
    let Inv2 (st : BlockState) : Prop :=
      st.regs .ptr [] "X" = some (Tile.scalar (X, s.pids 0 * N)) ∧
      st.regs .ptr [] "Y" = some (Tile.scalar (Y, s.pids 0 * N)) ∧
      (∃ vr, st.regs .real [] "rstd" = some vr)
    let W_iter2 (c : Nat) (r : RegionName) (o : Nat) : Prop :=
      r = Y ∧ ∃ j : Fin B, c + j.val < N ∧ o = s.pids 0 * N + (c + j.val)
    refine stepFull_weaken_W
      (stepFull_forRange (Inv := Inv2) (fp := rmsnormRowFootprint Y N N (s.pids 0))
        (W_iter := W_iter2) (W_rest := fun _ _ => False) hB
        ⟨by simpa using hX2, by simpa using hY2, ⟨vr0, by simp⟩⟩ ?_ ?_) ?_
    · intro c st _ ⟨hX, hY, vr, hR⟩
      refine stepFull_assign_pure (by simp [Tile.bop, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, Tile.vec]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
      refine stepFull_assign_pure (by simp [Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
      refine stepFull_assign_load (by simp [evalOp]) ?_ ?_ fun _ => ?_
      · simp [Op.SafeAt, MaskOpt.Active]
        intro i hlt
        exact hBoundsW (c + i.val) hlt
      · refine readsOnly_load_region_mask (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt])
          fun vOff vm hA hM i hAct => ?_
        simp [Tile.scalar, -Tile.scalar_eta] at hA hM
        subst hA; subst hM
        exact Or.inr ⟨rfl, by simpa using hAct⟩
      refine stepFull_assign_load (by simp [evalOp, hX]) ?_ ?_ fun _ => ?_
      · simp [Op.SafeAt, MaskOpt.Active, evalOp, hX,
          Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
        intro i hlt
        exact hBoundsX (c + i.val) hlt
      · refine readsOnly_load_ptr_maskOther (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt])
          (fun _ => by simp [Op.SafeAt]) fun vAddr vm hA hM i hAct => ?_
        simp [evalOp, hX, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta] at hA hM
        subst hA; subst hM
        exact Or.inl ⟨rfl, c + i.1.val, by simpa using hAct, rfl⟩
      refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
      refine stepFull_assign_opaque (by simp [hR]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
      refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
      refine stepFull_weaken_W
        (stepFull_store_ptr_mask (W₁ := W_iter2 c) (W₂ := fun _ _ => False)
          (by simp [stepStmt, evalOp, hY, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl)
          ?_ (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt])
          ?_ ?_) (fun _ _ h => Or.inl h)
      · simp [Stmt.TraceSafe, Op.SafeAt, MemAccess.SafeAt, MaskOpt.SafeAt,
          MaskOpt.Active, evalOp, hY,
          Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
        intro i hlt
        exact hBoundsY (c + i.val) hlt
      · intro vAddr vm hA hM r o ⟨hr, j, hj, ho⟩
        simp [evalOp, hY, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta] at hA hM
        subst hA; subst hM
        exact ⟨(j, PUnit.unit), by simpa using hj, Prod.ext hr.symm ho.symm⟩
      · refine stepFull_nil ⟨⟨?_, ?_, ?_⟩, fun r o hnot => ?_⟩
        · simpa [foldl_writeMemTyped_regs] using hX
        · simpa [foldl_writeMemTyped_regs] using hY
        · exact ⟨vr, by simpa [foldl_writeMemTyped_regs] using hR⟩
        · apply (foldl_writeMemTyped_preserve (TileShape.allIndices [B])
            (fun i : TileIndex [B] => c + i.1.val < N) .real Y
            (fun i => s.pids 0 * N + (c + i.1.val)) _ r o ?_ _).trans rfl
          intro i _ hlt ⟨hr, ho⟩
          exact hnot ⟨hr, c + i.1.val, hlt, ho⟩
    · intro F _ hPresL2
      exact stepFull_nil fun r o hnot => by
        rw [hPresL2 r o hnot]
        simpa using hPresL1 r o (fun h => h)
    · intro r o ⟨hr, col, hcol, ho⟩
      obtain ⟨k, hklt, j, hjlt, hjeq⟩ := forRange_covers_all hB hcol
      exact Or.inl ⟨k, hklt, hr, j, hjlt, by rw [hjeq]; exact ho⟩

/-- Row 1 (`rmsnorm_fused`): explicit per-program write frames over a 1D row grid. -/
noncomputable def rmsnorm_fused_frames (X Y W : RegionName) (rows N B : Nat)
    (hB : 0 < B) (s : BlockState) (hEps : ∃ v, s.regs .real [] "eps" = some v) :
    Kernel.GridFrames
      (VeriTile.Bench.Repairs.RmsnormFused.sourceKernel X Y W N B).toAlgKernel
      (grid1D rows) s :=
  mkGridFrames (fun i => rmsnormRowFootprint Y N N (pid0 i).val) fun i => by
    let bounds : RegionBounds := fun _ => rows * N + N + 1
    have hrow : (pid0 i).val < rows := (pid0 i).isLt
    have hbound : ∀ col, col < N → (pid0 i).val * N + col < rows * N := by
      intro col hcol
      have h1 : ((pid0 i).val + 1) * N ≤ rows * N := Nat.mul_le_mul_right N hrow
      rw [Nat.add_mul, Nat.one_mul] at h1
      omega
    obtain ⟨F, hEx, hPres, _⟩ := (rmsnorm_fused_step X Y W N B bounds hB (s.withGridIndex i) hEps
      (fun col hc => by rw [withGridIndex_pids_zero]; dsimp only [bounds]; have := hbound col hc; omega)
      (fun col hc => by dsimp only [bounds]; omega)
      (fun col hc => by rw [withGridIndex_pids_zero]; dsimp only [bounds]; have := hbound col hc; omega)).1
    rw [withGridIndex_pids_zero] at hPres
    exact ⟨F, hEx, fun r o hnot => (hPres r o hnot).trans rfl⟩

/-- Row 1 (`rmsnorm_fused`): distinct row programs have disjoint write footprints. -/
theorem rmsnorm_fused_writes_disjoint (X Y W : RegionName) (rows N B : Nat)
    (hB : 0 < B) (s : BlockState) (hEps : ∃ v, s.regs .real [] "eps" = some v) :
    Kernel.GridWritesDisjoint (rmsnorm_fused_frames X Y W rows N B hB s hEps) :=
  rmsnormRowFootprint_disjoint Y N N (Nat.le_refl N)

/-- Row 1 (`rmsnorm_fused`): purely structural whole-grid verification of
`RmsnormFused.sourceKernel` over `grid1D rows` with runtime FP32 scalar `eps` bound
in `s.regs`, including per-program read-domain locality on `rmsnormRowReadDom`. -/
theorem rmsnorm_fused_structural (X Y W : RegionName) (rows N B : Nat)
    (bounds : RegionBounds) (hB : 0 < B) (s : BlockState)
    (hEps : ∃ v, s.regs .real [] "eps" = some v)
    (hBoundsX : rows * N ≤ bounds X) (hBoundsW : N ≤ bounds W)
    (hBoundsY : rows * N ≤ bounds Y) :
    GridStructural (VeriTile.Bench.Repairs.RmsnormFused.sourceKernel X Y W N B)
      (grid1D rows) (fun i => rmsnormRowFootprint Y N N (pid0 i).val)
      (fun i => rmsnormRowReadDom X W N N (pid0 i).val) bounds s :=
  mkGridStructural (rmsnorm_fused_toAlgorithm_ok X Y W N B)
    (rmsnormRowFootprint_disjoint Y N N (Nat.le_refl N))
    (fun s' hregs m =>
      let f := rmsnorm_fused_frames X Y W rows N B hB s' (by simpa [hregs] using hEps) m
      ⟨f.final, f.h_exec, fun r o h => (f.h_writeWithin r o h).symm⟩)
    fun i => by
      have hrow : (pid0 i).val < rows := (pid0 i).isLt
      have hbound : ∀ col, col < N → (pid0 i).val * N + col < rows * N := by
        intro col hcol
        have h1 : ((pid0 i).val + 1) * N ≤ rows * N := Nat.mul_le_mul_right N hrow
        rw [Nat.add_mul, Nat.one_mul] at h1
        omega
      have h := rmsnorm_fused_step X Y W N B bounds hB (s.withGridIndex i) hEps
        (fun col hc => by rw [withGridIndex_pids_zero]; exact Nat.lt_of_lt_of_le (hbound col hc) hBoundsX)
        (fun col hc => Nat.lt_of_lt_of_le hc hBoundsW)
        (fun col hc => by rw [withGridIndex_pids_zero]; exact Nat.lt_of_lt_of_le (hbound col hc) hBoundsY)
      simpa [withGridIndex_pids_zero] using h

/-! ### Row 2: `rmsnorm_fused_llama` -/

private theorem rmsnorm_fused_llama_runtime_toAlgorithm_ok (X Y W : RegionName) (N B stride : Nat) :
    (VeriTile.Bench.Repairs.RmsnormFusedLlama.runtimeKernel X Y W N B stride).toAlgorithm? =
      Except.ok (VeriTile.Bench.Repairs.RmsnormFusedLlama.runtimeKernel X Y W N B stride).toAlgKernel := by
  simp [VeriTile.Bench.Repairs.RmsnormFusedLlama.runtimeKernel]

private theorem rmsnorm_fused_llama_toAlgorithm_ok (X Y W : RegionName) (N B : Nat) (eps : ℝ) :
    (VeriTile.Bench.Repairs.RmsnormFusedLlama.kernel X Y W N B eps).toAlgorithm? =
      Except.ok (VeriTile.Bench.Repairs.RmsnormFusedLlama.kernel X Y W N B eps).toAlgKernel := by
  simp [VeriTile.Bench.Repairs.RmsnormFusedLlama.kernel,
    VeriTile.Bench.Repairs.RmsnormFusedLlama.runtimeKernel]

private theorem rmsnorm_fused_llama_runtime_step (X Y W : RegionName) (N B stride : Nat)
    (bounds : RegionBounds) (hB : 0 < B) (s : BlockState)
    (hEps : ∃ v, s.regs .real [] "eps" = some v)
    (hBoundsX : ∀ col, col < N → s.pids 0 * stride + col < bounds X)
    (hBoundsW : ∀ col, col < N → col < bounds W)
    (hBoundsY : ∀ col, col < N → s.pids 0 * stride + col < bounds Y) :
    StepFull (rmsnormRowReadDom X W stride N (s.pids 0)) bounds
      (VeriTile.Bench.Repairs.RmsnormFusedLlama.runtimeKernel X Y W N B stride).toAlgKernel.body s
      (fun F => ∀ r o, ¬ rmsnormRowFootprint Y stride N (s.pids 0) (r, o) → F.mem r o = s.mem r o)
      (fun r o => rmsnormRowFootprint Y stride N (s.pids 0) (r, o)) := by
  obtain ⟨veps, hveps⟩ := hEps
  simp only [VeriTile.Bench.Repairs.RmsnormFusedLlama.runtimeKernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeDType.eraseDType, Except.bind, bind]
  refine stepFull_assign_pure (by simp; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.bop, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.bop, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun v0 => ?_
  let Inv1 (st : BlockState) : Prop :=
    st.regs .ptr [] "X" = some (Tile.scalar (X, s.pids 0 * stride)) ∧
    st.regs .ptr [] "Y" = some (Tile.scalar (Y, s.pids 0 * stride)) ∧
    st.regs .real [] "eps" = some veps ∧
    (∃ vvar, st.regs .real [B] "_var" = some vvar)
  refine stepFull_weaken_W
    (stepFull_forRange (Inv := Inv1) (fp := fun _ => False) (W_iter := fun _ _ _ => False) hB
      ⟨by simp [Tile.scalar, -Tile.scalar_eta], by simp [Tile.scalar, -Tile.scalar_eta],
       by simpa using hveps, ⟨v0, by simp⟩⟩ ?_ ?_)
    (fun _ _ h => Or.inr h)
  · intro c st _ ⟨hX, hY, hE, vvar, hV⟩
    refine stepFull_assign_pure (by simp [Tile.bop, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, Tile.vec]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
    refine stepFull_assign_load (by simp [evalOp, hX]) ?_ ?_ fun _ => ?_
    · simp [Op.SafeAt, MaskOpt.Active, evalOp, hX, Tile.cop,
        ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
      intro i hlt
      exact hBoundsX (c + i.val) hlt
    · refine readsOnly_load_ptr_maskOther (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt])
        (fun _ => by simp [Op.SafeAt]) fun vAddr vm hA hM i hAct => ?_
      simp [evalOp, hX, Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
        Tile.scalar, -Tile.scalar_eta] at hA hM
      subst hA; subst hM
      exact Or.inl ⟨rfl, c + i.1.val, by simpa using hAct, rfl⟩
    refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
    refine stepFull_assign_opaque (by simp [hV]) (fun _ => by simp [Op.SafeAt]) fun vnew => ?_
    exact stepFull_nil ⟨⟨by simpa using hX, by simpa using hY, by simpa using hE, ⟨vnew, by simp⟩⟩,
      fun _ _ _ => rfl⟩
  · intro s2 ⟨hX2, hY2, hE2, vvar2, hV2⟩ hPresL1
    refine stepFull_assign_opaque (by simp [hV2]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
    refine stepFull_assign_opaque (by simp [evalOp, hE2]) (fun _ => by simp [Op.SafeAt]) fun vr0 => ?_
    let Inv2 (st : BlockState) : Prop :=
      st.regs .ptr [] "X" = some (Tile.scalar (X, s.pids 0 * stride)) ∧
      st.regs .ptr [] "Y" = some (Tile.scalar (Y, s.pids 0 * stride)) ∧
      (∃ vr, st.regs .real [] "rstd" = some vr)
    let W_iter2 (c : Nat) (r : RegionName) (o : Nat) : Prop :=
      r = Y ∧ ∃ j : Fin B, c + j.val < N ∧ o = s.pids 0 * stride + (c + j.val)
    refine stepFull_weaken_W
      (stepFull_forRange (Inv := Inv2) (fp := rmsnormRowFootprint Y stride N (s.pids 0))
        (W_iter := W_iter2) (W_rest := fun _ _ => False) hB
        ⟨by simpa using hX2, by simpa using hY2, ⟨vr0, by simp⟩⟩ ?_ ?_) ?_
    · intro c st _ ⟨hX, hY, vr, hR⟩
      refine stepFull_assign_pure (by simp [Tile.bop, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, Tile.vec]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
      refine stepFull_assign_pure (by simp [Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
      refine stepFull_assign_load (by simp [evalOp]) ?_ ?_ fun _ => ?_
      · simp [Op.SafeAt, MaskOpt.Active]
        intro i hlt
        exact hBoundsW (c + i.val) hlt
      · refine readsOnly_load_region_mask (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt])
          fun vOff vm hA hM i hAct => ?_
        simp [Tile.scalar, -Tile.scalar_eta] at hA hM
        subst hA; subst hM
        exact Or.inr ⟨rfl, by simpa using hAct⟩
      refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
      refine stepFull_assign_load (by simp [evalOp, hX]) ?_ ?_ fun _ => ?_
      · simp [Op.SafeAt, MaskOpt.Active, evalOp, hX,
          Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
        intro i hlt
        exact hBoundsX (c + i.val) hlt
      · refine readsOnly_load_ptr_maskOther (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt])
          (fun _ => by simp [Op.SafeAt]) fun vAddr vm hA hM i hAct => ?_
        simp [evalOp, hX, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta] at hA hM
        subst hA; subst hM
        exact Or.inl ⟨rfl, c + i.1.val, by simpa using hAct, rfl⟩
      refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
      refine stepFull_assign_opaque (by simp [hR]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
      refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
      refine stepFull_weaken_W
        (stepFull_store_ptr_mask (W₁ := W_iter2 c) (W₂ := fun _ _ => False)
          (by simp [stepStmt, evalOp, hY, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl)
          ?_ (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt])
          ?_ ?_) (fun _ _ h => Or.inl h)
      · simp [Stmt.TraceSafe, Op.SafeAt, MemAccess.SafeAt, MaskOpt.SafeAt,
          MaskOpt.Active, evalOp, hY,
          Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
        intro i hlt
        exact hBoundsY (c + i.val) hlt
      · intro vAddr vm hA hM r o ⟨hr, j, hj, ho⟩
        simp [evalOp, hY, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta] at hA hM
        subst hA; subst hM
        exact ⟨(j, PUnit.unit), by simpa using hj, Prod.ext hr.symm ho.symm⟩
      · refine stepFull_nil ⟨⟨?_, ?_, ?_⟩, fun r o hnot => ?_⟩
        · simpa [foldl_writeMemTyped_regs] using hX
        · simpa [foldl_writeMemTyped_regs] using hY
        · exact ⟨vr, by simpa [foldl_writeMemTyped_regs] using hR⟩
        · apply (foldl_writeMemTyped_preserve (TileShape.allIndices [B])
            (fun i : TileIndex [B] => c + i.1.val < N) .real Y
            (fun i => s.pids 0 * stride + (c + i.1.val)) _ r o ?_ _).trans rfl
          intro i _ hlt ⟨hr, ho⟩
          exact hnot ⟨hr, c + i.1.val, hlt, ho⟩
    · intro F _ hPresL2
      exact stepFull_nil fun r o hnot => by
        rw [hPresL2 r o hnot]
        simpa using hPresL1 r o (fun h => h)
    · intro r o ⟨hr, col, hcol, ho⟩
      obtain ⟨k, hklt, j, hjlt, hjeq⟩ := forRange_covers_all hB hcol
      exact Or.inl ⟨k, hklt, hr, j, hjlt, by rw [hjeq]; exact ho⟩

private theorem rmsnorm_fused_llama_step (X Y W : RegionName) (N B : Nat) (eps : ℝ)
    (bounds : RegionBounds) (hB : 0 < B) (s : BlockState)
    (hBoundsX : ∀ col, col < N → s.pids 0 * N + col < bounds X)
    (hBoundsW : ∀ col, col < N → col < bounds W)
    (hBoundsY : ∀ col, col < N → s.pids 0 * N + col < bounds Y) :
    StepFull (rmsnormRowReadDom X W N N (s.pids 0)) bounds
      (VeriTile.Bench.Repairs.RmsnormFusedLlama.kernel X Y W N B eps).toAlgKernel.body s
      (fun F => ∀ r o, ¬ rmsnormRowFootprint Y N N (s.pids 0) (r, o) → F.mem r o = s.mem r o)
      (fun r o => rmsnormRowFootprint Y N N (s.pids 0) (r, o)) := by
  have hRT := rmsnorm_fused_llama_runtime_step X Y W N B N bounds hB
    (s.setReg "eps" .real [] (Tile.scalar (some eps))) ⟨Tile.scalar (some eps), by simp⟩
    hBoundsX hBoundsW hBoundsY
  have hEqBody : (VeriTile.Bench.Repairs.RmsnormFusedLlama.kernel X Y W N B eps).toAlgKernel.body =
      Stmt.assign .real [] "eps" (.const eps) ::
        (VeriTile.Bench.Repairs.RmsnormFusedLlama.runtimeKernel X Y W N B N).toAlgKernel.body := by
    simp [VeriTile.Bench.Repairs.RmsnormFusedLlama.kernel,
      VeriTile.Bench.Repairs.RmsnormFusedLlama.runtimeKernel]
  rw [hEqBody]
  exact stepFull_assign_pure (v := Tile.scalar (some eps))
    (by conv_lhs => rw [evalOp.eq_def]; rfl) (fun _ => by simp [Op.SafeAt]) (by simpa using hRT)

/-- Row 2 (`rmsnorm_fused_llama`): explicit per-program write frames over a 1D row grid
for `RmsnormFusedLlama.kernel` (with `eps` bound inside the kernel). -/
noncomputable def rmsnorm_fused_llama_frames (X Y W : RegionName) (rows N B : Nat) (eps : ℝ)
    (hB : 0 < B) (s : BlockState) :
    Kernel.GridFrames
      (VeriTile.Bench.Repairs.RmsnormFusedLlama.kernel X Y W N B eps).toAlgKernel
      (grid1D rows) s :=
  mkGridFrames (fun i => rmsnormRowFootprint Y N N (pid0 i).val) fun i => by
    let bounds : RegionBounds := fun _ => rows * N + N + 1
    have hrow : (pid0 i).val < rows := (pid0 i).isLt
    have hbound : ∀ col, col < N → (pid0 i).val * N + col < rows * N := by
      intro col hcol
      have h1 : ((pid0 i).val + 1) * N ≤ rows * N := Nat.mul_le_mul_right N hrow
      rw [Nat.add_mul, Nat.one_mul] at h1
      omega
    obtain ⟨F, hEx, hPres, _⟩ := (rmsnorm_fused_llama_step X Y W N B eps bounds hB (s.withGridIndex i)
      (fun col hc => by rw [withGridIndex_pids_zero]; dsimp only [bounds]; have := hbound col hc; omega)
      (fun col hc => by dsimp only [bounds]; omega)
      (fun col hc => by rw [withGridIndex_pids_zero]; dsimp only [bounds]; have := hbound col hc; omega)).1
    rw [withGridIndex_pids_zero] at hPres
    exact ⟨F, hEx, fun r o hnot => (hPres r o hnot).trans rfl⟩

/-- Row 2 (`rmsnorm_fused_llama`): distinct row programs have disjoint write footprints. -/
theorem rmsnorm_fused_llama_writes_disjoint (X Y W : RegionName) (rows N B : Nat) (eps : ℝ)
    (hB : 0 < B) (s : BlockState) :
    Kernel.GridWritesDisjoint (rmsnorm_fused_llama_frames X Y W rows N B eps hB s) :=
  rmsnormRowFootprint_disjoint Y N N (Nat.le_refl N)

/-- Row 2 (`rmsnorm_fused_llama`): purely structural whole-grid verification of
`RmsnormFusedLlama.kernel` over `grid1D rows` (zero register preconditions), including
per-program read-domain locality on `rmsnormRowReadDom`. -/
theorem rmsnorm_fused_llama_structural (X Y W : RegionName) (rows N B : Nat) (eps : ℝ)
    (bounds : RegionBounds) (hB : 0 < B) (s : BlockState)
    (hBoundsX : rows * N ≤ bounds X) (hBoundsW : N ≤ bounds W)
    (hBoundsY : rows * N ≤ bounds Y) :
    GridStructural (VeriTile.Bench.Repairs.RmsnormFusedLlama.kernel X Y W N B eps)
      (grid1D rows) (fun i => rmsnormRowFootprint Y N N (pid0 i).val)
      (fun i => rmsnormRowReadDom X W N N (pid0 i).val) bounds s :=
  mkGridStructural (rmsnorm_fused_llama_toAlgorithm_ok X Y W N B eps)
    (rmsnormRowFootprint_disjoint Y N N (Nat.le_refl N))
    (fun s' _ m =>
      let f := rmsnorm_fused_llama_frames X Y W rows N B eps hB s' m
      ⟨f.final, f.h_exec, fun r o h => (f.h_writeWithin r o h).symm⟩)
    fun i => by
      have hrow : (pid0 i).val < rows := (pid0 i).isLt
      have hbound : ∀ col, col < N → (pid0 i).val * N + col < rows * N := by
        intro col hcol
        have h1 : ((pid0 i).val + 1) * N ≤ rows * N := Nat.mul_le_mul_right N hrow
        rw [Nat.add_mul, Nat.one_mul] at h1
        omega
      have h := rmsnorm_fused_llama_step X Y W N B eps bounds hB (s.withGridIndex i)
        (fun col hc => by rw [withGridIndex_pids_zero]; exact Nat.lt_of_lt_of_le (hbound col hc) hBoundsX)
        (fun col hc => Nat.lt_of_lt_of_le hc hBoundsW)
        (fun col hc => by rw [withGridIndex_pids_zero]; exact Nat.lt_of_lt_of_le (hbound col hc) hBoundsY)
      simpa [withGridIndex_pids_zero] using h

/-- Row 2 (`rmsnorm_fused_llama`): purely structural whole-grid verification of
`RmsnormFusedLlama.runtimeKernel` with explicit row `stride ≥ N` and runtime `eps`,
including per-program read-domain locality on `rmsnormRowReadDom`. -/
theorem rmsnorm_fused_llama_runtime_structural (X Y W : RegionName) (rows N B stride : Nat)
    (bounds : RegionBounds) (hB : 0 < B) (hStride : N ≤ stride) (s : BlockState)
    (hEps : ∃ v, s.regs .real [] "eps" = some v)
    (hBoundsX : ∀ row col, row < rows → col < N → row * stride + col < bounds X)
    (hBoundsW : N ≤ bounds W)
    (hBoundsY : ∀ row col, row < rows → col < N → row * stride + col < bounds Y) :
    GridStructural (VeriTile.Bench.Repairs.RmsnormFusedLlama.runtimeKernel X Y W N B stride)
      (grid1D rows) (fun i => rmsnormRowFootprint Y stride N (pid0 i).val)
      (fun i => rmsnormRowReadDom X W stride N (pid0 i).val) bounds s :=
  mkGridStructural (rmsnorm_fused_llama_runtime_toAlgorithm_ok X Y W N B stride)
    (rmsnormRowFootprint_disjoint Y stride N hStride)
    (fun s' hregs m => by
      obtain ⟨F, hEx, hPres, _⟩ := (rmsnorm_fused_llama_runtime_step X Y W N B stride
        bounds hB (s'.withGridIndex m) (by simpa [hregs] using hEps)
        (fun col hc => by rw [withGridIndex_pids_zero]; exact hBoundsX (pid0 m).val col (pid0 m).isLt hc)
        (fun col hc => Nat.lt_of_lt_of_le hc hBoundsW)
        (fun col hc => by rw [withGridIndex_pids_zero]; exact hBoundsY (pid0 m).val col (pid0 m).isLt hc)).1
      rw [withGridIndex_pids_zero] at hPres
      exact ⟨F, hEx, fun r o hnot => (hPres r o hnot).trans rfl⟩)
    fun i => by
      have h := rmsnorm_fused_llama_runtime_step X Y W N B stride bounds hB (s.withGridIndex i) hEps
        (fun col hc => by rw [withGridIndex_pids_zero]; exact hBoundsX (pid0 i).val col (pid0 i).isLt hc)
        (fun col hc => Nat.lt_of_lt_of_le hc hBoundsW)
        (fun col hc => by rw [withGridIndex_pids_zero]; exact hBoundsY (pid0 i).val col (pid0 i).isLt hc)
      simpa [withGridIndex_pids_zero] using h

/-! ### Row 3: `rmsnorm_implementation` -/

/-- Active write footprint of one 2D `(batch, m)` program in `rmsnorm_implementation`:
region `O` at strided offsets `b * sob + m * som + col * sok` for `col < N`. -/
def rmsnormImplFootprint (O : RegionName) (sob som sok N b m : Nat) : WriteFootprint :=
  fun a => a.1 = O ∧ ∃ col : Nat, col < N ∧ a.2 = b * sob + m * som + col * sok

/-- Per-program read domain of one 2D `(batch, m)` program in `rmsnorm_implementation`:
slice `(b, m)` of `X` (`b * sxb + m * sxm + col * sxk` for `col < N`) and strided weights
`W[col * sw]` for `col < N`. -/
def rmsnormImplReadDom (X W : RegionName) (sxb sxm sxk sw N b m : Nat)
    (r : RegionName) (o : Nat) : Prop :=
  (r = X ∧ ∃ col : Nat, col < N ∧ o = b * sxb + m * sxm + col * sxk) ∨
  (r = W ∧ ∃ col : Nat, col < N ∧ o = col * sw)

private theorem rmsnormImplFootprint_disjoint {batches rows : Nat}
    (O : RegionName) (sob som sok N : Nat)
    (hDisj : ∀ b₁ m₁ c₁ b₂ m₂ c₂,
      b₁ < batches → b₂ < batches → m₁ < rows → m₂ < rows → c₁ < N → c₂ < N →
      b₁ * sob + m₁ * som + c₁ * sok = b₂ * sob + m₂ * som + c₂ * sok →
      b₁ = b₂ ∧ m₁ = m₂) :
    ∀ i₁ i₂ : GridIndex (grid2D batches rows), i₁ ≠ i₂ →
      WriteFootprint.disjoint
        (rmsnormImplFootprint O sob som sok N (pid2D0 i₁).val (pid2D1 i₁).val)
        (rmsnormImplFootprint O sob som sok N (pid2D0 i₂).val (pid2D1 i₂).val) := by
  intro i₁ i₂ hne ⟨r, o⟩ ⟨_, c₁, hc₁, h₁⟩ ⟨_, c₂, hc₂, h₂⟩
  have ⟨hb, hm⟩ := hDisj (pid2D0 i₁).val (pid2D1 i₁).val c₁ (pid2D0 i₂).val (pid2D1 i₂).val c₂
    (pid2D0 i₁).isLt (pid2D0 i₂).isLt (pid2D1 i₁).isLt (pid2D1 i₂).isLt hc₁ hc₂ (h₁.symm.trans h₂)
  exact hne (pid2D_injective (Fin.ext hb) (Fin.ext hm))

private theorem rmsnorm_implementation_toAlgorithm_ok (X W O : RegionName)
    (sxb sxm sxk sw sob som sok N B : Nat) (eps : ℝ) :
    (VeriTile.Bench.Repairs.RmsnormImplementation.kernel X W O sxb sxm sxk sw sob som sok N B eps).toAlgorithm? =
      Except.ok (VeriTile.Bench.Repairs.RmsnormImplementation.kernel X W O sxb sxm sxk sw sob som sok N B eps).toAlgKernel := by
  simp [VeriTile.Bench.Repairs.RmsnormImplementation.kernel,
    VeriTile.Bench.Repairs.RmsnormImplementation.originalForKernel]

private theorem rmsnorm_implementation_step (X W O : RegionName)
    (sxb sxm sxk sw sob som sok N B : Nat) (eps : ℝ) (bounds : RegionBounds)
    (hB : 0 < B) (s : BlockState)
    (hBoundsX : ∀ col, col < N → s.pids 0 * sxb + s.pids 1 * sxm + col * sxk < bounds X)
    (hBoundsW : ∀ col, col < N → col * sw < bounds W)
    (hBoundsO : ∀ col, col < N → s.pids 0 * sob + s.pids 1 * som + col * sok < bounds O) :
    StepFull (rmsnormImplReadDom X W sxb sxm sxk sw N (s.pids 0) (s.pids 1)) bounds
      (VeriTile.Bench.Repairs.RmsnormImplementation.kernel X W O
        sxb sxm sxk sw sob som sok N B eps).toAlgKernel.body s
      (fun F => ∀ r o, ¬ rmsnormImplFootprint O sob som sok N (s.pids 0) (s.pids 1) (r, o) →
        F.mem r o = s.mem r o)
      (fun r o => rmsnormImplFootprint O sob som sok N (s.pids 0) (s.pids 1) (r, o)) := by
  simp only [VeriTile.Bench.Repairs.RmsnormImplementation.kernel,
    VeriTile.Bench.Repairs.RmsnormImplementation.originalForKernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeDType.eraseDType, Except.bind, bind]
  -- pid_batch, pid_m, offset_m, block_n_size, var
  refine stepFull_assign_pure (by simp; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [Tile.bop, NumericDType.add, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun v0 => ?_
  let Inv1 (st : BlockState) : Prop :=
    st.regs .nat [] "pid_batch" = some (Tile.scalar (s.pids 0)) ∧
    st.regs .nat [] "pid_m" = some (Tile.scalar (s.pids 1)) ∧
    st.regs .nat [] "offset_m" = some (Tile.scalar (s.pids 0 * sxb + s.pids 1 * sxm)) ∧
    st.regs .nat [B] "block_n_size" = some (Tile.vec (fun i : Fin B => i.val)) ∧
    (∃ vvar, st.regs .real [B] "var" = some vvar)
  refine stepFull_weaken_W
    (stepFull_forRange (Inv := Inv1) (fp := fun _ => False) (W_iter := fun _ _ _ => False) hB
      ⟨by simp [Tile.scalar, -Tile.scalar_eta], by simp [Tile.scalar, -Tile.scalar_eta],
       by simp [Tile.scalar, -Tile.scalar_eta], by simp, ⟨v0, by simp⟩⟩ ?_ ?_)
    (fun _ _ h => Or.inr h)
  · intro c st _ ⟨hpb, hpm, hom, hbn, vvar, hV⟩
    refine stepFull_assign_pure (by simp [hbn, Tile.bop, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, Tile.vec]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
    refine stepFull_assign_pure (by simp [Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
    refine stepFull_assign_load (by simp [evalOp, hom]) ?_ ?_ fun _ => ?_
    · simp [Op.SafeAt, MaskOpt.Active, hom,
        Tile.bop, NumericDType.add, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex,
        Tile.scalar, -Tile.scalar_eta]
      intro i hlt
      exact hBoundsX (c + i.val) hlt
    · refine readsOnly_load_region_maskOther (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt])
        (fun _ => by simp [Op.SafeAt]) fun vOff vm hA hM i hAct => ?_
      simp [hom, Tile.bop, NumericDType.add, NumericDType.mul, Broadcast.leftIndex,
        Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta] at hA hM
      subst hA; subst hM
      exact Or.inl ⟨rfl, c + i.1.val, by simpa using hAct, rfl⟩
    refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
    refine stepFull_assign_opaque (by simp [hV]) (fun _ => by simp [Op.SafeAt]) fun vnew => ?_
    exact stepFull_nil ⟨⟨by simpa using hpb, by simpa using hpm, by simpa using hom,
      by simpa using hbn, ⟨vnew, by simp⟩⟩, fun _ _ _ => rfl⟩
  · intro s2 ⟨hpb2, hpm2, hom2, hbn2, vvar2, hV2⟩ hPresL1
    refine stepFull_assign_opaque (by simp [hV2]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
    refine stepFull_assign_opaque (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) fun vstd0 => ?_
    let Inv2 (st : BlockState) : Prop :=
      st.regs .nat [] "pid_batch" = some (Tile.scalar (s.pids 0)) ∧
      st.regs .nat [] "pid_m" = some (Tile.scalar (s.pids 1)) ∧
      st.regs .nat [] "offset_m" = some (Tile.scalar (s.pids 0 * sxb + s.pids 1 * sxm)) ∧
      st.regs .nat [B] "block_n_size" = some (Tile.vec (fun i : Fin B => i.val)) ∧
      (∃ vstd, st.regs .real [] "std" = some vstd)
    let W_iter2 (c : Nat) (r : RegionName) (o : Nat) : Prop :=
      r = O ∧ ∃ j : Fin B, c + j.val < N ∧ o = s.pids 0 * sob + s.pids 1 * som + (c + j.val) * sok
    refine stepFull_weaken_W
      (stepFull_forRange (Inv := Inv2)
        (fp := rmsnormImplFootprint O sob som sok N (s.pids 0) (s.pids 1))
        (W_iter := W_iter2) (W_rest := fun _ _ => False) hB
        ⟨by simpa using hpb2, by simpa using hpm2, by simpa using hom2,
         by simpa using hbn2, ⟨vstd0, by simp⟩⟩ ?_ ?_) ?_
    · intro c st _ ⟨hpb, hpm, hom, hbn, vstd, hStd⟩
      refine stepFull_assign_pure (by simp [hbn, Tile.bop, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, Tile.vec]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
      refine stepFull_assign_pure (by simp [Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
      refine stepFull_assign_load (by simp [evalOp]) ?_ ?_ fun _ => ?_
      · simp [Op.SafeAt, MemAccess.ActiveAddressSafe, MaskOpt.Active,
          Tile.bop, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex,
          Tile.scalar, -Tile.scalar_eta]
        intro i hlt
        exact hBoundsW (c + i.val) hlt
      · refine readsOnly_load_region_mask (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt])
          fun vOff vm hA hM i hAct => ?_
        simp [Tile.bop, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex,
          Tile.scalar, -Tile.scalar_eta] at hA hM
        subst hA; subst hM
        exact Or.inr ⟨rfl, c + i.1.val, by simpa using hAct, rfl⟩
      refine stepFull_assign_load (by simp [evalOp, hom]) ?_ ?_ fun _ => ?_
      · simp [Op.SafeAt, MemAccess.ActiveAddressSafe, MaskOpt.Active, hom,
          Tile.bop, NumericDType.add, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex,
          Tile.scalar, -Tile.scalar_eta]
        intro i hlt
        exact hBoundsX (c + i.val) hlt
      · refine readsOnly_load_region_maskOther (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt])
          (fun _ => by simp [Op.SafeAt]) fun vOff vm hA hM i hAct => ?_
        simp [hom, Tile.bop, NumericDType.add, NumericDType.mul, Broadcast.leftIndex,
          Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta] at hA hM
        subst hA; subst hM
        exact Or.inl ⟨rfl, c + i.1.val, by simpa using hAct, rfl⟩
      refine stepFull_assign_opaque (by simp [hStd]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
      refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
      refine stepFull_assign_pure (by simp [hpb, hpm, Tile.bop, NumericDType.add, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
      refine stepFull_weaken_W
        (stepFull_store_region_mask (W₁ := W_iter2 c) (W₂ := fun _ _ => False) (by simp [stepStmt]; rfl)
          ?_ (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt])
          ?_ ?_) (fun _ _ h => Or.inl h)
      · simp [Stmt.TraceSafe, Op.SafeAt, MemAccess.SafeAt, MaskOpt.SafeAt,
          MemAccess.ActiveAddressSafe, MaskOpt.Active]
        intro i hlt
        exact hBoundsO (c + i.val) hlt
      · intro vOff vm hA hM r o ⟨hr, j, hj, ho⟩
        simp at hA hM
        subst hA; subst hM
        exact ⟨(j, PUnit.unit), by simpa using hj, hr.symm, ho.symm⟩
      · refine stepFull_nil ⟨⟨?_, ?_, ?_, ?_, ?_⟩, fun r o hnot => ?_⟩
        · simpa [foldl_writeMemTyped_regs] using hpb
        · simpa [foldl_writeMemTyped_regs] using hpm
        · simpa [foldl_writeMemTyped_regs] using hom
        · simpa [foldl_writeMemTyped_regs] using hbn
        · exact ⟨vstd, by simpa [foldl_writeMemTyped_regs] using hStd⟩
        · apply (foldl_writeMemTyped_preserve (TileShape.allIndices [B])
            (fun i : TileIndex [B] => c + i.1.val < N) .real O
            (fun i => s.pids 0 * sob + s.pids 1 * som + (c + i.1.val) * sok) _ r o ?_ _).trans rfl
          intro i _ hlt ⟨hr, ho⟩
          exact hnot ⟨hr, c + i.1.val, hlt, ho⟩
    · intro F _ hPresL2
      exact stepFull_nil fun r o hnot => by
        rw [hPresL2 r o hnot]
        simpa using hPresL1 r o (fun h => h)
    · intro r o ⟨hr, col, hcol, ho⟩
      obtain ⟨k, hklt, j, hjlt, hjeq⟩ := forRange_covers_all hB hcol
      exact Or.inl ⟨k, hklt, hr, j, hjlt, by rw [hjeq]; exact ho⟩

/-- Row 3 (`rmsnorm_implementation`): explicit per-program write frames over a 2D
`(batches, rows)` grid for the FP32 storage instantiation `RmsnormImplementation.kernel`
(`originalForKernel .fp32 .fp32 .fp32`). -/
noncomputable def rmsnorm_implementation_frames (X W O : RegionName)
    (batches rows sxb sxm sxk sw sob som sok N B : Nat) (eps : ℝ)
    (hB : 0 < B) (s : BlockState) :
    Kernel.GridFrames
      (VeriTile.Bench.Repairs.RmsnormImplementation.kernel X W O
        sxb sxm sxk sw sob som sok N B eps).toAlgKernel
      (grid2D batches rows) s :=
  mkGridFrames (fun i => rmsnormImplFootprint O sob som sok N (pid2D0 i).val (pid2D1 i).val) fun i => by
    let bounds : RegionBounds := fun _ =>
      batches * (sxb + sob) + rows * (sxm + som) + N * (sxk + sw + sok) + 1
    have h0 := (pid2D0 i).isLt
    have h1 := (pid2D1 i).isLt
    obtain ⟨F, hEx, hPres, _⟩ := (rmsnorm_implementation_step X W O sxb sxm sxk sw sob som sok N B eps
      bounds hB (s.withGridIndex i)
      (fun col hc => by
        rw [withGridIndex_pids2D_zero, withGridIndex_pids2D_one]
        dsimp only [bounds]
        have := Nat.mul_le_mul_right sxb (Nat.le_of_lt h0)
        have := Nat.mul_le_mul_right sxm (Nat.le_of_lt h1)
        have := Nat.mul_le_mul_right sxk (Nat.le_of_lt hc)
        have : batches * sxb ≤ batches * (sxb + sob) := Nat.mul_le_mul_left batches (Nat.le_add_right _ _)
        have : rows * sxm ≤ rows * (sxm + som) := Nat.mul_le_mul_left rows (Nat.le_add_right _ _)
        have : N * sxk ≤ N * (sxk + sw + sok) := Nat.mul_le_mul_left N (by omega)
        omega)
      (fun col hc => by
        dsimp only [bounds]
        have := Nat.mul_le_mul_right sw (Nat.le_of_lt hc)
        have : N * sw ≤ N * (sxk + sw + sok) := Nat.mul_le_mul_left N (by omega)
        omega)
      (fun col hc => by
        rw [withGridIndex_pids2D_zero, withGridIndex_pids2D_one]
        dsimp only [bounds]
        have := Nat.mul_le_mul_right sob (Nat.le_of_lt h0)
        have := Nat.mul_le_mul_right som (Nat.le_of_lt h1)
        have := Nat.mul_le_mul_right sok (Nat.le_of_lt hc)
        have : batches * sob ≤ batches * (sxb + sob) := Nat.mul_le_mul_left batches (Nat.le_add_left _ _)
        have : rows * som ≤ rows * (sxm + som) := Nat.mul_le_mul_left rows (Nat.le_add_left _ _)
        have : N * sok ≤ N * (sxk + sw + sok) := Nat.mul_le_mul_left N (by omega)
        omega)).1
    rw [withGridIndex_pids2D_zero, withGridIndex_pids2D_one] at hPres
    exact ⟨F, hEx, fun r o hnot => (hPres r o hnot).trans rfl⟩

/-- Row 3 (`rmsnorm_implementation`): distinct 2D programs have disjoint write footprints
under injective `(batch, m)` strided output addressing. -/
theorem rmsnorm_implementation_writes_disjoint (X W O : RegionName)
    (batches rows sxb sxm sxk sw sob som sok N B : Nat) (eps : ℝ) (hB : 0 < B)
    (hDisj : ∀ b₁ m₁ c₁ b₂ m₂ c₂,
      b₁ < batches → b₂ < batches → m₁ < rows → m₂ < rows → c₁ < N → c₂ < N →
      b₁ * sob + m₁ * som + c₁ * sok = b₂ * sob + m₂ * som + c₂ * sok →
      b₁ = b₂ ∧ m₁ = m₂)
    (s : BlockState) :
    Kernel.GridWritesDisjoint
      (rmsnorm_implementation_frames X W O batches rows sxb sxm sxk sw sob som sok N B eps hB s) :=
  rmsnormImplFootprint_disjoint O sob som sok N hDisj

/-- Row 3 (`rmsnorm_implementation`): purely structural whole-grid verification of the
FP32 storage instantiation `RmsnormImplementation.kernel` (`originalForKernel .fp32 .fp32 .fp32`)
over `grid2D batches rows`, including per-program read-domain locality on `rmsnormImplReadDom`. -/
theorem rmsnorm_implementation_structural (X W O : RegionName)
    (batches rows sxb sxm sxk sw sob som sok N B : Nat) (eps : ℝ)
    (bounds : RegionBounds) (hB : 0 < B)
    (hDisj : ∀ b₁ m₁ c₁ b₂ m₂ c₂,
      b₁ < batches → b₂ < batches → m₁ < rows → m₂ < rows → c₁ < N → c₂ < N →
      b₁ * sob + m₁ * som + c₁ * sok = b₂ * sob + m₂ * som + c₂ * sok →
      b₁ = b₂ ∧ m₁ = m₂)
    (s : BlockState)
    (hBoundsX : ∀ b m col, b < batches → m < rows → col < N →
      b * sxb + m * sxm + col * sxk < bounds X)
    (hBoundsW : ∀ col, col < N → col * sw < bounds W)
    (hBoundsO : ∀ b m col, b < batches → m < rows → col < N →
      b * sob + m * som + col * sok < bounds O) :
    GridStructural
      (VeriTile.Bench.Repairs.RmsnormImplementation.kernel X W O sxb sxm sxk sw sob som sok N B eps)
      (grid2D batches rows)
      (fun i => rmsnormImplFootprint O sob som sok N (pid2D0 i).val (pid2D1 i).val)
      (fun i => rmsnormImplReadDom X W sxb sxm sxk sw N (pid2D0 i).val (pid2D1 i).val)
      bounds s :=
  mkGridStructural (rmsnorm_implementation_toAlgorithm_ok X W O sxb sxm sxk sw sob som sok N B eps)
    (rmsnormImplFootprint_disjoint O sob som sok N hDisj)
    (fun s' _ m =>
      let f := rmsnorm_implementation_frames X W O batches rows sxb sxm sxk sw sob som sok N B eps hB s' m
      ⟨f.final, f.h_exec, fun r o h => (f.h_writeWithin r o h).symm⟩)
    fun i => by
      have h := rmsnorm_implementation_step X W O sxb sxm sxk sw sob som sok N B eps
        bounds hB (s.withGridIndex i)
        (fun col hc => by
          rw [withGridIndex_pids2D_zero, withGridIndex_pids2D_one]
          exact hBoundsX (pid2D0 i).val (pid2D1 i).val col (pid2D0 i).isLt (pid2D1 i).isLt hc)
        hBoundsW
        (fun col hc => by
          rw [withGridIndex_pids2D_zero, withGridIndex_pids2D_one]
          exact hBoundsO (pid2D0 i).val (pid2D1 i).val col (pid2D0 i).isLt (pid2D1 i).isLt hc)
      simpa [withGridIndex_pids2D_zero, withGridIndex_pids2D_one] using h

/-! ### Row 4: `l2_norm_triton1` -/

/-- Active write footprint of one single-pass row program in `l2_norm_triton1` and
`l2_norm_triton2`: region `O` at `row * N + col` for `col < B` and `col < N`. -/
def rowBlockedFootprint (O : RegionName) (N B row : Nat) : WriteFootprint :=
  fun a => a.1 = O ∧ ∃ col : Fin B, col.val < N ∧ a.2 = row * N + col.val

/-- Per-program read domain of one single-pass row forward program in `l2_norm_triton1`
and `l2_norm_triton2`: row `row` of `X` at active lanes `col < min B N`. -/
def rowBlockedReadDom (X : RegionName) (N B row : Nat) (r : RegionName) (o : Nat) : Prop :=
  r = X ∧ ∃ col : Fin B, col.val < N ∧ o = row * N + col.val

/-- Per-program read domain of one row backward program in `l2_norm_triton2`:
row `row` of `X` and `DY` at active lanes `col < min B N`. -/
def l2BwdReadDom (X DY : RegionName) (N B row : Nat) (r : RegionName) (o : Nat) : Prop :=
  (r = X ∨ r = DY) ∧ ∃ col : Fin B, col.val < N ∧ o = row * N + col.val

private theorem rowBlockedFootprint_disjoint {rows : Nat} (O : RegionName) (N B : Nat) :
    ∀ i₁ i₂ : GridIndex (grid1D rows), i₁ ≠ i₂ →
      WriteFootprint.disjoint
        (rowBlockedFootprint O N B (pid0 i₁).val)
        (rowBlockedFootprint O N B (pid0 i₂).val) := by
  intro i₁ i₂ hne ⟨r, o⟩ ⟨_, c₁, hc₁, h₁⟩ ⟨_, c₂, hc₂, h₂⟩
  have ⟨hrow, _⟩ := div_mod_unique hc₁ hc₂ (h₁.symm.trans h₂)
  exact hne (pid0_injective (Fin.ext hrow))

private theorem l2_norm_triton1_toAlgorithm_ok (X Y : RegionName) (N B : Nat) :
    (VeriTile.Bench.Repairs.L2NormTriton1.templateKernel X Y N B).toAlgorithm? =
      Except.ok (VeriTile.Bench.Repairs.L2NormTriton1.templateKernel X Y N B).toAlgKernel := by
  simp [VeriTile.Bench.Repairs.L2NormTriton1.templateKernel]

private theorem l2_norm_triton1_step (X Y : RegionName) (N B : Nat) (bounds : RegionBounds)
    (s : BlockState) (hEps : ∃ v, s.regs .real [] "eps" = some v)
    (hBoundsX : ∀ col : Fin B, col.val < N → s.pids 0 * N + col.val < bounds X)
    (hBoundsY : ∀ col : Fin B, col.val < N → s.pids 0 * N + col.val < bounds Y) :
    StepFull (rowBlockedReadDom X N B (s.pids 0)) bounds
      (VeriTile.Bench.Repairs.L2NormTriton1.templateKernel X Y N B).toAlgKernel.body s
      (fun F => ∀ r o, ¬ rowBlockedFootprint Y N B (s.pids 0) (r, o) → F.mem r o = s.mem r o)
      (fun r o => rowBlockedFootprint Y N B (s.pids 0) (r, o)) := by
  obtain ⟨veps, hveps⟩ := hEps
  simp only [VeriTile.Bench.Repairs.L2NormTriton1.templateKernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeDType.eraseDType, Except.bind, bind]
  -- row, X, Y, cols, load X, x, xbar, var, rstd, mask, y, store Y
  refine stepFull_assign_pure (by simp [evalOp, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.bop, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, int_natCast_mul_toNat]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.bop, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, int_natCast_mul_toNat]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.vec]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_load (by simp [evalOp]) ?_ ?_ fun _ => ?_
  · simp [Op.SafeAt, MemAccess.ActiveAddressSafe, MaskOpt.Active, evalOp, Tile.cop,
      ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
    intro i hlt
    exact hBoundsX i hlt
  · refine readsOnly_load_ptr_maskOther (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt])
      (fun _ => by simp [Op.SafeAt]) fun vAddr vm hA hM i hAct => ?_
    simp [evalOp, Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
      Tile.scalar, -Tile.scalar_eta] at hA hM
    subst hA; subst hM
    exact ⟨rfl, i.1, by simpa using hAct, rfl⟩
  refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
  refine stepFull_assign_opaque (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
  refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
  refine stepFull_assign_opaque (by simp [evalOp, hveps]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
  refine stepFull_weaken_W
    (stepFull_store_ptr_mask (W₁ := fun r o => rowBlockedFootprint Y N B (s.pids 0) (r, o))
      (W₂ := fun _ _ => False)
      (by simp [stepStmt, evalOp, Broadcast.leftIndex, Broadcast.rightIndex, -Tile.scalar_eta]; rfl)
      ?_ (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt])
      ?_ ?_) (fun _ _ h => Or.inl h)
  · simp [Stmt.TraceSafe, Op.SafeAt, MemAccess.SafeAt, MaskOpt.SafeAt,
      MemAccess.ActiveAddressSafe, MaskOpt.Active, evalOp,
      Broadcast.leftIndex, Broadcast.rightIndex, -Tile.scalar_eta]
    intro i hlt
    exact hBoundsY i hlt
  · intro vAddr vm hA hM r o ⟨hr, j, hj, ho⟩
    simp [evalOp, Broadcast.leftIndex, Broadcast.rightIndex, -Tile.scalar_eta] at hA hM
    subst hA; subst hM
    exact ⟨(j, PUnit.unit), by simpa using hj, Prod.ext hr.symm ho.symm⟩
  · refine stepFull_nil fun r o hnot => ?_
    apply (foldl_writeMemTyped_preserve (TileShape.allIndices [B])
      (fun i : TileIndex [B] => i.1.val < N) .real Y
      (fun i => s.pids 0 * N + i.1.val) _ r o ?_ _).trans rfl
    intro i _ hlt ⟨hr, ho⟩
    exact hnot ⟨hr, i.1, hlt, ho⟩

/-- Row 4 (`l2_norm_triton1`): explicit per-program write frames over a 1D row grid. -/
noncomputable def l2_norm_triton1_frames (X Y : RegionName) (rows N B : Nat)
    (s : BlockState) (hEps : ∃ v, s.regs .real [] "eps" = some v) :
    Kernel.GridFrames
      (VeriTile.Bench.Repairs.L2NormTriton1.templateKernel X Y N B).toAlgKernel
      (grid1D rows) s :=
  mkGridFrames (fun i => rowBlockedFootprint Y N B (pid0 i).val) fun i => by
    let bounds : RegionBounds := fun _ => rows * N + N + 1
    have hrow : (pid0 i).val < rows := (pid0 i).isLt
    have hbound : ∀ col, col < N → (pid0 i).val * N + col < rows * N := by
      intro col hcol
      have h1 : ((pid0 i).val + 1) * N ≤ rows * N := Nat.mul_le_mul_right N hrow
      rw [Nat.add_mul, Nat.one_mul] at h1
      omega
    obtain ⟨F, hEx, hPres, _⟩ := (l2_norm_triton1_step X Y N B bounds (s.withGridIndex i) hEps
      (fun col hc => by rw [withGridIndex_pids_zero]; dsimp only [bounds]; have := hbound col.val hc; omega)
      (fun col hc => by rw [withGridIndex_pids_zero]; dsimp only [bounds]; have := hbound col.val hc; omega)).1
    rw [withGridIndex_pids_zero] at hPres
    exact ⟨F, hEx, fun r o hnot => (hPres r o hnot).trans rfl⟩

/-- Row 4 (`l2_norm_triton1`): distinct row programs have disjoint write footprints. -/
theorem l2_norm_triton1_writes_disjoint (X Y : RegionName) (rows N B : Nat)
    (s : BlockState) (hEps : ∃ v, s.regs .real [] "eps" = some v) :
    Kernel.GridWritesDisjoint (l2_norm_triton1_frames X Y rows N B s hEps) :=
  rowBlockedFootprint_disjoint Y N B

/-- Row 4 (`l2_norm_triton1`): purely structural whole-grid verification of
`L2NormTriton1.templateKernel` over `grid1D rows` with runtime FP32 scalar `eps`,
including per-program read-domain locality on `rowBlockedReadDom`. -/
theorem l2_norm_triton1_structural (X Y : RegionName) (rows N B : Nat)
    (bounds : RegionBounds) (s : BlockState)
    (hEps : ∃ v, s.regs .real [] "eps" = some v)
    (hBoundsX : rows * N ≤ bounds X) (hBoundsY : rows * N ≤ bounds Y) :
    GridStructural (VeriTile.Bench.Repairs.L2NormTriton1.templateKernel X Y N B)
      (grid1D rows) (fun i => rowBlockedFootprint Y N B (pid0 i).val)
      (fun i => rowBlockedReadDom X N B (pid0 i).val) bounds s :=
  mkGridStructural (l2_norm_triton1_toAlgorithm_ok X Y N B)
    (rowBlockedFootprint_disjoint Y N B)
    (fun s' hregs m =>
      let f := l2_norm_triton1_frames X Y rows N B s' (by simpa [hregs] using hEps) m
      ⟨f.final, f.h_exec, fun r o h => (f.h_writeWithin r o h).symm⟩)
    fun i => by
      have hrow : (pid0 i).val < rows := (pid0 i).isLt
      have hbound : ∀ col, col < N → (pid0 i).val * N + col < rows * N := by
        intro col hcol
        have h1 : ((pid0 i).val + 1) * N ≤ rows * N := Nat.mul_le_mul_right N hrow
        rw [Nat.add_mul, Nat.one_mul] at h1
        omega
      have h := l2_norm_triton1_step X Y N B bounds (s.withGridIndex i) hEps
        (fun col hc => by rw [withGridIndex_pids_zero]; exact Nat.lt_of_lt_of_le (hbound col.val hc) hBoundsX)
        (fun col hc => by rw [withGridIndex_pids_zero]; exact Nat.lt_of_lt_of_le (hbound col.val hc) hBoundsY)
      simpa [withGridIndex_pids_zero] using h

/-! ### Row 5: `l2_norm_triton2` -/

/-- Row 5 (`l2_norm_triton2`): forward kernel structural verification (shared with
`L2NormTriton1.source`), including per-program read-domain locality on `rowBlockedReadDom`. -/
theorem l2_norm_triton2_fwd_structural (rows N B : Nat)
    (bounds : RegionBounds) (s : BlockState)
    (hEps : ∃ v, s.regs .real [] "eps" = some v)
    (hBoundsX : rows * N ≤ bounds "X") (hBoundsY : rows * N ≤ bounds "Y") :
    GridStructural (VeriTile.Bench.Repairs.L2NormTriton2.forward N B)
      (grid1D rows) (fun i => rowBlockedFootprint "Y" N B (pid0 i).val)
      (fun i => rowBlockedReadDom "X" N B (pid0 i).val) bounds s :=
  l2_norm_triton1_structural "X" "Y" rows N B bounds s hEps hBoundsX hBoundsY

private theorem l2_norm_triton2_bwd_toAlgorithm_ok (X DY DX : RegionName) (N B : Nat) :
    (VeriTile.Bench.Repairs.L2NormTriton2.backwardTemplateKernel X DY DX N B).toAlgorithm? =
      Except.ok (VeriTile.Bench.Repairs.L2NormTriton2.backwardTemplateKernel X DY DX N B).toAlgKernel := by
  simp [VeriTile.Bench.Repairs.L2NormTriton2.backwardTemplateKernel]

private theorem l2_norm_triton2_bwd_step (X DY DX : RegionName) (N B : Nat)
    (bounds : RegionBounds) (s : BlockState)
    (hEps : ∃ v, s.regs .real [] "eps" = some v)
    (hBoundsX : ∀ col : Fin B, col.val < N → s.pids 0 * N + col.val < bounds X)
    (hBoundsDY : ∀ col : Fin B, col.val < N → s.pids 0 * N + col.val < bounds DY)
    (hBoundsDX : ∀ col : Fin B, col.val < N → s.pids 0 * N + col.val < bounds DX) :
    StepFull (l2BwdReadDom X DY N B (s.pids 0)) bounds
      (VeriTile.Bench.Repairs.L2NormTriton2.backwardTemplateKernel X DY DX N B).toAlgKernel.body s
      (fun F => ∀ r o, ¬ rowBlockedFootprint DX N B (s.pids 0) (r, o) → F.mem r o = s.mem r o)
      (fun r o => rowBlockedFootprint DX N B (s.pids 0) (r, o)) := by
  obtain ⟨veps, hveps⟩ := hEps
  simp only [VeriTile.Bench.Repairs.L2NormTriton2.backwardTemplateKernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeDType.eraseDType, Except.bind, bind]
  -- row, X, DX, DY, cols, load X, x, x, var, rstd, mask, load DY, dy, dy, dx, store DX
  refine stepFull_assign_pure (by simp [evalOp, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.bop, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, int_natCast_mul_toNat]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.bop, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, int_natCast_mul_toNat]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.bop, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, int_natCast_mul_toNat]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.vec]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_load (by simp [evalOp]) ?_ ?_ fun _ => ?_
  · simp [Op.SafeAt, MemAccess.ActiveAddressSafe, MaskOpt.Active, evalOp, Tile.cop,
      ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
    intro i hlt
    exact hBoundsX i hlt
  · refine readsOnly_load_ptr_maskOther (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt])
      (fun _ => by simp [Op.SafeAt]) fun vAddr vm hA hM i hAct => ?_
    simp [evalOp, Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
      Tile.scalar, -Tile.scalar_eta] at hA hM
    subst hA; subst hM
    exact ⟨Or.inl rfl, i.1, by simpa using hAct, rfl⟩
  refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
  refine stepFull_assign_opaque (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
  refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
  refine stepFull_assign_opaque (by simp [evalOp, hveps]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_load (by simp [evalOp]) ?_ ?_ fun _ => ?_
  · simp [Op.SafeAt, MemAccess.ActiveAddressSafe, MaskOpt.Active, evalOp, Tile.cop,
      ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
    intro i hlt
    exact hBoundsDY i hlt
  · refine readsOnly_load_ptr_maskOther (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt])
      (fun _ => by simp [Op.SafeAt]) fun vAddr vm hA hM i hAct => ?_
    simp [evalOp, Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
      Tile.scalar, -Tile.scalar_eta] at hA hM
    subst hA; subst hM
    exact ⟨Or.inr rfl, i.1, by simpa using hAct, rfl⟩
  refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
  refine stepFull_assign_opaque (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
  refine stepFull_assign_opaque (by simp [hveps]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
  refine stepFull_weaken_W
    (stepFull_store_ptr_mask (W₁ := fun r o => rowBlockedFootprint DX N B (s.pids 0) (r, o))
      (W₂ := fun _ _ => False)
      (by simp [stepStmt, evalOp, Broadcast.leftIndex, Broadcast.rightIndex, -Tile.scalar_eta]; rfl)
      ?_ (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt])
      ?_ ?_) (fun _ _ h => Or.inl h)
  · simp [Stmt.TraceSafe, Op.SafeAt, MemAccess.SafeAt, MaskOpt.SafeAt,
      MemAccess.ActiveAddressSafe, MaskOpt.Active, evalOp,
      Broadcast.leftIndex, Broadcast.rightIndex, -Tile.scalar_eta]
    intro i hlt
    exact hBoundsDX i hlt
  · intro vAddr vm hA hM r o ⟨hr, j, hj, ho⟩
    simp [evalOp, Broadcast.leftIndex, Broadcast.rightIndex, -Tile.scalar_eta] at hA hM
    subst hA; subst hM
    exact ⟨(j, PUnit.unit), by simpa using hj, Prod.ext hr.symm ho.symm⟩
  · refine stepFull_nil fun r o hnot => ?_
    apply (foldl_writeMemTyped_preserve (TileShape.allIndices [B])
      (fun i : TileIndex [B] => i.1.val < N) .real DX
      (fun i => s.pids 0 * N + i.1.val) _ r o ?_ _).trans rfl
    intro i _ hlt ⟨hr, ho⟩
    exact hnot ⟨hr, i.1, hlt, ho⟩

/-- Row 5 (`l2_norm_triton2`): explicit per-program write frames for the backward kernel. -/
noncomputable def l2_norm_triton2_bwd_frames (X DY DX : RegionName) (rows N B : Nat)
    (s : BlockState) (hEps : ∃ v, s.regs .real [] "eps" = some v) :
    Kernel.GridFrames
      (VeriTile.Bench.Repairs.L2NormTriton2.backwardTemplateKernel X DY DX N B).toAlgKernel
      (grid1D rows) s :=
  mkGridFrames (fun i => rowBlockedFootprint DX N B (pid0 i).val) fun i => by
    let bounds : RegionBounds := fun _ => rows * N + N + 1
    have hrow : (pid0 i).val < rows := (pid0 i).isLt
    have hbound : ∀ col, col < N → (pid0 i).val * N + col < rows * N := by
      intro col hcol
      have h1 : ((pid0 i).val + 1) * N ≤ rows * N := Nat.mul_le_mul_right N hrow
      rw [Nat.add_mul, Nat.one_mul] at h1
      omega
    obtain ⟨F, hEx, hPres, _⟩ := (l2_norm_triton2_bwd_step X DY DX N B bounds (s.withGridIndex i) hEps
      (fun col hc => by rw [withGridIndex_pids_zero]; dsimp only [bounds]; have := hbound col.val hc; omega)
      (fun col hc => by rw [withGridIndex_pids_zero]; dsimp only [bounds]; have := hbound col.val hc; omega)
      (fun col hc => by rw [withGridIndex_pids_zero]; dsimp only [bounds]; have := hbound col.val hc; omega)).1
    rw [withGridIndex_pids_zero] at hPres
    exact ⟨F, hEx, fun r o hnot => (hPres r o hnot).trans rfl⟩

/-- Row 5 (`l2_norm_triton2`): distinct row programs in the backward kernel have disjoint
write footprints. -/
theorem l2_norm_triton2_bwd_writes_disjoint (X DY DX : RegionName) (rows N B : Nat)
    (s : BlockState) (hEps : ∃ v, s.regs .real [] "eps" = some v) :
    Kernel.GridWritesDisjoint (l2_norm_triton2_bwd_frames X DY DX rows N B s hEps) :=
  rowBlockedFootprint_disjoint DX N B

/-- Row 5 (`l2_norm_triton2`): purely structural whole-grid verification of
`L2NormTriton2.backwardTemplateKernel` over `grid1D rows` with runtime FP32 scalar `eps`,
including per-program read-domain locality on `l2BwdReadDom`. -/
theorem l2_norm_triton2_bwd_structural (X DY DX : RegionName) (rows N B : Nat)
    (bounds : RegionBounds) (s : BlockState)
    (hEps : ∃ v, s.regs .real [] "eps" = some v)
    (hBoundsX : rows * N ≤ bounds X) (hBoundsDY : rows * N ≤ bounds DY)
    (hBoundsDX : rows * N ≤ bounds DX) :
    GridStructural (VeriTile.Bench.Repairs.L2NormTriton2.backwardTemplateKernel X DY DX N B)
      (grid1D rows) (fun i => rowBlockedFootprint DX N B (pid0 i).val)
      (fun i => l2BwdReadDom X DY N B (pid0 i).val) bounds s :=
  mkGridStructural (l2_norm_triton2_bwd_toAlgorithm_ok X DY DX N B)
    (rowBlockedFootprint_disjoint DX N B)
    (fun s' hregs m =>
      let f := l2_norm_triton2_bwd_frames X DY DX rows N B s' (by simpa [hregs] using hEps) m
      ⟨f.final, f.h_exec, fun r o h => (f.h_writeWithin r o h).symm⟩)
    fun i => by
      have hrow : (pid0 i).val < rows := (pid0 i).isLt
      have hbound : ∀ col, col < N → (pid0 i).val * N + col < rows * N := by
        intro col hcol
        have h1 : ((pid0 i).val + 1) * N ≤ rows * N := Nat.mul_le_mul_right N hrow
        rw [Nat.add_mul, Nat.one_mul] at h1
        omega
      have h := l2_norm_triton2_bwd_step X DY DX N B bounds (s.withGridIndex i) hEps
        (fun col hc => by rw [withGridIndex_pids_zero]; exact Nat.lt_of_lt_of_le (hbound col.val hc) hBoundsX)
        (fun col hc => by rw [withGridIndex_pids_zero]; exact Nat.lt_of_lt_of_le (hbound col.val hc) hBoundsDY)
        (fun col hc => by rw [withGridIndex_pids_zero]; exact Nat.lt_of_lt_of_le (hbound col.val hc) hBoundsDX)
      simpa [withGridIndex_pids_zero] using h

/-! ### Row 6: `l2_norm_bwd` -/

/-- Active write footprint of one strided row program in `l2_norm_bwd`:
region `O` at `row * rowStride + col * colStride` for `col < B` and `col < N`. -/
def stridedRowBlockedFootprint (O : RegionName) (rowStride colStride N B row : Nat) :
    WriteFootprint :=
  fun a => a.1 = O ∧ ∃ col : Fin B, col.val < N ∧ a.2 = row * rowStride + col.val * colStride

/-- Per-program read domain of one strided row program in `l2_norm_bwd`:
row `row` of `X` (`row * st.xRow + col * st.xCol`) and `DY` (`row * st.dyRow + col * st.dyCol`)
for active lanes `col < min B N`. -/
def stridedL2BwdReadDom (X DY : RegionName)
    (st : VeriTile.Bench.Repairs.L2NormBwd.Strides) (N B row : Nat)
    (r : RegionName) (o : Nat) : Prop :=
  (r = X ∧ ∃ col : Fin B, col.val < N ∧ o = row * st.xRow + col.val * st.xCol) ∨
  (r = DY ∧ ∃ col : Fin B, col.val < N ∧ o = row * st.dyRow + col.val * st.dyCol)

private theorem stridedRowBlockedFootprint_disjoint {rows : Nat} (O : RegionName)
    (rowStride colStride N B : Nat)
    (hStride : ∀ c : Fin B, c.val < N → c.val * colStride < rowStride) :
    ∀ i₁ i₂ : GridIndex (grid1D rows), i₁ ≠ i₂ →
      WriteFootprint.disjoint
        (stridedRowBlockedFootprint O rowStride colStride N B (pid0 i₁).val)
        (stridedRowBlockedFootprint O rowStride colStride N B (pid0 i₂).val) := by
  intro i₁ i₂ hne ⟨r, o⟩ ⟨_, c₁, hc₁, h₁⟩ ⟨_, c₂, hc₂, h₂⟩
  have ⟨hrow, _⟩ := div_mod_unique (hStride c₁ hc₁) (hStride c₂ hc₂) (h₁.symm.trans h₂)
  exact hne (pid0_injective (Fin.ext hrow))

private theorem l2_norm_bwd_toAlgorithm_ok (X DY DX : RegionName)
    (st : VeriTile.Bench.Repairs.L2NormBwd.Strides) (N B : Nat) :
    (VeriTile.Bench.Repairs.L2NormBwd.sourceKernel X DY DX st N B).toAlgorithm? =
      Except.ok (VeriTile.Bench.Repairs.L2NormBwd.sourceKernel X DY DX st N B).toAlgKernel := by
  simp [VeriTile.Bench.Repairs.L2NormBwd.sourceKernel]

private theorem l2_norm_bwd_step (X DY DX : RegionName)
    (st : VeriTile.Bench.Repairs.L2NormBwd.Strides) (N B : Nat) (bounds : RegionBounds)
    (s : BlockState) (hEps : ∃ v, s.regs .real [] "eps" = some v)
    (hBoundsX : ∀ col : Fin B, col.val < N → s.pids 0 * st.xRow + col.val * st.xCol < bounds X)
    (hBoundsDY : ∀ col : Fin B, col.val < N → s.pids 0 * st.dyRow + col.val * st.dyCol < bounds DY)
    (hBoundsDX : ∀ col : Fin B, col.val < N → s.pids 0 * st.dxRow + col.val * st.dxCol < bounds DX) :
    StepFull (stridedL2BwdReadDom X DY st N B (s.pids 0)) bounds
      (VeriTile.Bench.Repairs.L2NormBwd.sourceKernel X DY DX st N B).toAlgKernel.body s
      (fun F => ∀ r o, ¬ stridedRowBlockedFootprint DX st.dxRow st.dxCol N B (s.pids 0) (r, o) →
        F.mem r o = s.mem r o)
      (fun r o => stridedRowBlockedFootprint DX st.dxRow st.dxCol N B (s.pids 0) (r, o)) := by
  obtain ⟨veps, hveps⟩ := hEps
  simp only [VeriTile.Bench.Repairs.L2NormBwd.sourceKernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeDType.eraseDType, Except.bind, bind]
  -- row, X, DX, DY, cols, load X, x, x, var, rstd, mask, load DY, dy, dy, dx, store DX
  refine stepFull_assign_pure (by simp [evalOp, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.bop, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, int_natCast_mul_toNat]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.bop, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, int_natCast_mul_toNat]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.bop, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, int_natCast_mul_toNat]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.vec]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_load (by simp [evalOp]) ?_ ?_ fun _ => ?_
  · simp [Op.SafeAt, MemAccess.ActiveAddressSafe, MaskOpt.Active, evalOp, Tile.bop, Tile.cop,
      NumericDType.mul, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
      Tile.scalar, -Tile.scalar_eta, int_natCast_mul_toNat]
    intro i hlt
    exact hBoundsX i hlt
  · refine readsOnly_load_ptr_maskOther (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt])
      (fun _ => by simp [Op.SafeAt]) fun vAddr vm hA hM i hAct => ?_
    simp [evalOp, Tile.bop, Tile.cop, NumericDType.mul, ComparableDType.lt, Broadcast.leftIndex,
      Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, int_natCast_mul_toNat] at hA hM
    subst hA; subst hM
    exact Or.inl ⟨rfl, i.1, by simpa using hAct, rfl⟩
  refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
  refine stepFull_assign_opaque (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
  refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
  refine stepFull_assign_opaque (by simp [evalOp, hveps]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_load (by simp [evalOp]) ?_ ?_ fun _ => ?_
  · simp [Op.SafeAt, MemAccess.ActiveAddressSafe, MaskOpt.Active, evalOp, Tile.bop, Tile.cop,
      NumericDType.mul, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
      Tile.scalar, -Tile.scalar_eta, int_natCast_mul_toNat]
    intro i hlt
    exact hBoundsDY i hlt
  · refine readsOnly_load_ptr_maskOther (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt])
      (fun _ => by simp [Op.SafeAt]) fun vAddr vm hA hM i hAct => ?_
    simp [evalOp, Tile.bop, Tile.cop, NumericDType.mul, ComparableDType.lt, Broadcast.leftIndex,
      Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, int_natCast_mul_toNat] at hA hM
    subst hA; subst hM
    exact Or.inr ⟨rfl, i.1, by simpa using hAct, rfl⟩
  refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
  refine stepFull_assign_opaque (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
  refine stepFull_assign_opaque (by simp [hveps]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
  refine stepFull_weaken_W
    (stepFull_store_ptr_mask (W₁ := fun r o => stridedRowBlockedFootprint DX st.dxRow st.dxCol N B (s.pids 0) (r, o))
      (W₂ := fun _ _ => False)
      (by simp [stepStmt, evalOp, Tile.bop, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, int_natCast_mul_toNat]; rfl)
      ?_ (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt])
      ?_ ?_) (fun _ _ h => Or.inl h)
  · simp [Stmt.TraceSafe, Op.SafeAt, MemAccess.SafeAt, MaskOpt.SafeAt,
      MemAccess.ActiveAddressSafe, MaskOpt.Active, evalOp, Tile.bop, NumericDType.mul,
      Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, int_natCast_mul_toNat]
    intro i hlt
    exact hBoundsDX i hlt
  · intro vAddr vm hA hM r o ⟨hr, j, hj, ho⟩
    simp [evalOp, Tile.bop, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex,
      Tile.scalar, -Tile.scalar_eta, int_natCast_mul_toNat] at hA hM
    subst hA; subst hM
    exact ⟨(j, PUnit.unit), by simpa using hj, Prod.ext hr.symm ho.symm⟩
  · refine stepFull_nil fun r o hnot => ?_
    apply (foldl_writeMemTyped_preserve (TileShape.allIndices [B])
      (fun i : TileIndex [B] => i.1.val < N) .real DX
      (fun i => s.pids 0 * st.dxRow + i.1.val * st.dxCol) _ r o ?_ _).trans rfl
    intro i _ hlt ⟨hr, ho⟩
    exact hnot ⟨hr, i.1, hlt, ho⟩

/-- Row 6 (`l2_norm_bwd`): explicit per-program write frames over a 1D row grid. -/
noncomputable def l2_norm_bwd_frames (X DY DX : RegionName)
    (st : VeriTile.Bench.Repairs.L2NormBwd.Strides) (rows N B : Nat)
    (s : BlockState) (hEps : ∃ v, s.regs .real [] "eps" = some v) :
    Kernel.GridFrames
      (VeriTile.Bench.Repairs.L2NormBwd.sourceKernel X DY DX st N B).toAlgKernel
      (grid1D rows) s :=
  mkGridFrames (fun i => stridedRowBlockedFootprint DX st.dxRow st.dxCol N B (pid0 i).val) fun i => by
    let bounds : RegionBounds := fun _ =>
      rows * (st.xRow + st.dyRow + st.dxRow) + N * (st.xCol + st.dyCol + st.dxCol) + 1
    have hrow : (pid0 i).val < rows := (pid0 i).isLt
    obtain ⟨F, hEx, hPres, _⟩ := (l2_norm_bwd_step X DY DX st N B bounds (s.withGridIndex i) hEps
      (fun col hc => by
        rw [withGridIndex_pids_zero]; dsimp only [bounds]
        have := Nat.mul_le_mul_right st.xRow (Nat.le_of_lt hrow)
        have := Nat.mul_le_mul_right st.xCol (Nat.le_of_lt hc)
        have : rows * st.xRow ≤ rows * (st.xRow + st.dyRow + st.dxRow) := Nat.mul_le_mul_left rows (by omega)
        have : N * st.xCol ≤ N * (st.xCol + st.dyCol + st.dxCol) := Nat.mul_le_mul_left N (by omega)
        omega)
      (fun col hc => by
        rw [withGridIndex_pids_zero]; dsimp only [bounds]
        have := Nat.mul_le_mul_right st.dyRow (Nat.le_of_lt hrow)
        have := Nat.mul_le_mul_right st.dyCol (Nat.le_of_lt hc)
        have : rows * st.dyRow ≤ rows * (st.xRow + st.dyRow + st.dxRow) := Nat.mul_le_mul_left rows (by omega)
        have : N * st.dyCol ≤ N * (st.xCol + st.dyCol + st.dxCol) := Nat.mul_le_mul_left N (by omega)
        omega)
      (fun col hc => by
        rw [withGridIndex_pids_zero]; dsimp only [bounds]
        have := Nat.mul_le_mul_right st.dxRow (Nat.le_of_lt hrow)
        have := Nat.mul_le_mul_right st.dxCol (Nat.le_of_lt hc)
        have : rows * st.dxRow ≤ rows * (st.xRow + st.dyRow + st.dxRow) := Nat.mul_le_mul_left rows (by omega)
        have : N * st.dxCol ≤ N * (st.xCol + st.dyCol + st.dxCol) := Nat.mul_le_mul_left N (by omega)
        omega)).1
    rw [withGridIndex_pids_zero] at hPres
    exact ⟨F, hEx, fun r o hnot => (hPres r o hnot).trans rfl⟩

/-- Row 6 (`l2_norm_bwd`): distinct row programs have disjoint write footprints whenever
each active column offset stays strictly below `st.dxRow`. -/
theorem l2_norm_bwd_writes_disjoint (X DY DX : RegionName)
    (st : VeriTile.Bench.Repairs.L2NormBwd.Strides) (rows N B : Nat)
    (hStride : ∀ c : Fin B, c.val < N → c.val * st.dxCol < st.dxRow)
    (s : BlockState) (hEps : ∃ v, s.regs .real [] "eps" = some v) :
    Kernel.GridWritesDisjoint (l2_norm_bwd_frames X DY DX st rows N B s hEps) :=
  stridedRowBlockedFootprint_disjoint DX st.dxRow st.dxCol N B hStride

/-- Row 6 (`l2_norm_bwd`): purely structural whole-grid verification of
`L2NormBwd.sourceKernel` over `grid1D rows` with runtime FP32 scalar `eps` and
arbitrary nonnegative `Strides`, including per-program read-domain locality on
`stridedL2BwdReadDom`. -/
theorem l2_norm_bwd_structural (X DY DX : RegionName)
    (st : VeriTile.Bench.Repairs.L2NormBwd.Strides) (rows N B : Nat)
    (bounds : RegionBounds)
    (hStride : ∀ c : Fin B, c.val < N → c.val * st.dxCol < st.dxRow)
    (s : BlockState) (hEps : ∃ v, s.regs .real [] "eps" = some v)
    (hBoundsX : ∀ row (col : Fin B), row < rows → col.val < N →
      row * st.xRow + col.val * st.xCol < bounds X)
    (hBoundsDY : ∀ row (col : Fin B), row < rows → col.val < N →
      row * st.dyRow + col.val * st.dyCol < bounds DY)
    (hBoundsDX : ∀ row (col : Fin B), row < rows → col.val < N →
      row * st.dxRow + col.val * st.dxCol < bounds DX) :
    GridStructural (VeriTile.Bench.Repairs.L2NormBwd.sourceKernel X DY DX st N B)
      (grid1D rows)
      (fun i => stridedRowBlockedFootprint DX st.dxRow st.dxCol N B (pid0 i).val)
      (fun i => stridedL2BwdReadDom X DY st N B (pid0 i).val)
      bounds s :=
  mkGridStructural (l2_norm_bwd_toAlgorithm_ok X DY DX st N B)
    (stridedRowBlockedFootprint_disjoint DX st.dxRow st.dxCol N B hStride)
    (fun s' hregs m =>
      let f := l2_norm_bwd_frames X DY DX st rows N B s' (by simpa [hregs] using hEps) m
      ⟨f.final, f.h_exec, fun r o h => (f.h_writeWithin r o h).symm⟩)
    fun i => by
      have h := l2_norm_bwd_step X DY DX st N B bounds (s.withGridIndex i) hEps
        (fun col hc => by rw [withGridIndex_pids_zero]; exact hBoundsX (pid0 i).val col (pid0 i).isLt hc)
        (fun col hc => by rw [withGridIndex_pids_zero]; exact hBoundsDY (pid0 i).val col (pid0 i).isLt hc)
        (fun col hc => by rw [withGridIndex_pids_zero]; exact hBoundsDX (pid0 i).val col (pid0 i).isLt hc)
      simpa [withGridIndex_pids_zero] using h

/-! ### Shared Cross-Entropy Backward Footprint (Rows 7–9 & 10) -/

/-- Active write footprint of one 2D `(row, colBlock)` backward program in
`cross_entropy1`, `cross_entropy2`, `cross_entropy_ops`, and `fast_ce_loss`:
region `O` at `base + row * rowStride + (colBlock * block + j)` for `j < block`
and `colBlock * block + j < cols`. -/
def ceBwdFootprint (O : RegionName) (base rowStride cols block row colBlock : Nat) :
    WriteFootprint :=
  fun a => a.1 = O ∧ ∃ j : Fin block, colBlock * block + j.val < cols ∧
    a.2 = base + row * rowStride + (colBlock * block + j.val)

private theorem ceBwdFootprint_disjoint {rows nBlocks : Nat} (O : RegionName)
    (base rowStride cols block : Nat) (hStride : cols ≤ rowStride) :
    ∀ i₁ i₂ : GridIndex (grid2D rows nBlocks), i₁ ≠ i₂ →
      WriteFootprint.disjoint
        (ceBwdFootprint O base rowStride cols block (pid2D0 i₁).val (pid2D1 i₁).val)
        (ceBwdFootprint O base rowStride cols block (pid2D0 i₂).val (pid2D1 i₂).val) := by
  intro i₁ i₂ hne ⟨r, o⟩ ⟨_, j₁, hc₁, h₁⟩ ⟨_, j₂, hc₂, h₂⟩
  have heq : (pid2D0 i₁).val * rowStride + ((pid2D1 i₁).val * block + j₁.val) =
      (pid2D0 i₂).val * rowStride + ((pid2D1 i₂).val * block + j₂.val) := by
    have := h₁.symm.trans h₂
    omega
  have ⟨hrow, hcol⟩ := div_mod_unique (Nat.lt_of_lt_of_le hc₁ hStride)
    (Nat.lt_of_lt_of_le hc₂ hStride) heq
  have ⟨hblk, _⟩ := div_mod_unique j₁.isLt j₂.isLt hcol
  exact hne (pid2D_injective (Fin.ext hrow) (Fin.ext hblk))

private theorem ceFwd_shifted_in_block {cb block cols : Nat} {shifted : Int}
    (hge : (cb : Int) * (block : Int) ≤ shifted)
    (hlt : shifted < if (cols : Int) < ((cb : Int) + 1) * (block : Int)
                     then (cols : Int) else ((cb : Int) + 1) * (block : Int)) :
    ∃ j : Fin block, cb * block + j.val < cols ∧ cb * block + j.val = shifted.toNat := by
  have hnn : (0 : Int) ≤ (cb : Int) * (block : Int) :=
    Int.mul_nonneg (Int.natCast_nonneg _) (Int.natCast_nonneg _)
  have hmul : ((cb : Int) * (block : Int)).toNat = cb * block := int_natCast_mul_toNat cb block
  have hle : cb * block ≤ shifted.toNat := by omega
  have hlt1 : shifted.toNat < cols := by split_ifs at hlt <;> omega
  have hlt2 : shifted.toNat < (cb + 1) * block := by
    have h1 : shifted < ((cb : Int) + 1) * (block : Int) := by split_ifs at hlt <;> omega
    have h2 : (((cb + 1 : Nat) : Int) * (block : Int)).toNat = (cb + 1) * block :=
      int_natCast_mul_toNat (cb + 1) block
    push_cast at h2
    omega
  have hsub : shifted.toNat - cb * block < block := by
    rw [Nat.add_mul, Nat.one_mul] at hlt2; omega
  refine ⟨⟨shifted.toNat - cb * block, hsub⟩, ?_, ?_⟩ <;> dsimp only <;> omega

/-- Per-program read domain of one 2D `(row, colBlock)` forward program in
`cross_entropy1`, `cross_entropy2`, and `cross_entropy_ops`:
`labels[labelsBase + row]` and the active lanes of `logits` for `(row, colBlock)`. -/
def ceFwdReadDom (labels logits : RegionName)
    (labelsBase logitsBase logitsStride cols block row colBlock : Nat)
    (r : RegionName) (o : Nat) : Prop :=
  (r = labels ∧ o = labelsBase + row) ∨
  (r = logits ∧ ∃ j : Fin block, colBlock * block + j.val < cols ∧
    o = logitsBase + row * logitsStride + (colBlock * block + j.val))

/-- Per-program read domain of one 2D `(row, colBlock)` backward program in
`cross_entropy1`, `cross_entropy2`, `cross_entropy_ops`, and `fast_ce_loss`:
`labels[labelsBase + row]`, `upstream[upstreamBase + row * upstreamStride]`,
`lse[lseBase + row]`, and the active lanes of `logits` for `(row, colBlock)`. -/
def ceBwdReadDom (labels upstream logits lse : RegionName)
    (labelsBase upstreamBase upstreamStride logitsBase logitsStride lseBase cols block row colBlock : Nat)
    (r : RegionName) (o : Nat) : Prop :=
  ((r = labels ∧ o = labelsBase + row) ∨
   (r = upstream ∧ o = upstreamBase + row * upstreamStride)) ∨
  ((r = lse ∧ o = lseBase + row) ∨
   (r = logits ∧ ∃ j : Fin block, colBlock * block + j.val < cols ∧
     o = logitsBase + row * logitsStride + (colBlock * block + j.val)))

/-! ### Row 7: `cross_entropy1` -/

/-- Runtime FP32/int64 scalar preconditions matching `CrossEntropy1.RuntimeArgs.Bound`. -/
def ce1RuntimeRegsBound (s : BlockState) : Prop :=
  (∃ v, s.regs .real [] "smoothing" = some v) ∧
  (∃ v, s.regs .real [] "lse_square_scale" = some v) ∧
  (∃ v, s.regs .int [] "total_classes" = some v)

/-- Active write footprint of one 2D `(row, colBlock)` forward program in `cross_entropy1`:
one cell in `p.lse` and one cell in `p.loss`. -/
def ce1FwdFootprint (p : VeriTile.Bench.Repairs.CrossEntropy1.Parameters)
    (row colBlock : Nat) : WriteFootprint :=
  fun a =>
    a = (p.lse, p.lseBase + colBlock * p.rows + row) ∨
    a = (p.loss, p.lossBase + colBlock * p.rows + row)

private theorem ce1FwdFootprint_disjoint {nSplits : Nat}
    (p : VeriTile.Bench.Repairs.CrossEntropy1.Parameters) (hReg : p.lse ≠ p.loss) :
    ∀ i₁ i₂ : GridIndex (grid2D p.rows nSplits), i₁ ≠ i₂ →
      WriteFootprint.disjoint
        (ce1FwdFootprint p (pid2D0 i₁).val (pid2D1 i₁).val)
        (ce1FwdFootprint p (pid2D0 i₂).val (pid2D1 i₂).val) := by
  intro i₁ i₂ hne ⟨r, o⟩ h₁ h₂
  rcases h₁ with h₁ | h₁ <;> rcases h₂ with h₂ | h₂
  · injection h₁ with _ ho₁; injection h₂ with _ ho₂
    have ⟨hb, hr⟩ := div_mod_unique (pid2D0 i₁).isLt (pid2D0 i₂).isLt (by omega :
      (pid2D1 i₁).val * p.rows + (pid2D0 i₁).val = (pid2D1 i₂).val * p.rows + (pid2D0 i₂).val)
    exact hne (pid2D_injective (Fin.ext hr) (Fin.ext hb))
  · injection h₁ with hr₁ _; injection h₂ with hr₂ _; exact hReg (hr₁.symm.trans hr₂)
  · injection h₁ with hr₁ _; injection h₂ with hr₂ _; exact hReg (hr₂.symm.trans hr₁)
  · injection h₁ with _ ho₁; injection h₂ with _ ho₂
    have ⟨hb, hr⟩ := div_mod_unique (pid2D0 i₁).isLt (pid2D0 i₂).isLt (by omega :
      (pid2D1 i₁).val * p.rows + (pid2D0 i₁).val = (pid2D1 i₂).val * p.rows + (pid2D0 i₂).val)
    exact hne (pid2D_injective (Fin.ext hr) (Fin.ext hb))

private theorem cross_entropy1_fwd_toAlgorithm_ok
    (p : VeriTile.Bench.Repairs.CrossEntropy1.Parameters) :
    (VeriTile.Bench.Repairs.CrossEntropy1.forwardSyntax p).toAlgorithm? =
      Except.ok (VeriTile.Bench.Repairs.CrossEntropy1.forwardSyntax p).toAlgKernel := by
  simp [VeriTile.Bench.Repairs.CrossEntropy1.forwardSyntax,
    VeriTile.Bench.Repairs.CrossEntropy1.forwardKernel]

set_option maxHeartbeats 1200000 in
private theorem cross_entropy1_fwd_step
    (p : VeriTile.Bench.Repairs.CrossEntropy1.Parameters) (bounds : RegionBounds)
    (hB : 0 < p.block) (s : BlockState) (hRT : ce1RuntimeRegsBound s)
    (hBoundsLabels : p.labelsBase + s.pids 0 < bounds p.labels.cast)
    (hBoundsLogits : ∀ col, col < p.cols → p.logitsBase + s.pids 0 * p.logitsStride + col < bounds p.logits)
    (hBoundsLse : p.lseBase + s.pids 1 * p.rows + s.pids 0 < bounds p.lse)
    (hBoundsLoss : p.lossBase + s.pids 1 * p.rows + s.pids 0 < bounds p.loss) :
    StepFull
      (ceFwdReadDom p.labels.cast p.logits p.labelsBase p.logitsBase p.logitsStride p.cols p.block
        (s.pids 0) (s.pids 1))
      bounds (VeriTile.Bench.Repairs.CrossEntropy1.forwardSyntax p).toAlgKernel.body s
      (fun F => ∀ r o, ¬ ce1FwdFootprint p (s.pids 0) (s.pids 1) (r, o) → F.mem r o = s.mem r o)
      (fun r o => ce1FwdFootprint p (s.pids 0) (s.pids 1) (r, o)) := by
  obtain ⟨⟨vsm, hvsm⟩, ⟨vsq, hvsq⟩, ⟨vtc, hvtc⟩⟩ := hRT
  simp only [VeriTile.Bench.Repairs.CrossEntropy1.forwardSyntax,
    VeriTile.Bench.Repairs.CrossEntropy1.forwardKernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, 
    ComputeDType.eraseDType, Except.bind, bind]
  -- 5 scalar binds + row_idx + col_block_idx + logits_ptr + col_offsets
  refine stepFull_assign_pure (by simp [evalOp]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.bop, NumericDType.add, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.bop, NumericDType.add, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, Tile.vec]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  -- label_idx = tl.load(labels_ptr + row_idx)
  refine stepFull_assign_load (by simp [evalOp]) ?_ ?_ fun vlbl => ?_
  · simp [Op.SafeAt, MaskOpt.Active, evalOp, Tile.bop, NumericDType.add,
      Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
    exact hBoundsLabels
  · refine readsOnly_load_region_none (fun _ => by simp [Op.SafeAt]) fun vOff hA _ => ?_
    simp [evalOp, Tile.bop, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex,
      Tile.scalar, -Tile.scalar_eta] at hA
    subst hA
    exact Or.inl ⟨rfl, rfl⟩
  -- __veritile_load_0 = tl.load(logits_ptr + col_offsets, ...)
  refine stepFull_assign_load (by simp [evalOp]) ?_ ?_ fun _ => ?_
  · simp [Op.SafeAt, MaskOpt.Active, evalOp, Tile.cop, 
      ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
      Tile.scalar, -Tile.scalar_eta]
    intro i hlt
    exact hBoundsLogits _ (int_natCast_mul_add_lt hlt)
  · refine readsOnly_load_ptr_maskOther (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt])
      (fun _ => by simp [Op.SafeAt]) fun vAddr vm hA hM i hAct => ?_
    simp [evalOp, Tile.cop, ComparableDType.lt,
      Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta] at hA hM
    subst hA; subst hM
    exact Or.inr ⟨rfl, i.1, int_natCast_mul_add_lt (by simpa using hAct), rfl⟩
  -- logits = castFloat
  refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun vlogits => ?_
  -- max_logits = tl.max(logits, 0)
  refine stepFull_assign_opaque (evalOp_reduceMax_1d_zero hB _ _ (by simp; rfl))
    (fun _ => by simp [Op.SafeAt]) fun vmax => ?_
  -- if HAS_SMOOTHING: sum_logits = ...
  let PreSm (st : BlockState) : Prop :=
    st.mem = s.mem ∧
    st.regs .int [] "ignored_index" = some (Tile.scalar p.ignored) ∧
    st.regs .int [] "class_start_idx" = some (Tile.scalar p.classStart) ∧
    st.regs .int [] "n_cols" = some (Tile.scalar (p.cols : Int)) ∧
    st.regs .int [] "n_rows" = some (Tile.scalar (p.rows : Int)) ∧
    st.regs .int [] "row_idx" = some (Tile.scalar (s.pids 0 : Int)) ∧
    st.regs .int [] "col_block_idx" = some (Tile.scalar (s.pids 1 : Int)) ∧
    st.regs .ptr [] "logits_ptr" = some (Tile.scalar (p.logits, p.logitsBase + s.pids 0 * p.logitsStride)) ∧
    (∃ vcol, st.regs .int [p.block] "col_offsets" = some vcol) ∧
    st.regs .int [] "label_idx" = some vlbl ∧
    st.regs .real [p.block] "logits" = some vlogits ∧
    st.regs .real [] "max_logits" = some vmax ∧
    st.regs .real [] "smoothing" = some vsm ∧
    st.regs .real [] "lse_square_scale" = some vsq ∧
    st.regs .int [] "total_classes" = some vtc
  refine stepFull_abstract_state (Pre := PreSm)
    ⟨by simp, by simp [Tile.scalar, -Tile.scalar_eta], by simp [Tile.scalar, -Tile.scalar_eta],
      by simp [Tile.scalar, -Tile.scalar_eta], by simp [Tile.scalar, -Tile.scalar_eta],
      by simp [Tile.scalar, -Tile.scalar_eta], by simp [Tile.scalar, -Tile.scalar_eta],
      by simp [Tile.scalar, -Tile.scalar_eta], by simp, by simp, by simp, by simp,
      by simpa using hvsm, by simpa using hvsq, by simpa using hvtc⟩
    fun st0 ⟨hmem0, hIgn0, hCs0, hNc0, hNr0, hRow0, hCb0, hLp0, ⟨vcol0, hCol0⟩, hLbl0, hLog0, hMax0, hSm0, hSq0, hTc0⟩ => ?_
  let PostSm (st : BlockState) : Prop :=
    PreSm st ∧ (p.hasSmoothing = Bool.true → ∃ vs, st.regs .real [] "sum_logits" = some vs)
  refine stepFull_ifThen_join_pure (b := p.hasSmoothing) (Post := PostSm)
    (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) ?_ ?_ ?_
  · intro _
    refine stepFull_assign_opaque (by simp [evalOp, hCol0, hNc0, hLog0]) (fun _ => by simp [Op.SafeAt]) fun vsum => ?_
    exact stepFull_nil ⟨⟨hmem0, by simpa using hIgn0, by simpa using hCs0, by simpa using hNc0,
      by simpa using hNr0, by simpa using hRow0, by simpa using hCb0, by simpa using hLp0,
      ⟨vcol0, by simpa using hCol0⟩, by simpa using hLbl0, by simpa using hLog0, by simpa using hMax0,
      by simpa using hSm0, by simpa using hSq0, by simpa using hTc0⟩, fun _ => ⟨vsum, by simp⟩⟩
  · intro hSm
    exact ⟨⟨hmem0, hIgn0, hCs0, hNc0, hNr0, hRow0, hCb0, hLp0, ⟨vcol0, hCol0⟩, hLbl0, hLog0, hMax0, hSm0, hSq0, hTc0⟩,
      fun h => by rw [hSm] at h; cases h⟩
  · intro st1 ⟨⟨hmem1, hIgn, hCs, hNc, hNr, hRow, hCb, hLp, _, hLbl, hLog, hMax, hSmR, hSqR, hTcR⟩, hSum⟩
    -- lse = tl.log(...) + max_logits
    refine stepFull_assign_opaque (by simp [evalOp, hLog, hMax]) (fun _ => by simp [Op.SafeAt]) fun vlse => ?_
    -- tl.store(lse_ptr + col_block_idx * n_rows + row_idx, lse)
    refine stepFull_store_region_none
      (W₁ := fun r o => (r, o) = (p.lse, p.lseBase + s.pids 1 * p.rows + s.pids 0))
      (W₂ := fun r o => (r, o) = (p.loss, p.lossBase + s.pids 1 * p.rows + s.pids 0))
      (by simp [stepStmt, evalOp, hCb, hNr, hRow, Tile.bop, NumericDType.add, NumericDType.mul,
        Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl)
      ?_ (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt]) ?_ ?_
    · simp [Stmt.TraceSafe, Op.SafeAt, MemAccess.SafeAt, MaskOpt.SafeAt, MaskOpt.Active,
        evalOp, hCb, hNr, hRow, Tile.bop, NumericDType.add, NumericDType.mul,
        Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
      exact hBoundsLse
    · intro vOff hA r o hEq
      simp [evalOp, hCb, hNr, hRow, Tile.bop, NumericDType.add, NumericDType.mul,
        Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta] at hA
      subst hA
      injection hEq with hr ho
      exact ⟨PUnit.unit, hr.symm, ho.symm⟩
    -- After lse store: preserves all regs and preserves mem outside ce1FwdFootprint
    have hMemLse : ∀ r o, ¬ ce1FwdFootprint p (s.pids 0) (s.pids 1) (r, o) →
        ((st1.setReg "lse" .real [] vlse).writeMem p.lse
          (p.lseBase + s.pids 1 * p.rows + s.pids 0) (WithBot.unbotD 0 (vlse.data PUnit.unit))).mem r o = s.mem r o := by
      intro r o hnot
      have hne : ¬ (r = p.lse ∧ o = p.lseBase + s.pids 1 * p.rows + s.pids 0) := fun ⟨hr, ho⟩ =>
        hnot (Or.inl (Prod.ext hr ho))
      rw [writeMem_mem_other _ _ _ _ _ _ hne]
      exact congrFun (congrFun hmem1 r) o
    -- if label_idx == ignored_index:
    let PostLoss (st : BlockState) : Prop :=
      (∀ r o, ¬ ce1FwdFootprint p (s.pids 0) (s.pids 1) (r, o) → st.mem r o = s.mem r o) ∧
      st.regs .int [] "col_block_idx" = some (Tile.scalar (s.pids 1 : Int)) ∧
      st.regs .int [] "n_rows" = some (Tile.scalar (p.rows : Int)) ∧
      st.regs .int [] "row_idx" = some (Tile.scalar (s.pids 0 : Int)) ∧
      (∃ vloss, st.regs .real [] "loss" = some vloss)
    refine stepFull_ifThenElse_join_pure (b := decide (vlbl.data PUnit.unit = p.ignored)) (Post := PostLoss)
      (by simp [evalOp, hLbl, hIgn, Tile.cop, ComparableDType.eq, Broadcast.leftIndex,
        Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta])
      (fun _ => by simp [Op.SafeAt]) ?_ ?_ ?_
    · intro _
      refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun vloss => ?_
      exact stepFull_nil ⟨hMemLse, by simpa using hCb, by simpa using hNr, by simpa using hRow, ⟨vloss, by simp⟩⟩
    · intro _
      -- label_idx -= class_start_idx
      refine stepFull_assign_pure
        (by simp [hLbl, hCs, Tile.bop, NumericDType.sub, Broadcast.leftIndex,
          Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl)
        (fun _ => by simp [Op.SafeAt]) ?_
      -- inner if: label_idx >= col_block_idx * B and label_idx < min(n_cols, (col_block_idx + 1) * B)
      let shifted : Int := vlbl.data PUnit.unit - p.classStart
      let condIn : Bool :=
        decide ((s.pids 1 : Int) * (p.block : Int) ≤ shifted) &&
        decide (shifted < if (p.cols : Int) < ((s.pids 1 : Int) + 1) * (p.block : Int)
                          then (p.cols : Int) else ((s.pids 1 : Int) + 1) * (p.block : Int))
      let PostInner (st : BlockState) : Prop :=
        (∀ r o, ¬ ce1FwdFootprint p (s.pids 0) (s.pids 1) (r, o) → st.mem r o = s.mem r o) ∧
        st.regs .int [] "col_block_idx" = some (Tile.scalar (s.pids 1 : Int)) ∧
        st.regs .int [] "n_rows" = some (Tile.scalar (p.rows : Int)) ∧
        st.regs .int [] "row_idx" = some (Tile.scalar (s.pids 0 : Int)) ∧
        st.regs .real [] "lse" = some vlse ∧
        st.regs .real [] "lse_square_scale" = some vsq ∧
        (∃ vloss, st.regs .real [] "loss" = some vloss)
      refine stepFull_ifThenElse_join_pure (b := condIn) (Post := PostInner)
        (by simp [condIn, shifted, evalOp, hCb, hNc, Tile.bop, Tile.cop,
          NumericDType.add, NumericDType.mul, ComparableDType.ge, ComparableDType.lt,
          Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta])
        (fun _ => by simp [Op.SafeAt]) ?_ ?_ ?_
      · intro hIn
        have hIn' := hIn
        simp only [condIn, Bool.and_eq_true, decide_eq_true_eq] at hIn'
        obtain ⟨jSh, hjShLt, hjShEq⟩ := ceFwd_shifted_in_block hIn'.1 hIn'.2
        have hBoundsShifted : shifted.toNat < p.cols := by rw [← hjShEq]; exact hjShLt
        -- logits_label = tl.load(logits_ptr + label_idx)
        refine stepFull_assign_load (by simp [evalOp, hLp]) ?_ ?_ fun _ => ?_
        · simp [Op.SafeAt, MaskOpt.Active, evalOp, hLp, Broadcast.leftIndex, Broadcast.rightIndex,
            Tile.scalar, -Tile.scalar_eta]
          exact hBoundsLogits shifted.toNat hBoundsShifted
        · refine readsOnly_load_ptr_none (fun _ => by simp [Op.SafeAt]) fun vAddr hA _ => ?_
          simp [evalOp, hLp, Broadcast.leftIndex, Broadcast.rightIndex,
            Tile.scalar, -Tile.scalar_eta] at hA
          subst hA
          exact Or.inr ⟨rfl, jSh, hjShLt, by simp [shifted, hjShEq]⟩
        -- if HAS_SMOOTHING:
        refine stepFull_ifThenElse_join_pure (b := p.hasSmoothing) (Post := PostInner)
          (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) ?_ ?_ (fun _ hP => stepFull_nil hP)
        · intro hSm
          obtain ⟨vsum, hvsum⟩ := hSum hSm
          refine stepFull_assign_opaque ?_ (fun _ => by cases p.split <;> simp [Op.SafeAt]) fun vloss => ?_
          · cases p.split <;> simp [evalOp, hSmR, hvsum, hTcR]
          · exact stepFull_nil ⟨hMemLse, by simpa using hCb, by simpa using hNr, by simpa using hRow,
              by simp, by simpa using hSqR, ⟨vloss, by simp⟩⟩
        · intro _
          refine stepFull_assign_opaque ?_ (fun _ => by cases p.split <;> simp [Op.SafeAt]) fun vloss => ?_
          · cases p.split <;> simp [evalOp]
          · exact stepFull_nil ⟨hMemLse, by simpa using hCb, by simpa using hNr, by simpa using hRow,
              by simp, by simpa using hSqR, ⟨vloss, by simp⟩⟩
      · intro _
        -- else branch of inner if: if HAS_SMOOTHING: ...
        refine stepFull_ifThenElse_join_pure (b := p.hasSmoothing) (Post := PostInner)
          (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) ?_ ?_ (fun _ hP => stepFull_nil hP)
        · intro hSm
          obtain ⟨vsum, hvsum⟩ := hSum hSm
          refine stepFull_assign_opaque ?_ (fun _ => by cases p.split <;> simp [Op.SafeAt]) fun vloss => ?_
          · cases p.split <;> simp [evalOp, hSmR, hvsum, hTcR]
          · exact stepFull_nil ⟨hMemLse, by simpa using hCb, by simpa using hNr, by simpa using hRow,
              by simp, by simpa using hSqR, ⟨vloss, by simp⟩⟩
        · intro _
          refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun vloss => ?_
          exact stepFull_nil ⟨hMemLse, by simpa using hCb, by simpa using hNr, by simpa using hRow,
            by simp, by simpa using hSqR, ⟨vloss, by simp⟩⟩
      · intro st2 ⟨hMem2, hCb2, hNr2, hRow2, hLse2, hSq2, vloss2, hLoss2⟩
        -- if not SPLIT: loss += lse_square_scale * lse * lse
        refine stepFull_ifThen_join_pure (b := !p.split) (Post := PostLoss)
          (by simp [evalOp, Tile.uop, Tile.scalar, -Tile.scalar_eta]) (fun _ => by simp [Op.SafeAt]) ?_ ?_
          (fun _ hP => stepFull_nil hP)
        · intro _
          refine stepFull_assign_opaque (by simp [hLoss2, hSq2, hLse2]) (fun _ => by simp [Op.SafeAt]) fun vloss3 => ?_
          exact stepFull_nil ⟨hMem2, by simpa using hCb2, by simpa using hNr2,
            by simpa using hRow2, ⟨vloss3, by simp⟩⟩
        · intro _
          exact ⟨hMem2, hCb2, hNr2, hRow2, ⟨vloss2, hLoss2⟩⟩
    · intro st3 ⟨hMem3, hCb3, hNr3, hRow3, vloss3, hLoss3⟩
      -- tl.store(loss_ptr + col_block_idx * n_rows + row_idx, loss)
      refine stepFull_weaken_W
        (stepFull_store_region_none
          (W₁ := fun r o => (r, o) = (p.loss, p.lossBase + s.pids 1 * p.rows + s.pids 0))
          (W₂ := fun _ _ => False)
          (by simp [stepStmt, evalOp, hCb3, hNr3, hRow3, hLoss3, Tile.bop, NumericDType.add,
            NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl)
          ?_ (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt]) ?_ ?_)
        (fun _ _ h => Or.inl h)
      · simp [Stmt.TraceSafe, Op.SafeAt, MemAccess.SafeAt, MaskOpt.SafeAt, MaskOpt.Active,
          evalOp, hCb3, hNr3, hRow3, Tile.bop, NumericDType.add, NumericDType.mul,
          Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
        exact hBoundsLoss
      · intro vOff hA r o hEq
        simp [evalOp, hCb3, hNr3, hRow3, Tile.bop, NumericDType.add, NumericDType.mul,
          Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta] at hA
        subst hA
        injection hEq with hr ho
        exact ⟨PUnit.unit, hr.symm, ho.symm⟩
      · refine stepFull_nil fun r o hnot => ?_
        have hne : ¬ (r = p.loss ∧ o = p.lossBase + s.pids 1 * p.rows + s.pids 0) := fun ⟨hr, ho⟩ =>
          hnot (Or.inr (Prod.ext hr ho))
        rw [writeMem_mem_other _ _ _ _ _ _ hne]
        exact hMem3 r o hnot

/-- Row 7 (`cross_entropy1`): explicit per-program write frames for `forwardSyntax`
over `grid2D p.rows nSplits` (all `hasSmoothing`/`split` modes). -/
noncomputable def cross_entropy1_fwd_frames
    (p : VeriTile.Bench.Repairs.CrossEntropy1.Parameters) (nSplits : Nat)
    (hB : 0 < p.block) (s : BlockState) (hRT : ce1RuntimeRegsBound s) :
    Kernel.GridFrames
      (VeriTile.Bench.Repairs.CrossEntropy1.forwardSyntax p).toAlgKernel
      (grid2D p.rows nSplits) s :=
  mkGridFrames (fun i => ce1FwdFootprint p (pid2D0 i).val (pid2D1 i).val) fun i => by
    let bounds : RegionBounds := fun _ =>
      p.labelsBase + p.logitsBase + p.lseBase + p.lossBase +
      p.rows * p.logitsStride + p.cols + nSplits * p.rows + p.rows + 1
    have h0 := (pid2D0 i).isLt
    have h1 := (pid2D1 i).isLt
    obtain ⟨F, hEx, hPres, _⟩ := (cross_entropy1_fwd_step p bounds hB (s.withGridIndex i) hRT
      (by rw [withGridIndex_pids2D_zero]; dsimp only [bounds]; omega)
      (fun col hc => by
        rw [withGridIndex_pids2D_zero]; dsimp only [bounds]
        have := Nat.mul_le_mul_right p.logitsStride (Nat.le_of_lt h0); omega)
      (by
        rw [withGridIndex_pids2D_zero, withGridIndex_pids2D_one]; dsimp only [bounds]
        have := Nat.mul_le_mul_right p.rows (Nat.le_of_lt h1); omega)
      (by
        rw [withGridIndex_pids2D_zero, withGridIndex_pids2D_one]; dsimp only [bounds]
        have := Nat.mul_le_mul_right p.rows (Nat.le_of_lt h1); omega)).1
    rw [withGridIndex_pids2D_zero, withGridIndex_pids2D_one] at hPres
    exact ⟨F, hEx, fun r o hnot => (hPres r o hnot).trans rfl⟩

/-- Row 7 (`cross_entropy1`): distinct 2D programs in `forwardSyntax` have disjoint write
footprints whenever `p.lse ≠ p.loss`. -/
theorem cross_entropy1_fwd_writes_disjoint
    (p : VeriTile.Bench.Repairs.CrossEntropy1.Parameters) (nSplits : Nat)
    (hB : 0 < p.block) (hReg : p.lse ≠ p.loss) (s : BlockState) (hRT : ce1RuntimeRegsBound s) :
    Kernel.GridWritesDisjoint (cross_entropy1_fwd_frames p nSplits hB s hRT) :=
  ce1FwdFootprint_disjoint p hReg

/-- Row 7 (`cross_entropy1`): purely structural whole-grid verification of
`CrossEntropy1.forwardSyntax` over `grid2D p.rows nSplits` for all combinations of
`p.hasSmoothing` and `p.split`, including per-program read-domain locality on `ceFwdReadDom`. -/
theorem cross_entropy1_fwd_structural
    (p : VeriTile.Bench.Repairs.CrossEntropy1.Parameters) (nSplits : Nat)
    (bounds : RegionBounds) (hB : 0 < p.block) (hReg : p.lse ≠ p.loss)
    (s : BlockState) (hRT : ce1RuntimeRegsBound s)
    (hBoundsLabels : ∀ row, row < p.rows → p.labelsBase + row < bounds p.labels.cast)
    (hBoundsLogits : ∀ row col, row < p.rows → col < p.cols →
      p.logitsBase + row * p.logitsStride + col < bounds p.logits)
    (hBoundsLse : ∀ row cb, row < p.rows → cb < nSplits →
      p.lseBase + cb * p.rows + row < bounds p.lse)
    (hBoundsLoss : ∀ row cb, row < p.rows → cb < nSplits →
      p.lossBase + cb * p.rows + row < bounds p.loss) :
    GridStructural (VeriTile.Bench.Repairs.CrossEntropy1.forwardSyntax p)
      (grid2D p.rows nSplits)
      (fun i => ce1FwdFootprint p (pid2D0 i).val (pid2D1 i).val)
      (fun i => ceFwdReadDom p.labels.cast p.logits p.labelsBase p.logitsBase p.logitsStride
        p.cols p.block (pid2D0 i).val (pid2D1 i).val)
      bounds s :=
  mkGridStructural (cross_entropy1_fwd_toAlgorithm_ok p) (ce1FwdFootprint_disjoint p hReg)
    (fun s' hregs m =>
      let f := cross_entropy1_fwd_frames p nSplits hB s' (by simpa [ce1RuntimeRegsBound, hregs] using hRT) m
      ⟨f.final, f.h_exec, fun r o h => (f.h_writeWithin r o h).symm⟩)
    fun i => by
      have h := cross_entropy1_fwd_step p bounds hB (s.withGridIndex i) hRT
        (by rw [withGridIndex_pids2D_zero]; exact hBoundsLabels _ (pid2D0 i).isLt)
        (fun col hc => by rw [withGridIndex_pids2D_zero]; exact hBoundsLogits _ col (pid2D0 i).isLt hc)
        (by rw [withGridIndex_pids2D_zero, withGridIndex_pids2D_one]; exact hBoundsLse _ _ (pid2D0 i).isLt (pid2D1 i).isLt)
        (by rw [withGridIndex_pids2D_zero, withGridIndex_pids2D_one]; exact hBoundsLoss _ _ (pid2D0 i).isLt (pid2D1 i).isLt)
      simpa [withGridIndex_pids2D_zero, withGridIndex_pids2D_one] using h

private theorem cross_entropy1_bwd_toAlgorithm_ok
    (p : VeriTile.Bench.Repairs.CrossEntropy1.Parameters) :
    (VeriTile.Bench.Repairs.CrossEntropy1.backwardSyntax p).toAlgorithm? =
      Except.ok (VeriTile.Bench.Repairs.CrossEntropy1.backwardSyntax p).toAlgKernel := by
  simp [VeriTile.Bench.Repairs.CrossEntropy1.backwardSyntax,
    VeriTile.Bench.Repairs.CrossEntropy1.backwardKernel]

set_option maxHeartbeats 1200000 in
private theorem cross_entropy1_bwd_step
    (p : VeriTile.Bench.Repairs.CrossEntropy1.Parameters) (bounds : RegionBounds)
    (s : BlockState) (hRT : ce1RuntimeRegsBound s)
    (hBoundsLabels : p.labelsBase + s.pids 0 < bounds p.labels.cast)
    (hBoundsUp : p.upstreamBase + s.pids 0 * p.upstreamStride < bounds p.upstream)
    (hBoundsLogits : ∀ col, col < p.cols → p.logitsBase + s.pids 0 * p.logitsStride + col < bounds p.logits)
    (hBoundsLse : p.lseBase + s.pids 0 < bounds p.lse)
    (hBoundsGrad : ∀ col, col < p.cols → p.gradientBase + s.pids 0 * p.gradientStride + col < bounds p.gradient) :
    StepFull
      (ceBwdReadDom p.labels.cast p.upstream p.logits p.lse p.labelsBase p.upstreamBase
        p.upstreamStride p.logitsBase p.logitsStride p.lseBase p.cols p.block (s.pids 0) (s.pids 1))
      bounds (VeriTile.Bench.Repairs.CrossEntropy1.backwardSyntax p).toAlgKernel.body s
      (fun F => ∀ r o, ¬ ceBwdFootprint p.gradient p.gradientBase p.gradientStride p.cols p.block
          (s.pids 0) (s.pids 1) (r, o) → F.mem r o = s.mem r o)
      (fun r o => ceBwdFootprint p.gradient p.gradientBase p.gradientStride p.cols p.block
          (s.pids 0) (s.pids 1) (r, o)) := by
  obtain ⟨⟨vsm, hvsm⟩, ⟨vsq, hvsq⟩, ⟨vtc, hvtc⟩⟩ := hRT
  simp only [VeriTile.Bench.Repairs.CrossEntropy1.backwardSyntax,
    VeriTile.Bench.Repairs.CrossEntropy1.backwardKernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, 
    ComputeDType.eraseDType, Except.bind, bind]
  -- 6 scalar binds + row_idx + col_block_idx + logits_ptr + dlogits_ptr + col_offsets
  refine stepFull_assign_pure (by simp [evalOp]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.bop, NumericDType.add, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.bop, NumericDType.add, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.bop, NumericDType.add, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, Tile.vec]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  -- label_idx = tl.load(labels_ptr + row_idx)
  refine stepFull_assign_load (by simp [evalOp]) ?_ ?_ fun vlbl => ?_
  · simp [Op.SafeAt, MaskOpt.Active, evalOp, Tile.bop, NumericDType.add,
      Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
    exact hBoundsLabels
  · refine readsOnly_load_region_none (fun _ => by simp [Op.SafeAt]) fun vOff hA _ => ?_
    simp [evalOp, Tile.bop, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex,
      Tile.scalar, -Tile.scalar_eta] at hA
    subst hA
    exact Or.inl (Or.inl ⟨rfl, rfl⟩)
  -- is_ignored = label_idx == ignored_index
  refine stepFull_assign_opaque (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) fun visIgn => ?_
  -- if not is_ignored: dloss = tl.load(...) else: dloss = 0.0
  let PreDloss (st : BlockState) : Prop :=
    st.mem = s.mem ∧
    st.regs .int [] "class_start_idx" = some (Tile.scalar p.classStart) ∧
    st.regs .int [] "n_cols" = some (Tile.scalar (p.cols : Int)) ∧
    st.regs .int [] "dloss_row_stride" = some (Tile.scalar (p.upstreamStride : Int)) ∧
    st.regs .int [] "row_idx" = some (Tile.scalar (s.pids 0 : Int)) ∧
    st.regs .ptr [] "logits_ptr" = some (Tile.scalar (p.logits, p.logitsBase + s.pids 0 * p.logitsStride)) ∧
    st.regs .ptr [] "dlogits_ptr" = some (Tile.scalar (p.gradient, p.gradientBase + s.pids 0 * p.gradientStride)) ∧
    st.regs .int [p.block] "col_offsets" = some ⟨fun i => (s.pids 1 : Int) * (p.block : Int) + (i.1.val : Int)⟩ ∧
    st.regs .int [] "label_idx" = some vlbl ∧
    st.regs .bool [] "is_ignored" = some visIgn ∧
    st.regs .real [] "smoothing" = some vsm ∧
    st.regs .real [] "lse_square_scale" = some vsq ∧
    st.regs .int [] "total_classes" = some vtc
  refine stepFull_abstract_state (Pre := PreDloss)
    ⟨by simp, by simp [Tile.scalar, -Tile.scalar_eta], by simp [Tile.scalar, -Tile.scalar_eta],
      by simp [Tile.scalar, -Tile.scalar_eta], by simp [Tile.scalar, -Tile.scalar_eta],
      by simp [Tile.scalar, -Tile.scalar_eta], by simp [Tile.scalar, -Tile.scalar_eta],
      by simp, by simp, by simp, by simpa using hvsm, by simpa using hvsq, by simpa using hvtc⟩
    fun st0 ⟨hmem0, hCs0, hNc0, hUs0, hRow0, hLp0, hDlp0, hCol0, hLbl0, hIgn0, hSm0, hSq0, hTc0⟩ => ?_
  let PostDloss (st : BlockState) : Prop :=
    PreDloss st ∧ (∃ vd, st.regs .real [] "dloss" = some vd)
  refine stepFull_ifThenElse_join_pure (b := !visIgn.data PUnit.unit) (Post := PostDloss)
    (by simp [evalOp, hIgn0, Tile.uop, Tile.scalar, -Tile.scalar_eta]) (fun _ => by simp [Op.SafeAt]) ?_ ?_ ?_
  · intro _
    refine stepFull_assign_load (by simp [evalOp, hRow0, hUs0]) ?_ ?_ fun vd => ?_
    · simp [Op.SafeAt, MaskOpt.Active, evalOp, hRow0, hUs0, Tile.bop, NumericDType.add, NumericDType.mul,
        Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
      exact hBoundsUp
    · refine readsOnly_load_region_none (fun _ => by simp [Op.SafeAt]) fun vOff hA _ => ?_
      simp [evalOp, hRow0, hUs0, Tile.bop, NumericDType.add, NumericDType.mul,
        Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta] at hA
      subst hA
      exact Or.inl (Or.inr ⟨rfl, rfl⟩)
    exact stepFull_nil ⟨⟨hmem0, by simpa using hCs0, by simpa using hNc0, by simpa using hUs0,
      by simpa using hRow0, by simpa using hLp0, by simpa using hDlp0, by simpa using hCol0,
      by simpa using hLbl0, by simpa using hIgn0, by simpa using hSm0, by simpa using hSq0,
      by simpa using hTc0⟩, ⟨vd, by simp⟩⟩
  · intro _
    refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun vd => ?_
    exact stepFull_nil ⟨⟨hmem0, by simpa using hCs0, by simpa using hNc0, by simpa using hUs0,
      by simpa using hRow0, by simpa using hLp0, by simpa using hDlp0, by simpa using hCol0,
      by simpa using hLbl0, by simpa using hIgn0, by simpa using hSm0, by simpa using hSq0,
      by simpa using hTc0⟩, ⟨vd, by simp⟩⟩
  · intro st1 ⟨⟨hmem1, hCs, hNc, _, hRow, hLp, hDlp, hCol, hLbl, hIgn, hSmR, hSqR, hTcR⟩, vd, hDl⟩
    -- __veritile_load_0 = tl.load(logits_ptr + col_offsets, ...)
    refine stepFull_assign_load (by simp [evalOp, hLp, hCol, hNc]) ?_ ?_ fun _ => ?_
    · simp [Op.SafeAt, MaskOpt.Active, evalOp, hLp, hCol, hNc, Tile.cop, ComparableDType.lt,
        Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
      intro i hlt
      exact hBoundsLogits _ (int_natCast_mul_add_lt hlt)
    · refine readsOnly_load_ptr_maskOther (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt])
        (fun _ => by simp [Op.SafeAt]) fun vAddr vm hA hM i hAct => ?_
      simp [evalOp, hLp, hCol, hNc, Tile.cop, ComparableDType.lt, Broadcast.leftIndex,
        Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta] at hA hM
      subst hA; subst hM
      exact Or.inr (Or.inr ⟨rfl, i.1, int_natCast_mul_add_lt (by simpa using hAct), rfl⟩)
    -- logits = castFloat
    refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
    -- lse = tl.load(lse_ptr + row_idx)
    refine stepFull_assign_load (by simp [evalOp, hRow]) ?_ ?_ fun _ => ?_
    · simp [Op.SafeAt, MaskOpt.Active, evalOp, hRow, Tile.bop, NumericDType.add,
        Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
      exact hBoundsLse
    · refine readsOnly_load_region_none (fun _ => by simp [Op.SafeAt]) fun vOff hA _ => ?_
      simp [evalOp, hRow, Tile.bop, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex,
        Tile.scalar, -Tile.scalar_eta] at hA
      subst hA
      exact Or.inr (Or.inl ⟨rfl, rfl⟩)
    -- probs, probs, label_idx
    refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
    refine stepFull_assign_opaque (by simp [hSqR]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
    refine stepFull_assign_opaque (by simp [hIgn, hCs, hLbl]) (fun _ => by simp [Op.SafeAt]) fun vlbl2 => ?_
    -- if HAS_SMOOTHING:
    let PostPr (st : BlockState) : Prop :=
      st.mem = s.mem ∧
      st.regs .int [] "n_cols" = some (Tile.scalar (p.cols : Int)) ∧
      st.regs .ptr [] "dlogits_ptr" = some (Tile.scalar (p.gradient, p.gradientBase + s.pids 0 * p.gradientStride)) ∧
      st.regs .int [p.block] "col_offsets" = some ⟨fun i => (s.pids 1 : Int) * (p.block : Int) + (i.1.val : Int)⟩ ∧
      st.regs .bool [] "is_ignored" = some visIgn ∧
      st.regs .real [] "dloss" = some vd ∧
      (∃ vpr, st.regs .real [p.block] "probs" = some vpr)
    refine stepFull_ifThenElse_join_pure (b := p.hasSmoothing) (Post := PostPr)
      (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) ?_ ?_ ?_
    · intro _
      refine stepFull_assign_opaque (by simp [hSmR, hTcR]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
      refine stepFull_assign_opaque (by simp [evalOp, hCol, hSmR]) (fun _ => by simp [Op.SafeAt]) fun vpr => ?_
      exact stepFull_nil ⟨hmem1, by simpa using hNc, by simpa using hDlp,
        by simpa using hCol, by simpa using hIgn, by simpa using hDl, ⟨vpr, by simp⟩⟩
    · intro _
      refine stepFull_assign_opaque (by simp [evalOp, hCol]) (fun _ => by simp [Op.SafeAt]) fun vpr => ?_
      exact stepFull_nil ⟨hmem1, by simpa using hNc, by simpa using hDlp,
        by simpa using hCol, by simpa using hIgn, by simpa using hDl, ⟨vpr, by simp⟩⟩
    · intro st2 ⟨hmem2, hNc2, hDlp2, hCol2, hIgn2, hDl2, vpr2, hPr2⟩
      -- tl.store(dlogits_ptr + col_offsets, ..., mask = col_offsets < n_cols)
      refine stepFull_weaken_W
        (stepFull_store_ptr_mask
          (W₁ := fun r o => ceBwdFootprint p.gradient p.gradientBase p.gradientStride p.cols p.block
            (s.pids 0) (s.pids 1) (r, o))
          (W₂ := fun _ _ => False)
          (by simp [stepStmt, evalOp, hDlp2, hCol2, hNc2, hIgn2, hDl2, hPr2, Tile.cop,
            ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
            Tile.scalar, -Tile.scalar_eta]; rfl)
          ?_ (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt])
          ?_ ?_) (fun _ _ h => Or.inl h)
      · simp [Stmt.TraceSafe, Op.SafeAt, MemAccess.SafeAt, MaskOpt.SafeAt, MaskOpt.Active,
          evalOp, hDlp2, hCol2, hNc2, Tile.cop, ComparableDType.lt,
          Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
        intro i hlt
        exact hBoundsGrad _ (int_natCast_mul_add_lt hlt)
      · intro vAddr vm hA hM r o ⟨hr, j, hj, ho⟩
        simp [evalOp, hDlp2, hCol2, hNc2, Tile.cop, ComparableDType.lt, Broadcast.leftIndex,
          Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta] at hA hM
        subst hA; subst hM
        refine ⟨(j, PUnit.unit), ?_, Prod.ext hr.symm ho.symm⟩
        simp only [decide_eq_true_eq]
        have hltI : ((s.pids 1 * p.block + j.val : Nat) : Int) < (p.cols : Int) := Int.ofNat_lt.mpr hj
        push_cast at hltI; exact hltI
      · refine stepFull_nil fun r o hnot => ?_
        apply (foldl_writeMemTyped_preserve (TileShape.allIndices [p.block])
          (fun i : TileIndex [p.block] => (s.pids 1 : Int) * (p.block : Int) + (i.1.val : Int) < (p.cols : Int))
          .real p.gradient
          (fun i => p.gradientBase + s.pids 0 * p.gradientStride +
            (s.pids 1 * p.block + i.1.val)) _ r o ?_ _).trans
          (congrFun (congrFun hmem2 r) o)
        intro i _ hlt ⟨hr, ho⟩
        dsimp only at ho
        exact hnot ⟨hr, i.1, int_natCast_mul_add_lt hlt, ho⟩

/-- Row 7 (`cross_entropy1`): explicit per-program write frames for `backwardSyntax`
over `grid2D p.rows nSplits` (all `hasSmoothing` modes). -/
noncomputable def cross_entropy1_bwd_frames
    (p : VeriTile.Bench.Repairs.CrossEntropy1.Parameters) (nSplits : Nat)
    (s : BlockState) (hRT : ce1RuntimeRegsBound s) :
    Kernel.GridFrames
      (VeriTile.Bench.Repairs.CrossEntropy1.backwardSyntax p).toAlgKernel
      (grid2D p.rows nSplits) s :=
  mkGridFrames (fun i => ceBwdFootprint p.gradient p.gradientBase p.gradientStride p.cols p.block
      (pid2D0 i).val (pid2D1 i).val) fun i => by
    let bounds : RegionBounds := fun _ =>
      p.labelsBase + p.upstreamBase + p.logitsBase + p.lseBase + p.gradientBase +
      p.rows * (p.upstreamStride + p.logitsStride + p.gradientStride + 1) + p.cols + 1
    have h0 := (pid2D0 i).isLt
    obtain ⟨F, hEx, hPres, _⟩ := (cross_entropy1_bwd_step p bounds (s.withGridIndex i) hRT
      (by rw [withGridIndex_pids2D_zero]; dsimp only [bounds]; nlinarith)
      (by
        rw [withGridIndex_pids2D_zero]; dsimp only [bounds]
        have := Nat.mul_le_mul_right p.upstreamStride (Nat.le_of_lt h0)
        have : p.rows * p.upstreamStride ≤ p.rows * (p.upstreamStride + p.logitsStride + p.gradientStride + 1) :=
          Nat.mul_le_mul_left p.rows (by omega)
        omega)
      (fun col hc => by
        rw [withGridIndex_pids2D_zero]; dsimp only [bounds]
        have := Nat.mul_le_mul_right p.logitsStride (Nat.le_of_lt h0)
        have : p.rows * p.logitsStride ≤ p.rows * (p.upstreamStride + p.logitsStride + p.gradientStride + 1) :=
          Nat.mul_le_mul_left p.rows (by omega)
        omega)
      (by rw [withGridIndex_pids2D_zero]; dsimp only [bounds]; nlinarith)
      (fun col hc => by
        rw [withGridIndex_pids2D_zero]; dsimp only [bounds]
        have := Nat.mul_le_mul_right p.gradientStride (Nat.le_of_lt h0)
        have : p.rows * p.gradientStride ≤ p.rows * (p.upstreamStride + p.logitsStride + p.gradientStride + 1) :=
          Nat.mul_le_mul_left p.rows (by omega)
        omega)).1
    rw [withGridIndex_pids2D_zero, withGridIndex_pids2D_one] at hPres
    exact ⟨F, hEx, fun r o hnot => (hPres r o hnot).trans rfl⟩

/-- Row 7 (`cross_entropy1`): distinct 2D programs in `backwardSyntax` have disjoint write
footprints whenever `p.cols ≤ p.gradientStride`. -/
theorem cross_entropy1_bwd_writes_disjoint
    (p : VeriTile.Bench.Repairs.CrossEntropy1.Parameters) (nSplits : Nat)
    (hStride : p.cols ≤ p.gradientStride) (s : BlockState) (hRT : ce1RuntimeRegsBound s) :
    Kernel.GridWritesDisjoint (cross_entropy1_bwd_frames p nSplits s hRT) :=
  ceBwdFootprint_disjoint p.gradient p.gradientBase p.gradientStride p.cols p.block hStride

/-- Row 7 (`cross_entropy1`): purely structural whole-grid verification of
`CrossEntropy1.backwardSyntax` over `grid2D p.rows nSplits` for all `p.hasSmoothing` modes,
including per-program read-domain locality on `ceBwdReadDom`. -/
theorem cross_entropy1_bwd_structural
    (p : VeriTile.Bench.Repairs.CrossEntropy1.Parameters) (nSplits : Nat)
    (bounds : RegionBounds) (hStride : p.cols ≤ p.gradientStride)
    (s : BlockState) (hRT : ce1RuntimeRegsBound s)
    (hBoundsLabels : ∀ row, row < p.rows → p.labelsBase + row < bounds p.labels.cast)
    (hBoundsUp : ∀ row, row < p.rows → p.upstreamBase + row * p.upstreamStride < bounds p.upstream)
    (hBoundsLogits : ∀ row col, row < p.rows → col < p.cols →
      p.logitsBase + row * p.logitsStride + col < bounds p.logits)
    (hBoundsLse : ∀ row, row < p.rows → p.lseBase + row < bounds p.lse)
    (hBoundsGrad : ∀ row col, row < p.rows → col < p.cols →
      p.gradientBase + row * p.gradientStride + col < bounds p.gradient) :
    GridStructural (VeriTile.Bench.Repairs.CrossEntropy1.backwardSyntax p)
      (grid2D p.rows nSplits)
      (fun i => ceBwdFootprint p.gradient p.gradientBase p.gradientStride p.cols p.block
        (pid2D0 i).val (pid2D1 i).val)
      (fun i => ceBwdReadDom p.labels.cast p.upstream p.logits p.lse p.labelsBase p.upstreamBase
        p.upstreamStride p.logitsBase p.logitsStride p.lseBase p.cols p.block
        (pid2D0 i).val (pid2D1 i).val)
      bounds s :=
  mkGridStructural (cross_entropy1_bwd_toAlgorithm_ok p)
    (ceBwdFootprint_disjoint p.gradient p.gradientBase p.gradientStride p.cols p.block hStride)
    (fun s' hregs m =>
      let f := cross_entropy1_bwd_frames p nSplits s' (by simpa [ce1RuntimeRegsBound, hregs] using hRT) m
      ⟨f.final, f.h_exec, fun r o h => (f.h_writeWithin r o h).symm⟩)
    fun i => by
      have h := cross_entropy1_bwd_step p bounds (s.withGridIndex i) hRT
        (by rw [withGridIndex_pids2D_zero]; exact hBoundsLabels _ (pid2D0 i).isLt)
        (by rw [withGridIndex_pids2D_zero]; exact hBoundsUp _ (pid2D0 i).isLt)
        (fun col hc => by rw [withGridIndex_pids2D_zero]; exact hBoundsLogits _ col (pid2D0 i).isLt hc)
        (by rw [withGridIndex_pids2D_zero]; exact hBoundsLse _ (pid2D0 i).isLt)
        (fun col hc => by rw [withGridIndex_pids2D_zero]; exact hBoundsGrad _ col (pid2D0 i).isLt hc)
      simpa [withGridIndex_pids2D_zero, withGridIndex_pids2D_one] using h

/-! ### Row 8: `cross_entropy2` -/

/-- Runtime FP32/int64 scalar preconditions matching `CrossEntropy2.RuntimeArgs.Bound`
and `CrossEntropyOps.RuntimeArgs.Bound`. -/
def ce2RuntimeRegsBound (s : BlockState) : Prop :=
  ce1RuntimeRegsBound s ∧ (∃ v, s.regs .real [] "logit_scale" = some v)

/-- Active write footprint of one 2D `(row, colBlock)` forward program in `cross_entropy2`:
one cell each in `p.lse`, `p.loss`, and `p.zLoss`. -/
def ce2FwdFootprint (p : VeriTile.Bench.Repairs.CrossEntropy2.Parameters)
    (row colBlock : Nat) : WriteFootprint :=
  fun a =>
    a = (p.lse, p.lseBase + colBlock * p.rows + row) ∨
    a = (p.loss, p.lossBase + colBlock * p.rows + row) ∨
    a = (p.zLoss, p.zLossBase + colBlock * p.rows + row)

private theorem ce2FwdFootprint_disjoint {nSplits : Nat}
    (p : VeriTile.Bench.Repairs.CrossEntropy2.Parameters)
    (hReg : p.lse ≠ p.loss ∧ p.lse ≠ p.zLoss ∧ p.loss ≠ p.zLoss) :
    ∀ i₁ i₂ : GridIndex (grid2D p.rows nSplits), i₁ ≠ i₂ →
      WriteFootprint.disjoint
        (ce2FwdFootprint p (pid2D0 i₁).val (pid2D1 i₁).val)
        (ce2FwdFootprint p (pid2D0 i₂).val (pid2D1 i₂).val) := by
  intro i₁ i₂ hne ⟨r, o⟩ h₁ h₂
  rcases h₁ with h₁ | h₁ | h₁ <;> rcases h₂ with h₂ | h₂ | h₂
  · injection h₁ with _ ho₁; injection h₂ with _ ho₂
    have ⟨hb, hr⟩ := div_mod_unique (pid2D0 i₁).isLt (pid2D0 i₂).isLt (by omega :
      (pid2D1 i₁).val * p.rows + (pid2D0 i₁).val = (pid2D1 i₂).val * p.rows + (pid2D0 i₂).val)
    exact hne (pid2D_injective (Fin.ext hr) (Fin.ext hb))
  · injection h₁ with hr₁ _; injection h₂ with hr₂ _; exact hReg.1 (hr₁.symm.trans hr₂)
  · injection h₁ with hr₁ _; injection h₂ with hr₂ _; exact hReg.2.1 (hr₁.symm.trans hr₂)
  · injection h₁ with hr₁ _; injection h₂ with hr₂ _; exact hReg.1 (hr₂.symm.trans hr₁)
  · injection h₁ with _ ho₁; injection h₂ with _ ho₂
    have ⟨hb, hr⟩ := div_mod_unique (pid2D0 i₁).isLt (pid2D0 i₂).isLt (by omega :
      (pid2D1 i₁).val * p.rows + (pid2D0 i₁).val = (pid2D1 i₂).val * p.rows + (pid2D0 i₂).val)
    exact hne (pid2D_injective (Fin.ext hr) (Fin.ext hb))
  · injection h₁ with hr₁ _; injection h₂ with hr₂ _; exact hReg.2.2 (hr₁.symm.trans hr₂)
  · injection h₁ with hr₁ _; injection h₂ with hr₂ _; exact hReg.2.1 (hr₂.symm.trans hr₁)
  · injection h₁ with hr₁ _; injection h₂ with hr₂ _; exact hReg.2.2 (hr₂.symm.trans hr₁)
  · injection h₁ with _ ho₁; injection h₂ with _ ho₂
    have ⟨hb, hr⟩ := div_mod_unique (pid2D0 i₁).isLt (pid2D0 i₂).isLt (by omega :
      (pid2D1 i₁).val * p.rows + (pid2D0 i₁).val = (pid2D1 i₂).val * p.rows + (pid2D0 i₂).val)
    exact hne (pid2D_injective (Fin.ext hr) (Fin.ext hb))

private theorem cross_entropy2_fwd_toAlgorithm_ok
    (p : VeriTile.Bench.Repairs.CrossEntropy2.Parameters) :
    (VeriTile.Bench.Repairs.CrossEntropy2.forwardSyntax p).toAlgorithm? =
      Except.ok (VeriTile.Bench.Repairs.CrossEntropy2.forwardSyntax p).toAlgKernel := by
  simp [VeriTile.Bench.Repairs.CrossEntropy2.forwardSyntax,
    VeriTile.Bench.Repairs.CrossEntropy2.forwardKernel]

set_option maxHeartbeats 1200000 in
private theorem cross_entropy2_fwd_step
    (p : VeriTile.Bench.Repairs.CrossEntropy2.Parameters) (bounds : RegionBounds)
    (hB : 0 < p.block) (s : BlockState) (hRT : ce2RuntimeRegsBound s)
    (hBoundsLabels : p.labelsBase + s.pids 0 < bounds p.labels.cast)
    (hBoundsLogits : ∀ col, col < p.cols → p.logitsBase + s.pids 0 * p.logitsStride + col < bounds p.logits)
    (hBoundsLse : p.lseBase + s.pids 1 * p.rows + s.pids 0 < bounds p.lse)
    (hBoundsLoss : p.lossBase + s.pids 1 * p.rows + s.pids 0 < bounds p.loss)
    (hBoundsZLoss : p.zLossBase + s.pids 1 * p.rows + s.pids 0 < bounds p.zLoss) :
    StepFull
      (ceFwdReadDom p.labels.cast p.logits p.labelsBase p.logitsBase p.logitsStride p.cols p.block
        (s.pids 0) (s.pids 1))
      bounds (VeriTile.Bench.Repairs.CrossEntropy2.forwardSyntax p).toAlgKernel.body s
      (fun F => ∀ r o, ¬ ce2FwdFootprint p (s.pids 0) (s.pids 1) (r, o) → F.mem r o = s.mem r o)
      (fun r o => ce2FwdFootprint p (s.pids 0) (s.pids 1) (r, o)) := by
  obtain ⟨⟨⟨vsm, hvsm⟩, ⟨vsq, hvsq⟩, ⟨vtc, hvtc⟩⟩, ⟨vls, hvls⟩⟩ := hRT
  simp only [VeriTile.Bench.Repairs.CrossEntropy2.forwardSyntax,
    VeriTile.Bench.Repairs.CrossEntropy2.forwardKernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, 
    ComputeDType.eraseDType, Except.bind, bind]
  -- 5 scalar binds + row_idx + col_block_idx + logits_ptr + col_offsets
  refine stepFull_assign_pure (by simp [evalOp]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.bop, NumericDType.add, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.bop, NumericDType.add, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, Tile.vec]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  -- label_idx = tl.load(labels_ptr + row_idx).to(tl.int64)
  refine stepFull_assign_load (by simp [evalOp]) ?_ ?_ fun vlbl => ?_
  · simp [Op.SafeAt, MaskOpt.Active, evalOp, Tile.bop, NumericDType.add,
      Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
    exact hBoundsLabels
  · refine readsOnly_load_region_none (fun _ => by simp [Op.SafeAt]) fun vOff hA _ => ?_
    simp [evalOp, Tile.bop, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex,
      Tile.scalar, -Tile.scalar_eta] at hA
    subst hA
    exact Or.inl ⟨rfl, rfl⟩
  -- owns_target = (label_idx >= class_start_idx) & (label_idx < class_start_idx + n_cols)
  refine stepFull_assign_pure
    (by simp [evalOp, Tile.bop, Tile.cop, NumericDType.add, ComparableDType.ge, ComparableDType.lt,
      Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl)
    (fun _ => by simp [Op.SafeAt]) ?_
  -- __veritile_load_0 = tl.load(logits_ptr + col_offsets, ...)
  refine stepFull_assign_load (by simp [evalOp]) ?_ ?_ fun _ => ?_
  · simp [Op.SafeAt, MaskOpt.Active, evalOp, Tile.cop, 
      ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
      Tile.scalar, -Tile.scalar_eta]
    intro i hlt
    exact hBoundsLogits _ (int_natCast_mul_add_lt hlt)
  · refine readsOnly_load_ptr_maskOther (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt])
      (fun _ => by simp [Op.SafeAt]) fun vAddr vm hA hM i hAct => ?_
    simp [evalOp, Tile.cop, ComparableDType.lt,
      Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta] at hA hM
    subst hA; subst hM
    exact Or.inr ⟨rfl, i.1, int_natCast_mul_add_lt (by simpa using hAct), rfl⟩
  -- logits = castFloat * logit_scale
  refine stepFull_assign_opaque (by simp [hvls]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
  -- logits = tl.where(...)
  refine stepFull_assign_opaque (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) fun vlogits => ?_
  -- max_logits = tl.max(logits, 0)
  refine stepFull_assign_opaque (evalOp_reduceMax_1d_zero hB _ _ (by simp; rfl))
    (fun _ => by simp [Op.SafeAt]) fun vmax => ?_
  let ownsB : Bool := decide (p.classStart ≤ vlbl.data PUnit.unit) &&
    decide (vlbl.data PUnit.unit < p.classStart + (p.cols : Int))
  let PreSm (st : BlockState) : Prop :=
    st.mem = s.mem ∧
    st.regs .int [] "ignored_index" = some (Tile.scalar p.ignored) ∧
    st.regs .int [] "class_start_idx" = some (Tile.scalar p.classStart) ∧
    st.regs .int [] "n_cols" = some (Tile.scalar (p.cols : Int)) ∧
    st.regs .int [] "n_rows" = some (Tile.scalar (p.rows : Int)) ∧
    st.regs .int [] "row_idx" = some (Tile.scalar (s.pids 0 : Int)) ∧
    st.regs .int [] "col_block_idx" = some (Tile.scalar (s.pids 1 : Int)) ∧
    st.regs .ptr [] "logits_ptr" = some (Tile.scalar (p.logits, p.logitsBase + s.pids 0 * p.logitsStride)) ∧
    (∃ vcol, st.regs .int [p.block] "col_offsets" = some vcol) ∧
    st.regs .int [] "label_idx" = some vlbl ∧
    st.regs .bool [] "owns_target" = some (Tile.scalar ownsB) ∧
    st.regs .real [p.block] "logits" = some vlogits ∧
    st.regs .real [] "max_logits" = some vmax ∧
    st.regs .real [] "smoothing" = some vsm ∧
    st.regs .real [] "lse_square_scale" = some vsq ∧
    st.regs .int [] "total_classes" = some vtc ∧
    st.regs .real [] "logit_scale" = some vls
  refine stepFull_abstract_state (Pre := PreSm)
    ⟨by simp, by simp [Tile.scalar, -Tile.scalar_eta], by simp [Tile.scalar, -Tile.scalar_eta],
      by simp [Tile.scalar, -Tile.scalar_eta], by simp [Tile.scalar, -Tile.scalar_eta],
      by simp [Tile.scalar, -Tile.scalar_eta], by simp [Tile.scalar, -Tile.scalar_eta],
      by simp [Tile.scalar, -Tile.scalar_eta], by simp, by simp, by simp [ownsB, Tile.scalar, -Tile.scalar_eta],
      by simp, by simp, by simpa using hvsm, by simpa using hvsq, by simpa using hvtc,
      by simpa using hvls⟩
    fun st0 ⟨hmem0, hIgn0, hCs0, hNc0, hNr0, hRow0, hCb0, hLp0, ⟨vcol0, hCol0⟩, hLbl0, hOwn0, hLog0, hMax0, hSm0, hSq0, hTc0, hLs0⟩ => ?_
  let PostSm (st : BlockState) : Prop :=
    PreSm st ∧ (p.hasSmoothing = Bool.true → ∃ vs, st.regs .real [] "sum_logits" = some vs)
  refine stepFull_ifThen_join_pure (b := p.hasSmoothing) (Post := PostSm)
    (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) ?_ ?_ ?_
  · intro _
    refine stepFull_assign_opaque (by simp [evalOp, hCol0, hNc0, hLog0]) (fun _ => by simp [Op.SafeAt]) fun vsum => ?_
    exact stepFull_nil ⟨⟨hmem0, by simpa using hIgn0, by simpa using hCs0, by simpa using hNc0,
      by simpa using hNr0, by simpa using hRow0, by simpa using hCb0, by simpa using hLp0,
      ⟨vcol0, by simpa using hCol0⟩, by simpa using hLbl0, by simpa using hOwn0, by simpa using hLog0,
      by simpa using hMax0, by simpa using hSm0, by simpa using hSq0, by simpa using hTc0, by simpa using hLs0⟩,
      fun _ => ⟨vsum, by simp⟩⟩
  · intro hSm
    exact ⟨⟨hmem0, hIgn0, hCs0, hNc0, hNr0, hRow0, hCb0, hLp0, ⟨vcol0, hCol0⟩, hLbl0, hOwn0, hLog0, hMax0, hSm0, hSq0, hTc0, hLs0⟩,
      fun h => by rw [hSm] at h; cases h⟩
  · intro st1 ⟨⟨hmem1, hIgn, hCs, hNc, hNr, hRow, hCb, hLp, _, hLbl, hOwn, hLog, hMax, hSmR, hSqR, hTcR, hLsR⟩, hSum⟩
    -- lse = tl.log(...) + max_logits
    refine stepFull_assign_opaque (by simp [evalOp, hLog, hMax]) (fun _ => by simp [Op.SafeAt]) fun vlse => ?_
    -- tl.store(lse_ptr + col_block_idx * n_rows + row_idx, lse)
    refine stepFull_store_region_none
      (W₁ := fun r o => (r, o) = (p.lse, p.lseBase + s.pids 1 * p.rows + s.pids 0))
      (W₂ := fun r o => (r, o) = (p.loss, p.lossBase + s.pids 1 * p.rows + s.pids 0) ∨
        (r, o) = (p.zLoss, p.zLossBase + s.pids 1 * p.rows + s.pids 0))
      (by simp [stepStmt, evalOp, hCb, hNr, hRow, Tile.bop, NumericDType.add, NumericDType.mul,
        Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl)
      ?_ (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt]) ?_ ?_
    · simp [Stmt.TraceSafe, Op.SafeAt, MemAccess.SafeAt, MaskOpt.SafeAt, MaskOpt.Active,
        evalOp, hCb, hNr, hRow, Tile.bop, NumericDType.add, NumericDType.mul,
        Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
      exact hBoundsLse
    · intro vOff hA r o hEq
      simp [evalOp, hCb, hNr, hRow, Tile.bop, NumericDType.add, NumericDType.mul,
        Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta] at hA
      subst hA
      injection hEq with hr ho
      exact ⟨PUnit.unit, hr.symm, ho.symm⟩
    have hMemLse : ∀ r o, ¬ ce2FwdFootprint p (s.pids 0) (s.pids 1) (r, o) →
        ((st1.setReg "lse" .real [] vlse).writeMem p.lse
          (p.lseBase + s.pids 1 * p.rows + s.pids 0) (WithBot.unbotD 0 (vlse.data PUnit.unit))).mem r o = s.mem r o := by
      intro r o hnot
      have hne : ¬ (r = p.lse ∧ o = p.lseBase + s.pids 1 * p.rows + s.pids 0) := fun ⟨hr, ho⟩ =>
        hnot (Or.inl (Prod.ext hr ho))
      rw [writeMem_mem_other _ _ _ _ _ _ hne]
      exact congrFun (congrFun hmem1 r) o
    let PostLoss (st : BlockState) : Prop :=
      (∀ r o, ¬ ce2FwdFootprint p (s.pids 0) (s.pids 1) (r, o) → st.mem r o = s.mem r o) ∧
      st.regs .int [] "col_block_idx" = some (Tile.scalar (s.pids 1 : Int)) ∧
      st.regs .int [] "n_rows" = some (Tile.scalar (p.rows : Int)) ∧
      st.regs .int [] "row_idx" = some (Tile.scalar (s.pids 0 : Int)) ∧
      (∃ vloss, st.regs .real [] "loss" = some vloss) ∧
      (∃ vz, st.regs .real [] "z_loss" = some vz)
    refine stepFull_ifThenElse_join_pure (b := decide (vlbl.data PUnit.unit = p.ignored)) (Post := PostLoss)
      (by simp [evalOp, hLbl, hIgn, Tile.cop, ComparableDType.eq, Broadcast.leftIndex,
        Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta])
      (fun _ => by simp [Op.SafeAt]) ?_ ?_ ?_
    · intro _
      refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun vloss => ?_
      refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun vz => ?_
      exact stepFull_nil ⟨hMemLse, by simpa using hCb, by simpa using hNr, by simpa using hRow,
        ⟨vloss, by simp⟩, ⟨vz, by simp⟩⟩
    · intro _
      let shifted : Int := (if ownsB then vlbl.data PUnit.unit else p.classStart) - p.classStart
      refine stepFull_assign_pure (v := Tile.scalar shifted)
        (by simp [shifted, hOwn, hLbl, hCs, Tile.select, Tile.bop, NumericDType.sub,
          Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta])
        (fun _ => by simp [Op.SafeAt]) ?_
      let condIn : Bool :=
        (ownsB && decide ((s.pids 1 : Int) * (p.block : Int) ≤ shifted)) &&
        decide (shifted < if (p.cols : Int) < ((s.pids 1 : Int) + 1) * (p.block : Int)
                          then (p.cols : Int) else ((s.pids 1 : Int) + 1) * (p.block : Int))
      let PostInner (st : BlockState) : Prop :=
        (∀ r o, ¬ ce2FwdFootprint p (s.pids 0) (s.pids 1) (r, o) → st.mem r o = s.mem r o) ∧
        st.regs .int [] "col_block_idx" = some (Tile.scalar (s.pids 1 : Int)) ∧
        st.regs .int [] "n_rows" = some (Tile.scalar (p.rows : Int)) ∧
        st.regs .int [] "row_idx" = some (Tile.scalar (s.pids 0 : Int)) ∧
        st.regs .real [] "lse" = some vlse ∧
        st.regs .real [] "lse_square_scale" = some vsq ∧
        (∃ vloss, st.regs .real [] "loss" = some vloss)
      refine stepFull_ifThenElse_join_pure (b := condIn) (Post := PostInner)
        (by simp [condIn, evalOp, hOwn, hCb, hNc, Tile.bop, Tile.cop,
          NumericDType.add, NumericDType.mul, ComparableDType.ge, ComparableDType.lt,
          Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta])
        (fun _ => by simp [Op.SafeAt]) ?_ ?_ ?_
      · intro hIn
        have hIn' := hIn
        simp only [condIn, Bool.and_eq_true, decide_eq_true_eq] at hIn'
        obtain ⟨jSh, hjShLt, hjShEq⟩ := ceFwd_shifted_in_block hIn'.1.2 hIn'.2
        have hBoundsShifted : shifted.toNat < p.cols := by rw [← hjShEq]; exact hjShLt
        refine stepFull_assign_load (by simp [evalOp, hLp]) ?_ ?_ fun _ => ?_
        · simp [Op.SafeAt, MaskOpt.Active, evalOp, hLp, Broadcast.leftIndex, Broadcast.rightIndex,
            Tile.scalar, -Tile.scalar_eta]
          exact hBoundsLogits shifted.toNat hBoundsShifted
        · refine readsOnly_load_ptr_none (fun _ => by simp [Op.SafeAt]) fun vAddr hA _ => ?_
          simp [evalOp, hLp, Broadcast.leftIndex, Broadcast.rightIndex,
            Tile.scalar, -Tile.scalar_eta] at hA
          subst hA
          exact Or.inr ⟨rfl, jSh, hjShLt, by simp [hjShEq]⟩
        refine stepFull_assign_opaque (by simp [hLsR]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
        refine stepFull_ifThenElse_join_pure (b := p.hasSmoothing) (Post := PostInner)
          (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) ?_ ?_ (fun _ hP => stepFull_nil hP)
        · intro hSm
          obtain ⟨vsum, hvsum⟩ := hSum hSm
          refine stepFull_assign_opaque ?_ (fun _ => by cases p.split <;> simp [Op.SafeAt]) fun vloss => ?_
          · cases p.split <;> simp [evalOp, hSmR, hvsum, hTcR]
          · exact stepFull_nil ⟨hMemLse, by simpa using hCb, by simpa using hNr, by simpa using hRow,
              by simp, by simpa using hSqR, ⟨vloss, by simp⟩⟩
        · intro _
          refine stepFull_assign_opaque ?_ (fun _ => by cases p.split <;> simp [Op.SafeAt]) fun vloss => ?_
          · cases p.split <;> simp [evalOp]
          · exact stepFull_nil ⟨hMemLse, by simpa using hCb, by simpa using hNr, by simpa using hRow,
              by simp, by simpa using hSqR, ⟨vloss, by simp⟩⟩
      · intro _
        refine stepFull_ifThenElse_join_pure (b := p.hasSmoothing) (Post := PostInner)
          (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) ?_ ?_ (fun _ hP => stepFull_nil hP)
        · intro hSm
          obtain ⟨vsum, hvsum⟩ := hSum hSm
          refine stepFull_assign_opaque ?_ (fun _ => by cases p.split <;> simp [Op.SafeAt]) fun vloss0 => ?_
          · cases p.split <;> simp [evalOp, hSmR, hvsum, hTcR]
          · refine stepFull_ifThen_join_pure (b := !p.split) (Post := PostInner)
              (by simp [evalOp, Tile.uop, Tile.scalar, -Tile.scalar_eta]) (fun _ => by simp [Op.SafeAt]) ?_ ?_
              (fun _ hP => stepFull_nil hP)
            · intro _
              refine stepFull_assign_opaque (by simp [hSmR])
                (fun _ => by simp [Op.SafeAt]) fun vloss1 => ?_
              exact stepFull_nil ⟨hMemLse, by simpa using hCb, by simpa using hNr, by simpa using hRow,
                by simp, by simpa using hSqR, ⟨vloss1, by simp⟩⟩
            · intro _
              exact ⟨hMemLse, by simpa using hCb, by simpa using hNr, by simpa using hRow,
                by simp, by simpa using hSqR, ⟨vloss0, by simp⟩⟩
        · intro _
          refine stepFull_assign_opaque ?_ (fun _ => by cases p.split <;> simp [Op.SafeAt]) fun vloss => ?_
          · cases p.split <;> simp [evalOp]
          · exact stepFull_nil ⟨hMemLse, by simpa using hCb, by simpa using hNr, by simpa using hRow,
              by simp, by simpa using hSqR, ⟨vloss, by simp⟩⟩
      · intro st2 ⟨hMem2, hCb2, hNr2, hRow2, hLse2, hSq2, vloss2, hLoss2⟩
        refine stepFull_ifThenElse_join_pure (b := !p.split) (Post := PostLoss)
          (by simp [evalOp, Tile.uop, Tile.scalar, -Tile.scalar_eta]) (fun _ => by simp [Op.SafeAt]) ?_ ?_
          (fun _ hP => stepFull_nil hP)
        · intro _
          refine stepFull_assign_opaque (by simp [hSq2, hLse2]) (fun _ => by simp [Op.SafeAt]) fun vz => ?_
          refine stepFull_assign_opaque (by simp [hLoss2]) (fun _ => by simp [Op.SafeAt]) fun vloss3 => ?_
          exact stepFull_nil ⟨hMem2, by simpa using hCb2, by simpa using hNr2,
            by simpa using hRow2, ⟨vloss3, by simp⟩, ⟨vz, by simp⟩⟩
        · intro _
          refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun vz => ?_
          exact stepFull_nil ⟨hMem2, by simpa using hCb2, by simpa using hNr2,
            by simpa using hRow2, ⟨vloss2, by simpa using hLoss2⟩, ⟨vz, by simp⟩⟩
    · intro st3 ⟨hMem3, hCb3, hNr3, hRow3, ⟨vloss3, hLoss3⟩, ⟨vz3, hZ3⟩⟩
      -- tl.store(loss_ptr + ..., loss)
      refine stepFull_store_region_none
        (W₁ := fun r o => (r, o) = (p.loss, p.lossBase + s.pids 1 * p.rows + s.pids 0))
        (W₂ := fun r o => (r, o) = (p.zLoss, p.zLossBase + s.pids 1 * p.rows + s.pids 0))
        (by simp [stepStmt, evalOp, hCb3, hNr3, hRow3, hLoss3, Tile.bop, NumericDType.add,
          NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl)
        ?_ (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt]) ?_ ?_
      · simp [Stmt.TraceSafe, Op.SafeAt, MemAccess.SafeAt, MaskOpt.SafeAt, MaskOpt.Active,
          evalOp, hCb3, hNr3, hRow3, Tile.bop, NumericDType.add, NumericDType.mul,
          Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
        exact hBoundsLoss
      · intro vOff hA r o hEq
        simp [evalOp, hCb3, hNr3, hRow3, Tile.bop, NumericDType.add, NumericDType.mul,
          Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta] at hA
        subst hA
        injection hEq with hr ho
        exact ⟨PUnit.unit, hr.symm, ho.symm⟩
      -- tl.store(z_loss_ptr + ..., z_loss)
      refine stepFull_weaken_W
        (stepFull_store_region_none
          (W₁ := fun r o => (r, o) = (p.zLoss, p.zLossBase + s.pids 1 * p.rows + s.pids 0))
          (W₂ := fun _ _ => False)
          (by simp [stepStmt, evalOp, hCb3, hNr3, hRow3, hZ3, Tile.bop, NumericDType.add,
            NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl)
          ?_ (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt]) ?_ ?_)
        (fun _ _ h => Or.inl h)
      · simp [Stmt.TraceSafe, Op.SafeAt, MemAccess.SafeAt, MaskOpt.SafeAt, MaskOpt.Active,
          evalOp, hCb3, hNr3, hRow3, Tile.bop, NumericDType.add, NumericDType.mul,
          Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
        exact hBoundsZLoss
      · intro vOff hA r o hEq
        simp [evalOp, hCb3, hNr3, hRow3, Tile.bop, NumericDType.add, NumericDType.mul,
          Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta] at hA
        subst hA
        injection hEq with hr ho
        exact ⟨PUnit.unit, hr.symm, ho.symm⟩
      · refine stepFull_nil fun r o hnot => ?_
        have hneZ : ¬ (r = p.zLoss ∧ o = p.zLossBase + s.pids 1 * p.rows + s.pids 0) := fun ⟨hr, ho⟩ =>
          hnot (Or.inr (Or.inr (Prod.ext hr ho)))
        have hneL : ¬ (r = p.loss ∧ o = p.lossBase + s.pids 1 * p.rows + s.pids 0) := fun ⟨hr, ho⟩ =>
          hnot (Or.inr (Or.inl (Prod.ext hr ho)))
        rw [writeMem_mem_other _ _ _ _ _ _ hneZ,
            writeMem_mem_other _ _ _ _ _ _ hneL]
        exact hMem3 r o hnot

/-- Row 8 (`cross_entropy2`): explicit per-program write frames for `forwardSyntax`
over `grid2D p.rows nSplits` (all `hasSmoothing`/`split` modes). -/
noncomputable def cross_entropy2_fwd_frames
    (p : VeriTile.Bench.Repairs.CrossEntropy2.Parameters) (nSplits : Nat)
    (hB : 0 < p.block) (s : BlockState) (hRT : ce2RuntimeRegsBound s) :
    Kernel.GridFrames
      (VeriTile.Bench.Repairs.CrossEntropy2.forwardSyntax p).toAlgKernel
      (grid2D p.rows nSplits) s :=
  mkGridFrames (fun i => ce2FwdFootprint p (pid2D0 i).val (pid2D1 i).val) fun i => by
    let bounds : RegionBounds := fun _ =>
      p.labelsBase + p.logitsBase + p.lseBase + p.lossBase + p.zLossBase +
      p.rows * p.logitsStride + p.cols + nSplits * p.rows + p.rows + 1
    have h0 := (pid2D0 i).isLt
    have h1 := (pid2D1 i).isLt
    obtain ⟨F, hEx, hPres, _⟩ := (cross_entropy2_fwd_step p bounds hB (s.withGridIndex i) hRT
      (by rw [withGridIndex_pids2D_zero]; dsimp only [bounds]; omega)
      (fun col hc => by
        rw [withGridIndex_pids2D_zero]; dsimp only [bounds]
        have := Nat.mul_le_mul_right p.logitsStride (Nat.le_of_lt h0); omega)
      (by
        rw [withGridIndex_pids2D_zero, withGridIndex_pids2D_one]; dsimp only [bounds]
        have := Nat.mul_le_mul_right p.rows (Nat.le_of_lt h1); omega)
      (by
        rw [withGridIndex_pids2D_zero, withGridIndex_pids2D_one]; dsimp only [bounds]
        have := Nat.mul_le_mul_right p.rows (Nat.le_of_lt h1); omega)
      (by
        rw [withGridIndex_pids2D_zero, withGridIndex_pids2D_one]; dsimp only [bounds]
        have := Nat.mul_le_mul_right p.rows (Nat.le_of_lt h1); omega)).1
    rw [withGridIndex_pids2D_zero, withGridIndex_pids2D_one] at hPres
    exact ⟨F, hEx, fun r o hnot => (hPres r o hnot).trans rfl⟩

/-- Row 8 (`cross_entropy2`): distinct 2D programs in `forwardSyntax` have disjoint write
footprints whenever `p.lse`, `p.loss`, and `p.zLoss` are pairwise distinct. -/
theorem cross_entropy2_fwd_writes_disjoint
    (p : VeriTile.Bench.Repairs.CrossEntropy2.Parameters) (nSplits : Nat)
    (hB : 0 < p.block) (hReg : p.lse ≠ p.loss ∧ p.lse ≠ p.zLoss ∧ p.loss ≠ p.zLoss)
    (s : BlockState) (hRT : ce2RuntimeRegsBound s) :
    Kernel.GridWritesDisjoint (cross_entropy2_fwd_frames p nSplits hB s hRT) :=
  ce2FwdFootprint_disjoint p hReg

/-- Row 8 (`cross_entropy2`): purely structural whole-grid verification of
`CrossEntropy2.forwardSyntax` over `grid2D p.rows nSplits` for all `hasSmoothing`/`split` modes,
including per-program read-domain locality on `ceFwdReadDom`. -/
theorem cross_entropy2_fwd_structural
    (p : VeriTile.Bench.Repairs.CrossEntropy2.Parameters) (nSplits : Nat)
    (bounds : RegionBounds) (hB : 0 < p.block)
    (hReg : p.lse ≠ p.loss ∧ p.lse ≠ p.zLoss ∧ p.loss ≠ p.zLoss)
    (s : BlockState) (hRT : ce2RuntimeRegsBound s)
    (hBoundsLabels : ∀ row, row < p.rows → p.labelsBase + row < bounds p.labels.cast)
    (hBoundsLogits : ∀ row col, row < p.rows → col < p.cols →
      p.logitsBase + row * p.logitsStride + col < bounds p.logits)
    (hBoundsLse : ∀ row cb, row < p.rows → cb < nSplits →
      p.lseBase + cb * p.rows + row < bounds p.lse)
    (hBoundsLoss : ∀ row cb, row < p.rows → cb < nSplits →
      p.lossBase + cb * p.rows + row < bounds p.loss)
    (hBoundsZLoss : ∀ row cb, row < p.rows → cb < nSplits →
      p.zLossBase + cb * p.rows + row < bounds p.zLoss) :
    GridStructural (VeriTile.Bench.Repairs.CrossEntropy2.forwardSyntax p)
      (grid2D p.rows nSplits)
      (fun i => ce2FwdFootprint p (pid2D0 i).val (pid2D1 i).val)
      (fun i => ceFwdReadDom p.labels.cast p.logits p.labelsBase p.logitsBase p.logitsStride
        p.cols p.block (pid2D0 i).val (pid2D1 i).val)
      bounds s :=
  mkGridStructural (cross_entropy2_fwd_toAlgorithm_ok p) (ce2FwdFootprint_disjoint p hReg)
    (fun s' hregs m =>
      let f := cross_entropy2_fwd_frames p nSplits hB s' (by simpa [ce2RuntimeRegsBound, ce1RuntimeRegsBound, hregs] using hRT) m
      ⟨f.final, f.h_exec, fun r o h => (f.h_writeWithin r o h).symm⟩)
    fun i => by
      have h := cross_entropy2_fwd_step p bounds hB (s.withGridIndex i) hRT
        (by rw [withGridIndex_pids2D_zero]; exact hBoundsLabels _ (pid2D0 i).isLt)
        (fun col hc => by rw [withGridIndex_pids2D_zero]; exact hBoundsLogits _ col (pid2D0 i).isLt hc)
        (by rw [withGridIndex_pids2D_zero, withGridIndex_pids2D_one]; exact hBoundsLse _ _ (pid2D0 i).isLt (pid2D1 i).isLt)
        (by rw [withGridIndex_pids2D_zero, withGridIndex_pids2D_one]; exact hBoundsLoss _ _ (pid2D0 i).isLt (pid2D1 i).isLt)
        (by rw [withGridIndex_pids2D_zero, withGridIndex_pids2D_one]; exact hBoundsZLoss _ _ (pid2D0 i).isLt (pid2D1 i).isLt)
      simpa [withGridIndex_pids2D_zero, withGridIndex_pids2D_one] using h

private theorem cross_entropy2_bwd_toAlgorithm_ok
    (p : VeriTile.Bench.Repairs.CrossEntropy2.Parameters) :
    (VeriTile.Bench.Repairs.CrossEntropy2.backwardSyntax p).toAlgorithm? =
      Except.ok (VeriTile.Bench.Repairs.CrossEntropy2.backwardSyntax p).toAlgKernel := by
  simp [VeriTile.Bench.Repairs.CrossEntropy2.backwardSyntax,
    VeriTile.Bench.Repairs.CrossEntropy2.backwardKernel]

set_option maxHeartbeats 1200000 in
private theorem cross_entropy2_bwd_step
    (p : VeriTile.Bench.Repairs.CrossEntropy2.Parameters) (bounds : RegionBounds)
    (s : BlockState) (hRT : ce2RuntimeRegsBound s)
    (hBoundsLabels : p.labelsBase + s.pids 0 < bounds p.labels.cast)
    (hBoundsUp : p.upstreamBase + s.pids 0 * p.upstreamStride < bounds p.upstream)
    (hBoundsLogits : ∀ col, col < p.cols → p.logitsBase + s.pids 0 * p.logitsStride + col < bounds p.logits)
    (hBoundsLse : p.lseBase + s.pids 0 < bounds p.lse)
    (hBoundsGrad : ∀ col, col < p.cols → p.gradientBase + s.pids 0 * p.gradientStride + col < bounds p.gradient) :
    StepFull
      (ceBwdReadDom p.labels.cast p.upstream p.logits p.lse p.labelsBase p.upstreamBase
        p.upstreamStride p.logitsBase p.logitsStride p.lseBase p.cols p.block (s.pids 0) (s.pids 1))
      bounds (VeriTile.Bench.Repairs.CrossEntropy2.backwardSyntax p).toAlgKernel.body s
      (fun F => ∀ r o, ¬ ceBwdFootprint p.gradient p.gradientBase p.gradientStride p.cols p.block
          (s.pids 0) (s.pids 1) (r, o) → F.mem r o = s.mem r o)
      (fun r o => ceBwdFootprint p.gradient p.gradientBase p.gradientStride p.cols p.block
          (s.pids 0) (s.pids 1) (r, o)) := by
  obtain ⟨⟨⟨vsm, hvsm⟩, ⟨vsq, hvsq⟩, ⟨vtc, hvtc⟩⟩, ⟨vls, hvls⟩⟩ := hRT
  simp only [VeriTile.Bench.Repairs.CrossEntropy2.backwardSyntax,
    VeriTile.Bench.Repairs.CrossEntropy2.backwardKernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, 
    ComputeDType.eraseDType, Except.bind, bind]
  refine stepFull_assign_pure (by simp [evalOp]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.bop, NumericDType.add, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.bop, NumericDType.add, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.bop, NumericDType.add, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, Tile.vec]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_load (by simp [evalOp]) ?_ ?_ fun vlbl => ?_
  · simp [Op.SafeAt, MaskOpt.Active, evalOp, Tile.bop, NumericDType.add,
      Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
    exact hBoundsLabels
  · refine readsOnly_load_region_none (fun _ => by simp [Op.SafeAt]) fun vOff hA _ => ?_
    simp [evalOp, Tile.bop, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex,
      Tile.scalar, -Tile.scalar_eta] at hA
    subst hA
    exact Or.inl (Or.inl ⟨rfl, rfl⟩)
  refine stepFull_assign_opaque (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) fun vown => ?_
  refine stepFull_assign_opaque (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) fun visIgn => ?_
  let PreDloss (st : BlockState) : Prop :=
    st.mem = s.mem ∧
    st.regs .int [] "class_start_idx" = some (Tile.scalar p.classStart) ∧
    st.regs .int [] "n_cols" = some (Tile.scalar (p.cols : Int)) ∧
    st.regs .int [] "dloss_row_stride" = some (Tile.scalar (p.upstreamStride : Int)) ∧
    st.regs .int [] "row_idx" = some (Tile.scalar (s.pids 0 : Int)) ∧
    st.regs .ptr [] "logits_ptr" = some (Tile.scalar (p.logits, p.logitsBase + s.pids 0 * p.logitsStride)) ∧
    st.regs .ptr [] "dlogits_ptr" = some (Tile.scalar (p.gradient, p.gradientBase + s.pids 0 * p.gradientStride)) ∧
    st.regs .int [p.block] "col_offsets" = some ⟨fun i => (s.pids 1 : Int) * (p.block : Int) + (i.1.val : Int)⟩ ∧
    st.regs .int [] "label_idx" = some vlbl ∧
    st.regs .bool [] "owns_target" = some vown ∧
    st.regs .bool [] "is_ignored" = some visIgn ∧
    st.regs .real [] "smoothing" = some vsm ∧
    st.regs .real [] "lse_square_scale" = some vsq ∧
    st.regs .int [] "total_classes" = some vtc ∧
    st.regs .real [] "logit_scale" = some vls
  refine stepFull_abstract_state (Pre := PreDloss)
    ⟨by simp, by simp [Tile.scalar, -Tile.scalar_eta], by simp [Tile.scalar, -Tile.scalar_eta],
      by simp [Tile.scalar, -Tile.scalar_eta], by simp [Tile.scalar, -Tile.scalar_eta],
      by simp [Tile.scalar, -Tile.scalar_eta], by simp [Tile.scalar, -Tile.scalar_eta],
      by simp, by simp, by simp, by simp, by simpa using hvsm, by simpa using hvsq,
      by simpa using hvtc, by simpa using hvls⟩
    fun st0 ⟨hmem0, hCs0, hNc0, hUs0, hRow0, hLp0, hDlp0, hCol0, hLbl0, hOwn0, hIgn0, hSm0, hSq0, hTc0, hLs0⟩ => ?_
  let PostDloss (st : BlockState) : Prop :=
    PreDloss st ∧ (∃ vd, st.regs .real [] "dloss" = some vd)
  refine stepFull_ifThenElse_join_pure (b := !visIgn.data PUnit.unit) (Post := PostDloss)
    (by simp [evalOp, hIgn0, Tile.uop, Tile.scalar, -Tile.scalar_eta]) (fun _ => by simp [Op.SafeAt]) ?_ ?_ ?_
  · intro _
    refine stepFull_assign_load (by simp [evalOp, hRow0, hUs0]) ?_ ?_ fun vd => ?_
    · simp [Op.SafeAt, MaskOpt.Active, evalOp, hRow0, hUs0, Tile.bop, NumericDType.add, NumericDType.mul,
        Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
      exact hBoundsUp
    · refine readsOnly_load_region_none (fun _ => by simp [Op.SafeAt]) fun vOff hA _ => ?_
      simp [evalOp, hRow0, hUs0, Tile.bop, NumericDType.add, NumericDType.mul,
        Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta] at hA
      subst hA
      exact Or.inl (Or.inr ⟨rfl, rfl⟩)
    exact stepFull_nil ⟨⟨hmem0, by simpa using hCs0, by simpa using hNc0, by simpa using hUs0,
      by simpa using hRow0, by simpa using hLp0, by simpa using hDlp0, by simpa using hCol0,
      by simpa using hLbl0, by simpa using hOwn0, by simpa using hIgn0, by simpa using hSm0,
      by simpa using hSq0, by simpa using hTc0, by simpa using hLs0⟩, ⟨vd, by simp⟩⟩
  · intro _
    refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun vd => ?_
    exact stepFull_nil ⟨⟨hmem0, by simpa using hCs0, by simpa using hNc0, by simpa using hUs0,
      by simpa using hRow0, by simpa using hLp0, by simpa using hDlp0, by simpa using hCol0,
      by simpa using hLbl0, by simpa using hOwn0, by simpa using hIgn0, by simpa using hSm0,
      by simpa using hSq0, by simpa using hTc0, by simpa using hLs0⟩, ⟨vd, by simp⟩⟩
  · intro st1 ⟨⟨hmem1, hCs, hNc, _, hRow, hLp, hDlp, hCol, hLbl, hOwn, hIgn, hSmR, hSqR, hTcR, hLsR⟩, vd, hDl⟩
    refine stepFull_assign_load (by simp [evalOp, hLp, hCol, hNc]) ?_ ?_ fun _ => ?_
    · simp [Op.SafeAt, MaskOpt.Active, evalOp, hLp, hCol, hNc, Tile.cop, ComparableDType.lt,
        Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
      intro i hlt
      exact hBoundsLogits _ (int_natCast_mul_add_lt hlt)
    · refine readsOnly_load_ptr_maskOther (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt])
        (fun _ => by simp [Op.SafeAt]) fun vAddr vm hA hM i hAct => ?_
      simp [evalOp, hLp, hCol, hNc, Tile.cop, ComparableDType.lt, Broadcast.leftIndex,
        Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta] at hA hM
      subst hA; subst hM
      exact Or.inr (Or.inr ⟨rfl, i.1, int_natCast_mul_add_lt (by simpa using hAct), rfl⟩)
    refine stepFull_assign_opaque (by simp [hLsR]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
    refine stepFull_assign_opaque (by simp [evalOp, hCol, hNc]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
    refine stepFull_assign_load (by simp [evalOp, hRow]) ?_ ?_ fun _ => ?_
    · simp [Op.SafeAt, MaskOpt.Active, evalOp, hRow, Tile.bop, NumericDType.add,
        Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
      exact hBoundsLse
    · refine readsOnly_load_region_none (fun _ => by simp [Op.SafeAt]) fun vOff hA _ => ?_
      simp [evalOp, hRow, Tile.bop, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex,
        Tile.scalar, -Tile.scalar_eta] at hA
      subst hA
      exact Or.inr (Or.inl ⟨rfl, rfl⟩)
    refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
    refine stepFull_assign_opaque (by simp [hSqR]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
    refine stepFull_assign_opaque (by simp [hOwn, hCs, hLbl]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
    let PostPr (st : BlockState) : Prop :=
      st.mem = s.mem ∧
      st.regs .int [] "n_cols" = some (Tile.scalar (p.cols : Int)) ∧
      st.regs .ptr [] "dlogits_ptr" = some (Tile.scalar (p.gradient, p.gradientBase + s.pids 0 * p.gradientStride)) ∧
      st.regs .int [p.block] "col_offsets" = some ⟨fun i => (s.pids 1 : Int) * (p.block : Int) + (i.1.val : Int)⟩ ∧
      st.regs .bool [] "is_ignored" = some visIgn ∧
      st.regs .real [] "dloss" = some vd ∧
      st.regs .real [] "logit_scale" = some vls ∧
      (∃ vpr, st.regs .real [p.block] "probs" = some vpr)
    refine stepFull_ifThenElse_join_pure (b := p.hasSmoothing) (Post := PostPr)
      (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) ?_ ?_ ?_
    · intro _
      refine stepFull_assign_opaque (by simp [hSmR, hTcR]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
      refine stepFull_assign_opaque (by simp [evalOp, hOwn, hCol, hSmR]) (fun _ => by simp [Op.SafeAt]) fun vpr => ?_
      exact stepFull_nil ⟨hmem1, by simpa using hNc, by simpa using hDlp,
        by simpa using hCol, by simpa using hIgn, by simpa using hDl, by simpa using hLsR, ⟨vpr, by simp⟩⟩
    · intro _
      refine stepFull_assign_opaque (by simp [evalOp, hOwn, hCol]) (fun _ => by simp [Op.SafeAt]) fun vpr => ?_
      exact stepFull_nil ⟨hmem1, by simpa using hNc, by simpa using hDlp,
        by simpa using hCol, by simpa using hIgn, by simpa using hDl, by simpa using hLsR, ⟨vpr, by simp⟩⟩
    · intro st2 ⟨hmem2, hNc2, hDlp2, hCol2, hIgn2, hDl2, hLs2, vpr2, hPr2⟩
      refine stepFull_weaken_W
        (stepFull_store_ptr_mask
          (W₁ := fun r o => ceBwdFootprint p.gradient p.gradientBase p.gradientStride p.cols p.block
            (s.pids 0) (s.pids 1) (r, o))
          (W₂ := fun _ _ => False)
          (by simp [stepStmt, evalOp, hDlp2, hCol2, hNc2, hIgn2, hDl2, hLs2, hPr2, Tile.cop,
            ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
            Tile.scalar, -Tile.scalar_eta]; rfl)
          ?_ (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt])
          ?_ ?_) (fun _ _ h => Or.inl h)
      · simp [Stmt.TraceSafe, Op.SafeAt, MemAccess.SafeAt, MaskOpt.SafeAt, MaskOpt.Active,
          evalOp, hDlp2, hCol2, hNc2, Tile.cop, ComparableDType.lt,
          Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
        intro i hlt
        exact hBoundsGrad _ (int_natCast_mul_add_lt hlt)
      · intro vAddr vm hA hM r o ⟨hr, j, hj, ho⟩
        simp [evalOp, hDlp2, hCol2, hNc2, Tile.cop, ComparableDType.lt, Broadcast.leftIndex,
          Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta] at hA hM
        subst hA; subst hM
        refine ⟨(j, PUnit.unit), ?_, Prod.ext hr.symm ho.symm⟩
        simp only [decide_eq_true_eq]
        have hltI : ((s.pids 1 * p.block + j.val : Nat) : Int) < (p.cols : Int) := Int.ofNat_lt.mpr hj
        push_cast at hltI; exact hltI
      · refine stepFull_nil fun r o hnot => ?_
        apply (foldl_writeMemTyped_preserve (TileShape.allIndices [p.block])
          (fun i : TileIndex [p.block] => (s.pids 1 : Int) * (p.block : Int) + (i.1.val : Int) < (p.cols : Int))
          .real p.gradient
          (fun i => p.gradientBase + s.pids 0 * p.gradientStride +
            (s.pids 1 * p.block + i.1.val)) _ r o ?_ _).trans
          (congrFun (congrFun hmem2 r) o)
        intro i _ hlt ⟨hr, ho⟩
        dsimp only at ho
        exact hnot ⟨hr, i.1, int_natCast_mul_add_lt hlt, ho⟩

/-- Row 8 (`cross_entropy2`): explicit per-program write frames for `backwardSyntax`. -/
noncomputable def cross_entropy2_bwd_frames
    (p : VeriTile.Bench.Repairs.CrossEntropy2.Parameters) (nSplits : Nat)
    (s : BlockState) (hRT : ce2RuntimeRegsBound s) :
    Kernel.GridFrames
      (VeriTile.Bench.Repairs.CrossEntropy2.backwardSyntax p).toAlgKernel
      (grid2D p.rows nSplits) s :=
  mkGridFrames (fun i => ceBwdFootprint p.gradient p.gradientBase p.gradientStride p.cols p.block
      (pid2D0 i).val (pid2D1 i).val) fun i => by
    let bounds : RegionBounds := fun _ =>
      p.labelsBase + p.upstreamBase + p.logitsBase + p.lseBase + p.gradientBase +
      p.rows * (p.upstreamStride + p.logitsStride + p.gradientStride + 1) + p.cols + 1
    have h0 := (pid2D0 i).isLt
    obtain ⟨F, hEx, hPres, _⟩ := (cross_entropy2_bwd_step p bounds (s.withGridIndex i) hRT
      (by rw [withGridIndex_pids2D_zero]; dsimp only [bounds]; nlinarith)
      (by
        rw [withGridIndex_pids2D_zero]; dsimp only [bounds]
        have := Nat.mul_le_mul_right p.upstreamStride (Nat.le_of_lt h0)
        have : p.rows * p.upstreamStride ≤ p.rows * (p.upstreamStride + p.logitsStride + p.gradientStride + 1) :=
          Nat.mul_le_mul_left p.rows (by omega)
        omega)
      (fun col hc => by
        rw [withGridIndex_pids2D_zero]; dsimp only [bounds]
        have := Nat.mul_le_mul_right p.logitsStride (Nat.le_of_lt h0)
        have : p.rows * p.logitsStride ≤ p.rows * (p.upstreamStride + p.logitsStride + p.gradientStride + 1) :=
          Nat.mul_le_mul_left p.rows (by omega)
        omega)
      (by rw [withGridIndex_pids2D_zero]; dsimp only [bounds]; nlinarith)
      (fun col hc => by
        rw [withGridIndex_pids2D_zero]; dsimp only [bounds]
        have := Nat.mul_le_mul_right p.gradientStride (Nat.le_of_lt h0)
        have : p.rows * p.gradientStride ≤ p.rows * (p.upstreamStride + p.logitsStride + p.gradientStride + 1) :=
          Nat.mul_le_mul_left p.rows (by omega)
        omega)).1
    rw [withGridIndex_pids2D_zero, withGridIndex_pids2D_one] at hPres
    exact ⟨F, hEx, fun r o hnot => (hPres r o hnot).trans rfl⟩

/-- Row 8 (`cross_entropy2`): distinct 2D programs in `backwardSyntax` have disjoint write
footprints whenever `p.cols ≤ p.gradientStride`. -/
theorem cross_entropy2_bwd_writes_disjoint
    (p : VeriTile.Bench.Repairs.CrossEntropy2.Parameters) (nSplits : Nat)
    (hStride : p.cols ≤ p.gradientStride) (s : BlockState) (hRT : ce2RuntimeRegsBound s) :
    Kernel.GridWritesDisjoint (cross_entropy2_bwd_frames p nSplits s hRT) :=
  ceBwdFootprint_disjoint p.gradient p.gradientBase p.gradientStride p.cols p.block hStride

/-- Row 8 (`cross_entropy2`): purely structural whole-grid verification of
`CrossEntropy2.backwardSyntax` over `grid2D p.rows nSplits` for all `p.hasSmoothing` modes,
including per-program read-domain locality on `ceBwdReadDom`. -/
theorem cross_entropy2_bwd_structural
    (p : VeriTile.Bench.Repairs.CrossEntropy2.Parameters) (nSplits : Nat)
    (bounds : RegionBounds) (hStride : p.cols ≤ p.gradientStride)
    (s : BlockState) (hRT : ce2RuntimeRegsBound s)
    (hBoundsLabels : ∀ row, row < p.rows → p.labelsBase + row < bounds p.labels.cast)
    (hBoundsUp : ∀ row, row < p.rows → p.upstreamBase + row * p.upstreamStride < bounds p.upstream)
    (hBoundsLogits : ∀ row col, row < p.rows → col < p.cols →
      p.logitsBase + row * p.logitsStride + col < bounds p.logits)
    (hBoundsLse : ∀ row, row < p.rows → p.lseBase + row < bounds p.lse)
    (hBoundsGrad : ∀ row col, row < p.rows → col < p.cols →
      p.gradientBase + row * p.gradientStride + col < bounds p.gradient) :
    GridStructural (VeriTile.Bench.Repairs.CrossEntropy2.backwardSyntax p)
      (grid2D p.rows nSplits)
      (fun i => ceBwdFootprint p.gradient p.gradientBase p.gradientStride p.cols p.block
        (pid2D0 i).val (pid2D1 i).val)
      (fun i => ceBwdReadDom p.labels.cast p.upstream p.logits p.lse p.labelsBase p.upstreamBase
        p.upstreamStride p.logitsBase p.logitsStride p.lseBase p.cols p.block
        (pid2D0 i).val (pid2D1 i).val)
      bounds s :=
  mkGridStructural (cross_entropy2_bwd_toAlgorithm_ok p)
    (ceBwdFootprint_disjoint p.gradient p.gradientBase p.gradientStride p.cols p.block hStride)
    (fun s' hregs m =>
      let f := cross_entropy2_bwd_frames p nSplits s' (by simpa [ce2RuntimeRegsBound, ce1RuntimeRegsBound, hregs] using hRT) m
      ⟨f.final, f.h_exec, fun r o h => (f.h_writeWithin r o h).symm⟩)
    fun i => by
      have h := cross_entropy2_bwd_step p bounds (s.withGridIndex i) hRT
        (by rw [withGridIndex_pids2D_zero]; exact hBoundsLabels _ (pid2D0 i).isLt)
        (by rw [withGridIndex_pids2D_zero]; exact hBoundsUp _ (pid2D0 i).isLt)
        (fun col hc => by rw [withGridIndex_pids2D_zero]; exact hBoundsLogits _ col (pid2D0 i).isLt hc)
        (by rw [withGridIndex_pids2D_zero]; exact hBoundsLse _ (pid2D0 i).isLt)
        (fun col hc => by rw [withGridIndex_pids2D_zero]; exact hBoundsGrad _ col (pid2D0 i).isLt hc)
      simpa [withGridIndex_pids2D_zero, withGridIndex_pids2D_one] using h

/-! ### Row 9: `cross_entropy_ops` -/

/-- Active write footprint of one 2D `(row, colBlock)` forward program in `cross_entropy_ops`:
one cell in `p.lse`, one cell in `p.loss`, and (only when `p.split = false`) one cell in
`p.zloss`. -/
def ceOpsFwdFootprint (p : VeriTile.Bench.Repairs.CrossEntropyOps.Parameters)
    (row colBlock : Nat) : WriteFootprint :=
  fun a =>
    a = (p.lse, p.lseBase + colBlock * p.rows + row) ∨
    a = (p.loss, p.lossBase + colBlock * p.rows + row) ∨
    (p.split = Bool.false ∧ a = (p.zloss, p.zlossBase + colBlock * p.rows + row))

private theorem ceOpsFwdFootprint_disjoint {nSplits : Nat}
    (p : VeriTile.Bench.Repairs.CrossEntropyOps.Parameters)
    (hReg : p.lse ≠ p.loss ∧ (p.split = Bool.false → p.lse ≠ p.zloss ∧ p.loss ≠ p.zloss)) :
    ∀ i₁ i₂ : GridIndex (grid2D p.rows nSplits), i₁ ≠ i₂ →
      WriteFootprint.disjoint
        (ceOpsFwdFootprint p (pid2D0 i₁).val (pid2D1 i₁).val)
        (ceOpsFwdFootprint p (pid2D0 i₂).val (pid2D1 i₂).val) := by
  intro i₁ i₂ hne ⟨r, o⟩ h₁ h₂
  rcases h₁ with h₁ | h₁ | ⟨hsp, h₁⟩ <;> rcases h₂ with h₂ | h₂ | ⟨hsp2, h₂⟩
  · injection h₁ with _ ho₁; injection h₂ with _ ho₂
    have ⟨hb, hr⟩ := div_mod_unique (pid2D0 i₁).isLt (pid2D0 i₂).isLt (by omega :
      (pid2D1 i₁).val * p.rows + (pid2D0 i₁).val = (pid2D1 i₂).val * p.rows + (pid2D0 i₂).val)
    exact hne (pid2D_injective (Fin.ext hr) (Fin.ext hb))
  · injection h₁ with hr₁ _; injection h₂ with hr₂ _; exact hReg.1 (hr₁.symm.trans hr₂)
  · injection h₁ with hr₁ _; injection h₂ with hr₂ _; exact (hReg.2 hsp2).1 (hr₁.symm.trans hr₂)
  · injection h₁ with hr₁ _; injection h₂ with hr₂ _; exact hReg.1 (hr₂.symm.trans hr₁)
  · injection h₁ with _ ho₁; injection h₂ with _ ho₂
    have ⟨hb, hr⟩ := div_mod_unique (pid2D0 i₁).isLt (pid2D0 i₂).isLt (by omega :
      (pid2D1 i₁).val * p.rows + (pid2D0 i₁).val = (pid2D1 i₂).val * p.rows + (pid2D0 i₂).val)
    exact hne (pid2D_injective (Fin.ext hr) (Fin.ext hb))
  · injection h₁ with hr₁ _; injection h₂ with hr₂ _; exact (hReg.2 hsp2).2 (hr₁.symm.trans hr₂)
  · injection h₁ with hr₁ _; injection h₂ with hr₂ _; exact (hReg.2 hsp).1 (hr₂.symm.trans hr₁)
  · injection h₁ with hr₁ _; injection h₂ with hr₂ _; exact (hReg.2 hsp).2 (hr₂.symm.trans hr₁)
  · injection h₁ with _ ho₁; injection h₂ with _ ho₂
    have ⟨hb, hr⟩ := div_mod_unique (pid2D0 i₁).isLt (pid2D0 i₂).isLt (by omega :
      (pid2D1 i₁).val * p.rows + (pid2D0 i₁).val = (pid2D1 i₂).val * p.rows + (pid2D0 i₂).val)
    exact hne (pid2D_injective (Fin.ext hr) (Fin.ext hb))

private theorem cross_entropy_ops_fwd_toAlgorithm_ok
    (p : VeriTile.Bench.Repairs.CrossEntropyOps.Parameters) :
    (VeriTile.Bench.Repairs.CrossEntropyOps.forwardSyntax p).toAlgorithm? =
      Except.ok (VeriTile.Bench.Repairs.CrossEntropyOps.forwardSyntax p).toAlgKernel := by
  simp [VeriTile.Bench.Repairs.CrossEntropyOps.forwardSyntax,
    VeriTile.Bench.Repairs.CrossEntropyOps.forwardKernel]

set_option maxHeartbeats 1200000 in
private theorem cross_entropy_ops_fwd_step
    (p : VeriTile.Bench.Repairs.CrossEntropyOps.Parameters) (bounds : RegionBounds)
    (hB : 0 < p.block) (s : BlockState) (hRT : ce2RuntimeRegsBound s)
    (hBoundsLabels : p.labelsBase + s.pids 0 < bounds p.labels.cast)
    (hBoundsLogits : ∀ col, col < p.cols → p.logitsBase + s.pids 0 * p.logitsStride + col < bounds p.logits)
    (hBoundsLse : p.lseBase + s.pids 1 * p.rows + s.pids 0 < bounds p.lse)
    (hBoundsLoss : p.lossBase + s.pids 1 * p.rows + s.pids 0 < bounds p.loss)
    (hBoundsZLoss : p.split = Bool.false → p.zlossBase + s.pids 1 * p.rows + s.pids 0 < bounds p.zloss) :
    StepFull
      (ceFwdReadDom p.labels.cast p.logits p.labelsBase p.logitsBase p.logitsStride p.cols p.block
        (s.pids 0) (s.pids 1))
      bounds (VeriTile.Bench.Repairs.CrossEntropyOps.forwardSyntax p).toAlgKernel.body s
      (fun F => ∀ r o, ¬ ceOpsFwdFootprint p (s.pids 0) (s.pids 1) (r, o) → F.mem r o = s.mem r o)
      (fun r o => ceOpsFwdFootprint p (s.pids 0) (s.pids 1) (r, o)) := by
  obtain ⟨⟨⟨vsm, hvsm⟩, ⟨vsq, hvsq⟩, ⟨vtc, hvtc⟩⟩, ⟨vls, hvls⟩⟩ := hRT
  simp only [VeriTile.Bench.Repairs.CrossEntropyOps.forwardSyntax,
    VeriTile.Bench.Repairs.CrossEntropyOps.forwardKernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, 
    ComputeDType.eraseDType, Except.bind, bind]
  refine stepFull_assign_pure (by simp [evalOp]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.bop, NumericDType.add, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.bop, NumericDType.add, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, Tile.vec]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_load (by simp [evalOp]) ?_ ?_ fun vlbl => ?_
  · simp [Op.SafeAt, MaskOpt.Active, evalOp, Tile.bop, NumericDType.add,
      Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
    exact hBoundsLabels
  · refine readsOnly_load_region_none (fun _ => by simp [Op.SafeAt]) fun vOff hA _ => ?_
    simp [evalOp, Tile.bop, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex,
      Tile.scalar, -Tile.scalar_eta] at hA
    subst hA
    exact Or.inl ⟨rfl, rfl⟩
  refine stepFull_assign_load (by simp [evalOp]) ?_ ?_ fun _ => ?_
  · simp [Op.SafeAt, MaskOpt.Active, evalOp, Tile.cop, 
      ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
      Tile.scalar, -Tile.scalar_eta]
    intro i hlt
    exact hBoundsLogits _ (int_natCast_mul_add_lt hlt)
  · refine readsOnly_load_ptr_maskOther (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt])
      (fun _ => by simp [Op.SafeAt]) fun vAddr vm hA hM i hAct => ?_
    simp [evalOp, Tile.cop, ComparableDType.lt,
      Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta] at hA hM
    subst hA; subst hM
    exact Or.inr ⟨rfl, i.1, int_natCast_mul_add_lt (by simpa using hAct), rfl⟩
  refine stepFull_assign_opaque (by simp [hvls]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
  refine stepFull_assign_opaque (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) fun vlogits => ?_
  refine stepFull_assign_opaque (evalOp_reduceMax_1d_zero hB _ _ (by simp; rfl))
    (fun _ => by simp [Op.SafeAt]) fun vmax => ?_
  let PreSm (st : BlockState) : Prop :=
    st.mem = s.mem ∧
    st.regs .int [] "ignored_index" = some (Tile.scalar p.ignored) ∧
    st.regs .int [] "class_start_idx" = some (Tile.scalar p.classStart) ∧
    st.regs .int [] "n_cols" = some (Tile.scalar (p.cols : Int)) ∧
    st.regs .int [] "n_rows" = some (Tile.scalar (p.rows : Int)) ∧
    st.regs .int [] "row_idx" = some (Tile.scalar (s.pids 0 : Int)) ∧
    st.regs .int [] "col_block_idx" = some (Tile.scalar (s.pids 1 : Int)) ∧
    st.regs .ptr [] "logits_ptr" = some (Tile.scalar (p.logits, p.logitsBase + s.pids 0 * p.logitsStride)) ∧
    (∃ vcol, st.regs .int [p.block] "col_offsets" = some vcol) ∧
    st.regs .int [] "label_idx" = some vlbl ∧
    st.regs .real [p.block] "logits" = some vlogits ∧
    st.regs .real [] "max_logits" = some vmax ∧
    st.regs .real [] "smoothing" = some vsm ∧
    st.regs .real [] "lse_square_scale" = some vsq ∧
    st.regs .int [] "total_classes" = some vtc ∧
    st.regs .real [] "logit_scale" = some vls
  refine stepFull_abstract_state (Pre := PreSm)
    ⟨by simp, by simp [Tile.scalar, -Tile.scalar_eta], by simp [Tile.scalar, -Tile.scalar_eta],
      by simp [Tile.scalar, -Tile.scalar_eta], by simp [Tile.scalar, -Tile.scalar_eta],
      by simp [Tile.scalar, -Tile.scalar_eta], by simp [Tile.scalar, -Tile.scalar_eta],
      by simp [Tile.scalar, -Tile.scalar_eta], by simp, by simp, by simp, by simp,
      by simpa using hvsm, by simpa using hvsq, by simpa using hvtc, by simpa using hvls⟩
    fun st0 ⟨hmem0, hIgn0, hCs0, hNc0, hNr0, hRow0, hCb0, hLp0, ⟨vcol0, hCol0⟩, hLbl0, hLog0, hMax0, hSm0, hSq0, hTc0, hLs0⟩ => ?_
  let PostSm (st : BlockState) : Prop :=
    PreSm st ∧ (p.hasSmoothing = Bool.true → ∃ vs, st.regs .real [] "sum_logits" = some vs)
  refine stepFull_ifThen_join_pure (b := p.hasSmoothing) (Post := PostSm)
    (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) ?_ ?_ ?_
  · intro _
    refine stepFull_assign_opaque (by simp [evalOp, hCol0, hNc0, hLog0]) (fun _ => by simp [Op.SafeAt]) fun vsum => ?_
    exact stepFull_nil ⟨⟨hmem0, by simpa using hIgn0, by simpa using hCs0, by simpa using hNc0,
      by simpa using hNr0, by simpa using hRow0, by simpa using hCb0, by simpa using hLp0,
      ⟨vcol0, by simpa using hCol0⟩, by simpa using hLbl0, by simpa using hLog0, by simpa using hMax0,
      by simpa using hSm0, by simpa using hSq0, by simpa using hTc0, by simpa using hLs0⟩,
      fun _ => ⟨vsum, by simp⟩⟩
  · intro hSm
    exact ⟨⟨hmem0, hIgn0, hCs0, hNc0, hNr0, hRow0, hCb0, hLp0, ⟨vcol0, hCol0⟩, hLbl0, hLog0, hMax0, hSm0, hSq0, hTc0, hLs0⟩,
      fun h => by rw [hSm] at h; cases h⟩
  · intro st1 ⟨⟨hmem1, hIgn, hCs, hNc, hNr, hRow, hCb, hLp, _, hLbl, hLog, hMax, hSmR, hSqR, hTcR, hLsR⟩, hSum⟩
    refine stepFull_assign_opaque (by simp [evalOp, hLog, hMax]) (fun _ => by simp [Op.SafeAt]) fun vlse => ?_
    refine stepFull_store_region_none
      (W₁ := fun r o => (r, o) = (p.lse, p.lseBase + s.pids 1 * p.rows + s.pids 0))
      (W₂ := fun r o => (r, o) = (p.loss, p.lossBase + s.pids 1 * p.rows + s.pids 0) ∨
        (p.split = Bool.false ∧ (r, o) = (p.zloss, p.zlossBase + s.pids 1 * p.rows + s.pids 0)))
      (by simp [stepStmt, evalOp, hCb, hNr, hRow, Tile.bop, NumericDType.add, NumericDType.mul,
        Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl)
      ?_ (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt]) ?_ ?_
    · simp [Stmt.TraceSafe, Op.SafeAt, MemAccess.SafeAt, MaskOpt.SafeAt, MaskOpt.Active,
        evalOp, hCb, hNr, hRow, Tile.bop, NumericDType.add, NumericDType.mul,
        Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
      exact hBoundsLse
    · intro vOff hA r o hEq
      simp [evalOp, hCb, hNr, hRow, Tile.bop, NumericDType.add, NumericDType.mul,
        Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta] at hA
      subst hA
      injection hEq with hr ho
      exact ⟨PUnit.unit, hr.symm, ho.symm⟩
    have hMemLse : ∀ r o, ¬ ceOpsFwdFootprint p (s.pids 0) (s.pids 1) (r, o) →
        ((st1.setReg "lse" .real [] vlse).writeMem p.lse
          (p.lseBase + s.pids 1 * p.rows + s.pids 0) (WithBot.unbotD 0 (vlse.data PUnit.unit))).mem r o = s.mem r o := by
      intro r o hnot
      have hne : ¬ (r = p.lse ∧ o = p.lseBase + s.pids 1 * p.rows + s.pids 0) := fun ⟨hr, ho⟩ =>
        hnot (Or.inl (Prod.ext hr ho))
      rw [writeMem_mem_other _ _ _ _ _ _ hne]
      exact congrFun (congrFun hmem1 r) o
    let PostLoss (st : BlockState) : Prop :=
      (∀ r o, ¬ ceOpsFwdFootprint p (s.pids 0) (s.pids 1) (r, o) → st.mem r o = s.mem r o) ∧
      st.regs .int [] "col_block_idx" = some (Tile.scalar (s.pids 1 : Int)) ∧
      st.regs .int [] "n_rows" = some (Tile.scalar (p.rows : Int)) ∧
      st.regs .int [] "row_idx" = some (Tile.scalar (s.pids 0 : Int)) ∧
      (∃ vloss, st.regs .real [] "loss" = some vloss) ∧
      (∃ vz, st.regs .real [] "z_loss" = some vz)
    refine stepFull_ifThenElse_join_pure (b := decide (vlbl.data PUnit.unit = p.ignored)) (Post := PostLoss)
      (by simp [evalOp, hLbl, hIgn, Tile.cop, ComparableDType.eq, Broadcast.leftIndex,
        Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta])
      (fun _ => by simp [Op.SafeAt]) ?_ ?_ ?_
    · intro _
      refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun vloss => ?_
      refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun vz => ?_
      exact stepFull_nil ⟨hMemLse, by simpa using hCb, by simpa using hNr, by simpa using hRow,
        ⟨vloss, by simp⟩, ⟨vz, by simp⟩⟩
    · intro _
      refine stepFull_assign_pure
        (by simp [hLbl, hCs, Tile.bop, NumericDType.sub, Broadcast.leftIndex,
          Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl)
        (fun _ => by simp [Op.SafeAt]) ?_
      let shifted : Int := vlbl.data PUnit.unit - p.classStart
      let condIn : Bool :=
        decide ((s.pids 1 : Int) * (p.block : Int) ≤ shifted) &&
        decide (shifted < if (p.cols : Int) < ((s.pids 1 : Int) + 1) * (p.block : Int)
                          then (p.cols : Int) else ((s.pids 1 : Int) + 1) * (p.block : Int))
      let PostInner (st : BlockState) : Prop :=
        (∀ r o, ¬ ceOpsFwdFootprint p (s.pids 0) (s.pids 1) (r, o) → st.mem r o = s.mem r o) ∧
        st.regs .int [] "col_block_idx" = some (Tile.scalar (s.pids 1 : Int)) ∧
        st.regs .int [] "n_rows" = some (Tile.scalar (p.rows : Int)) ∧
        st.regs .int [] "row_idx" = some (Tile.scalar (s.pids 0 : Int)) ∧
        st.regs .real [] "lse" = some vlse ∧
        st.regs .real [] "lse_square_scale" = some vsq ∧
        (∃ vloss, st.regs .real [] "loss" = some vloss)
      refine stepFull_ifThenElse_join_pure (b := condIn) (Post := PostInner)
        (by simp [condIn, shifted, evalOp, hCb, hNc, Tile.bop, Tile.cop,
          NumericDType.add, NumericDType.mul, ComparableDType.ge, ComparableDType.lt,
          Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta])
        (fun _ => by simp [Op.SafeAt]) ?_ ?_ ?_
      · intro hIn
        have hIn' := hIn
        simp only [condIn, Bool.and_eq_true, decide_eq_true_eq] at hIn'
        obtain ⟨jSh, hjShLt, hjShEq⟩ := ceFwd_shifted_in_block hIn'.1 hIn'.2
        have hBoundsShifted : shifted.toNat < p.cols := by rw [← hjShEq]; exact hjShLt
        refine stepFull_assign_load (by simp [evalOp, hLp]) ?_ ?_ fun _ => ?_
        · simp [Op.SafeAt, MaskOpt.Active, evalOp, hLp, Broadcast.leftIndex, Broadcast.rightIndex,
            Tile.scalar, -Tile.scalar_eta]
          exact hBoundsLogits shifted.toNat hBoundsShifted
        · refine readsOnly_load_ptr_none (fun _ => by simp [Op.SafeAt]) fun vAddr hA _ => ?_
          simp [evalOp, hLp, Broadcast.leftIndex, Broadcast.rightIndex,
            Tile.scalar, -Tile.scalar_eta] at hA
          subst hA
          exact Or.inr ⟨rfl, jSh, hjShLt, by simp [shifted, hjShEq]⟩
        refine stepFull_assign_opaque (by simp [hLsR]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
        refine stepFull_ifThenElse_join_pure (b := p.hasSmoothing) (Post := PostInner)
          (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) ?_ ?_ (fun _ hP => stepFull_nil hP)
        · intro hSm
          obtain ⟨vsum, hvsum⟩ := hSum hSm
          refine stepFull_assign_opaque ?_ (fun _ => by cases p.split <;> simp [Op.SafeAt]) fun vloss => ?_
          · cases p.split <;> simp [evalOp, hSmR, hvsum, hTcR]
          · exact stepFull_nil ⟨hMemLse, by simpa using hCb, by simpa using hNr, by simpa using hRow,
              by simp, by simpa using hSqR, ⟨vloss, by simp⟩⟩
        · intro _
          refine stepFull_assign_opaque ?_ (fun _ => by cases p.split <;> simp [Op.SafeAt]) fun vloss => ?_
          · cases p.split <;> simp [evalOp]
          · exact stepFull_nil ⟨hMemLse, by simpa using hCb, by simpa using hNr, by simpa using hRow,
              by simp, by simpa using hSqR, ⟨vloss, by simp⟩⟩
      · intro _
        refine stepFull_ifThenElse_join_pure (b := p.hasSmoothing) (Post := PostInner)
          (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) ?_ ?_ (fun _ hP => stepFull_nil hP)
        · intro hSm
          obtain ⟨vsum, hvsum⟩ := hSum hSm
          refine stepFull_assign_opaque ?_ (fun _ => by cases p.split <;> simp [Op.SafeAt]) fun vloss => ?_
          · cases p.split <;> simp [evalOp, hSmR, hvsum, hTcR]
          · exact stepFull_nil ⟨hMemLse, by simpa using hCb, by simpa using hNr, by simpa using hRow,
              by simp, by simpa using hSqR, ⟨vloss, by simp⟩⟩
        · intro _
          refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun vloss => ?_
          exact stepFull_nil ⟨hMemLse, by simpa using hCb, by simpa using hNr, by simpa using hRow,
            by simp, by simpa using hSqR, ⟨vloss, by simp⟩⟩
      · intro st2 ⟨hMem2, hCb2, hNr2, hRow2, hLse2, hSq2, vloss2, hLoss2⟩
        refine stepFull_ifThenElse_join_pure (b := !p.split) (Post := PostLoss)
          (by simp [evalOp, Tile.uop, Tile.scalar, -Tile.scalar_eta]) (fun _ => by simp [Op.SafeAt]) ?_ ?_
          (fun _ hP => stepFull_nil hP)
        · intro _
          refine stepFull_assign_opaque (by simp [hSq2, hLse2]) (fun _ => by simp [Op.SafeAt]) fun vz => ?_
          refine stepFull_assign_opaque (by simp [hLoss2]) (fun _ => by simp [Op.SafeAt]) fun vloss3 => ?_
          exact stepFull_nil ⟨hMem2, by simpa using hCb2, by simpa using hNr2,
            by simpa using hRow2, ⟨vloss3, by simp⟩, ⟨vz, by simp⟩⟩
        · intro _
          refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun vz => ?_
          exact stepFull_nil ⟨hMem2, by simpa using hCb2, by simpa using hNr2,
            by simpa using hRow2, ⟨vloss2, by simpa using hLoss2⟩, ⟨vz, by simp⟩⟩
    · intro st3 ⟨hMem3, hCb3, hNr3, hRow3, ⟨vloss3, hLoss3⟩, ⟨vz3, hZ3⟩⟩
      -- tl.store(loss_ptr + ..., loss)
      refine stepFull_store_region_none
        (W₁ := fun r o => (r, o) = (p.loss, p.lossBase + s.pids 1 * p.rows + s.pids 0))
        (W₂ := fun r o => p.split = Bool.false ∧ (r, o) = (p.zloss, p.zlossBase + s.pids 1 * p.rows + s.pids 0))
        (by simp [stepStmt, evalOp, hCb3, hNr3, hRow3, hLoss3, Tile.bop, NumericDType.add,
          NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl)
        ?_ (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt]) ?_ ?_
      · simp [Stmt.TraceSafe, Op.SafeAt, MemAccess.SafeAt, MaskOpt.SafeAt, MaskOpt.Active,
          evalOp, hCb3, hNr3, hRow3, Tile.bop, NumericDType.add, NumericDType.mul,
          Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
        exact hBoundsLoss
      · intro vOff hA r o hEq
        simp [evalOp, hCb3, hNr3, hRow3, Tile.bop, NumericDType.add, NumericDType.mul,
          Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta] at hA
        subst hA
        injection hEq with hr ho
        exact ⟨PUnit.unit, hr.symm, ho.symm⟩
      -- if not SPLIT: tl.store(z_loss_ptr + ..., z_loss)
      have hMemLoss : ∀ r o, ¬ ceOpsFwdFootprint p (s.pids 0) (s.pids 1) (r, o) →
          (st3.writeMem p.loss
            (p.lossBase + s.pids 1 * p.rows + s.pids 0) (WithBot.unbotD 0 (vloss3.data PUnit.unit))).mem r o = s.mem r o := by
        intro r o hnot
        have hne : ¬ (r = p.loss ∧ o = p.lossBase + s.pids 1 * p.rows + s.pids 0) := fun ⟨hr, ho⟩ =>
          hnot (Or.inr (Or.inl (Prod.ext hr ho)))
        rw [writeMem_mem_other _ _ _ _ _ _ hne]
        exact hMem3 r o hnot
      refine stepFull_weaken_W
        (stepFull_ifThen_join (b := !p.split)
          (W_br := fun r o => p.split = Bool.false ∧ (r, o) = (p.zloss, p.zlossBase + s.pids 1 * p.rows + s.pids 0))
          (W_rest := fun _ _ => False)
          (Post := fun st => ∀ r o, ¬ ceOpsFwdFootprint p (s.pids 0) (s.pids 1) (r, o) → st.mem r o = s.mem r o)
          (by simp [evalOp, Tile.uop, Tile.scalar, -Tile.scalar_eta]) (fun _ => by simp [Op.SafeAt]) ?_ ?_
          (fun _ hP => stepFull_nil hP))
        (fun _ _ h => Or.inl h)
      · intro hNotSp
        have hsp : p.split = Bool.false := by cases h : p.split <;> simp [h] at hNotSp ⊢
        refine stepFull_weaken_W
          (stepFull_store_region_none
            (W₁ := fun r o => p.split = Bool.false ∧ (r, o) = (p.zloss, p.zlossBase + s.pids 1 * p.rows + s.pids 0))
            (W₂ := fun _ _ => False)
            (by simp [stepStmt, evalOp, hCb3, hNr3, hRow3, hZ3, Tile.bop, NumericDType.add,
              NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl)
            ?_ (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt]) ?_ ?_)
          (fun _ _ h => Or.inl h)
        · simp [Stmt.TraceSafe, Op.SafeAt, MemAccess.SafeAt, MaskOpt.SafeAt, MaskOpt.Active,
            evalOp, hCb3, hNr3, hRow3, Tile.bop, NumericDType.add, NumericDType.mul,
            Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
          exact hBoundsZLoss hsp
        · intro vOff hA r o ⟨_, hEq⟩
          simp [evalOp, hCb3, hNr3, hRow3, Tile.bop, NumericDType.add, NumericDType.mul,
            Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta] at hA
          subst hA
          injection hEq with hr ho
          exact ⟨PUnit.unit, hr.symm, ho.symm⟩
        · refine stepFull_nil fun r o hnot => ?_
          have hneZ : ¬ (r = p.zloss ∧ o = p.zlossBase + s.pids 1 * p.rows + s.pids 0) := fun ⟨hr, ho⟩ =>
            hnot (Or.inr (Or.inr ⟨hsp, Prod.ext hr ho⟩))
          rw [writeMem_mem_other _ _ _ _ _ _ hneZ]
          exact hMemLoss r o hnot
      · intro hSpT
        have hsp : p.split = Bool.true := by cases h : p.split <;> simp [h] at hSpT ⊢
        exact ⟨hMemLoss, fun _ _ ⟨hF, _⟩ => by rw [hsp] at hF; cases hF⟩

/-- Row 9 (`cross_entropy_ops`): explicit per-program write frames for `forwardSyntax`
over `grid2D p.rows nSplits` (all `hasSmoothing`/`split` modes; `zloss` is omitted from
the write footprint when `p.split = true`). -/
noncomputable def cross_entropy_ops_fwd_frames
    (p : VeriTile.Bench.Repairs.CrossEntropyOps.Parameters) (nSplits : Nat)
    (hB : 0 < p.block) (s : BlockState) (hRT : ce2RuntimeRegsBound s) :
    Kernel.GridFrames
      (VeriTile.Bench.Repairs.CrossEntropyOps.forwardSyntax p).toAlgKernel
      (grid2D p.rows nSplits) s :=
  mkGridFrames (fun i => ceOpsFwdFootprint p (pid2D0 i).val (pid2D1 i).val) fun i => by
    let bounds : RegionBounds := fun _ =>
      p.labelsBase + p.logitsBase + p.lseBase + p.lossBase + p.zlossBase +
      p.rows * p.logitsStride + p.cols + nSplits * p.rows + p.rows + 1
    have h0 := (pid2D0 i).isLt
    have h1 := (pid2D1 i).isLt
    obtain ⟨F, hEx, hPres, _⟩ := (cross_entropy_ops_fwd_step p bounds hB (s.withGridIndex i) hRT
      (by rw [withGridIndex_pids2D_zero]; dsimp only [bounds]; omega)
      (fun col hc => by
        rw [withGridIndex_pids2D_zero]; dsimp only [bounds]
        have := Nat.mul_le_mul_right p.logitsStride (Nat.le_of_lt h0); omega)
      (by
        rw [withGridIndex_pids2D_zero, withGridIndex_pids2D_one]; dsimp only [bounds]
        have := Nat.mul_le_mul_right p.rows (Nat.le_of_lt h1); omega)
      (by
        rw [withGridIndex_pids2D_zero, withGridIndex_pids2D_one]; dsimp only [bounds]
        have := Nat.mul_le_mul_right p.rows (Nat.le_of_lt h1); omega)
      (fun _ => by
        rw [withGridIndex_pids2D_zero, withGridIndex_pids2D_one]; dsimp only [bounds]
        have := Nat.mul_le_mul_right p.rows (Nat.le_of_lt h1); omega)).1
    rw [withGridIndex_pids2D_zero, withGridIndex_pids2D_one] at hPres
    exact ⟨F, hEx, fun r o hnot => (hPres r o hnot).trans rfl⟩

/-- Row 9 (`cross_entropy_ops`): distinct 2D programs in `forwardSyntax` have disjoint write
footprints whenever `p.lse ≠ p.loss` (and distinct from `p.zloss` when `p.split = false`). -/
theorem cross_entropy_ops_fwd_writes_disjoint
    (p : VeriTile.Bench.Repairs.CrossEntropyOps.Parameters) (nSplits : Nat)
    (hB : 0 < p.block)
    (hReg : p.lse ≠ p.loss ∧ (p.split = Bool.false → p.lse ≠ p.zloss ∧ p.loss ≠ p.zloss))
    (s : BlockState) (hRT : ce2RuntimeRegsBound s) :
    Kernel.GridWritesDisjoint (cross_entropy_ops_fwd_frames p nSplits hB s hRT) :=
  ceOpsFwdFootprint_disjoint p hReg

/-- Row 9 (`cross_entropy_ops`): purely structural whole-grid verification of
`CrossEntropyOps.forwardSyntax` over `grid2D p.rows nSplits` for all `hasSmoothing`/`split`
modes. When `p.split = true`, `p.zloss` is completely preserved. Includes per-program
read-domain locality on `ceFwdReadDom`. -/
theorem cross_entropy_ops_fwd_structural
    (p : VeriTile.Bench.Repairs.CrossEntropyOps.Parameters) (nSplits : Nat)
    (bounds : RegionBounds) (hB : 0 < p.block)
    (hReg : p.lse ≠ p.loss ∧ (p.split = Bool.false → p.lse ≠ p.zloss ∧ p.loss ≠ p.zloss))
    (s : BlockState) (hRT : ce2RuntimeRegsBound s)
    (hBoundsLabels : ∀ row, row < p.rows → p.labelsBase + row < bounds p.labels.cast)
    (hBoundsLogits : ∀ row col, row < p.rows → col < p.cols →
      p.logitsBase + row * p.logitsStride + col < bounds p.logits)
    (hBoundsLse : ∀ row cb, row < p.rows → cb < nSplits →
      p.lseBase + cb * p.rows + row < bounds p.lse)
    (hBoundsLoss : ∀ row cb, row < p.rows → cb < nSplits →
      p.lossBase + cb * p.rows + row < bounds p.loss)
    (hBoundsZLoss : p.split = Bool.false → ∀ row cb, row < p.rows → cb < nSplits →
      p.zlossBase + cb * p.rows + row < bounds p.zloss) :
    GridStructural (VeriTile.Bench.Repairs.CrossEntropyOps.forwardSyntax p)
      (grid2D p.rows nSplits)
      (fun i => ceOpsFwdFootprint p (pid2D0 i).val (pid2D1 i).val)
      (fun i => ceFwdReadDom p.labels.cast p.logits p.labelsBase p.logitsBase p.logitsStride
        p.cols p.block (pid2D0 i).val (pid2D1 i).val)
      bounds s :=
  mkGridStructural (cross_entropy_ops_fwd_toAlgorithm_ok p) (ceOpsFwdFootprint_disjoint p hReg)
    (fun s' hregs m =>
      let f := cross_entropy_ops_fwd_frames p nSplits hB s' (by simpa [ce2RuntimeRegsBound, ce1RuntimeRegsBound, hregs] using hRT) m
      ⟨f.final, f.h_exec, fun r o h => (f.h_writeWithin r o h).symm⟩)
    fun i => by
      have h := cross_entropy_ops_fwd_step p bounds hB (s.withGridIndex i) hRT
        (by rw [withGridIndex_pids2D_zero]; exact hBoundsLabels _ (pid2D0 i).isLt)
        (fun col hc => by rw [withGridIndex_pids2D_zero]; exact hBoundsLogits _ col (pid2D0 i).isLt hc)
        (by rw [withGridIndex_pids2D_zero, withGridIndex_pids2D_one]; exact hBoundsLse _ _ (pid2D0 i).isLt (pid2D1 i).isLt)
        (by rw [withGridIndex_pids2D_zero, withGridIndex_pids2D_one]; exact hBoundsLoss _ _ (pid2D0 i).isLt (pid2D1 i).isLt)
        (fun hsp => by rw [withGridIndex_pids2D_zero, withGridIndex_pids2D_one]; exact hBoundsZLoss hsp _ _ (pid2D0 i).isLt (pid2D1 i).isLt)
      simpa [withGridIndex_pids2D_zero, withGridIndex_pids2D_one] using h

private theorem cross_entropy_ops_bwd_toAlgorithm_ok
    (p : VeriTile.Bench.Repairs.CrossEntropyOps.Parameters) :
    (VeriTile.Bench.Repairs.CrossEntropyOps.backwardSyntax p).toAlgorithm? =
      Except.ok (VeriTile.Bench.Repairs.CrossEntropyOps.backwardSyntax p).toAlgKernel := by
  simp [VeriTile.Bench.Repairs.CrossEntropyOps.backwardSyntax,
    VeriTile.Bench.Repairs.CrossEntropyOps.backwardKernel]

set_option maxHeartbeats 1200000 in
private theorem cross_entropy_ops_bwd_step
    (p : VeriTile.Bench.Repairs.CrossEntropyOps.Parameters) (bounds : RegionBounds)
    (s : BlockState) (hRT : ce2RuntimeRegsBound s)
    (hBoundsLabels : p.labelsBase + s.pids 0 < bounds p.labels.cast)
    (hBoundsUp : p.upstreamBase + s.pids 0 * p.upstreamStride < bounds p.upstream)
    (hBoundsLogits : ∀ col, col < p.cols → p.logitsBase + s.pids 0 * p.logitsStride + col < bounds p.logits)
    (hBoundsLse : p.lseBase + s.pids 0 < bounds p.lse)
    (hBoundsGrad : ∀ col, col < p.cols → p.gradientBase + s.pids 0 * p.gradientStride + col < bounds p.gradient) :
    StepFull
      (ceBwdReadDom p.labels.cast p.upstream p.logits p.lse p.labelsBase p.upstreamBase
        p.upstreamStride p.logitsBase p.logitsStride p.lseBase p.cols p.block (s.pids 0) (s.pids 1))
      bounds (VeriTile.Bench.Repairs.CrossEntropyOps.backwardSyntax p).toAlgKernel.body s
      (fun F => ∀ r o, ¬ ceBwdFootprint p.gradient p.gradientBase p.gradientStride p.cols p.block
          (s.pids 0) (s.pids 1) (r, o) → F.mem r o = s.mem r o)
      (fun r o => ceBwdFootprint p.gradient p.gradientBase p.gradientStride p.cols p.block
          (s.pids 0) (s.pids 1) (r, o)) := by
  obtain ⟨⟨⟨vsm, hvsm⟩, ⟨vsq, hvsq⟩, ⟨vtc, hvtc⟩⟩, ⟨vls, hvls⟩⟩ := hRT
  simp only [VeriTile.Bench.Repairs.CrossEntropyOps.backwardSyntax,
    VeriTile.Bench.Repairs.CrossEntropyOps.backwardKernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, 
    ComputeDType.eraseDType, Except.bind, bind]
  refine stepFull_assign_pure (by simp [evalOp]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.bop, NumericDType.add, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.bop, NumericDType.add, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.bop, NumericDType.add, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, Tile.vec]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_load (by simp [evalOp]) ?_ ?_ fun vlbl => ?_
  · simp [Op.SafeAt, MaskOpt.Active, evalOp, Tile.bop, NumericDType.add,
      Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
    exact hBoundsLabels
  · refine readsOnly_load_region_none (fun _ => by simp [Op.SafeAt]) fun vOff hA _ => ?_
    simp [evalOp, Tile.bop, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex,
      Tile.scalar, -Tile.scalar_eta] at hA
    subst hA
    exact Or.inl (Or.inl ⟨rfl, rfl⟩)
  refine stepFull_assign_opaque (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) fun visIgn => ?_
  let PreDloss (st : BlockState) : Prop :=
    st.mem = s.mem ∧
    st.regs .int [] "class_start_idx" = some (Tile.scalar p.classStart) ∧
    st.regs .int [] "n_cols" = some (Tile.scalar (p.cols : Int)) ∧
    st.regs .int [] "dloss_row_stride" = some (Tile.scalar (p.upstreamStride : Int)) ∧
    st.regs .int [] "row_idx" = some (Tile.scalar (s.pids 0 : Int)) ∧
    st.regs .ptr [] "logits_ptr" = some (Tile.scalar (p.logits, p.logitsBase + s.pids 0 * p.logitsStride)) ∧
    st.regs .ptr [] "dlogits_ptr" = some (Tile.scalar (p.gradient, p.gradientBase + s.pids 0 * p.gradientStride)) ∧
    st.regs .int [p.block] "col_offsets" = some ⟨fun i => (s.pids 1 : Int) * (p.block : Int) + (i.1.val : Int)⟩ ∧
    st.regs .int [] "label_idx" = some vlbl ∧
    st.regs .bool [] "is_ignored" = some visIgn ∧
    st.regs .real [] "smoothing" = some vsm ∧
    st.regs .real [] "lse_square_scale" = some vsq ∧
    st.regs .int [] "total_classes" = some vtc ∧
    st.regs .real [] "logit_scale" = some vls
  refine stepFull_abstract_state (Pre := PreDloss)
    ⟨by simp, by simp [Tile.scalar, -Tile.scalar_eta], by simp [Tile.scalar, -Tile.scalar_eta],
      by simp [Tile.scalar, -Tile.scalar_eta], by simp [Tile.scalar, -Tile.scalar_eta],
      by simp [Tile.scalar, -Tile.scalar_eta], by simp [Tile.scalar, -Tile.scalar_eta],
      by simp, by simp, by simp, by simpa using hvsm, by simpa using hvsq,
      by simpa using hvtc, by simpa using hvls⟩
    fun st0 ⟨hmem0, hCs0, hNc0, hUs0, hRow0, hLp0, hDlp0, hCol0, hLbl0, hIgn0, hSm0, hSq0, hTc0, hLs0⟩ => ?_
  let PostDloss (st : BlockState) : Prop :=
    PreDloss st ∧ (∃ vd, st.regs .real [] "dloss" = some vd)
  refine stepFull_ifThenElse_join_pure (b := !visIgn.data PUnit.unit) (Post := PostDloss)
    (by simp [evalOp, hIgn0, Tile.uop, Tile.scalar, -Tile.scalar_eta]) (fun _ => by simp [Op.SafeAt]) ?_ ?_ ?_
  · intro _
    refine stepFull_assign_load (by simp [evalOp, hRow0, hUs0]) ?_ ?_ fun vd => ?_
    · simp [Op.SafeAt, MaskOpt.Active, evalOp, hRow0, hUs0, Tile.bop, NumericDType.add, NumericDType.mul,
        Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
      exact hBoundsUp
    · refine readsOnly_load_region_none (fun _ => by simp [Op.SafeAt]) fun vOff hA _ => ?_
      simp [evalOp, hRow0, hUs0, Tile.bop, NumericDType.add, NumericDType.mul,
        Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta] at hA
      subst hA
      exact Or.inl (Or.inr ⟨rfl, rfl⟩)
    exact stepFull_nil ⟨⟨hmem0, by simpa using hCs0, by simpa using hNc0, by simpa using hUs0,
      by simpa using hRow0, by simpa using hLp0, by simpa using hDlp0, by simpa using hCol0,
      by simpa using hLbl0, by simpa using hIgn0, by simpa using hSm0, by simpa using hSq0,
      by simpa using hTc0, by simpa using hLs0⟩, ⟨vd, by simp⟩⟩
  · intro _
    refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun vd => ?_
    exact stepFull_nil ⟨⟨hmem0, by simpa using hCs0, by simpa using hNc0, by simpa using hUs0,
      by simpa using hRow0, by simpa using hLp0, by simpa using hDlp0, by simpa using hCol0,
      by simpa using hLbl0, by simpa using hIgn0, by simpa using hSm0, by simpa using hSq0,
      by simpa using hTc0, by simpa using hLs0⟩, ⟨vd, by simp⟩⟩
  · intro st1 ⟨⟨hmem1, hCs, hNc, _, hRow, hLp, hDlp, hCol, hLbl, hIgn, hSmR, hSqR, hTcR, hLsR⟩, vd, hDl⟩
    refine stepFull_assign_load (by simp [evalOp, hLp, hCol, hNc]) ?_ ?_ fun _ => ?_
    · simp [Op.SafeAt, MaskOpt.Active, evalOp, hLp, hCol, hNc, Tile.cop, ComparableDType.lt,
        Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
      intro i hlt
      exact hBoundsLogits _ (int_natCast_mul_add_lt hlt)
    · refine readsOnly_load_ptr_maskOther (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt])
        (fun _ => by simp [Op.SafeAt]) fun vAddr vm hA hM i hAct => ?_
      simp [evalOp, hLp, hCol, hNc, Tile.cop, ComparableDType.lt, Broadcast.leftIndex,
        Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta] at hA hM
      subst hA; subst hM
      exact Or.inr (Or.inr ⟨rfl, i.1, int_natCast_mul_add_lt (by simpa using hAct), rfl⟩)
    refine stepFull_assign_opaque (by simp [hLsR]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
    refine stepFull_assign_opaque (by simp [evalOp, hCol, hNc]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
    refine stepFull_assign_load (by simp [evalOp, hRow]) ?_ ?_ fun _ => ?_
    · simp [Op.SafeAt, MaskOpt.Active, evalOp, hRow, Tile.bop, NumericDType.add,
        Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
      exact hBoundsLse
    · refine readsOnly_load_region_none (fun _ => by simp [Op.SafeAt]) fun vOff hA _ => ?_
      simp [evalOp, hRow, Tile.bop, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex,
        Tile.scalar, -Tile.scalar_eta] at hA
      subst hA
      exact Or.inr (Or.inl ⟨rfl, rfl⟩)
    refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
    refine stepFull_assign_opaque (by simp [hSqR]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
    refine stepFull_assign_opaque (by simp [hIgn, hCs, hLbl]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
    let PostPr (st : BlockState) : Prop :=
      st.mem = s.mem ∧
      st.regs .int [] "n_cols" = some (Tile.scalar (p.cols : Int)) ∧
      st.regs .ptr [] "dlogits_ptr" = some (Tile.scalar (p.gradient, p.gradientBase + s.pids 0 * p.gradientStride)) ∧
      st.regs .int [p.block] "col_offsets" = some ⟨fun i => (s.pids 1 : Int) * (p.block : Int) + (i.1.val : Int)⟩ ∧
      st.regs .bool [] "is_ignored" = some visIgn ∧
      st.regs .real [] "dloss" = some vd ∧
      st.regs .real [] "logit_scale" = some vls ∧
      (∃ vpr, st.regs .real [p.block] "probs" = some vpr)
    refine stepFull_ifThenElse_join_pure (b := p.hasSmoothing) (Post := PostPr)
      (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) ?_ ?_ ?_
    · intro _
      refine stepFull_assign_opaque (by simp [hSmR]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
      refine stepFull_assign_opaque (by simp [hSmR, hTcR]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
      refine stepFull_assign_opaque (by simp [evalOp, hCol, hSmR]) (fun _ => by simp [Op.SafeAt]) fun vpr => ?_
      exact stepFull_nil ⟨hmem1, by simpa using hNc, by simpa using hDlp,
        by simpa using hCol, by simpa using hIgn, by simpa using hDl, by simpa using hLsR, ⟨vpr, by simp⟩⟩
    · intro _
      refine stepFull_assign_opaque (by simp [evalOp, hCol]) (fun _ => by simp [Op.SafeAt]) fun vpr => ?_
      exact stepFull_nil ⟨hmem1, by simpa using hNc, by simpa using hDlp,
        by simpa using hCol, by simpa using hIgn, by simpa using hDl, by simpa using hLsR, ⟨vpr, by simp⟩⟩
    · intro st2 ⟨hmem2, hNc2, hDlp2, hCol2, hIgn2, hDl2, hLs2, vpr2, hPr2⟩
      refine stepFull_weaken_W
        (stepFull_store_ptr_mask
          (W₁ := fun r o => ceBwdFootprint p.gradient p.gradientBase p.gradientStride p.cols p.block
            (s.pids 0) (s.pids 1) (r, o))
          (W₂ := fun _ _ => False)
          (by simp [stepStmt, evalOp, hDlp2, hCol2, hNc2, hIgn2, hDl2, hLs2, hPr2, Tile.cop,
            ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
            Tile.scalar, -Tile.scalar_eta]; rfl)
          ?_ (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt])
          ?_ ?_) (fun _ _ h => Or.inl h)
      · simp [Stmt.TraceSafe, Op.SafeAt, MemAccess.SafeAt, MaskOpt.SafeAt, MaskOpt.Active,
          evalOp, hDlp2, hCol2, hNc2, Tile.cop, ComparableDType.lt,
          Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
        intro i hlt
        exact hBoundsGrad _ (int_natCast_mul_add_lt hlt)
      · intro vAddr vm hA hM r o ⟨hr, j, hj, ho⟩
        simp [evalOp, hDlp2, hCol2, hNc2, Tile.cop, ComparableDType.lt, Broadcast.leftIndex,
          Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta] at hA hM
        subst hA; subst hM
        refine ⟨(j, PUnit.unit), ?_, Prod.ext hr.symm ho.symm⟩
        simp only [decide_eq_true_eq]
        have hltI : ((s.pids 1 * p.block + j.val : Nat) : Int) < (p.cols : Int) := Int.ofNat_lt.mpr hj
        push_cast at hltI; exact hltI
      · refine stepFull_nil fun r o hnot => ?_
        apply (foldl_writeMemTyped_preserve (TileShape.allIndices [p.block])
          (fun i : TileIndex [p.block] => (s.pids 1 : Int) * (p.block : Int) + (i.1.val : Int) < (p.cols : Int))
          .real p.gradient
          (fun i => p.gradientBase + s.pids 0 * p.gradientStride +
            (s.pids 1 * p.block + i.1.val)) _ r o ?_ _).trans
          (congrFun (congrFun hmem2 r) o)
        intro i _ hlt ⟨hr, ho⟩
        dsimp only at ho
        exact hnot ⟨hr, i.1, int_natCast_mul_add_lt hlt, ho⟩

/-- Row 9 (`cross_entropy_ops`): explicit per-program write frames for `backwardSyntax`. -/
noncomputable def cross_entropy_ops_bwd_frames
    (p : VeriTile.Bench.Repairs.CrossEntropyOps.Parameters) (nSplits : Nat)
    (s : BlockState) (hRT : ce2RuntimeRegsBound s) :
    Kernel.GridFrames
      (VeriTile.Bench.Repairs.CrossEntropyOps.backwardSyntax p).toAlgKernel
      (grid2D p.rows nSplits) s :=
  mkGridFrames (fun i => ceBwdFootprint p.gradient p.gradientBase p.gradientStride p.cols p.block
      (pid2D0 i).val (pid2D1 i).val) fun i => by
    let bounds : RegionBounds := fun _ =>
      p.labelsBase + p.upstreamBase + p.logitsBase + p.lseBase + p.gradientBase +
      p.rows * (p.upstreamStride + p.logitsStride + p.gradientStride + 1) + p.cols + 1
    have h0 := (pid2D0 i).isLt
    obtain ⟨F, hEx, hPres, _⟩ := (cross_entropy_ops_bwd_step p bounds (s.withGridIndex i) hRT
      (by rw [withGridIndex_pids2D_zero]; dsimp only [bounds]; nlinarith)
      (by
        rw [withGridIndex_pids2D_zero]; dsimp only [bounds]
        have := Nat.mul_le_mul_right p.upstreamStride (Nat.le_of_lt h0)
        have : p.rows * p.upstreamStride ≤ p.rows * (p.upstreamStride + p.logitsStride + p.gradientStride + 1) :=
          Nat.mul_le_mul_left p.rows (by omega)
        omega)
      (fun col hc => by
        rw [withGridIndex_pids2D_zero]; dsimp only [bounds]
        have := Nat.mul_le_mul_right p.logitsStride (Nat.le_of_lt h0)
        have : p.rows * p.logitsStride ≤ p.rows * (p.upstreamStride + p.logitsStride + p.gradientStride + 1) :=
          Nat.mul_le_mul_left p.rows (by omega)
        omega)
      (by rw [withGridIndex_pids2D_zero]; dsimp only [bounds]; nlinarith)
      (fun col hc => by
        rw [withGridIndex_pids2D_zero]; dsimp only [bounds]
        have := Nat.mul_le_mul_right p.gradientStride (Nat.le_of_lt h0)
        have : p.rows * p.gradientStride ≤ p.rows * (p.upstreamStride + p.logitsStride + p.gradientStride + 1) :=
          Nat.mul_le_mul_left p.rows (by omega)
        omega)).1
    rw [withGridIndex_pids2D_zero, withGridIndex_pids2D_one] at hPres
    exact ⟨F, hEx, fun r o hnot => (hPres r o hnot).trans rfl⟩

/-- Row 9 (`cross_entropy_ops`): distinct 2D programs in `backwardSyntax` have disjoint write
footprints whenever `p.cols ≤ p.gradientStride`. -/
theorem cross_entropy_ops_bwd_writes_disjoint
    (p : VeriTile.Bench.Repairs.CrossEntropyOps.Parameters) (nSplits : Nat)
    (hStride : p.cols ≤ p.gradientStride) (s : BlockState) (hRT : ce2RuntimeRegsBound s) :
    Kernel.GridWritesDisjoint (cross_entropy_ops_bwd_frames p nSplits s hRT) :=
  ceBwdFootprint_disjoint p.gradient p.gradientBase p.gradientStride p.cols p.block hStride

/-- Row 9 (`cross_entropy_ops`): purely structural whole-grid verification of
`CrossEntropyOps.backwardSyntax` over `grid2D p.rows nSplits` for all `p.hasSmoothing` modes,
including per-program read-domain locality on `ceBwdReadDom`. -/
theorem cross_entropy_ops_bwd_structural
    (p : VeriTile.Bench.Repairs.CrossEntropyOps.Parameters) (nSplits : Nat)
    (bounds : RegionBounds) (hStride : p.cols ≤ p.gradientStride)
    (s : BlockState) (hRT : ce2RuntimeRegsBound s)
    (hBoundsLabels : ∀ row, row < p.rows → p.labelsBase + row < bounds p.labels.cast)
    (hBoundsUp : ∀ row, row < p.rows → p.upstreamBase + row * p.upstreamStride < bounds p.upstream)
    (hBoundsLogits : ∀ row col, row < p.rows → col < p.cols →
      p.logitsBase + row * p.logitsStride + col < bounds p.logits)
    (hBoundsLse : ∀ row, row < p.rows → p.lseBase + row < bounds p.lse)
    (hBoundsGrad : ∀ row col, row < p.rows → col < p.cols →
      p.gradientBase + row * p.gradientStride + col < bounds p.gradient) :
    GridStructural (VeriTile.Bench.Repairs.CrossEntropyOps.backwardSyntax p)
      (grid2D p.rows nSplits)
      (fun i => ceBwdFootprint p.gradient p.gradientBase p.gradientStride p.cols p.block
        (pid2D0 i).val (pid2D1 i).val)
      (fun i => ceBwdReadDom p.labels.cast p.upstream p.logits p.lse p.labelsBase p.upstreamBase
        p.upstreamStride p.logitsBase p.logitsStride p.lseBase p.cols p.block
        (pid2D0 i).val (pid2D1 i).val)
      bounds s :=
  mkGridStructural (cross_entropy_ops_bwd_toAlgorithm_ok p)
    (ceBwdFootprint_disjoint p.gradient p.gradientBase p.gradientStride p.cols p.block hStride)
    (fun s' hregs m =>
      let f := cross_entropy_ops_bwd_frames p nSplits s' (by simpa [ce2RuntimeRegsBound, ce1RuntimeRegsBound, hregs] using hRT) m
      ⟨f.final, f.h_exec, fun r o h => (f.h_writeWithin r o h).symm⟩)
    fun i => by
      have h := cross_entropy_ops_bwd_step p bounds (s.withGridIndex i) hRT
        (by rw [withGridIndex_pids2D_zero]; exact hBoundsLabels _ (pid2D0 i).isLt)
        (by rw [withGridIndex_pids2D_zero]; exact hBoundsUp _ (pid2D0 i).isLt)
        (fun col hc => by rw [withGridIndex_pids2D_zero]; exact hBoundsLogits _ col (pid2D0 i).isLt hc)
        (by rw [withGridIndex_pids2D_zero]; exact hBoundsLse _ (pid2D0 i).isLt)
        (fun col hc => by rw [withGridIndex_pids2D_zero]; exact hBoundsGrad _ col (pid2D0 i).isLt hc)
      simpa [withGridIndex_pids2D_zero, withGridIndex_pids2D_one] using h

/-! ### Row 10: `fast_ce_loss` -/

/-- Active write footprint of one 1D row program in `fast_ce_loss` (`forwardKernel`):
one cell in `lse` and one cell in `loss`. -/
def fastCeFwdFootprint (loss lse : RegionName) (row : Nat) : WriteFootprint :=
  fun a => a = (lse, row) ∨ a = (loss, row)

/-- Per-program read domain of one 1D row program in `fast_ce_loss` (`forwardKernel`):
`labels[row]`, the active lanes of `logits` for `row`, and the target cell
`logits[row * stride + lbl.toNat]` whenever `lbl ≠ -100`. -/
def fastCeFwdReadDom (logits : RegionName) (labels : Region .int)
    (vocab stride B : Nat) (s : BlockState) (row : Nat)
    (r : RegionName) (o : Nat) : Prop :=
  ((r = labels.cast ∧ o = row) ∨
   (r = logits ∧ ∃ j : Fin B, j.val < vocab ∧ o = row * stride + j.val)) ∨
  (r = logits ∧ let lbl := s.readMemValue .int labels.cast row;
    lbl ≠ -100 ∧ o = row * stride + lbl.toNat)

private theorem fastCeFwdFootprint_disjoint {rows : Nat} (loss lse : RegionName)
    (hReg : loss ≠ lse) :
    ∀ i₁ i₂ : GridIndex (grid1D rows), i₁ ≠ i₂ →
      WriteFootprint.disjoint
        (fastCeFwdFootprint loss lse (pid0 i₁).val)
        (fastCeFwdFootprint loss lse (pid0 i₂).val) := by
  intro i₁ i₂ hne ⟨r, o⟩ h₁ h₂
  rcases h₁ with h₁ | h₁ <;> rcases h₂ with h₂ | h₂
  · injection h₁ with _ ho₁; injection h₂ with _ ho₂
    exact hne (pid0_injective (Fin.ext (ho₁.symm.trans ho₂)))
  · injection h₁ with hr₁ _; injection h₂ with hr₂ _; exact hReg (hr₂.symm.trans hr₁)
  · injection h₁ with hr₁ _; injection h₂ with hr₂ _; exact hReg (hr₁.symm.trans hr₂)
  · injection h₁ with _ ho₁; injection h₂ with _ ho₂
    exact hne (pid0_injective (Fin.ext (ho₁.symm.trans ho₂)))

/-- Active write footprint of one 2D `(row, chunk)` program in `fast_ce_loss` (`chunkedKernel`):
`(lse, row * nChunks + chunk)`, plus `(loss, row)` solely when `chunk = 0`. -/
def fastCeChunkedFootprint (loss lse : RegionName) (nChunks row chunk : Nat) : WriteFootprint :=
  fun a => a = (lse, row * nChunks + chunk) ∨ (chunk = 0 ∧ a = (loss, row))

/-- Per-program read domain of one 2D `(row, chunk)` program in `fast_ce_loss` (`chunkedKernel`):
`labels[row]`, the active lanes of `logits` for `(row, chunk)`, and the target cell
`logits[row * stride + lbl.toNat]` solely when `chunk = 0` and `lbl ≠ -100`. -/
def fastCeChunkedReadDom (logits : RegionName) (labels : Region .int)
    (vocab stride B : Nat) (s : BlockState) (row chunk : Nat)
    (r : RegionName) (o : Nat) : Prop :=
  ((r = labels.cast ∧ o = row) ∨
   (r = logits ∧ ∃ j : Fin B, chunk * B + j.val < vocab ∧
     o = row * stride + (chunk * B + j.val))) ∨
  (r = logits ∧ chunk = 0 ∧ let lbl := s.readMemValue .int labels.cast row;
    lbl ≠ -100 ∧ o = row * stride + lbl.toNat)

private theorem fastCeChunkedFootprint_disjoint {rows nChunks : Nat} (loss lse : RegionName)
    (hReg : loss ≠ lse) :
    ∀ i₁ i₂ : GridIndex (grid2D rows nChunks), i₁ ≠ i₂ →
      WriteFootprint.disjoint
        (fastCeChunkedFootprint loss lse nChunks (pid2D0 i₁).val (pid2D1 i₁).val)
        (fastCeChunkedFootprint loss lse nChunks (pid2D0 i₂).val (pid2D1 i₂).val) := by
  intro i₁ i₂ hne ⟨r, o⟩ h₁ h₂
  rcases h₁ with h₁ | ⟨hc₁, h₁⟩ <;> rcases h₂ with h₂ | ⟨hc₂, h₂⟩
  · injection h₁ with _ ho₁; injection h₂ with _ ho₂
    have ⟨hr, hc⟩ := div_mod_unique (pid2D1 i₁).isLt (pid2D1 i₂).isLt (ho₁.symm.trans ho₂)
    exact hne (pid2D_injective (Fin.ext hr) (Fin.ext hc))
  · injection h₁ with hr₁ _; injection h₂ with hr₂ _; exact hReg (hr₂.symm.trans hr₁)
  · injection h₁ with hr₁ _; injection h₂ with hr₂ _; exact hReg (hr₁.symm.trans hr₂)
  · injection h₁ with _ ho₁; injection h₂ with _ ho₂
    exact hne (pid2D_injective (Fin.ext (ho₁.symm.trans ho₂)) (Fin.ext (hc₁.trans hc₂.symm)))

private theorem fast_ce_loss_fwd_toAlgorithm_ok (cap scale : Bool)
    (logits loss lse : RegionName) (labels : Region .int)
    (vocab stride B : Nat) (softcap logitScale : ℝ) :
    (VeriTile.Bench.Repairs.FastCeLoss.TypedSource.forwardKernel cap scale
      logits loss lse labels vocab stride B softcap logitScale).toAlgorithm? =
      Except.ok (VeriTile.Bench.Repairs.FastCeLoss.TypedSource.forwardKernel cap scale
        logits loss lse labels vocab stride B softcap logitScale).toAlgKernel := by
  simp [VeriTile.Bench.Repairs.FastCeLoss.TypedSource.forwardKernel]

set_option maxHeartbeats 1200000 in
private theorem fast_ce_loss_fwd_step (cap scale : Bool)
    (logits loss lse : RegionName) (labels : Region .int)
    (vocab stride B : Nat) (softcap logitScale : ℝ) (bounds : RegionBounds)
    (hB : 0 < B) (s : BlockState)
    (hBoundsLabels : s.pids 0 < bounds labels.cast)
    (hBoundsLogits : ∀ col : Fin B, col.val < vocab → s.pids 0 * stride + col.val < bounds logits)
    (hBoundsTarget : let lbl := s.readMemValue .int labels.cast (s.pids 0);
      lbl ≠ -100 → s.pids 0 * stride + lbl.toNat < bounds logits)
    (hBoundsLse : s.pids 0 < bounds lse)
    (hBoundsLoss : s.pids 0 < bounds loss) :
    StepFull (fastCeFwdReadDom logits labels vocab stride B s (s.pids 0)) bounds
      (VeriTile.Bench.Repairs.FastCeLoss.TypedSource.forwardKernel cap scale
        logits loss lse labels vocab stride B softcap logitScale).toAlgKernel.body s
      (fun F => ∀ r o, ¬ fastCeFwdFootprint loss lse (s.pids 0) (r, o) → F.mem r o = s.mem r o)
      (fun r o => fastCeFwdFootprint loss lse (s.pids 0) (r, o)) := by
  simp only [VeriTile.Bench.Repairs.FastCeLoss.TypedSource.forwardKernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeDType.eraseDType, Except.bind, bind]
  -- row_idx, logits_ptr, loss_ptr, logsumexp_ptr, labels_ptr, col_offsets, mask
  refine stepFull_assign_pure (by simp [evalOp, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.bop, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [Tile.vec]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  -- label_idx = tl.load(labels_ptr).to(tl.int64)
  refine stepFull_assign_pure_gen (v := Tile.scalar (s.readMemValue .int labels.cast (s.pids 0)))
    (by simp [evalOp, Tile.scalar, -Tile.scalar_eta]) ?_ ?_ ?_
  · simp [Op.SafeAt, MaskOpt.Active]
    exact hBoundsLabels
  · exact readsOnly_load_ptr_none (fun _ => by simp [Op.SafeAt]) fun vAddr hvAddr _ => by
      simp [-Tile.scalar_eta] at hvAddr
      subst hvAddr
      exact Or.inl (Or.inl ⟨rfl, rfl⟩)
  -- logits = tl.load(logits_ptr + col_offsets, mask=mask, other=-inf)
  refine stepFull_assign_load (by simp [evalOp]) ?_ ?_ fun vlog0 => ?_
  · simp [Op.SafeAt, MaskOpt.Active, evalOp, Broadcast.leftIndex, Broadcast.rightIndex,
      Tile.scalar, -Tile.scalar_eta]
    intro i hlt
    exact hBoundsLogits i hlt
  · exact readsOnly_load_ptr_maskOther
      (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt])
      fun vAddr vm hvAddr hvm i hact => by
        simp [evalOp, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta] at hvAddr hvm
        subst hvAddr; subst hvm
        simp only [decide_eq_true_eq] at hact
        exact Or.inl (Or.inr ⟨rfl, i.1, by omega, rfl⟩)
  let PostLog (st : BlockState) : Prop :=
    st.mem = s.mem ∧
    st.regs .ptr [] "logits_ptr" = some (Tile.scalar (logits, s.pids 0 * stride)) ∧
    st.regs .ptr [] "loss_ptr" = some (Tile.scalar (loss, s.pids 0)) ∧
    st.regs .ptr [] "logsumexp_ptr" = some (Tile.scalar (lse, s.pids 0)) ∧
    (∃ vm, st.regs .bool [B] "mask" = some vm) ∧
    st.regs .int [] "label_idx" = some (Tile.scalar (s.readMemValue .int labels.cast (s.pids 0))) ∧
    (∃ vl, st.regs .real [B] "logits" = some vl)
  -- if DO_LOGIT_SCALING:
  refine stepFull_ifThen_join_pure (b := scale) (Post := PostLog)
    (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) ?_ ?_ ?_
  · intro _
    refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun vl => ?_
    exact stepFull_nil ⟨by simp, by simp [Tile.scalar, -Tile.scalar_eta],
      by simp [Tile.scalar, -Tile.scalar_eta], by simp [Tile.scalar, -Tile.scalar_eta],
      by simp, by simp [Tile.scalar, -Tile.scalar_eta], ⟨vl, by simp⟩⟩
  · intro _
    exact ⟨by simp, by simp [Tile.scalar, -Tile.scalar_eta],
      by simp [Tile.scalar, -Tile.scalar_eta], by simp [Tile.scalar, -Tile.scalar_eta],
      by simp, by simp [Tile.scalar, -Tile.scalar_eta], ⟨vlog0, by simp⟩⟩
  · intro st1 ⟨hmem1, hLp, hLossP, hLseP, ⟨vm1, hMask⟩, hLbl, vl1, hLog1⟩
    -- if DO_SOFTCAPPING:
    refine stepFull_ifThen_join_pure (b := cap) (Post := PostLog)
      (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) ?_ ?_ ?_
    · intro _
      refine stepFull_assign_opaque (by simp [hLog1]) (fun _ => by simp [Op.SafeAt]) fun vl2 => ?_
      exact stepFull_nil ⟨by simpa using hmem1, by simpa using hLp, by simpa using hLossP,
        by simpa using hLseP, ⟨vm1, by simpa using hMask⟩, by simpa using hLbl, ⟨vl2, by simp⟩⟩
    · intro _
      exact ⟨hmem1, hLp, hLossP, hLseP, ⟨vm1, hMask⟩, hLbl, ⟨vl1, hLog1⟩⟩
    · intro st2 ⟨hmem2, hLp2, hLossP2, hLseP2, ⟨vm2, hMask2⟩, hLbl2, vl2, hLog2⟩
      -- logits = tl.where(mask, logits.to(tl.float32), -inf)
      refine stepFull_assign_opaque (by simp [evalOp, hMask2, hLog2]) (fun _ => by simp [Op.SafeAt]) fun vl3 => ?_
      -- c = tl.max(logits, 0)
      refine stepFull_assign_opaque (evalOp_reduceMax_1d_zero hB _ _ (by simp; rfl))
        (fun _ => by simp [Op.SafeAt]) fun _ => ?_
      -- logsumexp = c + tl.log(tl.sum(tl.exp(logits - c), 0))
      refine stepFull_assign_opaque (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) fun vlse => ?_
      -- if label_idx != -100:
      let PostLoss (st : BlockState) : Prop :=
        st.mem = s.mem ∧
        st.regs .ptr [] "loss_ptr" = some (Tile.scalar (loss, s.pids 0)) ∧
        st.regs .ptr [] "logsumexp_ptr" = some (Tile.scalar (lse, s.pids 0)) ∧
        st.regs .real [] "logsumexp" = some vlse ∧
        (∃ vloss, st.regs .real [] "loss" = some vloss)
      refine stepFull_ifThenElse_join_pure
        (b := decide (s.readMemValue .int labels.cast (s.pids 0) ≠ -100))
        (Post := PostLoss)
        (by simp [evalOp, hLbl2, Tile.cop, ComparableDType.ne, Broadcast.leftIndex,
          Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta])
        (fun _ => by simp [Op.SafeAt]) ?_ ?_ ?_
      · intro hNe
        have hNe' : s.readMemValue .int labels.cast (s.pids 0) ≠ -100 := of_decide_eq_true hNe
        refine stepFull_assign_load (by simp [evalOp, hLp2, hLbl2]) ?_ ?_ fun vx0 => ?_
        · simp [Op.SafeAt, MaskOpt.Active, evalOp, hLp2, hLbl2, Broadcast.leftIndex,
            Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
          exact hBoundsTarget hNe'
        · exact readsOnly_load_ptr_none (fun _ => by simp [Op.SafeAt])
            fun vAddr hvAddr _ => by
              simp [evalOp, hLp2, hLbl2, Broadcast.leftIndex, Broadcast.rightIndex,
                Tile.scalar, -Tile.scalar_eta] at hvAddr
              subst hvAddr
              exact Or.inr ⟨rfl, hNe', rfl⟩
        let PostX (st : BlockState) : Prop :=
          st.mem = s.mem ∧
          st.regs .ptr [] "loss_ptr" = some (Tile.scalar (loss, s.pids 0)) ∧
          st.regs .ptr [] "logsumexp_ptr" = some (Tile.scalar (lse, s.pids 0)) ∧
          st.regs .real [] "logsumexp" = some vlse ∧
          (∃ vx, st.regs .real [] "x" = some vx)
        refine stepFull_ifThen_join_pure (b := scale) (Post := PostX)
          (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) ?_ ?_ ?_
        · intro _
          refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun vx1 => ?_
          exact stepFull_nil ⟨by simpa using hmem2, by simpa using hLossP2, by simpa using hLseP2,
            by simp, ⟨vx1, by simp⟩⟩
        · intro _
          exact ⟨by simpa using hmem2, by simpa using hLossP2, by simpa using hLseP2, by simp, ⟨vx0, by simp⟩⟩
        · intro st3 ⟨hmem3, hLossP3, hLseP3, hLse3, vx1, hX1⟩
          refine stepFull_ifThen_join_pure (b := cap) (Post := PostX)
            (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) ?_ ?_ ?_
          · intro _
            refine stepFull_assign_opaque (by simp [hX1]) (fun _ => by simp [Op.SafeAt]) fun vx2 => ?_
            exact stepFull_nil ⟨by simpa using hmem3, by simpa using hLossP3, by simpa using hLseP3,
              by simpa using hLse3, ⟨vx2, by simp⟩⟩
          · intro _
            exact ⟨hmem3, hLossP3, hLseP3, hLse3, ⟨vx1, hX1⟩⟩
          · intro st4 ⟨hmem4, hLossP4, hLseP4, hLse4, vx2, hX2⟩
            refine stepFull_assign_opaque (by simp [hLse4, hX2]) (fun _ => by simp [Op.SafeAt]) fun vloss => ?_
            exact stepFull_nil ⟨by simpa using hmem4, by simpa using hLossP4, by simpa using hLseP4,
              by simpa using hLse4, ⟨vloss, by simp⟩⟩
      · intro _
        refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun vloss => ?_
        exact stepFull_nil ⟨by simpa using hmem2, by simpa using hLossP2, by simpa using hLseP2,
          by simp, ⟨vloss, by simp⟩⟩
      · intro st5 ⟨hmem5, hLossP5, hLseP5, hLse5, vloss5, hLoss5⟩
        refine stepFull_weaken_W
          (W₁ := fun r o => (r, o) = (lse, s.pids 0) ∨ ((r, o) = (loss, s.pids 0) ∨ False))
          ?_ (fun r o h => h.elim Or.inl (fun h2 => Or.inr (Or.inl h2)))
        -- tl.store(logsumexp_ptr, logsumexp)
        refine stepFull_store_ptr_none (W₁ := fun r o => (r, o) = (lse, s.pids 0))
          (W₂ := fun r o => (r, o) = (loss, s.pids 0) ∨ False)
          (by simp [stepStmt, hLseP5, hLse5, Tile.scalar, -Tile.scalar_eta]; rfl) ?_
          (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt]) ?_ ?_
        · simp [Stmt.TraceSafe, Op.SafeAt, MemAccess.SafeAt, MaskOpt.SafeAt, MaskOpt.Active,
            hLseP5, Tile.scalar, -Tile.scalar_eta]
          exact hBoundsLse
        · intro vAddr hvAddr r o hEq
          simp [hLseP5, Tile.scalar, -Tile.scalar_eta] at hvAddr
          subst hvAddr
          exact ⟨PUnit.unit, hEq.symm⟩
        -- tl.store(loss_ptr, loss)
        refine stepFull_store_ptr_none (W₁ := fun r o => (r, o) = (loss, s.pids 0))
          (W₂ := fun _ _ => False)
          (by simp [stepStmt, hLossP5, hLoss5, Tile.scalar, -Tile.scalar_eta]; rfl) ?_
          (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt]) ?_ ?_
        · simp [Stmt.TraceSafe, Op.SafeAt, MemAccess.SafeAt, MaskOpt.SafeAt, MaskOpt.Active,
            hLossP5, Tile.scalar, -Tile.scalar_eta]
          exact hBoundsLoss
        · intro vAddr hvAddr r o hEq
          simp [hLossP5, Tile.scalar, -Tile.scalar_eta] at hvAddr
          subst hvAddr
          exact ⟨PUnit.unit, hEq.symm⟩
        · refine stepFull_nil fun r o hnot => ?_
          have hneLoss : ¬ (r = loss ∧ o = s.pids 0) := fun ⟨hr, ho⟩ => hnot (Or.inr (Prod.ext hr ho))
          have hneLse : ¬ (r = lse ∧ o = s.pids 0) := fun ⟨hr, ho⟩ => hnot (Or.inl (Prod.ext hr ho))
          rw [writeMem_mem_other _ _ _ _ _ _ hneLoss,
              writeMem_mem_other _ _ _ _ _ _ hneLse]
          exact congrFun (congrFun hmem5 r) o

/-- Row 10 (`fast_ce_loss`): explicit per-program write frames for `forwardKernel` over
`grid1D rows` (all `cap`/`scale` combinations). -/
noncomputable def fast_ce_loss_fwd_frames (cap scale : Bool)
    (logits loss lse : RegionName) (labels : Region .int)
    (rows vocab stride B : Nat) (softcap logitScale : ℝ)
    (hB : 0 < B) (s : BlockState) :
    Kernel.GridFrames
      (VeriTile.Bench.Repairs.FastCeLoss.TypedSource.forwardKernel cap scale
        logits loss lse labels vocab stride B softcap logitScale).toAlgKernel
      (grid1D rows) s :=
  mkGridFrames (fun i => fastCeFwdFootprint loss lse (pid0 i).val) fun i => by
    let lbl := s.readMemValue .int labels.cast (pid0 i).val
    let bounds : RegionBounds := fun _ => rows * stride + B + rows + lbl.toNat + 1
    have hrow := (pid0 i).isLt
    obtain ⟨F, hEx, hPres, _⟩ := (fast_ce_loss_fwd_step cap scale logits loss lse labels
      vocab stride B softcap logitScale bounds hB (s.withGridIndex i)
      (by rw [withGridIndex_pids_zero]; dsimp only [bounds]; omega)
      (fun col _ => by
        rw [withGridIndex_pids_zero]; dsimp only [bounds]
        have := Nat.mul_le_mul_right stride (Nat.le_of_lt hrow)
        have := col.isLt; omega)
      (by
        dsimp only; rw [withGridIndex_pids_zero]; intro _
        dsimp only [bounds, lbl]
        have := Nat.mul_le_mul_right stride (Nat.le_of_lt hrow)
        have hEq : (s.withGridIndex i).readMemValue .int labels.cast (pid0 i).val =
            s.readMemValue .int labels.cast (pid0 i).val := rfl
        rw [hEq]; omega)
      (by rw [withGridIndex_pids_zero]; dsimp only [bounds]; omega)
      (by rw [withGridIndex_pids_zero]; dsimp only [bounds]; omega)).1
    rw [withGridIndex_pids_zero] at hPres
    exact ⟨F, hEx, fun r o hnot => (hPres r o hnot).trans rfl⟩

/-- Row 10 (`fast_ce_loss`): distinct row programs in `forwardKernel` have disjoint write
footprints whenever `loss ≠ lse`. -/
theorem fast_ce_loss_fwd_writes_disjoint (cap scale : Bool)
    (logits loss lse : RegionName) (labels : Region .int)
    (rows vocab stride B : Nat) (softcap logitScale : ℝ)
    (hB : 0 < B) (hReg : loss ≠ lse) (s : BlockState) :
    Kernel.GridWritesDisjoint
      (fast_ce_loss_fwd_frames cap scale logits loss lse labels rows vocab stride B softcap logitScale hB s) :=
  fastCeFwdFootprint_disjoint loss lse hReg

/-- Row 10 (`fast_ce_loss`): purely structural whole-grid verification of
`FastCeLoss.TypedSource.forwardKernel` over `grid1D rows` for all `cap`/`scale` modes,
including per-program read-domain locality on `fastCeFwdReadDom`. -/
theorem fast_ce_loss_fwd_structural (cap scale : Bool)
    (logits loss lse : RegionName) (labels : Region .int)
    (rows vocab stride B : Nat) (softcap logitScale : ℝ)
    (bounds : RegionBounds) (hB : 0 < B) (hReg : loss ≠ lse) (s : BlockState)
    (hBoundsLabels : rows ≤ bounds labels.cast)
    (hBoundsLogits : ∀ row (col : Fin B), row < rows → col.val < vocab →
      row * stride + col.val < bounds logits)
    (hBoundsTarget : ∀ row, row < rows →
      let lbl := s.readMemValue .int labels.cast row
      lbl ≠ -100 → row * stride + lbl.toNat < bounds logits)
    (hBoundsLse : rows ≤ bounds lse)
    (hBoundsLoss : rows ≤ bounds loss) :
    GridStructural
      (VeriTile.Bench.Repairs.FastCeLoss.TypedSource.forwardKernel cap scale
        logits loss lse labels vocab stride B softcap logitScale)
      (grid1D rows) (fun i => fastCeFwdFootprint loss lse (pid0 i).val)
      (fun i => fastCeFwdReadDom logits labels vocab stride B s (pid0 i).val)
      bounds s :=
  mkGridStructural
    (fast_ce_loss_fwd_toAlgorithm_ok cap scale logits loss lse labels vocab stride B softcap logitScale)
    (fastCeFwdFootprint_disjoint loss lse hReg)
    (fun s' _ m =>
      let f := fast_ce_loss_fwd_frames cap scale logits loss lse labels rows vocab stride B softcap logitScale hB s' m
      ⟨f.final, f.h_exec, fun r o h => (f.h_writeWithin r o h).symm⟩)
    fun i => by
      have h := fast_ce_loss_fwd_step cap scale logits loss lse labels
        vocab stride B softcap logitScale bounds hB (s.withGridIndex i)
        (by rw [withGridIndex_pids_zero]; exact Nat.lt_of_lt_of_le (pid0 i).isLt hBoundsLabels)
        (fun col hc => by rw [withGridIndex_pids_zero]; exact hBoundsLogits _ col (pid0 i).isLt hc)
        (by
          dsimp only; rw [withGridIndex_pids_zero]
          exact hBoundsTarget (pid0 i).val (pid0 i).isLt)
        (by rw [withGridIndex_pids_zero]; exact Nat.lt_of_lt_of_le (pid0 i).isLt hBoundsLse)
        (by rw [withGridIndex_pids_zero]; exact Nat.lt_of_lt_of_le (pid0 i).isLt hBoundsLoss)
      simpa [fastCeFwdReadDom, withGridIndex_pids_zero] using h

private theorem fast_ce_loss_chunked_toAlgorithm_ok (cap scale : Bool)
    (logits loss lse : RegionName) (labels : Region .int)
    (vocab nChunks stride B : Nat) (softcap logitScale : ℝ) :
    (VeriTile.Bench.Repairs.FastCeLoss.TypedSource.chunkedKernel cap scale
      logits loss lse labels vocab nChunks stride B softcap logitScale).toAlgorithm? =
      Except.ok (VeriTile.Bench.Repairs.FastCeLoss.TypedSource.chunkedKernel cap scale
        logits loss lse labels vocab nChunks stride B softcap logitScale).toAlgKernel := by
  simp [VeriTile.Bench.Repairs.FastCeLoss.TypedSource.chunkedKernel]

set_option maxHeartbeats 1200000 in
private theorem fast_ce_loss_chunked_step (cap scale : Bool)
    (logits loss lse : RegionName) (labels : Region .int)
    (vocab nChunks stride B : Nat) (softcap logitScale : ℝ) (bounds : RegionBounds)
    (hB : 0 < B) (s : BlockState)
    (hBoundsLabels : s.pids 0 < bounds labels.cast)
    (hBoundsLogits : ∀ col, col < vocab → s.pids 0 * stride + col < bounds logits)
    (hBoundsTarget : s.pids 1 = 0 →
      let lbl := s.readMemValue .int labels.cast (s.pids 0)
      lbl ≠ -100 → s.pids 0 * stride + lbl.toNat < bounds logits)
    (hBoundsLse : s.pids 0 * nChunks + s.pids 1 < bounds lse)
    (hBoundsLoss : s.pids 1 = 0 → s.pids 0 < bounds loss) :
    StepFull (fastCeChunkedReadDom logits labels vocab stride B s (s.pids 0) (s.pids 1)) bounds
      (VeriTile.Bench.Repairs.FastCeLoss.TypedSource.chunkedKernel cap scale
        logits loss lse labels vocab nChunks stride B softcap logitScale).toAlgKernel.body s
      (fun F => ∀ r o, ¬ fastCeChunkedFootprint loss lse nChunks (s.pids 0) (s.pids 1) (r, o) →
        F.mem r o = s.mem r o)
      (fun r o => fastCeChunkedFootprint loss lse nChunks (s.pids 0) (s.pids 1) (r, o)) := by
  simp only [VeriTile.Bench.Repairs.FastCeLoss.TypedSource.chunkedKernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeDType.eraseDType, Except.bind, bind]
  -- row_idx, chunk_idx, logits_ptr, loss_ptr, logsumexp_ptr, labels_ptr, col_offsets, mask
  refine stepFull_assign_pure (by simp [evalOp, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.bop, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.bop, NumericDType.add, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.bop, NumericDType.add, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, Tile.vec]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  -- label_idx = tl.load(labels_ptr).to(tl.int64)
  refine stepFull_assign_pure_gen (v := Tile.scalar (s.readMemValue .int labels.cast (s.pids 0)))
    (by simp [evalOp, Tile.scalar, -Tile.scalar_eta]) ?_ ?_ ?_
  · simp [Op.SafeAt, MaskOpt.Active]
    exact hBoundsLabels
  · exact readsOnly_load_ptr_none (fun _ => by simp [Op.SafeAt]) fun vAddr hvAddr _ => by
      simp [-Tile.scalar_eta] at hvAddr
      subst hvAddr
      exact Or.inl (Or.inl ⟨rfl, rfl⟩)
  -- logits = tl.load(logits_ptr + col_offsets, mask=mask, other=-inf)
  refine stepFull_assign_load (by simp [evalOp]) ?_ ?_ fun vlog0 => ?_
  · simp [Op.SafeAt, MaskOpt.Active, evalOp, Broadcast.leftIndex, Broadcast.rightIndex,
      Tile.scalar, -Tile.scalar_eta]
    intro i hlt
    exact hBoundsLogits _ (int_natCast_mul_add_lt hlt)
  · exact readsOnly_load_ptr_maskOther
      (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt])
      fun vAddr vm hvAddr hvm i hact => by
        simp [evalOp, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta] at hvAddr hvm
        subst hvAddr; subst hvm
        simp only [decide_eq_true_eq] at hact
        exact Or.inl (Or.inr ⟨rfl, i.1, int_natCast_mul_add_lt hact, rfl⟩)
  let PostLog (st : BlockState) : Prop :=
    st.mem = s.mem ∧
    st.regs .int [] "chunk_idx" = some (Tile.scalar (s.pids 1 : Int)) ∧
    st.regs .ptr [] "logits_ptr" = some (Tile.scalar (logits, s.pids 0 * stride)) ∧
    st.regs .ptr [] "loss_ptr" = some (Tile.scalar (loss, s.pids 0)) ∧
    st.regs .ptr [] "logsumexp_ptr" = some (Tile.scalar (lse, s.pids 0 * nChunks + s.pids 1)) ∧
    (∃ vm, st.regs .bool [B] "mask" = some vm) ∧
    st.regs .int [] "label_idx" = some (Tile.scalar (s.readMemValue .int labels.cast (s.pids 0))) ∧
    (∃ vl, st.regs .real [B] "logits" = some vl)
  refine stepFull_ifThen_join_pure (b := scale) (Post := PostLog)
    (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) ?_ ?_ ?_
  · intro _
    refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun vl => ?_
    exact stepFull_nil ⟨by simp, by simp [Tile.scalar, -Tile.scalar_eta],
      by simp [Tile.scalar, -Tile.scalar_eta], by simp [Tile.scalar, -Tile.scalar_eta],
      by simp [Tile.scalar, -Tile.scalar_eta], by simp, by simp [Tile.scalar, -Tile.scalar_eta],
      ⟨vl, by simp⟩⟩
  · intro _
    exact ⟨by simp, by simp [Tile.scalar, -Tile.scalar_eta],
      by simp [Tile.scalar, -Tile.scalar_eta], by simp [Tile.scalar, -Tile.scalar_eta],
      by simp [Tile.scalar, -Tile.scalar_eta], by simp, by simp [Tile.scalar, -Tile.scalar_eta],
      ⟨vlog0, by simp⟩⟩
  · intro st1 ⟨hmem1, hCk1, hLp1, hLossP1, hLseP1, ⟨vm1, hMask1⟩, hLbl1, vl1, hLog1⟩
    refine stepFull_ifThen_join_pure (b := cap) (Post := PostLog)
      (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) ?_ ?_ ?_
    · intro _
      refine stepFull_assign_opaque (by simp [hLog1]) (fun _ => by simp [Op.SafeAt]) fun vl2 => ?_
      exact stepFull_nil ⟨by simpa using hmem1, by simpa using hCk1, by simpa using hLp1,
        by simpa using hLossP1, by simpa using hLseP1, ⟨vm1, by simpa using hMask1⟩, by simpa using hLbl1,
        ⟨vl2, by simp⟩⟩
    · intro _
      exact ⟨hmem1, hCk1, hLp1, hLossP1, hLseP1, ⟨vm1, hMask1⟩, hLbl1, ⟨vl1, hLog1⟩⟩
    · intro st2 ⟨hmem2, hCk2, hLp2, hLossP2, hLseP2, ⟨vm2, hMask2⟩, hLbl2, vl2, hLog2⟩
      refine stepFull_assign_opaque (by simp [evalOp, hMask2, hLog2]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
      refine stepFull_assign_opaque (evalOp_reduceMax_1d_zero hB _ _ (by simp; rfl))
        (fun _ => by simp [Op.SafeAt]) fun _ => ?_
      refine stepFull_assign_opaque (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) fun vlse => ?_
      -- if chunk_idx == 0:
      let PostChunk (st : BlockState) : Prop :=
        (∀ r o, ¬ fastCeChunkedFootprint loss lse nChunks (s.pids 0) (s.pids 1) (r, o) →
          st.mem r o = s.mem r o) ∧
        st.regs .ptr [] "logsumexp_ptr" = some (Tile.scalar (lse, s.pids 0 * nChunks + s.pids 1)) ∧
        st.regs .real [] "logsumexp" = some vlse
      refine stepFull_weaken_W
        (W₁ := fun r o => (s.pids 1 = 0 ∧ (r, o) = (loss, s.pids 0)) ∨
          ((r, o) = (lse, s.pids 0 * nChunks + s.pids 1) ∨ False))
        ?_ (fun r o h => h.elim (fun h1 => Or.inr (Or.inl h1)) Or.inl)
      refine stepFull_ifThen_join
        (W_br := fun r o => s.pids 1 = 0 ∧ (r, o) = (loss, s.pids 0))
        (W_rest := fun r o => (r, o) = (lse, s.pids 0 * nChunks + s.pids 1) ∨ False)
        (b := decide ((s.pids 1 : Int) = 0)) (Post := PostChunk)
        (by simp [evalOp, hCk2, Tile.cop, ComparableDType.eq, Broadcast.leftIndex,
          Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta])
        (fun _ => by simp [Op.SafeAt]) ?_ ?_ ?_
      · intro hCk0
        have hCkZero : s.pids 1 = 0 := Int.ofNat.inj (of_decide_eq_true hCk0)
        let PostInner (st : BlockState) : Prop :=
          st.mem = s.mem ∧
          st.regs .ptr [] "loss_ptr" = some (Tile.scalar (loss, s.pids 0)) ∧
          st.regs .ptr [] "logsumexp_ptr" = some (Tile.scalar (lse, s.pids 0 * nChunks + s.pids 1)) ∧
          st.regs .real [] "logsumexp" = some vlse ∧
          (∃ vloss, st.regs .real [] "loss" = some vloss)
        refine stepFull_ifThenElse_join_pure
          (b := decide (s.readMemValue .int labels.cast (s.pids 0) ≠ -100)) (Post := PostInner)
          (by simp [evalOp, hLbl2, Tile.cop, ComparableDType.ne, Broadcast.leftIndex,
            Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta])
          (fun _ => by simp [Op.SafeAt]) ?_ ?_ ?_
        · intro hNe
          have hNe' : s.readMemValue .int labels.cast (s.pids 0) ≠ -100 := of_decide_eq_true hNe
          refine stepFull_assign_load (by simp [evalOp, hLp2, hLbl2]) ?_ ?_ fun _ => ?_
          · simp [Op.SafeAt, MaskOpt.Active, evalOp, hLp2, hLbl2, Broadcast.leftIndex,
              Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
            exact hBoundsTarget hCkZero hNe'
          · exact readsOnly_load_ptr_none (fun _ => by simp [Op.SafeAt])
              fun vAddr hvAddr _ => by
                simp [evalOp, hLp2, hLbl2, Broadcast.leftIndex, Broadcast.rightIndex,
                  Tile.scalar, -Tile.scalar_eta] at hvAddr
                subst hvAddr
                exact Or.inr ⟨rfl, hCkZero, hNe', rfl⟩
          refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun vx0 => ?_
          let PostX (st : BlockState) : Prop :=
            st.mem = s.mem ∧
            st.regs .ptr [] "loss_ptr" = some (Tile.scalar (loss, s.pids 0)) ∧
            st.regs .ptr [] "logsumexp_ptr" = some (Tile.scalar (lse, s.pids 0 * nChunks + s.pids 1)) ∧
            st.regs .real [] "logsumexp" = some vlse ∧
            (∃ vx, st.regs .real [] "x" = some vx)
          refine stepFull_ifThen_join_pure (b := scale) (Post := PostX)
            (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) ?_ ?_ ?_
          · intro _
            refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun vx1 => ?_
            exact stepFull_nil ⟨by simpa using hmem2, by simpa using hLossP2, by simpa using hLseP2,
              by simp, ⟨vx1, by simp⟩⟩
          · intro _
            exact ⟨by simpa using hmem2, by simpa using hLossP2, by simpa using hLseP2, by simp, ⟨vx0, by simp⟩⟩
          · intro st3 ⟨hmem3, hLossP3, hLseP3, hLse3, vx1, hX1⟩
            refine stepFull_ifThen_join_pure (b := cap) (Post := PostX)
              (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) ?_ ?_ ?_
            · intro _
              refine stepFull_assign_opaque (by simp [hX1]) (fun _ => by simp [Op.SafeAt]) fun vx2 => ?_
              exact stepFull_nil ⟨by simpa using hmem3, by simpa using hLossP3, by simpa using hLseP3,
                by simpa using hLse3, ⟨vx2, by simp⟩⟩
            · intro _
              exact ⟨hmem3, hLossP3, hLseP3, hLse3, ⟨vx1, hX1⟩⟩
            · intro st4 ⟨hmem4, hLossP4, hLseP4, hLse4, vx2, hX2⟩
              refine stepFull_assign_opaque (by simp [hX2]) (fun _ => by simp [Op.SafeAt]) fun vloss => ?_
              exact stepFull_nil ⟨by simpa using hmem4, by simpa using hLossP4, by simpa using hLseP4,
                by simpa using hLse4, ⟨vloss, by simp⟩⟩
        · intro _
          refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun vloss => ?_
          exact stepFull_nil ⟨by simpa using hmem2, by simpa using hLossP2, by simpa using hLseP2,
            by simp, ⟨vloss, by simp⟩⟩
        · intro st5 ⟨hmem5, hLossP5, hLseP5, hLse5, vloss5, hLoss5⟩
          refine stepFull_weaken_W
            (W₁ := fun r o => (s.pids 1 = 0 ∧ (r, o) = (loss, s.pids 0)) ∨ False)
            ?_ (fun r o h => Or.inl h)
          refine stepFull_store_ptr_none
            (W₁ := fun r o => s.pids 1 = 0 ∧ (r, o) = (loss, s.pids 0))
            (W₂ := fun _ _ => False)
            (by simp [stepStmt, hLossP5, hLoss5, Tile.scalar, -Tile.scalar_eta]; rfl) ?_
            (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt]) ?_ ?_
          · simp [Stmt.TraceSafe, Op.SafeAt, MemAccess.SafeAt, MaskOpt.SafeAt, MaskOpt.Active,
              hLossP5, Tile.scalar, -Tile.scalar_eta]
            exact hBoundsLoss hCkZero
          · intro vAddr hvAddr r o ⟨_, hEq⟩
            simp [hLossP5, Tile.scalar, -Tile.scalar_eta] at hvAddr
            subst hvAddr
            exact ⟨PUnit.unit, hEq.symm⟩
          · refine stepFull_nil ⟨fun r o hnot => ?_, by simpa using hLseP5, by simpa using hLse5⟩
            have hne : ¬ (r = loss ∧ o = s.pids 0) := fun ⟨hr, ho⟩ =>
              hnot (Or.inr ⟨hCkZero, Prod.ext hr ho⟩)
            rw [writeMem_mem_other _ _ _ _ _ _ hne]
            exact congrFun (congrFun hmem5 r) o
      · intro hCkF
        have hNeZero : s.pids 1 ≠ 0 := fun h => by simp [h] at hCkF
        exact ⟨⟨fun r o _ => by simp [hmem2], by simpa using hLseP2, by simp⟩,
          fun _ _ ⟨hc0, _⟩ => hNeZero hc0⟩
      · intro st6 ⟨hMem6, hLseP6, hLse6⟩
        refine stepFull_store_ptr_none (W₁ := fun r o => (r, o) = (lse, s.pids 0 * nChunks + s.pids 1))
          (by simp [stepStmt, hLseP6, hLse6, Tile.scalar, -Tile.scalar_eta]; rfl) ?_
          (fun _ => by simp [Op.SafeAt]) (fun _ => by simp [Op.SafeAt]) ?_ ?_
        · simp [Stmt.TraceSafe, Op.SafeAt, MemAccess.SafeAt, MaskOpt.SafeAt, MaskOpt.Active,
            hLseP6, Tile.scalar, -Tile.scalar_eta]
          exact hBoundsLse
        · intro vAddr hvAddr r o hEq
          simp [hLseP6, Tile.scalar, -Tile.scalar_eta] at hvAddr
          subst hvAddr
          exact ⟨PUnit.unit, hEq.symm⟩
        · refine stepFull_nil fun r o hnot => ?_
          have hne : ¬ (r = lse ∧ o = s.pids 0 * nChunks + s.pids 1) := fun ⟨hr, ho⟩ =>
            hnot (Or.inl (Prod.ext hr ho))
          rw [writeMem_mem_other _ _ _ _ _ _ hne]
          exact hMem6 r o hnot

/-- Row 10 (`fast_ce_loss`): explicit per-program write frames for `chunkedKernel` over
`grid2D rows nChunks` (all `cap`/`scale` modes). -/
noncomputable def fast_ce_loss_chunked_frames (cap scale : Bool)
    (logits loss lse : RegionName) (labels : Region .int)
    (rows vocab nChunks stride B : Nat) (softcap logitScale : ℝ)
    (hB : 0 < B) (s : BlockState) :
    Kernel.GridFrames
      (VeriTile.Bench.Repairs.FastCeLoss.TypedSource.chunkedKernel cap scale
        logits loss lse labels vocab nChunks stride B softcap logitScale).toAlgKernel
      (grid2D rows nChunks) s :=
  mkGridFrames (fun i => fastCeChunkedFootprint loss lse nChunks (pid2D0 i).val (pid2D1 i).val) fun i => by
    let lbl := s.readMemValue .int labels.cast (pid2D0 i).val
    let bounds : RegionBounds := fun _ =>
      rows * (stride + nChunks) + vocab + nChunks + rows + lbl.toNat + 1
    have h0 := (pid2D0 i).isLt
    have h1 := (pid2D1 i).isLt
    obtain ⟨F, hEx, hPres, _⟩ := (fast_ce_loss_chunked_step cap scale logits loss lse labels
      vocab nChunks stride B softcap logitScale bounds hB (s.withGridIndex i)
      (by rw [withGridIndex_pids2D_zero]; dsimp only [bounds]; omega)
      (fun col hc => by
        rw [withGridIndex_pids2D_zero]; dsimp only [bounds]
        have := Nat.mul_le_mul_right stride (Nat.le_of_lt h0)
        have : rows * stride ≤ rows * (stride + nChunks) := Nat.mul_le_mul_left rows (by omega)
        omega)
      (fun _ => by
        dsimp only; rw [withGridIndex_pids2D_zero]; intro _
        dsimp only [bounds, lbl]
        have := Nat.mul_le_mul_right stride (Nat.le_of_lt h0)
        have : rows * stride ≤ rows * (stride + nChunks) := Nat.mul_le_mul_left rows (by omega)
        have hEq : (s.withGridIndex i).readMemValue .int labels.cast (pid2D0 i).val =
            s.readMemValue .int labels.cast (pid2D0 i).val := rfl
        rw [hEq]; omega)
      (by
        rw [withGridIndex_pids2D_zero, withGridIndex_pids2D_one]; dsimp only [bounds]
        have := Nat.mul_le_mul_right nChunks (Nat.le_of_lt h0)
        have : rows * nChunks ≤ rows * (stride + nChunks) := Nat.mul_le_mul_left rows (by omega)
        omega)
      (fun _ => by rw [withGridIndex_pids2D_zero]; dsimp only [bounds]; omega)).1
    rw [withGridIndex_pids2D_zero, withGridIndex_pids2D_one] at hPres
    exact ⟨F, hEx, fun r o hnot => (hPres r o hnot).trans rfl⟩

/-- Row 10 (`fast_ce_loss`): distinct 2D programs in `chunkedKernel` have disjoint write
footprints whenever `loss ≠ lse`. -/
theorem fast_ce_loss_chunked_writes_disjoint (cap scale : Bool)
    (logits loss lse : RegionName) (labels : Region .int)
    (rows vocab nChunks stride B : Nat) (softcap logitScale : ℝ)
    (hB : 0 < B) (hReg : loss ≠ lse) (s : BlockState) :
    Kernel.GridWritesDisjoint
      (fast_ce_loss_chunked_frames cap scale logits loss lse labels rows vocab nChunks stride B softcap logitScale hB s) :=
  fastCeChunkedFootprint_disjoint loss lse hReg

/-- Row 10 (`fast_ce_loss`): purely structural whole-grid verification of
`FastCeLoss.TypedSource.chunkedKernel` over `grid2D rows nChunks` for all `cap`/`scale` modes,
including per-program read-domain locality on `fastCeChunkedReadDom`. -/
theorem fast_ce_loss_chunked_structural (cap scale : Bool)
    (logits loss lse : RegionName) (labels : Region .int)
    (rows vocab nChunks stride B : Nat) (softcap logitScale : ℝ)
    (bounds : RegionBounds) (hB : 0 < B) (hReg : loss ≠ lse) (s : BlockState)
    (hBoundsLabels : rows ≤ bounds labels.cast)
    (hBoundsLogits : ∀ row col, row < rows → col < vocab → row * stride + col < bounds logits)
    (hBoundsTarget : ∀ row, row < rows →
      let lbl := s.readMemValue .int labels.cast row
      lbl ≠ -100 → row * stride + lbl.toNat < bounds logits)
    (hBoundsLse : rows * nChunks ≤ bounds lse)
    (hBoundsLoss : rows ≤ bounds loss) :
    GridStructural
      (VeriTile.Bench.Repairs.FastCeLoss.TypedSource.chunkedKernel cap scale
        logits loss lse labels vocab nChunks stride B softcap logitScale)
      (grid2D rows nChunks)
      (fun i => fastCeChunkedFootprint loss lse nChunks (pid2D0 i).val (pid2D1 i).val)
      (fun i => fastCeChunkedReadDom logits labels vocab stride B s (pid2D0 i).val (pid2D1 i).val)
      bounds s :=
  mkGridStructural
    (fast_ce_loss_chunked_toAlgorithm_ok cap scale logits loss lse labels vocab nChunks stride B softcap logitScale)
    (fastCeChunkedFootprint_disjoint loss lse hReg)
    (fun s' _ m =>
      let f := fast_ce_loss_chunked_frames cap scale logits loss lse labels rows vocab nChunks stride B softcap logitScale hB s' m
      ⟨f.final, f.h_exec, fun r o h => (f.h_writeWithin r o h).symm⟩)
    fun i => by
      have h0 := (pid2D0 i).isLt
      have h1 := (pid2D1 i).isLt
      have hLseCell : (pid2D0 i).val * nChunks + (pid2D1 i).val < rows * nChunks := by
        have hmul : ((pid2D0 i).val + 1) * nChunks ≤ rows * nChunks := Nat.mul_le_mul_right nChunks h0
        rw [Nat.add_mul, Nat.one_mul] at hmul
        omega
      have h := fast_ce_loss_chunked_step cap scale logits loss lse labels
        vocab nChunks stride B softcap logitScale bounds hB (s.withGridIndex i)
        (by rw [withGridIndex_pids2D_zero]; exact Nat.lt_of_lt_of_le h0 hBoundsLabels)
        (fun col hc => by rw [withGridIndex_pids2D_zero]; exact hBoundsLogits _ col h0 hc)
        (fun _ => by dsimp only; rw [withGridIndex_pids2D_zero]; exact hBoundsTarget _ h0)
        (by rw [withGridIndex_pids2D_zero, withGridIndex_pids2D_one]; exact Nat.lt_of_lt_of_le hLseCell hBoundsLse)
        (fun _ => by rw [withGridIndex_pids2D_zero]; exact Nat.lt_of_lt_of_le h0 hBoundsLoss)
      simpa [fastCeChunkedReadDom, withGridIndex_pids2D_zero, withGridIndex_pids2D_one] using h

private theorem fast_ce_loss_bwd_toAlgorithm_ok (cap scale : Bool)
    (logits dloss lse : RegionName) (labels : Region .int)
    (vocab logitsStride dlossStride B : Nat) (softcap logitScale : ℝ) :
    (VeriTile.Bench.Repairs.FastCeLoss.TypedSource.backwardKernel cap scale
      logits dloss lse labels vocab logitsStride dlossStride B softcap logitScale).toAlgorithm? =
      Except.ok (VeriTile.Bench.Repairs.FastCeLoss.TypedSource.backwardKernel cap scale
        logits dloss lse labels vocab logitsStride dlossStride B softcap logitScale).toAlgKernel := by
  simp [VeriTile.Bench.Repairs.FastCeLoss.TypedSource.backwardKernel]

set_option maxHeartbeats 1200000 in
private theorem fast_ce_loss_bwd_step (cap scale : Bool)
    (logits dloss lse : RegionName) (labels : Region .int)
    (vocab logitsStride dlossStride B : Nat) (softcap logitScale : ℝ)
    (bounds : RegionBounds) (s : BlockState)
    (hBoundsLabels : s.pids 0 < bounds labels.cast)
    (hBoundsDloss : s.pids 0 * dlossStride < bounds dloss)
    (hBoundsLogits : ∀ col, col < vocab → s.pids 0 * logitsStride + col < bounds logits)
    (hBoundsLse : s.pids 0 < bounds lse) :
    StepFull
      (ceBwdReadDom labels.cast dloss logits lse 0 0 dlossStride 0 logitsStride 0 vocab B
        (s.pids 0) (s.pids 1))
      bounds
      (VeriTile.Bench.Repairs.FastCeLoss.TypedSource.backwardKernel cap scale
        logits dloss lse labels vocab logitsStride dlossStride B softcap logitScale).toAlgKernel.body s
      (fun F => ∀ r o, ¬ ceBwdFootprint logits 0 logitsStride vocab B (s.pids 0) (s.pids 1) (r, o) →
        F.mem r o = s.mem r o)
      (fun r o => ceBwdFootprint logits 0 logitsStride vocab B (s.pids 0) (s.pids 1) (r, o)) := by
  simp only [VeriTile.Bench.Repairs.FastCeLoss.TypedSource.backwardKernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeDType.eraseDType, Except.bind, bind]
  -- row_idx, block_idx, logits_ptr, dloss_ptr, col_offsets, mask, label_idx
  refine stepFull_assign_pure (by simp [evalOp, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.bop, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.bop, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.bop, NumericDType.add, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta, Tile.vec]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_pure (by simp [evalOp, Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) (fun _ => by simp [Op.SafeAt]) ?_
  refine stepFull_assign_load (by simp [evalOp]) ?_ ?_ fun vlbl => ?_
  · simp [Op.SafeAt, MaskOpt.Active, evalOp, -Tile.scalar_eta]
    exact hBoundsLabels
  · exact readsOnly_load_region_none (fun _ => by simp [Op.SafeAt]) fun vOff hvOff _ => by
      simp [evalOp, -Tile.scalar_eta] at hvOff
      subst hvOff
      exact Or.inl (Or.inl ⟨rfl, by simp⟩)
  let PostDloss (st : BlockState) : Prop :=
    st.mem = s.mem ∧
    st.regs .int [] "row_idx" = some (Tile.scalar (s.pids 0 : Int)) ∧
    st.regs .ptr [] "logits_ptr" = some (Tile.scalar (logits, s.pids 0 * logitsStride)) ∧
    st.regs .int [B] "col_offsets" = some ⟨fun i => (s.pids 1 : Int) * (B : Int) + (i.1.val : Int)⟩ ∧
    st.regs .bool [B] "mask" = some ⟨fun i => decide ((s.pids 1 : Int) * (B : Int) + (i.1.val : Int) < (vocab : Int))⟩ ∧
    st.regs .int [] "label_idx" = some vlbl ∧
    (∃ vd, st.regs .real [] "dloss" = some vd)
  refine stepFull_ifThenElse_join_pure (b := decide (vlbl.data PUnit.unit ≠ -100)) (Post := PostDloss)
    (by simp [evalOp, Tile.cop, ComparableDType.ne, Broadcast.leftIndex, Broadcast.rightIndex,
      Tile.scalar, -Tile.scalar_eta])
    (fun _ => by simp [Op.SafeAt]) ?_ ?_ ?_
  · intro _
    refine stepFull_assign_load (by simp [evalOp]) ?_ ?_ fun vd => ?_
    · simp [Op.SafeAt, MaskOpt.Active]
      exact hBoundsDloss
    · exact readsOnly_load_ptr_none (fun _ => by simp [Op.SafeAt]) fun vAddr hvAddr _ => by
        simp [-Tile.scalar_eta] at hvAddr
        subst hvAddr
        exact Or.inl (Or.inr ⟨rfl, by simp⟩)
    exact stepFull_nil ⟨by simp, by simp [Tile.scalar, -Tile.scalar_eta],
      by simp [Tile.scalar, -Tile.scalar_eta], by simp,
      by simp [Tile.ext_iff, decide_eq_decide], by simp, ⟨vd, by simp⟩⟩
  · intro _
    refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun vd => ?_
    exact stepFull_nil ⟨by simp, by simp [Tile.scalar, -Tile.scalar_eta],
      by simp [Tile.scalar, -Tile.scalar_eta], by simp,
      by simp [Tile.ext_iff, decide_eq_decide], by simp, ⟨vd, by simp⟩⟩
  · intro st1 ⟨hmem1, hRow1, hLp1, hCol1, hMask1, hLbl1, vd1, hDl1⟩
    -- x = tl.load(logits_ptr + col_offsets, mask=mask, other=-inf)
    refine stepFull_assign_load (by simp [evalOp, hLp1, hCol1, hMask1]) ?_ ?_ fun vx0 => ?_
    · simp [Op.SafeAt, MaskOpt.Active, evalOp, hLp1, hCol1, hMask1,
        Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
      intro i hlt
      exact hBoundsLogits _ (int_natCast_mul_add_lt hlt)
    · exact readsOnly_load_ptr_maskOther
        (fun _ => by simp [Op.SafeAt])
        (fun _ => by simp [Op.SafeAt])
        (fun _ => by simp [Op.SafeAt])
        fun vAddr vm hvAddr hvm i hact => by
          simp [evalOp, hLp1, hCol1, hMask1, Broadcast.leftIndex, Broadcast.rightIndex,
            Tile.scalar, -Tile.scalar_eta] at hvAddr hvm
          subst hvAddr; subst hvm
          simp only [decide_eq_true_eq] at hact
          exact Or.inr (Or.inr ⟨rfl, i.1, int_natCast_mul_add_lt hact, by simp⟩)
    let PostX (st : BlockState) : Prop :=
      st.mem = s.mem ∧
      st.regs .int [] "row_idx" = some (Tile.scalar (s.pids 0 : Int)) ∧
      st.regs .ptr [] "logits_ptr" = some (Tile.scalar (logits, s.pids 0 * logitsStride)) ∧
      st.regs .int [B] "col_offsets" = some ⟨fun i => (s.pids 1 : Int) * (B : Int) + (i.1.val : Int)⟩ ∧
      st.regs .bool [B] "mask" = some ⟨fun i => decide ((s.pids 1 : Int) * (B : Int) + (i.1.val : Int) < (vocab : Int))⟩ ∧
      st.regs .int [] "label_idx" = some vlbl ∧
      st.regs .real [] "dloss" = some vd1 ∧
      (∃ vx, st.regs .real [B] "x" = some vx)
    refine stepFull_ifThen_join_pure (b := scale) (Post := PostX)
      (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) ?_ ?_ ?_
    · intro _
      refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun vx1 => ?_
      exact stepFull_nil ⟨by simpa using hmem1, by simpa using hRow1, by simpa using hLp1,
        by simpa using hCol1, by simpa using hMask1, by simpa using hLbl1, by simpa using hDl1,
        ⟨vx1, by simp⟩⟩
    · intro _
      exact ⟨by simpa using hmem1, by simpa using hRow1, by simpa using hLp1, by simpa using hCol1,
        by simpa using hMask1, by simpa using hLbl1, by simpa using hDl1, ⟨vx0, by simp⟩⟩
    · intro st2 ⟨hmem2, hRow2, hLp2, hCol2, hMask2, hLbl2, hDl2, vx1, hX1⟩
      let PostCap (st : BlockState) : Prop :=
        st.mem = s.mem ∧
        st.regs .int [] "row_idx" = some (Tile.scalar (s.pids 0 : Int)) ∧
        st.regs .ptr [] "logits_ptr" = some (Tile.scalar (logits, s.pids 0 * logitsStride)) ∧
        st.regs .int [B] "col_offsets" = some ⟨fun i => (s.pids 1 : Int) * (B : Int) + (i.1.val : Int)⟩ ∧
        st.regs .bool [B] "mask" = some ⟨fun i => decide ((s.pids 1 : Int) * (B : Int) + (i.1.val : Int) < (vocab : Int))⟩ ∧
        st.regs .int [] "label_idx" = some vlbl ∧
        st.regs .real [] "dloss" = some vd1 ∧
        (∃ vx, st.regs .real [B] "x" = some vx) ∧
        (cap = Bool.true → ∃ vp, st.regs .real [B] "partial" = some vp)
      refine stepFull_ifThen_join_pure (b := cap) (Post := PostCap)
        (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) ?_ ?_ ?_
      · intro _
        refine stepFull_assign_opaque (by simp [hX1]) (fun _ => by simp [Op.SafeAt]) fun vp => ?_
        refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun vx2 => ?_
        exact stepFull_nil ⟨by simpa using hmem2, by simpa using hRow2, by simpa using hLp2,
          by simpa using hCol2, by simpa using hMask2, by simpa using hLbl2, by simpa using hDl2,
          ⟨vx2, by simp⟩, fun _ => ⟨vp, by simp⟩⟩
      · intro hCapF
        exact ⟨hmem2, hRow2, hLp2, hCol2, hMask2, hLbl2, hDl2, ⟨vx1, hX1⟩,
          fun h => by rw [hCapF] at h; cases h⟩
      · intro st3 ⟨hmem3, hRow3, hLp3, hCol3, hMask3, hLbl3, hDl3, ⟨vx2, hX2⟩, hPart⟩
        -- logsumexp = tl.load(logsumexp_ptr + row_idx)
        refine stepFull_assign_load (by simp [evalOp, hRow3]) ?_ ?_ fun _ => ?_
        · simp [Op.SafeAt, MaskOpt.Active, evalOp, hRow3, Tile.scalar, -Tile.scalar_eta]
          exact hBoundsLse
        · exact readsOnly_load_region_none (fun _ => by simp [Op.SafeAt])
            fun vOff hvOff _ => by
              simp [evalOp, hRow3, Tile.scalar, -Tile.scalar_eta] at hvOff
              subst hvOff
              exact Or.inr (Or.inl ⟨rfl, by simp⟩)
        -- y = exp, y = where
        refine stepFull_assign_opaque (by simp [hX2]) (fun _ => by simp [Op.SafeAt]) fun _ => ?_
        refine stepFull_assign_opaque (by simp [evalOp, hCol3, hLbl3]) (fun _ => by simp [Op.SafeAt]) fun vy0 => ?_
        let PostY (st : BlockState) : Prop :=
          st.mem = s.mem ∧
          st.regs .ptr [] "logits_ptr" = some (Tile.scalar (logits, s.pids 0 * logitsStride)) ∧
          st.regs .int [B] "col_offsets" = some ⟨fun i => (s.pids 1 : Int) * (B : Int) + (i.1.val : Int)⟩ ∧
          st.regs .bool [B] "mask" = some ⟨fun i => decide ((s.pids 1 : Int) * (B : Int) + (i.1.val : Int) < (vocab : Int))⟩ ∧
          st.regs .int [] "label_idx" = some vlbl ∧
          st.regs .real [] "dloss" = some vd1 ∧
          (∃ vy, st.regs .real [B] "y" = some vy) ∧
          (cap = Bool.true → ∃ vp, st.regs .real [B] "partial" = some vp)
        refine stepFull_ifThen_join_pure (b := scale) (Post := PostY)
          (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) ?_ ?_ ?_
        · intro _
          refine stepFull_assign_opaque (by simp) (fun _ => by simp [Op.SafeAt]) fun vy1 => ?_
          exact stepFull_nil ⟨by simpa using hmem3, by simpa using hLp3, by simpa using hCol3,
            by simpa using hMask3, by simpa using hLbl3, by simpa using hDl3, ⟨vy1, by simp⟩,
            fun h => by obtain ⟨vp, hvp⟩ := hPart h; exact ⟨vp, by simpa using hvp⟩⟩
        · intro _
          exact ⟨by simpa using hmem3, by simpa using hLp3, by simpa using hCol3, by simpa using hMask3,
            by simpa using hLbl3, by simpa using hDl3, ⟨vy0, by simp⟩,
            fun h => by obtain ⟨vp, hvp⟩ := hPart h; exact ⟨vp, by simpa using hvp⟩⟩
        · intro st4 ⟨hmem4, hLp4, hCol4, hMask4, hLbl4, hDl4, ⟨vy1, hY1⟩, hPart4⟩
          let PostY2 (st : BlockState) : Prop :=
            st.mem = s.mem ∧
            st.regs .ptr [] "logits_ptr" = some (Tile.scalar (logits, s.pids 0 * logitsStride)) ∧
            st.regs .int [B] "col_offsets" = some ⟨fun i => (s.pids 1 : Int) * (B : Int) + (i.1.val : Int)⟩ ∧
            st.regs .bool [B] "mask" = some ⟨fun i => decide ((s.pids 1 : Int) * (B : Int) + (i.1.val : Int) < (vocab : Int))⟩ ∧
            st.regs .int [] "label_idx" = some vlbl ∧
            st.regs .real [] "dloss" = some vd1 ∧
            (∃ vy, st.regs .real [B] "y" = some vy)
          refine stepFull_ifThen_join_pure (b := cap) (Post := PostY2)
            (by simp [evalOp]) (fun _ => by simp [Op.SafeAt]) ?_ ?_ ?_
          · intro hCapT
            obtain ⟨vp, hvp⟩ := hPart4 hCapT
            refine stepFull_assign_opaque (by simp [hY1, hvp]) (fun _ => by simp [Op.SafeAt]) fun vy2 => ?_
            exact stepFull_nil ⟨by simpa using hmem4, by simpa using hLp4, by simpa using hCol4,
              by simpa using hMask4, by simpa using hLbl4, by simpa using hDl4, ⟨vy2, by simp⟩⟩
          · intro _
            exact ⟨hmem4, hLp4, hCol4, hMask4, hLbl4, hDl4, ⟨vy1, hY1⟩⟩
          · intro st5 ⟨hmem5, hLp5, hCol5, hMask5, hLbl5, hDl5, vy2, hY2⟩
            -- tl.store(logits_ptr + col_offsets, tl.where(label_idx == -100, 0.0, dloss * y), mask=mask)
            refine stepFull_weaken_W
              (W₁ := fun r o => ceBwdFootprint logits 0 logitsStride vocab B (s.pids 0) (s.pids 1) (r, o) ∨ False)
              ?_ (fun r o h => Or.inl h)
            refine stepFull_store_ptr_mask
              (W₁ := fun r o => ceBwdFootprint logits 0 logitsStride vocab B (s.pids 0) (s.pids 1) (r, o))
              (W₂ := fun _ _ => False)
              (by simp [stepStmt, evalOp, hLp5, hCol5, hMask5, hLbl5, hDl5, hY2,
                Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]; rfl) ?_
              (fun _ => by simp [Op.SafeAt])
              (fun _ => by simp [Op.SafeAt])
              (fun _ => by simp [Op.SafeAt]) ?_ ?_
            · simp [Stmt.TraceSafe, Op.SafeAt, MemAccess.SafeAt, MaskOpt.SafeAt, MaskOpt.Active,
                evalOp, hLp5, hCol5, hMask5, Broadcast.leftIndex, Broadcast.rightIndex,
                Tile.scalar, -Tile.scalar_eta]
              intro i hlt
              exact hBoundsLogits _ (int_natCast_mul_add_lt hlt)
            · intro vAddr vm hvAddr hvm r o ⟨hr, j, hjlt, ho⟩
              simp [evalOp, hLp5, hCol5, hMask5, Broadcast.leftIndex, Broadcast.rightIndex,
                Tile.scalar, -Tile.scalar_eta] at hvAddr hvm
              subst hvAddr; subst hvm
              refine ⟨(j, PUnit.unit), ?_, ?_⟩
              · simp [decide_eq_true_eq]; omega
              · simp only [Prod.mk.injEq]; exact ⟨hr.symm, by omega⟩
            · refine stepFull_nil fun r o hnot => ?_
              apply (foldl_writeMemTyped_preserve (TileShape.allIndices [B])
                (fun i : TileIndex [B] => (s.pids 1 : Int) * (B : Int) + (i.1.val : Int) < (vocab : Int))
                .real logits
                (fun i => s.pids 0 * logitsStride + (s.pids 1 * B + i.1.val)) _ r o ?_ _).trans
                (congrFun (congrFun hmem5 r) o)
              intro i _ hlt ⟨hr, ho⟩
              dsimp only at ho
              exact hnot ⟨hr, i.1, int_natCast_mul_add_lt hlt, by omega⟩

/-- Row 10 (`fast_ce_loss`): explicit per-program write frames for in-place `backwardKernel`
over `grid2D rows nBlocks` (all `cap`/`scale` modes). -/
noncomputable def fast_ce_loss_bwd_frames (cap scale : Bool)
    (logits dloss lse : RegionName) (labels : Region .int)
    (rows nBlocks vocab logitsStride dlossStride B : Nat) (softcap logitScale : ℝ)
    (s : BlockState) :
    Kernel.GridFrames
      (VeriTile.Bench.Repairs.FastCeLoss.TypedSource.backwardKernel cap scale
        logits dloss lse labels vocab logitsStride dlossStride B softcap logitScale).toAlgKernel
      (grid2D rows nBlocks) s :=
  mkGridFrames (fun i => ceBwdFootprint logits 0 logitsStride vocab B (pid2D0 i).val (pid2D1 i).val) fun i => by
    let bounds : RegionBounds := fun _ =>
      rows * (logitsStride + dlossStride + 1) + vocab + 1
    have h0 := (pid2D0 i).isLt
    obtain ⟨F, hEx, hPres, _⟩ := (fast_ce_loss_bwd_step cap scale logits dloss lse labels
      vocab logitsStride dlossStride B softcap logitScale bounds (s.withGridIndex i)
      (by rw [withGridIndex_pids2D_zero]; dsimp only [bounds]; nlinarith)
      (by
        rw [withGridIndex_pids2D_zero]; dsimp only [bounds]
        have := Nat.mul_le_mul_right dlossStride (Nat.le_of_lt h0)
        have : rows * dlossStride ≤ rows * (logitsStride + dlossStride + 1) := Nat.mul_le_mul_left rows (by omega)
        omega)
      (fun col hc => by
        rw [withGridIndex_pids2D_zero]; dsimp only [bounds]
        have := Nat.mul_le_mul_right logitsStride (Nat.le_of_lt h0)
        have : rows * logitsStride ≤ rows * (logitsStride + dlossStride + 1) := Nat.mul_le_mul_left rows (by omega)
        omega)
      (by rw [withGridIndex_pids2D_zero]; dsimp only [bounds]; nlinarith)).1
    rw [withGridIndex_pids2D_zero, withGridIndex_pids2D_one] at hPres
    exact ⟨F, hEx, fun r o hnot => (hPres r o hnot).trans rfl⟩

/-- Row 10 (`fast_ce_loss`): distinct 2D programs in in-place `backwardKernel` have disjoint
write footprints whenever `vocab ≤ logitsStride`. -/
theorem fast_ce_loss_bwd_writes_disjoint (cap scale : Bool)
    (logits dloss lse : RegionName) (labels : Region .int)
    (rows nBlocks vocab logitsStride dlossStride B : Nat) (softcap logitScale : ℝ)
    (hStride : vocab ≤ logitsStride) (s : BlockState) :
    Kernel.GridWritesDisjoint
      (fast_ce_loss_bwd_frames cap scale logits dloss lse labels
        rows nBlocks vocab logitsStride dlossStride B softcap logitScale s) :=
  ceBwdFootprint_disjoint logits 0 logitsStride vocab B hStride

/-- Row 10 (`fast_ce_loss`): purely structural whole-grid verification of in-place
`FastCeLoss.TypedSource.backwardKernel` over `grid2D rows nBlocks` for all `cap`/`scale` modes,
including per-program read-domain locality on `ceBwdReadDom`. -/
theorem fast_ce_loss_bwd_structural (cap scale : Bool)
    (logits dloss lse : RegionName) (labels : Region .int)
    (rows nBlocks vocab logitsStride dlossStride B : Nat) (softcap logitScale : ℝ)
    (bounds : RegionBounds) (hStride : vocab ≤ logitsStride) (s : BlockState)
    (hBoundsLabels : rows ≤ bounds labels.cast)
    (hBoundsDloss : ∀ row, row < rows → row * dlossStride < bounds dloss)
    (hBoundsLogits : ∀ row col, row < rows → col < vocab → row * logitsStride + col < bounds logits)
    (hBoundsLse : rows ≤ bounds lse) :
    GridStructural
      (VeriTile.Bench.Repairs.FastCeLoss.TypedSource.backwardKernel cap scale
        logits dloss lse labels vocab logitsStride dlossStride B softcap logitScale)
      (grid2D rows nBlocks)
      (fun i => ceBwdFootprint logits 0 logitsStride vocab B (pid2D0 i).val (pid2D1 i).val)
      (fun i => ceBwdReadDom labels.cast dloss logits lse 0 0 dlossStride 0 logitsStride 0 vocab B
        (pid2D0 i).val (pid2D1 i).val)
      bounds s :=
  mkGridStructural
    (fast_ce_loss_bwd_toAlgorithm_ok cap scale logits dloss lse labels
      vocab logitsStride dlossStride B softcap logitScale)
    (ceBwdFootprint_disjoint logits 0 logitsStride vocab B hStride)
    (fun s' _ m =>
      let f := fast_ce_loss_bwd_frames cap scale logits dloss lse labels
        rows nBlocks vocab logitsStride dlossStride B softcap logitScale s' m
      ⟨f.final, f.h_exec, fun r o h => (f.h_writeWithin r o h).symm⟩)
    fun i => by
      have h0 := (pid2D0 i).isLt
      have h := fast_ce_loss_bwd_step cap scale logits dloss lse labels
        vocab logitsStride dlossStride B softcap logitScale bounds (s.withGridIndex i)
        (by rw [withGridIndex_pids2D_zero]; exact Nat.lt_of_lt_of_le h0 hBoundsLabels)
        (by rw [withGridIndex_pids2D_zero]; exact hBoundsDloss _ h0)
        (fun col hc => by rw [withGridIndex_pids2D_zero]; exact hBoundsLogits _ col h0 hc)
        (by rw [withGridIndex_pids2D_zero]; exact Nat.lt_of_lt_of_le h0 hBoundsLse)
      simpa [withGridIndex_pids2D_zero, withGridIndex_pids2D_one] using h

end Helpers

/-! ### Concrete zero-binder witness theorems -/

section ConcreteWitnesses

/-- Zero-initialized concrete `BlockState` used by zero-binder witnesses. -/
def witnessZeroState : BlockState :=
  { mem := fun _ _ => MemCell.real 0
    regs := fun _ _ _ => none
    pids := fun _ => 0 }

private def mkGrid1D {G : Nat} (p : Fin G) : GridIndex (grid1D G) :=
  fun ax =>
    have h : ax = ⟨0, Nat.lt_succ_self 0⟩ := Fin.ext (Nat.lt_one_iff.mp ax.isLt)
    h ▸ p

private def mkGrid2D {G0 G1 : Nat} (p0 : Fin G0) (p1 : Fin G1) : GridIndex (grid2D G0 G1) :=
  fun ax =>
    match ax with
    | ⟨0, _⟩ => p0
    | ⟨1, _⟩ => p1

/-- Concrete zero-binder witness for Row 2 (`rmsnorm_fused_llama`): 1D grid of 2 rows with
`N = 5`, `B = 4` (two-pass loop), verifying exact algorithm projection, ordinary whole-grid
launch existence, exterior tail cell `("Y", 10)` and input cell `("X", 3)` preservation,
per-program read-domain locality (mutating row 1's input `("X", 5)` and initial output `("Y", 0)`
leaves row 0's merged output `("Y", 0)` unchanged), and pairwise cross-program write disjointness. -/
theorem witness_rmsnorm_fused_llama :
    let ck := VeriTile.Bench.Repairs.RmsnormFusedLlama.kernel "X" "Y" "W" 5 4 (1 / 100000)
    let g := grid1D 2
    let s := witnessZeroState
    let s' := (s.writeMem "X" 5 7).writeMem "Y" 0 9
    ck.toAlgorithm? = Except.ok ck.toAlgKernel ∧
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary ck.toAlgKernel g s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary ck.toAlgKernel g s F →
      F.mem "Y" 10 = s.mem "Y" 10 ∧ F.mem "X" 3 = s.mem "X" 3) ∧
    (∀ F F', Kernel.GridLaunchedOrdinary ck.toAlgKernel g s F →
      Kernel.GridLaunchedOrdinary ck.toAlgKernel g s' F' →
      F.mem "Y" 0 = F'.mem "Y" 0) ∧
    Kernel.GridWritesDisjoint (rmsnorm_fused_llama_frames "X" "Y" "W" 2 5 4 (1 / 100000) (by decide) s) := by
  dsimp only
  let bounds : RegionBounds := fun _ => 64
  have hS := rmsnorm_fused_llama_structural "X" "Y" "W" 2 5 4 (1 / 100000) bounds (by decide)
    witnessZeroState
    (by dsimp only [bounds]; omega)
    (by dsimp only [bounds]; omega)
    (by dsimp only [bounds]; omega)
  refine ⟨hS.toAlgorithm_ok, hS.launch_exists, fun F hL => ⟨?_, ?_⟩, fun F F' hL hL' => ?_,
    rmsnorm_fused_llama_writes_disjoint "X" "Y" "W" 2 5 4 (1 / 100000) (by decide) witnessZeroState⟩
  · exact hS.frame_outside F hL "Y" 10 fun i ⟨_, c, hc, ho⟩ => by
      have hi := (pid0 i).isLt
      omega
  · exact hS.frame_outside F hL "X" 3 fun _ ⟨hr, _⟩ => absurd hr (by decide)
  · let i0 : GridIndex (grid1D 2) := mkGrid1D ⟨0, by decide⟩
    refine hS.merged_read_locality i0 F _ F' hL hL' ?_ "Y" 0 ⟨rfl, 0, by decide, rfl⟩
    refine ⟨fun {r o} hdom => ?_, rfl, rfl, rfl, rfl⟩
    rcases hdom with ⟨hr, c, hc, ho⟩ | ⟨hr, _⟩
    · have h1 : ¬ (r = "Y" ∧ o = 0) := fun ⟨h, _⟩ => absurd (hr.symm.trans h) (by decide)
      have h2 : ¬ (r = "X" ∧ o = 5) := fun ⟨_, h⟩ => by dsimp only [i0, pid0, mkGrid1D] at ho; omega
      rw [writeMem_mem_other _ _ _ _ _ _ h1, writeMem_mem_other _ _ _ _ _ _ h2]
    · have h1 : ¬ (r = "Y" ∧ o = 0) := fun ⟨h, _⟩ => absurd (hr.symm.trans h) (by decide)
      have h2 : ¬ (r = "X" ∧ o = 5) := fun ⟨h, _⟩ => absurd (hr.symm.trans h) (by decide)
      rw [writeMem_mem_other _ _ _ _ _ _ h1, writeMem_mem_other _ _ _ _ _ _ h2]

/-- Concrete zero-binder witness for Row 3 (`rmsnorm_implementation`): 2D grid `grid2D 2 2`
(`batches = 2`, `rows = 2`, `N = 3`, `B = 4`, contiguous strides `sxb = sob = 6`,
`sxm = som = 3`, `sxk = sw = sok = 1`), verifying exact algorithm projection, ordinary launch
existence, exterior cell `("O", 12)` and input cell `("X", 1)` preservation, and 2D
cross-program write disjointness. -/
theorem witness_rmsnorm_implementation_2d :
    let ck := VeriTile.Bench.Repairs.RmsnormImplementation.kernel
      "X" "W" "O" 6 3 1 1 6 3 1 3 4 (1 / 100000)
    let g := grid2D 2 2
    let s := witnessZeroState
    ck.toAlgorithm? = Except.ok ck.toAlgKernel ∧
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary ck.toAlgKernel g s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary ck.toAlgKernel g s F →
      F.mem "O" 12 = s.mem "O" 12 ∧ F.mem "X" 1 = s.mem "X" 1) ∧
    Kernel.GridWritesDisjoint
      (rmsnorm_implementation_frames "X" "W" "O" 2 2 6 3 1 1 6 3 1 3 4 (1 / 100000) (by decide) s) := by
  dsimp only
  let bounds : RegionBounds := fun _ => 64
  have hDisj : ∀ b₁ m₁ c₁ b₂ m₂ c₂,
      b₁ < 2 → b₂ < 2 → m₁ < 2 → m₂ < 2 → c₁ < 3 → c₂ < 3 →
      b₁ * 6 + m₁ * 3 + c₁ * 1 = b₂ * 6 + m₂ * 3 + c₂ * 1 →
      b₁ = b₂ ∧ m₁ = m₂ := by omega
  have hS := rmsnorm_implementation_structural "X" "W" "O" 2 2 6 3 1 1 6 3 1 3 4 (1 / 100000)
    bounds (by decide) hDisj witnessZeroState
    (fun b h col hb hh hcol => by dsimp only [bounds]; omega)
    (fun col hcol => by dsimp only [bounds]; omega)
    (fun b h col hb hh hcol => by dsimp only [bounds]; omega)
  refine ⟨hS.toAlgorithm_ok, hS.launch_exists, fun F hL => ⟨?_, ?_⟩,
    rmsnorm_implementation_writes_disjoint "X" "W" "O" 2 2 6 3 1 1 6 3 1 3 4 (1 / 100000)
      (by decide) hDisj witnessZeroState⟩
  · exact hS.frame_outside F hL "O" 12 fun i ⟨_, c, hc, ho⟩ => by
      have h0 := (pid2D0 i).isLt
      have h1 := (pid2D1 i).isLt
      omega
  · exact hS.frame_outside F hL "X" 1 fun _ ⟨hr, _⟩ => absurd hr (by decide)

/-- Concrete zero-binder witness for Row 6 (`l2_norm_bwd`): 1D grid of 2 rows with non-unit
column stride `2` and row stride `10` (`N = 3`, `B = 4`), verifying exact algorithm projection,
ordinary launch existence, preservation of unaligned interior-gap cell `("DX", 1)`, masked tail
cell `("DX", 6)`, and input cell `("X", 0)`, plus cross-program write disjointness. -/
theorem witness_l2_norm_bwd_strided :
    let st : VeriTile.Bench.Repairs.L2NormBwd.Strides :=
      { xRow := 10, xCol := 2, dyRow := 10, dyCol := 2, dxRow := 10, dxCol := 2 }
    let ck := VeriTile.Bench.Repairs.L2NormBwd.sourceKernel "X" "DY" "DX" st 3 4
    let g := grid1D 2
    let s := witnessZeroState.setReg "eps" .real [] (Tile.scalar (some 0))
    ck.toAlgorithm? = Except.ok ck.toAlgKernel ∧
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary ck.toAlgKernel g s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary ck.toAlgKernel g s F →
      F.mem "DX" 1 = s.mem "DX" 1 ∧
      F.mem "DX" 6 = s.mem "DX" 6 ∧
      F.mem "X" 0 = s.mem "X" 0) ∧
    Kernel.GridWritesDisjoint
      (l2_norm_bwd_frames "X" "DY" "DX" st 2 3 4 s ⟨Tile.scalar (some 0), by simp [s]⟩) := by
  dsimp only
  let st : VeriTile.Bench.Repairs.L2NormBwd.Strides :=
    { xRow := 10, xCol := 2, dyRow := 10, dyCol := 2, dxRow := 10, dxCol := 2 }
  let s := witnessZeroState.setReg "eps" .real [] (Tile.scalar (some 0))
  let bounds : RegionBounds := fun _ => 64
  have hEps : ∃ v, s.regs .real [] "eps" = some v := ⟨Tile.scalar (some 0), by simp [s]⟩
  have hStride : ∀ c : Fin 4, c.val < 3 → c.val * st.dxCol < st.dxRow := fun c hc => by
    dsimp only [st]; omega
  have hS := l2_norm_bwd_structural "X" "DY" "DX" st 2 3 4 bounds hStride s hEps
    (fun row col hrow hcol => by dsimp only [bounds, st]; omega)
    (fun row col hrow hcol => by dsimp only [bounds, st]; omega)
    (fun row col hrow hcol => by dsimp only [bounds, st]; omega)
  refine ⟨hS.toAlgorithm_ok, hS.launch_exists, fun F hL => ⟨?_, ?_, ?_⟩,
    l2_norm_bwd_writes_disjoint "X" "DY" "DX" st 2 3 4 hStride s hEps⟩
  · exact hS.frame_outside F hL "DX" 1 fun i ⟨_, c, hc, ho⟩ => by
      dsimp only [st] at ho; omega
  · exact hS.frame_outside F hL "DX" 6 fun i ⟨_, c, hc, ho⟩ => by
      dsimp only [st] at ho; omega
  · exact hS.frame_outside F hL "X" 0 fun _ ⟨hr, _⟩ => absurd hr (by decide)

/-- Concrete zero-binder witness for Row 9 (`cross_entropy_ops`): 2D split-mode launch
(`rows = 2`, `nSplits = 2`, `cols = 5`, `block = 4`, `hasSmoothing = true`, `split = true`),
verifying exact algorithm projection, ordinary launch existence, complete preservation of
`zloss` (omitted when `split = true`), exterior `("loss", 4)` and input `("logits", 0)`
preservation, and 2D cross-program write disjointness. -/
theorem witness_cross_entropy_ops_split_2d :
    let p : VeriTile.Bench.Repairs.CrossEntropyOps.Parameters := {
      loss := "loss", lse := "lse", zloss := "zloss", logits := "logits",
      labels := Region.mk "labels", gradient := "dlogits", upstream := "dloss",
      lossBase := 0, lseBase := 0, zlossBase := 0, logitsBase := 0,
      labelsBase := 0, gradientBase := 0, upstreamBase := 0,
      rows := 2, cols := 5, totalClasses := 5, logitsStride := 8, gradientStride := 8,
      upstreamStride := 1, block := 4, ignored := -100, classStart := 0,
      smoothing := 0, squareScale := 0, logitScale := 1,
      hasSmoothing := Bool.true, split := Bool.true
    }
    let ck := VeriTile.Bench.Repairs.CrossEntropyOps.forwardSyntax p
    let g := grid2D 2 2
    let s := (((witnessZeroState.setReg "smoothing" .real [] (Tile.scalar (some 0))).setReg
      "lse_square_scale" .real [] (Tile.scalar (some 0))).setReg
      "total_classes" .int [] (Tile.scalar 5)).setReg
      "logit_scale" .real [] (Tile.scalar (some 1))
    ck.toAlgorithm? = Except.ok ck.toAlgKernel ∧
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary ck.toAlgKernel g s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary ck.toAlgKernel g s F →
      F.mem "zloss" 0 = s.mem "zloss" 0 ∧
      F.mem "loss" 4 = s.mem "loss" 4 ∧
      F.mem "logits" 0 = s.mem "logits" 0) ∧
    Kernel.GridWritesDisjoint
      (cross_entropy_ops_fwd_frames p 2 (by decide) s
        ⟨⟨⟨Tile.scalar (some 0), by simp [s]⟩, ⟨Tile.scalar (some 0), by simp [s]⟩,
          ⟨Tile.scalar 5, by simp [s]⟩⟩, ⟨Tile.scalar (some 1), by simp [s]⟩⟩) := by
  dsimp only
  let p : VeriTile.Bench.Repairs.CrossEntropyOps.Parameters := {
    loss := "loss", lse := "lse", zloss := "zloss", logits := "logits",
    labels := Region.mk "labels", gradient := "dlogits", upstream := "dloss",
    lossBase := 0, lseBase := 0, zlossBase := 0, logitsBase := 0,
    labelsBase := 0, gradientBase := 0, upstreamBase := 0,
    rows := 2, cols := 5, totalClasses := 5, logitsStride := 8, gradientStride := 8,
    upstreamStride := 1, block := 4, ignored := -100, classStart := 0,
    smoothing := 0, squareScale := 0, logitScale := 1,
    hasSmoothing := Bool.true, split := Bool.true
  }
  let s := (((witnessZeroState.setReg "smoothing" .real [] (Tile.scalar (some 0))).setReg
    "lse_square_scale" .real [] (Tile.scalar (some 0))).setReg
    "total_classes" .int [] (Tile.scalar 5)).setReg
    "logit_scale" .real [] (Tile.scalar (some 1))
  let bounds : RegionBounds := fun _ => 64
  have hRT : ce2RuntimeRegsBound s :=
    ⟨⟨⟨Tile.scalar (some 0), by simp [s]⟩, ⟨Tile.scalar (some 0), by simp [s]⟩,
      ⟨Tile.scalar 5, by simp [s]⟩⟩, ⟨Tile.scalar (some 1), by simp [s]⟩⟩
  have hS := cross_entropy_ops_fwd_structural p 2 bounds (by decide) ⟨by decide, fun h => by cases h⟩ s hRT
    (by dsimp only [bounds, p]; omega)
    (fun row col hrow hcol => by dsimp only [bounds, p] at hrow hcol ⊢; omega)
    (by dsimp only [bounds, p]; omega)
    (by dsimp only [bounds, p]; omega)
    (fun h => by cases h)
  refine ⟨hS.toAlgorithm_ok, hS.launch_exists, fun F hL => ⟨?_, ?_, ?_⟩,
    cross_entropy_ops_fwd_writes_disjoint p 2 (by decide) ⟨by decide, fun h => by cases h⟩ s hRT⟩
  · exact hS.frame_outside F hL "zloss" 0 fun i hmem => by
      rcases hmem with h1 | h2 | ⟨hsp, _⟩
      · injection h1 with hr _; exact absurd hr (by decide)
      · injection h2 with hr _; exact absurd hr (by decide)
      · cases hsp
  · exact hS.frame_outside F hL "loss" 4 fun i hmem => by
      rcases hmem with h1 | h2 | ⟨hsp, _⟩
      · injection h1 with hr _; exact absurd hr (by decide)
      · have h0 := (pid2D0 i).isLt
        have h1 := (pid2D1 i).isLt
        injection h2 with _ ho
        dsimp only [p] at h0 ho
        omega
      · cases hsp
  · exact hS.frame_outside F hL "logits" 0 fun i hmem => by
      rcases hmem with h1 | h2 | ⟨hsp, _⟩
      · injection h1 with hr _; exact absurd hr (by decide)
      · injection h2 with hr _; exact absurd hr (by decide)
      · cases hsp

/-- Concrete zero-binder witness for Row 10 (`fast_ce_loss`): 2D in-place `backwardKernel`
with both softcapping and logit scaling enabled (`cap = true`, `scale = true`, `rows = 2`,
`nBlocks = 2`, `vocab = 5`, `logitsStride = 8`, `B = 4`), verifying exact algorithm projection,
ordinary launch existence, masked row-padding cell `("logits", 5)` and upstream `("dloss", 0)`
preservation, per-program read-domain locality (mutating row 1's `logits[8]` and `dloss[1]`
leaves row 0 block 0's in-place output `("logits", 0)` unchanged), and 2D cross-program write
disjointness. -/
theorem witness_fast_ce_loss_2d :
    let ck := VeriTile.Bench.Repairs.FastCeLoss.TypedSource.backwardKernel
      Bool.true Bool.true "logits" "dloss" "lse" (Region.mk "labels") 5 8 1 4 30 1
    let g := grid2D 2 2
    let s := witnessZeroState
    let s' := (s.writeMem "logits" 8 5).writeMem "dloss" 1 3
    ck.toAlgorithm? = Except.ok ck.toAlgKernel ∧
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary ck.toAlgKernel g s F)) ∧
    (∀ F, Kernel.GridLaunchedOrdinary ck.toAlgKernel g s F →
      F.mem "logits" 5 = s.mem "logits" 5 ∧ F.mem "dloss" 0 = s.mem "dloss" 0) ∧
    (∀ F F', Kernel.GridLaunchedOrdinary ck.toAlgKernel g s F →
      Kernel.GridLaunchedOrdinary ck.toAlgKernel g s' F' →
      F.mem "logits" 0 = F'.mem "logits" 0) ∧
    Kernel.GridWritesDisjoint
      (fast_ce_loss_bwd_frames Bool.true Bool.true "logits" "dloss" "lse" (Region.mk "labels")
        2 2 5 8 1 4 30 1 s) := by
  dsimp only
  let bounds : RegionBounds := fun _ => 64
  have hS := fast_ce_loss_bwd_structural Bool.true Bool.true "logits" "dloss" "lse"
    (Region.mk "labels") 2 2 5 8 1 4 30 1 bounds (by decide) witnessZeroState
    (by dsimp only [bounds]; omega)
    (fun row hrow => by dsimp only [bounds]; omega)
    (fun row col hrow hcol => by dsimp only [bounds]; omega)
    (by dsimp only [bounds]; omega)
  refine ⟨hS.toAlgorithm_ok, hS.launch_exists, fun F hL => ⟨?_, ?_⟩, fun F F' hL hL' => ?_,
    fast_ce_loss_bwd_writes_disjoint Bool.true Bool.true "logits" "dloss" "lse"
      (Region.mk "labels") 2 2 5 8 1 4 30 1 (by decide) witnessZeroState⟩
  · exact hS.frame_outside F hL "logits" 5 fun i ⟨_, j, hj, ho⟩ => by
      have h0 := (pid2D0 i).isLt
      have h1 := (pid2D1 i).isLt
      omega
  · exact hS.frame_outside F hL "dloss" 0 fun _ ⟨hr, _⟩ => absurd hr (by decide)
  · let i0 : GridIndex (grid2D 2 2) := mkGrid2D ⟨0, by decide⟩ ⟨0, by decide⟩
    refine hS.merged_read_locality i0 F _ F' hL hL' ?_ "logits" 0
      ⟨rfl, ⟨0, by decide⟩, by decide, rfl⟩
    refine ⟨fun {r o} hdom => ?_, rfl, rfl, rfl, rfl⟩
    rcases hdom with (⟨hr, _⟩ | ⟨hr, ho⟩) | (⟨hr, _⟩ | ⟨hr, j, _, ho⟩)
    · have h1 : ¬ (r = "dloss" ∧ o = 1) := fun ⟨h, _⟩ => absurd (hr.symm.trans h) (by decide)
      have h2 : ¬ (r = "logits" ∧ o = 8) := fun ⟨h, _⟩ => absurd (hr.symm.trans h) (by decide)
      rw [writeMem_mem_other _ _ _ _ _ _ h1, writeMem_mem_other _ _ _ _ _ _ h2]
    · have h1 : ¬ (r = "dloss" ∧ o = 1) := fun ⟨_, h⟩ => by dsimp only [i0, pid2D0, mkGrid2D] at ho; omega
      have h2 : ¬ (r = "logits" ∧ o = 8) := fun ⟨h, _⟩ => absurd (hr.symm.trans h) (by decide)
      rw [writeMem_mem_other _ _ _ _ _ _ h1, writeMem_mem_other _ _ _ _ _ _ h2]
    · have h1 : ¬ (r = "dloss" ∧ o = 1) := fun ⟨h, _⟩ => absurd (hr.symm.trans h) (by decide)
      have h2 : ¬ (r = "logits" ∧ o = 8) := fun ⟨h, _⟩ => absurd (hr.symm.trans h) (by decide)
      rw [writeMem_mem_other _ _ _ _ _ _ h1, writeMem_mem_other _ _ _ _ _ _ h2]
    · have h1 : ¬ (r = "dloss" ∧ o = 1) := fun ⟨h, _⟩ => absurd (hr.symm.trans h) (by decide)
      have h2 : ¬ (r = "logits" ∧ o = 8) := fun ⟨_, h⟩ => by
        dsimp only [i0, pid2D0, pid2D1, mkGrid2D] at ho
        have := j.isLt; omega
      rw [writeMem_mem_other _ _ _ _ _ _ h1, writeMem_mem_other _ _ _ _ _ _ h2]

end ConcreteWitnesses

/-! ### Axiom and trust-assumption audits for every public theorem -/

#axiomsClean rmsnorm_fused_writes_disjoint
#axiomsClean rmsnorm_fused_structural
#axiomsClean rmsnorm_fused_llama_writes_disjoint
#axiomsClean rmsnorm_fused_llama_structural
#axiomsClean rmsnorm_fused_llama_runtime_structural
#axiomsClean rmsnorm_implementation_writes_disjoint
#axiomsClean rmsnorm_implementation_structural
#axiomsClean l2_norm_triton1_writes_disjoint
#axiomsClean l2_norm_triton1_structural
#axiomsClean l2_norm_triton2_fwd_structural
#axiomsClean l2_norm_triton2_bwd_writes_disjoint
#axiomsClean l2_norm_triton2_bwd_structural
#axiomsClean l2_norm_bwd_writes_disjoint
#axiomsClean l2_norm_bwd_structural
#axiomsClean cross_entropy1_fwd_writes_disjoint
#axiomsClean cross_entropy1_fwd_structural
#axiomsClean cross_entropy1_bwd_writes_disjoint
#axiomsClean cross_entropy1_bwd_structural
#axiomsClean cross_entropy2_fwd_writes_disjoint
#axiomsClean cross_entropy2_fwd_structural
#axiomsClean cross_entropy2_bwd_writes_disjoint
#axiomsClean cross_entropy2_bwd_structural
#axiomsClean cross_entropy_ops_fwd_writes_disjoint
#axiomsClean cross_entropy_ops_fwd_structural
#axiomsClean cross_entropy_ops_bwd_writes_disjoint
#axiomsClean cross_entropy_ops_bwd_structural
#axiomsClean fast_ce_loss_fwd_writes_disjoint
#axiomsClean fast_ce_loss_fwd_structural
#axiomsClean fast_ce_loss_chunked_writes_disjoint
#axiomsClean fast_ce_loss_chunked_structural
#axiomsClean fast_ce_loss_bwd_writes_disjoint
#axiomsClean fast_ce_loss_bwd_structural
#axiomsClean witness_rmsnorm_fused_llama
#axiomsClean witness_rmsnorm_implementation_2d
#axiomsClean witness_l2_norm_bwd_strided
#axiomsClean witness_cross_entropy_ops_split_2d
#axiomsClean witness_fast_ce_loss_2d

/--
info: Trust assumptions used by rmsnorm_fused_writes_disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions rmsnorm_fused_writes_disjoint

/--
info: Trust assumptions used by rmsnorm_fused_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions rmsnorm_fused_structural

/--
info: Trust assumptions used by rmsnorm_fused_llama_writes_disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions rmsnorm_fused_llama_writes_disjoint

/--
info: Trust assumptions used by rmsnorm_fused_llama_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions rmsnorm_fused_llama_structural

/--
info: Trust assumptions used by rmsnorm_fused_llama_runtime_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions rmsnorm_fused_llama_runtime_structural

/--
info: Trust assumptions used by rmsnorm_implementation_writes_disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions rmsnorm_implementation_writes_disjoint

/--
info: Trust assumptions used by rmsnorm_implementation_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions rmsnorm_implementation_structural

/--
info: Trust assumptions used by l2_norm_triton1_writes_disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions l2_norm_triton1_writes_disjoint

/--
info: Trust assumptions used by l2_norm_triton1_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions l2_norm_triton1_structural

/--
info: Trust assumptions used by l2_norm_triton2_fwd_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions l2_norm_triton2_fwd_structural

/--
info: Trust assumptions used by l2_norm_triton2_bwd_writes_disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions l2_norm_triton2_bwd_writes_disjoint

/--
info: Trust assumptions used by l2_norm_triton2_bwd_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions l2_norm_triton2_bwd_structural

/--
info: Trust assumptions used by l2_norm_bwd_writes_disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions l2_norm_bwd_writes_disjoint

/--
info: Trust assumptions used by l2_norm_bwd_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions l2_norm_bwd_structural

/--
info: Trust assumptions used by cross_entropy1_fwd_writes_disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions cross_entropy1_fwd_writes_disjoint

/--
info: Trust assumptions used by cross_entropy1_fwd_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions cross_entropy1_fwd_structural

/--
info: Trust assumptions used by cross_entropy1_bwd_writes_disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions cross_entropy1_bwd_writes_disjoint

/--
info: Trust assumptions used by cross_entropy1_bwd_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions cross_entropy1_bwd_structural

/--
info: Trust assumptions used by cross_entropy2_fwd_writes_disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions cross_entropy2_fwd_writes_disjoint

/--
info: Trust assumptions used by cross_entropy2_fwd_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions cross_entropy2_fwd_structural

/--
info: Trust assumptions used by cross_entropy2_bwd_writes_disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions cross_entropy2_bwd_writes_disjoint

/--
info: Trust assumptions used by cross_entropy2_bwd_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions cross_entropy2_bwd_structural

/--
info: Trust assumptions used by cross_entropy_ops_fwd_writes_disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions cross_entropy_ops_fwd_writes_disjoint

/--
info: Trust assumptions used by cross_entropy_ops_fwd_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions cross_entropy_ops_fwd_structural

/--
info: Trust assumptions used by cross_entropy_ops_bwd_writes_disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions cross_entropy_ops_bwd_writes_disjoint

/--
info: Trust assumptions used by cross_entropy_ops_bwd_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions cross_entropy_ops_bwd_structural

/--
info: Trust assumptions used by fast_ce_loss_fwd_writes_disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions fast_ce_loss_fwd_writes_disjoint

/--
info: Trust assumptions used by fast_ce_loss_fwd_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions fast_ce_loss_fwd_structural

/--
info: Trust assumptions used by fast_ce_loss_chunked_writes_disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions fast_ce_loss_chunked_writes_disjoint

/--
info: Trust assumptions used by fast_ce_loss_chunked_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions fast_ce_loss_chunked_structural

/--
info: Trust assumptions used by fast_ce_loss_bwd_writes_disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions fast_ce_loss_bwd_writes_disjoint

/--
info: Trust assumptions used by fast_ce_loss_bwd_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions fast_ce_loss_bwd_structural

/--
info: Trust assumptions used by witness_rmsnorm_fused_llama:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_rmsnorm_fused_llama

/--
info: Trust assumptions used by witness_rmsnorm_implementation_2d:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_rmsnorm_implementation_2d

/--
info: Trust assumptions used by witness_l2_norm_bwd_strided:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_l2_norm_bwd_strided

/--
info: Trust assumptions used by witness_cross_entropy_ops_split_2d:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_cross_entropy_ops_split_2d

/--
info: Trust assumptions used by witness_fast_ce_loss_2d:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_fast_ce_loss_2d

end VeriTile.Bench.Equiv.Examples.StructuralNormLoss1
