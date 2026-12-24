import bench.equiv.examples.ReadLocality
import bench.equiv.examples.StructuralAttn2
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Read footprints and index maps for attention Triton rows (#2693)

Structural parts only; no floating-point value is claimed. Floating-point
payloads stay opaque: no theorem here says anything about the value that a
program stores. The final floating-point value waits for upstream.

For each row, on the quoted original `ComputeKernel.toAlgKernel` and for every
program `idx` of the launch grid:
1. a per-program read footprint `…Reads idx`: the cells that the run of
   program `idx` may load, given as explicit index formulas in the program
   ids and the loop counters;
2. trace safety (`Kernel.TraceIn`): every load and store of every run of
   program `idx` touches only cells of `…Reads idx` or of the write footprint
   `…Foot idx` proved in `StructuralAttn2`;
3. the index map (`…_indexMap`): two start states that agree on these cells
   (and on registers, program ids, grid sizes and the undefined channel) make
   program `idx` either fail in both or end in states that again agree on
   them. With the write frame of `StructuralAttn2`, the output cells of
   program `idx` are a function of the input cells of `…Reads idx` (and of
   the initial contents of the output footprint itself) only.

The proofs use `exec_agreeIn` of `ReadLocality`.
-/

namespace VeriTile.Bench.Equiv.Examples.StructuralAttnReads

open VeriTile.Triton
open VeriTile.Bench.Equiv.Examples.StructuralAttn2

/-! ### Generic trace-safety helpers -/

/-- A list whose statements are trace-safe in every state is trace-safe. -/
theorem traceInList_of_forall {W : RegionName → Nat → Prop} :
    ∀ (l : List Stmt), (∀ st ∈ l, ∀ s, st.TraceIn W s) →
      ∀ s, Stmt.TraceInList W l s
  | [], _, _ => Stmt.TraceInList.nil_intro
  | st :: rest, h, s =>
    Stmt.TraceInList.cons_intro (h st (List.mem_cons_self ..) s)
      (fun s' _ => traceInList_of_forall rest
        (fun st' hm => h st' (List.mem_cons_of_mem _ hm)) s')

/-- Trace safety of an appended list: the first part from `s`, the second part
from every state the first part actually reaches. -/
theorem traceInList_append {W : RegionName → Nat → Prop} :
    ∀ (l₁ l₂ : List Stmt) (s : BlockState), Stmt.TraceInList W l₁ s →
      (∀ t, stepStmts l₁ s = some t → Stmt.TraceInList W l₂ t) →
      Stmt.TraceInList W (l₁ ++ l₂) s
  | [], _, s, _, h => h s stepStmts.nil
  | st :: rest, l₂, s, h1, h2 => by
    rw [Stmt.TraceInList] at h1
    apply Stmt.TraceInList.cons_intro h1.1
    intro s' hs'
    have h1r : Stmt.TraceInList W rest s' := by
      have := h1.2
      rw [hs'] at this
      exact this
    exact traceInList_append rest l₂ s' h1r
      (fun t ht => h2 t (stepStmts.cons_some hs' ▸ ht))

/-- A `forRangeInt` loop from a nonnegative counter is trace-safe when its body
keeps the registers `X` and is trace-safe from every state that agrees with
`t` on `X`, for every nonnegative counter value. -/
theorem forRangeIntTraceIn_keeps {W : RegionName → Nat → Prop} {X : List RegName}
    {idx : RegName} {body : List Stmt} {stop : Int} {step : Nat} {t : BlockState}
    (hi : X.contains idx = Bool.false)
    (hbody : ∀ s u, stepStmts body s = some u → Keeps X s u)
    (hsafe : ∀ (cur : Int) u, 0 ≤ cur → Keeps X t u →
      Stmt.TraceInList W body (u.setReg idx .int [] (Tile.scalar cur))) :
    ∀ (cur : Int) u, 0 ≤ cur → Keeps X t u →
      Stmt.forRangeIntTraceIn W idx cur stop step body u := by
  intro cur u hc hk
  rw [Stmt.forRangeIntTraceIn]
  by_cases hz : step = 0
  · rw [if_pos hz]; trivial
  · rw [if_neg hz]
    by_cases hlt : cur < stop
    · rw [if_pos hlt]
      refine ⟨hsafe cur u hc hk, ?_⟩
      cases hb : stepStmts body (u.setReg idx .int [] (Tile.scalar cur)) with
      | none => trivial
      | some u' =>
        exact forRangeIntTraceIn_keeps hi hbody hsafe (cur + step) u' (by omega)
          (hk.trans ((Keeps.setReg hi u _ _ _).trans (hbody _ _ hb)))
    · rw [if_neg hlt]; trivial
termination_by cur => (stop - cur).toNat
decreasing_by omega

/-- `withGridIndex` preserves agreement on any cell set. -/
theorem agreeOn_withGridIndex {W : RegionName → Nat → Prop} {g : Grid}
    {s₁ s₂ : BlockState} (h : s₁.AgreeOn W s₂) (idx : GridIndex g) :
    (s₁.withGridIndex idx).AgreeOn W (s₂.withGridIndex idx) :=
  ⟨h.1, h.2.1, rfl, h.2.2.2.1, rfl⟩

/-- Nonnegative integer offsets cast back to their natural-number form. -/
theorem toNat_of_eq_cast {a : Int} {n : Nat} (h : a = n) : a.toNat = n := by
  rw [h, Int.toNat_natCast]

attribute [local simp] ComputeKernel.toAlgKernel ComputeKernel.toAlgorithm?
  ComputeStmt.listToAlgorithm? ComputeStmt.toAlgorithm? ComputeExpr.toAlgorithm?
  ComputeOp.toAlgorithm? ComputeDType.eraseDType Except.bind bind

/-! ## Row `flash_decode2_llama` -/

section FlashDecode2Llama

open VeriTile.Bench.Repairs.FlashDecode2

/-- Read footprint of program `(b, h)`: the sequence length `L[b]`, the lanes
`i < BD` of every block `n` of the `(b, h)` rows of `Mid_O` (offset
`b·H·S·D + h·S·D + i + n·D`) and every block `n` of the `(b, h)` row of
`Mid_O_LogExpSum` (offset `b·H·S + h·S + n`). The block counter `n` is not
bounded here: the kernel runs `ceil(L[b] / BLOCK_SEQ)` blocks, so when the
loaded length exceeds `S · BLOCK_SEQ` the reads leave the `(b, h)` rows. -/
def fdReads (H S D BD b h : Nat) : RegionName → Nat → Prop := fun r o =>
  (r = "L" ∧ o = b) ∨
  (r = "M" ∧ ∃ n i, i < BD ∧ o = b * (H * S * D) + h * (S * D) + i + n * D) ∨
  (r = "E" ∧ ∃ n, o = b * (H * S) + h * S + n)

/-- Cells of program `idx`: its read footprint and its write footprint. -/
def fdCells (H S D BD : Nat) {G0 G1 : Nat} (idx : GridIndex (grid2D G0 G1)) :
    RegionName → Nat → Prop := fun r o =>
  fdReads H S D BD (idx.toPids 0) (idx.toPids 1) r o ∨ fdFoot H D BD BD idx (r, o)

/-- Registers kept by the reduction loop. -/
def fdLoopX : List RegName := ["cur_batch", "cur_head", "offs_d", "offs_v", "offs_logic"]

theorem llama_loop_keeps (H S D Q BD : Nat) :
    keepsStmts fdLoopX (((llamaKernel H S D Q BD).toAlgKernel.body.drop 10).take 1)
      = Bool.true := rfl

theorem llama_mid_keeps (H S D Q BD : Nat) :
    keepsStmts fdX (((llamaKernel H S D Q BD).toAlgKernel.body.drop 4).take 4)
      = Bool.true := rfl

theorem llama_dec (H S D Q BD : Nat) : (llamaKernel H S D Q BD).toAlgKernel.body =
    ((((((llamaKernel H S D Q BD).toAlgKernel.body.take 3 ++
      ((llamaKernel H S D Q BD).toAlgKernel.body.drop 3).take 1) ++
      ((llamaKernel H S D Q BD).toAlgKernel.body.drop 4).take 4) ++
      ((llamaKernel H S D Q BD).toAlgKernel.body.drop 8).take 2) ++
      ((llamaKernel H S D Q BD).toAlgKernel.body.drop 10).take 1) ++
      (llamaKernel H S D Q BD).toAlgKernel.body.drop 11) := rfl

/-- Row `flash_decode2_llama`: every load and store of program `idx` touches
only `fdCells idx`. -/
theorem flash_decode2_llama_traceIn (H S D Q BD G0 G1 : Nat)
    (idx : GridIndex (grid2D G0 G1)) (s : BlockState) :
    (llamaKernel H S D Q BD).toAlgKernel.TraceIn (fdCells H S D BD idx)
      (s.withGridIndex idx) := by
  unfold Kernel.TraceIn
  rw [llama_dec]
  apply traceInList_append
  · apply traceInList_append
    · apply traceInList_append
      · apply traceInList_append
        · apply traceInList_append
          · -- the three program-id and lane assignments
            apply traceInList_of_forall
            intro st hst s'
            simp [llamaKernel] at hst
            rcases hst with rfl | rfl | rfl <;> simp [Stmt.TraceIn, Op.SafeIn]
          · -- the sequence-length load `L[cur_batch]`
            intro t1 h1
            simp [llamaKernel, stepStmts, stepStmt, evalOp] at h1
            subst h1
            apply Stmt.TraceInList.cons_intro _ (fun _ _ => Stmt.TraceInList.nil_intro)
            simp [Stmt.TraceIn, Op.SafeIn, MemAccess.ActiveIn, memAccessActiveIn, evalOp,
              BlockState.setReg, fdCells, fdReads, Region.cast, BlockState.withGridIndex]
        · intro _ _
          apply traceInList_of_forall
          intro st hst s'
          simp [llamaKernel] at hst
          rcases hst with rfl | rfl | rfl | rfl <;> simp [Stmt.TraceIn, Op.SafeIn]
      · intro _ _
        apply traceInList_of_forall
        intro st hst s'
        simp [llamaKernel] at hst
        rcases hst with rfl | rfl <;> simp [Stmt.TraceIn, Op.SafeIn]
    · -- the reduction loop
      intro t ht
      simp only [List.append_assoc] at ht
      obtain ⟨t1, h1, hrest⟩ := stepStmts.append_some_iff.mp ht
      obtain ⟨t3, h3, hov⟩ := stepStmts.append_some_iff.mp
        (by rw [← List.append_assoc] at hrest; exact hrest)
      have hk := keeps_stmts fdX _ t1 t3 (by rfl) h3
      simp [llamaKernel, stepStmts, stepStmt, evalOp] at h1
      subst h1
      have r1 := hk.2.2.2.2 "cur_batch" (by simp [fdX]) .int []
      have r2 := hk.2.2.2.2 "cur_head" (by simp [fdX]) .int []
      have r3 := hk.2.2.2.2 "offs_d" (by simp [fdX]) .nat [BD]
      simp [BlockState.setReg] at r1 r2 r3
      obtain ⟨u8, hu8, hu9⟩ := cons_inv hov
      obtain ⟨v8, hv8, rfl⟩ := assign_inv hu8
      obtain ⟨v9, hv9, rfl⟩ := assign_inv (single_run hu9)
      simp [evalOp, r1, r2, r3] at hv8 hv9
      subst hv8 hv9
      apply Stmt.TraceInList.cons_intro _ (fun _ _ => Stmt.TraceInList.nil_intro)
      rw [Stmt.TraceIn]
      refine ⟨by simp [Op.SafeIn], by simp [Op.SafeIn], by simp [Op.SafeIn], ?_⟩
      split
      · next a b c ha hb hc =>
        have ha0 : a.data PUnit.unit = 0 := by
          simp [evalOp] at ha; rw [← ha]; rfl
        rw [ha0]
        refine forRangeIntTraceIn_keeps (X := fdLoopX) rfl
          (fun s u h => keeps_stmts fdLoopX _ s u (by rfl) h) ?_ 0 _ le_rfl (Keeps.refl _ _)
        intro cur u hc hku
        obtain ⟨n, rfl⟩ : ∃ n : Nat, cur = n := ⟨cur.toNat, (Int.toNat_of_nonneg hc).symm⟩
        have q1 := hku.2.2.2.2 "offs_v" (by simp [fdLoopX]) .int [BD]
        have q2 := hku.2.2.2.2 "offs_logic" (by simp [fdLoopX]) .int []
        simp [BlockState.setReg] at q1 q2
        apply Stmt.TraceInList.cons_intro
        · simp [Stmt.TraceIn, Op.SafeIn, MemAccess.ActiveIn, memAccessActiveIn, evalOp,
            q1, NumericDType.add, NumericDType.mul, fdCells, fdReads, Region.cast]
          intro a _ _
          left
          refine ⟨n, a.val, a.isLt, toNat_of_eq_cast ?_⟩
          rw [show (s.withGridIndex idx).pids = idx.toPids from rfl]
          push_cast
          ring
        intro s1 hs1
        obtain ⟨w1, -, rfl⟩ := assign_inv hs1
        apply Stmt.TraceInList.cons_intro
        · simp [Stmt.TraceIn, Op.SafeIn, MemAccess.ActiveIn, memAccessActiveIn, evalOp,
            q2, NumericDType.add, NumericDType.mul, fdCells, fdReads, Region.cast]
          intro _ _
          left
          refine ⟨n, toNat_of_eq_cast ?_⟩
          rw [show (s.withGridIndex idx).pids = idx.toPids from rfl]
          push_cast
          ring
        intro s2 _
        apply traceInList_of_forall
        intro st hst s'
        simp at hst
        rcases hst with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> simp [Stmt.TraceIn, Op.SafeIn] <;>
          (rw [Op.SafeIn.eq_def]; simp [Op.SafeIn])
      · trivial
  · -- the final store
    intro t ht
    simp only [List.append_assoc] at ht
    obtain ⟨t1, h1, hrest⟩ := stepStmts.append_some_iff.mp ht
    have hk := keeps_stmts fdX _ t1 t (by rfl) hrest
    simp [llamaKernel, stepStmts, stepStmt, evalOp] at h1
    subst h1
    have r1 := hk.2.2.2.2 "cur_batch" (by simp [fdX]) .int []
    have r2 := hk.2.2.2.2 "cur_head" (by simp [fdX]) .int []
    have r3 := hk.2.2.2.2 "offs_d" (by simp [fdX]) .nat [BD]
    simp [BlockState.setReg] at r1 r2 r3
    apply Stmt.TraceInList.cons_intro _ (fun _ _ => Stmt.TraceInList.nil_intro)
    simp [Stmt.TraceIn, MemAccess.SafeIn, MaskOpt.SafeIn, Op.SafeIn, MemAccess.ActiveIn,
      memAccessActiveIn, evalOp, r1, r2, r3, NumericDType.add, NumericDType.mul,
      fdCells, fdFoot, Region.cast, BlockState.withGridIndex]
    intro a _ _
    right
    exact ⟨a.val, a.isLt, toNat_of_eq_cast (by push_cast; ring)⟩

/-- Row `flash_decode2_llama`, index map: two start states that agree on the
cells of program `idx` (its read footprint `fdReads` and its write footprint
`fdFoot`) and on registers, the undefined channel and grid sizes make program
`idx` fail in both or end in states that again agree on these cells.
Structural only; no floating-point value is claimed. -/
theorem flash_decode2_llama_indexMap (H S D Q BD G0 G1 : Nat)
    (idx : GridIndex (grid2D G0 G1)) (s₁ s₂ : BlockState)
    (hag : s₁.AgreeOn (fdCells H S D BD idx) s₂) :
    OptionRel (BlockState.AgreeOn (fdCells H S D BD idx))
      (exec (llamaKernel H S D Q BD).toAlgKernel (s₁.withGridIndex idx))
      (exec (llamaKernel H S D Q BD).toAlgKernel (s₂.withGridIndex idx)) :=
  exec_agreeIn _ _ _ _ (flash_decode2_llama_traceIn H S D Q BD G0 G1 idx s₁)
    (agreeOn_withGridIndex hag idx)

end FlashDecode2Llama

/-! ## Row `flash_decode2_phi` -/

section FlashDecode2Phi

open VeriTile.Bench.Repairs.FlashDecode2

/-- Read footprint of program `(b, h)`: the sequence length `L[b]`, the lanes
`i < BD` with `i < D` (the load mask `offs_d < head_dim`) of every block `n` of the `(b, h)` rows of `Mid_O` (offset
`b·H·S·D + h·S·D + i + n·D`) and every block `n` of the `(b, h)` row of
`Mid_O_LogExpSum` (offset `b·H·S + h·S + n`). The block counter `n` is not
bounded here: the kernel runs `ceil(L[b] / BLOCK_SEQ)` blocks, so when the
loaded length exceeds `S · BLOCK_SEQ` the reads leave the `(b, h)` rows. -/
def fdPhiReads (H S D BD b h : Nat) : RegionName → Nat → Prop := fun r o =>
  (r = "L" ∧ o = b) ∨
  (r = "M" ∧ ∃ n i, i < BD ∧ i < D ∧ o = b * (H * S * D) + h * (S * D) + i + n * D) ∨
  (r = "E" ∧ ∃ n, o = b * (H * S) + h * S + n)

/-- Cells of program `idx`: its read footprint and its write footprint. -/
def fdPhiCells (H S D BD : Nat) {G0 G1 : Nat} (idx : GridIndex (grid2D G0 G1)) :
    RegionName → Nat → Prop := fun r o =>
  fdPhiReads H S D BD (idx.toPids 0) (idx.toPids 1) r o ∨ fdFoot H D BD D idx (r, o)


theorem phi_loop_keeps (H S D Q BD : Nat) :
    keepsStmts fdLoopX (((phiKernel H S D Q BD).toAlgKernel.body.drop 10).take 1)
      = Bool.true := rfl

theorem phi_mid_keeps (H S D Q BD : Nat) :
    keepsStmts fdX (((phiKernel H S D Q BD).toAlgKernel.body.drop 4).take 4)
      = Bool.true := rfl

theorem phi_dec (H S D Q BD : Nat) : (phiKernel H S D Q BD).toAlgKernel.body =
    ((((((phiKernel H S D Q BD).toAlgKernel.body.take 3 ++
      ((phiKernel H S D Q BD).toAlgKernel.body.drop 3).take 1) ++
      ((phiKernel H S D Q BD).toAlgKernel.body.drop 4).take 4) ++
      ((phiKernel H S D Q BD).toAlgKernel.body.drop 8).take 2) ++
      ((phiKernel H S D Q BD).toAlgKernel.body.drop 10).take 1) ++
      (phiKernel H S D Q BD).toAlgKernel.body.drop 11) := rfl

/-- Row `flash_decode2_phi`: every load and store of program `idx` touches
only `fdPhiCells idx`. -/
theorem flash_decode2_phi_traceIn (H S D Q BD G0 G1 : Nat)
    (idx : GridIndex (grid2D G0 G1)) (s : BlockState) :
    (phiKernel H S D Q BD).toAlgKernel.TraceIn (fdPhiCells H S D BD idx)
      (s.withGridIndex idx) := by
  unfold Kernel.TraceIn
  rw [phi_dec]
  apply traceInList_append
  · apply traceInList_append
    · apply traceInList_append
      · apply traceInList_append
        · apply traceInList_append
          · -- the three program-id and lane assignments
            apply traceInList_of_forall
            intro st hst s'
            simp [phiKernel] at hst
            rcases hst with rfl | rfl | rfl <;> simp [Stmt.TraceIn, Op.SafeIn]
          · -- the sequence-length load `L[cur_batch]`
            intro t1 h1
            simp [phiKernel, stepStmts, stepStmt, evalOp] at h1
            subst h1
            apply Stmt.TraceInList.cons_intro _ (fun _ _ => Stmt.TraceInList.nil_intro)
            simp [Stmt.TraceIn, Op.SafeIn, MemAccess.ActiveIn, memAccessActiveIn, evalOp,
              BlockState.setReg, fdPhiCells, fdPhiReads, Region.cast, BlockState.withGridIndex]
        · intro _ _
          apply traceInList_of_forall
          intro st hst s'
          simp [phiKernel] at hst
          rcases hst with rfl | rfl | rfl | rfl <;> simp [Stmt.TraceIn, Op.SafeIn]
      · intro _ _
        apply traceInList_of_forall
        intro st hst s'
        simp [phiKernel] at hst
        rcases hst with rfl | rfl <;> simp [Stmt.TraceIn, Op.SafeIn]
    · -- the reduction loop
      intro t ht
      simp only [List.append_assoc] at ht
      obtain ⟨t1, h1, hrest⟩ := stepStmts.append_some_iff.mp ht
      obtain ⟨t3, h3, hov⟩ := stepStmts.append_some_iff.mp
        (by rw [← List.append_assoc] at hrest; exact hrest)
      have hk := keeps_stmts fdX _ t1 t3 (by rfl) h3
      simp [phiKernel, stepStmts, stepStmt, evalOp] at h1
      subst h1
      have r1 := hk.2.2.2.2 "cur_batch" (by simp [fdX]) .int []
      have r2 := hk.2.2.2.2 "cur_head" (by simp [fdX]) .int []
      have r3 := hk.2.2.2.2 "offs_d" (by simp [fdX]) .nat [BD]
      simp [BlockState.setReg] at r1 r2 r3
      obtain ⟨u8, hu8, hu9⟩ := cons_inv hov
      obtain ⟨v8, hv8, rfl⟩ := assign_inv hu8
      obtain ⟨v9, hv9, rfl⟩ := assign_inv (single_run hu9)
      simp [evalOp, r1, r2, r3] at hv8 hv9
      subst hv8 hv9
      apply Stmt.TraceInList.cons_intro _ (fun _ _ => Stmt.TraceInList.nil_intro)
      rw [Stmt.TraceIn]
      refine ⟨by simp [Op.SafeIn], by simp [Op.SafeIn], by simp [Op.SafeIn], ?_⟩
      split
      · next a b c ha hb hc =>
        have ha0 : a.data PUnit.unit = 0 := by
          simp [evalOp] at ha; rw [← ha]; rfl
        rw [ha0]
        refine forRangeIntTraceIn_keeps (X := fdLoopX) rfl
          (fun s u h => keeps_stmts fdLoopX _ s u (by rfl) h) ?_ 0 _ le_rfl (Keeps.refl _ _)
        intro cur u hc hku
        obtain ⟨n, rfl⟩ : ∃ n : Nat, cur = n := ⟨cur.toNat, (Int.toNat_of_nonneg hc).symm⟩
        have q1 := hku.2.2.2.2 "offs_v" (by simp [fdLoopX]) .int [BD]
        have q2 := hku.2.2.2.2 "offs_logic" (by simp [fdLoopX]) .int []
        simp [BlockState.setReg] at q1 q2
        apply Stmt.TraceInList.cons_intro
        · simp [Stmt.TraceIn, Op.SafeIn, MemAccess.ActiveIn, memAccessActiveIn, evalOp,
            q1, NumericDType.add, NumericDType.mul, fdPhiCells, fdPhiReads, Region.cast]
          have q3 := hku.2.2.2.2 "offs_d" (by simp [fdLoopX]) .nat [BD]
          simp [BlockState.setReg] at q3
          intro a _ ha
          left
          refine ⟨n, a.val, a.isLt, ?_, toNat_of_eq_cast ?_⟩
          · simp [MaskOpt.Active, q3, r3] at ha
            omega
          · rw [show (s.withGridIndex idx).pids = idx.toPids from rfl]
            push_cast
            ring
        intro s1 hs1
        obtain ⟨w1, -, rfl⟩ := assign_inv hs1
        apply Stmt.TraceInList.cons_intro
        · simp [Stmt.TraceIn, Op.SafeIn, MemAccess.ActiveIn, memAccessActiveIn, evalOp,
            q2, NumericDType.add, NumericDType.mul, fdPhiCells, fdPhiReads, Region.cast]
          intro _ _
          left
          refine ⟨n, toNat_of_eq_cast ?_⟩
          rw [show (s.withGridIndex idx).pids = idx.toPids from rfl]
          push_cast
          ring
        intro s2 _
        apply traceInList_of_forall
        intro st hst s'
        simp at hst
        rcases hst with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> simp [Stmt.TraceIn, Op.SafeIn] <;>
          (rw [Op.SafeIn.eq_def]; simp [Op.SafeIn])
      · trivial
  · -- the final store
    intro t ht
    simp only [List.append_assoc] at ht
    obtain ⟨t1, h1, hrest⟩ := stepStmts.append_some_iff.mp ht
    have hk := keeps_stmts fdX _ t1 t (by rfl) hrest
    simp [phiKernel, stepStmts, stepStmt, evalOp] at h1
    subst h1
    have r1 := hk.2.2.2.2 "cur_batch" (by simp [fdX]) .int []
    have r2 := hk.2.2.2.2 "cur_head" (by simp [fdX]) .int []
    have r3 := hk.2.2.2.2 "offs_d" (by simp [fdX]) .nat [BD]
    simp [BlockState.setReg] at r1 r2 r3
    apply Stmt.TraceInList.cons_intro _ (fun _ _ => Stmt.TraceInList.nil_intro)
    simp [Stmt.TraceIn, MemAccess.SafeIn, MaskOpt.SafeIn, Op.SafeIn, MemAccess.ActiveIn,
      memAccessActiveIn, evalOp, r1, r2, r3, NumericDType.add, NumericDType.mul,
      fdPhiCells, fdFoot, Region.cast, BlockState.withGridIndex]
    intro a _ ha
    right
    refine ⟨a.val, a.isLt, ?_, toNat_of_eq_cast (by push_cast; ring)⟩
    simpa [MaskOpt.Active, evalOp, r3] using ha

/-- Row `flash_decode2_phi`, index map: two start states that agree on the
cells of program `idx` (its read footprint `fdPhiReads` and its masked write
footprint `fdFoot H D BD D idx`) and on registers, the undefined channel and grid sizes make program
`idx` fail in both or end in states that again agree on these cells.
Structural only; no floating-point value is claimed. -/
theorem flash_decode2_phi_indexMap (H S D Q BD G0 G1 : Nat)
    (idx : GridIndex (grid2D G0 G1)) (s₁ s₂ : BlockState)
    (hag : s₁.AgreeOn (fdPhiCells H S D BD idx) s₂) :
    OptionRel (BlockState.AgreeOn (fdPhiCells H S D BD idx))
      (exec (phiKernel H S D Q BD).toAlgKernel (s₁.withGridIndex idx))
      (exec (phiKernel H S D Q BD).toAlgKernel (s₂.withGridIndex idx)) :=
  exec_agreeIn _ _ _ _ (flash_decode2_phi_traceIn H S D Q BD G0 G1 idx s₁)
    (agreeOn_withGridIndex hag idx)

end FlashDecode2Phi

/-! ## Witnesses

The footprints are not empty and separate programs: at `H = 2`, `S = 3`,
`D = 4`, `BD = 4`, program `(0, 1)` reads `Mid_O` offset 12 and
`Mid_O_LogExpSum` offset 3 but neither `Mid_O` offset 0 (read by program
`(0, 0)`) nor `Mid_O_LogExpSum` offset 2; the phi footprint behaves the same
on `Mid_O`. -/

theorem witness_reads :
    fdReads 2 3 4 4 0 1 "M" 12 ∧ fdReads 2 3 4 4 0 1 "E" 3 ∧
      fdReads 2 3 4 4 0 0 "M" 0 ∧ ¬ fdReads 2 3 4 4 0 1 "M" 0 ∧
      fdPhiReads 2 3 4 4 0 1 "M" 12 ∧ ¬ fdPhiReads 2 3 4 4 0 1 "M" 0 ∧
      ¬ fdReads 2 3 4 4 0 1 "E" 2 := by
  refine ⟨Or.inr (Or.inl ⟨rfl, 0, 0, by decide, rfl⟩), Or.inr (Or.inr ⟨rfl, 0, rfl⟩),
    Or.inr (Or.inl ⟨rfl, 0, 0, by decide, rfl⟩), ?_,
    Or.inr (Or.inl ⟨rfl, 0, 0, by decide, by decide, rfl⟩), ?_, ?_⟩
  · rintro (⟨h, -⟩ | ⟨-, n, i, -, he⟩ | ⟨h, -⟩)
    · simp at h
    · omega
    · simp at h
  · rintro (⟨h, -⟩ | ⟨-, n, i, -, -, he⟩ | ⟨h, -⟩)
    · simp at h
    · omega
    · simp at h
  · rintro (⟨h, -⟩ | ⟨h, -⟩ | ⟨-, n, he⟩)
    · simp at h
    · simp at h
    · omega

/-! ## Audits -/

#axiomsClean traceInList_of_forall

#axiomsClean traceInList_append

#axiomsClean forRangeIntTraceIn_keeps

#axiomsClean flash_decode2_llama_traceIn

#axiomsClean flash_decode2_llama_indexMap

#axiomsClean flash_decode2_phi_traceIn

#axiomsClean flash_decode2_phi_indexMap

#axiomsClean witness_reads

/--
info: Trust assumptions used by traceInList_of_forall:
  none
-/
#guard_msgs in
#print_trust_assumptions traceInList_of_forall

/--
info: Trust assumptions used by traceInList_append:
  none
-/
#guard_msgs in
#print_trust_assumptions traceInList_append

/--
info: Trust assumptions used by forRangeIntTraceIn_keeps:
  none
-/
#guard_msgs in
#print_trust_assumptions forRangeIntTraceIn_keeps

/--
info: Trust assumptions used by flash_decode2_llama_traceIn:
  none
-/
#guard_msgs in
#print_trust_assumptions flash_decode2_llama_traceIn

/--
info: Trust assumptions used by flash_decode2_llama_indexMap:
  none
-/
#guard_msgs in
#print_trust_assumptions flash_decode2_llama_indexMap

/--
info: Trust assumptions used by flash_decode2_phi_traceIn:
  none
-/
#guard_msgs in
#print_trust_assumptions flash_decode2_phi_traceIn

/--
info: Trust assumptions used by flash_decode2_phi_indexMap:
  none
-/
#guard_msgs in
#print_trust_assumptions flash_decode2_phi_indexMap

/--
info: Trust assumptions used by witness_reads:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_reads

#print axioms exec_agreeIn
#print axioms flash_decode2_llama_indexMap
#print axioms flash_decode2_phi_indexMap

end VeriTile.Bench.Equiv.Examples.StructuralAttnReads
