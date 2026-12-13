import VeriTile.TileLang
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! A5.3 (#97) `T.gemm` with the conservative support predicate. The acceptance's examples:
ss and rs (`transpose_A = False`) satisfy the precondition; sr, rr, rs with `transpose_A`, a
global operand and a partial fragment region each fail execution (five negative examples).
Also: the read statement on the ss example, and `clear_accum`. -/
namespace TileLangGemmTests
open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.TileLang.Expr
open VeriTile.Triton (TileDType)

private def cta : Cta := ⟨0, [0]⟩
private def agent : Agent := .cta cta

/-- A dense region of `shape` at `offset` of buffer `x` in space `s`. -/
private def dense (s : Space) (x : String) (shape : List Nat) (dtype : TileDType := .fp16)
    (offset : Nat := 0) : Region :=
  { base := ⟨s, ⟨x⟩, offset⟩, axes := denseAxes shape, dtype := dtype }

private def sA : Region := dense (.shared cta) "A_shared" [2, 2]
private def sB : Region := dense (.shared cta) "B_shared" [2, 2]
private def rA : Region := dense (.fragment cta) "A_local" [2, 2]
private def rB : Region := dense (.fragment cta) "B_local" [2, 2]
private def rC : Region := dense (.fragment cta) "C_local" [2, 2] .fp32
private def gA : Region := dense (.global 0) "A" [2, 2]

/-! ## Admitted: ss and rs without `transpose_A` -/

theorem ss_admitted : gemmAdmits supportConservative agent sA sB rC false false = true := by decide
theorem ss_transB_admitted : gemmAdmits supportConservative agent sA sB rC false true = true := by
  decide
theorem rs_admitted : gemmAdmits supportConservative agent rA sB rC false false = true := by decide

/-- The ss GEMM succeeds from every state. -/
theorem ss_runs (σ : DistState) (clearAccum : Bool) :
    ((gemmContract supportConservative agent sA sB rC false false clearAccum).run σ).isSome :=
  (gemmContract_run_isSome _ _ _ _ _ _ _ _ σ).trans ss_admitted

/-- Read: with `clear_accum`, `C[1, 0]` holds `0 + Σ_{k < 2} A[1, k] * B[k, 0]` (`gemmDot`), as an
`fp32` cell. -/
theorem ss_read (σ : DistState) :
    ∃ σ', (gemmContract supportConservative agent sA sB rC false false true).run σ = some σ' ∧
      σ'.cell (rC.addrAt [1, 0]) = accumCell .fp32 (0 + gemmDot sA sB false false 2 1 0 σ) := by
  obtain ⟨σ', h⟩ := Option.isSome_iff_exists.1 (ss_runs σ true)
  exact ⟨σ', h, gemmContract_read h (M := 2) (N := 2) (K := 2) rfl (m := 1) (n := 0) (by decide)
    (by decide)⟩

/-- Frame: the ss GEMM leaves a cell of `A` unchanged (`Contract.Sound.frame`). -/
theorem ss_frame (σ : DistState) :
    ∃ σ', (gemmContract supportConservative agent sA sB rC false false true).run σ = some σ' ∧
      σ'.cell (sA.addrAt [0, 0]) = σ.cell (sA.addrAt [0, 0]) := by
  obtain ⟨σ', h⟩ := Option.isSome_iff_exists.1 (ss_runs σ true)
  refine ⟨σ', h, (gemmContract_sound _ _ _ _ _ _ _ _).frame h fun hp => ?_⟩
  have := mem_cells.1 (gemmContract_writes_subset _ _ _ _ _ _ _ _ σ hp)
  revert this; decide

/-- The conservative predicate admits ss, through `supportConservative_iff`. -/
theorem ss_supported : supportConservative sA sB rC false false = true :=
  (supportConservative_iff _ _ _ _ _).2 (.inl ⟨cta, cta, rfl, rfl⟩)

/-! ## Five negative examples -/

/-- sr: `A` shared, `B` a fragment. -/
theorem sr_fails (σ : DistState) :
    (gemmContract supportConservative agent sA rB rC false false false).run σ = none :=
  gemmContract_unsupported_fails _ _ (by decide) σ

/-- rr: both fragments. -/
theorem rr_fails (σ : DistState) :
    (gemmContract supportConservative agent rA rB rC false false false).run σ = none :=
  gemmContract_unsupported_fails _ _ (by decide) σ

/-- rs with `transpose_A`. -/
theorem rs_transA_fails (σ : DistState) :
    (gemmContract supportConservative agent rA sB rC true false false).run σ = none :=
  gemmContract_unsupported_fails _ _ (by decide) σ

/-- A global operand. -/
theorem global_operand_fails (σ : DistState) :
    (gemmContract supportConservative agent gA sB rC false false false).run σ = none :=
  gemmContract_space_fails _ _ _ _ _ (by decide) σ

/-- A partial fragment region: rows 1–2 of a 4 × 2 fragment `C`. -/
theorem partial_fragment_fails (σ : DistState) :
    (gemmContract supportConservative agent sA sB
      (dense (.fragment cta) "C_local" [2, 2] .fp32 2) false false false).run σ = none :=
  gemmContract_partial_fragment_fails _ _ _ _ _ (by decide) σ

/-- The gap of Q97-1 (a) (#97, exact test in #1548): rows 0–1 of a 4 × 2 fragment `C` are a
dense region at offset 0, so the contract admits them as `C`. Every pinned path that takes a
fragment operand refuses this slice (`is_full_region`; the citations per path are in the module
docstring of `VeriTile/TileLang/Ops/Gemm.lean`, WGMMA through its emitter), so the contract
over-admits. -/
theorem prefix_slice_admitted :
    (match (dense (.fragment cta) "C_local" [4, 2] .fp32).select
        [.range (some 0) (some 2), .range none none] with
      | .ok c => gemmAdmits supportConservative agent sA sB c false false
      | .error _ => false) = true := by decide

/-! ## Other preconditions -/

/-- `C` overlapping `A`. -/
theorem overlap_fails (σ : DistState) :
    (gemmContract (fun _ _ _ _ _ => true) agent rC sB rC false false false).run σ = none :=
  gemmContract_overlap_fails _ _ _ _ _
    ⟨rC.addrAt [0, 0], mem_cells.2 (by decide), Or.inl (mem_cells.2 (by decide))⟩ σ

/-- Mismatched `K`: `A` is 2 × 2 and `B` is 3 × 2. -/
theorem shape_fails :
    gemmAdmits supportConservative agent sA (dense (.shared cta) "B_shared" [3, 2]) rC false false =
      false := by decide

/-- A dtype outside the table: `bfloat16` inputs with a `float16` accumulator. -/
theorem dtype_fails :
    gemmAdmits supportConservative agent (dense (.shared cta) "A_shared" [2, 2] .bf16)
      (dense (.shared cta) "B_shared" [2, 2] .bf16)
      (dense (.fragment cta) "C_local" [2, 2] .fp16) false false = false := by decide

/-! ## Operands of another CTA, and a rank agent -/

/-- `A` in the shared memory of another CTA (`⟨0, [1]⟩`) of the same rank. -/
theorem foreign_shared_A_fails :
    gemmAdmits supportConservative agent (dense (.shared ⟨0, [1]⟩) "A_shared" [2, 2]) sB rC false
      false = false := by decide

theorem foreign_shared_A_run_fails (σ : DistState) :
    (gemmContract supportConservative agent (dense (.shared ⟨0, [1]⟩) "A_shared" [2, 2]) sB rC
      false false false).run σ = none :=
  gemmContract_foreign_fails _ _ _ _ _ (fun c hc => by cases hc; decide) σ

/-- A whole rank runs no GEMM. -/
theorem rank_agent_fails (σ : DistState) :
    (gemmContract supportConservative (.rank 0) sA sB rC false false false).run σ = none :=
  gemmContract_foreign_fails _ _ _ _ _ (fun _ hc => by cases hc) σ

/-- The ss GEMM writes only cells of `C`. -/
theorem ss_writes_in_C (σ : DistState) :
    (gemmContract supportConservative agent sA sB rC false false false).writes σ ⊆ rC.cells :=
  gemmContract_writes_subset _ _ _ _ _ _ _ _ σ

#axiomsClean ss_runs
#axiomsClean foreign_shared_A_fails
#axiomsClean foreign_shared_A_run_fails
#axiomsClean rank_agent_fails
#axiomsClean ss_writes_in_C
#axiomsClean ss_read
#axiomsClean ss_frame
#axiomsClean ss_supported
#axiomsClean sr_fails
#axiomsClean rr_fails
#axiomsClean rs_transA_fails
#axiomsClean global_operand_fails
#axiomsClean partial_fragment_fails
#axiomsClean prefix_slice_admitted
#axiomsClean overlap_fails
#axiomsClean VeriTile.TileLang.Ops.gemmContract_sound
#axiomsClean VeriTile.TileLang.Ops.gemmContract_read
#axiomsClean VeriTile.TileLang.Ops.gemmContract_run_isSome
#axiomsClean VeriTile.TileLang.Ops.gemmContract_unsupported_fails
#axiomsClean VeriTile.TileLang.Ops.gemmContract_space_fails
#axiomsClean VeriTile.TileLang.Ops.gemmContract_partial_fragment_fails
#axiomsClean VeriTile.TileLang.Ops.gemmContract_overlap_fails
#axiomsClean VeriTile.TileLang.Ops.gemmContract_foreign_fails
#axiomsClean VeriTile.TileLang.Ops.gemmContract_writes_subset
#axiomsClean VeriTile.TileLang.Ops.supportConservative_iff
#print_trust_assumptions VeriTile.TileLang.Ops.gemmContract_sound
#print_trust_assumptions ss_read

end TileLangGemmTests
