import VeriTile.TileLang
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! A5.3 (#97) and A5.3-b (#1548): `T.gemm` with the conservative support predicate, exact
fragment fullness (`Region.isFull`), and end-to-end `gemmBuilder` / `gemmLibrary` resolution. -/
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
private def sABig : Region := dense (.shared cta) "A_big" [4, 2]
private def sBBig : Region := dense (.shared cta) "B_big" [2, 4]
private def rA : Region := dense (.fragment cta) "A_local" [2, 2]
private def rABig : Region := dense (.fragment cta) "A_big_frag" [4, 2]
private def rB : Region := dense (.fragment cta) "B_local" [2, 2]
private def rBBig : Region := dense (.fragment cta) "B_big_frag" [4, 2]
private def rC : Region := dense (.fragment cta) "C_local" [2, 2] .fp32
private def rC16 : Region := dense (.fragment cta) "C_local" [2, 2] .fp16
private def rC16Other : Region := dense (.fragment cta) "C_other" [2, 2] .fp16
private def rCBig : Region := dense (.fragment cta) "C_big" [4, 2] .fp32
private def rCUnit : Region := dense (.fragment cta) "C_unit" [1, 2, 2] .fp32
private def rCStack : Region := dense (.fragment cta) "C_stack" [2, 2, 2] .fp32
private def rCUnitBig : Region := dense (.fragment cta) "C_unit_big" [1, 4, 2] .fp32
private def gA : Region := dense (.global 0) "A" [2, 2]

/-- Slice `r[0:2, :]` of a 4 × 2 region (prefix slice along axis 0, offset 0). -/
private def prefix2x2 (r : Region) : Region :=
  { r with axes := [⟨2, 2⟩, ⟨2, 1⟩] }

/-- Slice `r[:, 0:1]` of a 2 × 2 region (column slice, stride 2 on axis 0). -/
private def col2x1 (r : Region) : Region :=
  { r with axes := [⟨2, 2⟩, ⟨1, 1⟩] }

/-- Slice `r[:, 0:2]` of a 2 × 4 region (column slice, stride 4 on axis 0). -/
private def col2x2Of2x4 (r : Region) : Region :=
  { r with axes := [⟨2, 4⟩, ⟨2, 1⟩] }

/-! ## Admitted: ss and rs without `transpose_A` -/

theorem ss_admitted :
    gemmAdmits supportConservative agent sA sB rC [2, 2] [2, 2] [2, 2] false false = true := by
  decide

theorem ss_transB_admitted :
    gemmAdmits supportConservative agent sA sB rC [2, 2] [2, 2] [2, 2] false true = true := by
  decide

theorem rs_admitted :
    gemmAdmits supportConservative agent rA sB rC [2, 2] [2, 2] [2, 2] false false = true := by
  decide

/-- The ss GEMM succeeds from every state. -/
theorem ss_runs (σ : DistState) (clearAccum : Bool) :
    ((gemmContract supportConservative agent sA sB rC [2, 2] [2, 2] [2, 2]
      false false clearAccum).run σ).isSome :=
  (gemmContract_run_isSome _ _ _ _ _ _ _ _ _ _ _ σ).trans ss_admitted

/-- Read: with `clear_accum`, `C[1, 0]` holds `0 + Σ_{k < 2} A[1, k] * B[k, 0]` (`gemmDot`), as an
`fp32` cell. -/
theorem ss_read (σ : DistState) :
    ∃ σ', (gemmContract supportConservative agent sA sB rC [2, 2] [2, 2] [2, 2]
      false false true).run σ = some σ' ∧
      σ'.cell (rC.addrAt [1, 0]) = accumCell .fp32 (0 + gemmDot sA sB false false 2 1 0 σ) := by
  obtain ⟨σ', h⟩ := Option.isSome_iff_exists.1 (ss_runs σ true)
  exact ⟨σ', h, gemmContract_read h (M := 2) (N := 2) (K := 2) rfl (m := 1) (n := 0) (by decide)
    (by decide)⟩

/-- Frame: the ss GEMM leaves a cell of `A` unchanged (`Contract.Sound.frame`). -/
theorem ss_frame (σ : DistState) :
    ∃ σ', (gemmContract supportConservative agent sA sB rC [2, 2] [2, 2] [2, 2]
      false false true).run σ = some σ' ∧
      σ'.cell (sA.addrAt [0, 0]) = σ.cell (sA.addrAt [0, 0]) := by
  obtain ⟨σ', h⟩ := Option.isSome_iff_exists.1 (ss_runs σ true)
  refine ⟨σ', h, (gemmContract_sound _ _ _ _ _ _ _ _ _ _ _).frame h fun hp => ?_⟩
  have := mem_cells.1 (gemmContract_writes_subset _ _ _ _ _ _ _ _ _ _ _ σ hp)
  revert this; decide

/-- The conservative predicate admits ss, through `supportConservative_iff`. -/
theorem ss_supported : supportConservative sA sB rC false false = true :=
  (supportConservative_iff _ _ _ _ _).2 (.inl ⟨cta, cta, rfl, rfl⟩)

/-! ## Positive controls for exact fullness and shared slicing -/

/-- Full fragment `C` (including full slices `C[0:2, 0:2]` and `C[:, :]`) is admitted. -/
theorem full_fragment_admitted :
    gemmAdmits supportConservative agent sA sB rC [2, 2] [2, 2] [2, 2] false false = true ∧
    (match rC.select [.range (some 0) (some 2), .range (some 0) (some 2)] with
      | .ok c => gemmAdmits supportConservative agent sA sB c [2, 2] [2, 2] [2, 2] false false
      | .error _ => false) = true ∧
    (match rC.select [.range none none, .range none none] with
      | .ok c => gemmAdmits supportConservative agent sA sB c [2, 2] [2, 2] [2, 2] false false
      | .error _ => false) = true := by
  refine ⟨by decide, by decide, by decide⟩

/-- Full fragment `A` with shared `B` (rs mode) is admitted. -/
theorem rs_full_fragment_admitted :
    (match rA.select [.range none none, .range none none] with
      | .ok a => gemmAdmits supportConservative agent a sB rC [2, 2] [2, 2] [2, 2] false false
      | .error _ => false) = true := by decide

/-- Shared slices (`A_big[0:2, :]` and `B_big[:, 0:2]`) remain admitted, matching WGMMA and MMA
shared-operand slicing. -/
theorem shared_prefix_slice_admitted :
    (match sABig.select [.range (some 0) (some 2), .range none none] with
      | .ok a => gemmAdmits supportConservative agent a sB rC sABig.extents [2, 2] [2, 2] false false
      | .error _ => false) = true ∧
    (match sBBig.select [.range none none, .range (some 0) (some 2)] with
      | .ok b => gemmAdmits supportConservative agent sA b rC [2, 2] sBBig.extents [2, 2] false false
      | .error _ => false) = true := by
  refine ⟨by decide, by decide⟩

/-- The shared prefix slice GEMM runs from every state. -/
theorem shared_prefix_slice_runs (σ : DistState) :
    ((gemmContract supportConservative agent (prefix2x2 sABig) (col2x2Of2x4 sBBig) rC
      sABig.extents sBBig.extents rC.extents false false false).run σ).isSome :=
  (gemmContract_run_isSome _ _ _ _ _ _ _ _ _ _ _ σ).trans (by decide)

/-! ## Five negative examples and exact fragment-fullness refusals -/

/-- sr: `A` shared, `B` a fragment. -/
theorem sr_fails (σ : DistState) :
    (gemmContract supportConservative agent sA rB rC [2, 2] [2, 2] [2, 2]
      false false false).run σ = none :=
  gemmContract_unsupported_fails _ _ _ _ _ (by decide) σ

/-- rr: both fragments. -/
theorem rr_fails (σ : DistState) :
    (gemmContract supportConservative agent rA rB rC [2, 2] [2, 2] [2, 2]
      false false false).run σ = none :=
  gemmContract_unsupported_fails _ _ _ _ _ (by decide) σ

/-- rs with `transpose_A`. -/
theorem rs_transA_fails (σ : DistState) :
    (gemmContract supportConservative agent rA sB rC [2, 2] [2, 2] [2, 2]
      true false false).run σ = none :=
  gemmContract_unsupported_fails _ _ _ _ _ (by decide) σ

/-- A global operand. -/
theorem global_operand_fails (σ : DistState) :
    (gemmContract supportConservative agent gA sB rC [2, 2] [2, 2] [2, 2]
      false false false).run σ = none :=
  gemmContract_space_fails _ _ _ _ _ _ _ _ (by decide) σ

/-- A partial fragment region with non-zero offset: rows 1–2 of a 4 × 2 fragment `C`. -/
theorem partial_fragment_fails (σ : DistState) :
    (gemmContract supportConservative agent sA sB
      (dense (.fragment cta) "C_local" [2, 2] .fp32 2) [2, 2] [2, 2] [4, 2]
      false false false).run σ = none :=
  gemmContract_partial_fragment_fails _ _ _ _ _ (by decide) σ

/-- Exact fullness refusal (#1548): rows 0–1 of a 4 × 2 fragment `C` (`C_big[0:2, :]`) are dense
at offset 0, yet `Region.isFull [4, 2]` rejects them in both `gemmAdmits` and `gemmContract.run`. -/
theorem prefix_slice_C_fails (σ : DistState) :
    (match rCBig.select [.range (some 0) (some 2), .range none none] with
      | .ok c => gemmAdmits supportConservative agent sA sB c [2, 2] [2, 2] rCBig.extents false false
      | .error _ => true) = false ∧
    (gemmContract supportConservative agent sA sB (prefix2x2 rCBig)
      [2, 2] [2, 2] rCBig.extents false false false).run σ = none :=
  ⟨by decide, gemmContract_partial_fragment_fails _ _ _ _ _ (by decide) σ⟩

/-- Exact fullness refusal (#1548): rows 0–1 of a 4 × 2 fragment `A` (`A_big_frag[0:2, :]`) in rs
mode are refused by `gemmAdmits` and `gemmContract.run`. -/
theorem prefix_slice_A_fragment_fails (σ : DistState) :
    (match rABig.select [.range (some 0) (some 2), .range none none] with
      | .ok a => gemmAdmits supportConservative agent a sB rC rABig.extents [2, 2] [2, 2] false false
      | .error _ => true) = false ∧
    (gemmContract supportConservative agent (prefix2x2 rABig) sB rC
      rABig.extents [2, 2] [2, 2] false false false).run σ = none :=
  ⟨by decide, gemmContract_partial_fragment_fails _ _ _ _ _ (by decide) σ⟩

/-- Exact fullness refusal (#1548): a prefix slice of a fragment `B` is refused even under the
permissive support predicate `fun _ _ _ _ _ => true`. -/
theorem prefix_slice_B_fragment_fails (σ : DistState) :
    (match rBBig.select [.range (some 0) (some 2), .range none none] with
      | .ok b => gemmAdmits (fun _ _ _ _ _ => true) agent sA b rC [2, 2] rBBig.extents [2, 2] false false
      | .error _ => true) = false ∧
    (gemmContract (fun _ _ _ _ _ => true) agent sA (prefix2x2 rBBig) rC
      [2, 2] rBBig.extents [2, 2] false false false).run σ = none :=
  ⟨by decide, gemmContract_partial_fragment_fails _ _ _ _ _ (by decide) σ⟩

/-- Column slice `C[:, 0:1]` of a 2 × 2 fragment `C` is refused (with matching 2 × 1 `B`). -/
theorem col_slice_C_fails (σ : DistState) :
    let sB2x1 := dense (.shared cta) "B_2x1" [2, 1]
    (match rC.select [.range none none, .range (some 0) (some 1)] with
      | .ok c => gemmAdmits supportConservative agent sA sB2x1 c [2, 2] [2, 1] rC.extents false false
      | .error _ => true) = false ∧
    (gemmContract supportConservative agent sA sB2x1 (col2x1 rC)
      [2, 2] [2, 1] rC.extents false false false).run σ = none :=
  ⟨by decide, gemmContract_partial_fragment_fails _ _ _ _ _ (by decide) σ⟩

/-! ## Other preconditions -/

/-- `C` overlapping `A` (legacy instance; `rC` is fp32 so `gemmDTypes` is also `false`). -/
theorem overlap_fails (σ : DistState) :
    (gemmContract (fun _ _ _ _ _ => true) agent rC sB rC [2, 2] [2, 2] [2, 2]
      false false false).run σ = none :=
  gemmContract_overlap_fails _ _ _ _ _ _ _ _
    ⟨rC.addrAt [0, 0], mem_cells.2 (by decide), Or.inl (mem_cells.2 (by decide))⟩ σ

/-- Discriminating overlap reverse control (#2151, #97 sign): `A = C = rC16` (fp16 `[2, 2]`
fragment) with `B = sB` satisfies `gemmDTypes`, `isFull [2, 2]`, and `gemmDims?`, yet is refused
by the overlap check (`gemmContract_overlap_fails`, via `Expr.mem_cells`). -/
theorem overlap_only_fails (σ : DistState) :
    gemmDTypes rC16.dtype sB.dtype rC16.dtype = true ∧
    rC16.isFull [2, 2] = true ∧
    (gemmDims? rC16 sB rC16 false false).isSome = true ∧
    gemmAdmits (fun _ _ _ _ _ => true) agent rC16 sB rC16 [2, 2] [2, 2] [2, 2] false false = false ∧
    (gemmContract (fun _ _ _ _ _ => true) agent rC16 sB rC16 [2, 2] [2, 2] [2, 2]
      false false false).run σ = none :=
  ⟨by decide, by decide, by decide, by decide,
    gemmContract_overlap_fails _ _ _ _ _ _ _ _
      ⟨rC16.addrAt [0, 0], mem_cells.2 (by decide), Or.inl (mem_cells.2 (by decide))⟩ σ⟩

/-- Positive twin of `overlap_only_fails` (#2151): replacing `C` with the distinct fp16 fragment
`rC16Other` (`C_other`) is admitted and runs from every state, confirming that `overlap_only_fails`
is refused solely by the overlap conjunct. -/
theorem overlap_only_twin_admitted (σ : DistState) :
    gemmAdmits (fun _ _ _ _ _ => true) agent rC16 sB rC16Other [2, 2] [2, 2] [2, 2] false false = true ∧
    ((gemmContract (fun _ _ _ _ _ => true) agent rC16 sB rC16Other [2, 2] [2, 2] [2, 2]
      false false false).run σ).isSome :=
  ⟨by decide, (gemmContract_run_isSome _ _ _ _ _ _ _ _ _ _ _ σ).trans (by decide)⟩

/-- Mismatched `K`: `A` is 2 × 2 and `B` is 3 × 2. -/
theorem shape_fails :
    gemmAdmits supportConservative agent sA (dense (.shared cta) "B_shared" [3, 2]) rC
      [2, 2] [3, 2] [2, 2] false false = false := by decide

/-- A dtype outside the table: `bfloat16` inputs with a `float16` accumulator. -/
theorem dtype_fails :
    gemmAdmits supportConservative agent (dense (.shared cta) "A_shared" [2, 2] .bf16)
      (dense (.shared cta) "B_shared" [2, 2] .bf16)
      (dense (.fragment cta) "C_local" [2, 2] .fp16)
      [2, 2] [2, 2] [2, 2] false false = false := by decide

/-! ## Operands of another CTA, and a rank agent -/

/-- `A` in the shared memory of another CTA (`⟨0, [1]⟩`) of the same rank. -/
theorem foreign_shared_A_fails :
    gemmAdmits supportConservative agent (dense (.shared ⟨0, [1]⟩) "A_shared" [2, 2]) sB rC
      [2, 2] [2, 2] [2, 2] false false = false := by decide

theorem foreign_shared_A_run_fails (σ : DistState) :
    (gemmContract supportConservative agent (dense (.shared ⟨0, [1]⟩) "A_shared" [2, 2]) sB rC
      [2, 2] [2, 2] [2, 2] false false false).run σ = none :=
  gemmContract_foreign_fails _ _ _ _ _ _ _ _ (fun c hc => by cases hc; decide) σ

/-- A whole rank runs no GEMM. -/
theorem rank_agent_fails (σ : DistState) :
    (gemmContract supportConservative (.rank 0) sA sB rC [2, 2] [2, 2] [2, 2]
      false false false).run σ = none :=
  gemmContract_foreign_fails _ _ _ _ _ _ _ _ (fun _ hc => by cases hc) σ

/-- The ss GEMM writes only cells of `C`. -/
theorem ss_writes_in_C (σ : DistState) :
    (gemmContract supportConservative agent sA sB rC [2, 2] [2, 2] [2, 2]
      false false false).writes σ ⊆ rC.cells :=
  gemmContract_writes_subset _ _ _ _ _ _ _ _ _ _ _ σ

/-! ## End-to-end `T.gemm` builder and library tests (#1548) -/

private def quotedGemms : Program := tilelang {
  @tilelang.jit def gemms(X, Y): {
    Out = T.empty([2, 2], T.float32);
    with T.Kernel(1, threads=128) as b: {
      T.gemm(A_shared, B_shared, C_local, policy=T.GemmWarpPolicy.FullRow, clear_accum=True);
      T.gemm(A_shared, B_shared, C_local[:, :]);
      T.gemm(A_big[0:k, :], B_shared, C_local);
      T.gemm(A_shared, B_shared, C_big[0:2, :]);
      T.gemm(A_big_frag[0:2, :], B_shared, C_local);
      T.gemm(A_shared, B_shared, C_unit[0, :, :]);
      T.gemm(A_shared, B_shared, C_stack[0, :, :]);
      T.gemm(A_shared, B_shared, C_unit_big[0, 0:2, :])
    }; return Out
  }
}

private def callFull : TileOpCall :=
  ⟨`T.gemm, [(`A, some (.ident `A_shared)), (`B, some (.ident `B_shared)),
    (`C, some (.ident `C_local)), (`transpose_A, none), (`transpose_B, none),
    (`policy, some (.ident `T.GemmWarpPolicy.FullRow)), (`clear_accum, some (.boolean true))]⟩

private def callFullSlice : TileOpCall :=
  ⟨`T.gemm, [(`A, some (.ident `A_shared)), (`B, some (.ident `B_shared)),
    (`C, some (.index `C_local [.slice none none, .slice none none])),
    (`transpose_A, none), (`transpose_B, none), (`policy, none), (`clear_accum, none)]⟩

private def callSharedSlice : TileOpCall :=
  ⟨`T.gemm, [(`A, some (.index `A_big [.slice (some (.integer 0)) (some (.ident `k)), .slice none none])),
    (`B, some (.ident `B_shared)), (`C, some (.ident `C_local)),
    (`transpose_A, none), (`transpose_B, none), (`policy, none), (`clear_accum, none)]⟩

private def callPrefixC : TileOpCall :=
  ⟨`T.gemm, [(`A, some (.ident `A_shared)), (`B, some (.ident `B_shared)),
    (`C, some (.index `C_big [.slice (some (.integer 0)) (some (.integer 2)), .slice none none])),
    (`transpose_A, none), (`transpose_B, none), (`policy, none), (`clear_accum, none)]⟩

private def callPrefixA : TileOpCall :=
  ⟨`T.gemm, [(`A, some (.index `A_big_frag [.slice (some (.integer 0)) (some (.integer 2)), .slice none none])),
    (`B, some (.ident `B_shared)), (`C, some (.ident `C_local)),
    (`transpose_A, none), (`transpose_B, none), (`policy, none), (`clear_accum, none)]⟩

private def callUnitPointC : TileOpCall :=
  ⟨`T.gemm, [(`A, some (.ident `A_shared)), (`B, some (.ident `B_shared)),
    (`C, some (.index `C_unit [.atIndex (.integer 0), .slice none none, .slice none none])),
    (`transpose_A, none), (`transpose_B, none), (`policy, none), (`clear_accum, none)]⟩

private def callNonUnitPointC : TileOpCall :=
  ⟨`T.gemm, [(`A, some (.ident `A_shared)), (`B, some (.ident `B_shared)),
    (`C, some (.index `C_stack [.atIndex (.integer 0), .slice none none, .slice none none])),
    (`transpose_A, none), (`transpose_B, none), (`policy, none), (`clear_accum, none)]⟩

private def callUnitPrefixC : TileOpCall :=
  ⟨`T.gemm, [(`A, some (.ident `A_shared)), (`B, some (.ident `B_shared)),
    (`C, some (.index `C_unit_big [.atIndex (.integer 0),
      .slice (some (.integer 0)) (some (.integer 2)), .slice none none])),
    (`transpose_A, none), (`transpose_B, none), (`policy, none), (`clear_accum, none)]⟩

private def callUnbound : TileOpCall :=
  ⟨`T.gemm, [(`A, some (.ident `Missing)), (`B, some (.ident `B_shared)),
    (`C, some (.ident `C_local)), (`transpose_A, none), (`transpose_B, none),
    (`policy, none), (`clear_accum, none)]⟩

private def callOobSlice : TileOpCall :=
  ⟨`T.gemm, [(`A, some (.ident `A_shared)), (`B, some (.ident `B_shared)),
    (`C, some (.index `C_local [.slice (some (.integer 0)) (some (.integer 5)), .slice none none])),
    (`transpose_A, none), (`transpose_B, none), (`policy, none), (`clear_accum, none)]⟩

private def callBadPolicy : TileOpCall :=
  ⟨`T.gemm, [(`A, some (.ident `A_shared)), (`B, some (.ident `B_shared)),
    (`C, some (.ident `C_local)), (`transpose_A, none), (`transpose_B, none),
    (`policy, some (.integer 7)), (`clear_accum, none)]⟩

#guard quotedGemms.accepted
#guard quotedGemms.tileOps.toOption ==
  some [callFull, callFullSlice, callSharedSlice, callPrefixC, callPrefixA,
    callUnitPointC, callNonUnitPointC, callUnitPrefixC]

private def env : List (Lean.Name × Expr.Scalar) :=
  [ (`A_shared, .region sA),
    (`B_shared, .region sB),
    (`A_big, .region sABig),
    (`A_big_frag, .region rABig),
    (`C_local, .region rC),
    (`C_big, .region rCBig),
    (`C_unit, .region rCUnit),
    (`C_stack, .region rCStack),
    (`C_unit_big, .region rCUnitBig),
    (`k, .integer 2) ]

/-- `T.gemm(A_shared, B_shared, C_local, policy=T.GemmWarpPolicy.FullRow, clear_accum=True)`
builds `.ok k` and runs from every state. -/
theorem builder_full_runs (σ : DistState) :
    ∃ k, gemmBuilder supportConservative agent env callFull = .ok k ∧
      (k.run σ).isSome ∧
      (TileOpCall.run (gemmLibrary supportConservative) agent env callFull σ).isSome := by
  refine ⟨gemmContract supportConservative agent sA sB rC [2, 2] [2, 2] [2, 2] false false true,
    rfl, ss_runs σ true, ?_⟩
  rw [TileOpCall.run_of_build rfl (hk := rfl) σ]
  exact ss_runs σ true

/-- End-to-end read through `gemmLibrary`: `T.gemm(..., clear_accum=True)` writes `gemmDot` to
`C[1, 0]`. -/
theorem builder_full_read (σ : DistState) :
    ∃ σ', TileOpCall.run (gemmLibrary supportConservative) agent env callFull σ = some σ' ∧
      σ'.cell (rC.addrAt [1, 0]) = accumCell .fp32 (0 + gemmDot sA sB false false 2 1 0 σ) := by
  rw [TileOpCall.run_of_build rfl (hk := rfl) σ]
  exact ss_read σ

/-- `T.gemm(A_shared, B_shared, C_local[:, :])` builds `.ok k` and runs from every state. -/
theorem builder_full_slice_runs (σ : DistState) :
    ∃ k, gemmBuilder supportConservative agent env callFullSlice = .ok k ∧
      (k.run σ).isSome ∧
      (TileOpCall.run (gemmLibrary supportConservative) agent env callFullSlice σ).isSome := by
  refine ⟨gemmContract supportConservative agent sA sB rC [2, 2] [2, 2] [2, 2] false false false,
    rfl, ss_runs σ false, ?_⟩
  rw [TileOpCall.run_of_build rfl (hk := rfl) σ]
  exact ss_runs σ false

/-- `T.gemm(A_big[0:k, :], B_shared, C_local)` with `A_big` shared (4 × 2) and `k = 2` builds
`.ok k` and runs from every state. -/
theorem builder_shared_slice_runs (σ : DistState) :
    ∃ k, gemmBuilder supportConservative agent env callSharedSlice = .ok k ∧
      (k.run σ).isSome ∧
      (TileOpCall.run (gemmLibrary supportConservative) agent env callSharedSlice σ).isSome := by
  have hrun : ((gemmContract supportConservative agent (prefix2x2 sABig) sB rC
      [4, 2] [2, 2] [2, 2] false false false).run σ).isSome :=
    (gemmContract_run_isSome _ _ _ _ _ _ _ _ _ _ _ σ).trans (by decide)
  refine ⟨gemmContract supportConservative agent (prefix2x2 sABig) sB rC
      [4, 2] [2, 2] [2, 2] false false false, rfl, hrun, ?_⟩
  rw [TileOpCall.run_of_build rfl (hk := rfl) σ]
  exact hrun

/-- `T.gemm(A_shared, B_shared, C_big[0:2, :])` with `C_big` a 4 × 2 fragment resolves in
`gemmBuilder` to `.ok k` and is refused by `gemmContract` (`k.run σ = none` via
`gemmContract_partial_fragment_fails`), so `TileOpCall.run = none`. -/
theorem builder_prefix_slice_C_reaches_contract_and_fails (σ : DistState) :
    (∃ k, gemmBuilder supportConservative agent env callPrefixC = .ok k ∧ k.run σ = none) ∧
    TileOpCall.run (gemmLibrary supportConservative) agent env callPrefixC σ = none := by
  have hfail : (gemmContract supportConservative agent sA sB (prefix2x2 rCBig)
      [2, 2] [2, 2] [4, 2] false false false).run σ = none :=
    gemmContract_partial_fragment_fails _ _ _ _ _ (by decide) σ
  refine ⟨⟨_, rfl, hfail⟩, ?_⟩
  exact (TileOpCall.run_of_build rfl (hk := rfl) σ).trans hfail

/-- `T.gemm(A_big_frag[0:2, :], B_shared, C_local)` with `A_big_frag` a 4 × 2 fragment resolves
in `gemmBuilder` to `.ok k` and is refused by `gemmContract` (`k.run σ = none`). -/
theorem builder_prefix_slice_A_reaches_contract_and_fails (σ : DistState) :
    (∃ k, gemmBuilder supportConservative agent env callPrefixA = .ok k ∧ k.run σ = none) ∧
    TileOpCall.run (gemmLibrary supportConservative) agent env callPrefixA σ = none := by
  have hfail : (gemmContract supportConservative agent (prefix2x2 rABig) sB rC
      [4, 2] [2, 2] [2, 2] false false false).run σ = none :=
    gemmContract_partial_fragment_fails _ _ _ _ _ (by decide) σ
  refine ⟨⟨_, rfl, hfail⟩, ?_⟩
  exact (TileOpCall.run_of_build rfl (hk := rfl) σ).trans hfail

/-- Positive control (#1548 review option (a)): a `[1, 2, 2]` fragment indexed as
`C_unit[0, :, :]` drops its point-indexed extent-1 axis in `gemmAllocShape`, so `gemmAdmits = true`. -/
theorem unit_axis_point_index_admitted :
    (match gemmOperand env (callUnitPointC.operand? `C) with
      | .ok (c, allocC) => gemmAdmits supportConservative agent sA sB c [2, 2] [2, 2] allocC false false
      | .error _ => false) = true := by decide

/-- Positive control (#1548 review option (a)): `T.gemm(A_shared, B_shared, C_unit[0, :, :])`
with `C_unit` allocated `[1, 2, 2]` builds `.ok k` and runs from every state, matching pinned
`_gemm_dense_slots` / `is_full_region`. -/
theorem builder_unit_axis_point_index_runs (σ : DistState) :
    ∃ k, gemmBuilder supportConservative agent env callUnitPointC = .ok k ∧
      (k.run σ).isSome ∧
      (TileOpCall.run (gemmLibrary supportConservative) agent env callUnitPointC σ).isSome := by
  have hrun : ((gemmContract supportConservative agent sA sB (prefix2x2 rCUnit)
      [2, 2] [2, 2] [2, 2] false false false).run σ).isSome :=
    (gemmContract_run_isSome _ _ _ _ _ _ _ _ _ _ _ σ).trans (by decide)
  refine ⟨gemmContract supportConservative agent sA sB (prefix2x2 rCUnit)
      [2, 2] [2, 2] [2, 2] false false false, rfl, hrun, ?_⟩
  rw [TileOpCall.run_of_build rfl (hk := rfl) σ]
  exact hrun

/-- Reverse control (#1548 review option (a)): a point index on an axis of extent `> 1`
(`C_stack[0, :, :]` on a `[2, 2, 2]` fragment) keeps extent `2` in `gemmAllocShape` (`[2, 2, 2]`),
so `gemmAdmits = false`, `gemmBuilder` resolves to `.ok k`, and `gemmContract` refuses it via
`gemmContract_partial_fragment_fails`. -/
theorem builder_nonunit_axis_point_index_fails (σ : DistState) :
    (match gemmOperand env (callNonUnitPointC.operand? `C) with
      | .ok (c, allocC) => gemmAdmits supportConservative agent sA sB c [2, 2] [2, 2] allocC false false
      | .error _ => true) = false ∧
    (∃ k, gemmBuilder supportConservative agent env callNonUnitPointC = .ok k ∧ k.run σ = none) ∧
    TileOpCall.run (gemmLibrary supportConservative) agent env callNonUnitPointC σ = none := by
  have hfail : (gemmContract supportConservative agent sA sB (prefix2x2 rCStack)
      [2, 2] [2, 2] [2, 2, 2] false false false).run σ = none :=
    gemmContract_partial_fragment_fails _ _ _ _ _ (by decide) σ
  refine ⟨by decide, ⟨_, rfl, hfail⟩, ?_⟩
  exact (TileOpCall.run_of_build rfl (hk := rfl) σ).trans hfail

/-- Reverse control: dropping a leading unit axis still refuses a prefix slice on the next axis
(`C_unit_big[0, 0:2, :]` on a `[1, 4, 2]` fragment yields `allocC = [4, 2]` and fails). -/
theorem builder_unit_axis_prefix_slice_fails (σ : DistState) :
    (∃ k, gemmBuilder supportConservative agent env callUnitPrefixC = .ok k ∧ k.run σ = none) ∧
    TileOpCall.run (gemmLibrary supportConservative) agent env callUnitPrefixC σ = none := by
  have hfail : (gemmContract supportConservative agent sA sB (prefix2x2 rCUnitBig)
      [2, 2] [2, 2] [4, 2] false false false).run σ = none :=
    gemmContract_partial_fragment_fails _ _ _ _ _ (by decide) σ
  refine ⟨⟨_, rfl, hfail⟩, ?_⟩
  exact (TileOpCall.run_of_build rfl (hk := rfl) σ).trans hfail

/-- An unbound buffer errors in `gemmBuilder` and fails `TileOpCall.run`. -/
theorem builder_unbound_fails (σ : DistState) :
    (∃ e, gemmBuilder supportConservative agent env callUnbound = .error e) ∧
    TileOpCall.run (gemmLibrary supportConservative) agent env callUnbound σ = none :=
  ⟨⟨_, rfl⟩, TileOpCall.run_of_build_error rfl (he := rfl) σ⟩

/-- An out-of-bounds slice errors in `gemmBuilder` and fails `TileOpCall.run`. -/
theorem builder_oob_slice_fails (σ : DistState) :
    (∃ e, gemmBuilder supportConservative agent env callOobSlice = .error e) ∧
    TileOpCall.run (gemmLibrary supportConservative) agent env callOobSlice σ = none :=
  ⟨⟨_, rfl⟩, TileOpCall.run_of_build_error rfl (he := rfl) σ⟩

/-- A bogus non-policy `policy` argument errors in `gemmBuilder` and fails `TileOpCall.run`. -/
theorem builder_bad_policy_fails (σ : DistState) :
    (∃ e, gemmBuilder supportConservative agent env callBadPolicy = .error e) ∧
    TileOpCall.run (gemmLibrary supportConservative) agent env callBadPolicy σ = none :=
  ⟨⟨_, rfl⟩, TileOpCall.run_of_build_error rfl (he := rfl) σ⟩

#axiomsClean ss_runs
#axiomsClean foreign_shared_A_fails
#axiomsClean foreign_shared_A_run_fails
#axiomsClean rank_agent_fails
#axiomsClean ss_writes_in_C
#axiomsClean ss_read
#axiomsClean ss_frame
#axiomsClean ss_supported
#axiomsClean full_fragment_admitted
#axiomsClean rs_full_fragment_admitted
#axiomsClean shared_prefix_slice_admitted
#axiomsClean shared_prefix_slice_runs
#axiomsClean sr_fails
#axiomsClean rr_fails
#axiomsClean rs_transA_fails
#axiomsClean global_operand_fails
#axiomsClean partial_fragment_fails
#axiomsClean prefix_slice_C_fails
#axiomsClean prefix_slice_A_fragment_fails
#axiomsClean prefix_slice_B_fragment_fails
#axiomsClean col_slice_C_fails
#axiomsClean overlap_fails
#axiomsClean overlap_only_fails
#axiomsClean overlap_only_twin_admitted
#axiomsClean shape_fails
#axiomsClean dtype_fails
#axiomsClean builder_full_runs
#axiomsClean builder_full_read
#axiomsClean builder_full_slice_runs
#axiomsClean builder_shared_slice_runs
#axiomsClean builder_prefix_slice_C_reaches_contract_and_fails
#axiomsClean builder_prefix_slice_A_reaches_contract_and_fails
#axiomsClean unit_axis_point_index_admitted
#axiomsClean builder_unit_axis_point_index_runs
#axiomsClean builder_nonunit_axis_point_index_fails
#axiomsClean builder_unit_axis_prefix_slice_fails
#axiomsClean builder_unbound_fails
#axiomsClean builder_oob_slice_fails
#axiomsClean builder_bad_policy_fails
#axiomsClean VeriTile.TileLang.Expr.denseAxes_extents
#axiomsClean VeriTile.TileLang.Expr.Region.isFull_iff
#axiomsClean VeriTile.TileLang.Expr.Region.extents_of_isFull
#axiomsClean VeriTile.TileLang.Expr.Region.isFull_implies_isDense
#axiomsClean VeriTile.TileLang.Expr.Region.isFull_self_of_isDense
#axiomsClean VeriTile.TileLang.Ops.gemmContract_sound
#axiomsClean VeriTile.TileLang.Ops.gemmContract_read
#axiomsClean VeriTile.TileLang.Ops.gemmContract_run_isSome
#axiomsClean VeriTile.TileLang.Ops.gemmContract_unsupported_fails
#axiomsClean VeriTile.TileLang.Ops.gemmContract_space_fails
#axiomsClean VeriTile.TileLang.Ops.gemmContract_partial_fragment_fails
#axiomsClean VeriTile.TileLang.Ops.gemmContract_overlap_fails
#axiomsClean VeriTile.TileLang.Ops.gemmContract_foreign_fails
#axiomsClean VeriTile.TileLang.Ops.gemmContract_writes_subset
#axiomsClean VeriTile.TileLang.Ops.gemmOperand_ident
#axiomsClean VeriTile.TileLang.Ops.gemmOperand_index
#axiomsClean VeriTile.TileLang.Ops.gemmBuilder_ok
#axiomsClean VeriTile.TileLang.Ops.supportConservative_iff
/--
info: Trust assumptions used by VeriTile.TileLang.Ops.gemmContract_sound:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Ops.gemmContract_sound
/--
info: Trust assumptions used by ss_read:
  none
-/
#guard_msgs in #print_trust_assumptions ss_read
/--
info: Trust assumptions used by builder_full_read:
  none
-/
#guard_msgs in #print_trust_assumptions builder_full_read
/--
info: Trust assumptions used by builder_prefix_slice_C_reaches_contract_and_fails:
  none
-/
#guard_msgs in #print_trust_assumptions builder_prefix_slice_C_reaches_contract_and_fails
/--
info: Trust assumptions used by builder_unit_axis_point_index_runs:
  none
-/
#guard_msgs in #print_trust_assumptions builder_unit_axis_point_index_runs
/--
info: Trust assumptions used by builder_nonunit_axis_point_index_fails:
  none
-/
#guard_msgs in #print_trust_assumptions builder_nonunit_axis_point_index_fails

end TileLangGemmTests
