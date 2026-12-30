import VeriTile.TileLang.Scale.TileOriginCopy
import VeriTile.TileLang.Ops.GemmSupportConservative

/-! Unit tests and negative controls for `VeriTile.TileLang.Scale.TileOriginCopy` (`#2596`).

Covers:
1. Positive CTA `.tileScale` point-origin copies (`global -> shared`, `shared -> global`),
   contrasted against existing `Ops.libraryAt .tileScale` failing with
   `"tile contract precondition failed"` on the same point-origin statement.
2. Exact agreement with `Ops.copyBuilder` on whole-to-whole (`fragment -> shared`), explicit slice
   (`global[0:2, 0:2] -> shared`), and same-dtype scalar-to-scalar (`A[0, 0] -> B[0, 0]`) copies.
3. Fail-closed refusals on non-CTA agents (`.thread`, `.group`, `.rank`), peer operands
   (`src_pe`, `dst_pe`), tile-origin rank mismatch, out-of-bounds origin, and `.tileScale`
   scalar-to-scalar dtype mismatch. -/

namespace VeriTile.Tests.TileScaleTileOriginCopy
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec
open VeriTile.TileLang.Scale.TileOriginCopy
open VeriTile.Triton (MemCell TileDType RoundingModel)

private def testCta : Cta := ⟨0, [0]⟩

private def testWorker : Worker :=
  ⟨{ mode := .tileScale
     rounding := .triv
     support := Ops.supportConservative
     allocs := []
     cta := testCta },
   none⟩

private def testThreadWorker : Worker :=
  { testWorker with thread := some (0, 0) }

private def regG (name : String) (shape : List Nat) (dt : TileDType) : Expr.Region :=
  ⟨⟨.global 0, ⟨name⟩, 0⟩, Expr.denseAxes shape, dt, Bool.false⟩

private def regS (name : String) (shape : List Nat) (dt : TileDType) : Expr.Region :=
  ⟨⟨.shared testCta, ⟨name⟩, 0⟩, Expr.denseAxes shape, dt, Bool.false⟩

private def regF (name : String) (shape : List Nat) (dt : TileDType) : Expr.Region :=
  ⟨⟨.fragment testCta, ⟨name⟩, 0⟩, Expr.denseAxes shape, dt, Bool.false⟩

private def testNames : List (Name × Expr.Scalar) :=
  [(`A, .region (regG "A" [4, 4] .fp16)),
   (`B, .region (regG "B" [4, 4] .fp32)),
   (`C, .region (regG "C" [4, 4] .fp16)),
   (`A_shared, .region (regS "A_shared" [2, 2] .fp16)),
   (`C_shared, .region (regS "C_shared" [2, 2] .fp16)),
   (`C_local, .region (regF "C_local" [2, 2] .fp32)),
   (`r0, .integer 2),
   (`c0, .integer 2)]

private noncomputable def initMem : DistState :=
  let s0 : DistState := DistState.single default
  let aBase : Addr := ⟨.global 0, ⟨"A"⟩, 0⟩
  -- Populate A[2:4, 2:4] (offsets 10, 11, 14, 15 in 4x4 row-major) with 1, 2, 3, 4.
  let s1 := s0.putCell { aBase with offset := 10 } (Ops.floatCell .fp16 (some 1))
  let s2 := s1.putCell { aBase with offset := 11 } (Ops.floatCell .fp16 (some 2))
  let s3 := s2.putCell { aBase with offset := 14 } (Ops.floatCell .fp16 (some 3))
  s3.putCell { aBase with offset := 15 } (Ops.floatCell .fp16 (some 4))

private noncomputable def initFrame : Expr.Frame :=
  ⟨initMem, testNames, [`A, `B, `C, `A_shared, `C_shared, `C_local], some (.real .triv)⟩

private noncomputable def ctaLib : Ops.Library :=
  ctaLibraryWithTileOriginCopy .tileScale Ops.supportConservative .triv

private noncomputable def origLib : Ops.Library :=
  Ops.libraryAt .tileScale Ops.supportConservative .triv

private def copyGlobalToSharedOrigin : Statement :=
  .invoke `T.copy
    [.pos (.index `A [.atIndex (.ident `r0), .atIndex (.ident `c0)]),
     .pos (.ident `A_shared)]

private def copySharedToGlobalOrigin : Statement :=
  .invoke `T.copy
    [.pos (.ident `A_shared),
     .pos (.index `C [.atIndex (.ident `r0), .atIndex (.ident `c0)])]

private def copyFragmentToSharedWhole : Statement :=
  .invoke `T.copy [.pos (.ident `C_local), .pos (.ident `C_shared)]

private def copyExplicitSlice : Statement :=
  .invoke `T.copy
    [.pos (.index `A [.slice (some (.integer 2)) (some (.integer 4)),
                      .slice (some (.integer 2)) (some (.integer 4))]),
     .pos (.ident `A_shared)]

/-! ## 1. Positive CTA point-origin copies vs existing `Ops.libraryAt .tileScale` failure -/

/-- CTA `.tileScale` point-origin `global -> shared` succeeds under `ctaLibraryWithTileOriginCopy`,
copies the exact 2x2 subtile `A[2:4, 2:4]` into `A_shared`, and preserves cells outside
`A_shared`. -/
theorem cta_point_origin_global_to_shared_ok :
    ∃ f', (stmtFx testWorker copyGlobalToSharedOrigin ctaLib).run initFrame = .ok f' ∧
      f'.memory.cell ⟨.shared testCta, ⟨"A_shared"⟩, 0⟩ = Ops.floatCell .fp16 (some 1) ∧
      f'.memory.cell ⟨.shared testCta, ⟨"A_shared"⟩, 1⟩ = Ops.floatCell .fp16 (some 2) ∧
      f'.memory.cell ⟨.shared testCta, ⟨"A_shared"⟩, 2⟩ = Ops.floatCell .fp16 (some 3) ∧
      f'.memory.cell ⟨.shared testCta, ⟨"A_shared"⟩, 3⟩ = Ops.floatCell .fp16 (some 4) ∧
      f'.memory.cell ⟨.global 0, ⟨"C"⟩, 10⟩ = initMem.cell ⟨.global 0, ⟨"C"⟩, 10⟩ := by
  let srcReg : Expr.Region := ⟨⟨.global 0, ⟨"A"⟩, 10⟩, [⟨2, 4⟩, ⟨2, 1⟩], .fp16, Bool.false⟩
  let dstReg : Expr.Region := regS "A_shared" [2, 2] .fp16
  let call : TileOpCall :=
    ⟨`T.copy, [(`src, some (.index `A [.atIndex (.ident `r0), .atIndex (.ident `c0)])),
               (`dst, some (.ident `A_shared)),
               (`coalesced_width, none), (`disable_tma, none), (`eviction_policy, none),
               (`prefer_instruction, none), (`src_pe, none), (`dst_pe, none)]⟩
  have htop : copyGlobalToSharedOrigin.tileOpAt .tileScale = .ok call := rfl
  have h1 : Ops.copySide .tileLang testNames
      (some (.index `A [.atIndex (.ident `r0), .atIndex (.ident `c0)]))
      (some (.ident `A_shared)) = .ok srcReg := by
    refine copySide_origin2_ok (bufName := `A) (tileName := `A_shared)
      (buf := regG "A" [4, 4] .fp16) (tile := dstReg)
      (i0 := 2) (i1 := 2) (t0 := 2) (t1 := 2) rfl rfl rfl rfl rfl ?_
    decide
  have h2 : Ops.copySide .tileLang testNames
      (some (.ident `A_shared))
      (some (.index `A [.atIndex (.ident `r0), .atIndex (.ident `c0)])) = .ok dstReg :=
    copySide_ident_ok .tileLang rfl _
  have hcf : contractFor testWorker.toContext initFrame copyGlobalToSharedOrigin
      testWorker.agent ctaLib = .ok (Ops.copyContract .triv (.cta testCta) srcReg dstReg) := by
    have hbuild := ctaTileOriginCopyBuilder_ok .tileScale .triv testCta testNames
      (c := call) rfl rfl h1 h2 rfl
    simp only [contractFor, testWorker, htop, ctaLib, ctaLibraryWithTileOriginCopy,
      Worker.agent, initFrame, bind, Except.bind]
    exact hbuild
  have hadm : Ops.copyAdmits (.cta testCta) srcReg dstReg = Bool.true := by decide
  let k := Ops.copyContract .triv (.cta testCta) srcReg dstReg
  have hrun : k.run initMem = some (k.effect initMem) :=
    Ops.Contract.run_eq_some_of_pre k hadm
  refine ⟨{ initFrame with memory := k.effect initMem }, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · change (invokeFx testWorker copyGlobalToSharedOrigin ctaLib).run initFrame = _
    dsimp only [invokeFx]
    rw [hcf]
    simp only [applyContract, initFrame, hrun, k, bind, Except.bind, pure, Except.pure]
  · have hr := Ops.copyContract_read_expand (.cta testCta) hrun (j := [0, 0]) (by decide)
    simpa [srcReg, dstReg, regS, initMem, Ops.copyCell, Ops.floatCell, Expr.storeCell,
      VeriTile.Triton.RoundingModel.triv] using hr
  · have hr := Ops.copyContract_read_expand (.cta testCta) hrun (j := [0, 1]) (by decide)
    simpa [srcReg, dstReg, regS, initMem, Ops.copyCell, Ops.floatCell, Expr.storeCell,
      VeriTile.Triton.RoundingModel.triv] using hr
  · have hr := Ops.copyContract_read_expand (.cta testCta) hrun (j := [1, 0]) (by decide)
    simpa [srcReg, dstReg, regS, initMem, Ops.copyCell, Ops.floatCell, Expr.storeCell,
      VeriTile.Triton.RoundingModel.triv] using hr
  · have hr := Ops.copyContract_read_expand (.cta testCta) hrun (j := [1, 1]) (by decide)
    simpa [srcReg, dstReg, regS, initMem, Ops.copyCell, Ops.floatCell, Expr.storeCell,
      VeriTile.Triton.RoundingModel.triv] using hr
  · refine (Ops.copyContract_sound .triv (.cta testCta) srcReg dstReg).frame hrun fun hw => ?_
    have hsub := Ops.copyContract_writes_subset .triv (.cta testCta) srcReg dstReg initMem hw
    have hsp := Expr.Region.space_of_mem_cells hsub
    simp [dstReg, regS] at hsp

/-- Existing `Ops.libraryAt .tileScale` fails the exact same CTA point-origin `T.copy` with
`"tile contract precondition failed"` because `Ops.copySide .tileScale` selects a 0D point. -/
theorem existing_libraryAt_tileScale_point_origin_fails :
    (stmtFx testWorker copyGlobalToSharedOrigin origLib).run initFrame =
      .error "tile contract precondition failed" := by
  let ptReg : Expr.Region := ⟨⟨.global 0, ⟨"A"⟩, 10⟩, [], .fp16, Bool.false⟩
  let dstReg : Expr.Region := regS "A_shared" [2, 2] .fp16
  let call : TileOpCall :=
    ⟨`T.copy, [(`src, some (.index `A [.atIndex (.ident `r0), .atIndex (.ident `c0)])),
               (`dst, some (.ident `A_shared)),
               (`coalesced_width, none), (`disable_tma, none), (`eviction_policy, none),
               (`prefer_instruction, none), (`src_pe, none), (`dst_pe, none)]⟩
  have htop : copyGlobalToSharedOrigin.tileOpAt .tileScale = .ok call := rfl
  have h1 : Ops.copySide .tileScale testNames
      (some (.index `A [.atIndex (.ident `r0), .atIndex (.ident `c0)]))
      (some (.ident `A_shared)) = .ok ptReg := by
    refine copySide_tileScale_point2_ok (bufName := `A) (buf := regG "A" [4, 4] .fp16)
      (i0 := 2) (i1 := 2) rfl rfl rfl ?_ _
    decide
  have h2 : Ops.copySide .tileScale testNames
      (some (.ident `A_shared))
      (some (.index `A [.atIndex (.ident `r0), .atIndex (.ident `c0)])) = .ok dstReg :=
    copySide_ident_ok .tileScale rfl _
  have hcf : contractFor testWorker.toContext initFrame copyGlobalToSharedOrigin
      testWorker.agent origLib = .ok (Ops.copyContract .triv (.cta testCta) ptReg dstReg) := by
    have hcb : Ops.copyBuilder .tileScale .triv (.cta testCta) testNames call =
        .ok (Ops.copyContract .triv (.cta testCta) ptReg dstReg) := by
      unfold Ops.copyBuilder
      have hpe1 : call.operand? `src_pe = none := rfl
      have hpe2 : call.operand? `dst_pe = none := rfl
      have hsrc : call.operand? `src = some (.index `A [.atIndex (.ident `r0), .atIndex (.ident `c0)]) := rfl
      have hdst : call.operand? `dst = some (.ident `A_shared) := rfl
      simp only [hpe1, hpe2, hsrc, hdst, Option.isSome_none, Bool.or_self, Bool.false_eq_true,
        ↓reduceIte, h1, h2, bind, Except.bind, pure, Except.pure]
      rfl
    simp only [contractFor, testWorker, htop, origLib, Ops.libraryAt, Worker.agent, initFrame,
      bind, Except.bind]
    exact hcb
  have hnone : (Ops.copyContract .triv (.cta testCta) ptReg dstReg).run initMem = none :=
    Ops.Contract.run_eq_none_of_not_pre _ (by decide)
  change (invokeFx testWorker copyGlobalToSharedOrigin origLib).run initFrame = _
  dsimp only [invokeFx]
  rw [hcf]
  simp only [applyContract, initFrame, hnone, bind, Except.bind]
  rfl

/-- CTA `.tileScale` point-origin `shared -> global` (`A_shared -> C[2, 2]`) builds the exact
2x2 slice `C[2:4, 2:4]` contract. -/
theorem cta_point_origin_shared_to_global_builds :
    contractFor testWorker.toContext initFrame copySharedToGlobalOrigin testWorker.agent ctaLib =
      .ok (Ops.copyContract .triv (.cta testCta)
        (regS "A_shared" [2, 2] .fp16)
        ⟨⟨.global 0, ⟨"C"⟩, 10⟩, [⟨2, 4⟩, ⟨2, 1⟩], .fp16, Bool.false⟩) := by
  let call : TileOpCall :=
    ⟨`T.copy, [(`src, some (.ident `A_shared)),
               (`dst, some (.index `C [.atIndex (.ident `r0), .atIndex (.ident `c0)])),
               (`coalesced_width, none), (`disable_tma, none), (`eviction_policy, none),
               (`prefer_instruction, none), (`src_pe, none), (`dst_pe, none)]⟩
  have htop : copySharedToGlobalOrigin.tileOpAt .tileScale = .ok call := rfl
  have h1 : Ops.copySide .tileLang testNames
      (some (.ident `A_shared))
      (some (.index `C [.atIndex (.ident `r0), .atIndex (.ident `c0)])) =
      .ok (regS "A_shared" [2, 2] .fp16) :=
    copySide_ident_ok .tileLang rfl _
  have h2 : Ops.copySide .tileLang testNames
      (some (.index `C [.atIndex (.ident `r0), .atIndex (.ident `c0)]))
      (some (.ident `A_shared)) =
      .ok ⟨⟨.global 0, ⟨"C"⟩, 10⟩, [⟨2, 4⟩, ⟨2, 1⟩], .fp16, Bool.false⟩ := by
    refine copySide_origin2_ok (bufName := `C) (tileName := `A_shared)
      (buf := regG "C" [4, 4] .fp16) (tile := regS "A_shared" [2, 2] .fp16)
      (i0 := 2) (i1 := 2) (t0 := 2) (t1 := 2) rfl rfl rfl rfl rfl ?_
    decide
  have hbuild := ctaTileOriginCopyBuilder_ok .tileScale .triv testCta testNames
    (c := call) rfl rfl h1 h2 rfl
  simp only [contractFor, testWorker, htop, ctaLib, ctaLibraryWithTileOriginCopy,
    Worker.agent, initFrame, bind, Except.bind]
  exact hbuild

/-! ## 2. Exact agreement with `Ops.copyBuilder` on non-origin copies -/

/-- On whole-to-whole (`C_local -> C_shared`) and explicit slice (`A[2:4, 2:4] -> A_shared`),
`ctaLibraryWithTileOriginCopy` agrees identically with `Ops.libraryAt`. -/
theorem cta_agrees_with_libraryAt_non_origin :
    contractFor testWorker.toContext initFrame copyFragmentToSharedWhole testWorker.agent ctaLib =
      contractFor testWorker.toContext initFrame copyFragmentToSharedWhole testWorker.agent origLib ∧
    contractFor testWorker.toContext initFrame copyExplicitSlice testWorker.agent ctaLib =
      contractFor testWorker.toContext initFrame copyExplicitSlice testWorker.agent origLib := by
  let callW : TileOpCall :=
    ⟨`T.copy, [(`src, some (.ident `C_local)), (`dst, some (.ident `C_shared)),
               (`coalesced_width, none), (`disable_tma, none), (`eviction_policy, none),
               (`prefer_instruction, none), (`src_pe, none), (`dst_pe, none)]⟩
  let callS : TileOpCall :=
    ⟨`T.copy, [(`src, some (.index `A [.slice (some (.integer 2)) (some (.integer 4)),
                                       .slice (some (.integer 2)) (some (.integer 4))])),
               (`dst, some (.ident `A_shared)),
               (`coalesced_width, none), (`disable_tma, none), (`eviction_policy, none),
               (`prefer_instruction, none), (`src_pe, none), (`dst_pe, none)]⟩
  have hW : copyFragmentToSharedWhole.tileOpAt .tileScale = .ok callW := rfl
  have hS : copyExplicitSlice.tileOpAt .tileScale = .ok callS := rfl
  constructor
  · simp only [contractFor, testWorker, hW, ctaLib, origLib, ctaLibraryWithTileOriginCopy,
      Ops.libraryAt, Worker.agent, initFrame, bind, Except.bind]
    exact ctaTileOriginCopyBuilder_eq_copyBuilder_nonOrigin .tileScale .triv testCta testNames rfl rfl
  · simp only [contractFor, testWorker, hS, ctaLib, origLib, ctaLibraryWithTileOriginCopy,
      Ops.libraryAt, Worker.agent, initFrame, bind, Except.bind]
    exact ctaTileOriginCopyBuilder_eq_copyBuilder_nonOrigin .tileScale .triv testCta testNames rfl rfl

/-! ## 3. Fail-closed negative controls -/

/-- Non-CTA agents (`.thread`, `.group`, `.rank`) are refused fail-closed with
`ctaOnlyTileOriginRefusal`. -/
theorem non_cta_agents_refused :
    (stmtFx testThreadWorker copyGlobalToSharedOrigin ctaLib).run initFrame =
      .error ctaOnlyTileOriginRefusal ∧
    ctaTileOriginCopyBuilder .tileScale .triv (.group testCta 0) testNames
      ⟨`T.copy, [(`src, some (.ident `C_local)), (`dst, some (.ident `C_shared))]⟩ =
      .error ctaOnlyTileOriginRefusal ∧
    ctaTileOriginCopyBuilder .tileScale .triv (.rank 0) testNames
      ⟨`T.copy, [(`src, some (.ident `C_local)), (`dst, some (.ident `C_shared))]⟩ =
      .error ctaOnlyTileOriginRefusal := by
  let call : TileOpCall :=
    ⟨`T.copy, [(`src, some (.index `A [.atIndex (.ident `r0), .atIndex (.ident `c0)])),
               (`dst, some (.ident `A_shared)),
               (`coalesced_width, none), (`disable_tma, none), (`eviction_policy, none),
               (`prefer_instruction, none), (`src_pe, none), (`dst_pe, none)]⟩
  have htop : copyGlobalToSharedOrigin.tileOpAt .tileScale = .ok call := rfl
  refine ⟨?_, rfl, rfl⟩
  change (invokeFx testThreadWorker copyGlobalToSharedOrigin ctaLib).run initFrame = _
  dsimp only [invokeFx, contractFor]
  rw [show testThreadWorker.toContext.mode = .tileScale from rfl, htop]
  rfl

/-- Peer operands (`src_pe`, `dst_pe`) are refused with `"T.copy: peer transfer requires a
communication step"`. -/
theorem peer_copy_refused :
    ctaTileOriginCopyBuilder .tileScale .triv (.cta testCta) testNames
      ⟨`T.copy, [(`src, some (.ident `A_shared)), (`dst, some (.ident `C_shared)),
                 (`dst_pe, some (.integer 1))]⟩ =
      .error "T.copy: peer transfer requires a communication step" ∧
    ctaTileOriginCopyBuilder .tileScale .triv (.cta testCta) testNames
      ⟨`T.copy, [(`src, some (.ident `A_shared)), (`dst, some (.ident `C_shared)),
                 (`src_pe, some (.integer 1))]⟩ =
      .error "T.copy: peer transfer requires a communication step" :=
  ⟨ctaTileOriginCopyBuilder_peer_error .tileScale .triv testCta testNames rfl,
   ctaTileOriginCopyBuilder_peer_error .tileScale .triv testCta testNames rfl⟩

/-- Tile-origin rank mismatch, out-of-bounds origin, and `.tileScale` scalar-to-scalar dtype
mismatch are all refused fail-closed. -/
theorem malformed_copies_refused :
    -- 1D origin on 2D A opposite 2D A_shared -> rank mismatch
    ctaTileOriginCopyBuilder .tileScale .triv (.cta testCta) testNames
      ⟨`T.copy, [(`src, some (.index `A [.atIndex (.integer 0)])),
                 (`dst, some (.ident `A_shared))]⟩ =
      .error "T.copy: tile origin rank mismatch" ∧
    -- Out-of-bounds origin A[3, 0] with 2x2 tile on [4, 4] A -> Region.select error
    ctaTileOriginCopyBuilder .tileScale .triv (.cta testCta) testNames
      ⟨`T.copy, [(`src, some (.index `A [.atIndex (.integer 3), .atIndex (.integer 0)])),
                 (`dst, some (.ident `A_shared))]⟩ =
      .error "slice outside region" ∧
    -- Scalar-to-scalar dtype mismatch A[0, 0] (fp16) -> B[0, 0] (fp32) in .tileScale
    ctaTileOriginCopyBuilder .tileScale .triv (.cta testCta) testNames
      ⟨`T.copy, [(`src, some (.index `A [.atIndex (.integer 0), .atIndex (.integer 0)])),
                 (`dst, some (.index `B [.atIndex (.integer 0), .atIndex (.integer 0)]))]⟩ =
      .error "T.copy: TileScale scalar copy requires the same dtype" :=
  ⟨rfl, rfl, rfl⟩

#axiomsClean cta_point_origin_global_to_shared_ok
#axiomsClean existing_libraryAt_tileScale_point_origin_fails
#axiomsClean cta_agrees_with_libraryAt_non_origin
#axiomsClean non_cta_agents_refused
#axiomsClean peer_copy_refused
#axiomsClean malformed_copies_refused

/--
info: Trust assumptions used by cta_point_origin_global_to_shared_ok:
  none
-/
#guard_msgs in #print_trust_assumptions cta_point_origin_global_to_shared_ok
/--
info: Trust assumptions used by existing_libraryAt_tileScale_point_origin_fails:
  none
-/
#guard_msgs in #print_trust_assumptions existing_libraryAt_tileScale_point_origin_fails
/--
info: Trust assumptions used by non_cta_agents_refused:
  none
-/
#guard_msgs in #print_trust_assumptions non_cta_agents_refused

end VeriTile.Tests.TileScaleTileOriginCopy
