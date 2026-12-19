import VeriTile.TileLang
import VeriTile.TileLang.Ops.GemmSupportSm90
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! A5.4 (#98): client regression exercising `supportSm90`, `copySupportSm90`, all 19 admitted
GEMM rows, all 4 admitted fragment-copy rows, `remapThread` rejection, untested-combination
rejections, and `gemmContract supportSm90` / `gemmLibrary supportSm90` execution. -/
namespace TileLangGemmSupportSm90Tests
open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.TileLang.Expr
open VeriTile.Triton (TileDType)

private def cta : Cta := ⟨0, [0]⟩
private def agent : Agent := .cta cta

private def dense (s : Space) (x : String) (shape : List Nat) (dtype : TileDType)
    (offset : Nat := 0) : Region :=
  { base := ⟨s, ⟨x⟩, offset⟩, axes := denseAxes shape, dtype := dtype }

-- Shared operands (2 × 2)
private def sA16 : Region := dense (.shared cta) "A_shared" [2, 2] .fp16
private def sB16 : Region := dense (.shared cta) "B_shared" [2, 2] .fp16
private def sAbf16 : Region := dense (.shared cta) "A_shared" [2, 2] .bf16
private def sBbf16 : Region := dense (.shared cta) "B_shared" [2, 2] .bf16
private def sA32 : Region := dense (.shared cta) "A_shared" [2, 2] .fp32
private def sB32 : Region := dense (.shared cta) "B_shared" [2, 2] .fp32

-- Fragment operands (2 × 2)
private def rA16 : Region := dense (.fragment cta) "A_local" [2, 2] .fp16
private def rB16 : Region := dense (.fragment cta) "B_local" [2, 2] .fp16
private def rAbf16 : Region := dense (.fragment cta) "A_local" [2, 2] .bf16
private def rBbf16 : Region := dense (.fragment cta) "B_local" [2, 2] .bf16
private def rA32 : Region := dense (.fragment cta) "A_local" [2, 2] .fp32
private def rB32 : Region := dense (.fragment cta) "B_local" [2, 2] .fp32

-- Fragment accumulators (2 × 2, distinct buffer)
private def rC32 : Region := dense (.fragment cta) "C_local" [2, 2] .fp32
private def rC16 : Region := dense (.fragment cta) "C_local" [2, 2] .fp16

-- Non-tile and oversized fragment operands for negative tests
private def gA16 : Region := dense (.global 0) "A_global" [2, 2] .fp16
private def rB16Big : Region := dense (.fragment cta) "B_big_frag" [4, 2] .fp16

private def prefix2x2 (r : Region) : Region :=
  { r with axes := [⟨2, 2⟩, ⟨2, 1⟩] }

/-! ## All 19 passing GEMM rows of `tilelang-gemm-sm90-001` (`e94de6c55`, `5b2a412cf`) -/

/-- Baseline control (`ss-nn-fp16-fp32`): admitted by both `supportConservative` and
`supportSm90`, and passes `gemmAdmits supportSm90`. -/
theorem row01_ss_nn_fp16_fp32 :
    supportConservative sA16 sB16 rC32 false false = true ∧
    supportSm90 sA16 sB16 rC32 false false = true ∧
    gemmAdmits supportSm90 agent sA16 sB16 rC32 [2, 2] [2, 2] [2, 2] false false = true := by
  decide

/-- All 3 `sr` rows (`sr-nn-fp16-fp32`, `sr-nn-fp16-fp16`, `sr-nn-bf16-fp32`): rejected by
`supportConservative`, admitted by `supportSm90` and `gemmAdmits supportSm90`. -/
theorem rows02_04_sr_admitted :
    -- sr-nn-fp16-fp32
    supportConservative sA16 rB16 rC32 false false = false ∧
    supportSm90 sA16 rB16 rC32 false false = true ∧
    gemmAdmits supportSm90 agent sA16 rB16 rC32 [2, 2] [2, 2] [2, 2] false false = true ∧
    -- sr-nn-fp16-fp16
    supportConservative sA16 rB16 rC16 false false = false ∧
    supportSm90 sA16 rB16 rC16 false false = true ∧
    gemmAdmits supportSm90 agent sA16 rB16 rC16 [2, 2] [2, 2] [2, 2] false false = true ∧
    -- sr-nn-bf16-fp32
    supportConservative sAbf16 rBbf16 rC32 false false = false ∧
    supportSm90 sAbf16 rBbf16 rC32 false false = true ∧
    gemmAdmits supportSm90 agent sAbf16 rBbf16 rC32 [2, 2] [2, 2] [2, 2] false false = true := by
  decide

/-- All 3 `rr` rows (`rr-nn-fp16-fp32`, `rr-nn-fp16-fp16`, `rr-nn-bf16-fp32`): rejected by
`supportConservative`, admitted by `supportSm90` and `gemmAdmits supportSm90`. -/
theorem rows05_07_rr_admitted :
    -- rr-nn-fp16-fp32
    supportConservative rA16 rB16 rC32 false false = false ∧
    supportSm90 rA16 rB16 rC32 false false = true ∧
    gemmAdmits supportSm90 agent rA16 rB16 rC32 [2, 2] [2, 2] [2, 2] false false = true ∧
    -- rr-nn-fp16-fp16
    supportConservative rA16 rB16 rC16 false false = false ∧
    supportSm90 rA16 rB16 rC16 false false = true ∧
    gemmAdmits supportSm90 agent rA16 rB16 rC16 [2, 2] [2, 2] [2, 2] false false = true ∧
    -- rr-nn-bf16-fp32
    supportConservative rAbf16 rBbf16 rC32 false false = false ∧
    supportSm90 rAbf16 rBbf16 rC32 false false = true ∧
    gemmAdmits supportSm90 agent rAbf16 rBbf16 rC32 [2, 2] [2, 2] [2, 2] false false = true := by
  decide

/-- All 3 `rs_control` rows (`rs-nn-fp16-fp32`, `rs-nn-fp16-fp16`, `rs-nn-bf16-fp32`): admitted
by both `supportConservative` and `supportSm90`. -/
theorem rows08_10_12_rs_control_admitted :
    -- rs-nn-fp16-fp32
    supportConservative rA16 sB16 rC32 false false = true ∧
    supportSm90 rA16 sB16 rC32 false false = true ∧
    gemmAdmits supportSm90 agent rA16 sB16 rC32 [2, 2] [2, 2] [2, 2] false false = true ∧
    -- rs-nn-fp16-fp16
    supportConservative rA16 sB16 rC16 false false = true ∧
    supportSm90 rA16 sB16 rC16 false false = true ∧
    gemmAdmits supportSm90 agent rA16 sB16 rC16 [2, 2] [2, 2] [2, 2] false false = true ∧
    -- rs-nn-bf16-fp32
    supportConservative rAbf16 sBbf16 rC32 false false = true ∧
    supportSm90 rAbf16 sBbf16 rC32 false false = true ∧
    gemmAdmits supportSm90 agent rAbf16 sBbf16 rC32 [2, 2] [2, 2] [2, 2] false false = true := by
  decide

/-- All 3 `rs_trans_a` rows (`rs-tn-fp16-fp32`, `rs-tn-fp16-fp16`, `rs-tn-bf16-fp32`): rejected
by `supportConservative`, admitted by `supportSm90` and `gemmAdmits supportSm90`. -/
theorem rows09_11_13_rs_transA_admitted :
    -- rs-tn-fp16-fp32
    supportConservative rA16 sB16 rC32 true false = false ∧
    supportSm90 rA16 sB16 rC32 true false = true ∧
    gemmAdmits supportSm90 agent rA16 sB16 rC32 [2, 2] [2, 2] [2, 2] true false = true ∧
    -- rs-tn-fp16-fp16
    supportConservative rA16 sB16 rC16 true false = false ∧
    supportSm90 rA16 sB16 rC16 true false = true ∧
    gemmAdmits supportSm90 agent rA16 sB16 rC16 [2, 2] [2, 2] [2, 2] true false = true ∧
    -- rs-tn-bf16-fp32
    supportConservative rAbf16 sBbf16 rC32 true false = false ∧
    supportSm90 rAbf16 sBbf16 rC32 true false = true ∧
    gemmAdmits supportSm90 agent rAbf16 sBbf16 rC32 [2, 2] [2, 2] [2, 2] true false = true := by
  decide

/-- All 6 `ss_variants` rows (`ss-nn-fp16-fp16`, `ss-nn-bf16-fp32`, `ss-nt-fp16-fp32`,
`ss-tn-fp16-fp32`, `ss-tt-fp16-fp16`, `ss-nt-bf16-fp32`): admitted by both `supportConservative`
and `supportSm90`. -/
theorem rows14_19_ss_variants_admitted :
    -- ss-nn-fp16-fp16
    supportConservative sA16 sB16 rC16 false false = true ∧
    gemmAdmits supportSm90 agent sA16 sB16 rC16 [2, 2] [2, 2] [2, 2] false false = true ∧
    -- ss-nn-bf16-fp32
    supportConservative sAbf16 sBbf16 rC32 false false = true ∧
    gemmAdmits supportSm90 agent sAbf16 sBbf16 rC32 [2, 2] [2, 2] [2, 2] false false = true ∧
    -- ss-nt-fp16-fp32
    supportConservative sA16 sB16 rC32 false true = true ∧
    gemmAdmits supportSm90 agent sA16 sB16 rC32 [2, 2] [2, 2] [2, 2] false true = true ∧
    -- ss-tn-fp16-fp32
    supportConservative sA16 sB16 rC32 true false = true ∧
    gemmAdmits supportSm90 agent sA16 sB16 rC32 [2, 2] [2, 2] [2, 2] true false = true ∧
    -- ss-tt-fp16-fp16
    supportConservative sA16 sB16 rC16 true true = true ∧
    gemmAdmits supportSm90 agent sA16 sB16 rC16 [2, 2] [2, 2] [2, 2] true true = true ∧
    -- ss-nt-bf16-fp32
    supportConservative sAbf16 sBbf16 rC32 false true = true ∧
    gemmAdmits supportSm90 agent sAbf16 sBbf16 rC32 [2, 2] [2, 2] [2, 2] false true = true := by
  decide

/-! ## `gemmContract supportSm90` execution, readback, and contrast with `supportConservative` -/

/-- `sr-nn-fp16-fp32`: fails under `supportConservative`, runs and reads `gemmDot` under
`supportSm90`. -/
theorem sr_runs_sm90_fails_conservative (σ : DistState) :
    (gemmContract supportConservative agent sA16 rB16 rC32 [2, 2] [2, 2] [2, 2]
      false false true).run σ = none ∧
    ∃ σ', (gemmContract supportSm90 agent sA16 rB16 rC32 [2, 2] [2, 2] [2, 2]
      false false true).run σ = some σ' ∧
      σ'.cell (rC32.addrAt [1, 0]) =
        accumCell .fp32 (0 + gemmDot sA16 rB16 false false 2 1 0 σ) := by
  have hrun : ((gemmContract supportSm90 agent sA16 rB16 rC32 [2, 2] [2, 2] [2, 2]
      false false true).run σ).isSome :=
    (gemmContract_supportSm90_run_isSome _ _ _ _ _ _ _ _ _ _ σ).trans (by decide)
  obtain ⟨σ', h⟩ := Option.isSome_iff_exists.1 hrun
  exact ⟨gemmContract_unsupported_fails _ _ _ _ _ (by decide) σ,
    σ', h, gemmContract_read h (M := 2) (N := 2) (K := 2) rfl (m := 1) (n := 0)
      (by decide) (by decide)⟩

/-- `rr-nn-bf16-fp32`: fails under `supportConservative`, runs and reads `gemmDot` under
`supportSm90`. -/
theorem rr_runs_sm90_fails_conservative (σ : DistState) :
    (gemmContract supportConservative agent rAbf16 rBbf16 rC32 [2, 2] [2, 2] [2, 2]
      false false true).run σ = none ∧
    ∃ σ', (gemmContract supportSm90 agent rAbf16 rBbf16 rC32 [2, 2] [2, 2] [2, 2]
      false false true).run σ = some σ' ∧
      σ'.cell (rC32.addrAt [0, 1]) =
        accumCell .fp32 (0 + gemmDot rAbf16 rBbf16 false false 2 0 1 σ) := by
  have hrun : ((gemmContract supportSm90 agent rAbf16 rBbf16 rC32 [2, 2] [2, 2] [2, 2]
      false false true).run σ).isSome :=
    (gemmContract_supportSm90_run_isSome _ _ _ _ _ _ _ _ _ _ σ).trans (by decide)
  obtain ⟨σ', h⟩ := Option.isSome_iff_exists.1 hrun
  exact ⟨gemmContract_unsupported_fails _ _ _ _ _ (by decide) σ,
    σ', h, gemmContract_read h (M := 2) (N := 2) (K := 2) rfl (m := 0) (n := 1)
      (by decide) (by decide)⟩

/-- `rs-tn-bf16-fp32`: fails under `supportConservative`, runs and reads transposed `A` under
`supportSm90`. -/
theorem rs_transA_runs_sm90_fails_conservative (σ : DistState) :
    (gemmContract supportConservative agent rAbf16 sBbf16 rC32 [2, 2] [2, 2] [2, 2]
      true false true).run σ = none ∧
    ∃ σ', (gemmContract supportSm90 agent rAbf16 sBbf16 rC32 [2, 2] [2, 2] [2, 2]
      true false true).run σ = some σ' ∧
      σ'.cell (rC32.addrAt [1, 1]) =
        accumCell .fp32 (0 + gemmDot rAbf16 sBbf16 true false 2 1 1 σ) := by
  have hrun : ((gemmContract supportSm90 agent rAbf16 sBbf16 rC32 [2, 2] [2, 2] [2, 2]
      true false true).run σ).isSome :=
    (gemmContract_supportSm90_run_isSome _ _ _ _ _ _ _ _ _ _ σ).trans (by decide)
  obtain ⟨σ', h⟩ := Option.isSome_iff_exists.1 hrun
  exact ⟨gemmContract_unsupported_fails _ _ _ _ _ (by decide) σ,
    σ', h, gemmContract_read h (M := 2) (N := 2) (K := 2) rfl (m := 1) (n := 1)
      (by decide) (by decide)⟩

/-- End-to-end `gemmLibrary supportSm90` execution for `T.gemm(A_local, B_shared, C_local,
transpose_A=True, clear_accum=True)` (`rs-tn-bf16-fp32`). -/
theorem library_rs_transA_runs_sm90 (σ : DistState) :
    let env : List (Lean.Name × Expr.Scalar) :=
      [(`A_local, .region rAbf16), (`B_shared, .region sBbf16), (`C_local, .region rC32)]
    let call : TileOpCall :=
      ⟨`T.gemm, [(`A, some (.ident `A_local)), (`B, some (.ident `B_shared)),
        (`C, some (.ident `C_local)), (`transpose_A, some (.boolean true)),
        (`transpose_B, some (.boolean false)), (`policy, none),
        (`clear_accum, some (.boolean true))]⟩
    TileOpCall.run (gemmLibrary supportConservative) agent env call σ = none ∧
    (TileOpCall.run (gemmLibrary supportSm90) agent env call σ).isSome := by
  intro env call
  have hfail : (gemmContract supportConservative agent rAbf16 sBbf16 rC32
      [2, 2] [2, 2] [2, 2] true false true).run σ = none :=
    gemmContract_unsupported_fails _ _ _ _ _ (by decide) σ
  have hrun : ((gemmContract supportSm90 agent rAbf16 sBbf16 rC32
      [2, 2] [2, 2] [2, 2] true false true).run σ).isSome :=
    (gemmContract_supportSm90_run_isSome _ _ _ _ _ _ _ _ _ _ σ).trans (by decide)
  refine ⟨(TileOpCall.run_of_build rfl (hk := rfl) σ).trans hfail, ?_⟩
  rw [TileOpCall.run_of_build rfl (hk := rfl) σ]
  exact hrun

/-! ## Negative controls: untested combinations and contract invariants under `supportSm90` -/

/-- Untested GEMM combinations stay rejected by `supportSm90` and fail `gemmContract`:
`fp32→fp32` (`ss`), `sr` with `transpose_A`, `sr` with `transpose_B`, `rr` with `transpose_B`,
`rs` with `transpose_B`, `ss-tt-fp16-fp32`, and a global operand. -/
theorem untested_gemm_combinations_rejected (σ : DistState) :
    (gemmContract supportSm90 agent sA32 sB32 rC32 [2, 2] [2, 2] [2, 2]
      false false false).run σ = none ∧
    (gemmContract supportSm90 agent sA16 rB16 rC32 [2, 2] [2, 2] [2, 2]
      true false false).run σ = none ∧
    (gemmContract supportSm90 agent sA16 rB16 rC32 [2, 2] [2, 2] [2, 2]
      false true false).run σ = none ∧
    (gemmContract supportSm90 agent rA16 rB16 rC32 [2, 2] [2, 2] [2, 2]
      false true false).run σ = none ∧
    (gemmContract supportSm90 agent rA16 sB16 rC32 [2, 2] [2, 2] [2, 2]
      false true false).run σ = none ∧
    (gemmContract supportSm90 agent sA16 sB16 rC32 [2, 2] [2, 2] [2, 2]
      true true false).run σ = none ∧
    (gemmContract supportSm90 agent gA16 sB16 rC32 [2, 2] [2, 2] [2, 2]
      false false false).run σ = none :=
  ⟨gemmContract_unsupported_fails _ _ _ _ _ (supportSm90_fp32_false _ _ _ _ _ (.inl rfl)) σ,
   gemmContract_unsupported_fails _ _ _ _ _ (supportSm90_sr_trans_false rfl rfl (.inl rfl)) σ,
   gemmContract_unsupported_fails _ _ _ _ _ (supportSm90_sr_trans_false rfl rfl (.inr rfl)) σ,
   gemmContract_unsupported_fails _ _ _ _ _ (supportSm90_rr_trans_false rfl rfl (.inr rfl)) σ,
   gemmContract_unsupported_fails _ _ _ _ _ (supportSm90_rs_transB_false rfl rfl false) σ,
   gemmContract_unsupported_fails _ _ _ _ _ (by decide) σ,
   gemmContract_unsupported_fails _ _ _ _ _ (supportSm90_nonTile_false _ _ _ _ _ (.inl rfl)) σ⟩

/-- Exact fragment fullness (`Region.isFull`) still rejects a prefix slice of fragment `B`
even when `supportSm90` admits `sr`. -/
theorem sr_partial_fragment_B_fails (σ : DistState) :
    supportSm90 sA16 (prefix2x2 rB16Big) rC32 false false = true ∧
    (gemmContract supportSm90 agent sA16 (prefix2x2 rB16Big) rC32
      [2, 2] rB16Big.extents [2, 2] false false false).run σ = none :=
  ⟨by decide, gemmContract_partial_fragment_fails _ _ _ _ _ (by decide) σ⟩

/-! ## Fragment-to-fragment copy (`copySupportSm90`) -/

/-- All 4 passing fragment-copy rows of `tilelang-gemm-sm90-001` (`frag-copy-same-fp32-fp32`,
`frag-copy-same-fp16-fp16`, `frag-copy-cast-fp32-fp16`, `frag-copy-remap-reg-fp16`) are admitted
by `copySupportSm90`. -/
theorem rows20_23_frag_copy_admitted :
    copySupportSm90 .same rA32 rB32 = true ∧
    copySupportSm90 .same rA16 rB16 = true ∧
    copySupportSm90 .cast rA32 rB16 = true ∧
    copySupportSm90 .remapReg rA16 rB16 = true := by
  decide

/-- Row 24 (`frag-copy-remap-thread-fp16`): `remapThread` is rejected by `copySupportSm90`
(a compile-time rejection was observed in the batch: `compile_rejected`, TileLang layout check,
not round-tripping; it is not a finding). -/
theorem row24_frag_copy_remapThread_rejected :
    copySupportSm90 .remapThread rA16 rB16 = false :=
  copySupportSm90_remapThread_false rA16 rB16

/-- Untested fragment-copy modes/dtypes and non-fragment operands are rejected by
`copySupportSm90`. -/
theorem untested_frag_copy_rejected :
    copySupportSm90 .same rAbf16 rBbf16 = false ∧
    copySupportSm90 .cast rA16 rB32 = false ∧
    copySupportSm90 .remapReg rA32 rB32 = false ∧
    copySupportSm90 .same sA16 rB16 = false := by
  decide

/-! ## Axiom and trust-assumption audits -/

#axiomsClean VeriTile.TileLang.Ops.sm90GemmRows_length
#axiomsClean VeriTile.TileLang.Ops.sm90GemmRows_nodup
#axiomsClean VeriTile.TileLang.Ops.sm90GemmRows_commits
#axiomsClean VeriTile.TileLang.Ops.sm90FragmentCopyRows_length
#axiomsClean VeriTile.TileLang.Ops.sm90FragmentCopyRows_nodup
#axiomsClean VeriTile.TileLang.Ops.sm90FragmentCopyRows_commits
#axiomsClean VeriTile.TileLang.Ops.Sm90OperandSpace.matches_iff
#axiomsClean VeriTile.TileLang.Ops.supportSm90_iff
#axiomsClean VeriTile.TileLang.Ops.supportSm90_sr_iff
#axiomsClean VeriTile.TileLang.Ops.supportSm90_rr_iff
#axiomsClean VeriTile.TileLang.Ops.supportSm90_rs_iff
#axiomsClean VeriTile.TileLang.Ops.supportSm90_ss_iff
#axiomsClean VeriTile.TileLang.Ops.supportSm90_of_conservative_ss
#axiomsClean VeriTile.TileLang.Ops.supportSm90_of_conservative_rs
#axiomsClean VeriTile.TileLang.Ops.supportSm90_sr_extends_conservative
#axiomsClean VeriTile.TileLang.Ops.supportSm90_rr_extends_conservative
#axiomsClean VeriTile.TileLang.Ops.supportSm90_rs_transA_extends_conservative
#axiomsClean VeriTile.TileLang.Ops.supportSm90_fp32_false
#axiomsClean VeriTile.TileLang.Ops.supportSm90_sr_trans_false
#axiomsClean VeriTile.TileLang.Ops.supportSm90_rr_trans_false
#axiomsClean VeriTile.TileLang.Ops.supportSm90_rs_transB_false
#axiomsClean VeriTile.TileLang.Ops.supportSm90_nonTile_false
#axiomsClean VeriTile.TileLang.Ops.gemmContract_supportSm90_sound
#axiomsClean VeriTile.TileLang.Ops.gemmContract_supportSm90_run_isSome
#axiomsClean VeriTile.TileLang.Ops.copySupportSm90_iff
#axiomsClean VeriTile.TileLang.Ops.copySupportSm90_mode_iff
#axiomsClean VeriTile.TileLang.Ops.copySupportSm90_remapThread_false
#axiomsClean VeriTile.TileLang.Ops.copySupportSm90_nonFragment_false
#axiomsClean VeriTile.TileLang.Ops.copySupportSm90_bf16_false
#axiomsClean row01_ss_nn_fp16_fp32
#axiomsClean rows02_04_sr_admitted
#axiomsClean rows05_07_rr_admitted
#axiomsClean rows08_10_12_rs_control_admitted
#axiomsClean rows09_11_13_rs_transA_admitted
#axiomsClean rows14_19_ss_variants_admitted
#axiomsClean sr_runs_sm90_fails_conservative
#axiomsClean rr_runs_sm90_fails_conservative
#axiomsClean rs_transA_runs_sm90_fails_conservative
#axiomsClean library_rs_transA_runs_sm90
#axiomsClean untested_gemm_combinations_rejected
#axiomsClean sr_partial_fragment_B_fails
#axiomsClean rows20_23_frag_copy_admitted
#axiomsClean row24_frag_copy_remapThread_rejected
#axiomsClean untested_frag_copy_rejected

/--
info: Trust assumptions used by VeriTile.TileLang.Ops.supportSm90_iff:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Ops.supportSm90_iff
/--
info: Trust assumptions used by VeriTile.TileLang.Ops.copySupportSm90_iff:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Ops.copySupportSm90_iff
/--
info: Trust assumptions used by VeriTile.TileLang.Ops.copySupportSm90_remapThread_false:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Ops.copySupportSm90_remapThread_false
/--
info: Trust assumptions used by VeriTile.TileLang.Ops.gemmContract_supportSm90_sound:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Ops.gemmContract_supportSm90_sound
/--
info: Trust assumptions used by sr_runs_sm90_fails_conservative:
  none
-/
#guard_msgs in #print_trust_assumptions sr_runs_sm90_fails_conservative
/--
info: Trust assumptions used by rr_runs_sm90_fails_conservative:
  none
-/
#guard_msgs in #print_trust_assumptions rr_runs_sm90_fails_conservative
/--
info: Trust assumptions used by rs_transA_runs_sm90_fails_conservative:
  none
-/
#guard_msgs in #print_trust_assumptions rs_transA_runs_sm90_fails_conservative
/--
info: Trust assumptions used by library_rs_transA_runs_sm90:
  none
-/
#guard_msgs in #print_trust_assumptions library_rs_transA_runs_sm90

end TileLangGemmSupportSm90Tests
