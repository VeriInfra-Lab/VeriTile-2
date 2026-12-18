import bench.equiv.gemm_params.Concrete
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# Public Client: V3.4 TileLang GEMM across Block Sizes and `num_stages` (`#252`)

Zero `open private`. Directly exercises:
1. **`client_tilelang_gemm_params_equiv`:** Headline parametric equivalence theorem quantifying
   explicitly over problem dimensions `(M, N, K)`, two arbitrary block-size tuples
   `(BM₁, BN₁, BK₁)` and `(BM₂, BN₂, BK₂)` with positivity and divisibility preconditions
   (`BM_i ∣ M`, `BN_i ∣ N`, `BK_i ∣ K`), two arbitrary pipeline depths `numStages₁ numStages₂ : Nat`,
   an arbitrary `RoundingModel R`, `CellWrites w`, and `init : DistState`: both configurations
   pass A5.8 surface admission + pipelining erasure, are `SoundLaunch`, `DRF`, `Safe`,
   `CanCompleteFromEveryPrefix`, `Completes`, and satisfy the V1 equivalence judgment
   `DistEquiv` on `observeC` and every `GlobalObserver`.
2. **`client_gpu_scale_256_equiv`:** Parametric instantiation at `256 × 256 × 128` comparing
   `(64, 64, 32, num_stages=2)` against `(128, 128, 64, num_stages=3)` for arbitrary `R` and `init`.
3. **`client_concrete_4x4x4_equiv`:** Non-vacuous `4 × 4 × 4` concrete fixture across three
   distinct configurations (`(2,2,2,1)`, `(4,2,4,3)`, `(1,4,1,4)`) with genuine pipelining
   reordering at `num_stages = 4`, exact 16-entry FP16 readback (`30..192`), and sentinel
   frame preservation (`neighborAddr = 42`).
4. **`client_negative_truncated_M`:** Missing `blockM ∣ M` divisibility (`2 ∤ 3`) under
   floor-divided `gridM = 3 / 2 = 1` leaves `C[2, 0] = 0 ≠ 2` and breaks `DistEquiv`.
5. **`client_negative_truncated_K`:** Missing `blockK ∣ K` divisibility (`2 ∤ 3`) under
   floor-divided `numKTiles = 3 / 2 = 1` produces `C[0, 0] = 2 ≠ 3` and breaks `DistEquiv`.
6. **`client_negative_bad_pipeline_stage`:** Invalid A5.8 pipeline stage lists (`[1, 1, 0]` for
   all `numStages`, and single-buffer `[0, 0, 1]`) fail the commutation obligation.

Every client theorem passes `#axiomsClean` and `#print_trust_assumptions` (`none`).
-/

namespace VeriTile.Tests.Equiv.GemmParams

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Equiv
open VeriTile.TileLang VeriTile.TileLang.Erase VeriTile.TileLang.EraseGemm
open VeriTile.TileLang.Ops
open VeriTile.Bench.Equiv.GemmParams

noncomputable section

/-- **Client Headline Theorem 1 (V3.4 / #252):**
Parametric TileLang GEMM equivalence quantified directly over `(M, N, K)`, two arbitrary
configurations `(BM₁, BN₁, BK₁, numStages₁)` and `(BM₂, BN₂, BK₂, numStages₂)` with explicit
positivity and divisibility preconditions, arbitrary `RoundingModel R`, `CellWrites w`, and
`init : DistState`. -/
theorem client_tilelang_gemm_params_equiv
    (M N K : Nat) (hM : 0 < M) (hN : 0 < N) (hK : 0 < K)
    (BM₁ BN₁ BK₁ numStages₁ : Nat)
    (hBM₁ : 0 < BM₁) (hBN₁ : 0 < BN₁) (hBK₁ : 0 < BK₁)
    (hDivM₁ : BM₁ ∣ M) (hDivN₁ : BN₁ ∣ N) (hDivK₁ : BK₁ ∣ K)
    (BM₂ BN₂ BK₂ numStages₂ : Nat)
    (hBM₂ : 0 < BM₂) (hBN₂ : 0 < BN₂) (hBK₂ : 0 < BK₂)
    (hDivM₂ : BM₂ ∣ M) (hDivN₂ : BN₂ ∣ N) (hDivK₂ : BK₂ ∣ K)
    (w : CellWrites) (R : RoundingModel) (init : DistState) :
    let sh : GemmShape := ⟨M, N, K, hM, hN, hK⟩
    let cfg₁ : GemmConfig sh :=
      ⟨BM₁, BN₁, BK₁, numStages₁, hBM₁, hBN₁, hBK₁, hDivM₁, hDivN₁, hDivK₁⟩
    let cfg₂ : GemmConfig sh :=
      ⟨BM₂, BN₂, BK₂, numStages₂, hBM₂, hBN₂, hBK₂, hDivM₂, hDivN₂, hDivK₂⟩
    let L₁ := gemmLaunch w R cfg₁
    let L₂ := gemmLaunch w R cfg₂
    (quotedGemmPipelined.accepted = true ∧
     ((quotedGemmPipelinedAt numStages₁ BM₁ BN₁ BK₁).bind
         directKernelLoopForms).map (List.map LoopForm.erasePipelining) =
       (quotedGemmSerialAt BM₁ BN₁ BK₁).bind directKernelLoopForms ∧
     ((quotedGemmPipelinedAt numStages₂ BM₂ BN₂ BK₂).bind
         directKernelLoopForms).map (List.map LoopForm.erasePipelining) =
       (quotedGemmSerialAt BM₂ BN₂ BK₂).bind directKernelLoopForms) ∧
    (SoundLaunch L₁ ∧ DRF L₁ init ∧ Safe L₁ init ∧
      CanCompleteFromEveryPrefix L₁ init ∧ Completes L₁ init) ∧
    (SoundLaunch L₂ ∧ DRF L₂ init ∧ Safe L₂ init ∧
      CanCompleteFromEveryPrefix L₂ init ∧ Completes L₂ init) ∧
    DistEquiv L₁ L₂ init (observeC sh) ∧
    (∀ {O : Type} (obs : (Addr → MemCell) → O), GlobalObserver obs → DistEquiv L₁ L₂ init obs) ∧
    (∀ sched₁ f₁ sched₂ f₂,
      Run L₁ (L₁.initial init) sched₁ f₁ → Complete f₁ →
      Run L₂ (L₂.initial init) sched₂ f₂ → Complete f₂ →
      (∀ (r : Fin M) (c : Fin N),
        f₁.mem.cell (addrC sh r.val c.val) = f₂.mem.cell (addrC sh r.val c.val) ∧
        f₁.mem.cell (addrC sh r.val c.val) = gemmSpecCell R sh init r.val c.val) ∧
      (∀ p : Addr, p.space = .global 0 → p ∉ matCSet sh →
        f₁.mem.cell p = init.cell p ∧ f₂.mem.cell p = init.cell p)) :=
  tilelang_gemm_params_equiv w R
    ⟨BM₁, BN₁, BK₁, numStages₁, hBM₁, hBN₁, hBK₁, hDivM₁, hDivN₁, hDivK₁⟩
    ⟨BM₂, BN₂, BK₂, numStages₂, hBM₂, hBN₂, hBK₂, hDivM₂, hDivN₂, hDivK₂⟩
    init

/-- **Client Theorem 2:** GPU-scale `256 × 256 × 128` equivalence between
`(64, 64, 32, num_stages=2)` and `(128, 128, 64, num_stages=3)` for arbitrary `R` and `init`. -/
theorem client_gpu_scale_256_equiv (w : CellWrites) (R : RoundingModel) (init : DistState) :
    Safe (gemmLaunch w R cfg_gpu_64_s2) init ∧
    Completes (gemmLaunch w R cfg_gpu_64_s2) init ∧
    Safe (gemmLaunch w R cfg_gpu_128_s3) init ∧
    Completes (gemmLaunch w R cfg_gpu_128_s3) init ∧
    DistEquiv (gemmLaunch w R cfg_gpu_64_s2) (gemmLaunch w R cfg_gpu_128_s3) init
      (observeC sh256x256x128) :=
  gpu_scale_256_equiv w R init

/-- **Client Theorem 3:** Concrete `4 × 4 × 4` multi-configuration equivalence across three
distinct configurations (`(2,2,2,1)`, `(4,2,4,3)`, `(1,4,1,4)`), verifying genuine pipelining
reorder at `num_stages = 4`, all 16 exact FP16 outputs (`30..192`), and sentinel cell `42`. -/
theorem client_concrete_4x4x4_equiv :
    let L1 := gemmLaunch concreteCellWrites .triv cfg_2x2x2_s1
    let L2 := gemmLaunch concreteCellWrites .triv cfg_4x2x4_s3
    let L3 := gemmLaunch concreteCellWrites .triv cfg_1x4x1_s4
    pipelineSteps cfg_1x4x1_s4.numKTiles 3 GemmTileConfig.gemmOrder
        (GemmTileConfig.gemmStage cfg_1x4x1_s4.numStages) ≠
      serialSteps cfg_1x4x1_s4.numKTiles 3 ∧
    Safe L1 concrete4Init ∧ Completes L1 concrete4Init ∧
    Safe L2 concrete4Init ∧ Completes L2 concrete4Init ∧
    Safe L3 concrete4Init ∧ Completes L3 concrete4Init ∧
    DistEquiv L1 L2 concrete4Init (observeC sh4x4x4) ∧
    DistEquiv L2 L3 concrete4Init (observeC sh4x4x4) ∧
    DistEquiv L1 L3 concrete4Init (observeC sh4x4x4) ∧
    (∀ sched₁ f₁ sched₂ f₂ sched₃ f₃,
      Run L1 (L1.initial concrete4Init) sched₁ f₁ → Complete f₁ →
      Run L2 (L2.initial concrete4Init) sched₂ f₂ → Complete f₂ →
      Run L3 (L3.initial concrete4Init) sched₃ f₃ → Complete f₃ →
      (∀ r c : Fin 4,
        f₁.mem.cell (addrC sh4x4x4 r.val c.val) = .of .fp16 (some (concrete4Expected r c)) ∧
        f₂.mem.cell (addrC sh4x4x4 r.val c.val) = .of .fp16 (some (concrete4Expected r c)) ∧
        f₃.mem.cell (addrC sh4x4x4 r.val c.val) = .of .fp16 (some (concrete4Expected r c))) ∧
      f₁.mem.cell neighborAddr = .of .nat 42 ∧
      f₂.mem.cell neighborAddr = .of .nat 42 ∧
      f₃.mem.cell neighborAddr = .of .nat 42) :=
  ⟨cfg_1x4x1_s4_genuinely_reorders, concrete_4x4x4_three_configs_equiv⟩

/-- **Client Theorem 4 (Negative Control 1):** Missing `blockM ∣ M` divisibility (`2 ∤ 3`)
under floor-divided `gridM = 3 / 2 = 1` leaves `C[2, 0] = 0 ≠ 2` and fails `DistEquiv`. -/
theorem client_negative_truncated_M :
    ¬ (2 ∣ sh3x2x2.M) ∧
    (∃ sched₁ f₁,
      Run (gemmLaunch concreteCellWrites .triv cfg2x2x2_truncM)
        ((gemmLaunch concreteCellWrites .triv cfg2x2x2_truncM).initial allOnesInit) sched₁ f₁ ∧
      Complete f₁ ∧
      f₁.mem.cell (addrC sh3x2x2 2 0) = .of .fp16 (some 0)) ∧
    (∀ sched₂ f₂,
      Run (gemmLaunch concreteCellWrites .triv cfg3x2x2_valid)
        ((gemmLaunch concreteCellWrites .triv cfg3x2x2_valid).initial allOnesInit) sched₂ f₂ →
      Complete f₂ →
      f₂.mem.cell (addrC sh3x2x2 2 0) = .of .fp16 (some 2)) ∧
    ¬ DistEquiv (gemmLaunch concreteCellWrites .triv cfg2x2x2_truncM)
        (gemmLaunch concreteCellWrites .triv cfg3x2x2_valid) allOnesInit (observeC sh3x2x2) :=
  truncatedM_not_equiv

/-- **Client Theorem 5 (Negative Control 2):** Missing `blockK ∣ K` divisibility (`2 ∤ 3`)
under floor-divided `numKTiles = 3 / 2 = 1` outputs `C[0, 0] = 2 ≠ 3` and fails `DistEquiv`. -/
theorem client_negative_truncated_K :
    ¬ (2 ∣ sh2x2x3.K) ∧
    (∃ sched₁ f₁,
      Run (truncatedKLaunch concreteCellWrites .triv)
        ((truncatedKLaunch concreteCellWrites .triv).initial allOnesInit) sched₁ f₁ ∧
      Complete f₁ ∧
      f₁.mem.cell (addrC sh2x2x3 0 0) = .of .fp16 (some 2)) ∧
    (∀ sched₂ f₂,
      Run (gemmLaunch concreteCellWrites .triv cfg2x2x3_valid)
        ((gemmLaunch concreteCellWrites .triv cfg2x2x3_valid).initial allOnesInit) sched₂ f₂ →
      Complete f₂ →
      f₂.mem.cell (addrC sh2x2x3 0 0) = .of .fp16 (some 3)) ∧
    ¬ DistEquiv (truncatedKLaunch concreteCellWrites .triv)
        (gemmLaunch concreteCellWrites .triv cfg2x2x3_valid) allOnesInit (observeC sh2x2x3) :=
  truncatedK_not_equiv

/-- **Client Theorem 6 (Negative Control 3):** Broken A5.8 pipeline stage lists fail the
commutation obligation on `DistState`. -/
theorem client_negative_bad_pipeline_stage (numStages : Nat) :
    (ValidStageOrder 3 [0, 1, 2] [1, 1, 0] ∧
     ¬ ∀ x y, [x, y].Sublist (pipelineSteps 2 3 [0, 1, 2] [1, 1, 0]) →
       [y, x].Sublist (serialSteps 2 3) →
       Commutes (concreteGemmCfg.loopStep exactRounding supportConservative numStages) x y) ∧
    (ValidStageOrder 3 [0, 1, 2] [0, 0, 1] ∧
     ¬ ∀ x y, [x, y].Sublist (pipelineSteps 2 3 [0, 1, 2] [0, 0, 1]) →
       [y, x].Sublist (serialSteps 2 3) →
       Commutes (concreteGemmCfg.loopStep exactRounding supportConservative 1) x y) :=
  bad_pipeline_stage_negative numStages

/-! ## Axiom and trust-assumption audits on every public client theorem -/

#axiomsClean client_tilelang_gemm_params_equiv
#axiomsClean client_gpu_scale_256_equiv
#axiomsClean client_concrete_4x4x4_equiv
#axiomsClean client_negative_truncated_M
#axiomsClean client_negative_truncated_K
#axiomsClean client_negative_bad_pipeline_stage

/--
info: Trust assumptions used by client_tilelang_gemm_params_equiv:
  none
-/
#guard_msgs in #print_trust_assumptions client_tilelang_gemm_params_equiv
/--
info: Trust assumptions used by client_gpu_scale_256_equiv:
  none
-/
#guard_msgs in #print_trust_assumptions client_gpu_scale_256_equiv
/--
info: Trust assumptions used by client_concrete_4x4x4_equiv:
  none
-/
#guard_msgs in #print_trust_assumptions client_concrete_4x4x4_equiv
/--
info: Trust assumptions used by client_negative_truncated_M:
  none
-/
#guard_msgs in #print_trust_assumptions client_negative_truncated_M
/--
info: Trust assumptions used by client_negative_truncated_K:
  none
-/
#guard_msgs in #print_trust_assumptions client_negative_truncated_K
/--
info: Trust assumptions used by client_negative_bad_pipeline_stage:
  none
-/
#guard_msgs in #print_trust_assumptions client_negative_bad_pipeline_stage

end
end VeriTile.Tests.Equiv.GemmParams
