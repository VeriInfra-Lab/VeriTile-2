import VeriTile.Triton.DSL.BoolTerms
import bench.nanogpt.equiv.Batch2.Common
import bench.nanogpt.equiv.Batch2.Attention
import bench.nanogpt.equiv.Batch2.CrossEntropy
import bench.nanogpt.equiv.Batch2.AdamW
import bench.nanogpt.equiv.Batch2.GradClip
import bench.nanogpt.equiv.Batch2.AllReduce

/-!
# nanoGPT Batch-2 Cross-Frontend Equivalence (Triton ≡ TileLang / TileScale, #223)

Primary deliverable module for VeriInfra-Lab/VeriTile-2 issue `#223`
(`[K-N.26] Triton ≡ TileLang consistency, batch 2`, plus Coordinator Refill `7875211818`).

Re-exports and unifies the machine-checked V2 cross-frontend equivalence proofs
(`VeriTile.Equiv.CrossFrontendEquiv` for single-GPU kernels and multi-rank
`VeriTile.Equiv.DistEquiv` / `VeriTile.Equiv.DistCrossFrontendEquiv` for DDP Allreduce)
across all five nanoGPT Batch-2 kernel families through the shared VeriTile base:

1. **Causal Attention Forward & Backward** (`bench.nanogpt.equiv.Batch2.Attention`):
   - `Attention.attentionForward_crossFrontend_equiv` (Triton `Attention.Forward.kernel` ≡
     AST-driven TileLang `flashattnProgram`)
   - `Attention.attentionBackward_crossFrontend_equiv` (Triton whole-grid `Attention.Backward.kernel`
     with permutation-invariant atomic `dQ` ≡ AST-driven TileLang `flashattnBwdProgram`)
   - Universal (`∀ P₂`) negative controls + same-state positive witnesses for BOTH forward and backward.
2. **Cross-Entropy (Forward & Backward, Masked `ignore_index`)** (`bench.nanogpt.equiv.Batch2.CrossEntropy`):
   - `CrossEntropy.crossEntropy_crossFrontend_equiv` (Triton `CrossEntropy.runCrossEntropy` ≡
     AST-driven TileLang `(rowFwdBound, meanBound, bwdBound)`)
   - Universal (`∀ P₂`) negative control (`meanCountAllBound`) + same-state positive witness.
3. **AdamW (Decoupled Weight Decay)** (`bench.nanogpt.equiv.Batch2.AdamW`):
   - `AdamW.adamw_crossFrontend_equiv` & `AdamW.adamw_tensor_grid_equiv` (Triton `launchKernel` ≡
     AST-driven TileLang `adamwBound`)
   - Universal (`∀ P₂`) negative control (`coupledL2Bound`) + same-state positive witness.
4. **Global-Norm L2 Gradient Clipping** (`bench.nanogpt.equiv.Batch2.GradClip`):
   - `GradClip.gradClip_crossFrontend_equiv` (Triton multi-stage `TritonSource.runClip` ≡
     TileLang `(reduceTileKernel, coefficientKernel, scaleKernel)`: direct AST evaluation of
     `pCoeff.evalFloatThread .triv` + verbatim-AST pin-guarded signed A5 reduction/scaling grids)
   - Universal (`∀ P₂`) negative control (`unclampedCoefficientKernel`) + same-state positive witness
     + committed mutated-quotation-with-old-pin control (`GradClip.gradClip_mutReduceTileKernel_rejected`).
5. **Multi-Rank DDP Allreduce (OneShot, OneShot_TMA, TwoShot, `ddpMean`)** (`bench.nanogpt.equiv.Batch2.AllReduce`):
   - `AllReduce.allReduce_oneShot_distEquiv` / `AllReduce.allReduce_oneShot_distCrossFrontendEquiv`
   - `AllReduce.allReduce_oneShotTMA_distEquiv` / `AllReduce.allReduce_oneShotTMA_distCrossFrontendEquiv`
   - `AllReduce.allReduce_twoShot_distEquiv` / `AllReduce.allReduce_twoShot_distCrossFrontendEquiv`
   - `AllReduce.allReduce_ddpMean_distEquiv`
   - Pin-guarded verbatim-AST recognizer `compileTileScaleAllReduce` dispatching pinned
     `oneShotProgram` / `twoShotProgram` quotations to the landed `oneShotLaunch` / `twoShotLaunch`
     models (returning `none` on any quotation mutation).
   - Universal (`∀ P₂`) distributed negative control (`twoShotProgram` dropped tail on `W = 2, N = 5`)
     + same-state positive witness (`oneShotProgram` on `W = 2, N = 5`)
     + committed mutated-quotation-with-old-pin control (`AllReduce.allReduce_mutOneShotProgram_rejected`).

**Claim class:** `proved on an abstract model` (exact real arithmetic / `RoundingModel.triv`;
zero new floating-point rules, see `#1677`–`#1691`; no GPU execution; UNSIGNED).
-/

namespace VeriTile.Bench.NanoGPT.Equiv.Batch2

/-- Headline umbrella bundle witnessing that all five nanoGPT Batch-2 families
(Attention Forward, Attention Backward, Cross-Entropy, AdamW, Gradient Clipping,
and Multi-Rank Allreduce) simultaneously pass their discriminating same-state
positive witnesses while refuting every universal (`∀ P₂`) negative control. -/
theorem batch2_all_five_families_positive_and_discriminating :
    -- 1A. Attention Forward: positive + running non-causal & AST-mutation refutations
    (VeriTile.Equiv.CrossFrontendEquiv
      Attention.tritonAttnFwdProjection Attention.tilelangAttnFwdProjection
      Attention.attnFwdNegTritonProg
      ⟨VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.flashattnProgram,
        true, VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.cfg4, 0, 0, 1⟩
      .triv Attention.attnFwdNegInit) ∧
    (∀ P₂ : VeriTile.Equiv.Projection Attention.tilelangAttnFwdFrontend, ¬ VeriTile.Equiv.CrossFrontendEquiv
      Attention.tritonAttnFwdProjection P₂
      Attention.attnFwdNegTritonProg
      ⟨VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.flashattnProgram,
        false, VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.cfg4, 0, 0, 1⟩
      .triv Attention.attnFwdNegInit) ∧
    (∀ P₂ : VeriTile.Equiv.Projection Attention.tilelangAttnFwdFrontend, ¬ VeriTile.Equiv.CrossFrontendEquiv
      Attention.tritonAttnFwdProjection P₂
      Attention.attnFwdNegTritonProg
      ⟨VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.mutFlashAttn_causalStrictGt,
        true, VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.cfg4, 0, 0, 1⟩
      .triv Attention.attnFwdNegInit) ∧
    -- 1B. Attention Backward: positive + running non-causal & AST-mutation refutations
    (VeriTile.Equiv.CrossFrontendEquiv
      Attention.tritonAttnBwdProjection Attention.tilelangAttnBwdProjection
      ⟨VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.cfg4⟩
      Attention.attnBwdNegTileLangCausal
      .triv Attention.attnBwdNegInit) ∧
    (∀ P₂ : VeriTile.Equiv.Projection Attention.tilelangAttnBwdFrontend, ¬ VeriTile.Equiv.CrossFrontendEquiv
      Attention.tritonAttnBwdProjection P₂
      ⟨VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.cfg4⟩
      Attention.attnBwdNegTileLangNonCausal
      .triv Attention.attnBwdNegInit) ∧
    (∀ P₂ : VeriTile.Equiv.Projection Attention.tilelangAttnBwdFrontend, ¬ VeriTile.Equiv.CrossFrontendEquiv
      Attention.tritonAttnBwdProjection P₂
      ⟨VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.cfg4⟩
      Attention.attnBwdNegTileLangMutDropMask
      .triv Attention.attnBwdNegInit) ∧
    -- 2. Cross-Entropy: positive + unmasked count-all refutation
    (VeriTile.Equiv.CrossFrontendEquiv
      CrossEntropy.tritonCrossEntropyProjection
      (CrossEntropy.tilelangCrossEntropyProjection CrossEntropy.ceNegTileLangCtx)
      CrossEntropy.ceNegTritonSpec
      (VeriTile.Bench.NanoGPT.CrossEntropy.TileLang.rowFwdBound 2 2,
       VeriTile.Bench.NanoGPT.CrossEntropy.TileLang.meanBound 2,
       VeriTile.Bench.NanoGPT.CrossEntropy.TileLang.bwdBound 2 2)
      .triv CrossEntropy.ceNegInit) ∧
    (∀ P₂ : VeriTile.Equiv.Projection (CrossEntropy.tilelangCrossEntropyFrontend CrossEntropy.ceNegTileLangCtx),
      ¬ VeriTile.Equiv.CrossFrontendEquiv
      CrossEntropy.tritonCrossEntropyProjection P₂
      CrossEntropy.ceNegTritonSpec
      (VeriTile.Bench.NanoGPT.CrossEntropy.TileLang.rowFwdBound 2 2,
       VeriTile.Bench.NanoGPT.CrossEntropy.TileLang.meanCountAllBound 2,
       VeriTile.Bench.NanoGPT.CrossEntropy.TileLang.bwdBound 2 2)
      .triv CrossEntropy.ceNegInit) ∧
    -- 3. AdamW: positive + coupled-L2 refutation
    (VeriTile.Equiv.CrossFrontendEquiv
      VeriTile.Equiv.CrossFrontend.tritonProjection
      (AdamW.tilelangAdamWProjection AdamW.adamwNegOpts 1 2)
      (VeriTile.NanoGPT.AdamW.launchKernel AdamW.adamwNegOpts 1 2)
      (VeriTile.Bench.NanoGPT.AdamW.TileLang.adamwBound 4)
      .triv AdamW.adamwNegInit) ∧
    (∀ P₂ : VeriTile.Equiv.Projection (AdamW.tilelangAdamWFrontend AdamW.adamwNegOpts 1 2),
      ¬ VeriTile.Equiv.CrossFrontendEquiv
      VeriTile.Equiv.CrossFrontend.tritonProjection P₂
      (VeriTile.NanoGPT.AdamW.launchKernel AdamW.adamwNegOpts 1 2)
      (VeriTile.Bench.NanoGPT.AdamW.TileLang.coupledL2Bound 4)
      .triv AdamW.adamwNegInit) ∧
    -- 4. Gradient Clipping: positive + unclamped-coefficient refutation
    (VeriTile.Equiv.CrossFrontendEquiv
      (GradClip.tritonGradClipProjection GradClip.negGradClipLengths)
      (GradClip.tilelangGradClipProjection GradClip.gradClipNegTileLangCtx)
      GradClip.gradClipNegTritonSpec
      (VeriTile.Bench.NanoGPT.GradClip.TileLang.reduceTileKernel,
       VeriTile.Bench.NanoGPT.GradClip.TileLang.coefficientKernel,
       VeriTile.Bench.NanoGPT.GradClip.TileLang.scaleKernel)
      .triv GradClip.gradClipNegInit) ∧
    (∀ P₂ : VeriTile.Equiv.Projection (GradClip.tilelangGradClipFrontend GradClip.gradClipNegTileLangCtx),
      ¬ VeriTile.Equiv.CrossFrontendEquiv
      (GradClip.tritonGradClipProjection GradClip.negGradClipLengths) P₂
      GradClip.gradClipNegTritonSpec
      (VeriTile.Bench.NanoGPT.GradClip.TileLang.reduceTileKernel,
       VeriTile.Bench.NanoGPT.GradClip.TileLang.unclampedCoefficientKernel,
       VeriTile.Bench.NanoGPT.GradClip.TileLang.scaleKernel)
      .triv GradClip.gradClipNegInit) ∧
    -- 5. Multi-Rank Allreduce: positive (`oneShotProgram`) + dropped-tail (`twoShotProgram`) refutation
    (VeriTile.Equiv.DistCrossFrontendEquiv
      (AllReduce.tritonDistAllReduceProjection AllReduce.arNegTritonGeom)
      AllReduce.tileScaleAllReduceProjection
      ⟨AllReduce.arNegTritonGeom, false⟩
      (VeriTile.Bench.NanoGPT.AllReduceTileScale.oneShotProgram,
       AllReduce.arNegTileScaleOneShotGeom)
      AllReduce.allReduceNegInit) ∧
    (∀ {Q : Type} (P₂ : VeriTile.Equiv.DistSegmentProjection (P := Q) AllReduce.tileScaleAllReduceFrontend),
      ¬ VeriTile.Equiv.DistCrossFrontendEquiv
        (AllReduce.tritonDistAllReduceProjection AllReduce.arNegTritonGeom) P₂
        ⟨AllReduce.arNegTritonGeom, false⟩
        (VeriTile.Bench.NanoGPT.AllReduceTileScale.twoShotProgram,
         VeriTile.Bench.NanoGPT.AllReduceTileScale.droppedTailGeom)
        AllReduce.allReduceNegInit) :=
  ⟨Attention.attentionForward_negInit_positive,
   Attention.attentionForward_noncausal_not_crossFrontend,
   Attention.attentionForward_mutStrictGt_not_crossFrontend,
   Attention.attentionBackward_negInit_positive,
   Attention.attentionBackward_noncausal_not_crossFrontend,
   Attention.attentionBackward_mutDropCausalMask_not_crossFrontend,
   CrossEntropy.crossEntropy_negInit_positive,
   CrossEntropy.crossEntropy_countAll_not_crossFrontend,
   AdamW.adamw_negInit_positive,
   AdamW.adamw_coupledL2_not_crossFrontend,
   GradClip.gradClip_negInit_positive,
   GradClip.gradClip_unclamped_not_crossFrontend,
   AllReduce.allReduce_negInit_positive,
   fun P₂ => AllReduce.allReduce_twoShot_droppedTail_not_distCrossFrontendEquiv P₂⟩

#axiomsClean batch2_all_five_families_positive_and_discriminating
#print_trust_assumptions batch2_all_five_families_positive_and_discriminating

end VeriTile.Bench.NanoGPT.Equiv.Batch2