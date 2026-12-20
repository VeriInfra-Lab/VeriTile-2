# nanoGPT Batch-2 Cross-Frontend Equivalence Report (`#223`, K-N.26)

- **Status:** UNSIGNED (bench-level cross-frontend equivalence deliverables; no modification to frozen base or front-end directories)
- **Claim class:** **`proved on an abstract model`**
- **Floating-point / Rounding boundary:** Exact real-valued arithmetic (`RoundingModel.triv` / exact `ℝ` semantics). **Zero new floating-point axioms or rules** are introduced; IEEE-754 finite-precision rounding claims are tracked separately in `#1677`–`#1691`.
- **Hardware execution:** **No GPU run** was performed. All results are machine-checked in Lean 4 over the repo's abstract Triton, TileLang, and distributed (`VeriTile.Dist`) semantics.
- **Trust assumptions:** `none` on every headline theorem (`#print_trust_assumptions` guarded via `#guard_msgs` in `bench/nanogpt/equiv/Batch2Check.lean`); standard Lean axiom footprint `[propext, Quot.sound, Classical.choice]` (`#axiomsClean`).

---

## 1. Scope and Architecture

Issue `#223` (`[K-N.26] Triton ≡ TileLang consistency, batch 2`, with Coordinator Refill `7875211818` / `#2328` AST-driven pattern) proves V2 cross-frontend equivalence (`VeriTile.Equiv.CrossFrontendEquiv` for the four single-GPU families and multi-rank `VeriTile.Equiv.DistEquiv` + `VeriTile.Equiv.DistCrossFrontendEquiv` for DDP Allreduce) between the landed Triton / Triton-distributed implementations and the landed TileLang / TileScale implementations across all five nanoGPT Batch-2 kernel families:

1. **Causal Attention — Forward & Backward** (`bench/nanogpt/equiv/Batch2/Attention.lean`)
2. **Cross-Entropy — Forward & Backward with `ignore_index` masking** (`bench/nanogpt/equiv/Batch2/CrossEntropy.lean`)
3. **AdamW — Decoupled Weight Decay** (`bench/nanogpt/equiv/Batch2/AdamW.lean`)
4. **Global-Norm L2 Gradient Clipping** (`bench/nanogpt/equiv/Batch2/GradClip.lean`)
5. **Multi-Rank DDP Allreduce — OneShot, OneShot_TMA, TwoShot, and `ddpMean`** (`bench/nanogpt/equiv/Batch2/AllReduce.lean`)

Every single-GPU family lowers both frontends onto a shared **input-reading exact-`.real` `AlgKernel`** (or directly reuses `tritonProjection` on Triton's `ComputeKernel`, as in AdamW), with `Projection.adequate` proved for every `RoundingModel R` and every `BlockState s`.

### TileLang / TileScale Execution-Mechanism Separation (Tier-A Disclosure)
We separate the two execution mechanisms used on the TileLang / TileScale side honestly:
1. **Direct AST-driven evaluators / compilers** (execute or compile the supplied `TileLang.Program` AST directly with zero pin dispatch):
   - **Attention Forward:** `compileFlashAttn` + `evalFlashAttnProgram` directly over `flashattnProgram`.
   - **Attention Backward:** `compileFlashAttnBwd` + `execCompiledBwdGrid` directly over `flashattnBwdProgram`.
   - **Cross-Entropy:** `Program.evalFloatThread .triv` directly on `(rowFwdBound, meanBound, bwdBound)` (and `meanCountAllBound`).
   - **AdamW:** `Program.evalFloatThread .triv` directly on `adamwBound` (and `coupledL2Bound`).
   - **Gradient Clipping — coefficient stage:** `pCoeff.evalFloatThread .triv ⟨0, [0]⟩ 0` directly on `pCoeff` (`coefficientKernel`, `unclampedCoefficientKernel`, or any supplied coefficient `Program`).
2. **Verbatim-AST pin-guarded model runners** (accept **only** the pinned `Program` AST and return `none` on any quotation mutation; verified by committed mutated-quotation-with-old-pin controls):
   - **Gradient Clipping — reduction & scaling stages:** `tilelangGradClipFrontend` checks `progs.1 = TileLang.reduceTileKernel ∧ progs.2.2 = TileLang.scaleKernel` (returning `none` otherwise, witnessed by `GradClip.gradClip_mutReduceTileKernel_rejected`) before running the signed A5 grids `runFirstPass` / `runTreeReduce` / `runScaleAll`.
   - **Multi-Rank DDP Allreduce:** `compileTileScaleAllReduce` is a pin-guarded verbatim-AST recognizer that checks `p.noncoherentLoadsAccepted` and exact AST equality to `AllReduceTileScale.oneShotProgram` or `AllReduceTileScale.twoShotProgram` (returning `none` on any mutation, witnessed by `AllReduce.allReduce_mutOneShotProgram_rejected`), dispatching to the landed `oneShotLaunch` / `twoShotLaunch` models via `renameLaunch`.

---

## 2. Bench-Local Executors & Serialisations Used on Both Sides

Per the `proved on an abstract model` disclosure requirement, the exact bench-local executors, compilers, and state serialisations used on each side are:

Note on attention pipelining: the TileLang attention executors serialise the CTA schedule and the `T.Pipelined` loop; pipelining erasure is unsigned `#102`.

| Family | Landed Triton / Triton-dist Side | Landed TileLang / TileScale Side | Shared Base & State Adapter |
|---|---|---|---|
| **1A. Attention Forward** | `Attention.Forward.kernel` (`ComputeKernel`) executed by `VeriTile.Triton.exec`, reusing `Attention.Forward.projection_ok` and `Attention.Forward.forward_correct`. | Quoted `flashattnProgram` compiled by `compileFlashAttn` (`compileFlashAttn_flashattnProgram`) and executed via `evalFlashAttnProgram` over signed A5 contracts (`copyContract .triv`, `gemmContract supportConservative`, `fillContract`, `reduceContract .sum`, `writeContract`) and the **bench-local `max` contract** `reduceMaxWithBotContract` (not core `reduceValue`, because core `readFloat` turns an invalid read into a legal typed `−∞`; deferrable core fix `#2275`), reusing `flashattnProgram_causal_forward_cta_correct` and `tilelang_noncausal_forward_cta_correct`. | Shared input-reading `attnFwdCanonAlg`; `attnFwdViews` aligns `FA1Views4D` strides with `TileLang.Forward.Config`; `attnFwdBlockToDist` serialises `"Q", "K", "V", "Output"` `.real` cells to `.fp16` `DistState` cells under `RoundingModel.triv`. Exact `log2Scale D = defaultScale D / Real.log 2` boundary inherited from `Forward/Correct.lean`. |
| **1B. Attention Backward** | Whole-grid `Attention.Backward.kernel` (`ComputeKernel`, single `(batch, head)` slice, `T = blockM * kvBlocks`) executed via `Kernel.ProgramRun` + permutation-invariant `atomicAddRealSum` for `dQ` and unique-owner `dK`/`dV`, reusing `Attention.Backward.projection_ok` and `Attention.Backward.backward_correct`. | Quoted `flashattnBwdProgram` compiled by `compileFlashAttnBwd` (`compileFlashAttnBwd_ok`) and executed via `execCompiledBwdGrid` over signed A5 contracts + A5.6 `atomicRMW .add` emissions, reusing `compiled_causal_backward_correct` and `bwd_grid_correct_gen`. | Shared input-reading `attnBwdCanonAlg` (guarded by `bwdDQZero`: `dQ = 0`); `B = 1, H = 1` exact offset alignment (`global4DAddr = rowOff`); `attnBwdBlockToDist` performs exact `lseBase2` (`ln → log₂`) conversion and Stage-1 `rowCorrectionMasked` `Delta` precomputation. |
| **2. Cross-Entropy** | Multi-stage `CrossEntropy.runCrossEntropy` (row forward, active-count/mean reduction, row backward `ComputeKernel`s), reusing `forward_correct`, `backward_correct`, and `projection_ok`. | Quoted `(rowFwdBound, meanBound, bwdBound)` (`TileLang.Program`s) executed directly via `Program.evalFloatThread .triv` on each CTA/thread through `ceTileLangRun`, reusing `forward_correct`, `backward_correct`, `mean_countAll_eval`. | Shared input-reading `ceCanonAlg` (guarded by valid target index bounds `0 ≤ target < C ∨ target = ignoreIndex`); `ceBlockToDist` serialises logits, integer targets, and outputs between `BlockState` and single-rank `DistState`. |
| **3. AdamW** | Public `VeriTile.NanoGPT.AdamW.launchKernel` (`ComputeKernel`) lowered directly through frozen `tritonProjection` (`tritonFrontend`), reusing `launch_correct`, `launch_frame`, and `tensor_launch`. | Quoted `adamwBound` (`TileLang.Program`) executed directly via `Program.evalFloatThread .triv`, reusing `adamw_correct` and `coupledL2_correct`. | Direct `CrossFrontendEquiv tritonProjection (tilelangAdamWProjection ...)` (per-element `AlgKernel`) plus whole-grid `adamw_tensor_grid_equiv` matching Triton `tensor_launch`. `adamwBlockToDist` / `adamwDistToBlock` maps `theta, gradient, first, second` to TileLang global buffers `P_in, G, M, V, Cfg`. |
| **4. Gradient Clipping** | Multi-tensor, multi-stage `TritonSource.runClip` (`clipStages`), reusing `clip_correct` and `clip_ordinary_correct`. | **Direct AST evaluation** on `pCoeff`: `pCoeff.evalFloatThread .triv ⟨0, [0]⟩ 0` (`coefficientKernel` / `unclampedCoefficientKernel`); **verbatim-AST pin-guarded model runner** on `(pReduce, pScale)` checking `progs.1 = reduceTileKernel ∧ progs.2.2 = scaleKernel` before executing signed A5 grids (`runFirstPass`/`runTreeReduce`/`runScaleAll`), reusing `clip_protocol_correct` and `unclampedCoefficient_eval`. | Shared input-reading `gradClipCanonAlg`; `gradClipBlockToDist` maps multi-tensor gradient regions and norm scratch buffers between `BlockState` and `DistState`. |
| **5. Multi-Rank Allreduce** | Signed Triton-distributed launches `AllReduceTritonDist.Proofs.launch` (`OneShot` 1D `nbi = false`, `OneShot_TMA` 2D `nbi = true`), reusing the signed/frozen theorems `oneShot_repaired_implementsAll` and `oneShotTMA_repaired_implementsAll`. | **Verbatim-AST pin-guarded model runner:** `compileTileScaleAllReduce` checks `p.noncoherentLoadsAccepted` and exact AST equality to `oneShotProgram` / `twoShotProgram` (`compileTileScaleAllReduce_oneShot`, `compileTileScaleAllReduce_twoShot`; returns `none` on any quotation mutation) and dispatches to the landed `oneShotLaunch` / `twoShotLaunch` models, reusing `oneShot_implementsAll`, `twoShot_implementsAll`, `oneShot_completes`, `twoShot_completes`, and `twoShot_frame_reachable`. | Multi-rank `VeriTile.Dist` semantics (`DistEquiv` and `DistCrossFrontendEquiv`); explicit region bijections `ρOneShot` (`mcast_buf ↔ ar_input`, `result ↔ ar_output`) and `ρTwoShot` (`mcast_buf ↔ ar_output`) transported by `renameLaunch_complete_iff` over `PlainLaunch`, plus `embedLeftLaunch` / `embedRightLaunch` sum-PC embeddings into `tileScaleAllReduceFrontend`. |

---

## 3. Headline Theorem Inventory

### Positive Cross-Frontend Equivalence Theorems
1. **Attention Forward:** `Attention.attentionForward_crossFrontend_equiv` (`CrossFrontendEquiv`)
2. **Attention Backward:** `Attention.attentionBackward_crossFrontend_equiv` (`CrossFrontendEquiv`)
3. **Cross-Entropy:** `CrossEntropy.crossEntropy_crossFrontend_equiv`, `CrossEntropy.crossEntropy_crossFrontend_equiv_of_bind` (`CrossFrontendEquiv`)
4. **AdamW:** `AdamW.adamw_crossFrontend_equiv`, `AdamW.adamw_crossFrontend_equiv_of_bind`, `AdamW.adamw_tensor_grid_equiv` (`CrossFrontendEquiv` + whole-grid agreement)
5. **Gradient Clipping:** `GradClip.gradClip_crossFrontend_equiv` (`CrossFrontendEquiv`)
6. **Multi-Rank Allreduce:**
   - `AllReduce.allReduce_oneShot_distEquiv`, `AllReduce.allReduce_oneShot_distCrossFrontendEquiv`
   - `AllReduce.allReduce_oneShotTMA_distEquiv`, `AllReduce.allReduce_oneShotTMA_distCrossFrontendEquiv`
   - `AllReduce.allReduce_twoShot_distEquiv`, `AllReduce.allReduce_twoShot_distCrossFrontendEquiv`
   - `AllReduce.allReduce_ddpMean_distEquiv`
7. **Umbrella Bundle:** `Batch2.batch2_all_five_families_positive_and_discriminating`

### Universal (`∀ P₂`) Discriminating Negative Controls & Paired Same-State Positives
Every negative control quantifies universally over **all** `Projection P₂` (or `DistSegmentProjection P₂`) and is paired with a passing positive witness on the **exact same start state**:

| Family | Shared Start State | Universal (`∀ P₂`) Refutation | Disagreement Witnessed | Paired Same-State Positive |
|---|---|---|---|---|
| **1A. Attention Forward** | `Attention.attnFwdNegInit` (`cfg4, CTA (0,0,1)`) | `attentionForward_noncausal_not_crossFrontend` (running `isCausal = false`) & `attentionForward_mutStrictGt_not_crossFrontend` (AST mutation `mutFlashAttn_causalStrictGt`) | Running non-causal outputs `> 90` vs causal Triton `< 5` at `Output[0,0,2,0]`; AST mutation fails `compileFlashAttn` | `attentionForward_negInit_positive` |
| **1B. Attention Backward** | `Attention.attnBwdNegInit` (`cfg4, sched4Rev`) | `attentionBackward_noncausal_not_crossFrontend` (running `isCausal = false`) & `attentionBackward_mutDropCausalMask_not_crossFrontend` (AST mutation `mutBwdDropCausalMask`) | Running non-causal outputs `dQ[0,0] = 1/2` vs causal Triton `0`; AST mutation fails `compileFlashAttnBwd` | `attentionBackward_negInit_positive` |
| **2. Cross-Entropy** | `CrossEntropy.ceNegInit` (1 active + 1 ignored row) | `crossEntropy_countAll_not_crossFrontend` (`meanCountAllBound 2`) | Unmasked mean divides by `2` instead of active count `1` (`loss/2 < loss`) | `crossEntropy_negInit_positive` |
| **3. AdamW** | `AdamW.adamwNegInit` (`p=2, g=0, m=0, v=0, lr=0.1, wd=0.1`) | `adamw_coupledL2_not_crossFrontend` (`coupledL2Bound 4`) | Coupled L2 injects decay into first moment `first[0] = 1/50 ≠ 0` | `adamw_negInit_positive` |
| **4. Gradient Clipping** | `GradClip.gradClipNegInit` (`‖g‖ = 1 ≤ max_norm = 5`) | `gradClip_unclamped_not_crossFrontend` (`unclampedCoefficientKernel`) + pin-mutation control `gradClip_mutReduceTileKernel_rejected` (`mutReduceTileKernel`) | Unclamped scales up by `5 / (1 + ε) ≠ 1` when `‖g‖ < max_norm`; mutating `reduceTileKernel` returns `none` | `gradClip_negInit_positive` |
| **5. Multi-Rank Allreduce** | `AllReduce.allReduceNegInit` (`W = 2, N = 5`, rank 0 = `1`, rank 1 = `3`) | `allReduce_twoShot_droppedTail_not_distEquiv` & `allReduce_twoShot_droppedTail_not_distCrossFrontendEquiv` (`twoShotProgram` on `droppedTailGeom`) + pin-mutation control `allReduce_mutOneShotProgram_rejected` (`mutOneShotProgram`) | Tail element `ar_output[0, 4]` stays `1` in `two_shot` vs `4` in Triton-dist `OneShot`; mutating `oneShotProgram` returns `none` / `False` | `allReduce_negInit_positive` (`oneShotProgram` on `W = 2, N = 5`) |

---

## 4. Residual Scope & Non-Claims

- **Attention `T.Pipelined` erasure (unsigned `#102`):** The TileLang attention executors serialise the CTA schedule and the `T.Pipelined` loop; pipelining erasure is unsigned `#102`.
- **No IEEE-754 floating-point claim:** All equivalences are over exact `ℝ` (`RoundingModel.triv`), introducing zero new floating-point rules (`#1677`–`#1691`).
- **Attention Forward `log2(e)` constant boundary:** Inherited verbatim from `bench/nanogpt/attention/tilelang/Forward/Correct.lean` (`log2Scale D = defaultScale D / Real.log 2` vs upstream 8-decimal literal `1.44269504`).
- **Attention Backward single-slice scope:** Triton's landed `Attention.Backward.kernel` models a single `(batch, head)` launch, so `attentionBackward_crossFrontend_equiv` compares single-slice geometries (`cfg.B = 1, cfg.H = 1`) with exact `lseBase2` and Stage-1 `Delta` alignment.
- **No GPU execution / UNSIGNED:** All proofs live in `bench/nanogpt/equiv/` under library `NanoGPTEquivBatch2` and do not alter any frozen base file or front-end directory.
