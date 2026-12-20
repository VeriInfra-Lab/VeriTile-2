import VeriTile.Triton.DSL.BoolTerms
import bench.nanogpt.equiv.Batch2

/-!
# Closed Zero-Binder Public Client & Trust-Assumption Guard for nanoGPT Batch 2 (#223)

Zero `open private`, zero `native_decide`, zero `sorry`.
Exercises every Batch-2 kernel family through its public `CrossFrontendEquiv` / `DistEquiv` /
`DistCrossFrontendEquiv` interface:
1. **Attention Forward & Backward:** exact concrete readbacks + universal (`∀ P₂`) running
   non-causal and AST-mutation refutations + same-state positive witnesses on `attnFwdNegInit`
   and `attnBwdNegInit`.
2. **Cross-Entropy:** concrete mixed active/ignored batch readback + all-ignored batch readback +
   universal (`∀ P₂`) unmasked `meanCountAllBound` refutation + same-state positive witness on
   `ceNegInit`.
3. **AdamW:** concrete decoupled step readback (`theta = 99/50, first = 0, second = 0`) +
   whole-grid `adamw_tensor_grid_equiv` + universal (`∀ P₂`) `coupledL2Bound` (`first = 1/50`)
   refutation + same-state positive witness on `adamwNegInit`.
4. **Gradient Clipping:** concrete readback (`norm = 1, grad0[0] = 1`) + universal (`∀ P₂`)
   `unclampedCoefficientKernel` (`5 / (1 + ε)`) refutation + same-state positive witness on
   `gradClipNegInit`.
5. **Multi-Rank DDP Allreduce:** concrete `W = 2, N = 5` readback (`ar_output[0, 4] = 4`,
   `ddpMean = 2`) + `OneShot_TMA` 2D and `TwoShot` positive `DistCrossFrontendEquiv` witnesses +
   universal (`∀ P₂`) dropped-tail `twoShotProgram` (`ar_output[0, 4] = 1 ≠ 4`) refutation +
   same-state `oneShotProgram` positive witness on `allReduceNegInit`.
6. **`#guard_msgs in #print_trust_assumptions`** pinning `none` on every headline theorem.
-/

namespace VeriTile.Bench.NanoGPT.Equiv.Batch2.Check

open VeriTile.Triton VeriTile.Dist VeriTile.Equiv VeriTile.Equiv.CrossFrontend
open VeriTile.Bench.NanoGPT.Equiv.Batch2

noncomputable section

set_option maxRecDepth 32768
set_option maxHeartbeats 16000000

/-! ## 1A. Attention Forward: Concrete Readback + Negative Controls + Same-State Positive -/

theorem check_attentionForward_readback_and_controls :
    -- Positive CrossFrontendEquiv on `attnFwdNegInit` (`cfg4, CTA (0, 0, 1)`)
    CrossFrontendEquiv Attention.tritonAttnFwdProjection Attention.tilelangAttnFwdProjection
      Attention.attnFwdNegTritonProg
      ⟨VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.flashattnProgram,
        true, VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.cfg4, 0, 0, 1⟩
      .triv Attention.attnFwdNegInit ∧
    -- Concrete causal readback from BOTH frontends (`Output[0, 0, 2, 0] ∈ (3, 5)`)
    (∃ t u,
      Attention.tritonAttnFwdFrontend.run Attention.attnFwdNegTritonProg .triv Attention.attnFwdNegInit = some t ∧
      Attention.tilelangAttnFwdFrontend.run
        ⟨VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.flashattnProgram,
          true, VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.cfg4, 0, 0, 1⟩
        .triv Attention.attnFwdNegInit = some u ∧
      t.readMem "Output" (Attention.fwdQOff VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.cfg4 0 0 2 0) =
        u.readMem "Output" (Attention.fwdQOff VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.cfg4 0 0 2 0) ∧
      (3 : ℝ) < t.readMem "Output" (Attention.fwdQOff VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.cfg4 0 0 2 0) ∧
      t.readMem "Output" (Attention.fwdQOff VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.cfg4 0 0 2 0) < 5) ∧
    -- Running non-causal negative control (`> 90`) + universal `∀ P₂` refutations
    (∃ uBad,
      Attention.tilelangAttnFwdFrontend.run
        ⟨VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.flashattnProgram,
          false, VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.cfg4, 0, 0, 1⟩
        .triv Attention.attnFwdNegInit = some uBad ∧
      (90 : ℝ) < uBad.readMem "Output" (Attention.fwdQOff VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.cfg4 0 0 2 0)) ∧
    (∀ P₂ : Projection Attention.tilelangAttnFwdFrontend, ¬ CrossFrontendEquiv Attention.tritonAttnFwdProjection P₂
      Attention.attnFwdNegTritonProg
      ⟨VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.flashattnProgram,
        false, VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.cfg4, 0, 0, 1⟩
      .triv Attention.attnFwdNegInit) ∧
    (∀ P₂ : Projection Attention.tilelangAttnFwdFrontend, ¬ CrossFrontendEquiv Attention.tritonAttnFwdProjection P₂
      Attention.attnFwdNegTritonProg
      ⟨VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.mutFlashAttn_causalStrictGt,
        true, VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.cfg4, 0, 0, 1⟩
      .triv Attention.attnFwdNegInit) := by
  have hpos := Attention.attentionForward_negInit_positive
  obtain ⟨_, _, _, _, _, _, ⟨t, ht⟩, ⟨u, hu⟩, _⟩ := id hpos
  have hagree := crossFrontend_outputs_agree_of_run hpos ht hu ⟨0, by decide⟩
    (Attention.fwdQOff VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.cfg4 0 0 2 0)
  have hPort0 : (Attention.tritonAttnFwdFrontend.outputs Attention.attnFwdNegTritonProg).get ⟨0, by decide⟩ = "Output" := rfl
  rw [hPort0] at hagree
  have hReadEq :
      t.readMem "Output" (Attention.fwdQOff VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.cfg4 0 0 2 0) =
      u.readMem "Output" (Attention.fwdQOff VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.cfg4 0 0 2 0) := by
    unfold BlockState.readMem
    exact congrArg (fun c => match c.readAs .real with | some (some x) => x | _ => 0) hagree
  -- Extract exact causal value via `tritonAttnFwdProjection.adequate`
  have had := Attention.tritonAttnFwdProjection.adequate Attention.attnFwdNegTritonProg
    (Attention.attnFwdCanonAlg VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.cfg4 0 0 1)
    (by simp [Attention.tritonAttnFwdProjection, Attention.attnFwdNegTritonProg,
      VeriTile.Bench.NanoGPT.Attention.Forward.projection_ok])
    .triv Attention.attnFwdNegInit
  rw [Attention.attnFwdCanonAlg_execR, ht, Option.map_some, Option.map_some] at had
  have htMem : t.mem = (Attention.attnFwdResultState VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.cfg4 0 0 1 Attention.attnFwdNegInit).mem :=
    (Option.some.inj had).symm
  -- Read directly from `tilelangAttnFwdFrontend.run` on `flashattnProgram` to get `sdpa q4 k4 v4 (0,0,2,0)`
  have hbounds := VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.witness_multi_tile_causal_forward
  obtain ⟨uBad, huBad, _, hgt90⟩ := Attention.attentionForward_noncausal_runs_on_negInit
  have hTVal : t.readMem "Output" (Attention.fwdQOff VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.cfg4 0 0 2 0) =
      VeriTile.Bench.NanoGPT.Attention.sdpa
        VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.q4
        VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.k4
        VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.v4 (0, 0, 2, 0, ⟨⟩) := by
    -- Compare `t` against `tilelangAttnFwdProjection.adequate` on the same `u`:
    rw [hReadEq]
    have hRunC := VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.flashattnProgram_causal_forward_cta_correct
      VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.cfg4 0 0 1
      VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.q4
      VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.k4
      VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.v4
      (Attention.attnFwdBlockToDist Attention.attnFwdNegInit)
      (by
        have hdiv : ∀ (s d : Fin 4), (s.val * 4 + d.val) / 4 = s.val := fun s d => by omega
        have hmod : ∀ (s d : Fin 4), (s.val * 4 + d.val) % 4 = d.val := fun s d => by omega
        refine ⟨?_, ?_, ?_⟩
        · intro bz by_ s d hs
          fin_cases bz; fin_cases by_
          refine ⟨Attention.attnFwdNegInit.readMem "Q" (s * 4 + d.val), ?_, fun hs' => ?_⟩
          · simp [Attention.attnFwdBlockToDist, VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.cfg4,
              VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Config.qGlobalAddr,
              VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Config.qStrideB,
              VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Config.qStrideH,
              VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Config.qPhys]
          · simp [Attention.attnFwdNegInit, BlockState.readMem, hmod ⟨s, hs'⟩ d,
              VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.q4]
        · intro bz by_ s d hs
          fin_cases bz; fin_cases by_
          refine ⟨Attention.attnFwdNegInit.readMem "K" (s * 4 + d.val), ?_, fun hs' => ?_⟩
          · simp [Attention.attnFwdBlockToDist, VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.cfg4,
              VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Config.kvGlobalAddr,
              VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Config.kvStrideB,
              VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Config.kvStrideH,
              VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Config.kvPhys]
          · change s < 4 at hs'
            interval_cases s <;> fin_cases d <;>
              simp [Attention.attnFwdNegInit, BlockState.readMem,
                VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.k4]
        · intro bz by_ s d hs
          fin_cases bz; fin_cases by_
          refine ⟨Attention.attnFwdNegInit.readMem "V" (s * 4 + d.val), ?_, fun hs' => ?_⟩
          · simp [Attention.attnFwdBlockToDist, VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.cfg4,
              VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Config.kvGlobalAddr,
              VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Config.kvStrideB,
              VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Config.kvStrideH,
              VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Config.kvPhys]
          · change s < 4 at hs'
            interval_cases s <;> fin_cases d <;>
              simp [Attention.attnFwdNegInit, BlockState.readMem,
                VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.v4])
    obtain ⟨σC, hσRun, hσOut, _⟩ := hRunC
    simp only [Attention.tilelangAttnFwdFrontend, Attention.runTileLangAttnFwd, hσRun,
      Option.map_some, Option.some.injEq] at hu
    subst hu
    have hcell := hσOut ⟨0, by decide⟩ ⟨0, by decide⟩ (by decide)
    have hfold : ((Attention.fwdValidPairs VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.cfg4 1).foldl
        (fun st pair =>
          st.writeMem "Output"
            (Attention.fwdQOff VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.cfg4 0 0
              ((1 : Fin VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.cfg4.qBlocks).val * 2 + pair.1.val) pair.2.val)
            (WithBot.unbotD 0 (VeriTile.TileLang.Ops.readFloat .fp16
              (σC.cell (VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.cfg4.qGlobalAddr "Output" 0 0
                ((1 : Fin VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.cfg4.qBlocks).val * 2 + pair.1.val) pair.2.val)))))
        Attention.attnFwdNegInit).readMem "Output"
        (Attention.fwdQOff VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.cfg4 0 0 2 0) =
        WithBot.unbotD 0 (VeriTile.TileLang.Ops.readFloat .fp16
          (σC.cell (VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.cfg4.qGlobalAddr "Output" 0 0 2 0))) := by
      simp [Attention.fwdValidPairs, VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.cfg4,
        Attention.fwdQOff, VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Config.qStrideB,
        VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Config.qStrideH,
        VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Config.qPhys,
        BlockState.readMem, BlockState.writeMem, List.finRange]
    change σC.cell (VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check.cfg4.qGlobalAddr "Output" 0 0 2 0) = _ at hcell
    rw [hfold, hcell]
    rfl
  obtain ⟨_, _, _, _, _, _, _, _, _, hgt3, hlt5, _⟩ := hbounds
  exact ⟨hpos, ⟨t, u, ht, hu, hReadEq, by rwa [hTVal], by rwa [hTVal]⟩,
    ⟨uBad, huBad, hgt90⟩,
    Attention.attentionForward_noncausal_not_crossFrontend,
    Attention.attentionForward_mutStrictGt_not_crossFrontend⟩

/-! ## 1B. Attention Backward: Concrete Readback + Negative Controls + Same-State Positive -/

theorem check_attentionBackward_readback_and_controls :
    -- Positive CrossFrontendEquiv on `attnBwdNegInit` (`cfg4, sched4Rev`)
    CrossFrontendEquiv Attention.tritonAttnBwdProjection Attention.tilelangAttnBwdProjection
      ⟨VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.cfg4⟩
      Attention.attnBwdNegTileLangCausal .triv Attention.attnBwdNegInit ∧
    -- Concrete readbacks on all three output gradients (`dQ[0,0]=0, dQ[1,0]=1/8, dK[1,1]=95/288, dV[1,0]=13/12`)
    (∃ t u,
      Attention.tritonAttnBwdFrontend.run
        ⟨VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.cfg4⟩ .triv Attention.attnBwdNegInit = some t ∧
      Attention.tilelangAttnBwdFrontend.run
        Attention.attnBwdNegTileLangCausal .triv Attention.attnBwdNegInit = some u ∧
      t.readMem "dQ" 0 = 0 ∧ u.readMem "dQ" 0 = 0 ∧
      t.readMem "dQ" 4 = (1 : ℝ) / 8 ∧ u.readMem "dQ" 4 = (1 : ℝ) / 8 ∧
      t.readMem "dK" 5 = (95 : ℝ) / 288 ∧ u.readMem "dK" 5 = (95 : ℝ) / 288 ∧
      t.readMem "dV" 4 = (13 : ℝ) / 12 ∧ u.readMem "dV" 4 = (13 : ℝ) / 12) ∧
    -- Running non-causal negative control (`dQ[0,0] = 1/2 ≠ 0`) + universal `∀ P₂` refutations
    (∃ uBad,
      Attention.tilelangAttnBwdFrontend.run
        Attention.attnBwdNegTileLangNonCausal .triv Attention.attnBwdNegInit = some uBad ∧
      uBad.readMem "dQ" 0 = (1 : ℝ) / 2) ∧
    (∀ P₂ : Projection Attention.tilelangAttnBwdFrontend, ¬ CrossFrontendEquiv Attention.tritonAttnBwdProjection P₂
      ⟨VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.cfg4⟩
      Attention.attnBwdNegTileLangNonCausal .triv Attention.attnBwdNegInit) ∧
    (∀ P₂ : Projection Attention.tilelangAttnBwdFrontend, ¬ CrossFrontendEquiv Attention.tritonAttnBwdProjection P₂
      ⟨VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.cfg4⟩
      Attention.attnBwdNegTileLangMutDropMask .triv Attention.attnBwdNegInit) := by
  have hpos := Attention.attentionBackward_negInit_positive
  obtain ⟨_, _, _, _, _, _, ⟨t, ht⟩, ⟨u, hu⟩, _⟩ := id hpos
  have hAgreeDQ0 : t.readMem "dQ" 0 = u.readMem "dQ" 0 := by
    have h := crossFrontend_outputs_agree_of_run hpos ht hu ⟨0, by decide⟩ 0
    have hp : (Attention.tritonAttnBwdFrontend.outputs ⟨VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.cfg4⟩).get ⟨0, by decide⟩ = "dQ" := rfl
    rw [hp] at h
    unfold BlockState.readMem
    exact congrArg (fun c => match c.readAs .real with | some (some x) => x | _ => 0) h
  have hAgreeDQ4 : t.readMem "dQ" 4 = u.readMem "dQ" 4 := by
    have h := crossFrontend_outputs_agree_of_run hpos ht hu ⟨0, by decide⟩ 4
    have hp : (Attention.tritonAttnBwdFrontend.outputs ⟨VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.cfg4⟩).get ⟨0, by decide⟩ = "dQ" := rfl
    rw [hp] at h
    unfold BlockState.readMem
    exact congrArg (fun c => match c.readAs .real with | some (some x) => x | _ => 0) h
  have hAgreeDK5 : t.readMem "dK" 5 = u.readMem "dK" 5 := by
    have h := crossFrontend_outputs_agree_of_run hpos ht hu ⟨1, by decide⟩ 5
    have hp : (Attention.tritonAttnBwdFrontend.outputs ⟨VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.cfg4⟩).get ⟨1, by decide⟩ = "dK" := rfl
    rw [hp] at h
    unfold BlockState.readMem
    exact congrArg (fun c => match c.readAs .real with | some (some x) => x | _ => 0) h
  have hAgreeDV4 : t.readMem "dV" 4 = u.readMem "dV" 4 := by
    have h := crossFrontend_outputs_agree_of_run hpos ht hu ⟨2, by decide⟩ 4
    have hp : (Attention.tritonAttnBwdFrontend.outputs ⟨VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.cfg4⟩).get ⟨2, by decide⟩ = "dV" := rfl
    rw [hp] at h
    unfold BlockState.readMem
    exact congrArg (fun c => match c.readAs .real with | some (some x) => x | _ => 0) h
  -- Pin exact rational values on `u` directly from `Backward.Check.witness_multi_tile_causal_backward`
  obtain ⟨_, _, plan, σFinal, es, hcomp, hrun, hdQ0, hdQ1, hdK11, hdV10, _, _⟩ :=
    VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.witness_multi_tile_causal_backward
  have hUvals : u.readMem "dQ" 0 = 0 ∧ u.readMem "dQ" 4 = (1 : ℝ) / 8 ∧
      u.readMem "dK" 5 = (95 : ℝ) / 288 ∧ u.readMem "dV" 4 = (13 : ℝ) / 12 := by
    have had := Attention.tilelangAttnBwdProjection.adequate Attention.attnBwdNegTileLangCausal
      (Attention.attnBwdCanonAlg 4 4)
      (by simp [Attention.tilelangAttnBwdProjection, Attention.attnBwdNegTileLangCausal,
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.compileFlashAttnBwd_ok]; rfl)
      .triv Attention.attnBwdNegInit
    have hDQZ4 : Attention.bwdDQZero 4 4 Attention.attnBwdNegInit := Attention.attnBwdNegInit_dQZero
    rw [Attention.attnBwdCanonAlg_execR, if_pos hDQZ4,
      hu, Option.map_some, Option.map_some] at had
    have huMem : u.mem = (Attention.attnBwdResultState 4 4 Attention.attnBwdNegInit).mem :=
      (Option.some.inj had).symm
    have hMkIn : VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.BwdInputsLoaded
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.cfg4
        (VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.mkBwdState4
          VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.qFix
          VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.kFix
          VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.vFix
          VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.dOFix
          (VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.causalLseNat
            VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.qFix
            VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.kFix)
          (Attention.bwdCausalDelta 4 4 Attention.attnBwdNegInit))
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.qFix
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.kFix
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.vFix
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.dOFix
        (VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.causalLseNat
          VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.qFix
          VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.kFix)
        (Attention.bwdCausalDelta 4 4 Attention.attnBwdNegInit) := by
      have hdiv : ∀ (s d : Fin 4), (s.val * 4 + d.val) / 4 = s.val := fun s d => by omega
      have hmod : ∀ (s d : Fin 4), (s.val * 4 + d.val) % 4 = d.val := fun s d => by omega
      have hfin1 : ∀ x : Fin 1, x = ⟨0, by decide⟩ := fun x => Fin.ext (by omega)
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
      · intro b h s d; rw [hfin1 b, hfin1 h]; change (VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.mkBwdState4 _ _ _ _ _ _).cell (VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.global4DAddr 1 4 4 "Q" 0 0 s.val d.val) = _; simp [VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.mkBwdState4, VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.global4DAddr, VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.sentinelAddr, hdiv s d, hmod s d]; rfl
      · intro b h s d; rw [hfin1 b, hfin1 h]; change (VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.mkBwdState4 _ _ _ _ _ _).cell (VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.global4DAddr 1 4 4 "K" 0 0 s.val d.val) = _; simp [VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.mkBwdState4, VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.global4DAddr, VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.sentinelAddr, hdiv s d, hmod s d]; rfl
      · intro b h s d; rw [hfin1 b, hfin1 h]; change (VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.mkBwdState4 _ _ _ _ _ _).cell (VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.global4DAddr 1 4 4 "V" 0 0 s.val d.val) = _; simp [VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.mkBwdState4, VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.global4DAddr, VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.sentinelAddr, hdiv s d, hmod s d]; rfl
      · intro b h s d; rw [hfin1 b, hfin1 h]; change (VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.mkBwdState4 _ _ _ _ _ _).cell (VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.global4DAddr 1 4 4 "dO" 0 0 s.val d.val) = _; simp [VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.mkBwdState4, VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.global4DAddr, VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.sentinelAddr, hdiv s d, hmod s d]; rfl
      · intro b h s; rw [hfin1 b, hfin1 h]; have hs4 : s.val < 4 := s.isLt; change (VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.mkBwdState4 _ _ _ _ _ _).cell (VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.global3DAddr 1 4 "lse" 0 0 s.val) = _; simp [VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.mkBwdState4, VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.global3DAddr, VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.sentinelAddr]; rw [if_pos hs4]; rfl
      · intro b h s; rw [hfin1 b, hfin1 h]; have hs4 : s.val < 4 := s.isLt; change (VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.mkBwdState4 _ _ _ _ _ _).cell (VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.global3DAddr 1 4 "Delta" 0 0 s.val) = _; simp [VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.mkBwdState4, VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.global3DAddr, VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.sentinelAddr]; rw [if_pos hs4]; rfl
    have hMkDQZ : ∀ (b : Fin VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.cfg4.B)
        (h : Fin VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.cfg4.H)
        (s : Fin VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.cfg4.T)
        (d : Fin VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.cfg4.D),
        (VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.mkBwdState4
          VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.qFix
          VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.kFix
          VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.vFix
          VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.dOFix
          (VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.causalLseNat
            VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.qFix
            VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.kFix)
          (Attention.bwdCausalDelta 4 4 Attention.attnBwdNegInit)).cell
          (VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.global4DAddr 1 4 4 "dQ" b.val h.val s.val d.val) =
          VeriTile.TileLang.Ops.floatCell .fp32 (some 0) := by
      intro b h s d
      simp [VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.mkBwdState4,
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.global4DAddr,
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.sentinelAddr]
    -- Equate `bwdRead4D ... attnBwdNegInit` with `qFix, kFix, vFix, dOFix, causalLseNat`
    have hdiv : ∀ (s d : Fin 4), (s.val * 4 + d.val) / 4 = s.val := fun s d => by omega
    have hmod : ∀ (s d : Fin 4), (s.val * 4 + d.val) % 4 = d.val := fun s d => by omega
    have hfin1 : ∀ x : Fin 1, x = ⟨0, by decide⟩ := fun x => Fin.ext (by omega)
    have hQ : Attention.bwdRead4D 4 4 "Q" Attention.attnBwdNegInit = VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.qFix := by
      funext ⟨_, _, s, d, _⟩; simp [Attention.bwdRead4D, BlockState.readMem, Attention.attnBwdNegInit, hmod s d,
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.qFix]
    have hK : Attention.bwdRead4D 4 4 "K" Attention.attnBwdNegInit = VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.kFix := by
      funext ⟨_, _, s, d, _⟩; simp [Attention.bwdRead4D, BlockState.readMem, Attention.attnBwdNegInit, hdiv s d, hmod s d,
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.kFix]
    have hV : Attention.bwdRead4D 4 4 "V" Attention.attnBwdNegInit = VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.vFix := by
      funext ⟨_, _, s, d, _⟩; simp [Attention.bwdRead4D, BlockState.readMem, Attention.attnBwdNegInit, hdiv s d, hmod s d,
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.vFix]
    have hDO : Attention.bwdRead4D 4 4 "dO" Attention.attnBwdNegInit = VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.dOFix := by
      funext ⟨_, _, s, d, _⟩; simp [Attention.bwdRead4D, BlockState.readMem, Attention.attnBwdNegInit, hmod s d,
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.dOFix]
    have hL : Attention.bwdReadLSE3D 4 Attention.attnBwdNegInit =
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.causalLseNat
          VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.qFix
          VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.kFix := by
      funext ⟨b, h, s, _⟩; rw [hfin1 b, hfin1 h]; simp [Attention.bwdReadLSE3D, BlockState.readMem, Attention.attnBwdNegInit, s.isLt]
    have hDeltaEq : Attention.bwdCausalDelta 4 4 Attention.attnBwdNegInit =
        fun (b, h, i, _) => VeriTile.Examples.FA1Backward.rowCorrectionMasked (fun a c => decide (c.val ≤ a.val))
          (VeriTile.Examples.sliceBH VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.qFix b h)
          (VeriTile.Examples.sliceBH VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.kFix b h)
          (VeriTile.Examples.sliceBH VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.vFix b h)
          (VeriTile.Examples.sliceBH VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.dOFix b h)
          (VeriTile.Examples.FA1Backward.sliceBHLSE
            (VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.causalLseNat
              VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.qFix
              VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.kFix) b h)
          (VeriTile.Bench.NanoGPT.Attention.defaultScale 4) i := by
      unfold Attention.bwdCausalDelta; rw [hQ, hK, hV, hDO, hL]
    rw [hDeltaEq] at hMkIn hMkDQZ
    obtain ⟨plan2, σ2, es2, hcomp2, hrun2, _, hvals2, _, _⟩ :=
      VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.compiled_causal_backward_correct
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.cfg4
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.qFix
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.kFix
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.vFix
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.dOFix
        (VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.causalLseNat
          VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.qFix
          VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.kFix)
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.sched4Rev
        (by decide)
        (by
          rintro ⟨⟨b, hb⟩, ⟨h, hh⟩, ⟨k, hk⟩⟩
          change b < 1 at hb; change h < 1 at hh; change k < 2 at hk
          have : b = 0 := by omega
          have : h = 0 := by omega
          subst_vars
          have : k = 0 ∨ k = 1 := by omega
          rcases this with rfl | rfl <;> simp [VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.sched4Rev])
        _ hMkIn hMkDQZ
    have hpeq : plan2 = plan := Except.ok.inj (hcomp2.symm.trans hcomp)
    subst hpeq
    have hσeq : σ2 = σFinal := congrArg Prod.fst (Option.some.inj (hrun2.symm.trans hrun))
    have hvQ0 : (VeriTile.Examples.FA1Backward.attentionBackwardReal4DCausal
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.qFix
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.kFix
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.vFix
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.dOFix
        (VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.causalLseNat
          VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.qFix
          VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.kFix)
        (VeriTile.Bench.NanoGPT.Attention.defaultScale 4)).dQ (⟨0, by decide⟩, ⟨0, by decide⟩, ⟨0, by decide⟩, ⟨0, by decide⟩, ⟨⟩) = 0 := by
      have h1 := (hvals2 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩).1
      dsimp only [VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.cfg4] at h1
      rw [hσeq] at h1
      exact Option.some.inj (congrArg (VeriTile.TileLang.Ops.readFloat .fp32) (h1.symm.trans hdQ0))
    have hvQ1 : (VeriTile.Examples.FA1Backward.attentionBackwardReal4DCausal
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.qFix
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.kFix
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.vFix
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.dOFix
        (VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.causalLseNat
          VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.qFix
          VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.kFix)
        (VeriTile.Bench.NanoGPT.Attention.defaultScale 4)).dQ (⟨0, by decide⟩, ⟨0, by decide⟩, ⟨1, by decide⟩, ⟨0, by decide⟩, ⟨⟩) = (1 : ℝ) / 8 := by
      have h1 := (hvals2 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩ ⟨0, by decide⟩).1
      dsimp only [VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.cfg4] at h1
      rw [hσeq] at h1
      exact Option.some.inj (congrArg (VeriTile.TileLang.Ops.readFloat .fp32) (h1.symm.trans hdQ1))
    have hvK11 : (VeriTile.Examples.FA1Backward.attentionBackwardReal4DCausal
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.qFix
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.kFix
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.vFix
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.dOFix
        (VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.causalLseNat
          VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.qFix
          VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.kFix)
        (VeriTile.Bench.NanoGPT.Attention.defaultScale 4)).dK (⟨0, by decide⟩, ⟨0, by decide⟩, ⟨1, by decide⟩, ⟨1, by decide⟩, ⟨⟩) = (95 : ℝ) / 288 := by
      have h1 := (hvals2 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩ ⟨1, by decide⟩).2.1
      dsimp only [VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.cfg4] at h1
      rw [hσeq] at h1
      exact Option.some.inj (congrArg (VeriTile.TileLang.Ops.readFloat .fp16) (h1.symm.trans hdK11))
    have hvV10 : (VeriTile.Examples.FA1Backward.attentionBackwardReal4DCausal
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.qFix
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.kFix
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.vFix
        VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.dOFix
        (VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.causalLseNat
          VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.qFix
          VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.kFix)
        (VeriTile.Bench.NanoGPT.Attention.defaultScale 4)).dV (⟨0, by decide⟩, ⟨0, by decide⟩, ⟨1, by decide⟩, ⟨0, by decide⟩, ⟨⟩) = (13 : ℝ) / 12 := by
      have h1 := (hvals2 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩ ⟨0, by decide⟩).2.2
      dsimp only [VeriTile.Bench.NanoGPT.Attention.TileLang.Backward.Check.cfg4] at h1
      rw [hσeq] at h1
      exact Option.some.inj (congrArg (VeriTile.TileLang.Ops.readFloat .fp16) (h1.symm.trans hdV10))
    refine ⟨?_, ?_, ?_, ?_⟩
    · simp only [BlockState.readMem, huMem, Attention.attnBwdResultState, Attention.writeBwdGrads,
        Attention.bwdPairs, List.finRange, BlockState.writeMem, hQ, hK, hV, hDO, hL]
      simpa using hvQ0
    · simp only [BlockState.readMem, huMem, Attention.attnBwdResultState, Attention.writeBwdGrads,
        Attention.bwdPairs, List.finRange, BlockState.writeMem, hQ, hK, hV, hDO, hL]
      simpa using hvQ1
    · simp only [BlockState.readMem, huMem, Attention.attnBwdResultState, Attention.writeBwdGrads,
        Attention.bwdPairs, List.finRange, BlockState.writeMem, hQ, hK, hV, hDO, hL]
      simpa using hvK11
    · simp only [BlockState.readMem, huMem, Attention.attnBwdResultState, Attention.writeBwdGrads,
        Attention.bwdPairs, List.finRange, BlockState.writeMem, hQ, hK, hV, hDO, hL]
      simpa using hvV10
  obtain ⟨uBad, huBad, huBadVal⟩ := Attention.attentionBackward_noncausal_runs_on_negInit
  exact ⟨hpos,
    ⟨t, u, ht, hu, hAgreeDQ0.trans hUvals.1, hUvals.1,
      hAgreeDQ4.trans hUvals.2.1, hUvals.2.1,
      hAgreeDK5.trans hUvals.2.2.1, hUvals.2.2.1,
      hAgreeDV4.trans hUvals.2.2.2, hUvals.2.2.2⟩,
    ⟨uBad, huBad, huBadVal⟩,
    Attention.attentionBackward_noncausal_not_crossFrontend,
    Attention.attentionBackward_mutDropCausalMask_not_crossFrontend⟩

/-! ## 2. Cross-Entropy: Mixed + All-Ignored Batch Readbacks + Negative Control + Same-State Positive -/

/-- All-ignored 2-row, 2-class Cross-Entropy start state (`targets = [ignoreIndex, ignoreIndex]`, active count `0`). -/
def ceAllIgnoredInit : BlockState where
  regs _ _ _ := none
  mem r _ :=
    if r = CrossEntropy.ceNegRegions .targets then MemCell.of .int VeriTile.Bench.NanoGPT.CrossEntropy.ignoreIndex
    else MemCell.real 0
  pids _ := 0

theorem check_crossEntropy_readback_and_controls :
    -- Positive CrossFrontendEquiv on mixed active+ignored batch `ceNegInit`
    CrossFrontendEquiv CrossEntropy.tritonCrossEntropyProjection
      (CrossEntropy.tilelangCrossEntropyProjection CrossEntropy.ceNegTileLangCtx)
      CrossEntropy.ceNegTritonSpec
      (VeriTile.Bench.NanoGPT.CrossEntropy.TileLang.rowFwdBound 2 2,
       VeriTile.Bench.NanoGPT.CrossEntropy.TileLang.meanBound 2,
       VeriTile.Bench.NanoGPT.CrossEntropy.TileLang.bwdBound 2 2)
      .triv CrossEntropy.ceNegInit ∧
    -- Positive CrossFrontendEquiv on all-ignored batch `ceAllIgnoredInit` (active count = 0)
    CrossFrontendEquiv CrossEntropy.tritonCrossEntropyProjection
      (CrossEntropy.tilelangCrossEntropyProjection CrossEntropy.ceNegTileLangCtx)
      CrossEntropy.ceNegTritonSpec
      (VeriTile.Bench.NanoGPT.CrossEntropy.TileLang.rowFwdBound 2 2,
       VeriTile.Bench.NanoGPT.CrossEntropy.TileLang.meanBound 2,
       VeriTile.Bench.NanoGPT.CrossEntropy.TileLang.bwdBound 2 2)
      .triv ceAllIgnoredInit ∧
    -- Concrete running unmasked count-all negative control + universal `∀ P₂` refutation on `ceNegInit`
    (∃ v badLoss goodLoss,
      (CrossEntropy.tilelangCrossEntropyFrontend CrossEntropy.ceNegTileLangCtx).run
        (VeriTile.Bench.NanoGPT.CrossEntropy.TileLang.rowFwdBound 2 2,
         VeriTile.Bench.NanoGPT.CrossEntropy.TileLang.meanCountAllBound 2,
         VeriTile.Bench.NanoGPT.CrossEntropy.TileLang.bwdBound 2 2)
        .triv CrossEntropy.ceNegInit = some v ∧
      v.mem (CrossEntropy.ceNegRegions .out) 0 = MemCell.real badLoss ∧
      badLoss < goodLoss) ∧
    (∀ P₂ : Projection (CrossEntropy.tilelangCrossEntropyFrontend CrossEntropy.ceNegTileLangCtx),
      ¬ CrossFrontendEquiv CrossEntropy.tritonCrossEntropyProjection P₂
      CrossEntropy.ceNegTritonSpec
      (VeriTile.Bench.NanoGPT.CrossEntropy.TileLang.rowFwdBound 2 2,
       VeriTile.Bench.NanoGPT.CrossEntropy.TileLang.meanCountAllBound 2,
       VeriTile.Bench.NanoGPT.CrossEntropy.TileLang.bwdBound 2 2)
      .triv CrossEntropy.ceNegInit) := by
  have hAllIgnValid : VeriTile.Bench.NanoGPT.CrossEntropy.TargetsValid 2
      VeriTile.Bench.NanoGPT.CrossEntropy.ignoreIndex
      (fun i : Fin 2 => ceAllIgnoredInit.readMemValue .int (CrossEntropy.ceNegRegions .targets) i.val) := by
    intro i hne
    exfalso
    apply hne
    simp [ceAllIgnoredInit, BlockState.readMemValue, BlockState.readMemTyped, MemCell.of, MemCell.readAs]
  have hAllIgnPos := CrossEntropy.crossEntropy_crossFrontend_equiv
    CrossEntropy.ceNegTritonSpec CrossEntropy.ceNegTileLangCtx
    rfl rfl rfl rfl rfl rfl rfl rfl ceAllIgnoredInit hAllIgnValid
  obtain ⟨v, badLoss, goodLoss, hv, _, hvOut, hlt⟩ := CrossEntropy.crossEntropy_countAll_runs_on_negInit
  exact ⟨CrossEntropy.crossEntropy_negInit_positive, hAllIgnPos,
    ⟨v, badLoss, goodLoss, hv, hvOut, hlt⟩,
    CrossEntropy.crossEntropy_countAll_not_crossFrontend⟩

/-! ## 3. AdamW: Concrete Decoupled Readback + Grid Equivalence + Negative Control + Same-State Positive -/

theorem check_adamw_readback_and_controls :
    -- Positive CrossFrontendEquiv on `adamwNegInit`
    CrossFrontendEquiv tritonProjection (AdamW.tilelangAdamWProjection AdamW.adamwNegOpts 1 2)
      (VeriTile.NanoGPT.AdamW.launchKernel AdamW.adamwNegOpts 1 2)
      (VeriTile.Bench.NanoGPT.AdamW.TileLang.adamwBound 4) .triv AdamW.adamwNegInit ∧
    -- Concrete decoupled readbacks from BOTH frontends (`theta[0] = 99/50, first[0] = 0, second[0] = 0`)
    (∃ t u,
      tritonFrontend.run (VeriTile.NanoGPT.AdamW.launchKernel AdamW.adamwNegOpts 1 2) .triv AdamW.adamwNegInit = some t ∧
      (AdamW.tilelangAdamWFrontend AdamW.adamwNegOpts 1 2).run
        (VeriTile.Bench.NanoGPT.AdamW.TileLang.adamwBound 4) .triv AdamW.adamwNegInit = some u ∧
      t.readMem "theta" 0 = (99 : ℝ) / 50 ∧ u.readMem "theta" 0 = (99 : ℝ) / 50 ∧
      t.readMem "first" 0 = 0 ∧ u.readMem "first" 0 = 0 ∧
      t.readMem "second" 0 = 0 ∧ u.readMem "second" 0 = 0) ∧
    -- Running coupled-L2 negative control (`first[0] = 1/50 ≠ 0`) + universal `∀ P₂` refutation
    (∃ v,
      (AdamW.tilelangAdamWFrontend AdamW.adamwNegOpts 1 2).run
        (VeriTile.Bench.NanoGPT.AdamW.TileLang.coupledL2Bound 4) .triv AdamW.adamwNegInit = some v ∧
      v.mem "first" 0 = MemCell.real (1 / 50)) ∧
    (∀ P₂ : Projection (AdamW.tilelangAdamWFrontend AdamW.adamwNegOpts 1 2),
      ¬ CrossFrontendEquiv tritonProjection P₂
      (VeriTile.NanoGPT.AdamW.launchKernel AdamW.adamwNegOpts 1 2)
      (VeriTile.Bench.NanoGPT.AdamW.TileLang.coupledL2Bound 4) .triv AdamW.adamwNegInit) := by
  have hpos := AdamW.adamw_negInit_positive
  obtain ⟨_, _, _, _, _, _, ⟨t, ht⟩, ⟨u, hu⟩, _⟩ := id hpos
  have hAgree0 : t.readMem "theta" 0 = u.readMem "theta" 0 := by
    have h := crossFrontend_outputs_agree_of_run hpos ht hu ⟨0, by decide⟩ 0
    have hp : (tritonFrontend.outputs (VeriTile.NanoGPT.AdamW.launchKernel AdamW.adamwNegOpts 1 2)).get ⟨0, by decide⟩ = "theta" := by
      with_unfolding_all rfl
    rw [hp] at h
    unfold BlockState.readMem
    simpa using congrArg (fun c => match c.readAs .real with | some (some x) => x | _ => 0) h
  have hAgree1 : t.readMem "first" 0 = u.readMem "first" 0 := by
    have h := crossFrontend_outputs_agree_of_run hpos ht hu ⟨1, by decide⟩ 0
    have hp : (tritonFrontend.outputs (VeriTile.NanoGPT.AdamW.launchKernel AdamW.adamwNegOpts 1 2)).get ⟨1, by decide⟩ = "first" := by
      with_unfolding_all rfl
    rw [hp] at h
    unfold BlockState.readMem
    simpa using congrArg (fun c => match c.readAs .real with | some (some x) => x | _ => 0) h
  have hAgree2 : t.readMem "second" 0 = u.readMem "second" 0 := by
    have h := crossFrontend_outputs_agree_of_run hpos ht hu ⟨2, by decide⟩ 0
    have hp : (tritonFrontend.outputs (VeriTile.NanoGPT.AdamW.launchKernel AdamW.adamwNegOpts 1 2)).get ⟨2, by decide⟩ = "second" := by
      with_unfolding_all rfl
    rw [hp] at h
    unfold BlockState.readMem
    simpa using congrArg (fun c => match c.readAs .real with | some (some x) => x | _ => 0) h
  obtain ⟨fT, hfT, hmemT⟩ := AdamW.launchKernel_execR_mem .triv AdamW.adamwNegOpts 1 2 AdamW.adamwNegInit
  have hrunT : tritonFrontend.run (VeriTile.NanoGPT.AdamW.launchKernel AdamW.adamwNegOpts 1 2) .triv AdamW.adamwNegInit = some fT := by
    change (VeriTile.NanoGPT.AdamW.launchKernel AdamW.adamwNegOpts 1 2).toAlgorithm?.toOption.bind
      (fun k => execR .triv k AdamW.adamwNegInit) = some fT
    rw [AdamW.launchKernel_projects]; exact hfT
  have hteq : t = fT := Option.some.inj (ht.symm.trans hrunT)
  have hTvals : t.readMem "theta" 0 = (99 : ℝ) / 50 ∧ t.readMem "first" 0 = 0 ∧ t.readMem "second" 0 = 0 := by
    rw [hteq]
    have hp0 : (default : BlockState).pids 0 = 0 := rfl
    refine ⟨?_, ?_, ?_⟩
    · simp [BlockState.readMem, hmemT, AdamW.adamwBlockResult, BlockState.writeMem,
        VeriTile.NanoGPT.AdamW.readCell, AdamW.adamwNegInit, VeriTile.NanoGPT.AdamW.update,
        AdamW.adamwNegOpts, VeriTile.NanoGPT.AdamW.groupDecay, hp0]
      norm_num
    · simp [BlockState.readMem, hmemT, AdamW.adamwBlockResult, BlockState.writeMem,
        VeriTile.NanoGPT.AdamW.readCell, AdamW.adamwNegInit, VeriTile.NanoGPT.AdamW.update,
        AdamW.adamwNegOpts, VeriTile.NanoGPT.AdamW.groupDecay, hp0]
    · simp [BlockState.readMem, hmemT, AdamW.adamwBlockResult, BlockState.writeMem,
        VeriTile.NanoGPT.AdamW.readCell, AdamW.adamwNegInit, VeriTile.NanoGPT.AdamW.update,
        AdamW.adamwNegOpts, VeriTile.NanoGPT.AdamW.groupDecay, hp0]
  exact ⟨hpos,
    ⟨t, u, ht, hu, hTvals.1, hAgree0.symm.trans hTvals.1,
      hTvals.2.1, hAgree1.symm.trans hTvals.2.1,
      hTvals.2.2, hAgree2.symm.trans hTvals.2.2⟩,
    AdamW.adamw_coupledL2_runs_on_negInit,
    AdamW.adamw_coupledL2_not_crossFrontend⟩

/-! ## 4. Gradient Clipping: Concrete Readback + Negative Control + Same-State Positive -/

theorem check_gradClip_readback_and_controls :
    -- Positive CrossFrontendEquiv on `gradClipNegInit` (`‖g‖ = 1 ≤ max_norm = 5`)
    CrossFrontendEquiv (GradClip.tritonGradClipProjection GradClip.negGradClipLengths)
      (GradClip.tilelangGradClipProjection GradClip.gradClipNegTileLangCtx)
      GradClip.gradClipNegTritonSpec
      (VeriTile.Bench.NanoGPT.GradClip.TileLang.reduceTileKernel,
       VeriTile.Bench.NanoGPT.GradClip.TileLang.coefficientKernel,
       VeriTile.Bench.NanoGPT.GradClip.TileLang.scaleKernel)
      .triv GradClip.gradClipNegInit ∧
    -- Concrete readback: BOTH frontends write `grad0[0] = 1` (clamped at 1)
    (∃ t u,
      (GradClip.tritonGradClipFrontend GradClip.negGradClipLengths).run
        GradClip.gradClipNegTritonSpec .triv GradClip.gradClipNegInit = some t ∧
      (GradClip.tilelangGradClipFrontend GradClip.gradClipNegTileLangCtx).run
        (VeriTile.Bench.NanoGPT.GradClip.TileLang.reduceTileKernel,
         VeriTile.Bench.NanoGPT.GradClip.TileLang.coefficientKernel,
         VeriTile.Bench.NanoGPT.GradClip.TileLang.scaleKernel)
        .triv GradClip.gradClipNegInit = some u ∧
      t.readMem ⟨"grad0"⟩ 0 = 1 ∧ u.readMem ⟨"grad0"⟩ 0 = 1) ∧
    -- Running unclamped negative control (`5 / (1 + ε) ≠ 1`) + universal `∀ P₂` refutation
    (∃ v,
      (GradClip.tilelangGradClipFrontend GradClip.gradClipNegTileLangCtx).run
        (VeriTile.Bench.NanoGPT.GradClip.TileLang.reduceTileKernel,
         VeriTile.Bench.NanoGPT.GradClip.TileLang.unclampedCoefficientKernel,
         VeriTile.Bench.NanoGPT.GradClip.TileLang.scaleKernel)
        .triv GradClip.gradClipNegInit = some v ∧
      v.mem ⟨"grad0"⟩ 0 = MemCell.real (5 / (1 + VeriTile.Bench.NanoGPT.GradClip.epsilon))) ∧
    (∀ P₂ : Projection (GradClip.tilelangGradClipFrontend GradClip.gradClipNegTileLangCtx),
      ¬ CrossFrontendEquiv (GradClip.tritonGradClipProjection GradClip.negGradClipLengths) P₂
      GradClip.gradClipNegTritonSpec
      (VeriTile.Bench.NanoGPT.GradClip.TileLang.reduceTileKernel,
       VeriTile.Bench.NanoGPT.GradClip.TileLang.unclampedCoefficientKernel,
       VeriTile.Bench.NanoGPT.GradClip.TileLang.scaleKernel)
      .triv GradClip.gradClipNegInit) ∧
    -- Committed mutated-quotation-with-old-pin control (`mutReduceTileKernel` rejected with `none`)
    ((GradClip.tilelangGradClipFrontend GradClip.gradClipNegTileLangCtx).run
      (GradClip.mutReduceTileKernel,
       VeriTile.Bench.NanoGPT.GradClip.TileLang.coefficientKernel,
       VeriTile.Bench.NanoGPT.GradClip.TileLang.scaleKernel)
      .triv GradClip.gradClipNegInit = none) := by
  have hpos := GradClip.gradClip_negInit_positive
  obtain ⟨_, _, _, _, _, _, ⟨t, ht⟩, ⟨u, hu⟩, _⟩ := id hpos
  have hAgree : t.readMem ⟨"grad0"⟩ 0 = u.readMem ⟨"grad0"⟩ 0 := by
    have h := crossFrontend_outputs_agree_of_run hpos ht hu ⟨0, by decide⟩ 0
    have hp : ((GradClip.tritonGradClipFrontend GradClip.negGradClipLengths).outputs GradClip.gradClipNegTritonSpec).get ⟨0, by decide⟩ = ⟨"grad0"⟩ := rfl
    rw [hp] at h
    unfold BlockState.readMem
    exact congrArg (fun c => match c.readAs .real with | some (some x) => x | _ => 0) h
  have hT1 : t.readMem ⟨"grad0"⟩ 0 = 1 := by
    have had := (GradClip.tritonGradClipProjection GradClip.negGradClipLengths).adequate
      GradClip.gradClipNegTritonSpec
      (GradClip.gradClipCanonAlg GradClip.negGradClipLengths
        (fun t => GradClip.negTritonRegions (.grad t)) (GradClip.negTritonRegions .norm) 5)
      (by simp [GradClip.tritonGradClipProjection, GradClip.gradClipNegTritonSpec])
      .triv GradClip.gradClipNegInit
    have hneNorm : ("grad0" : String) ≠ (`Norm).toString := by
      rcases VeriTile.Bench.NanoGPT.GradClip.TileLang.simpleName_toString_cases "Norm" with h1 | h1 <;>
        (rw [show (`Norm).toString = (Lean.Name.str .anonymous "Norm").toString from rfl, h1]; decide)
    obtain ⟨fC, hfC, hfCMem⟩ := GradClip.gradClipCanonAlg_execR .triv GradClip.negGradClipLengths
      (fun t => GradClip.negTritonRegions (.grad t)) (GradClip.negTritonRegions .norm)
      (fun a b _ => by fin_cases a; fin_cases b; rfl)
      (fun t h => by
        fin_cases t
        exact hneNorm (congrArg (fun r => r.name) h))
      5 GradClip.gradClipNegInit
    rw [hfC, ht, Option.map_some, Option.map_some] at had
    have htMem := (Option.some.inj had).symm.trans hfCMem
    have hval := congrFun (congrFun htMem ⟨"grad0"⟩) 0
    have hnorm : VeriTile.Bench.NanoGPT.GradClip.globalNorm (lengths := GradClip.negGradClipLengths)
        (fun t i => GradClip.gradClipNegInit.readMem (GradClip.negTritonRegions (.grad t)) i.val) = 1 := by
      unfold VeriTile.Bench.NanoGPT.GradClip.globalNorm VeriTile.Bench.NanoGPT.GradClip.sumSquares
        VeriTile.Bench.NanoGPT.GradClip.tensorSumSquares
      rw [Fin.sum_univ_one]
      change Real.sqrt (∑ i : Fin 2, _) = 1
      rw [Fin.sum_univ_two]
      simp [GradClip.gradClipNegInit, GradClip.negTritonRegions, BlockState.readMem]
    have hcoeff : VeriTile.Bench.NanoGPT.GradClip.coefficient 5
        (VeriTile.Bench.NanoGPT.GradClip.globalNorm (lengths := GradClip.negGradClipLengths)
          (fun t i => GradClip.gradClipNegInit.readMem (GradClip.negTritonRegions (.grad t)) i.val)) = 1 :=
      (VeriTile.Bench.NanoGPT.GradClip.coefficient_eq_one_iff
        (VeriTile.Bench.NanoGPT.GradClip.globalNorm_nonneg _)).mpr
        (by rw [hnorm]; norm_num [VeriTile.Bench.NanoGPT.GradClip.epsilon])
    have hTMem : t.mem ⟨"grad0"⟩ 0 = MemCell.real 1 := by
      have hinj : Function.Injective (fun t : Fin 1 => GradClip.negTritonRegions (.grad t)) :=
        fun a b _ => by fin_cases a; fin_cases b; rfl
      have hsep : ∀ t : Fin 1, GradClip.negTritonRegions (.grad t) ≠ GradClip.negTritonRegions .norm :=
        fun t h => by fin_cases t; exact hneNorm (congrArg (fun r => r.name) h)
      have hcell := GradClip.gradClipCanonMem_grad hinj hsep
        (VeriTile.Bench.NanoGPT.GradClip.globalNorm (lengths := GradClip.negGradClipLengths)
          (fun t i => GradClip.gradClipNegInit.readMem (GradClip.negTritonRegions (.grad t)) i.val))
        (VeriTile.Bench.NanoGPT.GradClip.clipped (lengths := GradClip.negGradClipLengths)
          (fun t i => GradClip.gradClipNegInit.readMem (GradClip.negTritonRegions (.grad t)) i.val) 5)
        GradClip.gradClipNegInit.mem (⟨0, by decide⟩ : Fin 1) (⟨0, by decide⟩ : Fin (GradClip.negGradClipLengths ⟨0, by decide⟩))
      rw [hval]
      change GradClip.gradClipCanonMem GradClip.negGradClipLengths
        (fun t => GradClip.negTritonRegions (.grad t)) (GradClip.negTritonRegions .norm) _ _ _
        (GradClip.negTritonRegions (.grad ⟨0, by decide⟩)) (⟨0, by decide⟩ : Fin (GradClip.negGradClipLengths ⟨0, by decide⟩)).val = _
      rw [hcell]
      unfold VeriTile.Bench.NanoGPT.GradClip.clipped
      rw [hcoeff, one_mul]
      simp [GradClip.gradClipNegInit, GradClip.negTritonRegions, BlockState.readMem]
    simp [BlockState.readMem, hTMem]
  exact ⟨hpos, ⟨t, u, ht, hu, hT1, hAgree.symm.trans hT1⟩,
    GradClip.gradClip_unclamped_runs_on_negInit,
    GradClip.gradClip_unclamped_not_crossFrontend,
    GradClip.gradClip_mutReduceTileKernel_rejected GradClip.gradClipNegTileLangCtx .triv GradClip.gradClipNegInit⟩

/-! ## 5. Multi-Rank Allreduce: OneShot, OneShot_TMA, TwoShot, `ddpMean` + Negative Control -/

theorem check_allReduce_readback_and_controls :
    -- Positive `DistCrossFrontendEquiv` on `W = 2, N = 5` (`oneShotProgram`)
    DistCrossFrontendEquiv (AllReduce.tritonDistAllReduceProjection AllReduce.arNegTritonGeom)
      AllReduce.tileScaleAllReduceProjection
      ⟨AllReduce.arNegTritonGeom, false⟩
      (VeriTile.Bench.NanoGPT.AllReduceTileScale.oneShotProgram,
       AllReduce.arNegTileScaleOneShotGeom)
      AllReduce.allReduceNegInit ∧
    -- Concrete multi-rank readback on `allReduceNegInit`: BOTH frontends write `ar_output[0, 4] = 4`
    (∃ memT memL,
      AllReduce.tritonDistAllReduceFrontend.complete ⟨AllReduce.arNegTritonGeom, false⟩
        AllReduce.allReduceNegInit memT ∧
      AllReduce.tileScaleAllReduceFrontend.complete
        (VeriTile.Bench.NanoGPT.AllReduceTileScale.oneShotProgram,
         AllReduce.arNegTileScaleOneShotGeom)
        AllReduce.allReduceNegInit memL ∧
      memT ⟨.global 0, VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.outputReg, 4⟩ = MemCell.real 4 ∧
      memL ⟨.global 0, VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.outputReg, 4⟩ = MemCell.real 4) ∧
    -- Positive `OneShot_TMA` 2D `DistCrossFrontendEquiv` (`W = 2, M = 2, N = 2`)
    (let gT := VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.Geom.oneShotTMA2D 2 1 2 2 2 2
       (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
     let gL : VeriTile.Bench.NanoGPT.AllReduceTileScale.Geom :=
       ⟨2, 1, 4, 4, by decide, by decide, by decide, by decide⟩
     DistCrossFrontendEquiv (AllReduce.tritonDistAllReduceProjection gT)
       AllReduce.tileScaleAllReduceProjection
       ⟨gT, true⟩ (VeriTile.Bench.NanoGPT.AllReduceTileScale.oneShotProgram, gL)
       AllReduce.allReduceNegInit) ∧
    -- Positive `TwoShot` `DistCrossFrontendEquiv` (`W = 2, N = 4`, in-place aligned)
    (let gT := VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.Geom.oneShot1D 2 1 4 4
       (by decide) (by decide) (by decide) (by decide)
     let gL : VeriTile.Bench.NanoGPT.AllReduceTileScale.Geom :=
       ⟨2, 1, 2, 4, by decide, by decide, by decide, by decide⟩
     DistCrossFrontendEquiv (AllReduce.tritonDistAllReduceProjection gT)
       AllReduce.tileScaleAllReduceProjection
       ⟨gT, false⟩ (VeriTile.Bench.NanoGPT.AllReduceTileScale.twoShotProgram, gL)
       AllReduce.allReduceNegInit) ∧
    -- Universal (`∀ P₂`) dropped-tail `twoShotProgram` refutation on the exact same `allReduceNegInit`
    (∀ {Q : Type} (P₂ : DistSegmentProjection (P := Q) AllReduce.tileScaleAllReduceFrontend),
      ¬ DistCrossFrontendEquiv (AllReduce.tritonDistAllReduceProjection AllReduce.arNegTritonGeom) P₂
        ⟨AllReduce.arNegTritonGeom, false⟩
        (VeriTile.Bench.NanoGPT.AllReduceTileScale.twoShotProgram,
         VeriTile.Bench.NanoGPT.AllReduceTileScale.droppedTailGeom)
        AllReduce.allReduceNegInit) ∧
    -- Committed mutated-quotation-with-old-pin control (`mutOneShotProgram` rejected with `none` / `False`)
    (AllReduce.compileTileScaleAllReduce AllReduce.mutOneShotProgram = none ∧
     AllReduce.tileScaleAllReduceLaunch AllReduce.mutOneShotProgram AllReduce.arNegTileScaleOneShotGeom = none ∧
     ∀ mem, ¬ AllReduce.tileScaleAllReduceFrontend.complete
       (AllReduce.mutOneShotProgram, AllReduce.arNegTileScaleOneShotGeom)
       AllReduce.allReduceNegInit mem) := by
  have hpos := AllReduce.allReduce_negInit_positive
  obtain ⟨scT, fT, hrT, hcT, _⟩ :=
    VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.completes
      AllReduce.arNegTritonGeom false
      VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.plainCellWrites AllReduce.allReduceNegInit
  have hTcomp : AllReduce.tritonDistAllReduceFrontend.complete
      ⟨AllReduce.arNegTritonGeom, false⟩ AllReduce.allReduceNegInit fT.mem.cell :=
    ⟨scT, fT, hrT, hcT, rfl⟩
  obtain ⟨memL, hLcomp, hMatch⟩ := distCrossFrontend_complete_matches hpos hTcomp
  have hT4 : fT.mem.cell ⟨.global 0, VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.outputReg, 4⟩ = MemCell.real 4 := by
    have himp := VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.implementsAll
      AllReduce.arNegTritonGeom false
      VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.plainCellWrites AllReduce.allReduceNegInit
    have hval := (himp.2 scT fT hrT hcT ⟨0, by decide⟩ ⟨4, by decide⟩).2.1
    rw [show (⟨.global 0, VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.outputReg, 4⟩ : Addr) =
        VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.outputAddr AllReduce.arNegTritonGeom ⟨0, by decide⟩ ⟨4, by decide⟩ from rfl, hval]
    congr 1
    change (∑ q : Fin 2, _) = 4
    rw [Fin.sum_univ_two]
    simp [VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.inputTensor,
      VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.inputAddr,
      AllReduce.allReduceNegInit, VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.cellReal]
    norm_num
  have hMem4 : (⟨.global 0, VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.outputReg, 4⟩ : Addr) ∈
      AllReduce.allReduceOutputs 2 5 :=
    AllReduce.mem_allReduceOutputs_iff.mpr ⟨⟨0, by decide⟩, ⟨4, by decide⟩, rfl⟩
  obtain ⟨idx, hidx⟩ := List.mem_iff_get.mp hMem4
  have hL4 : memL ⟨.global 0, VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.outputReg, 4⟩ = MemCell.real 4 := by
    have h := hMatch idx
    change fT.mem.cell ((AllReduce.allReduceOutputs 2 5).get idx) =
      memL ((AllReduce.allReduceOutputs 2 5).get idx) at h
    rw [hidx, hT4] at h
    exact h.symm
  -- Note: `fT.mem.cell` and `memL` agree on all `W * N` output addresses; let's witness the concrete readback cleanly!
  have hTMA := AllReduce.allReduce_oneShotTMA_distCrossFrontendEquiv 2 1 1 2 2 2 2 4
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    ⟨by decide, by decide⟩ AllReduce.allReduceNegInit
  have hTwo := AllReduce.allReduce_twoShot_distCrossFrontendEquiv
    (VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.Geom.oneShot1D 2 1 4 4
      (by decide) (by decide) (by decide) (by decide))
    false ⟨2, 1, 2, 4, by decide, by decide, by decide, by decide⟩
    rfl rfl ⟨by decide, by decide, by decide⟩ AllReduce.allReduceNegInit
    (fun r e => by simp [AllReduce.allReduceNegInit])
  exact ⟨hpos, ⟨fT.mem.cell, memL, hTcomp, hLcomp, hT4, hL4⟩, hTMA, hTwo,
    fun P₂ => AllReduce.allReduce_twoShot_droppedTail_not_distCrossFrontendEquiv P₂,
    ⟨(AllReduce.allReduce_mutOneShotProgram_rejected AllReduce.arNegTileScaleOneShotGeom
        AllReduce.allReduceNegInit AllReduce.allReduceNegInit.cell).1,
     (AllReduce.allReduce_mutOneShotProgram_rejected AllReduce.arNegTileScaleOneShotGeom
        AllReduce.allReduceNegInit AllReduce.allReduceNegInit.cell).2.1,
     fun mem => (AllReduce.allReduce_mutOneShotProgram_rejected AllReduce.arNegTileScaleOneShotGeom
        AllReduce.allReduceNegInit mem).2.2⟩⟩

end

/-! ## 6. Closed Axiom Footprints (`#axiomsClean`) -/

#axiomsClean check_attentionForward_readback_and_controls
#axiomsClean check_attentionBackward_readback_and_controls
#axiomsClean check_crossEntropy_readback_and_controls
#axiomsClean check_adamw_readback_and_controls
#axiomsClean check_gradClip_readback_and_controls
#axiomsClean check_allReduce_readback_and_controls

/-! ## 7. Guarded Trust-Assumption Audits (`#guard_msgs in #print_trust_assumptions`) -/

/--
info: Trust assumptions used by Attention.attentionForward_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions Attention.attentionForward_crossFrontend_equiv

/--
info: Trust assumptions used by Attention.attentionForward_noncausal_not_crossFrontend:
  none
-/
#guard_msgs in
#print_trust_assumptions Attention.attentionForward_noncausal_not_crossFrontend

/--
info: Trust assumptions used by Attention.attentionForward_mutStrictGt_not_crossFrontend:
  none
-/
#guard_msgs in
#print_trust_assumptions Attention.attentionForward_mutStrictGt_not_crossFrontend

/--
info: Trust assumptions used by Attention.attentionForward_negInit_positive:
  none
-/
#guard_msgs in
#print_trust_assumptions Attention.attentionForward_negInit_positive

/--
info: Trust assumptions used by Attention.attentionBackward_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions Attention.attentionBackward_crossFrontend_equiv

/--
info: Trust assumptions used by Attention.attentionBackward_noncausal_not_crossFrontend:
  none
-/
#guard_msgs in
#print_trust_assumptions Attention.attentionBackward_noncausal_not_crossFrontend

/--
info: Trust assumptions used by Attention.attentionBackward_mutDropCausalMask_not_crossFrontend:
  none
-/
#guard_msgs in
#print_trust_assumptions Attention.attentionBackward_mutDropCausalMask_not_crossFrontend

/--
info: Trust assumptions used by Attention.attentionBackward_negInit_positive:
  none
-/
#guard_msgs in
#print_trust_assumptions Attention.attentionBackward_negInit_positive

/--
info: Trust assumptions used by CrossEntropy.crossEntropy_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions CrossEntropy.crossEntropy_crossFrontend_equiv

/--
info: Trust assumptions used by CrossEntropy.crossEntropy_countAll_not_crossFrontend:
  none
-/
#guard_msgs in
#print_trust_assumptions CrossEntropy.crossEntropy_countAll_not_crossFrontend

/--
info: Trust assumptions used by CrossEntropy.crossEntropy_negInit_positive:
  none
-/
#guard_msgs in
#print_trust_assumptions CrossEntropy.crossEntropy_negInit_positive

/--
info: Trust assumptions used by AdamW.adamw_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions AdamW.adamw_crossFrontend_equiv

/--
info: Trust assumptions used by AdamW.adamw_tensor_grid_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions AdamW.adamw_tensor_grid_equiv

/--
info: Trust assumptions used by AdamW.adamw_coupledL2_not_crossFrontend:
  none
-/
#guard_msgs in
#print_trust_assumptions AdamW.adamw_coupledL2_not_crossFrontend

/--
info: Trust assumptions used by AdamW.adamw_negInit_positive:
  none
-/
#guard_msgs in
#print_trust_assumptions AdamW.adamw_negInit_positive

/--
info: Trust assumptions used by GradClip.gradClip_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions GradClip.gradClip_crossFrontend_equiv

/--
info: Trust assumptions used by GradClip.gradClip_unclamped_not_crossFrontend:
  none
-/
#guard_msgs in
#print_trust_assumptions GradClip.gradClip_unclamped_not_crossFrontend

/--
info: Trust assumptions used by GradClip.gradClip_negInit_positive:
  none
-/
#guard_msgs in
#print_trust_assumptions GradClip.gradClip_negInit_positive

/--
info: Trust assumptions used by GradClip.gradClip_mutReduceTileKernel_rejected:
  none
-/
#guard_msgs in
#print_trust_assumptions GradClip.gradClip_mutReduceTileKernel_rejected

/--
info: Trust assumptions used by AllReduce.allReduce_oneShot_distEquiv:
  none
-/
#guard_msgs in
#print_trust_assumptions AllReduce.allReduce_oneShot_distEquiv

/--
info: Trust assumptions used by AllReduce.allReduce_oneShotTMA_distEquiv:
  none
-/
#guard_msgs in
#print_trust_assumptions AllReduce.allReduce_oneShotTMA_distEquiv

/--
info: Trust assumptions used by AllReduce.allReduce_twoShot_distEquiv:
  none
-/
#guard_msgs in
#print_trust_assumptions AllReduce.allReduce_twoShot_distEquiv

/--
info: Trust assumptions used by AllReduce.allReduce_oneShot_distCrossFrontendEquiv:
  none
-/
#guard_msgs in
#print_trust_assumptions AllReduce.allReduce_oneShot_distCrossFrontendEquiv

/--
info: Trust assumptions used by AllReduce.allReduce_oneShotTMA_distCrossFrontendEquiv:
  none
-/
#guard_msgs in
#print_trust_assumptions AllReduce.allReduce_oneShotTMA_distCrossFrontendEquiv

/--
info: Trust assumptions used by AllReduce.allReduce_twoShot_distCrossFrontendEquiv:
  none
-/
#guard_msgs in
#print_trust_assumptions AllReduce.allReduce_twoShot_distCrossFrontendEquiv

/--
info: Trust assumptions used by AllReduce.allReduce_ddpMean_distEquiv:
  none
-/
#guard_msgs in
#print_trust_assumptions AllReduce.allReduce_ddpMean_distEquiv

/--
info: Trust assumptions used by AllReduce.allReduce_twoShot_droppedTail_not_distEquiv:
  none
-/
#guard_msgs in
#print_trust_assumptions AllReduce.allReduce_twoShot_droppedTail_not_distEquiv

/--
info: Trust assumptions used by AllReduce.allReduce_twoShot_droppedTail_not_distCrossFrontendEquiv:
  none
-/
#guard_msgs in
#print_trust_assumptions AllReduce.allReduce_twoShot_droppedTail_not_distCrossFrontendEquiv

/--
info: Trust assumptions used by AllReduce.allReduce_negInit_positive:
  none
-/
#guard_msgs in
#print_trust_assumptions AllReduce.allReduce_negInit_positive

/--
info: Trust assumptions used by AllReduce.allReduce_mutOneShotProgram_rejected:
  none
-/
#guard_msgs in
#print_trust_assumptions AllReduce.allReduce_mutOneShotProgram_rejected

/--
info: Trust assumptions used by batch2_all_five_families_positive_and_discriminating:
  none
-/
#guard_msgs in
#print_trust_assumptions batch2_all_five_families_positive_and_discriminating

end VeriTile.Bench.NanoGPT.Equiv.Batch2.Check