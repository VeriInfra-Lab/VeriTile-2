import VeriTile.TileLang
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Unsigned (#102, A5.8 GEMM acceptance): tests for `VeriTile.TileLang.EraseGemm`.
* Quoted-source `LoopForm.erasePipelining` equivalence on the root-8 GEMM pattern for all
  `num_stages block_M block_N block_K : Nat`, plus body `Statement.tileOp` elaboration to
  `[T.copy, T.copy, T.gemm]`.
* Full A5 `DistState` tiled GEMM equivalence (`T.clear` → K-loop of `T.copy`/`T.copy`/`T.gemm`
  → epilogue `T.copy`) for all `numStages : Nat` and all `numTiles : Nat`, via Q5c (i′)
  `Erase.pipelineStepsChecked_eq_serial`, signed `Erase.pipelineSteps_eq_serial`, and signed
  `Parallel.commute`.
* Non-vacuous concrete 2×2 tiled GEMM over `K = 4` (`numTiles = 2`): succeeds for all
  `numStages : Nat`, genuinely reorders at `numStages = 3`, and computes `C[0, 0] = 4` in global
  memory for every `numStages : Nat`.
* Negative examples on the real A5 GEMM body: `stage = [1, 1, 0]` fails the commutation obligation
  for every `numStages : Nat`; single-buffer (`numStages = 1`) `stage = [0, 0, 1]` fails it. -/
namespace TileLangEraseGemmTests

open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Erase VeriTile.TileLang.EraseGemm
open VeriTile.TileLang.Ops VeriTile.TileLang.Expr
open VeriTile.Triton (MemCell TileDType RoundingModel)

/-! ### Quoted GEMM erasure checks across concrete `num_stages` -/

#guard quotedGemmPipelined.accepted
#guard quotedGemmSerial.accepted
#guard ([0, 1, 2, 3, 5]).all fun ns =>
  (((quotedGemmPipelinedAt ns 128 128 32).bind directKernelLoopForms).toOption).map
    (List.map LoopForm.erasePipelining) ==
  ((quotedGemmSerialAt 128 128 32).bind directKernelLoopForms).toOption
#guard ((((quotedGemmPipelinedAt 3 128 128 32).bind directKernelLoopForms).bind
    (fun ls => (ls.flatMap (·.body)).mapM Statement.tileOp)).toOption).map
    (List.map (·.contract)) ==
  some [`T.copy, `T.copy, `T.gemm]

/-! ### Schedule checks across `numStages` -/

#guard GemmTileConfig.scheduleChecked 2 0 == some [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
#guard GemmTileConfig.scheduleChecked 2 1 == some [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
#guard GemmTileConfig.scheduleChecked 2 2 == some [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (1, 2)]
#guard GemmTileConfig.scheduleChecked 2 3 == some [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (1, 2)]
#guard GemmTileConfig.scheduleChecked 3 3 ==
  some [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1), (0, 2), (1, 2), (2, 2)]

/-! ### Concrete matrix-product readback (`C[0, 0] = 4`) for all `numStages : Nat` -/

private theorem concreteGemm_step_copyA_val (k : Nat) (σ : DistState)
    (hA : ∀ m < 2, ∀ j < 2, σ.cell ((concreteGemmCfg.tileA k).addrAt [m, j]) = ⟨.fp16, some 1⟩)
    {σ' : DistState}
    (hrun : (copyContract exactRounding (.cta concreteGemmCfg.cta)
      (concreteGemmCfg.tileA k) (concreteGemmCfg.sharedA 0)).run σ = some σ') :
    (∀ m < 2, ∀ j < 2, σ'.cell ((concreteGemmCfg.sharedA 0).addrAt [m, j]) = ⟨.fp16, some 1⟩) ∧
    (∀ p, p.space ≠ .shared concreteGemmCfg.cta → σ'.cell p = σ.cell p) := by
  refine ⟨fun m hm j hj => ?_, fun p hp => ?_⟩
  · have hjb : inBounds [m, j] (squeeze (concreteGemmCfg.sharedA 0).extents) = true := by
      simp [concreteGemmCfg, GemmTileConfig.sharedA, Region.extents, denseAxes_extents,
        squeeze, inBounds, hm, hj]
    have hr := copyContract_read_expand (.cta concreteGemmCfg.cta) hrun hjb
    have hexp1 : expand (concreteGemmCfg.sharedA 0).extents [m, j] = [m, j] := by
      simp [concreteGemmCfg, GemmTileConfig.sharedA, Region.extents, denseAxes_extents, expand]
    have hexp2 : expand (concreteGemmCfg.tileA k).extents [m, j] = [m, j] := by
      simp [concreteGemmCfg, Region.extents, expand]
    rw [hexp1, hexp2] at hr
    rw [hr, hA m hm j hj]
    simp [copyCell, concreteGemmCfg, GemmTileConfig.sharedA, floatDType?, readFloat,
      Expr.storeCell, exactRounding, MemCell.readAs, MemCell.of,
      VeriTile.Triton.FloatDType.ofWithBot, VeriTile.Triton.FloatDType.toWithBot,
      VeriTile.Triton.RoundingModel.storeValue, VeriTile.Triton.FloatDType.storeValue,
      VeriTile.Triton.FloatDType.ofReal]
  · exact (copyContract_sound exactRounding (.cta concreteGemmCfg.cta) _ _).frame hrun fun hw =>
      hp (Region.space_of_mem_cells
        (copyContract_writes_subset exactRounding (.cta concreteGemmCfg.cta) _ _ σ hw))

private theorem concreteGemm_step_copyB_val (k : Nat) (σ : DistState)
    (hB : ∀ j < 2, ∀ n < 2, σ.cell ((concreteGemmCfg.tileB k).addrAt [j, n]) = ⟨.fp16, some 1⟩)
    {σ' : DistState}
    (hrun : (copyContract exactRounding (.cta concreteGemmCfg.cta)
      (concreteGemmCfg.tileB k) (concreteGemmCfg.sharedB 0)).run σ = some σ') :
    (∀ j < 2, ∀ n < 2, σ'.cell ((concreteGemmCfg.sharedB 0).addrAt [j, n]) = ⟨.fp16, some 1⟩) ∧
    (∀ p, p ∉ (concreteGemmCfg.sharedB 0).cells → σ'.cell p = σ.cell p) := by
  refine ⟨fun j hj n hn => ?_, fun p hp => ?_⟩
  · have hjb : inBounds [j, n] (squeeze (concreteGemmCfg.sharedB 0).extents) = true := by
      simp [concreteGemmCfg, GemmTileConfig.sharedB, Region.extents, denseAxes_extents,
        squeeze, inBounds, hj, hn]
    have hr := copyContract_read_expand (.cta concreteGemmCfg.cta) hrun hjb
    have hexp1 : expand (concreteGemmCfg.sharedB 0).extents [j, n] = [j, n] := by
      simp [concreteGemmCfg, GemmTileConfig.sharedB, Region.extents, denseAxes_extents, expand]
    have hexp2 : expand (concreteGemmCfg.tileB k).extents [j, n] = [j, n] := by
      simp [concreteGemmCfg, Region.extents, expand]
    rw [hexp1, hexp2] at hr
    rw [hr, hB j hj n hn]
    simp [copyCell, concreteGemmCfg, GemmTileConfig.sharedB, floatDType?, readFloat,
      Expr.storeCell, exactRounding, MemCell.readAs, MemCell.of,
      VeriTile.Triton.FloatDType.ofWithBot, VeriTile.Triton.FloatDType.toWithBot,
      VeriTile.Triton.RoundingModel.storeValue, VeriTile.Triton.FloatDType.storeValue,
      VeriTile.Triton.FloatDType.ofReal]
  · exact (copyContract_sound exactRounding (.cta concreteGemmCfg.cta) _ _).frame hrun fun hw =>
      hp (copyContract_writes_subset exactRounding (.cta concreteGemmCfg.cta) _ _ σ hw)

/-- Non-vacuous concrete matrix-multiply witness: for EVERY `numStages : Nat`, running the
`numStages`-pipelined A5 GEMM kernel on all-ones `2 × 4` × `4 × 2` matrices (`numTiles = 2`)
succeeds and writes `4` (`= Σ_{k<4} 1 * 1`) to global `C[0, 0]`, matching the serial GEMM. -/
theorem concreteGemm_n2_output_eq_four (numStages : Nat) :
    ∃ σ_p σ_s,
      concreteGemmCfg.runPipelinedKernel exactRounding supportConservative 2 numStages
        concreteGemmInit = some σ_p ∧
      concreteGemmCfg.runSerialKernel exactRounding supportConservative 2
        concreteGemmInit = some σ_s ∧
      σ_p.cell (concreteGemmCfg.tileC.addrAt [0, 0]) = ⟨.fp16, some 4⟩ ∧
      σ_s.cell (concreteGemmCfg.tileC.addrAt [0, 0]) = ⟨.fp16, some 4⟩ := by
  obtain ⟨σ_p, σ_s, hpip, hser, hC, _⟩ :=
    concreteGemm_pipelined_eq_serial_succeeds exactRounding 2 numStages concreteGemmInit
  have hmemC : concreteGemmCfg.tileC.addrAt [0, 0] ∈ concreteGemmCfg.tileC.cells := by
    rw [mem_cells, Region.addrs]
    exact List.mem_map.2 ⟨[0, 0], mem_indices.2 (by decide), rfl⟩
  have hval_s : σ_s.cell (concreteGemmCfg.tileC.addrAt [0, 0]) = ⟨.fp16, some 4⟩ := by
    -- Unfold `runSerialKernel` through `clear` → iter 0 → iter 1 → epilogue `copy`.
    unfold GemmTileConfig.runSerialKernel GemmTileConfig.runSerialLoop at hser
    have hser2 : serialSteps 2 3 = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)] := by decide
    rw [hser2] at hser
    simp only [runSteps, List.foldl, GemmTileConfig.loopStep, runContractOpt,
      GemmTileConfig.loopContract] at hser
    cases hcl : (clearContract (.cta concreteGemmCfg.cta) concreteGemmCfg.accumC).run
        concreteGemmInit with
    | none => simp [hcl] at hser
    | some σ0 =>
      rw [hcl] at hser; simp only [Option.bind_some] at hser
      have h0A_global : ∀ k m j, m < 2 → j < 2 →
          σ0.cell ((concreteGemmCfg.tileA k).addrAt [m, j]) = ⟨.fp16, some 1⟩ := by
        intro k m j _ _
        have hfr := (clearContract_sound (.cta concreteGemmCfg.cta) concreteGemmCfg.accumC).frame
          (p := (concreteGemmCfg.tileA k).addrAt [m, j]) hcl (fun hw => by
            have hsp := Region.space_of_mem_cells hw
            simp [concreteGemmCfg, GemmTileConfig.accumC, addrAt_space] at hsp)
        rw [hfr]; simp [concreteGemmInit, concreteGemmCfg, Region.addrAt]
      have h0B_global : ∀ k j n, j < 2 → n < 2 →
          σ0.cell ((concreteGemmCfg.tileB k).addrAt [j, n]) = ⟨.fp16, some 1⟩ := by
        intro k j n _ _
        have hfr := (clearContract_sound (.cta concreteGemmCfg.cta) concreteGemmCfg.accumC).frame
          (p := (concreteGemmCfg.tileB k).addrAt [j, n]) hcl (fun hw => by
            have hsp := Region.space_of_mem_cells hw
            simp [concreteGemmCfg, GemmTileConfig.accumC, addrAt_space] at hsp)
        rw [hfr]; simp [concreteGemmInit, concreteGemmCfg, Region.addrAt]
      have h0C : σ0.cell (concreteGemmCfg.accumC.addrAt [0, 0]) = ⟨.fp32, some 0⟩ := by
        have hmemAcc : concreteGemmCfg.accumC.addrAt [0, 0] ∈ concreteGemmCfg.accumC.cells := by
          rw [mem_cells, Region.addrs]
          exact List.mem_map.2 ⟨[0, 0], mem_indices.2 (by decide), rfl⟩
        have hcr := clearContract_read (.cta concreteGemmCfg.cta) hcl hmemAcc
        simpa [concreteGemmCfg, GemmTileConfig.accumC, MemCell.of,
          VeriTile.Triton.BlockState.defaultCarrier] using hcr
      have hdims : gemmDims? (concreteGemmCfg.sharedA 0) (concreteGemmCfg.sharedB 0)
          concreteGemmCfg.accumC false false = some (2, 2, 2) := by
        rw [gemmDims?_eq_some]
        simp [concreteGemmCfg, GemmTileConfig.sharedA, GemmTileConfig.sharedB,
          GemmTileConfig.accumC, Region.extents, denseAxes_extents]
      have hadd : ∀ a b : ℝ, ((a : WithBot ℝ) + (b : WithBot ℝ)) = ((a + b : ℝ) : WithBot ℝ) :=
        fun _ _ => rfl
      have hzero : (0 : WithBot ℝ) = ((0 : ℝ) : WithBot ℝ) := rfl
      have hsome : ∀ a : ℝ, (Option.some a : WithBot ℝ) = (a : WithBot ℝ) := fun _ => rfl
      -- Step through the 6 loop steps + epilogue copy
      have hslot0 : ∀ i, GemmTileConfig.slot 0 i = 0 := fun _ => by simp [GemmTileConfig.slot]
      have htrA : concreteGemmCfg.transA = false := rfl
      have htrB : concreteGemmCfg.transB = false := rfl
      simp only [hslot0, htrA, htrB] at hser
      cases h0a : (copyContract exactRounding (.cta concreteGemmCfg.cta)
          (concreteGemmCfg.tileA 0) (concreteGemmCfg.sharedA 0)).run σ0 with
      | none => simp [h0a] at hser
      | some σ1 =>
        rw [h0a] at hser; simp only [Option.bind_some] at hser
        obtain ⟨h1A, h1fr⟩ := concreteGemm_step_copyA_val 0 σ0 (fun m hm j hj => h0A_global 0 m j hm hj) h0a
        cases h0b : (copyContract exactRounding (.cta concreteGemmCfg.cta)
            (concreteGemmCfg.tileB 0) (concreteGemmCfg.sharedB 0)).run σ1 with
        | none => simp [h0b] at hser
        | some σ2 =>
          rw [h0b] at hser; simp only [Option.bind_some] at hser
          obtain ⟨h2B, h2fr⟩ := concreteGemm_step_copyB_val 0 σ1
            (fun j hj n hn => by
              rw [h1fr _ (by rw [addrAt_space, concreteGemmCfg.tileB_global]; intro h; cases h)]
              exact h0B_global 0 j n hj hn) h0b
          cases h0g : (gemmContract supportConservative (.cta concreteGemmCfg.cta)
              (concreteGemmCfg.sharedA 0) (concreteGemmCfg.sharedB 0) concreteGemmCfg.accumC
              (concreteGemmCfg.sharedA 0).extents (concreteGemmCfg.sharedB 0).extents
              concreteGemmCfg.accumC.extents false false false).run σ2 with
          | none => simp [h0g] at hser
          | some σ3 =>
            rw [h0g] at hser; simp only [Option.bind_some] at hser
            have h2C : σ2.cell (concreteGemmCfg.accumC.addrAt [0, 0]) = ⟨.fp32, some 0⟩ := by
              rw [h2fr _ (fun hm => by
                have hsp := Region.space_of_mem_cells hm
                simp [concreteGemmCfg, GemmTileConfig.accumC, GemmTileConfig.sharedB, addrAt_space] at hsp)]
              rw [h1fr _ (by simp [concreteGemmCfg, GemmTileConfig.accumC, addrAt_space])]
              exact h0C
            have h2A : ∀ k < 2, σ2.cell (gemmA (concreteGemmCfg.sharedA 0) false 0 k) = ⟨.fp16, some 1⟩ := by
              intro k hk
              rw [h2fr _ (fun hm => sharedAName_ne_sharedBName 0 0 (region_of_mem_cells hm))]
              exact h1A 0 (by decide) k hk
            have h3C : σ3.cell (concreteGemmCfg.accumC.addrAt [0, 0]) = ⟨.fp32, some 2⟩ := by
              rw [gemmContract_read h0g hdims (by decide : 0 < 2) (by decide : 0 < 2)]
              simp only [Bool.false_eq_true, ↓reduceIte, gemmDot, gemmB,
                List.range_succ, List.range_zero, List.map_append, List.map_cons, List.map_nil,
                List.sum_append, List.sum_cons, List.sum_nil]
              rw [h2C, h2A 0 (by decide), h2A 1 (by decide),
                  h2B 0 (by decide) 0 (by decide), h2B 1 (by decide) 0 (by decide)]
              simp only [realValue, wmul, Option.map₂, Option.bind_some, Option.map_some, accumCell,
                concreteGemmCfg, GemmTileConfig.accumC]
              rw [hzero]; simp only [hsome, hadd]; congr 2; norm_num
            have h3fr_glob : ∀ p, p.space = .global 0 → σ3.cell p = σ0.cell p := fun p hp => by
              rw [(gemmContract_sound supportConservative (.cta concreteGemmCfg.cta) _ _ _ _ _ _ _ _ _).frame h0g
                (fun hw => by
                  have hsp := Region.space_of_mem_cells
                    (gemmContract_writes_subset supportConservative (.cta concreteGemmCfg.cta) _ _ _ _ _ _ _ _ _ σ2 hw)
                  rw [hp] at hsp; simp [concreteGemmCfg, GemmTileConfig.accumC] at hsp)]
              rw [h2fr p (fun hm => by
                have hsp := Region.space_of_mem_cells hm
                rw [hp] at hsp; simp [concreteGemmCfg, GemmTileConfig.sharedB] at hsp)]
              exact h1fr p (by rw [hp]; intro h; cases h)
            cases h1a : (copyContract exactRounding (.cta concreteGemmCfg.cta)
                (concreteGemmCfg.tileA 1) (concreteGemmCfg.sharedA 0)).run σ3 with
            | none => simp [h1a] at hser
            | some σ4 =>
              rw [h1a] at hser; simp only [Option.bind_some] at hser
              obtain ⟨h4A, h4fr⟩ := concreteGemm_step_copyA_val 1 σ3
                (fun m hm j hj => by rw [h3fr_glob _ rfl]; exact h0A_global 1 m j hm hj) h1a
              cases h1b : (copyContract exactRounding (.cta concreteGemmCfg.cta)
                  (concreteGemmCfg.tileB 1) (concreteGemmCfg.sharedB 0)).run σ4 with
              | none => simp [h1b] at hser
              | some σ5 =>
                rw [h1b] at hser; simp only [Option.bind_some] at hser
                obtain ⟨h5B, h5fr⟩ := concreteGemm_step_copyB_val 1 σ4
                  (fun j hj n hn => by
                    rw [h4fr _ (by rw [addrAt_space, concreteGemmCfg.tileB_global]; intro h; cases h),
                        h3fr_glob _ rfl]
                    exact h0B_global 1 j n hj hn) h1b
                cases h1g : (gemmContract supportConservative (.cta concreteGemmCfg.cta)
                    (concreteGemmCfg.sharedA 0) (concreteGemmCfg.sharedB 0) concreteGemmCfg.accumC
                    (concreteGemmCfg.sharedA 0).extents (concreteGemmCfg.sharedB 0).extents
                    concreteGemmCfg.accumC.extents false false false).run σ5 with
                | none => simp [h1g] at hser
                | some σ6 =>
                  rw [h1g] at hser; simp only [Option.bind_some] at hser
                  have h5C : σ5.cell (concreteGemmCfg.accumC.addrAt [0, 0]) = ⟨.fp32, some 2⟩ := by
                    rw [h5fr _ (fun hm => by
                      have hsp := Region.space_of_mem_cells hm
                      simp [concreteGemmCfg, GemmTileConfig.accumC, GemmTileConfig.sharedB, addrAt_space] at hsp)]
                    rw [h4fr _ (by simp [concreteGemmCfg, GemmTileConfig.accumC, addrAt_space])]
                    exact h3C
                  have h5A : ∀ k < 2, σ5.cell (gemmA (concreteGemmCfg.sharedA 0) false 0 k) = ⟨.fp16, some 1⟩ := by
                    intro k hk
                    rw [h5fr _ (fun hm => sharedAName_ne_sharedBName 0 0 (region_of_mem_cells hm))]
                    exact h4A 0 (by decide) k hk
                  have h6C : σ6.cell (concreteGemmCfg.accumC.addrAt [0, 0]) = ⟨.fp32, some 4⟩ := by
                    rw [gemmContract_read h1g hdims (by decide : 0 < 2) (by decide : 0 < 2)]
                    simp only [Bool.false_eq_true, ↓reduceIte, gemmDot, gemmB,
                      List.range_succ, List.range_zero, List.map_append, List.map_cons, List.map_nil,
                      List.sum_append, List.sum_cons, List.sum_nil]
                    rw [h5C, h5A 0 (by decide), h5A 1 (by decide),
                        h5B 0 (by decide) 0 (by decide), h5B 1 (by decide) 0 (by decide)]
                    simp only [realValue, wmul, Option.map₂, Option.bind_some, Option.map_some, accumCell,
                      concreteGemmCfg, GemmTileConfig.accumC]
                    rw [hzero]; simp only [hsome, hadd]; congr 2; norm_num
                  have hjb : inBounds [0, 0] (squeeze concreteGemmCfg.tileC.extents) = true := by decide
                  have hr := copyContract_read_expand (.cta concreteGemmCfg.cta) hser hjb
                  have hexp1 : expand concreteGemmCfg.tileC.extents [0, 0] = [0, 0] := by decide
                  have hexp2 : expand concreteGemmCfg.accumC.extents [0, 0] = [0, 0] := by decide
                  rw [hexp1, hexp2] at hr
                  rw [hr, h6C]
                  simp [copyCell, concreteGemmCfg, GemmTileConfig.accumC, floatDType?, readFloat,
                    Expr.storeCell, exactRounding, MemCell.readAs, MemCell.of,
                    VeriTile.Triton.FloatDType.ofWithBot, VeriTile.Triton.FloatDType.toWithBot,
                    VeriTile.Triton.RoundingModel.storeValue, VeriTile.Triton.FloatDType.storeValue,
                    VeriTile.Triton.FloatDType.ofReal]
  exact ⟨σ_p, σ_s, hpip, hser, (hC _ hmemC).trans hval_s, hval_s⟩

/-! ### Axiom & trust-assumption audits -/

#axiomsClean update_keepsLocal
#axiomsClean writeContract_keepsLocal
#axiomsClean copyContract_keepsLocal
#axiomsClean gemmContract_keepsLocal
#axiomsClean contract_commutes_of_disjoint
#axiomsClean sharedAName_inj
#axiomsClean sharedBName_inj
#axiomsClean sharedAName_ne_sharedBName
#axiomsClean supportConservative_versionInvariant
#axiomsClean GemmTileConfig.gemmStageOrder_valid
#axiomsClean GemmTileConfig.scheduleChecked_eq_some
#axiomsClean GemmTileConfig.gemmLoop_obligation
#axiomsClean GemmTileConfig.pipelinedGemmLoop_eq_mvSerial
#axiomsClean GemmTileConfig.mvSerialGemmLoop_agrees_svSerial
#axiomsClean GemmTileConfig.pipelinedGemmLoop_eq_serialGemmLoop
#axiomsClean GemmTileConfig.pipelinedGemmKernel_eq_serialGemmKernel
#axiomsClean GemmTileConfig.pipelinedGemmKernel_output_eq_serial
#axiomsClean quotedGemmPipelined_accepted
#axiomsClean quotedGemmSerial_accepted
#axiomsClean quotedGemm_erasePipelining_eq_serial
#axiomsClean quotedGemm_body_tileOps
#axiomsClean concreteGemm_serial_succeeds
#axiomsClean concreteGemm_pipelined_eq_serial_succeeds
#axiomsClean gemm_stage3_reorders
#axiomsClean gemm_stage110_schedule
#axiomsClean gemm_stage110_fails_obligation
#axiomsClean gemm_singleBuf_stage001_fails_obligation
#axiomsClean concreteGemm_n2_output_eq_four

/--
info: Trust assumptions used by GemmTileConfig.gemmLoop_obligation:
  none
-/
#guard_msgs in #print_trust_assumptions GemmTileConfig.gemmLoop_obligation
/--
info: Trust assumptions used by GemmTileConfig.pipelinedGemmLoop_eq_mvSerial:
  none
-/
#guard_msgs in #print_trust_assumptions GemmTileConfig.pipelinedGemmLoop_eq_mvSerial
/--
info: Trust assumptions used by GemmTileConfig.pipelinedGemmLoop_eq_serialGemmLoop:
  none
-/
#guard_msgs in #print_trust_assumptions GemmTileConfig.pipelinedGemmLoop_eq_serialGemmLoop
/--
info: Trust assumptions used by GemmTileConfig.pipelinedGemmKernel_eq_serialGemmKernel:
  none
-/
#guard_msgs in #print_trust_assumptions GemmTileConfig.pipelinedGemmKernel_eq_serialGemmKernel
/--
info: Trust assumptions used by GemmTileConfig.pipelinedGemmKernel_output_eq_serial:
  none
-/
#guard_msgs in #print_trust_assumptions GemmTileConfig.pipelinedGemmKernel_output_eq_serial
/--
info: Trust assumptions used by quotedGemm_erasePipelining_eq_serial:
  none
-/
#guard_msgs in #print_trust_assumptions quotedGemm_erasePipelining_eq_serial
/--
info: Trust assumptions used by concreteGemm_pipelined_eq_serial_succeeds:
  none
-/
#guard_msgs in #print_trust_assumptions concreteGemm_pipelined_eq_serial_succeeds
/--
info: Trust assumptions used by concreteGemm_n2_output_eq_four:
  none
-/
#guard_msgs in #print_trust_assumptions concreteGemm_n2_output_eq_four
/--
info: Trust assumptions used by gemm_stage110_fails_obligation:
  none
-/
#guard_msgs in #print_trust_assumptions gemm_stage110_fails_obligation
/--
info: Trust assumptions used by gemm_singleBuf_stage001_fails_obligation:
  none
-/
#guard_msgs in #print_trust_assumptions gemm_singleBuf_stage001_fails_obligation

end TileLangEraseGemmTests
