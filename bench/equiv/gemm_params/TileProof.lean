import bench.equiv.gemm_params.Config

/-!
# Per-CTA Pipelined TileLang GEMM Semantics and S3 Segment Soundness (`#252`, V3.4)

Proves for every problem shape `sh : GemmShape`, every admitted configuration
`cfg : GemmConfig sh`, every `RoundingModel R`, every CTA `(bx, by_)`, and every
initial `DistState σ`:

1. **`cta_serial_spec`:** Running the single-buffer serial A5 GEMM kernel
   (`clearContract` → `serialSteps cfg.numKTiles 3` of `[copy A, copy B, gemm]` → epilogue
   `copy C`) succeeds and writes `gemmSpecCell R sh σ (by_ * BM + m) (bx * BN + n)` to every
   cell `(m, n)` of `tileC`, while preserving every cell outside `tileC ∪ accumC ∪ shared(cta)`.
2. **`cta_pipelined_spec`:** Composing with A5.8's `GemmTileConfig.pipelinedGemmKernel_eq_serialGemmKernel`
   shows the `cfg.numStages`-pipelined A5 GEMM kernel succeeds for EVERY `numStages : Nat` and
   produces the exact same `tileC` and `accumC` cells and global frame.
3. **`ctaSegment` & `ctaSegment_footprintSound`:** Packages each CTA's pipelined kernel as a
   footprint-sound S3 `Segment` whose read footprint is its global `A`/`B` tile slices and whose
   write footprint is `tileC ∪ accumC ∪ used shared versions`.
4. **`ctaSegment_disjoint`:** Distinct CTAs `(bx₁, by₁) ≠ (bx₂, by₂)` have mutually disjoint
   write footprints vs read-union-write footprints.
-/

namespace VeriTile.Bench.Equiv.GemmParams

open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Erase VeriTile.TileLang.EraseGemm
open VeriTile.TileLang.Ops VeriTile.TileLang.Expr
open VeriTile.Triton (MemCell TileDType FloatDType RoundingModel RegionName BlockState)
open scoped BigOperators

noncomputable section

/-! ## Exact `WithBot ℝ` sum helpers for `gemmDot` -/

private theorem withBot_list_sum_some (l : List ℝ) :
    ((l.map fun x : ℝ => (x : WithBot ℝ)).sum) = ((l.sum : ℝ) : WithBot ℝ) := by
  induction l with
  | nil => rfl
  | cons a t ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    rfl

private theorem list_sum_range_eq_finset (K : Nat) (f : Nat → ℝ) :
    ((List.range K).map f).sum = ∑ k ∈ Finset.range K, f k := by
  induction K with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.map_append, List.map_singleton, List.sum_append,
      List.sum_singleton, ih, Finset.sum_range_succ]

private theorem gemmDot_eq_finset_sum {A B : Region} {K m n : Nat} {σ : DistState}
    {f g : Nat → ℝ}
    (hA : ∀ k < K, σ.cell (gemmA A false m k) = ⟨.fp16, some (f k)⟩)
    (hB : ∀ k < K, σ.cell (gemmB B false k n) = ⟨.fp16, some (g k)⟩) :
    gemmDot A B false false K m n σ = ((∑ k ∈ Finset.range K, f k * g k : ℝ) : WithBot ℝ) := by
  unfold gemmDot
  have hmap : ((List.range K).map fun k =>
      wmul (realValue (σ.cell (gemmA A false m k))) (realValue (σ.cell (gemmB B false k n)))) =
      ((List.range K).map fun k => f k * g k).map (fun x : ℝ => (x : WithBot ℝ)) := by
    rw [List.map_map]
    apply List.map_congr_left
    intro k hk
    have hk' : k < K := List.mem_range.1 hk
    rw [hA k hk', hB k hk']
    rfl
  rw [hmap, withBot_list_sum_some, list_sum_range_eq_finset]

private theorem serialSteps_succ (n k : Nat) :
    serialSteps (n + 1) k = serialSteps n k ++ (List.range k).map (n, ·) := by
  simp [serialSteps, List.range_succ, List.flatMap_append]

private theorem runSteps_append' {α σ : Type} (run : α → σ → σ) :
    ∀ (l₁ l₂ : List α) (s : σ),
      runSteps run (l₁ ++ l₂) s = runSteps run l₂ (runSteps run l₁ s)
  | [], _, _ => rfl
  | a :: l₁, l₂, s => by
    simp only [List.cons_append, runSteps_cons]
    exact runSteps_append' run l₁ l₂ (run a s)

/-! ## Footprint sets for one CTA -/

/-- Global memory cells read by CTA `(bx, by_)` across all `K`-tiles (`tileA` and `tileB`). -/
def tileGlobalReads {sh : GemmShape} (cfg : GemmConfig sh) (bx by_ : Nat) : Set Addr :=
  {p | ∃ kt < cfg.numKTiles,
    p ∈ ((cfg.tileConfig bx by_).tileA kt).cells ∨
    p ∈ ((cfg.tileConfig bx by_).tileB kt).cells}

/-- Exact set of cells written by CTA `(bx, by_)`'s multi-version `K`-loop up to iteration `kt`. -/
def mvLoopWrites {sh : GemmShape} (cfg : GemmConfig sh) (bx by_ kt : Nat) : Set Addr :=
  let tc := cfg.tileConfig bx by_
  tc.accumC.cells ∪
  {p | ∃ i < kt,
    p ∈ (tc.sharedA (GemmTileConfig.slot cfg.numStages i)).cells ∨
    p ∈ (tc.sharedB (GemmTileConfig.slot cfg.numStages i)).cells}

/-- Exact set of cells written by CTA `(bx, by_)`'s full pipelined GEMM kernel. -/
def ctaWriteSet {sh : GemmShape} (cfg : GemmConfig sh) (bx by_ : Nat) : Set Addr :=
  (cfg.tileConfig bx by_).tileC.cells ∪ mvLoopWrites cfg bx by_ cfg.numKTiles

/-! ## Step-level value helpers for `copy` and `clear` -/

private theorem copy_shared_read_fp16 (R : RoundingModel) (cta : Cta) (src dst : Region)
    (hsrc_dt : src.dtype = .fp16) (hdst_dt : dst.dtype = .fp16)
    (hdst_sp : dst.base.space = .shared cta)
    {σ σ' : DistState} (hrun : (copyContract R (.cta cta) src dst).run σ = some σ')
    {idx : List Nat} (hs : inBounds idx src.extents = true) (hd : inBounds idx dst.extents = true) :
    σ'.cell (dst.addrAt idx) =
      ⟨.fp16, some (R.round .fp16 ((readFloat .fp16 (σ.cell (src.addrAt idx))).unbotD 0))⟩ := by
  have hselS : src.select (idx.map fun i => .point (Int.ofNat i)) =
      .ok { src with base := src.addrAt idx, axes := [] } :=
    select_points.2 ⟨hs, rfl⟩
  have hselD : dst.select (idx.map fun i => .point (Int.ofNat i)) =
      .ok { dst with base := dst.addrAt idx, axes := [] } :=
    select_points.2 ⟨hd, rfl⟩
  have hr := copyContract_read_store R (.cta cta) (sf := .fp16) (df := .fp16)
    (by simp [hsrc_dt, floatDType?]) (by simp [hdst_dt, floatDType?])
    (by simp [hdst_sp, isFragment]) hrun hselS hselD
  simpa [floatCell, MemCell.of, FloatDType.ofWithBot] using hr

private theorem copy_epilogue_read_fp16 (R : RoundingModel) (cta : Cta) (src dst : Region)
    (hsrc_dt : src.dtype = .fp32) (hdst_dt : dst.dtype = .fp16)
    (hdst_sp : dst.base.space = .global cta.rank)
    {σ σ' : DistState} (hrun : (copyContract R (.cta cta) src dst).run σ = some σ')
    {idx : List Nat} (hs : inBounds idx src.extents = true) (hd : inBounds idx dst.extents = true)
    {v : ℝ} (hval : σ.cell (src.addrAt idx) = ⟨.fp32, some v⟩) :
    σ'.cell (dst.addrAt idx) = ⟨.fp16, some (R.round .fp16 v)⟩ := by
  have hselS : src.select (idx.map fun i => .point (Int.ofNat i)) =
      .ok { src with base := src.addrAt idx, axes := [] } :=
    select_points.2 ⟨hs, rfl⟩
  have hselD : dst.select (idx.map fun i => .point (Int.ofNat i)) =
      .ok { dst with base := dst.addrAt idx, axes := [] } :=
    select_points.2 ⟨hd, rfl⟩
  have hr := copyContract_read_store R (.cta cta) (sf := .fp32) (df := .fp16)
    (by simp [hsrc_dt, floatDType?]) (by simp [hdst_dt, floatDType?])
    (by simp [hdst_sp, isFragment]) hrun hselS hselD
  rw [hval] at hr
  simpa [floatCell, readFloat, MemCell.readAs, MemCell.of, FloatDType.toWithBot,
    FloatDType.ofWithBot] using hr

/-! ## Part 1: Exact per-CTA serial execution invariant -/

private theorem serial_loop_spec {sh : GemmShape} (cfg : GemmConfig sh) (R : RoundingModel)
    (bx by_ : Nat) (σ : DistState) :
    let tc := cfg.tileConfig bx by_
    ∀ kt : Nat,
      ∃ σ_k,
        runSteps (tc.loopStep R supportConservative 0) (serialSteps kt 3)
          ((clearContract (.cta tc.cta) tc.accumC).run σ) = some σ_k ∧
        σ_k.numRanks = σ.numRanks ∧
        σ_k.context = σ.context ∧
        (∀ p, p.space ≠ .shared tc.cta → p.space ≠ .fragment tc.cta → σ_k.cell p = σ.cell p) ∧
        (∀ m < cfg.blockM, ∀ n < cfg.blockN,
          σ_k.cell (tc.accumC.addrAt [m, n]) =
            ⟨.fp32, some (∑ k ∈ Finset.range (kt * cfg.blockK),
              aVal R sh σ (by_ * cfg.blockM + m) k * bVal R sh σ k (bx * cfg.blockN + n))⟩) := by
  intro tc kt
  have hdims : gemmDims? (tc.sharedA 0) (tc.sharedB 0) tc.accumC tc.transA tc.transB =
      some (cfg.blockM, cfg.blockN, cfg.blockK) := by
    rw [gemmDims?_eq_some]
    simp [tc, GemmConfig.tileConfig, GemmTileConfig.sharedA, GemmTileConfig.sharedB,
      GemmTileConfig.accumC, Region.extents, denseAxes_extents]
  induction kt with
  | zero =>
    obtain ⟨σ₀, hcl⟩ := Option.isSome_iff_exists.1 (clear_runs cfg bx by_ σ)
    have hkl : σ₀ = { σ with cell := σ₀.cell } :=
      writeContract_keepsLocal (.cta tc.cta) _ _ _ _ σ σ₀ (by simpa [clearContract, fillContract] using hcl)
    refine ⟨σ₀, by simpa [serialSteps] using hcl, by rw [hkl], by rw [hkl], ?_, ?_⟩
    · intro p _ hnf
      exact (clearContract_sound (.cta tc.cta) tc.accumC).frame hcl fun hw =>
        hnf (Region.space_of_mem_cells hw)
    · intro m hm n hn
      have hmem : tc.accumC.addrAt [m, n] ∈ tc.accumC.cells := by
        rw [mem_cells, Region.addrs]
        exact List.mem_map.2 ⟨[m, n], mem_indices.2 (by
          simp [tc, GemmConfig.tileConfig, GemmTileConfig.accumC, Region.extents,
            denseAxes_extents, inBounds, hm, hn]), rfl⟩
      have hcr := clearContract_read (.cta tc.cta) hcl hmem
      simpa [tc, GemmConfig.tileConfig, GemmTileConfig.accumC, MemCell.of,
        BlockState.defaultCarrier] using hcr
  | succ kt ih =>
    obtain ⟨σ_k, hrun_k, hnr_k, hctx_k, hfr_k, hacc_k⟩ := ih
    rw [serialSteps_succ, runSteps_append', hrun_k]
    have h3 : (List.range 3).map (kt, ·) = [(kt, 0), (kt, 1), (kt, 2)] := rfl
    rw [h3]
    have hslot0 : GemmTileConfig.slot 0 kt = 0 := by simp [GemmTileConfig.slot]
    simp only [runSteps, List.foldl, GemmTileConfig.loopStep, runContractOpt, Option.bind_some,
      GemmTileConfig.loopContract, hslot0]
    -- Step 1: copyA
    have hcA_isSome : ((copyContract R (.cta tc.cta) (tc.tileA kt) (tc.sharedA 0)).run σ_k).isSome =
        true := by
      rw [copyContract_run_isSome]; exact copyA_admits cfg bx by_ kt 0
    obtain ⟨σ_A, hcA⟩ := Option.isSome_iff_exists.1 hcA_isSome
    rw [hcA]; simp only [Option.bind_some]
    have hklA := copyContract_keepsLocal R (.cta tc.cta) _ _ _ _ hcA
    have hfrA : ∀ p, p ∉ (tc.sharedA 0).cells → σ_A.cell p = σ_k.cell p := fun p hp =>
      (copyContract_sound R (.cta tc.cta) _ _).frame hcA fun hw =>
        hp (copyContract_writes_subset R (.cta tc.cta) _ _ σ_k hw)
    have hvalA : ∀ m < cfg.blockM, ∀ k < cfg.blockK,
        σ_A.cell ((tc.sharedA 0).addrAt [m, k]) =
          ⟨.fp16, some (aVal R sh σ (by_ * cfg.blockM + m) (kt * cfg.blockK + k))⟩ := by
      intro m hm k hk
      have h1 := copy_shared_read_fp16 R tc.cta (tc.tileA kt) (tc.sharedA 0) rfl rfl rfl hcA
        (idx := [m, k])
        (by simp [tc, GemmConfig.tileConfig, Region.extents, inBounds, hm, hk])
        (by simp [tc, GemmConfig.tileConfig, GemmTileConfig.sharedA, Region.extents,
          denseAxes_extents, inBounds, hm, hk])
      rw [h1, tileA_addrAt, hfr_k (addrA sh _ _) (by simp [addrA]) (by simp [addrA])]
      rfl
    -- Step 2: copyB
    have hcB_isSome : ((copyContract R (.cta tc.cta) (tc.tileB kt) (tc.sharedB 0)).run σ_A).isSome =
        true := by
      rw [copyContract_run_isSome]; exact copyB_admits cfg bx by_ kt 0
    obtain ⟨σ_B, hcB⟩ := Option.isSome_iff_exists.1 hcB_isSome
    rw [hcB]; simp only [Option.bind_some]
    have hklB := copyContract_keepsLocal R (.cta tc.cta) _ _ _ _ hcB
    have hfrB : ∀ p, p ∉ (tc.sharedB 0).cells → σ_B.cell p = σ_A.cell p := fun p hp =>
      (copyContract_sound R (.cta tc.cta) _ _).frame hcB fun hw =>
        hp (copyContract_writes_subset R (.cta tc.cta) _ _ σ_A hw)
    have hvalB : ∀ k < cfg.blockK, ∀ n < cfg.blockN,
        σ_B.cell ((tc.sharedB 0).addrAt [k, n]) =
          ⟨.fp16, some (bVal R sh σ (kt * cfg.blockK + k) (bx * cfg.blockN + n))⟩ := by
      intro k hk n hn
      have h1 := copy_shared_read_fp16 R tc.cta (tc.tileB kt) (tc.sharedB 0) rfl rfl rfl hcB
        (idx := [k, n])
        (by simp [tc, GemmConfig.tileConfig, Region.extents, inBounds, hk, hn])
        (by simp [tc, GemmConfig.tileConfig, GemmTileConfig.sharedB, Region.extents,
          denseAxes_extents, inBounds, hk, hn])
      have hnotShA : ((tc.tileB kt).addrAt [k, n]) ∉ (tc.sharedA 0).cells := fun hm => by
        have hsp := Region.space_of_mem_cells hm
        simp [tc, GemmConfig.tileConfig, GemmTileConfig.sharedA, addrAt_space] at hsp
      rw [h1, hfrA _ hnotShA, tileB_addrAt, hfr_k (addrB sh _ _) (by simp [addrB]) (by simp [addrB])]
      rfl
    -- Step 3: gemm
    have hg_isSome : ((gemmContract supportConservative (.cta tc.cta) (tc.sharedA 0) (tc.sharedB 0)
        tc.accumC (tc.sharedA 0).extents (tc.sharedB 0).extents tc.accumC.extents
        tc.transA tc.transB false).run σ_B).isSome = true := by
      rw [gemmContract_run_isSome]; exact gemm_admits cfg bx by_ 0
    obtain ⟨σ_G, hg⟩ := Option.isSome_iff_exists.1 hg_isSome
    rw [hg]
    have hklG := gemmContract_keepsLocal supportConservative (.cta tc.cta) _ _ _ _ _ _ _ _ _ _ _ hg
    have hfrG : ∀ p, p ∉ tc.accumC.cells → σ_G.cell p = σ_B.cell p := fun p hp =>
      (gemmContract_sound supportConservative (.cta tc.cta) _ _ _ _ _ _ _ _ _).frame hg fun hw =>
        hp (gemmContract_writes_subset supportConservative (.cta tc.cta) _ _ _ _ _ _ _ _ _ σ_B hw)
    refine ⟨σ_G, rfl, ?_, ?_, ?_, ?_⟩
    · rw [congrArg DistState.numRanks hklG, congrArg DistState.numRanks hklB,
        congrArg DistState.numRanks hklA, hnr_k]
    · rw [congrArg DistState.context hklG, congrArg DistState.context hklB,
        congrArg DistState.context hklA, hctx_k]
    · intro p hns hnf
      rw [hfrG p (fun hm => hnf (Region.space_of_mem_cells hm)),
          hfrB p (fun hm => hns (Region.space_of_mem_cells hm)),
          hfrA p (fun hm => hns (Region.space_of_mem_cells hm)),
          hfr_k p hns hnf]
    · intro m hm n hn
      rw [gemmContract_read hg hdims hm hn]
      have hC_B : σ_B.cell (tc.accumC.addrAt [m, n]) =
          ⟨.fp32, some (∑ k ∈ Finset.range (kt * cfg.blockK),
            aVal R sh σ (by_ * cfg.blockM + m) k * bVal R sh σ k (bx * cfg.blockN + n))⟩ := by
        rw [hfrB _ (fun hm' => by
              have hsp := Region.space_of_mem_cells hm'
              simp [tc, GemmConfig.tileConfig, GemmTileConfig.accumC, GemmTileConfig.sharedB,
                addrAt_space] at hsp),
            hfrA _ (fun hm' => by
              have hsp := Region.space_of_mem_cells hm'
              simp [tc, GemmConfig.tileConfig, GemmTileConfig.accumC, GemmTileConfig.sharedA,
                addrAt_space] at hsp),
            hacc_k m hm n hn]
      have hA_B : ∀ k < cfg.blockK,
          σ_B.cell (gemmA (tc.sharedA 0) false m k) =
            ⟨.fp16, some (aVal R sh σ (by_ * cfg.blockM + m) (kt * cfg.blockK + k))⟩ := by
        intro k hk
        rw [hfrB _ (fun hm' => sharedAName_ne_sharedBName 0 0 (region_of_mem_cells hm'))]
        exact hvalA m hm k hk
      have hB_B : ∀ k < cfg.blockK,
          σ_B.cell (gemmB (tc.sharedB 0) false k n) =
            ⟨.fp16, some (bVal R sh σ (kt * cfg.blockK + k) (bx * cfg.blockN + n))⟩ :=
        fun k hk => hvalB k hk n hn
      have hdot := gemmDot_eq_finset_sum hA_B hB_B
      change accumCell tc.accumC.dtype
          ((if false then 0 else realValue (σ_B.cell (tc.accumC.addrAt [m, n]))) +
            gemmDot (tc.sharedA 0) (tc.sharedB 0) false false cfg.blockK m n σ_B) = _
      rw [hC_B, hdot]
      simp only [Bool.false_eq_true, ↓reduceIte, realValue, accumCell, tc,
        GemmConfig.tileConfig, GemmTileConfig.accumC]
      have hadd : ∀ a b : ℝ, ((a : WithBot ℝ) + (b : WithBot ℝ)) = ((a + b : ℝ) : WithBot ℝ) :=
        fun _ _ => rfl
      have hsome : ∀ a : ℝ, (Option.some a : WithBot ℝ) = (a : WithBot ℝ) := fun _ => rfl
      rw [hsome, hadd]
      congr 2
      have hmul : (kt + 1) * cfg.blockK = kt * cfg.blockK + cfg.blockK := by
        rw [Nat.add_mul, Nat.one_mul]
      rw [hmul, Finset.sum_range_add]

/-- Per-CTA serial kernel specification: succeeds for every `cfg`, `R`, `bx`, `by_`, `σ`,
writes `gemmSpecCell R sh σ` into every cell of `tileC`, and preserves every cell outside
`tileC ∪ shared(cta) ∪ fragment(cta)`. -/
theorem cta_serial_spec {sh : GemmShape} (cfg : GemmConfig sh) (R : RoundingModel)
    (bx by_ : Nat) (σ : DistState) :
    let tc := cfg.tileConfig bx by_
    ∃ σ_s,
      tc.runSerialKernel R supportConservative cfg.numKTiles σ = some σ_s ∧
      σ_s.numRanks = σ.numRanks ∧
      σ_s.context = σ.context ∧
      (∀ p, p.space ≠ .shared tc.cta → p.space ≠ .fragment tc.cta → p ∉ tc.tileC.cells →
        σ_s.cell p = σ.cell p) ∧
      (∀ m < cfg.blockM, ∀ n < cfg.blockN,
        σ_s.cell (addrC sh (by_ * cfg.blockM + m) (bx * cfg.blockN + n)) =
          gemmSpecCell R sh σ (by_ * cfg.blockM + m) (bx * cfg.blockN + n)) := by
  intro tc
  obtain ⟨σ_loop, hloop, hnr_l, hctx_l, hfr_l, hacc_l⟩ := serial_loop_spec cfg R bx by_ σ cfg.numKTiles
  have hep_isSome : ((copyContract R (.cta tc.cta) tc.accumC tc.tileC).run σ_loop).isSome = true := by
    rw [copyContract_run_isSome]; exact epilogue_copy_admits cfg bx by_
  obtain ⟨σ_s, hep⟩ := Option.isSome_iff_exists.1 hep_isSome
  have hklE := copyContract_keepsLocal R (.cta tc.cta) _ _ _ _ hep
  have hfrE : ∀ p, p ∉ tc.tileC.cells → σ_s.cell p = σ_loop.cell p := fun p hp =>
    (copyContract_sound R (.cta tc.cta) _ _).frame hep fun hw =>
      hp (copyContract_writes_subset R (.cta tc.cta) _ _ σ_loop hw)
  refine ⟨σ_s, ?_, ?_, ?_, ?_, ?_⟩
  · unfold GemmTileConfig.runSerialKernel GemmTileConfig.runSerialLoop
    dsimp only
    rw [hloop]
    simpa [runContractOpt] using hep
  · rw [congrArg DistState.numRanks hklE, hnr_l]
  · rw [congrArg DistState.context hklE, hctx_l]
  · intro p hns hnf hnc
    rw [hfrE p hnc, hfr_l p hns hnf]
  · intro m hm n hn
    rw [← tileC_addrAt cfg bx by_ m n]
    have hacc_eq : σ_loop.cell (tc.accumC.addrAt [m, n]) =
        ⟨.fp32, some (gemmSpecReal R sh σ (by_ * cfg.blockM + m) (bx * cfg.blockN + n))⟩ := by
      have h := hacc_l m hm n hn
      rwa [cfg.numKTiles_mul_blockK] at h
    exact copy_epilogue_read_fp16 R tc.cta tc.accumC tc.tileC rfl rfl rfl hep
      (idx := [m, n])
      (by simp [tc, GemmConfig.tileConfig, GemmTileConfig.accumC, Region.extents,
        denseAxes_extents, inBounds, hm, hn])
      (by simp [tc, GemmConfig.tileConfig, Region.extents, inBounds, hm, hn])
      hacc_eq

/-- **Per-CTA pipelined kernel specification (via A5.8 `pipelinedGemmKernel_eq_serialGemmKernel`):**
for EVERY `numStages : Nat`, EVERY admitted `(blockM, blockN, blockK)`, EVERY `R : RoundingModel`,
and EVERY `σ : DistState`, the `numStages`-pipelined A5 GEMM kernel succeeds, writes
`gemmSpecCell R sh σ` into every cell of `tileC`, preserves `numRanks` and `context`, and leaves
every cell outside `tileC ∪ shared(cta) ∪ fragment(cta)` unchanged. -/
theorem cta_pipelined_spec {sh : GemmShape} (cfg : GemmConfig sh) (R : RoundingModel)
    (bx by_ : Nat) (σ : DistState) :
    let tc := cfg.tileConfig bx by_
    ∃ σ_p,
      tc.runPipelinedKernel R supportConservative cfg.numKTiles cfg.numStages σ = some σ_p ∧
      σ_p.numRanks = σ.numRanks ∧
      σ_p.context = σ.context ∧
      (∀ p, p.space ≠ .shared tc.cta → p.space ≠ .fragment tc.cta → p ∉ tc.tileC.cells →
        σ_p.cell p = σ.cell p) ∧
      (∀ m < cfg.blockM, ∀ n < cfg.blockN,
        σ_p.cell (addrC sh (by_ * cfg.blockM + m) (bx * cfg.blockN + n)) =
          gemmSpecCell R sh σ (by_ * cfg.blockM + m) (bx * cfg.blockN + n)) := by
  intro tc
  obtain ⟨σ_s, hser, hnr_s, hctx_s, hfr_s, hout_s⟩ := cta_serial_spec cfg R bx by_ σ
  have hag := tc.pipelinedGemmKernel_eq_serialGemmKernel R supportConservative
    supportConservative_versionInvariant cfg.numKTiles cfg.numStages σ
  rw [hser] at hag
  cases hpip : tc.runPipelinedKernel R supportConservative cfg.numKTiles cfg.numStages σ with
  | none => rw [hpip] at hag; cases hag
  | some σ_p =>
    rw [hpip] at hag
    refine ⟨σ_p, rfl, hag.1.trans hnr_s, hag.2.1.trans hctx_s, ?_, ?_⟩
    · intro p hns hnf hnc
      rw [hag.2.2 p hns, hfr_s p hns hnf hnc]
    · intro m hm n hn
      rw [hag.2.2 (addrC sh _ _) (by simp [addrC]), hout_s m hm n hn]

/-! ## Part 2: Exact footprint soundness of `ctaSegment` -/

private theorem state_ext' {σ τ : DistState} (hn : σ.numRanks = τ.numRanks)
    (hc : σ.cell = τ.cell) (hx : σ.context = τ.context) : σ = τ := by
  cases σ; cases τ; simp only at hn hc hx; subst hn hc hx; rfl

private theorem sameLocal_of_eq_context {a : Agent} {σ₁ σ₂ : DistState}
    (hn : σ₁.numRanks = σ₂.numRanks) (hx : σ₁.context = σ₂.context) :
    DistState.SameLocal a σ₁ σ₂ := by
  cases σ₁ with | mk n1 c1 x1 =>
  cases σ₂ with | mk n2 c2 x2 =>
  simp only at hn hx
  subst hn hx
  cases a <;> rfl

private theorem setView_of_keepsLocal_visible {cta : Cta} {σ σ' : DistState}
    (hn : σ'.numRanks = σ.numRanks) (hx : σ'.context = σ.context)
    (hvis : ∀ p, ¬ ViewName.Visible (.cta cta) p → σ'.cell p = σ.cell p) :
    σ' = σ.setView (.cta cta) (σ'.view (.cta cta)) := by
  have hmem : σ' = { σ with cell := σ'.cell } := state_ext' hn rfl hx
  conv => lhs; rw [← DistState.setView_view σ' (.cta cta)]
  apply state_ext'
  · exact hn
  · funext p
    rw [DistState.setView_eq_setSubView, DistState.setView_eq_setSubView]
    by_cases hp : ViewName.Visible (.cta cta) p
    · rw [DistState.cell_setSubView_of_visible _ rfl _ _ hp,
          DistState.cell_setSubView_of_visible _ rfl _ _ hp]
    · rw [DistState.cell_setSubView_of_not_visible _ _ _ _ hp,
          DistState.cell_setSubView_of_not_visible _ _ _ _ hp]
      exact hvis p hp
  · rw [hmem]; rfl

/-- Multi-version serial loop exact frame and read-determinism on `mvLoopWrites`. -/
private theorem mv_loop_frame_and_det {sh : GemmShape} (cfg : GemmConfig sh) (R : RoundingModel)
    (bx by_ : Nat) :
    let tc := cfg.tileConfig bx by_
    ∀ kt ≤ cfg.numKTiles, ∀ σ₁ σ₂ : DistState,
      DistState.AgreesOn (tileGlobalReads cfg bx by_) σ₁ σ₂ →
      ∃ σ₁' σ₂',
        runSteps (tc.loopStep R supportConservative cfg.numStages) (serialSteps kt 3)
          ((clearContract (.cta tc.cta) tc.accumC).run σ₁) = some σ₁' ∧
        runSteps (tc.loopStep R supportConservative cfg.numStages) (serialSteps kt 3)
          ((clearContract (.cta tc.cta) tc.accumC).run σ₂) = some σ₂' ∧
        (∀ p, p ∉ mvLoopWrites cfg bx by_ kt → σ₁'.cell p = σ₁.cell p ∧ σ₂'.cell p = σ₂.cell p) ∧
        DistState.AgreesOn (tileGlobalReads cfg bx by_ ∪ mvLoopWrites cfg bx by_ kt) σ₁' σ₂' := by
  intro tc kt hkt
  induction kt with
  | zero =>
    intro σ₁ σ₂ hag
    obtain ⟨σ₁₀, hcl₁⟩ := Option.isSome_iff_exists.1 (clear_runs cfg bx by_ σ₁)
    obtain ⟨σ₂₀, hcl₂⟩ := Option.isSome_iff_exists.1 (clear_runs cfg bx by_ σ₂)
    have hfr₁ : ∀ p, p ∉ tc.accumC.cells → σ₁₀.cell p = σ₁.cell p := fun p hp =>
      (clearContract_sound (.cta tc.cta) tc.accumC).frame hcl₁ hp
    have hfr₂ : ∀ p, p ∉ tc.accumC.cells → σ₂₀.cell p = σ₂.cell p := fun p hp =>
      (clearContract_sound (.cta tc.cta) tc.accumC).frame hcl₂ hp
    refine ⟨σ₁₀, σ₂₀, by simpa [serialSteps] using hcl₁, by simpa [serialSteps] using hcl₂, ?_, ?_⟩
    · intro p hp
      have hna : p ∉ tc.accumC.cells := fun hm => hp (Or.inl hm)
      exact ⟨hfr₁ p hna, hfr₂ p hna⟩
    · intro p hp
      rcases hp with hg | (ha | ⟨i, hi, _⟩)
      · have hna : p ∉ tc.accumC.cells := fun hm => by
          obtain ⟨j, _, hAB⟩ := hg
          have h1 := Region.space_of_mem_cells hm
          rcases hAB with hA | hB
          · have h2 := Region.space_of_mem_cells hA
            rw [h1] at h2; simp [tc, GemmConfig.tileConfig, GemmTileConfig.accumC] at h2
          · have h2 := Region.space_of_mem_cells hB
            rw [h1] at h2; simp [tc, GemmConfig.tileConfig, GemmTileConfig.accumC] at h2
        rw [hfr₁ p hna, hfr₂ p hna, hag p hg]
      · rw [clearContract_read (.cta tc.cta) hcl₁ ha, clearContract_read (.cta tc.cta) hcl₂ ha]
      · omega
  | succ kt ih =>
    intro σ₁ σ₂ hag
    obtain ⟨σ₁k, σ₂k, hr₁, hr₂, hfrk, hagk⟩ := ih (Nat.le_of_succ_le hkt) σ₁ σ₂ hag
    rw [serialSteps_succ, runSteps_append', runSteps_append', hr₁, hr₂]
    have h3 : (List.range 3).map (kt, ·) = [(kt, 0), (kt, 1), (kt, 2)] := rfl
    rw [h3]
    simp only [runSteps, List.foldl, GemmTileConfig.loopStep, runContractOpt, Option.bind_some,
      GemmTileConfig.loopContract]
    let v := GemmTileConfig.slot cfg.numStages kt
    -- Step 1: copyA
    have hcA₁_s : ((copyContract R (.cta tc.cta) (tc.tileA kt) (tc.sharedA v)).run σ₁k).isSome =
        true := by rw [copyContract_run_isSome]; exact copyA_admits cfg bx by_ kt v
    have hcA₂_s : ((copyContract R (.cta tc.cta) (tc.tileA kt) (tc.sharedA v)).run σ₂k).isSome =
        true := by rw [copyContract_run_isSome]; exact copyA_admits cfg bx by_ kt v
    obtain ⟨σ₁A, hcA₁⟩ := Option.isSome_iff_exists.1 hcA₁_s
    obtain ⟨σ₂A, hcA₂⟩ := Option.isSome_iff_exists.1 hcA₂_s
    rw [hcA₁, hcA₂]; simp only [Option.bind_some]
    have hfrA₁ : ∀ p, p ∉ (tc.sharedA v).cells → σ₁A.cell p = σ₁k.cell p := fun p hp =>
      (copyContract_sound R (.cta tc.cta) _ _).frame hcA₁ fun hw =>
        hp (copyContract_writes_subset R (.cta tc.cta) _ _ σ₁k hw)
    have hfrA₂ : ∀ p, p ∉ (tc.sharedA v).cells → σ₂A.cell p = σ₂k.cell p := fun p hp =>
      (copyContract_sound R (.cta tc.cta) _ _).frame hcA₂ fun hw =>
        hp (copyContract_writes_subset R (.cta tc.cta) _ _ σ₂k hw)
    have hagA : DistState.AgreesOn
        (tileGlobalReads cfg bx by_ ∪ mvLoopWrites cfg bx by_ kt ∪ (tc.sharedA v).cells) σ₁A σ₂A := by
      intro p hp
      by_cases hpA : p ∈ (tc.sharedA v).cells
      · obtain ⟨idx, hidx, rfl⟩ := List.mem_map.1 (mem_cells.1 hpA)
        have hbd := mem_indices.1 hidx
        obtain ⟨hsq, hexp⟩ := squeezeIdx_spec hbd
        have h1 := copyContract_read_expand (.cta tc.cta) hcA₁ hsq
        have h2 := copyContract_read_expand (.cta tc.cta) hcA₂ hsq
        rw [hexp] at h1 h2
        rw [h1, h2]
        have hsrc_mem : (tc.tileA kt).addrAt (expand (tc.tileA kt).extents
            (squeezeIdx (tc.sharedA v).extents idx)) ∈ (tc.tileA kt).cells := by
          rw [mem_cells, Region.addrs]
          refine List.mem_map.2 ⟨_, mem_indices.2 (inBounds_expand ?_), rfl⟩
          have hext : (tc.tileA kt).extents = (tc.sharedA v).extents := by
            simp [tc, GemmConfig.tileConfig, GemmTileConfig.sharedA, Region.extents,
              denseAxes_extents]
          rwa [hext]
        rw [hagk _ (Or.inl ⟨kt, hkt, Or.inl hsrc_mem⟩)]
      · rw [hfrA₁ p hpA, hfrA₂ p hpA]
        rcases hp with hprev | hA
        · exact hagk p hprev
        · exact absurd hA hpA
    -- Step 2: copyB
    have hcB₁_s : ((copyContract R (.cta tc.cta) (tc.tileB kt) (tc.sharedB v)).run σ₁A).isSome =
        true := by rw [copyContract_run_isSome]; exact copyB_admits cfg bx by_ kt v
    have hcB₂_s : ((copyContract R (.cta tc.cta) (tc.tileB kt) (tc.sharedB v)).run σ₂A).isSome =
        true := by rw [copyContract_run_isSome]; exact copyB_admits cfg bx by_ kt v
    obtain ⟨σ₁B, hcB₁⟩ := Option.isSome_iff_exists.1 hcB₁_s
    obtain ⟨σ₂B, hcB₂⟩ := Option.isSome_iff_exists.1 hcB₂_s
    rw [hcB₁, hcB₂]; simp only [Option.bind_some]
    have hfrB₁ : ∀ p, p ∉ (tc.sharedB v).cells → σ₁B.cell p = σ₁A.cell p := fun p hp =>
      (copyContract_sound R (.cta tc.cta) _ _).frame hcB₁ fun hw =>
        hp (copyContract_writes_subset R (.cta tc.cta) _ _ σ₁A hw)
    have hfrB₂ : ∀ p, p ∉ (tc.sharedB v).cells → σ₂B.cell p = σ₂A.cell p := fun p hp =>
      (copyContract_sound R (.cta tc.cta) _ _).frame hcB₂ fun hw =>
        hp (copyContract_writes_subset R (.cta tc.cta) _ _ σ₂A hw)
    have hagB : DistState.AgreesOn
        (tileGlobalReads cfg bx by_ ∪ mvLoopWrites cfg bx by_ (kt + 1)) σ₁B σ₂B := by
      intro p hp
      by_cases hpB : p ∈ (tc.sharedB v).cells
      · obtain ⟨idx, hidx, rfl⟩ := List.mem_map.1 (mem_cells.1 hpB)
        have hbd := mem_indices.1 hidx
        obtain ⟨hsq, hexp⟩ := squeezeIdx_spec hbd
        have h1 := copyContract_read_expand (.cta tc.cta) hcB₁ hsq
        have h2 := copyContract_read_expand (.cta tc.cta) hcB₂ hsq
        rw [hexp] at h1 h2
        rw [h1, h2]
        have hsrc_mem : (tc.tileB kt).addrAt (expand (tc.tileB kt).extents
            (squeezeIdx (tc.sharedB v).extents idx)) ∈ (tc.tileB kt).cells := by
          rw [mem_cells, Region.addrs]
          refine List.mem_map.2 ⟨_, mem_indices.2 (inBounds_expand ?_), rfl⟩
          have hext : (tc.tileB kt).extents = (tc.sharedB v).extents := by
            simp [tc, GemmConfig.tileConfig, GemmTileConfig.sharedB, Region.extents,
              denseAxes_extents]
          rwa [hext]
        rw [hagA _ (Or.inl (Or.inl ⟨kt, hkt, Or.inr hsrc_mem⟩))]
      · rw [hfrB₁ p hpB, hfrB₂ p hpB]
        rcases hp with hg | (ha | ⟨i, hi, hAB⟩)
        · exact hagA p (Or.inl (Or.inl hg))
        · exact hagA p (Or.inl (Or.inr (Or.inl ha)))
        · rcases Nat.lt_succ_iff_lt_or_eq.1 hi with hlt | rfl
          · exact hagA p (Or.inl (Or.inr (Or.inr ⟨i, hlt, hAB⟩)))
          · rcases hAB with hA | hB
            · exact hagA p (Or.inr hA)
            · exact absurd hB hpB
    -- Step 3: gemm
    have hg₁_s : ((gemmContract supportConservative (.cta tc.cta) (tc.sharedA v) (tc.sharedB v)
        tc.accumC (tc.sharedA v).extents (tc.sharedB v).extents tc.accumC.extents
        tc.transA tc.transB false).run σ₁B).isSome = true := by
      rw [gemmContract_run_isSome]; exact gemm_admits cfg bx by_ v
    have hg₂_s : ((gemmContract supportConservative (.cta tc.cta) (tc.sharedA v) (tc.sharedB v)
        tc.accumC (tc.sharedA v).extents (tc.sharedB v).extents tc.accumC.extents
        tc.transA tc.transB false).run σ₂B).isSome = true := by
      rw [gemmContract_run_isSome]; exact gemm_admits cfg bx by_ v
    obtain ⟨σ₁G, hg₁⟩ := Option.isSome_iff_exists.1 hg₁_s
    obtain ⟨σ₂G, hg₂⟩ := Option.isSome_iff_exists.1 hg₂_s
    rw [hg₁, hg₂]
    have hfrG₁ : ∀ p, p ∉ tc.accumC.cells → σ₁G.cell p = σ₁B.cell p := fun p hp =>
      (gemmContract_sound supportConservative (.cta tc.cta) _ _ _ _ _ _ _ _ _).frame hg₁ fun hw =>
        hp (gemmContract_writes_subset supportConservative (.cta tc.cta) _ _ _ _ _ _ _ _ _ σ₁B hw)
    have hfrG₂ : ∀ p, p ∉ tc.accumC.cells → σ₂G.cell p = σ₂B.cell p := fun p hp =>
      (gemmContract_sound supportConservative (.cta tc.cta) _ _ _ _ _ _ _ _ _).frame hg₂ fun hw =>
        hp (gemmContract_writes_subset supportConservative (.cta tc.cta) _ _ _ _ _ _ _ _ _ σ₂B hw)
    have hdims : gemmDims? (tc.sharedA v) (tc.sharedB v) tc.accumC tc.transA tc.transB =
        some (cfg.blockM, cfg.blockN, cfg.blockK) := by
      rw [gemmDims?_eq_some]
      simp [tc, GemmConfig.tileConfig, GemmTileConfig.sharedA, GemmTileConfig.sharedB,
        GemmTileConfig.accumC, Region.extents, denseAxes_extents]
    refine ⟨σ₁G, σ₂G, rfl, rfl, ?_, ?_⟩
    · intro p hp
      have hna : p ∉ tc.accumC.cells := fun hm => hp (Or.inl hm)
      have hnB : p ∉ (tc.sharedB v).cells := fun hm =>
        hp (Or.inr ⟨kt, Nat.lt_succ_self kt, Or.inr hm⟩)
      have hnA : p ∉ (tc.sharedA v).cells := fun hm =>
        hp (Or.inr ⟨kt, Nat.lt_succ_self kt, Or.inl hm⟩)
      have hnk : p ∉ mvLoopWrites cfg bx by_ kt := fun hm => by
        rcases hm with ha | ⟨i, hi, hAB⟩
        · exact hna ha
        · exact hp (Or.inr ⟨i, Nat.lt_succ_of_lt hi, hAB⟩)
      rw [hfrG₁ p hna, hfrB₁ p hnB, hfrA₁ p hnA, hfrG₂ p hna, hfrB₂ p hnB, hfrA₂ p hnA]
      exact hfrk p hnk
    · intro p hp
      by_cases hpC : p ∈ tc.accumC.cells
      · obtain ⟨idx, hidx, rfl⟩ := List.mem_map.1 (mem_cells.1 hpC)
        have hb := mem_indices.1 hidx
        have hext : tc.accumC.extents = [cfg.blockM, cfg.blockN] := by
          simp [tc, GemmConfig.tileConfig, GemmTileConfig.accumC, Region.extents, denseAxes_extents]
        rw [hext] at hb
        rcases idx with _ | ⟨m, _ | ⟨n, _ | ⟨_, _⟩⟩⟩ <;> simp [inBounds] at hb
        rw [gemmContract_read hg₁ hdims hb.1 hb.2, gemmContract_read hg₂ hdims hb.1 hb.2]
        have hCeq : σ₁B.cell (tc.accumC.addrAt [m, n]) = σ₂B.cell (tc.accumC.addrAt [m, n]) :=
          hagB _ (Or.inr (Or.inl hpC))
        have hdotEq : gemmDot (tc.sharedA v) (tc.sharedB v) tc.transA tc.transB cfg.blockK m n σ₁B =
            gemmDot (tc.sharedA v) (tc.sharedB v) tc.transA tc.transB cfg.blockK m n σ₂B := by
          unfold gemmDot
          congr 1
          apply List.map_congr_left
          intro k hk
          have hk' := List.mem_range.1 hk
          have hmA : gemmA (tc.sharedA v) tc.transA m k ∈ (tc.sharedA v).cells := by
            rw [mem_cells, Region.addrs]
            exact List.mem_map.2 ⟨[m, k], mem_indices.2 (by
              simp [tc, GemmConfig.tileConfig, GemmTileConfig.sharedA, Region.extents,
                denseAxes_extents, inBounds, hb.1, hk']), rfl⟩
          have hmB : gemmB (tc.sharedB v) tc.transB k n ∈ (tc.sharedB v).cells := by
            rw [mem_cells, Region.addrs]
            exact List.mem_map.2 ⟨[k, n], mem_indices.2 (by
              simp [tc, GemmConfig.tileConfig, GemmTileConfig.sharedB, Region.extents,
                denseAxes_extents, inBounds, hk', hb.2]), rfl⟩
          rw [hagB _ (Or.inr (Or.inr ⟨kt, Nat.lt_succ_self kt, Or.inl hmA⟩)),
              hagB _ (Or.inr (Or.inr ⟨kt, Nat.lt_succ_self kt, Or.inr hmB⟩))]
        rw [hCeq, hdotEq]
      · rw [hfrG₁ p hpC, hfrG₂ p hpC, hagB p hp]

/-- S3 `Segment` of CTA `(bx, by_)` executing the full `cfg.numStages`-pipelined A5 GEMM kernel. -/
def ctaSegment {sh : GemmShape} (R : RoundingModel) (cfg : GemmConfig sh) (bx by_ : Nat) :
    Segment where
  agent := .cta (GemmConfig.ctaOf bx by_)
  run σ := (cfg.tileConfig bx by_).runPipelinedKernel R supportConservative
    cfg.numKTiles cfg.numStages σ
  reads _ := tileGlobalReads cfg bx by_
  writes _ := ctaWriteSet cfg bx by_

/-- Every CTA's pipelined GEMM segment has sound S3 footprints (`FootprintSound`). -/
theorem ctaSegment_footprintSound {sh : GemmShape} (R : RoundingModel) (cfg : GemmConfig sh)
    (bx by_ : Nat) : (ctaSegment R cfg bx by_).FootprintSound := by
  let tc := cfg.tileConfig bx by_
  have hkernel_eq : ∀ σ,
      (ctaSegment R cfg bx by_).run σ =
      runContractOpt (copyContract R (.cta tc.cta) tc.accumC tc.tileC)
        (runSteps (tc.loopStep R supportConservative cfg.numStages) (serialSteps cfg.numKTiles 3)
          ((clearContract (.cta tc.cta) tc.accumC).run σ)) := fun σ => by
    change tc.runPipelinedKernel R supportConservative cfg.numKTiles cfg.numStages σ = _
    unfold GemmTileConfig.runPipelinedKernel
    dsimp only
    rw [tc.pipelinedGemmLoop_eq_mvSerial R supportConservative cfg.numKTiles cfg.numStages]
  have hframe : ∀ σ σ', (ctaSegment R cfg bx by_).run σ = some σ' →
      ∀ p, p ∉ ctaWriteSet cfg bx by_ → σ'.cell p = σ.cell p := by
    intro σ σ' hrun p hp
    rw [hkernel_eq σ] at hrun
    obtain ⟨σ_l, _, hl, _, hfr_l, _⟩ := mv_loop_frame_and_det cfg R bx by_ cfg.numKTiles
      (Nat.le_refl _) σ σ (fun _ _ => rfl)
    rw [hl] at hrun
    simp only [runContractOpt, Option.bind_some] at hrun
    have hnc : p ∉ tc.tileC.cells := fun hm => hp (Or.inl hm)
    have hnmv : p ∉ mvLoopWrites cfg bx by_ cfg.numKTiles := fun hm => hp (Or.inr hm)
    have hfrE : σ'.cell p = σ_l.cell p :=
      (copyContract_sound R (.cta tc.cta) _ _).frame hrun fun hw =>
        hnc (copyContract_writes_subset R (.cta tc.cta) _ _ σ_l hw)
    rw [hfrE, (hfr_l p hnmv).1]
  have hvis_writes : ∀ p ∈ ctaWriteSet cfg bx by_, ViewName.Visible (.cta tc.cta) p := by
    intro p hp
    rw [ViewName.visible_iff_accessible]
    rcases hp with hc | (ha | ⟨i, _, hA | hB⟩)
    · have hsp : p.space = .global 0 := Region.space_of_mem_cells hc
      rw [hsp]; trivial
    · have hsp : p.space = .fragment tc.cta := Region.space_of_mem_cells ha
      rw [hsp]; simp [Accessible, Agent.within, Agent.cta?]
    · have hsp : p.space = .shared tc.cta := Region.space_of_mem_cells hA
      rw [hsp]; simp [Accessible, Agent.within, Agent.cta?]
    · have hsp : p.space = .shared tc.cta := Region.space_of_mem_cells hB
      rw [hsp]; simp [Accessible, Agent.within, Agent.cta?]
  refine {
    frame := hframe
    confined := by
      intro σ σ' hrun
      obtain ⟨σ_p, hpip, hnr, hctx, _, _⟩ := cta_pipelined_spec cfg R bx by_ σ
      have heq : σ' = σ_p := Option.some.inj (hrun.symm.trans hpip)
      subst heq
      refine ⟨⟨σ'.view (.cta tc.cta), setView_of_keepsLocal_visible hnr hctx fun p hnv =>
        hframe σ σ' hrun p fun hw => hnv (hvis_writes p hw)⟩,
        fun a _ _ => sameLocal_of_eq_context hnr.symm hctx.symm⟩
    reads_determine := by
      intro σ₁ σ₂ hag hloc
      refine ⟨rfl, rfl, fun σ₁' hrun₁ => ?_⟩
      obtain ⟨σ₁l, σ₂l, hl₁, hl₂, _, hagl⟩ := mv_loop_frame_and_det cfg R bx by_ cfg.numKTiles
        (Nat.le_refl _) σ₁ σ₂ hag
      have hep₂_s : ((copyContract R (.cta tc.cta) tc.accumC tc.tileC).run σ₂l).isSome = true := by
        rw [copyContract_run_isSome]; exact epilogue_copy_admits cfg bx by_
      obtain ⟨σ₂', hep₂⟩ := Option.isSome_iff_exists.1 hep₂_s
      have hrun₂ : (ctaSegment R cfg bx by_).run σ₂ = some σ₂' := by
        rw [hkernel_eq σ₂, hl₂]; simpa [runContractOpt] using hep₂
      have hep₁ : (copyContract R (.cta tc.cta) tc.accumC tc.tileC).run σ₁l = some σ₁' := by
        rw [hkernel_eq σ₁, hl₁] at hrun₁; simpa [runContractOpt] using hrun₁
      have hfrE₁ : ∀ p, p ∉ tc.tileC.cells → σ₁'.cell p = σ₁l.cell p := fun p hp =>
        (copyContract_sound R (.cta tc.cta) _ _).frame hep₁ fun hw =>
          hp (copyContract_writes_subset R (.cta tc.cta) _ _ σ₁l hw)
      have hfrE₂ : ∀ p, p ∉ tc.tileC.cells → σ₂'.cell p = σ₂l.cell p := fun p hp =>
        (copyContract_sound R (.cta tc.cta) _ _).frame hep₂ fun hw =>
          hp (copyContract_writes_subset R (.cta tc.cta) _ _ σ₂l hw)
      obtain ⟨σ₁p, hpip₁, hnr₁, hctx₁, _, _⟩ := cta_pipelined_spec cfg R bx by_ σ₁
      obtain ⟨σ₂p, hpip₂, hnr₂, hctx₂, _, _⟩ := cta_pipelined_spec cfg R bx by_ σ₂
      have heq₁ : σ₁' = σ₁p := Option.some.inj (hrun₁.symm.trans hpip₁)
      have heq₂ : σ₂' = σ₂p := Option.some.inj (hrun₂.symm.trans hpip₂)
      refine ⟨σ₂', hrun₂, ?_, ?_⟩
      · intro p hp
        by_cases hpC : p ∈ tc.tileC.cells
        · obtain ⟨idx, hidx, rfl⟩ := List.mem_map.1 (mem_cells.1 hpC)
          have hbd := mem_indices.1 hidx
          obtain ⟨hsq, hexp⟩ := squeezeIdx_spec hbd
          have h1 := copyContract_read_expand (.cta tc.cta) hep₁ hsq
          have h2 := copyContract_read_expand (.cta tc.cta) hep₂ hsq
          rw [hexp] at h1 h2
          rw [h1, h2]
          have hacc_mem : tc.accumC.addrAt (expand tc.accumC.extents
              (squeezeIdx tc.tileC.extents idx)) ∈ tc.accumC.cells := by
            rw [mem_cells, Region.addrs]
            refine List.mem_map.2 ⟨_, mem_indices.2 (inBounds_expand ?_), rfl⟩
            have hext : tc.accumC.extents = tc.tileC.extents := by
              simp [tc, GemmConfig.tileConfig, GemmTileConfig.accumC, Region.extents,
                denseAxes_extents]
            rwa [hext]
          rw [hagl _ (Or.inr (Or.inl hacc_mem))]
        · rw [hfrE₁ p hpC, hfrE₂ p hpC]
          rcases hp with hC | hmv
          · exact absurd hC hpC
          · exact hagl p (Or.inr hmv)
      · subst heq₁; subst heq₂
        change DistState.SameLocal (.cta tc.cta) σ₁ σ₂ at hloc
        change DistState.SameLocal (.cta tc.cta) σ₁' σ₂'
        have hsl₁ : DistState.SameLocal (.cta tc.cta) σ₁' σ₁ :=
          sameLocal_of_eq_context hnr₁ hctx₁
        have hsl₂ : DistState.SameLocal (.cta tc.cta) σ₂ σ₂' :=
          sameLocal_of_eq_context hnr₂.symm hctx₂.symm
        unfold DistState.SameLocal at hsl₁ hloc hsl₂ ⊢
        cases h1 : σ₁'.view (.cta tc.cta)
        cases h2 : σ₁.view (.cta tc.cta)
        cases h3 : σ₂.view (.cta tc.cta)
        cases h4 : σ₂'.view (.cta tc.cta)
        rw [h1, h2] at hsl₁; rw [h2, h3] at hloc; rw [h3, h4] at hsl₂
        simp only [BlockState.mk.injEq, true_and] at hsl₁ hloc hsl₂ ⊢
        exact ⟨hsl₁.1.trans (hloc.1.trans hsl₂.1),
          hsl₁.2.1.trans (hloc.2.1.trans hsl₂.2.1),
          hsl₁.2.2.1.trans (hloc.2.2.1.trans hsl₂.2.2.1),
          hsl₁.2.2.2.trans (hloc.2.2.2.trans hsl₂.2.2.2)⟩
  }

/-! ## Part 3: Cross-CTA footprint disjointness -/

theorem tileC_cells_disjoint {sh : GemmShape} (cfg : GemmConfig sh)
    {bx₁ by₁ bx₂ by₂ : Nat} (hbx₁ : bx₁ < cfg.gridN) (hbx₂ : bx₂ < cfg.gridN)
    (hne : (bx₁, by₁) ≠ (bx₂, by₂)) :
    Disjoint (cfg.tileConfig bx₁ by₁).tileC.cells (cfg.tileConfig bx₂ by₂).tileC.cells := by
  rw [Set.disjoint_left]
  intro p hp₁ hp₂
  obtain ⟨m₁, hm₁, n₁, hn₁, rfl⟩ := (mem_tileC_cells_iff cfg bx₁ by₁).1 hp₁
  obtain ⟨m₂, hm₂, n₂, hn₂, heq⟩ := (mem_tileC_cells_iff cfg bx₂ by₂).1 hp₂
  have hoff : (by₁ * cfg.blockM + m₁) * sh.N + (bx₁ * cfg.blockN + n₁) =
      (by₂ * cfg.blockM + m₂) * sh.N + (bx₂ * cfg.blockN + n₂) :=
    congrArg Addr.offset heq
  have hc₁ : bx₁ * cfg.blockN + n₁ < sh.N := by
    have h1 : (bx₁ + 1) * cfg.blockN ≤ cfg.gridN * cfg.blockN :=
      Nat.mul_le_mul_right cfg.blockN hbx₁
    rw [cfg.gridN_mul_blockN, Nat.add_mul, Nat.one_mul] at h1
    omega
  have hc₂ : bx₂ * cfg.blockN + n₂ < sh.N := by
    have h1 : (bx₂ + 1) * cfg.blockN ≤ cfg.gridN * cfg.blockN :=
      Nat.mul_le_mul_right cfg.blockN hbx₂
    rw [cfg.gridN_mul_blockN, Nat.add_mul, Nat.one_mul] at h1
    omega
  have hrow : by₁ * cfg.blockM + m₁ = by₂ * cfg.blockM + m₂ := by
    by_contra hneR
    rcases Nat.lt_or_gt_of_ne hneR with hlt | hgt
    · have : (by₁ * cfg.blockM + m₁ + 1) * sh.N ≤ (by₂ * cfg.blockM + m₂) * sh.N :=
        Nat.mul_le_mul_right sh.N hlt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    · have : (by₂ * cfg.blockM + m₂ + 1) * sh.N ≤ (by₁ * cfg.blockM + m₁) * sh.N :=
        Nat.mul_le_mul_right sh.N hgt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
  have hcol : bx₁ * cfg.blockN + n₁ = bx₂ * cfg.blockN + n₂ := by
    rw [hrow] at hoff; omega
  have hbyEq : by₁ = by₂ := by
    by_contra hneBy
    rcases Nat.lt_or_gt_of_ne hneBy with hlt | hgt
    · have : (by₁ + 1) * cfg.blockM ≤ by₂ * cfg.blockM := Nat.mul_le_mul_right cfg.blockM hlt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    · have : (by₂ + 1) * cfg.blockM ≤ by₁ * cfg.blockM := Nat.mul_le_mul_right cfg.blockM hgt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
  have hbxEq : bx₁ = bx₂ := by
    by_contra hneBx
    rcases Nat.lt_or_gt_of_ne hneBx with hlt | hgt
    · have : (bx₁ + 1) * cfg.blockN ≤ bx₂ * cfg.blockN := Nat.mul_le_mul_right cfg.blockN hlt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    · have : (bx₂ + 1) * cfg.blockN ≤ bx₁ * cfg.blockN := Nat.mul_le_mul_right cfg.blockN hgt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
  exact hne (Prod.ext hbxEq hbyEq)

/-- Distinct CTAs in the `(gridN × gridM)` grid have completely non-interfering footprints:
no CTA writes any cell that another CTA reads or writes. -/
theorem ctaSegment_disjoint {sh : GemmShape} (cfg : GemmConfig sh)
    {bx₁ by₁ bx₂ by₂ : Nat} (hbx₁ : bx₁ < cfg.gridN) (hbx₂ : bx₂ < cfg.gridN)
    (hne : (bx₁, by₁) ≠ (bx₂, by₂)) :
    Disjoint (ctaWriteSet cfg bx₁ by₁) (tileGlobalReads cfg bx₂ by₂ ∪ ctaWriteSet cfg bx₂ by₂) := by
  have hcta_ne : GemmConfig.ctaOf bx₁ by₁ ≠ GemmConfig.ctaOf bx₂ by₂ := by
    intro h
    have hpid := congrArg Cta.pid h
    simp only [GemmConfig.ctaOf, List.cons.injEq, and_true] at hpid
    exact hne (Prod.ext hpid.1 hpid.2)
  rw [Set.disjoint_left]
  intro p hp₁ hp₂
  -- Helper: classify space/region of `p ∈ ctaWriteSet cfg bx₁ by₁`
  have hW₁ : (p ∈ (cfg.tileConfig bx₁ by₁).tileC.cells ∧ p.space = .global 0 ∧ p.region = ⟨"C"⟩) ∨
      p.space = .fragment (GemmConfig.ctaOf bx₁ by₁) ∨
      p.space = .shared (GemmConfig.ctaOf bx₁ by₁) := by
    rcases hp₁ with hc | (ha | ⟨_, _, hA | hB⟩)
    · exact Or.inl ⟨hc, Region.space_of_mem_cells hc, region_of_mem_cells hc⟩
    · exact Or.inr (Or.inl (Region.space_of_mem_cells ha))
    · exact Or.inr (Or.inr (Region.space_of_mem_cells hA))
    · exact Or.inr (Or.inr (Region.space_of_mem_cells hB))
  rcases hp₂ with ⟨_, _, hA₂ | hB₂⟩ | (hc₂ | (ha₂ | ⟨_, _, hA₂ | hB₂⟩))
  · -- `p ∈ tileA₂` (space `.global 0`, region `"A"`)
    have hsp := Region.space_of_mem_cells hA₂
    have hrg := region_of_mem_cells hA₂
    simp only [GemmConfig.tileConfig] at hsp hrg
    rcases hW₁ with ⟨_, _, hr1⟩ | hf | hs
    · rw [hr1] at hrg; exact (by decide : (⟨"C"⟩ : RegionName) ≠ ⟨"A"⟩) hrg
    · rw [hf] at hsp; cases hsp
    · rw [hs] at hsp; cases hsp
  · -- `p ∈ tileB₂` (space `.global 0`, region `"B"`)
    have hsp := Region.space_of_mem_cells hB₂
    have hrg := region_of_mem_cells hB₂
    simp only [GemmConfig.tileConfig] at hsp hrg
    rcases hW₁ with ⟨_, _, hr1⟩ | hf | hs
    · rw [hr1] at hrg; exact (by decide : (⟨"C"⟩ : RegionName) ≠ ⟨"B"⟩) hrg
    · rw [hf] at hsp; cases hsp
    · rw [hs] at hsp; cases hsp
  · -- `p ∈ tileC₂`
    have hsp := Region.space_of_mem_cells hc₂
    simp only [GemmConfig.tileConfig] at hsp
    rcases hW₁ with ⟨hc₁, _, _⟩ | hf | hs
    · exact Set.disjoint_left.1 (tileC_cells_disjoint cfg hbx₁ hbx₂ hne) hc₁ hc₂
    · rw [hf] at hsp; cases hsp
    · rw [hs] at hsp; cases hsp
  · -- `p ∈ accumC₂` (space `.fragment cta₂`)
    have hsp := Region.space_of_mem_cells ha₂
    simp only [GemmConfig.tileConfig, GemmTileConfig.accumC] at hsp
    rcases hW₁ with ⟨_, hs1, _⟩ | hf | hs
    · rw [hs1] at hsp; cases hsp
    · rw [hf] at hsp; cases hsp; exact hcta_ne rfl
    · rw [hs] at hsp; cases hsp
  · -- `p ∈ sharedA₂` (space `.shared cta₂`)
    have hsp := Region.space_of_mem_cells hA₂
    simp only [GemmConfig.tileConfig, GemmTileConfig.sharedA] at hsp
    rcases hW₁ with ⟨_, hs1, _⟩ | hf | hs
    · rw [hs1] at hsp; cases hsp
    · rw [hf] at hsp; cases hsp
    · rw [hs] at hsp; cases hsp; exact hcta_ne rfl
  · -- `p ∈ sharedB₂` (space `.shared cta₂`)
    have hsp := Region.space_of_mem_cells hB₂
    simp only [GemmConfig.tileConfig, GemmTileConfig.sharedB] at hsp
    rcases hW₁ with ⟨_, hs1, _⟩ | hf | hs
    · rw [hs1] at hsp; cases hsp
    · rw [hf] at hsp; cases hsp
    · rw [hs] at hsp; cases hsp; exact hcta_ne rfl

end
end VeriTile.Bench.Equiv.GemmParams
