import bench.dist.moe.allgather_group_gemm.Proofs.RoutingStreamLaunch
import bench.dist.moe.allgather_group_gemm.Proofs.SwizzleHostBound

/-! # D6 Routing-to-Consumer Stream-Ordered Memory Handoff (`#1945`)

Discharges the four routing-to-consumer memory handoff premises (`hsorted_mem`, `htiled_mem`,
`hexperts_mem`, `hntp_mem`) and cross-phase `__syncthreads()` barriers of
`SwizzleKernel.routing_swizzle_to_consumer_launch` from one unified stream-ordered `Launch`
(`routingConsumerLaunch`, defined in `RoutingStreamLaunch.lean`):

- **Kernel 1 (`calc_sorted_gather_index_kernel`, `allgather_group_gemm_fixed.py:186`)**: 1 CTA
  (`k1Cta`), 2 threads alternating 5 phase segments across 4 explicit CTA `__syncthreads()`
  round barriers (`RoundEdge` on `.phase k1Cta 0..3`).
- **Stream handoff 1→2 (B3(b) `same_rank_current_stream_order`)**: GPU-scope release/acquire
  on private word `streamWord1`, ordered via `CurrentStreamOrder.sourceCompletion`.
- **Kernel 2 (`threadblock_swizzle_ag_moe_kernel`, `allgather_group_gemm_fixed.py:238`)**: 1 CTA
  (`k2Cta`), 2 threads alternating 5 phase segments across 4 explicit CTA `__syncthreads()`
  round barriers (`RoundEdge` on `.phase k2Cta 0..3`).
- **Stream handoff 2→3 (B3(b) `same_rank_current_stream_order`)**: GPU-scope release/acquire
  on private word `streamWord2`, ordered via `CurrentStreamOrder.sourceCompletion`.
- **Kernel 3 (`kernel_consumer_m_parallel_scatter_group_gemm`, `allgather_group_gemm_fixed.py:456`)**:
  grid of `numBlockM * cdiv(N, BN)` CTAs executing the quoted consumer `consumerStmts`.

### Trust accounting
- Headline theorems (`routing_stream_handoff_launch`,
  `routing_stream_handoff_discharges_consumer_launch`, `routing_stream_handoff_host_launch`,
  `routing_stream_handoff_host_discharges_consumer_launch`, `demo_routing_stream_handoff`,
  `demo_routing_stream_handoff_host`):
  `#axiomsClean` + `#print_trust_assumptions` reports **only** A20
  (`d6_fixed_allgather_gathered`) and B3(b) (`same_rank_current_stream_order`).
- Must-fail negative theorems (`dropped_k1_phase_barrier_not_drf`,
  `dropped_stream_order_not_drf`, `dropped_k1_to_k2_stream_order_not_drf`):
  `#axiomsClean` + `#print_trust_assumptions` reports `none`.

### Scope boundaries
1. This module sits **beside** the signed D6 theorems (`Consumer.consumer_launch`,
   `Consumer.consumer_barrier_launch`, `SwizzleKernel.routing_swizzle_to_consumer_launch`); no
   signed statement or definition is modified.
2. Kernel 1 and Kernel 2 phase segments execute the functional phase models of
   `RoutingKernels.lean` / `SwizzleKernel.lean` rather than compiled Triton `Body` ASTs; Kernel 3
   executes the quoted `consumerStmts`.
3. Counts and indices use `Nat`/`Int` (int32 overflow bounds are established separately in
   `RoutingInt32Bridge.lean`). -/

namespace VeriTile.Bench.MoeAGGroupGemm.StreamHandoff
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.CurrentStreamOrder
open VeriTile.Bench.MoeAGGroupGemm VeriTile.Bench.MoeAGGroupGemm.Consumer
open VeriTile.Bench.MoeAGGroupGemm.Routing VeriTile.Bench.MoeAGGroupGemm.Swizzle
open VeriTile.Bench.T04.Proofs.QuantFinalMemory

set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false

/-! ## Section 1: Pure K1/K2 phase algebra and cell-readback lemmas -/

theorem readCellInt_of_int (z : Int) :
    (MemCell.of .int z).readAs .int = some z := by
  simp [MemCell.of, MemCell.readAs]

theorem readCellNat_of_nat_cast (n : Nat) :
    (MemCell.of .int (n : Int)).readAs .int = some (n : Int) :=
  readCellInt_of_int (n : Int)

theorem readCellInt_cellInt (σ : DistState) (rank : Rank) (r : RegionName) (o : Nat) (z : Int)
    (h : σ.cell ⟨.global rank, r, o⟩ = MemCell.of .int z) :
    readCellInt σ rank r o = z := by
  simp [readCellInt, h]

theorem readCellNat_cellInt_nat (σ : DistState) (rank : Rank) (r : RegionName) (o : Nat) (n : Nat)
    (h : σ.cell ⟨.global rank, r, o⟩ = MemCell.of .int (n : Int)) :
    readCellNat σ rank r o = n := by
  unfold readCellNat
  rw [readCellInt_cellInt σ rank r o (n : Int) h]
  exact Int.toNat_natCast n

theorem readCellInt_eq_of_cell {σ₁ σ₂ : DistState} {rank : Rank} {r : RegionName} {o : Nat}
    (h : σ₁.cell ⟨.global rank, r, o⟩ = σ₂.cell ⟨.global rank, r, o⟩) :
    readCellInt σ₁ rank r o = readCellInt σ₂ rank r o := by
  simp [readCellInt, h]

theorem readCellNat_eq_of_cell {σ₁ σ₂ : DistState} {rank : Rank} {r : RegionName} {o : Nat}
    (h : σ₁.cell ⟨.global rank, r, o⟩ = σ₂.cell ⟨.global rank, r, o⟩) :
    readCellNat σ₁ rank r o = readCellNat σ₂ rank r o := by
  simp [readCellNat, readCellInt_eq_of_cell h]

theorem readCellNat_of_nat (n : Nat) :
    (MemCell.of .nat n).readAs .nat = some n := by
  simp [MemCell.of, MemCell.readAs]

/-- `runK1ScatterMap`'s first component is `sched.foldl (histStep cfg topkIds) initHist`. -/
theorem runK1ScatterMap_fst (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (padAcc : Nat → Nat) (rankAcc : Nat → Nat → Nat)
    (initHist : Hist) (sched : List (Fin cfg.M)) :
    (runK1ScatterMap cfg topkIds padAcc rankAcc initHist sched).1 =
      sched.foldl (histStep cfg topkIds) initHist := by
  suffices ∀ (acc : Hist × (Nat → Option Int)),
      (sched.foldl (k1ScatterMapStep cfg topkIds padAcc rankAcc) acc).1 =
        sched.foldl (histStep cfg topkIds) acc.1 from this (initHist, fun _ => none)
  induction sched with
  | nil => intro acc; rfl
  | cons t ts ih =>
    intro acc
    simp only [List.foldl_cons, k1ScatterMapStep, histStep]
    exact ih _

/-- `bisectRightLoop` depends only on `arr i` for `i < N`. -/
theorem bisectRightLoop_congr {arr₁ arr₂ : Nat → Nat} {v N : Nat}
    (h : ∀ i < N, arr₁ i = arr₂ i) :
    bisectRightLoop arr₁ v N = bisectRightLoop arr₂ v N := by
  induction N with
  | zero => rfl
  | succ k ih =>
    simp only [bisectRightLoop]
    rw [ih (fun i hi => h i (Nat.lt_succ_of_lt hi)), h k (Nat.lt_succ_self k)]

/-- `bisectRight` depends only on `arr i` for `i < N`. -/
theorem bisectRight_congr {arr₁ arr₂ : Nat → Nat} {v N : Nat}
    (h : ∀ i < N, arr₁ i = arr₂ i) :
    bisectRight arr₁ v N = bisectRight arr₂ v N := by
  simp only [bisectRight, bisectRightLoop_congr h]

/-- `bisectRight` always returns a value `≤ N`. -/
theorem bisectRight_le (arr : Nat → Nat) (v N : Nat) :
    bisectRight arr v N ≤ N := by
  have hloop : ∀ n, bisectRightLoop arr v n = -1 ∨
      ∃ k < n, bisectRightLoop arr v n = (k : Int) := by
    intro n
    induction n with
    | zero => exact Or.inl rfl
    | succ m ih =>
      unfold bisectRightLoop
      rcases ih with hneg | ⟨k, hk, heq⟩
      · rw [hneg]
        simp only [show ¬ ((-1 : Int) ≥ 0) by omega, ↓reduceIte]
        by_cases hgt : arr m > v
        · rw [if_pos hgt]; exact Or.inr ⟨m, Nat.lt_succ_self m, rfl⟩
        · rw [if_neg hgt]; exact Or.inl rfl
      · rw [heq, if_pos (Int.natCast_nonneg k)]
        exact Or.inr ⟨k, Nat.lt_succ_of_lt hk, rfl⟩
  unfold bisectRight
  rcases hloop N with hneg | ⟨k, hk, heq⟩
  · rw [hneg, if_pos rfl]
  · rw [heq, if_neg (by omega), Int.toNat_natCast]; exact Nat.le_of_lt hk

/-- `bisectRightWithOffset` depends only on `arr i` for `i < N`. -/
theorem bisectRightWithOffset_congr {arr₁ arr₂ : Nat → Nat} {v N : Nat}
    (h : ∀ i < N, arr₁ i = arr₂ i) :
    bisectRightWithOffset arr₁ v N = bisectRightWithOffset arr₂ v N := by
  unfold bisectRightWithOffset
  have hb := bisectRight_congr (v := v) h
  rw [hb]
  by_cases hz : bisectRight arr₂ v N = 0
  · simp [hz]
  · have hle := bisectRight_le arr₂ v N
    have hlt : bisectRight arr₂ v N - 1 < N := by omega
    simp [hz, h _ hlt]

/-- `getTileStage` depends only on `acc r` for `r < tpSize` when `rank < tpSize` and `0 < tpSize`. -/
theorem getTileStage_congr {tiledM rank tpSize localTpSize blockSizeM : Nat}
    {acc₁ acc₂ : Nat → Nat}
    (hposTP : 0 < tpSize) (hrank : rank < tpSize)
    (h : ∀ r < tpSize, acc₁ r = acc₂ r) :
    getTileStage tiledM rank tpSize localTpSize blockSizeM acc₁ =
      getTileStage tiledM rank tpSize localTpSize blockSizeM acc₂ := by
  unfold getTileStage
  have hlast : acc₁ (tpSize - 1) = acc₂ (tpSize - 1) := h _ (by omega)
  have hprev : (if rank = 0 then 0 else acc₁ (rank - 1)) =
      (if rank = 0 then 0 else acc₂ (rank - 1)) := by
    by_cases hz : rank = 0
    · simp [hz]
    · have h1 := h (rank - 1) (by omega); simp [hz, h1]
  have hb1 : ∀ v, bisectRight acc₁ v tpSize = bisectRight acc₂ v tpSize :=
    fun v => bisectRight_congr h
  dsimp only
  rw [hlast, hprev, hb1, hb1]

/-- `runStageHistPhase` agrees on two `(expertOf, stageOf)` pairs that agree on `activeLanes`,
when `initCnt₁` and `initCnt₂` agree on `(expertOf u, stageOf u)` for `u ∈ activeLanes` (and
every cell `(e, s)` we read). -/
theorem runStageHistPhase_congr {exp₁ exp₂ stg₁ stg₂ : Nat → Nat}
    {init₁ init₂ : StageHist} {lanes : List Nat}
    (hexp : ∀ u ∈ lanes, exp₁ u = exp₂ u)
    (hstg : ∀ u ∈ lanes, stg₁ u = stg₂ u)
    (hinit : init₁ = init₂) :
    runStageHistPhase exp₁ stg₁ init₁ lanes = runStageHistPhase exp₂ stg₂ init₂ lanes := by
  subst hinit
  suffices ∀ (acc : StageHist × (Nat → Nat)),
      lanes.foldl (stageHistStep exp₁ stg₁) acc = lanes.foldl (stageHistStep exp₂ stg₂) acc from
    this (init₁, fun _ => 0)
  induction lanes with
  | nil => intro acc; rfl
  | cons u us ih =>
    intro acc
    simp only [List.foldl_cons]
    have he : exp₁ u = exp₂ u := hexp u (by simp)
    have hs : stg₁ u = stg₂ u := hstg u (by simp)
    have hstep : stageHistStep exp₁ stg₁ acc u = stageHistStep exp₂ stg₂ acc u := by
      simp [stageHistStep, he, hs]
    rw [hstep]
    exact ih (fun v hv => hexp v (by simp [hv])) (fun v hv => hstg v (by simp [hv])) _

/-- `runK2ScatterMap` depends only on its four functions evaluated on `lanes`. -/
theorem runK2ScatterMap_congr {exp₁ exp₂ segS₁ segS₂ segE₁ segE₂ dst₁ dst₂ : Nat → Nat}
    {lanes : List Nat}
    (hexp : ∀ u ∈ lanes, exp₁ u = exp₂ u)
    (hsegS : ∀ u ∈ lanes, segS₁ u = segS₂ u)
    (hsegE : ∀ u ∈ lanes, segE₁ u = segE₂ u)
    (hdst : ∀ u ∈ lanes, dst₁ u = dst₂ u) :
    runK2ScatterMap exp₁ segS₁ segE₁ dst₁ lanes =
      runK2ScatterMap exp₂ segS₂ segE₂ dst₂ lanes := by
  suffices ∀ (acc : Nat → Option (Int × Int × Int × Int)),
      lanes.foldl (fun m u => fun p => if p = dst₁ u then some ((exp₁ u : Int), (u : Int), (segS₁ u : Int), (segE₁ u : Int)) else m p) acc =
      lanes.foldl (fun m u => fun p => if p = dst₂ u then some ((exp₂ u : Int), (u : Int), (segS₂ u : Int), (segE₂ u : Int)) else m p) acc from
    this (fun _ => none)
  induction lanes with
  | nil => intro acc; rfl
  | cons u us ih =>
    intro acc
    simp only [List.foldl_cons]
    have he := hexp u (by simp)
    have hss := hsegS u (by simp)
    have hse := hsegE u (by simp)
    have hd := hdst u (by simp)
    rw [he, hss, hse, hd]
    exact ih (fun v hv => hexp v (by simp [hv])) (fun v hv => hsegS v (by simp [hv]))
      (fun v hv => hsegE v (by simp [hv])) (fun v hv => hdst v (by simp [hv])) _

/-- Bounded `ntilesAccOf` equals `ntilesByExpertAccFrom` on `< cfg.numExperts`. -/
theorem ntilesByExpertAcc_bounded_eq (cfg : RoutingConfig) (h : Hist)
    {ntAcc : Nat → Nat} (hEq : ∀ e < cfg.numExperts, ntAcc e = ntilesByExpertAccFrom cfg h e)
    (u : Nat) :
    bisectRightWithOffset ntAcc u cfg.numExperts =
      bisectRightWithOffset (ntilesByExpertAccFrom cfg h) u cfg.numExperts :=
  bisectRightWithOffset_congr hEq

/-- Bounded `k2TileFuncs` agrees with `SwizzleKernel`'s functional definitions on every tile
`u < ntilesFrom cfg h`. -/
theorem k2TileFuncs_eq_functional (cfg : RoutingConfig) (B : StreamBuffers)
    (swizRank localTpSize : Nat) (rank : Rank) (σ : DistState) (h : Hist)
    (hswizRank : swizRank < cfg.tpSize)
    (hNtAcc : ∀ e < cfg.numExperts, ntilesAccOf cfg B rank σ e = ntilesByExpertAccFrom cfg h e)
    (hSwizAcc : ∀ e < cfg.numExperts, ∀ r < cfg.tpSize,
      swizRankAccOf cfg B rank σ e r = ntokensByExpertByRankAccFrom h e r)
    {u : Nat} (hu : u < ntilesFrom cfg h) :
    let tf := k2TileFuncs cfg B swizRank localTpSize rank σ
    let b := bisectRightWithOffset (ntilesByExpertAccFrom cfg h) u cfg.numExperts
    let st := getTileStage b.2.2 swizRank cfg.tpSize localTpSize cfg.tileSizeM
      (ntokensByExpertByRankAccFrom h b.1)
    b.1 < cfg.numExperts ∧
    tf.1 u = b.1 ∧ tf.2.1 u = b.2.1 ∧
    tf.2.2.1 u = st.1 ∧ tf.2.2.2.1 u = st.2.1 ∧ tf.2.2.2.2 u = st.2.2 := by
  dsimp only [k2TileFuncs]
  have hbis : bisectRightWithOffset (ntilesAccOf cfg B rank σ) u cfg.numExperts =
      bisectRightWithOffset (ntilesByExpertAccFrom cfg h) u cfg.numExperts :=
    bisectRightWithOffset_congr hNtAcc
  have hstart : ∀ i, ntilesByExpertAccFrom cfg h i =
      (fun k => ∑ e' ∈ Finset.range k, ntilesByExpertFrom cfg h e') (i + 1) := fun _ => rfl
  have hbp := bisectRightWithOffset_prefixSum
    (fun k => ∑ e' ∈ Finset.range k, ntilesByExpertFrom cfg h e')
    (ntilesByExpertAccFrom cfg h) cfg.numExperts u (by simp) hstart hu
  have he_lt : (bisectRightWithOffset (ntilesByExpertAccFrom cfg h) u cfg.numExperts).1 < cfg.numExperts := hbp.1
  have hst : getTileStage (bisectRightWithOffset (ntilesAccOf cfg B rank σ) u cfg.numExperts).2.2
      swizRank cfg.tpSize localTpSize cfg.tileSizeM
      (swizRankAccOf cfg B rank σ (bisectRightWithOffset (ntilesAccOf cfg B rank σ) u cfg.numExperts).1) =
      getTileStage (bisectRightWithOffset (ntilesByExpertAccFrom cfg h) u cfg.numExperts).2.2
      swizRank cfg.tpSize localTpSize cfg.tileSizeM
      (ntokensByExpertByRankAccFrom h (bisectRightWithOffset (ntilesByExpertAccFrom cfg h) u cfg.numExperts).1) := by
    rw [hbis]
    exact getTileStage_congr cfg.posTp hswizRank (hSwizAcc _ he_lt)
  refine ⟨he_lt, congrArg Prod.fst hbis, congrArg (fun p => p.2.1) hbis,
    congrArg Prod.fst hst, congrArg (fun p => p.2.1) hst, congrArg (fun p => p.2.2) hst⟩

/-- For every tile `u < ntilesFrom cfg h`, the stage returned by `getTileStage` is `< cfg.tpSize`. -/
theorem stage_lt_tpSize (cfg : RoutingConfig) (h : Hist)
    (swizRank localTpSize : Nat)
    (hswizRank : swizRank < cfg.tpSize) (hposL : 0 < localTpSize) (hdvd : localTpSize ∣ cfg.tpSize)
    {u : Nat} (hu : u < ntilesFrom cfg h) :
    let b := bisectRightWithOffset (ntilesByExpertAccFrom cfg h) u cfg.numExperts
    (getTileStage b.2.2 swizRank cfg.tpSize localTpSize cfg.tileSizeM
      (ntokensByExpertByRankAccFrom h b.1)).1 < cfg.tpSize := by
  dsimp only
  have hbp := bisectRightWithOffset_prefixSum
    (fun k => ∑ e' ∈ Finset.range k, ntilesByExpertFrom cfg h e')
    (ntilesByExpertAccFrom cfg h) cfg.numExperts u (by simp) (fun _ => rfl) hu
  set b := bisectRightWithOffset (ntilesByExpertAccFrom cfg h) u cfg.numExperts
  have ht_lt : b.2.2 < ntilesByExpertFrom cfg h b.1 := by
    have h1 := hbp.2.2.1
    have h2 := hbp.2.2.2.1
    have h3 := hbp.2.2.2.2
    have hsum : ∑ e' ∈ Finset.range (b.1 + 1), ntilesByExpertFrom cfg h e' =
        (∑ e' ∈ Finset.range b.1, ntilesByExpertFrom cfg h e') + ntilesByExpertFrom cfg h b.1 :=
      Finset.sum_range_succ _ _
    dsimp only at h1 h2 h3
    omega
  have hgt := getTileStage_bounds b.2.2 swizRank cfg.tpSize localTpSize cfg.tileSizeM
    (fun k => ∑ r ∈ Finset.range k, h r b.1)
    (ntokensByExpertByRankAccFrom h b.1)
    hposL hdvd hswizRank cfg.posTile (by simp) (fun _ => rfl) ht_lt
  exact hgt.1

/-- Regions that `routingConsumerLaunch` may modify on `.global rank` (excluding untouched
`a`, `b`, `topk`, and all other regions/ranks). -/
def WritableRegion (B : StreamBuffers) (r : RegionName) : Prop :=
  r = B.hist ∨ r = B.padAcc ∨ r = B.rankAcc ∨ r = B.mpad ∨ r = B.sorted ∨
  r = B.swizRankAcc ∨ r = B.ntilesAcc ∨ r = B.ntilesTmp ∨ r = B.stageHist ∨
  r = B.offInStage ∨ r = B.stageAcc ∨ r = B.experts ∨ r = B.tiled ∨ r = B.segS ∨
  r = B.segE ∨ r = B.ntiles ∨ r = B.c ∨ r = B.stream1 ∨ r = B.stream2

/-- Indexed view of `B.allRegions` where every index `0..21` reduces definitionally to its field. -/
abbrev StreamBuffers.atIdx (B : StreamBuffers) (i : Nat) : RegionName :=
  match i with
  | 0 => B.a | 1 => B.b | 2 => B.c | 3 => B.sorted | 4 => B.experts | 5 => B.tiled | 6 => B.ntiles
  | 7 => B.topk | 8 => B.hist | 9 => B.padAcc | 10 => B.rankAcc | 11 => B.mpad
  | 12 => B.swizRankAcc | 13 => B.ntilesAcc | 14 => B.ntilesTmp | 15 => B.stageHist
  | 16 => B.offInStage | 17 => B.stageAcc | 18 => B.segS | 19 => B.segE
  | 20 => B.stream1 | 21 => B.stream2 | _ => B.a

theorem StreamBuffers.atIdx_eq_getElem (B : StreamBuffers) {i : Nat} (hi : i < 22) :
    B.atIdx i = B.allRegions[i]'(by simp [StreamBuffers.allRegions]; exact hi) := by
  interval_cases i <;> rfl

/-- Extract any pairwise inequality between two `StreamBuffers` regions by index in `0..21`. -/
theorem StreamBuffers.Valid.ne_of_idx {B : StreamBuffers} (hB : B.Valid)
    (i j : Nat) (hi : i < 22 := by decide) (hj : j < 22 := by decide) (hne : i ≠ j := by decide) :
    B.atIdx i ≠ B.atIdx j := by
  rw [B.atIdx_eq_getElem hi, B.atIdx_eq_getElem hj]
  intro heq
  exact hne ((List.Nodup.getElem_inj_iff hB.nodup).mp heq)

theorem streamBuffers_nonwritable {B : StreamBuffers} (hB : B.Valid) :
    ¬ WritableRegion B B.a ∧ ¬ WritableRegion B B.b ∧ ¬ WritableRegion B B.topk := by
  refine ⟨?_, ?_, ?_⟩
  · rintro (h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h)
    · exact hB.ne_of_idx 0 8 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 0 9 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 0 10 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 0 11 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 0 3 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 0 12 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 0 13 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 0 14 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 0 15 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 0 16 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 0 17 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 0 4 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 0 5 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 0 18 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 0 19 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 0 6 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 0 2 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 0 20 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 0 21 (by decide) (by decide) (by decide) h
  · rintro (h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h)
    · exact hB.ne_of_idx 1 8 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 1 9 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 1 10 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 1 11 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 1 3 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 1 12 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 1 13 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 1 14 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 1 15 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 1 16 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 1 17 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 1 4 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 1 5 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 1 18 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 1 19 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 1 6 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 1 2 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 1 20 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 1 21 (by decide) (by decide) (by decide) h
  · rintro (h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h)
    · exact hB.ne_of_idx 7 8 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 7 9 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 7 10 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 7 11 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 7 3 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 7 12 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 7 13 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 7 14 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 7 15 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 7 16 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 7 17 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 7 4 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 7 5 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 7 18 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 7 19 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 7 6 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 7 2 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 7 20 (by decide) (by decide) (by decide) h
    · exact hB.ne_of_idx 7 21 (by decide) (by decide) (by decide) h

/-! ## Section 2: History & Memory Invariant (`StreamInvAt`) -/

/-- Exact history positions of the key routing, barrier, stream-sync, and consumer occurrences. -/
structure HistIdx (gridSize : Nat) where
  k1Seg : Fin 5 → Nat
  k1Arr : Fin 2 → Fin 4 → Nat
  k1Wait : Fin 2 → Fin 4 → Nat
  k1Rel : Fin 2 → Nat
  k2Acq : Fin 2 → Nat
  k2Seg : Fin 5 → Nat
  k2Arr : Fin 2 → Fin 4 → Nat
  k2Wait : Fin 2 → Fin 4 → Nat
  k2Rel : Fin 2 → Nat
  consAcq : (p : Nat) → p < gridSize → Nat
  consSeg : (p : Nat) → p < gridSize → Nat

/-- Which thread of a 2-thread routing CTA owns phase `ph : Fin 5` (alternating 0, 1, 0, 1, 0). -/
def phaseThread (ph : Nat) : Fin 2 :=
  if ph % 2 = 0 then 0 else 1

/-- Consumer read set `R_cons` for a given rank and buffer layout. -/
def consReadSet (B : StreamBuffers) (rank : Rank) : Set Addr :=
  {y | y.space = .global rank ∧ Inputs B.a B.b B.sorted B.experts B.tiled B.ntiles y.region}

/-- Consumer CTA `p`'s write set `W_cons p` given the post-routing functional tables `res`. -/
def consWriteSet (cfg : RoutingConfig) (B : StreamBuffers) (BN G N scm scn : Nat)
    (rank : Rank) (res : (Nat → Int) × SwizzleOutputs) (p : Nat) : Set Addr :=
  {y | y.space = .global rank ∧ y.region = B.c ∧
    Stores cfg.M cfg.tileSizeM BN N scm scn res.2.ntiles res.2.tiledM res.1
      (swizzle cfg.numBlockM ((N + BN - 1) / BN) G p).1
      (swizzle cfg.numBlockM ((N + BN - 1) / BN) G p).2 y.offset}

/-- Full state + memory + history invariant of `routingConsumerLaunch` starting from `σ₀`. -/
structure StreamInvAt
    (cfg : RoutingConfig) (K bk : Nat) (posBk : 0 < bk) (B : StreamBuffers)
    (BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2 : Nat)
    (rank : Rank) (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (σ₀ : DistState)
    (schedHist schedScatter : List (Fin cfg.M))
    (schedSwiz : List (Fin (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀)
        (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1)))
    (x : RankTensor cfg.tpSize (Fin cfg.rows × Fin K)) (r : Fin cfg.tpSize)
    (f : Config StreamPC)
    (st : PCStages (cfg.numBlockM * ((N + BN - 1) / BN)))
    (hi : HistIdx (cfg.numBlockM * ((N + BN - 1) / BN))) : Prop where
  pcInv : PCInvAt B rank (cfg.numBlockM * ((N + BN - 1) / BN))
    (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w) f st
  -- Stream word counters and inter-kernel ordering
  sw1_val : (f.mem.cell (streamWord1 B rank)).readAs .nat =
    some ((if 18 ≤ st.s1 0 then 1 else 0) + (if 18 ≤ st.s1 1 then 1 else 0))
  sw2_val : (f.mem.cell (streamWord2 B rank)).readAs .nat =
    some ((if 20 ≤ st.s2 0 then 1 else 0) + (if 20 ≤ st.s2 1 then 1 else 0))
  k2_after_k1 : ∀ i : Fin 2, 2 ≤ st.s2 i → ∀ j : Fin 2, 18 ≤ st.s1 j
  cons_after_k2 : ∀ p (hp : p < cfg.numBlockM * ((N + BN - 1) / BN)),
    2 ≤ st.sc p hp → ∀ j : Fin 2, 20 ≤ st.s2 j
  -- Frame: untouched addresses & consumer local views
  frame_nonwritable : ∀ y : Addr,
    (y.space ≠ .global rank ∨ ¬ WritableRegion B y.region) → f.mem.cell y = σ₀.cell y
  frame_c_other : ∀ y : Addr, y.space = .global rank → y.region = B.c →
    (∀ p, p < cfg.numBlockM * ((N + BN - 1) / BN) →
      y ∉ consWriteSet cfg B BN G N scm scn rank
        (runRoutingAndSwizzle cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted)
          (staleSwizOf σ₀ rank B) swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwiz) p) →
    f.mem.cell y = σ₀.cell y
  c_written : ∀ p (hp : p < cfg.numBlockM * ((N + BN - 1) / BN)),
    ∀ y ∈ consWriteSet cfg B BN G N scm scn rank
      (runRoutingAndSwizzle cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted)
        (staleSwizOf σ₀ rank B) swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwiz) p,
      if 3 ≤ st.sc p hp then
        f.mem.cell y = expectedCell (cfg.toShape K bk posBk) x r
          (wOf (σ₀.view (gridAgent rank 0)) B.b sbe sbk sbn) (topkOf cfg B rank σ₀) N scm scn y
      else f.mem.cell y = σ₀.cell y
  cons_local : ∀ p (hp : p < cfg.numBlockM * ((N + BN - 1) / BN)),
    st.sc p hp ≤ 2 → DistState.SameLocal (gridAgent rank p) σ₀ f.mem
  -- K1 memory progression
  hist_after_p1 : 1 ≤ st.s1 0 → st.s1 1 ≤ 4 → histOf cfg B rank f.mem = fun _ _ => 0
  hist_after_p2 : 5 ≤ st.s1 1 → st.s1 1 ≤ 12 →
    histOf cfg B rank f.mem =
      (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted)
        schedHist schedScatter).1
  hist_after_p4 : 13 ≤ st.s1 1 → st.s1 0 ≤ 16 → histOf cfg B rank f.mem = fun _ _ => 0
  hist_after_p5 : 17 ≤ st.s1 0 →
    histOf cfg B rank f.mem =
      (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted)
        schedHist schedScatter).1
  padAcc_after_p3 : 9 ≤ st.s1 0 →
    ∀ e < cfg.numExperts, padAccOf cfg B rank f.mem e = ntokensPadByExpertAccFrom cfg
      (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted)
        schedHist schedScatter).1 e
  rankAcc_after_p3 : 9 ≤ st.s1 0 →
    ∀ e < cfg.numExperts, ∀ r' < cfg.tpSize,
      rankAccOf cfg B rank f.mem e r' = ntokensByExpertByRankAccFrom
        (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted)
          schedHist schedScatter).1 e r'
  mpad_after_p3 : 9 ≤ st.s1 0 →
    readCellNat f.mem rank B.mpad 0 = mPadFrom cfg
      (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted)
        schedHist schedScatter).1
  sorted_before_p4 : st.s1 1 ≤ 12 →
    readCellInt f.mem rank B.sorted = readCellInt σ₀ rank B.sorted
  sorted_after_p4 : 13 ≤ st.s1 1 → st.s1 0 ≤ 16 →
    readCellInt f.mem rank B.sorted =
      fun o =>
        if o < mPadFrom cfg
          (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted)
            schedHist schedScatter).1
        then padSentinel else readCellInt σ₀ rank B.sorted o
  sorted_after_p5 : 17 ≤ st.s1 0 →
    readCellInt f.mem rank B.sorted =
      (runRoutingAndSwizzle cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted)
        (staleSwizOf σ₀ rank B) swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwiz).1
  -- K2 memory progression
  swizRankAcc_after_p1 : 3 ≤ st.s2 0 →
    ∀ e < cfg.numExperts, ∀ r' < cfg.tpSize,
      swizRankAccOf cfg B rank f.mem e r' =
        ntokensByExpertByRankAccFrom
          (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted)
            schedHist schedScatter).1 e r'
  ntilesAcc_after_p1 : 3 ≤ st.s2 0 →
    ∀ e < cfg.numExperts,
      ntilesAccOf cfg B rank f.mem e =
        ntilesByExpertAccFrom cfg
          (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted)
            schedHist schedScatter).1 e
  ntilesTmp_after_p1 : 3 ≤ st.s2 0 →
    readCellNat f.mem rank B.ntilesTmp 0 =
      ntilesFrom cfg
        (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted)
          schedHist schedScatter).1
  stageHist_after_p2 : 7 ≤ st.s2 1 → st.s2 0 ≤ 10 →
    stageHistOf cfg B rank f.mem = fun _ _ => 0
  stageHist_after_p3 : 11 ≤ st.s2 0 →
    ∀ e < cfg.numExperts, ∀ s < cfg.tpSize,
      stageHistOf cfg B rank f.mem e s =
        (let h := (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted)
            schedHist schedScatter).1
         let accTiles := ntilesByExpertAccFrom cfg h
         let accRank := ntokensByExpertByRankAccFrom h
         let bOf := fun u => bisectRightWithOffset accTiles u cfg.numExperts
         let expOf := fun u => (bOf u).1
         let stgOf := fun u =>
           (getTileStage (bOf u).2.2 swizRank cfg.tpSize localTpSize cfg.tileSizeM (accRank (expOf u))).1
         let active := (schedSwiz.map Fin.val).filter (fun u => decide (u < ntilesNextPow2))
         (runStageHistPhase expOf stgOf (fun _ _ => 0) active).1 e s)
  offInStage_after_p3 : 11 ≤ st.s2 0 →
    ∀ u < ntilesFrom cfg
      (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted)
        schedHist schedScatter).1,
      readCellNat f.mem rank B.offInStage u =
        (let h := (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted)
            schedHist schedScatter).1
         let accTiles := ntilesByExpertAccFrom cfg h
         let accRank := ntokensByExpertByRankAccFrom h
         let bOf := fun u => bisectRightWithOffset accTiles u cfg.numExperts
         let expOf := fun u => (bOf u).1
         let stgOf := fun u =>
           (getTileStage (bOf u).2.2 swizRank cfg.tpSize localTpSize cfg.tileSizeM (accRank (expOf u))).1
         let active := (schedSwiz.map Fin.val).filter (fun u => decide (u < ntilesNextPow2))
         (runStageHistPhase expOf stgOf (fun _ _ => 0) active).2 u)
  stageAcc_after_p4 : 15 ≤ st.s2 1 →
    ∀ e < cfg.numExperts, ∀ s < cfg.tpSize,
      stageAccOf cfg B rank f.mem e s =
        (let h := (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted)
            schedHist schedScatter).1
         let accTiles := ntilesByExpertAccFrom cfg h
         let accRank := ntokensByExpertByRankAccFrom h
         let bOf := fun u => bisectRightWithOffset accTiles u cfg.numExperts
         let expOf := fun u => (bOf u).1
         let stgOf := fun u =>
           (getTileStage (bOf u).2.2 swizRank cfg.tpSize localTpSize cfg.tileSizeM (accRank (expOf u))).1
         let active := (schedSwiz.map Fin.val).filter (fun u => decide (u < ntilesNextPow2))
         ntilesByExpertByStageAccFrom (runStageHistPhase expOf stgOf (fun _ _ => 0) active).1 e s)
  swiz_before_p5 : st.s2 0 ≤ 18 →
    staleSwizOf f.mem rank B = staleSwizOf σ₀ rank B
  swiz_after_p5 : 19 ≤ st.s2 0 →
    let res := runRoutingAndSwizzle cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted)
      (staleSwizOf σ₀ rank B) swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwiz
    readCellInt f.mem rank B.experts = res.2.expertIds ∧
    readCellInt f.mem rank B.tiled = res.2.tiledM ∧
    readCellInt f.mem rank B.segS = res.2.segmentStart ∧
    readCellInt f.mem rank B.segE = res.2.segmentEnd ∧
    readCellInt f.mem rank B.ntiles 0 = (res.2.ntiles : Int)
  -- History invariants for RoundEdge + B3(b) sourceCompletion + DRF
  onlyAdds1 : ∀ oc ∈ f.history, oc.onlyAddsTo (.word (streamWord1 B rank))
  onlyAdds2 : ∀ oc ∈ f.history, oc.onlyAddsTo (.word (streamWord2 B rank))
  k1BarBumps : ∀ b : Fin 4, ∀ oc ∈ f.history, ∀ ae ∈ oc.event?, ∀ bp ∈ ae.2.bump?,
    bp.counter = .phase (k1Cta rank (cfg.numBlockM * ((N + BN - 1) / BN))) b.val →
    ae.1 ∈ k1Roster rank (cfg.numBlockM * ((N + BN - 1) / BN)) ∧
    ae.2 = .bump ⟨.phase (k1Cta rank (cfg.numBlockM * ((N + BN - 1) / BN))) b.val, .add, 1, .atomic .cta .release⟩
  k2BarBumps : ∀ b : Fin 4, ∀ oc ∈ f.history, ∀ ae ∈ oc.event?, ∀ bp ∈ ae.2.bump?,
    bp.counter = .phase (k2Cta rank (cfg.numBlockM * ((N + BN - 1) / BN))) b.val →
    ae.1 ∈ k2Roster rank (cfg.numBlockM * ((N + BN - 1) / BN)) ∧
    ae.2 = .bump ⟨.phase (k2Cta rank (cfg.numBlockM * ((N + BN - 1) / BN))) b.val, .add, 1, .atomic .cta .release⟩
  k1Seg_at : ∀ ph : Fin 5, 4 * ph.val + 1 ≤ st.s1 (phaseThread ph.val) →
    hi.k1Seg ph < f.history.length ∧
    ∃ R W, f.history[hi.k1Seg ph]? =
      some (.segment (k1Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) (phaseThread ph.val)) R W)
  k1Arr_at : ∀ (i : Fin 2) (b : Fin 4), 4 * b.val + 2 ≤ st.s1 i →
    hi.k1Arr i b < f.history.length ∧
    f.history[hi.k1Arr i b]? =
      some (.issued (k1Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) i)
        (barArrive (k1Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) i)
          (k1Cta rank (cfg.numBlockM * ((N + BN - 1) / BN))) b.val))
  k1Wait_at : ∀ (i : Fin 2) (b : Fin 4), 4 * b.val + 4 ≤ st.s1 i →
    hi.k1Wait i b < f.history.length ∧
    f.history[hi.k1Wait i b]? =
      some (.issued (k1Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) i)
        (barWait (k1Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) i)
          (k1Cta rank (cfg.numBlockM * ((N + BN - 1) / BN))) b.val)) ∧
    ∀ j : Fin 2, hi.k1Arr j b < hi.k1Wait i b
  k1Rel_at : ∀ i : Fin 2, 18 ≤ st.s1 i →
    hi.k1Rel i < f.history.length ∧
    f.history[hi.k1Rel i]? =
      some (.issued (k1Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) i)
        (streamRel (book1 B rank (cfg.numBlockM * ((N + BN - 1) / BN)))
          (k1Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) i)))
  k2Acq_at : ∀ i : Fin 2, 2 ≤ st.s2 i →
    hi.k2Acq i < f.history.length ∧
    f.history[hi.k2Acq i]? =
      some (.issued (k2Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) i)
        (streamAcq (book1 B rank (cfg.numBlockM * ((N + BN - 1) / BN)))
          (k2Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) i))) ∧
    ∀ j : Fin 2, hi.k1Rel j < hi.k2Acq i
  k2Seg_at : ∀ ph : Fin 5, 4 * ph.val + 3 ≤ st.s2 (phaseThread ph.val) →
    hi.k2Seg ph < f.history.length ∧
    ∃ R W, f.history[hi.k2Seg ph]? =
      some (.segment (k2Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) (phaseThread ph.val)) R W)
  k2Arr_at : ∀ (i : Fin 2) (b : Fin 4), 4 * b.val + 4 ≤ st.s2 i →
    hi.k2Arr i b < f.history.length ∧
    f.history[hi.k2Arr i b]? =
      some (.issued (k2Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) i)
        (barArrive (k2Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) i)
          (k2Cta rank (cfg.numBlockM * ((N + BN - 1) / BN))) b.val))
  k2Wait_at : ∀ (i : Fin 2) (b : Fin 4), 4 * b.val + 6 ≤ st.s2 i →
    hi.k2Wait i b < f.history.length ∧
    f.history[hi.k2Wait i b]? =
      some (.issued (k2Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) i)
        (barWait (k2Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) i)
          (k2Cta rank (cfg.numBlockM * ((N + BN - 1) / BN))) b.val)) ∧
    ∀ j : Fin 2, hi.k2Arr j b < hi.k2Wait i b
  k2Rel_at : ∀ i : Fin 2, 20 ≤ st.s2 i →
    hi.k2Rel i < f.history.length ∧
    f.history[hi.k2Rel i]? =
      some (.issued (k2Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) i)
        (streamRel (book2 B rank (cfg.numBlockM * ((N + BN - 1) / BN)))
          (k2Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) i)))
  consAcq_at : ∀ p (hp : p < cfg.numBlockM * ((N + BN - 1) / BN)), 2 ≤ st.sc p hp →
    hi.consAcq p hp < f.history.length ∧
    f.history[hi.consAcq p hp]? =
      some (.issued (gridAgent rank p)
        (streamAcq (book2 B rank (cfg.numBlockM * ((N + BN - 1) / BN))) (gridAgent rank p))) ∧
    ∀ j : Fin 2, hi.k2Rel j < hi.consAcq p hp
  consSeg_at : ∀ p (hp : p < cfg.numBlockM * ((N + BN - 1) / BN)), 3 ≤ st.sc p hp →
    hi.consSeg p hp < f.history.length ∧
    ∃ R W, f.history[hi.consSeg p hp]? = some (.segment (gridAgent rank p) R W)
  -- Intra-thread PO links
  k1_seg_lt_arr : ∀ b : Fin 4, 4 * b.val + 2 ≤ st.s1 (phaseThread b.val) →
    hi.k1Seg ⟨b.val, by omega⟩ < hi.k1Arr (phaseThread b.val) b
  k1_wait_lt_seg : ∀ b : Fin 4, 4 * b.val + 5 ≤ st.s1 (phaseThread (b.val + 1)) →
    hi.k1Wait (phaseThread (b.val + 1)) b < hi.k1Seg ⟨b.val + 1, by omega⟩
  k1_seg5_lt_rel0 : 18 ≤ st.s1 0 → hi.k1Seg ⟨4, by decide⟩ < hi.k1Rel 0
  k1_wait3_lt_rel1 : 18 ≤ st.s1 1 → hi.k1Wait 1 ⟨3, by decide⟩ < hi.k1Rel 1
  k2_acq0_lt_seg0 : 3 ≤ st.s2 0 → hi.k2Acq 0 < hi.k2Seg ⟨0, by decide⟩
  k2_seg_lt_arr : ∀ b : Fin 4, 4 * b.val + 4 ≤ st.s2 (phaseThread b.val) →
    hi.k2Seg ⟨b.val, by omega⟩ < hi.k2Arr (phaseThread b.val) b
  k2_wait_lt_seg : ∀ b : Fin 4, 4 * b.val + 7 ≤ st.s2 (phaseThread (b.val + 1)) →
    hi.k2Wait (phaseThread (b.val + 1)) b < hi.k2Seg ⟨b.val + 1, by omega⟩
  k2_seg5_lt_rel0 : 20 ≤ st.s2 0 → hi.k2Seg ⟨4, by decide⟩ < hi.k2Rel 0
  k2_wait3_lt_rel1 : 20 ≤ st.s2 1 → hi.k2Wait 1 ⟨3, by decide⟩ < hi.k2Rel 1
  cons_acq_lt_seg : ∀ p (hp : p < cfg.numBlockM * ((N + BN - 1) / BN)), 3 ≤ st.sc p hp →
    hi.consAcq p hp < hi.consSeg p hp
  -- Uniqueness of barrier arrivals (for RoundEdge)
  k1Arr_uniq : ∀ (i : Fin 2) (b : Fin 4) (idx : Nat) (oc : Occurrence),
    idx < f.history.length → f.history[idx]? = some oc →
    oc.event? = some (k1Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) i,
      (barArrive (k1Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) i)
        (k1Cta rank (cfg.numBlockM * ((N + BN - 1) / BN))) b.val).event) →
    4 * b.val + 2 ≤ st.s1 i ∧ idx = hi.k1Arr i b
  k2Arr_uniq : ∀ (i : Fin 2) (b : Fin 4) (idx : Nat) (oc : Occurrence),
    idx < f.history.length → f.history[idx]? = some oc →
    oc.event? = some (k2Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) i,
      (barArrive (k2Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) i)
        (k2Cta rank (cfg.numBlockM * ((N + BN - 1) / BN))) b.val).event) →
    4 * b.val + 4 ≤ st.s2 i ∧ idx = hi.k2Arr i b
  -- Classification of every memory-accessing occurrence in `f.history`
  access_class : ∀ idx oc p k m,
    idx < f.history.length → f.history[idx]? = some oc → oc.access p k m →
    ((p = streamWord1 B rank ∨ p = streamWord2 B rank) ∧ oc.owner.rankOf = rank ∧
      ∃ o, m = .atomic .gpu o) ∨
    (p.region ≠ B.stream1 ∧ p.region ≠ B.stream2 ∧
      ((∃ ph : Fin 5, 4 * ph.val + 1 ≤ st.s1 (phaseThread ph.val) ∧ idx = hi.k1Seg ph) ∨
       (∃ ph : Fin 5, 4 * ph.val + 3 ≤ st.s2 (phaseThread ph.val) ∧ idx = hi.k2Seg ph) ∨
       (∃ (q : Nat) (hq : q < cfg.numBlockM * ((N + BN - 1) / BN)), 3 ≤ st.sc q hq ∧ idx = hi.consSeg q hq ∧
         ((k.writes = Bool.false ∧ p ∈ consReadSet B rank) ∨
          (k.writes = Bool.true ∧ p ∈ consWriteSet cfg B BN G N scm scn rank
            (runRoutingAndSwizzle cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted)
              (staleSwizOf σ₀ rank B) swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwiz) q)))))

/-! ### Section 2b: Per-phase memory effect lemmas and `streamInv_init` / `streamInv_step` / `streamInv_run` -/

/-- `StreamInvAt` depends on `res = runRoutingAndSwizzle ...`; extract `hgrid` / `RoutingTables`
at any state after K2 Phase 5. -/
theorem streamInv_discharges_routingTables
    {cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      rank symm reach w σ₀ schedHist schedScatter schedSwiz x r f st hi}
    (hB : B.Valid)
    (hvalid : ValidTopkIds cfg (topkOf cfg B rank σ₀))
    (hswizRank : swizRank < cfg.tpSize)
    (hposL : 0 < localTpSize) (hdvd : localTpSize ∣ cfg.tpSize)
    (hpow2 : ntilesPad cfg (topkOf cfg B rank σ₀) ≤ ntilesNextPow2)
    (hHist : IsAtomicSchedule cfg.M schedHist)
    (hScatter : IsAtomicSchedule cfg.M schedScatter)
    (hSwiz : IsAtomicSchedule (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀)
        (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1) schedSwiz)
    (hinv : StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r f st hi)
    (hdone2 : 19 ≤ st.s2 0) (hdone1 : 17 ≤ st.s1 0) :
    let res := runRoutingAndSwizzle cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted)
      (staleSwizOf σ₀ rank B) swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwiz
    (∀ p, tbl (f.mem.view (gridAgent rank p)) B.sorted = res.1) ∧
    (∀ p, tbl (f.mem.view (gridAgent rank p)) B.tiled = res.2.tiledM) ∧
    (∀ p, tbl (f.mem.view (gridAgent rank p)) B.experts = res.2.expertIds) ∧
    (∀ p, tbl (f.mem.view (gridAgent rank p)) B.ntiles 0 = (res.2.ntiles : Int)) ∧
    RoutingTables (cfg.toShape K bk posBk).M cfg.tileSizeM res.2.ntiles cfg.numBlockM
      res.2.tiledM res.1 res.2.expertIds (topkOf cfg B rank σ₀) := by
  have hplain := hB.plain
  have hps : PlainRegion B.sorted := hplain B.sorted (by simp [StreamBuffers.allRegions])
  have hpt : PlainRegion B.tiled := hplain B.tiled (by simp [StreamBuffers.allRegions])
  have hpe : PlainRegion B.experts := hplain B.experts (by simp [StreamBuffers.allRegions])
  have hpn : PlainRegion B.ntiles := hplain B.ntiles (by simp [StreamBuffers.allRegions])
  have hs := hinv.sorted_after_p5 hdone1
  have hsw := hinv.swiz_after_p5 hdone2
  obtain ⟨-, hrt⟩ := routing_swizzle_discharges_routingTables cfg (topkOf cfg B rank σ₀)
    (readCellInt σ₀ rank B.sorted) (staleSwizOf σ₀ rank B) swizRank localTpSize ntilesNextPow2
    schedHist schedScatter schedSwiz hvalid hswizRank hposL hdvd hpow2 hHist hScatter hSwiz
  refine ⟨fun p => ?_, fun p => ?_, fun p => ?_, fun p => ?_, hrt⟩
  · funext o; rw [tbl_eq_readCellInt f.mem rank p hps o]; exact congrFun hs o
  · funext o; rw [tbl_eq_readCellInt f.mem rank p hpt o]; exact congrFun hsw.2.1 o
  · funext o; rw [tbl_eq_readCellInt f.mem rank p hpe o]; exact congrFun hsw.1 o
  · rw [tbl_eq_readCellInt f.mem rank p hpn 0]; exact hsw.2.2.2.2

/-- Untouched regions `a` and `b` keep their initial values across any state satisfying `StreamInvAt`. -/
theorem streamInv_buf_w_eq
    {cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      rank symm reach w σ₀ schedHist schedScatter schedSwiz x r f st hi}
    (hB : B.Valid)
    (hinv : StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r f st hi) (p : Nat) :
    bufOf (f.mem.view (gridAgent rank p)) B.a sam sak =
      bufOf (σ₀.view (gridAgent rank 0)) B.a sam sak ∧
    wOf (f.mem.view (gridAgent rank p)) B.b sbe sbk sbn =
      wOf (σ₀.view (gridAgent rank 0)) B.b sbe sbk sbn := by
  have hnw := streamBuffers_nonwritable hB
  have hpa : PlainRegion B.a := hB.plain B.a (by simp [StreamBuffers.allRegions])
  have hpb : PlainRegion B.b := hB.plain B.b (by simp [StreamBuffers.allRegions])
  refine ⟨bufOf_region ?_ sam sak, wOf_region ?_ sbe sbk sbn⟩
  · funext o
    rw [view_mem_plain f.mem rank p hpa o, view_mem_plain σ₀ rank 0 hpa o]
    exact hinv.frame_nonwritable ⟨.global rank, B.a, o⟩ (Or.inr hnw.1)
  · funext o
    rw [view_mem_plain f.mem rank p hpb o, view_mem_plain σ₀ rank 0 hpb o]
    exact hinv.frame_nonwritable ⟨.global rank, B.b, o⟩ (Or.inr hnw.2.1)

/-- `topkOf` is unchanged across any state satisfying `StreamInvAt`. -/
theorem streamInv_topk_eq
    {cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      rank symm reach w σ₀ schedHist schedScatter schedSwiz x r f st hi}
    (hB : B.Valid)
    (hinv : StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r f st hi) :
    topkOf cfg B rank f.mem = topkOf cfg B rank σ₀ := by
  have hnw := streamBuffers_nonwritable hB
  funext t
  unfold topkOf
  split_ifs with ht
  · exact readCellNat_eq_of_cell (hinv.frame_nonwritable ⟨.global rank, B.topk, t⟩ (Or.inr hnw.2.2))
  · rfl

/-- Helper: `Occurrence.access` on `.segment a R W` gives `p ∈ R` (for read) or `p ∈ W` (for write). -/
theorem segment_access_iff {a : Agent} {R W : Set Addr} {p : Addr} {k : AccessKind} {m : Mode} :
    (Occurrence.segment a R W).access p k m ↔
      m = .plain ∧ ((k = .load ∧ p ∈ R) ∨ (k = .store ∧ p ∈ W)) := by
  cases k <;> cases m <;> simp [Occurrence.access]

/-- Helper: `noopSeg` produces no accesses. -/
theorem noopSeg_no_access {a : Agent} {p : Addr} {k : AccessKind} {m : Mode} :
    ¬ (Occurrence.segment a ∅ ∅).access p k m := by
  cases k <;> cases m <;> simp [Occurrence.access]

/-- Helper: `barArrive` / `barWait` produce no memory accesses (phase counter has no address). -/
theorem barArrive_no_access {a : Agent} {c : Cta} {idx : Nat} {p : Addr} {k : AccessKind} {m : Mode} :
    ¬ (Occurrence.issued a (barArrive a c idx)).access p k m := by
  simp [Occurrence.access, barArrive, Event.accesses, Bump.accesses]

theorem barWait_no_access {a : Agent} {c : Cta} {idx : Nat} {p : Addr} {k : AccessKind} {m : Mode} :
    ¬ (Occurrence.issued a (barWait a c idx)).access p k m := by
  simp [Occurrence.access, barWait, Event.accesses]

/-- Helper: `streamRel` / `streamAcq` access ONLY their bookkeeping word with `.atomic .gpu`. -/
theorem streamRel_access {b : Bookkeeping} {a : Agent} {p : Addr} {k : AccessKind} {m : Mode}
    (h : (Occurrence.issued a (streamRel b a)).access p k m) :
    p = b.word ∧ m = .atomic .gpu .release := by
  simp only [Occurrence.access, streamRel, Bookkeeping.release, Event.accesses, Bump.accesses,
    List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at h
  exact ⟨h.2.1, h.2.2⟩

theorem streamAcq_access {b : Bookkeeping} {a : Agent} {p : Addr} {k : AccessKind} {m : Mode}
    (h : (Occurrence.issued a (streamAcq b a)).access p k m) :
    p = b.word ∧ m = .atomic .gpu .acquire := by
  simp only [Occurrence.access, streamAcq, Bookkeeping.acquire, Event.accesses,
    List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at h
  exact ⟨h.2.1, h.2.2⟩

/-- Helper: `onlyAddsTo` for `.segment` with writes disjoint from `streamWord`. -/
theorem segment_onlyAddsTo_of_ne {a : Agent} {R W : Set Addr} {q : Addr}
    (hq : q ∉ W) : (Occurrence.segment a R W).onlyAddsTo (.word q) := by
  intro q' heq
  cases heq
  exact hq

/-- Helper: `onlyAddsTo` for `barArrive`, `barWait`, `streamRel`, `streamAcq`. -/
theorem barArrive_onlyAddsTo (a : Agent) (c : Cta) (idx : Nat) (q : Addr) :
    (Occurrence.issued a (barArrive a c idx)).onlyAddsTo (.word q) := by
  simp [Occurrence.onlyAddsTo, Event.onlyAddsTo, barArrive]

theorem barWait_onlyAddsTo (a : Agent) (c : Cta) (idx : Nat) (q : Addr) :
    (Occurrence.issued a (barWait a c idx)).onlyAddsTo (.word q) := by
  simp [Occurrence.onlyAddsTo, Event.onlyAddsTo, barWait]

theorem streamRel_onlyAddsTo (b : Bookkeeping) (a : Agent) (q : Addr) :
    (Occurrence.issued a (streamRel b a)).onlyAddsTo (.word q) := by
  simp [Occurrence.onlyAddsTo, Event.onlyAddsTo, streamRel, Bookkeeping.release]

theorem streamAcq_onlyAddsTo (b : Bookkeeping) (a : Agent) (q : Addr) :
    (Occurrence.issued a (streamAcq b a)).onlyAddsTo (.word q) := by
  simp [Occurrence.onlyAddsTo, Event.onlyAddsTo, streamAcq, Bookkeeping.acquire]

/-- Helper: preserving `HistIdx` index lookup on `h ++ [x]`. -/
theorem getElem?_append_old {α : Type} {h : List α} {x : α} {i : Nat} (hi : i < h.length) :
    (h ++ [x])[i]? = h[i]? :=
  List.getElem?_append_left hi

theorem getElem?_append_new {α : Type} (h : List α) (x : α) :
    (h ++ [x])[h.length]? = some x := by
  simp

/-- Helper: `cellSeg` run preserves cells outside `writes` and computes `upd` inside `writes`. -/
theorem cellSeg_cell_eq {a : Agent} {c : Cta} (ha : a.cta? = some c)
    {reads writes : DistState → Set Addr} {upd : DistState → Addr → MemCell}
    (hvis : ∀ σ p, p ∈ writes σ → ViewName.Visible a p)
    (hframe : ∀ σ p, p ∉ writes σ → upd σ p = σ.cell p)
    {σ σ' : DistState} (hrun : (cellSeg a reads writes upd).run σ = some σ') (p : Addr) :
    σ'.cell p = upd σ p := by
  cases hrun
  exact cellSeg_run_cell ha writes upd hvis hframe σ p

/-- Helper: `regionRange` membership simplifies cleanly. -/
theorem mem_regionRange_iff {rank : Rank} {r : RegionName} {n : Nat} {p : Addr} :
    p ∈ regionRange rank r n ↔ p.space = .global rank ∧ p.region = r ∧ p.offset < n :=
  Iff.rfl

/-- Per-phase memory effect of `k1Phase1Seg`: zeros `hist`, preserves all other regions. -/
theorem k1Phase1_mem {cfg : RoutingConfig} {B : StreamBuffers} {rank gridSize : Nat}
    {σ σ' : DistState} (hrun : (k1Phase1Seg cfg B rank gridSize).run σ = some σ') :
    histOf cfg B rank σ' = (fun _ _ => 0) ∧
    (∀ p : Addr, (p.space ≠ .global rank ∨ p.region ≠ B.hist) → σ'.cell p = σ.cell p) ∧
    (∀ a, DistState.SameLocal a σ σ') := by
  have hcell : ∀ p, σ'.cell p =
      if p.space = .global rank ∧ p.region = B.hist ∧ p.offset < cfg.tpSize * cfg.numExperts then
        MemCell.of .int 0 else σ.cell p :=
    cellSeg_cell_eq (c := k1Cta rank gridSize) rfl
      (fun _ _ hp => regionRange_visible _ _ hp)
      (fun _ _ hp => by simp only [regionRange, Set.mem_setOf_eq] at hp; simp [hp]) hrun
  refine ⟨?_, fun p hp => by rw [hcell p, if_neg (by rintro ⟨h1, h2, _⟩; rcases hp with h | h <;> contradiction)], fun a => ?_⟩
  · funext r e
    unfold histOf
    split_ifs with hre
    · have ho : r * cfg.numExperts + e < cfg.tpSize * cfg.numExperts := by
        have h1 : (r + 1) * cfg.numExperts ≤ cfg.tpSize * cfg.numExperts :=
          Nat.mul_le_mul_right cfg.numExperts hre.1
        rw [Nat.add_mul, Nat.one_mul] at h1; omega
      have hc := hcell ⟨.global rank, B.hist, r * cfg.numExperts + e⟩
      simp only [ho, and_self, ↓reduceIte] at hc
      exact readCellNat_cellInt_nat σ' rank B.hist _ 0 hc
    · rfl
  · cases hrun; exact cellSeg_sameLocal (c := k1Cta rank gridSize) rfl σ _ a

/-- Per-phase memory effect of `k1Phase2Seg`: computes `histStep` fold into `hist`. -/
theorem k1Phase2_mem {cfg : RoutingConfig} {B : StreamBuffers} {schedHist : List (Fin cfg.M)}
    {rank gridSize : Nat} {σ σ' : DistState}
    (hrun : (k1Phase2Seg cfg B schedHist rank gridSize).run σ = some σ') :
    (∀ r < cfg.tpSize, ∀ e < cfg.numExperts,
      histOf cfg B rank σ' r e =
        schedHist.foldl (histStep cfg (topkOf cfg B rank σ)) (histOf cfg B rank σ) r e) ∧
    (∀ p : Addr, (p.space ≠ .global rank ∨ p.region ≠ B.hist) → σ'.cell p = σ.cell p) ∧
    (∀ a, DistState.SameLocal a σ σ') := by
  have hcell : ∀ p, σ'.cell p =
      if p.space = .global rank ∧ p.region = B.hist ∧ p.offset < cfg.tpSize * cfg.numExperts then
        MemCell.of .int
          (schedHist.foldl (histStep cfg (topkOf cfg B rank σ)) (histOf cfg B rank σ)
            (p.offset / cfg.numExperts) (p.offset % cfg.numExperts) : Int)
      else σ.cell p :=
    cellSeg_cell_eq (c := k1Cta rank gridSize) rfl
      (fun _ _ hp => regionRange_visible _ _ hp)
      (fun _ _ hp => by simp only [regionRange, Set.mem_setOf_eq] at hp; simp [hp]) hrun
  refine ⟨fun r hr e he => ?_, fun p hp => by rw [hcell p, if_neg (by rintro ⟨h1, h2, _⟩; rcases hp with h | h <;> contradiction)], fun a => ?_⟩
  · have ho : r * cfg.numExperts + e < cfg.tpSize * cfg.numExperts := by
      have h1 : (r + 1) * cfg.numExperts ≤ cfg.tpSize * cfg.numExperts :=
        Nat.mul_le_mul_right cfg.numExperts hr
      rw [Nat.add_mul, Nat.one_mul] at h1; omega
    have hdiv : (r * cfg.numExperts + e) / cfg.numExperts = r := by
      rw [Nat.mul_comm, Nat.mul_add_div cfg.posExperts, Nat.div_eq_of_lt he, Nat.add_zero]
    have hmod : (r * cfg.numExperts + e) % cfg.numExperts = e := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt he]
    unfold histOf
    rw [if_pos ⟨hr, he⟩]
    have hc := hcell ⟨.global rank, B.hist, r * cfg.numExperts + e⟩
    simp only [ho, and_self, ↓reduceIte, hdiv, hmod] at hc
    exact readCellNat_cellInt_nat σ' rank B.hist _ _ hc
  · cases hrun; exact cellSeg_sameLocal (c := k1Cta rank gridSize) rfl σ _ a

/-- `runHistPhase` is 0 outside `r < tpSize ∧ e < numExperts` when `ValidTopkIds`. -/
theorem runHistPhase_eq_zero_of_out {cfg : RoutingConfig} {topkIds : Nat → Nat}
    (hvalid : ValidTopkIds cfg topkIds) (sched : List (Fin cfg.M))
    {r e : Nat} (hout : ¬ (r < cfg.tpSize ∧ e < cfg.numExperts)) :
    runHistPhase cfg topkIds sched r e = 0 := by
  suffices ∀ (h : Hist), h r e = 0 → sched.foldl (histStep cfg topkIds) h r e = 0 from
    this (fun _ _ => 0) rfl
  induction sched with
  | nil => intro h hh; exact hh
  | cons t ts ih =>
    intro h hh
    simp only [List.foldl_cons]
    apply ih
    simp only [histStep]
    split_ifs with hre
    · exfalso; apply hout
      have hr : cfg.rankOf t.val < cfg.tpSize := cfg.rankOf_lt t.isLt
      have he : topkIds t.val < cfg.numExperts := hvalid t.val t.isLt
      exact ⟨hre.1 ▸ hr, hre.2 ▸ he⟩
    · exact hh

/-- Per-phase memory effect of `k1Phase3Seg`: computes `padAcc`, `rankAcc`, `mpad`. -/
theorem k1Phase3_mem {cfg : RoutingConfig} {B : StreamBuffers} (hB : B.Valid)
    {rank gridSize : Nat} {σ σ' : DistState}
    (hrun : (k1Phase3Seg cfg B rank gridSize).run σ = some σ') :
    (∀ e < cfg.numExperts, padAccOf cfg B rank σ' e = ntokensPadByExpertAccFrom cfg (histOf cfg B rank σ) e) ∧
    (∀ e < cfg.numExperts, ∀ r < cfg.tpSize,
      rankAccOf cfg B rank σ' e r = ntokensByExpertByRankAccFrom (histOf cfg B rank σ) e r) ∧
    readCellNat σ' rank B.mpad 0 = mPadFrom cfg (histOf cfg B rank σ) ∧
    (∀ p : Addr, (p.space ≠ .global rank ∨ (p.region ≠ B.padAcc ∧ p.region ≠ B.rankAcc ∧ p.region ≠ B.mpad)) → σ'.cell p = σ.cell p) ∧
    (∀ a, DistState.SameLocal a σ σ') := by
  have hcell := cellSeg_cell_eq (c := k1Cta rank gridSize) rfl
    (fun _ _ hp => by rcases hp with (hp | hp) | hp <;> exact regionRange_visible _ _ hp)
    (fun _ _ hp => by
      simp only [Set.mem_union, regionRange, Set.mem_setOf_eq, not_or] at hp
      rw [if_neg hp.1.1, if_neg hp.1.2, if_neg hp.2]) hrun
  have hne_pr : B.padAcc ≠ B.rankAcc := hB.ne_of_idx 9 10
  have hne_pm : B.padAcc ≠ B.mpad := hB.ne_of_idx 9 11
  have hne_rm : B.rankAcc ≠ B.mpad := hB.ne_of_idx 10 11
  refine ⟨fun e he => ?_, fun e he r hr => ?_, ?_, fun p hp => ?_, fun a => ?_⟩
  · unfold padAccOf; rw [if_pos he]
    have hc := hcell ⟨.global rank, B.padAcc, e⟩
    simp only [he, and_self, ↓reduceIte] at hc
    exact readCellNat_cellInt_nat σ' rank B.padAcc e _ hc
  · have ho : e * cfg.tpSize + r < cfg.numExperts * cfg.tpSize := by
      have h1 : (e + 1) * cfg.tpSize ≤ cfg.numExperts * cfg.tpSize :=
        Nat.mul_le_mul_right cfg.tpSize he
      rw [Nat.add_mul, Nat.one_mul] at h1; omega
    have hdiv : (e * cfg.tpSize + r) / cfg.tpSize = e := by
      rw [Nat.mul_comm, Nat.mul_add_div cfg.posTp, Nat.div_eq_of_lt hr, Nat.add_zero]
    have hmod : (e * cfg.tpSize + r) % cfg.tpSize = r := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hr]
    unfold rankAccOf; rw [if_pos ⟨he, hr⟩]
    have hc := hcell ⟨.global rank, B.rankAcc, e * cfg.tpSize + r⟩
    simp only [hne_pr.symm, ho, and_self, false_and, and_false, ↓reduceIte, hdiv, hmod] at hc
    exact readCellNat_cellInt_nat σ' rank B.rankAcc _ _ hc
  · have hc := hcell ⟨.global rank, B.mpad, 0⟩
    simp only [hne_pm.symm, hne_rm.symm, Nat.zero_lt_one, and_self, false_and, and_false, ↓reduceIte] at hc
    exact readCellNat_cellInt_nat σ' rank B.mpad 0 _ hc
  · rw [hcell p]; rcases hp with hsp | ⟨h1, h2, h3⟩; { simp [hsp] }; { simp [h1, h2, h3] }
  · cases hrun; exact cellSeg_sameLocal (c := k1Cta rank gridSize) rfl σ _ a

/-- Per-phase memory effect of `k1Phase4Seg`: zeros `hist`, writes `padSentinel` to `sorted[0..mpad-1]`. -/
theorem k1Phase4_mem {cfg : RoutingConfig} {B : StreamBuffers} (hB : B.Valid)
    {rank gridSize : Nat} {σ σ' : DistState}
    (hrun : (k1Phase4Seg cfg B rank gridSize).run σ = some σ') :
    histOf cfg B rank σ' = (fun _ _ => 0) ∧
    (∀ o, readCellInt σ' rank B.sorted o =
      if o < readCellNat σ rank B.mpad 0 then padSentinel else readCellInt σ rank B.sorted o) ∧
    (∀ p : Addr, (p.space ≠ .global rank ∨ (p.region ≠ B.hist ∧ p.region ≠ B.sorted)) → σ'.cell p = σ.cell p) ∧
    (∀ a, DistState.SameLocal a σ σ') := by
  have hcell := cellSeg_cell_eq (c := k1Cta rank gridSize) rfl
    (fun _ _ hp => by rcases hp with hp | hp <;> exact regionRange_visible _ _ hp)
    (fun _ _ hp => by
      simp only [Set.mem_union, regionRange, Set.mem_setOf_eq, not_or] at hp
      rw [if_neg hp.1, if_neg hp.2]) hrun
  have hne_hs : B.hist ≠ B.sorted := hB.ne_of_idx 8 3
  refine ⟨?_, fun o => ?_, fun p hp => ?_, fun a => ?_⟩
  · funext r e; unfold histOf
    split_ifs with hre
    · have ho : r * cfg.numExperts + e < cfg.tpSize * cfg.numExperts := by
        have h1 : (r + 1) * cfg.numExperts ≤ cfg.tpSize * cfg.numExperts :=
          Nat.mul_le_mul_right cfg.numExperts hre.1
        rw [Nat.add_mul, Nat.one_mul] at h1; omega
      have hc := hcell ⟨.global rank, B.hist, r * cfg.numExperts + e⟩
      simp only [ho, and_self, ↓reduceIte] at hc
      exact readCellNat_cellInt_nat σ' rank B.hist _ 0 hc
    · rfl
  · have hc := hcell ⟨.global rank, B.sorted, o⟩
    simp only [hne_hs.symm, false_and, and_false, ↓reduceIte, true_and] at hc
    split_ifs with ho
    · simp only [ho, ↓reduceIte] at hc
      exact readCellInt_cellInt σ' rank B.sorted o padSentinel hc
    · simp only [ho, ↓reduceIte] at hc
      exact readCellInt_eq_of_cell hc
  · rw [hcell p]; rcases hp with hsp | ⟨h1, h2⟩; { simp [hsp] }; { simp [h1, h2] }
  · cases hrun; exact cellSeg_sameLocal (c := k1Cta rank gridSize) rfl σ _ a

/-- Per-phase memory effect of `k1Phase5Seg`: scatters `sorted` and recomputes `hist`. -/
theorem k1Phase5_mem {cfg : RoutingConfig} {B : StreamBuffers} (hB : B.Valid)
    {schedScatter : List (Fin cfg.M)} {rank gridSize : Nat} {σ σ' : DistState}
    (hrun : (k1Phase5Seg cfg B schedScatter rank gridSize).run σ = some σ') :
    let m := runK1ScatterMap cfg (topkOf cfg B rank σ) (padAccOf cfg B rank σ)
      (rankAccOf cfg B rank σ) (histOf cfg B rank σ) schedScatter
    (∀ r < cfg.tpSize, ∀ e < cfg.numExperts, histOf cfg B rank σ' r e = m.1 r e) ∧
    (∀ o, readCellInt σ' rank B.sorted o = (m.2 o).getD (readCellInt σ rank B.sorted o)) ∧
    (∀ p : Addr, (p.space ≠ .global rank ∨ (p.region ≠ B.hist ∧ p.region ≠ B.sorted)) → σ'.cell p = σ.cell p) ∧
    (∀ a, DistState.SameLocal a σ σ') := by
  have hcell := cellSeg_cell_eq (c := k1Cta rank gridSize) rfl
    (fun _ p hp => by
      rcases hp with hp | hp
      · exact regionRange_visible _ _ hp
      · rcases p with ⟨sp, rg, o⟩; simp only [Set.mem_setOf_eq] at hp
        rcases hp with ⟨hsp, _, _⟩; subst hsp; exact ViewName.visible_global _ _ _ _)
    (fun σ₀ p hp => by
      simp only [Set.mem_union, regionRange, Set.mem_setOf_eq, not_or] at hp
      rw [if_neg hp.1]
      split_ifs with hs
      · cases hm : (runK1ScatterMap cfg (topkOf cfg B rank σ₀) (padAccOf cfg B rank σ₀)
            (rankAccOf cfg B rank σ₀) (histOf cfg B rank σ₀) schedScatter).2 p.offset with
        | none => rfl
        | some v => exact absurd ⟨hs.1, hs.2, by simp [hm]⟩ hp.2
      · rfl) hrun
  have hne_hs : B.hist ≠ B.sorted := hB.ne_of_idx 8 3
  dsimp only
  refine ⟨fun r hr e he => ?_, fun o => ?_, fun p hp => ?_, fun a => ?_⟩
  · have ho : r * cfg.numExperts + e < cfg.tpSize * cfg.numExperts := by
      have h1 : (r + 1) * cfg.numExperts ≤ cfg.tpSize * cfg.numExperts :=
        Nat.mul_le_mul_right cfg.numExperts hr
      rw [Nat.add_mul, Nat.one_mul] at h1; omega
    have hdiv : (r * cfg.numExperts + e) / cfg.numExperts = r := by
      rw [Nat.mul_comm, Nat.mul_add_div cfg.posExperts, Nat.div_eq_of_lt he, Nat.add_zero]
    have hmod : (r * cfg.numExperts + e) % cfg.numExperts = e := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt he]
    unfold histOf; rw [if_pos ⟨hr, he⟩]
    have hc := hcell ⟨.global rank, B.hist, r * cfg.numExperts + e⟩
    simp only [ho, and_self, ↓reduceIte, hdiv, hmod] at hc
    exact readCellNat_cellInt_nat σ' rank B.hist _ _ hc
  · have hc := hcell ⟨.global rank, B.sorted, o⟩
    simp only [hne_hs.symm, false_and, and_false, ↓reduceIte, true_and] at hc
    cases hm : (runK1ScatterMap cfg (topkOf cfg B rank σ) (padAccOf cfg B rank σ)
        (rankAccOf cfg B rank σ) (histOf cfg B rank σ) schedScatter).2 o with
    | none =>
      simp only [hm, Option.getD_none] at hc ⊢
      exact readCellInt_eq_of_cell hc
    | some v =>
      simp only [hm, Option.getD_some] at hc ⊢
      exact readCellInt_cellInt σ' rank B.sorted o v hc
  · rw [hcell p]; rcases hp with hsp | ⟨h1, h2⟩; { simp [hsp] }; { simp [h1, h2] }
  · cases hrun; exact cellSeg_sameLocal (c := k1Cta rank gridSize) rfl σ _ a

/-- Per-phase memory effect of `k2Phase1Seg`: computes `swizRankAcc`, `ntilesAcc`, `ntilesTmp`. -/
theorem k2Phase1_mem {cfg : RoutingConfig} {B : StreamBuffers} (hB : B.Valid)
    {rank gridSize : Nat} {σ σ' : DistState}
    (hrun : (k2Phase1Seg cfg B rank gridSize).run σ = some σ') :
    (∀ e < cfg.numExperts, ∀ r < cfg.tpSize,
      swizRankAccOf cfg B rank σ' e r = ntokensByExpertByRankAccFrom (histOf cfg B rank σ) e r) ∧
    (∀ e < cfg.numExperts,
      ntilesAccOf cfg B rank σ' e = ntilesByExpertAccFrom cfg (histOf cfg B rank σ) e) ∧
    readCellNat σ' rank B.ntilesTmp 0 = ntilesFrom cfg (histOf cfg B rank σ) ∧
    (∀ p : Addr, (p.space ≠ .global rank ∨ (p.region ≠ B.swizRankAcc ∧ p.region ≠ B.ntilesAcc ∧ p.region ≠ B.ntilesTmp)) → σ'.cell p = σ.cell p) ∧
    (∀ a, DistState.SameLocal a σ σ') := by
  have hcell := cellSeg_cell_eq (c := k2Cta rank gridSize) rfl
    (fun _ _ hp => by rcases hp with (hp | hp) | hp <;> exact regionRange_visible _ _ hp)
    (fun _ _ hp => by
      simp only [Set.mem_union, regionRange, Set.mem_setOf_eq, not_or] at hp
      rw [if_neg hp.1.1, if_neg hp.1.2, if_neg hp.2]) hrun
  have hne_sn : B.swizRankAcc ≠ B.ntilesAcc := hB.ne_of_idx 12 13
  have hne_st : B.swizRankAcc ≠ B.ntilesTmp := hB.ne_of_idx 12 14
  have hne_nt : B.ntilesAcc ≠ B.ntilesTmp := hB.ne_of_idx 13 14
  refine ⟨fun e he r hr => ?_, fun e he => ?_, ?_, fun p hp => ?_, fun a => ?_⟩
  · have ho : e * cfg.tpSize + r < cfg.numExperts * cfg.tpSize := by
      have h1 : (e + 1) * cfg.tpSize ≤ cfg.numExperts * cfg.tpSize :=
        Nat.mul_le_mul_right cfg.tpSize he
      rw [Nat.add_mul, Nat.one_mul] at h1; omega
    have hdiv : (e * cfg.tpSize + r) / cfg.tpSize = e := by
      rw [Nat.mul_comm, Nat.mul_add_div cfg.posTp, Nat.div_eq_of_lt hr, Nat.add_zero]
    have hmod : (e * cfg.tpSize + r) % cfg.tpSize = r := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hr]
    unfold swizRankAccOf; rw [if_pos ⟨he, hr⟩]
    have hc := hcell ⟨.global rank, B.swizRankAcc, e * cfg.tpSize + r⟩
    simp only [ho, and_self, ↓reduceIte, hdiv, hmod] at hc
    exact readCellNat_cellInt_nat σ' rank B.swizRankAcc _ _ hc
  · unfold ntilesAccOf; rw [if_pos he]
    have hc := hcell ⟨.global rank, B.ntilesAcc, e⟩
    simp only [hne_sn.symm, he, and_self, false_and, and_false, ↓reduceIte] at hc
    exact readCellNat_cellInt_nat σ' rank B.ntilesAcc e _ hc
  · have hc := hcell ⟨.global rank, B.ntilesTmp, 0⟩
    simp only [hne_st.symm, hne_nt.symm, Nat.zero_lt_one, and_self, false_and, and_false, ↓reduceIte] at hc
    exact readCellNat_cellInt_nat σ' rank B.ntilesTmp 0 _ hc
  · rw [hcell p]; rcases hp with hsp | ⟨h1, h2, h3⟩; { simp [hsp] }; { simp [h1, h2, h3] }
  · cases hrun; exact cellSeg_sameLocal (c := k2Cta rank gridSize) rfl σ _ a

/-- Per-phase memory effect of `k2Phase2Seg`: zeros `stageHist`. -/
theorem k2Phase2_mem {cfg : RoutingConfig} {B : StreamBuffers}
    {rank gridSize : Nat} {σ σ' : DistState}
    (hrun : (k2Phase2Seg cfg B rank gridSize).run σ = some σ') :
    stageHistOf cfg B rank σ' = (fun _ _ => 0) ∧
    (∀ p : Addr, (p.space ≠ .global rank ∨ p.region ≠ B.stageHist) → σ'.cell p = σ.cell p) ∧
    (∀ a, DistState.SameLocal a σ σ') := by
  have hcell := cellSeg_cell_eq (c := k2Cta rank gridSize) rfl
    (fun _ _ hp => regionRange_visible _ _ hp)
    (fun _ _ hp => by simp only [regionRange, Set.mem_setOf_eq] at hp; simp [hp]) hrun
  refine ⟨?_, fun p hp => by rw [hcell p]; rcases hp with hsp | h1; { simp [hsp] }; { simp [h1] }, fun a => ?_⟩
  · funext e s; unfold stageHistOf
    split_ifs with hes
    · have ho : e * cfg.tpSize + s < cfg.numExperts * cfg.tpSize := by
        have h1 : (e + 1) * cfg.tpSize ≤ cfg.numExperts * cfg.tpSize :=
          Nat.mul_le_mul_right cfg.tpSize hes.1
        rw [Nat.add_mul, Nat.one_mul] at h1; omega
      have hc := hcell ⟨.global rank, B.stageHist, e * cfg.tpSize + s⟩
      simp only [ho, and_self, ↓reduceIte] at hc
      exact readCellNat_cellInt_nat σ' rank B.stageHist _ 0 hc
    · rfl
  · cases hrun; exact cellSeg_sameLocal (c := k2Cta rank gridSize) rfl σ _ a

/-- Per-phase memory effect of `k2Phase3Seg`: computes `stageHist` and `offInStage`. -/
theorem k2Phase3_mem {cfg : RoutingConfig} {B : StreamBuffers} (hB : B.Valid)
    {swizRank localTpSize ntilesNextPow2 : Nat} {schedSwizNat : List Nat}
    {rank gridSize : Nat} {σ σ' : DistState}
    (hrun : (k2Phase3Seg cfg B swizRank localTpSize ntilesNextPow2 schedSwizNat rank gridSize).run σ = some σ') :
    let tf := k2TileFuncs cfg B swizRank localTpSize rank σ
    let activeLanes := schedSwizNat.filter (fun u => decide (u < ntilesNextPow2))
    let res := runStageHistPhase tf.1 tf.2.2.1 (stageHistOf cfg B rank σ) activeLanes
    (∀ e < cfg.numExperts, ∀ s < cfg.tpSize, stageHistOf cfg B rank σ' e s = res.1 e s) ∧
    (∀ u < readCellNat σ rank B.ntilesTmp 0, readCellNat σ' rank B.offInStage u = res.2 u) ∧
    (∀ p : Addr, (p.space ≠ .global rank ∨ (p.region ≠ B.stageHist ∧ p.region ≠ B.offInStage)) → σ'.cell p = σ.cell p) ∧
    (∀ a, DistState.SameLocal a σ σ') := by
  have hcell := cellSeg_cell_eq (c := k2Cta rank gridSize) rfl
    (fun _ _ hp => by rcases hp with hp | hp <;> exact regionRange_visible _ _ hp)
    (fun _ _ hp => by
      simp only [Set.mem_union, regionRange, Set.mem_setOf_eq, not_or] at hp
      rw [if_neg hp.1, if_neg hp.2]) hrun
  have hne_so : B.stageHist ≠ B.offInStage := hB.ne_of_idx 15 16
  dsimp only
  refine ⟨fun e he s hs => ?_, fun u hu => ?_, fun p hp => ?_, fun a => ?_⟩
  · have ho : e * cfg.tpSize + s < cfg.numExperts * cfg.tpSize := by
      have h1 : (e + 1) * cfg.tpSize ≤ cfg.numExperts * cfg.tpSize :=
        Nat.mul_le_mul_right cfg.tpSize he
      rw [Nat.add_mul, Nat.one_mul] at h1; omega
    have hdiv : (e * cfg.tpSize + s) / cfg.tpSize = e := by
      rw [Nat.mul_comm, Nat.mul_add_div cfg.posTp, Nat.div_eq_of_lt hs, Nat.add_zero]
    have hmod : (e * cfg.tpSize + s) % cfg.tpSize = s := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hs]
    unfold stageHistOf; rw [if_pos ⟨he, hs⟩]
    have hc := hcell ⟨.global rank, B.stageHist, e * cfg.tpSize + s⟩
    simp only [ho, and_self, ↓reduceIte, hdiv, hmod] at hc
    exact readCellNat_cellInt_nat σ' rank B.stageHist _ _ hc
  · have hc := hcell ⟨.global rank, B.offInStage, u⟩
    simp only [hne_so.symm, hu, and_self, false_and, and_false, ↓reduceIte] at hc
    exact readCellNat_cellInt_nat σ' rank B.offInStage u _ hc
  · rw [hcell p]; rcases hp with hsp | ⟨h1, h2⟩; { simp [hsp] }; { simp [h1, h2] }
  · cases hrun; exact cellSeg_sameLocal (c := k2Cta rank gridSize) rfl σ _ a

/-- Per-phase memory effect of `k2Phase4Seg`: computes `stageAcc`. -/
theorem k2Phase4_mem {cfg : RoutingConfig} {B : StreamBuffers}
    {rank gridSize : Nat} {σ σ' : DistState}
    (hrun : (k2Phase4Seg cfg B rank gridSize).run σ = some σ') :
    (∀ e < cfg.numExperts, ∀ s < cfg.tpSize,
      stageAccOf cfg B rank σ' e s = ntilesByExpertByStageAccFrom (stageHistOf cfg B rank σ) e s) ∧
    (∀ p : Addr, (p.space ≠ .global rank ∨ p.region ≠ B.stageAcc) → σ'.cell p = σ.cell p) ∧
    (∀ a, DistState.SameLocal a σ σ') := by
  have hcell := cellSeg_cell_eq (c := k2Cta rank gridSize) rfl
    (fun _ _ hp => regionRange_visible _ _ hp)
    (fun _ _ hp => by simp only [regionRange, Set.mem_setOf_eq] at hp; simp [hp]) hrun
  refine ⟨fun e he s hs => ?_, fun p hp => by rw [hcell p]; rcases hp with hsp | h1; { simp [hsp] }; { simp [h1] }, fun a => ?_⟩
  · have ho : e * cfg.tpSize + s < cfg.numExperts * cfg.tpSize := by
      have h1 : (e + 1) * cfg.tpSize ≤ cfg.numExperts * cfg.tpSize :=
        Nat.mul_le_mul_right cfg.tpSize he
      rw [Nat.add_mul, Nat.one_mul] at h1; omega
    have hdiv : (e * cfg.tpSize + s) / cfg.tpSize = e := by
      rw [Nat.mul_comm, Nat.mul_add_div cfg.posTp, Nat.div_eq_of_lt hs, Nat.add_zero]
    have hmod : (e * cfg.tpSize + s) % cfg.tpSize = s := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hs]
    unfold stageAccOf; rw [if_pos ⟨he, hs⟩]
    have hc := hcell ⟨.global rank, B.stageAcc, e * cfg.tpSize + s⟩
    simp only [ho, and_self, ↓reduceIte, hdiv, hmod] at hc
    exact readCellNat_cellInt_nat σ' rank B.stageAcc _ _ hc
  · cases hrun; exact cellSeg_sameLocal (c := k2Cta rank gridSize) rfl σ _ a

/-- Per-phase memory effect of `k2Phase5Seg`: scatters `experts, tiled, segS, segE` and stores `ntiles[0]`. -/
theorem k2Phase5_mem {cfg : RoutingConfig} {B : StreamBuffers} (hB : B.Valid)
    {swizRank localTpSize ntilesNextPow2 : Nat} {schedSwizNat : List Nat}
    {rank gridSize : Nat} {σ σ' : DistState}
    (hrun : (k2Phase5Seg cfg B swizRank localTpSize ntilesNextPow2 schedSwizNat rank gridSize).run σ = some σ') :
    let m := k2Phase5Map cfg B swizRank localTpSize ntilesNextPow2 schedSwizNat rank σ
    readCellInt σ' rank B.ntiles 0 = (readCellNat σ rank B.ntilesTmp 0 : Int) ∧
    (∀ o, readCellInt σ' rank B.experts o = match m o with | some v => v.1 | none => readCellInt σ rank B.experts o) ∧
    (∀ o, readCellInt σ' rank B.tiled o = match m o with | some v => v.2.1 | none => readCellInt σ rank B.tiled o) ∧
    (∀ o, readCellInt σ' rank B.segS o = match m o with | some v => v.2.2.1 | none => readCellInt σ rank B.segS o) ∧
    (∀ o, readCellInt σ' rank B.segE o = match m o with | some v => v.2.2.2 | none => readCellInt σ rank B.segE o) ∧
    (∀ p : Addr, (p.space ≠ .global rank ∨ (p.region ≠ B.ntiles ∧ p.region ≠ B.experts ∧ p.region ≠ B.tiled ∧
      p.region ≠ B.segS ∧ p.region ≠ B.segE)) → σ'.cell p = σ.cell p) ∧
    (∀ a, DistState.SameLocal a σ σ') := by
  have hcell := cellSeg_cell_eq (c := k2Cta rank gridSize) rfl
    (fun _ p hp => by
      rcases hp with hp | hp
      · exact regionRange_visible _ _ hp
      · rcases p with ⟨sp, rg, o⟩; simp only [Set.mem_setOf_eq] at hp
        rcases hp with ⟨hsp, _, _⟩; subst hsp; exact ViewName.visible_global _ _ _ _)
    (fun σ₀ p hp => by
      simp only [Set.mem_union, regionRange, Set.mem_setOf_eq, not_or] at hp
      rw [if_neg hp.1]
      split_ifs with h1 h2 h3 h4
      · cases hm : k2Phase5Map cfg B swizRank localTpSize ntilesNextPow2 schedSwizNat rank σ₀ p.offset with
        | none => rfl
        | some v => exact absurd ⟨h1.1, Or.inl h1.2, by simp [hm]⟩ hp.2
      · cases hm : k2Phase5Map cfg B swizRank localTpSize ntilesNextPow2 schedSwizNat rank σ₀ p.offset with
        | none => rfl
        | some v => exact absurd ⟨h2.1, Or.inr (Or.inl h2.2), by simp [hm]⟩ hp.2
      · cases hm : k2Phase5Map cfg B swizRank localTpSize ntilesNextPow2 schedSwizNat rank σ₀ p.offset with
        | none => rfl
        | some v => exact absurd ⟨h3.1, Or.inr (Or.inr (Or.inl h3.2)), by simp [hm]⟩ hp.2
      · cases hm : k2Phase5Map cfg B swizRank localTpSize ntilesNextPow2 schedSwizNat rank σ₀ p.offset with
        | none => rfl
        | some v => exact absurd ⟨h4.1, Or.inr (Or.inr (Or.inr h4.2)), by simp [hm]⟩ hp.2
      · rfl) hrun
  have hne_ne : B.ntiles ≠ B.experts := hB.ne_of_idx 6 4
  have hne_nt : B.ntiles ≠ B.tiled := hB.ne_of_idx 6 5
  have hne_ns : B.ntiles ≠ B.segS := hB.ne_of_idx 6 18
  have hne_ng : B.ntiles ≠ B.segE := hB.ne_of_idx 6 19
  have hne_et : B.experts ≠ B.tiled := hB.ne_of_idx 4 5
  have hne_es : B.experts ≠ B.segS := hB.ne_of_idx 4 18
  have hne_eg : B.experts ≠ B.segE := hB.ne_of_idx 4 19
  have hne_ts : B.tiled ≠ B.segS := hB.ne_of_idx 5 18
  have hne_tg : B.tiled ≠ B.segE := hB.ne_of_idx 5 19
  have hne_sg : B.segS ≠ B.segE := hB.ne_of_idx 18 19
  dsimp only
  refine ⟨?_, fun o => ?_, fun o => ?_, fun o => ?_, fun o => ?_, fun p hp => ?_, fun a => ?_⟩
  · have hc := hcell ⟨.global rank, B.ntiles, 0⟩
    simp only [Nat.zero_lt_one, and_self, ↓reduceIte] at hc
    exact readCellInt_cellInt σ' rank B.ntiles 0 _ hc
  · have hc := hcell ⟨.global rank, B.experts, o⟩
    simp only [hne_ne.symm, false_and, and_false, ↓reduceIte, true_and] at hc
    cases hm : k2Phase5Map cfg B swizRank localTpSize ntilesNextPow2 schedSwizNat rank σ o with
    | none => simp only [hm] at hc ⊢; exact readCellInt_eq_of_cell hc
    | some v => simp only [hm] at hc ⊢; exact readCellInt_cellInt σ' rank B.experts o v.1 hc
  · have hc := hcell ⟨.global rank, B.tiled, o⟩
    simp only [hne_nt.symm, hne_et.symm, false_and, and_false, ↓reduceIte, true_and] at hc
    cases hm : k2Phase5Map cfg B swizRank localTpSize ntilesNextPow2 schedSwizNat rank σ o with
    | none => simp only [hm] at hc ⊢; exact readCellInt_eq_of_cell hc
    | some v => simp only [hm] at hc ⊢; exact readCellInt_cellInt σ' rank B.tiled o v.2.1 hc
  · have hc := hcell ⟨.global rank, B.segS, o⟩
    simp only [hne_ns.symm, hne_es.symm, hne_ts.symm, false_and, and_false, ↓reduceIte, true_and] at hc
    cases hm : k2Phase5Map cfg B swizRank localTpSize ntilesNextPow2 schedSwizNat rank σ o with
    | none => simp only [hm] at hc ⊢; exact readCellInt_eq_of_cell hc
    | some v => simp only [hm] at hc ⊢; exact readCellInt_cellInt σ' rank B.segS o v.2.2.1 hc
  · have hc := hcell ⟨.global rank, B.segE, o⟩
    simp only [hne_ng.symm, hne_eg.symm, hne_tg.symm, hne_sg.symm, false_and, and_false, ↓reduceIte, true_and] at hc
    cases hm : k2Phase5Map cfg B swizRank localTpSize ntilesNextPow2 schedSwizNat rank σ o with
    | none => simp only [hm] at hc ⊢; exact readCellInt_eq_of_cell hc
    | some v => simp only [hm] at hc ⊢; exact readCellInt_cellInt σ' rank B.segE o v.2.2.2 hc
  · rw [hcell p]; rcases hp with hsp | ⟨h1, h2, h3, h4, h5⟩; { simp [hsp] }; { simp [h1, h2, h3, h4, h5] }
  · cases hrun; exact cellSeg_sameLocal (c := k2Cta rank gridSize) rfl σ _ a

/-- `StreamInvAt` holds on the initial configuration `l.initial σ₀`. -/
theorem streamInv_init
    (cfg : RoutingConfig) (K bk : Nat) (posBk : 0 < bk) (B : StreamBuffers)
    (BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2 : Nat)
    (rank : Rank) (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (σ₀ : DistState)
    (schedHist schedScatter : List (Fin cfg.M))
    (schedSwiz : List (Fin (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀)
        (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1)))
    (x : RankTensor cfg.tpSize (Fin cfg.rows × Fin K)) (r : Fin cfg.tpSize)
    (hzero1 : (σ₀.cell (streamWord1 B rank)).readAs .nat = some 0)
    (hzero2 : (σ₀.cell (streamWord2 B rank)).readAs .nat = some 0) :
    let l := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w
    StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r (l.initial σ₀)
      ⟨fun _ => 0, fun _ => 0, fun _ _ => 0⟩
      ⟨fun _ => 0, fun _ _ => 0, fun _ _ => 0, fun _ => 0,
       fun _ => 0, fun _ => 0, fun _ _ => 0, fun _ _ => 0, fun _ => 0,
       fun _ _ => 0, fun _ _ => 0⟩ := by
  dsimp only
  have hpc0 : PCInvAt B rank (cfg.numBlockM * ((N + BN - 1) / BN))
      (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
        rank symm reach w)
      ((routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
        rank symm reach w).initial σ₀)
      ⟨fun _ => 0, fun _ => 0, fun _ _ => 0⟩ := by
    let gridSize := cfg.numBlockM * ((N + BN - 1) / BN)
    exact {
      s1_le := fun _ => by dsimp only; omega
      s2_le := fun _ => by dsimp only; omega
      sc_le := fun _ _ => by dsimp only; omega
      pc_k1 := fun i => by
        rcases Fin.eq_zero_or_eq_succ i with rfl | ⟨j, rfl⟩
        · simp [Launch.initial, routingConsumerLaunch, k1Cursor]
        · obtain rfl : j = 0 := Subsingleton.elim j 0
          simp [Launch.initial, routingConsumerLaunch, k1Cursor, (k1Thread_0_ne_1 rank gridSize).symm, gridSize]
      pc_k2 := fun i => by
        rcases Fin.eq_zero_or_eq_succ i with rfl | ⟨j, rfl⟩
        · simp [Launch.initial, routingConsumerLaunch, k2Cursor,
            (k1Thread_ne_k2Thread rank gridSize 0 0).symm,
            (k1Thread_ne_k2Thread rank gridSize 1 0).symm, gridSize]
        · obtain rfl : j = 0 := Subsingleton.elim j 0
          simp [Launch.initial, routingConsumerLaunch, k2Cursor,
            (k1Thread_ne_k2Thread rank gridSize 0 1).symm,
            (k1Thread_ne_k2Thread rank gridSize 1 1).symm,
            (k2Thread_0_ne_1 rank gridSize).symm, gridSize]
      pc_cons := fun p hp => by
        dsimp only [Launch.initial, routingConsumerLaunch, gridSize, consCursor]
        rw [if_neg (by rintro (h | h) <;> [exact k1Thread_ne_gridAgent rank _ p 0 h.symm; exact k1Thread_ne_gridAgent rank _ p 1 h.symm]),
            if_neg (by rintro (h | h) <;> [exact k2Thread_ne_gridAgent rank _ p 0 h.symm; exact k2Thread_ne_gridAgent rank _ p 1 h.symm])]
        have hex : (gridCta rank p).rank = rank ∧ ∃ q < cfg.numBlockM * ((N + BN - 1) / BN), (gridCta rank p).pid = [q] :=
          ⟨rfl, p, hp, rfl⟩
        dsimp only [gridAgent]
        rw [if_pos hex]
        rfl
      pc_other := fun a h0 h1 h2 h3 hc => by
        simp only [Launch.initial, routingConsumerLaunch, gridSize] at h0 h1 h2 h3 hc ⊢
        rw [if_neg (by rintro (rfl | rfl) <;> contradiction), if_neg (by rintro (rfl | rfl) <;> contradiction)]
        cases a with
        | cta c =>
          have hnc : ¬ (c.rank = rank ∧ ∃ p < cfg.numBlockM * ((N + BN - 1) / BN), c.pid = [p]) := by
            rintro ⟨hr, p, hp, hpid⟩
            apply hc p hp; rcases c with ⟨rk, pd⟩; simp only at hr hpid; subst hr hpid; rfl
          simp [hnc]
        | _ => rfl
      pending_nil := rfl
      owner_eq := fun _ h => by simp [Launch.initial] at h
      k1_arrivals := fun _ _ => by simp [Launch.initial, Machine.trace, Trace.arrivals]
      k2_arrivals := fun _ _ => by simp [Launch.initial, Machine.trace, Trace.arrivals]
      k1_bar_count := fun _ => by simp [Launch.initial, Machine.trace, Counter.value, routingConsumerLaunch, Launch.initialCount]
      k2_bar_count := fun _ => by simp [Launch.initial, Machine.trace, Counter.value, routingConsumerLaunch, Launch.initialCount]
      k1_bar_order := fun _ _ h => by dsimp only at h; omega
      k2_bar_order := fun _ _ h => by dsimp only at h; omega
      roster_disc := fun _ _ _ heq => by simp [Launch.initial, Machine.trace] at heq }
  exact {
    pcInv := hpc0
    sw1_val := by simpa [Launch.initial] using hzero1
    sw2_val := by simpa [Launch.initial] using hzero2
    k2_after_k1 := fun _ h => by dsimp only at h; omega
    cons_after_k2 := fun _ _ h => by dsimp only at h; omega
    frame_nonwritable := fun _ _ => rfl
    frame_c_other := fun _ _ _ _ => rfl
    c_written := fun _ _ _ _ => by simp [Launch.initial]
    cons_local := fun _ _ _ => rfl
    hist_after_p1 := fun h _ => by dsimp only at h; omega
    hist_after_p2 := fun h _ => by dsimp only at h; omega
    hist_after_p4 := fun h _ => by dsimp only at h; omega
    hist_after_p5 := fun h => by dsimp only at h; omega
    padAcc_after_p3 := fun h => by dsimp only at h; omega
    rankAcc_after_p3 := fun h => by dsimp only at h; omega
    mpad_after_p3 := fun h => by dsimp only at h; omega
    sorted_before_p4 := fun _ => rfl
    sorted_after_p4 := fun h _ => by dsimp only at h; omega
    sorted_after_p5 := fun h => by dsimp only at h; omega
    swizRankAcc_after_p1 := fun h => by dsimp only at h; omega
    ntilesAcc_after_p1 := fun h => by dsimp only at h; omega
    ntilesTmp_after_p1 := fun h => by dsimp only at h; omega
    stageHist_after_p2 := fun h _ => by dsimp only at h; omega
    stageHist_after_p3 := fun h => by dsimp only at h; omega
    offInStage_after_p3 := fun h => by dsimp only at h; omega
    stageAcc_after_p4 := fun h => by dsimp only at h; omega
    swiz_before_p5 := fun _ => rfl
    swiz_after_p5 := fun h => by dsimp only at h; omega
    onlyAdds1 := fun _ h => by simp [Launch.initial] at h
    onlyAdds2 := fun _ h => by simp [Launch.initial] at h
    k1BarBumps := fun _ _ h => by simp [Launch.initial] at h
    k2BarBumps := fun _ _ h => by simp [Launch.initial] at h
    k1Seg_at := fun _ h => by dsimp only at h; omega
    k1Arr_at := fun _ _ h => by dsimp only at h; omega
    k1Wait_at := fun _ _ h => by dsimp only at h; omega
    k1Rel_at := fun _ h => by dsimp only at h; omega
    k2Acq_at := fun _ h => by dsimp only at h; omega
    k2Seg_at := fun _ h => by dsimp only at h; omega
    k2Arr_at := fun _ _ h => by dsimp only at h; omega
    k2Wait_at := fun _ _ h => by dsimp only at h; omega
    k2Rel_at := fun _ h => by dsimp only at h; omega
    consAcq_at := fun _ _ h => by dsimp only at h; omega
    consSeg_at := fun _ _ h => by dsimp only at h; omega
    k1_seg_lt_arr := fun _ h => by dsimp only at h; omega
    k1_wait_lt_seg := fun _ h => by dsimp only at h; omega
    k1_seg5_lt_rel0 := fun h => by dsimp only at h; omega
    k1_wait3_lt_rel1 := fun h => by dsimp only at h; omega
    k2_acq0_lt_seg0 := fun h => by dsimp only at h; omega
    k2_seg_lt_arr := fun _ h => by dsimp only at h; omega
    k2_wait_lt_seg := fun _ h => by dsimp only at h; omega
    k2_seg5_lt_rel0 := fun h => by dsimp only at h; omega
    k2_wait3_lt_rel1 := fun h => by dsimp only at h; omega
    cons_acq_lt_seg := fun _ _ h => by dsimp only at h; omega
    k1Arr_uniq := fun _ _ _ _ h => by simp [Launch.initial] at h
    k2Arr_uniq := fun _ _ _ _ h => by simp [Launch.initial] at h
    access_class := fun _ _ _ _ _ h => by simp [Launch.initial] at h
  }

/-! ### Section 2c: Cursor stage decoders, `streamInv_step`, and `streamInv_run` -/

def pcStageK1 : Option (Cursor StreamPC) → Nat
  | some (.ready .k1Phase1) => 0 | some (.ready .k1Bar1Wait) => 2
  | some (.ready .k1Phase2) => 4 | some (.ready .k1Bar2Wait) => 6
  | some (.ready .k1Phase3) => 8 | some (.ready .k1Bar3Wait) => 10
  | some (.ready .k1Phase4) => 12 | some (.ready .k1Bar4Wait) => 14
  | some (.ready .k1Phase5) => 16 | some (.ready .k1Done) => 18
  | some (.waiting e _ _) =>
    match e.event with
    | .bump ⟨.phase _ b, _, _, _⟩ => 4 * b + 1
    | .wait (.phase _ b) _ _ _ => 4 * b + 3
    | .bump ⟨.word _, _, _, _⟩ => 17
    | _ => 99
  | none => 19
  | _ => 99

def pcStageK2 : Option (Cursor StreamPC) → Nat
  | some (.ready .k2StreamWait) => 0
  | some (.ready .k2Phase1) => 2 | some (.ready .k2Bar1Wait) => 4
  | some (.ready .k2Phase2) => 6 | some (.ready .k2Bar2Wait) => 8
  | some (.ready .k2Phase3) => 10 | some (.ready .k2Bar3Wait) => 12
  | some (.ready .k2Phase4) => 14 | some (.ready .k2Bar4Wait) => 16
  | some (.ready .k2Phase5) => 18 | some (.ready .k2Done) => 20
  | some (.waiting e _ _) =>
    match e.event with
    | .wait (.word _) _ _ _ => 1
    | .bump ⟨.phase _ b, _, _, _⟩ => 4 * b + 3
    | .wait (.phase _ b) _ _ _ => 4 * b + 5
    | .bump ⟨.word _, _, _, _⟩ => 19
    | _ => 99
  | none => 21
  | _ => 99

def pcStageCons : Option (Cursor StreamPC) → Nat
  | some (.ready .consStreamWait) => 0
  | some (.waiting _ _ _) => 1
  | some (.ready .consBody) => 2
  | none => 3
  | _ => 99

theorem pcStageK1_cursor (B : StreamBuffers) (rank gridSize : Nat) (i : Fin 2) {s : Nat} (hs : s ≤ 19) :
    pcStageK1 (k1Cursor B rank gridSize i s) = s := by
  interval_cases s <;> rfl

theorem pcStageK2_cursor (B : StreamBuffers) (rank gridSize : Nat) (i : Fin 2) {s : Nat} (hs : s ≤ 21) :
    pcStageK2 (k2Cursor B rank gridSize i s) = s := by
  interval_cases s <;> rfl

theorem pcStageCons_cursor (B : StreamBuffers) (rank gridSize p : Nat) {s : Nat} (hs : s ≤ 3) :
    pcStageCons (consCursor B rank gridSize p s) = s := by
  interval_cases s <;> rfl

/-- `PCStages` is uniquely determined by `f.pc` whenever `PCInvAt` holds. -/
theorem pcInvAt_stages_eq {B rank gridSize l f} {st₁ st₂ : PCStages gridSize}
    (h1 : PCInvAt B rank gridSize l f st₁) (h2 : PCInvAt B rank gridSize l f st₂) :
    st₁ = st₂ := by
  cases st₁ with | mk s1a s2a sca =>
  cases st₂ with | mk s1b s2b scb =>
  have hs1 : s1a = s1b := by
    funext i
    have h := (h1.pc_k1 i).symm.trans (h2.pc_k1 i)
    have e := congrArg pcStageK1 h
    rw [pcStageK1_cursor B rank gridSize i (h1.s1_le i),
        pcStageK1_cursor B rank gridSize i (h2.s1_le i)] at e
    exact e
  have hs2 : s2a = s2b := by
    funext i
    have h := (h1.pc_k2 i).symm.trans (h2.pc_k2 i)
    have e := congrArg pcStageK2 h
    rw [pcStageK2_cursor B rank gridSize i (h1.s2_le i),
        pcStageK2_cursor B rank gridSize i (h2.s2_le i)] at e
    exact e
  have hsc : sca = scb := by
    funext p hp
    have h := (h1.pc_cons p hp).symm.trans (h2.pc_cons p hp)
    have e := congrArg pcStageCons h
    rw [pcStageCons_cursor B rank gridSize p (h1.sc_le p hp),
        pcStageCons_cursor B rank gridSize p (h2.sc_le p hp)] at e
    exact e
  subst hs1 hs2 hsc; rfl

/-- Helper: given `hinv.pcInv` and a `step`, `pcInv_step` gives `PCInvAt` for the EXACT expected `st'`
whenever `f'.pc` agrees with `st'` on all active agents. -/
theorem pcInv_step_exact
    {cfg K bk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      schedHist schedScatter schedSwizNat rank symm reach w f ch f'}
    {st st' : PCStages (cfg.numBlockM * ((N + BN - 1) / BN))}
    (hpc : PCInvAt B rank (cfg.numBlockM * ((N + BN - 1) / BN))
      (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w) f st)
    (hstep : step (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w) f ch f')
    (hs1 : ∀ i, st'.s1 i ≤ 19) (hs2 : ∀ i, st'.s2 i ≤ 21)
    (hsc : ∀ p (hp : p < cfg.numBlockM * ((N + BN - 1) / BN)), st'.sc p hp ≤ 3)
    (hk1 : ∀ i, f'.pc (k1Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) i) =
      k1Cursor B rank (cfg.numBlockM * ((N + BN - 1) / BN)) i (st'.s1 i))
    (hk2 : ∀ i, f'.pc (k2Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) i) =
      k2Cursor B rank (cfg.numBlockM * ((N + BN - 1) / BN)) i (st'.s2 i))
    (hcons : ∀ p (hp : p < cfg.numBlockM * ((N + BN - 1) / BN)),
      f'.pc (gridAgent rank p) = consCursor B rank (cfg.numBlockM * ((N + BN - 1) / BN)) p (st'.sc p hp)) :
    PCInvAt B rank (cfg.numBlockM * ((N + BN - 1) / BN))
      (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w) f' st' := by
  obtain ⟨st'', hpc''⟩ := pcInv_step cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w
    hpc hstep
  have heq : st'' = st' := by
    cases st'' with | mk s1a s2a sca =>
    cases st' with | mk s1b s2b scb =>
    have e1 : s1a = s1b := by
      funext i
      have h := (hpc''.pc_k1 i).symm.trans (hk1 i)
      have e := congrArg pcStageK1 h
      rw [pcStageK1_cursor B rank _ i (hpc''.s1_le i), pcStageK1_cursor B rank _ i (hs1 i)] at e
      exact e
    have e2 : s2a = s2b := by
      funext i
      have h := (hpc''.pc_k2 i).symm.trans (hk2 i)
      have e := congrArg pcStageK2 h
      rw [pcStageK2_cursor B rank _ i (hpc''.s2_le i), pcStageK2_cursor B rank _ i (hs2 i)] at e
      exact e
    have ec : sca = scb := by
      funext p hp
      have h := (hpc''.pc_cons p hp).symm.trans (hcons p hp)
      have e := congrArg pcStageCons h
      rw [pcStageCons_cursor B rank _ p (hpc''.sc_le p hp), pcStageCons_cursor B rank _ p (hsc p hp)] at e
      exact e
    subst e1 e2 ec; rfl
  subst heq; exact hpc''

/-- Generic history-append preservation for `StreamInvAt` when memory is unchanged, no active
phase/barrier/stream milestone is crossed, and the appended occurrence `oc` is a noop segment
(`.segment a ∅ ∅`). -/
theorem streamInv_step_noop
    {cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      rank symm reach w σ₀ schedHist schedScatter schedSwiz x r f f' st st' hi a}
    (hinv : StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r f st hi)
    (hpc' : PCInvAt B rank (cfg.numBlockM * ((N + BN - 1) / BN))
      (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
        rank symm reach w) f' st')
    (hmem : f'.mem = f.mem)
    (hhist : f'.history = f.history ++ [.segment a ∅ ∅])
    (hs1_mono : ∀ i, st.s1 i ≤ st'.s1 i)
    (hs2_mono : ∀ i, st.s2 i ≤ st'.s2 i)
    (hsc_mono : ∀ p (hp : p < cfg.numBlockM * ((N + BN - 1) / BN)), st.sc p hp ≤ st'.sc p hp)
    (hno_s1_0 : ∀ n ∈ [1, 2, 4, 6, 8, 9, 10, 12, 14, 16, 17, 18],
      n ≤ st'.s1 0 → n ≤ st.s1 0)
    (hno_s1_1 : ∀ n ∈ [2, 4, 5, 6, 8, 10, 12, 13, 14, 16, 18],
      n ≤ st'.s1 1 → n ≤ st.s1 1)
    (hno_s2_0 : ∀ n ∈ [2, 3, 4, 6, 8, 10, 11, 12, 14, 16, 18, 19, 20],
      n ≤ st'.s2 0 → n ≤ st.s2 0)
    (hno_s2_1 : ∀ n ∈ [2, 4, 6, 7, 8, 10, 12, 14, 15, 16, 18, 20],
      n ≤ st'.s2 1 → n ≤ st.s2 1)
    (hno_sc : ∀ p (hp : p < cfg.numBlockM * ((N + BN - 1) / BN)), ∀ n ∈ [2, 3],
      n ≤ st'.sc p hp → n ≤ st.sc p hp) :
    StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r f' st' hi := by
  have h1_0_iff : ∀ n, n ∈ [1, 2, 4, 6, 8, 9, 10, 12, 14, 16, 17, 18] → (n ≤ st'.s1 0 ↔ n ≤ st.s1 0) :=
    fun n hn => ⟨hno_s1_0 n hn, fun h => le_trans h (hs1_mono 0)⟩
  have h1_1_iff : ∀ n, n ∈ [2, 4, 5, 6, 8, 10, 12, 13, 14, 16, 18] → (n ≤ st'.s1 1 ↔ n ≤ st.s1 1) :=
    fun n hn => ⟨hno_s1_1 n hn, fun h => le_trans h (hs1_mono 1)⟩
  have h2_0_iff : ∀ n, n ∈ [2, 3, 4, 6, 8, 10, 11, 12, 14, 16, 18, 19, 20] → (n ≤ st'.s2 0 ↔ n ≤ st.s2 0) :=
    fun n hn => ⟨hno_s2_0 n hn, fun h => le_trans h (hs2_mono 0)⟩
  have h2_1_iff : ∀ n, n ∈ [2, 4, 6, 7, 8, 10, 12, 14, 15, 16, 18, 20] → (n ≤ st'.s2 1 ↔ n ≤ st.s2 1) :=
    fun n hn => ⟨hno_s2_1 n hn, fun h => le_trans h (hs2_mono 1)⟩
  have hc_iff : ∀ p hp n, n ∈ [2, 3] → (n ≤ st'.sc p hp ↔ n ≤ st.sc p hp) :=
    fun p hp n hn => ⟨hno_sc p hp n hn, fun h => le_trans h (hsc_mono p hp)⟩
  have h1_18 : ∀ i : Fin 2, 18 ≤ st'.s1 i → 18 ≤ st.s1 i := fun i h => by
    rcases Fin.eq_zero_or_eq_succ i with rfl | ⟨j, rfl⟩
    · exact hno_s1_0 18 (by decide) h
    · obtain rfl : j = 0 := Subsingleton.elim j 0; exact hno_s1_1 18 (by decide) h
  have h2_2 : ∀ i : Fin 2, 2 ≤ st'.s2 i → 2 ≤ st.s2 i := fun i h => by
    rcases Fin.eq_zero_or_eq_succ i with rfl | ⟨j, rfl⟩
    · exact hno_s2_0 2 (by decide) h
    · obtain rfl : j = 0 := Subsingleton.elim j 0; exact hno_s2_1 2 (by decide) h
  have h2_20 : ∀ i : Fin 2, 20 ≤ st'.s2 i → 20 ≤ st.s2 i := fun i h => by
    rcases Fin.eq_zero_or_eq_succ i with rfl | ⟨j, rfl⟩
    · exact hno_s2_0 20 (by decide) h
    · obtain rfl : j = 0 := Subsingleton.elim j 0; exact hno_s2_1 20 (by decide) h
  have h1_4p1 : ∀ ph : Fin 5, 4 * ph.val + 1 ≤ st'.s1 (phaseThread ph.val) →
      4 * ph.val + 1 ≤ st.s1 (phaseThread ph.val) := by
    intro ph h; rcases ph with ⟨v, hv⟩
    interval_cases v <;> simp [phaseThread] at h ⊢
    · exact hno_s1_0 1 (by decide) h
    · exact hno_s1_1 5 (by decide) h
    · exact hno_s1_0 9 (by decide) h
    · exact hno_s1_1 13 (by decide) h
    · exact hno_s1_0 17 (by decide) h
  have h1_4b2 : ∀ (i : Fin 2) (b : Fin 4), 4 * b.val + 2 ≤ st'.s1 i → 4 * b.val + 2 ≤ st.s1 i := by
    intro i b h; rcases b with ⟨v, hv⟩
    rcases Fin.eq_zero_or_eq_succ i with rfl | ⟨j, rfl⟩
    · interval_cases v <;> exact hno_s1_0 _ (by simp) h
    · obtain rfl : j = 0 := Subsingleton.elim j 0; interval_cases v <;> exact hno_s1_1 _ (by simp) h
  have h1_4b4 : ∀ (i : Fin 2) (b : Fin 4), 4 * b.val + 4 ≤ st'.s1 i → 4 * b.val + 4 ≤ st.s1 i := by
    intro i b h; rcases b with ⟨v, hv⟩
    rcases Fin.eq_zero_or_eq_succ i with rfl | ⟨j, rfl⟩
    · interval_cases v <;> exact hno_s1_0 _ (by simp) h
    · obtain rfl : j = 0 := Subsingleton.elim j 0; interval_cases v <;> exact hno_s1_1 _ (by simp) h
  have h1_4b5 : ∀ b : Fin 4, 4 * b.val + 5 ≤ st'.s1 (phaseThread (b.val + 1)) →
      4 * b.val + 5 ≤ st.s1 (phaseThread (b.val + 1)) := by
    intro b h; rcases b with ⟨v, hv⟩
    interval_cases v <;> simp [phaseThread] at h ⊢
    · exact hno_s1_1 5 (by decide) h
    · exact hno_s1_0 9 (by decide) h
    · exact hno_s1_1 13 (by decide) h
    · exact hno_s1_0 17 (by decide) h
  have h2_4p3 : ∀ ph : Fin 5, 4 * ph.val + 3 ≤ st'.s2 (phaseThread ph.val) →
      4 * ph.val + 3 ≤ st.s2 (phaseThread ph.val) := by
    intro ph h; rcases ph with ⟨v, hv⟩
    interval_cases v <;> simp [phaseThread] at h ⊢
    · exact hno_s2_0 3 (by decide) h
    · exact hno_s2_1 7 (by decide) h
    · exact hno_s2_0 11 (by decide) h
    · exact hno_s2_1 15 (by decide) h
    · exact hno_s2_0 19 (by decide) h
  have h2_4b4 : ∀ (i : Fin 2) (b : Fin 4), 4 * b.val + 4 ≤ st'.s2 i → 4 * b.val + 4 ≤ st.s2 i := by
    intro i b h; rcases b with ⟨v, hv⟩
    rcases Fin.eq_zero_or_eq_succ i with rfl | ⟨j, rfl⟩
    · interval_cases v <;> exact hno_s2_0 _ (by simp) h
    · obtain rfl : j = 0 := Subsingleton.elim j 0; interval_cases v <;> exact hno_s2_1 _ (by simp) h
  have h2_4b6 : ∀ (i : Fin 2) (b : Fin 4), 4 * b.val + 6 ≤ st'.s2 i → 4 * b.val + 6 ≤ st.s2 i := by
    intro i b h; rcases b with ⟨v, hv⟩
    rcases Fin.eq_zero_or_eq_succ i with rfl | ⟨j, rfl⟩
    · interval_cases v <;> exact hno_s2_0 _ (by simp) h
    · obtain rfl : j = 0 := Subsingleton.elim j 0; interval_cases v <;> exact hno_s2_1 _ (by simp) h
  have h2_4b7 : ∀ b : Fin 4, 4 * b.val + 7 ≤ st'.s2 (phaseThread (b.val + 1)) →
      4 * b.val + 7 ≤ st.s2 (phaseThread (b.val + 1)) := by
    intro b h; rcases b with ⟨v, hv⟩
    interval_cases v <;> simp [phaseThread] at h ⊢
    · exact hno_s2_1 7 (by decide) h
    · exact hno_s2_0 11 (by decide) h
    · exact hno_s2_1 15 (by decide) h
    · exact hno_s2_0 19 (by decide) h
  exact {
    pcInv := hpc'
    sw1_val := by
      simp only [hmem, hinv.sw1_val, h1_0_iff 18 (by decide), h1_1_iff 18 (by decide)]
    sw2_val := by
      simp only [hmem, hinv.sw2_val, h2_0_iff 20 (by decide), h2_1_iff 20 (by decide)]
    k2_after_k1 := fun i hi j => le_trans (hinv.k2_after_k1 i (h2_2 i hi) j) (hs1_mono j)
    cons_after_k2 := fun p hp hsc j => le_trans (hinv.cons_after_k2 p hp (hno_sc p hp 2 (by decide) hsc) j) (hs2_mono j)
    frame_nonwritable := fun y hy => by rw [hmem]; exact hinv.frame_nonwritable y hy
    frame_c_other := fun y hsp hc hno => by rw [hmem]; exact hinv.frame_c_other y hsp hc hno
    c_written := fun p hp y hy => by
      simp only [hmem, hc_iff p hp 3 (by decide)]; exact hinv.c_written p hp y hy
    cons_local := fun p hp hle => by rw [hmem]; exact hinv.cons_local p hp (le_trans (hsc_mono p hp) hle)
    hist_after_p1 := fun h1 h2 => by
      rw [hmem]; exact hinv.hist_after_p1 (hno_s1_0 1 (by decide) h1) (le_trans (hs1_mono 1) h2)
    hist_after_p2 := fun h1 h2 => by
      rw [hmem]; exact hinv.hist_after_p2 (hno_s1_1 5 (by decide) h1) (le_trans (hs1_mono 1) h2)
    hist_after_p4 := fun h1 h2 => by
      rw [hmem]; exact hinv.hist_after_p4 (hno_s1_1 13 (by decide) h1) (le_trans (hs1_mono 0) h2)
    hist_after_p5 := fun h1 => by rw [hmem]; exact hinv.hist_after_p5 (hno_s1_0 17 (by decide) h1)
    padAcc_after_p3 := fun h1 => by rw [hmem]; exact hinv.padAcc_after_p3 (hno_s1_0 9 (by decide) h1)
    rankAcc_after_p3 := fun h1 => by rw [hmem]; exact hinv.rankAcc_after_p3 (hno_s1_0 9 (by decide) h1)
    mpad_after_p3 := fun h1 => by rw [hmem]; exact hinv.mpad_after_p3 (hno_s1_0 9 (by decide) h1)
    sorted_before_p4 := fun h1 => by rw [hmem]; exact hinv.sorted_before_p4 (le_trans (hs1_mono 1) h1)
    sorted_after_p4 := fun h1 h2 => by
      rw [hmem]; exact hinv.sorted_after_p4 (hno_s1_1 13 (by decide) h1) (le_trans (hs1_mono 0) h2)
    sorted_after_p5 := fun h1 => by rw [hmem]; exact hinv.sorted_after_p5 (hno_s1_0 17 (by decide) h1)
    swizRankAcc_after_p1 := fun h1 => by rw [hmem]; exact hinv.swizRankAcc_after_p1 (hno_s2_0 3 (by decide) h1)
    ntilesAcc_after_p1 := fun h1 => by rw [hmem]; exact hinv.ntilesAcc_after_p1 (hno_s2_0 3 (by decide) h1)
    ntilesTmp_after_p1 := fun h1 => by rw [hmem]; exact hinv.ntilesTmp_after_p1 (hno_s2_0 3 (by decide) h1)
    stageHist_after_p2 := fun h1 h2 => by
      rw [hmem]; exact hinv.stageHist_after_p2 (hno_s2_1 7 (by decide) h1) (le_trans (hs2_mono 0) h2)
    stageHist_after_p3 := fun h1 => by rw [hmem]; exact hinv.stageHist_after_p3 (hno_s2_0 11 (by decide) h1)
    offInStage_after_p3 := fun h1 => by rw [hmem]; exact hinv.offInStage_after_p3 (hno_s2_0 11 (by decide) h1)
    stageAcc_after_p4 := fun h1 => by rw [hmem]; exact hinv.stageAcc_after_p4 (hno_s2_1 15 (by decide) h1)
    swiz_before_p5 := fun h1 => by rw [hmem]; exact hinv.swiz_before_p5 (le_trans (hs2_mono 0) h1)
    swiz_after_p5 := fun h1 => by rw [hmem]; exact hinv.swiz_after_p5 (hno_s2_0 19 (by decide) h1)
    onlyAdds1 := fun oc hoc => by
      rw [hhist] at hoc; simp only [List.mem_append, List.mem_singleton] at hoc
      rcases hoc with hoc | rfl
      · exact hinv.onlyAdds1 oc hoc
      · exact segment_onlyAddsTo_of_ne (Set.notMem_empty _)
    onlyAdds2 := fun oc hoc => by
      rw [hhist] at hoc; simp only [List.mem_append, List.mem_singleton] at hoc
      rcases hoc with hoc | rfl
      · exact hinv.onlyAdds2 oc hoc
      · exact segment_onlyAddsTo_of_ne (Set.notMem_empty _)
    k1BarBumps := fun b oc hoc ae hae => by
      rw [hhist] at hoc; simp only [List.mem_append, List.mem_singleton] at hoc
      rcases hoc with hoc | rfl
      · exact hinv.k1BarBumps b oc hoc ae hae
      · simp [Occurrence.event?] at hae
    k2BarBumps := fun b oc hoc ae hae => by
      rw [hhist] at hoc; simp only [List.mem_append, List.mem_singleton] at hoc
      rcases hoc with hoc | rfl
      · exact hinv.k2BarBumps b oc hoc ae hae
      · simp [Occurrence.event?] at hae
    k1Seg_at := fun ph h => by
      obtain ⟨hlt, hm⟩ := hinv.k1Seg_at ph (h1_4p1 ph h)
      rw [hhist]; exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hm⟩
    k1Arr_at := fun i b h => by
      obtain ⟨hlt, hm⟩ := hinv.k1Arr_at i b (h1_4b2 i b h)
      rw [hhist]; exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hm⟩
    k1Wait_at := fun i b h => by
      obtain ⟨hlt, hm, hord⟩ := hinv.k1Wait_at i b (h1_4b4 i b h)
      rw [hhist]; exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hm, hord⟩
    k1Rel_at := fun i h => by
      obtain ⟨hlt, hm⟩ := hinv.k1Rel_at i (h1_18 i h)
      rw [hhist]; exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hm⟩
    k2Acq_at := fun i h => by
      obtain ⟨hlt, hm, hord⟩ := hinv.k2Acq_at i (h2_2 i h)
      rw [hhist]; exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hm, hord⟩
    k2Seg_at := fun ph h => by
      obtain ⟨hlt, hm⟩ := hinv.k2Seg_at ph (h2_4p3 ph h)
      rw [hhist]; exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hm⟩
    k2Arr_at := fun i b h => by
      obtain ⟨hlt, hm⟩ := hinv.k2Arr_at i b (h2_4b4 i b h)
      rw [hhist]; exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hm⟩
    k2Wait_at := fun i b h => by
      obtain ⟨hlt, hm, hord⟩ := hinv.k2Wait_at i b (h2_4b6 i b h)
      rw [hhist]; exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hm, hord⟩
    k2Rel_at := fun i h => by
      obtain ⟨hlt, hm⟩ := hinv.k2Rel_at i (h2_20 i h)
      rw [hhist]; exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hm⟩
    consAcq_at := fun p hp h => by
      obtain ⟨hlt, hm, hord⟩ := hinv.consAcq_at p hp (hno_sc p hp 2 (by decide) h)
      rw [hhist]; exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hm, hord⟩
    consSeg_at := fun p hp h => by
      obtain ⟨hlt, hm⟩ := hinv.consSeg_at p hp (hno_sc p hp 3 (by decide) h)
      rw [hhist]; exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hm⟩
    k1_seg_lt_arr := fun b h => hinv.k1_seg_lt_arr b (h1_4b2 _ b h)
    k1_wait_lt_seg := fun b h => hinv.k1_wait_lt_seg b (h1_4b5 b h)
    k1_seg5_lt_rel0 := fun h => hinv.k1_seg5_lt_rel0 (hno_s1_0 18 (by decide) h)
    k1_wait3_lt_rel1 := fun h => hinv.k1_wait3_lt_rel1 (hno_s1_1 18 (by decide) h)
    k2_acq0_lt_seg0 := fun h => hinv.k2_acq0_lt_seg0 (hno_s2_0 3 (by decide) h)
    k2_seg_lt_arr := fun b h => hinv.k2_seg_lt_arr b (h2_4b4 _ b h)
    k2_wait_lt_seg := fun b h => hinv.k2_wait_lt_seg b (h2_4b7 b h)
    k2_seg5_lt_rel0 := fun h => hinv.k2_seg5_lt_rel0 (hno_s2_0 20 (by decide) h)
    k2_wait3_lt_rel1 := fun h => hinv.k2_wait3_lt_rel1 (hno_s2_1 20 (by decide) h)
    cons_acq_lt_seg := fun p hp h => hinv.cons_acq_lt_seg p hp (hno_sc p hp 3 (by decide) h)
    k1Arr_uniq := fun i b idx oc hlt hget hev => by
      rw [hhist] at hlt hget; simp only [List.length_append, List.length_singleton] at hlt
      by_cases hlt' : idx < f.history.length
      · rw [getElem?_append_old hlt'] at hget
        obtain ⟨hs, heq⟩ := hinv.k1Arr_uniq i b idx oc hlt' hget hev
        exact ⟨le_trans hs (hs1_mono i), heq⟩
      · have hidx : idx = f.history.length := by omega
        subst hidx; rw [getElem?_append_new] at hget; cases hget; simp [Occurrence.event?] at hev
    k2Arr_uniq := fun i b idx oc hlt hget hev => by
      rw [hhist] at hlt hget; simp only [List.length_append, List.length_singleton] at hlt
      by_cases hlt' : idx < f.history.length
      · rw [getElem?_append_old hlt'] at hget
        obtain ⟨hs, heq⟩ := hinv.k2Arr_uniq i b idx oc hlt' hget hev
        exact ⟨le_trans hs (hs2_mono i), heq⟩
      · have hidx : idx = f.history.length := by omega
        subst hidx; rw [getElem?_append_new] at hget; cases hget; simp [Occurrence.event?] at hev
    access_class := fun idx oc p k m hlt hget hacc => by
      rw [hhist] at hlt hget; simp only [List.length_append, List.length_singleton] at hlt
      by_cases hlt' : idx < f.history.length
      · rw [getElem?_append_old hlt'] at hget
        rcases hinv.access_class idx oc p k m hlt' hget hacc with h1 | ⟨hs1, hs2, hrest⟩
        · exact Or.inl h1
        · refine Or.inr ⟨hs1, hs2, ?_⟩
          rcases hrest with ⟨ph, hph, hid⟩ | ⟨ph, hph, hid⟩ | ⟨q, hq, hsq, hid, hcw⟩
          · exact Or.inl ⟨ph, le_trans hph (hs1_mono _), hid⟩
          · exact Or.inr (Or.inl ⟨ph, le_trans hph (hs2_mono _), hid⟩)
          · exact Or.inr (Or.inr ⟨q, hq, le_trans hsq (hsc_mono q hq), hid, hcw⟩)
      · have hidx : idx = f.history.length := by omega
        subst hidx; rw [getElem?_append_new] at hget; cases hget
        exact absurd hacc noopSeg_no_access
  }

/-- Bounded `padAcc`/`rankAcc` produce the exact same `runK1ScatterMap` result as unbounded
`ntokensPadByExpertAccFrom` / `ntokensByExpertByRankAccFrom` whenever `ValidTopkIds` holds. -/
theorem runK1ScatterMap_congr {cfg : RoutingConfig} {topkIds : Nat → Nat}
    {pad₁ pad₂ : Nat → Nat} {rank₁ rank₂ : Nat → Nat → Nat}
    {initHist : Hist} {sched : List (Fin cfg.M)}
    (hvalid : ValidTopkIds cfg topkIds)
    (hpad : ∀ e < cfg.numExperts, pad₁ e = pad₂ e)
    (hrank : ∀ e < cfg.numExperts, ∀ r < cfg.tpSize, rank₁ e r = rank₂ e r) :
    runK1ScatterMap cfg topkIds pad₁ rank₁ initHist sched =
      runK1ScatterMap cfg topkIds pad₂ rank₂ initHist sched := by
  suffices ∀ (acc : Hist × (Nat → Option Int)),
      sched.foldl (k1ScatterMapStep cfg topkIds pad₁ rank₁) acc =
      sched.foldl (k1ScatterMapStep cfg topkIds pad₂ rank₂) acc from this (initHist, fun _ => none)
  induction sched with
  | nil => intro acc; rfl
  | cons t ts ih =>
    intro acc
    simp only [List.foldl_cons]
    have he : topkIds t.val < cfg.numExperts := hvalid t.val t.isLt
    have hr : cfg.rankOf t.val < cfg.tpSize := cfg.rankOf_lt t.isLt
    have hp : (if topkIds t.val = 0 then 0 else pad₁ (topkIds t.val - 1)) =
        (if topkIds t.val = 0 then 0 else pad₂ (topkIds t.val - 1)) := by
      split_ifs with hz; · rfl
      · exact hpad _ (by omega)
    have hrk : (if cfg.rankOf t.val = 0 then 0 else rank₁ (topkIds t.val) (cfg.rankOf t.val - 1)) =
        (if cfg.rankOf t.val = 0 then 0 else rank₂ (topkIds t.val) (cfg.rankOf t.val - 1)) := by
      split_ifs with hz; · rfl
      · exact hrank _ he _ (by omega)
    have hstep : k1ScatterMapStep cfg topkIds pad₁ rank₁ acc t =
        k1ScatterMapStep cfg topkIds pad₂ rank₂ acc t := by
      unfold k1ScatterMapStep; dsimp only; rw [hp, hrk]
    rw [hstep]
    exact ih _

/-- Equal histograms for `schedHist` and `schedScatter` when both are atomic schedules. -/
theorem k1_hist_eq (cfg : RoutingConfig) (topkIds : Nat → Nat) (stale : Nat → Int)
    (schedHist schedScatter : List (Fin cfg.M))
    (hHist : IsAtomicSchedule cfg.M schedHist) (hScatter : IsAtomicSchedule cfg.M schedScatter) :
    runHistPhase cfg topkIds schedHist =
      (runCalcSortedGatherIndex cfg topkIds stale schedHist schedScatter).1 ∧
    runHistPhase cfg topkIds schedScatter =
      (runCalcSortedGatherIndex cfg topkIds stale schedHist schedScatter).1 := by
  have h1 : runHistPhase cfg topkIds schedHist = countBucket cfg topkIds := by
    funext r e; exact histPhase_order_independent cfg topkIds schedHist hHist r e
  have h2 : runHistPhase cfg topkIds schedScatter = countBucket cfg topkIds := by
    funext r e; exact histPhase_order_independent cfg topkIds schedScatter hScatter r e
  have h3 : (runCalcSortedGatherIndex cfg topkIds stale schedHist schedScatter).1 =
      runHistPhase cfg topkIds schedScatter := by
    unfold runCalcSortedGatherIndex runScatterPhase
    have hf := (runK1ScatterMap_eq_foldl cfg topkIds
      (ntokensPadByExpertAccFrom cfg (runHistPhase cfg topkIds schedHist))
      (ntokensByExpertByRankAccFrom (runHistPhase cfg topkIds schedHist))
      (fun _ _ => 0)
      (padInitBuffer (mPadFrom cfg (runHistPhase cfg topkIds schedHist)) stale)
      schedScatter).1
    rw [← hf]
    exact runK1ScatterMap_fst cfg topkIds _ _ (fun _ _ => 0) schedScatter
  exact ⟨by rw [h3, h1, h2], h3.symm⟩

/-- Helper: `HistIdx` update for K1 active phase `ph : Fin 5`. -/
abbrev HistIdx.setK1Seg {gridSize : Nat} (hi : HistIdx gridSize) (ph : Fin 5) (idx : Nat) :
    HistIdx gridSize :=
  { hi with k1Seg := Function.update hi.k1Seg ph idx }

/-- Helper: `HistIdx` update for K2 active phase `ph : Fin 5`. -/
abbrev HistIdx.setK2Seg {gridSize : Nat} (hi : HistIdx gridSize) (ph : Fin 5) (idx : Nat) :
    HistIdx gridSize :=
  { hi with k2Seg := Function.update hi.k2Seg ph idx }

/-- Helper: `StreamInvAt` preservation for ANY K1 active phase `ph : Fin 5` (`k1Phase1..k1Phase5`),
factoring out all 25 history fields and stream/K2/consumer invariants once. -/
theorem streamInv_step_k1_active_helper
    {cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      rank symm reach w σ₀ schedHist schedScatter schedSwiz x r f f' st hi}
    {ph : Fin 5} {R W : Set Addr}
    (hinv : StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r f st hi)
    (hs : st.s1 (phaseThread ph.val) = 4 * ph.val)
    (hpc' : PCInvAt B rank (cfg.numBlockM * ((N + BN - 1) / BN))
      (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
        rank symm reach w) f'
      ⟨Function.update st.s1 (phaseThread ph.val) (4 * ph.val + 1), st.s2, st.sc⟩)
    (hhist : f'.history = f.history ++ [.segment (k1Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) (phaseThread ph.val)) R W])
    (hno_stream : ∀ p ∈ R ∪ W, p.region ≠ B.stream1 ∧ p.region ≠ B.stream2)
    (hcell_other : ∀ p : Addr, (p.space ≠ .global rank ∨
      (p.region ≠ B.hist ∧ p.region ≠ B.padAcc ∧ p.region ≠ B.rankAcc ∧ p.region ≠ B.mpad ∧ p.region ≠ B.sorted)) →
      f'.mem.cell p = f.mem.cell p)
    (hB : B.Valid)
    (hloc : ∀ q, DistState.SameLocal (gridAgent rank q) f.mem f'.mem)
    (hh1 : 1 ≤ Function.update st.s1 (phaseThread ph.val) (4 * ph.val + 1) 0 →
      Function.update st.s1 (phaseThread ph.val) (4 * ph.val + 1) 1 ≤ 4 →
      histOf cfg B rank f'.mem = fun _ _ => 0)
    (hh2 : 5 ≤ Function.update st.s1 (phaseThread ph.val) (4 * ph.val + 1) 1 →
      Function.update st.s1 (phaseThread ph.val) (4 * ph.val + 1) 1 ≤ 12 →
      histOf cfg B rank f'.mem = (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1)
    (hh4 : 13 ≤ Function.update st.s1 (phaseThread ph.val) (4 * ph.val + 1) 1 →
      Function.update st.s1 (phaseThread ph.val) (4 * ph.val + 1) 0 ≤ 16 →
      histOf cfg B rank f'.mem = fun _ _ => 0)
    (hh5 : 17 ≤ Function.update st.s1 (phaseThread ph.val) (4 * ph.val + 1) 0 →
      histOf cfg B rank f'.mem = (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1)
    (hpad3 : 9 ≤ Function.update st.s1 (phaseThread ph.val) (4 * ph.val + 1) 0 →
      ∀ e < cfg.numExperts, padAccOf cfg B rank f'.mem e = ntokensPadByExpertAccFrom cfg
        (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1 e)
    (hrank3 : 9 ≤ Function.update st.s1 (phaseThread ph.val) (4 * ph.val + 1) 0 →
      ∀ e < cfg.numExperts, ∀ r' < cfg.tpSize, rankAccOf cfg B rank f'.mem e r' = ntokensByExpertByRankAccFrom
        (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1 e r')
    (hmp3 : 9 ≤ Function.update st.s1 (phaseThread ph.val) (4 * ph.val + 1) 0 →
      readCellNat f'.mem rank B.mpad 0 = mPadFrom cfg
        (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1)
    (hsb4 : Function.update st.s1 (phaseThread ph.val) (4 * ph.val + 1) 1 ≤ 12 →
      readCellInt f'.mem rank B.sorted = readCellInt σ₀ rank B.sorted)
    (hsa4 : 13 ≤ Function.update st.s1 (phaseThread ph.val) (4 * ph.val + 1) 1 →
      Function.update st.s1 (phaseThread ph.val) (4 * ph.val + 1) 0 ≤ 16 →
      readCellInt f'.mem rank B.sorted = fun o =>
        if o < mPadFrom cfg (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1
        then padSentinel else readCellInt σ₀ rank B.sorted o)
    (hsa5 : 17 ≤ Function.update st.s1 (phaseThread ph.val) (4 * ph.val + 1) 0 →
      readCellInt f'.mem rank B.sorted = (runRoutingAndSwizzle cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted)
        (staleSwizOf σ₀ rank B) swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwiz).1) :
    StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r f'
      ⟨Function.update st.s1 (phaseThread ph.val) (4 * ph.val + 1), st.s2, st.sc⟩
      (hi.setK1Seg ph f.history.length) := by
  let s1' := Function.update st.s1 (phaseThread ph.val) (4 * ph.val + 1)
  have hs1_mono : ∀ i, st.s1 i ≤ s1' i := fun i => by
    dsimp only [s1']; by_cases h : i = phaseThread ph.val
    · subst h; rw [Function.update_self]; omega
    · rw [Function.update_of_ne h]
  have hs1_18 : ∀ i, 18 ≤ s1' i ↔ 18 ≤ st.s1 i := fun i => by
    dsimp only [s1']; by_cases h : i = phaseThread ph.val
    · subst h; rw [Function.update_self]; have := ph.isLt; omega
    · rw [Function.update_of_ne h]
  have hs1_4b2 : ∀ (i : Fin 2) (b : Fin 4), 4 * b.val + 2 ≤ s1' i ↔ 4 * b.val + 2 ≤ st.s1 i := fun i b => by
    dsimp only [s1']; by_cases h : i = phaseThread ph.val
    · subst h; rw [Function.update_self]; omega
    · rw [Function.update_of_ne h]
  have hs1_4b4 : ∀ (i : Fin 2) (b : Fin 4), 4 * b.val + 4 ≤ s1' i ↔ 4 * b.val + 4 ≤ st.s1 i := fun i b => by
    dsimp only [s1']; by_cases h : i = phaseThread ph.val
    · subst h; rw [Function.update_self]; omega
    · rw [Function.update_of_ne h]
  have hcell_k2 : ∀ r ∈ [B.c, B.swizRankAcc, B.ntilesAcc, B.ntilesTmp, B.stageHist, B.offInStage,
      B.stageAcc, B.experts, B.tiled, B.segS, B.segE, B.ntiles, B.stream1, B.stream2],
      ∀ o, f'.mem.cell ⟨.global rank, r, o⟩ = f.mem.cell ⟨.global rank, r, o⟩ := by
    intro r hr o
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
    rcases hr with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
    · exact hcell_other _ (Or.inr ⟨hB.ne_of_idx 2 8, hB.ne_of_idx 2 9, hB.ne_of_idx 2 10, hB.ne_of_idx 2 11, hB.ne_of_idx 2 3⟩)
    · exact hcell_other _ (Or.inr ⟨hB.ne_of_idx 12 8, hB.ne_of_idx 12 9, hB.ne_of_idx 12 10, hB.ne_of_idx 12 11, hB.ne_of_idx 12 3⟩)
    · exact hcell_other _ (Or.inr ⟨hB.ne_of_idx 13 8, hB.ne_of_idx 13 9, hB.ne_of_idx 13 10, hB.ne_of_idx 13 11, hB.ne_of_idx 13 3⟩)
    · exact hcell_other _ (Or.inr ⟨hB.ne_of_idx 14 8, hB.ne_of_idx 14 9, hB.ne_of_idx 14 10, hB.ne_of_idx 14 11, hB.ne_of_idx 14 3⟩)
    · exact hcell_other _ (Or.inr ⟨hB.ne_of_idx 15 8, hB.ne_of_idx 15 9, hB.ne_of_idx 15 10, hB.ne_of_idx 15 11, hB.ne_of_idx 15 3⟩)
    · exact hcell_other _ (Or.inr ⟨hB.ne_of_idx 16 8, hB.ne_of_idx 16 9, hB.ne_of_idx 16 10, hB.ne_of_idx 16 11, hB.ne_of_idx 16 3⟩)
    · exact hcell_other _ (Or.inr ⟨hB.ne_of_idx 17 8, hB.ne_of_idx 17 9, hB.ne_of_idx 17 10, hB.ne_of_idx 17 11, hB.ne_of_idx 17 3⟩)
    · exact hcell_other _ (Or.inr ⟨hB.ne_of_idx 4 8, hB.ne_of_idx 4 9, hB.ne_of_idx 4 10, hB.ne_of_idx 4 11, hB.ne_of_idx 4 3⟩)
    · exact hcell_other _ (Or.inr ⟨hB.ne_of_idx 5 8, hB.ne_of_idx 5 9, hB.ne_of_idx 5 10, hB.ne_of_idx 5 11, hB.ne_of_idx 5 3⟩)
    · exact hcell_other _ (Or.inr ⟨hB.ne_of_idx 18 8, hB.ne_of_idx 18 9, hB.ne_of_idx 18 10, hB.ne_of_idx 18 11, hB.ne_of_idx 18 3⟩)
    · exact hcell_other _ (Or.inr ⟨hB.ne_of_idx 19 8, hB.ne_of_idx 19 9, hB.ne_of_idx 19 10, hB.ne_of_idx 19 11, hB.ne_of_idx 19 3⟩)
    · exact hcell_other _ (Or.inr ⟨hB.ne_of_idx 6 8, hB.ne_of_idx 6 9, hB.ne_of_idx 6 10, hB.ne_of_idx 6 11, hB.ne_of_idx 6 3⟩)
    · exact hcell_other _ (Or.inr ⟨hB.ne_of_idx 20 8, hB.ne_of_idx 20 9, hB.ne_of_idx 20 10, hB.ne_of_idx 20 11, hB.ne_of_idx 20 3⟩)
    · exact hcell_other _ (Or.inr ⟨hB.ne_of_idx 21 8, hB.ne_of_idx 21 9, hB.ne_of_idx 21 10, hB.ne_of_idx 21 11, hB.ne_of_idx 21 3⟩)
  have hcell_c : ∀ y : Addr, y.space = .global rank → y.region = B.c → f'.mem.cell y = f.mem.cell y := by
    rintro ⟨sp, rg, o⟩ hsp hrg; simp only at hsp hrg; subst hsp hrg
    exact hcell_k2 B.c (by simp) o
  exact {
    pcInv := hpc'
    sw1_val := by
      rw [show f'.mem.cell (streamWord1 B rank) = f.mem.cell (streamWord1 B rank) from hcell_k2 B.stream1 (by simp) 0]
      change _ = some ((if 18 ≤ s1' 0 then 1 else 0) + (if 18 ≤ s1' 1 then 1 else 0))
      simp only [hinv.sw1_val, hs1_18 0, hs1_18 1]
    sw2_val := by
      rw [show f'.mem.cell (streamWord2 B rank) = f.mem.cell (streamWord2 B rank) from hcell_k2 B.stream2 (by simp) 0]
      exact hinv.sw2_val
    k2_after_k1 := fun i hi j => le_trans (hinv.k2_after_k1 i hi j) (hs1_mono j)
    cons_after_k2 := hinv.cons_after_k2
    frame_nonwritable := fun y hy => by
      rcases hy with hsp | hnw
      · rw [hcell_other y (Or.inl hsp)]; exact hinv.frame_nonwritable y (Or.inl hsp)
      · rw [hcell_other y (Or.inr ⟨fun h => by simp [WritableRegion, h] at hnw,
            fun h => by simp [WritableRegion, h] at hnw,
            fun h => by simp [WritableRegion, h] at hnw,
            fun h => by simp [WritableRegion, h] at hnw,
            fun h => by simp [WritableRegion, h] at hnw⟩)]
        exact hinv.frame_nonwritable y (Or.inr hnw)
    frame_c_other := fun y hsp hc hno => by rw [hcell_c y hsp hc]; exact hinv.frame_c_other y hsp hc hno
    c_written := fun p hp y hy => by rw [hcell_c y hy.1 hy.2.1]; exact hinv.c_written p hp y hy
    cons_local := fun p hp hle => sameLocal_trans (hinv.cons_local p hp hle) (hloc p)
    hist_after_p1 := hh1, hist_after_p2 := hh2, hist_after_p4 := hh4, hist_after_p5 := hh5
    padAcc_after_p3 := hpad3, rankAcc_after_p3 := hrank3, mpad_after_p3 := hmp3
    sorted_before_p4 := hsb4, sorted_after_p4 := hsa4, sorted_after_p5 := hsa5
    swizRankAcc_after_p1 := fun h e he r' hr' => by
      have hc : swizRankAccOf cfg B rank f'.mem e r' = swizRankAccOf cfg B rank f.mem e r' := by
        unfold swizRankAccOf; simp only [he, hr', and_self, ↓reduceIte]
        exact readCellNat_eq_of_cell (hcell_k2 B.swizRankAcc (by simp) _)
      rw [hc]; exact hinv.swizRankAcc_after_p1 h e he r' hr'
    ntilesAcc_after_p1 := fun h e he => by
      have hc : ntilesAccOf cfg B rank f'.mem e = ntilesAccOf cfg B rank f.mem e := by
        unfold ntilesAccOf; simp only [he, ↓reduceIte]
        exact readCellNat_eq_of_cell (hcell_k2 B.ntilesAcc (by simp) _)
      rw [hc]; exact hinv.ntilesAcc_after_p1 h e he
    ntilesTmp_after_p1 := fun h => by
      rw [readCellNat_eq_of_cell (hcell_k2 B.ntilesTmp (by simp) 0)]; exact hinv.ntilesTmp_after_p1 h
    stageHist_after_p2 := fun h1 h2 => by
      have hc : stageHistOf cfg B rank f'.mem = stageHistOf cfg B rank f.mem := by
        funext e s; unfold stageHistOf
        split_ifs
        · exact readCellNat_eq_of_cell (hcell_k2 B.stageHist (by simp) _)
        · rfl
      rw [hc]; exact hinv.stageHist_after_p2 h1 h2
    stageHist_after_p3 := fun h e he s hs' => by
      have hc : stageHistOf cfg B rank f'.mem e s = stageHistOf cfg B rank f.mem e s := by
        unfold stageHistOf; simp only [he, hs', and_self, ↓reduceIte]
        exact readCellNat_eq_of_cell (hcell_k2 B.stageHist (by simp) _)
      rw [hc]; exact hinv.stageHist_after_p3 h e he s hs'
    offInStage_after_p3 := fun h u hu => by
      rw [readCellNat_eq_of_cell (hcell_k2 B.offInStage (by simp) u)]; exact hinv.offInStage_after_p3 h u hu
    stageAcc_after_p4 := fun h e he s hs' => by
      have hc : stageAccOf cfg B rank f'.mem e s = stageAccOf cfg B rank f.mem e s := by
        unfold stageAccOf; simp only [he, hs', and_self, ↓reduceIte]
        exact readCellNat_eq_of_cell (hcell_k2 B.stageAcc (by simp) _)
      rw [hc]; exact hinv.stageAcc_after_p4 h e he s hs'
    swiz_before_p5 := fun h => by
      have hc : staleSwizOf f'.mem rank B = staleSwizOf f.mem rank B := by
        unfold staleSwizOf; congr 1
        · funext o; exact readCellInt_eq_of_cell (hcell_k2 B.experts (by simp) o)
        · funext o; exact readCellInt_eq_of_cell (hcell_k2 B.tiled (by simp) o)
        · funext o; exact readCellInt_eq_of_cell (hcell_k2 B.segS (by simp) o)
        · funext o; exact readCellInt_eq_of_cell (hcell_k2 B.segE (by simp) o)
      rw [hc]; exact hinv.swiz_before_p5 h
    swiz_after_p5 := fun h => by
      obtain ⟨h1, h2, h3, h4, h5⟩ := hinv.swiz_after_p5 h
      exact ⟨(funext fun o => readCellInt_eq_of_cell (hcell_k2 B.experts (by simp) o)).trans h1,
             (funext fun o => readCellInt_eq_of_cell (hcell_k2 B.tiled (by simp) o)).trans h2,
             (funext fun o => readCellInt_eq_of_cell (hcell_k2 B.segS (by simp) o)).trans h3,
             (funext fun o => readCellInt_eq_of_cell (hcell_k2 B.segE (by simp) o)).trans h4,
             (readCellInt_eq_of_cell (hcell_k2 B.ntiles (by simp) 0)).trans h5⟩
    onlyAdds1 := fun oc hoc => by
      rw [hhist] at hoc; simp only [List.mem_append, List.mem_singleton] at hoc
      rcases hoc with hoc | rfl
      · exact hinv.onlyAdds1 oc hoc
      · exact segment_onlyAddsTo_of_ne (fun hm => (hno_stream _ (Or.inr hm)).1 rfl)
    onlyAdds2 := fun oc hoc => by
      rw [hhist] at hoc; simp only [List.mem_append, List.mem_singleton] at hoc
      rcases hoc with hoc | rfl
      · exact hinv.onlyAdds2 oc hoc
      · exact segment_onlyAddsTo_of_ne (fun hm => (hno_stream _ (Or.inr hm)).2 rfl)
    k1BarBumps := fun b oc hoc ae hae => by
      rw [hhist] at hoc; simp only [List.mem_append, List.mem_singleton] at hoc
      rcases hoc with hoc | rfl
      · exact hinv.k1BarBumps b oc hoc ae hae
      · simp [Occurrence.event?] at hae
    k2BarBumps := fun b oc hoc ae hae => by
      rw [hhist] at hoc; simp only [List.mem_append, List.mem_singleton] at hoc
      rcases hoc with hoc | rfl
      · exact hinv.k2BarBumps b oc hoc ae hae
      · simp [Occurrence.event?] at hae
    k1Seg_at := fun ph' h => by
      dsimp only [HistIdx.setK1Seg]
      by_cases heq : ph' = ph
      · subst heq; rw [Function.update_self, hhist]
        exact ⟨by simp, R, W, getElem?_append_new _ _⟩
      · rw [Function.update_of_ne heq]
        have hprev : 4 * ph'.val + 1 ≤ st.s1 (phaseThread ph'.val) := by
          change 4 * ph'.val + 1 ≤ s1' (phaseThread ph'.val) at h
          dsimp only [s1'] at h
          by_cases ht : phaseThread ph'.val = phaseThread ph.val
          · rw [ht, Function.update_self] at h
            rw [ht, hs]
            have hne : ph'.val ≠ ph.val := fun e => heq (Fin.ext e)
            omega
          · rw [Function.update_of_ne ht] at h; exact h
        obtain ⟨hlt, hm⟩ := hinv.k1Seg_at ph' hprev
        rw [hhist]; exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hm⟩
    k1Arr_at := fun i b h => by
      obtain ⟨hlt, hm⟩ := hinv.k1Arr_at i b ((hs1_4b2 i b).mp h)
      rw [hhist]; exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hm⟩
    k1Wait_at := fun i b h => by
      obtain ⟨hlt, hm, hord⟩ := hinv.k1Wait_at i b ((hs1_4b4 i b).mp h)
      rw [hhist]; exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hm, hord⟩
    k1Rel_at := fun i h => by
      obtain ⟨hlt, hm⟩ := hinv.k1Rel_at i ((hs1_18 i).mp h)
      rw [hhist]; exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hm⟩
    k2Acq_at := fun i h => by
      obtain ⟨hlt, hm, hord⟩ := hinv.k2Acq_at i h
      rw [hhist]; exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hm, hord⟩
    k2Seg_at := fun ph' h => by
      obtain ⟨hlt, hm⟩ := hinv.k2Seg_at ph' h
      rw [hhist]; exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hm⟩
    k2Arr_at := fun i b h => by
      obtain ⟨hlt, hm⟩ := hinv.k2Arr_at i b h
      rw [hhist]; exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hm⟩
    k2Wait_at := fun i b h => by
      obtain ⟨hlt, hm, hord⟩ := hinv.k2Wait_at i b h
      rw [hhist]; exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hm, hord⟩
    k2Rel_at := fun i h => by
      obtain ⟨hlt, hm⟩ := hinv.k2Rel_at i h
      rw [hhist]; exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hm⟩
    consAcq_at := fun p hp h => by
      obtain ⟨hlt, hm, hord⟩ := hinv.consAcq_at p hp h
      rw [hhist]; exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hm, hord⟩
    consSeg_at := fun p hp h => by
      obtain ⟨hlt, hm⟩ := hinv.consSeg_at p hp h
      rw [hhist]; exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hm⟩
    k1_seg_lt_arr := fun b h => by
      have hprev := (hs1_4b2 (phaseThread b.val) b).mp h
      have hne : (⟨b.val, by omega⟩ : Fin 5) ≠ ph := by
        intro heq; have hval : b.val = ph.val := congrArg Fin.val heq
        rw [hval] at hprev; omega
      dsimp only [HistIdx.setK1Seg]; rw [Function.update_of_ne hne]
      exact hinv.k1_seg_lt_arr b hprev
    k1_wait_lt_seg := fun b h => by
      dsimp only [HistIdx.setK1Seg]
      by_cases heq : (⟨b.val + 1, by omega⟩ : Fin 5) = ph
      · rw [heq, Function.update_self]
        have hval : b.val + 1 = ph.val := congrArg Fin.val heq
        have h4 : 4 * b.val + 4 ≤ st.s1 (phaseThread (b.val + 1)) := by rw [hval]; omega
        exact (hinv.k1Wait_at (phaseThread (b.val + 1)) b h4).1
      · rw [Function.update_of_ne heq]
        have hprev : 4 * b.val + 5 ≤ st.s1 (phaseThread (b.val + 1)) := by
          change 4 * b.val + 5 ≤ s1' (phaseThread (b.val + 1)) at h
          dsimp only [s1'] at h
          by_cases ht : phaseThread (b.val + 1) = phaseThread ph.val
          · rw [ht, Function.update_self] at h
            rw [ht, hs]
            have hne : b.val + 1 ≠ ph.val := fun e => heq (Fin.ext e)
            omega
          · rw [Function.update_of_ne ht] at h; exact h
        exact hinv.k1_wait_lt_seg b hprev
    k1_seg5_lt_rel0 := fun h => by
      have hprev := (hs1_18 0).mp h
      have hne : (⟨4, by decide⟩ : Fin 5) ≠ ph := by
        intro heq; subst heq; simp [phaseThread] at hs; omega
      dsimp only [HistIdx.setK1Seg]; rw [Function.update_of_ne hne]
      exact hinv.k1_seg5_lt_rel0 hprev
    k1_wait3_lt_rel1 := fun h => hinv.k1_wait3_lt_rel1 ((hs1_18 1).mp h)
    k2_acq0_lt_seg0 := hinv.k2_acq0_lt_seg0
    k2_seg_lt_arr := hinv.k2_seg_lt_arr
    k2_wait_lt_seg := hinv.k2_wait_lt_seg
    k2_seg5_lt_rel0 := hinv.k2_seg5_lt_rel0
    k2_wait3_lt_rel1 := hinv.k2_wait3_lt_rel1
    cons_acq_lt_seg := hinv.cons_acq_lt_seg
    k1Arr_uniq := fun i b idx oc hlt hget hev => by
      rw [hhist] at hlt hget; simp only [List.length_append, List.length_singleton] at hlt
      by_cases hlt' : idx < f.history.length
      · rw [getElem?_append_old hlt'] at hget
        obtain ⟨hs', heq⟩ := hinv.k1Arr_uniq i b idx oc hlt' hget hev
        exact ⟨le_trans hs' (hs1_mono i), heq⟩
      · have hidx : idx = f.history.length := by omega
        subst hidx; rw [getElem?_append_new] at hget; cases hget; simp [Occurrence.event?] at hev
    k2Arr_uniq := fun i b idx oc hlt hget hev => by
      rw [hhist] at hlt hget; simp only [List.length_append, List.length_singleton] at hlt
      by_cases hlt' : idx < f.history.length
      · rw [getElem?_append_old hlt'] at hget
        exact hinv.k2Arr_uniq i b idx oc hlt' hget hev
      · have hidx : idx = f.history.length := by omega
        subst hidx; rw [getElem?_append_new] at hget; cases hget; simp [Occurrence.event?] at hev
    access_class := fun idx oc p k m hlt hget hacc => by
      rw [hhist] at hlt hget; simp only [List.length_append, List.length_singleton] at hlt
      by_cases hlt' : idx < f.history.length
      · rw [getElem?_append_old hlt'] at hget
        rcases hinv.access_class idx oc p k m hlt' hget hacc with h1 | ⟨hs1, hs2, hrest⟩
        · exact Or.inl h1
        · refine Or.inr ⟨hs1, hs2, ?_⟩
          rcases hrest with ⟨ph', hph', hid⟩ | ⟨ph', hph', hid⟩ | ⟨q, hq, hsq, hid, hcw⟩
          · have hne : ph' ≠ ph := by intro heq; subst heq; omega
            exact Or.inl ⟨ph', le_trans hph' (hs1_mono _), by dsimp only [HistIdx.setK1Seg]; rw [Function.update_of_ne hne]; exact hid⟩
          · exact Or.inr (Or.inl ⟨ph', hph', hid⟩)
          · exact Or.inr (Or.inr ⟨q, hq, hsq, hid, hcw⟩)
      · have hidx : idx = f.history.length := by omega
        subst hidx; rw [getElem?_append_new] at hget; cases hget
        obtain ⟨_, hmem⟩ := segment_access_iff.mp hacc
        have hpin : p ∈ R ∪ W := by rcases hmem with ⟨_, hr⟩ | ⟨_, hw⟩; { exact Or.inl hr }; { exact Or.inr hw }
        obtain ⟨hns1, hns2⟩ := hno_stream p hpin
        refine Or.inr ⟨hns1, hns2, Or.inl ⟨ph, ?_, ?_⟩⟩
        · change 4 * ph.val + 1 ≤ s1' (phaseThread ph.val); simp [s1']
        · dsimp only [HistIdx.setK1Seg]; rw [Function.update_self]
  }

/-- Helper: `StreamInvAt` preservation for ANY K2 active phase `ph : Fin 5` (`k2Phase1..k2Phase5`),
factoring out all 25 history fields and K1/stream/consumer invariants once. -/
theorem streamInv_step_k2_active_helper
    {cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      rank symm reach w σ₀ schedHist schedScatter schedSwiz x r f f' st hi}
    {ph : Fin 5} {R W : Set Addr}
    (hinv : StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r f st hi)
    (hs : st.s2 (phaseThread ph.val) = 4 * ph.val + 2)
    (hpc' : PCInvAt B rank (cfg.numBlockM * ((N + BN - 1) / BN))
      (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
        rank symm reach w) f'
      ⟨st.s1, Function.update st.s2 (phaseThread ph.val) (4 * ph.val + 3), st.sc⟩)
    (hhist : f'.history = f.history ++ [.segment (k2Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) (phaseThread ph.val)) R W])
    (hno_stream : ∀ p ∈ R ∪ W, p.region ≠ B.stream1 ∧ p.region ≠ B.stream2)
    (hcell_other : ∀ p : Addr, (p.space ≠ .global rank ∨
      (p.region ≠ B.swizRankAcc ∧ p.region ≠ B.ntilesAcc ∧ p.region ≠ B.ntilesTmp ∧
       p.region ≠ B.stageHist ∧ p.region ≠ B.offInStage ∧ p.region ≠ B.stageAcc ∧
       p.region ≠ B.experts ∧ p.region ≠ B.tiled ∧ p.region ≠ B.segS ∧
       p.region ≠ B.segE ∧ p.region ≠ B.ntiles)) →
      f'.mem.cell p = f.mem.cell p)
    (hB : B.Valid)
    (hloc : ∀ q, DistState.SameLocal (gridAgent rank q) f.mem f'.mem)
    (hswR : 3 ≤ Function.update st.s2 (phaseThread ph.val) (4 * ph.val + 3) 0 →
      ∀ e < cfg.numExperts, ∀ r' < cfg.tpSize,
        swizRankAccOf cfg B rank f'.mem e r' = ntokensByExpertByRankAccFrom
          (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1 e r')
    (hntA : 3 ≤ Function.update st.s2 (phaseThread ph.val) (4 * ph.val + 3) 0 →
      ∀ e < cfg.numExperts, ntilesAccOf cfg B rank f'.mem e = ntilesByExpertAccFrom cfg
        (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1 e)
    (hntT : 3 ≤ Function.update st.s2 (phaseThread ph.val) (4 * ph.val + 3) 0 →
      readCellNat f'.mem rank B.ntilesTmp 0 = ntilesFrom cfg
        (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1)
    (hsh2 : 7 ≤ Function.update st.s2 (phaseThread ph.val) (4 * ph.val + 3) 1 →
      Function.update st.s2 (phaseThread ph.val) (4 * ph.val + 3) 0 ≤ 10 →
      stageHistOf cfg B rank f'.mem = fun _ _ => 0)
    (hsh3 : 11 ≤ Function.update st.s2 (phaseThread ph.val) (4 * ph.val + 3) 0 →
      ∀ e < cfg.numExperts, ∀ s < cfg.tpSize,
        stageHistOf cfg B rank f'.mem e s =
          (let h := (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1
           let accTiles := ntilesByExpertAccFrom cfg h
           let accRank := ntokensByExpertByRankAccFrom h
           let bOf := fun u => bisectRightWithOffset accTiles u cfg.numExperts
           let expOf := fun u => (bOf u).1
           let stgOf := fun u => (getTileStage (bOf u).2.2 swizRank cfg.tpSize localTpSize cfg.tileSizeM (accRank (expOf u))).1
           let active := (schedSwiz.map Fin.val).filter (fun u => decide (u < ntilesNextPow2))
           (runStageHistPhase expOf stgOf (fun _ _ => 0) active).1 e s))
    (hof3 : 11 ≤ Function.update st.s2 (phaseThread ph.val) (4 * ph.val + 3) 0 →
      ∀ u < ntilesFrom cfg (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1,
        readCellNat f'.mem rank B.offInStage u =
          (let h := (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1
           let accTiles := ntilesByExpertAccFrom cfg h
           let accRank := ntokensByExpertByRankAccFrom h
           let bOf := fun u => bisectRightWithOffset accTiles u cfg.numExperts
           let expOf := fun u => (bOf u).1
           let stgOf := fun u => (getTileStage (bOf u).2.2 swizRank cfg.tpSize localTpSize cfg.tileSizeM (accRank (expOf u))).1
           let active := (schedSwiz.map Fin.val).filter (fun u => decide (u < ntilesNextPow2))
           (runStageHistPhase expOf stgOf (fun _ _ => 0) active).2 u))
    (hsa4 : 15 ≤ Function.update st.s2 (phaseThread ph.val) (4 * ph.val + 3) 1 →
      ∀ e < cfg.numExperts, ∀ s < cfg.tpSize,
        stageAccOf cfg B rank f'.mem e s =
          (let h := (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1
           let accTiles := ntilesByExpertAccFrom cfg h
           let accRank := ntokensByExpertByRankAccFrom h
           let bOf := fun u => bisectRightWithOffset accTiles u cfg.numExperts
           let expOf := fun u => (bOf u).1
           let stgOf := fun u => (getTileStage (bOf u).2.2 swizRank cfg.tpSize localTpSize cfg.tileSizeM (accRank (expOf u))).1
           let active := (schedSwiz.map Fin.val).filter (fun u => decide (u < ntilesNextPow2))
           ntilesByExpertByStageAccFrom (runStageHistPhase expOf stgOf (fun _ _ => 0) active).1 e s))
    (hswb5 : Function.update st.s2 (phaseThread ph.val) (4 * ph.val + 3) 0 ≤ 18 →
      staleSwizOf f'.mem rank B = staleSwizOf σ₀ rank B)
    (hswa5 : 19 ≤ Function.update st.s2 (phaseThread ph.val) (4 * ph.val + 3) 0 →
      let res := runRoutingAndSwizzle cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted)
        (staleSwizOf σ₀ rank B) swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwiz
      readCellInt f'.mem rank B.experts = res.2.expertIds ∧
      readCellInt f'.mem rank B.tiled = res.2.tiledM ∧
      readCellInt f'.mem rank B.segS = res.2.segmentStart ∧
      readCellInt f'.mem rank B.segE = res.2.segmentEnd ∧
      readCellInt f'.mem rank B.ntiles 0 = (res.2.ntiles : Int)) :
    StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r f'
      ⟨st.s1, Function.update st.s2 (phaseThread ph.val) (4 * ph.val + 3), st.sc⟩
      (hi.setK2Seg ph f.history.length) := by
  let s2' := Function.update st.s2 (phaseThread ph.val) (4 * ph.val + 3)
  have hs2_mono : ∀ i, st.s2 i ≤ s2' i := fun i => by
    dsimp only [s2']; by_cases h : i = phaseThread ph.val
    · subst h; rw [Function.update_self]; omega
    · rw [Function.update_of_ne h]
  have hs2_2 : ∀ i, 2 ≤ s2' i ↔ 2 ≤ st.s2 i := fun i => by
    dsimp only [s2']; by_cases h : i = phaseThread ph.val
    · subst h; rw [Function.update_self]; omega
    · rw [Function.update_of_ne h]
  have hs2_20 : ∀ i, 20 ≤ s2' i ↔ 20 ≤ st.s2 i := fun i => by
    dsimp only [s2']; by_cases h : i = phaseThread ph.val
    · subst h; rw [Function.update_self]; have := ph.isLt; omega
    · rw [Function.update_of_ne h]
  have hs2_4b4 : ∀ (i : Fin 2) (b : Fin 4), 4 * b.val + 4 ≤ s2' i ↔ 4 * b.val + 4 ≤ st.s2 i := fun i b => by
    dsimp only [s2']; by_cases h : i = phaseThread ph.val
    · subst h; rw [Function.update_self]; omega
    · rw [Function.update_of_ne h]
  have hs2_4b6 : ∀ (i : Fin 2) (b : Fin 4), 4 * b.val + 6 ≤ s2' i ↔ 4 * b.val + 6 ≤ st.s2 i := fun i b => by
    dsimp only [s2']; by_cases h : i = phaseThread ph.val
    · subst h; rw [Function.update_self]; omega
    · rw [Function.update_of_ne h]
  have hcell_k1 : ∀ r ∈ [B.c, B.hist, B.padAcc, B.rankAcc, B.mpad, B.sorted, B.stream1, B.stream2],
      ∀ o, f'.mem.cell ⟨.global rank, r, o⟩ = f.mem.cell ⟨.global rank, r, o⟩ := by
    intro r hr o
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
    rcases hr with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
    · exact hcell_other _ (Or.inr ⟨hB.ne_of_idx 2 12, hB.ne_of_idx 2 13, hB.ne_of_idx 2 14, hB.ne_of_idx 2 15, hB.ne_of_idx 2 16, hB.ne_of_idx 2 17, hB.ne_of_idx 2 4, hB.ne_of_idx 2 5, hB.ne_of_idx 2 18, hB.ne_of_idx 2 19, hB.ne_of_idx 2 6⟩)
    · exact hcell_other _ (Or.inr ⟨hB.ne_of_idx 8 12, hB.ne_of_idx 8 13, hB.ne_of_idx 8 14, hB.ne_of_idx 8 15, hB.ne_of_idx 8 16, hB.ne_of_idx 8 17, hB.ne_of_idx 8 4, hB.ne_of_idx 8 5, hB.ne_of_idx 8 18, hB.ne_of_idx 8 19, hB.ne_of_idx 8 6⟩)
    · exact hcell_other _ (Or.inr ⟨hB.ne_of_idx 9 12, hB.ne_of_idx 9 13, hB.ne_of_idx 9 14, hB.ne_of_idx 9 15, hB.ne_of_idx 9 16, hB.ne_of_idx 9 17, hB.ne_of_idx 9 4, hB.ne_of_idx 9 5, hB.ne_of_idx 9 18, hB.ne_of_idx 9 19, hB.ne_of_idx 9 6⟩)
    · exact hcell_other _ (Or.inr ⟨hB.ne_of_idx 10 12, hB.ne_of_idx 10 13, hB.ne_of_idx 10 14, hB.ne_of_idx 10 15, hB.ne_of_idx 10 16, hB.ne_of_idx 10 17, hB.ne_of_idx 10 4, hB.ne_of_idx 10 5, hB.ne_of_idx 10 18, hB.ne_of_idx 10 19, hB.ne_of_idx 10 6⟩)
    · exact hcell_other _ (Or.inr ⟨hB.ne_of_idx 11 12, hB.ne_of_idx 11 13, hB.ne_of_idx 11 14, hB.ne_of_idx 11 15, hB.ne_of_idx 11 16, hB.ne_of_idx 11 17, hB.ne_of_idx 11 4, hB.ne_of_idx 11 5, hB.ne_of_idx 11 18, hB.ne_of_idx 11 19, hB.ne_of_idx 11 6⟩)
    · exact hcell_other _ (Or.inr ⟨hB.ne_of_idx 3 12, hB.ne_of_idx 3 13, hB.ne_of_idx 3 14, hB.ne_of_idx 3 15, hB.ne_of_idx 3 16, hB.ne_of_idx 3 17, hB.ne_of_idx 3 4, hB.ne_of_idx 3 5, hB.ne_of_idx 3 18, hB.ne_of_idx 3 19, hB.ne_of_idx 3 6⟩)
    · exact hcell_other _ (Or.inr ⟨hB.ne_of_idx 20 12, hB.ne_of_idx 20 13, hB.ne_of_idx 20 14, hB.ne_of_idx 20 15, hB.ne_of_idx 20 16, hB.ne_of_idx 20 17, hB.ne_of_idx 20 4, hB.ne_of_idx 20 5, hB.ne_of_idx 20 18, hB.ne_of_idx 20 19, hB.ne_of_idx 20 6⟩)
    · exact hcell_other _ (Or.inr ⟨hB.ne_of_idx 21 12, hB.ne_of_idx 21 13, hB.ne_of_idx 21 14, hB.ne_of_idx 21 15, hB.ne_of_idx 21 16, hB.ne_of_idx 21 17, hB.ne_of_idx 21 4, hB.ne_of_idx 21 5, hB.ne_of_idx 21 18, hB.ne_of_idx 21 19, hB.ne_of_idx 21 6⟩)
  have hcell_c : ∀ y : Addr, y.space = .global rank → y.region = B.c → f'.mem.cell y = f.mem.cell y := by
    rintro ⟨sp, rg, o⟩ hsp hrg; simp only at hsp hrg; subst hsp hrg; exact hcell_k1 B.c (by simp) o
  have hhist_eq : histOf cfg B rank f'.mem = histOf cfg B rank f.mem := by
    funext r' e; unfold histOf; split_ifs; { exact readCellNat_eq_of_cell (hcell_k1 B.hist (by simp) _) }; { rfl }
  have hsorted_eq : readCellInt f'.mem rank B.sorted = readCellInt f.mem rank B.sorted :=
    funext fun o => readCellInt_eq_of_cell (hcell_k1 B.sorted (by simp) o)
  exact {
    pcInv := hpc'
    sw1_val := by rw [show f'.mem.cell (streamWord1 B rank) = f.mem.cell (streamWord1 B rank) from hcell_k1 B.stream1 (by simp) 0]; exact hinv.sw1_val
    sw2_val := by
      rw [show f'.mem.cell (streamWord2 B rank) = f.mem.cell (streamWord2 B rank) from hcell_k1 B.stream2 (by simp) 0]
      change _ = some ((if 20 ≤ s2' 0 then 1 else 0) + (if 20 ≤ s2' 1 then 1 else 0))
      simp only [hinv.sw2_val, hs2_20 0, hs2_20 1]
    k2_after_k1 := fun i hi j => hinv.k2_after_k1 i ((hs2_2 i).mp hi) j
    cons_after_k2 := fun p hp hsc j => le_trans (hinv.cons_after_k2 p hp hsc j) (hs2_mono j)
    frame_nonwritable := fun y hy => by
      rcases hy with hsp | hnw
      · rw [hcell_other y (Or.inl hsp)]; exact hinv.frame_nonwritable y (Or.inl hsp)
      · rw [hcell_other y (Or.inr ⟨
            fun h => hnw (h ▸ by simp [WritableRegion]),
            fun h => hnw (h ▸ by simp [WritableRegion]),
            fun h => hnw (h ▸ by simp [WritableRegion]),
            fun h => hnw (h ▸ by simp [WritableRegion]),
            fun h => hnw (h ▸ by simp [WritableRegion]),
            fun h => hnw (h ▸ by simp [WritableRegion]),
            fun h => hnw (h ▸ by simp [WritableRegion]),
            fun h => hnw (h ▸ by simp [WritableRegion]),
            fun h => hnw (h ▸ by simp [WritableRegion]),
            fun h => hnw (h ▸ by simp [WritableRegion]),
            fun h => hnw (h ▸ by simp [WritableRegion])⟩)]
        exact hinv.frame_nonwritable y (Or.inr hnw)
    frame_c_other := fun y hsp hc hno => by rw [hcell_c y hsp hc]; exact hinv.frame_c_other y hsp hc hno
    c_written := fun p hp y hy => by rw [hcell_c y hy.1 hy.2.1]; exact hinv.c_written p hp y hy
    cons_local := fun p hp hle => sameLocal_trans (hinv.cons_local p hp hle) (hloc p)
    hist_after_p1 := fun h1 h2 => by rw [hhist_eq]; exact hinv.hist_after_p1 h1 h2
    hist_after_p2 := fun h1 h2 => by rw [hhist_eq]; exact hinv.hist_after_p2 h1 h2
    hist_after_p4 := fun h1 h2 => by rw [hhist_eq]; exact hinv.hist_after_p4 h1 h2
    hist_after_p5 := fun h1 => by rw [hhist_eq]; exact hinv.hist_after_p5 h1
    padAcc_after_p3 := fun h1 e he => by
      have hc : padAccOf cfg B rank f'.mem e = padAccOf cfg B rank f.mem e := by
        unfold padAccOf; simp only [he, ↓reduceIte]; exact readCellNat_eq_of_cell (hcell_k1 B.padAcc (by simp) e)
      rw [hc]; exact hinv.padAcc_after_p3 h1 e he
    rankAcc_after_p3 := fun h1 e he r' hr' => by
      have hc : rankAccOf cfg B rank f'.mem e r' = rankAccOf cfg B rank f.mem e r' := by
        unfold rankAccOf; simp only [he, hr', and_self, ↓reduceIte]; exact readCellNat_eq_of_cell (hcell_k1 B.rankAcc (by simp) _)
      rw [hc]; exact hinv.rankAcc_after_p3 h1 e he r' hr'
    mpad_after_p3 := fun h1 => by rw [readCellNat_eq_of_cell (hcell_k1 B.mpad (by simp) 0)]; exact hinv.mpad_after_p3 h1
    sorted_before_p4 := fun h1 => by rw [hsorted_eq]; exact hinv.sorted_before_p4 h1
    sorted_after_p4 := fun h1 h2 => by rw [hsorted_eq]; exact hinv.sorted_after_p4 h1 h2
    sorted_after_p5 := fun h1 => by rw [hsorted_eq]; exact hinv.sorted_after_p5 h1
    swizRankAcc_after_p1 := hswR, ntilesAcc_after_p1 := hntA, ntilesTmp_after_p1 := hntT
    stageHist_after_p2 := hsh2, stageHist_after_p3 := hsh3, offInStage_after_p3 := hof3
    stageAcc_after_p4 := hsa4, swiz_before_p5 := hswb5, swiz_after_p5 := hswa5
    onlyAdds1 := fun oc hoc => by
      rw [hhist] at hoc; simp only [List.mem_append, List.mem_singleton] at hoc
      rcases hoc with hoc | rfl; · exact hinv.onlyAdds1 oc hoc
      · exact segment_onlyAddsTo_of_ne (fun hm => (hno_stream _ (Or.inr hm)).1 rfl)
    onlyAdds2 := fun oc hoc => by
      rw [hhist] at hoc; simp only [List.mem_append, List.mem_singleton] at hoc
      rcases hoc with hoc | rfl; · exact hinv.onlyAdds2 oc hoc
      · exact segment_onlyAddsTo_of_ne (fun hm => (hno_stream _ (Or.inr hm)).2 rfl)
    k1BarBumps := fun b oc hoc ae hae => by
      rw [hhist] at hoc; simp only [List.mem_append, List.mem_singleton] at hoc
      rcases hoc with hoc | rfl; { exact hinv.k1BarBumps b oc hoc ae hae }; { simp [Occurrence.event?] at hae }
    k2BarBumps := fun b oc hoc ae hae => by
      rw [hhist] at hoc; simp only [List.mem_append, List.mem_singleton] at hoc
      rcases hoc with hoc | rfl; { exact hinv.k2BarBumps b oc hoc ae hae }; { simp [Occurrence.event?] at hae }
    k1Seg_at := fun ph' h => by
      obtain ⟨hlt, hm⟩ := hinv.k1Seg_at ph' h; rw [hhist]; exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hm⟩
    k1Arr_at := fun i b h => by
      obtain ⟨hlt, hm⟩ := hinv.k1Arr_at i b h; rw [hhist]; exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hm⟩
    k1Wait_at := fun i b h => by
      obtain ⟨hlt, hm, hord⟩ := hinv.k1Wait_at i b h; rw [hhist]; exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hm, hord⟩
    k1Rel_at := fun i h => by
      obtain ⟨hlt, hm⟩ := hinv.k1Rel_at i h; rw [hhist]; exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hm⟩
    k2Acq_at := fun i h => by
      obtain ⟨hlt, hm, hord⟩ := hinv.k2Acq_at i ((hs2_2 i).mp h); rw [hhist]; exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hm, hord⟩
    k2Seg_at := fun ph' h => by
      dsimp only [HistIdx.setK2Seg]
      by_cases heq : ph' = ph
      · subst heq; rw [Function.update_self, hhist]; exact ⟨by simp, R, W, getElem?_append_new _ _⟩
      · rw [Function.update_of_ne heq]
        have hprev : 4 * ph'.val + 3 ≤ st.s2 (phaseThread ph'.val) := by
          change 4 * ph'.val + 3 ≤ s2' (phaseThread ph'.val) at h; dsimp only [s2'] at h
          by_cases ht : phaseThread ph'.val = phaseThread ph.val
          · rw [ht, Function.update_self] at h; rw [ht, hs]; have hne : ph'.val ≠ ph.val := fun e => heq (Fin.ext e); omega
          · rw [Function.update_of_ne ht] at h; exact h
        obtain ⟨hlt, hm⟩ := hinv.k2Seg_at ph' hprev
        rw [hhist]; exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hm⟩
    k2Arr_at := fun i b h => by
      obtain ⟨hlt, hm⟩ := hinv.k2Arr_at i b ((hs2_4b4 i b).mp h); rw [hhist]; exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hm⟩
    k2Wait_at := fun i b h => by
      obtain ⟨hlt, hm, hord⟩ := hinv.k2Wait_at i b ((hs2_4b6 i b).mp h); rw [hhist]; exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hm, hord⟩
    k2Rel_at := fun i h => by
      obtain ⟨hlt, hm⟩ := hinv.k2Rel_at i ((hs2_20 i).mp h); rw [hhist]; exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hm⟩
    consAcq_at := fun p hp h => by
      obtain ⟨hlt, hm, hord⟩ := hinv.consAcq_at p hp h; rw [hhist]; exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hm, hord⟩
    consSeg_at := fun p hp h => by
      obtain ⟨hlt, hm⟩ := hinv.consSeg_at p hp h; rw [hhist]; exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hm⟩
    k1_seg_lt_arr := hinv.k1_seg_lt_arr
    k1_wait_lt_seg := hinv.k1_wait_lt_seg
    k1_seg5_lt_rel0 := hinv.k1_seg5_lt_rel0
    k1_wait3_lt_rel1 := hinv.k1_wait3_lt_rel1
    k2_acq0_lt_seg0 := fun h => by
      dsimp only [HistIdx.setK2Seg]
      by_cases heq : (⟨0, by decide⟩ : Fin 5) = ph
      · rw [heq, Function.update_self]; subst heq; simp [phaseThread] at hs
        exact (hinv.k2Acq_at 0 (by omega)).1
      · rw [Function.update_of_ne heq]
        have hprev : 3 ≤ st.s2 0 := by
          change 3 ≤ s2' 0 at h; dsimp only [s2'] at h
          by_cases ht : (0 : Fin 2) = phaseThread ph.val
          · rw [← ht, Function.update_self] at h; rw [← ht] at hs
            have hne : ph.val ≠ 0 := fun e => heq (Fin.ext e.symm)
            omega
          · rw [Function.update_of_ne ht] at h; exact h
        exact hinv.k2_acq0_lt_seg0 hprev
    k2_seg_lt_arr := fun b h => by
      have hprev := (hs2_4b4 (phaseThread b.val) b).mp h
      have hne : (⟨b.val, by omega⟩ : Fin 5) ≠ ph := by
        intro heq; have hval : b.val = ph.val := congrArg Fin.val heq; rw [hval] at hprev; omega
      dsimp only [HistIdx.setK2Seg]; rw [Function.update_of_ne hne]; exact hinv.k2_seg_lt_arr b hprev
    k2_wait_lt_seg := fun b h => by
      dsimp only [HistIdx.setK2Seg]
      by_cases heq : (⟨b.val + 1, by omega⟩ : Fin 5) = ph
      · rw [heq, Function.update_self]
        have hval : b.val + 1 = ph.val := congrArg Fin.val heq
        have h6 : 4 * b.val + 6 ≤ st.s2 (phaseThread (b.val + 1)) := by rw [hval]; omega
        exact (hinv.k2Wait_at (phaseThread (b.val + 1)) b h6).1
      · rw [Function.update_of_ne heq]
        have hprev : 4 * b.val + 7 ≤ st.s2 (phaseThread (b.val + 1)) := by
          change 4 * b.val + 7 ≤ s2' (phaseThread (b.val + 1)) at h; dsimp only [s2'] at h
          by_cases ht : phaseThread (b.val + 1) = phaseThread ph.val
          · rw [ht, Function.update_self] at h; rw [ht, hs]; have hne : b.val + 1 ≠ ph.val := fun e => heq (Fin.ext e); omega
          · rw [Function.update_of_ne ht] at h; exact h
        exact hinv.k2_wait_lt_seg b hprev
    k2_seg5_lt_rel0 := fun h => by
      have hprev := (hs2_20 0).mp h
      have hne : (⟨4, by decide⟩ : Fin 5) ≠ ph := by intro heq; subst heq; simp [phaseThread] at hs; omega
      dsimp only [HistIdx.setK2Seg]; rw [Function.update_of_ne hne]; exact hinv.k2_seg5_lt_rel0 hprev
    k2_wait3_lt_rel1 := fun h => hinv.k2_wait3_lt_rel1 ((hs2_20 1).mp h)
    cons_acq_lt_seg := hinv.cons_acq_lt_seg
    k1Arr_uniq := fun i b idx oc hlt hget hev => by
      rw [hhist] at hlt hget; simp only [List.length_append, List.length_singleton] at hlt
      by_cases hlt' : idx < f.history.length
      · rw [getElem?_append_old hlt'] at hget; exact hinv.k1Arr_uniq i b idx oc hlt' hget hev
      · have hidx : idx = f.history.length := by omega
        subst hidx; rw [getElem?_append_new] at hget; cases hget; simp [Occurrence.event?] at hev
    k2Arr_uniq := fun i b idx oc hlt hget hev => by
      rw [hhist] at hlt hget; simp only [List.length_append, List.length_singleton] at hlt
      by_cases hlt' : idx < f.history.length
      · rw [getElem?_append_old hlt'] at hget
        obtain ⟨hs', heq⟩ := hinv.k2Arr_uniq i b idx oc hlt' hget hev
        exact ⟨le_trans hs' (hs2_mono i), heq⟩
      · have hidx : idx = f.history.length := by omega
        subst hidx; rw [getElem?_append_new] at hget; cases hget; simp [Occurrence.event?] at hev
    access_class := fun idx oc p k m hlt hget hacc => by
      rw [hhist] at hlt hget; simp only [List.length_append, List.length_singleton] at hlt
      by_cases hlt' : idx < f.history.length
      · rw [getElem?_append_old hlt'] at hget
        rcases hinv.access_class idx oc p k m hlt' hget hacc with h1 | ⟨hs1, hs2, hrest⟩
        · exact Or.inl h1
        · refine Or.inr ⟨hs1, hs2, ?_⟩
          rcases hrest with ⟨ph', hph', hid⟩ | ⟨ph', hph', hid⟩ | ⟨q, hq, hsq, hid, hcw⟩
          · exact Or.inl ⟨ph', hph', hid⟩
          · have hne : ph' ≠ ph := by intro heq; subst heq; omega
            exact Or.inr (Or.inl ⟨ph', le_trans hph' (hs2_mono _), by dsimp only [HistIdx.setK2Seg]; rw [Function.update_of_ne hne]; exact hid⟩)
          · exact Or.inr (Or.inr ⟨q, hq, hsq, hid, hcw⟩)
      · have hidx : idx = f.history.length := by omega
        subst hidx; rw [getElem?_append_new] at hget; cases hget
        obtain ⟨_, hmem⟩ := segment_access_iff.mp hacc
        have hpin : p ∈ R ∪ W := by rcases hmem with ⟨_, hr⟩ | ⟨_, hw⟩; { exact Or.inl hr }; { exact Or.inr hw }
        obtain ⟨hns1, hns2⟩ := hno_stream p hpin
        refine Or.inr ⟨hns1, hns2, Or.inr (Or.inl ⟨ph, ?_, ?_⟩)⟩
        · change 4 * ph.val + 3 ≤ s2' (phaseThread ph.val); simp [s2']
        · dsimp only [HistIdx.setK2Seg]; rw [Function.update_self]
  }

/-- Helper: `step` of a K1 thread's segment preserves `StreamInvAt`. -/
theorem streamInv_step_k1_seg
    {cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      rank symm reach w σ₀ schedHist schedScatter schedSwiz x r f st hi}
    (hB : B.Valid)
    (hvalid : ValidTopkIds cfg (topkOf cfg B rank σ₀))
    (hHist : IsAtomicSchedule cfg.M schedHist) (hScatter : IsAtomicSchedule cfg.M schedScatter)
    (hinv : StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r f st hi)
    {idx : Fin 2} {pc : StreamPC} {seg : Segment} {mem : DistState}
    (atPC : f.pc (k1Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) idx) = some (.ready pc))
    (code : seg = ((routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w).program (k1Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) idx)).segment pc)
    (hstep : step (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w) f (.agent (k1Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) idx))
      { f with
        mem := mem
        history := f.history ++ [.segment (k1Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) idx) (seg.reads f.mem) (seg.writes f.mem)]
        pc := Function.update f.pc (k1Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) idx)
          (((routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
            swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
            rank symm reach w).program (k1Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) idx)).next pc f.mem).cursor })
    (success : seg.run f.mem = some mem) :
    ∃ st' hi', StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r
      { f with
        mem := mem
        history := f.history ++ [.segment (k1Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) idx) (seg.reads f.mem) (seg.writes f.mem)]
        pc := Function.update f.pc (k1Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) idx)
          (((routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
            swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
            rank symm reach w).program (k1Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) idx)).next pc f.mem).cursor }
      st' hi' := by
  let gridSize := cfg.numBlockM * ((N + BN - 1) / BN)
  let l := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val) rank symm reach w
  have hcur : k1Cursor B rank gridSize idx (st.s1 idx) = some (.ready pc) :=
    (hinv.pcInv.pc_k1 idx).symm.trans atPC
  obtain ⟨_, hsle, hnext⟩ := k1_seg_cursor B rank gridSize idx (hinv.pcInv.s1_le idx) hcur
  let st' : PCStages gridSize := ⟨Function.update st.s1 idx (st.s1 idx + 1), st.s2, st.sc⟩
  have hpc' : PCInvAt B rank gridSize l { f with mem := mem, history := f.history ++ [.segment (k1Thread rank gridSize idx) (seg.reads f.mem) (seg.writes f.mem)], pc := Function.update f.pc (k1Thread rank gridSize idx) ((l.program (k1Thread rank gridSize idx)).next pc f.mem).cursor } st' := by
    apply pcInv_step_exact hinv.pcInv hstep
    · intro j; dsimp only [st']; by_cases h : j = idx
      · subst h; rw [Function.update_self]; omega
      · rw [Function.update_of_ne h]; exact hinv.pcInv.s1_le j
    · exact hinv.pcInv.s2_le
    · exact hinv.pcInv.sc_le
    · intro j; dsimp only [st']; by_cases h : j = idx
      · subst h; rw [Function.update_self, Function.update_self]
        have heq : (l.program (k1Thread rank gridSize j)).next pc f.mem = k1Next B rank gridSize (k1Thread rank gridSize j) pc := by
          rcases Fin.eq_zero_or_eq_succ j with rfl | ⟨k, rfl⟩
          · simp [l, routingConsumerLaunch, gridSize]
          · obtain rfl : k = 0 := Subsingleton.elim k 0
            simp [l, routingConsumerLaunch, gridSize, (k1Thread_0_ne_1 rank gridSize).symm]
        rw [heq]; exact hnext
      · have hne : k1Thread rank gridSize j ≠ k1Thread rank gridSize idx := fun e => h (k1Thread_inj e)
        rw [Function.update_of_ne hne, Function.update_of_ne h]; exact hinv.pcInv.pc_k1 j
    · intro j; dsimp only [gridSize]; rw [Function.update_of_ne (k1Thread_ne_k2Thread rank _ idx j).symm]; exact hinv.pcInv.pc_k2 j
    · intro p hp; dsimp only [gridSize]; rw [Function.update_of_ne (k1Thread_ne_gridAgent rank _ p idx).symm]; exact hinv.pcInv.pc_cons p hp
  have htopk : topkOf cfg B rank f.mem = topkOf cfg B rank σ₀ := streamInv_topk_eq hB hinv
  have hhist_eqs := k1_hist_eq cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted) schedHist schedScatter hHist hScatter
  have hnoop_case : seg = noopSeg (k1Thread rank gridSize idx) →
      (∀ n ∈ [1, 2, 4, 6, 8, 9, 10, 12, 14, 16, 17, 18], n ≤ st'.s1 0 → n ≤ st.s1 0) →
      (∀ n ∈ [2, 4, 5, 6, 8, 10, 12, 13, 14, 16, 18], n ≤ st'.s1 1 → n ≤ st.s1 1) →
      ∃ st' hi', StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
        schedHist schedScatter schedSwiz x r
        { f with mem := mem, history := f.history ++ [.segment (k1Thread rank gridSize idx) (seg.reads f.mem) (seg.writes f.mem)], pc := Function.update f.pc (k1Thread rank gridSize idx) ((l.program (k1Thread rank gridSize idx)).next pc f.mem).cursor } st' hi' := by
    intro hseg hno0 hno1
    rw [hseg] at success
    cases success
    refine ⟨st', hi, streamInv_step_noop hinv hpc' rfl (by rw [hseg]; rfl)
      (fun j => by dsimp only [st']; by_cases h : j = idx; { subst h; rw [Function.update_self]; omega }; { rw [Function.update_of_ne h] })
      (fun _ => le_refl _) (fun _ _ => le_refl _)
      hno0 hno1 (fun _ _ h => h) (fun _ _ h => h) (fun _ _ _ _ h => h)⟩
  rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨j, rfl⟩
  · have hseg_eq : seg = (match (generalizing := false) pc with
        | .k1Phase1 => k1Phase1Seg cfg B rank gridSize
        | .k1Phase3 => k1Phase3Seg cfg B rank gridSize
        | .k1Phase5 => k1Phase5Seg cfg B schedScatter rank gridSize
        | _ => noopSeg (k1Thread rank gridSize 0)) := by
      refine code.trans ?_; simp only [l, routingConsumerLaunch, gridSize, ↓reduceIte]; cases pc <;> rfl
    have hs19 : st.s1 0 = 0 ∨ st.s1 0 = 1 ∨ st.s1 0 = 2 ∨ st.s1 0 = 3 ∨ st.s1 0 = 4 ∨ st.s1 0 = 5 ∨ st.s1 0 = 6 ∨ st.s1 0 = 7 ∨ st.s1 0 = 8 ∨ st.s1 0 = 9 ∨ st.s1 0 = 10 ∨ st.s1 0 = 11 ∨ st.s1 0 = 12 ∨ st.s1 0 = 13 ∨ st.s1 0 = 14 ∨ st.s1 0 = 15 ∨ st.s1 0 = 16 ∨ st.s1 0 = 17 ∨ st.s1 0 = 18 := by omega
    rcases hs19 with h0 | h0 | h0 | h0 | h0 | h0 | h0 | h0 | h0 | h0 | h0 | h0 | h0 | h0 | h0 | h0 | h0 | h0 | h0 <;> simp [k1Cursor, h0] at hcur
    · -- s1 0 = 0: k1Phase1 (ph = 0)
      subst hcur; simp only at hseg_eq; rw [hseg_eq] at success
      obtain ⟨hh1', hfr, hloc⟩ := k1Phase1_mem success
      have hbar0 : st.s1 1 ≤ 3 := by
        by_contra hgt; push Not at hgt
        have := hinv.pcInv.k1_bar_order 1 ⟨0, by decide⟩ (by show 4 * 0 + 4 ≤ _; omega) 0; dsimp only at this; omega
      refine ⟨st', hi.setK1Seg ⟨0, by decide⟩ f.history.length, ?_⟩
      simpa [st', h0, phaseThread, hseg_eq, l, gridSize] using
        streamInv_step_k1_active_helper (ph := ⟨0, by decide⟩) hinv (by simp [phaseThread, h0])
          (by simpa [st', h0, phaseThread, l, gridSize, hseg_eq] using hpc')
          (by simp [hseg_eq, phaseThread, gridSize]; exact ⟨rfl, rfl⟩)
          (fun p hp => by
            rcases hp with hp | hp
            · simp [k1Phase1Seg, cellSeg] at hp
            · simp only [k1Phase1Seg, cellSeg, regionRange, Set.mem_setOf_eq] at hp
              exact ⟨hp.2.1 ▸ hB.ne_of_idx 8 20, hp.2.1 ▸ hB.ne_of_idx 8 21⟩)
          (fun p hp => hfr p (by rcases hp with h | h; { exact Or.inl h }; { exact Or.inr h.1 }))
          hB (fun q => hloc (gridAgent rank q))
          (fun _ _ => hh1')
          (fun h1 _ => by simp [phaseThread] at h1 <;> omega)
          (fun h1 _ => by simp [phaseThread] at h1 <;> omega)
          (fun h1 => by simp [phaseThread] at h1)
          (fun h1 => by simp [phaseThread] at h1)
          (fun h1 => by simp [phaseThread] at h1)
          (fun h1 => by simp [phaseThread] at h1)
          (fun _ => (funext fun o => readCellInt_eq_of_cell (hfr _ (Or.inr (hB.ne_of_idx 3 8)))).trans (hinv.sorted_before_p4 (by omega)))
          (fun h1 _ => by simp [phaseThread] at h1 <;> omega)
          (fun h1 => by simp [phaseThread] at h1)
    · subst hcur; simp only at hseg_eq; exact hnoop_case hseg_eq (fun n hn hle => by dsimp only [st'] at hle; rw [Function.update_self, h0] at hle; simp at hn; omega) (fun _ _ h => by dsimp only [st'] at h; rw [Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0)] at h; exact h)
    · subst hcur; simp only at hseg_eq; exact hnoop_case hseg_eq (fun n hn hle => by dsimp only [st'] at hle; rw [Function.update_self, h0] at hle; simp at hn; omega) (fun _ _ h => by dsimp only [st'] at h; rw [Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0)] at h; exact h)
    · subst hcur; simp only at hseg_eq; exact hnoop_case hseg_eq (fun n hn hle => by dsimp only [st'] at hle; rw [Function.update_self, h0] at hle; simp at hn; omega) (fun _ _ h => by dsimp only [st'] at h; rw [Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0)] at h; exact h)
    · -- s1 0 = 8: k1Phase3 (ph = 2)
      subst hcur; simp only at hseg_eq; rw [hseg_eq] at success
      obtain ⟨hpa', hra', hmp', hfr, hloc⟩ := k1Phase3_mem hB success
      have hs1_1_ge : 6 ≤ st.s1 1 := hinv.pcInv.k1_bar_order 0 ⟨1, by decide⟩ (by show 4 * 1 + 4 ≤ _; omega) 1
      have hs1_1_le : st.s1 1 ≤ 11 := by
        by_contra hgt; push Not at hgt
        have := hinv.pcInv.k1_bar_order 1 ⟨2, by decide⟩ (by show 4 * 2 + 4 ≤ _; omega) 0; dsimp only at this; omega
      have hhist_cur := hinv.hist_after_p2 (by omega) (by omega)
      refine ⟨st', hi.setK1Seg ⟨2, by decide⟩ f.history.length, ?_⟩
      simpa [st', h0, phaseThread, hseg_eq, l, gridSize] using
        streamInv_step_k1_active_helper (ph := ⟨2, by decide⟩) hinv (by simp [phaseThread, h0])
          (by simpa [st', h0, phaseThread, l, gridSize, hseg_eq] using hpc')
          (by simp [hseg_eq, phaseThread, gridSize]; exact ⟨rfl, rfl⟩)
          (fun p hp => by
            rcases hp with hp | ((hp | hp) | hp) <;> simp only [k1Phase3Seg, cellSeg, regionRange, Set.mem_setOf_eq] at hp
            · exact ⟨hp.2.1 ▸ hB.ne_of_idx 8 20, hp.2.1 ▸ hB.ne_of_idx 8 21⟩
            · exact ⟨hp.2.1 ▸ hB.ne_of_idx 9 20, hp.2.1 ▸ hB.ne_of_idx 9 21⟩
            · exact ⟨hp.2.1 ▸ hB.ne_of_idx 10 20, hp.2.1 ▸ hB.ne_of_idx 10 21⟩
            · exact ⟨hp.2.1 ▸ hB.ne_of_idx 11 20, hp.2.1 ▸ hB.ne_of_idx 11 21⟩)
          (fun p hp => hfr p (by rcases hp with h | h; { exact Or.inl h }; { exact Or.inr ⟨h.2.1, h.2.2.1, h.2.2.2.1⟩ }))
          hB (fun q => hloc (gridAgent rank q))
          (fun _ h2 => by simp [phaseThread] at h2 <;> omega)
          (fun _ _ => (by funext r' e'; unfold histOf; split_ifs; { exact readCellNat_eq_of_cell (hfr _ (Or.inr ⟨hB.ne_of_idx 8 9, hB.ne_of_idx 8 10, hB.ne_of_idx 8 11⟩)) }; { rfl }: histOf cfg B rank mem = histOf cfg B rank f.mem).trans hhist_cur)
          (fun h1 _ => by simp [phaseThread] at h1 <;> omega)
          (fun h1 => by simp [phaseThread] at h1)
          (fun _ e he => by rw [hpa' e he, hhist_cur])
          (fun _ e he r' hr' => by rw [hra' e he r' hr', hhist_cur])
          (fun _ => by rw [hmp', hhist_cur])
          (fun _ => (funext fun o => readCellInt_eq_of_cell (hfr _ (Or.inr ⟨hB.ne_of_idx 3 9, hB.ne_of_idx 3 10, hB.ne_of_idx 3 11⟩))).trans (hinv.sorted_before_p4 (by omega)))
          (fun h1 _ => by simp [phaseThread] at h1 <;> omega)
          (fun h1 => by simp [phaseThread] at h1)
    · subst hcur; simp only at hseg_eq; exact hnoop_case hseg_eq (fun n hn hle => by dsimp only [st'] at hle; rw [Function.update_self, h0] at hle; simp at hn; omega) (fun _ _ h => by dsimp only [st'] at h; rw [Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0)] at h; exact h)
    · subst hcur; simp only at hseg_eq; exact hnoop_case hseg_eq (fun n hn hle => by dsimp only [st'] at hle; rw [Function.update_self, h0] at hle; simp at hn; omega) (fun _ _ h => by dsimp only [st'] at h; rw [Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0)] at h; exact h)
    · subst hcur; simp only at hseg_eq; exact hnoop_case hseg_eq (fun n hn hle => by dsimp only [st'] at hle; rw [Function.update_self, h0] at hle; simp at hn; omega) (fun _ _ h => by dsimp only [st'] at h; rw [Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0)] at h; exact h)
    · -- s1 0 = 16: k1Phase5 (ph = 4)
      subst hcur; simp only at hseg_eq; rw [hseg_eq] at success
      obtain ⟨hh5', hs5', hfr, hloc⟩ := k1Phase5_mem hB success
      have hs1_1_ge : 14 ≤ st.s1 1 := hinv.pcInv.k1_bar_order 0 ⟨3, by decide⟩ (by show 4 * 3 + 4 ≤ _; omega) 1
      have hhist0 := hinv.hist_after_p4 (by omega) (by omega)
      have hpad3 := hinv.padAcc_after_p3 (by omega)
      have hrank3 := hinv.rankAcc_after_p3 (by omega)
      have hsort4 := hinv.sorted_after_p4 (by omega) (by omega)
      have hmap_eq : runK1ScatterMap cfg (topkOf cfg B rank f.mem) (padAccOf cfg B rank f.mem)
          (rankAccOf cfg B rank f.mem) (histOf cfg B rank f.mem) schedScatter =
          runK1ScatterMap cfg (topkOf cfg B rank σ₀)
            (ntokensPadByExpertAccFrom cfg (runHistPhase cfg (topkOf cfg B rank σ₀) schedHist))
            (ntokensByExpertByRankAccFrom (runHistPhase cfg (topkOf cfg B rank σ₀) schedHist))
            (fun _ _ => 0) schedScatter := by
        rw [htopk, hhist0]
        exact runK1ScatterMap_congr hvalid
          (fun e he => (hpad3 e he).trans (by rw [hhist_eqs.1]))
          (fun e he r' hr' => (hrank3 e he r' hr').trans (by rw [hhist_eqs.1]))
      have hhist_final : histOf cfg B rank mem =
          (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1 := by
        funext r' e'
        by_cases hre : r' < cfg.tpSize ∧ e' < cfg.numExperts
        · rw [hh5' r' hre.1 e' hre.2, hmap_eq, runK1ScatterMap_fst]
          exact congrFun (congrFun hhist_eqs.2 r') e'
        · unfold histOf; rw [if_neg hre, ← hhist_eqs.2]
          exact (runHistPhase_eq_zero_of_out hvalid schedScatter hre).symm
      have hsort_final : readCellInt mem rank B.sorted =
          (runRoutingAndSwizzle cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted)
            (staleSwizOf σ₀ rank B) swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwiz).1 := by
        funext o
        rw [hs5' o, hmap_eq, hsort4]
        have hfl := (runK1ScatterMap_eq_foldl cfg (topkOf cfg B rank σ₀)
          (ntokensPadByExpertAccFrom cfg (runHistPhase cfg (topkOf cfg B rank σ₀) schedHist))
          (ntokensByExpertByRankAccFrom (runHistPhase cfg (topkOf cfg B rank σ₀) schedHist))
          (fun _ _ => 0)
          (padInitBuffer (mPadFrom cfg (runHistPhase cfg (topkOf cfg B rank σ₀) schedHist))
            (readCellInt σ₀ rank B.sorted))
          schedScatter).2 o
        have hpad_eq : (if o < mPadFrom cfg (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀)
              (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1
            then padSentinel else readCellInt σ₀ rank B.sorted o) =
            padInitBuffer (mPadFrom cfg (runHistPhase cfg (topkOf cfg B rank σ₀) schedHist))
              (readCellInt σ₀ rank B.sorted) o := by
          unfold padInitBuffer; rw [hhist_eqs.1]
        dsimp only; rw [hpad_eq]
        exact hfl
      refine ⟨st', hi.setK1Seg ⟨4, by decide⟩ f.history.length, ?_⟩
      simpa [st', h0, phaseThread, hseg_eq, l, gridSize] using
        streamInv_step_k1_active_helper (ph := ⟨4, by decide⟩) hinv (by simp [phaseThread, h0])
          (by simpa [st', h0, phaseThread, l, gridSize, hseg_eq] using hpc')
          (by simp [hseg_eq, phaseThread, gridSize]; exact ⟨rfl, rfl⟩)
          (fun p hp => by
            rcases hp with (((hp | hp) | hp) | hp) | (hp | hp)
            all_goals simp only [k1Phase5Seg, cellSeg, regionRange, Set.mem_setOf_eq] at hp
            · exact ⟨hp.2.1 ▸ hB.ne_of_idx 7 20, hp.2.1 ▸ hB.ne_of_idx 7 21⟩
            · exact ⟨hp.2.1 ▸ hB.ne_of_idx 9 20, hp.2.1 ▸ hB.ne_of_idx 9 21⟩
            · exact ⟨hp.2.1 ▸ hB.ne_of_idx 10 20, hp.2.1 ▸ hB.ne_of_idx 10 21⟩
            · exact ⟨hp.2.1 ▸ hB.ne_of_idx 8 20, hp.2.1 ▸ hB.ne_of_idx 8 21⟩
            · exact ⟨hp.2.1 ▸ hB.ne_of_idx 8 20, hp.2.1 ▸ hB.ne_of_idx 8 21⟩
            · exact ⟨hp.2.1 ▸ hB.ne_of_idx 3 20, hp.2.1 ▸ hB.ne_of_idx 3 21⟩)
          (fun p hp => hfr p (by rcases hp with h | h; { exact Or.inl h }; { exact Or.inr ⟨h.1, h.2.2.2.2⟩ }))
          hB (fun q => hloc (gridAgent rank q))
          (fun _ h2 => by simp [phaseThread] at h2 <;> omega)
          (fun _ h2 => by simp [phaseThread] at h2 <;> omega)
          (fun _ h2 => by simp [phaseThread] at h2)
          (fun _ => hhist_final)
          (fun _ e he => by
            have hc : padAccOf cfg B rank mem e = padAccOf cfg B rank f.mem e := by
              unfold padAccOf; simp only [he, ↓reduceIte]; exact readCellNat_eq_of_cell (hfr _ (Or.inr ⟨hB.ne_of_idx 9 8, hB.ne_of_idx 9 3⟩))
            rw [hc]; exact hpad3 e he)
          (fun _ e he r' hr' => by
            have hc : rankAccOf cfg B rank mem e r' = rankAccOf cfg B rank f.mem e r' := by
              unfold rankAccOf; simp only [he, hr', and_self, ↓reduceIte]; exact readCellNat_eq_of_cell (hfr _ (Or.inr ⟨hB.ne_of_idx 10 8, hB.ne_of_idx 10 3⟩))
            rw [hc]; exact hrank3 e he r' hr')
          (fun _ => by rw [readCellNat_eq_of_cell (hfr _ (Or.inr ⟨hB.ne_of_idx 11 8, hB.ne_of_idx 11 3⟩))]; exact hinv.mpad_after_p3 (by omega))
          (fun h1 => by simp [phaseThread] at h1 <;> omega)
          (fun _ h2 => by simp [phaseThread] at h2)
          (fun _ => hsort_final)
    · subst hcur; simp only at hseg_eq; exact hnoop_case hseg_eq (fun n hn hle => by dsimp only [st'] at hle; rw [Function.update_self, h0] at hle; simp at hn; omega) (fun _ _ h => by dsimp only [st'] at h; rw [Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0)] at h; exact h)
  · obtain rfl : j = 0 := Subsingleton.elim j 0
    have h1eq : (0 : Fin 1).succ = (1 : Fin 2) := rfl
    simp only [h1eq] at atPC code hstep hcur hsle hnext st' hpc' hnoop_case ⊢
    have hseg_eq : seg = (match (generalizing := false) pc with
        | .k1Phase2 => k1Phase2Seg cfg B schedHist rank gridSize
        | .k1Phase4 => k1Phase4Seg cfg B rank gridSize
        | _ => noopSeg (k1Thread rank gridSize 1)) := by
      refine code.trans ?_; simp only [l, routingConsumerLaunch, gridSize, (k1Thread_0_ne_1 rank gridSize).symm, ↓reduceIte]; cases pc <;> rfl
    have hs19 : st.s1 1 = 0 ∨ st.s1 1 = 1 ∨ st.s1 1 = 2 ∨ st.s1 1 = 3 ∨ st.s1 1 = 4 ∨ st.s1 1 = 5 ∨ st.s1 1 = 6 ∨ st.s1 1 = 7 ∨ st.s1 1 = 8 ∨ st.s1 1 = 9 ∨ st.s1 1 = 10 ∨ st.s1 1 = 11 ∨ st.s1 1 = 12 ∨ st.s1 1 = 13 ∨ st.s1 1 = 14 ∨ st.s1 1 = 15 ∨ st.s1 1 = 16 ∨ st.s1 1 = 17 ∨ st.s1 1 = 18 := by omega
    rcases hs19 with h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 <;> simp [k1Cursor, h1] at hcur
    · subst hcur; simp only at hseg_eq; exact hnoop_case hseg_eq (fun _ _ h => by dsimp only [st'] at h; simp [h1eq] at h; exact h) (fun n hn hle => by dsimp only [st'] at hle; simp [h1eq, h1] at hle; simp at hn; omega)
    · subst hcur; simp only at hseg_eq; exact hnoop_case hseg_eq (fun _ _ h => by dsimp only [st'] at h; simp [h1eq] at h; exact h) (fun n hn hle => by dsimp only [st'] at hle; simp [h1eq, h1] at hle; simp at hn; omega)
    · -- s1 1 = 4: k1Phase2 (ph = 1)
      subst hcur; simp only at hseg_eq; rw [hseg_eq] at success
      obtain ⟨hh2', hfr, hloc⟩ := k1Phase2_mem success
      have hs1_0_ge : 2 ≤ st.s1 0 := hinv.pcInv.k1_bar_order 1 ⟨0, by decide⟩ (by show 4 * 0 + 4 ≤ _; omega) 0
      have hs1_0_le : st.s1 0 ≤ 7 := by
        by_contra hgt; push Not at hgt
        have := hinv.pcInv.k1_bar_order 0 ⟨1, by decide⟩ (by show 4 * 1 + 4 ≤ _; omega) 1; dsimp only at this; omega
      have hhist0 := hinv.hist_after_p1 (by omega) (by omega)
      have hhist_p2 : histOf cfg B rank mem =
          (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1 := by
        funext r' e'
        by_cases hre : r' < cfg.tpSize ∧ e' < cfg.numExperts
        · rw [hh2' r' hre.1 e' hre.2, htopk, hhist0]
          exact congrFun (congrFun hhist_eqs.1 r') e'
        · unfold histOf; rw [if_neg hre, ← hhist_eqs.1]
          exact (runHistPhase_eq_zero_of_out hvalid schedHist hre).symm
      refine ⟨st', hi.setK1Seg ⟨1, by decide⟩ f.history.length, ?_⟩
      simpa [st', h1, phaseThread, hseg_eq, l, gridSize] using
        streamInv_step_k1_active_helper (ph := ⟨1, by decide⟩) hinv (by simp [phaseThread, h1])
          (by simpa [st', h1, phaseThread, l, gridSize, hseg_eq] using hpc')
          (by simp [hseg_eq, phaseThread, gridSize]; exact ⟨rfl, rfl⟩)
          (fun p hp => by
            rcases hp with (hp | hp) | hp <;> simp only [k1Phase2Seg, cellSeg, regionRange, Set.mem_setOf_eq] at hp
            · exact ⟨hp.2.1 ▸ hB.ne_of_idx 7 20, hp.2.1 ▸ hB.ne_of_idx 7 21⟩
            · exact ⟨hp.2.1 ▸ hB.ne_of_idx 8 20, hp.2.1 ▸ hB.ne_of_idx 8 21⟩
            · exact ⟨hp.2.1 ▸ hB.ne_of_idx 8 20, hp.2.1 ▸ hB.ne_of_idx 8 21⟩)
          (fun p hp => hfr p (by rcases hp with h | h; { exact Or.inl h }; { exact Or.inr h.1 }))
          hB (fun q => hloc (gridAgent rank q))
          (fun _ h2 => by simp [phaseThread] at h2)
          (fun _ _ => hhist_p2)
          (fun h2 _ => by simp [phaseThread] at h2)
          (fun h2 => by simp [phaseThread] at h2 <;> omega)
          (fun h2 => by simp [phaseThread] at h2 <;> omega)
          (fun h2 => by simp [phaseThread] at h2 <;> omega)
          (fun h2 => by simp [phaseThread] at h2 <;> omega)
          (fun _ => (funext fun o => readCellInt_eq_of_cell (hfr _ (Or.inr (hB.ne_of_idx 3 8)))).trans (hinv.sorted_before_p4 (by omega)))
          (fun h2 _ => by simp [phaseThread] at h2)
          (fun h2 => by simp [phaseThread] at h2 <;> omega)
    · subst hcur; simp only at hseg_eq; exact hnoop_case hseg_eq (fun _ _ h => by dsimp only [st'] at h; simp [h1eq] at h; exact h) (fun n hn hle => by dsimp only [st'] at hle; simp [h1eq, h1] at hle; simp at hn; omega)
    · subst hcur; simp only at hseg_eq; exact hnoop_case hseg_eq (fun _ _ h => by dsimp only [st'] at h; simp [h1eq] at h; exact h) (fun n hn hle => by dsimp only [st'] at hle; simp [h1eq, h1] at hle; simp at hn; omega)
    · subst hcur; simp only at hseg_eq; exact hnoop_case hseg_eq (fun _ _ h => by dsimp only [st'] at h; simp [h1eq] at h; exact h) (fun n hn hle => by dsimp only [st'] at hle; simp [h1eq, h1] at hle; simp at hn; omega)
    · -- s1 1 = 12: k1Phase4 (ph = 3)
      subst hcur; simp only at hseg_eq; rw [hseg_eq] at success
      obtain ⟨hh4', hs4', hfr, hloc⟩ := k1Phase4_mem hB success
      have hs1_0_ge : 10 ≤ st.s1 0 := hinv.pcInv.k1_bar_order 1 ⟨2, by decide⟩ (by show 4 * 2 + 4 ≤ _; omega) 0
      have hs1_0_le : st.s1 0 ≤ 15 := by
        by_contra hgt; push Not at hgt
        have := hinv.pcInv.k1_bar_order 0 ⟨3, by decide⟩ (by show 4 * 3 + 4 ≤ _; omega) 1; dsimp only at this; omega
      have hmp3 := hinv.mpad_after_p3 (by omega)
      have hsb4 := hinv.sorted_before_p4 (by omega)
      refine ⟨st', hi.setK1Seg ⟨3, by decide⟩ f.history.length, ?_⟩
      simpa [st', h1, phaseThread, hseg_eq, l, gridSize] using
        streamInv_step_k1_active_helper (ph := ⟨3, by decide⟩) hinv (by simp [phaseThread, h1])
          (by simpa [st', h1, phaseThread, l, gridSize, hseg_eq] using hpc')
          (by simp [hseg_eq, phaseThread, gridSize]; exact ⟨rfl, rfl⟩)
          (fun p hp => by
            rcases hp with hp | (hp | hp) <;> simp only [k1Phase4Seg, cellSeg, regionRange, Set.mem_setOf_eq] at hp
            · exact ⟨hp.2.1 ▸ hB.ne_of_idx 11 20, hp.2.1 ▸ hB.ne_of_idx 11 21⟩
            · exact ⟨hp.2.1 ▸ hB.ne_of_idx 8 20, hp.2.1 ▸ hB.ne_of_idx 8 21⟩
            · exact ⟨hp.2.1 ▸ hB.ne_of_idx 3 20, hp.2.1 ▸ hB.ne_of_idx 3 21⟩)
          (fun p hp => hfr p (by rcases hp with h | h; { exact Or.inl h }; { exact Or.inr ⟨h.1, h.2.2.2.2⟩ }))
          hB (fun q => hloc (gridAgent rank q))
          (fun _ h2 => by simp [phaseThread] at h2)
          (fun _ h2 => by simp [phaseThread] at h2)
          (fun _ _ => hh4')
          (fun h2 => by simp [phaseThread] at h2 <;> omega)
          (fun _ e he => by
            have hc : padAccOf cfg B rank mem e = padAccOf cfg B rank f.mem e := by
              unfold padAccOf; simp only [he, ↓reduceIte]; exact readCellNat_eq_of_cell (hfr _ (Or.inr ⟨hB.ne_of_idx 9 8, hB.ne_of_idx 9 3⟩))
            rw [hc]; exact hinv.padAcc_after_p3 (by omega) e he)
          (fun _ e he r' hr' => by
            have hc : rankAccOf cfg B rank mem e r' = rankAccOf cfg B rank f.mem e r' := by
              unfold rankAccOf; simp only [he, hr', and_self, ↓reduceIte]; exact readCellNat_eq_of_cell (hfr _ (Or.inr ⟨hB.ne_of_idx 10 8, hB.ne_of_idx 10 3⟩))
            rw [hc]; exact hinv.rankAcc_after_p3 (by omega) e he r' hr')
          (fun _ => by rw [readCellNat_eq_of_cell (hfr _ (Or.inr ⟨hB.ne_of_idx 11 8, hB.ne_of_idx 11 3⟩))]; exact hmp3)
          (fun h2 => by simp [phaseThread] at h2)
          (fun _ _ => funext fun o => by rw [hs4' o, hmp3, hsb4])
          (fun h2 => by simp [phaseThread] at h2 <;> omega)
    · subst hcur; simp only at hseg_eq; exact hnoop_case hseg_eq (fun _ _ h => by dsimp only [st'] at h; simp [h1eq] at h; exact h) (fun n hn hle => by dsimp only [st'] at hle; simp [h1eq, h1] at hle; simp at hn; omega)
    · subst hcur; simp only at hseg_eq; exact hnoop_case hseg_eq (fun _ _ h => by dsimp only [st'] at h; simp [h1eq] at h; exact h) (fun n hn hle => by dsimp only [st'] at hle; simp [h1eq, h1] at hle; simp at hn; omega)
    · subst hcur; simp only at hseg_eq; exact hnoop_case hseg_eq (fun _ _ h => by dsimp only [st'] at h; simp [h1eq] at h; exact h) (fun n hn hle => by dsimp only [st'] at hle; simp [h1eq, h1] at hle; simp at hn; omega)

/-- Helper: `step` of a K2 thread's segment preserves `StreamInvAt`. -/
theorem streamInv_step_k2_seg
    {cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      rank symm reach w σ₀ schedHist schedScatter schedSwiz x r f st hi}
    (hB : B.Valid)
    (hswizRank : swizRank < cfg.tpSize)
    (hposL : 0 < localTpSize) (hdvd : localTpSize ∣ cfg.tpSize)
    (hinv : StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r f st hi)
    {idx : Fin 2} {pc : StreamPC} {seg : Segment} {mem : DistState}
    (atPC : f.pc (k2Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) idx) = some (.ready pc))
    (code : seg = ((routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w).program (k2Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) idx)).segment pc)
    (hstep : step (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w) f (.agent (k2Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) idx))
      { f with
        mem := mem
        history := f.history ++ [.segment (k2Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) idx) (seg.reads f.mem) (seg.writes f.mem)]
        pc := Function.update f.pc (k2Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) idx)
          (((routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
            swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
            rank symm reach w).program (k2Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) idx)).next pc f.mem).cursor })
    (success : seg.run f.mem = some mem) :
    ∃ st' hi', StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r
      { f with
        mem := mem
        history := f.history ++ [.segment (k2Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) idx) (seg.reads f.mem) (seg.writes f.mem)]
        pc := Function.update f.pc (k2Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) idx)
          (((routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
            swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
            rank symm reach w).program (k2Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) idx)).next pc f.mem).cursor }
      st' hi' := by
  let gridSize := cfg.numBlockM * ((N + BN - 1) / BN)
  let l := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val) rank symm reach w
  have hcur : k2Cursor B rank gridSize idx (st.s2 idx) = some (.ready pc) :=
    (hinv.pcInv.pc_k2 idx).symm.trans atPC
  obtain ⟨_, hsle, hnext⟩ := k2_seg_cursor B rank gridSize idx (hinv.pcInv.s2_le idx) hcur
  let st' : PCStages gridSize := ⟨st.s1, Function.update st.s2 idx (st.s2 idx + 1), st.sc⟩
  have hpc' : PCInvAt B rank gridSize l { f with mem := mem, history := f.history ++ [.segment (k2Thread rank gridSize idx) (seg.reads f.mem) (seg.writes f.mem)], pc := Function.update f.pc (k2Thread rank gridSize idx) ((l.program (k2Thread rank gridSize idx)).next pc f.mem).cursor } st' := by
    apply pcInv_step_exact hinv.pcInv hstep
    · exact hinv.pcInv.s1_le
    · intro j; dsimp only [st']; by_cases h : j = idx
      · subst h; rw [Function.update_self]; omega
      · rw [Function.update_of_ne h]; exact hinv.pcInv.s2_le j
    · exact hinv.pcInv.sc_le
    · intro i; dsimp only [gridSize]; rw [Function.update_of_ne (k1Thread_ne_k2Thread rank _ i idx)]; exact hinv.pcInv.pc_k1 i
    · intro j; dsimp only [st']; by_cases h : j = idx
      · subst h; rw [Function.update_self, Function.update_self]
        have heq : (l.program (k2Thread rank gridSize j)).next pc f.mem = k2Next B rank gridSize (k2Thread rank gridSize j) pc := by
          rcases Fin.eq_zero_or_eq_succ j with rfl | ⟨k, rfl⟩
          · simp [l, routingConsumerLaunch, gridSize,
              (k1Thread_ne_k2Thread rank gridSize 0 0).symm, (k1Thread_ne_k2Thread rank gridSize 1 0).symm]
          · obtain rfl : k = 0 := Subsingleton.elim k 0
            simp [l, routingConsumerLaunch, gridSize,
              (k1Thread_ne_k2Thread rank gridSize 0 1).symm, (k1Thread_ne_k2Thread rank gridSize 1 1).symm,
              (k2Thread_0_ne_1 rank gridSize).symm]
        rw [heq]; exact hnext
      · have hne : k2Thread rank gridSize j ≠ k2Thread rank gridSize idx := fun e => h (k2Thread_inj e)
        rw [Function.update_of_ne hne, Function.update_of_ne h]; exact hinv.pcInv.pc_k2 j
    · intro p hp; dsimp only [gridSize]; rw [Function.update_of_ne (k2Thread_ne_gridAgent rank _ p idx).symm]; exact hinv.pcInv.pc_cons p hp
  have hnoop_case : seg = noopSeg (k2Thread rank gridSize idx) →
      (∀ n ∈ [2, 3, 4, 6, 8, 10, 11, 12, 14, 16, 18, 19, 20], n ≤ st'.s2 0 → n ≤ st.s2 0) →
      (∀ n ∈ [2, 4, 6, 7, 8, 10, 12, 14, 15, 16, 18, 20], n ≤ st'.s2 1 → n ≤ st.s2 1) →
      ∃ st' hi', StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
        schedHist schedScatter schedSwiz x r
        { f with mem := mem, history := f.history ++ [.segment (k2Thread rank gridSize idx) (seg.reads f.mem) (seg.writes f.mem)], pc := Function.update f.pc (k2Thread rank gridSize idx) ((l.program (k2Thread rank gridSize idx)).next pc f.mem).cursor } st' hi' := by
    intro hseg hno0 hno1
    rw [hseg] at success; cases success
    refine ⟨st', hi, streamInv_step_noop hinv hpc' rfl (by rw [hseg]; rfl)
      (fun _ => le_refl _)
      (fun j => by dsimp only [st']; by_cases h : j = idx; { subst h; rw [Function.update_self]; omega }; { rw [Function.update_of_ne h] })
      (fun _ _ => le_refl _)
      (fun _ _ h => h) (fun _ _ h => h) hno0 hno1 (fun _ _ _ _ h => h)⟩
  let h := (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1
  let accTiles := ntilesByExpertAccFrom cfg h
  let accRank := ntokensByExpertByRankAccFrom h
  let bOf := fun u => bisectRightWithOffset accTiles u cfg.numExperts
  let expOf := fun u => (bOf u).1
  let offExpOf := fun u => (bOf u).2.1
  let stgOf := fun u => (getTileStage (bOf u).2.2 swizRank cfg.tpSize localTpSize cfg.tileSizeM (accRank (expOf u))).1
  let segSOf := fun u => (getTileStage (bOf u).2.2 swizRank cfg.tpSize localTpSize cfg.tileSizeM (accRank (expOf u))).2.1
  let segEOf := fun u => (getTileStage (bOf u).2.2 swizRank cfg.tpSize localTpSize cfg.tileSizeM (accRank (expOf u))).2.2
  let active := (schedSwiz.map Fin.val).filter (fun u => decide (u < ntilesNextPow2))
  have hactive_lt : ∀ u ∈ active, u < ntilesFrom cfg h := by
    intro u hu
    simp only [active, List.mem_filter, List.mem_map] at hu
    obtain ⟨⟨v, _, rfl⟩, _⟩ := hu
    exact v.isLt
  rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨j, rfl⟩
  · have hseg_eq : seg = (match (generalizing := false) pc with
        | .k2Phase1 => k2Phase1Seg cfg B rank gridSize
        | .k2Phase3 => k2Phase3Seg cfg B swizRank localTpSize ntilesNextPow2 (schedSwiz.map Fin.val) rank gridSize
        | .k2Phase5 => k2Phase5Seg cfg B swizRank localTpSize ntilesNextPow2 (schedSwiz.map Fin.val) rank gridSize
        | _ => noopSeg (k2Thread rank gridSize 0)) := by
      refine code.trans ?_; simp only [l, routingConsumerLaunch, gridSize, (k1Thread_ne_k2Thread rank gridSize 0 0).symm, (k1Thread_ne_k2Thread rank gridSize 1 0).symm, ↓reduceIte]; cases pc <;> rfl
    have hs20 : st.s2 0 = 0 ∨ st.s2 0 = 1 ∨ st.s2 0 = 2 ∨ st.s2 0 = 3 ∨ st.s2 0 = 4 ∨ st.s2 0 = 5 ∨ st.s2 0 = 6 ∨ st.s2 0 = 7 ∨ st.s2 0 = 8 ∨ st.s2 0 = 9 ∨ st.s2 0 = 10 ∨ st.s2 0 = 11 ∨ st.s2 0 = 12 ∨ st.s2 0 = 13 ∨ st.s2 0 = 14 ∨ st.s2 0 = 15 ∨ st.s2 0 = 16 ∨ st.s2 0 = 17 ∨ st.s2 0 = 18 ∨ st.s2 0 = 19 ∨ st.s2 0 = 20 := by omega
    rcases hs20 with h0 | h0 | h0 | h0 | h0 | h0 | h0 | h0 | h0 | h0 | h0 | h0 | h0 | h0 | h0 | h0 | h0 | h0 | h0 | h0 | h0 <;> simp [k2Cursor, h0] at hcur
    · subst hcur; simp only at hseg_eq; exact hnoop_case hseg_eq (fun n hn hle => by dsimp only [st'] at hle; rw [Function.update_self, h0] at hle; simp at hn; omega) (fun _ _ h => by dsimp only [st'] at h; rw [Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0)] at h; exact h)
    · -- s2 0 = 2: k2Phase1 (ph = 0)
      subst hcur; simp only at hseg_eq; rw [hseg_eq] at success
      obtain ⟨hswR', hntA', hntT', hfr, hloc⟩ := k2Phase1_mem hB success
      have hs1_0_ge : 18 ≤ st.s1 0 := hinv.k2_after_k1 0 (by omega) 0
      have hhist_cur : histOf cfg B rank f.mem = h := hinv.hist_after_p5 (by omega)
      have hs2_1_le : st.s2 1 ≤ 5 := by
        by_contra hgt; push Not at hgt
        have := hinv.pcInv.k2_bar_order 1 ⟨0, by decide⟩ (by show 4 * 0 + 6 ≤ _; omega) 0; dsimp only at this; omega
      refine ⟨st', hi.setK2Seg ⟨0, by decide⟩ f.history.length, ?_⟩
      simpa [st', h0, phaseThread, hseg_eq, l, gridSize] using
        streamInv_step_k2_active_helper (ph := ⟨0, by decide⟩) hinv (by simp [phaseThread, h0])
          (by simpa [st', h0, phaseThread, l, gridSize, hseg_eq] using hpc')
          (by simp [hseg_eq, phaseThread, gridSize]; exact ⟨rfl, rfl⟩)
          (fun p hp => by
            rcases hp with hp | ((hp | hp) | hp) <;> simp only [k2Phase1Seg, cellSeg, regionRange, Set.mem_setOf_eq] at hp
            · exact ⟨hp.2.1 ▸ hB.ne_of_idx 8 20, hp.2.1 ▸ hB.ne_of_idx 8 21⟩
            · exact ⟨hp.2.1 ▸ hB.ne_of_idx 12 20, hp.2.1 ▸ hB.ne_of_idx 12 21⟩
            · exact ⟨hp.2.1 ▸ hB.ne_of_idx 13 20, hp.2.1 ▸ hB.ne_of_idx 13 21⟩
            · exact ⟨hp.2.1 ▸ hB.ne_of_idx 14 20, hp.2.1 ▸ hB.ne_of_idx 14 21⟩)
          (fun p hp => hfr p (by rcases hp with h' | h'; { exact Or.inl h' }; { exact Or.inr ⟨h'.1, h'.2.1, h'.2.2.1⟩ }))
          hB (fun q => hloc (gridAgent rank q))
          (fun _ e he r' hr' => by rw [hswR' e he r' hr', hhist_cur])
          (fun _ e he => by rw [hntA' e he, hhist_cur])
          (fun _ => by rw [hntT', hhist_cur])
          (fun h1 _ => by simp [phaseThread] at h1 <;> omega)
          (fun h1 => by simp [phaseThread] at h1)
          (fun h1 => by simp [phaseThread] at h1)
          (fun h1 => by simp [phaseThread] at h1 <;> omega)
          (fun _ => by
            have heq : staleSwizOf mem rank B = staleSwizOf f.mem rank B := by
              unfold staleSwizOf; congr 1
              · funext o; exact readCellInt_eq_of_cell (hfr _ (Or.inr ⟨hB.ne_of_idx 4 12, hB.ne_of_idx 4 13, hB.ne_of_idx 4 14⟩))
              · funext o; exact readCellInt_eq_of_cell (hfr _ (Or.inr ⟨hB.ne_of_idx 5 12, hB.ne_of_idx 5 13, hB.ne_of_idx 5 14⟩))
              · funext o; exact readCellInt_eq_of_cell (hfr _ (Or.inr ⟨hB.ne_of_idx 18 12, hB.ne_of_idx 18 13, hB.ne_of_idx 18 14⟩))
              · funext o; exact readCellInt_eq_of_cell (hfr _ (Or.inr ⟨hB.ne_of_idx 19 12, hB.ne_of_idx 19 13, hB.ne_of_idx 19 14⟩))
            rw [heq]; exact hinv.swiz_before_p5 (by omega))
          (fun h1 => by simp [phaseThread] at h1)
    · subst hcur; simp only at hseg_eq; exact hnoop_case hseg_eq (fun n hn hle => by dsimp only [st'] at hle; rw [Function.update_self, h0] at hle; simp at hn; omega) (fun _ _ h => by dsimp only [st'] at h; rw [Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0)] at h; exact h)
    · subst hcur; simp only at hseg_eq; exact hnoop_case hseg_eq (fun n hn hle => by dsimp only [st'] at hle; rw [Function.update_self, h0] at hle; simp at hn; omega) (fun _ _ h => by dsimp only [st'] at h; rw [Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0)] at h; exact h)
    · subst hcur; simp only at hseg_eq; exact hnoop_case hseg_eq (fun n hn hle => by dsimp only [st'] at hle; rw [Function.update_self, h0] at hle; simp at hn; omega) (fun _ _ h => by dsimp only [st'] at h; rw [Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0)] at h; exact h)
    · -- s2 0 = 10: k2Phase3 (ph = 2)
      subst hcur; simp only at hseg_eq; rw [hseg_eq] at success
      obtain ⟨hsh3', hof3', hfr, hloc⟩ := k2Phase3_mem hB success
      have hs2_1_ge : 8 ≤ st.s2 1 := hinv.pcInv.k2_bar_order 0 ⟨1, by decide⟩ (by show 4 * 1 + 6 ≤ _; omega) 1
      have hs2_1_le : st.s2 1 ≤ 13 := by
        by_contra hgt; push Not at hgt
        have := hinv.pcInv.k2_bar_order 1 ⟨2, by decide⟩ (by show 4 * 2 + 6 ≤ _; omega) 0; dsimp only at this; omega
      have hswR := hinv.swizRankAcc_after_p1 (by omega)
      have hntA := hinv.ntilesAcc_after_p1 (by omega)
      have hntT := hinv.ntilesTmp_after_p1 (by omega)
      have hsh0 := hinv.stageHist_after_p2 (by omega) (by omega)
      have hrun_eq : runStageHistPhase (k2TileFuncs cfg B swizRank localTpSize rank f.mem).1
          (k2TileFuncs cfg B swizRank localTpSize rank f.mem).2.2.1
          (stageHistOf cfg B rank f.mem) active =
          runStageHistPhase expOf stgOf (fun _ _ => 0) active := by
        apply runStageHistPhase_congr
        · intro u hu; exact (k2TileFuncs_eq_functional cfg B swizRank localTpSize rank f.mem h hswizRank hntA hswR (hactive_lt u hu)).2.1
        · intro u hu; exact (k2TileFuncs_eq_functional cfg B swizRank localTpSize rank f.mem h hswizRank hntA hswR (hactive_lt u hu)).2.2.2.1
        · exact hsh0
      refine ⟨st', hi.setK2Seg ⟨2, by decide⟩ f.history.length, ?_⟩
      simpa [st', h0, phaseThread, hseg_eq, l, gridSize] using
        streamInv_step_k2_active_helper (ph := ⟨2, by decide⟩) hinv (by simp [phaseThread, h0])
          (by simpa [st', h0, phaseThread, l, gridSize, hseg_eq] using hpc')
          (by simp [hseg_eq, phaseThread, gridSize]; exact ⟨rfl, rfl⟩)
          (fun p hp => by
            rcases hp with (((hp | hp) | hp) | hp) | (hp | hp)
            all_goals simp only [k2Phase3Seg, cellSeg, regionRange, Set.mem_setOf_eq] at hp
            · exact ⟨hp.2.1 ▸ hB.ne_of_idx 12 20, hp.2.1 ▸ hB.ne_of_idx 12 21⟩
            · exact ⟨hp.2.1 ▸ hB.ne_of_idx 13 20, hp.2.1 ▸ hB.ne_of_idx 13 21⟩
            · exact ⟨hp.2.1 ▸ hB.ne_of_idx 14 20, hp.2.1 ▸ hB.ne_of_idx 14 21⟩
            · exact ⟨hp.2.1 ▸ hB.ne_of_idx 15 20, hp.2.1 ▸ hB.ne_of_idx 15 21⟩
            · exact ⟨hp.2.1 ▸ hB.ne_of_idx 15 20, hp.2.1 ▸ hB.ne_of_idx 15 21⟩
            · exact ⟨hp.2.1 ▸ hB.ne_of_idx 16 20, hp.2.1 ▸ hB.ne_of_idx 16 21⟩)
          (fun p hp => hfr p (by rcases hp with h' | h'; { exact Or.inl h' }; { exact Or.inr ⟨h'.2.2.2.1, h'.2.2.2.2.1⟩ }))
          hB (fun q => hloc (gridAgent rank q))
          (fun _ e he r' hr' => by
            have hc : swizRankAccOf cfg B rank mem e r' = swizRankAccOf cfg B rank f.mem e r' := by
              unfold swizRankAccOf; simp only [he, hr', and_self, ↓reduceIte]; exact readCellNat_eq_of_cell (hfr _ (Or.inr ⟨hB.ne_of_idx 12 15, hB.ne_of_idx 12 16⟩))
            rw [hc]; exact hswR e he r' hr')
          (fun _ e he => by
            have hc : ntilesAccOf cfg B rank mem e = ntilesAccOf cfg B rank f.mem e := by
              unfold ntilesAccOf; simp only [he, ↓reduceIte]; exact readCellNat_eq_of_cell (hfr _ (Or.inr ⟨hB.ne_of_idx 13 15, hB.ne_of_idx 13 16⟩))
            rw [hc]; exact hntA e he)
          (fun _ => by rw [readCellNat_eq_of_cell (hfr _ (Or.inr ⟨hB.ne_of_idx 14 15, hB.ne_of_idx 14 16⟩))]; exact hntT)
          (fun _ h2 => by simp [phaseThread] at h2)
          (fun _ e he s hs' => by rw [hsh3' e he s hs']; exact congrFun (congrFun (congrArg Prod.fst hrun_eq) e) s)
          (fun _ u hu => by rw [hof3' u (by rw [hntT]; exact hu)]; exact congrFun (congrArg Prod.snd hrun_eq) u)
          (fun h1 => by simp [phaseThread] at h1 <;> omega)
          (fun _ => by
            have heq : staleSwizOf mem rank B = staleSwizOf f.mem rank B := by
              unfold staleSwizOf; congr 1
              · funext o; exact readCellInt_eq_of_cell (hfr _ (Or.inr ⟨hB.ne_of_idx 4 15, hB.ne_of_idx 4 16⟩))
              · funext o; exact readCellInt_eq_of_cell (hfr _ (Or.inr ⟨hB.ne_of_idx 5 15, hB.ne_of_idx 5 16⟩))
              · funext o; exact readCellInt_eq_of_cell (hfr _ (Or.inr ⟨hB.ne_of_idx 18 15, hB.ne_of_idx 18 16⟩))
              · funext o; exact readCellInt_eq_of_cell (hfr _ (Or.inr ⟨hB.ne_of_idx 19 15, hB.ne_of_idx 19 16⟩))
            rw [heq]; exact hinv.swiz_before_p5 (by omega))
          (fun h1 => by simp [phaseThread] at h1)
    · subst hcur; simp only at hseg_eq; exact hnoop_case hseg_eq (fun n hn hle => by dsimp only [st'] at hle; rw [Function.update_self, h0] at hle; simp at hn; omega) (fun _ _ h => by dsimp only [st'] at h; rw [Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0)] at h; exact h)
    · subst hcur; simp only at hseg_eq; exact hnoop_case hseg_eq (fun n hn hle => by dsimp only [st'] at hle; rw [Function.update_self, h0] at hle; simp at hn; omega) (fun _ _ h => by dsimp only [st'] at h; rw [Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0)] at h; exact h)
    · subst hcur; simp only at hseg_eq; exact hnoop_case hseg_eq (fun n hn hle => by dsimp only [st'] at hle; rw [Function.update_self, h0] at hle; simp at hn; omega) (fun _ _ h => by dsimp only [st'] at h; rw [Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0)] at h; exact h)
    · -- s2 0 = 18: k2Phase5 (ph = 4)
      subst hcur; simp only at hseg_eq; rw [hseg_eq] at success
      obtain ⟨hnt5', hexp5', htil5', hss5', hse5', hfr, hloc⟩ := k2Phase5_mem hB success
      have hs2_1_ge : 16 ≤ st.s2 1 := hinv.pcInv.k2_bar_order 0 ⟨3, by decide⟩ (by show 4 * 3 + 6 ≤ _; omega) 1
      have hswR := hinv.swizRankAcc_after_p1 (by omega)
      have hntA := hinv.ntilesAcc_after_p1 (by omega)
      have hntT := hinv.ntilesTmp_after_p1 (by omega)
      have hsh3 := hinv.stageHist_after_p3 (by omega)
      have hof3 := hinv.offInStage_after_p3 (by omega)
      have hsa4 := hinv.stageAcc_after_p4 (by omega)
      have hswStale := hinv.swiz_before_p5 (by omega)
      let stgRes := runStageHistPhase expOf stgOf (fun _ _ => 0) active
      let dstFn := fun u => offExpOf u + offInExpertByStageFrom stgRes.1 (expOf u) (stgOf u) + stgRes.2 u
      have hmap_eq : k2Phase5Map cfg B swizRank localTpSize ntilesNextPow2 (schedSwiz.map Fin.val) rank f.mem =
          runK2ScatterMap expOf segSOf segEOf dstFn active := by
        unfold k2Phase5Map
        apply runK2ScatterMap_congr
        · intro u hu; exact (k2TileFuncs_eq_functional cfg B swizRank localTpSize rank f.mem h hswizRank hntA hswR (hactive_lt u hu)).2.1
        · intro u hu; exact (k2TileFuncs_eq_functional cfg B swizRank localTpSize rank f.mem h hswizRank hntA hswR (hactive_lt u hu)).2.2.2.2.1
        · intro u hu; exact (k2TileFuncs_eq_functional cfg B swizRank localTpSize rank f.mem h hswizRank hntA hswR (hactive_lt u hu)).2.2.2.2.2
        · intro u hu
          have hult := hactive_lt u hu
          have htf := k2TileFuncs_eq_functional cfg B swizRank localTpSize rank f.mem h hswizRank hntA hswR hult
          have hstg_lt : stgOf u < cfg.tpSize := stage_lt_tpSize cfg h swizRank localTpSize hswizRank hposL hdvd hult
          dsimp only [dstFn]
          rw [htf.2.1, htf.2.2.1, htf.2.2.2.1, hntT, if_pos hult, hof3 u hult]
          congr 1; congr 1
          unfold offInExpertByStageFrom
          split_ifs with hz; · rfl
          · exact hsa4 (expOf u) htf.1 (stgOf u - 1) (by omega)
      have hscat := runK2ScatterMap_eq_scatter expOf segSOf segEOf dstFn (staleSwizOf σ₀ rank B) (ntilesFrom cfg h) active
      have hswiz_res :
          let res := runRoutingAndSwizzle cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted)
            (staleSwizOf σ₀ rank B) swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwiz
          readCellInt mem rank B.experts = res.2.expertIds ∧
          readCellInt mem rank B.tiled = res.2.tiledM ∧
          readCellInt mem rank B.segS = res.2.segmentStart ∧
          readCellInt mem rank B.segE = res.2.segmentEnd ∧
          readCellInt mem rank B.ntiles 0 = (res.2.ntiles : Int) := by
        have hst1 : readCellInt f.mem rank B.experts = (staleSwizOf σ₀ rank B).expertIds := congrArg SwizzleStale.expertIds hswStale
        have hst2 : readCellInt f.mem rank B.tiled = (staleSwizOf σ₀ rank B).tiledM := congrArg SwizzleStale.tiledM hswStale
        have hst3 : readCellInt f.mem rank B.segS = (staleSwizOf σ₀ rank B).segmentStart := congrArg SwizzleStale.segmentStart hswStale
        have hst4 : readCellInt f.mem rank B.segE = (staleSwizOf σ₀ rank B).segmentEnd := congrArg SwizzleStale.segmentEnd hswStale
        refine ⟨funext fun o => ?_, funext fun o => ?_, funext fun o => ?_, funext fun o => ?_, ?_⟩
        · rw [hexp5' o, hmap_eq, hst1]; exact hscat.2.1 o
        · rw [htil5' o, hmap_eq, hst2]; exact hscat.2.2.1 o
        · rw [hss5' o, hmap_eq, hst3]; exact hscat.2.2.2.1 o
        · rw [hse5' o, hmap_eq, hst4]; exact hscat.2.2.2.2 o
        · rw [hnt5', hntT]; exact congrArg (fun n : Nat => (n : Int)) hscat.1.symm
      refine ⟨st', hi.setK2Seg ⟨4, by decide⟩ f.history.length, ?_⟩
      simpa [st', h0, phaseThread, hseg_eq, l, gridSize] using
        streamInv_step_k2_active_helper (ph := ⟨4, by decide⟩) hinv (by simp [phaseThread, h0])
          (by simpa [st', h0, phaseThread, l, gridSize, hseg_eq] using hpc')
          (by simp [hseg_eq, phaseThread, gridSize]; exact ⟨rfl, rfl⟩)
          (fun p hp => by
            rcases hp with ((((hp | hp) | hp) | hp) | hp) | (hp | hp)
            · simp only [k2Phase5Seg, cellSeg, regionRange, Set.mem_setOf_eq] at hp; exact ⟨hp.2.1 ▸ hB.ne_of_idx 12 20, hp.2.1 ▸ hB.ne_of_idx 12 21⟩
            · simp only [k2Phase5Seg, cellSeg, regionRange, Set.mem_setOf_eq] at hp; exact ⟨hp.2.1 ▸ hB.ne_of_idx 13 20, hp.2.1 ▸ hB.ne_of_idx 13 21⟩
            · simp only [k2Phase5Seg, cellSeg, regionRange, Set.mem_setOf_eq] at hp; exact ⟨hp.2.1 ▸ hB.ne_of_idx 14 20, hp.2.1 ▸ hB.ne_of_idx 14 21⟩
            · simp only [k2Phase5Seg, cellSeg, regionRange, Set.mem_setOf_eq] at hp; exact ⟨hp.2.1 ▸ hB.ne_of_idx 17 20, hp.2.1 ▸ hB.ne_of_idx 17 21⟩
            · simp only [k2Phase5Seg, cellSeg, regionRange, Set.mem_setOf_eq] at hp; exact ⟨hp.2.1 ▸ hB.ne_of_idx 16 20, hp.2.1 ▸ hB.ne_of_idx 16 21⟩
            · simp only [k2Phase5Seg, cellSeg, regionRange, Set.mem_setOf_eq] at hp; exact ⟨hp.2.1 ▸ hB.ne_of_idx 6 20, hp.2.1 ▸ hB.ne_of_idx 6 21⟩
            · simp only [k2Phase5Seg, cellSeg, Set.mem_setOf_eq] at hp
              rcases hp.2.1 with h' | h' | h' | h'
              · exact ⟨h' ▸ hB.ne_of_idx 4 20, h' ▸ hB.ne_of_idx 4 21⟩
              · exact ⟨h' ▸ hB.ne_of_idx 5 20, h' ▸ hB.ne_of_idx 5 21⟩
              · exact ⟨h' ▸ hB.ne_of_idx 18 20, h' ▸ hB.ne_of_idx 18 21⟩
              · exact ⟨h' ▸ hB.ne_of_idx 19 20, h' ▸ hB.ne_of_idx 19 21⟩)
          (fun p hp => hfr p (by rcases hp with h' | h'; { exact Or.inl h' }; { exact Or.inr ⟨h'.2.2.2.2.2.2.2.2.2.2, h'.2.2.2.2.2.2.1, h'.2.2.2.2.2.2.2.1, h'.2.2.2.2.2.2.2.2.1, h'.2.2.2.2.2.2.2.2.2.1⟩ }))
          hB (fun q => hloc (gridAgent rank q))
          (fun _ e he r' hr' => by
            have hc : swizRankAccOf cfg B rank mem e r' = swizRankAccOf cfg B rank f.mem e r' := by
              unfold swizRankAccOf; simp only [he, hr', and_self, ↓reduceIte]; exact readCellNat_eq_of_cell (hfr _ (Or.inr ⟨hB.ne_of_idx 12 6, hB.ne_of_idx 12 4, hB.ne_of_idx 12 5, hB.ne_of_idx 12 18, hB.ne_of_idx 12 19⟩))
            rw [hc]; exact hswR e he r' hr')
          (fun _ e he => by
            have hc : ntilesAccOf cfg B rank mem e = ntilesAccOf cfg B rank f.mem e := by
              unfold ntilesAccOf; simp only [he, ↓reduceIte]; exact readCellNat_eq_of_cell (hfr _ (Or.inr ⟨hB.ne_of_idx 13 6, hB.ne_of_idx 13 4, hB.ne_of_idx 13 5, hB.ne_of_idx 13 18, hB.ne_of_idx 13 19⟩))
            rw [hc]; exact hntA e he)
          (fun _ => by rw [readCellNat_eq_of_cell (hfr _ (Or.inr ⟨hB.ne_of_idx 14 6, hB.ne_of_idx 14 4, hB.ne_of_idx 14 5, hB.ne_of_idx 14 18, hB.ne_of_idx 14 19⟩))]; exact hntT)
          (fun _ h2 => by simp [phaseThread] at h2)
          (fun _ e he s hs' => by
            have hc : stageHistOf cfg B rank mem e s = stageHistOf cfg B rank f.mem e s := by
              unfold stageHistOf; simp only [he, hs', and_self, ↓reduceIte]; exact readCellNat_eq_of_cell (hfr _ (Or.inr ⟨hB.ne_of_idx 15 6, hB.ne_of_idx 15 4, hB.ne_of_idx 15 5, hB.ne_of_idx 15 18, hB.ne_of_idx 15 19⟩))
            rw [hc]; exact hsh3 e he s hs')
          (fun _ u hu => by rw [readCellNat_eq_of_cell (hfr _ (Or.inr ⟨hB.ne_of_idx 16 6, hB.ne_of_idx 16 4, hB.ne_of_idx 16 5, hB.ne_of_idx 16 18, hB.ne_of_idx 16 19⟩))]; exact hof3 u hu)
          (fun _ e he s hs' => by
            have hc : stageAccOf cfg B rank mem e s = stageAccOf cfg B rank f.mem e s := by
              unfold stageAccOf; simp only [he, hs', and_self, ↓reduceIte]; exact readCellNat_eq_of_cell (hfr _ (Or.inr ⟨hB.ne_of_idx 17 6, hB.ne_of_idx 17 4, hB.ne_of_idx 17 5, hB.ne_of_idx 17 18, hB.ne_of_idx 17 19⟩))
            rw [hc]; exact hsa4 e he s hs')
          (fun h2 => by simp [phaseThread] at h2)
          (fun _ => hswiz_res)
    · subst hcur; simp only at hseg_eq; exact hnoop_case hseg_eq (fun n hn hle => by dsimp only [st'] at hle; rw [Function.update_self, h0] at hle; simp at hn; omega) (fun _ _ h => by dsimp only [st'] at h; rw [Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0)] at h; exact h)
  · obtain rfl : j = 0 := Subsingleton.elim j 0
    have h1eq : (0 : Fin 1).succ = (1 : Fin 2) := rfl
    simp only [h1eq] at atPC code hstep hcur hsle hnext st' hpc' hnoop_case ⊢
    have hseg_eq : seg = (match (generalizing := false) pc with
        | .k2Phase2 => k2Phase2Seg cfg B rank gridSize
        | .k2Phase4 => k2Phase4Seg cfg B rank gridSize
        | _ => noopSeg (k2Thread rank gridSize 1)) := by
      refine code.trans ?_; simp only [l, routingConsumerLaunch, gridSize, (k1Thread_ne_k2Thread rank gridSize 0 1).symm, (k1Thread_ne_k2Thread rank gridSize 1 1).symm, (k2Thread_0_ne_1 rank gridSize).symm, ↓reduceIte]; cases pc <;> rfl
    have hs20 : st.s2 1 = 0 ∨ st.s2 1 = 1 ∨ st.s2 1 = 2 ∨ st.s2 1 = 3 ∨ st.s2 1 = 4 ∨ st.s2 1 = 5 ∨ st.s2 1 = 6 ∨ st.s2 1 = 7 ∨ st.s2 1 = 8 ∨ st.s2 1 = 9 ∨ st.s2 1 = 10 ∨ st.s2 1 = 11 ∨ st.s2 1 = 12 ∨ st.s2 1 = 13 ∨ st.s2 1 = 14 ∨ st.s2 1 = 15 ∨ st.s2 1 = 16 ∨ st.s2 1 = 17 ∨ st.s2 1 = 18 ∨ st.s2 1 = 19 ∨ st.s2 1 = 20 := by omega
    rcases hs20 with h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 <;> simp [k2Cursor, h1] at hcur
    · subst hcur; simp only at hseg_eq; exact hnoop_case hseg_eq (fun _ _ h => by dsimp only [st'] at h; simp [h1eq] at h; exact h) (fun n hn hle => by dsimp only [st'] at hle; simp [h1eq, h1] at hle; simp at hn; omega)
    · subst hcur; simp only at hseg_eq; exact hnoop_case hseg_eq (fun _ _ h => by dsimp only [st'] at h; simp [h1eq] at h; exact h) (fun n hn hle => by dsimp only [st'] at hle; simp [h1eq, h1] at hle; simp at hn; omega)
    · subst hcur; simp only at hseg_eq; exact hnoop_case hseg_eq (fun _ _ h => by dsimp only [st'] at h; simp [h1eq] at h; exact h) (fun n hn hle => by dsimp only [st'] at hle; simp [h1eq, h1] at hle; simp at hn; omega)
    · -- s2 1 = 6: k2Phase2 (ph = 1)
      subst hcur; simp only at hseg_eq; rw [hseg_eq] at success
      obtain ⟨hsh2', hfr, hloc⟩ := k2Phase2_mem success
      have hs2_0_ge : 4 ≤ st.s2 0 := hinv.pcInv.k2_bar_order 1 ⟨0, by decide⟩ (by show 4 * 0 + 6 ≤ _; omega) 0
      have hs2_0_le : st.s2 0 ≤ 9 := by
        by_contra hgt; push Not at hgt
        have := hinv.pcInv.k2_bar_order 0 ⟨1, by decide⟩ (by show 4 * 1 + 6 ≤ _; omega) 1; dsimp only at this; omega
      refine ⟨st', hi.setK2Seg ⟨1, by decide⟩ f.history.length, ?_⟩
      simpa [st', h1, phaseThread, hseg_eq, l, gridSize] using
        streamInv_step_k2_active_helper (ph := ⟨1, by decide⟩) hinv (by simp [phaseThread, h1])
          (by simpa [st', h1, phaseThread, l, gridSize, hseg_eq] using hpc')
          (by simp [hseg_eq, phaseThread, gridSize]; exact ⟨rfl, rfl⟩)
          (fun p hp => by
            rcases hp with hp | hp
            · simp [k2Phase2Seg, cellSeg] at hp
            · simp only [k2Phase2Seg, cellSeg, regionRange, Set.mem_setOf_eq] at hp
              exact ⟨hp.2.1 ▸ hB.ne_of_idx 15 20, hp.2.1 ▸ hB.ne_of_idx 15 21⟩)
          (fun p hp => hfr p (by rcases hp with h' | h'; { exact Or.inl h' }; { exact Or.inr h'.2.2.2.1 }))
          hB (fun q => hloc (gridAgent rank q))
          (fun _ e he r' hr' => by
            have hc : swizRankAccOf cfg B rank mem e r' = swizRankAccOf cfg B rank f.mem e r' := by
              unfold swizRankAccOf; simp only [he, hr', and_self, ↓reduceIte]; exact readCellNat_eq_of_cell (hfr _ (Or.inr (hB.ne_of_idx 12 15)))
            rw [hc]; exact hinv.swizRankAcc_after_p1 (by omega) e he r' hr')
          (fun _ e he => by
            have hc : ntilesAccOf cfg B rank mem e = ntilesAccOf cfg B rank f.mem e := by
              unfold ntilesAccOf; simp only [he, ↓reduceIte]; exact readCellNat_eq_of_cell (hfr _ (Or.inr (hB.ne_of_idx 13 15)))
            rw [hc]; exact hinv.ntilesAcc_after_p1 (by omega) e he)
          (fun _ => by rw [readCellNat_eq_of_cell (hfr _ (Or.inr (hB.ne_of_idx 14 15)))]; exact hinv.ntilesTmp_after_p1 (by omega))
          (fun _ _ => hsh2')
          (fun h2 => by simp [phaseThread] at h2 <;> omega)
          (fun h2 => by simp [phaseThread] at h2 <;> omega)
          (fun h2 => by simp [phaseThread] at h2)
          (fun _ => by
            have heq : staleSwizOf mem rank B = staleSwizOf f.mem rank B := by
              unfold staleSwizOf; congr 1
              · funext o; exact readCellInt_eq_of_cell (hfr _ (Or.inr (hB.ne_of_idx 4 15)))
              · funext o; exact readCellInt_eq_of_cell (hfr _ (Or.inr (hB.ne_of_idx 5 15)))
              · funext o; exact readCellInt_eq_of_cell (hfr _ (Or.inr (hB.ne_of_idx 18 15)))
              · funext o; exact readCellInt_eq_of_cell (hfr _ (Or.inr (hB.ne_of_idx 19 15)))
            rw [heq]; exact hinv.swiz_before_p5 (by omega))
          (fun h2 => by simp [phaseThread] at h2 <;> omega)
    · subst hcur; simp only at hseg_eq; exact hnoop_case hseg_eq (fun _ _ h => by dsimp only [st'] at h; simp [h1eq] at h; exact h) (fun n hn hle => by dsimp only [st'] at hle; simp [h1eq, h1] at hle; simp at hn; omega)
    · subst hcur; simp only at hseg_eq; exact hnoop_case hseg_eq (fun _ _ h => by dsimp only [st'] at h; simp [h1eq] at h; exact h) (fun n hn hle => by dsimp only [st'] at hle; simp [h1eq, h1] at hle; simp at hn; omega)
    · subst hcur; simp only at hseg_eq; exact hnoop_case hseg_eq (fun _ _ h => by dsimp only [st'] at h; simp [h1eq] at h; exact h) (fun n hn hle => by dsimp only [st'] at hle; simp [h1eq, h1] at hle; simp at hn; omega)
    · -- s2 1 = 14: k2Phase4 (ph = 3)
      subst hcur; simp only at hseg_eq; rw [hseg_eq] at success
      obtain ⟨hsa4', hfr, hloc⟩ := k2Phase4_mem success
      have hs2_0_ge : 12 ≤ st.s2 0 := hinv.pcInv.k2_bar_order 1 ⟨2, by decide⟩ (by show 4 * 2 + 6 ≤ _; omega) 0
      have hs2_0_le : st.s2 0 ≤ 17 := by
        by_contra hgt; push Not at hgt
        have := hinv.pcInv.k2_bar_order 0 ⟨3, by decide⟩ (by show 4 * 3 + 6 ≤ _; omega) 1; dsimp only at this; omega
      have hsh3 := hinv.stageHist_after_p3 (by omega)
      refine ⟨st', hi.setK2Seg ⟨3, by decide⟩ f.history.length, ?_⟩
      simpa [st', h1, phaseThread, hseg_eq, l, gridSize] using
        streamInv_step_k2_active_helper (ph := ⟨3, by decide⟩) hinv (by simp [phaseThread, h1])
          (by simpa [st', h1, phaseThread, l, gridSize, hseg_eq] using hpc')
          (by simp [hseg_eq, phaseThread, gridSize]; exact ⟨rfl, rfl⟩)
          (fun p hp => by
            rcases hp with hp | hp <;> simp only [k2Phase4Seg, cellSeg, regionRange, Set.mem_setOf_eq] at hp
            · exact ⟨hp.2.1 ▸ hB.ne_of_idx 15 20, hp.2.1 ▸ hB.ne_of_idx 15 21⟩
            · exact ⟨hp.2.1 ▸ hB.ne_of_idx 17 20, hp.2.1 ▸ hB.ne_of_idx 17 21⟩)
          (fun p hp => hfr p (by rcases hp with h' | h'; { exact Or.inl h' }; { exact Or.inr h'.2.2.2.2.2.1 }))
          hB (fun q => hloc (gridAgent rank q))
          (fun _ e he r' hr' => by
            have hc : swizRankAccOf cfg B rank mem e r' = swizRankAccOf cfg B rank f.mem e r' := by
              unfold swizRankAccOf; simp only [he, hr', and_self, ↓reduceIte]; exact readCellNat_eq_of_cell (hfr _ (Or.inr (hB.ne_of_idx 12 17)))
            rw [hc]; exact hinv.swizRankAcc_after_p1 (by omega) e he r' hr')
          (fun _ e he => by
            have hc : ntilesAccOf cfg B rank mem e = ntilesAccOf cfg B rank f.mem e := by
              unfold ntilesAccOf; simp only [he, ↓reduceIte]; exact readCellNat_eq_of_cell (hfr _ (Or.inr (hB.ne_of_idx 13 17)))
            rw [hc]; exact hinv.ntilesAcc_after_p1 (by omega) e he)
          (fun _ => by rw [readCellNat_eq_of_cell (hfr _ (Or.inr (hB.ne_of_idx 14 17)))]; exact hinv.ntilesTmp_after_p1 (by omega))
          (fun _ h2 => by simp [phaseThread] at h2 <;> omega)
          (fun _ e he s hs' => by
            have hc : stageHistOf cfg B rank mem e s = stageHistOf cfg B rank f.mem e s := by
              unfold stageHistOf; simp only [he, hs', and_self, ↓reduceIte]; exact readCellNat_eq_of_cell (hfr _ (Or.inr (hB.ne_of_idx 15 17)))
            rw [hc]; exact hsh3 e he s hs')
          (fun _ u hu => by rw [readCellNat_eq_of_cell (hfr _ (Or.inr (hB.ne_of_idx 16 17)))]; exact hinv.offInStage_after_p3 (by omega) u hu)
          (fun _ e he s hs' => by
            rw [hsa4' e he s hs']
            unfold ntilesByExpertByStageAccFrom
            exact Finset.sum_congr rfl fun s' hs'' => hsh3 e he s' (by rw [Finset.mem_range] at hs''; omega))
          (fun _ => by
            have heq : staleSwizOf mem rank B = staleSwizOf f.mem rank B := by
              unfold staleSwizOf; congr 1
              · funext o; exact readCellInt_eq_of_cell (hfr _ (Or.inr (hB.ne_of_idx 4 17)))
              · funext o; exact readCellInt_eq_of_cell (hfr _ (Or.inr (hB.ne_of_idx 5 17)))
              · funext o; exact readCellInt_eq_of_cell (hfr _ (Or.inr (hB.ne_of_idx 18 17)))
              · funext o; exact readCellInt_eq_of_cell (hfr _ (Or.inr (hB.ne_of_idx 19 17)))
            rw [heq]; exact hinv.swiz_before_p5 (by omega))
          (fun h2 => by simp [phaseThread] at h2 <;> omega)
    · subst hcur; simp only at hseg_eq; exact hnoop_case hseg_eq (fun _ _ h => by dsimp only [st'] at h; simp [h1eq] at h; exact h) (fun n hn hle => by dsimp only [st'] at hle; simp [h1eq, h1] at hle; simp at hn; omega)
    · subst hcur; simp only at hseg_eq; exact hnoop_case hseg_eq (fun _ _ h => by dsimp only [st'] at h; simp [h1eq] at h; exact h) (fun n hn hle => by dsimp only [st'] at hle; simp [h1eq, h1] at hle; simp at hn; omega)
    · subst hcur; simp only at hseg_eq; exact hnoop_case hseg_eq (fun _ _ h => by dsimp only [st'] at h; simp [h1eq] at h; exact h) (fun n hn hle => by dsimp only [st'] at hle; simp [h1eq, h1] at hle; simp at hn; omega)

/-- Disjointness of consumer CTA write sets `consWriteSet` for distinct `p ≠ q`. -/
theorem consWriteSet_disjoint
    {cfg : RoutingConfig} {K bk : Nat} {posBk : 0 < bk} {B : StreamBuffers}
    {BN G N scm scn : Nat} {rank : Rank} {res : (Nat → Int) × SwizzleOutputs} {expertOf : Nat → Nat}
    (host : HostLaunch (cfg.toShape K bk posBk) BN G N scm scn)
    (hroute : RoutingTables (cfg.toShape K bk posBk).M cfg.tileSizeM res.2.ntiles cfg.numBlockM
      res.2.tiledM res.1 res.2.expertIds expertOf)
    {p q : Nat} (hp : p < cfg.numBlockM * ((N + BN - 1) / BN))
    (hq : q < cfg.numBlockM * ((N + BN - 1) / BN)) (hne : p ≠ q)
    {y : Addr} (hyp : y ∈ consWriteSet cfg B BN G N scm scn rank res p)
    (hyq : y ∈ consWriteSet cfg B BN G N scm scn rank res q) : False := by
  have hnbnPos : 0 < (N + BN - 1) / BN := Nat.div_pos (by have := host.posN; omega) host.posBN
  obtain ⟨perm, hperm⟩ := swizzle_perm (nbm := cfg.numBlockM) hnbnPos host.posG
  obtain ⟨h1, h2⟩ := stores_disjoint hroute host.layout hyp.2.2 hyq.2.2
  have hpq : perm ⟨q, hq⟩ = perm ⟨p, hp⟩ := by
    have e1 := hperm ⟨p, hp⟩
    have e2 := hperm ⟨q, hq⟩
    apply Prod.ext <;> apply Fin.ext
    · have := congrArg Prod.fst e1; have := congrArg Prod.fst e2; simp_all
    · have := congrArg Prod.snd e1; have := congrArg Prod.snd e2; simp_all
  exact hne (congrArg Fin.val (perm.injective hpq)).symm

/-- Helper: `step` of a Consumer CTA's segment preserves `StreamInvAt`. -/
theorem streamInv_step_cons_seg
    {cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      rank symm reach w σ₀ schedHist schedScatter schedSwiz x r f st hi}
    (hB : B.Valid)
    (hvalid : ValidTopkIds cfg (topkOf cfg B rank σ₀))
    (hswizRank : swizRank < cfg.tpSize)
    (hposL : 0 < localTpSize) (hdvd : localTpSize ∣ cfg.tpSize)
    (hpow2 : ntilesPad cfg (topkOf cfg B rank σ₀) ≤ ntilesNextPow2)
    (hHist : IsAtomicSchedule cfg.M schedHist) (hScatter : IsAtomicSchedule cfg.M schedScatter)
    (hSwiz : IsAtomicSchedule (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀)
        (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1) schedSwiz)
    (host : HostLaunch (cfg.toShape K bk posBk) BN G N scm scn)
    (hgrid : ∀ p < cfg.numBlockM * ((N + BN - 1) / BN),
      (σ₀.view (gridAgent rank p)).numPids 0 = cfg.numBlockM * ((N + BN - 1) / BN))
    (hgather : Gathered (cfg.toShape K bk posBk) x r (bufOf (σ₀.view (gridAgent rank 0)) B.a sam sak))
    (hinv : StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r f st hi)
    {p : Nat} (hp : p < cfg.numBlockM * ((N + BN - 1) / BN))
    {pc : StreamPC} {seg : Segment} {mem : DistState}
    (atPC : f.pc (gridAgent rank p) = some (.ready pc))
    (code : seg = ((routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w).program (gridAgent rank p)).segment pc)
    (hstep : step (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w) f (.agent (gridAgent rank p))
      { f with
        mem := mem
        history := f.history ++ [.segment (gridAgent rank p) (seg.reads f.mem) (seg.writes f.mem)]
        pc := Function.update f.pc (gridAgent rank p)
          (((routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
            swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
            rank symm reach w).program (gridAgent rank p)).next pc f.mem).cursor })
    (success : seg.run f.mem = some mem) :
    ∃ st' hi', StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r
      { f with
        mem := mem
        history := f.history ++ [.segment (gridAgent rank p) (seg.reads f.mem) (seg.writes f.mem)]
        pc := Function.update f.pc (gridAgent rank p)
          (((routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
            swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
            rank symm reach w).program (gridAgent rank p)).next pc f.mem).cursor }
      st' hi' := by
  let gridSize := cfg.numBlockM * ((N + BN - 1) / BN)
  let l := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val) rank symm reach w
  have hcur : consCursor B rank gridSize p (st.sc p hp) = some (.ready pc) :=
    (hinv.pcInv.pc_cons p hp).symm.trans atPC
  obtain ⟨hsle, hnext⟩ := cons_seg_cursor B rank gridSize p (hinv.pcInv.sc_le p hp) hcur
  let sc' : (q : Nat) → q < gridSize → Nat := fun q hq => if q = p then st.sc p hp + 1 else st.sc q hq
  let st' : PCStages gridSize := ⟨st.s1, st.s2, sc'⟩
  have hpc' : PCInvAt B rank gridSize l { f with mem := mem, history := f.history ++ [.segment (gridAgent rank p) (seg.reads f.mem) (seg.writes f.mem)], pc := Function.update f.pc (gridAgent rank p) ((l.program (gridAgent rank p)).next pc f.mem).cursor } st' := by
    apply pcInv_step_exact hinv.pcInv hstep
    · exact hinv.pcInv.s1_le
    · exact hinv.pcInv.s2_le
    · intro q hq; dsimp only [st', sc']; split_ifs with hqp
      · subst hqp; omega
      · exact hinv.pcInv.sc_le q hq
    · intro i; dsimp only [gridSize]; rw [Function.update_of_ne (k1Thread_ne_gridAgent rank _ p i)]; exact hinv.pcInv.pc_k1 i
    · intro i; dsimp only [gridSize]; rw [Function.update_of_ne (k2Thread_ne_gridAgent rank _ p i)]; exact hinv.pcInv.pc_k2 i
    · intro q hq; dsimp only [st', sc']; split_ifs with hqp
      · subst hqp; rw [Function.update_self]
        have heq : (l.program (gridAgent rank q)).next pc f.mem = consNext B rank gridSize (gridAgent rank q) pc := by
          dsimp only [l, routingConsumerLaunch, gridSize]
          rw [if_neg (k1Thread_ne_gridAgent rank _ q 0).symm, if_neg (k1Thread_ne_gridAgent rank _ q 1).symm,
              if_neg (k2Thread_ne_gridAgent rank _ q 0).symm, if_neg (k2Thread_ne_gridAgent rank _ q 1).symm]
          simp [gridAgent, gridCta, hq]
        rw [heq]; exact hnext
      · have hne : gridAgent rank q ≠ gridAgent rank p := by intro e; simp [gridAgent, gridCta] at e; exact hqp e
        rw [Function.update_of_ne hne]; exact hinv.pcInv.pc_cons q hq
  have hseg_eq : seg = (match (generalizing := false) pc with
      | .consBody => Segment.ofStmts (gridAgent rank p) (consumerStmts B.a B.b B.c B.sorted B.experts B.tiled B.ntiles
          cfg.tileSizeM BN bk G cfg.topk cfg.M N K sam sak sbe sbk sbn scm scn)
      | _ => noopSeg (gridAgent rank p)) := by
    have hprog : (l.program (gridAgent rank p)).segment pc = (match (generalizing := false) pc with
      | .consBody => Segment.ofStmts (gridAgent rank p) (consumerStmts B.a B.b B.c B.sorted B.experts B.tiled B.ntiles
          cfg.tileSizeM BN bk G cfg.topk cfg.M N K sam sak sbe sbk sbn scm scn)
      | _ => noopSeg (gridAgent rank p)) := by
      dsimp only [l, routingConsumerLaunch, gridSize]
      rw [if_neg (k1Thread_ne_gridAgent rank _ p 0).symm, if_neg (k1Thread_ne_gridAgent rank _ p 1).symm,
          if_neg (k2Thread_ne_gridAgent rank _ p 0).symm, if_neg (k2Thread_ne_gridAgent rank _ p 1).symm]
      simp only [gridAgent, gridCta, hp, exists_apply_eq_apply, and_self, ↓reduceIte]
      rw [if_pos ⟨trivial, p, hp, rfl⟩]; cases pc <;> rfl
    exact code.trans hprog
  have hsc_cases : st.sc p hp = 0 ∨ st.sc p hp = 1 ∨ st.sc p hp = 2 := by omega
  rcases hsc_cases with hsc | hsc | hsc <;> simp [consCursor, hsc] at hcur
  · -- stage 0: consStreamWait (noop)
    subst hcur; simp only at hseg_eq; rw [hseg_eq] at success; cases success
    refine ⟨st', hi, streamInv_step_noop hinv hpc' rfl (by rw [hseg_eq]; rfl)
      (fun _ => le_refl _) (fun _ => le_refl _)
      (fun q hq => by dsimp only [st', sc']; split_ifs with hqp; { subst hqp; omega }; { exact le_refl _ })
      (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h)
      (fun q hq n hn hle => by
        dsimp only [st', sc'] at hle; split_ifs at hle with hqp
        · subst hqp; rw [hsc] at hle; simp at hn; omega
        · exact hle)⟩
  · -- stage 2: consBody!
    subst hcur; simp only at hseg_eq
    have hs2_ge : 20 ≤ st.s2 0 := hinv.cons_after_k2 p hp (by omega) 0
    have hs1_ge : 18 ≤ st.s1 0 := hinv.k2_after_k1 0 (by omega) 0
    let res := runRoutingAndSwizzle cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted)
      (staleSwizOf σ₀ rank B) swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwiz
    obtain ⟨hS_mem, hT_mem, hE_mem, hN_mem, hroute⟩ :=
      streamInv_discharges_routingTables hB hvalid hswizRank hposL hdvd hpow2 hHist hScatter hSwiz hinv (by omega) (by omega)
    obtain ⟨hA_eq, hB_eq⟩ := streamInv_buf_w_eq hB hinv p
    have hloc_p := hinv.cons_local p hp (by omega)
    have hnp : (f.mem.view (gridAgent rank p)).numPids 0 = gridSize := by
      dsimp only [gridSize]; rw [← hgrid p hp]; exact (congrArg (fun s => s.numPids 0) hloc_p).symm
    have hroute_p : RoutingTables (cfg.toShape K bk posBk).M cfg.tileSizeM res.2.ntiles cfg.numBlockM
        (tbl (f.mem.view (gridAgent rank p)) B.tiled) (tbl (f.mem.view (gridAgent rank p)) B.sorted)
        (tbl (f.mem.view (gridAgent rank p)) B.experts) (topkOf cfg B rank σ₀) := by
      rw [hT_mem p, hS_mem p, hE_mem p]; exact hroute
    have hbufs := hB.launchBuffers
    have hInPlain : ∀ q, Inputs B.a B.b B.sorted B.experts B.tiled B.ntiles q → PlainRegion q := by
      have hp' := hbufs.plain
      simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at hp'
      rintro q (rfl | rfl | rfl | rfl | rfl | rfl) <;> tauto
    have hpc_plain : PlainRegion B.c := hB.plain B.c (by simp [StreamBuffers.allRegions])
    obtain ⟨hFR, hFW⟩ := cta_foot (f.mem.view (gridAgent rank p)) (cfg.toShape K bk posBk)
      B.a B.b B.c B.sorted B.experts B.tiled B.ntiles cfg.tileSizeM BN G N sam sak sbe sbk sbn scm scn
      cfg.numBlockM p res.2.ntiles (topkOf cfg B rank σ₀) host rfl hnp hp (hN_mem p) hroute_p
    obtain ⟨v, hv, hfr_v, hlane_v⟩ := cta_run f.mem (gridCta rank p) (cfg.toShape K bk posBk)
      B.a B.b B.c B.sorted B.experts B.tiled B.ntiles cfg.tileSizeM BN G N sam sak sbe sbk sbn scm scn
      cfg.numBlockM p res.2.ntiles x r (topkOf cfg B rank σ₀) host rfl hnp hp (hN_mem p) hroute_p
      (by change Gathered (cfg.toShape K bk posBk) x r (bufOf (f.mem.view (gridAgent rank p)) B.a sam sak); rw [hA_eq]; exact hgather)
    have hmem_eq : mem = f.mem.setView (gridAgent rank p) v := by
      rw [hseg_eq, Segment.ofStmts_run_view] at success
      simp only [gridAgent] at success
      have hv' : stepStmts (consumerStmts B.a B.b B.c B.sorted B.experts B.tiled B.ntiles
          cfg.tileSizeM BN bk G cfg.topk cfg.M N K sam sak sbe sbk sbn scm scn)
          (f.mem.view (Agent.cta (gridCta rank p))) = some v := by
        simpa [RoutingConfig.toShape, Shape.M, RoutingConfig.M] using hv
      rw [hv'] at success
      simp only [Option.map_some, Option.some.injEq] at success
      exact success.symm
    have hreads_sub : seg.reads f.mem ⊆ consReadSet B rank := by
      rw [hseg_eq]
      rintro y ⟨q, hq, rfl⟩
      have hq' := hFR hq
      exact ⟨by rw [address_plain_gridAgent rank p (hInPlain _ hq')],
             by rw [address_plain_gridAgent rank p (hInPlain _ hq')]; exact hq'⟩
    have hwrites_sub : seg.writes f.mem ⊆ consWriteSet cfg B BN G N scm scn rank res p := by
      rw [hseg_eq]
      rintro y ⟨q, hq, rfl⟩
      obtain ⟨hqc, hst⟩ := hFW hq
      rw [hT_mem p, hS_mem p] at hst
      refine ⟨?_, ?_, ?_⟩ <;> rw [address_plain_gridAgent rank p (by rw [hqc]; exact hpc_plain)]
      · exact hqc
      · exact hst
    have hframe_cell : ∀ y : Addr, y ∉ consWriteSet cfg B BN G N scm scn rank res p → mem.cell y = f.mem.cell y := by
      intro y hy
      have hfs := Segment.ofStmts_footprintSound (gridCta rank p)
        (consumerStmts B.a B.b B.c B.sorted B.experts B.tiled B.ntiles cfg.tileSizeM BN bk G cfg.topk cfg.M N K sam sak sbe sbk sbn scm scn)
      exact hfs.frame f.mem mem (by change (Segment.ofStmts (gridAgent rank p) _).run f.mem = some mem; rw [← hseg_eq]; exact success) y (fun hw => hy (hwrites_sub (by rw [hseg_eq]; exact hw)))
    have hcell_ne_c : ∀ y : Addr, (y.space ≠ .global rank ∨ y.region ≠ B.c) → mem.cell y = f.mem.cell y :=
      fun y hy => hframe_cell y (fun hmemW => by rcases hy with h | h; { exact h hmemW.1 }; { exact h hmemW.2.1 })
    have hwritten_p : ∀ y ∈ consWriteSet cfg B BN G N scm scn rank res p,
        mem.cell y = expectedCell (cfg.toShape K bk posBk) x r
          (wOf (σ₀.view (gridAgent rank 0)) B.b sbe sbk sbn) (topkOf cfg B rank σ₀) N scm scn y := by
      rintro ⟨sp, rg, o⟩ ⟨hsp, hrg, hst⟩
      simp only at hsp hrg hst; subst hsp; rw [hrg, hmem_eq]
      have haddr := address_plain_gridAgent rank p hpc_plain o
      have hset := DistState.cell_setSubView_of_visible f.mem (a := gridAgent rank p) (c := gridCta rank p)
        rfl v _ (ViewName.visible_address (gridAgent rank p) B.c o)
      rw [DistState.setView_eq_setSubView, ← haddr, hset, ViewName.name_address]
      obtain ⟨hrun, i, hi, j, hj, t, ht, hs, hcol, rfl⟩ := hst
      rw [← hT_mem p, ← hS_mem p] at hs
      have hl := hlane_v ⟨i, hi⟩ ⟨j, hj⟩ ⟨t, ht⟩ hrun hs hcol
      have hB' : wOf (f.mem.view (Agent.cta (gridCta rank p))) B.b sbe sbk sbn =
          wOf (σ₀.view (gridAgent rank 0)) B.b sbe sbk sbn := hB_eq
      rw [hB'] at hl; rw [haddr]
      exact hl.trans (expectedCell_eq (cfg.toShape K bk posBk) x r _ (topkOf cfg B rank σ₀) host.layout _ B.c ⟨t, ht⟩ hcol).symm
    have hcell_nonc : ∀ r' ∈ [B.hist, B.padAcc, B.rankAcc, B.mpad, B.sorted,
        B.swizRankAcc, B.ntilesAcc, B.ntilesTmp, B.stageHist, B.offInStage, B.stageAcc,
        B.experts, B.tiled, B.segS, B.segE, B.ntiles, B.stream1, B.stream2],
        ∀ o, mem.cell ⟨.global rank, r', o⟩ = f.mem.cell ⟨.global rank, r', o⟩ := by
      intro r' hr' o
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hr'
      rcases hr' with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl
      · exact hcell_ne_c _ (Or.inr (hB.ne_of_idx 8 2))
      · exact hcell_ne_c _ (Or.inr (hB.ne_of_idx 9 2))
      · exact hcell_ne_c _ (Or.inr (hB.ne_of_idx 10 2))
      · exact hcell_ne_c _ (Or.inr (hB.ne_of_idx 11 2))
      · exact hcell_ne_c _ (Or.inr (hB.ne_of_idx 3 2))
      · exact hcell_ne_c _ (Or.inr (hB.ne_of_idx 12 2))
      · exact hcell_ne_c _ (Or.inr (hB.ne_of_idx 13 2))
      · exact hcell_ne_c _ (Or.inr (hB.ne_of_idx 14 2))
      · exact hcell_ne_c _ (Or.inr (hB.ne_of_idx 15 2))
      · exact hcell_ne_c _ (Or.inr (hB.ne_of_idx 16 2))
      · exact hcell_ne_c _ (Or.inr (hB.ne_of_idx 17 2))
      · exact hcell_ne_c _ (Or.inr (hB.ne_of_idx 4 2))
      · exact hcell_ne_c _ (Or.inr (hB.ne_of_idx 5 2))
      · exact hcell_ne_c _ (Or.inr (hB.ne_of_idx 18 2))
      · exact hcell_ne_c _ (Or.inr (hB.ne_of_idx 19 2))
      · exact hcell_ne_c _ (Or.inr (hB.ne_of_idx 6 2))
      · exact hcell_ne_c _ (Or.inr (hB.ne_of_idx 20 2))
      · exact hcell_ne_c _ (Or.inr (hB.ne_of_idx 21 2))
    let hi' : HistIdx gridSize := { hi with consSeg := fun q hq => if q = p then f.history.length else hi.consSeg q hq }
    refine ⟨st', hi', {
      pcInv := hpc'
      sw1_val := by rw [show mem.cell (streamWord1 B rank) = f.mem.cell (streamWord1 B rank) from hcell_nonc B.stream1 (by simp) 0]; exact hinv.sw1_val
      sw2_val := by rw [show mem.cell (streamWord2 B rank) = f.mem.cell (streamWord2 B rank) from hcell_nonc B.stream2 (by simp) 0]; exact hinv.sw2_val
      k2_after_k1 := hinv.k2_after_k1
      cons_after_k2 := fun q hq hle j => by
        dsimp only [st', sc'] at hle; split_ifs at hle with hqp
        · subst hqp; exact hinv.cons_after_k2 q hq (by omega) j
        · exact hinv.cons_after_k2 q hq hle j
      frame_nonwritable := fun y hy => by
        rcases hy with hsp | hnw
        · rw [hcell_ne_c y (Or.inl hsp)]; exact hinv.frame_nonwritable y (Or.inl hsp)
        · rw [hcell_ne_c y (Or.inr (fun hc => hnw (hc ▸ by simp [WritableRegion])))]; exact hinv.frame_nonwritable y (Or.inr hnw)
      frame_c_other := fun y hsp hc hno => by rw [hframe_cell y (hno p hp)]; exact hinv.frame_c_other y hsp hc hno
      c_written := fun q hq y hy => by
        by_cases hqp : q = p
        · subst hqp
          have hge : 3 ≤ st'.sc q hq := by dsimp only [st', sc']; rw [if_pos rfl]; omega
          rw [if_pos hge]; exact hwritten_p y hy
        · have heq : st'.sc q hq = st.sc q hq := by dsimp only [st', sc']; rw [if_neg hqp]
          have hnotp : y ∉ consWriteSet cfg B BN G N scm scn rank res p := fun hyp => consWriteSet_disjoint host hroute hp hq (Ne.symm hqp) hyp hy
          simp only [heq, hframe_cell y hnotp]; exact hinv.c_written q hq y hy
      cons_local := fun q hq hle => by
        dsimp only [st', sc'] at hle; split_ifs at hle with hqp
        · subst hqp; omega
        · have hne : gridAgent rank q ≠ gridAgent rank p := by intro e; simp [gridAgent, gridCta] at e; exact hqp e
          rw [hmem_eq]; exact sameLocal_trans (hinv.cons_local q hq hle) (DistState.sameLocal_setView_ne f.mem hne v)
      hist_after_p1 := fun h1 h2 => by
        have hc : histOf cfg B rank mem = histOf cfg B rank f.mem := by funext a b; unfold histOf; split_ifs; { exact readCellNat_eq_of_cell (hcell_nonc B.hist (by simp) _) }; { rfl }
        rw [hc]; exact hinv.hist_after_p1 h1 h2
      hist_after_p2 := fun h1 h2 => by
        have hc : histOf cfg B rank mem = histOf cfg B rank f.mem := by funext a b; unfold histOf; split_ifs; { exact readCellNat_eq_of_cell (hcell_nonc B.hist (by simp) _) }; { rfl }
        rw [hc]; exact hinv.hist_after_p2 h1 h2
      hist_after_p4 := fun h1 h2 => by
        have hc : histOf cfg B rank mem = histOf cfg B rank f.mem := by funext a b; unfold histOf; split_ifs; { exact readCellNat_eq_of_cell (hcell_nonc B.hist (by simp) _) }; { rfl }
        rw [hc]; exact hinv.hist_after_p4 h1 h2
      hist_after_p5 := fun h1 => by
        have hc : histOf cfg B rank mem = histOf cfg B rank f.mem := by funext a b; unfold histOf; split_ifs; { exact readCellNat_eq_of_cell (hcell_nonc B.hist (by simp) _) }; { rfl }
        rw [hc]; exact hinv.hist_after_p5 h1
      padAcc_after_p3 := fun h1 e he => by
        have hc : padAccOf cfg B rank mem e = padAccOf cfg B rank f.mem e := by unfold padAccOf; simp only [he, ↓reduceIte]; exact readCellNat_eq_of_cell (hcell_nonc B.padAcc (by simp) e)
        rw [hc]; exact hinv.padAcc_after_p3 h1 e he
      rankAcc_after_p3 := fun h1 e he r' hr' => by
        have hc : rankAccOf cfg B rank mem e r' = rankAccOf cfg B rank f.mem e r' := by unfold rankAccOf; simp only [he, hr', and_self, ↓reduceIte]; exact readCellNat_eq_of_cell (hcell_nonc B.rankAcc (by simp) _)
        rw [hc]; exact hinv.rankAcc_after_p3 h1 e he r' hr'
      mpad_after_p3 := fun h1 => by rw [readCellNat_eq_of_cell (hcell_nonc B.mpad (by simp) 0)]; exact hinv.mpad_after_p3 h1
      sorted_before_p4 := fun h1 => (funext fun o => readCellInt_eq_of_cell (hcell_nonc B.sorted (by simp) o)).trans (hinv.sorted_before_p4 h1)
      sorted_after_p4 := fun h1 h2 => (funext fun o => readCellInt_eq_of_cell (hcell_nonc B.sorted (by simp) o)).trans (hinv.sorted_after_p4 h1 h2)
      sorted_after_p5 := fun h1 => (funext fun o => readCellInt_eq_of_cell (hcell_nonc B.sorted (by simp) o)).trans (hinv.sorted_after_p5 h1)
      swizRankAcc_after_p1 := fun h1 e he r' hr' => by
        have hc : swizRankAccOf cfg B rank mem e r' = swizRankAccOf cfg B rank f.mem e r' := by unfold swizRankAccOf; simp only [he, hr', and_self, ↓reduceIte]; exact readCellNat_eq_of_cell (hcell_nonc B.swizRankAcc (by simp) _)
        rw [hc]; exact hinv.swizRankAcc_after_p1 h1 e he r' hr'
      ntilesAcc_after_p1 := fun h1 e he => by
        have hc : ntilesAccOf cfg B rank mem e = ntilesAccOf cfg B rank f.mem e := by unfold ntilesAccOf; simp only [he, ↓reduceIte]; exact readCellNat_eq_of_cell (hcell_nonc B.ntilesAcc (by simp) e)
        rw [hc]; exact hinv.ntilesAcc_after_p1 h1 e he
      ntilesTmp_after_p1 := fun h1 => by rw [readCellNat_eq_of_cell (hcell_nonc B.ntilesTmp (by simp) 0)]; exact hinv.ntilesTmp_after_p1 h1
      stageHist_after_p2 := fun h1 h2 => by
        have hc : stageHistOf cfg B rank mem = stageHistOf cfg B rank f.mem := by funext a b; unfold stageHistOf; split_ifs; { exact readCellNat_eq_of_cell (hcell_nonc B.stageHist (by simp) _) }; { rfl }
        rw [hc]; exact hinv.stageHist_after_p2 h1 h2
      stageHist_after_p3 := fun h1 e he s hs' => by
        have hc : stageHistOf cfg B rank mem e s = stageHistOf cfg B rank f.mem e s := by unfold stageHistOf; simp only [he, hs', and_self, ↓reduceIte]; exact readCellNat_eq_of_cell (hcell_nonc B.stageHist (by simp) _)
        rw [hc]; exact hinv.stageHist_after_p3 h1 e he s hs'
      offInStage_after_p3 := fun h1 u hu => by rw [readCellNat_eq_of_cell (hcell_nonc B.offInStage (by simp) u)]; exact hinv.offInStage_after_p3 h1 u hu
      stageAcc_after_p4 := fun h1 e he s hs' => by
        have hc : stageAccOf cfg B rank mem e s = stageAccOf cfg B rank f.mem e s := by unfold stageAccOf; simp only [he, hs', and_self, ↓reduceIte]; exact readCellNat_eq_of_cell (hcell_nonc B.stageAcc (by simp) _)
        rw [hc]; exact hinv.stageAcc_after_p4 h1 e he s hs'
      swiz_before_p5 := fun h1 => by
        have hc : staleSwizOf mem rank B = staleSwizOf f.mem rank B := by
          unfold staleSwizOf; congr 1
          · funext o; exact readCellInt_eq_of_cell (hcell_nonc B.experts (by simp) o)
          · funext o; exact readCellInt_eq_of_cell (hcell_nonc B.tiled (by simp) o)
          · funext o; exact readCellInt_eq_of_cell (hcell_nonc B.segS (by simp) o)
          · funext o; exact readCellInt_eq_of_cell (hcell_nonc B.segE (by simp) o)
        rw [hc]; exact hinv.swiz_before_p5 h1
      swiz_after_p5 := fun h1 => by
        obtain ⟨a1, a2, a3, a4, a5⟩ := hinv.swiz_after_p5 h1
        exact ⟨(funext fun o => readCellInt_eq_of_cell (hcell_nonc B.experts (by simp) o)).trans a1,
               (funext fun o => readCellInt_eq_of_cell (hcell_nonc B.tiled (by simp) o)).trans a2,
               (funext fun o => readCellInt_eq_of_cell (hcell_nonc B.segS (by simp) o)).trans a3,
               (funext fun o => readCellInt_eq_of_cell (hcell_nonc B.segE (by simp) o)).trans a4,
               (readCellInt_eq_of_cell (hcell_nonc B.ntiles (by simp) 0)).trans a5⟩
      onlyAdds1 := fun oc hoc => by
        simp only [List.mem_append, List.mem_singleton] at hoc
        rcases hoc with hoc | rfl; · exact hinv.onlyAdds1 oc hoc
        · exact segment_onlyAddsTo_of_ne (fun hm => (hB.ne_of_idx 20 2) (hwrites_sub hm).2.1)
      onlyAdds2 := fun oc hoc => by
        simp only [List.mem_append, List.mem_singleton] at hoc
        rcases hoc with hoc | rfl; · exact hinv.onlyAdds2 oc hoc
        · exact segment_onlyAddsTo_of_ne (fun hm => (hB.ne_of_idx 21 2) (hwrites_sub hm).2.1)
      k1BarBumps := fun b oc hoc ae hae => by
        simp only [List.mem_append, List.mem_singleton] at hoc
        rcases hoc with hoc | rfl; { exact hinv.k1BarBumps b oc hoc ae hae }; { simp [Occurrence.event?] at hae }
      k2BarBumps := fun b oc hoc ae hae => by
        simp only [List.mem_append, List.mem_singleton] at hoc
        rcases hoc with hoc | rfl; { exact hinv.k2BarBumps b oc hoc ae hae }; { simp [Occurrence.event?] at hae }
      k1Seg_at := fun ph h => by obtain ⟨hlt, hm⟩ := hinv.k1Seg_at ph h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
      k1Arr_at := fun i b h => by obtain ⟨hlt, hm⟩ := hinv.k1Arr_at i b h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
      k1Wait_at := fun i b h => by obtain ⟨hlt, hm, ho⟩ := hinv.k1Wait_at i b h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm, ho⟩
      k1Rel_at := fun i h => by obtain ⟨hlt, hm⟩ := hinv.k1Rel_at i h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
      k2Acq_at := fun i h => by obtain ⟨hlt, hm, ho⟩ := hinv.k2Acq_at i h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm, ho⟩
      k2Seg_at := fun ph h => by obtain ⟨hlt, hm⟩ := hinv.k2Seg_at ph h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
      k2Arr_at := fun i b h => by obtain ⟨hlt, hm⟩ := hinv.k2Arr_at i b h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
      k2Wait_at := fun i b h => by obtain ⟨hlt, hm, ho⟩ := hinv.k2Wait_at i b h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm, ho⟩
      k2Rel_at := fun i h => by obtain ⟨hlt, hm⟩ := hinv.k2Rel_at i h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
      consAcq_at := fun q hq h => by
        dsimp only [st', sc'] at h; split_ifs at h with hqp
        · subst hqp; obtain ⟨hlt, hm, ho⟩ := hinv.consAcq_at q hq (by omega); exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm, ho⟩
        · obtain ⟨hlt, hm, ho⟩ := hinv.consAcq_at q hq h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm, ho⟩
      consSeg_at := fun q hq h => by
        dsimp only [hi', st', sc'] at h ⊢; split_ifs at h ⊢ with hqp
        · subst hqp; exact ⟨by simp, seg.reads f.mem, seg.writes f.mem, getElem?_append_new _ _⟩
        · obtain ⟨hlt, hm⟩ := hinv.consSeg_at q hq h; exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hm⟩
      k1_seg_lt_arr := hinv.k1_seg_lt_arr, k1_wait_lt_seg := hinv.k1_wait_lt_seg
      k1_seg5_lt_rel0 := hinv.k1_seg5_lt_rel0, k1_wait3_lt_rel1 := hinv.k1_wait3_lt_rel1
      k2_acq0_lt_seg0 := hinv.k2_acq0_lt_seg0, k2_seg_lt_arr := hinv.k2_seg_lt_arr
      k2_wait_lt_seg := hinv.k2_wait_lt_seg, k2_seg5_lt_rel0 := hinv.k2_seg5_lt_rel0
      k2_wait3_lt_rel1 := hinv.k2_wait3_lt_rel1
      cons_acq_lt_seg := fun q hq h => by
        dsimp only [hi', st', sc'] at h ⊢; split_ifs at h ⊢ with hqp
        · subst hqp; exact (hinv.consAcq_at q hq (by omega)).1
        · exact hinv.cons_acq_lt_seg q hq h
      k1Arr_uniq := fun i b idx oc hlt hget hev => by
        simp only [List.length_append, List.length_singleton] at hlt
        by_cases hlt' : idx < f.history.length
        · rw [getElem?_append_old hlt'] at hget; exact hinv.k1Arr_uniq i b idx oc hlt' hget hev
        · have hidx : idx = f.history.length := by omega
          subst hidx; rw [getElem?_append_new] at hget; cases hget; simp [Occurrence.event?] at hev
      k2Arr_uniq := fun i b idx oc hlt hget hev => by
        simp only [List.length_append, List.length_singleton] at hlt
        by_cases hlt' : idx < f.history.length
        · rw [getElem?_append_old hlt'] at hget; exact hinv.k2Arr_uniq i b idx oc hlt' hget hev
        · have hidx : idx = f.history.length := by omega
          subst hidx; rw [getElem?_append_new] at hget; cases hget; simp [Occurrence.event?] at hev
      access_class := fun idx oc y k m hlt hget hacc => by
        simp only [List.length_append, List.length_singleton] at hlt
        by_cases hlt' : idx < f.history.length
        · rw [getElem?_append_old hlt'] at hget
          rcases hinv.access_class idx oc y k m hlt' hget hacc with h1 | ⟨hs1, hs2, hrest⟩
          · exact Or.inl h1
          · refine Or.inr ⟨hs1, hs2, ?_⟩
            rcases hrest with h | h | ⟨q, hq, hsq, hid, hcw⟩
            · exact Or.inl h
            · exact Or.inr (Or.inl h)
            · have hne : q ≠ p := by intro heq; subst heq; omega
              exact Or.inr (Or.inr ⟨q, hq, by dsimp only [st', sc']; rw [if_neg hne]; exact hsq,
                by dsimp only [hi']; rw [if_neg hne]; exact hid, hcw⟩)
        · have hidx : idx = f.history.length := by omega
          subst hidx; rw [getElem?_append_new] at hget; cases hget
          obtain ⟨_, hrw⟩ := segment_access_iff.mp hacc
          rcases hrw with ⟨rfl, hr⟩ | ⟨rfl, hw⟩
          · have hrin := hreads_sub hr
            have hns1 : y.region ≠ B.stream1 := by
              rcases hrin.2 with h|h|h|h|h|h <;> rw [h]
              · exact hB.ne_of_idx 0 20
              · exact hB.ne_of_idx 1 20
              · exact hB.ne_of_idx 3 20
              · exact hB.ne_of_idx 4 20
              · exact hB.ne_of_idx 5 20
              · exact hB.ne_of_idx 6 20
            have hns2 : y.region ≠ B.stream2 := by
              rcases hrin.2 with h|h|h|h|h|h <;> rw [h]
              · exact hB.ne_of_idx 0 21
              · exact hB.ne_of_idx 1 21
              · exact hB.ne_of_idx 3 21
              · exact hB.ne_of_idx 4 21
              · exact hB.ne_of_idx 5 21
              · exact hB.ne_of_idx 6 21
            exact Or.inr ⟨hns1, hns2, Or.inr (Or.inr ⟨p, hp, by dsimp only [st', sc']; rw [if_pos rfl]; omega,
              by dsimp only [hi']; rw [if_pos rfl], Or.inl ⟨rfl, hrin⟩⟩)⟩
          · have hwin := hwrites_sub hw
            exact Or.inr ⟨hwin.2.1 ▸ hB.ne_of_idx 2 20, hwin.2.1 ▸ hB.ne_of_idx 2 21,
              Or.inr (Or.inr ⟨p, hp, by dsimp only [st', sc']; rw [if_pos rfl]; omega,
                by dsimp only [hi']; rw [if_pos rfl], Or.inr ⟨rfl, hwin⟩⟩)⟩
    }⟩

/-- Helper: `step.fire` preserves `StreamInvAt` across all 8 synchronization events
(`k1 barArrive`, `k1 barWait`, `k1 streamRel`, `k2 streamAcq`, `k2 barArrive`, `k2 barWait`,
`k2 streamRel`, `cons streamAcq`). None of these events modifies any non-stream region or crosses
any active memory-stage boundary. -/
theorem streamInv_step_fire_mem_preserve
    {cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      rank symm reach w σ₀ schedHist schedScatter schedSwiz x r f st hi}
    (hB : B.Valid)
    (hinv : StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r f st hi)
    {mem' : DistState} {st' : PCStages (cfg.numBlockM * ((N + BN - 1) / BN))}
    (hcellW : ∀ y : Addr, y ≠ streamWord1 B rank → y ≠ streamWord2 B rank → mem'.cell y = f.mem.cell y)
    (hloc : ∀ q, DistState.SameLocal (gridAgent rank q) f.mem mem')
    (hs1_le : ∀ i, st.s1 i ≤ st'.s1 i) (hs2_le : ∀ i, st.s2 i ≤ st'.s2 i)
    (hsc_le : ∀ p (hp : p < cfg.numBlockM * ((N + BN - 1) / BN)), st.sc p hp ≤ st'.sc p hp)
    (hs1_0_m : ∀ n ∈ [1, 9, 17], n ≤ st'.s1 0 → n ≤ st.s1 0)
    (hs1_1_m : ∀ n ∈ [5, 13], n ≤ st'.s1 1 → n ≤ st.s1 1)
    (hs2_0_m : ∀ n ∈ [3, 11, 19], n ≤ st'.s2 0 → n ≤ st.s2 0)
    (hs2_1_m : ∀ n ∈ [7, 15], n ≤ st'.s2 1 → n ≤ st.s2 1)
    (hsc_3 : ∀ p (hp : p < cfg.numBlockM * ((N + BN - 1) / BN)), 3 ≤ st'.sc p hp → 3 ≤ st.sc p hp) :
    (∀ y : Addr, (y.space ≠ .global rank ∨ ¬ WritableRegion B y.region) → mem'.cell y = σ₀.cell y) ∧
    (∀ y : Addr, y.space = .global rank → y.region = B.c →
      (∀ p, p < cfg.numBlockM * ((N + BN - 1) / BN) →
        y ∉ consWriteSet cfg B BN G N scm scn rank
          (runRoutingAndSwizzle cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted)
            (staleSwizOf σ₀ rank B) swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwiz) p) →
      mem'.cell y = σ₀.cell y) ∧
    (∀ p (hp : p < cfg.numBlockM * ((N + BN - 1) / BN)),
      ∀ y ∈ consWriteSet cfg B BN G N scm scn rank
        (runRoutingAndSwizzle cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted)
          (staleSwizOf σ₀ rank B) swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwiz) p,
        if 3 ≤ st'.sc p hp then
          mem'.cell y = expectedCell (cfg.toShape K bk posBk) x r
            (wOf (σ₀.view (gridAgent rank 0)) B.b sbe sbk sbn) (topkOf cfg B rank σ₀) N scm scn y
        else mem'.cell y = σ₀.cell y) ∧
    (∀ p (hp : p < cfg.numBlockM * ((N + BN - 1) / BN)),
      st'.sc p hp ≤ 2 → DistState.SameLocal (gridAgent rank p) σ₀ mem') ∧
    (1 ≤ st'.s1 0 → st'.s1 1 ≤ 4 → histOf cfg B rank mem' = fun _ _ => 0) ∧
    (5 ≤ st'.s1 1 → st'.s1 1 ≤ 12 → histOf cfg B rank mem' = (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1) ∧
    (13 ≤ st'.s1 1 → st'.s1 0 ≤ 16 → histOf cfg B rank mem' = fun _ _ => 0) ∧
    (17 ≤ st'.s1 0 → histOf cfg B rank mem' = (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1) ∧
    (9 ≤ st'.s1 0 → ∀ e < cfg.numExperts, padAccOf cfg B rank mem' e = ntokensPadByExpertAccFrom cfg (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1 e) ∧
    (9 ≤ st'.s1 0 → ∀ e < cfg.numExperts, ∀ r' < cfg.tpSize, rankAccOf cfg B rank mem' e r' = ntokensByExpertByRankAccFrom (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1 e r') ∧
    (9 ≤ st'.s1 0 → readCellNat mem' rank B.mpad 0 = mPadFrom cfg (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1) ∧
    (st'.s1 1 ≤ 12 → readCellInt mem' rank B.sorted = readCellInt σ₀ rank B.sorted) ∧
    (13 ≤ st'.s1 1 → st'.s1 0 ≤ 16 → readCellInt mem' rank B.sorted = fun o => if o < mPadFrom cfg (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1 then padSentinel else readCellInt σ₀ rank B.sorted o) ∧
    (17 ≤ st'.s1 0 → readCellInt mem' rank B.sorted = (runRoutingAndSwizzle cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted) (staleSwizOf σ₀ rank B) swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwiz).1) ∧
    (3 ≤ st'.s2 0 → ∀ e < cfg.numExperts, ∀ r' < cfg.tpSize, swizRankAccOf cfg B rank mem' e r' = ntokensByExpertByRankAccFrom (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1 e r') ∧
    (3 ≤ st'.s2 0 → ∀ e < cfg.numExperts, ntilesAccOf cfg B rank mem' e = ntilesByExpertAccFrom cfg (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1 e) ∧
    (3 ≤ st'.s2 0 → readCellNat mem' rank B.ntilesTmp 0 = ntilesFrom cfg (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1) ∧
    (7 ≤ st'.s2 1 → st'.s2 0 ≤ 10 → stageHistOf cfg B rank mem' = fun _ _ => 0) ∧
    (11 ≤ st'.s2 0 → ∀ e < cfg.numExperts, ∀ s < cfg.tpSize, stageHistOf cfg B rank mem' e s =
      (let h := (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1
       let accTiles := ntilesByExpertAccFrom cfg h
       let accRank := ntokensByExpertByRankAccFrom h
       let bOf := fun u => bisectRightWithOffset accTiles u cfg.numExperts
       let expOf := fun u => (bOf u).1
       let stgOf := fun u => (getTileStage (bOf u).2.2 swizRank cfg.tpSize localTpSize cfg.tileSizeM (accRank (expOf u))).1
       let active := (schedSwiz.map Fin.val).filter (fun u => decide (u < ntilesNextPow2))
       (runStageHistPhase expOf stgOf (fun _ _ => 0) active).1 e s)) ∧
    (11 ≤ st'.s2 0 → ∀ u < ntilesFrom cfg (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1, readCellNat mem' rank B.offInStage u =
      (let h := (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1
       let accTiles := ntilesByExpertAccFrom cfg h
       let accRank := ntokensByExpertByRankAccFrom h
       let bOf := fun u => bisectRightWithOffset accTiles u cfg.numExperts
       let expOf := fun u => (bOf u).1
       let stgOf := fun u => (getTileStage (bOf u).2.2 swizRank cfg.tpSize localTpSize cfg.tileSizeM (accRank (expOf u))).1
       let active := (schedSwiz.map Fin.val).filter (fun u => decide (u < ntilesNextPow2))
       (runStageHistPhase expOf stgOf (fun _ _ => 0) active).2 u)) ∧
    (15 ≤ st'.s2 1 → ∀ e < cfg.numExperts, ∀ s < cfg.tpSize, stageAccOf cfg B rank mem' e s =
      (let h := (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1
       let accTiles := ntilesByExpertAccFrom cfg h
       let accRank := ntokensByExpertByRankAccFrom h
       let bOf := fun u => bisectRightWithOffset accTiles u cfg.numExperts
       let expOf := fun u => (bOf u).1
       let stgOf := fun u => (getTileStage (bOf u).2.2 swizRank cfg.tpSize localTpSize cfg.tileSizeM (accRank (expOf u))).1
       let active := (schedSwiz.map Fin.val).filter (fun u => decide (u < ntilesNextPow2))
       ntilesByExpertByStageAccFrom (runStageHistPhase expOf stgOf (fun _ _ => 0) active).1 e s)) ∧
    (st'.s2 0 ≤ 18 → staleSwizOf mem' rank B = staleSwizOf σ₀ rank B) ∧
    (19 ≤ st'.s2 0 →
      let res := runRoutingAndSwizzle cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted)
        (staleSwizOf σ₀ rank B) swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwiz
      readCellInt mem' rank B.experts = res.2.expertIds ∧
      readCellInt mem' rank B.tiled = res.2.tiledM ∧
      readCellInt mem' rank B.segS = res.2.segmentStart ∧
      readCellInt mem' rank B.segE = res.2.segmentEnd ∧
      readCellInt mem' rank B.ntiles 0 = (res.2.ntiles : Int)) := by
  have hcell : ∀ y : Addr, y.region ≠ B.stream1 → y.region ≠ B.stream2 → mem'.cell y = f.mem.cell y :=
    fun y h1 h2 => hcellW y (fun e => h1 (by rw [e]; rfl)) (fun e => h2 (by rw [e]; rfl))
  have hc_eq : ∀ y : Addr, y.region = B.c → mem'.cell y = f.mem.cell y :=
    fun y hy => hcell y (hy ▸ hB.ne_of_idx 2 20) (hy ▸ hB.ne_of_idx 2 21)
  have hhist_eq : histOf cfg B rank mem' = histOf cfg B rank f.mem := by
    funext a b; unfold histOf; split_ifs; { exact readCellNat_eq_of_cell (hcell _ (hB.ne_of_idx 8 20) (hB.ne_of_idx 8 21)) }; { rfl }
  have hsorted_eq : readCellInt mem' rank B.sorted = readCellInt f.mem rank B.sorted :=
    funext fun o => readCellInt_eq_of_cell (hcell _ (hB.ne_of_idx 3 20) (hB.ne_of_idx 3 21))
  have hsh_eq : stageHistOf cfg B rank mem' = stageHistOf cfg B rank f.mem := by
    funext a b; unfold stageHistOf; split_ifs; { exact readCellNat_eq_of_cell (hcell _ (hB.ne_of_idx 15 20) (hB.ne_of_idx 15 21)) }; { rfl }
  have hsw_eq : staleSwizOf mem' rank B = staleSwizOf f.mem rank B := by
    unfold staleSwizOf; congr 1
    · funext o; exact readCellInt_eq_of_cell (hcell _ (hB.ne_of_idx 4 20) (hB.ne_of_idx 4 21))
    · funext o; exact readCellInt_eq_of_cell (hcell _ (hB.ne_of_idx 5 20) (hB.ne_of_idx 5 21))
    · funext o; exact readCellInt_eq_of_cell (hcell _ (hB.ne_of_idx 18 20) (hB.ne_of_idx 18 21))
    · funext o; exact readCellInt_eq_of_cell (hcell _ (hB.ne_of_idx 19 20) (hB.ne_of_idx 19 21))
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro y hy
    rcases hy with hsp | hnw
    · rw [hcellW y (fun e => hsp (by rw [e]; rfl)) (fun e => hsp (by rw [e]; rfl))]
      exact hinv.frame_nonwritable y (Or.inl hsp)
    · rw [hcell y (fun h => hnw (h ▸ by simp [WritableRegion])) (fun h => hnw (h ▸ by simp [WritableRegion]))]
      exact hinv.frame_nonwritable y (Or.inr hnw)
  · intro y hsp hc hno; rw [hc_eq y hc]; exact hinv.frame_c_other y hsp hc hno
  · intro p hp y hy
    have hiff : 3 ≤ st'.sc p hp ↔ 3 ≤ st.sc p hp := ⟨hsc_3 p hp, fun h => le_trans h (hsc_le p hp)⟩
    simp only [hc_eq y hy.2.1, hiff]; exact hinv.c_written p hp y hy
  · intro p hp hle; exact sameLocal_trans (hinv.cons_local p hp (le_trans (hsc_le p hp) hle)) (hloc p)
  · intro h1 h2; rw [hhist_eq]; exact hinv.hist_after_p1 (hs1_0_m 1 (by decide) h1) (le_trans (hs1_le 1) h2)
  · intro h1 h2; rw [hhist_eq]; exact hinv.hist_after_p2 (hs1_1_m 5 (by decide) h1) (le_trans (hs1_le 1) h2)
  · intro h1 h2; rw [hhist_eq]; exact hinv.hist_after_p4 (hs1_1_m 13 (by decide) h1) (le_trans (hs1_le 0) h2)
  · intro h1; rw [hhist_eq]; exact hinv.hist_after_p5 (hs1_0_m 17 (by decide) h1)
  · intro h1 e he
    have hc : padAccOf cfg B rank mem' e = padAccOf cfg B rank f.mem e := by unfold padAccOf; simp only [he, ↓reduceIte]; exact readCellNat_eq_of_cell (hcell _ (hB.ne_of_idx 9 20) (hB.ne_of_idx 9 21))
    rw [hc]; exact hinv.padAcc_after_p3 (hs1_0_m 9 (by decide) h1) e he
  · intro h1 e he r' hr'
    have hc : rankAccOf cfg B rank mem' e r' = rankAccOf cfg B rank f.mem e r' := by unfold rankAccOf; simp only [he, hr', and_self, ↓reduceIte]; exact readCellNat_eq_of_cell (hcell _ (hB.ne_of_idx 10 20) (hB.ne_of_idx 10 21))
    rw [hc]; exact hinv.rankAcc_after_p3 (hs1_0_m 9 (by decide) h1) e he r' hr'
  · intro h1; rw [readCellNat_eq_of_cell (hcell _ (hB.ne_of_idx 11 20) (hB.ne_of_idx 11 21))]; exact hinv.mpad_after_p3 (hs1_0_m 9 (by decide) h1)
  · intro h1; rw [hsorted_eq]; exact hinv.sorted_before_p4 (le_trans (hs1_le 1) h1)
  · intro h1 h2; rw [hsorted_eq]; exact hinv.sorted_after_p4 (hs1_1_m 13 (by decide) h1) (le_trans (hs1_le 0) h2)
  · intro h1; rw [hsorted_eq]; exact hinv.sorted_after_p5 (hs1_0_m 17 (by decide) h1)
  · intro h1 e he r' hr'
    have hc : swizRankAccOf cfg B rank mem' e r' = swizRankAccOf cfg B rank f.mem e r' := by unfold swizRankAccOf; simp only [he, hr', and_self, ↓reduceIte]; exact readCellNat_eq_of_cell (hcell _ (hB.ne_of_idx 12 20) (hB.ne_of_idx 12 21))
    rw [hc]; exact hinv.swizRankAcc_after_p1 (hs2_0_m 3 (by decide) h1) e he r' hr'
  · intro h1 e he
    have hc : ntilesAccOf cfg B rank mem' e = ntilesAccOf cfg B rank f.mem e := by unfold ntilesAccOf; simp only [he, ↓reduceIte]; exact readCellNat_eq_of_cell (hcell _ (hB.ne_of_idx 13 20) (hB.ne_of_idx 13 21))
    rw [hc]; exact hinv.ntilesAcc_after_p1 (hs2_0_m 3 (by decide) h1) e he
  · intro h1; rw [readCellNat_eq_of_cell (hcell _ (hB.ne_of_idx 14 20) (hB.ne_of_idx 14 21))]; exact hinv.ntilesTmp_after_p1 (hs2_0_m 3 (by decide) h1)
  · intro h1 h2; rw [hsh_eq]; exact hinv.stageHist_after_p2 (hs2_1_m 7 (by decide) h1) (le_trans (hs2_le 0) h2)
  · intro h1 e he s hs'; rw [hsh_eq]; exact hinv.stageHist_after_p3 (hs2_0_m 11 (by decide) h1) e he s hs'
  · intro h1 u hu; rw [readCellNat_eq_of_cell (hcell _ (hB.ne_of_idx 16 20) (hB.ne_of_idx 16 21))]; exact hinv.offInStage_after_p3 (hs2_0_m 11 (by decide) h1) u hu
  · intro h1 e he s hs'
    have hc : stageAccOf cfg B rank mem' e s = stageAccOf cfg B rank f.mem e s := by unfold stageAccOf; simp only [he, hs', and_self, ↓reduceIte]; exact readCellNat_eq_of_cell (hcell _ (hB.ne_of_idx 17 20) (hB.ne_of_idx 17 21))
    rw [hc]; exact hinv.stageAcc_after_p4 (hs2_1_m 15 (by decide) h1) e he s hs'
  · intro h1; rw [hsw_eq]; exact hinv.swiz_before_p5 (le_trans (hs2_le 0) h1)
  · intro h1
    obtain ⟨a1, a2, a3, a4, a5⟩ := hinv.swiz_after_p5 (hs2_0_m 19 (by decide) h1)
    exact ⟨(funext fun o => readCellInt_eq_of_cell (hcell _ (hB.ne_of_idx 4 20) (hB.ne_of_idx 4 21))).trans a1,
           (funext fun o => readCellInt_eq_of_cell (hcell _ (hB.ne_of_idx 5 20) (hB.ne_of_idx 5 21))).trans a2,
           (funext fun o => readCellInt_eq_of_cell (hcell _ (hB.ne_of_idx 18 20) (hB.ne_of_idx 18 21))).trans a3,
           (funext fun o => readCellInt_eq_of_cell (hcell _ (hB.ne_of_idx 19 20) (hB.ne_of_idx 19 21))).trans a4,
           (readCellInt_eq_of_cell (hcell _ (hB.ne_of_idx 6 20) (hB.ne_of_idx 6 21))).trans a5⟩

/-- Helper: `step.fire` preserves `StreamInvAt` for all 8 synchronization fire cases. -/
theorem streamInv_step_fire
    {cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      rank symm reach w σ₀ schedHist schedScatter schedSwiz x r f st hi}
    (hB : B.Valid)
    (hinv : StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r f st hi)
    {a : Agent} {h : Emission} {t : List Emission} {k : List (Option MemCell) → StreamPC}
    {m' : Machine} {vs : List (Option MemCell)}
    (atPC : f.pc a = some (.waiting h t k))
    (events : FireGroup (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w) a f.toMachine (h :: t) m' vs)
    (hstep : step (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w) f (.agent a)
      { m' with pc := Function.update f.pc a (some (.ready (k vs))) }) :
    ∃ st' hi', StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r
      { m' with pc := Function.update f.pc a (some (.ready (k vs))) } st' hi' := by
  let gridSize := cfg.numBlockM * ((N + BN - 1) / BN)
  let l := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val) rank symm reach w
  by_cases ha1 : a = k1Thread rank gridSize 0 ∨ a = k1Thread rank gridSize 1
  · have ⟨idx, hidx⟩ : ∃ idx : Fin 2, a = k1Thread rank gridSize idx := by
      rcases ha1 with rfl | rfl; { exact ⟨0, rfl⟩ }; { exact ⟨1, rfl⟩ }
    subst hidx
    have hcur : k1Cursor B rank gridSize idx (st.s1 idx) = some (.waiting h t k) :=
      (hinv.pcInv.pc_k1 idx).symm.trans atPC
    let st' : PCStages gridSize := ⟨Function.update st.s1 idx (st.s1 idx + 1), st.s2, st.sc⟩
    rcases k1_wait_shape B rank gridSize idx (hinv.pcInv.s1_le idx) hcur with
      ⟨b₀, hs, rfl, rfl, hk⟩ | ⟨b₀, hs, rfl, rfl, hk⟩ | ⟨hs, rfl, rfl, hk⟩
    · -- K1 barArrive b₀
      obtain ⟨mem, pending, v, hf, rfl, rfl⟩ := fireGroup_singleton_inv events
      have hmem : mem = f.mem := by cases hf with | bump _ _ _ _ => rfl
      subst hmem
      have hpc' := pcInv_step_exact (st' := st') hinv.pcInv hstep
        (fun j => by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e]; exact hinv.pcInv.s1_le j })
        hinv.pcInv.s2_le hinv.pcInv.sc_le
        (fun j => by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self, Function.update_self]; exact hk [v] }; { rw [Function.update_of_ne (fun q => e (k1Thread_inj q)), Function.update_of_ne e]; exact hinv.pcInv.pc_k1 j })
        (fun j => by dsimp only [gridSize]; rw [Function.update_of_ne (k1Thread_ne_k2Thread rank _ idx j).symm]; exact hinv.pcInv.pc_k2 j)
        (fun p hp => by dsimp only [gridSize]; rw [Function.update_of_ne (k1Thread_ne_gridAgent rank _ p idx).symm]; exact hinv.pcInv.pc_cons p hp)
      have hmp := streamInv_step_fire_mem_preserve hB hinv (st' := st') (fun _ _ _ => rfl) (fun _ => rfl)
        (fun j => by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] })
        (fun _ => le_refl _) (fun _ _ => le_refl _)
        (fun n hn hle => by dsimp only [st'] at hle; by_cases e : (0 : Fin 2) = idx; { rw [← e, Function.update_self] at hle; rw [← e] at hs; simp at hn; omega }; { rw [Function.update_of_ne e] at hle; exact hle })
        (fun n hn hle => by dsimp only [st'] at hle; by_cases e : (1 : Fin 2) = idx; { rw [← e, Function.update_self] at hle; rw [← e] at hs; simp at hn; omega }; { rw [Function.update_of_ne e] at hle; exact hle })
        (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h)
      let hi' : HistIdx gridSize := { hi with k1Arr := fun i b => if i = idx ∧ b = b₀ then f.history.length else hi.k1Arr i b }
      have hs1_18 : ∀ j, 18 ≤ st'.s1 j ↔ 18 ≤ st.s1 j := fun j => by
        dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] }
      have hs1_4b4 : ∀ (j : Fin 2) (b : Fin 4), 4 * b.val + 4 ≤ st'.s1 j ↔ 4 * b.val + 4 ≤ st.s1 j := fun j b => by
        dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] }
      have hs1_4p1 : ∀ ph : Fin 5, 4 * ph.val + 1 ≤ st'.s1 (phaseThread ph.val) → 4 * ph.val + 1 ≤ st.s1 (phaseThread ph.val) := fun ph h => by
        dsimp only [st'] at h; by_cases e : phaseThread ph.val = idx; { rw [e, Function.update_self] at h; rw [e]; omega }; { rw [Function.update_of_ne e] at h; exact h }
      refine ⟨st', hi', {
        pcInv := hpc'
        sw1_val := by simp only [hinv.sw1_val, hs1_18 0, hs1_18 1]
        sw2_val := hinv.sw2_val
        k2_after_k1 := fun i hi j => le_trans (hinv.k2_after_k1 i hi j) (by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] })
        cons_after_k2 := hinv.cons_after_k2
        frame_nonwritable := hmp.1, frame_c_other := hmp.2.1, c_written := hmp.2.2.1, cons_local := hmp.2.2.2.1
        hist_after_p1 := hmp.2.2.2.2.1, hist_after_p2 := hmp.2.2.2.2.2.1, hist_after_p4 := hmp.2.2.2.2.2.2.1, hist_after_p5 := hmp.2.2.2.2.2.2.2.1
        padAcc_after_p3 := hmp.2.2.2.2.2.2.2.2.1, rankAcc_after_p3 := hmp.2.2.2.2.2.2.2.2.2.1, mpad_after_p3 := hmp.2.2.2.2.2.2.2.2.2.2.1
        sorted_before_p4 := hmp.2.2.2.2.2.2.2.2.2.2.2.1, sorted_after_p4 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.1, sorted_after_p5 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.1
        swizRankAcc_after_p1 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, ntilesAcc_after_p1 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, ntilesTmp_after_p1 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
        stageHist_after_p2 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, stageHist_after_p3 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
        offInStage_after_p3 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, stageAcc_after_p4 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
        swiz_before_p5 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, swiz_after_p5 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
        onlyAdds1 := fun oc hoc => by simp only [List.mem_append, List.mem_singleton] at hoc; rcases hoc with hoc | rfl; { exact hinv.onlyAdds1 oc hoc }; { exact barArrive_onlyAddsTo _ _ _ _ }
        onlyAdds2 := fun oc hoc => by simp only [List.mem_append, List.mem_singleton] at hoc; rcases hoc with hoc | rfl; { exact hinv.onlyAdds2 oc hoc }; { exact barArrive_onlyAddsTo _ _ _ _ }
        k1BarBumps := fun b oc hoc ae hae bp hbp hbc => by
          simp only [List.mem_append, List.mem_singleton] at hoc
          rcases hoc with hoc | rfl; · exact hinv.k1BarBumps b oc hoc ae hae bp hbp hbc
          · rcases ae with ⟨a', e'⟩; simp [Occurrence.event?, barArrive] at hae; obtain ⟨rfl, rfl⟩ := hae; simp [Event.bump?] at hbp; subst hbp; simp at hbc
            refine ⟨by rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨j, rfl⟩; { simp [k1Roster, gridSize] }; { obtain rfl : j = 0 := Subsingleton.elim j 0; simp [k1Roster, gridSize] }, by simp [hbc, gridSize]⟩
        k2BarBumps := fun b oc hoc ae hae bp hbp hbc => by
          simp only [List.mem_append, List.mem_singleton] at hoc
          rcases hoc with hoc | rfl; · exact hinv.k2BarBumps b oc hoc ae hae bp hbp hbc
          · rcases ae with ⟨a', e'⟩; simp [Occurrence.event?, barArrive] at hae; obtain ⟨rfl, rfl⟩ := hae; simp [Event.bump?] at hbp; subst hbp; simp [k1Cta, k2Cta, gridSize] at hbc
        k1Seg_at := fun ph h => by obtain ⟨hlt, hm⟩ := hinv.k1Seg_at ph (hs1_4p1 ph h); exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
        k1Arr_at := fun i b h => by
          dsimp only [hi']
          by_cases he : i = idx ∧ b = b₀
          · obtain ⟨rfl, rfl⟩ := he; rw [if_pos ⟨rfl, rfl⟩]; exact ⟨by simp, getElem?_append_new _ _⟩
          · rw [if_neg he]
            have hprev : 4 * b.val + 2 ≤ st.s1 i := by
              dsimp only [st'] at h; by_cases ei : i = idx
              · subst ei; rw [Function.update_self] at h; have hne : b.val ≠ b₀.val := fun e => he ⟨rfl, Fin.ext e⟩; omega
              · rw [Function.update_of_ne ei] at h; exact h
            obtain ⟨hlt, hm⟩ := hinv.k1Arr_at i b hprev; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
        k1Wait_at := fun i b h => by
          have hprev := (hs1_4b4 i b).mp h
          obtain ⟨hlt, hm, hord⟩ := hinv.k1Wait_at i b hprev
          refine ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm, fun j => ?_⟩
          dsimp only [hi']; split_ifs with he
          · obtain ⟨rfl, rfl⟩ := he; have := hinv.pcInv.k1_bar_order i b hprev j; omega
          · exact hord j
        k1Rel_at := fun i h => by obtain ⟨hlt, hm⟩ := hinv.k1Rel_at i ((hs1_18 i).mp h); exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
        k2Acq_at := fun i h => by obtain ⟨hlt, hm, ho⟩ := hinv.k2Acq_at i h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm, ho⟩
        k2Seg_at := fun ph h => by obtain ⟨hlt, hm⟩ := hinv.k2Seg_at ph h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
        k2Arr_at := fun i b h => by obtain ⟨hlt, hm⟩ := hinv.k2Arr_at i b h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
        k2Wait_at := fun i b h => by obtain ⟨hlt, hm, ho⟩ := hinv.k2Wait_at i b h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm, ho⟩
        k2Rel_at := fun i h => by obtain ⟨hlt, hm⟩ := hinv.k2Rel_at i h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
        consAcq_at := fun p hp h => by obtain ⟨hlt, hm, ho⟩ := hinv.consAcq_at p hp h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm, ho⟩
        consSeg_at := fun p hp h => by obtain ⟨hlt, hm⟩ := hinv.consSeg_at p hp h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
        k1_seg_lt_arr := fun b h => by
          dsimp only [hi']
          by_cases he : phaseThread b.val = idx ∧ b = b₀
          · obtain ⟨ht, rfl⟩ := he; rw [if_pos ⟨ht, rfl⟩]
            exact (hinv.k1Seg_at ⟨b.val, by omega⟩ (by dsimp only; rw [ht]; omega)).1
          · rw [if_neg he]
            have hprev : 4 * b.val + 2 ≤ st.s1 (phaseThread b.val) := by
              dsimp only [st'] at h; by_cases ei : phaseThread b.val = idx
              · rw [ei, Function.update_self] at h; rw [ei]; have hne : b.val ≠ b₀.val := fun e => he ⟨ei, Fin.ext e⟩; omega
              · rw [Function.update_of_ne ei] at h; exact h
            exact hinv.k1_seg_lt_arr b hprev
        k1_wait_lt_seg := fun b h => hinv.k1_wait_lt_seg b (hs1_4p1 ⟨b.val + 1, by omega⟩ (by show 4 * (b.val + 1) + 1 ≤ st'.s1 (phaseThread (b.val + 1)); omega))
        k1_seg5_lt_rel0 := fun h => hinv.k1_seg5_lt_rel0 ((hs1_18 0).mp h)
        k1_wait3_lt_rel1 := fun h => hinv.k1_wait3_lt_rel1 ((hs1_18 1).mp h)
        k2_acq0_lt_seg0 := hinv.k2_acq0_lt_seg0, k2_seg_lt_arr := hinv.k2_seg_lt_arr
        k2_wait_lt_seg := hinv.k2_wait_lt_seg, k2_seg5_lt_rel0 := hinv.k2_seg5_lt_rel0
        k2_wait3_lt_rel1 := hinv.k2_wait3_lt_rel1, cons_acq_lt_seg := hinv.cons_acq_lt_seg
        k1Arr_uniq := fun i b idx' oc hlt hget hev => by
          simp only [List.length_append, List.length_singleton] at hlt
          by_cases hlt' : idx' < f.history.length
          · rw [getElem?_append_old hlt'] at hget
            obtain ⟨hs', heq⟩ := hinv.k1Arr_uniq i b idx' oc hlt' hget hev
            have hne : ¬ (i = idx ∧ b = b₀) := by rintro ⟨rfl, rfl⟩; omega
            exact ⟨le_trans hs' (by dsimp only [st']; by_cases e : i = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] }),
              by dsimp only [hi']; rw [if_neg hne]; exact heq⟩
          · have hidx' : idx' = f.history.length := by omega
            subst hidx'; rw [getElem?_append_new] at hget; cases hget
            simp [Occurrence.event?, barArrive, k1Thread, gridSize] at hev
            obtain ⟨hi_eq, hb_eq⟩ := hev
            have hei : idx = i := Fin.ext hi_eq
            have heb : b₀ = b := Fin.ext hb_eq
            subst hei heb
            exact ⟨by dsimp only [st']; rw [Function.update_self]; omega, by dsimp only [hi']; rw [if_pos ⟨rfl, rfl⟩]⟩
        k2Arr_uniq := fun i b idx' oc hlt hget hev => by
          simp only [List.length_append, List.length_singleton] at hlt
          by_cases hlt' : idx' < f.history.length
          · rw [getElem?_append_old hlt'] at hget; exact hinv.k2Arr_uniq i b idx' oc hlt' hget hev
          · have hidx' : idx' = f.history.length := by omega
            subst hidx'; rw [getElem?_append_new] at hget; cases hget
            simp [Occurrence.event?, barArrive, k1Thread, k2Thread, k1Cta, k2Cta, gridSize] at hev
        access_class := fun idx' oc p k' m hlt hget hacc => by
          simp only [List.length_append, List.length_singleton] at hlt
          by_cases hlt' : idx' < f.history.length
          · rw [getElem?_append_old hlt'] at hget
            rcases hinv.access_class idx' oc p k' m hlt' hget hacc with h1 | ⟨hs1, hs2, hrest⟩
            · exact Or.inl h1
            · refine Or.inr ⟨hs1, hs2, ?_⟩
              rcases hrest with ⟨ph, hph, hid⟩ | h | h
              · exact Or.inl ⟨ph, le_trans hph (by dsimp only [st']; by_cases e : phaseThread ph.val = idx; { rw [e, Function.update_self]; omega }; { rw [Function.update_of_ne e] }), hid⟩
              · exact Or.inr (Or.inl h)
              · exact Or.inr (Or.inr h)
          · have hidx' : idx' = f.history.length := by omega
            subst hidx'; rw [getElem?_append_new] at hget; cases hget
            exact absurd hacc barArrive_no_access
      }⟩
    · -- K1 barWait b₀
      obtain ⟨mem, pending, v, hf, rfl, rfl⟩ := fireGroup_singleton_inv events
      have hmem : mem = f.mem := by cases hf with | wait => rfl
      subst hmem
      have hpc' := pcInv_step_exact (st' := st') hinv.pcInv hstep
        (fun j => by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e]; exact hinv.pcInv.s1_le j })
        hinv.pcInv.s2_le hinv.pcInv.sc_le
        (fun j => by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self, Function.update_self]; exact hk [v] }; { rw [Function.update_of_ne (fun q => e (k1Thread_inj q)), Function.update_of_ne e]; exact hinv.pcInv.pc_k1 j })
        (fun j => by dsimp only [gridSize]; rw [Function.update_of_ne (k1Thread_ne_k2Thread rank _ idx j).symm]; exact hinv.pcInv.pc_k2 j)
        (fun p hp => by dsimp only [gridSize]; rw [Function.update_of_ne (k1Thread_ne_gridAgent rank _ p idx).symm]; exact hinv.pcInv.pc_cons p hp)
      have hboth : ∀ j : Fin 2, 4 * b₀.val + 2 ≤ st.s1 j := by
        have hord := hpc'.k1_bar_order idx b₀ (by dsimp only [st']; rw [Function.update_self]; omega)
        intro j; have hj := hord j
        dsimp only [st'] at hj; by_cases e : j = idx
        · subst e; omega
        · rw [Function.update_of_ne e] at hj; exact hj
      have hmp := streamInv_step_fire_mem_preserve hB hinv (st' := st') (fun _ _ _ => rfl) (fun _ => rfl)
        (fun j => by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] })
        (fun _ => le_refl _) (fun _ _ => le_refl _)
        (fun n hn hle => by dsimp only [st'] at hle; by_cases e : (0 : Fin 2) = idx; { rw [← e, Function.update_self] at hle; rw [← e] at hs; simp at hn; omega }; { rw [Function.update_of_ne e] at hle; exact hle })
        (fun n hn hle => by dsimp only [st'] at hle; by_cases e : (1 : Fin 2) = idx; { rw [← e, Function.update_self] at hle; rw [← e] at hs; simp at hn; omega }; { rw [Function.update_of_ne e] at hle; exact hle })
        (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h)
      let hi' : HistIdx gridSize := { hi with k1Wait := fun i b => if i = idx ∧ b = b₀ then f.history.length else hi.k1Wait i b }
      have hs1_18 : ∀ j, 18 ≤ st'.s1 j ↔ 18 ≤ st.s1 j := fun j => by
        dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] }
      have hs1_4b2 : ∀ (j : Fin 2) (b : Fin 4), 4 * b.val + 2 ≤ st'.s1 j ↔ 4 * b.val + 2 ≤ st.s1 j := fun j b => by
        dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] }
      have hs1_4p1 : ∀ ph : Fin 5, 4 * ph.val + 1 ≤ st'.s1 (phaseThread ph.val) → 4 * ph.val + 1 ≤ st.s1 (phaseThread ph.val) := fun ph h => by
        dsimp only [st'] at h; by_cases e : phaseThread ph.val = idx; { rw [e, Function.update_self] at h; rw [e]; omega }; { rw [Function.update_of_ne e] at h; exact h }
      refine ⟨st', hi', {
        pcInv := hpc'
        sw1_val := by simp only [hinv.sw1_val, hs1_18 0, hs1_18 1]
        sw2_val := hinv.sw2_val
        k2_after_k1 := fun i hi j => le_trans (hinv.k2_after_k1 i hi j) (by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] })
        cons_after_k2 := hinv.cons_after_k2
        frame_nonwritable := hmp.1, frame_c_other := hmp.2.1, c_written := hmp.2.2.1, cons_local := hmp.2.2.2.1
        hist_after_p1 := hmp.2.2.2.2.1, hist_after_p2 := hmp.2.2.2.2.2.1, hist_after_p4 := hmp.2.2.2.2.2.2.1, hist_after_p5 := hmp.2.2.2.2.2.2.2.1
        padAcc_after_p3 := hmp.2.2.2.2.2.2.2.2.1, rankAcc_after_p3 := hmp.2.2.2.2.2.2.2.2.2.1, mpad_after_p3 := hmp.2.2.2.2.2.2.2.2.2.2.1
        sorted_before_p4 := hmp.2.2.2.2.2.2.2.2.2.2.2.1, sorted_after_p4 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.1, sorted_after_p5 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.1
        swizRankAcc_after_p1 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, ntilesAcc_after_p1 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, ntilesTmp_after_p1 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
        stageHist_after_p2 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, stageHist_after_p3 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
        offInStage_after_p3 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, stageAcc_after_p4 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
        swiz_before_p5 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, swiz_after_p5 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
        onlyAdds1 := fun oc hoc => by simp only [List.mem_append, List.mem_singleton] at hoc; rcases hoc with hoc | rfl; { exact hinv.onlyAdds1 oc hoc }; { exact barWait_onlyAddsTo _ _ _ _ }
        onlyAdds2 := fun oc hoc => by simp only [List.mem_append, List.mem_singleton] at hoc; rcases hoc with hoc | rfl; { exact hinv.onlyAdds2 oc hoc }; { exact barWait_onlyAddsTo _ _ _ _ }
        k1BarBumps := fun b oc hoc ae hae bp hbp hbc => by
          simp only [List.mem_append, List.mem_singleton] at hoc
          rcases hoc with hoc | rfl; · exact hinv.k1BarBumps b oc hoc ae hae bp hbp hbc
          · simp [Occurrence.event?, barWait, Event.bump?] at hae hbp; obtain ⟨rfl, rfl⟩ := hae; simp [barWait, Event.bump?] at hbp
        k2BarBumps := fun b oc hoc ae hae bp hbp hbc => by
          simp only [List.mem_append, List.mem_singleton] at hoc
          rcases hoc with hoc | rfl; · exact hinv.k2BarBumps b oc hoc ae hae bp hbp hbc
          · simp [Occurrence.event?, barWait, Event.bump?] at hae hbp; obtain ⟨rfl, rfl⟩ := hae; simp [barWait, Event.bump?] at hbp
        k1Seg_at := fun ph h => by obtain ⟨hlt, hm⟩ := hinv.k1Seg_at ph (hs1_4p1 ph h); exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
        k1Arr_at := fun i b h => by obtain ⟨hlt, hm⟩ := hinv.k1Arr_at i b ((hs1_4b2 i b).mp h); exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
        k1Wait_at := fun i b h => by
          dsimp only [hi']
          by_cases he : i = idx ∧ b = b₀
          · obtain ⟨rfl, rfl⟩ := he; rw [if_pos ⟨rfl, rfl⟩]
            exact ⟨by simp, getElem?_append_new _ _, fun j => (hinv.k1Arr_at j b (hboth j)).1⟩
          · rw [if_neg he]
            have hprev : 4 * b.val + 4 ≤ st.s1 i := by
              dsimp only [st'] at h; by_cases ei : i = idx
              · subst ei; rw [Function.update_self] at h; have hne : b.val ≠ b₀.val := fun e => he ⟨rfl, Fin.ext e⟩; omega
              · rw [Function.update_of_ne ei] at h; exact h
            obtain ⟨hlt, hm, hord⟩ := hinv.k1Wait_at i b hprev; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm, hord⟩
        k1Rel_at := fun i h => by obtain ⟨hlt, hm⟩ := hinv.k1Rel_at i ((hs1_18 i).mp h); exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
        k2Acq_at := fun i h => by obtain ⟨hlt, hm, ho⟩ := hinv.k2Acq_at i h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm, ho⟩
        k2Seg_at := fun ph h => by obtain ⟨hlt, hm⟩ := hinv.k2Seg_at ph h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
        k2Arr_at := fun i b h => by obtain ⟨hlt, hm⟩ := hinv.k2Arr_at i b h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
        k2Wait_at := fun i b h => by obtain ⟨hlt, hm, ho⟩ := hinv.k2Wait_at i b h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm, ho⟩
        k2Rel_at := fun i h => by obtain ⟨hlt, hm⟩ := hinv.k2Rel_at i h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
        consAcq_at := fun p hp h => by obtain ⟨hlt, hm, ho⟩ := hinv.consAcq_at p hp h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm, ho⟩
        consSeg_at := fun p hp h => by obtain ⟨hlt, hm⟩ := hinv.consSeg_at p hp h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
        k1_seg_lt_arr := fun b h => hinv.k1_seg_lt_arr b ((hs1_4b2 _ b).mp h)
        k1_wait_lt_seg := fun b h => by
          have hprev : 4 * b.val + 5 ≤ st.s1 (phaseThread (b.val + 1)) := by
            have := hs1_4p1 ⟨b.val + 1, by omega⟩ (by show 4 * (b.val + 1) + 1 ≤ st'.s1 (phaseThread (b.val + 1)); omega)
            dsimp only at this; omega
          have hne : ¬ (phaseThread (b.val + 1) = idx ∧ b = b₀) := by rintro ⟨ht, rfl⟩; rw [ht] at hprev; omega
          dsimp only [hi']; rw [if_neg hne]; exact hinv.k1_wait_lt_seg b (by simpa [Nat.mul_add] using hprev)
        k1_seg5_lt_rel0 := fun h => hinv.k1_seg5_lt_rel0 ((hs1_18 0).mp h)
        k1_wait3_lt_rel1 := fun h => by
          have hprev := (hs1_18 1).mp h
          have hne : ¬ ((1 : Fin 2) = idx ∧ ⟨3, by decide⟩ = b₀) := by rintro ⟨rfl, rfl⟩; omega
          dsimp only [hi']; rw [if_neg hne]; exact hinv.k1_wait3_lt_rel1 hprev
        k2_acq0_lt_seg0 := hinv.k2_acq0_lt_seg0, k2_seg_lt_arr := hinv.k2_seg_lt_arr
        k2_wait_lt_seg := hinv.k2_wait_lt_seg, k2_seg5_lt_rel0 := hinv.k2_seg5_lt_rel0
        k2_wait3_lt_rel1 := hinv.k2_wait3_lt_rel1, cons_acq_lt_seg := hinv.cons_acq_lt_seg
        k1Arr_uniq := fun i b idx' oc hlt hget hev => by
          simp only [List.length_append, List.length_singleton] at hlt
          by_cases hlt' : idx' < f.history.length
          · rw [getElem?_append_old hlt'] at hget
            obtain ⟨hs', heq⟩ := hinv.k1Arr_uniq i b idx' oc hlt' hget hev
            exact ⟨le_trans hs' (by dsimp only [st']; by_cases e : i = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] }), heq⟩
          · have hidx' : idx' = f.history.length := by omega
            subst hidx'; rw [getElem?_append_new] at hget; cases hget; simp [Occurrence.event?, barWait, barArrive] at hev
        k2Arr_uniq := fun i b idx' oc hlt hget hev => by
          simp only [List.length_append, List.length_singleton] at hlt
          by_cases hlt' : idx' < f.history.length
          · rw [getElem?_append_old hlt'] at hget; exact hinv.k2Arr_uniq i b idx' oc hlt' hget hev
          · have hidx' : idx' = f.history.length := by omega
            subst hidx'; rw [getElem?_append_new] at hget; cases hget; simp [Occurrence.event?, barWait, barArrive] at hev
        access_class := fun idx' oc p k' m hlt hget hacc => by
          simp only [List.length_append, List.length_singleton] at hlt
          by_cases hlt' : idx' < f.history.length
          · rw [getElem?_append_old hlt'] at hget
            rcases hinv.access_class idx' oc p k' m hlt' hget hacc with h1 | ⟨hs1, hs2, hrest⟩
            · exact Or.inl h1
            · refine Or.inr ⟨hs1, hs2, ?_⟩
              rcases hrest with ⟨ph, hph, hid⟩ | h | h
              · exact Or.inl ⟨ph, le_trans hph (by dsimp only [st']; by_cases e : phaseThread ph.val = idx; { rw [e, Function.update_self]; omega }; { rw [Function.update_of_ne e] }), hid⟩
              · exact Or.inr (Or.inl h)
              · exact Or.inr (Or.inr h)
          · have hidx' : idx' = f.history.length := by omega
            subst hidx'; rw [getElem?_append_new] at hget; cases hget
            exact absurd hacc barWait_no_access
      }⟩
    · -- K1 streamRel book1 (stage 17 → 18)
      obtain ⟨mem, pending, v, hf, rfl, rfl⟩ := fireGroup_singleton_inv events
      have hmem_upd : ∃ old, (f.mem.cell (streamWord1 B rank)).readAs .nat = some old ∧
          mem = w.put f.mem (streamWord1 B rank) (.of .nat (old + 1)) := by
        cases hf with | bump _ _ old hread => exact ⟨old, hread rfl, rfl⟩
      obtain ⟨old, hold, rfl⟩ := hmem_upd
      have hpc' := pcInv_step_exact (st' := st') hinv.pcInv hstep
        (fun j => by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e]; exact hinv.pcInv.s1_le j })
        hinv.pcInv.s2_le hinv.pcInv.sc_le
        (fun j => by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self, Function.update_self]; exact hk [v] }; { rw [Function.update_of_ne (fun q => e (k1Thread_inj q)), Function.update_of_ne e]; exact hinv.pcInv.pc_k1 j })
        (fun j => by dsimp only [gridSize]; rw [Function.update_of_ne (k1Thread_ne_k2Thread rank _ idx j).symm]; exact hinv.pcInv.pc_k2 j)
        (fun p hp => by dsimp only [gridSize]; rw [Function.update_of_ne (k1Thread_ne_gridAgent rank _ p idx).symm]; exact hinv.pcInv.pc_cons p hp)
      have hmp := streamInv_step_fire_mem_preserve (mem' := w.put f.mem (streamWord1 B rank) (.of .nat (old + 1))) hB hinv (st' := st')
        (fun y hy1 _ => w.read_other f.mem _ y _ hy1) (fun q => w.local_frame f.mem _ _ _)
        (fun j => by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] })
        (fun _ => le_refl _) (fun _ _ => le_refl _)
        (fun n hn hle => by dsimp only [st'] at hle; by_cases e : (0 : Fin 2) = idx; { rw [← e, Function.update_self] at hle; rw [← e] at hs; simp at hn; omega }; { rw [Function.update_of_ne e] at hle; exact hle })
        (fun n hn hle => by dsimp only [st'] at hle; by_cases e : (1 : Fin 2) = idx; { rw [← e, Function.update_self] at hle; rw [← e] at hs; simp at hn; omega }; { rw [Function.update_of_ne e] at hle; exact hle })
        (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h)
      have hold_eq : old = (if 18 ≤ st.s1 0 then 1 else 0) + (if 18 ≤ st.s1 1 then 1 else 0) :=
        Option.some.inj (hold.symm.trans hinv.sw1_val)
      have hsw1' : ((w.put f.mem (streamWord1 B rank) (.of .nat (old + 1))).cell (streamWord1 B rank)).readAs .nat =
          some ((if 18 ≤ st'.s1 0 then 1 else 0) + (if 18 ≤ st'.s1 1 then 1 else 0)) := by
        rw [w.read_same, readCellNat_of_nat, hold_eq]
        congr 1
        rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨j, rfl⟩
        · dsimp only [st']; simp only [Function.update_self, Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0), hs]; split_ifs <;> omega
        · obtain rfl : j = 0 := Subsingleton.elim j 0
          dsimp only [st']; simp only [Fin.succ_zero_eq_one] at hs ⊢
          simp only [Function.update_self, Function.update_of_ne (by decide : (0 : Fin 2) ≠ 1), hs]; split_ifs <;> omega
      have hne_sw : streamWord2 B rank ≠ streamWord1 B rank := fun e => (hB.ne_of_idx 21 20) (congrArg Addr.region e)
      let hi' : HistIdx gridSize := { hi with k1Rel := Function.update hi.k1Rel idx f.history.length }
      have hs1_4b2 : ∀ (j : Fin 2) (b : Fin 4), 4 * b.val + 2 ≤ st'.s1 j ↔ 4 * b.val + 2 ≤ st.s1 j := fun j b => by
        dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] }
      have hs1_4b4 : ∀ (j : Fin 2) (b : Fin 4), 4 * b.val + 4 ≤ st'.s1 j ↔ 4 * b.val + 4 ≤ st.s1 j := fun j b => by
        dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] }
      have hs1_4p1 : ∀ ph : Fin 5, 4 * ph.val + 1 ≤ st'.s1 (phaseThread ph.val) → 4 * ph.val + 1 ≤ st.s1 (phaseThread ph.val) := fun ph h => by
        dsimp only [st'] at h; by_cases e : phaseThread ph.val = idx; { rw [e, Function.update_self] at h; rw [e]; omega }; { rw [Function.update_of_ne e] at h; exact h }
      refine ⟨st', hi', {
        pcInv := hpc'
        sw1_val := hsw1'
        sw2_val := by rw [w.read_other _ _ _ _ hne_sw]; exact hinv.sw2_val
        k2_after_k1 := fun i hi j => le_trans (hinv.k2_after_k1 i hi j) (by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] })
        cons_after_k2 := hinv.cons_after_k2
        frame_nonwritable := hmp.1, frame_c_other := hmp.2.1, c_written := hmp.2.2.1, cons_local := hmp.2.2.2.1
        hist_after_p1 := hmp.2.2.2.2.1, hist_after_p2 := hmp.2.2.2.2.2.1, hist_after_p4 := hmp.2.2.2.2.2.2.1, hist_after_p5 := hmp.2.2.2.2.2.2.2.1
        padAcc_after_p3 := hmp.2.2.2.2.2.2.2.2.1, rankAcc_after_p3 := hmp.2.2.2.2.2.2.2.2.2.1, mpad_after_p3 := hmp.2.2.2.2.2.2.2.2.2.2.1
        sorted_before_p4 := hmp.2.2.2.2.2.2.2.2.2.2.2.1, sorted_after_p4 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.1, sorted_after_p5 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.1
        swizRankAcc_after_p1 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, ntilesAcc_after_p1 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, ntilesTmp_after_p1 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
        stageHist_after_p2 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, stageHist_after_p3 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
        offInStage_after_p3 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, stageAcc_after_p4 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
        swiz_before_p5 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, swiz_after_p5 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
        onlyAdds1 := fun oc hoc => by simp only [List.mem_append, List.mem_singleton] at hoc; rcases hoc with hoc | rfl; { exact hinv.onlyAdds1 oc hoc }; { exact streamRel_onlyAddsTo _ _ _ }
        onlyAdds2 := fun oc hoc => by simp only [List.mem_append, List.mem_singleton] at hoc; rcases hoc with hoc | rfl; { exact hinv.onlyAdds2 oc hoc }; { exact streamRel_onlyAddsTo _ _ _ }
        k1BarBumps := fun b oc hoc ae hae bp hbp hbc => by
          simp only [List.mem_append, List.mem_singleton] at hoc
          rcases hoc with hoc | rfl; · exact hinv.k1BarBumps b oc hoc ae hae bp hbp hbc
          · rcases ae with ⟨a', e'⟩; simp [Occurrence.event?, streamRel, book1, Bookkeeping.release] at hae; obtain ⟨rfl, rfl⟩ := hae; simp [Event.bump?] at hbp; subst hbp; simp at hbc
        k2BarBumps := fun b oc hoc ae hae bp hbp hbc => by
          simp only [List.mem_append, List.mem_singleton] at hoc
          rcases hoc with hoc | rfl; · exact hinv.k2BarBumps b oc hoc ae hae bp hbp hbc
          · rcases ae with ⟨a', e'⟩; simp [Occurrence.event?, streamRel, book1, Bookkeeping.release] at hae; obtain ⟨rfl, rfl⟩ := hae; simp [Event.bump?] at hbp; subst hbp; simp at hbc
        k1Seg_at := fun ph h => by obtain ⟨hlt, hm⟩ := hinv.k1Seg_at ph (hs1_4p1 ph h); exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
        k1Arr_at := fun i b h => by obtain ⟨hlt, hm⟩ := hinv.k1Arr_at i b ((hs1_4b2 i b).mp h); exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
        k1Wait_at := fun i b h => by obtain ⟨hlt, hm, ho⟩ := hinv.k1Wait_at i b ((hs1_4b4 i b).mp h); exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm, ho⟩
        k1Rel_at := fun i h => by
          dsimp only [hi']; by_cases e : i = idx
          · subst e; rw [Function.update_self]; exact ⟨by simp, getElem?_append_new _ _⟩
          · rw [Function.update_of_ne e]
            have hprev : 18 ≤ st.s1 i := by dsimp only [st'] at h; rw [Function.update_of_ne e] at h; exact h
            obtain ⟨hlt, hm⟩ := hinv.k1Rel_at i hprev; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
        k2Acq_at := fun i h => by
          have := hinv.k2_after_k1 i h idx; omega
        k2Seg_at := fun ph h => by
          dsimp only [st'] at h; have := hinv.k2_after_k1 (phaseThread ph.val) (by omega) idx; omega
        k2Arr_at := fun i b h => by dsimp only [st'] at h; have := hinv.k2_after_k1 i (by omega) idx; omega
        k2Wait_at := fun i b h => by dsimp only [st'] at h; have := hinv.k2_after_k1 i (by omega) idx; omega
        k2Rel_at := fun i h => by dsimp only [st'] at h; have := hinv.k2_after_k1 i (by omega) idx; omega
        consAcq_at := fun p hp h => by dsimp only [st'] at h; have := hinv.k2_after_k1 0 (by have := hinv.cons_after_k2 p hp h 0; omega) idx; omega
        consSeg_at := fun p hp h => by dsimp only [st'] at h; have := hinv.k2_after_k1 0 (by have := hinv.cons_after_k2 p hp (by omega) 0; omega) idx; omega
        k1_seg_lt_arr := fun b h => hinv.k1_seg_lt_arr b ((hs1_4b2 _ b).mp h)
        k1_wait_lt_seg := fun b h => hinv.k1_wait_lt_seg b (hs1_4p1 ⟨b.val + 1, by omega⟩ (by show 4 * (b.val + 1) + 1 ≤ st'.s1 (phaseThread (b.val + 1)); omega))
        k1_seg5_lt_rel0 := fun h => by
          dsimp only [hi']; by_cases e : (0 : Fin 2) = idx
          · rw [← e, Function.update_self]; exact (hinv.k1Seg_at ⟨4, by decide⟩ (by simp [phaseThread]; rw [e]; omega)).1
          · rw [Function.update_of_ne e]; dsimp only [st'] at h; rw [Function.update_of_ne e] at h; exact hinv.k1_seg5_lt_rel0 h
        k1_wait3_lt_rel1 := fun h => by
          dsimp only [hi']; by_cases e : (1 : Fin 2) = idx
          · rw [← e, Function.update_self]; exact (hinv.k1Wait_at 1 ⟨3, by decide⟩ (by rw [e]; omega)).1
          · rw [Function.update_of_ne e]; dsimp only [st'] at h; rw [Function.update_of_ne e] at h; exact hinv.k1_wait3_lt_rel1 h
        k2_acq0_lt_seg0 := hinv.k2_acq0_lt_seg0, k2_seg_lt_arr := hinv.k2_seg_lt_arr
        k2_wait_lt_seg := hinv.k2_wait_lt_seg, k2_seg5_lt_rel0 := hinv.k2_seg5_lt_rel0
        k2_wait3_lt_rel1 := hinv.k2_wait3_lt_rel1, cons_acq_lt_seg := hinv.cons_acq_lt_seg
        k1Arr_uniq := fun i b idx' oc hlt hget hev => by
          simp only [List.length_append, List.length_singleton] at hlt
          by_cases hlt' : idx' < f.history.length
          · rw [getElem?_append_old hlt'] at hget
            obtain ⟨hs', heq⟩ := hinv.k1Arr_uniq i b idx' oc hlt' hget hev
            exact ⟨le_trans hs' (by dsimp only [st']; by_cases e : i = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] }), heq⟩
          · have hidx' : idx' = f.history.length := by omega
            subst hidx'; rw [getElem?_append_new] at hget; cases hget; simp [Occurrence.event?, streamRel, book1, Bookkeeping.release, barArrive] at hev
        k2Arr_uniq := fun i b idx' oc hlt hget hev => by
          simp only [List.length_append, List.length_singleton] at hlt
          by_cases hlt' : idx' < f.history.length
          · rw [getElem?_append_old hlt'] at hget; exact hinv.k2Arr_uniq i b idx' oc hlt' hget hev
          · have hidx' : idx' = f.history.length := by omega
            subst hidx'; rw [getElem?_append_new] at hget; cases hget; simp [Occurrence.event?, streamRel, book1, Bookkeeping.release, barArrive] at hev
        access_class := fun idx' oc p k' m hlt hget hacc => by
          simp only [List.length_append, List.length_singleton] at hlt
          by_cases hlt' : idx' < f.history.length
          · rw [getElem?_append_old hlt'] at hget
            rcases hinv.access_class idx' oc p k' m hlt' hget hacc with h1 | ⟨hs1, hs2, hrest⟩
            · exact Or.inl h1
            · refine Or.inr ⟨hs1, hs2, ?_⟩
              rcases hrest with ⟨ph, hph, hid⟩ | h | h
              · exact Or.inl ⟨ph, le_trans hph (by dsimp only [st']; by_cases e : phaseThread ph.val = idx; { rw [e, Function.update_self]; omega }; { rw [Function.update_of_ne e] }), hid⟩
              · exact Or.inr (Or.inl h)
              · exact Or.inr (Or.inr h)
          · have hidx' : idx' = f.history.length := by omega
            subst hidx'; rw [getElem?_append_new] at hget; cases hget
            obtain ⟨hp, hm⟩ := streamRel_access hacc
            exact Or.inl ⟨Or.inl hp, rfl, .release, hm⟩
      }⟩
  · by_cases ha2 : a = k2Thread rank gridSize 0 ∨ a = k2Thread rank gridSize 1
    · have ⟨idx, hidx⟩ : ∃ idx : Fin 2, a = k2Thread rank gridSize idx := by
        rcases ha2 with rfl | rfl; { exact ⟨0, rfl⟩ }; { exact ⟨1, rfl⟩ }
      subst hidx
      have hcur : k2Cursor B rank gridSize idx (st.s2 idx) = some (.waiting h t k) :=
        (hinv.pcInv.pc_k2 idx).symm.trans atPC
      let st' : PCStages gridSize := ⟨st.s1, Function.update st.s2 idx (st.s2 idx + 1), st.sc⟩
      rcases k2_wait_shape B rank gridSize idx (hinv.pcInv.s2_le idx) hcur with
        ⟨hs, rfl, rfl, hk⟩ | ⟨b₀, hs, rfl, rfl, hk⟩ | ⟨b₀, hs, rfl, rfl, hk⟩ | ⟨hs, rfl, rfl, hk⟩
      · -- K2 streamAcq book1 (stage 1 → 2)
        obtain ⟨mem, pending, v, hf, rfl, rfl⟩ := fireGroup_singleton_inv events
        have hmem : mem = f.mem := by cases hf with | wait => rfl
        have hge2 : 2 ≤ (if 18 ≤ st.s1 0 then 1 else 0) + (if 18 ≤ st.s1 1 then 1 else 0) := by
          cases hf with | wait _ _ _ _ _ old hread hen =>
            have h1 := Option.some.inj (hread.symm.trans hinv.sw1_val)
            subst h1; exact hen
        have hk1_done : ∀ j : Fin 2, 18 ≤ st.s1 j := fun j => by
          rcases Fin.eq_zero_or_eq_succ j with rfl | ⟨j', rfl⟩
          · split_ifs at hge2 <;> omega
          · obtain rfl : j' = 0 := Subsingleton.elim j' 0
            rw [show (0 : Fin 1).succ = (1 : Fin 2) from rfl]; split_ifs at hge2 <;> omega
        subst hmem
        have hpc' := pcInv_step_exact (st' := st') hinv.pcInv hstep
          hinv.pcInv.s1_le
          (fun j => by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e]; exact hinv.pcInv.s2_le j })
          hinv.pcInv.sc_le
          (fun i => by dsimp only [gridSize]; rw [Function.update_of_ne (k1Thread_ne_k2Thread rank _ i idx)]; exact hinv.pcInv.pc_k1 i)
          (fun j => by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self, Function.update_self]; exact hk [v] }; { rw [Function.update_of_ne (fun q => e (k2Thread_inj q)), Function.update_of_ne e]; exact hinv.pcInv.pc_k2 j })
          (fun p hp => by dsimp only [gridSize]; rw [Function.update_of_ne (k2Thread_ne_gridAgent rank _ p idx).symm]; exact hinv.pcInv.pc_cons p hp)
        have hmp := streamInv_step_fire_mem_preserve hB hinv (st' := st') (fun _ _ _ => rfl) (fun _ => rfl)
          (fun _ => le_refl _)
          (fun j => by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] })
          (fun _ _ => le_refl _)
          (fun _ _ h => h) (fun _ _ h => h)
          (fun n hn hle => by dsimp only [st'] at hle; by_cases e : (0 : Fin 2) = idx; { rw [← e, Function.update_self] at hle; rw [← e] at hs; simp at hn; omega }; { rw [Function.update_of_ne e] at hle; exact hle })
          (fun n hn hle => by dsimp only [st'] at hle; by_cases e : (1 : Fin 2) = idx; { rw [← e, Function.update_self] at hle; rw [← e] at hs; simp at hn; omega }; { rw [Function.update_of_ne e] at hle; exact hle })
          (fun _ _ h => h)
        let hi' : HistIdx gridSize := { hi with k2Acq := Function.update hi.k2Acq idx f.history.length }
        have hs2_20 : ∀ j, 20 ≤ st'.s2 j ↔ 20 ≤ st.s2 j := fun j => by
          dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] }
        have hs2_4b4 : ∀ (j : Fin 2) (b : Fin 4), 4 * b.val + 4 ≤ st'.s2 j ↔ 4 * b.val + 4 ≤ st.s2 j := fun j b => by
          dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] }
        have hs2_4b6 : ∀ (j : Fin 2) (b : Fin 4), 4 * b.val + 6 ≤ st'.s2 j ↔ 4 * b.val + 6 ≤ st.s2 j := fun j b => by
          dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] }
        have hs2_4p3 : ∀ ph : Fin 5, 4 * ph.val + 3 ≤ st'.s2 (phaseThread ph.val) → 4 * ph.val + 3 ≤ st.s2 (phaseThread ph.val) := fun ph h => by
          dsimp only [st'] at h; by_cases e : phaseThread ph.val = idx; { rw [e, Function.update_self] at h; rw [e]; omega }; { rw [Function.update_of_ne e] at h; exact h }
        refine ⟨st', hi', {
          pcInv := hpc', sw1_val := hinv.sw1_val
          sw2_val := by simp only [hinv.sw2_val, hs2_20 0, hs2_20 1]
          k2_after_k1 := fun _ _ j => hk1_done j
          cons_after_k2 := fun p hp hsc j => le_trans (hinv.cons_after_k2 p hp hsc j) (by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] })
          frame_nonwritable := hmp.1, frame_c_other := hmp.2.1, c_written := hmp.2.2.1, cons_local := hmp.2.2.2.1
          hist_after_p1 := hmp.2.2.2.2.1, hist_after_p2 := hmp.2.2.2.2.2.1, hist_after_p4 := hmp.2.2.2.2.2.2.1, hist_after_p5 := hmp.2.2.2.2.2.2.2.1
          padAcc_after_p3 := hmp.2.2.2.2.2.2.2.2.1, rankAcc_after_p3 := hmp.2.2.2.2.2.2.2.2.2.1, mpad_after_p3 := hmp.2.2.2.2.2.2.2.2.2.2.1
          sorted_before_p4 := hmp.2.2.2.2.2.2.2.2.2.2.2.1, sorted_after_p4 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.1, sorted_after_p5 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.1
          swizRankAcc_after_p1 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, ntilesAcc_after_p1 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, ntilesTmp_after_p1 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
          stageHist_after_p2 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, stageHist_after_p3 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
          offInStage_after_p3 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, stageAcc_after_p4 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
          swiz_before_p5 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, swiz_after_p5 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
          onlyAdds1 := fun oc hoc => by simp only [List.mem_append, List.mem_singleton] at hoc; rcases hoc with hoc | rfl; { exact hinv.onlyAdds1 oc hoc }; { exact streamAcq_onlyAddsTo _ _ _ }
          onlyAdds2 := fun oc hoc => by simp only [List.mem_append, List.mem_singleton] at hoc; rcases hoc with hoc | rfl; { exact hinv.onlyAdds2 oc hoc }; { exact streamAcq_onlyAddsTo _ _ _ }
          k1BarBumps := fun b oc hoc ae hae bp hbp hbc => by simp only [List.mem_append, List.mem_singleton] at hoc; rcases hoc with hoc | rfl; { exact hinv.k1BarBumps b oc hoc ae hae bp hbp hbc }; { simp [Occurrence.event?, streamAcq, book1, Bookkeeping.acquire, Event.bump?] at hae hbp; obtain ⟨rfl, rfl⟩ := hae; simp [streamAcq, book1, Bookkeeping.acquire, Event.bump?] at hbp }
          k2BarBumps := fun b oc hoc ae hae bp hbp hbc => by simp only [List.mem_append, List.mem_singleton] at hoc; rcases hoc with hoc | rfl; { exact hinv.k2BarBumps b oc hoc ae hae bp hbp hbc }; { simp [Occurrence.event?, streamAcq, book1, Bookkeeping.acquire, Event.bump?] at hae hbp; obtain ⟨rfl, rfl⟩ := hae; simp [streamAcq, book1, Bookkeeping.acquire, Event.bump?] at hbp }
          k1Seg_at := fun ph h => by obtain ⟨hlt, hm⟩ := hinv.k1Seg_at ph h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
          k1Arr_at := fun i b h => by obtain ⟨hlt, hm⟩ := hinv.k1Arr_at i b h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
          k1Wait_at := fun i b h => by obtain ⟨hlt, hm, ho⟩ := hinv.k1Wait_at i b h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm, ho⟩
          k1Rel_at := fun i h => by obtain ⟨hlt, hm⟩ := hinv.k1Rel_at i h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
          k2Acq_at := fun i h => by
            dsimp only [hi']; by_cases e : i = idx
            · subst e; rw [Function.update_self]
              exact ⟨by simp, getElem?_append_new _ _, fun j => (hinv.k1Rel_at j (hk1_done j)).1⟩
            · rw [Function.update_of_ne e]
              have hprev : 2 ≤ st.s2 i := by dsimp only [st'] at h; rw [Function.update_of_ne e] at h; exact h
              obtain ⟨hlt, hm, ho⟩ := hinv.k2Acq_at i hprev; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm, ho⟩
          k2Seg_at := fun ph h => by obtain ⟨hlt, hm⟩ := hinv.k2Seg_at ph (hs2_4p3 ph h); exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
          k2Arr_at := fun i b h => by obtain ⟨hlt, hm⟩ := hinv.k2Arr_at i b ((hs2_4b4 i b).mp h); exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
          k2Wait_at := fun i b h => by obtain ⟨hlt, hm, ho⟩ := hinv.k2Wait_at i b ((hs2_4b6 i b).mp h); exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm, ho⟩
          k2Rel_at := fun i h => by obtain ⟨hlt, hm⟩ := hinv.k2Rel_at i ((hs2_20 i).mp h); exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
          consAcq_at := fun p hp h => by obtain ⟨hlt, hm, ho⟩ := hinv.consAcq_at p hp h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm, ho⟩
          consSeg_at := fun p hp h => by obtain ⟨hlt, hm⟩ := hinv.consSeg_at p hp h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
          k1_seg_lt_arr := hinv.k1_seg_lt_arr, k1_wait_lt_seg := hinv.k1_wait_lt_seg
          k1_seg5_lt_rel0 := hinv.k1_seg5_lt_rel0, k1_wait3_lt_rel1 := hinv.k1_wait3_lt_rel1
          k2_acq0_lt_seg0 := fun h => by
            have hprev := hs2_4p3 ⟨0, by decide⟩ (by simpa [phaseThread] using h)
            have hne : (0 : Fin 2) ≠ idx := by intro e; rw [← e] at hs; simp [phaseThread] at hprev; omega
            dsimp only [hi']; rw [Function.update_of_ne hne]; exact hinv.k2_acq0_lt_seg0 (by simpa [phaseThread] using hprev)
          k2_seg_lt_arr := fun b h => hinv.k2_seg_lt_arr b ((hs2_4b4 _ b).mp h)
          k2_wait_lt_seg := fun b h => hinv.k2_wait_lt_seg b (hs2_4p3 ⟨b.val + 1, by omega⟩ (by show 4 * (b.val + 1) + 3 ≤ st'.s2 (phaseThread (b.val + 1)); omega))
          k2_seg5_lt_rel0 := fun h => hinv.k2_seg5_lt_rel0 ((hs2_20 0).mp h)
          k2_wait3_lt_rel1 := fun h => hinv.k2_wait3_lt_rel1 ((hs2_20 1).mp h)
          cons_acq_lt_seg := hinv.cons_acq_lt_seg
          k1Arr_uniq := fun i b idx' oc hlt hget hev => by
            simp only [List.length_append, List.length_singleton] at hlt
            by_cases hlt' : idx' < f.history.length
            · rw [getElem?_append_old hlt'] at hget; exact hinv.k1Arr_uniq i b idx' oc hlt' hget hev
            · have hidx' : idx' = f.history.length := by omega
              subst hidx'; rw [getElem?_append_new] at hget; cases hget; simp [Occurrence.event?, streamAcq, book1, Bookkeeping.acquire, barArrive] at hev
          k2Arr_uniq := fun i b idx' oc hlt hget hev => by
            simp only [List.length_append, List.length_singleton] at hlt
            by_cases hlt' : idx' < f.history.length
            · rw [getElem?_append_old hlt'] at hget
              obtain ⟨hs', heq⟩ := hinv.k2Arr_uniq i b idx' oc hlt' hget hev
              exact ⟨le_trans hs' (by dsimp only [st']; by_cases e : i = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] }), heq⟩
            · have hidx' : idx' = f.history.length := by omega
              subst hidx'; rw [getElem?_append_new] at hget; cases hget; simp [Occurrence.event?, streamAcq, book1, Bookkeeping.acquire, barArrive] at hev
          access_class := fun idx' oc p k' m hlt hget hacc => by
            simp only [List.length_append, List.length_singleton] at hlt
            by_cases hlt' : idx' < f.history.length
            · rw [getElem?_append_old hlt'] at hget
              rcases hinv.access_class idx' oc p k' m hlt' hget hacc with h1 | ⟨hs1, hs2, hrest⟩
              · exact Or.inl h1
              · refine Or.inr ⟨hs1, hs2, ?_⟩
                rcases hrest with h | ⟨ph, hph, hid⟩ | h
                · exact Or.inl h
                · exact Or.inr (Or.inl ⟨ph, le_trans hph (by dsimp only [st']; by_cases e : phaseThread ph.val = idx; { rw [e, Function.update_self]; omega }; { rw [Function.update_of_ne e] }), hid⟩)
                · exact Or.inr (Or.inr h)
            · have hidx' : idx' = f.history.length := by omega
              subst hidx'; rw [getElem?_append_new] at hget; cases hget
              obtain ⟨hp, hm⟩ := streamAcq_access hacc
              exact Or.inl ⟨Or.inl hp, rfl, .acquire, hm⟩
        }⟩
      · -- K2 barArrive b₀
        obtain ⟨mem, pending, v, hf, rfl, rfl⟩ := fireGroup_singleton_inv events
        have hmem : mem = f.mem := by cases hf with | bump _ _ _ _ => rfl
        subst hmem
        have hpc' := pcInv_step_exact (st' := st') hinv.pcInv hstep
          hinv.pcInv.s1_le
          (fun j => by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e]; exact hinv.pcInv.s2_le j })
          hinv.pcInv.sc_le
          (fun i => by dsimp only [gridSize]; rw [Function.update_of_ne (k1Thread_ne_k2Thread rank _ i idx)]; exact hinv.pcInv.pc_k1 i)
          (fun j => by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self, Function.update_self]; exact hk [v] }; { rw [Function.update_of_ne (fun q => e (k2Thread_inj q)), Function.update_of_ne e]; exact hinv.pcInv.pc_k2 j })
          (fun p hp => by dsimp only [gridSize]; rw [Function.update_of_ne (k2Thread_ne_gridAgent rank _ p idx).symm]; exact hinv.pcInv.pc_cons p hp)
        have hmp := streamInv_step_fire_mem_preserve hB hinv (st' := st') (fun _ _ _ => rfl) (fun _ => rfl)
          (fun _ => le_refl _)
          (fun j => by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] })
          (fun _ _ => le_refl _)
          (fun _ _ h => h) (fun _ _ h => h)
          (fun n hn hle => by dsimp only [st'] at hle; by_cases e : (0 : Fin 2) = idx; { rw [← e, Function.update_self] at hle; rw [← e] at hs; simp at hn; omega }; { rw [Function.update_of_ne e] at hle; exact hle })
          (fun n hn hle => by dsimp only [st'] at hle; by_cases e : (1 : Fin 2) = idx; { rw [← e, Function.update_self] at hle; rw [← e] at hs; simp at hn; omega }; { rw [Function.update_of_ne e] at hle; exact hle })
          (fun _ _ h => h)
        let hi' : HistIdx gridSize := { hi with k2Arr := fun i b => if i = idx ∧ b = b₀ then f.history.length else hi.k2Arr i b }
        have hs2_2 : ∀ j, 2 ≤ st'.s2 j ↔ 2 ≤ st.s2 j := fun j => by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] }
        have hs2_20 : ∀ j, 20 ≤ st'.s2 j ↔ 20 ≤ st.s2 j := fun j => by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] }
        have hs2_4b6 : ∀ (j : Fin 2) (b : Fin 4), 4 * b.val + 6 ≤ st'.s2 j ↔ 4 * b.val + 6 ≤ st.s2 j := fun j b => by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] }
        have hs2_4p3 : ∀ ph : Fin 5, 4 * ph.val + 3 ≤ st'.s2 (phaseThread ph.val) → 4 * ph.val + 3 ≤ st.s2 (phaseThread ph.val) := fun ph h => by
          dsimp only [st'] at h; by_cases e : phaseThread ph.val = idx; { rw [e, Function.update_self] at h; rw [e]; omega }; { rw [Function.update_of_ne e] at h; exact h }
        refine ⟨st', hi', {
          pcInv := hpc', sw1_val := hinv.sw1_val
          sw2_val := by simp only [hinv.sw2_val, hs2_20 0, hs2_20 1]
          k2_after_k1 := fun i hi j => hinv.k2_after_k1 i ((hs2_2 i).mp hi) j
          cons_after_k2 := fun p hp hsc j => le_trans (hinv.cons_after_k2 p hp hsc j) (by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] })
          frame_nonwritable := hmp.1, frame_c_other := hmp.2.1, c_written := hmp.2.2.1, cons_local := hmp.2.2.2.1
          hist_after_p1 := hmp.2.2.2.2.1, hist_after_p2 := hmp.2.2.2.2.2.1, hist_after_p4 := hmp.2.2.2.2.2.2.1, hist_after_p5 := hmp.2.2.2.2.2.2.2.1
          padAcc_after_p3 := hmp.2.2.2.2.2.2.2.2.1, rankAcc_after_p3 := hmp.2.2.2.2.2.2.2.2.2.1, mpad_after_p3 := hmp.2.2.2.2.2.2.2.2.2.2.1
          sorted_before_p4 := hmp.2.2.2.2.2.2.2.2.2.2.2.1, sorted_after_p4 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.1, sorted_after_p5 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.1
          swizRankAcc_after_p1 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, ntilesAcc_after_p1 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, ntilesTmp_after_p1 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
          stageHist_after_p2 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, stageHist_after_p3 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
          offInStage_after_p3 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, stageAcc_after_p4 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
          swiz_before_p5 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, swiz_after_p5 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
          onlyAdds1 := fun oc hoc => by simp only [List.mem_append, List.mem_singleton] at hoc; rcases hoc with hoc | rfl; { exact hinv.onlyAdds1 oc hoc }; { exact barArrive_onlyAddsTo _ _ _ _ }
          onlyAdds2 := fun oc hoc => by simp only [List.mem_append, List.mem_singleton] at hoc; rcases hoc with hoc | rfl; { exact hinv.onlyAdds2 oc hoc }; { exact barArrive_onlyAddsTo _ _ _ _ }
          k1BarBumps := fun b oc hoc ae hae bp hbp hbc => by
            simp only [List.mem_append, List.mem_singleton] at hoc
            rcases hoc with hoc | rfl; · exact hinv.k1BarBumps b oc hoc ae hae bp hbp hbc
            · rcases ae with ⟨a', e'⟩; simp [Occurrence.event?, barArrive] at hae; obtain ⟨rfl, rfl⟩ := hae; simp [Event.bump?] at hbp; subst hbp; simp [k1Cta, k2Cta, gridSize] at hbc
          k2BarBumps := fun b oc hoc ae hae bp hbp hbc => by
            simp only [List.mem_append, List.mem_singleton] at hoc
            rcases hoc with hoc | rfl; · exact hinv.k2BarBumps b oc hoc ae hae bp hbp hbc
            · rcases ae with ⟨a', e'⟩; simp [Occurrence.event?, barArrive] at hae; obtain ⟨rfl, rfl⟩ := hae; simp [Event.bump?] at hbp; subst hbp; simp at hbc
              refine ⟨by rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨j, rfl⟩; { simp [k2Roster, gridSize] }; { obtain rfl : j = 0 := Subsingleton.elim j 0; simp [k2Roster, gridSize] }, by simp [hbc, gridSize]⟩
          k1Seg_at := fun ph h => by obtain ⟨hlt, hm⟩ := hinv.k1Seg_at ph h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
          k1Arr_at := fun i b h => by obtain ⟨hlt, hm⟩ := hinv.k1Arr_at i b h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
          k1Wait_at := fun i b h => by obtain ⟨hlt, hm, ho⟩ := hinv.k1Wait_at i b h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm, ho⟩
          k1Rel_at := fun i h => by obtain ⟨hlt, hm⟩ := hinv.k1Rel_at i h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
          k2Acq_at := fun i h => by obtain ⟨hlt, hm, ho⟩ := hinv.k2Acq_at i ((hs2_2 i).mp h); exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm, ho⟩
          k2Seg_at := fun ph h => by obtain ⟨hlt, hm⟩ := hinv.k2Seg_at ph (hs2_4p3 ph h); exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
          k2Arr_at := fun i b h => by
            dsimp only [hi']
            by_cases he : i = idx ∧ b = b₀
            · obtain ⟨rfl, rfl⟩ := he; rw [if_pos ⟨rfl, rfl⟩]; exact ⟨by simp, getElem?_append_new _ _⟩
            · rw [if_neg he]
              have hprev : 4 * b.val + 4 ≤ st.s2 i := by
                dsimp only [st'] at h; by_cases ei : i = idx
                · subst ei; rw [Function.update_self] at h; have hne : b.val ≠ b₀.val := fun e => he ⟨rfl, Fin.ext e⟩; omega
                · rw [Function.update_of_ne ei] at h; exact h
              obtain ⟨hlt, hm⟩ := hinv.k2Arr_at i b hprev; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
          k2Wait_at := fun i b h => by
            have hprev := (hs2_4b6 i b).mp h
            obtain ⟨hlt, hm, hord⟩ := hinv.k2Wait_at i b hprev
            refine ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm, fun j => ?_⟩
            dsimp only [hi']; split_ifs with he
            · obtain ⟨rfl, rfl⟩ := he; have := hinv.pcInv.k2_bar_order i b hprev j; omega
            · exact hord j
          k2Rel_at := fun i h => by obtain ⟨hlt, hm⟩ := hinv.k2Rel_at i ((hs2_20 i).mp h); exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
          consAcq_at := fun p hp h => by obtain ⟨hlt, hm, ho⟩ := hinv.consAcq_at p hp h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm, ho⟩
          consSeg_at := fun p hp h => by obtain ⟨hlt, hm⟩ := hinv.consSeg_at p hp h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
          k1_seg_lt_arr := hinv.k1_seg_lt_arr, k1_wait_lt_seg := hinv.k1_wait_lt_seg
          k1_seg5_lt_rel0 := hinv.k1_seg5_lt_rel0, k1_wait3_lt_rel1 := hinv.k1_wait3_lt_rel1
          k2_acq0_lt_seg0 := fun h => hinv.k2_acq0_lt_seg0 (hs2_4p3 ⟨0, by decide⟩ (by simpa [phaseThread] using h))
          k2_seg_lt_arr := fun b h => by
            dsimp only [hi']
            by_cases he : phaseThread b.val = idx ∧ b = b₀
            · obtain ⟨ht, rfl⟩ := he; rw [if_pos ⟨ht, rfl⟩]
              exact (hinv.k2Seg_at ⟨b.val, by omega⟩ (by dsimp only; rw [ht]; omega)).1
            · rw [if_neg he]
              have hprev : 4 * b.val + 4 ≤ st.s2 (phaseThread b.val) := by
                dsimp only [st'] at h; by_cases ei : phaseThread b.val = idx
                · rw [ei, Function.update_self] at h; rw [ei]; have hne : b.val ≠ b₀.val := fun e => he ⟨ei, Fin.ext e⟩; omega
                · rw [Function.update_of_ne ei] at h; exact h
              exact hinv.k2_seg_lt_arr b hprev
          k2_wait_lt_seg := fun b h => hinv.k2_wait_lt_seg b (hs2_4p3 ⟨b.val + 1, by omega⟩ (by show 4 * (b.val + 1) + 3 ≤ st'.s2 (phaseThread (b.val + 1)); omega))
          k2_seg5_lt_rel0 := fun h => hinv.k2_seg5_lt_rel0 ((hs2_20 0).mp h)
          k2_wait3_lt_rel1 := fun h => hinv.k2_wait3_lt_rel1 ((hs2_20 1).mp h)
          cons_acq_lt_seg := hinv.cons_acq_lt_seg
          k1Arr_uniq := fun i b idx' oc hlt hget hev => by
            simp only [List.length_append, List.length_singleton] at hlt
            by_cases hlt' : idx' < f.history.length
            · rw [getElem?_append_old hlt'] at hget; exact hinv.k1Arr_uniq i b idx' oc hlt' hget hev
            · have hidx' : idx' = f.history.length := by omega
              subst hidx'; rw [getElem?_append_new] at hget; cases hget
              simp [Occurrence.event?, barArrive, k1Thread, k2Thread, k1Cta, k2Cta, gridSize] at hev
          k2Arr_uniq := fun i b idx' oc hlt hget hev => by
            simp only [List.length_append, List.length_singleton] at hlt
            by_cases hlt' : idx' < f.history.length
            · rw [getElem?_append_old hlt'] at hget
              obtain ⟨hs', heq⟩ := hinv.k2Arr_uniq i b idx' oc hlt' hget hev
              have hne : ¬ (i = idx ∧ b = b₀) := by rintro ⟨rfl, rfl⟩; omega
              exact ⟨le_trans hs' (by dsimp only [st']; by_cases e : i = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] }),
                by dsimp only [hi']; rw [if_neg hne]; exact heq⟩
            · have hidx' : idx' = f.history.length := by omega
              subst hidx'; rw [getElem?_append_new] at hget; cases hget
              simp [Occurrence.event?, barArrive, k2Thread, gridSize] at hev
              obtain ⟨hi_eq, hb_eq⟩ := hev
              have hei : idx = i := Fin.ext hi_eq
              have heb : b₀ = b := Fin.ext hb_eq
              subst hei heb
              exact ⟨by dsimp only [st']; rw [Function.update_self]; omega, by dsimp only [hi']; rw [if_pos ⟨rfl, rfl⟩]⟩
          access_class := fun idx' oc p k' m hlt hget hacc => by
            simp only [List.length_append, List.length_singleton] at hlt
            by_cases hlt' : idx' < f.history.length
            · rw [getElem?_append_old hlt'] at hget
              rcases hinv.access_class idx' oc p k' m hlt' hget hacc with h1 | ⟨hs1, hs2, hrest⟩
              · exact Or.inl h1
              · refine Or.inr ⟨hs1, hs2, ?_⟩
                rcases hrest with h | ⟨ph, hph, hid⟩ | h
                · exact Or.inl h
                · exact Or.inr (Or.inl ⟨ph, le_trans hph (by dsimp only [st']; by_cases e : phaseThread ph.val = idx; { rw [e, Function.update_self]; omega }; { rw [Function.update_of_ne e] }), hid⟩)
                · exact Or.inr (Or.inr h)
            · have hidx' : idx' = f.history.length := by omega
              subst hidx'; rw [getElem?_append_new] at hget; cases hget
              exact absurd hacc barArrive_no_access
        }⟩
      · -- K2 barWait b₀
        obtain ⟨mem, pending, v, hf, rfl, rfl⟩ := fireGroup_singleton_inv events
        have hmem : mem = f.mem := by cases hf with | wait => rfl
        subst hmem
        have hpc' := pcInv_step_exact (st' := st') hinv.pcInv hstep
          hinv.pcInv.s1_le
          (fun j => by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e]; exact hinv.pcInv.s2_le j })
          hinv.pcInv.sc_le
          (fun i => by dsimp only [gridSize]; rw [Function.update_of_ne (k1Thread_ne_k2Thread rank _ i idx)]; exact hinv.pcInv.pc_k1 i)
          (fun j => by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self, Function.update_self]; exact hk [v] }; { rw [Function.update_of_ne (fun q => e (k2Thread_inj q)), Function.update_of_ne e]; exact hinv.pcInv.pc_k2 j })
          (fun p hp => by dsimp only [gridSize]; rw [Function.update_of_ne (k2Thread_ne_gridAgent rank _ p idx).symm]; exact hinv.pcInv.pc_cons p hp)
        have hboth : ∀ j : Fin 2, 4 * b₀.val + 4 ≤ st.s2 j := by
          have hord := hpc'.k2_bar_order idx b₀ (by dsimp only [st']; rw [Function.update_self]; omega)
          intro j; have hj := hord j
          dsimp only [st'] at hj; by_cases e : j = idx; { subst e; omega }; { rw [Function.update_of_ne e] at hj; exact hj }
        have hmp := streamInv_step_fire_mem_preserve hB hinv (st' := st') (fun _ _ _ => rfl) (fun _ => rfl)
          (fun _ => le_refl _)
          (fun j => by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] })
          (fun _ _ => le_refl _)
          (fun _ _ h => h) (fun _ _ h => h)
          (fun n hn hle => by dsimp only [st'] at hle; by_cases e : (0 : Fin 2) = idx; { rw [← e, Function.update_self] at hle; rw [← e] at hs; simp at hn; omega }; { rw [Function.update_of_ne e] at hle; exact hle })
          (fun n hn hle => by dsimp only [st'] at hle; by_cases e : (1 : Fin 2) = idx; { rw [← e, Function.update_self] at hle; rw [← e] at hs; simp at hn; omega }; { rw [Function.update_of_ne e] at hle; exact hle })
          (fun _ _ h => h)
        let hi' : HistIdx gridSize := { hi with k2Wait := fun i b => if i = idx ∧ b = b₀ then f.history.length else hi.k2Wait i b }
        have hs2_2 : ∀ j, 2 ≤ st'.s2 j ↔ 2 ≤ st.s2 j := fun j => by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] }
        have hs2_20 : ∀ j, 20 ≤ st'.s2 j ↔ 20 ≤ st.s2 j := fun j => by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] }
        have hs2_4b4 : ∀ (j : Fin 2) (b : Fin 4), 4 * b.val + 4 ≤ st'.s2 j ↔ 4 * b.val + 4 ≤ st.s2 j := fun j b => by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] }
        have hs2_4p3 : ∀ ph : Fin 5, 4 * ph.val + 3 ≤ st'.s2 (phaseThread ph.val) → 4 * ph.val + 3 ≤ st.s2 (phaseThread ph.val) := fun ph h => by
          dsimp only [st'] at h; by_cases e : phaseThread ph.val = idx; { rw [e, Function.update_self] at h; rw [e]; omega }; { rw [Function.update_of_ne e] at h; exact h }
        refine ⟨st', hi', {
          pcInv := hpc', sw1_val := hinv.sw1_val
          sw2_val := by simp only [hinv.sw2_val, hs2_20 0, hs2_20 1]
          k2_after_k1 := fun i hi j => hinv.k2_after_k1 i ((hs2_2 i).mp hi) j
          cons_after_k2 := fun p hp hsc j => le_trans (hinv.cons_after_k2 p hp hsc j) (by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] })
          frame_nonwritable := hmp.1, frame_c_other := hmp.2.1, c_written := hmp.2.2.1, cons_local := hmp.2.2.2.1
          hist_after_p1 := hmp.2.2.2.2.1, hist_after_p2 := hmp.2.2.2.2.2.1, hist_after_p4 := hmp.2.2.2.2.2.2.1, hist_after_p5 := hmp.2.2.2.2.2.2.2.1
          padAcc_after_p3 := hmp.2.2.2.2.2.2.2.2.1, rankAcc_after_p3 := hmp.2.2.2.2.2.2.2.2.2.1, mpad_after_p3 := hmp.2.2.2.2.2.2.2.2.2.2.1
          sorted_before_p4 := hmp.2.2.2.2.2.2.2.2.2.2.2.1, sorted_after_p4 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.1, sorted_after_p5 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.1
          swizRankAcc_after_p1 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, ntilesAcc_after_p1 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, ntilesTmp_after_p1 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
          stageHist_after_p2 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, stageHist_after_p3 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
          offInStage_after_p3 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, stageAcc_after_p4 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
          swiz_before_p5 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, swiz_after_p5 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
          onlyAdds1 := fun oc hoc => by simp only [List.mem_append, List.mem_singleton] at hoc; rcases hoc with hoc | rfl; { exact hinv.onlyAdds1 oc hoc }; { exact barWait_onlyAddsTo _ _ _ _ }
          onlyAdds2 := fun oc hoc => by simp only [List.mem_append, List.mem_singleton] at hoc; rcases hoc with hoc | rfl; { exact hinv.onlyAdds2 oc hoc }; { exact barWait_onlyAddsTo _ _ _ _ }
          k1BarBumps := fun b oc hoc ae hae bp hbp hbc => by simp only [List.mem_append, List.mem_singleton] at hoc; rcases hoc with hoc | rfl; { exact hinv.k1BarBumps b oc hoc ae hae bp hbp hbc }; { simp [Occurrence.event?, barWait, Event.bump?] at hae hbp; obtain ⟨rfl, rfl⟩ := hae; simp [barWait, Event.bump?] at hbp }
          k2BarBumps := fun b oc hoc ae hae bp hbp hbc => by simp only [List.mem_append, List.mem_singleton] at hoc; rcases hoc with hoc | rfl; { exact hinv.k2BarBumps b oc hoc ae hae bp hbp hbc }; { simp [Occurrence.event?, barWait, Event.bump?] at hae hbp; obtain ⟨rfl, rfl⟩ := hae; simp [barWait, Event.bump?] at hbp }
          k1Seg_at := fun ph h => by obtain ⟨hlt, hm⟩ := hinv.k1Seg_at ph h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
          k1Arr_at := fun i b h => by obtain ⟨hlt, hm⟩ := hinv.k1Arr_at i b h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
          k1Wait_at := fun i b h => by obtain ⟨hlt, hm, ho⟩ := hinv.k1Wait_at i b h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm, ho⟩
          k1Rel_at := fun i h => by obtain ⟨hlt, hm⟩ := hinv.k1Rel_at i h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
          k2Acq_at := fun i h => by obtain ⟨hlt, hm, ho⟩ := hinv.k2Acq_at i ((hs2_2 i).mp h); exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm, ho⟩
          k2Seg_at := fun ph h => by obtain ⟨hlt, hm⟩ := hinv.k2Seg_at ph (hs2_4p3 ph h); exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
          k2Arr_at := fun i b h => by obtain ⟨hlt, hm⟩ := hinv.k2Arr_at i b ((hs2_4b4 i b).mp h); exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
          k2Wait_at := fun i b h => by
            dsimp only [hi']
            by_cases he : i = idx ∧ b = b₀
            · obtain ⟨rfl, rfl⟩ := he; rw [if_pos ⟨rfl, rfl⟩]
              exact ⟨by simp, getElem?_append_new _ _, fun j => (hinv.k2Arr_at j b (hboth j)).1⟩
            · rw [if_neg he]
              have hprev : 4 * b.val + 6 ≤ st.s2 i := by
                dsimp only [st'] at h; by_cases ei : i = idx
                · subst ei; rw [Function.update_self] at h; have hne : b.val ≠ b₀.val := fun e => he ⟨rfl, Fin.ext e⟩; omega
                · rw [Function.update_of_ne ei] at h; exact h
              obtain ⟨hlt, hm, hord⟩ := hinv.k2Wait_at i b hprev; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm, hord⟩
          k2Rel_at := fun i h => by obtain ⟨hlt, hm⟩ := hinv.k2Rel_at i ((hs2_20 i).mp h); exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
          consAcq_at := fun p hp h => by obtain ⟨hlt, hm, ho⟩ := hinv.consAcq_at p hp h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm, ho⟩
          consSeg_at := fun p hp h => by obtain ⟨hlt, hm⟩ := hinv.consSeg_at p hp h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
          k1_seg_lt_arr := hinv.k1_seg_lt_arr, k1_wait_lt_seg := hinv.k1_wait_lt_seg
          k1_seg5_lt_rel0 := hinv.k1_seg5_lt_rel0, k1_wait3_lt_rel1 := hinv.k1_wait3_lt_rel1
          k2_acq0_lt_seg0 := fun h => hinv.k2_acq0_lt_seg0 (hs2_4p3 ⟨0, by decide⟩ (by simpa [phaseThread] using h))
          k2_seg_lt_arr := fun b h => hinv.k2_seg_lt_arr b ((hs2_4b4 _ b).mp h)
          k2_wait_lt_seg := fun b h => by
            have hprev : 4 * b.val + 7 ≤ st.s2 (phaseThread (b.val + 1)) := by
              have := hs2_4p3 ⟨b.val + 1, by omega⟩ (by show 4 * (b.val + 1) + 3 ≤ st'.s2 (phaseThread (b.val + 1)); omega)
              dsimp only at this; omega
            have hne : ¬ (phaseThread (b.val + 1) = idx ∧ b = b₀) := by rintro ⟨ht, rfl⟩; rw [ht] at hprev; omega
            dsimp only [hi']; rw [if_neg hne]; exact hinv.k2_wait_lt_seg b (by simpa [Nat.mul_add] using hprev)
          k2_seg5_lt_rel0 := fun h => hinv.k2_seg5_lt_rel0 ((hs2_20 0).mp h)
          k2_wait3_lt_rel1 := fun h => by
            have hprev := (hs2_20 1).mp h
            have hne : ¬ ((1 : Fin 2) = idx ∧ ⟨3, by decide⟩ = b₀) := by rintro ⟨rfl, rfl⟩; omega
            dsimp only [hi']; rw [if_neg hne]; exact hinv.k2_wait3_lt_rel1 hprev
          cons_acq_lt_seg := hinv.cons_acq_lt_seg
          k1Arr_uniq := fun i b idx' oc hlt hget hev => by
            simp only [List.length_append, List.length_singleton] at hlt
            by_cases hlt' : idx' < f.history.length
            · rw [getElem?_append_old hlt'] at hget; exact hinv.k1Arr_uniq i b idx' oc hlt' hget hev
            · have hidx' : idx' = f.history.length := by omega
              subst hidx'; rw [getElem?_append_new] at hget; cases hget; simp [Occurrence.event?, barWait, barArrive] at hev
          k2Arr_uniq := fun i b idx' oc hlt hget hev => by
            simp only [List.length_append, List.length_singleton] at hlt
            by_cases hlt' : idx' < f.history.length
            · rw [getElem?_append_old hlt'] at hget
              obtain ⟨hs', heq⟩ := hinv.k2Arr_uniq i b idx' oc hlt' hget hev
              exact ⟨le_trans hs' (by dsimp only [st']; by_cases e : i = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] }), heq⟩
            · have hidx' : idx' = f.history.length := by omega
              subst hidx'; rw [getElem?_append_new] at hget; cases hget; simp [Occurrence.event?, barWait, barArrive] at hev
          access_class := fun idx' oc p k' m hlt hget hacc => by
            simp only [List.length_append, List.length_singleton] at hlt
            by_cases hlt' : idx' < f.history.length
            · rw [getElem?_append_old hlt'] at hget
              rcases hinv.access_class idx' oc p k' m hlt' hget hacc with h1 | ⟨hs1, hs2, hrest⟩
              · exact Or.inl h1
              · refine Or.inr ⟨hs1, hs2, ?_⟩
                rcases hrest with h | ⟨ph, hph, hid⟩ | h
                · exact Or.inl h
                · exact Or.inr (Or.inl ⟨ph, le_trans hph (by dsimp only [st']; by_cases e : phaseThread ph.val = idx; { rw [e, Function.update_self]; omega }; { rw [Function.update_of_ne e] }), hid⟩)
                · exact Or.inr (Or.inr h)
            · have hidx' : idx' = f.history.length := by omega
              subst hidx'; rw [getElem?_append_new] at hget; cases hget
              exact absurd hacc barWait_no_access
        }⟩
      · -- K2 streamRel book2 (stage 19 → 20)
        obtain ⟨mem, pending, v, hf, rfl, rfl⟩ := fireGroup_singleton_inv events
        have hmem_upd : ∃ old, (f.mem.cell (streamWord2 B rank)).readAs .nat = some old ∧
            mem = w.put f.mem (streamWord2 B rank) (.of .nat (old + 1)) := by
          cases hf with | bump _ _ old hread => exact ⟨old, hread rfl, rfl⟩
        obtain ⟨old, hold, rfl⟩ := hmem_upd
        have hpc' := pcInv_step_exact (st' := st') hinv.pcInv hstep
          hinv.pcInv.s1_le
          (fun j => by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e]; exact hinv.pcInv.s2_le j })
          hinv.pcInv.sc_le
          (fun i => by dsimp only [gridSize]; rw [Function.update_of_ne (k1Thread_ne_k2Thread rank _ i idx)]; exact hinv.pcInv.pc_k1 i)
          (fun j => by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self, Function.update_self]; exact hk [v] }; { rw [Function.update_of_ne (fun q => e (k2Thread_inj q)), Function.update_of_ne e]; exact hinv.pcInv.pc_k2 j })
          (fun p hp => by dsimp only [gridSize]; rw [Function.update_of_ne (k2Thread_ne_gridAgent rank _ p idx).symm]; exact hinv.pcInv.pc_cons p hp)
        have hmp := streamInv_step_fire_mem_preserve (mem' := w.put f.mem (streamWord2 B rank) (.of .nat (old + 1))) hB hinv (st' := st')
          (fun y _ hy2 => w.read_other f.mem _ y _ hy2) (fun q => w.local_frame f.mem _ _ _)
          (fun _ => le_refl _)
          (fun j => by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] })
          (fun _ _ => le_refl _)
          (fun _ _ h => h) (fun _ _ h => h)
          (fun n hn hle => by dsimp only [st'] at hle; by_cases e : (0 : Fin 2) = idx; { rw [← e, Function.update_self] at hle; rw [← e] at hs; simp at hn; omega }; { rw [Function.update_of_ne e] at hle; exact hle })
          (fun n hn hle => by dsimp only [st'] at hle; by_cases e : (1 : Fin 2) = idx; { rw [← e, Function.update_self] at hle; rw [← e] at hs; simp at hn; omega }; { rw [Function.update_of_ne e] at hle; exact hle })
          (fun _ _ h => h)
        have hold_eq : old = (if 20 ≤ st.s2 0 then 1 else 0) + (if 20 ≤ st.s2 1 then 1 else 0) :=
          Option.some.inj (hold.symm.trans hinv.sw2_val)
        have hsw2' : ((w.put f.mem (streamWord2 B rank) (.of .nat (old + 1))).cell (streamWord2 B rank)).readAs .nat =
            some ((if 20 ≤ st'.s2 0 then 1 else 0) + (if 20 ≤ st'.s2 1 then 1 else 0)) := by
          rw [w.read_same, readCellNat_of_nat, hold_eq]
          congr 1
          rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨j, rfl⟩
          · dsimp only [st']; simp only [Function.update_self, Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0), hs]; split_ifs <;> omega
          · obtain rfl : j = 0 := Subsingleton.elim j 0
            dsimp only [st']; simp only [Fin.succ_zero_eq_one] at hs ⊢
            simp only [Function.update_self, Function.update_of_ne (by decide : (0 : Fin 2) ≠ 1), hs]; split_ifs <;> omega
        have hne_sw : streamWord1 B rank ≠ streamWord2 B rank := fun e => (hB.ne_of_idx 20 21) (congrArg Addr.region e)
        let hi' : HistIdx gridSize := { hi with k2Rel := Function.update hi.k2Rel idx f.history.length }
        have hs2_2 : ∀ j, 2 ≤ st'.s2 j ↔ 2 ≤ st.s2 j := fun j => by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] }
        have hs2_4b4 : ∀ (j : Fin 2) (b : Fin 4), 4 * b.val + 4 ≤ st'.s2 j ↔ 4 * b.val + 4 ≤ st.s2 j := fun j b => by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] }
        have hs2_4b6 : ∀ (j : Fin 2) (b : Fin 4), 4 * b.val + 6 ≤ st'.s2 j ↔ 4 * b.val + 6 ≤ st.s2 j := fun j b => by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] }
        have hs2_4p3 : ∀ ph : Fin 5, 4 * ph.val + 3 ≤ st'.s2 (phaseThread ph.val) → 4 * ph.val + 3 ≤ st.s2 (phaseThread ph.val) := fun ph h => by
          dsimp only [st'] at h; by_cases e : phaseThread ph.val = idx; { rw [e, Function.update_self] at h; rw [e]; omega }; { rw [Function.update_of_ne e] at h; exact h }
        refine ⟨st', hi', {
          pcInv := hpc'
          sw1_val := by rw [w.read_other _ _ _ _ hne_sw]; exact hinv.sw1_val
          sw2_val := hsw2'
          k2_after_k1 := fun i hi j => hinv.k2_after_k1 i ((hs2_2 i).mp hi) j
          cons_after_k2 := fun p hp hsc j => le_trans (hinv.cons_after_k2 p hp hsc j) (by dsimp only [st']; by_cases e : j = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] })
          frame_nonwritable := hmp.1, frame_c_other := hmp.2.1, c_written := hmp.2.2.1, cons_local := hmp.2.2.2.1
          hist_after_p1 := hmp.2.2.2.2.1, hist_after_p2 := hmp.2.2.2.2.2.1, hist_after_p4 := hmp.2.2.2.2.2.2.1, hist_after_p5 := hmp.2.2.2.2.2.2.2.1
          padAcc_after_p3 := hmp.2.2.2.2.2.2.2.2.1, rankAcc_after_p3 := hmp.2.2.2.2.2.2.2.2.2.1, mpad_after_p3 := hmp.2.2.2.2.2.2.2.2.2.2.1
          sorted_before_p4 := hmp.2.2.2.2.2.2.2.2.2.2.2.1, sorted_after_p4 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.1, sorted_after_p5 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.1
          swizRankAcc_after_p1 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, ntilesAcc_after_p1 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, ntilesTmp_after_p1 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
          stageHist_after_p2 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, stageHist_after_p3 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
          offInStage_after_p3 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, stageAcc_after_p4 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
          swiz_before_p5 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, swiz_after_p5 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
          onlyAdds1 := fun oc hoc => by simp only [List.mem_append, List.mem_singleton] at hoc; rcases hoc with hoc | rfl; { exact hinv.onlyAdds1 oc hoc }; { exact streamRel_onlyAddsTo _ _ _ }
          onlyAdds2 := fun oc hoc => by simp only [List.mem_append, List.mem_singleton] at hoc; rcases hoc with hoc | rfl; { exact hinv.onlyAdds2 oc hoc }; { exact streamRel_onlyAddsTo _ _ _ }
          k1BarBumps := fun b oc hoc ae hae bp hbp hbc => by simp only [List.mem_append, List.mem_singleton] at hoc; rcases hoc with hoc | rfl; { exact hinv.k1BarBumps b oc hoc ae hae bp hbp hbc }; { rcases ae with ⟨a', e'⟩; simp [Occurrence.event?, streamRel, book2, Bookkeeping.release] at hae; obtain ⟨rfl, rfl⟩ := hae; simp [Event.bump?] at hbp; subst hbp; simp at hbc }
          k2BarBumps := fun b oc hoc ae hae bp hbp hbc => by simp only [List.mem_append, List.mem_singleton] at hoc; rcases hoc with hoc | rfl; { exact hinv.k2BarBumps b oc hoc ae hae bp hbp hbc }; { rcases ae with ⟨a', e'⟩; simp [Occurrence.event?, streamRel, book2, Bookkeeping.release] at hae; obtain ⟨rfl, rfl⟩ := hae; simp [Event.bump?] at hbp; subst hbp; simp at hbc }
          k1Seg_at := fun ph h => by obtain ⟨hlt, hm⟩ := hinv.k1Seg_at ph h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
          k1Arr_at := fun i b h => by obtain ⟨hlt, hm⟩ := hinv.k1Arr_at i b h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
          k1Wait_at := fun i b h => by obtain ⟨hlt, hm, ho⟩ := hinv.k1Wait_at i b h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm, ho⟩
          k1Rel_at := fun i h => by obtain ⟨hlt, hm⟩ := hinv.k1Rel_at i h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
          k2Acq_at := fun i h => by obtain ⟨hlt, hm, ho⟩ := hinv.k2Acq_at i ((hs2_2 i).mp h); exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm, ho⟩
          k2Seg_at := fun ph h => by obtain ⟨hlt, hm⟩ := hinv.k2Seg_at ph (hs2_4p3 ph h); exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
          k2Arr_at := fun i b h => by obtain ⟨hlt, hm⟩ := hinv.k2Arr_at i b ((hs2_4b4 i b).mp h); exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
          k2Wait_at := fun i b h => by obtain ⟨hlt, hm, ho⟩ := hinv.k2Wait_at i b ((hs2_4b6 i b).mp h); exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm, ho⟩
          k2Rel_at := fun i h => by
            dsimp only [hi']; by_cases e : i = idx
            · subst e; rw [Function.update_self]; exact ⟨by simp, getElem?_append_new _ _⟩
            · rw [Function.update_of_ne e]
              have hprev : 20 ≤ st.s2 i := by dsimp only [st'] at h; rw [Function.update_of_ne e] at h; exact h
              obtain ⟨hlt, hm⟩ := hinv.k2Rel_at i hprev; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
          consAcq_at := fun p hp h => by have := hinv.cons_after_k2 p hp h idx; omega
          consSeg_at := fun p hp h => by dsimp only [st'] at h; have := hinv.cons_after_k2 p hp (by omega) idx; omega
          k1_seg_lt_arr := hinv.k1_seg_lt_arr, k1_wait_lt_seg := hinv.k1_wait_lt_seg
          k1_seg5_lt_rel0 := hinv.k1_seg5_lt_rel0, k1_wait3_lt_rel1 := hinv.k1_wait3_lt_rel1
          k2_acq0_lt_seg0 := fun h => hinv.k2_acq0_lt_seg0 (hs2_4p3 ⟨0, by decide⟩ (by simpa [phaseThread] using h))
          k2_seg_lt_arr := fun b h => hinv.k2_seg_lt_arr b ((hs2_4b4 _ b).mp h)
          k2_wait_lt_seg := fun b h => hinv.k2_wait_lt_seg b (hs2_4p3 ⟨b.val + 1, by omega⟩ (by show 4 * (b.val + 1) + 3 ≤ st'.s2 (phaseThread (b.val + 1)); omega))
          k2_seg5_lt_rel0 := fun h => by
            dsimp only [hi']; by_cases e : (0 : Fin 2) = idx
            · rw [← e, Function.update_self]; exact (hinv.k2Seg_at ⟨4, by decide⟩ (by simp [phaseThread]; rw [e]; omega)).1
            · rw [Function.update_of_ne e]; dsimp only [st'] at h; rw [Function.update_of_ne e] at h; exact hinv.k2_seg5_lt_rel0 h
          k2_wait3_lt_rel1 := fun h => by
            dsimp only [hi']; by_cases e : (1 : Fin 2) = idx
            · rw [← e, Function.update_self]; exact (hinv.k2Wait_at 1 ⟨3, by decide⟩ (by rw [e]; omega)).1
            · rw [Function.update_of_ne e]; dsimp only [st'] at h; rw [Function.update_of_ne e] at h; exact hinv.k2_wait3_lt_rel1 h
          cons_acq_lt_seg := hinv.cons_acq_lt_seg
          k1Arr_uniq := fun i b idx' oc hlt hget hev => by
            simp only [List.length_append, List.length_singleton] at hlt
            by_cases hlt' : idx' < f.history.length
            · rw [getElem?_append_old hlt'] at hget; exact hinv.k1Arr_uniq i b idx' oc hlt' hget hev
            · have hidx' : idx' = f.history.length := by omega
              subst hidx'; rw [getElem?_append_new] at hget; cases hget; simp [Occurrence.event?, streamRel, book2, Bookkeeping.release, barArrive] at hev
          k2Arr_uniq := fun i b idx' oc hlt hget hev => by
            simp only [List.length_append, List.length_singleton] at hlt
            by_cases hlt' : idx' < f.history.length
            · rw [getElem?_append_old hlt'] at hget
              obtain ⟨hs', heq⟩ := hinv.k2Arr_uniq i b idx' oc hlt' hget hev
              exact ⟨le_trans hs' (by dsimp only [st']; by_cases e : i = idx; { subst e; rw [Function.update_self]; omega }; { rw [Function.update_of_ne e] }), heq⟩
            · have hidx' : idx' = f.history.length := by omega
              subst hidx'; rw [getElem?_append_new] at hget; cases hget; simp [Occurrence.event?, streamRel, book2, Bookkeeping.release, barArrive] at hev
          access_class := fun idx' oc p k' m hlt hget hacc => by
            simp only [List.length_append, List.length_singleton] at hlt
            by_cases hlt' : idx' < f.history.length
            · rw [getElem?_append_old hlt'] at hget
              rcases hinv.access_class idx' oc p k' m hlt' hget hacc with h1 | ⟨hs1, hs2, hrest⟩
              · exact Or.inl h1
              · refine Or.inr ⟨hs1, hs2, ?_⟩
                rcases hrest with h | ⟨ph, hph, hid⟩ | h
                · exact Or.inl h
                · exact Or.inr (Or.inl ⟨ph, le_trans hph (by dsimp only [st']; by_cases e : phaseThread ph.val = idx; { rw [e, Function.update_self]; omega }; { rw [Function.update_of_ne e] }), hid⟩)
                · exact Or.inr (Or.inr h)
            · have hidx' : idx' = f.history.length := by omega
              subst hidx'; rw [getElem?_append_new] at hget; cases hget
              obtain ⟨hp, hm⟩ := streamRel_access hacc
              exact Or.inl ⟨Or.inr hp, rfl, .release, hm⟩
        }⟩
    · -- Consumer CTA streamAcq book2 (stage 1 → 2)
      by_cases hc : ∃ p < gridSize, a = gridAgent rank p
      · obtain ⟨p, hp, rfl⟩ := hc
        have hcur : consCursor B rank gridSize p (st.sc p hp) = some (.waiting h t k) :=
          (hinv.pcInv.pc_cons p hp).symm.trans atPC
        have hcw : st.sc p hp = 1 ∧ h = streamAcq (book2 B rank gridSize) (gridAgent rank p) ∧ t = [] ∧
            ∀ vs', some (.ready (k vs')) = consCursor B rank gridSize p 2 := by
          have hle := hinv.pcInv.sc_le p hp
          have hc : st.sc p hp = 0 ∨ st.sc p hp = 1 ∨ st.sc p hp = 2 ∨ st.sc p hp = 3 := by omega
          rcases hc with h0 | h0 | h0 | h0 <;> simp [consCursor, h0] at hcur
          obtain ⟨rfl, rfl, hk'⟩ := hcur
          exact ⟨h0, rfl, rfl, fun vs' => by rw [← hk']; rfl⟩
        obtain ⟨hs, rfl, rfl, hk⟩ := hcw
        obtain ⟨mem, pending, v, hf, rfl, rfl⟩ := fireGroup_singleton_inv events
        have hmem : mem = f.mem := by cases hf with | wait => rfl
        have hge2 : 2 ≤ (if 20 ≤ st.s2 0 then 1 else 0) + (if 20 ≤ st.s2 1 then 1 else 0) := by
          cases hf with | wait _ _ _ _ _ old hread hen =>
            have h1 := Option.some.inj (hread.symm.trans hinv.sw2_val)
            subst h1; exact hen
        have hk2_done : ∀ j : Fin 2, 20 ≤ st.s2 j := fun j => by
          rcases Fin.eq_zero_or_eq_succ j with rfl | ⟨j', rfl⟩
          · split_ifs at hge2 <;> omega
          · obtain rfl : j' = 0 := Subsingleton.elim j' 0
            rw [show (0 : Fin 1).succ = (1 : Fin 2) from rfl]; split_ifs at hge2 <;> omega
        subst hmem
        let sc' : (q : Nat) → q < gridSize → Nat := fun q hq => if q = p then 2 else st.sc q hq
        let st' : PCStages gridSize := ⟨st.s1, st.s2, sc'⟩
        have hpc' := pcInv_step_exact (st' := st') hinv.pcInv hstep
          hinv.pcInv.s1_le hinv.pcInv.s2_le
          (fun q hq => by dsimp only [st', sc']; split_ifs; { omega }; { exact hinv.pcInv.sc_le q hq })
          (fun i => by dsimp only [gridSize]; rw [Function.update_of_ne (k1Thread_ne_gridAgent rank _ p i)]; exact hinv.pcInv.pc_k1 i)
          (fun i => by dsimp only [gridSize]; rw [Function.update_of_ne (k2Thread_ne_gridAgent rank _ p i)]; exact hinv.pcInv.pc_k2 i)
          (fun q hq => by
            dsimp only [st', sc']; split_ifs with hqp
            · subst hqp; rw [Function.update_self]; simpa [hs] using hk [v]
            · rw [Function.update_of_ne (by intro e; simp [gridAgent, gridCta] at e; exact hqp e)]; exact hinv.pcInv.pc_cons q hq)
        have hmp := streamInv_step_fire_mem_preserve hB hinv (st' := st') (fun _ _ _ => rfl) (fun _ => rfl)
          (fun _ => le_refl _) (fun _ => le_refl _)
          (fun q hq => by dsimp only [st', sc']; split_ifs with hqp; { subst hqp; omega }; { exact le_refl _ })
          (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h) (fun _ _ h => h)
          (fun q hq hle => by dsimp only [st', sc'] at hle; split_ifs at hle with hqp; { omega }; { exact hle })
        let hi' : HistIdx gridSize := { hi with consAcq := fun q hq => if q = p then f.history.length else hi.consAcq q hq }
        refine ⟨st', hi', {
          pcInv := hpc', sw1_val := hinv.sw1_val, sw2_val := hinv.sw2_val, k2_after_k1 := hinv.k2_after_k1
          cons_after_k2 := fun _ _ _ j => hk2_done j
          frame_nonwritable := hmp.1, frame_c_other := hmp.2.1, c_written := hmp.2.2.1, cons_local := hmp.2.2.2.1
          hist_after_p1 := hmp.2.2.2.2.1, hist_after_p2 := hmp.2.2.2.2.2.1, hist_after_p4 := hmp.2.2.2.2.2.2.1, hist_after_p5 := hmp.2.2.2.2.2.2.2.1
          padAcc_after_p3 := hmp.2.2.2.2.2.2.2.2.1, rankAcc_after_p3 := hmp.2.2.2.2.2.2.2.2.2.1, mpad_after_p3 := hmp.2.2.2.2.2.2.2.2.2.2.1
          sorted_before_p4 := hmp.2.2.2.2.2.2.2.2.2.2.2.1, sorted_after_p4 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.1, sorted_after_p5 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.1
          swizRankAcc_after_p1 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, ntilesAcc_after_p1 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, ntilesTmp_after_p1 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
          stageHist_after_p2 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, stageHist_after_p3 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
          offInStage_after_p3 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, stageAcc_after_p4 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
          swiz_before_p5 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, swiz_after_p5 := hmp.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
          onlyAdds1 := fun oc hoc => by simp only [List.mem_append, List.mem_singleton] at hoc; rcases hoc with hoc | rfl; { exact hinv.onlyAdds1 oc hoc }; { exact streamAcq_onlyAddsTo _ _ _ }
          onlyAdds2 := fun oc hoc => by simp only [List.mem_append, List.mem_singleton] at hoc; rcases hoc with hoc | rfl; { exact hinv.onlyAdds2 oc hoc }; { exact streamAcq_onlyAddsTo _ _ _ }
          k1BarBumps := fun b oc hoc ae hae bp hbp hbc => by simp only [List.mem_append, List.mem_singleton] at hoc; rcases hoc with hoc | rfl; { exact hinv.k1BarBumps b oc hoc ae hae bp hbp hbc }; { rcases ae with ⟨a', e'⟩; simp [Occurrence.event?, streamAcq, book2, Bookkeeping.acquire] at hae; obtain ⟨rfl, rfl⟩ := hae; simp [Event.bump?] at hbp }
          k2BarBumps := fun b oc hoc ae hae bp hbp hbc => by simp only [List.mem_append, List.mem_singleton] at hoc; rcases hoc with hoc | rfl; { exact hinv.k2BarBumps b oc hoc ae hae bp hbp hbc }; { rcases ae with ⟨a', e'⟩; simp [Occurrence.event?, streamAcq, book2, Bookkeeping.acquire] at hae; obtain ⟨rfl, rfl⟩ := hae; simp [Event.bump?] at hbp }
          k1Seg_at := fun ph h => by obtain ⟨hlt, hm⟩ := hinv.k1Seg_at ph h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
          k1Arr_at := fun i b h => by obtain ⟨hlt, hm⟩ := hinv.k1Arr_at i b h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
          k1Wait_at := fun i b h => by obtain ⟨hlt, hm, ho⟩ := hinv.k1Wait_at i b h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm, ho⟩
          k1Rel_at := fun i h => by obtain ⟨hlt, hm⟩ := hinv.k1Rel_at i h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
          k2Acq_at := fun i h => by obtain ⟨hlt, hm, ho⟩ := hinv.k2Acq_at i h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm, ho⟩
          k2Seg_at := fun ph h => by obtain ⟨hlt, hm⟩ := hinv.k2Seg_at ph h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
          k2Arr_at := fun i b h => by obtain ⟨hlt, hm⟩ := hinv.k2Arr_at i b h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
          k2Wait_at := fun i b h => by obtain ⟨hlt, hm, ho⟩ := hinv.k2Wait_at i b h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm, ho⟩
          k2Rel_at := fun i h => by obtain ⟨hlt, hm⟩ := hinv.k2Rel_at i h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
          consAcq_at := fun q hq h => by
            dsimp only [hi', st', sc'] at h ⊢; split_ifs with hqp
            · subst hqp; exact ⟨by simp, getElem?_append_new _ _, fun j => (hinv.k2Rel_at j (hk2_done j)).1⟩
            · rw [if_neg hqp] at h
              obtain ⟨hlt, hm, ho⟩ := hinv.consAcq_at q hq h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm, ho⟩
          consSeg_at := fun q hq h => by
            dsimp only [st', sc'] at h; split_ifs at h with hqp; · omega
            · obtain ⟨hlt, hm⟩ := hinv.consSeg_at q hq h; exact ⟨by simp only [hi', List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hm⟩
          k1_seg_lt_arr := hinv.k1_seg_lt_arr, k1_wait_lt_seg := hinv.k1_wait_lt_seg
          k1_seg5_lt_rel0 := hinv.k1_seg5_lt_rel0, k1_wait3_lt_rel1 := hinv.k1_wait3_lt_rel1
          k2_acq0_lt_seg0 := hinv.k2_acq0_lt_seg0, k2_seg_lt_arr := hinv.k2_seg_lt_arr
          k2_wait_lt_seg := hinv.k2_wait_lt_seg, k2_seg5_lt_rel0 := hinv.k2_seg5_lt_rel0
          k2_wait3_lt_rel1 := hinv.k2_wait3_lt_rel1
          cons_acq_lt_seg := fun q hq h => by
            dsimp only [hi', st', sc'] at h ⊢; split_ifs at h ⊢ with hqp; · omega
            · exact hinv.cons_acq_lt_seg q hq h
          k1Arr_uniq := fun i b idx' oc hlt hget hev => by
            simp only [List.length_append, List.length_singleton] at hlt
            by_cases hlt' : idx' < f.history.length
            · rw [getElem?_append_old hlt'] at hget; exact hinv.k1Arr_uniq i b idx' oc hlt' hget hev
            · have hidx' : idx' = f.history.length := by omega
              subst hidx'; rw [getElem?_append_new] at hget; cases hget; simp [Occurrence.event?, streamAcq, book2, Bookkeeping.acquire, barArrive] at hev
          k2Arr_uniq := fun i b idx' oc hlt hget hev => by
            simp only [List.length_append, List.length_singleton] at hlt
            by_cases hlt' : idx' < f.history.length
            · rw [getElem?_append_old hlt'] at hget; exact hinv.k2Arr_uniq i b idx' oc hlt' hget hev
            · have hidx' : idx' = f.history.length := by omega
              subst hidx'; rw [getElem?_append_new] at hget; cases hget; simp [Occurrence.event?, streamAcq, book2, Bookkeeping.acquire, barArrive] at hev
          access_class := fun idx' oc y k' m hlt hget hacc => by
            simp only [List.length_append, List.length_singleton] at hlt
            by_cases hlt' : idx' < f.history.length
            · rw [getElem?_append_old hlt'] at hget
              rcases hinv.access_class idx' oc y k' m hlt' hget hacc with h1 | ⟨hs1, hs2, hrest⟩
              · exact Or.inl h1
              · refine Or.inr ⟨hs1, hs2, ?_⟩
                rcases hrest with h | h | ⟨q, hq, hsq, hid, hcw⟩
                · exact Or.inl h
                · exact Or.inr (Or.inl h)
                · exact Or.inr (Or.inr ⟨q, hq, by dsimp only [st', sc']; split_ifs with hqp; { subst hqp; omega }; { exact hsq }, hid, hcw⟩)
            · have hidx' : idx' = f.history.length := by omega
              subst hidx'; rw [getElem?_append_new] at hget; cases hget
              obtain ⟨hp, hm⟩ := streamAcq_access hacc
              exact Or.inl ⟨Or.inr hp, rfl, .acquire, hm⟩
        }⟩
      · exfalso
        push Not at ha1 ha2 hc
        rw [hinv.pcInv.pc_other a ha1.1 ha1.2 ha2.1 ha2.2 hc] at atPC
        cases atPC

/-- Full step preservation of `StreamInvAt` for any `step` of `routingConsumerLaunch`. -/
theorem streamInv_step
    {cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      rank symm reach w σ₀ schedHist schedScatter schedSwiz x r f ch f' st hi}
    (hB : B.Valid)
    (hvalid : ValidTopkIds cfg (topkOf cfg B rank σ₀))
    (hswizRank : swizRank < cfg.tpSize)
    (hposL : 0 < localTpSize) (hdvd : localTpSize ∣ cfg.tpSize)
    (hpow2 : ntilesPad cfg (topkOf cfg B rank σ₀) ≤ ntilesNextPow2)
    (hHist : IsAtomicSchedule cfg.M schedHist) (hScatter : IsAtomicSchedule cfg.M schedScatter)
    (hSwiz : IsAtomicSchedule (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀)
        (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1) schedSwiz)
    (host : HostLaunch (cfg.toShape K bk posBk) BN G N scm scn)
    (hgrid : ∀ p < cfg.numBlockM * ((N + BN - 1) / BN),
      (σ₀.view (gridAgent rank p)).numPids 0 = cfg.numBlockM * ((N + BN - 1) / BN))
    (hgather : Gathered (cfg.toShape K bk posBk) x r (bufOf (σ₀.view (gridAgent rank 0)) B.a sam sak))
    (hinv : StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r f st hi)
    (hstep : step (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w) f ch f') :
    ∃ st' hi', StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r f' st' hi' := by
  let gridSize := cfg.numBlockM * ((N + BN - 1) / BN)
  cases hstep with
  | @segment a pc seg mem atPC code owner access success =>
    by_cases ha1 : a = k1Thread rank gridSize 0 ∨ a = k1Thread rank gridSize 1
    · have ⟨idx, hidx⟩ : ∃ idx : Fin 2, a = k1Thread rank gridSize idx := by
        rcases ha1 with rfl | rfl; { exact ⟨0, rfl⟩ }; { exact ⟨1, rfl⟩ }
      subst hidx
      exact streamInv_step_k1_seg hB hvalid hHist hScatter hinv atPC code
        (step.segment atPC code owner access success) success
    · by_cases ha2 : a = k2Thread rank gridSize 0 ∨ a = k2Thread rank gridSize 1
      · have ⟨idx, hidx⟩ : ∃ idx : Fin 2, a = k2Thread rank gridSize idx := by
          rcases ha2 with rfl | rfl; { exact ⟨0, rfl⟩ }; { exact ⟨1, rfl⟩ }
        subst hidx
        exact streamInv_step_k2_seg hB hswizRank hposL hdvd hinv atPC code
          (step.segment atPC code owner access success) success
      · by_cases hc : ∃ p < gridSize, a = gridAgent rank p
        · obtain ⟨p, hp, rfl⟩ := hc
          exact streamInv_step_cons_seg hB hvalid hswizRank hposL hdvd hpow2 hHist hScatter hSwiz
            host hgrid hgather hinv hp atPC code (step.segment atPC code owner access success) success
        · exfalso
          push Not at ha1 ha2 hc
          rw [hinv.pcInv.pc_other a ha1.1 ha1.2 ha2.1 ha2.2 hc] at atPC
          cases atPC
  | @fire a h t k m' vs atPC owned events =>
    exact streamInv_step_fire hB hinv atPC events (step.fire atPC owned events)
  | deliver outstanding =>
    rw [hinv.pcInv.pending_nil] at outstanding
    simp at outstanding

/-- Run-level invariant preservation of `StreamInvAt` on EVERY reachable configuration. -/
theorem streamInv_run
    {cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      rank symm reach w σ₀ schedHist schedScatter schedSwiz x r sched f}
    (hB : B.Valid)
    (hvalid : ValidTopkIds cfg (topkOf cfg B rank σ₀))
    (hswizRank : swizRank < cfg.tpSize)
    (hposL : 0 < localTpSize) (hdvd : localTpSize ∣ cfg.tpSize)
    (hpow2 : ntilesPad cfg (topkOf cfg B rank σ₀) ≤ ntilesNextPow2)
    (hHist : IsAtomicSchedule cfg.M schedHist) (hScatter : IsAtomicSchedule cfg.M schedScatter)
    (hSwiz : IsAtomicSchedule (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀)
        (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1) schedSwiz)
    (hzero1 : (σ₀.cell (streamWord1 B rank)).readAs .nat = some 0)
    (hzero2 : (σ₀.cell (streamWord2 B rank)).readAs .nat = some 0)
    (host : HostLaunch (cfg.toShape K bk posBk) BN G N scm scn)
    (hgrid : ∀ p < cfg.numBlockM * ((N + BN - 1) / BN),
      (σ₀.view (gridAgent rank p)).numPids 0 = cfg.numBlockM * ((N + BN - 1) / BN))
    (hgather : Gathered (cfg.toShape K bk posBk) x r (bufOf (σ₀.view (gridAgent rank 0)) B.a sam sak))
    (hrun : Run (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w)
      ((routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
        rank symm reach w).initial σ₀) sched f) :
    ∃ st hi, StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r f st hi := by
  suffices ∀ {s f sched}, Run (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w) s sched f →
      (∃ st hi, StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
        schedHist schedScatter schedSwiz x r s st hi) →
      ∃ st hi, StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
        schedHist schedScatter schedSwiz x r f st hi from
    this hrun ⟨_, _, streamInv_init cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀ schedHist schedScatter schedSwiz x r hzero1 hzero2⟩
  intro s f sched hrun
  induction hrun with
  | nil => exact id
  | cons hstep _ ih =>
    rintro ⟨st, hi, hinv⟩
    exact ih (streamInv_step hB hvalid hswizRank hposL hdvd hpow2 hHist hScatter hSwiz host hgrid hgather hinv hstep)

/-! ## Section 3: RoundEdge, B3(b) `sourceCompletion`, `DRF`, `¬ Fault`, `ImplementsAll`, `Completes` -/

/-- Pure list-counting helper: if `idx < h.length` is the unique index in `h` whose event
satisfies `pred`, then `((h.take n).filterMap Occurrence.event?).countP pred` is `1` iff
`idx < n` and `0` otherwise. -/
theorem countP_filterMap_eq_one_of_unique (h : History) (pred : Agent × Event → Bool)
    (idx n : Nat) (_hidx : idx < h.length) (hn : n ≤ h.length)
    (huniq : ∀ k < h.length, ∀ oc, h[k]? = some oc →
      ((∃ ae, oc.event? = some ae ∧ pred ae = Bool.true) ↔ k = idx)) :
    ((h.take n).filterMap Occurrence.event?).countP pred = if idx < n then 1 else 0 := by
  induction n with
  | zero => simp
  | succ m ih =>
    have hm : m < h.length := by omega
    have hget : h[m]? = some (h[m]'hm) := List.getElem?_eq_getElem hm
    rw [List.take_add_one, hget, Option.toList_some, List.filterMap_append, List.countP_append,
      ih (by omega)]
    have hsingle : (([h[m]'hm]).filterMap Occurrence.event?).countP pred = if m = idx then 1 else 0 := by
      cases hev : (h[m]'hm).event? with
      | none =>
        simp only [List.filterMap_cons, hev, List.filterMap_nil, List.countP_nil]
        split_ifs with heq
        · exfalso
          obtain ⟨ae, hae, _⟩ := (huniq m hm (h[m]'hm) hget).mpr heq
          rw [hev] at hae; cases hae
        · rfl
      | some ae =>
        simp only [List.filterMap_cons, hev, List.filterMap_nil, List.countP_cons,
          List.countP_nil, Nat.zero_add]
        by_cases hp : pred ae = Bool.true
        · have heq : m = idx := (huniq m hm (h[m]'hm) hget).mp ⟨ae, hev, hp⟩
          simp [hp, heq]
        · have hne : m ≠ idx := by
            intro heq
            obtain ⟨ae', hae', hp'⟩ := (huniq m hm (h[m]'hm) hget).mpr heq
            rw [hev] at hae'; cases hae'; exact hp hp'
          have hpf : pred ae = Bool.false := by cases h' : pred ae <;> simp_all
          simp [hpf, hne]
    rw [hsingle]
    split_ifs <;> omega

/-- `RoundEdge` on any of K1's four intra-CTA `__syncthreads()` barriers (`.phase k1Cta b`, `b < 4`). -/
theorem roundEdge_k1
    {cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      rank symm reach w σ₀ schedHist schedScatter schedSwiz x r f st hi}
    (hinv : StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r f st hi)
    (b : Fin 4) (i j : Fin 2) (hwait : 4 * b.val + 4 ≤ st.s1 j) (p : Addr) :
    HB (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w) f.history p (hi.k1Arr i b) (hi.k1Wait j b) := by
  let gridSize := cfg.numBlockM * ((N + BN - 1) / BN)
  let l := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val) rank symm reach w
  have harr_all : ∀ q : Fin 2, 4 * b.val + 2 ≤ st.s1 q := hinv.pcInv.k1_bar_order j b hwait
  obtain ⟨hi_lt, hi_get⟩ := hinv.k1Arr_at i b (harr_all i)
  obtain ⟨hj_lt, hj_get, hord⟩ := hinv.k1Wait_at j b hwait
  have hij : hi.k1Arr i b < hi.k1Wait j b := hord i
  refine Relation.TransGen.single ⟨_, _, hi_get, hj_get, hij, Or.inr (Or.inl ?_)⟩
  refine ⟨.phase (k1Cta rank gridSize) b.val, k1Thread rank gridSize i, k1Thread rank gridSize j,
    .atomic .cta .release, .atomic .cta .acquire, k1Roster rank gridSize, 1,
    trivial, ?_, k1Roster_nodup rank gridSize, ?_, ?_, rfl, Nat.one_pos, hij, ?_, ?_, ?_, ?_, ?_⟩
  · simp [l, routingConsumerLaunch, streamRoster, gridSize]
  · rcases Fin.eq_zero_or_eq_succ i with rfl | ⟨q, rfl⟩
    · simp [k1Roster]
    · obtain rfl : q = 0 := Subsingleton.elim q 0; simp [k1Roster]
  · rcases Fin.eq_zero_or_eq_succ j with rfl | ⟨q, rfl⟩
    · simp [k1Roster]
    · obtain rfl : q = 0 := Subsingleton.elim q 0; simp [k1Roster]
  · simp [hi_get, Occurrence.event?, barArrive, gridSize]
  · simp [hj_get, Occurrence.event?, barWait, k1Roster, gridSize]
  · intro oc hoc ae hae bp hbp hbc
    exact hinv.k1BarBumps b oc (List.mem_of_mem_take hoc) ae hae bp hbp hbc
  · have hcount : ∀ (q : Fin 2) (n : Nat), n ≤ f.history.length →
        ((f.history.take n).filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = k1Thread rank gridSize q ∧
            ae.2.bump? = some ⟨.phase (k1Cta rank gridSize) b.val, .add, 1, .atomic .cta .release⟩)) =
          if hi.k1Arr q b < n then 1 else 0 := by
      intro q n hn
      obtain ⟨hq_lt, hq_get⟩ := hinv.k1Arr_at q b (harr_all q)
      refine countP_filterMap_eq_one_of_unique f.history _ (hi.k1Arr q b) n hq_lt hn ?_
      intro k hk oc hget
      constructor
      · rintro ⟨ae, hae, hpred⟩
        simp only [decide_eq_true_eq] at hpred
        obtain ⟨h1, h2⟩ := hpred
        have hbp : (⟨.phase (k1Cta rank gridSize) b.val, .add, 1, .atomic .cta .release⟩ : Bump) ∈ ae.2.bump? := h2
        have hkb := hinv.k1BarBumps b oc (List.mem_of_getElem? hget) ae hae _ hbp rfl
        have hev : oc.event? = some (k1Thread rank gridSize q,
            (barArrive (k1Thread rank gridSize q) (k1Cta rank gridSize) b.val).event) := by
          rw [hae]; congr 1; exact Prod.ext h1 (by simpa [barArrive, gridSize] using hkb.2)
        exact (hinv.k1Arr_uniq q b k oc hk hget hev).2
      · rintro rfl
        rw [hq_get] at hget; cases hget
        refine ⟨(k1Thread rank gridSize q, (barArrive (k1Thread rank gridSize q) (k1Cta rank gridSize) b.val).event),
          by simp [Occurrence.event?, barArrive, gridSize], by simp [barArrive, Event.bump?]⟩
    refine ⟨?_, ?_⟩
    · dsimp only; rw [hcount i (hi.k1Arr i b + 1) (by omega), if_pos (Nat.lt_succ_self _)]
    · intro who hwho
      simp only [k1Roster, List.mem_cons, List.not_mem_nil, or_false] at hwho
      rcases hwho with rfl | rfl
      · dsimp only; rw [hcount 0 (hi.k1Wait j b) (by omega), if_pos (hord 0)]
      · dsimp only; rw [hcount 1 (hi.k1Wait j b) (by omega), if_pos (hord 1)]
  · simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, k1Thread, Agent.cta?]

/-- `RoundEdge` on any of K2's four intra-CTA `__syncthreads()` barriers (`.phase k2Cta b`, `b < 4`). -/
theorem roundEdge_k2
    {cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      rank symm reach w σ₀ schedHist schedScatter schedSwiz x r f st hi}
    (hinv : StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r f st hi)
    (b : Fin 4) (i j : Fin 2) (hwait : 4 * b.val + 6 ≤ st.s2 j) (p : Addr) :
    HB (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w) f.history p (hi.k2Arr i b) (hi.k2Wait j b) := by
  let gridSize := cfg.numBlockM * ((N + BN - 1) / BN)
  let l := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val) rank symm reach w
  have harr_all : ∀ q : Fin 2, 4 * b.val + 4 ≤ st.s2 q := hinv.pcInv.k2_bar_order j b hwait
  obtain ⟨hi_lt, hi_get⟩ := hinv.k2Arr_at i b (harr_all i)
  obtain ⟨hj_lt, hj_get, hord⟩ := hinv.k2Wait_at j b hwait
  have hij : hi.k2Arr i b < hi.k2Wait j b := hord i
  refine Relation.TransGen.single ⟨_, _, hi_get, hj_get, hij, Or.inr (Or.inl ?_)⟩
  refine ⟨.phase (k2Cta rank gridSize) b.val, k2Thread rank gridSize i, k2Thread rank gridSize j,
    .atomic .cta .release, .atomic .cta .acquire, k2Roster rank gridSize, 1,
    trivial, ?_, k2Roster_nodup rank gridSize, ?_, ?_, rfl, Nat.one_pos, hij, ?_, ?_, ?_, ?_, ?_⟩
  · simp [l, routingConsumerLaunch, streamRoster, k1Cta, k2Cta, gridSize]
  · rcases Fin.eq_zero_or_eq_succ i with rfl | ⟨q, rfl⟩
    · simp [k2Roster]
    · obtain rfl : q = 0 := Subsingleton.elim q 0; simp [k2Roster]
  · rcases Fin.eq_zero_or_eq_succ j with rfl | ⟨q, rfl⟩
    · simp [k2Roster]
    · obtain rfl : q = 0 := Subsingleton.elim q 0; simp [k2Roster]
  · simp [hi_get, Occurrence.event?, barArrive, gridSize]
  · simp [hj_get, Occurrence.event?, barWait, k2Roster, gridSize]
  · intro oc hoc ae hae bp hbp hbc
    exact hinv.k2BarBumps b oc (List.mem_of_mem_take hoc) ae hae bp hbp hbc
  · have hcount : ∀ (q : Fin 2) (n : Nat), n ≤ f.history.length →
        ((f.history.take n).filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = k2Thread rank gridSize q ∧
            ae.2.bump? = some ⟨.phase (k2Cta rank gridSize) b.val, .add, 1, .atomic .cta .release⟩)) =
          if hi.k2Arr q b < n then 1 else 0 := by
      intro q n hn
      obtain ⟨hq_lt, hq_get⟩ := hinv.k2Arr_at q b (harr_all q)
      refine countP_filterMap_eq_one_of_unique f.history _ (hi.k2Arr q b) n hq_lt hn ?_
      intro k hk oc hget
      constructor
      · rintro ⟨ae, hae, hpred⟩
        simp only [decide_eq_true_eq] at hpred
        obtain ⟨h1, h2⟩ := hpred
        have hbp : (⟨.phase (k2Cta rank gridSize) b.val, .add, 1, .atomic .cta .release⟩ : Bump) ∈ ae.2.bump? := h2
        have hkb := hinv.k2BarBumps b oc (List.mem_of_getElem? hget) ae hae _ hbp rfl
        have hev : oc.event? = some (k2Thread rank gridSize q,
            (barArrive (k2Thread rank gridSize q) (k2Cta rank gridSize) b.val).event) := by
          rw [hae]; congr 1; exact Prod.ext h1 (by simpa [barArrive, gridSize] using hkb.2)
        exact (hinv.k2Arr_uniq q b k oc hk hget hev).2
      · rintro rfl
        rw [hq_get] at hget; cases hget
        refine ⟨(k2Thread rank gridSize q, (barArrive (k2Thread rank gridSize q) (k2Cta rank gridSize) b.val).event),
          by simp [Occurrence.event?, barArrive, gridSize], by simp [barArrive, Event.bump?]⟩
    refine ⟨?_, ?_⟩
    · dsimp only; rw [hcount i (hi.k2Arr i b + 1) (by omega), if_pos (Nat.lt_succ_self _)]
    · intro who hwho
      simp only [k2Roster, List.mem_cons, List.not_mem_nil, or_false] at hwho
      rcases hwho with rfl | rfl
      · dsimp only; rw [hcount 0 (hi.k2Wait j b) (by omega), if_pos (hord 0)]
      · dsimp only; rw [hcount 1 (hi.k2Wait j b) (by omega), if_pos (hord 1)]
  · simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, k2Thread, Agent.cta?]

/-- Single-step cross-phase `HB` inside K1 via `PO → RoundEdge → PO`. -/
theorem hb_k1_seg_step
    {cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      rank symm reach w σ₀ schedHist schedScatter schedSwiz x r f st hi}
    (hinv : StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r f st hi)
    (b : Fin 4) (hnext : 4 * b.val + 5 ≤ st.s1 (phaseThread (b.val + 1))) (p : Addr) :
    HB (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w) f.history p (hi.k1Seg ⟨b.val, by omega⟩) (hi.k1Seg ⟨b.val + 1, by omega⟩) := by
  have hwait : 4 * b.val + 4 ≤ st.s1 (phaseThread (b.val + 1)) := by omega
  have harr : 4 * b.val + 2 ≤ st.s1 (phaseThread b.val) :=
    hinv.pcInv.k1_bar_order (phaseThread (b.val + 1)) b hwait (phaseThread b.val)
  let l := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val) rank symm reach w
  obtain ⟨_, R1, W1, hget1⟩ := hinv.k1Seg_at ⟨b.val, by omega⟩ (by dsimp only; omega)
  obtain ⟨_, hgetA⟩ := hinv.k1Arr_at (phaseThread b.val) b harr
  obtain ⟨_, hgetW, _⟩ := hinv.k1Wait_at (phaseThread (b.val + 1)) b hwait
  obtain ⟨_, R2, W2, hget2⟩ := hinv.k1Seg_at ⟨b.val + 1, by omega⟩ (by dsimp only; omega)
  have hpo1 : HB l f.history p (hi.k1Seg ⟨b.val, by omega⟩) (hi.k1Arr (phaseThread b.val) b) :=
    Relation.TransGen.single ⟨_, _, hget1, hgetA, hinv.k1_seg_lt_arr b harr,
      Or.inl ⟨k1Thread rank _ (phaseThread b.val), rfl, rfl⟩⟩
  have hbar : HB l f.history p _ _ := roundEdge_k1 hinv b (phaseThread b.val) (phaseThread (b.val + 1)) hwait p
  have hpo2 : HB l f.history p (hi.k1Wait (phaseThread (b.val + 1)) b) (hi.k1Seg ⟨b.val + 1, by omega⟩) :=
    Relation.TransGen.single ⟨_, _, hgetW, hget2, hinv.k1_wait_lt_seg b hnext,
      Or.inl ⟨k1Thread rank _ (phaseThread (b.val + 1)), rfl, rfl⟩⟩
  exact (hpo1.trans hbar).trans hpo2

/-- Multi-step monotonicity of K1 phases: `ph₁ < ph₂` implies `HB` from `k1Seg ph₁` to `k1Seg ph₂`. -/
theorem hb_k1_seg_mono
    {cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      rank symm reach w σ₀ schedHist schedScatter schedSwiz x r f st hi}
    (hinv : StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r f st hi)
    {ph₁ ph₂ : Fin 5} (hlt : ph₁.val < ph₂.val)
    (hdone : 4 * ph₂.val + 1 ≤ st.s1 (phaseThread ph₂.val)) (p : Addr) :
    HB (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w) f.history p (hi.k1Seg ph₁) (hi.k1Seg ph₂) := by
  let l := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val) rank symm reach w
  have hrec : ∀ d (k : Nat) (hk : k + d < 5),
      4 * (k + d) + 1 ≤ st.s1 (phaseThread (k + d)) →
      d > 0 →
      HB l f.history p (hi.k1Seg ⟨k, by omega⟩) (hi.k1Seg ⟨k + d, hk⟩) := by
    intro d
    induction d with
    | zero => intro _ _ _ h0; omega
    | succ d ih =>
      intro k hk hst _
      have hb : 4 * (k + d) + 5 ≤ st.s1 (phaseThread ((k + d) + 1)) := by
        simpa [Nat.add_assoc, Nat.mul_add] using hst
      have hstep := hb_k1_seg_step hinv ⟨k + d, by omega⟩ hb p
      cases d with
      | zero => simpa using hstep
      | succ d' =>
        have hprev_st : 4 * (k + (d' + 1)) + 1 ≤ st.s1 (phaseThread (k + (d' + 1))) := by
          have := hinv.pcInv.k1_bar_order (phaseThread ((k + (d' + 1)) + 1)) ⟨k + (d' + 1), by omega⟩
            (by show 4 * (k + (d' + 1)) + 4 ≤ _; omega) (phaseThread (k + (d' + 1)))
          dsimp only at this; omega
        exact (ih k (by omega) hprev_st (Nat.succ_pos _)).trans (by simpa [Nat.add_assoc] using hstep)
  have hd : ph₂.val - ph₁.val > 0 := by omega
  have heq : ph₁.val + (ph₂.val - ph₁.val) = ph₂.val := by omega
  have h := hrec (ph₂.val - ph₁.val) ph₁.val (by omega) (by rw [heq]; exact hdone) hd
  simpa [Fin.eta, heq] using h

/-- Single-step cross-phase `HB` inside K2 via `PO → RoundEdge → PO`. -/
theorem hb_k2_seg_step
    {cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      rank symm reach w σ₀ schedHist schedScatter schedSwiz x r f st hi}
    (hinv : StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r f st hi)
    (b : Fin 4) (hnext : 4 * b.val + 7 ≤ st.s2 (phaseThread (b.val + 1))) (p : Addr) :
    HB (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w) f.history p (hi.k2Seg ⟨b.val, by omega⟩) (hi.k2Seg ⟨b.val + 1, by omega⟩) := by
  have hwait : 4 * b.val + 6 ≤ st.s2 (phaseThread (b.val + 1)) := by omega
  have harr : 4 * b.val + 4 ≤ st.s2 (phaseThread b.val) :=
    hinv.pcInv.k2_bar_order (phaseThread (b.val + 1)) b hwait (phaseThread b.val)
  let l := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val) rank symm reach w
  obtain ⟨_, R1, W1, hget1⟩ := hinv.k2Seg_at ⟨b.val, by omega⟩ (by dsimp only; omega)
  obtain ⟨_, hgetA⟩ := hinv.k2Arr_at (phaseThread b.val) b harr
  obtain ⟨_, hgetW, _⟩ := hinv.k2Wait_at (phaseThread (b.val + 1)) b hwait
  obtain ⟨_, R2, W2, hget2⟩ := hinv.k2Seg_at ⟨b.val + 1, by omega⟩ (by dsimp only; omega)
  have hpo1 : HB l f.history p (hi.k2Seg ⟨b.val, by omega⟩) (hi.k2Arr (phaseThread b.val) b) :=
    Relation.TransGen.single ⟨_, _, hget1, hgetA, hinv.k2_seg_lt_arr b harr,
      Or.inl ⟨k2Thread rank _ (phaseThread b.val), rfl, rfl⟩⟩
  have hbar : HB l f.history p _ _ := roundEdge_k2 hinv b (phaseThread b.val) (phaseThread (b.val + 1)) hwait p
  have hpo2 : HB l f.history p (hi.k2Wait (phaseThread (b.val + 1)) b) (hi.k2Seg ⟨b.val + 1, by omega⟩) :=
    Relation.TransGen.single ⟨_, _, hgetW, hget2, hinv.k2_wait_lt_seg b hnext,
      Or.inl ⟨k2Thread rank _ (phaseThread (b.val + 1)), rfl, rfl⟩⟩
  exact (hpo1.trans hbar).trans hpo2

/-- Multi-step monotonicity of K2 phases: `ph₁ < ph₂` implies `HB` from `k2Seg ph₁` to `k2Seg ph₂`. -/
theorem hb_k2_seg_mono
    {cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      rank symm reach w σ₀ schedHist schedScatter schedSwiz x r f st hi}
    (hinv : StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r f st hi)
    {ph₁ ph₂ : Fin 5} (hlt : ph₁.val < ph₂.val)
    (hdone : 4 * ph₂.val + 3 ≤ st.s2 (phaseThread ph₂.val)) (p : Addr) :
    HB (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w) f.history p (hi.k2Seg ph₁) (hi.k2Seg ph₂) := by
  let l := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val) rank symm reach w
  have hrec : ∀ d (k : Nat) (hk : k + d < 5),
      4 * (k + d) + 3 ≤ st.s2 (phaseThread (k + d)) →
      d > 0 →
      HB l f.history p (hi.k2Seg ⟨k, by omega⟩) (hi.k2Seg ⟨k + d, hk⟩) := by
    intro d
    induction d with
    | zero => intro _ _ _ h0; omega
    | succ d ih =>
      intro k hk hst _
      have hb : 4 * (k + d) + 7 ≤ st.s2 (phaseThread ((k + d) + 1)) := by
        simpa [Nat.add_assoc, Nat.mul_add] using hst
      have hstep := hb_k2_seg_step hinv ⟨k + d, by omega⟩ hb p
      cases d with
      | zero => simpa using hstep
      | succ d' =>
        have hprev_st : 4 * (k + (d' + 1)) + 3 ≤ st.s2 (phaseThread (k + (d' + 1))) := by
          have := hinv.pcInv.k2_bar_order (phaseThread ((k + (d' + 1)) + 1)) ⟨k + (d' + 1), by omega⟩
            (by show 4 * (k + (d' + 1)) + 6 ≤ _; omega) (phaseThread (k + (d' + 1)))
          dsimp only at this; omega
        exact (ih k (by omega) hprev_st (Nat.succ_pos _)).trans (by simpa [Nat.add_assoc] using hstep)
  have hd : ph₂.val - ph₁.val > 0 := by omega
  have heq : ph₁.val + (ph₂.val - ph₁.val) = ph₂.val := by omega
  have h := hrec (ph₂.val - ph₁.val) ph₁.val (by omega) (by rw [heq]; exact hdone) hd
  simpa [Fin.eta, heq] using h

/-- Inter-kernel B3(b) happens-before edge from K1's final phase (`k1Seg 4`) to K2's entry acquire
(`k2Acq 0`), consuming `Assumption.same_rank_current_stream_order` via
`CurrentStreamOrder.sourceCompletion` (ZERO new `CountingEdge`s). -/
theorem hb_k1_to_k2
    {cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      rank symm reach w σ₀ schedHist schedScatter schedSwiz x r sched f st hi streamId}
    (hzero1 : (σ₀.cell (streamWord1 B rank)).readAs .nat = some 0)
    (hrun : Run (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w)
      ((routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
        rank symm reach w).initial σ₀) sched f)
    (hinv : StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r f st hi)
    (order12 : Assumption.same_rank_current_stream_order
      (use12 rank (cfg.numBlockM * ((N + BN - 1) / BN)) streamId 0))
    (hk2 : 2 ≤ st.s2 0) (p : Addr) :
    HB (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w) f.history p (hi.k1Seg ⟨4, by decide⟩) (hi.k2Acq 0) := by
  let gridSize := cfg.numBlockM * ((N + BN - 1) / BN)
  let l := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val) rank symm reach w
  let u := use12 rank gridSize streamId 0
  let bk1 := book1 B rank gridSize
  have hk1_done : ∀ j : Fin 2, 18 ≤ st.s1 j := hinv.k2_after_k1 0 hk2
  obtain ⟨_, hwait, hrel_lt⟩ := hinv.k2Acq_at 0 hk2
  obtain ⟨_, R5, W5, hseg5⟩ := hinv.k1Seg_at ⟨4, by decide⟩ (by have := hk1_done 0; simp [phaseThread]; omega)
  obtain ⟨_, hbar3, _⟩ := hinv.k1Wait_at 1 ⟨3, by decide⟩ (by have := hk1_done 1; omega)
  let g : CurrentStreamOrder.GuardedHistory l u bk1 (bk1.plan u) f (hi.k2Acq 0) := {
    source := .pinned order12 (book1_valid B rank gridSize streamId 0)
    initial := σ₀
    schedule := sched
    run := hrun
    initialZero := hzero1
    completionAt := fun a => if a = k1Thread rank gridSize 0 then hi.k1Seg ⟨4, by decide⟩ else hi.k1Wait 1 ⟨3, by decide⟩
    releaseAt := fun a => if a = k1Thread rank gridSize 0 then hi.k1Rel 0 else hi.k1Rel 1
    beforeRelease := by
      intro entry hent
      simp only [CurrentStreamOrder.Bookkeeping.plan, bk1, book1, k1Roster, List.map_cons, List.map_nil,
        List.mem_cons, List.not_mem_nil, or_false] at hent
      rcases hent with rfl | rfl
      · simp only [↓reduceIte]; exact hinv.k1_seg5_lt_rel0 (hk1_done 0)
      · simp only [(k1Thread_0_ne_1 rank gridSize).symm, ↓reduceIte]; exact hinv.k1_wait3_lt_rel1 (hk1_done 1)
    atCompletion := by
      intro entry hent
      simp only [CurrentStreamOrder.Bookkeeping.plan, bk1, book1, k1Roster, List.map_cons, List.map_nil,
        List.mem_cons, List.not_mem_nil, or_false] at hent
      rcases hent with rfl | rfl
      · simp only [↓reduceIte]; exact ⟨_, hseg5, rfl⟩
      · simp only [(k1Thread_0_ne_1 rank gridSize).symm, ↓reduceIte]; exact ⟨_, hbar3, rfl⟩
    beforeWait := by
      intro entry hent
      simp only [CurrentStreamOrder.Bookkeeping.plan, bk1, book1, k1Roster, List.map_cons, List.map_nil,
        List.mem_cons, List.not_mem_nil, or_false] at hent
      rcases hent with rfl | rfl
      · simp only [↓reduceIte]; exact hrel_lt 0
      · simp only [(k1Thread_0_ne_1 rank gridSize).symm, ↓reduceIte]; exact hrel_lt 1
    atRelease := by
      intro entry hent
      simp only [CurrentStreamOrder.Bookkeeping.plan, bk1, book1, k1Roster, List.map_cons, List.map_nil,
        List.mem_cons, List.not_mem_nil, or_false] at hent
      rcases hent with rfl | rfl
      · simp only [↓reduceIte]; exact (hinv.k1Rel_at 0 (hk1_done 0)).2
      · simp only [(k1Thread_0_ne_1 rank gridSize).symm, ↓reduceIte]; exact (hinv.k1Rel_at 1 (hk1_done 1)).2
    atWait := hwait
  }
  have hsc := CurrentStreamOrder.sourceCompletion u bk1 (bk1.plan u) g
    (fun oc hoc => hinv.onlyAdds1 oc (List.mem_of_mem_take hoc))
    p (k1Thread rank gridSize 0) (by simp [bk1, book1, k1Roster])
  simpa [g] using hsc

/-- Inter-kernel B3(b) happens-before edge from K2's final phase (`k2Seg 4`) to consumer CTA `q`'s
entry acquire (`consAcq q`), consuming `Assumption.same_rank_current_stream_order` via
`CurrentStreamOrder.sourceCompletion` (ZERO new `CountingEdge`s). -/
theorem hb_k2_to_cons
    {cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      rank symm reach w σ₀ schedHist schedScatter schedSwiz x r sched f st hi streamId}
    (hzero2 : (σ₀.cell (streamWord2 B rank)).readAs .nat = some 0)
    (hrun : Run (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w)
      ((routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
        rank symm reach w).initial σ₀) sched f)
    (hinv : StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r f st hi)
    {q : Nat} (hq : q < cfg.numBlockM * ((N + BN - 1) / BN))
    (order23 : Assumption.same_rank_current_stream_order
      (use23 rank (cfg.numBlockM * ((N + BN - 1) / BN)) streamId q))
    (hcons : 2 ≤ st.sc q hq) (p : Addr) :
    HB (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w) f.history p (hi.k2Seg ⟨4, by decide⟩) (hi.consAcq q hq) := by
  let gridSize := cfg.numBlockM * ((N + BN - 1) / BN)
  let l := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val) rank symm reach w
  let u := use23 rank gridSize streamId q
  let bk2 := book2 B rank gridSize
  have hk2_done : ∀ j : Fin 2, 20 ≤ st.s2 j := hinv.cons_after_k2 q hq hcons
  obtain ⟨_, hwait, hrel_lt⟩ := hinv.consAcq_at q hq hcons
  obtain ⟨_, R5, W5, hseg5⟩ := hinv.k2Seg_at ⟨4, by decide⟩ (by have := hk2_done 0; simp [phaseThread]; omega)
  obtain ⟨_, hbar3, _⟩ := hinv.k2Wait_at 1 ⟨3, by decide⟩ (by have := hk2_done 1; omega)
  let g : CurrentStreamOrder.GuardedHistory l u bk2 (bk2.plan u) f (hi.consAcq q hq) := {
    source := .pinned order23 (book2_valid B rank gridSize streamId q)
    initial := σ₀
    schedule := sched
    run := hrun
    initialZero := hzero2
    completionAt := fun a => if a = k2Thread rank gridSize 0 then hi.k2Seg ⟨4, by decide⟩ else hi.k2Wait 1 ⟨3, by decide⟩
    releaseAt := fun a => if a = k2Thread rank gridSize 0 then hi.k2Rel 0 else hi.k2Rel 1
    beforeRelease := by
      intro entry hent
      simp only [CurrentStreamOrder.Bookkeeping.plan, bk2, book2, k2Roster, List.map_cons, List.map_nil,
        List.mem_cons, List.not_mem_nil, or_false] at hent
      rcases hent with rfl | rfl
      · simp only [↓reduceIte]; exact hinv.k2_seg5_lt_rel0 (hk2_done 0)
      · simp only [(k2Thread_0_ne_1 rank gridSize).symm, ↓reduceIte]; exact hinv.k2_wait3_lt_rel1 (hk2_done 1)
    atCompletion := by
      intro entry hent
      simp only [CurrentStreamOrder.Bookkeeping.plan, bk2, book2, k2Roster, List.map_cons, List.map_nil,
        List.mem_cons, List.not_mem_nil, or_false] at hent
      rcases hent with rfl | rfl
      · simp only [↓reduceIte]; exact ⟨_, hseg5, rfl⟩
      · simp only [(k2Thread_0_ne_1 rank gridSize).symm, ↓reduceIte]; exact ⟨_, hbar3, rfl⟩
    beforeWait := by
      intro entry hent
      simp only [CurrentStreamOrder.Bookkeeping.plan, bk2, book2, k2Roster, List.map_cons, List.map_nil,
        List.mem_cons, List.not_mem_nil, or_false] at hent
      rcases hent with rfl | rfl
      · simp only [↓reduceIte]; exact hrel_lt 0
      · simp only [(k2Thread_0_ne_1 rank gridSize).symm, ↓reduceIte]; exact hrel_lt 1
    atRelease := by
      intro entry hent
      simp only [CurrentStreamOrder.Bookkeeping.plan, bk2, book2, k2Roster, List.map_cons, List.map_nil,
        List.mem_cons, List.not_mem_nil, or_false] at hent
      rcases hent with rfl | rfl
      · simp only [↓reduceIte]; exact (hinv.k2Rel_at 0 (hk2_done 0)).2
      · simp only [(k2Thread_0_ne_1 rank gridSize).symm, ↓reduceIte]; exact (hinv.k2Rel_at 1 (hk2_done 1)).2
    atWait := hwait
  }
  have hsc := CurrentStreamOrder.sourceCompletion u bk2 (bk2.plan u) g
    (fun oc hoc => hinv.onlyAdds2 oc (List.mem_of_mem_take hoc))
    p (k2Thread rank gridSize 0) (by simp [bk2, book2, k2Roster])
  simpa [g] using hsc

/-- Helper: `HB` from any K1 phase `ph₁ : Fin 5` to any K2 phase `ph₂ : Fin 5`. -/
theorem hb_k1_seg_to_k2_seg
    {cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      rank symm reach w σ₀ schedHist schedScatter schedSwiz x r sched f st hi streamId}
    (hzero1 : (σ₀.cell (streamWord1 B rank)).readAs .nat = some 0)
    (hrun : Run (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w)
      ((routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
        rank symm reach w).initial σ₀) sched f)
    (hinv : StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r f st hi)
    (order12 : Assumption.same_rank_current_stream_order
      (use12 rank (cfg.numBlockM * ((N + BN - 1) / BN)) streamId 0))
    (ph₁ ph₂ : Fin 5) (hdone₂ : 4 * ph₂.val + 3 ≤ st.s2 (phaseThread ph₂.val)) (p : Addr) :
    HB (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w) f.history p (hi.k1Seg ph₁) (hi.k2Seg ph₂) := by
  have hs2_0_ge3 : 3 ≤ st.s2 0 := by
    by_cases h0 : ph₂.val = 0
    · rw [h0] at hdone₂; simp [phaseThread] at hdone₂; exact hdone₂
    · have hb0 := hinv.pcInv.k2_bar_order (phaseThread ph₂.val) ⟨0, by decide⟩
        (by show 4 * 0 + 6 ≤ _; omega) 0
      dsimp only at hb0; omega
  have hk1_done0 : 18 ≤ st.s1 0 := hinv.k2_after_k1 0 (by omega) 0
  let l := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val) rank symm reach w
  have hmid : HB l f.history p _ _ := hb_k1_to_k2 hzero1 hrun hinv order12 (by omega) p
  obtain ⟨_, hgetA, _⟩ := hinv.k2Acq_at 0 (by omega)
  obtain ⟨_, R0, W0, hgetS0⟩ := hinv.k2Seg_at ⟨0, by decide⟩ (by simp [phaseThread]; omega)
  have hpo0 : HB l f.history p (hi.k2Acq 0) (hi.k2Seg ⟨0, by decide⟩) :=
    Relation.TransGen.single ⟨_, _, hgetA, hgetS0, hinv.k2_acq0_lt_seg0 hs2_0_ge3,
      Or.inl ⟨k2Thread rank _ 0, rfl, rfl⟩⟩
  have hleft : hi.k1Seg ph₁ = hi.k1Seg ⟨4, by decide⟩ ∨ HB l f.history p (hi.k1Seg ph₁) (hi.k1Seg ⟨4, by decide⟩) := by
    by_cases h4 : ph₁.val = 4
    · left; congr 1; exact Fin.ext h4
    · right; exact hb_k1_seg_mono hinv (by have := ph₁.isLt; show ph₁.val < 4; omega) (by simp [phaseThread]; omega) p
  have hright : hi.k2Seg ⟨0, by decide⟩ = hi.k2Seg ph₂ ∨ HB l f.history p (hi.k2Seg ⟨0, by decide⟩) (hi.k2Seg ph₂) := by
    by_cases h0 : ph₂.val = 0
    · left; congr 1; exact Fin.ext h0.symm
    · right; exact hb_k2_seg_mono hinv (by show 0 < ph₂.val; omega) hdone₂ p
  have h4_to_ph2 : HB l f.history p (hi.k1Seg ⟨4, by decide⟩) (hi.k2Seg ph₂) := by
    rcases hright with heq | hr
    · rw [← heq]; exact hmid.trans hpo0
    · exact (hmid.trans hpo0).trans hr
  rcases hleft with heq | hl
  · rw [heq]; exact h4_to_ph2
  · exact hl.trans h4_to_ph2

/-- Helper: `HB` from any K2 phase `ph : Fin 5` to any consumer CTA `q`'s execution segment `consSeg q`. -/
theorem hb_k2_seg_to_cons_seg
    {cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      rank symm reach w σ₀ schedHist schedScatter schedSwiz x r sched f st hi streamId}
    (hzero2 : (σ₀.cell (streamWord2 B rank)).readAs .nat = some 0)
    (hrun : Run (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w)
      ((routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
        rank symm reach w).initial σ₀) sched f)
    (hinv : StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r f st hi)
    {q : Nat} (hq : q < cfg.numBlockM * ((N + BN - 1) / BN))
    (order23 : Assumption.same_rank_current_stream_order
      (use23 rank (cfg.numBlockM * ((N + BN - 1) / BN)) streamId q))
    (ph : Fin 5) (hdone : 3 ≤ st.sc q hq) (p : Addr) :
    HB (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w) f.history p (hi.k2Seg ph) (hi.consSeg q hq) := by
  have hk2_done0 : 20 ≤ st.s2 0 := hinv.cons_after_k2 q hq (by omega) 0
  let l := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val) rank symm reach w
  have hmid : HB l f.history p _ _ := hb_k2_to_cons hzero2 hrun hinv hq order23 (by omega) p
  obtain ⟨_, hgetA, _⟩ := hinv.consAcq_at q hq (by omega)
  obtain ⟨_, R, W, hgetS⟩ := hinv.consSeg_at q hq hdone
  have hpo : HB l f.history p (hi.consAcq q hq) (hi.consSeg q hq) :=
    Relation.TransGen.single ⟨_, _, hgetA, hgetS, hinv.cons_acq_lt_seg q hq hdone,
      Or.inl ⟨gridAgent rank q, rfl, rfl⟩⟩
  have h4_to_q : HB l f.history p (hi.k2Seg ⟨4, by decide⟩) (hi.consSeg q hq) := hmid.trans hpo
  by_cases h4 : ph.val = 4
  · have : ph = ⟨4, by decide⟩ := Fin.ext h4; rw [this]; exact h4_to_q
  · exact (hb_k2_seg_mono hinv (by have := ph.isLt; show ph.val < 4; omega) (by simp [phaseThread]; omega) p).trans h4_to_q

/-- **Data-race freedom (`DRF`) of the unified stream-ordered `routingConsumerLaunch`**,
using ONLY the 8 intra-CTA `RoundEdge` barriers and the signed B3(b)
`same_rank_current_stream_order` edges (via `CurrentStreamOrder.sourceCompletion`,
ZERO new `CountingEdge`s). -/
theorem routing_stream_drf
    {cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      rank symm reach w σ₀ schedHist schedScatter schedSwiz x r streamId}
    (hB : B.Valid)
    (hvalid : ValidTopkIds cfg (topkOf cfg B rank σ₀))
    (hswizRank : swizRank < cfg.tpSize)
    (hposL : 0 < localTpSize) (hdvd : localTpSize ∣ cfg.tpSize)
    (hpow2 : ntilesPad cfg (topkOf cfg B rank σ₀) ≤ ntilesNextPow2)
    (hHist : IsAtomicSchedule cfg.M schedHist) (hScatter : IsAtomicSchedule cfg.M schedScatter)
    (hSwiz : IsAtomicSchedule (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀)
        (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1) schedSwiz)
    (hzero1 : (σ₀.cell (streamWord1 B rank)).readAs .nat = some 0)
    (hzero2 : (σ₀.cell (streamWord2 B rank)).readAs .nat = some 0)
    (host : HostLaunch (cfg.toShape K bk posBk) BN G N scm scn)
    (hgrid : ∀ p < cfg.numBlockM * ((N + BN - 1) / BN),
      (σ₀.view (gridAgent rank p)).numPids 0 = cfg.numBlockM * ((N + BN - 1) / BN))
    (hgather : Gathered (cfg.toShape K bk posBk) x r (bufOf (σ₀.view (gridAgent rank 0)) B.a sam sak))
    (order12 : Assumption.same_rank_current_stream_order
      (use12 rank (cfg.numBlockM * ((N + BN - 1) / BN)) streamId 0))
    (order23 : ∀ p, p < cfg.numBlockM * ((N + BN - 1) / BN) →
      Assumption.same_rank_current_stream_order
        (use23 rank (cfg.numBlockM * ((N + BN - 1) / BN)) streamId p)) :
    DRF (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w) σ₀ := by
  intro sched f hrun ⟨i, j, oc₁, oc₂, p, k₁, k₂, m₁, m₂, hij, hget₁, hget₂, hacc₁, hacc₂, hwr, hnotAt, hnotHB⟩
  obtain ⟨st, hi, hinv⟩ := streamInv_run hB hvalid hswizRank hposL hdvd hpow2 hHist hScatter hSwiz
    hzero1 hzero2 host hgrid hgather hrun
  have hj_lt : j < f.history.length := by
    by_contra hge; push Not at hge; rw [List.getElem?_eq_none hge] at hget₂; cases hget₂
  have hi_lt : i < f.history.length := lt_trans hij hj_lt
  have hc₁ := hinv.access_class i oc₁ p k₁ m₁ hi_lt hget₁ hacc₁
  have hc₂ := hinv.access_class j oc₂ p k₂ m₂ hj_lt hget₂ hacc₂
  rcases hc₁ with ⟨hp₁, hr₁, o₁, rfl⟩ | ⟨hns1, hns2, hcl₁⟩
  · rcases hc₂ with ⟨_, hr₂, o₂, rfl⟩ | ⟨hns1', hns2', _⟩
    · apply hnotAt
      simp [Mode.AtomicFor, Scope.covers, hr₁, hr₂]
    · rcases hp₁ with rfl | rfl
      · exact hns1' rfl
      · exact hns2' rfl
  · rcases hc₂ with ⟨hp₂, _, _, _⟩ | ⟨_, _, hcl₂⟩
    · rcases hp₂ with rfl | rfl
      · exact hns1 rfl
      · exact hns2 rfl
    · rcases hcl₁ with ⟨ph₁, hst₁, rfl⟩ | ⟨ph₁, hst₁, rfl⟩ | ⟨q₁, hq₁, hsc₁, rfl, hcw₁⟩
      · rcases hcl₂ with ⟨ph₂, hst₂, rfl⟩ | ⟨ph₂, hst₂, rfl⟩ | ⟨q₂, hq₂, hsc₂, rfl, _⟩
        · by_cases hlt : ph₁.val < ph₂.val
          · exact hnotHB (hb_k1_seg_mono hinv hlt hst₂ p)
          · by_cases heq : ph₁.val = ph₂.val
            · have : ph₁ = ph₂ := Fin.ext heq; subst this; exact Nat.lt_irrefl _ hij
            · have hgt : ph₂.val < ph₁.val := by omega
              exact absurd (hb_k1_seg_mono hinv hgt hst₁ p).lt (by omega)
        · exact hnotHB (hb_k1_seg_to_k2_seg hzero1 hrun hinv order12 ph₁ ph₂ hst₂ p)
        · have hk2_0 : 20 ≤ st.s2 0 := hinv.cons_after_k2 q₂ hq₂ (by omega) 0
          have h12 := hb_k1_seg_to_k2_seg hzero1 hrun hinv order12 ph₁ ⟨4, by decide⟩ (by simp [phaseThread]; omega) p
          have h23 := hb_k2_seg_to_cons_seg hzero2 hrun hinv hq₂ (order23 q₂ hq₂) ⟨4, by decide⟩ hsc₂ p
          exact hnotHB (h12.trans h23)
      · rcases hcl₂ with ⟨ph₂, hst₂, rfl⟩ | ⟨ph₂, hst₂, rfl⟩ | ⟨q₂, hq₂, hsc₂, rfl, _⟩
        · exact absurd (hb_k1_seg_to_k2_seg hzero1 hrun hinv order12 ph₂ ph₁ hst₁ p).lt (by omega)
        · by_cases hlt : ph₁.val < ph₂.val
          · exact hnotHB (hb_k2_seg_mono hinv hlt hst₂ p)
          · by_cases heq : ph₁.val = ph₂.val
            · have : ph₁ = ph₂ := Fin.ext heq; subst this; exact Nat.lt_irrefl _ hij
            · have hgt : ph₂.val < ph₁.val := by omega
              exact absurd (hb_k2_seg_mono hinv hgt hst₁ p).lt (by omega)
        · exact hnotHB (hb_k2_seg_to_cons_seg hzero2 hrun hinv hq₂ (order23 q₂ hq₂) ph₁ hsc₂ p)
      · rcases hcl₂ with ⟨ph₂, hst₂, rfl⟩ | ⟨ph₂, hst₂, rfl⟩ | ⟨q₂, hq₂, hsc₂, rfl, hcw₂⟩
        · have hk2_0 : 20 ≤ st.s2 0 := hinv.cons_after_k2 q₁ hq₁ (by omega) 0
          have h12 := hb_k1_seg_to_k2_seg hzero1 hrun hinv order12 ph₂ ⟨4, by decide⟩ (by simp [phaseThread]; omega) p
          have h23 := hb_k2_seg_to_cons_seg hzero2 hrun hinv hq₁ (order23 q₁ hq₁) ⟨4, by decide⟩ hsc₁ p
          exact absurd (h12.trans h23).lt (by omega)
        · exact absurd (hb_k2_seg_to_cons_seg hzero2 hrun hinv hq₁ (order23 q₁ hq₁) ph₂ hsc₁ p).lt (by omega)
        · by_cases heq : q₁ = q₂
          · subst heq; exact Nat.lt_irrefl _ hij
          · have hroute := (routing_swizzle_discharges_routingTables cfg (topkOf cfg B rank σ₀)
              (readCellInt σ₀ rank B.sorted) (staleSwizOf σ₀ rank B) swizRank localTpSize ntilesNextPow2
              schedHist schedScatter schedSwiz hvalid hswizRank hposL hdvd hpow2 hHist hScatter hSwiz).2
            have hc_not_in : ¬ Inputs B.a B.b B.sorted B.experts B.tiled B.ntiles B.c := by
              rintro (h | h | h | h | h | h)
              · exact hB.ne_of_idx 2 0 (by decide) (by decide) (by decide) h
              · exact hB.ne_of_idx 2 1 (by decide) (by decide) (by decide) h
              · exact hB.ne_of_idx 2 3 (by decide) (by decide) (by decide) h
              · exact hB.ne_of_idx 2 4 (by decide) (by decide) (by decide) h
              · exact hB.ne_of_idx 2 5 (by decide) (by decide) (by decide) h
              · exact hB.ne_of_idx 2 6 (by decide) (by decide) (by decide) h
            rcases hcw₁ with ⟨hk1f, hr1⟩ | ⟨_, hw1⟩
            · rcases hcw₂ with ⟨hk2f, _⟩ | ⟨_, hw2⟩
              · rcases hwr with h | h <;> simp [hk1f, hk2f] at h
              · exact hc_not_in (hw2.2.1 ▸ hr1.2)
            · rcases hcw₂ with ⟨_, hr2⟩ | ⟨_, hw2⟩
              · exact hc_not_in (hw1.2.1 ▸ hr2.2)
              · exact consWriteSet_disjoint host hroute hq₁ hq₂ heq hw1 hw2

/-- Single-step preservation of `∀ x ∈ f.trace, ∀ t, x.2 ≠ .initiate t`. -/
theorem routing_stream_no_initiate_step
    {cfg K bk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      schedHist schedScatter schedSwizNat rank symm reach w f ch f' st}
    (hpc : PCInvAt B rank (cfg.numBlockM * ((N + BN - 1) / BN))
      (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w) f st)
    (hno : ∀ x ∈ f.trace, ∀ t, x.2 ≠ .initiate t)
    (hstep : step (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w) f ch f') :
    ∀ x ∈ f'.trace, ∀ t, x.2 ≠ .initiate t := by
  let gridSize := cfg.numBlockM * ((N + BN - 1) / BN)
  cases hstep with
  | segment =>
    intro x hx; simp only [Config.toMachine, Machine.trace, List.filterMap_append, List.filterMap_cons,
      Occurrence.event?, List.filterMap_nil, List.append_nil] at hx
    exact hno x hx
  | @fire a h t' k m' vs atPC _ events =>
    have hshape : (∃ idx : Fin 2, a = k1Thread rank gridSize idx) ∨
        (∃ idx : Fin 2, a = k2Thread rank gridSize idx) ∨
        (∃ p < gridSize, a = gridAgent rank p) := by
      by_cases h1 : a = k1Thread rank gridSize 0 ∨ a = k1Thread rank gridSize 1
      · rcases h1 with rfl | rfl; { exact Or.inl ⟨0, rfl⟩ }; { exact Or.inl ⟨1, rfl⟩ }
      · by_cases h2 : a = k2Thread rank gridSize 0 ∨ a = k2Thread rank gridSize 1
        · rcases h2 with rfl | rfl; { exact Or.inr (Or.inl ⟨0, rfl⟩) }; { exact Or.inr (Or.inl ⟨1, rfl⟩) }
        · by_cases h3 : ∃ p < gridSize, a = gridAgent rank p
          · exact Or.inr (Or.inr h3)
          · push Not at h1 h2 h3; rw [hpc.pc_other a h1.1 h1.2 h2.1 h2.2 h3] at atPC; cases atPC
    have hnotInit : t' = [] ∧ ∀ tr, h.event ≠ .initiate tr := by
      rcases hshape with ⟨idx, rfl⟩ | ⟨idx, rfl⟩ | ⟨p, hp, rfl⟩
      · have hcur := (hpc.pc_k1 idx).symm.trans atPC
        rcases k1_wait_shape B rank gridSize idx (hpc.s1_le idx) hcur with
          ⟨b₀, _, rfl, rfl, _⟩ | ⟨b₀, _, rfl, rfl, _⟩ | ⟨_, rfl, rfl, _⟩
        · exact ⟨rfl, fun _ h' => by simp [barArrive] at h'⟩
        · exact ⟨rfl, fun _ h' => by simp [barWait] at h'⟩
        · exact ⟨rfl, fun _ h' => by simp [streamRel, book1, Bookkeeping.release] at h'⟩
      · have hcur := (hpc.pc_k2 idx).symm.trans atPC
        rcases k2_wait_shape B rank gridSize idx (hpc.s2_le idx) hcur with
          ⟨_, rfl, rfl, _⟩ | ⟨b₀, _, rfl, rfl, _⟩ | ⟨b₀, _, rfl, rfl, _⟩ | ⟨_, rfl, rfl, _⟩
        · exact ⟨rfl, fun _ h' => by simp [streamAcq, book1, Bookkeeping.acquire] at h'⟩
        · exact ⟨rfl, fun _ h' => by simp [barArrive] at h'⟩
        · exact ⟨rfl, fun _ h' => by simp [barWait] at h'⟩
        · exact ⟨rfl, fun _ h' => by simp [streamRel, book2, Bookkeeping.release] at h'⟩
      · have hcur := (hpc.pc_cons p hp).symm.trans atPC
        have hle := hpc.sc_le p hp
        have hc : st.sc p hp = 0 ∨ st.sc p hp = 1 ∨ st.sc p hp = 2 ∨ st.sc p hp = 3 := by omega
        rcases hc with h0 | h0 | h0 | h0 <;> simp [consCursor, h0] at hcur
        obtain ⟨rfl, rfl, _⟩ := hcur
        exact ⟨rfl, fun _ h' => by simp [streamAcq, book2, Bookkeeping.acquire] at h'⟩
    obtain ⟨rfl, hne⟩ := hnotInit
    obtain ⟨_, _, _, _, rfl, rfl⟩ := fireGroup_singleton_inv events
    intro x hx tr
    simp only [Config.toMachine, Machine.trace, List.filterMap_append, List.filterMap_cons,
      Occurrence.event?, List.filterMap_nil, List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact hno x hx tr
    · exact hne tr
  | deliver outstanding =>
    rw [hpc.pending_nil] at outstanding; simp at outstanding

/-- No `.initiate` event ever enters the trace of `routingConsumerLaunch` (hence `¬ InFlight`). -/
theorem routing_stream_no_initiate
    {cfg K bk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      schedHist schedScatter schedSwizNat rank symm reach w σ₀ sched f}
    (hrun : Run (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w)
      ((routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w).initial σ₀)
      sched f) :
    ∀ x ∈ f.trace, ∀ t, x.2 ≠ .initiate t := by
  let gridSize := cfg.numBlockM * ((N + BN - 1) / BN)
  let l := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w
  have hrec : ∀ {s f sched}, Run l s sched f →
      (∃ st, PCInvAt B rank gridSize l s st) →
      (∀ x ∈ s.trace, ∀ t, x.2 ≠ .initiate t) →
      ∀ x ∈ f.trace, ∀ t, x.2 ≠ .initiate t := by
    intro s f sched hrun
    induction hrun with
    | nil => intro _ h; exact h
    | @cons s t u ch cs hstep _ ih =>
      rintro ⟨st, hpc⟩ hno
      have hpc' := pcInv_step cfg K bk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w
        hpc hstep
      refine ih hpc' ?_
      cases hstep with
      | segment =>
        intro x hx; simp only [Config.toMachine, Machine.trace, List.filterMap_append, List.filterMap_cons,
          Occurrence.event?, List.filterMap_nil, List.append_nil] at hx
        exact hno x hx
      | @fire a h t' k m' vs atPC _ events =>
        have hshape : (∃ idx : Fin 2, a = k1Thread rank gridSize idx) ∨
            (∃ idx : Fin 2, a = k2Thread rank gridSize idx) ∨
            (∃ p < gridSize, a = gridAgent rank p) := by
          by_cases h1 : a = k1Thread rank gridSize 0 ∨ a = k1Thread rank gridSize 1
          · rcases h1 with rfl | rfl; { exact Or.inl ⟨0, rfl⟩ }; { exact Or.inl ⟨1, rfl⟩ }
          · by_cases h2 : a = k2Thread rank gridSize 0 ∨ a = k2Thread rank gridSize 1
            · rcases h2 with rfl | rfl; { exact Or.inr (Or.inl ⟨0, rfl⟩) }; { exact Or.inr (Or.inl ⟨1, rfl⟩) }
            · by_cases h3 : ∃ p < gridSize, a = gridAgent rank p
              · exact Or.inr (Or.inr h3)
              · push Not at h1 h2 h3; rw [hpc.pc_other a h1.1 h1.2 h2.1 h2.2 h3] at atPC; cases atPC
        have hnotInit : t' = [] ∧ ∀ tr, h.event ≠ .initiate tr := by
          rcases hshape with ⟨idx, rfl⟩ | ⟨idx, rfl⟩ | ⟨p, hp, rfl⟩
          · have hcur := (hpc.pc_k1 idx).symm.trans atPC
            rcases k1_wait_shape B rank gridSize idx (hpc.s1_le idx) hcur with
              ⟨b₀, _, rfl, rfl, _⟩ | ⟨b₀, _, rfl, rfl, _⟩ | ⟨_, rfl, rfl, _⟩
            · exact ⟨rfl, fun _ h' => by simp [barArrive] at h'⟩
            · exact ⟨rfl, fun _ h' => by simp [barWait] at h'⟩
            · exact ⟨rfl, fun _ h' => by simp [streamRel, book1, Bookkeeping.release] at h'⟩
          · have hcur := (hpc.pc_k2 idx).symm.trans atPC
            rcases k2_wait_shape B rank gridSize idx (hpc.s2_le idx) hcur with
              ⟨_, rfl, rfl, _⟩ | ⟨b₀, _, rfl, rfl, _⟩ | ⟨b₀, _, rfl, rfl, _⟩ | ⟨_, rfl, rfl, _⟩
            · exact ⟨rfl, fun _ h' => by simp [streamAcq, book1, Bookkeeping.acquire] at h'⟩
            · exact ⟨rfl, fun _ h' => by simp [barArrive] at h'⟩
            · exact ⟨rfl, fun _ h' => by simp [barWait] at h'⟩
            · exact ⟨rfl, fun _ h' => by simp [streamRel, book2, Bookkeeping.release] at h'⟩
          · have hcur := (hpc.pc_cons p hp).symm.trans atPC
            have hle := hpc.sc_le p hp
            have hc : st.sc p hp = 0 ∨ st.sc p hp = 1 ∨ st.sc p hp = 2 ∨ st.sc p hp = 3 := by omega
            rcases hc with h0 | h0 | h0 | h0 <;> simp [consCursor, h0] at hcur
            obtain ⟨rfl, rfl, _⟩ := hcur
            exact ⟨rfl, fun _ h' => by simp [streamAcq, book2, Bookkeeping.acquire] at h'⟩
        obtain ⟨rfl, hne⟩ := hnotInit
        obtain ⟨_, _, _, _, rfl, rfl⟩ := fireGroup_singleton_inv events
        intro x hx tr
        simp only [Config.toMachine, Machine.trace, List.filterMap_append, List.filterMap_cons,
          Occurrence.event?, List.filterMap_nil, List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hno x hx tr
        · exact hne tr
      | deliver outstanding =>
        rw [hpc.pending_nil] at outstanding; simp at outstanding
  exact hrec hrun ⟨_, pcInv_init cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w σ₀⟩
    (by simp [l, Launch.initial, Config.toMachine, Machine.trace])

/-- `¬ InFlight` corollary from `routing_stream_no_initiate`. -/
theorem not_inFlight_of_no_initiate {tr : Trace} (h : ∀ x ∈ tr, ∀ t, x.2 ≠ .initiate t) (p : Addr) :
    ¬ InFlight tr p := by
  rintro ⟨t, hpos, _⟩
  have hz : tr.countP (fun x => decide (x.2 = .initiate t)) = 0 := by
    rw [List.countP_eq_zero]; intro x hx; simp [h x hx t]
  simp only [Transfer.pending, hz, Nat.zero_sub] at hpos
  omega

/-- Helper: `AccessibleAt symm a p` whenever `p.space = .global a.rankOf`. -/
theorem accessibleAt_own_global (symm : RegionName → Bool) (a : Agent) (p : Addr)
    (hsp : p.space = .global a.rankOf) : AccessibleAt symm a p := by
  simp [AccessibleAt, Accessible, hsp]

/-- Helper: every segment of K1 only accesses `.global rank` addresses. -/
theorem k1_seg_space {cfg K bk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
    schedHist schedScatter schedSwizNat rank symm reach w gridSize pc σ p} {idx : Fin 2}
    (hp : p ∈ (((routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w).program
      (k1Thread rank gridSize idx)).segment pc).reads σ ∪
      (((routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w).program
      (k1Thread rank gridSize idx)).segment pc).writes σ)
    (hgs : gridSize = cfg.numBlockM * ((N + BN - 1) / BN)) :
    p.space = .global rank := by
  subst hgs
  rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨j, rfl⟩
  · simp only [routingConsumerLaunch, ↓reduceIte] at hp
    cases pc <;> simp only [noopSeg, k1Phase1Seg, k1Phase3Seg, k1Phase5Seg, cellSeg, Set.mem_union,
      Set.mem_empty_iff_false, or_self, or_false, false_or, regionRange, Set.mem_setOf_eq] at hp
    all_goals repeat' (first | (rcases hp with hp | hp) | exact hp.1)
  · obtain rfl : j = 0 := Subsingleton.elim j 0
    simp only [Fin.succ_zero_eq_one, routingConsumerLaunch, (k1Thread_0_ne_1 rank _).symm, ↓reduceIte] at hp
    cases pc <;> simp only [noopSeg, k1Phase2Seg, k1Phase4Seg, cellSeg, Set.mem_union,
      Set.mem_empty_iff_false, or_self, or_false, false_or, regionRange, Set.mem_setOf_eq] at hp
    all_goals repeat' (first | (rcases hp with hp | hp) | exact hp.1)

/-- Helper: every segment of K2 only accesses `.global rank` addresses. -/
theorem k2_seg_space {cfg K bk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
    schedHist schedScatter schedSwizNat rank symm reach w gridSize pc σ p} {idx : Fin 2}
    (hp : p ∈ (((routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w).program
      (k2Thread rank gridSize idx)).segment pc).reads σ ∪
      (((routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w).program
      (k2Thread rank gridSize idx)).segment pc).writes σ)
    (hgs : gridSize = cfg.numBlockM * ((N + BN - 1) / BN)) :
    p.space = .global rank := by
  subst hgs
  rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨j, rfl⟩
  · simp only [routingConsumerLaunch, (k1Thread_ne_k2Thread rank _ 0 0).symm,
      (k1Thread_ne_k2Thread rank _ 1 0).symm, ↓reduceIte] at hp
    cases pc <;> simp only [noopSeg, k2Phase1Seg, k2Phase3Seg, k2Phase5Seg, cellSeg, Set.mem_union,
      Set.mem_empty_iff_false, or_self, or_false, false_or, regionRange, Set.mem_setOf_eq] at hp
    all_goals first
      | exact hp.1
      | (rcases hp with h | ((h|h)|h) <;> exact h.1)
      | (rcases hp with (((h|h)|h)|h) | (h|h) <;> exact h.1)
      | (rcases hp with ((((h|h)|h)|h)|h) | (h|h) <;> exact h.1)
  · obtain rfl : j = 0 := Subsingleton.elim j 0
    simp only [Fin.succ_zero_eq_one, routingConsumerLaunch, (k1Thread_ne_k2Thread rank _ 0 1).symm,
      (k1Thread_ne_k2Thread rank _ 1 1).symm, (k2Thread_0_ne_1 rank _).symm, ↓reduceIte] at hp
    cases pc <;> simp only [noopSeg, k2Phase2Seg, k2Phase4Seg, cellSeg, Set.mem_union,
      Set.mem_empty_iff_false, or_self, or_false, false_or, regionRange, Set.mem_setOf_eq] at hp
    all_goals first | exact hp.1 | (rcases hp with h | h <;> exact h.1)

/-- Helper: every `.ready pc` step of a K1 thread is ALWAYS enabled from any reachable state. -/
theorem k1_ready_can_step
    {cfg K bk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      schedHist schedScatter schedSwizNat rank symm reach w f}
    (hnoInit : ∀ x ∈ f.trace, ∀ t, x.2 ≠ .initiate t)
    {idx : Fin 2} {pc : StreamPC}
    (atPC : f.pc (k1Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) idx) = some (.ready pc)) :
    ∃ next, step (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w)
      f (.agent (k1Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) idx)) next := by
  let gridSize := cfg.numBlockM * ((N + BN - 1) / BN)
  let l := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w
  have hrun_some : ∃ mem, ((l.program (k1Thread rank gridSize idx)).segment pc).run f.mem = some mem := by
    rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨j, rfl⟩
    · simp only [l, routingConsumerLaunch, gridSize, ↓reduceIte]
      cases pc <;> exact ⟨_, rfl⟩
    · obtain rfl : j = 0 := Subsingleton.elim j 0
      simp only [Fin.succ_zero_eq_one, l, routingConsumerLaunch, gridSize, (k1Thread_0_ne_1 rank _).symm, ↓reduceIte]
      cases pc <;> exact ⟨_, rfl⟩
  obtain ⟨mem, hmem⟩ := hrun_some
  have hown : ((l.program (k1Thread rank gridSize idx)).segment pc).agent = k1Thread rank gridSize idx := by
    rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨j, rfl⟩
    · simp only [l, routingConsumerLaunch, gridSize, ↓reduceIte]
      cases pc <;> rfl
    · obtain rfl : j = 0 := Subsingleton.elim j 0
      simp only [Fin.succ_zero_eq_one, l, routingConsumerLaunch, gridSize, (k1Thread_0_ne_1 rank _).symm, ↓reduceIte]
      cases pc <;> rfl
  exact ⟨_, step.segment atPC rfl hown (fun p hp =>
    ⟨accessibleAt_own_global symm _ p (by rw [k1_seg_space hp rfl]; rfl),
     not_inFlight_of_no_initiate hnoInit p⟩) hmem⟩

/-- Helper: every `.ready pc` step of a K2 thread is ALWAYS enabled from any reachable state. -/
theorem k2_ready_can_step
    {cfg K bk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      schedHist schedScatter schedSwizNat rank symm reach w f}
    (hnoInit : ∀ x ∈ f.trace, ∀ t, x.2 ≠ .initiate t)
    {idx : Fin 2} {pc : StreamPC}
    (atPC : f.pc (k2Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) idx) = some (.ready pc)) :
    ∃ next, step (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w)
      f (.agent (k2Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) idx)) next := by
  let gridSize := cfg.numBlockM * ((N + BN - 1) / BN)
  let l := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w
  have hrun_some : ∃ mem, ((l.program (k2Thread rank gridSize idx)).segment pc).run f.mem = some mem := by
    rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨j, rfl⟩
    · simp only [l, routingConsumerLaunch, gridSize, (k1Thread_ne_k2Thread rank _ 0 0).symm,
        (k1Thread_ne_k2Thread rank _ 1 0).symm, ↓reduceIte]
      cases pc <;> exact ⟨_, rfl⟩
    · obtain rfl : j = 0 := Subsingleton.elim j 0
      simp only [Fin.succ_zero_eq_one, l, routingConsumerLaunch, gridSize,
        (k1Thread_ne_k2Thread rank _ 0 1).symm, (k1Thread_ne_k2Thread rank _ 1 1).symm,
        (k2Thread_0_ne_1 rank _).symm, ↓reduceIte]
      cases pc <;> exact ⟨_, rfl⟩
  obtain ⟨mem, hmem⟩ := hrun_some
  have hown : ((l.program (k2Thread rank gridSize idx)).segment pc).agent = k2Thread rank gridSize idx := by
    rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨j, rfl⟩
    · simp only [l, routingConsumerLaunch, gridSize, (k1Thread_ne_k2Thread rank _ 0 0).symm,
        (k1Thread_ne_k2Thread rank _ 1 0).symm, ↓reduceIte]
      cases pc <;> rfl
    · obtain rfl : j = 0 := Subsingleton.elim j 0
      simp only [Fin.succ_zero_eq_one, l, routingConsumerLaunch, gridSize,
        (k1Thread_ne_k2Thread rank _ 0 1).symm, (k1Thread_ne_k2Thread rank _ 1 1).symm,
        (k2Thread_0_ne_1 rank _).symm, ↓reduceIte]
      cases pc <;> rfl
  exact ⟨_, step.segment atPC rfl hown (fun p hp =>
    ⟨accessibleAt_own_global symm _ p (by rw [k2_seg_space hp rfl]; rfl),
     not_inFlight_of_no_initiate hnoInit p⟩) hmem⟩

/-- Helper: every `.ready pc` step of a consumer CTA `p < gridSize` is enabled under `StreamInvAt`. -/
theorem cons_ready_can_step
    {cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      rank symm reach w σ₀ schedHist schedScatter schedSwiz x r f st hi}
    (hB : B.Valid)
    (hvalid : ValidTopkIds cfg (topkOf cfg B rank σ₀))
    (hswizRank : swizRank < cfg.tpSize)
    (hposL : 0 < localTpSize) (hdvd : localTpSize ∣ cfg.tpSize)
    (hpow2 : ntilesPad cfg (topkOf cfg B rank σ₀) ≤ ntilesNextPow2)
    (hHist : IsAtomicSchedule cfg.M schedHist) (hScatter : IsAtomicSchedule cfg.M schedScatter)
    (hSwiz : IsAtomicSchedule (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀)
        (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1) schedSwiz)
    (host : HostLaunch (cfg.toShape K bk posBk) BN G N scm scn)
    (hgrid : ∀ p < cfg.numBlockM * ((N + BN - 1) / BN),
      (σ₀.view (gridAgent rank p)).numPids 0 = cfg.numBlockM * ((N + BN - 1) / BN))
    (hgather : Gathered (cfg.toShape K bk posBk) x r (bufOf (σ₀.view (gridAgent rank 0)) B.a sam sak))
    (hinv : StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r f st hi)
    (hnoInit : ∀ x ∈ f.trace, ∀ t, x.2 ≠ .initiate t)
    {p : Nat} (hp : p < cfg.numBlockM * ((N + BN - 1) / BN)) {pc : StreamPC}
    (atPC : f.pc (gridAgent rank p) = some (.ready pc)) :
    ∃ next, step (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w) f (.agent (gridAgent rank p)) next := by
  let gridSize := cfg.numBlockM * ((N + BN - 1) / BN)
  let l := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val) rank symm reach w
  have hcur : consCursor B rank gridSize p (st.sc p hp) = some (.ready pc) :=
    (hinv.pcInv.pc_cons p hp).symm.trans atPC
  have hprog : (l.program (gridAgent rank p)).segment pc = (match (generalizing := false) pc with
      | .consBody => Segment.ofStmts (gridAgent rank p) (consumerStmts B.a B.b B.c B.sorted B.experts B.tiled B.ntiles
          cfg.tileSizeM BN bk G cfg.topk cfg.M N K sam sak sbe sbk sbn scm scn)
      | _ => noopSeg (gridAgent rank p)) := by
    dsimp only [l, routingConsumerLaunch, gridSize]
    rw [if_neg (k1Thread_ne_gridAgent rank _ p 0).symm, if_neg (k1Thread_ne_gridAgent rank _ p 1).symm,
        if_neg (k2Thread_ne_gridAgent rank _ p 0).symm, if_neg (k2Thread_ne_gridAgent rank _ p 1).symm]
    simp only [gridAgent, gridCta, hp, exists_apply_eq_apply, and_self, ↓reduceIte]
    rw [if_pos ⟨trivial, p, hp, rfl⟩]; cases pc <;> rfl
  have hle := hinv.pcInv.sc_le p hp
  have hsc_c : st.sc p hp = 0 ∨ st.sc p hp = 1 ∨ st.sc p hp = 2 ∨ st.sc p hp = 3 := by omega
  rcases hsc_c with hsc | hsc | hsc | hsc <;> simp [consCursor, hsc] at hcur
  · subst hcur
    refine ⟨_, step.segment atPC hprog.symm rfl (fun y hy => by simp [noopSeg] at hy) rfl⟩
  · subst hcur
    have hs2_ge : 20 ≤ st.s2 0 := hinv.cons_after_k2 p hp (by omega) 0
    have hs1_ge : 18 ≤ st.s1 0 := hinv.k2_after_k1 0 (by omega) 0
    let res := runRoutingAndSwizzle cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted)
      (staleSwizOf σ₀ rank B) swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwiz
    obtain ⟨hS_mem, hT_mem, hE_mem, hN_mem, hroute⟩ :=
      streamInv_discharges_routingTables hB hvalid hswizRank hposL hdvd hpow2 hHist hScatter hSwiz hinv (by omega) (by omega)
    obtain ⟨hA_eq, _⟩ := streamInv_buf_w_eq hB hinv p
    have hloc_p := hinv.cons_local p hp (by omega)
    have hnp : (f.mem.view (gridAgent rank p)).numPids 0 = gridSize := by
      dsimp only [gridSize]; rw [← hgrid p hp]; exact (congrArg (fun s => s.numPids 0) hloc_p).symm
    have hroute_p : RoutingTables (cfg.toShape K bk posBk).M cfg.tileSizeM res.2.ntiles cfg.numBlockM
        (tbl (f.mem.view (gridAgent rank p)) B.tiled) (tbl (f.mem.view (gridAgent rank p)) B.sorted)
        (tbl (f.mem.view (gridAgent rank p)) B.experts) (topkOf cfg B rank σ₀) := by
      rw [hT_mem p, hS_mem p, hE_mem p]; exact hroute
    have hbufs := hB.launchBuffers
    have hInPlain : ∀ q, Inputs B.a B.b B.sorted B.experts B.tiled B.ntiles q → PlainRegion q := by
      have hp' := hbufs.plain
      simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at hp'
      rintro q (rfl | rfl | rfl | rfl | rfl | rfl) <;> tauto
    have hpc_plain : PlainRegion B.c := hB.plain B.c (by simp [StreamBuffers.allRegions])
    obtain ⟨hFR, hFW⟩ := cta_foot (f.mem.view (gridAgent rank p)) (cfg.toShape K bk posBk)
      B.a B.b B.c B.sorted B.experts B.tiled B.ntiles cfg.tileSizeM BN G N sam sak sbe sbk sbn scm scn
      cfg.numBlockM p res.2.ntiles (topkOf cfg B rank σ₀) host rfl hnp hp (hN_mem p) hroute_p
    obtain ⟨v, hv, _, _⟩ := cta_run f.mem (gridCta rank p) (cfg.toShape K bk posBk)
      B.a B.b B.c B.sorted B.experts B.tiled B.ntiles cfg.tileSizeM BN G N sam sak sbe sbk sbn scm scn
      cfg.numBlockM p res.2.ntiles x r (topkOf cfg B rank σ₀) host rfl hnp hp (hN_mem p) hroute_p
      (by change Gathered (cfg.toShape K bk posBk) x r (bufOf (f.mem.view (gridAgent rank p)) B.a sam sak); rw [hA_eq]; exact hgather)
    have hv' : stepStmts (consumerStmts B.a B.b B.c B.sorted B.experts B.tiled B.ntiles
        cfg.tileSizeM BN bk G cfg.topk cfg.M N K sam sak sbe sbk sbn scm scn)
        (f.mem.view (gridAgent rank p)) = some v := by
      simpa [RoutingConfig.toShape, Shape.M, RoutingConfig.M, gridAgent] using hv
    have hrun_seg : (Segment.ofStmts (gridAgent rank p) (consumerStmts B.a B.b B.c B.sorted B.experts B.tiled B.ntiles
        cfg.tileSizeM BN bk G cfg.topk cfg.M N K sam sak sbe sbk sbn scm scn)).run f.mem =
        some (f.mem.setView (gridAgent rank p) v) := by
      rw [Segment.ofStmts_run_view, hv']; rfl
    refine ⟨_, step.segment atPC hprog.symm rfl (fun y hy => ?_) hrun_seg⟩
    refine ⟨accessibleAt_own_global symm _ y ?_, not_inFlight_of_no_initiate hnoInit y⟩
    rcases hy with ⟨q, hq, rfl⟩ | ⟨q, hq, rfl⟩
    · rw [address_plain_gridAgent rank p (hInPlain _ (hFR hq))]; rfl
    · rw [address_plain_gridAgent rank p ((hFW hq).1 ▸ hpc_plain)]; rfl

/-- Helper: firing a singleton emission `e` when `e` is enabled (bump or satisfied wait) succeeds,
and an unsatisfied wait is a `BlockedGroup`. -/
theorem singleton_fire_or_blocked
    {P : Type} {l : Launch P} {f : Config P} {a : Agent} {e : Emission} {k : List (Option MemCell) → P}
    (atPC : f.pc a = some (.waiting e [] k))
    (hwithin_e : e.actor.within a)
    (hpend : f.pending = [])
    (hnoInit : ∀ x ∈ f.trace, ∀ t, x.2 ≠ .initiate t)
    (hacc : e.event.AccessibleBy l.symm e.actor)
    (hcase : (∃ m p v, Fire l f.toMachine e m p v) ∨
      (∃ c cmp n m actual, e.data = .noValue ∧ e.event = .wait c cmp n m ∧
        f.toMachine.count? l.initialCount c = some actual ∧ ¬ cmp.holds actual n)) :
    (∃ next, step l f (.agent a) next) ∨
    ((∀ x ∈ [e], x.actor.within a) ∧ BlockedGroup l a f.toMachine [e]) := by
  have hwithin : ∀ x ∈ [e], x.actor.within a := by
    intro x hx; simp only [List.mem_singleton] at hx; subst hx; exact hwithin_e
  have havail : ∀ k p m, (k, p, m) ∈ e.event.accesses → ¬ InFlight f.toMachine.trace p :=
    fun _ p _ _ => not_inFlight_of_no_initiate hnoInit p
  have hnopf : ¬ PendingFence f.toMachine e := by
    rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [Config.toMachine, hpend] at ho
  rcases hcase with ⟨m, p, v, hf⟩ | ⟨c, cmp, n, m, actual, hd, hev, hcnt, hnh⟩
  · left
    exact ⟨_, step.fire atPC hwithin (FireGroup.cons hacc havail hnopf hf (FireGroup.nil _))⟩
  · right
    exact ⟨hwithin, [], e, [], f.toMachine, [], rfl, FireGroup.nil _,
      hacc, havail, Or.inr ⟨c, cmp, n, m, actual, hd, hev, hcnt, hnh⟩⟩

/-- **Fault-freedom (`¬ Fault`) of `routingConsumerLaunch` on every reachable configuration.** -/
theorem routing_stream_no_fault
    {cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      rank symm reach w σ₀ schedHist schedScatter schedSwiz x r}
    (hB : B.Valid)
    (hvalid : ValidTopkIds cfg (topkOf cfg B rank σ₀))
    (hswizRank : swizRank < cfg.tpSize)
    (hposL : 0 < localTpSize) (hdvd : localTpSize ∣ cfg.tpSize)
    (hpow2 : ntilesPad cfg (topkOf cfg B rank σ₀) ≤ ntilesNextPow2)
    (hHist : IsAtomicSchedule cfg.M schedHist) (hScatter : IsAtomicSchedule cfg.M schedScatter)
    (hSwiz : IsAtomicSchedule (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀)
        (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1) schedSwiz)
    (hzero1 : (σ₀.cell (streamWord1 B rank)).readAs .nat = some 0)
    (hzero2 : (σ₀.cell (streamWord2 B rank)).readAs .nat = some 0)
    (host : HostLaunch (cfg.toShape K bk posBk) BN G N scm scn)
    (hgrid : ∀ p < cfg.numBlockM * ((N + BN - 1) / BN),
      (σ₀.view (gridAgent rank p)).numPids 0 = cfg.numBlockM * ((N + BN - 1) / BN))
    (hgather : Gathered (cfg.toShape K bk posBk) x r (bufOf (σ₀.view (gridAgent rank 0)) B.a sam sak)) :
    ∀ sched f,
      Run (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
        rank symm reach w)
        ((routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
          swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
          rank symm reach w).initial σ₀) sched f →
      ¬ Fault (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
        rank symm reach w) f := by
  intro sched f hrun hfault
  let gridSize := cfg.numBlockM * ((N + BN - 1) / BN)
  let l := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val) rank symm reach w
  obtain ⟨st, hi, hinv⟩ := streamInv_run hB hvalid hswizRank hposL hdvd hpow2 hHist hScatter hSwiz
    hzero1 hzero2 host hgrid hgather hrun
  have hnoInit := routing_stream_no_initiate hrun
  rcases hfault with ⟨a, cur, atPC, hnostep, hbad⟩ | ⟨o, ho, _⟩
  · have hshape : (∃ idx : Fin 2, a = k1Thread rank gridSize idx) ∨
        (∃ idx : Fin 2, a = k2Thread rank gridSize idx) ∨
        (∃ p < gridSize, a = gridAgent rank p) := by
      by_cases h1 : a = k1Thread rank gridSize 0 ∨ a = k1Thread rank gridSize 1
      · rcases h1 with rfl | rfl; { exact Or.inl ⟨0, rfl⟩ }; { exact Or.inl ⟨1, rfl⟩ }
      · by_cases h2 : a = k2Thread rank gridSize 0 ∨ a = k2Thread rank gridSize 1
        · rcases h2 with rfl | rfl; { exact Or.inr (Or.inl ⟨0, rfl⟩) }; { exact Or.inr (Or.inl ⟨1, rfl⟩) }
        · by_cases h3 : ∃ p < gridSize, a = gridAgent rank p
          · exact Or.inr (Or.inr h3)
          · push Not at h1 h2 h3; rw [hinv.pcInv.pc_other a h1.1 h1.2 h2.1 h2.2 h3] at atPC; cases atPC
    cases cur with
    | ready pc =>
      rcases hshape with ⟨idx, rfl⟩ | ⟨idx, rfl⟩ | ⟨p, hp, rfl⟩
      · exact hnostep (k1_ready_can_step hnoInit atPC)
      · exact hnostep (k2_ready_can_step hnoInit atPC)
      · exact hnostep (cons_ready_can_step hB hvalid hswizRank hposL hdvd hpow2 hHist hScatter hSwiz
          host hgrid hgather hinv hnoInit hp atPC)
    | waiting h t k =>
      rcases hshape with ⟨idx, rfl⟩ | ⟨idx, rfl⟩ | ⟨p, hp, rfl⟩
      · have hcur := (hinv.pcInv.pc_k1 idx).symm.trans atPC
        rcases k1_wait_shape B rank gridSize idx (hinv.pcInv.s1_le idx) hcur with
          ⟨b₀, _, rfl, rfl, _⟩ | ⟨b₀, _, rfl, rfl, _⟩ | ⟨_, rfl, rfl, _⟩
        · have hor := singleton_fire_or_blocked (l := l) atPC (by simp [barArrive, barWait, streamRel, streamAcq, book1, book2, Bookkeeping.release, Bookkeeping.acquire, k1Thread, k2Thread, gridAgent, Agent.within, Agent.cta?]) hinv.pcInv.pending_nil hnoInit
            (by intro k p m h; simp [barArrive, Event.accesses, Bump.accesses] at h)
            (Or.inl ⟨_, _, _, Fire.bump _ _ _ (fun _ => rfl)⟩)
          rcases hor with hs | hb; { exact hnostep hs }; { exact hbad hb }
        · have hcnt : f.toMachine.count? l.initialCount (.phase (k1Cta rank gridSize) b₀.val) =
              some (Counter.value l.initialCount f.trace (.phase (k1Cta rank gridSize) b₀.val)) := rfl
          by_cases hge : 2 ≤ Counter.value l.initialCount f.trace (.phase (k1Cta rank gridSize) b₀.val)
          · have hor := singleton_fire_or_blocked (l := l) atPC (by simp [barArrive, barWait, streamRel, streamAcq, book1, book2, Bookkeeping.release, Bookkeeping.acquire, k1Thread, k2Thread, gridAgent, Agent.within, Agent.cta?]) hinv.pcInv.pending_nil hnoInit
              (by intro k p m h; simp [barWait, Event.accesses] at h)
              (Or.inl ⟨_, _, _, Fire.wait _ _ _ _ _ _ hcnt hge⟩)
            rcases hor with hs | hb; { exact hnostep hs }; { exact hbad hb }
          · have hor := singleton_fire_or_blocked (l := l) atPC (by simp [barArrive, barWait, streamRel, streamAcq, book1, book2, Bookkeeping.release, Bookkeeping.acquire, k1Thread, k2Thread, gridAgent, Agent.within, Agent.cta?]) hinv.pcInv.pending_nil hnoInit
              (by intro k p m h; simp [barWait, Event.accesses] at h)
              (Or.inr ⟨_, _, _, _, _, rfl, rfl, hcnt, hge⟩)
            rcases hor with hs | hb; { exact hnostep hs }; { exact hbad hb }
        · have hor := singleton_fire_or_blocked (l := l) atPC (by simp [barArrive, barWait, streamRel, streamAcq, book1, book2, Bookkeeping.release, Bookkeeping.acquire, k1Thread, k2Thread, gridAgent, Agent.within, Agent.cta?]) hinv.pcInv.pending_nil hnoInit
            (by intro k' p' m' h'; simp [streamRel, streamAcq, book1, book2, Bookkeeping.release, Bookkeeping.acquire, Event.accesses, Bump.accesses] at h'; rcases h' with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, streamWord1, streamWord2, streamRel, streamAcq, k1Thread, k1Cta, k2Thread, k2Cta, gridAgent, gridCta, Agent.rankOf])
            (Or.inl ⟨_, _, _, Fire.bump _ _ _ (fun _ => hinv.sw1_val)⟩)
          rcases hor with hs | hb; { exact hnostep hs }; { exact hbad hb }
      · have hcur := (hinv.pcInv.pc_k2 idx).symm.trans atPC
        rcases k2_wait_shape B rank gridSize idx (hinv.pcInv.s2_le idx) hcur with
          ⟨_, rfl, rfl, _⟩ | ⟨b₀, _, rfl, rfl, _⟩ | ⟨b₀, _, rfl, rfl, _⟩ | ⟨_, rfl, rfl, _⟩
        · have hcnt : f.toMachine.count? l.initialCount (.word (streamWord1 B rank)) =
              some ((if 18 ≤ st.s1 0 then 1 else 0) + (if 18 ≤ st.s1 1 then 1 else 0)) := hinv.sw1_val
          have hacc : (streamAcq (book1 B rank gridSize) (k2Thread rank gridSize idx)).event.AccessibleBy l.symm
              (k2Thread rank gridSize idx) := by intro k' p' m' h'; simp [streamAcq, book1, Bookkeeping.acquire, Event.accesses] at h'; rcases h' with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, streamWord1, k2Thread, k2Cta, Agent.rankOf]
          by_cases hge : 2 ≤ (if 18 ≤ st.s1 0 then 1 else 0) + (if 18 ≤ st.s1 1 then 1 else 0)
          · have hor := singleton_fire_or_blocked (l := l) atPC (by simp [barArrive, barWait, streamRel, streamAcq, book1, book2, Bookkeeping.release, Bookkeeping.acquire, k1Thread, k2Thread, gridAgent, Agent.within, Agent.cta?]) hinv.pcInv.pending_nil hnoInit hacc
              (Or.inl ⟨_, _, _, Fire.wait _ _ _ _ _ _ hcnt hge⟩)
            rcases hor with hs | hb; { exact hnostep hs }; { exact hbad hb }
          · have hor := singleton_fire_or_blocked (l := l) atPC (by simp [barArrive, barWait, streamRel, streamAcq, book1, book2, Bookkeeping.release, Bookkeeping.acquire, k1Thread, k2Thread, gridAgent, Agent.within, Agent.cta?]) hinv.pcInv.pending_nil hnoInit hacc
              (Or.inr ⟨_, _, _, _, _, rfl, rfl, hcnt, hge⟩)
            rcases hor with hs | hb; { exact hnostep hs }; { exact hbad hb }
        · have hor := singleton_fire_or_blocked (l := l) atPC (by simp [barArrive, barWait, streamRel, streamAcq, book1, book2, Bookkeeping.release, Bookkeeping.acquire, k1Thread, k2Thread, gridAgent, Agent.within, Agent.cta?]) hinv.pcInv.pending_nil hnoInit
            (by intro k p m h; simp [barArrive, Event.accesses, Bump.accesses] at h)
            (Or.inl ⟨_, _, _, Fire.bump _ _ _ (fun _ => rfl)⟩)
          rcases hor with hs | hb; { exact hnostep hs }; { exact hbad hb }
        · have hcnt : f.toMachine.count? l.initialCount (.phase (k2Cta rank gridSize) b₀.val) =
              some (Counter.value l.initialCount f.trace (.phase (k2Cta rank gridSize) b₀.val)) := rfl
          by_cases hge : 2 ≤ Counter.value l.initialCount f.trace (.phase (k2Cta rank gridSize) b₀.val)
          · have hor := singleton_fire_or_blocked (l := l) atPC (by simp [barArrive, barWait, streamRel, streamAcq, book1, book2, Bookkeeping.release, Bookkeeping.acquire, k1Thread, k2Thread, gridAgent, Agent.within, Agent.cta?]) hinv.pcInv.pending_nil hnoInit
              (by intro k p m h; simp [barWait, Event.accesses] at h)
              (Or.inl ⟨_, _, _, Fire.wait _ _ _ _ _ _ hcnt hge⟩)
            rcases hor with hs | hb; { exact hnostep hs }; { exact hbad hb }
          · have hor := singleton_fire_or_blocked (l := l) atPC (by simp [barArrive, barWait, streamRel, streamAcq, book1, book2, Bookkeeping.release, Bookkeeping.acquire, k1Thread, k2Thread, gridAgent, Agent.within, Agent.cta?]) hinv.pcInv.pending_nil hnoInit
              (by intro k p m h; simp [barWait, Event.accesses] at h)
              (Or.inr ⟨_, _, _, _, _, rfl, rfl, hcnt, hge⟩)
            rcases hor with hs | hb; { exact hnostep hs }; { exact hbad hb }
        · have hor := singleton_fire_or_blocked (l := l) atPC (by simp [barArrive, barWait, streamRel, streamAcq, book1, book2, Bookkeeping.release, Bookkeeping.acquire, k1Thread, k2Thread, gridAgent, Agent.within, Agent.cta?]) hinv.pcInv.pending_nil hnoInit
            (by intro k' p' m' h'; simp [streamRel, streamAcq, book1, book2, Bookkeeping.release, Bookkeeping.acquire, Event.accesses, Bump.accesses] at h'; rcases h' with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, streamWord1, streamWord2, streamRel, streamAcq, k1Thread, k1Cta, k2Thread, k2Cta, gridAgent, gridCta, Agent.rankOf])
            (Or.inl ⟨_, _, _, Fire.bump _ _ _ (fun _ => hinv.sw2_val)⟩)
          rcases hor with hs | hb; { exact hnostep hs }; { exact hbad hb }
      · have hcur := (hinv.pcInv.pc_cons p hp).symm.trans atPC
        have hle := hinv.pcInv.sc_le p hp
        have hc : st.sc p hp = 0 ∨ st.sc p hp = 1 ∨ st.sc p hp = 2 ∨ st.sc p hp = 3 := by omega
        rcases hc with h0 | h0 | h0 | h0 <;> simp [consCursor, h0] at hcur
        obtain ⟨rfl, rfl, _⟩ := hcur
        have hcnt : f.toMachine.count? l.initialCount (.word (streamWord2 B rank)) =
            some ((if 20 ≤ st.s2 0 then 1 else 0) + (if 20 ≤ st.s2 1 then 1 else 0)) := hinv.sw2_val
        have hacc : (streamAcq (book2 B rank gridSize) (gridAgent rank p)).event.AccessibleBy l.symm
            (gridAgent rank p) := by intro k' p' m' h'; simp [streamAcq, book2, Bookkeeping.acquire, Event.accesses] at h'; rcases h' with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, streamWord2, gridAgent, gridCta, Agent.rankOf]
        by_cases hge : 2 ≤ (if 20 ≤ st.s2 0 then 1 else 0) + (if 20 ≤ st.s2 1 then 1 else 0)
        · have hor := singleton_fire_or_blocked (l := l) atPC (by simp [barArrive, barWait, streamRel, streamAcq, book1, book2, Bookkeeping.release, Bookkeeping.acquire, k1Thread, k2Thread, gridAgent, Agent.within, Agent.cta?]) hinv.pcInv.pending_nil hnoInit hacc
            (Or.inl ⟨_, _, _, Fire.wait _ _ _ _ _ _ hcnt hge⟩)
          rcases hor with hs | hb; { exact hnostep hs }; { exact hbad hb }
        · have hor := singleton_fire_or_blocked (l := l) atPC (by simp [barArrive, barWait, streamRel, streamAcq, book1, book2, Bookkeeping.release, Bookkeeping.acquire, k1Thread, k2Thread, gridAgent, Agent.within, Agent.cta?]) hinv.pcInv.pending_nil hnoInit hacc
            (Or.inr ⟨_, _, _, _, _, rfl, rfl, hcnt, hge⟩)
          rcases hor with hs | hb; { exact hnostep hs }; { exact hbad hb }
  · rw [hinv.pcInv.pending_nil] at ho; simp at ho

/-- Helper: remaining-work measure for `CanCompleteFromEveryPrefix`. -/
def stagesMeasure {gridSize : Nat} (st : PCStages gridSize) : Nat :=
  (38 - st.s1 0 - st.s1 1) + (42 - st.s2 0 - st.s2 1) +
    (List.finRange gridSize).foldl (fun acc p => acc + (3 - st.sc p.val p.isLt)) 0

theorem foldl_add_init {α : Type} (l : List α) (f : α → Nat) (init : Nat) :
    l.foldl (fun acc x => acc + f x) init = init + l.foldl (fun acc x => acc + f x) 0 := by
  induction l generalizing init with
  | nil => simp
  | cons a tl ih =>
    simp only [List.foldl_cons, Nat.zero_add]
    rw [ih (init + f a), ih (f a), Nat.add_assoc]

theorem foldl_zero_of_all_zero {α : Type} (l : List α) (f : α → Nat)
    (h : ∀ x ∈ l, f x = 0) : l.foldl (fun acc x => acc + f x) 0 = 0 := by
  induction l with
  | nil => rfl
  | cons a tl ih =>
    simp only [List.foldl_cons, Nat.zero_add, h a (List.mem_cons_self ..)]
    exact ih (fun x hx => h x (List.mem_cons_of_mem _ hx))

theorem foldl_lt_of_pointwise_le_lt {α : Type} [DecidableEq α] (l : List α) (f g : α → Nat) (a : α)
    (ha : a ∈ l) (hle : ∀ x ∈ l, f x ≤ g x) (hlt : f a < g a) :
    l.foldl (fun acc x => acc + f x) 0 < l.foldl (fun acc x => acc + g x) 0 := by
  induction l with
  | nil => simp at ha
  | cons x tl ih =>
    simp only [List.foldl_cons, Nat.zero_add]
    rw [foldl_add_init tl f (f x), foldl_add_init tl g (g x)]
    have hsum_le : ∀ (m : List α), (∀ y ∈ m, f y ≤ g y) →
        m.foldl (fun acc y => acc + f y) 0 ≤ m.foldl (fun acc y => acc + g y) 0 := by
      intro m
      induction m with
      | nil => intro _; exact Nat.le_refl _
      | cons y ys ihy =>
        intro hm
        simp only [List.foldl_cons, Nat.zero_add]
        rw [foldl_add_init ys f (f y), foldl_add_init ys g (g y)]
        exact Nat.add_le_add (hm y (List.mem_cons_self ..))
          (ihy (fun z hz => hm z (List.mem_cons_of_mem _ hz)))
    simp only [List.mem_cons] at ha
    rcases ha with rfl | htl
    · exact Nat.add_lt_add_of_lt_of_le hlt (hsum_le tl (fun y hy => hle y (List.mem_cons_of_mem _ hy)))
    · exact Nat.add_lt_add_of_le_of_lt (hle x (List.mem_cons_self ..))
        (ih htl (fun y hy => hle y (List.mem_cons_of_mem _ hy)))

/-- Helper: given any reachable state where some K1 thread has `st.s1 i < 19`, stepping the thread
with smaller stage ALWAYS succeeds and strictly decreases `stagesMeasure`. -/
theorem step_k1_min
    {cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      rank symm reach w σ₀ schedHist schedScatter schedSwiz x r f st hi}
    (hinv : StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r f st hi)
    (hnoInit : ∀ x ∈ f.trace, ∀ t, x.2 ≠ .initiate t)
    (hnotdone : st.s1 0 < 19 ∨ st.s1 1 < 19) :
    ∃ ch f', step (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w) f ch f' ∧
      (∀ p < cfg.numBlockM * ((N + BN - 1) / BN), f'.pc (gridAgent rank p) = f.pc (gridAgent rank p)) ∧
      (∀ st', PCInvAt B rank (cfg.numBlockM * ((N + BN - 1) / BN))
        (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
          swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
          rank symm reach w) f' st' →
        stagesMeasure st' < stagesMeasure st) := by
  let gridSize := cfg.numBlockM * ((N + BN - 1) / BN)
  let l := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val) rank symm reach w
  have hpick : ∃ idx : Fin 2, st.s1 idx < 19 ∧ ∀ j : Fin 2, st.s1 idx ≤ st.s1 j := by
    by_cases hle : st.s1 0 ≤ st.s1 1
    · refine ⟨0, by omega, fun j => ?_⟩
      rcases Fin.eq_zero_or_eq_succ j with rfl | ⟨q, rfl⟩
      · exact le_refl _
      · obtain rfl : q = 0 := Subsingleton.elim q 0; exact hle
    · refine ⟨1, by omega, fun j => ?_⟩
      rcases Fin.eq_zero_or_eq_succ j with rfl | ⟨q, rfl⟩
      · omega
      · obtain rfl : q = 0 := Subsingleton.elim q 0; exact le_refl _
  obtain ⟨idx, hlt19, hmin⟩ := hpick
  have hcur_ne : k1Cursor B rank gridSize idx (st.s1 idx) ≠ none := by
    have hc : st.s1 idx = 0 ∨ st.s1 idx = 1 ∨ st.s1 idx = 2 ∨ st.s1 idx = 3 ∨ st.s1 idx = 4 ∨
        st.s1 idx = 5 ∨ st.s1 idx = 6 ∨ st.s1 idx = 7 ∨ st.s1 idx = 8 ∨ st.s1 idx = 9 ∨
        st.s1 idx = 10 ∨ st.s1 idx = 11 ∨ st.s1 idx = 12 ∨ st.s1 idx = 13 ∨ st.s1 idx = 14 ∨
        st.s1 idx = 15 ∨ st.s1 idx = 16 ∨ st.s1 idx = 17 ∨ st.s1 idx = 18 := by omega
    rcases hc with h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h <;>
      simp [k1Cursor, h]
  have hex : ∃ cur, f.pc (k1Thread rank gridSize idx) = some cur := by
    rw [hinv.pcInv.pc_k1 idx]
    cases hc : k1Cursor B rank gridSize idx (st.s1 idx) with
    | none => exact absurd hc hcur_ne
    | some cur => exact ⟨cur, rfl⟩
  obtain ⟨cur, atPC⟩ := hex
  have hstep_ex : ∃ f', step l f (.agent (k1Thread rank gridSize idx)) f' ∧
      f'.pc (k1Thread rank gridSize idx) = k1Cursor B rank gridSize idx (st.s1 idx + 1) ∧
      (∀ j : Fin 2, j ≠ idx → f'.pc (k1Thread rank gridSize j) = f.pc (k1Thread rank gridSize j)) ∧
      (∀ j : Fin 2, f'.pc (k2Thread rank gridSize j) = f.pc (k2Thread rank gridSize j)) ∧
      (∀ p (hp : p < gridSize), f'.pc (gridAgent rank p) = f.pc (gridAgent rank p)) := by
    cases cur with
    | ready pc =>
      obtain ⟨f', hf'⟩ := k1_ready_can_step hnoInit atPC
      have hcur := (hinv.pcInv.pc_k1 idx).symm.trans atPC
      obtain ⟨_, _, hnext⟩ := k1_seg_cursor B rank gridSize idx (hinv.pcInv.s1_le idx) hcur
      cases hf' with
      | segment atPC' hcode hown hacc hrun =>
        rw [atPC] at atPC'; cases atPC'
        refine ⟨_, step.segment atPC hcode hown hacc hrun, ?_, ?_, ?_, ?_⟩
        · simp only [Function.update_self]
          have heq : (l.program (k1Thread rank gridSize idx)).next pc f.mem =
              k1Next B rank gridSize (k1Thread rank gridSize idx) pc := by
            rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
            · simp [l, routingConsumerLaunch, gridSize]
            · obtain rfl : q = 0 := Subsingleton.elim q 0
              simp [l, routingConsumerLaunch, gridSize, (k1Thread_0_ne_1 rank gridSize).symm]
          rw [heq]; exact hnext
        · intro j hne; dsimp only [gridSize]; rw [Function.update_of_ne (fun e => hne (k1Thread_inj e))]
        · intro j; dsimp only [gridSize]; rw [Function.update_of_ne (k1Thread_ne_k2Thread rank _ idx j).symm]
        · intro p _; dsimp only [gridSize]; rw [Function.update_of_ne (k1Thread_ne_gridAgent rank _ p idx).symm]
      | fire atPC' _ _ => rw [atPC] at atPC'; cases atPC'
    | waiting h t k =>
      have hcur := (hinv.pcInv.pc_k1 idx).symm.trans atPC
      have hnopf : ∀ e : Emission, ¬ PendingFence f.toMachine e := fun e => by
        rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [Config.toMachine, hinv.pcInv.pending_nil] at ho
      have hwithin : ∀ e : Emission, e.actor = k1Thread rank gridSize idx →
          ∀ x ∈ [e], x.actor.within (k1Thread rank gridSize idx) := by
        intro e he x hx; simp only [List.mem_singleton] at hx; subst hx; rw [he]; simp [k1Thread, k2Thread, Agent.within]
      rcases k1_wait_shape B rank gridSize idx (hinv.pcInv.s1_le idx) hcur with
        ⟨b₀, hs, rfl, rfl, hk⟩ | ⟨b₀, hs, rfl, rfl, hk⟩ | ⟨hs, rfl, rfl, hk⟩
      · have fg := FireGroup.cons (l := l) (program := k1Thread rank gridSize idx)
          (x := barArrive (k1Thread rank gridSize idx) (k1Cta rank gridSize) b₀.val)
          (by intro k p m h; simp [barArrive, Event.accesses, Bump.accesses] at h)
          (fun _ p _ _ => not_inFlight_of_no_initiate hnoInit p) (hnopf _)
          (Fire.bump _ _ _ (fun _ => rfl)) (FireGroup.nil _)
        refine ⟨_, step.fire atPC (hwithin _ rfl) fg, ?_, ?_, ?_, ?_⟩
        · simp only [Function.update_self]; exact hk _
        · intro j hne; dsimp only [gridSize]; rw [Function.update_of_ne (fun e => hne (k1Thread_inj e))]
        · intro j; dsimp only [gridSize]; rw [Function.update_of_ne (k1Thread_ne_k2Thread rank _ idx j).symm]
        · intro p _; dsimp only [gridSize]; rw [Function.update_of_ne (k1Thread_ne_gridAgent rank _ p idx).symm]
      · have hge2 : 2 ≤ Counter.value l.initialCount f.trace (.phase (k1Cta rank gridSize) b₀.val) := by
          rw [hinv.pcInv.k1_bar_count b₀]
          have h0 : 4 * b₀.val + 2 ≤ st.s1 0 := by have := hmin 0; omega
          have h1 : 4 * b₀.val + 2 ≤ st.s1 1 := by have := hmin 1; omega
          simp [h0, h1]
        have fg := FireGroup.cons (l := l) (program := k1Thread rank gridSize idx)
          (x := barWait (k1Thread rank gridSize idx) (k1Cta rank gridSize) b₀.val)
          (by intro k p m h; simp [barWait, Event.accesses] at h)
          (fun _ p _ _ => not_inFlight_of_no_initiate hnoInit p) (hnopf _)
          (Fire.wait _ _ .ge 2 _ _ rfl hge2) (FireGroup.nil _)
        refine ⟨_, step.fire atPC (hwithin _ rfl) fg, ?_, ?_, ?_, ?_⟩
        · simp only [Function.update_self]; exact hk _
        · intro j hne; dsimp only [gridSize]; rw [Function.update_of_ne (fun e => hne (k1Thread_inj e))]
        · intro j; dsimp only [gridSize]; rw [Function.update_of_ne (k1Thread_ne_k2Thread rank _ idx j).symm]
        · intro p _; dsimp only [gridSize]; rw [Function.update_of_ne (k1Thread_ne_gridAgent rank _ p idx).symm]
      · have fg := FireGroup.cons (l := l) (program := k1Thread rank gridSize idx)
          (x := streamRel (book1 B rank gridSize) (k1Thread rank gridSize idx))
          (by intro k' p' m' h'; simp [streamRel, streamAcq, book1, book2, Bookkeeping.release, Bookkeeping.acquire, Event.accesses, Bump.accesses] at h'; rcases h' with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, streamWord1, streamWord2, streamRel, streamAcq, k1Thread, k1Cta, k2Thread, k2Cta, gridAgent, gridCta, Agent.rankOf])
          (fun _ p _ _ => not_inFlight_of_no_initiate hnoInit p) (hnopf _)
          (Fire.bump _ _ _ (fun _ => hinv.sw1_val)) (FireGroup.nil _)
        refine ⟨_, step.fire atPC (hwithin _ rfl) fg, ?_, ?_, ?_, ?_⟩
        · simp only [Function.update_self]; exact hk _
        · intro j hne; dsimp only [gridSize]; rw [Function.update_of_ne (fun e => hne (k1Thread_inj e))]
        · intro j; dsimp only [gridSize]; rw [Function.update_of_ne (k1Thread_ne_k2Thread rank _ idx j).symm]
        · intro p _; dsimp only [gridSize]; rw [Function.update_of_ne (k1Thread_ne_gridAgent rank _ p idx).symm]
  obtain ⟨f', hf', hpc1_eq, hpc1_ne, hpc2_eq, hpcc_eq⟩ := hstep_ex
  refine ⟨.agent (k1Thread rank gridSize idx), f', hf', hpcc_eq, fun st' hpc' => ?_⟩
  have hs1_idx : st'.s1 idx = st.s1 idx + 1 := by
    have h := (hpc'.pc_k1 idx).symm.trans hpc1_eq
    have e := congrArg pcStageK1 h
    rw [pcStageK1_cursor B rank gridSize idx (hpc'.s1_le idx),
        pcStageK1_cursor B rank gridSize idx (by omega)] at e
    exact e
  have hs1_ne : ∀ j : Fin 2, j ≠ idx → st'.s1 j = st.s1 j := by
    intro j hne
    have h := (hpc'.pc_k1 j).symm.trans ((hpc1_ne j hne).trans (hinv.pcInv.pc_k1 j))
    have e := congrArg pcStageK1 h
    rw [pcStageK1_cursor B rank gridSize j (hpc'.s1_le j),
        pcStageK1_cursor B rank gridSize j (hinv.pcInv.s1_le j)] at e
    exact e
  have hs2_eq : ∀ j : Fin 2, st'.s2 j = st.s2 j := by
    intro j
    have h := (hpc'.pc_k2 j).symm.trans ((hpc2_eq j).trans (hinv.pcInv.pc_k2 j))
    have e := congrArg pcStageK2 h
    rw [pcStageK2_cursor B rank gridSize j (hpc'.s2_le j),
        pcStageK2_cursor B rank gridSize j (hinv.pcInv.s2_le j)] at e
    exact e
  have hsc_eq : ∀ p (hp : p < gridSize), st'.sc p hp = st.sc p hp := by
    intro p hp
    have h := (hpc'.pc_cons p hp).symm.trans ((hpcc_eq p hp).trans (hinv.pcInv.pc_cons p hp))
    have e := congrArg pcStageCons h
    rw [pcStageCons_cursor B rank gridSize p (hpc'.sc_le p hp),
        pcStageCons_cursor B rank gridSize p (hinv.pcInv.sc_le p hp)] at e
    exact e
  have hfold_eq : (List.finRange gridSize).foldl (fun acc p => acc + (3 - st'.sc p.val p.isLt)) 0 =
      (List.finRange gridSize).foldl (fun acc p => acc + (3 - st.sc p.val p.isLt)) 0 := by
    congr 1; funext acc p; rw [hsc_eq p.val p.isLt]
  dsimp only [stagesMeasure, gridSize]
  dsimp only [gridSize] at hfold_eq; rw [hfold_eq, hs2_eq 0, hs2_eq 1]
  have h10 := hinv.pcInv.s1_le 0; have h11 := hinv.pcInv.s1_le 1
  rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
  · rw [hs1_idx, hs1_ne 1 (by decide)]; omega
  · obtain rfl : q = 0 := Subsingleton.elim q 0
    rw [Fin.succ_zero_eq_one] at hs1_idx hs1_ne hlt19
    rw [hs1_idx, hs1_ne 0 (by decide)]; omega

/-- Helper: once K1 is done (`s1 0 = 19 ∧ s1 1 = 19`), stepping the K2 thread with smaller stage
ALWAYS succeeds and strictly decreases `stagesMeasure`. -/
theorem step_k2_min
    {cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      rank symm reach w σ₀ schedHist schedScatter schedSwiz x r f st hi}
    (hinv : StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r f st hi)
    (hnoInit : ∀ x ∈ f.trace, ∀ t, x.2 ≠ .initiate t)
    (hk1_done : st.s1 0 = 19 ∧ st.s1 1 = 19)
    (hnotdone : st.s2 0 < 21 ∨ st.s2 1 < 21) :
    ∃ ch f', step (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w) f ch f' ∧
      (∀ p < cfg.numBlockM * ((N + BN - 1) / BN), f'.pc (gridAgent rank p) = f.pc (gridAgent rank p)) ∧
      (∀ st', PCInvAt B rank (cfg.numBlockM * ((N + BN - 1) / BN))
        (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
          swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
          rank symm reach w) f' st' →
        stagesMeasure st' < stagesMeasure st) := by
  let gridSize := cfg.numBlockM * ((N + BN - 1) / BN)
  let l := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val) rank symm reach w
  have hpick : ∃ idx : Fin 2, st.s2 idx < 21 ∧ ∀ j : Fin 2, st.s2 idx ≤ st.s2 j := by
    by_cases hle : st.s2 0 ≤ st.s2 1
    · refine ⟨0, by omega, fun j => ?_⟩
      rcases Fin.eq_zero_or_eq_succ j with rfl | ⟨q, rfl⟩
      · exact le_refl _
      · obtain rfl : q = 0 := Subsingleton.elim q 0; exact hle
    · refine ⟨1, by omega, fun j => ?_⟩
      rcases Fin.eq_zero_or_eq_succ j with rfl | ⟨q, rfl⟩
      · omega
      · obtain rfl : q = 0 := Subsingleton.elim q 0; exact le_refl _
  obtain ⟨idx, hlt21, hmin⟩ := hpick
  have hcur_ne : k2Cursor B rank gridSize idx (st.s2 idx) ≠ none := by
    have hc : st.s2 idx = 0 ∨ st.s2 idx = 1 ∨ st.s2 idx = 2 ∨ st.s2 idx = 3 ∨ st.s2 idx = 4 ∨
        st.s2 idx = 5 ∨ st.s2 idx = 6 ∨ st.s2 idx = 7 ∨ st.s2 idx = 8 ∨ st.s2 idx = 9 ∨
        st.s2 idx = 10 ∨ st.s2 idx = 11 ∨ st.s2 idx = 12 ∨ st.s2 idx = 13 ∨ st.s2 idx = 14 ∨
        st.s2 idx = 15 ∨ st.s2 idx = 16 ∨ st.s2 idx = 17 ∨ st.s2 idx = 18 ∨ st.s2 idx = 19 ∨
        st.s2 idx = 20 := by omega
    rcases hc with h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h <;>
      simp [k2Cursor, h]
  have hex : ∃ cur, f.pc (k2Thread rank gridSize idx) = some cur := by
    rw [hinv.pcInv.pc_k2 idx]
    cases hc : k2Cursor B rank gridSize idx (st.s2 idx) with
    | none => exact absurd hc hcur_ne
    | some cur => exact ⟨cur, rfl⟩
  obtain ⟨cur, atPC⟩ := hex
  have hstep_ex : ∃ f', step l f (.agent (k2Thread rank gridSize idx)) f' ∧
      f'.pc (k2Thread rank gridSize idx) = k2Cursor B rank gridSize idx (st.s2 idx + 1) ∧
      (∀ j : Fin 2, j ≠ idx → f'.pc (k2Thread rank gridSize j) = f.pc (k2Thread rank gridSize j)) ∧
      (∀ j : Fin 2, f'.pc (k1Thread rank gridSize j) = f.pc (k1Thread rank gridSize j)) ∧
      (∀ p (hp : p < gridSize), f'.pc (gridAgent rank p) = f.pc (gridAgent rank p)) := by
    cases cur with
    | ready pc =>
      obtain ⟨f', hf'⟩ := k2_ready_can_step hnoInit atPC
      have hcur := (hinv.pcInv.pc_k2 idx).symm.trans atPC
      obtain ⟨_, _, hnext⟩ := k2_seg_cursor B rank gridSize idx (hinv.pcInv.s2_le idx) hcur
      cases hf' with
      | segment atPC' hcode hown hacc hrun =>
        rw [atPC] at atPC'; cases atPC'
        refine ⟨_, step.segment atPC hcode hown hacc hrun, ?_, ?_, ?_, ?_⟩
        · simp only [Function.update_self]
          have heq : (l.program (k2Thread rank gridSize idx)).next pc f.mem =
              k2Next B rank gridSize (k2Thread rank gridSize idx) pc := by
            rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
            · simp [l, routingConsumerLaunch, gridSize,
                (k1Thread_ne_k2Thread rank gridSize 0 0).symm, (k1Thread_ne_k2Thread rank gridSize 1 0).symm]
            · obtain rfl : q = 0 := Subsingleton.elim q 0
              simp [l, routingConsumerLaunch, gridSize,
                (k1Thread_ne_k2Thread rank gridSize 0 1).symm, (k1Thread_ne_k2Thread rank gridSize 1 1).symm,
                (k2Thread_0_ne_1 rank gridSize).symm]
          rw [heq]; exact hnext
        · intro j hne; dsimp only [gridSize]; rw [Function.update_of_ne (fun e => hne (k2Thread_inj e))]
        · intro j; dsimp only [gridSize]; rw [Function.update_of_ne (k1Thread_ne_k2Thread rank _ j idx)]
        · intro p _; dsimp only [gridSize]; rw [Function.update_of_ne (k2Thread_ne_gridAgent rank _ p idx).symm]
      | fire atPC' _ _ => rw [atPC] at atPC'; cases atPC'
    | waiting h t k =>
      have hcur := (hinv.pcInv.pc_k2 idx).symm.trans atPC
      have hnopf : ∀ e : Emission, ¬ PendingFence f.toMachine e := fun e => by
        rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [Config.toMachine, hinv.pcInv.pending_nil] at ho
      have hwithin : ∀ e : Emission, e.actor = k2Thread rank gridSize idx →
          ∀ x ∈ [e], x.actor.within (k2Thread rank gridSize idx) := by
        intro e he x hx; simp only [List.mem_singleton] at hx; subst hx; rw [he]; simp [k1Thread, k2Thread, Agent.within]
      rcases k2_wait_shape B rank gridSize idx (hinv.pcInv.s2_le idx) hcur with
        ⟨hs, rfl, rfl, hk⟩ | ⟨b₀, hs, rfl, rfl, hk⟩ | ⟨b₀, hs, rfl, rfl, hk⟩ | ⟨hs, rfl, rfl, hk⟩
      · have hsw1 : f.toMachine.count? l.initialCount (.word (streamWord1 B rank)) = some 2 := by
          have := hinv.sw1_val; simp [hk1_done.1, hk1_done.2] at this; exact this
        have fg := FireGroup.cons (l := l) (program := k2Thread rank gridSize idx)
          (x := streamAcq (book1 B rank gridSize) (k2Thread rank gridSize idx))
          (by intro k' p' m' h'; simp [streamRel, streamAcq, book1, book2, Bookkeeping.release, Bookkeeping.acquire, Event.accesses, Bump.accesses] at h'; rcases h' with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, streamWord1, streamWord2, streamRel, streamAcq, k1Thread, k1Cta, k2Thread, k2Cta, gridAgent, gridCta, Agent.rankOf])
          (fun _ p _ _ => not_inFlight_of_no_initiate hnoInit p) (hnopf _)
          (Fire.wait _ _ .ge 2 _ _ hsw1 (le_refl 2)) (FireGroup.nil _)
        refine ⟨_, step.fire atPC (hwithin _ rfl) fg, ?_, ?_, ?_, ?_⟩
        · simp only [Function.update_self]; exact hk _
        · intro j hne; dsimp only [gridSize]; rw [Function.update_of_ne (fun e => hne (k2Thread_inj e))]
        · intro j; dsimp only [gridSize]; rw [Function.update_of_ne (k1Thread_ne_k2Thread rank _ j idx)]
        · intro p _; dsimp only [gridSize]; rw [Function.update_of_ne (k2Thread_ne_gridAgent rank _ p idx).symm]
      · have fg := FireGroup.cons (l := l) (program := k2Thread rank gridSize idx)
          (x := barArrive (k2Thread rank gridSize idx) (k2Cta rank gridSize) b₀.val)
          (by intro k p m h; simp [barArrive, Event.accesses, Bump.accesses] at h)
          (fun _ p _ _ => not_inFlight_of_no_initiate hnoInit p) (hnopf _)
          (Fire.bump _ _ _ (fun _ => rfl)) (FireGroup.nil _)
        refine ⟨_, step.fire atPC (hwithin _ rfl) fg, ?_, ?_, ?_, ?_⟩
        · simp only [Function.update_self]; exact hk _
        · intro j hne; dsimp only [gridSize]; rw [Function.update_of_ne (fun e => hne (k2Thread_inj e))]
        · intro j; dsimp only [gridSize]; rw [Function.update_of_ne (k1Thread_ne_k2Thread rank _ j idx)]
        · intro p _; dsimp only [gridSize]; rw [Function.update_of_ne (k2Thread_ne_gridAgent rank _ p idx).symm]
      · have hge2 : 2 ≤ Counter.value l.initialCount f.trace (.phase (k2Cta rank gridSize) b₀.val) := by
          rw [hinv.pcInv.k2_bar_count b₀]
          have h0 : 4 * b₀.val + 4 ≤ st.s2 0 := by have := hmin 0; omega
          have h1 : 4 * b₀.val + 4 ≤ st.s2 1 := by have := hmin 1; omega
          simp [h0, h1]
        have fg := FireGroup.cons (l := l) (program := k2Thread rank gridSize idx)
          (x := barWait (k2Thread rank gridSize idx) (k2Cta rank gridSize) b₀.val)
          (by intro k p m h; simp [barWait, Event.accesses] at h)
          (fun _ p _ _ => not_inFlight_of_no_initiate hnoInit p) (hnopf _)
          (Fire.wait _ _ .ge 2 _ _ rfl hge2) (FireGroup.nil _)
        refine ⟨_, step.fire atPC (hwithin _ rfl) fg, ?_, ?_, ?_, ?_⟩
        · simp only [Function.update_self]; exact hk _
        · intro j hne; dsimp only [gridSize]; rw [Function.update_of_ne (fun e => hne (k2Thread_inj e))]
        · intro j; dsimp only [gridSize]; rw [Function.update_of_ne (k1Thread_ne_k2Thread rank _ j idx)]
        · intro p _; dsimp only [gridSize]; rw [Function.update_of_ne (k2Thread_ne_gridAgent rank _ p idx).symm]
      · have fg := FireGroup.cons (l := l) (program := k2Thread rank gridSize idx)
          (x := streamRel (book2 B rank gridSize) (k2Thread rank gridSize idx))
          (by intro k' p' m' h'; simp [streamRel, streamAcq, book1, book2, Bookkeeping.release, Bookkeeping.acquire, Event.accesses, Bump.accesses] at h'; rcases h' with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, streamWord1, streamWord2, streamRel, streamAcq, k1Thread, k1Cta, k2Thread, k2Cta, gridAgent, gridCta, Agent.rankOf])
          (fun _ p _ _ => not_inFlight_of_no_initiate hnoInit p) (hnopf _)
          (Fire.bump _ _ _ (fun _ => hinv.sw2_val)) (FireGroup.nil _)
        refine ⟨_, step.fire atPC (hwithin _ rfl) fg, ?_, ?_, ?_, ?_⟩
        · simp only [Function.update_self]; exact hk _
        · intro j hne; dsimp only [gridSize]; rw [Function.update_of_ne (fun e => hne (k2Thread_inj e))]
        · intro j; dsimp only [gridSize]; rw [Function.update_of_ne (k1Thread_ne_k2Thread rank _ j idx)]
        · intro p _; dsimp only [gridSize]; rw [Function.update_of_ne (k2Thread_ne_gridAgent rank _ p idx).symm]
  obtain ⟨f', hf', hpc2_eq, hpc2_ne, hpc1_eq, hpcc_eq⟩ := hstep_ex
  refine ⟨.agent (k2Thread rank gridSize idx), f', hf', hpcc_eq, fun st' hpc' => ?_⟩
  have hs2_idx : st'.s2 idx = st.s2 idx + 1 := by
    have h := (hpc'.pc_k2 idx).symm.trans hpc2_eq
    have e := congrArg pcStageK2 h
    rw [pcStageK2_cursor B rank gridSize idx (hpc'.s2_le idx),
        pcStageK2_cursor B rank gridSize idx (by omega)] at e
    exact e
  have hs2_ne : ∀ j : Fin 2, j ≠ idx → st'.s2 j = st.s2 j := by
    intro j hne
    have h := (hpc'.pc_k2 j).symm.trans ((hpc2_ne j hne).trans (hinv.pcInv.pc_k2 j))
    have e := congrArg pcStageK2 h
    rw [pcStageK2_cursor B rank gridSize j (hpc'.s2_le j),
        pcStageK2_cursor B rank gridSize j (hinv.pcInv.s2_le j)] at e
    exact e
  have hs1_eq : ∀ j : Fin 2, st'.s1 j = st.s1 j := by
    intro j
    have h := (hpc'.pc_k1 j).symm.trans ((hpc1_eq j).trans (hinv.pcInv.pc_k1 j))
    have e := congrArg pcStageK1 h
    rw [pcStageK1_cursor B rank gridSize j (hpc'.s1_le j),
        pcStageK1_cursor B rank gridSize j (hinv.pcInv.s1_le j)] at e
    exact e
  have hsc_eq : ∀ p (hp : p < gridSize), st'.sc p hp = st.sc p hp := by
    intro p hp
    have h := (hpc'.pc_cons p hp).symm.trans ((hpcc_eq p hp).trans (hinv.pcInv.pc_cons p hp))
    have e := congrArg pcStageCons h
    rw [pcStageCons_cursor B rank gridSize p (hpc'.sc_le p hp),
        pcStageCons_cursor B rank gridSize p (hinv.pcInv.sc_le p hp)] at e
    exact e
  have hfold_eq : (List.finRange gridSize).foldl (fun acc p => acc + (3 - st'.sc p.val p.isLt)) 0 =
      (List.finRange gridSize).foldl (fun acc p => acc + (3 - st.sc p.val p.isLt)) 0 := by
    congr 1; funext acc p; rw [hsc_eq p.val p.isLt]
  dsimp only [stagesMeasure, gridSize]
  dsimp only [gridSize] at hfold_eq; rw [hfold_eq, hs1_eq 0, hs1_eq 1]
  have h20 := hinv.pcInv.s2_le 0; have h21 := hinv.pcInv.s2_le 1
  rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
  · rw [hs2_idx, hs2_ne 1 (by decide)]; omega
  · obtain rfl : q = 0 := Subsingleton.elim q 0
    rw [Fin.succ_zero_eq_one] at hs2_idx hs2_ne hlt21
    rw [hs2_idx, hs2_ne 0 (by decide)]; omega

/-- Helper: once K1 and K2 are done, stepping any unfinished consumer CTA `p` ALWAYS succeeds and
strictly decreases `stagesMeasure`. -/
theorem step_cons_one
    {cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      rank symm reach w σ₀ schedHist schedScatter schedSwiz x r f st hi}
    (hB : B.Valid)
    (hvalid : ValidTopkIds cfg (topkOf cfg B rank σ₀))
    (hswizRank : swizRank < cfg.tpSize)
    (hposL : 0 < localTpSize) (hdvd : localTpSize ∣ cfg.tpSize)
    (hpow2 : ntilesPad cfg (topkOf cfg B rank σ₀) ≤ ntilesNextPow2)
    (hHist : IsAtomicSchedule cfg.M schedHist) (hScatter : IsAtomicSchedule cfg.M schedScatter)
    (hSwiz : IsAtomicSchedule (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀)
        (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1) schedSwiz)
    (host : HostLaunch (cfg.toShape K bk posBk) BN G N scm scn)
    (hgrid : ∀ p < cfg.numBlockM * ((N + BN - 1) / BN),
      (σ₀.view (gridAgent rank p)).numPids 0 = cfg.numBlockM * ((N + BN - 1) / BN))
    (hgather : Gathered (cfg.toShape K bk posBk) x r (bufOf (σ₀.view (gridAgent rank 0)) B.a sam sak))
    (hinv : StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r f st hi)
    (hnoInit : ∀ x ∈ f.trace, ∀ t, x.2 ≠ .initiate t)
    (hk2_done : st.s2 0 = 21 ∧ st.s2 1 = 21)
    {p : Nat} (hp : p < cfg.numBlockM * ((N + BN - 1) / BN)) (hlt3 : st.sc p hp < 3) :
    ∃ ch f', step (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w) f ch f' ∧
      ∀ st', PCInvAt B rank (cfg.numBlockM * ((N + BN - 1) / BN))
        (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
          swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
          rank symm reach w) f' st' →
        stagesMeasure st' < stagesMeasure st := by
  let gridSize := cfg.numBlockM * ((N + BN - 1) / BN)
  let l := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val) rank symm reach w
  have hcur_ne : consCursor B rank gridSize p (st.sc p hp) ≠ none := by
    have hc : st.sc p hp = 0 ∨ st.sc p hp = 1 ∨ st.sc p hp = 2 := by omega
    rcases hc with h | h | h <;> simp [consCursor, h]
  have hex : ∃ cur, f.pc (gridAgent rank p) = some cur := by
    rw [hinv.pcInv.pc_cons p hp]
    cases hc : consCursor B rank gridSize p (st.sc p hp) with
    | none => exact absurd hc hcur_ne
    | some cur => exact ⟨cur, rfl⟩
  obtain ⟨cur, atPC⟩ := hex
  have hstep_ex : ∃ f', step l f (.agent (gridAgent rank p)) f' ∧
      f'.pc (gridAgent rank p) = consCursor B rank gridSize p (st.sc p hp + 1) ∧
      (∀ q (hq : q < gridSize), q ≠ p → f'.pc (gridAgent rank q) = f.pc (gridAgent rank q)) ∧
      (∀ j : Fin 2, f'.pc (k1Thread rank gridSize j) = f.pc (k1Thread rank gridSize j)) ∧
      (∀ j : Fin 2, f'.pc (k2Thread rank gridSize j) = f.pc (k2Thread rank gridSize j)) := by
    cases cur with
    | ready pc =>
      obtain ⟨f', hf'⟩ := cons_ready_can_step hB hvalid hswizRank hposL hdvd hpow2 hHist hScatter hSwiz
        host hgrid hgather hinv hnoInit hp atPC
      have hcur := (hinv.pcInv.pc_cons p hp).symm.trans atPC
      obtain ⟨_, hnext⟩ := cons_seg_cursor B rank gridSize p (hinv.pcInv.sc_le p hp) hcur
      cases hf' with
      | segment atPC' hcode hown hacc hrun =>
        rw [atPC] at atPC'; cases atPC'
        refine ⟨_, step.segment atPC hcode hown hacc hrun, ?_, ?_, ?_, ?_⟩
        · simp only [Function.update_self]
          have heq : (l.program (gridAgent rank p)).next pc f.mem =
              consNext B rank gridSize (gridAgent rank p) pc := by
            dsimp only [l, routingConsumerLaunch, gridSize]
            rw [if_neg (k1Thread_ne_gridAgent rank _ p 0).symm, if_neg (k1Thread_ne_gridAgent rank _ p 1).symm,
                if_neg (k2Thread_ne_gridAgent rank _ p 0).symm, if_neg (k2Thread_ne_gridAgent rank _ p 1).symm]
            simp only [gridAgent, gridCta, hp, exists_apply_eq_apply, and_self, ↓reduceIte]; rw [if_pos ⟨trivial, p, hp, rfl⟩]
          rw [heq]; exact hnext
        · intro q _ hne
          dsimp only [gridSize]; rw [Function.update_of_ne (by intro e; simp [gridAgent, gridCta] at e; exact hne e)]
        · intro j; dsimp only [gridSize]; rw [Function.update_of_ne (k1Thread_ne_gridAgent rank _ p j)]
        · intro j; dsimp only [gridSize]; rw [Function.update_of_ne (k2Thread_ne_gridAgent rank _ p j)]
      | fire atPC' _ _ => rw [atPC] at atPC'; cases atPC'
    | waiting h t k =>
      have hcur := (hinv.pcInv.pc_cons p hp).symm.trans atPC
      have hc : st.sc p hp = 0 ∨ st.sc p hp = 1 ∨ st.sc p hp = 2 := by omega
      rcases hc with h0 | h0 | h0 <;> simp [consCursor, h0] at hcur
      obtain ⟨rfl, rfl, hk⟩ := hcur
      have hsw2 : f.toMachine.count? l.initialCount (.word (streamWord2 B rank)) = some 2 := by
        have := hinv.sw2_val; simp [hk2_done.1, hk2_done.2] at this; exact this
      have hnopf : ¬ PendingFence f.toMachine (streamAcq (book2 B rank gridSize) (gridAgent rank p)) := by
        rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [Config.toMachine, hinv.pcInv.pending_nil] at ho
      have fg := FireGroup.cons (l := l) (program := gridAgent rank p)
        (x := streamAcq (book2 B rank gridSize) (gridAgent rank p))
        (by intro k' p' m' h'; simp [streamRel, streamAcq, book1, book2, Bookkeeping.release, Bookkeeping.acquire, Event.accesses, Bump.accesses] at h'; rcases h' with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, streamWord1, streamWord2, streamRel, streamAcq, k1Thread, k1Cta, k2Thread, k2Cta, gridAgent, gridCta, Agent.rankOf])
        (fun _ y _ _ => not_inFlight_of_no_initiate hnoInit y) hnopf
        (Fire.wait _ _ .ge 2 _ _ hsw2 (le_refl 2)) (FireGroup.nil _)
      refine ⟨_, step.fire atPC (fun x hx => by simp at hx; subst hx; simp [streamAcq, book2, Bookkeeping.acquire, gridAgent, Agent.within, Agent.cta?]) fg,
        ?_, ?_, ?_, ?_⟩
      · simp only [Function.update_self, ← hk, h0, consCursor]
      · intro q _ hne; dsimp only [gridSize]; rw [Function.update_of_ne (by intro e; simp [gridAgent, gridCta] at e; exact hne e)]
      · intro j; dsimp only [gridSize]; rw [Function.update_of_ne (k1Thread_ne_gridAgent rank _ p j)]
      · intro j; dsimp only [gridSize]; rw [Function.update_of_ne (k2Thread_ne_gridAgent rank _ p j)]
  obtain ⟨f', hf', hpcc_eq, hpcc_ne, hpc1_eq, hpc2_eq⟩ := hstep_ex
  refine ⟨.agent (gridAgent rank p), f', hf', fun st' hpc' => ?_⟩
  have hs1_eq : ∀ j : Fin 2, st'.s1 j = st.s1 j := by
    intro j
    have h := (hpc'.pc_k1 j).symm.trans ((hpc1_eq j).trans (hinv.pcInv.pc_k1 j))
    have e := congrArg pcStageK1 h
    rw [pcStageK1_cursor B rank gridSize j (hpc'.s1_le j),
        pcStageK1_cursor B rank gridSize j (hinv.pcInv.s1_le j)] at e
    exact e
  have hs2_eq : ∀ j : Fin 2, st'.s2 j = st.s2 j := by
    intro j
    have h := (hpc'.pc_k2 j).symm.trans ((hpc2_eq j).trans (hinv.pcInv.pc_k2 j))
    have e := congrArg pcStageK2 h
    rw [pcStageK2_cursor B rank gridSize j (hpc'.s2_le j),
        pcStageK2_cursor B rank gridSize j (hinv.pcInv.s2_le j)] at e
    exact e
  have hsc_p : st'.sc p hp = st.sc p hp + 1 := by
    have h := (hpc'.pc_cons p hp).symm.trans hpcc_eq
    have e := congrArg pcStageCons h
    rw [pcStageCons_cursor B rank gridSize p (hpc'.sc_le p hp),
        pcStageCons_cursor B rank gridSize p (by omega)] at e
    exact e
  have hsc_ne : ∀ q (hq : q < gridSize), q ≠ p → st'.sc q hq = st.sc q hq := by
    intro q hq hne
    have h := (hpc'.pc_cons q hq).symm.trans ((hpcc_ne q hq hne).trans (hinv.pcInv.pc_cons q hq))
    have e := congrArg pcStageCons h
    rw [pcStageCons_cursor B rank gridSize q (hpc'.sc_le q hq),
        pcStageCons_cursor B rank gridSize q (hinv.pcInv.sc_le q hq)] at e
    exact e
  dsimp only [stagesMeasure, gridSize]
  rw [hs1_eq 0, hs1_eq 1, hs2_eq 0, hs2_eq 1]
  have hlt_fold := foldl_lt_of_pointwise_le_lt (List.finRange gridSize)
    (fun q : Fin gridSize => 3 - st'.sc q.val q.isLt)
    (fun q : Fin gridSize => 3 - st.sc q.val q.isLt)
    ⟨p, hp⟩ (List.mem_finRange _)
    (fun q _ => by
      by_cases hqp : q.val = p
      · rcases q with ⟨qv, hqv⟩; dsimp only at hqp ⊢; subst hqp; rw [hsc_p]; omega
      · dsimp only; rw [hsc_ne q.val q.isLt hqp])
    (by dsimp only [gridSize] at hsc_p ⊢; rw [hsc_p]; omega)
  dsimp only [gridSize] at hlt_fold; omega

/-- **Liveness / non-deadlock (`CanCompleteFromEveryPrefix`)**: from EVERY reachable configuration
of `routingConsumerLaunch`, there exists a finite continuation to `Complete g`. -/
theorem routing_stream_canCompleteFromEveryPrefix
    {cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      rank symm reach w σ₀ schedHist schedScatter schedSwiz x r}
    (hB : B.Valid)
    (hvalid : ValidTopkIds cfg (topkOf cfg B rank σ₀))
    (hswizRank : swizRank < cfg.tpSize)
    (hposL : 0 < localTpSize) (hdvd : localTpSize ∣ cfg.tpSize)
    (hpow2 : ntilesPad cfg (topkOf cfg B rank σ₀) ≤ ntilesNextPow2)
    (hHist : IsAtomicSchedule cfg.M schedHist) (hScatter : IsAtomicSchedule cfg.M schedScatter)
    (hSwiz : IsAtomicSchedule (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀)
        (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1) schedSwiz)
    (hzero1 : (σ₀.cell (streamWord1 B rank)).readAs .nat = some 0)
    (hzero2 : (σ₀.cell (streamWord2 B rank)).readAs .nat = some 0)
    (host : HostLaunch (cfg.toShape K bk posBk) BN G N scm scn)
    (hgrid : ∀ p < cfg.numBlockM * ((N + BN - 1) / BN),
      (σ₀.view (gridAgent rank p)).numPids 0 = cfg.numBlockM * ((N + BN - 1) / BN))
    (hgather : Gathered (cfg.toShape K bk posBk) x r (bufOf (σ₀.view (gridAgent rank 0)) B.a sam sak)) :
    CanCompleteFromEveryPrefix (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w) σ₀ := by
  let gridSize := cfg.numBlockM * ((N + BN - 1) / BN)
  let l := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val) rank symm reach w
  have hrec : ∀ m (f : Config StreamPC) (st : PCStages gridSize) (hi : HistIdx gridSize),
      stagesMeasure st ≤ m →
      StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
        schedHist schedScatter schedSwiz x r f st hi →
      (∀ x ∈ f.trace, ∀ t, x.2 ≠ .initiate t) →
      ∃ rest g, Run l f rest g ∧ Complete g := by
    intro m
    induction m with
    | zero =>
      intro f st hi hm hinv _
      have hm0 : stagesMeasure st = 0 := Nat.eq_zero_of_le_zero hm
      have h10 := hinv.pcInv.s1_le 0; have h11 := hinv.pcInv.s1_le 1
      have h20 := hinv.pcInv.s2_le 0; have h21 := hinv.pcInv.s2_le 1
      dsimp only [stagesMeasure, gridSize] at hm0
      have hs10 : st.s1 0 = 19 := by omega
      have hs11 : st.s1 1 = 19 := by omega
      have hs20 : st.s2 0 = 21 := by omega
      have hs21 : st.s2 1 = 21 := by omega
      have hfold0 : (List.finRange gridSize).foldl (fun acc p => acc + (3 - st.sc p.val p.isLt)) 0 = 0 := by dsimp only [gridSize]; omega
      have hsc3 : ∀ p (hp : p < gridSize), st.sc p hp = 3 := by
        intro p hp
        by_contra hne
        have hlt3 : st.sc p hp < 3 := by have := hinv.pcInv.sc_le p hp; omega
        have hpos : 0 < (List.finRange gridSize).foldl (fun acc q => acc + (3 - st.sc q.val q.isLt)) 0 := by
          have hz : (List.finRange gridSize).foldl (fun acc (_ : Fin gridSize) => acc + 0) 0 = 0 :=
            foldl_zero_of_all_zero _ _ (fun _ _ => rfl)
          have hlt := foldl_lt_of_pointwise_le_lt (List.finRange gridSize) (fun _ => 0)
            (fun q => 3 - st.sc q.val q.isLt) ⟨p, hp⟩ (List.mem_finRange _)
            (fun _ _ => Nat.zero_le _) (by dsimp only; omega)
          rw [hz] at hlt; exact hlt
        omega
      refine ⟨[], f, Run.nil f, fun a => ?_, fun o ho => by rw [hinv.pcInv.pending_nil] at ho; simp at ho⟩
      by_cases h1 : a = k1Thread rank gridSize 0 ∨ a = k1Thread rank gridSize 1
      · rcases h1 with rfl | rfl
        · rw [hinv.pcInv.pc_k1 0, hs10]; rfl
        · rw [hinv.pcInv.pc_k1 1, hs11]; rfl
      · by_cases h2 : a = k2Thread rank gridSize 0 ∨ a = k2Thread rank gridSize 1
        · rcases h2 with rfl | rfl
          · rw [hinv.pcInv.pc_k2 0, hs20]; rfl
          · rw [hinv.pcInv.pc_k2 1, hs21]; rfl
        · by_cases h3 : ∃ p < gridSize, a = gridAgent rank p
          · obtain ⟨p, hp, rfl⟩ := h3
            rw [hinv.pcInv.pc_cons p hp, hsc3 p hp]; rfl
          · push Not at h1 h2 h3
            exact hinv.pcInv.pc_other a h1.1 h1.2 h2.1 h2.2 h3
    | succ m ih =>
      intro f st hi hm hinv hnoInit
      by_cases hk1 : st.s1 0 < 19 ∨ st.s1 1 < 19
      · obtain ⟨ch, f', hstep, hcons_eq, hdec⟩ := step_k1_min hinv hnoInit hk1
        obtain ⟨st', hi', hinv'⟩ := streamInv_step hB hvalid hswizRank hposL hdvd hpow2 hHist hScatter hSwiz
          host hgrid hgather hinv hstep
        have hnoInit' := routing_stream_no_initiate_step hinv.pcInv hnoInit hstep
        obtain ⟨rest, g, hrest, hcomp⟩ := ih f' st' hi' (by have := hdec st' hinv'.pcInv; omega) hinv' hnoInit'
        exact ⟨ch :: rest, g, Run.cons hstep hrest, hcomp⟩
      · have hk1_done : st.s1 0 = 19 ∧ st.s1 1 = 19 := by
          have := hinv.pcInv.s1_le 0; have := hinv.pcInv.s1_le 1; omega
        by_cases hk2 : st.s2 0 < 21 ∨ st.s2 1 < 21
        · obtain ⟨ch, f', hstep, hcons_eq, hdec⟩ := step_k2_min hinv hnoInit hk1_done hk2
          obtain ⟨st', hi', hinv'⟩ := streamInv_step hB hvalid hswizRank hposL hdvd hpow2 hHist hScatter hSwiz
            host hgrid hgather hinv hstep
          have hnoInit' := routing_stream_no_initiate_step hinv.pcInv hnoInit hstep
          obtain ⟨rest, g, hrest, hcomp⟩ := ih f' st' hi' (by have := hdec st' hinv'.pcInv; omega) hinv' hnoInit'
          exact ⟨ch :: rest, g, Run.cons hstep hrest, hcomp⟩
        · have hk2_done : st.s2 0 = 21 ∧ st.s2 1 = 21 := by
            have := hinv.pcInv.s2_le 0; have := hinv.pcInv.s2_le 1; omega
          by_cases hcons : ∃ p : Fin gridSize, st.sc p.val p.isLt < 3
          · obtain ⟨⟨p, hp⟩, hlt3⟩ := hcons
            obtain ⟨ch, f', hstep, hdec⟩ := step_cons_one hB hvalid hswizRank hposL hdvd hpow2
              hHist hScatter hSwiz host hgrid hgather hinv hnoInit hk2_done hp hlt3
            obtain ⟨st', hi', hinv'⟩ := streamInv_step hB hvalid hswizRank hposL hdvd hpow2 hHist hScatter hSwiz
              host hgrid hgather hinv hstep
            have hnoInit' := routing_stream_no_initiate_step hinv.pcInv hnoInit hstep
            obtain ⟨rest, g, hrest, hcomp⟩ := ih f' st' hi' (by have := hdec st' hinv'.pcInv; omega) hinv' hnoInit'
            exact ⟨ch :: rest, g, Run.cons hstep hrest, hcomp⟩
          · push Not at hcons
            have hsc3 : ∀ p (hp : p < gridSize), st.sc p hp = 3 := fun p hp => by
              have := hinv.pcInv.sc_le p hp; have h1 := hcons ⟨p, hp⟩; dsimp only at h1; omega
            refine ⟨[], f, Run.nil f, fun a => ?_, fun o ho => by rw [hinv.pcInv.pending_nil] at ho; simp at ho⟩
            by_cases h1 : a = k1Thread rank gridSize 0 ∨ a = k1Thread rank gridSize 1
            · rcases h1 with rfl | rfl
              · rw [hinv.pcInv.pc_k1 0, hk1_done.1]; rfl
              · rw [hinv.pcInv.pc_k1 1, hk1_done.2]; rfl
            · by_cases h2 : a = k2Thread rank gridSize 0 ∨ a = k2Thread rank gridSize 1
              · rcases h2 with rfl | rfl
                · rw [hinv.pcInv.pc_k2 0, hk2_done.1]; rfl
                · rw [hinv.pcInv.pc_k2 1, hk2_done.2]; rfl
              · by_cases h3 : ∃ p < gridSize, a = gridAgent rank p
                · obtain ⟨p, hp, rfl⟩ := h3; rw [hinv.pcInv.pc_cons p hp, hsc3 p hp]; rfl
                · push Not at h1 h2 h3; exact hinv.pcInv.pc_other a h1.1 h1.2 h2.1 h2.2 h3
  intro sched f hrun
  obtain ⟨st, hi, hinv⟩ := streamInv_run hB hvalid hswizRank hposL hdvd hpow2 hHist hScatter hSwiz
    hzero1 hzero2 host hgrid hgather hrun
  exact hrec (stagesMeasure st) f st hi (le_refl _) hinv (routing_stream_no_initiate hrun)

/-- Existence of a reachable post-K2, pre-consumer cut where both routing kernels have completed
and NO consumer CTA has started (`∀ p < gridSize, f.pc (gridAgent rank p) = some (.ready .consStreamWait)`). -/
theorem exists_post_k2_cut
    {cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2
      rank symm reach w σ₀ schedHist schedScatter schedSwiz x r}
    (hB : B.Valid)
    (hvalid : ValidTopkIds cfg (topkOf cfg B rank σ₀))
    (hswizRank : swizRank < cfg.tpSize)
    (hposL : 0 < localTpSize) (hdvd : localTpSize ∣ cfg.tpSize)
    (hpow2 : ntilesPad cfg (topkOf cfg B rank σ₀) ≤ ntilesNextPow2)
    (hHist : IsAtomicSchedule cfg.M schedHist) (hScatter : IsAtomicSchedule cfg.M schedScatter)
    (hSwiz : IsAtomicSchedule (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀)
        (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1) schedSwiz)
    (hzero1 : (σ₀.cell (streamWord1 B rank)).readAs .nat = some 0)
    (hzero2 : (σ₀.cell (streamWord2 B rank)).readAs .nat = some 0)
    (host : HostLaunch (cfg.toShape K bk posBk) BN G N scm scn)
    (hgrid : ∀ p < cfg.numBlockM * ((N + BN - 1) / BN),
      (σ₀.view (gridAgent rank p)).numPids 0 = cfg.numBlockM * ((N + BN - 1) / BN))
    (hgather : Gathered (cfg.toShape K bk posBk) x r (bufOf (σ₀.view (gridAgent rank 0)) B.a sam sak)) :
    let gridSize := cfg.numBlockM * ((N + BN - 1) / BN)
    let l := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w
    ∃ sched f, Run l (l.initial σ₀) sched f ∧
      (∀ i : Fin 2, f.pc (k1Thread rank gridSize i) = none) ∧
      (∀ i : Fin 2, f.pc (k2Thread rank gridSize i) = none) ∧
      (∀ p < gridSize, f.pc (gridAgent rank p) = some (.ready .consStreamWait)) := by
  dsimp only
  let gridSize := cfg.numBlockM * ((N + BN - 1) / BN)
  let l := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val) rank symm reach w
  have hrec : ∀ m (f : Config StreamPC) (st : PCStages gridSize) (hi : HistIdx gridSize),
      (38 - st.s1 0 - st.s1 1) + (42 - st.s2 0 - st.s2 1) ≤ m →
      (∀ p (hp : p < gridSize), st.sc p hp = 0) →
      StreamInvAt cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
        schedHist schedScatter schedSwiz x r f st hi →
      (∀ x ∈ f.trace, ∀ t, x.2 ≠ .initiate t) →
      ∃ rest g, Run l f rest g ∧
        (∀ i : Fin 2, g.pc (k1Thread rank gridSize i) = none) ∧
        (∀ i : Fin 2, g.pc (k2Thread rank gridSize i) = none) ∧
        (∀ p < gridSize, g.pc (gridAgent rank p) = some (.ready .consStreamWait)) := by
    intro m
    induction m with
    | zero =>
      intro f st hi hm hsc0 hinv _
      have h10 := hinv.pcInv.s1_le 0; have h11 := hinv.pcInv.s1_le 1
      have h20 := hinv.pcInv.s2_le 0; have h21 := hinv.pcInv.s2_le 1
      refine ⟨[], f, Run.nil f, fun i => ?_, fun i => ?_, fun p hp => ?_⟩
      · rcases Fin.eq_zero_or_eq_succ i with rfl | ⟨q, rfl⟩
        · rw [hinv.pcInv.pc_k1 0, show st.s1 0 = 19 by omega]; rfl
        · obtain rfl : q = 0 := Subsingleton.elim q 0
          rw [Fin.succ_zero_eq_one, hinv.pcInv.pc_k1 1, show st.s1 1 = 19 by omega]; rfl
      · rcases Fin.eq_zero_or_eq_succ i with rfl | ⟨q, rfl⟩
        · rw [hinv.pcInv.pc_k2 0, show st.s2 0 = 21 by omega]; rfl
        · obtain rfl : q = 0 := Subsingleton.elim q 0
          rw [Fin.succ_zero_eq_one, hinv.pcInv.pc_k2 1, show st.s2 1 = 21 by omega]; rfl
      · rw [hinv.pcInv.pc_cons p hp, hsc0 p hp]; rfl
    | succ m ih =>
      intro f st hi hm hsc0 hinv hnoInit
      by_cases hk1 : st.s1 0 < 19 ∨ st.s1 1 < 19
      · obtain ⟨ch, f', hstep, hcons_eq, hdec⟩ := step_k1_min hinv hnoInit hk1
        obtain ⟨st', hi', hinv'⟩ := streamInv_step hB hvalid hswizRank hposL hdvd hpow2 hHist hScatter hSwiz
          host hgrid hgather hinv hstep
        have hsc0' : ∀ p (hp : p < gridSize), st'.sc p hp = 0 := by
          intro p hp
          have hne_pc : f'.pc (gridAgent rank p) = f.pc (gridAgent rank p) := hcons_eq p hp
          have h := (hinv'.pcInv.pc_cons p hp).symm.trans (hne_pc.trans (hinv.pcInv.pc_cons p hp))
          have e := congrArg pcStageCons h
          rw [pcStageCons_cursor B rank gridSize p (hinv'.pcInv.sc_le p hp),
              pcStageCons_cursor B rank gridSize p (hinv.pcInv.sc_le p hp)] at e
          exact e.trans (hsc0 p hp)
        have hfold_eq : (List.finRange gridSize).foldl (fun acc p => acc + (3 - st'.sc p.val p.isLt)) 0 =
            (List.finRange gridSize).foldl (fun acc p => acc + (3 - st.sc p.val p.isLt)) 0 := by
          congr 1; funext acc p; rw [hsc0' p.val p.isLt, hsc0 p.val p.isLt]
        have hm' : (38 - st'.s1 0 - st'.s1 1) + (42 - st'.s2 0 - st'.s2 1) ≤ m := by
          have := hdec st' hinv'.pcInv; dsimp only [stagesMeasure, gridSize] at this hfold_eq; rw [hfold_eq] at this; omega
        have hnoInit' := routing_stream_no_initiate_step hinv.pcInv hnoInit hstep
        obtain ⟨rest, g, hrest, h1, h2, h3⟩ := ih f' st' hi' hm' hsc0' hinv' hnoInit'
        exact ⟨ch :: rest, g, Run.cons hstep hrest, h1, h2, h3⟩
      · have hk1_done : st.s1 0 = 19 ∧ st.s1 1 = 19 := by
          have := hinv.pcInv.s1_le 0; have := hinv.pcInv.s1_le 1; omega
        by_cases hk2 : st.s2 0 < 21 ∨ st.s2 1 < 21
        · obtain ⟨ch, f', hstep, hcons_eq, hdec⟩ := step_k2_min hinv hnoInit hk1_done hk2
          obtain ⟨st', hi', hinv'⟩ := streamInv_step hB hvalid hswizRank hposL hdvd hpow2 hHist hScatter hSwiz
            host hgrid hgather hinv hstep
          have hsc0' : ∀ p (hp : p < gridSize), st'.sc p hp = 0 := by
            intro p hp
            have hne_pc : f'.pc (gridAgent rank p) = f.pc (gridAgent rank p) := hcons_eq p hp
            have h := (hinv'.pcInv.pc_cons p hp).symm.trans (hne_pc.trans (hinv.pcInv.pc_cons p hp))
            have e := congrArg pcStageCons h
            rw [pcStageCons_cursor B rank gridSize p (hinv'.pcInv.sc_le p hp),
                pcStageCons_cursor B rank gridSize p (hinv.pcInv.sc_le p hp)] at e
            exact e.trans (hsc0 p hp)
          have hfold_eq : (List.finRange gridSize).foldl (fun acc p => acc + (3 - st'.sc p.val p.isLt)) 0 =
              (List.finRange gridSize).foldl (fun acc p => acc + (3 - st.sc p.val p.isLt)) 0 := by
            congr 1; funext acc p; rw [hsc0' p.val p.isLt, hsc0 p.val p.isLt]
          have hm' : (38 - st'.s1 0 - st'.s1 1) + (42 - st'.s2 0 - st'.s2 1) ≤ m := by
            have := hdec st' hinv'.pcInv; dsimp only [stagesMeasure, gridSize] at this hfold_eq; rw [hfold_eq] at this; omega
          have hnoInit' := routing_stream_no_initiate_step hinv.pcInv hnoInit hstep
          obtain ⟨rest, g, hrest, h1, h2, h3⟩ := ih f' st' hi' hm' hsc0' hinv' hnoInit'
          exact ⟨ch :: rest, g, Run.cons hstep hrest, h1, h2, h3⟩
        · have hk2_done : st.s2 0 = 21 ∧ st.s2 1 = 21 := by
            have := hinv.pcInv.s2_le 0; have := hinv.pcInv.s2_le 1; omega
          refine ⟨[], f, Run.nil f, fun i => ?_, fun i => ?_, fun p hp => ?_⟩
          · rcases Fin.eq_zero_or_eq_succ i with rfl | ⟨q, rfl⟩
            · rw [hinv.pcInv.pc_k1 0, hk1_done.1]; rfl
            · obtain rfl : q = 0 := Subsingleton.elim q 0
              rw [Fin.succ_zero_eq_one, hinv.pcInv.pc_k1 1, hk1_done.2]; rfl
          · rcases Fin.eq_zero_or_eq_succ i with rfl | ⟨q, rfl⟩
            · rw [hinv.pcInv.pc_k2 0, hk2_done.1]; rfl
            · obtain rfl : q = 0 := Subsingleton.elim q 0
              rw [Fin.succ_zero_eq_one, hinv.pcInv.pc_k2 1, hk2_done.2]; rfl
          · rw [hinv.pcInv.pc_cons p hp, hsc0 p hp]; rfl
  exact hrec 80 (l.initial σ₀) ⟨fun _ => 0, fun _ => 0, fun _ _ => 0⟩
    ⟨fun _ => 0, fun _ _ => 0, fun _ _ => 0, fun _ => 0,
     fun _ => 0, fun _ => 0, fun _ _ => 0, fun _ _ => 0, fun _ => 0,
     fun _ _ => 0, fun _ _ => 0⟩
    (by simp) (fun _ _ => rfl)
    (streamInv_init cfg K bk posBk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 rank symm reach w σ₀
      schedHist schedScatter schedSwiz x r hzero1 hzero2)
    (by simp [l, Launch.initial, Config.toMachine, Machine.trace])

/-! ## Section 4: Headline Composition Theorems & Trust Pins -/

/-- **Headline Theorem 1 (`#1945`): unified stream-ordered routing-to-consumer launch with ALL FOUR
`h*_mem` premises discharged!**

Models `calc_sorted_gather_index_kernel` (5 phases, 4 CTA `__syncthreads()` `RoundEdge` barriers),
`threadblock_swizzle_ag_moe_kernel` (5 phases, 4 CTA `__syncthreads()` `RoundEdge` barriers),
and the D6 consumer grid (`kernel_consumer_m_parallel_scatter_group_gemm`) inside ONE launch
`routingConsumerLaunch` ordered by signed B3(b) (`same_rank_current_stream_order`) on the rank's
current stream.

Starting from **arbitrary stale routing buffers** (`sorted`, `tiled`, `experts`, `ntiles`, `segS`,
`segE`, scratch) — with ZERO `hsorted_mem`, `htiled_mem`, `hexperts_mem`, or `hntp_mem` premises —
proves `SoundLaunch`, `DRF`, `¬ Fault`, `ImplementsAll` (both the discharged routing tables AND
exact FP16 output `c[t, n] = expected ...` + frame), `CanCompleteFromEveryPrefix`, and `Completes`.

Trust footprint: ONLY **A20 (`d6_fixed_allgather_gathered`)** and **B3(b) (`same_rank_current_stream_order`)**.
Sits **beside** the signed D6 rows (`Consumer.consumer_launch`, `Consumer.consumer_barrier_launch`,
`SwizzleKernel.routing_swizzle_to_consumer_launch`, `SwizzleKernel.routing_swizzle_to_consumer_barrier_launch`). -/
theorem routing_stream_handoff_launch
    (σ₀ : DistState) (rank : Rank) (streamId : Nat)
    (cfg : RoutingConfig) (K bk : Nat) (posBk : 0 < bk)
    (B : StreamBuffers)
    (BN G N sam sak sbe sbk sbn scm scn : Nat)
    (swizRank localTpSize ntilesNextPow2 : Nat)
    (schedHist schedScatter : List (Fin cfg.M))
    (schedSwiz : List (Fin (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀)
        (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1)))
    (x : RankTensor cfg.tpSize (Fin cfg.rows × Fin K)) (r : Fin cfg.tpSize)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (hB : B.Valid)
    (hvalid : ValidTopkIds cfg (topkOf cfg B rank σ₀))
    (hswizRank : swizRank < cfg.tpSize)
    (hposL : 0 < localTpSize) (hdvd : localTpSize ∣ cfg.tpSize)
    (hpow2 : ntilesPad cfg (topkOf cfg B rank σ₀) ≤ ntilesNextPow2)
    (hHist : IsAtomicSchedule cfg.M schedHist)
    (hScatter : IsAtomicSchedule cfg.M schedScatter)
    (hSwiz : IsAtomicSchedule (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀)
        (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1) schedSwiz)
    (hzero1 : (σ₀.cell (streamWord1 B rank)).readAs .nat = some 0)
    (hzero2 : (σ₀.cell (streamWord2 B rank)).readAs .nat = some 0)
    (host : HostLaunch (cfg.toShape K bk posBk) BN G N scm scn)
    (hgrid : ∀ p < cfg.numBlockM * ((N + BN - 1) / BN),
      (σ₀.view (gridAgent rank p)).numPids 0 = cfg.numBlockM * ((N + BN - 1) / BN))
    (hgather : Gathered (cfg.toShape K bk posBk) x r (bufOf (σ₀.view (gridAgent rank 0)) B.a sam sak))
    (gsrc : Assumption.d6_fixed_allgather_gathered)
    (order12 : ∀ i : Fin 2, Assumption.same_rank_current_stream_order
      (use12 rank (cfg.numBlockM * ((N + BN - 1) / BN)) streamId i))
    (order23 : ∀ p, p < cfg.numBlockM * ((N + BN - 1) / BN) →
      Assumption.same_rank_current_stream_order
        (use23 rank (cfg.numBlockM * ((N + BN - 1) / BN)) streamId p)) :
    let g := cfg.toShape K bk posBk
    let res := runRoutingAndSwizzle cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted)
      (staleSwizOf σ₀ rank B) swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwiz
    let l := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w
    SoundLaunch l ∧ DRF l σ₀ ∧ (∀ sched f, Run l (l.initial σ₀) sched f → ¬ Fault l f) ∧
    ImplementsAll l σ₀ (fun f =>
      (∀ p, tbl (f.mem.view (gridAgent rank p)) B.sorted = res.1 ∧
            tbl (f.mem.view (gridAgent rank p)) B.tiled = res.2.tiledM ∧
            tbl (f.mem.view (gridAgent rank p)) B.experts = res.2.expertIds ∧
            tbl (f.mem.view (gridAgent rank p)) B.ntiles 0 = (res.2.ntiles : Int)) ∧
      (∀ (t : Fin g.M) (n : Nat), n < N → f.mem.cell ⟨.global rank, B.c, t.val * scm + n * scn⟩ =
        MemCell.of .fp16 (some (expected g x r (wOf (σ₀.view (gridAgent rank 0)) B.b sbe sbk sbn)
          (topkOf cfg B rank σ₀) t n))) ∧
      (∀ y : Addr, (y.space ≠ .global rank ∨ ¬ WritableRegion B y.region) → f.mem.cell y = σ₀.cell y) ∧
      (∀ y : Addr, y.space = .global rank → y.region = B.c →
        (∀ (t : Fin g.M) (n : Nat), n < N → y ≠ ⟨.global rank, B.c, t.val * scm + n * scn⟩) →
        f.mem.cell y = σ₀.cell y)) ∧
    CanCompleteFromEveryPrefix l σ₀ ∧ Completes l σ₀ := by
  let _ := gsrc
  dsimp only
  have hsound := routingConsumerLaunch_sound cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val) rank symm reach w
  have hdrf := routing_stream_drf (sbe := sbe) (sbk := sbk) (sbn := sbn) (symm := symm) (reach := reach) (w := w)
    hB hvalid hswizRank hposL hdvd hpow2 hHist hScatter hSwiz hzero1 hzero2 host hgrid hgather (order12 0) order23
  have hnf := routing_stream_no_fault (sbe := sbe) (sbk := sbk) (sbn := sbn) (symm := symm) (reach := reach) (w := w)
    hB hvalid hswizRank hposL hdvd hpow2 hHist hScatter hSwiz hzero1 hzero2 host hgrid hgather
  have hcan := routing_stream_canCompleteFromEveryPrefix (sbe := sbe) (sbk := sbk) (sbn := sbn) (symm := symm) (reach := reach) (w := w)
    hB hvalid hswizRank hposL hdvd hpow2 hHist hScatter hSwiz hzero1 hzero2 host hgrid hgather
  have hcomp : Completes (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w) σ₀ := by
    obtain ⟨sched, final, hrun, hdone⟩ := hcan [] _ (Run.nil _)
    exact ⟨sched, final, hrun, hdone, hdrf sched final hrun⟩
  refine ⟨hsound, hdrf, hnf, ⟨⟨hsound, hdrf, hnf⟩, ?_⟩, hcan, hcomp⟩
  intro sched f hrun hdone
  obtain ⟨st, hi, hinv⟩ := streamInv_run hB hvalid hswizRank hposL hdvd hpow2 hHist hScatter hSwiz
    hzero1 hzero2 host hgrid hgather hrun
  have hs10 : st.s1 0 = 19 := by
    have h := (hinv.pcInv.pc_k1 0).symm.trans (hdone.1 _)
    have e := congrArg pcStageK1 h
    rw [pcStageK1_cursor B rank _ 0 (hinv.pcInv.s1_le 0)] at e; exact e
  have hs20 : st.s2 0 = 21 := by
    have h := (hinv.pcInv.pc_k2 0).symm.trans (hdone.1 _)
    have e := congrArg pcStageK2 h
    rw [pcStageK2_cursor B rank _ 0 (hinv.pcInv.s2_le 0)] at e; exact e
  have hsc3 : ∀ p (hp : p < cfg.numBlockM * ((N + BN - 1) / BN)), st.sc p hp = 3 := by
    intro p hp
    have h := (hinv.pcInv.pc_cons p hp).symm.trans (hdone.1 _)
    have e := congrArg pcStageCons h
    rw [pcStageCons_cursor B rank _ p (hinv.pcInv.sc_le p hp)] at e; exact e
  obtain ⟨hS_mem, hT_mem, hE_mem, hN_mem, hroute⟩ :=
    streamInv_discharges_routingTables hB hvalid hswizRank hposL hdvd hpow2 hHist hScatter hSwiz
      hinv (by omega) (by omega)
  refine ⟨fun p => ⟨hS_mem p, hT_mem p, hE_mem p, hN_mem p⟩, fun t n hn => ?_, hinv.frame_nonwritable, ?_⟩
  · obtain ⟨⟨pid, hpid⟩, hst, _⟩ := grid_cell_unique hroute host.layout host.posBN host.posG t.isLt hn
    have hcw := hinv.c_written pid hpid ⟨.global rank, B.c, t.val * scm + n * scn⟩ ⟨rfl, rfl, hst⟩
    rw [if_pos (by rw [hsc3 pid hpid])] at hcw
    exact hcw.trans (expectedCell_eq (cfg.toShape K bk posBk) x r _ (topkOf cfg B rank σ₀) host.layout
      (.global rank) B.c t hn)
  · intro y hsp hc hnot
    refine hinv.frame_c_other y hsp hc (fun p hp hmem => ?_)
    obtain ⟨_, i, hi, j, hj, t, ht, _, hcol, hoff⟩ := hmem.2.2
    rcases y with ⟨sp, rg, o⟩
    simp only at hsp hc hoff; subst hsp hc hoff
    exact hnot ⟨t, ht⟩ _ hcol rfl

/-- **Headline Theorem 2 (`#1945`): direct discharge of ALL FOUR `h*_mem` premises of
`SwizzleKernel.routing_swizzle_to_consumer_launch` and `SwizzleKernel.routing_swizzle_to_consumer_barrier_launch`
at EVERY post-K2 reachable cut of `routingConsumerLaunch`!** -/
theorem routing_stream_handoff_discharges_consumer_launch
    (σ₀ : DistState) (rank : Rank) (streamId : Nat)
    (cfg : RoutingConfig) (K bk : Nat) (posBk : 0 < bk)
    (B : StreamBuffers) (bar : RegionName)
    (BN G N sam sak sbe sbk sbn scm scn : Nat)
    (swizRank localTpSize ntilesNextPow2 : Nat)
    (schedHist schedScatter : List (Fin cfg.M))
    (schedSwiz : List (Fin (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀)
        (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1)))
    (x : RankTensor cfg.tpSize (Fin cfg.rows × Fin K)) (r : Fin cfg.tpSize)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (hB : B.Valid)
    (hvalid : ValidTopkIds cfg (topkOf cfg B rank σ₀))
    (hswizRank : swizRank < cfg.tpSize)
    (hposL : 0 < localTpSize) (hdvd : localTpSize ∣ cfg.tpSize)
    (hpow2 : ntilesPad cfg (topkOf cfg B rank σ₀) ≤ ntilesNextPow2)
    (hHist : IsAtomicSchedule cfg.M schedHist)
    (hScatter : IsAtomicSchedule cfg.M schedScatter)
    (hSwiz : IsAtomicSchedule (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀)
        (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1) schedSwiz)
    (hzero1 : (σ₀.cell (streamWord1 B rank)).readAs .nat = some 0)
    (hzero2 : (σ₀.cell (streamWord2 B rank)).readAs .nat = some 0)
    (host : HostLaunch (cfg.toShape K bk posBk) BN G N scm scn)
    (hgrid : ∀ p < cfg.numBlockM * ((N + BN - 1) / BN),
      (σ₀.view (gridAgent rank p)).numPids 0 = cfg.numBlockM * ((N + BN - 1) / BN))
    (hgather : Gathered (cfg.toShape K bk posBk) x r (bufOf (σ₀.view (gridAgent rank 0)) B.a sam sak))
    (gsrc : Assumption.d6_fixed_allgather_gathered)
    (order12 : ∀ i : Fin 2, Assumption.same_rank_current_stream_order
      (use12 rank (cfg.numBlockM * ((N + BN - 1) / BN)) streamId i))
    (order23 : ∀ p, p < cfg.numBlockM * ((N + BN - 1) / BN) →
      Assumption.same_rank_current_stream_order
        (use23 rank (cfg.numBlockM * ((N + BN - 1) / BN)) streamId p)) :
    let g := cfg.toShape K bk posBk
    let gridSize := cfg.numBlockM * ((N + BN - 1) / BN)
    let res := runRoutingAndSwizzle cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted)
      (staleSwizOf σ₀ rank B) swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwiz
    let lStream := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w
    let lCons := consumerLaunch B.a B.b B.c B.sorted B.experts B.tiled B.ntiles
      cfg.tileSizeM BN g.bk G g.topk g.M N g.K sam sak sbe sbk sbn scm scn rank gridSize symm reach w
    let lBar := barrierLaunch B.a B.b B.c bar B.sorted B.experts B.tiled B.segS B.segE B.ntiles
      cfg.tileSizeM BN g.bk G g.topk g.M N g.K sam sak sbe sbk sbn scm scn rank gridSize symm reach w
    DRF lStream σ₀ ∧
    (∃ sched f, Run lStream (lStream.initial σ₀) sched f ∧
      (∀ i : Fin 2, f.pc (k1Thread rank gridSize i) = none) ∧
      (∀ i : Fin 2, f.pc (k2Thread rank gridSize i) = none) ∧
      (∀ p < gridSize, f.pc (gridAgent rank p) = some (.ready .consStreamWait))) ∧
    (∀ sched f, Run lStream (lStream.initial σ₀) sched f →
      (∀ i : Fin 2, f.pc (k2Thread rank gridSize i) = none) →
      (∀ p < gridSize, f.pc (gridAgent rank p) ≠ none) →
      tbl (f.mem.view (gridAgent rank 0)) B.sorted = res.1 ∧
      tbl (f.mem.view (gridAgent rank 0)) B.tiled = res.2.tiledM ∧
      tbl (f.mem.view (gridAgent rank 0)) B.experts = res.2.expertIds ∧
      tbl (f.mem.view (gridAgent rank 0)) B.ntiles 0 = (res.2.ntiles : Int) ∧
      (SoundLaunch lCons ∧ DRF lCons f.mem ∧ (∀ s fc, Run lCons (lCons.initial f.mem) s fc → ¬ Fault lCons fc) ∧
        ImplementsAll lCons f.mem (fun fc =>
          (∀ (t : Fin g.M) (n : Nat), n < N → fc.mem.cell ⟨.global rank, B.c, t.val * scm + n * scn⟩ =
            MemCell.of .fp16 (some (expected g x r (wOf (σ₀.view (gridAgent rank 0)) B.b sbe sbk sbn)
              (topkOf cfg B rank σ₀) t n))) ∧
          (∀ y : Addr, (∀ (t : Fin g.M) (n : Nat), n < N → y ≠ ⟨.global rank, B.c, t.val * scm + n * scn⟩) →
            fc.mem.cell y = f.mem.cell y)) ∧
        CanCompleteFromEveryPrefix lCons f.mem ∧ Completes lCons f.mem) ∧
      (SoundLaunch lBar ∧ DRF lBar f.mem ∧ (∀ s fb, Run lBar (lBar.initial f.mem) s fb → ¬ Fault lBar fb) ∧
        ImplementsAll lBar f.mem (fun fb =>
          (∀ (t : Fin g.M) (n : Nat), n < N → fb.mem.cell ⟨.global rank, B.c, t.val * scm + n * scn⟩ =
            MemCell.of .fp16 (some (expected g x r (wOf (σ₀.view (gridAgent rank 0)) B.b sbe sbk sbn)
              (topkOf cfg B rank σ₀) t n))) ∧
          (∀ y : Addr, (∀ (t : Fin g.M) (n : Nat), n < N → y ≠ ⟨.global rank, B.c, t.val * scm + n * scn⟩) →
            fb.mem.cell y = f.mem.cell y)) ∧
        CanCompleteFromEveryPrefix lBar f.mem ∧ Completes lBar f.mem)) := by
  dsimp only
  have hdrf := routing_stream_drf (sbe := sbe) (sbk := sbk) (sbn := sbn) (symm := symm) (reach := reach) (w := w)
    hB hvalid hswizRank hposL hdvd hpow2 hHist hScatter hSwiz hzero1 hzero2 host hgrid hgather (order12 0) order23
  have hcut := exists_post_k2_cut (sbe := sbe) (sbk := sbk) (sbn := sbn) (symm := symm) (reach := reach) (w := w)
    hB hvalid hswizRank hposL hdvd hpow2 hHist hScatter hSwiz hzero1 hzero2 host hgrid hgather
  refine ⟨hdrf, hcut, fun sched f hrun hk2_done hcons_pre => ?_⟩
  obtain ⟨st, hi, hinv⟩ := streamInv_run hB hvalid hswizRank hposL hdvd hpow2 hHist hScatter hSwiz
    hzero1 hzero2 host hgrid hgather hrun
  have hs20 : st.s2 0 = 21 := by
    have h := (hinv.pcInv.pc_k2 0).symm.trans (hk2_done 0)
    have e := congrArg pcStageK2 h
    rw [pcStageK2_cursor B rank _ 0 (hinv.pcInv.s2_le 0)] at e; exact e
  have hs10 : 18 ≤ st.s1 0 := hinv.k2_after_k1 0 (by omega) 0
  obtain ⟨hS_mem, hT_mem, hE_mem, hN_mem, _⟩ :=
    streamInv_discharges_routingTables hB hvalid hswizRank hposL hdvd hpow2 hHist hScatter hSwiz
      hinv (by omega) (by omega)
  obtain ⟨hA_eq, hB_eq⟩ := streamInv_buf_w_eq hB hinv 0
  have hgrid_f : ∀ p < cfg.numBlockM * ((N + BN - 1) / BN),
      (f.mem.view (gridAgent rank p)).numPids 0 = cfg.numBlockM * ((N + BN - 1) / BN) := by
    intro p hp
    have hle2 : st.sc p hp ≤ 2 := by
      have hne := hcons_pre p hp
      have hle3 := hinv.pcInv.sc_le p hp
      by_contra hgt; push Not at hgt
      have h3 : st.sc p hp = 3 := by omega
      rw [hinv.pcInv.pc_cons p hp, h3] at hne; exact hne rfl
    have hloc := hinv.cons_local p hp hle2
    rw [← hgrid p hp]; exact (congrArg (fun s => s.numPids 0) hloc).symm
  have hgather_f : Gathered (cfg.toShape K bk posBk) x r (bufOf (f.mem.view (gridAgent rank 0)) B.a sam sak) := by
    rw [hA_eq]; exact hgather
  have hcons := routing_swizzle_to_consumer_launch f.mem rank cfg K bk posBk
    B.a B.b B.c B.sorted B.experts B.tiled B.ntiles
    BN G N sam sak sbe sbk sbn scm scn
    (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted) (staleSwizOf σ₀ rank B)
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwiz x r symm reach w
    hvalid hswizRank hposL hdvd hpow2 hHist hScatter hSwiz
    (hS_mem 0) (hT_mem 0) (hE_mem 0) (hN_mem 0) host hB.launchBuffers hgrid_f hgather_f gsrc
  have hbar := routing_swizzle_to_consumer_barrier_launch f.mem rank cfg K bk posBk
    B.a B.b B.c bar B.sorted B.experts B.tiled B.segS B.segE B.ntiles
    BN G N sam sak sbe sbk sbn scm scn
    (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted) (staleSwizOf σ₀ rank B)
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwiz x r symm reach w
    hvalid hswizRank hposL hdvd hpow2 hHist hScatter hSwiz
    (hS_mem 0) (hT_mem 0) (hE_mem 0) (hN_mem 0) host hB.launchBuffers hgrid_f hgather_f gsrc
  rw [hB_eq] at hcons hbar
  exact ⟨hS_mem 0, hT_mem 0, hE_mem 0, hN_mem 0, hcons, hbar⟩

#axiomsClean routing_stream_drf
#axiomsClean routing_stream_no_fault
#axiomsClean routing_stream_canCompleteFromEveryPrefix
#axiomsClean routing_stream_handoff_launch
#axiomsClean routing_stream_handoff_discharges_consumer_launch

/--
info: Trust assumptions used by routing_stream_handoff_launch:
  d6_fixed_allgather_gathered (semantic source)
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions routing_stream_handoff_launch

/--
info: Trust assumptions used by routing_stream_handoff_discharges_consumer_launch:
  d6_fixed_allgather_gathered (semantic source)
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions routing_stream_handoff_discharges_consumer_launch

/-! ## Section 5: Host-Launch Corollaries Discharging `hpow2` via `ntilesPad_le_hostNtilesNextPow2` -/

/-- **Host-launch corollary of `routing_stream_handoff_launch` without `hpow2`** (`#2031`,
sitting **beside** `routing_stream_handoff_launch` and the unchanged signed D6 rows):
instantiates `NTILES_NEXT_POW_OF_2 := hostNtilesNextPow2 cfg`
(`allgather_group_gemm_fixed.py:216, 230, 255`) and discharges `hpow2` internally via
`ntilesPad_le_hostNtilesNextPow2`.

Trust footprint: ONLY **A20 (`d6_fixed_allgather_gathered`)** and **B3(b)
(`same_rank_current_stream_order`)**. -/
theorem routing_stream_handoff_host_launch
    (σ₀ : DistState) (rank : Rank) (streamId : Nat)
    (cfg : RoutingConfig) (K bk : Nat) (posBk : 0 < bk)
    (B : StreamBuffers)
    (BN G N sam sak sbe sbk sbn scm scn : Nat)
    (swizRank localTpSize : Nat)
    (schedHist schedScatter : List (Fin cfg.M))
    (schedSwiz : List (Fin (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀)
        (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1)))
    (x : RankTensor cfg.tpSize (Fin cfg.rows × Fin K)) (r : Fin cfg.tpSize)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (hB : B.Valid)
    (hvalid : ValidTopkIds cfg (topkOf cfg B rank σ₀))
    (hswizRank : swizRank < cfg.tpSize)
    (hposL : 0 < localTpSize) (hdvd : localTpSize ∣ cfg.tpSize)
    (hHist : IsAtomicSchedule cfg.M schedHist)
    (hScatter : IsAtomicSchedule cfg.M schedScatter)
    (hSwiz : IsAtomicSchedule (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀)
        (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1) schedSwiz)
    (hzero1 : (σ₀.cell (streamWord1 B rank)).readAs .nat = some 0)
    (hzero2 : (σ₀.cell (streamWord2 B rank)).readAs .nat = some 0)
    (host : HostLaunch (cfg.toShape K bk posBk) BN G N scm scn)
    (hgrid : ∀ p < cfg.numBlockM * ((N + BN - 1) / BN),
      (σ₀.view (gridAgent rank p)).numPids 0 = cfg.numBlockM * ((N + BN - 1) / BN))
    (hgather : Gathered (cfg.toShape K bk posBk) x r (bufOf (σ₀.view (gridAgent rank 0)) B.a sam sak))
    (gsrc : Assumption.d6_fixed_allgather_gathered)
    (order12 : ∀ i : Fin 2, Assumption.same_rank_current_stream_order
      (use12 rank (cfg.numBlockM * ((N + BN - 1) / BN)) streamId i))
    (order23 : ∀ p, p < cfg.numBlockM * ((N + BN - 1) / BN) →
      Assumption.same_rank_current_stream_order
        (use23 rank (cfg.numBlockM * ((N + BN - 1) / BN)) streamId p)) :
    let g := cfg.toShape K bk posBk
    let res := runRoutingAndSwizzle cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted)
      (staleSwizOf σ₀ rank B) swizRank localTpSize (hostNtilesNextPow2 cfg) schedHist schedScatter schedSwiz
    let l := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize (hostNtilesNextPow2 cfg) schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w
    SoundLaunch l ∧ DRF l σ₀ ∧ (∀ sched f, Run l (l.initial σ₀) sched f → ¬ Fault l f) ∧
    ImplementsAll l σ₀ (fun f =>
      (∀ p, tbl (f.mem.view (gridAgent rank p)) B.sorted = res.1 ∧
            tbl (f.mem.view (gridAgent rank p)) B.tiled = res.2.tiledM ∧
            tbl (f.mem.view (gridAgent rank p)) B.experts = res.2.expertIds ∧
            tbl (f.mem.view (gridAgent rank p)) B.ntiles 0 = (res.2.ntiles : Int)) ∧
      (∀ (t : Fin g.M) (n : Nat), n < N → f.mem.cell ⟨.global rank, B.c, t.val * scm + n * scn⟩ =
        MemCell.of .fp16 (some (expected g x r (wOf (σ₀.view (gridAgent rank 0)) B.b sbe sbk sbn)
          (topkOf cfg B rank σ₀) t n))) ∧
      (∀ y : Addr, (y.space ≠ .global rank ∨ ¬ WritableRegion B y.region) → f.mem.cell y = σ₀.cell y) ∧
      (∀ y : Addr, y.space = .global rank → y.region = B.c →
        (∀ (t : Fin g.M) (n : Nat), n < N → y ≠ ⟨.global rank, B.c, t.val * scm + n * scn⟩) →
        f.mem.cell y = σ₀.cell y)) ∧
    CanCompleteFromEveryPrefix l σ₀ ∧ Completes l σ₀ :=
  routing_stream_handoff_launch σ₀ rank streamId cfg K bk posBk B
    BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize (hostNtilesNextPow2 cfg)
    schedHist schedScatter schedSwiz x r symm reach w
    hB hvalid hswizRank hposL hdvd (ntilesPad_le_hostNtilesNextPow2 cfg (topkOf cfg B rank σ₀) hvalid)
    hHist hScatter hSwiz hzero1 hzero2 host hgrid hgather gsrc order12 order23

/-- **Host-launch corollary of `routing_stream_handoff_discharges_consumer_launch` without `hpow2`**
(`#2031`, sitting **beside** `routing_stream_handoff_discharges_consumer_launch` and the unchanged
signed D6 rows): instantiates `NTILES_NEXT_POW_OF_2 := hostNtilesNextPow2 cfg` and discharges
`hpow2` internally via `ntilesPad_le_hostNtilesNextPow2`, firing both
`SwizzleKernel.routing_swizzle_to_consumer_launch` and
`SwizzleKernel.routing_swizzle_to_consumer_barrier_launch` at every post-K2 pre-consumer cut.

Trust footprint: ONLY **A20 (`d6_fixed_allgather_gathered`)** and **B3(b)
(`same_rank_current_stream_order`)**. -/
theorem routing_stream_handoff_host_discharges_consumer_launch
    (σ₀ : DistState) (rank : Rank) (streamId : Nat)
    (cfg : RoutingConfig) (K bk : Nat) (posBk : 0 < bk)
    (B : StreamBuffers) (bar : RegionName)
    (BN G N sam sak sbe sbk sbn scm scn : Nat)
    (swizRank localTpSize : Nat)
    (schedHist schedScatter : List (Fin cfg.M))
    (schedSwiz : List (Fin (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀)
        (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1)))
    (x : RankTensor cfg.tpSize (Fin cfg.rows × Fin K)) (r : Fin cfg.tpSize)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (hB : B.Valid)
    (hvalid : ValidTopkIds cfg (topkOf cfg B rank σ₀))
    (hswizRank : swizRank < cfg.tpSize)
    (hposL : 0 < localTpSize) (hdvd : localTpSize ∣ cfg.tpSize)
    (hHist : IsAtomicSchedule cfg.M schedHist)
    (hScatter : IsAtomicSchedule cfg.M schedScatter)
    (hSwiz : IsAtomicSchedule (ntilesFrom cfg
      (runCalcSortedGatherIndex cfg (topkOf cfg B rank σ₀)
        (readCellInt σ₀ rank B.sorted) schedHist schedScatter).1) schedSwiz)
    (hzero1 : (σ₀.cell (streamWord1 B rank)).readAs .nat = some 0)
    (hzero2 : (σ₀.cell (streamWord2 B rank)).readAs .nat = some 0)
    (host : HostLaunch (cfg.toShape K bk posBk) BN G N scm scn)
    (hgrid : ∀ p < cfg.numBlockM * ((N + BN - 1) / BN),
      (σ₀.view (gridAgent rank p)).numPids 0 = cfg.numBlockM * ((N + BN - 1) / BN))
    (hgather : Gathered (cfg.toShape K bk posBk) x r (bufOf (σ₀.view (gridAgent rank 0)) B.a sam sak))
    (gsrc : Assumption.d6_fixed_allgather_gathered)
    (order12 : ∀ i : Fin 2, Assumption.same_rank_current_stream_order
      (use12 rank (cfg.numBlockM * ((N + BN - 1) / BN)) streamId i))
    (order23 : ∀ p, p < cfg.numBlockM * ((N + BN - 1) / BN) →
      Assumption.same_rank_current_stream_order
        (use23 rank (cfg.numBlockM * ((N + BN - 1) / BN)) streamId p)) :
    let g := cfg.toShape K bk posBk
    let gridSize := cfg.numBlockM * ((N + BN - 1) / BN)
    let res := runRoutingAndSwizzle cfg (topkOf cfg B rank σ₀) (readCellInt σ₀ rank B.sorted)
      (staleSwizOf σ₀ rank B) swizRank localTpSize (hostNtilesNextPow2 cfg) schedHist schedScatter schedSwiz
    let lStream := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize (hostNtilesNextPow2 cfg) schedHist schedScatter (schedSwiz.map Fin.val)
      rank symm reach w
    let lCons := consumerLaunch B.a B.b B.c B.sorted B.experts B.tiled B.ntiles
      cfg.tileSizeM BN g.bk G g.topk g.M N g.K sam sak sbe sbk sbn scm scn rank gridSize symm reach w
    let lBar := barrierLaunch B.a B.b B.c bar B.sorted B.experts B.tiled B.segS B.segE B.ntiles
      cfg.tileSizeM BN g.bk G g.topk g.M N g.K sam sak sbe sbk sbn scm scn rank gridSize symm reach w
    DRF lStream σ₀ ∧
    (∃ sched f, Run lStream (lStream.initial σ₀) sched f ∧
      (∀ i : Fin 2, f.pc (k1Thread rank gridSize i) = none) ∧
      (∀ i : Fin 2, f.pc (k2Thread rank gridSize i) = none) ∧
      (∀ p < gridSize, f.pc (gridAgent rank p) = some (.ready .consStreamWait))) ∧
    (∀ sched f, Run lStream (lStream.initial σ₀) sched f →
      (∀ i : Fin 2, f.pc (k2Thread rank gridSize i) = none) →
      (∀ p < gridSize, f.pc (gridAgent rank p) ≠ none) →
      tbl (f.mem.view (gridAgent rank 0)) B.sorted = res.1 ∧
      tbl (f.mem.view (gridAgent rank 0)) B.tiled = res.2.tiledM ∧
      tbl (f.mem.view (gridAgent rank 0)) B.experts = res.2.expertIds ∧
      tbl (f.mem.view (gridAgent rank 0)) B.ntiles 0 = (res.2.ntiles : Int) ∧
      (SoundLaunch lCons ∧ DRF lCons f.mem ∧ (∀ s fc, Run lCons (lCons.initial f.mem) s fc → ¬ Fault lCons fc) ∧
        ImplementsAll lCons f.mem (fun fc =>
          (∀ (t : Fin g.M) (n : Nat), n < N → fc.mem.cell ⟨.global rank, B.c, t.val * scm + n * scn⟩ =
            MemCell.of .fp16 (some (expected g x r (wOf (σ₀.view (gridAgent rank 0)) B.b sbe sbk sbn)
              (topkOf cfg B rank σ₀) t n))) ∧
          (∀ y : Addr, (∀ (t : Fin g.M) (n : Nat), n < N → y ≠ ⟨.global rank, B.c, t.val * scm + n * scn⟩) →
            fc.mem.cell y = f.mem.cell y)) ∧
        CanCompleteFromEveryPrefix lCons f.mem ∧ Completes lCons f.mem) ∧
      (SoundLaunch lBar ∧ DRF lBar f.mem ∧ (∀ s fb, Run lBar (lBar.initial f.mem) s fb → ¬ Fault lBar fb) ∧
        ImplementsAll lBar f.mem (fun fb =>
          (∀ (t : Fin g.M) (n : Nat), n < N → fb.mem.cell ⟨.global rank, B.c, t.val * scm + n * scn⟩ =
            MemCell.of .fp16 (some (expected g x r (wOf (σ₀.view (gridAgent rank 0)) B.b sbe sbk sbn)
              (topkOf cfg B rank σ₀) t n))) ∧
          (∀ y : Addr, (∀ (t : Fin g.M) (n : Nat), n < N → y ≠ ⟨.global rank, B.c, t.val * scm + n * scn⟩) →
            fb.mem.cell y = f.mem.cell y)) ∧
        CanCompleteFromEveryPrefix lBar f.mem ∧ Completes lBar f.mem)) :=
  routing_stream_handoff_discharges_consumer_launch σ₀ rank streamId cfg K bk posBk B bar
    BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize (hostNtilesNextPow2 cfg)
    schedHist schedScatter schedSwiz x r symm reach w
    hB hvalid hswizRank hposL hdvd (ntilesPad_le_hostNtilesNextPow2 cfg (topkOf cfg B rank σ₀) hvalid)
    hHist hScatter hSwiz hzero1 hzero2 host hgrid hgather gsrc order12 order23

#axiomsClean routing_stream_handoff_host_launch
#axiomsClean routing_stream_handoff_host_discharges_consumer_launch

/--
info: Trust assumptions used by routing_stream_handoff_host_launch:
  d6_fixed_allgather_gathered (semantic source)
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions routing_stream_handoff_host_launch

/--
info: Trust assumptions used by routing_stream_handoff_host_discharges_consumer_launch:
  d6_fixed_allgather_gathered (semantic source)
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions routing_stream_handoff_host_discharges_consumer_launch

end VeriTile.Bench.MoeAGGroupGemm.StreamHandoff

-- DL-32 D4/D6 sign (owner list 62 item 5): statement surface of each signed row.
#stmtSurfaceSubset VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.routing_stream_handoff_launch ⊆
  [VeriTile.Bench.MoeAGGroupGemm.Consumer.HostLaunch, VeriTile.Bench.MoeAGGroupGemm.Consumer.bufOf,
   VeriTile.Bench.MoeAGGroupGemm.Consumer.tbl, VeriTile.Bench.MoeAGGroupGemm.Consumer.wOf,
   VeriTile.Bench.MoeAGGroupGemm.Gathered, VeriTile.Bench.MoeAGGroupGemm.Routing.Hist,
   VeriTile.Bench.MoeAGGroupGemm.Routing.IsAtomicSchedule,
   VeriTile.Bench.MoeAGGroupGemm.Routing.RoutingConfig,
   VeriTile.Bench.MoeAGGroupGemm.Routing.RoutingConfig.M,
   VeriTile.Bench.MoeAGGroupGemm.Routing.RoutingConfig.numBlockM,
   VeriTile.Bench.MoeAGGroupGemm.Routing.RoutingConfig.rows,
   VeriTile.Bench.MoeAGGroupGemm.Routing.RoutingConfig.toShape,
   VeriTile.Bench.MoeAGGroupGemm.Routing.RoutingConfig.tpSize,
   VeriTile.Bench.MoeAGGroupGemm.Routing.ValidTopkIds,
   VeriTile.Bench.MoeAGGroupGemm.Routing.ntilesPad,
   VeriTile.Bench.MoeAGGroupGemm.Routing.runCalcSortedGatherIndex,
   VeriTile.Bench.MoeAGGroupGemm.Shape, VeriTile.Bench.MoeAGGroupGemm.Shape.M,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.StreamBuffers,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.StreamBuffers.Valid,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.StreamBuffers.a,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.StreamBuffers.b,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.StreamBuffers.c,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.StreamBuffers.experts,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.StreamBuffers.ntiles,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.StreamBuffers.sorted,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.StreamBuffers.tiled,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.StreamPC,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.WritableRegion,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.readCellInt,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.routingConsumerLaunch,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.staleSwizOf,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.streamWord1,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.streamWord2,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.topkOf,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.use12,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.use23,
   VeriTile.Bench.MoeAGGroupGemm.Swizzle.SwizzleOutputs,
   VeriTile.Bench.MoeAGGroupGemm.Swizzle.SwizzleOutputs.expertIds,
   VeriTile.Bench.MoeAGGroupGemm.Swizzle.SwizzleOutputs.ntiles,
   VeriTile.Bench.MoeAGGroupGemm.Swizzle.SwizzleOutputs.tiledM,
   VeriTile.Bench.MoeAGGroupGemm.Swizzle.ntilesFrom,
   VeriTile.Bench.MoeAGGroupGemm.Swizzle.runRoutingAndSwizzle,
   VeriTile.Bench.MoeAGGroupGemm.expected, VeriTile.Bench.T04.Proofs.QuantFinalMemory.gridAgent,
   VeriTile.Dist.Addr, VeriTile.Dist.Addr.mk, VeriTile.Dist.Addr.region, VeriTile.Dist.Addr.space,
   VeriTile.Dist.Assumption.d6_fixed_allgather_gathered,
   VeriTile.Dist.Assumption.same_rank_current_stream_order,
   VeriTile.Dist.CanCompleteFromEveryPrefix, VeriTile.Dist.CellWrites, VeriTile.Dist.Completes,
   VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine, VeriTile.Dist.DRF,
   VeriTile.Dist.DistState, VeriTile.Dist.DistState.cell, VeriTile.Dist.DistState.view,
   VeriTile.Dist.Fault, VeriTile.Dist.ImplementsAll, VeriTile.Dist.Launch,
   VeriTile.Dist.Launch.initial, VeriTile.Dist.Machine.mem, VeriTile.Dist.Rank,
   VeriTile.Dist.RankTensor, VeriTile.Dist.Run, VeriTile.Dist.Schedule, VeriTile.Dist.ShmemReach,
   VeriTile.Dist.SoundLaunch, VeriTile.Dist.Space, VeriTile.Dist.Space.global,
   VeriTile.Triton.BlockState.numPids, VeriTile.Triton.MemCell, VeriTile.Triton.MemCell.of,
   VeriTile.Triton.MemCell.readAs, VeriTile.Triton.RegionName, VeriTile.Triton.TileCarrier,
   VeriTile.Triton.TileDType.fp16, VeriTile.Triton.TileDType.nat]

#stmtSurfaceSubset VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.routing_stream_handoff_discharges_consumer_launch ⊆
  [VeriTile.Bench.MoeAGGroupGemm.Consumer.BarrierPC,
   VeriTile.Bench.MoeAGGroupGemm.Consumer.HostLaunch,
   VeriTile.Bench.MoeAGGroupGemm.Consumer.barrierLaunch,
   VeriTile.Bench.MoeAGGroupGemm.Consumer.bufOf,
   VeriTile.Bench.MoeAGGroupGemm.Consumer.consumerLaunch,
   VeriTile.Bench.MoeAGGroupGemm.Consumer.tbl, VeriTile.Bench.MoeAGGroupGemm.Consumer.wOf,
   VeriTile.Bench.MoeAGGroupGemm.Gathered, VeriTile.Bench.MoeAGGroupGemm.Routing.Hist,
   VeriTile.Bench.MoeAGGroupGemm.Routing.IsAtomicSchedule,
   VeriTile.Bench.MoeAGGroupGemm.Routing.RoutingConfig,
   VeriTile.Bench.MoeAGGroupGemm.Routing.RoutingConfig.M,
   VeriTile.Bench.MoeAGGroupGemm.Routing.RoutingConfig.numBlockM,
   VeriTile.Bench.MoeAGGroupGemm.Routing.RoutingConfig.rows,
   VeriTile.Bench.MoeAGGroupGemm.Routing.RoutingConfig.tileSizeM,
   VeriTile.Bench.MoeAGGroupGemm.Routing.RoutingConfig.toShape,
   VeriTile.Bench.MoeAGGroupGemm.Routing.RoutingConfig.tpSize,
   VeriTile.Bench.MoeAGGroupGemm.Routing.ValidTopkIds,
   VeriTile.Bench.MoeAGGroupGemm.Routing.ntilesPad,
   VeriTile.Bench.MoeAGGroupGemm.Routing.runCalcSortedGatherIndex,
   VeriTile.Bench.MoeAGGroupGemm.Shape, VeriTile.Bench.MoeAGGroupGemm.Shape.K,
   VeriTile.Bench.MoeAGGroupGemm.Shape.M, VeriTile.Bench.MoeAGGroupGemm.Shape.bk,
   VeriTile.Bench.MoeAGGroupGemm.Shape.topk,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.StreamBuffers,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.StreamBuffers.Valid,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.StreamBuffers.a,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.StreamBuffers.b,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.StreamBuffers.c,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.StreamBuffers.experts,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.StreamBuffers.ntiles,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.StreamBuffers.segE,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.StreamBuffers.segS,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.StreamBuffers.sorted,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.StreamBuffers.tiled,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.StreamPC,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.StreamPC.consStreamWait,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.k1Thread,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.k2Thread,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.readCellInt,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.routingConsumerLaunch,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.staleSwizOf,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.streamWord1,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.streamWord2,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.topkOf,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.use12,
   VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.use23,
   VeriTile.Bench.MoeAGGroupGemm.Swizzle.SwizzleOutputs,
   VeriTile.Bench.MoeAGGroupGemm.Swizzle.SwizzleOutputs.expertIds,
   VeriTile.Bench.MoeAGGroupGemm.Swizzle.SwizzleOutputs.ntiles,
   VeriTile.Bench.MoeAGGroupGemm.Swizzle.SwizzleOutputs.tiledM,
   VeriTile.Bench.MoeAGGroupGemm.Swizzle.ntilesFrom,
   VeriTile.Bench.MoeAGGroupGemm.Swizzle.runRoutingAndSwizzle,
   VeriTile.Bench.MoeAGGroupGemm.expected, VeriTile.Bench.T04.Proofs.QuantFinalMemory.gridAgent,
   VeriTile.Dist.Addr, VeriTile.Dist.Addr.mk, VeriTile.Dist.Assumption.d6_fixed_allgather_gathered,
   VeriTile.Dist.Assumption.same_rank_current_stream_order,
   VeriTile.Dist.CanCompleteFromEveryPrefix, VeriTile.Dist.CellWrites, VeriTile.Dist.Completes,
   VeriTile.Dist.Config, VeriTile.Dist.Config.pc, VeriTile.Dist.Config.toMachine,
   VeriTile.Dist.Cursor, VeriTile.Dist.Cursor.ready, VeriTile.Dist.DRF, VeriTile.Dist.DistState,
   VeriTile.Dist.DistState.cell, VeriTile.Dist.DistState.view, VeriTile.Dist.Fault,
   VeriTile.Dist.ImplementsAll, VeriTile.Dist.Launch, VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Machine.mem, VeriTile.Dist.Rank, VeriTile.Dist.RankTensor, VeriTile.Dist.Run,
   VeriTile.Dist.Schedule, VeriTile.Dist.ShmemReach, VeriTile.Dist.SoundLaunch,
   VeriTile.Dist.Space.global, VeriTile.Triton.BlockState.numPids, VeriTile.Triton.MemCell,
   VeriTile.Triton.MemCell.of, VeriTile.Triton.MemCell.readAs, VeriTile.Triton.RegionName,
   VeriTile.Triton.TileCarrier, VeriTile.Triton.TileDType.fp16, VeriTile.Triton.TileDType.nat]
