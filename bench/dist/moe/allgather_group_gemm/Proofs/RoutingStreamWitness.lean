import bench.dist.moe.allgather_group_gemm.Proofs.RoutingStreamHandoff

/-!
# D6 Routing-to-Consumer Stream Handoff: Concrete Instance & Must-Fail Negatives (`#1945`, `#2031`)

Provides:
1. **`demo_routing_stream_handoff`** and **`demo_routing_stream_handoff_host`** (without `hpow2`,
   via `routing_stream_handoff_host_launch` / `ntilesPad_le_hostNtilesNextPow2`): non-vacuous
   concrete end-to-end instances on `demoCfg` starting from stale routing buffers (`sorted = 99`,
   `experts/tiled/segS/segE = 77`, `ntiles = 0`, scratch `= 55`, stale output `c = 999`), crossing
   all 8 intra-CTA `__syncthreads()` `RoundEdge` barriers and both B3(b) stream handoffs, yielding
   non-identity `tiled_m = [1, 0, 2]`, `ntiles = 3`, and exact nonzero FP16 consumer output
   `c = [2, 3, 4, 10]`.
   Trust footprint: ONLY **A20 (`d6_fixed_allgather_gathered`)** and **B3(b)
   (`same_rank_current_stream_order`)**.
2. **`dropped_k1_phase_barrier_not_drf`**: must-fail negative control dropping K1's 4th CTA
   `__syncthreads()` barrier (`.phase k1Cta 3`, between Phase 4 padding and Phase 5 scatter) —
   constructs a reachable `Run` on `demoCfg` exhibiting BOTH a `DataRace` (`¬ DRF`) on `sorted[2]`
   and corrupted routing handoff (`sorted[0] = -1 ≠ 0`). Trust assumptions: `none`.
3. **`dropped_stream_order_not_drf`**: must-fail negative control dropping consumer CTA 0's
   B3(b) `same_rank_current_stream_order` wait (`streamAcq book2`) — constructs a reachable `Run`
   on `demoCfg` exhibiting BOTH a `DataRace` (`¬ DRF`) on `ntiles[0]` and corrupted consumer
   output (`c[0] = 999 ≠ 2` after CTA 0 completes). Trust assumptions: `none`.
4. **`dropped_k1_to_k2_stream_order_not_drf`**: must-fail negative control dropping K2's
   B3(b) `same_rank_current_stream_order` wait (`streamAcq book1`) while retaining unconditional
   `SoundLaunch` (`routingConsumerLaunchNoStream1_sound`) — constructs a reachable `Run` on
   `demoCfg` exhibiting BOTH a `DataRace` (`¬ DRF`) on K1→K2 handoff buffer `hist[0]` and
   corrupted K2 swizzle output (`ntiles[0] = 110 ≠ 3 = demoSwizRes.2.ntiles`).
   Trust assumptions: `none`.
-/

namespace VeriTile.Bench.MoeAGGroupGemm.StreamHandoff

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T04.Proofs.QuantFinalMemory
open VeriTile.Dist.CurrentStreamOrder
open VeriTile.Bench.MoeAGGroupGemm VeriTile.Bench.MoeAGGroupGemm.Consumer
open VeriTile.Bench.MoeAGGroupGemm.Routing VeriTile.Bench.MoeAGGroupGemm.Swizzle

set_option linter.unusedSimpArgs false

/-! ## Section 1: Concrete `demoCfg` Layout & Stale Initial State -/

/-- Concrete 22-region buffer layout for the `demoCfg` end-to-end stream handoff instance. -/
def demoStreamBuffers : StreamBuffers where
  a := ⟨"a"⟩
  b := ⟨"b"⟩
  c := ⟨"c"⟩
  sorted := ⟨"sorted"⟩
  experts := ⟨"experts"⟩
  tiled := ⟨"tiled"⟩
  ntiles := ⟨"ntiles"⟩
  topk := ⟨"topk_ids"⟩
  hist := ⟨"k1_hist"⟩
  padAcc := ⟨"k1_pad_acc"⟩
  rankAcc := ⟨"k1_rank_acc"⟩
  mpad := ⟨"k1_mpad"⟩
  swizRankAcc := ⟨"k2_rank_acc"⟩
  ntilesAcc := ⟨"k2_ntiles_acc"⟩
  ntilesTmp := ⟨"k2_ntiles_tmp"⟩
  stageHist := ⟨"k2_stage_hist"⟩
  offInStage := ⟨"k2_off_in_stage"⟩
  stageAcc := ⟨"k2_stage_acc"⟩
  segS := ⟨"segment_start"⟩
  segE := ⟨"segment_end"⟩
  stream1 := ⟨"stream_k1_to_k2"⟩
  stream2 := ⟨"stream_k2_to_cons"⟩

theorem demoStreamBuffers_valid : demoStreamBuffers.Valid := by
  refine ⟨?_, by decide⟩
  intro r hr
  simp only [StreamBuffers.allRegions, demoStreamBuffers,
    List.mem_cons, List.not_mem_nil, or_false] at hr
  rcases hr with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl <;>
    (unfold PlainRegion; decide)

/-- Stale initial memory for `demoCfg`:
- `a[o] = o + 2`, `b[0] = 1`, `b[1] = 2`, `topk[o] = demoTopkIds o`
- `c[o] = 999` (stale output sentinel!)
- `sorted[o] = 99` (`demoStale`), `experts/tiled/segS/segE[o] = 77` (`demoSwizStale`), `ntiles[o] = 0`
- all K1/K2 scratch buffers initialized to stale `55`
- stream bookkeeping words `stream1` and `stream2` initialized to `.nat 0`. -/
noncomputable def demoStreamMem (r : RegionName) (o : Nat) : MemCell :=
  if r = demoStreamBuffers.a then MemCell.of .fp16 (some ((o : ℝ) + 2))
  else if r = demoStreamBuffers.b then MemCell.of .fp16 (some (if o = 0 then 1 else 2))
  else if r = demoStreamBuffers.c then MemCell.of .fp16 (some 999)
  else if r = demoStreamBuffers.topk then MemCell.of .int (demoTopkIds o : Int)
  else if r = demoStreamBuffers.sorted then MemCell.of .int (demoStale o)
  else if r = demoStreamBuffers.experts then MemCell.of .int (demoSwizStale.expertIds o)
  else if r = demoStreamBuffers.tiled then MemCell.of .int (demoSwizStale.tiledM o)
  else if r = demoStreamBuffers.segS then MemCell.of .int (demoSwizStale.segmentStart o)
  else if r = demoStreamBuffers.segE then MemCell.of .int (demoSwizStale.segmentEnd o)
  else if r = demoStreamBuffers.ntiles then MemCell.of .int 0
  else if r = demoStreamBuffers.stream1 then MemCell.of .nat 0
  else if r = demoStreamBuffers.stream2 then MemCell.of .nat 0
  else MemCell.of .int 55

noncomputable def demoStreamBlockState : BlockState :=
  { (default : BlockState) with
    mem := demoStreamMem
    numPids := fun _ => 3 }

noncomputable def demoStreamInitState : DistState :=
  DistState.single demoStreamBlockState

private theorem demoInit_cell (r : RegionName) (hr : PlainRegion r) (o : Nat) :
    demoStreamInitState.cell ⟨.global 0, r, o⟩ = demoStreamMem r o := by
  unfold demoStreamInitState
  rw [← view_mem_plain (DistState.single demoStreamBlockState) 0 0 hr o,
    view_single_mem demoStreamBlockState]
  rfl

private theorem demoInit_topk :
    topkOf demoCfg demoStreamBuffers 0 demoStreamInitState = demoTopkIds := by
  funext t
  unfold topkOf readCellNat readCellInt cellInt
  rw [demoInit_cell demoStreamBuffers.topk (demoStreamBuffers_valid.plain _ (by simp [StreamBuffers.allRegions]))]
  by_cases ht : t < demoCfg.M
  · simp only [ht, ↓reduceIte, demoStreamMem, demoStreamBuffers, MemCell.of, MemCell.readAs]
    change ((demoTopkIds t : Int)).toNat = demoTopkIds t
    exact Int.toNat_natCast _
  · simp only [ht, ↓reduceIte]
    have h4 : ¬ t = 3 := by simp only [demoCfg, RoutingConfig.M] at ht; omega
    simp [demoTopkIds, h4]

private theorem demoInit_sorted :
    readCellInt demoStreamInitState 0 demoStreamBuffers.sorted = demoStale := by
  funext o
  unfold readCellInt cellInt
  rw [demoInit_cell demoStreamBuffers.sorted (demoStreamBuffers_valid.plain _ (by simp [StreamBuffers.allRegions]))]
  simp [demoStreamMem, demoStreamBuffers, MemCell.of, MemCell.readAs]

private theorem demoInit_staleSwiz :
    staleSwizOf demoStreamInitState 0 demoStreamBuffers = demoSwizStale := by
  have he : readCellInt demoStreamInitState 0 demoStreamBuffers.experts = demoSwizStale.expertIds := by
    funext o; unfold readCellInt cellInt
    rw [demoInit_cell demoStreamBuffers.experts (demoStreamBuffers_valid.plain _ (by simp [StreamBuffers.allRegions]))]
    simp [demoStreamMem, demoStreamBuffers, demoSwizStale, MemCell.of, MemCell.readAs]
  have ht : readCellInt demoStreamInitState 0 demoStreamBuffers.tiled = demoSwizStale.tiledM := by
    funext o; unfold readCellInt cellInt
    rw [demoInit_cell demoStreamBuffers.tiled (demoStreamBuffers_valid.plain _ (by simp [StreamBuffers.allRegions]))]
    simp [demoStreamMem, demoStreamBuffers, demoSwizStale, MemCell.of, MemCell.readAs]
  have hs : readCellInt demoStreamInitState 0 demoStreamBuffers.segS = demoSwizStale.segmentStart := by
    funext o; unfold readCellInt cellInt
    rw [demoInit_cell demoStreamBuffers.segS (demoStreamBuffers_valid.plain _ (by simp [StreamBuffers.allRegions]))]
    simp [demoStreamMem, demoStreamBuffers, demoSwizStale, MemCell.of, MemCell.readAs]
  have hse : readCellInt demoStreamInitState 0 demoStreamBuffers.segE = demoSwizStale.segmentEnd := by
    funext o; unfold readCellInt cellInt
    rw [demoInit_cell demoStreamBuffers.segE (demoStreamBuffers_valid.plain _ (by simp [StreamBuffers.allRegions]))]
    simp [demoStreamMem, demoStreamBuffers, demoSwizStale, MemCell.of, MemCell.readAs]
  cases h : demoSwizStale with
  | mk a b c d =>
    unfold staleSwizOf
    rw [h] at he ht hs hse
    dsimp only at he ht hs hse
    rw [he, ht, hs, hse]

private theorem demoInit_zero1 :
    (demoStreamInitState.cell (streamWord1 demoStreamBuffers 0)).readAs .nat = some 0 := by
  unfold streamWord1
  rw [demoInit_cell demoStreamBuffers.stream1 (demoStreamBuffers_valid.plain _ (by simp [StreamBuffers.allRegions]))]
  simp [demoStreamMem, demoStreamBuffers, MemCell.of, MemCell.readAs]

private theorem demoInit_zero2 :
    (demoStreamInitState.cell (streamWord2 demoStreamBuffers 0)).readAs .nat = some 0 := by
  unfold streamWord2
  rw [demoInit_cell demoStreamBuffers.stream2 (demoStreamBuffers_valid.plain _ (by simp [StreamBuffers.allRegions]))]
  simp [demoStreamMem, demoStreamBuffers, MemCell.of, MemCell.readAs]

private theorem demoInit_memVal_a (o : Nat) :
    memVal demoStreamBlockState demoStreamBuffers.a o = (o : ℝ) + 2 := by
  simp [memVal, BlockState.readMemValue, BlockState.readMemAs, demoStreamBlockState, demoStreamMem]
  rfl

private theorem demoInit_memVal_b (o : Nat) :
    memVal demoStreamBlockState demoStreamBuffers.b o = if o = 0 then 1 else 2 := by
  simp [memVal, BlockState.readMemValue, BlockState.readMemAs, demoStreamBlockState, demoStreamMem,
    demoStreamBuffers]
  rfl

private theorem demoInit_grid :
    ∀ p < demoCfg.numBlockM * ((1 + 1 - 1) / 1),
      (demoStreamInitState.view (gridAgent 0 p)).numPids 0 = demoCfg.numBlockM * ((1 + 1 - 1) / 1) := by
  intro p _
  change 3 = demoCfg.numBlockM * ((1 + 1 - 1) / 1)
  decide

private theorem demoInit_host :
    HostLaunch (demoCfg.toShape 1 1 Nat.one_pos) 1 1 1 1 1 :=
  ⟨by decide, by decide, by decide, by decide, by decide, ⟨by decide, by decide⟩⟩

/-- **Non-vacuous concrete stream-ordered witness on `demoCfg`**:
starting from stale routing memory (`sorted = 99`, `experts/tiled/segS/segE = 77`, `ntiles = 0`,
`c = 999`, scratch `= 55`), executes `routingConsumerLaunch` across all 8 CTA `__syncthreads()`
`RoundEdge` barriers and both B3(b) stream handoffs, proving `SoundLaunch`, `DRF`, `¬ Fault`,
`CanCompleteFromEveryPrefix`, `Completes`, discharged non-identity swizzle `tiled_m = [1, 0, 2]`
and `ntiles = 3`, AND exact nonzero FP16 output readback `c = [2, 3, 4, 10]`!

Trust footprint: ONLY **A20 (`d6_fixed_allgather_gathered`)** and **B3(b) (`same_rank_current_stream_order`)**. -/
theorem demo_routing_stream_handoff
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (gsrc : Assumption.d6_fixed_allgather_gathered)
    (order12 : ∀ i : Fin 2, Assumption.same_rank_current_stream_order
      (use12 0 (demoCfg.numBlockM * ((1 + 1 - 1) / 1)) 0 i))
    (order23 : ∀ p, p < demoCfg.numBlockM * ((1 + 1 - 1) / 1) →
      Assumption.same_rank_current_stream_order
        (use23 0 (demoCfg.numBlockM * ((1 + 1 - 1) / 1)) 0 p)) :
    let l := routingConsumerLaunch demoCfg 1 1 demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
      1 2 4 demoSchedA demoSchedA (demoSwizSched.map Fin.val) 0 symm reach w
    SoundLaunch l ∧ DRF l demoStreamInitState ∧
    (∀ sched f, Run l (l.initial demoStreamInitState) sched f → ¬ Fault l f) ∧
    CanCompleteFromEveryPrefix l demoStreamInitState ∧ Completes l demoStreamInitState ∧
    (∀ sched f, Run l (l.initial demoStreamInitState) sched f → Complete f →
      tbl (f.mem.view (gridAgent 0 0)) demoStreamBuffers.tiled 0 = 1 ∧
      tbl (f.mem.view (gridAgent 0 0)) demoStreamBuffers.tiled 1 = 0 ∧
      tbl (f.mem.view (gridAgent 0 0)) demoStreamBuffers.tiled 2 = 2 ∧
      tbl (f.mem.view (gridAgent 0 0)) demoStreamBuffers.ntiles 0 = 3 ∧
      f.mem.cell ⟨.global 0, demoStreamBuffers.c, 0⟩ = MemCell.of .fp16 (some 2) ∧
      f.mem.cell ⟨.global 0, demoStreamBuffers.c, 1⟩ = MemCell.of .fp16 (some 3) ∧
      f.mem.cell ⟨.global 0, demoStreamBuffers.c, 2⟩ = MemCell.of .fp16 (some 4) ∧
      f.mem.cell ⟨.global 0, demoStreamBuffers.c, 3⟩ = MemCell.of .fp16 (some 10)) := by
  dsimp only
  have hv : ∀ p, (demoStreamInitState.view (gridAgent 0 p)).mem = demoStreamBlockState.mem :=
    view_single_mem demoStreamBlockState
  let x : RankTensor demoCfg.tpSize (Fin demoCfg.rows × Fin 1) :=
    fun q ik => bufOf demoStreamBlockState demoStreamBuffers.a 1 1 (finProdFinEquiv (q, ik.1)).val ik.2.val
  let pe0 : Fin demoCfg.tpSize := ⟨0, by decide⟩
  have hsched_eq : ntilesFrom demoCfg
      (runCalcSortedGatherIndex demoCfg (topkOf demoCfg demoStreamBuffers 0 demoStreamInitState)
        (readCellInt demoStreamInitState 0 demoStreamBuffers.sorted) demoSchedA demoSchedA).1 =
      ntilesFrom demoCfg
        (runCalcSortedGatherIndex demoCfg demoTopkIds demoStale demoSchedA demoSchedA).1 := by
    rw [demoInit_topk, demoInit_sorted]
  let swizSched' : List (Fin (ntilesFrom demoCfg
      (runCalcSortedGatherIndex demoCfg (topkOf demoCfg demoStreamBuffers 0 demoStreamInitState)
        (readCellInt demoStreamInitState 0 demoStreamBuffers.sorted) demoSchedA demoSchedA).1)) :=
    demoSwizSched.map (Fin.cast hsched_eq.symm)
  have hmap_val : swizSched'.map Fin.val = demoSwizSched.map Fin.val := by
    show (demoSwizSched.map (Fin.cast hsched_eq.symm)).map Fin.val = demoSwizSched.map Fin.val
    rw [List.map_map]
    congr 1
  have hSwiz' : IsAtomicSchedule _ swizSched' := by
    refine ⟨?_, fun t => ?_⟩
    · have hnd := demoSwizSched_isAtomic.1
      exact hnd.map (fun _ _ h => Fin.ext (by simpa using congrArg Fin.val h))
    · have hmem := demoSwizSched_isAtomic.2 (t.cast hsched_eq)
      exact List.mem_map.mpr ⟨t.cast hsched_eq, hmem, Fin.ext rfl⟩
  have hgather : Gathered (demoCfg.toShape 1 1 Nat.one_pos) x pe0
      (bufOf (demoStreamInitState.view (gridAgent 0 0)) demoStreamBuffers.a 1 1) := by
    rw [bufOf_congr (hv 0)]
    exact gathered_of_buf (demoCfg.toShape 1 1 Nat.one_pos) pe0 _
  have hmain := routing_stream_handoff_launch demoStreamInitState 0 0 demoCfg 1 1 Nat.one_pos
    demoStreamBuffers 1 1 1 1 1 1 1 1 1 1 1 2 4 demoSchedA demoSchedA swizSched'
    x pe0 symm reach w
    demoStreamBuffers_valid
    (by rw [demoInit_topk]; exact demoTopkIds_valid)
    (by decide) (by decide) (by decide)
    (by rw [demoInit_topk, demo_ntilesPad_eq]; decide)
    demoSchedA_isAtomic demoSchedA_isAtomic hSwiz'
    demoInit_zero1 demoInit_zero2 demoInit_host demoInit_grid hgather gsrc order12 order23
  rw [hmap_val] at hmain
  obtain ⟨hS, hD, hNF, hImpl, hCan, hComp⟩ := hmain
  refine ⟨hS, hD, hNF, hCan, hComp, fun sched f hrun hdone => ?_⟩
  obtain ⟨htbls, hcell, _, _⟩ := hImpl.2 sched f hrun hdone
  obtain ⟨_, hT, _, hN⟩ := htbls 0
  have hres_eq : runRoutingAndSwizzle demoCfg (topkOf demoCfg demoStreamBuffers 0 demoStreamInitState)
      (readCellInt demoStreamInitState 0 demoStreamBuffers.sorted)
      (staleSwizOf demoStreamInitState 0 demoStreamBuffers) 1 2 4 demoSchedA demoSchedA swizSched' =
      demoSwizRes := by
    unfold demoSwizRes runRoutingAndSwizzle
    dsimp only [swizSched']
    generalize htk : topkOf demoCfg demoStreamBuffers 0 demoStreamInitState = tk at hsched_eq ⊢
    generalize hsr : readCellInt demoStreamInitState 0 demoStreamBuffers.sorted = sr at hsched_eq ⊢
    obtain rfl : tk = demoTopkIds := htk.symm.trans demoInit_topk
    obtain rfl : sr = demoStale := hsr.symm.trans demoInit_sorted
    rw [demoInit_staleSwiz]
    have hmap_id : demoSwizSched.map (Fin.cast hsched_eq.symm) = demoSwizSched := by
      simp
    rw [hmap_id]
  rw [hres_eq] at hT hN
  have hval : ∀ t : Fin (demoCfg.toShape 1 1 Nat.one_pos).M,
      expected (demoCfg.toShape 1 1 Nat.one_pos) x pe0
        (wOf (demoStreamInitState.view (gridAgent 0 0)) demoStreamBuffers.b 1 1 1)
        (topkOf demoCfg demoStreamBuffers 0 demoStreamInitState) t 0 =
        ((t.val : ℝ) + 2) * (if demoTopkIds t.val = 0 then 1 else 2) := by
    intro t
    rw [wOf_congr (hv 0), demoInit_topk, expected, gemmSum]
    simp only [show (demoCfg.toShape 1 1 Nat.one_pos).K = 1 from rfl, Finset.range_one,
      Finset.sum_singleton, dif_pos Nat.one_pos]
    have hg : allGather x pe0 ((demoCfg.toShape 1 1 Nat.one_pos).tokenRow t, ⟨0, Nat.one_pos⟩) =
        bufOf demoStreamBlockState demoStreamBuffers.a 1 1
          ((demoCfg.toShape 1 1 Nat.one_pos).tokenRow t).val 0 :=
      (gathered_of_buf (demoCfg.toShape 1 1 Nat.one_pos) pe0 (bufOf demoStreamBlockState demoStreamBuffers.a 1 1)
        ((demoCfg.toShape 1 1 Nat.one_pos).tokenRow t) ⟨0, Nat.one_pos⟩).symm
    refine congrArg₂ (· * ·) (hg.trans ?_) ?_
    · simp [bufOf, demoInit_memVal_a, Shape.tokenRow, RoutingConfig.toShape, demoCfg]
    · simp [wOf, demoInit_memVal_b]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [hT]; exact demoSwizRes_vals.2.1
  · rw [hT]; exact demoSwizRes_vals.2.2.1
  · rw [hT]; exact demoSwizRes_vals.2.2.2.1
  · rw [hN, demoSwizRes_vals.1]; rfl
  · have h0 := hcell ⟨0, by decide⟩ 0 (by decide); rw [hval] at h0; norm_num [demoTopkIds] at h0; exact h0
  · have h1 := hcell ⟨1, by decide⟩ 0 (by decide); rw [hval] at h1; norm_num [demoTopkIds] at h1; exact h1
  · have h2 := hcell ⟨2, by decide⟩ 0 (by decide); rw [hval] at h2; norm_num [demoTopkIds] at h2; exact h2
  · have h3 := hcell ⟨3, by decide⟩ 0 (by decide); rw [hval] at h3; norm_num [demoTopkIds] at h3; exact h3

#axiomsClean demo_routing_stream_handoff

/--
info: Trust assumptions used by demo_routing_stream_handoff:
  d6_fixed_allgather_gathered (semantic source)
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions demo_routing_stream_handoff

/-- **Concrete witness for `routing_stream_handoff_discharges_consumer_launch`** (DL-32 sign
package): the premises of `demo_routing_stream_handoff` on `demoCfg`, rank and stream 0, unit K
and bk, with an arbitrary barrier region `bar`, discharge every premise of the cut theorem. The
unified stream launch is data-race free and reaches a cut where both routing phases have finished
and every consumer CTA waits on the stream.

Trust footprint: ONLY **A20 (`d6_fixed_allgather_gathered`)** and **B3(b)
(`same_rank_current_stream_order`)**. -/
theorem demo_routing_stream_discharges_consumer_launch
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) (bar : RegionName)
    (gsrc : Assumption.d6_fixed_allgather_gathered)
    (order12 : ∀ i : Fin 2, Assumption.same_rank_current_stream_order
      (use12 0 (demoCfg.numBlockM * ((1 + 1 - 1) / 1)) 0 i))
    (order23 : ∀ p, p < demoCfg.numBlockM * ((1 + 1 - 1) / 1) →
      Assumption.same_rank_current_stream_order
        (use23 0 (demoCfg.numBlockM * ((1 + 1 - 1) / 1)) 0 p)) :
    let l := routingConsumerLaunch demoCfg 1 1 demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
      1 2 4 demoSchedA demoSchedA (demoSwizSched.map Fin.val) 0 symm reach w
    let gridSize := demoCfg.numBlockM * ((1 + 1 - 1) / 1)
    DRF l demoStreamInitState ∧
    (∃ sched f, Run l (l.initial demoStreamInitState) sched f ∧
      (∀ i : Fin 2, f.pc (k1Thread 0 gridSize i) = none) ∧
      (∀ i : Fin 2, f.pc (k2Thread 0 gridSize i) = none) ∧
      (∀ p < gridSize, f.pc (gridAgent 0 p) = some (.ready .consStreamWait))) := by
  dsimp only
  have hv : ∀ p, (demoStreamInitState.view (gridAgent 0 p)).mem = demoStreamBlockState.mem :=
    view_single_mem demoStreamBlockState
  let x : RankTensor demoCfg.tpSize (Fin demoCfg.rows × Fin 1) :=
    fun q ik => bufOf demoStreamBlockState demoStreamBuffers.a 1 1 (finProdFinEquiv (q, ik.1)).val ik.2.val
  let pe0 : Fin demoCfg.tpSize := ⟨0, by decide⟩
  have hsched_eq : ntilesFrom demoCfg
      (runCalcSortedGatherIndex demoCfg (topkOf demoCfg demoStreamBuffers 0 demoStreamInitState)
        (readCellInt demoStreamInitState 0 demoStreamBuffers.sorted) demoSchedA demoSchedA).1 =
      ntilesFrom demoCfg
        (runCalcSortedGatherIndex demoCfg demoTopkIds demoStale demoSchedA demoSchedA).1 := by
    rw [demoInit_topk, demoInit_sorted]
  let swizSched' : List (Fin (ntilesFrom demoCfg
      (runCalcSortedGatherIndex demoCfg (topkOf demoCfg demoStreamBuffers 0 demoStreamInitState)
        (readCellInt demoStreamInitState 0 demoStreamBuffers.sorted) demoSchedA demoSchedA).1)) :=
    demoSwizSched.map (Fin.cast hsched_eq.symm)
  have hmap_val : swizSched'.map Fin.val = demoSwizSched.map Fin.val := by
    show (demoSwizSched.map (Fin.cast hsched_eq.symm)).map Fin.val = demoSwizSched.map Fin.val
    rw [List.map_map]
    congr 1
  have hSwiz' : IsAtomicSchedule _ swizSched' := by
    refine ⟨?_, fun t => ?_⟩
    · have hnd := demoSwizSched_isAtomic.1
      exact hnd.map (fun _ _ h => Fin.ext (by simpa using congrArg Fin.val h))
    · have hmem := demoSwizSched_isAtomic.2 (t.cast hsched_eq)
      exact List.mem_map.mpr ⟨t.cast hsched_eq, hmem, Fin.ext rfl⟩
  have hgather : Gathered (demoCfg.toShape 1 1 Nat.one_pos) x pe0
      (bufOf (demoStreamInitState.view (gridAgent 0 0)) demoStreamBuffers.a 1 1) := by
    rw [bufOf_congr (hv 0)]
    exact gathered_of_buf (demoCfg.toShape 1 1 Nat.one_pos) pe0 _
  have hmain := routing_stream_handoff_discharges_consumer_launch demoStreamInitState 0 0 demoCfg
    1 1 Nat.one_pos demoStreamBuffers bar 1 1 1 1 1 1 1 1 1 1 1 2 4 demoSchedA demoSchedA swizSched'
    x pe0 symm reach w
    demoStreamBuffers_valid
    (by rw [demoInit_topk]; exact demoTopkIds_valid)
    (by decide) (by decide) (by decide)
    (by rw [demoInit_topk, demo_ntilesPad_eq]; decide)
    demoSchedA_isAtomic demoSchedA_isAtomic hSwiz'
    demoInit_zero1 demoInit_zero2 demoInit_host demoInit_grid hgather gsrc order12 order23
  dsimp only at hmain
  rw [hmap_val] at hmain
  exact ⟨hmain.1, hmain.2.1⟩

#axiomsClean demo_routing_stream_discharges_consumer_launch

/--
info: Trust assumptions used by demo_routing_stream_discharges_consumer_launch:
  d6_fixed_allgather_gathered (semantic source)
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions demo_routing_stream_discharges_consumer_launch

/-- **Non-vacuous concrete host-launch stream-ordered witness on `demoCfg` WITHOUT `hpow2`**
(`#2031`, sitting **beside** `demo_routing_stream_handoff`): derived directly via
`routing_stream_handoff_host_launch` with `NTILES_NEXT_POW_OF_2 := hostNtilesNextPow2 demoCfg`
(discharging `hpow2` via `ntilesPad_le_hostNtilesNextPow2`), yielding non-identity
`tiled_m = [1, 0, 2]`, `ntiles = 3`, and exact nonzero FP16 consumer output `c = [2, 3, 4, 10]`.

Trust footprint: ONLY **A20 (`d6_fixed_allgather_gathered`)** and **B3(b)
(`same_rank_current_stream_order`)**. -/
theorem demo_routing_stream_handoff_host
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (gsrc : Assumption.d6_fixed_allgather_gathered)
    (order12 : ∀ i : Fin 2, Assumption.same_rank_current_stream_order
      (use12 0 (demoCfg.numBlockM * ((1 + 1 - 1) / 1)) 0 i))
    (order23 : ∀ p, p < demoCfg.numBlockM * ((1 + 1 - 1) / 1) →
      Assumption.same_rank_current_stream_order
        (use23 0 (demoCfg.numBlockM * ((1 + 1 - 1) / 1)) 0 p)) :
    let l := routingConsumerLaunch demoCfg 1 1 demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
      1 2 (hostNtilesNextPow2 demoCfg) demoSchedA demoSchedA (demoSwizSched.map Fin.val) 0 symm reach w
    SoundLaunch l ∧ DRF l demoStreamInitState ∧
    (∀ sched f, Run l (l.initial demoStreamInitState) sched f → ¬ Fault l f) ∧
    CanCompleteFromEveryPrefix l demoStreamInitState ∧ Completes l demoStreamInitState ∧
    (∀ sched f, Run l (l.initial demoStreamInitState) sched f → Complete f →
      tbl (f.mem.view (gridAgent 0 0)) demoStreamBuffers.tiled 0 = 1 ∧
      tbl (f.mem.view (gridAgent 0 0)) demoStreamBuffers.tiled 1 = 0 ∧
      tbl (f.mem.view (gridAgent 0 0)) demoStreamBuffers.tiled 2 = 2 ∧
      tbl (f.mem.view (gridAgent 0 0)) demoStreamBuffers.ntiles 0 = 3 ∧
      f.mem.cell ⟨.global 0, demoStreamBuffers.c, 0⟩ = MemCell.of .fp16 (some 2) ∧
      f.mem.cell ⟨.global 0, demoStreamBuffers.c, 1⟩ = MemCell.of .fp16 (some 3) ∧
      f.mem.cell ⟨.global 0, demoStreamBuffers.c, 2⟩ = MemCell.of .fp16 (some 4) ∧
      f.mem.cell ⟨.global 0, demoStreamBuffers.c, 3⟩ = MemCell.of .fp16 (some 10)) := by
  dsimp only
  have hv : ∀ p, (demoStreamInitState.view (gridAgent 0 p)).mem = demoStreamBlockState.mem :=
    view_single_mem demoStreamBlockState
  let x : RankTensor demoCfg.tpSize (Fin demoCfg.rows × Fin 1) :=
    fun q ik => bufOf demoStreamBlockState demoStreamBuffers.a 1 1 (finProdFinEquiv (q, ik.1)).val ik.2.val
  let pe0 : Fin demoCfg.tpSize := ⟨0, by decide⟩
  have hsched_eq : ntilesFrom demoCfg
      (runCalcSortedGatherIndex demoCfg (topkOf demoCfg demoStreamBuffers 0 demoStreamInitState)
        (readCellInt demoStreamInitState 0 demoStreamBuffers.sorted) demoSchedA demoSchedA).1 =
      ntilesFrom demoCfg
        (runCalcSortedGatherIndex demoCfg demoTopkIds demoStale demoSchedA demoSchedA).1 := by
    rw [demoInit_topk, demoInit_sorted]
  let swizSched' : List (Fin (ntilesFrom demoCfg
      (runCalcSortedGatherIndex demoCfg (topkOf demoCfg demoStreamBuffers 0 demoStreamInitState)
        (readCellInt demoStreamInitState 0 demoStreamBuffers.sorted) demoSchedA demoSchedA).1)) :=
    demoSwizSched.map (Fin.cast hsched_eq.symm)
  have hmap_val : swizSched'.map Fin.val = demoSwizSched.map Fin.val := by
    show (demoSwizSched.map (Fin.cast hsched_eq.symm)).map Fin.val = demoSwizSched.map Fin.val
    rw [List.map_map]
    congr 1
  have hSwiz' : IsAtomicSchedule _ swizSched' := by
    refine ⟨?_, fun t => ?_⟩
    · have hnd := demoSwizSched_isAtomic.1
      exact hnd.map (fun _ _ h => Fin.ext (by simpa using congrArg Fin.val h))
    · have hmem := demoSwizSched_isAtomic.2 (t.cast hsched_eq)
      exact List.mem_map.mpr ⟨t.cast hsched_eq, hmem, Fin.ext rfl⟩
  have hgather : Gathered (demoCfg.toShape 1 1 Nat.one_pos) x pe0
      (bufOf (demoStreamInitState.view (gridAgent 0 0)) demoStreamBuffers.a 1 1) := by
    rw [bufOf_congr (hv 0)]
    exact gathered_of_buf (demoCfg.toShape 1 1 Nat.one_pos) pe0 _
  have hmain := routing_stream_handoff_host_launch demoStreamInitState 0 0 demoCfg 1 1 Nat.one_pos
    demoStreamBuffers 1 1 1 1 1 1 1 1 1 1 1 2 demoSchedA demoSchedA swizSched'
    x pe0 symm reach w
    demoStreamBuffers_valid
    (by rw [demoInit_topk]; exact demoTopkIds_valid)
    (by decide) (by decide) (by decide)
    demoSchedA_isAtomic demoSchedA_isAtomic hSwiz'
    demoInit_zero1 demoInit_zero2 demoInit_host demoInit_grid hgather gsrc order12 order23
  rw [hmap_val] at hmain
  obtain ⟨hS, hD, hNF, hImpl, hCan, hComp⟩ := hmain
  refine ⟨hS, hD, hNF, hCan, hComp, fun sched f hrun hdone => ?_⟩
  obtain ⟨htbls, hcell, _, _⟩ := hImpl.2 sched f hrun hdone
  obtain ⟨_, hT, _, hN⟩ := htbls 0
  have hres_eq : runRoutingAndSwizzle demoCfg (topkOf demoCfg demoStreamBuffers 0 demoStreamInitState)
      (readCellInt demoStreamInitState 0 demoStreamBuffers.sorted)
      (staleSwizOf demoStreamInitState 0 demoStreamBuffers) 1 2 (hostNtilesNextPow2 demoCfg)
      demoSchedA demoSchedA swizSched' =
      demoSwizRes := by
    rw [demo_hostNtilesNextPow2_eq]
    unfold demoSwizRes runRoutingAndSwizzle
    dsimp only [swizSched']
    generalize htk : topkOf demoCfg demoStreamBuffers 0 demoStreamInitState = tk at hsched_eq ⊢
    generalize hsr : readCellInt demoStreamInitState 0 demoStreamBuffers.sorted = sr at hsched_eq ⊢
    obtain rfl : tk = demoTopkIds := htk.symm.trans demoInit_topk
    obtain rfl : sr = demoStale := hsr.symm.trans demoInit_sorted
    rw [demoInit_staleSwiz]
    have hmap_id : demoSwizSched.map (Fin.cast hsched_eq.symm) = demoSwizSched := by
      simp
    rw [hmap_id]
  rw [hres_eq] at hT hN
  have hval : ∀ t : Fin (demoCfg.toShape 1 1 Nat.one_pos).M,
      expected (demoCfg.toShape 1 1 Nat.one_pos) x pe0
        (wOf (demoStreamInitState.view (gridAgent 0 0)) demoStreamBuffers.b 1 1 1)
        (topkOf demoCfg demoStreamBuffers 0 demoStreamInitState) t 0 =
        ((t.val : ℝ) + 2) * (if demoTopkIds t.val = 0 then 1 else 2) := by
    intro t
    rw [wOf_congr (hv 0), demoInit_topk, expected, gemmSum]
    simp only [show (demoCfg.toShape 1 1 Nat.one_pos).K = 1 from rfl, Finset.range_one,
      Finset.sum_singleton, dif_pos Nat.one_pos]
    have hg : allGather x pe0 ((demoCfg.toShape 1 1 Nat.one_pos).tokenRow t, ⟨0, Nat.one_pos⟩) =
        bufOf demoStreamBlockState demoStreamBuffers.a 1 1
          ((demoCfg.toShape 1 1 Nat.one_pos).tokenRow t).val 0 :=
      (gathered_of_buf (demoCfg.toShape 1 1 Nat.one_pos) pe0 (bufOf demoStreamBlockState demoStreamBuffers.a 1 1)
        ((demoCfg.toShape 1 1 Nat.one_pos).tokenRow t) ⟨0, Nat.one_pos⟩).symm
    refine congrArg₂ (· * ·) (hg.trans ?_) ?_
    · simp [bufOf, demoInit_memVal_a, Shape.tokenRow, RoutingConfig.toShape, demoCfg]
    · simp [wOf, demoInit_memVal_b]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [hT]; exact demoSwizRes_vals.2.1
  · rw [hT]; exact demoSwizRes_vals.2.2.1
  · rw [hT]; exact demoSwizRes_vals.2.2.2.1
  · rw [hN, demoSwizRes_vals.1]; rfl
  · have h0 := hcell ⟨0, by decide⟩ 0 (by decide); rw [hval] at h0; norm_num [demoTopkIds] at h0; exact h0
  · have h1 := hcell ⟨1, by decide⟩ 0 (by decide); rw [hval] at h1; norm_num [demoTopkIds] at h1; exact h1
  · have h2 := hcell ⟨2, by decide⟩ 0 (by decide); rw [hval] at h2; norm_num [demoTopkIds] at h2; exact h2
  · have h3 := hcell ⟨3, by decide⟩ 0 (by decide); rw [hval] at h3; norm_num [demoTopkIds] at h3; exact h3

#axiomsClean demo_routing_stream_handoff_host

/--
info: Trust assumptions used by demo_routing_stream_handoff_host:
  d6_fixed_allgather_gathered (semantic source)
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions demo_routing_stream_handoff_host

/-! ## Section 2: General Negative-Control Helpers (`not_hb_succ_segments`, `run_transfer`) -/

/-- Two consecutive `.segment` occurrences owned by distinct agents `a ≠ b` NEVER have an `HB` edge
between `i` and `i + 1`: there is no intermediate index `i < k < i + 1`, and every `DirectHB`
disjunct on two `.segment`s of distinct agents is impossible. -/
theorem run_append {P : Type} {l : Launch P} {s₁ s₂ s₃ : Config P} {a b : Schedule}
    (h1 : Run l s₁ a s₂) (h2 : Run l s₂ b s₃) : Run l s₁ (a ++ b) s₃ := by
  induction h1 with
  | nil => exact h2
  | cons hs _ ih => exact Run.cons hs (ih h2)

theorem not_hb_succ_segments {P : Type} {l : Launch P} {h : History} {p : Addr}
    {i : Nat} {a b : Agent} {R₁ W₁ R₂ W₂ : Set Addr}
    (hne : a ≠ b)
    (hi : h[i]? = some (.segment a R₁ W₁))
    (hj : h[i + 1]? = some (.segment b R₂ W₂)) :
    ¬ HB l h p i (i + 1) := by
  intro hhb
  cases hhb with
  | tail h1 h2 =>
    have hlt1 : i < _ := HB.lt h1
    have hlt2 : _ < i + 1 := h2.choose_spec.choose_spec.2.2.1
    omega
  | single hd =>
    rcases hd with ⟨x, y, hx, hy, _, hdisj⟩
    rw [hi] at hx; cases hx
    rw [hj] at hy; cases hy
    rcases hdisj with ⟨c, h1, h2⟩ | hround | ⟨_, _, hev, _⟩ | ⟨_, _, _, _, hev, _⟩ | hcnt | hbar | hq
    · simp only [Occurrence.program?, Option.some.injEq] at h1 h2
      exact hne (h1.trans h2.symm)
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hev, _⟩ := hround
      simp [hi, Occurrence.event?] at hev
    · simp [Occurrence.event?] at hev
    · simp [Occurrence.event?] at hev
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, hev, _⟩ := hcnt
      simp [hi, Occurrence.event?] at hev
    · obtain ⟨_, _, _, _, _, _, hdel, _⟩ := hbar
      rw [hi] at hdel; cases hdel
    · obtain ⟨_, _, _, _, _, _, _, _, hdel, _⟩ := hq
      rw [hi] at hdel; cases hdel

/-- Helper: transferring a `Run` of launch `l₁` to launch `l₂` when `l₁` and `l₂` share
`initialCount`, `cells`, `symm`, `reach`, `roster`, and agree on `start` & `program` for every
agent stepped in `sched`. -/
theorem run_transfer_on_subset {P : Type} {l₁ l₂ : Launch P} (S : Set Agent)
    (hinit : l₁.initialCount = l₂.initialCount)
    (hcells : l₁.cells = l₂.cells)
    (hsymm : l₁.symm = l₂.symm)
    (hprog : ∀ a ∈ S, l₁.program a = l₂.program a)
    (hstart : ∀ a ∈ S, l₁.start a = l₂.start a)
    {σ₀ : DistState} {sched : Schedule} {f₁ : Config P}
    (hrun : Run l₁ (l₁.initial σ₀) sched f₁)
    (hsched : ∀ c ∈ sched, ∃ a ∈ S, c = .agent a) :
    ∃ f₂ : Config P, Run l₂ (l₂.initial σ₀) sched f₂ ∧
      f₂.mem = f₁.mem ∧ f₂.history = f₁.history ∧ f₂.pending = f₁.pending ∧
      (∀ a ∈ S, f₂.pc a = f₁.pc a) ∧ (∀ a, a ∉ S → f₂.pc a = (l₂.start a).map Cursor.ready) := by
  have hrec : ∀ {s₁ f₁ sched}, Run l₁ s₁ sched f₁ →
      (∀ c ∈ sched, ∃ a ∈ S, c = .agent a) →
      ∀ s₂ : Config P,
        s₂.mem = s₁.mem → s₂.history = s₁.history → s₂.pending = s₁.pending →
        (∀ a ∈ S, s₂.pc a = s₁.pc a) →
        (∀ a, a ∉ S → s₂.pc a = (l₂.start a).map Cursor.ready) →
      ∃ f₂ : Config P, Run l₂ s₂ sched f₂ ∧
        f₂.mem = f₁.mem ∧ f₂.history = f₁.history ∧ f₂.pending = f₁.pending ∧
        (∀ a ∈ S, f₂.pc a = f₁.pc a) ∧ (∀ a, a ∉ S → f₂.pc a = (l₂.start a).map Cursor.ready) := by
    intro s₁ f₁ sched hrun
    induction hrun with
    | nil =>
      intro _ s₂ hm hh hp hpc hother
      exact ⟨s₂, Run.nil s₂, hm, hh, hp, hpc, hother⟩
    | @cons s₁ t₁ u₁ c cs hstep _ ih =>
      intro hsc s₂ hm hh hp hpc hother
      obtain ⟨a₀, ha₀, rfl⟩ := hsc c (List.mem_cons_self ..)
      have hm_eq : s₂.toMachine = s₁.toMachine := by
        rcases s₁ with ⟨⟨m₁, h₁, p₁⟩, pc₁⟩
        rcases s₂ with ⟨⟨m₂, h₂, p₂⟩, pc₂⟩
        simp only [Config.toMachine] at *
        congr
      cases hstep with
      | @segment _ pc seg mem atPC code own acc succ =>
        let s₂' : Config P :=
          { s₂ with
            mem := mem
            history := s₂.history ++ [.segment a₀ (seg.reads s₂.mem) (seg.writes s₂.mem)]
            pc := Function.update s₂.pc a₀ (((l₂.program a₀).next pc s₂.mem).cursor) }
        have hstep₂ : step l₂ s₂ (.agent a₀) s₂' :=
          step.segment ((hpc a₀ ha₀).trans atPC) (code.trans (by rw [hprog a₀ ha₀])) own
            (by rw [hm, ← hsymm, hm_eq]; exact acc) (by rw [hm]; exact succ)
        obtain ⟨f₂, hrun₂, e1, e2, e3, e4, e5⟩ :=
          ih (fun c' hc' => hsc c' (List.mem_cons_of_mem _ hc')) s₂' rfl
            (by show s₂.history ++ _ = _; rw [hh, hm]) hp
            (fun a ha => by
              show Function.update s₂.pc a₀ _ a = Function.update s₁.pc a₀ _ a
              by_cases e : a = a₀
              · subst e; rw [Function.update_self, Function.update_self, hprog a ha, hm]
              · rw [Function.update_of_ne e, Function.update_of_ne e, hpc a ha])
            (fun a ha => by
              show Function.update s₂.pc a₀ _ a = _
              have hne : a ≠ a₀ := fun e => ha (e ▸ ha₀)
              rw [Function.update_of_ne hne]; exact hother a ha)
        exact ⟨f₂, Run.cons hstep₂ hrun₂, e1, e2, e3, e4, e5⟩
      | @fire _ h t k m' vs atPC owned events =>
        have hfg_transfer : ∀ {a m₁ es m₂ vs}, FireGroup l₁ a m₁ es m₂ vs → FireGroup l₂ a m₁ es m₂ vs := by
          intro a m₁ es m₂ vs hfg
          induction hfg with
          | nil m => exact FireGroup.nil m
          | @cons s x mem pending v xs final vs hacc havail hord hfire _ ihfg =>
            have hfire₂ : Fire l₂ s x mem pending v := by
              cases hfire with
              | load a p m => exact Fire.load a p m
              | store a p m v => rw [hcells]; exact Fire.store a p m v
              | update a p m f => rw [hcells]; exact Fire.update a p m f
              | fence a m => exact Fire.fence a m
              | wait a c cmp n m old hread hen => rw [hinit] at hread; exact Fire.wait a c cmp n m old hread hen
              | bump a b old hread =>
                rw [hinit] at hread; rw [hcells]; exact Fire.bump a b old hread
              | discardAdd a p n m old hread =>
                rw [hinit] at hread; rw [hcells]; exact Fire.discardAdd a p n m old hread
              | initiate a t hsz => exact Fire.initiate a t hsz
            exact FireGroup.cons (by rw [← hsymm]; exact hacc) havail hord hfire₂ ihfg
        let s₂' : Config P := { m' with pc := Function.update s₂.pc a₀ (some (.ready (k vs))) }
        have hstep₂ : step l₂ s₂ (.agent a₀) s₂' :=
          step.fire ((hpc a₀ ha₀).trans atPC) owned (hm_eq ▸ hfg_transfer events)
        obtain ⟨f₂, hrun₂, e1, e2, e3, e4, e5⟩ :=
          ih (fun c' hc' => hsc c' (List.mem_cons_of_mem _ hc')) s₂' rfl rfl rfl
            (fun a ha => by
              show Function.update s₂.pc a₀ _ a = Function.update s₁.pc a₀ _ a
              by_cases e : a = a₀
              · subst e; rw [Function.update_self, Function.update_self]
              · rw [Function.update_of_ne e, Function.update_of_ne e, hpc a ha])
            (fun a ha => by
              show Function.update s₂.pc a₀ _ a = _
              have hne : a ≠ a₀ := fun e => ha (e ▸ ha₀)
              rw [Function.update_of_ne hne]; exact hother a ha)
        exact ⟨f₂, Run.cons hstep₂ hrun₂, e1, e2, e3, e4, e5⟩
  exact hrec hrun hsched (l₂.initial σ₀) rfl rfl rfl
    (fun a ha => by simp [Launch.initial, hstart a ha])
    (fun a _ => rfl)

/-! ## Section 3: Must-Fail Negative 1 — Dropping K1 Phase Barrier #4 (`.phase k1Cta 3`) -/

/-- Broken K1 transition function that omits Barrier #4 (`.phase k1Cta 3`, L151 between Phase 4
padding and Phase 5 scatter) on thread 0: thread 0 jumps directly from `.k1Bar3Wait` to `.k1Phase5`
without waiting for thread 1's `k1Phase4` padding! -/
def k1NextNoBar4 (B : StreamBuffers) (rank gridSize : Nat) (who : Agent) (pc : StreamPC) : Next StreamPC :=
  match pc with
  | .k1Bar3Wait =>
    .emitGroup (barWait who (k1Cta rank gridSize) 2) [] (fun _ =>
      if who = k1Thread rank gridSize 0 then .k1Phase5 else .k1Phase4)
  | _ => k1Next B rank gridSize who pc

/-- Negative-control launch `routingConsumerLaunchNoK1Bar4`: identical to `routingConsumerLaunch`
except K1 drops CTA barrier #4 (`.phase k1Cta 3`) on thread 0. -/
noncomputable def routingConsumerLaunchNoK1Bar4
    (cfg : RoutingConfig) (K bk : Nat) (B : StreamBuffers)
    (BN G N sam sak sbe sbk sbn scm scn : Nat)
    (swizRank localTpSize ntilesNextPow2 : Nat)
    (schedHist schedScatter : List (Fin cfg.M)) (schedSwizNat : List Nat)
    (rank : Rank) (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) :
    Launch StreamPC :=
  let gridSize := cfg.numBlockM * ((N + BN - 1) / BN)
  let base := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w
  { base with
    program := fun a =>
      if a = k1Thread rank gridSize 0 then
        { segment := (base.program a).segment
          next := fun pc _ => k1NextNoBar4 B rank gridSize a pc }
      else base.program a }

/-- Helper: concrete reachability of K1 right after Barrier 3 (stage 12 for both threads) in
`routingConsumerLaunchNoK1Bar4`, where thread 0 is at `.k1Phase5`, thread 1 is at `.k1Phase4`,
and `mpad[0] = 4`, `hist = demoHist`, `padAcc`, `rankAcc` are already computed. -/
private theorem exists_demo_k1_after_bar3_no_bar4
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) :
    let l := routingConsumerLaunchNoK1Bar4 demoCfg 1 1 demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
      1 2 4 demoSchedA demoSchedA (demoSwizSched.map Fin.val) 0 symm reach w
    ∃ sched f, Run l (l.initial demoStreamInitState) sched f ∧
      f.pc (k1Thread 0 3 0) = some (.ready .k1Phase5) ∧
      f.pc (k1Thread 0 3 1) = some (.ready .k1Phase4) ∧
      readCellNat f.mem 0 demoStreamBuffers.mpad 0 = 6 ∧
      (∀ e < demoCfg.numExperts, padAccOf demoCfg demoStreamBuffers 0 f.mem e =
        ntokensPadByExpertAccFrom demoCfg
          (runCalcSortedGatherIndex demoCfg demoTopkIds demoStale demoSchedA demoSchedA).1 e) ∧
      (∀ e < demoCfg.numExperts, ∀ r' < demoCfg.tpSize, rankAccOf demoCfg demoStreamBuffers 0 f.mem e r' =
        ntokensByExpertByRankAccFrom
          (runCalcSortedGatherIndex demoCfg demoTopkIds demoStale demoSchedA demoSchedA).1 e r') ∧
      topkOf demoCfg demoStreamBuffers 0 f.mem = demoTopkIds ∧
      histOf demoCfg demoStreamBuffers 0 f.mem =
        (runCalcSortedGatherIndex demoCfg demoTopkIds demoStale demoSchedA demoSchedA).1 ∧
      (∀ x ∈ f.trace, ∀ t, x.2 ≠ .initiate t) := by
  dsimp only
  let l₀ := routingConsumerLaunch demoCfg 1 1 demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
    1 2 4 demoSchedA demoSchedA (demoSwizSched.map Fin.val) 0 symm reach w
  let l := routingConsumerLaunchNoK1Bar4 demoCfg 1 1 demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
    1 2 4 demoSchedA demoSchedA (demoSwizSched.map Fin.val) 0 symm reach w
  -- First reach stage (s1 0 = 11, s1 1 = 12) in `l₀`: thread 0 is waiting on `.k1Bar3Wait` (stage 11),
  -- thread 1 has passed `.k1Bar3Wait` and is at `.k1Phase4` (stage 12)!
  -- Every transition before stage 11 of thread 0 is IDENTICAL in `l₀` and `l`!
  let x : RankTensor demoCfg.tpSize (Fin demoCfg.rows × Fin 1) :=
    fun q ik => bufOf demoStreamBlockState demoStreamBuffers.a 1 1 (finProdFinEquiv (q, ik.1)).val ik.2.val
  let pe0 : Fin demoCfg.tpSize := ⟨0, by decide⟩
  have hv : ∀ p, (demoStreamInitState.view (gridAgent 0 p)).mem = demoStreamBlockState.mem :=
    view_single_mem demoStreamBlockState
  have hsched_eq : ntilesFrom demoCfg
      (runCalcSortedGatherIndex demoCfg (topkOf demoCfg demoStreamBuffers 0 demoStreamInitState)
        (readCellInt demoStreamInitState 0 demoStreamBuffers.sorted) demoSchedA demoSchedA).1 =
      ntilesFrom demoCfg
        (runCalcSortedGatherIndex demoCfg demoTopkIds demoStale demoSchedA demoSchedA).1 := by
    rw [demoInit_topk, demoInit_sorted]
  let swizSched' : List (Fin (ntilesFrom demoCfg
      (runCalcSortedGatherIndex demoCfg (topkOf demoCfg demoStreamBuffers 0 demoStreamInitState)
        (readCellInt demoStreamInitState 0 demoStreamBuffers.sorted) demoSchedA demoSchedA).1)) :=
    demoSwizSched.map (Fin.cast hsched_eq.symm)
  have hmap_val : swizSched'.map Fin.val = demoSwizSched.map Fin.val := by
    show (demoSwizSched.map (Fin.cast hsched_eq.symm)).map Fin.val = demoSwizSched.map Fin.val
    rw [List.map_map]
    congr 1
  have hSwiz' : IsAtomicSchedule _ swizSched' := by
    refine ⟨demoSwizSched_isAtomic.1.map (fun _ _ h => Fin.ext (by simpa using congrArg Fin.val h)), fun t => ?_⟩
    exact List.mem_map.mpr ⟨t.cast hsched_eq, demoSwizSched_isAtomic.2 (t.cast hsched_eq), Fin.ext rfl⟩
  have hgather : Gathered (demoCfg.toShape 1 1 Nat.one_pos) x pe0
      (bufOf (demoStreamInitState.view (gridAgent 0 0)) demoStreamBuffers.a 1 1) := by
    rw [bufOf_congr (hv 0)]; exact gathered_of_buf (demoCfg.toShape 1 1 Nat.one_pos) pe0 _
  -- Inductive helper on `l₀` that runs ONLY K1 threads up to `(s1 0 = 11, s1 1 = 12)`
  -- (never firing thread 0's `.k1Bar3Wait` at stage 11!) and transfers each step directly into `l`!
  have hrec : ∀ m (f₀ f : Config StreamPC) (st : PCStages 3) (hi : HistIdx 3),
      (11 - st.s1 0) + (12 - st.s1 1) ≤ m →
      st.s1 0 ≤ 11 → st.s1 1 ≤ 12 →
      StreamInvAt demoCfg 1 1 Nat.one_pos demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
        1 2 4 0 symm reach w demoStreamInitState demoSchedA demoSchedA swizSched' x pe0 f₀ st hi →
      (∀ y ∈ f₀.trace, ∀ t, y.2 ≠ .initiate t) →
      f.mem = f₀.mem → f.history = f₀.history → f.pending = f₀.pending →
      f.pc (k1Thread 0 3 0) = (if st.s1 0 = 11 then some (.waiting (barWait (k1Thread 0 3 0) (k1Cta 0 3) 2) [] (fun _ => .k1Phase5)) else f₀.pc (k1Thread 0 3 0)) →
      f.pc (k1Thread 0 3 1) = f₀.pc (k1Thread 0 3 1) →
      ∃ rest g, Run l f rest g ∧
        g.pc (k1Thread 0 3 0) = some (.ready .k1Phase5) ∧
        g.pc (k1Thread 0 3 1) = some (.ready .k1Phase4) ∧
        readCellNat g.mem 0 demoStreamBuffers.mpad 0 = 6 ∧
        (∀ e < demoCfg.numExperts, padAccOf demoCfg demoStreamBuffers 0 g.mem e =
          ntokensPadByExpertAccFrom demoCfg
            (runCalcSortedGatherIndex demoCfg demoTopkIds demoStale demoSchedA demoSchedA).1 e) ∧
        (∀ e < demoCfg.numExperts, ∀ r' < demoCfg.tpSize, rankAccOf demoCfg demoStreamBuffers 0 g.mem e r' =
          ntokensByExpertByRankAccFrom
            (runCalcSortedGatherIndex demoCfg demoTopkIds demoStale demoSchedA demoSchedA).1 e r') ∧
        topkOf demoCfg demoStreamBuffers 0 g.mem = demoTopkIds ∧
        histOf demoCfg demoStreamBuffers 0 g.mem =
          (runCalcSortedGatherIndex demoCfg demoTopkIds demoStale demoSchedA demoSchedA).1 ∧
        (∀ y ∈ g.trace, ∀ t, y.2 ≠ .initiate t) := by
    intro m
    induction m with
    | zero =>
      intro f₀ f st hi hm hs0 hs1 hinv hnoI hmem hhist hpend hpc0 hpc1
      have hpcInv : PCInvAt demoStreamBuffers 0 3 l₀ f₀ st := by
        have h := hinv.pcInv; rw [hmap_val] at h; exact h
      have h11 : st.s1 0 = 11 := by omega
      have h12 : st.s1 1 = 12 := by omega
      rw [if_pos h11] at hpc0
      have hpc1_4 : f.pc (k1Thread 0 3 1) = some (.ready .k1Phase4) := by
        rw [hpc1, hpcInv.pc_k1 1, h12]; rfl
      -- Now fire thread 0's `barWait` on barrier 2 in `l`! Both threads have arrived (`s1 0 = 11 ≥ 10`, `s1 1 = 12 ≥ 10`).
      have hm_eq : f.toMachine = f₀.toMachine := by
        rcases f with ⟨⟨m₁, h₁, p₁⟩, pc₁⟩
        rcases f₀ with ⟨⟨m₂, h₂, p₂⟩, pc₂⟩
        simp only [Config.toMachine] at *; congr
      have hge2 : 2 ≤ Counter.value l.initialCount f.trace (.phase (k1Cta 0 3) 2) := by
        have htr : f.trace = f₀.trace := by simp [Config.toMachine, Machine.trace, hhist]
        rw [htr]
        have hcnt := hpcInv.k1_bar_count ⟨2, by decide⟩
        change 2 ≤ Counter.value l₀.initialCount f₀.trace (.phase (k1Cta 0 3) 2)
        rw [hcnt]; simp [h11, h12]
      have hnoI_f : ∀ y ∈ f.trace, ∀ t, y.2 ≠ .initiate t := by
        have htr : f.trace = f₀.trace := by simp [Config.toMachine, Machine.trace, hhist]
        rw [htr]; exact hnoI
      have hnopf : ¬ PendingFence f.toMachine (barWait (k1Thread 0 3 0) (k1Cta 0 3) 2) := by
        rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [Config.toMachine, hpend, hpcInv.pending_nil] at ho
      have fg := FireGroup.cons (l := l) (program := k1Thread 0 3 0)
        (x := barWait (k1Thread 0 3 0) (k1Cta 0 3) 2)
        (by intro k' p' m' h'; simp [barWait, Event.accesses] at h')
        (fun _ p _ _ => not_inFlight_of_no_initiate hnoI_f p) hnopf
        (Fire.wait _ _ .ge 2 _ _ rfl hge2) (FireGroup.nil _)
      have hstep_bar : step l f (.agent (k1Thread 0 3 0))
          { mem := f.mem, history := f.history ++ [.issued (k1Thread 0 3 0) (barWait (k1Thread 0 3 0) (k1Cta 0 3) 2)],
            pending := f.pending, pc := Function.update f.pc (k1Thread 0 3 0) (some (.ready .k1Phase5)) } :=
        step.fire hpc0 (fun x hx => by simp at hx; subst hx; simp [barWait, k1Thread, Agent.within]) fg
      refine ⟨[.agent (k1Thread 0 3 0)], _, Run.cons hstep_bar (Run.nil _),
        by simp [Function.update_self],
        by simp only [Function.update_of_ne (k1Thread_0_ne_1 0 3).symm]; exact hpc1_4, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · rw [hmem, hinv.mpad_after_p3 (by omega), demoInit_topk, demoInit_sorted]; decide
      · intro e he; rw [hmem, hinv.padAcc_after_p3 (by omega) e he, demoInit_topk, demoInit_sorted]
      · intro e he r' hr'; rw [hmem, hinv.rankAcc_after_p3 (by omega) e he r' hr', demoInit_topk, demoInit_sorted]
      · rw [hmem, streamInv_topk_eq demoStreamBuffers_valid hinv, demoInit_topk]
      · rw [hmem, hinv.hist_after_p2 (by omega) (by omega), demoInit_topk, demoInit_sorted]
      · intro y hy tr
        simp only [Config.toMachine, Machine.trace, List.filterMap_append, List.filterMap_cons,
          Occurrence.event?, List.filterMap_nil, List.mem_append, List.mem_singleton] at hy
        rcases hy with hy | rfl
        · exact hnoI_f y hy tr
        · simp [barWait]
    | succ m ih =>
      intro f₀ f st hi hm hs0 hs1 hinv hnoI hmem hhist hpend hpc0 hpc1
      have hpcInv : PCInvAt demoStreamBuffers 0 3 l₀ f₀ st := by
        have h := hinv.pcInv; rw [hmap_val] at h; exact h
      by_cases hdone : st.s1 0 = 11 ∧ st.s1 1 = 12
      · exact ih f₀ f st hi (by omega) hs0 hs1 hinv hnoI hmem hhist hpend hpc0 hpc1
      · have hpick : ∃ idx : Fin 2, (idx = 0 → st.s1 0 < 11) ∧ (idx = 1 → st.s1 1 < 12) ∧ ∀ j : Fin 2, st.s1 idx ≤ st.s1 j := by
          by_cases h0 : st.s1 0 < 11 ∧ st.s1 0 ≤ st.s1 1
          · refine ⟨0, fun _ => h0.1, (fun h => by cases h), fun j => ?_⟩
            rcases Fin.eq_zero_or_eq_succ j with rfl | ⟨q, rfl⟩
            · exact le_refl _
            · obtain rfl : q = 0 := Subsingleton.elim q 0; exact h0.2
          · refine ⟨1, (fun h => by cases h), fun _ => by omega, fun j => ?_⟩
            rcases Fin.eq_zero_or_eq_succ j with rfl | ⟨q, rfl⟩
            · omega
            · obtain rfl : q = 0 := Subsingleton.elim q 0; exact le_refl _
        obtain ⟨idx, hlt0, hlt1, hmin⟩ := hpick
        have hcur_ne : k1Cursor demoStreamBuffers 0 3 idx (st.s1 idx) ≠ none := by
          have hc : st.s1 idx = 0 ∨ st.s1 idx = 1 ∨ st.s1 idx = 2 ∨ st.s1 idx = 3 ∨ st.s1 idx = 4 ∨
              st.s1 idx = 5 ∨ st.s1 idx = 6 ∨ st.s1 idx = 7 ∨ st.s1 idx = 8 ∨ st.s1 idx = 9 ∨
              st.s1 idx = 10 ∨ st.s1 idx = 11 := by
            rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
            · have := hlt0 rfl; omega
            · obtain rfl : q = 0 := Subsingleton.elim q 0
              rw [Fin.succ_zero_eq_one]; have := hlt1 rfl; omega
          rcases hc with h|h|h|h|h|h|h|h|h|h|h|h <;> simp [k1Cursor, h]
        have hex : ∃ cur, f₀.pc (k1Thread 0 3 idx) = some cur := by
          rw [hpcInv.pc_k1 idx]
          cases hc : k1Cursor demoStreamBuffers 0 3 idx (st.s1 idx) with
          | none => exact absurd hc hcur_ne
          | some cur => exact ⟨cur, rfl⟩
        obtain ⟨cur, atPC₀⟩ := hex
        have atPC_f : f.pc (k1Thread 0 3 idx) = some cur := by
          rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
          · rw [hpc0, if_neg (by have := hlt0 rfl; omega)]; exact atPC₀
          · obtain rfl : q = 0 := Subsingleton.elim q 0; rw [Fin.succ_zero_eq_one, hpc1]; exact atPC₀
        have hm_eq : f.toMachine = f₀.toMachine := by
          rcases f with ⟨⟨m₁, h₁, p₁⟩, pc₁⟩
          rcases f₀ with ⟨⟨m₂, h₂, p₂⟩, pc₂⟩
          simp only [Config.toMachine] at *; congr
        have hnoI_f : ∀ y ∈ f.trace, ∀ t, y.2 ≠ .initiate t := by
          have htr : f.trace = f₀.trace := by simp [Config.toMachine, Machine.trace, hhist]
          rw [htr]; exact hnoI
        have h3 : demoCfg.numBlockM * ((1 + 1 - 1) / 1) = 3 := rfl
        have hboth_step : ∃ f₀' f', step l₀ f₀ (.agent (k1Thread 0 3 idx)) f₀' ∧
            step l f (.agent (k1Thread 0 3 idx)) f' ∧
            f'.mem = f₀'.mem ∧ f'.history = f₀'.history ∧ f'.pending = f₀'.pending ∧
            f₀'.pc (k1Thread 0 3 idx) = k1Cursor demoStreamBuffers 0 3 idx (st.s1 idx + 1) ∧
            (∀ j : Fin 2, j ≠ idx → f₀'.pc (k1Thread 0 3 j) = f₀.pc (k1Thread 0 3 j)) ∧
            f'.pc (k1Thread 0 3 0) = (if (Function.update st.s1 idx (st.s1 idx + 1) 0) = 11 then
              some (.waiting (barWait (k1Thread 0 3 0) (k1Cta 0 3) 2) [] (fun _ => .k1Phase5)) else f₀'.pc (k1Thread 0 3 0)) ∧
            f'.pc (k1Thread 0 3 1) = f₀'.pc (k1Thread 0 3 1) := by
          cases cur with
          | ready pc =>
            have hcur := (hpcInv.pc_k1 idx).symm.trans atPC₀
            obtain ⟨_, _, hnext⟩ := k1_seg_cursor demoStreamBuffers 0 3 idx (hpcInv.s1_le idx) hcur
            obtain ⟨f₀', hf₀'⟩ := k1_ready_can_step (cfg := demoCfg) (K := 1) (bk := 1) (B := demoStreamBuffers)
              (BN := 1) (G := 1) (N := 1) (sam := 1) (sak := 1) (sbe := 1) (sbk := 1) (sbn := 1)
              (scm := 1) (scn := 1) (swizRank := 1) (localTpSize := 2) (ntilesNextPow2 := 4)
              (schedHist := demoSchedA) (schedScatter := demoSchedA) (schedSwizNat := swizSched'.map Fin.val)
              (rank := 0) (symm := symm) (reach := reach) (w := w) hnoI (by simpa [hmap_val] using atPC₀)
            rw [hmap_val] at hf₀'
            cases hf₀' with
            | segment atPC' hcode hown hacc hsucc =>
              rw [h3] at atPC'; rw [atPC₀] at atPC'; cases atPC'
              have hseg_eq_l : (l.program (k1Thread 0 3 idx)).segment pc = (l₀.program (k1Thread 0 3 idx)).segment pc := by
                rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
                · simp [l, l₀, routingConsumerLaunchNoK1Bar4, h3]
                · obtain rfl : q = 0 := Subsingleton.elim q 0
                  simp [l, l₀, routingConsumerLaunchNoK1Bar4, h3, (k1Thread_0_ne_1 0 3).symm]
              have hstep_l : step l f (.agent (k1Thread 0 3 idx))
                  { f with
                    mem := _
                    history := f.history ++ [.segment (k1Thread 0 3 idx) _ _]
                    pc := Function.update f.pc (k1Thread 0 3 idx) (((l.program (k1Thread 0 3 idx)).next pc f.mem).cursor) } :=
                step.segment atPC_f (hcode.trans hseg_eq_l.symm) hown
                  (by rw [hmem, hm_eq]; exact hacc) (by rw [hmem]; exact hsucc)
              refine ⟨_, _, step.segment atPC₀ hcode hown hacc hsucc, hstep_l,
                rfl, by rw [hhist, hmem], hpend, ?_, ?_, ?_, ?_⟩
              · simp only [Function.update_self]
                have heq : (l₀.program (k1Thread 0 3 idx)).next pc f₀.mem =
                    k1Next demoStreamBuffers 0 3 (k1Thread 0 3 idx) pc := by
                  rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
                  · simp [l₀, routingConsumerLaunch, h3]
                  · obtain rfl : q = 0 := Subsingleton.elim q 0
                    simp [l₀, routingConsumerLaunch, h3, (k1Thread_0_ne_1 0 3).symm]
                rw [heq]; exact hnext
              · intro j hne; simp only [Function.update_of_ne (fun e => hne (k1Thread_inj e))]
              · rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
                · simp only [Function.update_self]
                  have hne_11 : st.s1 0 < 11 := hlt0 rfl
                  by_cases h10 : st.s1 0 = 10
                  · rw [h10] at hcur; simp [k1Cursor] at hcur; subst hcur
                    rw [if_pos (by omega)]
                    simp [l, routingConsumerLaunchNoK1Bar4, h3, k1NextNoBar4, Next.cursor]
                  · rw [if_neg (by omega)]
                    have hne_pc : pc ≠ .k1Bar3Wait := by
                      intro heq; subst heq
                      have hc : st.s1 0 = 0 ∨ st.s1 0 = 1 ∨ st.s1 0 = 2 ∨ st.s1 0 = 3 ∨ st.s1 0 = 4 ∨
                          st.s1 0 = 5 ∨ st.s1 0 = 6 ∨ st.s1 0 = 7 ∨ st.s1 0 = 8 ∨ st.s1 0 = 9 := by omega
                      rcases hc with h|h|h|h|h|h|h|h|h|h <;> simp [k1Cursor, h] at hcur
                    simp [l, l₀, routingConsumerLaunchNoK1Bar4, routingConsumerLaunch, h3, k1NextNoBar4, hne_pc]
                · obtain rfl : q = 0 := Subsingleton.elim q 0
                  simp only [Fin.succ_zero_eq_one, Function.update_of_ne (by decide : (0 : Fin 2) ≠ 1),
                      Function.update_of_ne (k1Thread_0_ne_1 0 3)]
                  exact hpc0
              · rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
                · simp only [Function.update_of_ne (k1Thread_0_ne_1 0 3).symm]
                  exact hpc1
                · obtain rfl : q = 0 := Subsingleton.elim q 0
                  simp only [Fin.succ_zero_eq_one, Function.update_self, hmem]
                  simp [l, l₀, routingConsumerLaunchNoK1Bar4, h3, (k1Thread_0_ne_1 0 3).symm]
            | fire atPC' _ _ => rw [h3] at atPC'; rw [atPC₀] at atPC'; cases atPC'
          | waiting h t k =>
            have hcur := (hpcInv.pc_k1 idx).symm.trans atPC₀
            have hnopf₀ : ∀ e : Emission, ¬ PendingFence f₀.toMachine e := fun e => by
              rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [Config.toMachine, hpcInv.pending_nil] at ho
            have hwithin : ∀ e : Emission, e.actor = k1Thread 0 3 idx →
                ∀ y ∈ [e], y.actor.within (k1Thread 0 3 idx) := by
              intro e he y hy; simp only [List.mem_singleton] at hy; subst hy; rw [he]; simp [k1Thread, Agent.within]
            rcases k1_wait_shape demoStreamBuffers 0 3 idx (hpcInv.s1_le idx) hcur with
              ⟨b₀, hs, rfl, rfl, hk⟩ | ⟨b₀, hs, rfl, rfl, hk⟩ | ⟨hs, rfl, rfl, hk⟩
            · have fg₀ := FireGroup.cons (l := l₀) (program := k1Thread 0 3 idx)
                (x := barArrive (k1Thread 0 3 idx) (k1Cta 0 3) b₀.val)
                (by intro k' p' m' h'; simp [barArrive, Event.accesses, Bump.accesses] at h')
                (fun _ p _ _ => not_inFlight_of_no_initiate hnoI p) (hnopf₀ _)
                (Fire.bump _ _ _ (fun _ => rfl)) (FireGroup.nil _)
              have fg := FireGroup.cons (l := l) (program := k1Thread 0 3 idx)
                (x := barArrive (k1Thread 0 3 idx) (k1Cta 0 3) b₀.val)
                (by intro k' p' m' h'; simp [barArrive, Event.accesses, Bump.accesses] at h')
                (fun _ p _ _ => not_inFlight_of_no_initiate hnoI_f p) (hm_eq ▸ hnopf₀ _)
                (Fire.bump _ _ _ (fun _ => rfl)) (FireGroup.nil _)
              refine ⟨_, _, step.fire atPC₀ (hwithin _ rfl) fg₀, step.fire atPC_f (hwithin _ rfl) fg,
                hmem, by rw [hhist], hpend,
                by simp only [Function.update_self]; exact hk _,
                fun j hne => by simp only [Function.update_of_ne (fun e => hne (k1Thread_inj e))], ?_, ?_⟩
              · rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
                · simp only [Function.update_self, if_neg (by omega : st.s1 0 + 1 ≠ 11)]
                · obtain rfl : q = 0 := Subsingleton.elim q 0
                  simp only [Fin.succ_zero_eq_one, Function.update_of_ne (by decide : (0 : Fin 2) ≠ 1),
                      Function.update_of_ne (k1Thread_0_ne_1 0 3)]
                  exact hpc0
              · rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
                · simp only [Function.update_of_ne (k1Thread_0_ne_1 0 3).symm]
                  exact hpc1
                · obtain rfl : q = 0 := Subsingleton.elim q 0
                  simp only [Fin.succ_zero_eq_one, Function.update_self]
            · have hge2 : 2 ≤ Counter.value l₀.initialCount f₀.trace (.phase (k1Cta 0 3) b₀.val) := by
                have hcnt := hpcInv.k1_bar_count b₀
                change 2 ≤ Counter.value l₀.initialCount f₀.trace (.phase (k1Cta 0 3) b₀.val)
                rw [hcnt]
                have h0 : 4 * b₀.val + 2 ≤ st.s1 0 := by have := hmin 0; omega
                have h1 : 4 * b₀.val + 2 ≤ st.s1 1 := by have := hmin 1; omega
                simp [h0, h1]
              have fg₀ := FireGroup.cons (l := l₀) (program := k1Thread 0 3 idx)
                (x := barWait (k1Thread 0 3 idx) (k1Cta 0 3) b₀.val)
                (by intro k' p' m' h'; simp [barWait, Event.accesses] at h')
                (fun _ p _ _ => not_inFlight_of_no_initiate hnoI p) (hnopf₀ _)
                (Fire.wait _ _ .ge 2 _ _ rfl hge2) (FireGroup.nil _)
              have hge2_f : 2 ≤ Counter.value l.initialCount f.trace (.phase (k1Cta 0 3) b₀.val) := by
                have htr : f.trace = f₀.trace := by simp [Config.toMachine, Machine.trace, hhist]
                rw [htr]; exact hge2
              have fg := FireGroup.cons (l := l) (program := k1Thread 0 3 idx)
                (x := barWait (k1Thread 0 3 idx) (k1Cta 0 3) b₀.val)
                (by intro k' p' m' h'; simp [barWait, Event.accesses] at h')
                (fun _ p _ _ => not_inFlight_of_no_initiate hnoI_f p) (hm_eq ▸ hnopf₀ _)
                (Fire.wait _ _ .ge 2 _ _ rfl hge2_f) (FireGroup.nil _)
              refine ⟨_, _, step.fire atPC₀ (hwithin _ rfl) fg₀, step.fire atPC_f (hwithin _ rfl) fg,
                hmem, by rw [hhist], hpend,
                by simp only [Function.update_self]; exact hk _,
                fun j hne => by simp only [Function.update_of_ne (fun e => hne (k1Thread_inj e))], ?_, ?_⟩
              · rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
                · simp only [Function.update_self, if_neg (by omega : st.s1 0 + 1 ≠ 11)]
                · obtain rfl : q = 0 := Subsingleton.elim q 0
                  simp only [Fin.succ_zero_eq_one, Function.update_of_ne (by decide : (0 : Fin 2) ≠ 1),
                      Function.update_of_ne (k1Thread_0_ne_1 0 3)]
                  exact hpc0
              · rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
                · simp only [Function.update_of_ne (k1Thread_0_ne_1 0 3).symm]
                  exact hpc1
                · obtain rfl : q = 0 := Subsingleton.elim q 0
                  simp only [Fin.succ_zero_eq_one, Function.update_self]
            · rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
              · have := hlt0 rfl; omega
              · obtain rfl : q = 0 := Subsingleton.elim q 0
                rw [Fin.succ_zero_eq_one] at hs; have := hlt1 rfl; omega
        obtain ⟨f₀', f', hstep₀, hstep_l, hmem', hhist', hpend', hpc_idx', hpc_ne', hpc0', hpc1'⟩ := hboth_step
        obtain ⟨st', hi', hinv'⟩ := streamInv_step demoStreamBuffers_valid
          (by rw [demoInit_topk]; exact demoTopkIds_valid) (by decide) (by decide) (by decide)
          (by rw [demoInit_topk, demo_ntilesPad_eq]; decide)
          demoSchedA_isAtomic demoSchedA_isAtomic hSwiz' demoInit_host demoInit_grid hgather hinv
          (by simpa [l₀, hmap_val] using hstep₀)
        have hpcInv' : PCInvAt demoStreamBuffers 0 3 l₀ f₀' st' := by
          have h := hinv'.pcInv; rw [hmap_val] at h; exact h
        have hs1_idx_le : st.s1 idx + 1 ≤ 19 := by
          rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
          · omega
          · obtain rfl : q = 0 := Subsingleton.elim q 0; rw [Fin.succ_zero_eq_one]; omega
        have hs1_idx' : st'.s1 idx = st.s1 idx + 1 := by
          have h := (hpcInv'.pc_k1 idx).symm.trans hpc_idx'
          have e := congrArg pcStageK1 h
          rw [pcStageK1_cursor demoStreamBuffers 0 3 idx (hpcInv'.s1_le idx),
              pcStageK1_cursor demoStreamBuffers 0 3 idx hs1_idx_le] at e; exact e
        have hs1_ne' : ∀ j : Fin 2, j ≠ idx → st'.s1 j = st.s1 j := by
          intro j hne
          have h := (hpcInv'.pc_k1 j).symm.trans ((hpc_ne' j hne).trans (hpcInv.pc_k1 j))
          have e := congrArg pcStageK1 h
          rw [pcStageK1_cursor demoStreamBuffers 0 3 j (hpcInv'.s1_le j),
              pcStageK1_cursor demoStreamBuffers 0 3 j (hpcInv.s1_le j)] at e; exact e
        have hst'_eq : st'.s1 0 = Function.update st.s1 idx (st.s1 idx + 1) 0 := by
          rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
          · rw [Function.update_self]; exact hs1_idx'
          · obtain rfl : q = 0 := Subsingleton.elim q 0
            rw [Fin.succ_zero_eq_one, Function.update_of_ne (by decide : (0 : Fin 2) ≠ 1)]
            exact hs1_ne' 0 (by decide)
        have hst'_1 : st'.s1 1 = Function.update st.s1 idx (st.s1 idx + 1) 1 := by
          rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
          · rw [Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0)]; exact hs1_ne' 1 (by decide)
          · obtain rfl : q = 0 := Subsingleton.elim q 0
            rw [Fin.succ_zero_eq_one, Function.update_self]; exact hs1_idx'
        have hm' : (11 - st'.s1 0) + (12 - st'.s1 1) ≤ m := by
          rw [hst'_eq, hst'_1]
          rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
          · simp only [Function.update_self, Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0)]
            have := hlt0 rfl; omega
          · obtain rfl : q = 0 := Subsingleton.elim q 0
            simp only [Fin.succ_zero_eq_one, Function.update_self, Function.update_of_ne (by decide : (0 : Fin 2) ≠ 1)]
            have := hlt1 rfl; omega
        have hs0' : st'.s1 0 ≤ 11 := by
          rw [hst'_eq]; rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
          · rw [Function.update_self]; have := hlt0 rfl; omega
          · obtain rfl : q = 0 := Subsingleton.elim q 0
            rw [Fin.succ_zero_eq_one, Function.update_of_ne (by decide : (0 : Fin 2) ≠ 1)]; exact hs0
        have hs1' : st'.s1 1 ≤ 12 := by
          rw [hst'_1]; rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
          · rw [Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0)]; exact hs1
          · obtain rfl : q = 0 := Subsingleton.elim q 0
            rw [Fin.succ_zero_eq_one, Function.update_self]; have := hlt1 rfl; omega
        have hnoI' := routing_stream_no_initiate_step hinv.pcInv hnoI (by simpa [l₀, hmap_val] using hstep₀)
        obtain ⟨rest, g, hrest, g1, g2, g3, g4, g5, g6, g7, g8⟩ :=
          ih f₀' f' st' hi' hm' hs0' hs1' hinv' hnoI' hmem' hhist' hpend' (by rw [hst'_eq]; exact hpc0') hpc1'
        exact ⟨.agent (k1Thread 0 3 idx) :: rest, g, Run.cons hstep_l hrest, g1, g2, g3, g4, g5, g6, g7, g8⟩
  exact hrec 23 (l₀.initial demoStreamInitState) (l.initial demoStreamInitState)
    ⟨fun _ => 0, fun _ => 0, fun _ _ => 0⟩
    ⟨fun _ => 0, fun _ _ => 0, fun _ _ => 0, fun _ => 0,
     fun _ => 0, fun _ => 0, fun _ _ => 0, fun _ _ => 0, fun _ => 0,
     fun _ _ => 0, fun _ _ => 0⟩
    (by simp) (by simp) (by simp)
    (by
      have h0 := streamInv_init demoCfg 1 1 Nat.one_pos demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
        1 2 4 0 symm reach w demoStreamInitState demoSchedA demoSchedA swizSched' x pe0 demoInit_zero1 demoInit_zero2
      exact h0)
    (by simp [l₀, Launch.initial, Config.toMachine, Machine.trace])
    rfl rfl rfl (by simp [l, l₀, routingConsumerLaunchNoK1Bar4, Launch.initial])
    (by simp [l, l₀, routingConsumerLaunchNoK1Bar4, Launch.initial])

/-- **Must-Fail Negative Theorem 1 (`#1945`): dropping K1 CTA phase barrier #4 (`.phase k1Cta 3`,
L151 between Phase 4 padding and Phase 5 scatter) causes BOTH a formal `DataRace` (`¬ DRF`) on
`sorted[0]` AND a corrupted routing handoff (`sorted[0] = -1 ≠ demoSwizRes.1 0`)!** -/
theorem dropped_k1_phase_barrier_not_drf
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) :
    let l := routingConsumerLaunchNoK1Bar4 demoCfg 1 1 demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
      1 2 4 demoSchedA demoSchedA (demoSwizSched.map Fin.val) 0 symm reach w
    ¬ DRF l demoStreamInitState ∧
    ∃ sched f, Run l (l.initial demoStreamInitState) sched f ∧
      DataRace l f.history ∧
      readCellInt f.mem 0 demoStreamBuffers.sorted 0 = padSentinel ∧
      readCellInt f.mem 0 demoStreamBuffers.sorted 0 ≠ demoSwizRes.1 0 := by
  dsimp only
  let l := routingConsumerLaunchNoK1Bar4 demoCfg 1 1 demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
    1 2 4 demoSchedA demoSchedA (demoSwizSched.map Fin.val) 0 symm reach w
  obtain ⟨sched, f, hrun, hpc0, hpc1, hmpad, hpadAcc, hrankAcc, htopk, hhist_f, hnoI⟩ :=
    exists_demo_k1_after_bar3_no_bar4 symm reach w
  have h3 : demoCfg.numBlockM * ((1 + 1 - 1) / 1) = 3 := rfl
  -- Step 1: thread 0 executes `k1Phase5` (writes `sorted[2]` with `.plain`) at index `i = f.history.length`
  have hcode0 : (l.program (k1Thread 0 3 0)).segment .k1Phase5 =
      k1Phase5Seg demoCfg demoStreamBuffers demoSchedA 0 3 := by
    simp [l, routingConsumerLaunchNoK1Bar4, routingConsumerLaunch, h3]
  set seg0 := k1Phase5Seg demoCfg demoStreamBuffers demoSchedA 0 3
  obtain ⟨mem1, hmem1⟩ : ∃ m, seg0.run f.mem = some m := ⟨_, rfl⟩
  let f1 : Config StreamPC := { f with
    mem := mem1
    history := f.history ++ [.segment (k1Thread 0 3 0) (seg0.reads f.mem) (seg0.writes f.mem)]
    pc := Function.update f.pc (k1Thread 0 3 0) (((l.program (k1Thread 0 3 0)).next .k1Phase5 f.mem).cursor) }
  have hstep0 : step l f (.agent (k1Thread 0 3 0)) f1 :=
    step.segment hpc0 hcode0 rfl (fun p hp => by
      refine ⟨accessibleAt_own_global symm _ p ?_, not_inFlight_of_no_initiate hnoI p⟩
      simp only [seg0, k1Phase5Seg, cellSeg, Set.mem_union, regionRange, Set.mem_setOf_eq] at hp
      repeat' (first | (rcases hp with hp | hp) | exact hp.1)) hmem1
  -- `k1Phase5` leaves `mpad[0] = 6` unchanged!
  obtain ⟨_, _, hfr0, _⟩ := k1Phase5_mem demoStreamBuffers_valid hmem1
  have hmpad1 : readCellNat mem1 0 demoStreamBuffers.mpad 0 = 6 := by
    rw [readCellNat_eq_of_cell (hfr0 _ (Or.inr ⟨demoStreamBuffers_valid.ne_of_idx 11 8, demoStreamBuffers_valid.ne_of_idx 11 3⟩))]
    exact hmpad
  -- Step 2: thread 1 executes `k1Phase4` (writes `sorted[0..5] := -1` with `.plain`) at index `i + 1`!
  have hpc1' : f1.pc (k1Thread 0 3 1) = some (.ready .k1Phase4) := by
    simp only [f1, Function.update_of_ne (k1Thread_0_ne_1 0 3).symm]; exact hpc1
  have hcode1 : (l.program (k1Thread 0 3 1)).segment .k1Phase4 =
      k1Phase4Seg demoCfg demoStreamBuffers 0 3 := by
    simp [l, routingConsumerLaunchNoK1Bar4, routingConsumerLaunch, h3, (k1Thread_0_ne_1 0 3).symm]
  set seg1 := k1Phase4Seg demoCfg demoStreamBuffers 0 3
  obtain ⟨mem2, hmem2⟩ : ∃ m, seg1.run mem1 = some m := ⟨_, rfl⟩
  have hnoI1 : ∀ y ∈ f1.trace, ∀ t, y.2 ≠ .initiate t := by
    intro y hy; simp only [f1, Config.toMachine, Machine.trace, List.filterMap_append, List.filterMap_cons,
      Occurrence.event?, List.filterMap_nil, List.append_nil] at hy; exact hnoI y hy
  let f2 : Config StreamPC := { f1 with
    mem := mem2
    history := f1.history ++ [.segment (k1Thread 0 3 1) (seg1.reads mem1) (seg1.writes mem1)]
    pc := Function.update f1.pc (k1Thread 0 3 1) (((l.program (k1Thread 0 3 1)).next .k1Phase4 mem1).cursor) }
  have hstep1 : step l f1 (.agent (k1Thread 0 3 1)) f2 :=
    step.segment hpc1' hcode1 rfl (fun p hp => by
      refine ⟨accessibleAt_own_global symm _ p ?_, not_inFlight_of_no_initiate hnoI1 p⟩
      simp only [seg1, k1Phase4Seg, cellSeg, Set.mem_union, regionRange, Set.mem_setOf_eq] at hp
      repeat' (first | (rcases hp with hp | hp) | exact hp.1)) hmem2
  have hrun2 : Run l (l.initial demoStreamInitState) (sched ++ [.agent (k1Thread 0 3 0), .agent (k1Thread 0 3 1)]) f2 :=
    run_append hrun (Run.cons hstep0 (Run.cons hstep1 (Run.nil f2)))
  -- Show `⟨.global 0, sorted, 2⟩ ∈ seg0.writes f.mem` AND `∈ seg1.writes mem1`!
  -- Because Barrier #4 was dropped, `k1Phase5` runs with un-zeroed `hist` (`hist 0 0 = 2`),
  -- scattering token 0 to `sorted[2]`; `k1Phase4` then overwrites `sorted[0..5]` with `padSentinel = -1`!
  have hw0 : (⟨.global 0, demoStreamBuffers.sorted, 2⟩ : Addr) ∈ seg0.writes f.mem := by
    simp only [seg0, k1Phase5Seg, cellSeg, Set.mem_union, Set.mem_setOf_eq]
    right; refine ⟨trivial, trivial, ?_⟩
    have hmap_eq : runK1ScatterMap demoCfg (topkOf demoCfg demoStreamBuffers 0 f.mem)
        (padAccOf demoCfg demoStreamBuffers 0 f.mem) (rankAccOf demoCfg demoStreamBuffers 0 f.mem)
        (histOf demoCfg demoStreamBuffers 0 f.mem) demoSchedA =
        runK1ScatterMap demoCfg demoTopkIds
          (ntokensPadByExpertAccFrom demoCfg (runCalcSortedGatherIndex demoCfg demoTopkIds demoStale demoSchedA demoSchedA).1)
          (ntokensByExpertByRankAccFrom (runCalcSortedGatherIndex demoCfg demoTopkIds demoStale demoSchedA demoSchedA).1)
          (runCalcSortedGatherIndex demoCfg demoTopkIds demoStale demoSchedA demoSchedA).1 demoSchedA := by
      rw [htopk, hhist_f]
      exact runK1ScatterMap_congr demoTopkIds_valid hpadAcc hrankAcc
    rw [hmap_eq]
    decide
  have hw1 : (⟨.global 0, demoStreamBuffers.sorted, 2⟩ : Addr) ∈ seg1.writes mem1 := by
    simp only [seg1, k1Phase4Seg, cellSeg, Set.mem_union, regionRange, Set.mem_setOf_eq]
    right; exact ⟨trivial, trivial, by rw [hmpad1]; decide⟩
  have hrace : DataRace l f2.history := by
    let idx := f.history.length
    have hget0 : f2.history[idx]? = some (.segment (k1Thread 0 3 0) (seg0.reads f.mem) (seg0.writes f.mem)) := by
      have hlen : idx < f1.history.length := by simp [f1, idx]
      have hf1 : f1.history[idx]? = some (.segment (k1Thread 0 3 0) (seg0.reads f.mem) (seg0.writes f.mem)) := by
        simp only [f1, idx]; exact getElem?_append_new _ _
      simp only [f2]; rw [getElem?_append_old hlen]; exact hf1
    have hget1 : f2.history[idx + 1]? = some (.segment (k1Thread 0 3 1) (seg1.reads mem1) (seg1.writes mem1)) := by
      have heq : idx + 1 = f1.history.length := by simp [f1, idx]
      simp only [f2, heq]; exact getElem?_append_new _ _
    refine ⟨idx, idx + 1, _, _, ⟨.global 0, demoStreamBuffers.sorted, 2⟩, .store, .store, .plain, .plain,
      Nat.lt_succ_self _, hget0, hget1,
      segment_access_iff.mpr ⟨rfl, Or.inr ⟨rfl, hw0⟩⟩,
      segment_access_iff.mpr ⟨rfl, Or.inr ⟨rfl, hw1⟩⟩,
      Or.inl rfl, by simp [Mode.AtomicFor],
      not_hb_succ_segments (k1Thread_0_ne_1 0 3) hget0 hget1⟩
  obtain ⟨_, hsort2, _, _⟩ := k1Phase4_mem demoStreamBuffers_valid hmem2
  have hcorrupt : readCellInt f2.mem 0 demoStreamBuffers.sorted 0 = padSentinel := by
    change readCellInt mem2 0 demoStreamBuffers.sorted 0 = padSentinel
    rw [hsort2 0, hmpad1]; simp
  have hne_good : readCellInt f2.mem 0 demoStreamBuffers.sorted 0 ≠ demoSwizRes.1 0 := by
    rw [hcorrupt]
    decide
  exact ⟨fun hdrf => hdrf _ f2 hrun2 hrace,
    sched ++ [.agent (k1Thread 0 3 0), .agent (k1Thread 0 3 1)], f2, hrun2, hrace, hcorrupt, hne_good⟩

#axiomsClean dropped_k1_phase_barrier_not_drf

/--
info: Trust assumptions used by dropped_k1_phase_barrier_not_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions dropped_k1_phase_barrier_not_drf

/-! ## Section 4: Must-Fail Negative 2 — Dropping B3(b) Stream Order (`streamAcq book2`) -/

/-- Negative-control launch `routingConsumerLaunchNoStream2`: identical to `routingConsumerLaunch`
except consumer CTA 0 drops its B3(b) `same_rank_current_stream_order` wait (`streamAcq book2`)
and starts directly at `.consBody`. -/
noncomputable def routingConsumerLaunchNoStream2
    (cfg : RoutingConfig) (K bk : Nat) (B : StreamBuffers)
    (BN G N sam sak sbe sbk sbn scm scn : Nat)
    (swizRank localTpSize ntilesNextPow2 : Nat)
    (schedHist schedScatter : List (Fin cfg.M)) (schedSwizNat : List Nat)
    (rank : Rank) (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) :
    Launch StreamPC :=
  let base := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w
  { base with
    start := fun a => if a = gridAgent rank 0 then some .consBody else base.start a }

private theorem k1_seg_not_writes_ntiles (idx : Fin 2) (pc : StreamPC) (σ : DistState)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) :
    (⟨.global 0, demoStreamBuffers.ntiles, 0⟩ : Addr) ∉
      (((routingConsumerLaunch demoCfg 1 1 demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
        1 2 4 demoSchedA demoSchedA (demoSwizSched.map Fin.val) 0 symm reach w).program
        (k1Thread 0 3 idx)).segment pc).writes σ := by
  have h3 : demoCfg.numBlockM * ((1 + 1 - 1) / 1) = 3 := rfl
  rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
  · simp only [routingConsumerLaunch, h3, ↓reduceIte]
    cases pc <;> simp [k1Phase1Seg, k1Phase3Seg, k1Phase5Seg, noopSeg, cellSeg, regionRange, demoStreamBuffers]
  · obtain rfl : q = 0 := Subsingleton.elim q 0
    simp only [Fin.succ_zero_eq_one, routingConsumerLaunch, h3, (k1Thread_0_ne_1 0 3).symm, ↓reduceIte]
    cases pc <;> simp [k1Phase2Seg, k1Phase4Seg, noopSeg, cellSeg, regionRange, demoStreamBuffers]

private theorem k2_seg_not_writes_ntiles (idx : Fin 2) (pc : StreamPC) (hne : pc ≠ .k2Phase5) (σ : DistState)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) :
    (⟨.global 0, demoStreamBuffers.ntiles, 0⟩ : Addr) ∉
      (((routingConsumerLaunch demoCfg 1 1 demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
        1 2 4 demoSchedA demoSchedA (demoSwizSched.map Fin.val) 0 symm reach w).program
        (k2Thread 0 3 idx)).segment pc).writes σ := by
  have h3 : demoCfg.numBlockM * ((1 + 1 - 1) / 1) = 3 := rfl
  rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
  · simp only [routingConsumerLaunch, h3,
      (k1Thread_ne_k2Thread 0 3 0 0).symm, (k1Thread_ne_k2Thread 0 3 1 0).symm, ↓reduceIte]
    cases pc
    all_goals first
      | exact absurd rfl hne
      | simp [k2Phase1Seg, k2Phase3Seg, noopSeg, cellSeg, regionRange, demoStreamBuffers]
  · obtain rfl : q = 0 := Subsingleton.elim q 0
    simp only [Fin.succ_zero_eq_one, routingConsumerLaunch, h3,
      (k1Thread_ne_k2Thread 0 3 0 1).symm, (k1Thread_ne_k2Thread 0 3 1 1).symm,
      (k2Thread_0_ne_1 0 3).symm, ↓reduceIte]
    cases pc <;> simp [k2Phase2Seg, k2Phase4Seg, noopSeg, cellSeg, regionRange, demoStreamBuffers]

/-- Helper: reachability of the state right before K2 Phase 5 (`s2 0 = 18`, `k2Thread 0` at
`.k2Phase5`) in `routingConsumerLaunch` using ONLY K1 and K2 steps (never stepping any consumer CTA),
while keeping `ntiles[0] = 0` and `c[0] = 999` stale. -/
private theorem exists_demo_before_k2_phase5
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) :
    let l₀ := routingConsumerLaunch demoCfg 1 1 demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
      1 2 4 demoSchedA demoSchedA (demoSwizSched.map Fin.val) 0 symm reach w
    ∃ sched f, Run l₀ (l₀.initial demoStreamInitState) sched f ∧
      (∀ c ∈ sched, ∃ a, a ≠ gridAgent 0 0 ∧ c = .agent a) ∧
      f.pc (k2Thread 0 3 0) = some (.ready .k2Phase5) ∧
      f.mem.cell ⟨.global 0, demoStreamBuffers.ntiles, 0⟩ = MemCell.of .int 0 ∧
      f.mem.cell ⟨.global 0, demoStreamBuffers.c, 0⟩ = MemCell.of .fp16 (some 999) ∧
      DistState.SameLocal (gridAgent 0 0) demoStreamInitState f.mem ∧
      (∀ x ∈ f.trace, ∀ t, x.2 ≠ .initiate t) := by
  dsimp only
  let l₀ := routingConsumerLaunch demoCfg 1 1 demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
    1 2 4 demoSchedA demoSchedA (demoSwizSched.map Fin.val) 0 symm reach w
  let x : RankTensor demoCfg.tpSize (Fin demoCfg.rows × Fin 1) :=
    fun q ik => bufOf demoStreamBlockState demoStreamBuffers.a 1 1 (finProdFinEquiv (q, ik.1)).val ik.2.val
  let pe0 : Fin demoCfg.tpSize := ⟨0, by decide⟩
  have hv : ∀ p, (demoStreamInitState.view (gridAgent 0 p)).mem = demoStreamBlockState.mem :=
    view_single_mem demoStreamBlockState
  have hsched_eq : ntilesFrom demoCfg
      (runCalcSortedGatherIndex demoCfg (topkOf demoCfg demoStreamBuffers 0 demoStreamInitState)
        (readCellInt demoStreamInitState 0 demoStreamBuffers.sorted) demoSchedA demoSchedA).1 =
      ntilesFrom demoCfg
        (runCalcSortedGatherIndex demoCfg demoTopkIds demoStale demoSchedA demoSchedA).1 := by
    rw [demoInit_topk, demoInit_sorted]
  let swizSched' : List (Fin (ntilesFrom demoCfg
      (runCalcSortedGatherIndex demoCfg (topkOf demoCfg demoStreamBuffers 0 demoStreamInitState)
        (readCellInt demoStreamInitState 0 demoStreamBuffers.sorted) demoSchedA demoSchedA).1)) :=
    demoSwizSched.map (Fin.cast hsched_eq.symm)
  have hmap_val : swizSched'.map Fin.val = demoSwizSched.map Fin.val := by
    show (demoSwizSched.map (Fin.cast hsched_eq.symm)).map Fin.val = demoSwizSched.map Fin.val
    rw [List.map_map]
    congr 1
  have hSwiz' : IsAtomicSchedule _ swizSched' := by
    refine ⟨demoSwizSched_isAtomic.1.map (fun _ _ h => Fin.ext (by simpa using congrArg Fin.val h)), fun t => ?_⟩
    exact List.mem_map.mpr ⟨t.cast hsched_eq, demoSwizSched_isAtomic.2 (t.cast hsched_eq), Fin.ext rfl⟩
  have hgather : Gathered (demoCfg.toShape 1 1 Nat.one_pos) x pe0
      (bufOf (demoStreamInitState.view (gridAgent 0 0)) demoStreamBuffers.a 1 1) := by
    rw [bufOf_congr (hv 0)]; exact gathered_of_buf (demoCfg.toShape 1 1 Nat.one_pos) pe0 _
  -- Step K1 to completion (38 steps), then K2 up to `(s2 0 = 18, s2 1 = 18)` (36 steps) — never touching `B.ntiles` or `gridAgent 0 0`!
  have hrec : ∀ m (f : Config StreamPC) (st : PCStages 3) (hi : HistIdx 3),
      (38 - st.s1 0 - st.s1 1) + (36 - st.s2 0 - st.s2 1) ≤ m →
      st.s2 0 ≤ 18 → st.s2 1 ≤ 18 →
      (∀ p (hp : p < 3), st.sc p hp = 0) →
      StreamInvAt demoCfg 1 1 Nat.one_pos demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
        1 2 4 0 symm reach w demoStreamInitState demoSchedA demoSchedA swizSched' x pe0 f st hi →
      f.mem.cell ⟨.global 0, demoStreamBuffers.ntiles, 0⟩ = MemCell.of .int 0 →
      (∀ y ∈ f.trace, ∀ t, y.2 ≠ .initiate t) →
      ∃ rest g, Run l₀ f rest g ∧
        (∀ c ∈ rest, ∃ a, a ≠ gridAgent 0 0 ∧ c = .agent a) ∧
        g.pc (k2Thread 0 3 0) = some (.ready .k2Phase5) ∧
        g.mem.cell ⟨.global 0, demoStreamBuffers.ntiles, 0⟩ = MemCell.of .int 0 ∧
        g.mem.cell ⟨.global 0, demoStreamBuffers.c, 0⟩ = MemCell.of .fp16 (some 999) ∧
        DistState.SameLocal (gridAgent 0 0) demoStreamInitState g.mem ∧
        (∀ y ∈ g.trace, ∀ t, y.2 ≠ .initiate t) := by
    intro m
    induction m with
    | zero =>
      intro f st hi hm hs20 hs21 hsc0 hinv hnt hnoI
      have hpcInv : PCInvAt demoStreamBuffers 0 3 l₀ f st := by
        have h := hinv.pcInv; rw [hmap_val] at h; exact h
      have h10 := hpcInv.s1_le 0; have h11 := hpcInv.s1_le 1
      have h18_0 : st.s2 0 = 18 := by omega
      have hpc0 : f.pc (k2Thread 0 3 0) = some (.ready .k2Phase5) := by
        rw [hpcInv.pc_k2 0, h18_0]; rfl
      have hc999 : f.mem.cell ⟨.global 0, demoStreamBuffers.c, 0⟩ = MemCell.of .fp16 (some 999) := by
        by_cases hmem : ∃ p < 3, (⟨.global 0, demoStreamBuffers.c, 0⟩ : Addr) ∈
            consWriteSet demoCfg demoStreamBuffers 1 1 1 1 1 0
              (runRoutingAndSwizzle demoCfg (topkOf demoCfg demoStreamBuffers 0 demoStreamInitState)
                (readCellInt demoStreamInitState 0 demoStreamBuffers.sorted)
                (staleSwizOf demoStreamInitState 0 demoStreamBuffers) 1 2 4 demoSchedA demoSchedA swizSched') p
        · obtain ⟨p, hp, hcw⟩ := hmem
          have h := hinv.c_written p hp _ hcw
          rw [if_neg (by rw [hsc0 p hp]; omega)] at h
          exact h.trans (by
            rw [demoInit_cell demoStreamBuffers.c (demoStreamBuffers_valid.plain _ (by simp [StreamBuffers.allRegions]))]
            simp [demoStreamMem, demoStreamBuffers])
        · push Not at hmem
          exact (hinv.frame_c_other _ rfl rfl hmem).trans (by
            rw [demoInit_cell demoStreamBuffers.c (demoStreamBuffers_valid.plain _ (by simp [StreamBuffers.allRegions]))]
            simp [demoStreamMem, demoStreamBuffers])
      exact ⟨[], f, Run.nil f, fun _ hc => by simp at hc, hpc0, hnt, hc999,
        hinv.cons_local 0 (by decide) (by rw [hsc0 0 (by decide)]; omega), hnoI⟩
    | succ m ih =>
      intro f st hi hm hs20 hs21 hsc0 hinv hnt hnoI
      have hpcInv : PCInvAt demoStreamBuffers 0 3 l₀ f st := by
        have h := hinv.pcInv; rw [hmap_val] at h; exact h
      have h3 : demoCfg.numBlockM * ((1 + 1 - 1) / 1) = 3 := rfl
      by_cases hk1 : st.s1 0 < 19 ∨ st.s1 1 < 19
      · -- Phase A: step the K1 thread with smaller stage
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
        have hcur_ne : k1Cursor demoStreamBuffers 0 3 idx (st.s1 idx) ≠ none := by
          have hc : st.s1 idx = 0 ∨ st.s1 idx = 1 ∨ st.s1 idx = 2 ∨ st.s1 idx = 3 ∨ st.s1 idx = 4 ∨
              st.s1 idx = 5 ∨ st.s1 idx = 6 ∨ st.s1 idx = 7 ∨ st.s1 idx = 8 ∨ st.s1 idx = 9 ∨
              st.s1 idx = 10 ∨ st.s1 idx = 11 ∨ st.s1 idx = 12 ∨ st.s1 idx = 13 ∨ st.s1 idx = 14 ∨
              st.s1 idx = 15 ∨ st.s1 idx = 16 ∨ st.s1 idx = 17 ∨ st.s1 idx = 18 := by omega
          rcases hc with h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h <;> simp [k1Cursor, h]
        have hex : ∃ cur, f.pc (k1Thread 0 3 idx) = some cur := by
          rw [hpcInv.pc_k1 idx]
          cases hc : k1Cursor demoStreamBuffers 0 3 idx (st.s1 idx) with
          | none => exact absurd hc hcur_ne
          | some cur => exact ⟨cur, rfl⟩
        obtain ⟨cur, atPC⟩ := hex
        have hstep_ex : ∃ f', step l₀ f (.agent (k1Thread 0 3 idx)) f' ∧
            f'.mem.cell ⟨.global 0, demoStreamBuffers.ntiles, 0⟩ = MemCell.of .int 0 ∧
            f'.pc (k1Thread 0 3 idx) = k1Cursor demoStreamBuffers 0 3 idx (st.s1 idx + 1) ∧
            (∀ j : Fin 2, j ≠ idx → f'.pc (k1Thread 0 3 j) = f.pc (k1Thread 0 3 j)) ∧
            (∀ j : Fin 2, f'.pc (k2Thread 0 3 j) = f.pc (k2Thread 0 3 j)) ∧
            (∀ p < 3, f'.pc (gridAgent 0 p) = f.pc (gridAgent 0 p)) := by
          cases cur with
          | ready pc =>
            have hcur := (hpcInv.pc_k1 idx).symm.trans atPC
            obtain ⟨_, _, hnext⟩ := k1_seg_cursor demoStreamBuffers 0 3 idx (hpcInv.s1_le idx) hcur
            obtain ⟨f', hf'⟩ := k1_ready_can_step (cfg := demoCfg) (K := 1) (bk := 1) (B := demoStreamBuffers)
              (BN := 1) (G := 1) (N := 1) (sam := 1) (sak := 1) (sbe := 1) (sbk := 1) (sbn := 1)
              (scm := 1) (scn := 1) (swizRank := 1) (localTpSize := 2) (ntilesNextPow2 := 4)
              (schedHist := demoSchedA) (schedScatter := demoSchedA) (schedSwizNat := swizSched'.map Fin.val)
              (rank := 0) (symm := symm) (reach := reach) (w := w) hnoI (by simpa [hmap_val] using atPC)
            rw [hmap_val] at hf'
            cases hf' with
            | @segment _ _ seg mem' atPC' hcode hown hacc hrun =>
              rw [h3] at atPC'; rw [atPC] at atPC'; cases atPC'
              have hnt' : mem'.cell ⟨.global 0, demoStreamBuffers.ntiles, 0⟩ = MemCell.of .int 0 := by
                have hsound := (routingConsumerLaunch_sound demoCfg 1 1 demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
                  1 2 4 demoSchedA demoSchedA (demoSwizSched.map Fin.val) 0 symm reach w).footprints
                  (k1Thread 0 3 idx) pc
                rw [h3] at hcode; rw [← hcode] at hsound
                have hnotw : (⟨.global 0, demoStreamBuffers.ntiles, 0⟩ : Addr) ∉ seg.writes f.mem := by
                  rw [hcode]; exact k1_seg_not_writes_ntiles idx pc f.mem symm reach w
                exact (hsound.frame f.mem mem' hrun _ hnotw).trans hnt
              refine ⟨_, step.segment atPC hcode hown hacc hrun, hnt', ?_, ?_, ?_, ?_⟩
              · simp only [Function.update_self]
                have heq : (l₀.program (k1Thread 0 3 idx)).next pc f.mem =
                    k1Next demoStreamBuffers 0 3 (k1Thread 0 3 idx) pc := by
                  rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
                  · simp [l₀, routingConsumerLaunch, h3]
                  · obtain rfl : q = 0 := Subsingleton.elim q 0
                    simp [l₀, routingConsumerLaunch, h3, (k1Thread_0_ne_1 0 3).symm]
                rw [heq]; exact hnext
              · intro j hne; simp only [Function.update_of_ne (fun e => hne (k1Thread_inj e))]
              · intro j; simp only [Function.update_of_ne (k1Thread_ne_k2Thread 0 3 idx j).symm]
              · intro p _; simp only [Function.update_of_ne (k1Thread_ne_gridAgent 0 3 p idx).symm]
            | fire atPC' _ _ => rw [h3] at atPC'; rw [atPC] at atPC'; cases atPC'
          | waiting h t k =>
            have hcur := (hpcInv.pc_k1 idx).symm.trans atPC
            have hnopf : ∀ e : Emission, ¬ PendingFence f.toMachine e := fun e => by
              rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [Config.toMachine, hpcInv.pending_nil] at ho
            have hwithin : ∀ e : Emission, e.actor = k1Thread 0 3 idx →
                ∀ y ∈ [e], y.actor.within (k1Thread 0 3 idx) := by
              intro e he y hy; simp only [List.mem_singleton] at hy; subst hy; rw [he]; simp [k1Thread, Agent.within]
            rcases k1_wait_shape demoStreamBuffers 0 3 idx (hpcInv.s1_le idx) hcur with
              ⟨b₀, hs, rfl, rfl, hk⟩ | ⟨b₀, hs, rfl, rfl, hk⟩ | ⟨hs, rfl, rfl, hk⟩
            · have fg := FireGroup.cons (l := l₀) (program := k1Thread 0 3 idx)
                (x := barArrive (k1Thread 0 3 idx) (k1Cta 0 3) b₀.val)
                (by intro k' p' m' h'; simp [barArrive, Event.accesses, Bump.accesses] at h')
                (fun _ p _ _ => not_inFlight_of_no_initiate hnoI p) (hnopf _)
                (Fire.bump _ _ _ (fun _ => rfl)) (FireGroup.nil _)
              refine ⟨_, step.fire atPC (hwithin _ rfl) fg, hnt,
                by simp only [Function.update_self]; exact hk _,
                fun j hne => by simp only [Function.update_of_ne (fun e => hne (k1Thread_inj e))],
                fun j => by simp only [Function.update_of_ne (k1Thread_ne_k2Thread 0 3 idx j).symm],
                fun p _ => by simp only [Function.update_of_ne (k1Thread_ne_gridAgent 0 3 p idx).symm]⟩
            · have hge2 : 2 ≤ Counter.value l₀.initialCount f.trace (.phase (k1Cta 0 3) b₀.val) := by
                have hcnt := hpcInv.k1_bar_count b₀
                change 2 ≤ Counter.value l₀.initialCount f.trace (.phase (k1Cta 0 3) b₀.val)
                rw [hcnt]
                have h0 : 4 * b₀.val + 2 ≤ st.s1 0 := by have := hmin 0; omega
                have h1 : 4 * b₀.val + 2 ≤ st.s1 1 := by have := hmin 1; omega
                simp [h0, h1]
              have fg := FireGroup.cons (l := l₀) (program := k1Thread 0 3 idx)
                (x := barWait (k1Thread 0 3 idx) (k1Cta 0 3) b₀.val)
                (by intro k' p' m' h'; simp [barWait, Event.accesses] at h')
                (fun _ p _ _ => not_inFlight_of_no_initiate hnoI p) (hnopf _)
                (Fire.wait _ _ .ge 2 _ _ rfl hge2) (FireGroup.nil _)
              refine ⟨_, step.fire atPC (hwithin _ rfl) fg, hnt,
                by simp only [Function.update_self]; exact hk _,
                fun j hne => by simp only [Function.update_of_ne (fun e => hne (k1Thread_inj e))],
                fun j => by simp only [Function.update_of_ne (k1Thread_ne_k2Thread 0 3 idx j).symm],
                fun p _ => by simp only [Function.update_of_ne (k1Thread_ne_gridAgent 0 3 p idx).symm]⟩
            · have fg := FireGroup.cons (l := l₀) (program := k1Thread 0 3 idx)
                (x := streamRel (book1 demoStreamBuffers 0 3) (k1Thread 0 3 idx))
                (by intro k' p' m' h'; simp [streamRel, streamAcq, book1, book2, Bookkeeping.release, Bookkeeping.acquire, Event.accesses, Bump.accesses] at h'; rcases h' with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, streamWord1, streamWord2, streamRel, streamAcq, k1Thread, k1Cta, k2Thread, k2Cta, gridAgent, gridCta, Agent.rankOf])
                (fun _ p _ _ => not_inFlight_of_no_initiate hnoI p) (hnopf _)
                (Fire.bump _ _ _ (fun _ => hinv.sw1_val)) (FireGroup.nil _)
              refine ⟨_, step.fire atPC (hwithin _ rfl) fg, ?_,
                by simp only [Function.update_self]; exact hk _,
                fun j hne => by simp only [Function.update_of_ne (fun e => hne (k1Thread_inj e))],
                fun j => by simp only [Function.update_of_ne (k1Thread_ne_k2Thread 0 3 idx j).symm],
                fun p _ => by simp only [Function.update_of_ne (k1Thread_ne_gridAgent 0 3 p idx).symm]⟩
              exact (w.read_other f.mem (streamWord1 demoStreamBuffers 0) _ _ (by decide)).trans hnt
        obtain ⟨f', hstep, hnt', hpc1_idx, hpc1_ne, hpc2_eq, hpcc_eq⟩ := hstep_ex
        obtain ⟨st', hi', hinv'⟩ := streamInv_step demoStreamBuffers_valid
          (by rw [demoInit_topk]; exact demoTopkIds_valid) (by decide) (by decide) (by decide)
          (by rw [demoInit_topk, demo_ntilesPad_eq]; decide)
          demoSchedA_isAtomic demoSchedA_isAtomic hSwiz' demoInit_host demoInit_grid hgather hinv
          (by simpa [l₀, hmap_val] using hstep)
        have hpcInv' : PCInvAt demoStreamBuffers 0 3 l₀ f' st' := by
          have h := hinv'.pcInv; rw [hmap_val] at h; exact h
        have hs1_idx : st'.s1 idx = st.s1 idx + 1 := by
          have h := (hpcInv'.pc_k1 idx).symm.trans hpc1_idx
          have e := congrArg pcStageK1 h
          rw [pcStageK1_cursor demoStreamBuffers 0 3 idx (hpcInv'.s1_le idx),
              pcStageK1_cursor demoStreamBuffers 0 3 idx (by omega)] at e; exact e
        have hs1_ne : ∀ j : Fin 2, j ≠ idx → st'.s1 j = st.s1 j := by
          intro j hne
          have h := (hpcInv'.pc_k1 j).symm.trans ((hpc1_ne j hne).trans (hpcInv.pc_k1 j))
          have e := congrArg pcStageK1 h
          rw [pcStageK1_cursor demoStreamBuffers 0 3 j (hpcInv'.s1_le j),
              pcStageK1_cursor demoStreamBuffers 0 3 j (hpcInv.s1_le j)] at e; exact e
        have hs2_eq : ∀ j : Fin 2, st'.s2 j = st.s2 j := by
          intro j
          have h := (hpcInv'.pc_k2 j).symm.trans ((hpc2_eq j).trans (hpcInv.pc_k2 j))
          have e := congrArg pcStageK2 h
          rw [pcStageK2_cursor demoStreamBuffers 0 3 j (hpcInv'.s2_le j),
              pcStageK2_cursor demoStreamBuffers 0 3 j (hpcInv.s2_le j)] at e; exact e
        have hsc_eq : ∀ p (hp : p < 3), st'.sc p hp = 0 := by
          intro p hp
          have h := (hpcInv'.pc_cons p hp).symm.trans ((hpcc_eq p hp).trans (hpcInv.pc_cons p hp))
          have e := congrArg pcStageCons h
          rw [pcStageCons_cursor demoStreamBuffers 0 3 p (hpcInv'.sc_le p hp),
              pcStageCons_cursor demoStreamBuffers 0 3 p (hpcInv.sc_le p hp)] at e
          exact e.trans (hsc0 p hp)
        have hm' : (38 - st'.s1 0 - st'.s1 1) + (36 - st'.s2 0 - st'.s2 1) ≤ m := by
          rw [hs2_eq 0, hs2_eq 1]
          have h10 := hpcInv.s1_le 0; have h11 := hpcInv.s1_le 1
          rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
          · rw [hs1_idx, hs1_ne 1 (by decide)]; omega
          · obtain rfl : q = 0 := Subsingleton.elim q 0
            rw [Fin.succ_zero_eq_one] at hs1_idx hs1_ne hlt19
            rw [hs1_idx, hs1_ne 0 (by decide)]; omega
        have hnoI' := routing_stream_no_initiate_step hinv.pcInv hnoI (by simpa [l₀, hmap_val] using hstep)
        obtain ⟨rest, g, hrest, hsc_rest, g1, g2, g3, g4, g5⟩ :=
          ih f' st' hi' hm' (by rw [hs2_eq 0]; exact hs20) (by rw [hs2_eq 1]; exact hs21) hsc_eq hinv' hnt' hnoI'
        exact ⟨.agent (k1Thread 0 3 idx) :: rest, g, Run.cons hstep hrest,
          fun c hc => by
            rcases List.mem_cons.mp hc with rfl | hc'
            · exact ⟨k1Thread 0 3 idx, k1Thread_ne_gridAgent 0 3 0 idx, rfl⟩
            · exact hsc_rest c hc',
          g1, g2, g3, g4, g5⟩
      · -- Phase B: K1 is done (`s1 0 = 19 ∧ s1 1 = 19`). Check if K2 is already at `(18, 18)`.
        have hk1_done : st.s1 0 = 19 ∧ st.s1 1 = 19 := by
          have := hpcInv.s1_le 0; have := hpcInv.s1_le 1; omega
        by_cases hk2 : st.s2 0 < 18 ∨ st.s2 1 < 18
        · have hpick : ∃ idx : Fin 2, st.s2 idx < 18 ∧ ∀ j : Fin 2, st.s2 idx ≤ st.s2 j := by
            by_cases hle : st.s2 0 ≤ st.s2 1
            · refine ⟨0, by omega, fun j => ?_⟩
              rcases Fin.eq_zero_or_eq_succ j with rfl | ⟨q, rfl⟩
              · exact le_refl _
              · obtain rfl : q = 0 := Subsingleton.elim q 0; exact hle
            · refine ⟨1, by omega, fun j => ?_⟩
              rcases Fin.eq_zero_or_eq_succ j with rfl | ⟨q, rfl⟩
              · omega
              · obtain rfl : q = 0 := Subsingleton.elim q 0; exact le_refl _
          obtain ⟨idx, hlt18, hmin⟩ := hpick
          have hcur_ne : k2Cursor demoStreamBuffers 0 3 idx (st.s2 idx) ≠ none := by
            have hc : st.s2 idx = 0 ∨ st.s2 idx = 1 ∨ st.s2 idx = 2 ∨ st.s2 idx = 3 ∨ st.s2 idx = 4 ∨
                st.s2 idx = 5 ∨ st.s2 idx = 6 ∨ st.s2 idx = 7 ∨ st.s2 idx = 8 ∨ st.s2 idx = 9 ∨
                st.s2 idx = 10 ∨ st.s2 idx = 11 ∨ st.s2 idx = 12 ∨ st.s2 idx = 13 ∨ st.s2 idx = 14 ∨
                st.s2 idx = 15 ∨ st.s2 idx = 16 ∨ st.s2 idx = 17 := by omega
            rcases hc with h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h <;> simp [k2Cursor, h]
          have hex : ∃ cur, f.pc (k2Thread 0 3 idx) = some cur := by
            rw [hpcInv.pc_k2 idx]
            cases hc : k2Cursor demoStreamBuffers 0 3 idx (st.s2 idx) with
            | none => exact absurd hc hcur_ne
            | some cur => exact ⟨cur, rfl⟩
          obtain ⟨cur, atPC⟩ := hex
          have hstep_ex : ∃ f', step l₀ f (.agent (k2Thread 0 3 idx)) f' ∧
              f'.mem.cell ⟨.global 0, demoStreamBuffers.ntiles, 0⟩ = MemCell.of .int 0 ∧
              f'.pc (k2Thread 0 3 idx) = k2Cursor demoStreamBuffers 0 3 idx (st.s2 idx + 1) ∧
              (∀ j : Fin 2, j ≠ idx → f'.pc (k2Thread 0 3 j) = f.pc (k2Thread 0 3 j)) ∧
              (∀ j : Fin 2, f'.pc (k1Thread 0 3 j) = f.pc (k1Thread 0 3 j)) ∧
              (∀ p < 3, f'.pc (gridAgent 0 p) = f.pc (gridAgent 0 p)) := by
            cases cur with
            | ready pc =>
              have hcur := (hpcInv.pc_k2 idx).symm.trans atPC
              obtain ⟨_, _, hnext⟩ := k2_seg_cursor demoStreamBuffers 0 3 idx (hpcInv.s2_le idx) hcur
              obtain ⟨f', hf'⟩ := k2_ready_can_step (cfg := demoCfg) (K := 1) (bk := 1) (B := demoStreamBuffers)
                (BN := 1) (G := 1) (N := 1) (sam := 1) (sak := 1) (sbe := 1) (sbk := 1) (sbn := 1)
                (scm := 1) (scn := 1) (swizRank := 1) (localTpSize := 2) (ntilesNextPow2 := 4)
                (schedHist := demoSchedA) (schedScatter := demoSchedA) (schedSwizNat := swizSched'.map Fin.val)
                (rank := 0) (symm := symm) (reach := reach) (w := w) hnoI (by simpa [hmap_val] using atPC)
              rw [hmap_val] at hf'
              cases hf' with
              | @segment _ _ seg mem' atPC' hcode hown hacc hrun =>
                rw [h3] at atPC'; rw [atPC] at atPC'; cases atPC'
                have hne_p5 : pc ≠ .k2Phase5 := by
                  intro heq; subst heq
                  have hc : st.s2 idx = 0 ∨ st.s2 idx = 1 ∨ st.s2 idx = 2 ∨ st.s2 idx = 3 ∨ st.s2 idx = 4 ∨
                      st.s2 idx = 5 ∨ st.s2 idx = 6 ∨ st.s2 idx = 7 ∨ st.s2 idx = 8 ∨ st.s2 idx = 9 ∨
                      st.s2 idx = 10 ∨ st.s2 idx = 11 ∨ st.s2 idx = 12 ∨ st.s2 idx = 13 ∨ st.s2 idx = 14 ∨
                      st.s2 idx = 15 ∨ st.s2 idx = 16 ∨ st.s2 idx = 17 := by omega
                  rcases hc with h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h <;> simp [k2Cursor, h] at hcur
                have hnt' : mem'.cell ⟨.global 0, demoStreamBuffers.ntiles, 0⟩ = MemCell.of .int 0 := by
                  have hsound := (routingConsumerLaunch_sound demoCfg 1 1 demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
                    1 2 4 demoSchedA demoSchedA (demoSwizSched.map Fin.val) 0 symm reach w).footprints
                    (k2Thread 0 3 idx) pc
                  rw [h3] at hcode; rw [← hcode] at hsound
                  have hnotw : (⟨.global 0, demoStreamBuffers.ntiles, 0⟩ : Addr) ∉ seg.writes f.mem := by
                    rw [hcode]; exact k2_seg_not_writes_ntiles idx pc hne_p5 f.mem symm reach w
                  exact (hsound.frame f.mem mem' hrun _ hnotw).trans hnt
                refine ⟨_, step.segment atPC hcode hown hacc hrun, hnt', ?_, ?_, ?_, ?_⟩
                · simp only [Function.update_self]
                  have heq : (l₀.program (k2Thread 0 3 idx)).next pc f.mem =
                      k2Next demoStreamBuffers 0 3 (k2Thread 0 3 idx) pc := by
                    rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
                    · simp [l₀, routingConsumerLaunch, h3,
                        (k1Thread_ne_k2Thread 0 3 0 0).symm, (k1Thread_ne_k2Thread 0 3 1 0).symm]
                    · obtain rfl : q = 0 := Subsingleton.elim q 0
                      simp [l₀, routingConsumerLaunch, h3,
                        (k1Thread_ne_k2Thread 0 3 0 1).symm, (k1Thread_ne_k2Thread 0 3 1 1).symm,
                        (k2Thread_0_ne_1 0 3).symm]
                  rw [heq]; exact hnext
                · intro j hne; simp only [Function.update_of_ne (fun e => hne (k2Thread_inj e))]
                · intro j; simp only [Function.update_of_ne (k1Thread_ne_k2Thread 0 3 j idx)]
                · intro p _; simp only [Function.update_of_ne (k2Thread_ne_gridAgent 0 3 p idx).symm]
              | fire atPC' _ _ => rw [h3] at atPC'; rw [atPC] at atPC'; cases atPC'
            | waiting h t k =>
              have hcur := (hpcInv.pc_k2 idx).symm.trans atPC
              have hnopf : ∀ e : Emission, ¬ PendingFence f.toMachine e := fun e => by
                rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [Config.toMachine, hpcInv.pending_nil] at ho
              have hwithin : ∀ e : Emission, e.actor = k2Thread 0 3 idx →
                  ∀ y ∈ [e], y.actor.within (k2Thread 0 3 idx) := by
                intro e he y hy; simp only [List.mem_singleton] at hy; subst hy; rw [he]; simp [k2Thread, Agent.within]
              rcases k2_wait_shape demoStreamBuffers 0 3 idx (hpcInv.s2_le idx) hcur with
                ⟨hs, rfl, rfl, hk⟩ | ⟨b₀, hs, rfl, rfl, hk⟩ | ⟨b₀, hs, rfl, rfl, hk⟩ | ⟨hs, rfl, rfl, hk⟩
              · have hsw1 : f.toMachine.count? l₀.initialCount (.word (streamWord1 demoStreamBuffers 0)) = some 2 := by
                  have := hinv.sw1_val; simp [hk1_done.1, hk1_done.2] at this; exact this
                have fg := FireGroup.cons (l := l₀) (program := k2Thread 0 3 idx)
                  (x := streamAcq (book1 demoStreamBuffers 0 3) (k2Thread 0 3 idx))
                  (by intro k' p' m' h'; simp [streamRel, streamAcq, book1, book2, Bookkeeping.release, Bookkeeping.acquire, Event.accesses, Bump.accesses] at h'; rcases h' with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, streamWord1, streamWord2, streamRel, streamAcq, k1Thread, k1Cta, k2Thread, k2Cta, gridAgent, gridCta, Agent.rankOf])
                  (fun _ p _ _ => not_inFlight_of_no_initiate hnoI p) (hnopf _)
                  (Fire.wait _ _ .ge 2 _ _ hsw1 (le_refl 2)) (FireGroup.nil _)
                refine ⟨_, step.fire atPC (hwithin _ rfl) fg, hnt,
                  by simp only [Function.update_self]; exact hk _,
                  fun j hne => by simp only [Function.update_of_ne (fun e => hne (k2Thread_inj e))],
                  fun j => by simp only [Function.update_of_ne (k1Thread_ne_k2Thread 0 3 j idx)],
                  fun p _ => by simp only [Function.update_of_ne (k2Thread_ne_gridAgent 0 3 p idx).symm]⟩
              · have fg := FireGroup.cons (l := l₀) (program := k2Thread 0 3 idx)
                  (x := barArrive (k2Thread 0 3 idx) (k2Cta 0 3) b₀.val)
                  (by intro k' p' m' h'; simp [barArrive, Event.accesses, Bump.accesses] at h')
                  (fun _ p _ _ => not_inFlight_of_no_initiate hnoI p) (hnopf _)
                  (Fire.bump _ _ _ (fun _ => rfl)) (FireGroup.nil _)
                refine ⟨_, step.fire atPC (hwithin _ rfl) fg, hnt,
                  by simp only [Function.update_self]; exact hk _,
                  fun j hne => by simp only [Function.update_of_ne (fun e => hne (k2Thread_inj e))],
                  fun j => by simp only [Function.update_of_ne (k1Thread_ne_k2Thread 0 3 j idx)],
                  fun p _ => by simp only [Function.update_of_ne (k2Thread_ne_gridAgent 0 3 p idx).symm]⟩
              · have hge2 : 2 ≤ Counter.value l₀.initialCount f.trace (.phase (k2Cta 0 3) b₀.val) := by
                  have hcnt := hpcInv.k2_bar_count b₀
                  change 2 ≤ Counter.value l₀.initialCount f.trace (.phase (k2Cta 0 3) b₀.val)
                  rw [hcnt]
                  have h0 : 4 * b₀.val + 4 ≤ st.s2 0 := by have := hmin 0; omega
                  have h1 : 4 * b₀.val + 4 ≤ st.s2 1 := by have := hmin 1; omega
                  simp [h0, h1]
                have fg := FireGroup.cons (l := l₀) (program := k2Thread 0 3 idx)
                  (x := barWait (k2Thread 0 3 idx) (k2Cta 0 3) b₀.val)
                  (by intro k' p' m' h'; simp [barWait, Event.accesses] at h')
                  (fun _ p _ _ => not_inFlight_of_no_initiate hnoI p) (hnopf _)
                  (Fire.wait _ _ .ge 2 _ _ rfl hge2) (FireGroup.nil _)
                refine ⟨_, step.fire atPC (hwithin _ rfl) fg, hnt,
                  by simp only [Function.update_self]; exact hk _,
                  fun j hne => by simp only [Function.update_of_ne (fun e => hne (k2Thread_inj e))],
                  fun j => by simp only [Function.update_of_ne (k1Thread_ne_k2Thread 0 3 j idx)],
                  fun p _ => by simp only [Function.update_of_ne (k2Thread_ne_gridAgent 0 3 p idx).symm]⟩
              · omega
          obtain ⟨f', hstep, hnt', hpc2_idx, hpc2_ne, hpc1_eq, hpcc_eq⟩ := hstep_ex
          obtain ⟨st', hi', hinv'⟩ := streamInv_step demoStreamBuffers_valid
            (by rw [demoInit_topk]; exact demoTopkIds_valid) (by decide) (by decide) (by decide)
            (by rw [demoInit_topk, demo_ntilesPad_eq]; decide)
            demoSchedA_isAtomic demoSchedA_isAtomic hSwiz' demoInit_host demoInit_grid hgather hinv
            (by simpa [l₀, hmap_val] using hstep)
          have hpcInv' : PCInvAt demoStreamBuffers 0 3 l₀ f' st' := by
            have h := hinv'.pcInv; rw [hmap_val] at h; exact h
          have hs2_idx : st'.s2 idx = st.s2 idx + 1 := by
            have h := (hpcInv'.pc_k2 idx).symm.trans hpc2_idx
            have e := congrArg pcStageK2 h
            rw [pcStageK2_cursor demoStreamBuffers 0 3 idx (hpcInv'.s2_le idx),
                pcStageK2_cursor demoStreamBuffers 0 3 idx (by omega)] at e; exact e
          have hs2_ne : ∀ j : Fin 2, j ≠ idx → st'.s2 j = st.s2 j := by
            intro j hne
            have h := (hpcInv'.pc_k2 j).symm.trans ((hpc2_ne j hne).trans (hpcInv.pc_k2 j))
            have e := congrArg pcStageK2 h
            rw [pcStageK2_cursor demoStreamBuffers 0 3 j (hpcInv'.s2_le j),
                pcStageK2_cursor demoStreamBuffers 0 3 j (hpcInv.s2_le j)] at e; exact e
          have hs1_eq : ∀ j : Fin 2, st'.s1 j = st.s1 j := by
            intro j
            have h := (hpcInv'.pc_k1 j).symm.trans ((hpc1_eq j).trans (hpcInv.pc_k1 j))
            have e := congrArg pcStageK1 h
            rw [pcStageK1_cursor demoStreamBuffers 0 3 j (hpcInv'.s1_le j),
                pcStageK1_cursor demoStreamBuffers 0 3 j (hpcInv.s1_le j)] at e; exact e
          have hsc_eq : ∀ p (hp : p < 3), st'.sc p hp = 0 := by
            intro p hp
            have h := (hpcInv'.pc_cons p hp).symm.trans ((hpcc_eq p hp).trans (hpcInv.pc_cons p hp))
            have e := congrArg pcStageCons h
            rw [pcStageCons_cursor demoStreamBuffers 0 3 p (hpcInv'.sc_le p hp),
                pcStageCons_cursor demoStreamBuffers 0 3 p (hpcInv.sc_le p hp)] at e
            exact e.trans (hsc0 p hp)
          have hs20' : st'.s2 0 ≤ 18 := by
            rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
            · rw [hs2_idx]; omega
            · obtain rfl : q = 0 := Subsingleton.elim q 0
              rw [hs2_ne 0 (by decide)]; exact hs20
          have hs21' : st'.s2 1 ≤ 18 := by
            rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
            · rw [hs2_ne 1 (by decide)]; exact hs21
            · obtain rfl : q = 0 := Subsingleton.elim q 0
              rw [Fin.succ_zero_eq_one] at hs2_idx hlt18; rw [hs2_idx]; omega
          have hm' : (38 - st'.s1 0 - st'.s1 1) + (36 - st'.s2 0 - st'.s2 1) ≤ m := by
            rw [hs1_eq 0, hs1_eq 1]
            rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
            · rw [hs2_idx, hs2_ne 1 (by decide)]; omega
            · obtain rfl : q = 0 := Subsingleton.elim q 0
              rw [Fin.succ_zero_eq_one] at hs2_idx hs2_ne hlt18
              rw [hs2_idx, hs2_ne 0 (by decide)]; omega
          have hnoI' := routing_stream_no_initiate_step hinv.pcInv hnoI (by simpa [l₀, hmap_val] using hstep)
          obtain ⟨rest, g, hrest, hsc_rest, g1, g2, g3, g4, g5⟩ :=
            ih f' st' hi' hm' hs20' hs21' hsc_eq hinv' hnt' hnoI'
          exact ⟨.agent (k2Thread 0 3 idx) :: rest, g, Run.cons hstep hrest,
            fun c hc => by
              rcases List.mem_cons.mp hc with rfl | hc'
              · exact ⟨k2Thread 0 3 idx, k2Thread_ne_gridAgent 0 3 0 idx, rfl⟩
              · exact hsc_rest c hc',
            g1, g2, g3, g4, g5⟩
        · -- Already at `(s1 = 19, 19; s2 = 18, 18)`!
          exact ih f st hi (by omega) hs20 hs21 hsc0 hinv hnt hnoI
  exact hrec 74 (l₀.initial demoStreamInitState)
    ⟨fun _ => 0, fun _ => 0, fun _ _ => 0⟩
    ⟨fun _ => 0, fun _ _ => 0, fun _ _ => 0, fun _ => 0,
     fun _ => 0, fun _ => 0, fun _ _ => 0, fun _ _ => 0, fun _ => 0,
     fun _ _ => 0, fun _ _ => 0⟩
    (by simp) (by simp) (by simp) (fun _ _ => rfl)
    (streamInv_init demoCfg 1 1 Nat.one_pos demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
      1 2 4 0 symm reach w demoStreamInitState demoSchedA demoSchedA swizSched' x pe0 demoInit_zero1 demoInit_zero2)
    (by
      change demoStreamInitState.cell ⟨.global 0, demoStreamBuffers.ntiles, 0⟩ = MemCell.of .int 0
      rw [demoInit_cell demoStreamBuffers.ntiles (demoStreamBuffers_valid.plain _ (by simp [StreamBuffers.allRegions]))]
      simp [demoStreamMem, demoStreamBuffers])
    (by simp [l₀, Launch.initial, Config.toMachine, Machine.trace])

/-- **Must-Fail Negative Theorem 2 (`#1945`): dropping the B3(b) `same_rank_current_stream_order`
wait (`streamAcq book2`) on consumer CTA 0 causes BOTH a formal `DataRace` (`¬ DRF`) on
`ntiles[0]` AND a corrupted consumer output (`c[0] = 999 ≠ 2` after CTA 0 finishes)!** -/
theorem dropped_stream_order_not_drf
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) :
    let l := routingConsumerLaunchNoStream2 demoCfg 1 1 demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
      1 2 4 demoSchedA demoSchedA (demoSwizSched.map Fin.val) 0 symm reach w
    ¬ DRF l demoStreamInitState ∧
    ∃ sched f, Run l (l.initial demoStreamInitState) sched f ∧
      DataRace l f.history ∧
      f.pc (gridAgent 0 0) = none ∧
      f.mem.cell ⟨.global 0, demoStreamBuffers.c, 0⟩ = MemCell.of .fp16 (some 999) ∧
      f.mem.cell ⟨.global 0, demoStreamBuffers.c, 0⟩ ≠ MemCell.of .fp16 (some 2) := by
  dsimp only
  let l₀ := routingConsumerLaunch demoCfg 1 1 demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
    1 2 4 demoSchedA demoSchedA (demoSwizSched.map Fin.val) 0 symm reach w
  let l := routingConsumerLaunchNoStream2 demoCfg 1 1 demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
    1 2 4 demoSchedA demoSchedA (demoSwizSched.map Fin.val) 0 symm reach w
  obtain ⟨sched, f₀, hrun₀, hsched_ne, hpc_k2, hnt, hc999, hloc, hnoI⟩ :=
    exists_demo_before_k2_phase5 symm reach w
  have h3 : demoCfg.numBlockM * ((1 + 1 - 1) / 1) = 3 := rfl
  -- Transfer the K1+K2 prefix run from `l₀` to `l` (all stepped agents are `≠ gridAgent 0 0`)!
  obtain ⟨f, hrun, hmem, hhist, _, hpc_ne, hpc_cons0⟩ :=
    run_transfer_on_subset (l₁ := l₀) (l₂ := l) (S := fun a => a ≠ gridAgent 0 0)
      rfl rfl rfl (fun a _ => rfl)
      (fun a ha => by
        have hne : a ≠ gridAgent 0 0 := ha
        simp [l, l₀, routingConsumerLaunchNoStream2, hne])
      hrun₀ (fun c hc => by
        obtain ⟨a, ha, rfl⟩ := hsched_ne c hc
        exact ⟨a, ha, rfl⟩)
  have hpc0 : f.pc (gridAgent 0 0) = some (.ready .consBody) := by
    rw [hpc_cons0 (gridAgent 0 0) (fun h => h rfl)]
    simp [l, routingConsumerLaunchNoStream2, Launch.initial]
  have hpc_k2_f : f.pc (k2Thread 0 3 0) = some (.ready .k2Phase5) := by
    rw [hpc_ne (k2Thread 0 3 0) (k2Thread_ne_gridAgent 0 3 0 0), hpc_k2]
  have hnoI_f : ∀ y ∈ f.trace, ∀ t, y.2 ≠ .initiate t := by
    have htr : f.trace = f₀.trace := by simp [Config.toMachine, Machine.trace, hhist]
    rw [htr]; exact hnoI
  -- Step 1: consumer CTA 0 runs `.consBody` with stale `ntiles[0] = 0`, taking the early return!
  let body := consumerStmts demoStreamBuffers.a demoStreamBuffers.b demoStreamBuffers.c
    demoStreamBuffers.sorted demoStreamBuffers.experts demoStreamBuffers.tiled demoStreamBuffers.ntiles
    demoCfg.tileSizeM 1 1 1 demoCfg.topk demoCfg.M 1 1 1 1 1 1 1 1 1
  have hcode0 : (l.program (gridAgent 0 0)).segment .consBody = Segment.ofStmts (gridAgent 0 0) body := by
    simp only [l, routingConsumerLaunchNoStream2, routingConsumerLaunch, h3,
      if_neg (k1Thread_ne_gridAgent 0 3 0 0).symm, if_neg (k1Thread_ne_gridAgent 0 3 0 1).symm,
      if_neg (k2Thread_ne_gridAgent 0 3 0 0).symm, if_neg (k2Thread_ne_gridAgent 0 3 0 1).symm]
    simp [gridAgent, gridCta, body]
  have hpid0 : (f.mem.view (gridAgent 0 0)).pids 0 = 0 := rfl
  have hnp0 : (f.mem.view (gridAgent 0 0)).numPids 0 = 3 * ((1 + 1 - 1) / 1) := by
    rw [hmem]; exact (congrArg (fun s => s.numPids 0) hloc).symm.trans (demoInit_grid 0 (by decide))
  have hplain_nt : PlainRegion demoStreamBuffers.ntiles :=
    demoStreamBuffers_valid.plain _ (by simp [StreamBuffers.allRegions])
  have htbl_nt : tbl (f.mem.view (gridAgent 0 0)) demoStreamBuffers.ntiles 0 = 0 := by
    rw [tbl_eq_readCellInt f.mem 0 0 hplain_nt 0]
    unfold readCellInt cellInt
    rw [hmem, hnt]
    rfl
  obtain ⟨s0, htop_run, htop_mem, -, -, -, htop_cond⟩ :=
    top_run (f.mem.view (gridAgent 0 0)) demoStreamBuffers.ntiles 1 1 1 3 0
      Nat.one_pos Nat.one_pos Nat.one_pos hpid0 hnp0 (by decide)
  have hcond_false : s0.regs .bool [] topCond = some (Tile.scalar Bool.false) := by
    rw [htop_cond, htbl_nt]; rfl
  have hstep_append : ∀ xs ys (s : BlockState),
      stepStmts (xs ++ ys) s = (stepStmts xs s).bind (stepStmts ys) := by
    intro xs ys; induction xs with
    | nil => intro s; simp [stepStmts.nil]
    | cons x xs ih =>
      intro s; cases h : stepStmt x s with
      | none => unfold stepStmts; simp [h]
      | some s' => rw [List.cons_append, stepStmts.cons_some h, stepStmts.cons_some h, ih s']
  have hbody_run : stepStmts body (f.mem.view (gridAgent 0 0)) = some s0 := by
    unfold body consumerStmts
    rw [hstep_append, htop_run, Option.bind_some]
    have hif : ∀ b, stepStmt (.ifThen (.ref .bool [] topCond) b) s0 = some s0 := fun b => by
      simp [stepStmt, evalOp_ref, hcond_false]
    rw [stepStmts.cons_some (hif _), stepStmts.nil]
  have hseg0_run : (Segment.ofStmts (gridAgent 0 0) body).run f.mem =
      some (f.mem.setView (gridAgent 0 0) s0) := by
    rw [Segment.ofStmts_run_view, hbody_run, Option.map_some]
  -- Footprint of `body` on `f.mem`: reads `ntiles[0]` (and ONLY `ntiles`), writes `∅`!
  have hfoot_sub : (stmtsFoot body (f.mem.view (gridAgent 0 0))).1 ⊆ {x | x.1 = demoStreamBuffers.ntiles} ∧
      (stmtsFoot body (f.mem.view (gridAgent 0 0))).2 = ∅ := by
    unfold body consumerStmts
    rw [stmtsFoot_append _ _ htop_run, stmtsFoot_singleton, stmtFoot]
    simp only [opReads, evalOp_ref, hcond_false, Tile.scalar, Bool.false_eq_true, ↓reduceIte,
      Foot.seq_fst, Foot.seq_snd, Set.empty_union, Set.union_empty]
    exact top_foot demoStreamBuffers.ntiles 1 1 1 (f.mem.view (gridAgent 0 0))
  have hnt_read : (⟨.global 0, demoStreamBuffers.ntiles, 0⟩ : Addr) ∈
      (Segment.ofStmts (gridAgent 0 0) body).reads f.mem := by
    refine ⟨(demoStreamBuffers.ntiles, 0), ?_, ?_⟩
    · unfold body consumerStmts
      rw [stmtsFoot_append _ _ htop_run, Foot.seq_fst]
      left
      unfold topStmts
      have h1 : stepStmt (.assign .nat [] "pid" (.programId 0)) (f.mem.view (gridAgent 0 0)) =
          some ((f.mem.view (gridAgent 0 0)).setReg "pid" .nat [] (Tile.scalar 0)) :=
        stepStmt_assign_eq_some (by rw [evalOp_programId, hpid0])
      rw [stmtsFoot_cons_some h1, Foot.seq_fst]
      right
      have h2 : stepStmt (.assign .int [] "ntiles_pad"
          (.load .int (.region (Region.cast demoStreamBuffers.ntiles) (.constNat 0)) .none))
          ((f.mem.view (gridAgent 0 0)).setReg "pid" .nat [] (Tile.scalar 0)) =
          some (((f.mem.view (gridAgent 0 0)).setReg "pid" .nat [] (Tile.scalar 0)).setReg "ntiles_pad" .int []
            (Tile.scalar (tbl (f.mem.view (gridAgent 0 0)) demoStreamBuffers.ntiles 0))) := by
        apply stepStmt_assign_eq_some
        rw [evalOp_load_region_none, evalOp_constNat]
        rfl
      rw [stmtsFoot_cons_some h2, Foot.seq_fst]
      left
      simp only [stmtFoot, opReads, accessCells, Set.mem_union, Set.mem_setOf_eq]
      right; right
      exact ⟨Tile.scalar 0, evalOp_constNat .., PUnit.unit, trivial, rfl⟩
    · exact address_plain_gridAgent 0 0 hplain_nt 0
  have hacc0 : ∀ p ∈ (Segment.ofStmts (gridAgent 0 0) body).reads f.mem ∪
      (Segment.ofStmts (gridAgent 0 0) body).writes f.mem,
      AccessibleAt symm (gridAgent 0 0) p ∧ ¬ InFlight f.trace p := by
    intro p hp
    refine ⟨accessibleAt_own_global symm (gridAgent 0 0) p ?_, not_inFlight_of_no_initiate hnoI_f p⟩
    rcases hp with ⟨q, hq, rfl⟩ | ⟨q, hq, rfl⟩
    · have hqn : q.1 = demoStreamBuffers.ntiles := hfoot_sub.1 hq
      rw [hqn, address_plain_gridAgent 0 0 hplain_nt q.2]
      rfl
    · rw [hfoot_sub.2] at hq; exact absurd hq (Set.notMem_empty _)
  set seg0 := Segment.ofStmts (gridAgent 0 0) body
  set mem1 := f.mem.setView (gridAgent 0 0) s0
  let f1 : Config StreamPC := { f with
    mem := mem1
    history := f.history ++ [.segment (gridAgent 0 0) (seg0.reads f.mem) (seg0.writes f.mem)]
    pc := Function.update f.pc (gridAgent 0 0) (((l.program (gridAgent 0 0)).next .consBody f.mem).cursor) }
  have hstep0 : step l f (.agent (gridAgent 0 0)) f1 :=
    step.segment hpc0 hcode0 rfl hacc0 hseg0_run
  -- `mem1` has the exact same global cells as `f.mem`, so `c[0] = 999`!
  have hmem1_c : mem1.cell ⟨.global 0, demoStreamBuffers.c, 0⟩ = MemCell.of .fp16 (some 999) := by
    have hsound := Segment.ofStmts_footprintSound (gridCta 0 0) body
    have hnotw : (⟨.global 0, demoStreamBuffers.c, 0⟩ : Addr) ∉ seg0.writes f.mem := by
      rintro ⟨q, hq, _⟩; rw [hfoot_sub.2] at hq; exact absurd hq (Set.notMem_empty _)
    exact (hsound.frame f.mem mem1 hseg0_run _ hnotw).trans (hmem ▸ hc999)
  have hpc_k2_1 : f1.pc (k2Thread 0 3 0) = some (.ready .k2Phase5) := by
    simp only [f1, Function.update_of_ne (k2Thread_ne_gridAgent 0 3 0 0)]; exact hpc_k2_f
  have hpc_c0_1 : f1.pc (gridAgent 0 0) = none := by
    simp only [f1, Function.update_self, l, routingConsumerLaunchNoStream2, routingConsumerLaunch, h3,
      if_neg (k1Thread_ne_gridAgent 0 3 0 0).symm, if_neg (k1Thread_ne_gridAgent 0 3 0 1).symm,
      if_neg (k2Thread_ne_gridAgent 0 3 0 0).symm, if_neg (k2Thread_ne_gridAgent 0 3 0 1).symm]
    simp [gridAgent, gridCta, consNext, Next.cursor]
  have hnoI1 : ∀ y ∈ f1.trace, ∀ t, y.2 ≠ .initiate t := by
    intro y hy; simp only [f1, Config.toMachine, Machine.trace, List.filterMap_append, List.filterMap_cons,
      Occurrence.event?, List.filterMap_nil, List.append_nil] at hy; exact hnoI_f y hy
  -- Step 2: K2 thread 0 runs `.k2Phase5` (writes `ntiles[0]` with `.plain`, leaves `c[0] = 999` untouched)!
  set seg1 := k2Phase5Seg demoCfg demoStreamBuffers 1 2 4 (demoSwizSched.map Fin.val) 0 3
  have hcode1 : (l.program (k2Thread 0 3 0)).segment .k2Phase5 = seg1 := by
    simp [l, routingConsumerLaunchNoStream2, routingConsumerLaunch, h3,
      (k1Thread_ne_k2Thread 0 3 0 0).symm, (k1Thread_ne_k2Thread 0 3 1 0).symm, seg1]
  obtain ⟨mem2, hmem2⟩ : ∃ m, seg1.run mem1 = some m := ⟨_, rfl⟩
  let f2 : Config StreamPC := { f1 with
    mem := mem2
    history := f1.history ++ [.segment (k2Thread 0 3 0) (seg1.reads mem1) (seg1.writes mem1)]
    pc := Function.update f1.pc (k2Thread 0 3 0) (((l.program (k2Thread 0 3 0)).next .k2Phase5 mem1).cursor) }
  have hstep1 : step l f1 (.agent (k2Thread 0 3 0)) f2 :=
    step.segment hpc_k2_1 hcode1 rfl (fun p hp => by
      refine ⟨accessibleAt_own_global symm _ p ?_, not_inFlight_of_no_initiate hnoI1 p⟩
      simp only [seg1, k2Phase5Seg, cellSeg, Set.mem_union, regionRange, Set.mem_setOf_eq] at hp
      repeat' (first | (rcases hp with hp | hp) | exact hp.1)) hmem2
  have hrun2 : Run l (l.initial demoStreamInitState) (sched ++ [.agent (gridAgent 0 0), .agent (k2Thread 0 3 0)]) f2 :=
    run_append hrun (Run.cons hstep0 (Run.cons hstep1 (Run.nil f2)))
  -- `⟨.global 0, ntiles, 0⟩ ∈ seg1.writes mem1`, giving a `.load`–`.store` plain `DataRace` at `(i, i + 1)`!
  have hw1 : (⟨.global 0, demoStreamBuffers.ntiles, 0⟩ : Addr) ∈ seg1.writes mem1 := by
    simp only [seg1, k2Phase5Seg, cellSeg, Set.mem_union, regionRange, Set.mem_setOf_eq]
    left; exact ⟨trivial, trivial, Nat.zero_lt_one⟩
  have hrace : DataRace l f2.history := by
    let idx := f.history.length
    have hget0 : f2.history[idx]? = some (.segment (gridAgent 0 0) (seg0.reads f.mem) (seg0.writes f.mem)) := by
      have hlen : idx < f1.history.length := by simp [f1, idx]
      have hf1 : f1.history[idx]? = some (.segment (gridAgent 0 0) (seg0.reads f.mem) (seg0.writes f.mem)) := by
        simp only [f1, idx]; exact getElem?_append_new _ _
      simp only [f2]; rw [getElem?_append_old hlen]; exact hf1
    have hget1 : f2.history[idx + 1]? = some (.segment (k2Thread 0 3 0) (seg1.reads mem1) (seg1.writes mem1)) := by
      have heq : idx + 1 = f1.history.length := by simp [f1, idx]
      simp only [f2, heq]; exact getElem?_append_new _ _
    refine ⟨idx, idx + 1, _, _, ⟨.global 0, demoStreamBuffers.ntiles, 0⟩, .load, .store, .plain, .plain,
      Nat.lt_succ_self _, hget0, hget1,
      segment_access_iff.mpr ⟨rfl, Or.inl ⟨rfl, hnt_read⟩⟩,
      segment_access_iff.mpr ⟨rfl, Or.inr ⟨rfl, hw1⟩⟩,
      Or.inr rfl, by simp [Mode.AtomicFor],
      not_hb_succ_segments (k2Thread_ne_gridAgent 0 3 0 0).symm hget0 hget1⟩
  have hmem2_c : f2.mem.cell ⟨.global 0, demoStreamBuffers.c, 0⟩ = MemCell.of .fp16 (some 999) := by
    change mem2.cell ⟨.global 0, demoStreamBuffers.c, 0⟩ = MemCell.of .fp16 (some 999)
    have hfr := (k2Phase5_mem demoStreamBuffers_valid hmem2).2.2.2.2.2.1
      ⟨.global 0, demoStreamBuffers.c, 0⟩ (Or.inr ⟨by decide, by decide, by decide, by decide, by decide⟩)
    exact hfr.trans hmem1_c
  have hpc_c0_2 : f2.pc (gridAgent 0 0) = none := by
    simp only [f2, Function.update_of_ne (k2Thread_ne_gridAgent 0 3 0 0).symm]; exact hpc_c0_1
  have hne_c : f2.mem.cell ⟨.global 0, demoStreamBuffers.c, 0⟩ ≠ MemCell.of .fp16 (some 2) := by
    rw [hmem2_c]
    intro h
    have h' := congrArg (fun c => c.readAs .fp16) h
    simp only [MemCell.of, MemCell.readAs, ↓reduceDIte, cast_eq, Option.some.injEq] at h'
    have h999 : (999 : ℝ) = 2 := Option.some.inj h'
    norm_num at h999
  exact ⟨fun hdrf => hdrf _ f2 hrun2 hrace,
    sched ++ [.agent (gridAgent 0 0), .agent (k2Thread 0 3 0)], f2, hrun2, hrace,
    hpc_c0_2, hmem2_c, hne_c⟩

#axiomsClean dropped_stream_order_not_drf

/--
info: Trust assumptions used by dropped_stream_order_not_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions dropped_stream_order_not_drf

/-! ## Section 5: Must-Fail Negative 3 — Dropping K1→K2 B3(b) Stream Order (`streamAcq book1`) -/

/-- Negative-control launch `routingConsumerLaunchNoStream1`: identical to `routingConsumerLaunch`
except Kernel 2's threads drop their B3(b) `same_rank_current_stream_order` wait (`streamAcq book1`)
and start directly at `.k2Phase1` while preserving all CTA barriers, programs, and rosters. -/
noncomputable def routingConsumerLaunchNoStream1
    (cfg : RoutingConfig) (K bk : Nat) (B : StreamBuffers)
    (BN G N sam sak sbe sbk sbn scm scn : Nat)
    (swizRank localTpSize ntilesNextPow2 : Nat)
    (schedHist schedScatter : List (Fin cfg.M)) (schedSwizNat : List Nat)
    (rank : Rank) (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) :
    Launch StreamPC :=
  let gridSize := cfg.numBlockM * ((N + BN - 1) / BN)
  let base := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w
  { base with
    start := fun a =>
      if a = k2Thread rank gridSize 0 ∨ a = k2Thread rank gridSize 1 then some .k2Phase1
      else base.start a }

private theorem fire_congr_start {P : Type} {l : Launch P} {s' : Agent → Option P}
    {m : Machine} {x : Emission} {mem : DistState} {pending : List Outstanding} {v : Option MemCell}
    (h : Fire { l with start := s' } m x mem pending v) :
    Fire l m x mem pending v := by
  have hinit : ({ l with start := s' }).initialCount = l.initialCount := by
    funext c; cases c <;> rfl
  cases h with
  | load a p m => exact Fire.load a p m
  | store a p m v => exact Fire.store a p m v
  | update a p m f => exact Fire.update a p m f
  | fence a m => exact Fire.fence a m
  | wait a c cmp n m old hread hen => rw [hinit] at hread; exact Fire.wait a c cmp n m old hread hen
  | bump a b old hread => rw [hinit] at hread; exact Fire.bump a b old hread
  | discardAdd a p n m old hread => rw [hinit] at hread; exact Fire.discardAdd a p n m old hread
  | initiate a t hsz => exact Fire.initiate a t hsz

private theorem fireGroup_congr_start {P : Type} {l : Launch P} {s' : Agent → Option P}
    {a : Agent} {m final : Machine} {es : List Emission} {vs : List (Option MemCell)}
    (h : FireGroup { l with start := s' } a m es final vs) :
    FireGroup l a m es final vs := by
  induction h with
  | nil m => exact FireGroup.nil m
  | cons hacc havail hord hf _ ih =>
    exact FireGroup.cons hacc havail hord (fire_congr_start hf) ih

private theorem step_congr_start {P : Type} {l : Launch P} {s' : Agent → Option P}
    {c₁ c₂ : Config P} {ch : Choice}
    (h : step { l with start := s' } c₁ ch c₂) :
    step l c₁ ch c₂ := by
  have hinit : ({ l with start := s' }).initialCount = l.initialCount := by
    funext c; cases c <;> rfl
  cases h with
  | segment atPC code own acc succ => exact step.segment atPC code own acc succ
  | fire atPC own ev => exact step.fire atPC own (fireGroup_congr_start ev)
  | deliver hout hbd hcnt hord hdisj hacc hfr =>
    exact step.deliver hout hbd (fun ha => by rw [← hinit]; exact hcnt ha) hord hdisj hacc hfr

private theorem fire_to_start {P : Type} {l : Launch P} {s' : Agent → Option P}
    {m : Machine} {x : Emission} {mem : DistState} {pending : List Outstanding} {v : Option MemCell}
    (h : Fire l m x mem pending v) :
    Fire { l with start := s' } m x mem pending v := by
  have hinit : ({ l with start := s' }).initialCount = l.initialCount := by
    funext c; cases c <;> rfl
  cases h with
  | load a p m => exact Fire.load a p m
  | store a p m v => exact Fire.store a p m v
  | update a p m f => exact Fire.update a p m f
  | fence a m => exact Fire.fence a m
  | wait a c cmp n m old hread hen => exact Fire.wait a c cmp n m old (by rw [hinit]; exact hread) hen
  | bump a b old hread => exact Fire.bump a b old (fun ha => by rw [hinit]; exact hread ha)
  | discardAdd a p n m old hread => exact Fire.discardAdd a p n m old (by rw [hinit]; exact hread)
  | initiate a t hsz => exact Fire.initiate a t hsz

private theorem fireGroup_to_start {P : Type} {l : Launch P} {s' : Agent → Option P}
    {a : Agent} {m final : Machine} {es : List Emission} {vs : List (Option MemCell)}
    (h : FireGroup l a m es final vs) :
    FireGroup { l with start := s' } a m es final vs := by
  induction h with
  | nil m => exact FireGroup.nil m
  | cons hacc havail hord hf _ ih =>
    exact FireGroup.cons hacc havail hord (fire_to_start hf) ih

private theorem step_to_start {P : Type} {l : Launch P} {s' : Agent → Option P}
    {c₁ c₂ : Config P} {ch : Choice}
    (h : step l c₁ ch c₂) :
    step { l with start := s' } c₁ ch c₂ := by
  have hinit : ({ l with start := s' }).initialCount = l.initialCount := by
    funext c; cases c <;> rfl
  cases h with
  | segment atPC code own acc succ => exact step.segment atPC code own acc succ
  | fire atPC own ev => exact step.fire atPC own (fireGroup_to_start ev)
  | deliver hout hbd hcnt hord hdisj hacc hfr =>
    exact step.deliver hout hbd (fun ha => by rw [hinit]; exact hcnt ha) hord hdisj hacc hfr

private theorem run_congr_start {P : Type} {l : Launch P} {s' : Agent → Option P}
    {c₁ c₂ : Config P} {cs : Schedule}
    (h : Run { l with start := s' } c₁ cs c₂) :
    Run l c₁ cs c₂ := by
  induction h with
  | nil s => exact Run.nil s
  | cons hst _ ih => exact Run.cons (step_congr_start hst) ih

private theorem run_to_start {P : Type} {l : Launch P} {s' : Agent → Option P}
    {c₁ c₂ : Config P} {cs : Schedule}
    (h : Run l c₁ cs c₂) :
    Run { l with start := s' } c₁ cs c₂ := by
  induction h with
  | nil s => exact Run.nil s
  | cons hst _ ih => exact Run.cons (step_to_start hst) ih

private theorem pcInv_init_noStream1 (cfg : RoutingConfig) (K bk : Nat) (B : StreamBuffers)
    (BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2 : Nat)
    (schedHist schedScatter : List (Fin cfg.M)) (schedSwizNat : List Nat)
    (rank : Rank) (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (s : DistState) :
    let gridSize := cfg.numBlockM * ((N + BN - 1) / BN)
    let l₀ := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w
    let l := routingConsumerLaunchNoStream1 cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w
    PCInvAt B rank gridSize l₀ (l.initial s) ⟨fun _ => 0, fun _ => 2, fun _ _ => 0⟩ where
  s1_le _ := Nat.zero_le _
  s2_le _ := by change 2 ≤ 21; decide
  sc_le _ _ := Nat.zero_le _
  pc_k1 i := by
    simp only [Launch.initial, routingConsumerLaunchNoStream1, routingConsumerLaunch,
      k1Thread_ne_k2Thread, or_self, ↓reduceIte]
    rcases Fin.eq_zero_or_eq_succ i with rfl | ⟨q, rfl⟩
    · simp [k1Cursor]
    · obtain rfl : q = 0 := Subsingleton.elim q 0
      simp [Fin.succ_zero_eq_one, k1Cursor]
  pc_k2 i := by
    simp only [Launch.initial, routingConsumerLaunchNoStream1]
    rcases Fin.eq_zero_or_eq_succ i with rfl | ⟨q, rfl⟩
    · simp [k2Cursor]
    · obtain rfl : q = 0 := Subsingleton.elim q 0
      simp [Fin.succ_zero_eq_one, k2Cursor]
  pc_cons p hp := by
    have h1 : gridAgent rank p ≠ k2Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) 0 :=
      (k2Thread_ne_gridAgent rank (cfg.numBlockM * ((N + BN - 1) / BN)) p 0).symm
    have h2 : gridAgent rank p ≠ k2Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) 1 :=
      (k2Thread_ne_gridAgent rank (cfg.numBlockM * ((N + BN - 1) / BN)) p 1).symm
    have h3 : gridAgent rank p ≠ k1Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) 0 :=
      (k1Thread_ne_gridAgent rank (cfg.numBlockM * ((N + BN - 1) / BN)) p 0).symm
    have h4 : gridAgent rank p ≠ k1Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) 1 :=
      (k1Thread_ne_gridAgent rank (cfg.numBlockM * ((N + BN - 1) / BN)) p 1).symm
    simp only [Launch.initial, routingConsumerLaunchNoStream1, routingConsumerLaunch,
      h1, h2, h3, h4, or_self, ↓reduceIte]
    simp [gridAgent, gridCta, consCursor, hp]
  pc_other a h0 h1 h2 h3 hc := by
    simp only [Launch.initial, routingConsumerLaunchNoStream1, routingConsumerLaunch,
      h0, h1, h2, h3, or_self, ↓reduceIte]
    cases a with
    | cta c =>
      dsimp only
      split_ifs with h
      · obtain ⟨hr, p, hp, hpid⟩ := h
        exfalso; apply hc p hp
        cases c; simp only at hr hpid; subst hr hpid; rfl
      · rfl
    | _ => rfl
  pending_nil := rfl
  owner_eq _ hx := by simp [Launch.initial] at hx
  k1_arrivals _ b := by simp [Launch.initial, Config.toMachine, Machine.trace, Trace.arrivals]
  k2_arrivals _ b := by
    have hlt : ¬ (4 * b.val + 4 ≤ 2) := by omega
    simp [Launch.initial, Config.toMachine, Machine.trace, Trace.arrivals, hlt]
  k1_bar_count b := by
    simp [Launch.initial, Config.toMachine, Machine.trace, Counter.value, Launch.initialCount,
      routingConsumerLaunch]
  k2_bar_count b := by
    have hlt : ¬ (4 * b.val + 4 ≤ 2) := by omega
    simp [Launch.initial, Config.toMachine, Machine.trace, Counter.value, Launch.initialCount,
      routingConsumerLaunch, hlt]
  k1_bar_order _ _ h := by dsimp only at h; omega
  k2_bar_order _ _ h := by dsimp only at h; omega
  roster_disc := by
    intro pre x post heq
    simp [Launch.initial, Config.toMachine, Machine.trace] at heq

private theorem pcInv_run_noStream1 (cfg : RoutingConfig) (K bk : Nat) (B : StreamBuffers)
    (BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2 : Nat)
    (schedHist schedScatter : List (Fin cfg.M)) (schedSwizNat : List Nat)
    (rank : Rank) (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (s : DistState) {sched : Schedule} {f : Config StreamPC}
    (hrun : Run (routingConsumerLaunchNoStream1 cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w)
      ((routingConsumerLaunchNoStream1 cfg K bk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w).initial s)
      sched f) :
    PCInv B rank (cfg.numBlockM * ((N + BN - 1) / BN))
      (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w) f := by
  have hrun₀ := run_congr_start hrun
  have go : ∀ {c₁ c₂ : Config StreamPC} {cs : Schedule},
      Run (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w) c₁ cs c₂ →
      PCInv B rank (cfg.numBlockM * ((N + BN - 1) / BN))
        (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
          swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w) c₁ →
      PCInv B rank (cfg.numBlockM * ((N + BN - 1) / BN))
        (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
          swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w) c₂ := by
    intro c₁ c₂ cs hr
    induction hr with
    | nil => exact id
    | cons hst _ ih =>
      rintro ⟨st, hi⟩
      exact ih (pcInv_step cfg K bk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w hi hst)
  exact go hrun₀ ⟨_, pcInv_init_noStream1 cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w s⟩

/-- `routingConsumerLaunchNoStream1` remains structurally sound (`SoundLaunch`) unconditionally
even after dropping K2's B3(b) stream wait (`streamAcq book1`): all footprints, barrier rosters,
thread paths, and launch metadata stay valid (zero trust assumptions). -/
theorem routingConsumerLaunchNoStream1_sound
    (cfg : RoutingConfig) (K bk : Nat) (B : StreamBuffers)
    (BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2 : Nat)
    (schedHist schedScatter : List (Fin cfg.M)) (schedSwizNat : List Nat)
    (rank : Rank) (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) :
    SoundLaunch (routingConsumerLaunchNoStream1 cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w) where
  localNext := (routingConsumerLaunch_sound cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w).localNext
  footprints := (routingConsumerLaunch_sound cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w).footprints
  pidLength a c hstart hcta := by
    dsimp only [routingConsumerLaunchNoStream1] at hstart ⊢
    split_ifs at hstart with hk2
    · rcases hk2 with rfl | rfl <;>
        (simp [k2Thread, k2Cta, Agent.cta?] at hcta; subst hcta; rfl)
    · exact (routingConsumerLaunch_sound cfg K bk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w).pidLength
        a c hstart hcta
  groups := (routingConsumerLaunch_sound cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w).groups
  nestedPath s sched f hrun x hx y hy a hpx hpy := by
    obtain ⟨_, hinv⟩ := pcInv_run_noStream1 cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w s hrun
    have hox := hinv.owner_eq x hx a hpx
    have hoy := hinv.owner_eq y hy a hpy
    rw [hox, hoy]; left; cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]
  uniqueThreadPath s sched f hrun x hx y hy c g t hox hoy a b hpx hpy := by
    obtain ⟨_, hinv⟩ := pcInv_run_noStream1 cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w s hrun
    have ea := hinv.owner_eq x hx a hpx
    have eb := hinv.owner_eq y hy b hpy
    exact ea.symm.trans (hox.trans (hoy.symm.trans eb))
  rosters s sched f hrun := by
    obtain ⟨_, hinv⟩ := pcInv_run_noStream1 cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w s hrun
    have hinit : (routingConsumerLaunchNoStream1 cfg K bk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w).initialCount =
        (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
          swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w).initialCount := by
      funext c; cases c <;> rfl
    intro pre x post heq c hc
    obtain ⟨h1, h2⟩ := hinv.roster_disc pre x post heq c hc
    refine ⟨fun b hb hbc => ?_, h2⟩
    obtain ⟨members, m, hros, hnd, h0, hmem, hbeq, harr⟩ := h1 b hb hbc
    exact ⟨members, m, hros, hnd, by rw [hinit]; exact h0, hmem, hbeq, harr⟩

#axiomsClean routingConsumerLaunchNoStream1_sound

/--
info: Trust assumptions used by routingConsumerLaunchNoStream1_sound:
  none
-/
#guard_msgs in
#print_trust_assumptions routingConsumerLaunchNoStream1_sound

private theorem k2_seg_not_writes_ntilesTmp (idx : Fin 2) (pc : StreamPC)
    (hne1 : idx = 0 → pc ≠ .k2Phase1) (σ : DistState)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) :
    (⟨.global 0, demoStreamBuffers.ntilesTmp, 0⟩ : Addr) ∉
      (((routingConsumerLaunch demoCfg 1 1 demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
        1 2 4 demoSchedA demoSchedA (demoSwizSched.map Fin.val) 0 symm reach w).program
        (k2Thread 0 3 idx)).segment pc).writes σ := by
  have h3 : demoCfg.numBlockM * ((1 + 1 - 1) / 1) = 3 := rfl
  rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
  · simp only [routingConsumerLaunch, h3,
      (k1Thread_ne_k2Thread 0 3 0 0).symm, (k1Thread_ne_k2Thread 0 3 1 0).symm, ↓reduceIte]
    cases pc
    all_goals first
      | exact absurd rfl (hne1 rfl)
      | simp [k2Phase3Seg, k2Phase5Seg, noopSeg, cellSeg, regionRange, demoStreamBuffers]
  · obtain rfl : q = 0 := Subsingleton.elim q 0
    simp only [Fin.succ_zero_eq_one, routingConsumerLaunch, h3,
      (k1Thread_ne_k2Thread 0 3 0 1).symm, (k1Thread_ne_k2Thread 0 3 1 1).symm,
      (k2Thread_0_ne_1 0 3).symm, ↓reduceIte]
    cases pc <;> simp [k2Phase2Seg, k2Phase4Seg, noopSeg, cellSeg, regionRange, demoStreamBuffers]

/-- **Must-Fail Negative Theorem 3 (`#2031`): dropping the K1→K2 B3(b)
`same_rank_current_stream_order` wait (`streamAcq book1`) on Kernel 2 keeps the launch structurally
sound (`SoundLaunch`) yet causes BOTH a formal `DataRace` (`¬ DRF`) on the K1→K2 handoff buffer
`hist[0]` AND corrupted K2 swizzle output (`ntiles[0] = 110 ≠ 3 = demoSwizRes.2.ntiles`)!** -/
theorem dropped_k1_to_k2_stream_order_not_drf
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) :
    let l := routingConsumerLaunchNoStream1 demoCfg 1 1 demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
      1 2 4 demoSchedA demoSchedA (demoSwizSched.map Fin.val) 0 symm reach w
    SoundLaunch l ∧
    ¬ DRF l demoStreamInitState ∧
    ∃ sched f, Run l (l.initial demoStreamInitState) sched f ∧
      DataRace l f.history ∧
      readCellInt f.mem 0 demoStreamBuffers.ntiles 0 = 110 ∧
      readCellInt f.mem 0 demoStreamBuffers.ntiles 0 ≠ (demoSwizRes.2.ntiles : Int) := by
  dsimp only
  let l₀ := routingConsumerLaunch demoCfg 1 1 demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
    1 2 4 demoSchedA demoSchedA (demoSwizSched.map Fin.val) 0 symm reach w
  let l := routingConsumerLaunchNoStream1 demoCfg 1 1 demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
    1 2 4 demoSchedA demoSchedA (demoSwizSched.map Fin.val) 0 symm reach w
  have hsound : SoundLaunch l :=
    routingConsumerLaunchNoStream1_sound demoCfg 1 1 demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
      1 2 4 demoSchedA demoSchedA (demoSwizSched.map Fin.val) 0 symm reach w
  have h3 : demoCfg.numBlockM * ((1 + 1 - 1) / 1) = 3 := rfl
  let f₀ : Config StreamPC := l.initial demoStreamInitState
  have hinv₀ : PCInvAt demoStreamBuffers 0 3 l₀ f₀ ⟨fun _ => 0, fun _ => 2, fun _ _ => 0⟩ :=
    pcInv_init_noStream1 demoCfg 1 1 demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
      1 2 4 demoSchedA demoSchedA (demoSwizSched.map Fin.val) 0 symm reach w demoStreamInitState
  have hnoI₀ : ∀ y ∈ f₀.trace, ∀ t, y.2 ≠ .initiate t := by
    simp [f₀, Launch.initial, Config.toMachine, Machine.trace]
  -- Step 1: K2 thread 0 runs `.k2Phase1` FIRST, reading stale `hist = 55` and writing `ntilesTmp[0] = 110`!
  set seg0 := k2Phase1Seg demoCfg demoStreamBuffers 0 3
  have hpc0 : f₀.pc (k2Thread 0 3 0) = some (.ready .k2Phase1) := by
    have h := hinv₀.pc_k2 0; simpa [k2Cursor] using h
  have hcode0 : (l₀.program (k2Thread 0 3 0)).segment .k2Phase1 = seg0 := by
    simp [l₀, routingConsumerLaunch, h3,
      (k1Thread_ne_k2Thread 0 3 0 0).symm, (k1Thread_ne_k2Thread 0 3 1 0).symm, seg0]
  obtain ⟨mem1, hmem1⟩ : ∃ m, seg0.run f₀.mem = some m := ⟨_, rfl⟩
  let f1 : Config StreamPC := { f₀ with
    mem := mem1
    history := f₀.history ++ [.segment (k2Thread 0 3 0) (seg0.reads f₀.mem) (seg0.writes f₀.mem)]
    pc := Function.update f₀.pc (k2Thread 0 3 0) (((l₀.program (k2Thread 0 3 0)).next .k2Phase1 f₀.mem).cursor) }
  have hstep0 : step l₀ f₀ (.agent (k2Thread 0 3 0)) f1 :=
    step.segment hpc0 hcode0 rfl (fun p hp => by
      refine ⟨accessibleAt_own_global symm _ p ?_, not_inFlight_of_no_initiate hnoI₀ p⟩
      simp only [seg0, k2Phase1Seg, cellSeg, Set.mem_union, regionRange, Set.mem_setOf_eq] at hp
      repeat' (first | (rcases hp with hp | hp) | exact hp.1)) hmem1
  have hf0_mem : f₀.mem = demoStreamInitState := rfl
  have hhist_stale : histOf demoCfg demoStreamBuffers 0 f₀.mem =
      fun r e => if r < 2 ∧ e < 2 then 55 else 0 := by
    rw [hf0_mem]
    funext r e
    unfold histOf readCellNat readCellInt cellInt
    change (if r < 2 ∧ e < 2 then _ else 0) = _
    split_ifs with hre
    · have hplain_h : PlainRegion demoStreamBuffers.hist :=
        demoStreamBuffers_valid.plain _ (by simp [StreamBuffers.allRegions])
      rw [demoInit_cell demoStreamBuffers.hist hplain_h]
      simp [demoStreamMem, demoStreamBuffers, MemCell.of, MemCell.readAs]
    · rfl
  have hntTmp1 : readCellNat mem1 0 demoStreamBuffers.ntilesTmp 0 = 110 := by
    have h := (k2Phase1_mem demoStreamBuffers_valid hmem1).2.2.1
    rw [h, hhist_stale]
    decide
  have hnoI1 : ∀ y ∈ f1.trace, ∀ t, y.2 ≠ .initiate t := by
    intro y hy; simp only [f1, Config.toMachine, Machine.trace, List.filterMap_append, List.filterMap_cons,
      Occurrence.event?, List.filterMap_nil, List.append_nil] at hy; exact hnoI₀ y hy
  -- Step 2: K1 thread 0 runs `.k1Phase1` SECOND, writing `hist[0..3] := 0` (racing with K2's read on `hist[0]`)!
  set seg1 := k1Phase1Seg demoCfg demoStreamBuffers 0 3
  have hpc1 : f1.pc (k1Thread 0 3 0) = some (.ready .k1Phase1) := by
    simp only [f1, Function.update_of_ne (k1Thread_ne_k2Thread 0 3 0 0)]
    have h := hinv₀.pc_k1 0; simpa [k1Cursor] using h
  have hcode1 : (l₀.program (k1Thread 0 3 0)).segment .k1Phase1 = seg1 := by
    simp [l₀, routingConsumerLaunch, h3, seg1]
  obtain ⟨mem2, hmem2⟩ : ∃ m, seg1.run mem1 = some m := ⟨_, rfl⟩
  let f2 : Config StreamPC := { f1 with
    mem := mem2
    history := f1.history ++ [.segment (k1Thread 0 3 0) (seg1.reads mem1) (seg1.writes mem1)]
    pc := Function.update f1.pc (k1Thread 0 3 0) (((l₀.program (k1Thread 0 3 0)).next .k1Phase1 mem1).cursor) }
  have hstep1 : step l₀ f1 (.agent (k1Thread 0 3 0)) f2 :=
    step.segment hpc1 hcode1 rfl (fun p hp => by
      refine ⟨accessibleAt_own_global symm _ p ?_, not_inFlight_of_no_initiate hnoI1 p⟩
      simp only [seg1, k1Phase1Seg, cellSeg, Set.mem_union, Set.mem_empty_iff_false, false_or,
        regionRange, Set.mem_setOf_eq] at hp
      exact hp.1) hmem2
  have hntTmp2 : readCellNat mem2 0 demoStreamBuffers.ntilesTmp 0 = 110 := by
    have hfr := (k1Phase1_mem hmem2).2.1 ⟨.global 0, demoStreamBuffers.ntilesTmp, 0⟩
      (Or.inr (demoStreamBuffers_valid.ne_of_idx 14 8))
    rw [readCellNat_eq_of_cell hfr]
    exact hntTmp1
  have hnoI2 : ∀ y ∈ f2.trace, ∀ t, y.2 ≠ .initiate t := by
    intro y hy; simp only [f2, Config.toMachine, Machine.trace, List.filterMap_append, List.filterMap_cons,
      Occurrence.event?, List.filterMap_nil, List.append_nil] at hy; exact hnoI1 y hy
  -- Obtain `PCInvAt` on `f2` via `pcInv_step` twice, with `st2.s2 0 = 3` and `st2.s2 1 = 2`!
  obtain ⟨st1, hinv1⟩ := pcInv_step demoCfg 1 1 demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
    1 2 4 demoSchedA demoSchedA (demoSwizSched.map Fin.val) 0 symm reach w hinv₀ hstep0
  obtain ⟨st2, hinv2⟩ := pcInv_step demoCfg 1 1 demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
    1 2 4 demoSchedA demoSchedA (demoSwizSched.map Fin.val) 0 symm reach w hinv1 hstep1
  have hs20_eq3 : st2.s2 0 = 3 := by
    have hpc20 : f2.pc (k2Thread 0 3 0) = k2Cursor demoStreamBuffers 0 3 0 3 := by
      simp only [f2, Function.update_of_ne (k1Thread_ne_k2Thread 0 3 0 0).symm,
        f1, Function.update_self, l₀, routingConsumerLaunch, h3,
        (k1Thread_ne_k2Thread 0 3 0 0).symm, (k1Thread_ne_k2Thread 0 3 1 0).symm,
        ↓reduceIte, k2Next, Next.cursor, k2Cursor]
    have h := (hinv2.pc_k2 0).symm.trans hpc20
    have e := congrArg pcStageK2 h
    rw [pcStageK2_cursor demoStreamBuffers 0 _ 0 (hinv2.s2_le 0),
        pcStageK2_cursor demoStreamBuffers 0 3 0 (by decide)] at e
    exact e
  have hs21_eq2 : st2.s2 1 = 2 := by
    have hpc21 : f2.pc (k2Thread 0 3 1) = k2Cursor demoStreamBuffers 0 3 1 2 := by
      simp only [f2, Function.update_of_ne (k1Thread_ne_k2Thread 0 3 0 1).symm,
        f1, Function.update_of_ne (k2Thread_0_ne_1 0 3).symm]
      exact hinv₀.pc_k2 1
    have h := (hinv2.pc_k2 1).symm.trans hpc21
    have e := congrArg pcStageK2 h
    rw [pcStageK2_cursor demoStreamBuffers 0 _ 1 (hinv2.s2_le 1),
        pcStageK2_cursor demoStreamBuffers 0 3 1 (by decide)] at e
    exact e
  -- Now run ONLY K2 threads through barriers 0..3 and phases 2..4 to `(s2 0 = 18, s2 1 = 18)`,
  -- preserving `ntilesTmp[0] = 110` and the first two history entries at indices `0` and `1`!
  have hrec : ∀ m (f : Config StreamPC) (st : PCStages 3),
      (36 - st.s2 0 - st.s2 1) ≤ m →
      3 ≤ st.s2 0 → 2 ≤ st.s2 1 → st.s2 0 ≤ 18 → st.s2 1 ≤ 18 →
      PCInvAt demoStreamBuffers 0 3 l₀ f st →
      readCellNat f.mem 0 demoStreamBuffers.ntilesTmp 0 = 110 →
      f.history[0]? = some (.segment (k2Thread 0 3 0) (seg0.reads f₀.mem) (seg0.writes f₀.mem)) →
      f.history[1]? = some (.segment (k1Thread 0 3 0) (seg1.reads mem1) (seg1.writes mem1)) →
      (∀ y ∈ f.trace, ∀ t, y.2 ≠ .initiate t) →
      ∃ rest g, Run l₀ f rest g ∧
        g.pc (k2Thread 0 3 0) = some (.ready .k2Phase5) ∧
        readCellNat g.mem 0 demoStreamBuffers.ntilesTmp 0 = 110 ∧
        g.history[0]? = some (.segment (k2Thread 0 3 0) (seg0.reads f₀.mem) (seg0.writes f₀.mem)) ∧
        g.history[1]? = some (.segment (k1Thread 0 3 0) (seg1.reads mem1) (seg1.writes mem1)) ∧
        (∀ y ∈ g.trace, ∀ t, y.2 ≠ .initiate t) := by
    intro m
    induction m with
    | zero =>
      intro f st hm hge0 hge1 hle0 hle1 hpcInv hntTmp hg0 hg1 hnoI
      have h18_0 : st.s2 0 = 18 := by omega
      exact ⟨[], f, Run.nil f, by rw [hpcInv.pc_k2 0, h18_0]; rfl, hntTmp, hg0, hg1, hnoI⟩
    | succ m ih =>
      intro f st hm hge0 hge1 hle0 hle1 hpcInv hntTmp hg0 hg1 hnoI
      by_cases hk2 : st.s2 0 < 18 ∨ st.s2 1 < 18
      · have hpick : ∃ idx : Fin 2, st.s2 idx < 18 ∧ ∀ j : Fin 2, st.s2 idx ≤ st.s2 j := by
          by_cases hle : st.s2 0 ≤ st.s2 1
          · refine ⟨0, by omega, fun j => ?_⟩
            rcases Fin.eq_zero_or_eq_succ j with rfl | ⟨q, rfl⟩
            · exact le_refl _
            · obtain rfl : q = 0 := Subsingleton.elim q 0; exact hle
          · refine ⟨1, by omega, fun j => ?_⟩
            rcases Fin.eq_zero_or_eq_succ j with rfl | ⟨q, rfl⟩
            · omega
            · obtain rfl : q = 0 := Subsingleton.elim q 0; exact le_refl _
        obtain ⟨idx, hlt18, hmin⟩ := hpick
        have hge2_idx : 2 ≤ st.s2 idx := by
          rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
          · omega
          · obtain rfl : q = 0 := Subsingleton.elim q 0; rw [Fin.succ_zero_eq_one]; exact hge1
        have hcur_ne : k2Cursor demoStreamBuffers 0 3 idx (st.s2 idx) ≠ none := by
          have hc : st.s2 idx = 2 ∨ st.s2 idx = 3 ∨ st.s2 idx = 4 ∨ st.s2 idx = 5 ∨ st.s2 idx = 6 ∨
              st.s2 idx = 7 ∨ st.s2 idx = 8 ∨ st.s2 idx = 9 ∨ st.s2 idx = 10 ∨ st.s2 idx = 11 ∨
              st.s2 idx = 12 ∨ st.s2 idx = 13 ∨ st.s2 idx = 14 ∨ st.s2 idx = 15 ∨ st.s2 idx = 16 ∨
              st.s2 idx = 17 := by omega
          rcases hc with h|h|h|h|h|h|h|h|h|h|h|h|h|h|h|h <;> simp [k2Cursor, h]
        have hex : ∃ cur, f.pc (k2Thread 0 3 idx) = some cur := by
          rw [hpcInv.pc_k2 idx]
          cases hc : k2Cursor demoStreamBuffers 0 3 idx (st.s2 idx) with
          | none => exact absurd hc hcur_ne
          | some cur => exact ⟨cur, rfl⟩
        obtain ⟨cur, atPC⟩ := hex
        have hlen2 : 1 < f.history.length := by
          cases hlen : f.history[1]? with
          | none => rw [hg1] at hlen; cases hlen
          | some _ => exact (List.getElem?_eq_some_iff.mp hlen).1
        have hstep_ex : ∃ f', step l₀ f (.agent (k2Thread 0 3 idx)) f' ∧
            readCellNat f'.mem 0 demoStreamBuffers.ntilesTmp 0 = 110 ∧
            f'.history[0]? = some (.segment (k2Thread 0 3 0) (seg0.reads f₀.mem) (seg0.writes f₀.mem)) ∧
            f'.history[1]? = some (.segment (k1Thread 0 3 0) (seg1.reads mem1) (seg1.writes mem1)) ∧
            f'.pc (k2Thread 0 3 idx) = k2Cursor demoStreamBuffers 0 3 idx (st.s2 idx + 1) ∧
            (∀ j : Fin 2, j ≠ idx → f'.pc (k2Thread 0 3 j) = f.pc (k2Thread 0 3 j)) := by
          cases cur with
          | ready pc =>
            have hcur := (hpcInv.pc_k2 idx).symm.trans atPC
            obtain ⟨_, _, hnext⟩ := k2_seg_cursor demoStreamBuffers 0 3 idx (hpcInv.s2_le idx) hcur
            obtain ⟨f', hf'⟩ := k2_ready_can_step (cfg := demoCfg) (K := 1) (bk := 1) (B := demoStreamBuffers)
              (BN := 1) (G := 1) (N := 1) (sam := 1) (sak := 1) (sbe := 1) (sbk := 1) (sbn := 1)
              (scm := 1) (scn := 1) (swizRank := 1) (localTpSize := 2) (ntilesNextPow2 := 4)
              (schedHist := demoSchedA) (schedScatter := demoSchedA) (schedSwizNat := demoSwizSched.map Fin.val)
              (rank := 0) (symm := symm) (reach := reach) (w := w) hnoI atPC
            cases hf' with
            | @segment _ _ seg mem' atPC' hcode hown hacc hrun =>
              rw [h3] at atPC'; rw [atPC] at atPC'; cases atPC'
              have hne1 : idx = 0 → pc ≠ .k2Phase1 := by
                intro hi heq; subst hi heq
                have hc : st.s2 0 = 3 ∨ st.s2 0 = 4 ∨ st.s2 0 = 5 ∨ st.s2 0 = 6 ∨ st.s2 0 = 7 ∨
                    st.s2 0 = 8 ∨ st.s2 0 = 9 ∨ st.s2 0 = 10 ∨ st.s2 0 = 11 ∨ st.s2 0 = 12 ∨
                    st.s2 0 = 13 ∨ st.s2 0 = 14 ∨ st.s2 0 = 15 ∨ st.s2 0 = 16 ∨ st.s2 0 = 17 := by omega
                rcases hc with h|h|h|h|h|h|h|h|h|h|h|h|h|h|h <;> simp [k2Cursor, h] at hcur
              have hnt' : readCellNat mem' 0 demoStreamBuffers.ntilesTmp 0 = 110 := by
                have hsound0 := (routingConsumerLaunch_sound demoCfg 1 1 demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
                  1 2 4 demoSchedA demoSchedA (demoSwizSched.map Fin.val) 0 symm reach w).footprints
                  (k2Thread 0 3 idx) pc
                rw [h3] at hcode; rw [← hcode] at hsound0
                have hnotw : (⟨.global 0, demoStreamBuffers.ntilesTmp, 0⟩ : Addr) ∉ seg.writes f.mem := by
                  rw [hcode]; exact k2_seg_not_writes_ntilesTmp idx pc hne1 f.mem symm reach w
                rw [readCellNat_eq_of_cell (hsound0.frame f.mem mem' hrun _ hnotw)]
                exact hntTmp
              refine ⟨_, step.segment atPC hcode hown hacc hrun, hnt',
                by rw [getElem?_append_old (by omega)]; exact hg0,
                by rw [getElem?_append_old hlen2]; exact hg1, ?_, ?_⟩
              · simp only [Function.update_self]
                have heq : (l₀.program (k2Thread 0 3 idx)).next pc f.mem =
                    k2Next demoStreamBuffers 0 3 (k2Thread 0 3 idx) pc := by
                  rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
                  · simp [l₀, routingConsumerLaunch, h3,
                      (k1Thread_ne_k2Thread 0 3 0 0).symm, (k1Thread_ne_k2Thread 0 3 1 0).symm]
                  · obtain rfl : q = 0 := Subsingleton.elim q 0
                    simp [l₀, routingConsumerLaunch, h3,
                      (k1Thread_ne_k2Thread 0 3 0 1).symm, (k1Thread_ne_k2Thread 0 3 1 1).symm,
                      (k2Thread_0_ne_1 0 3).symm]
                rw [heq]; exact hnext
              · intro j hne; simp only [Function.update_of_ne (fun e => hne (k2Thread_inj e))]
            | fire atPC' _ _ => rw [h3] at atPC'; rw [atPC] at atPC'; cases atPC'
          | waiting h t k =>
            have hcur := (hpcInv.pc_k2 idx).symm.trans atPC
            have hnopf : ∀ e : Emission, ¬ PendingFence f.toMachine e := fun e => by
              rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [Config.toMachine, hpcInv.pending_nil] at ho
            have hwithin : ∀ e : Emission, e.actor = k2Thread 0 3 idx →
                ∀ y ∈ [e], y.actor.within (k2Thread 0 3 idx) := by
              intro e he y hy; simp only [List.mem_singleton] at hy; subst hy; rw [he]; simp [k2Thread, Agent.within]
            rcases k2_wait_shape demoStreamBuffers 0 3 idx (hpcInv.s2_le idx) hcur with
              ⟨hs, rfl, rfl, hk⟩ | ⟨b₀, hs, rfl, rfl, hk⟩ | ⟨b₀, hs, rfl, rfl, hk⟩ | ⟨hs, rfl, rfl, hk⟩
            · omega
            · have fg := FireGroup.cons (l := l₀) (program := k2Thread 0 3 idx)
                (x := barArrive (k2Thread 0 3 idx) (k2Cta 0 3) b₀.val)
                (by intro k' p' m' h'; simp [barArrive, Event.accesses, Bump.accesses] at h')
                (fun _ p _ _ => not_inFlight_of_no_initiate hnoI p) (hnopf _)
                (Fire.bump _ _ _ (fun _ => rfl)) (FireGroup.nil _)
              refine ⟨_, step.fire atPC (hwithin _ rfl) fg, hntTmp,
                by show (f.history ++ _)[0]? = _; rw [getElem?_append_old (by omega)]; exact hg0,
                by show (f.history ++ _)[1]? = _; rw [getElem?_append_old hlen2]; exact hg1,
                by simp only [Function.update_self]; exact hk _,
                fun j hne => by simp only [Function.update_of_ne (fun e => hne (k2Thread_inj e))]⟩
            · have hge2 : 2 ≤ Counter.value l₀.initialCount f.trace (.phase (k2Cta 0 3) b₀.val) := by
                have hcnt := hpcInv.k2_bar_count b₀
                change 2 ≤ Counter.value l₀.initialCount f.trace (.phase (k2Cta 0 3) b₀.val)
                rw [hcnt]
                have h0 : 4 * b₀.val + 4 ≤ st.s2 0 := by have := hmin 0; omega
                have h1 : 4 * b₀.val + 4 ≤ st.s2 1 := by have := hmin 1; omega
                simp [h0, h1]
              have fg := FireGroup.cons (l := l₀) (program := k2Thread 0 3 idx)
                (x := barWait (k2Thread 0 3 idx) (k2Cta 0 3) b₀.val)
                (by intro k' p' m' h'; simp [barWait, Event.accesses] at h')
                (fun _ p _ _ => not_inFlight_of_no_initiate hnoI p) (hnopf _)
                (Fire.wait _ _ .ge 2 _ _ rfl hge2) (FireGroup.nil _)
              refine ⟨_, step.fire atPC (hwithin _ rfl) fg, hntTmp,
                by show (f.history ++ _)[0]? = _; rw [getElem?_append_old (by omega)]; exact hg0,
                by show (f.history ++ _)[1]? = _; rw [getElem?_append_old hlen2]; exact hg1,
                by simp only [Function.update_self]; exact hk _,
                fun j hne => by simp only [Function.update_of_ne (fun e => hne (k2Thread_inj e))]⟩
            · omega
        obtain ⟨f', hstep, hnt', hg0', hg1', hpc2_idx, hpc2_ne⟩ := hstep_ex
        obtain ⟨st', hpcInv'⟩ := pcInv_step demoCfg 1 1 demoStreamBuffers 1 1 1 1 1 1 1 1 1 1
          1 2 4 demoSchedA demoSchedA (demoSwizSched.map Fin.val) 0 symm reach w hpcInv hstep
        have hs2_idx : st'.s2 idx = st.s2 idx + 1 := by
          have h := (hpcInv'.pc_k2 idx).symm.trans hpc2_idx
          have e := congrArg pcStageK2 h
          rw [pcStageK2_cursor demoStreamBuffers 0 _ idx (hpcInv'.s2_le idx),
              pcStageK2_cursor demoStreamBuffers 0 3 idx (by omega)] at e; exact e
        have hs2_ne : ∀ j : Fin 2, j ≠ idx → st'.s2 j = st.s2 j := by
          intro j hne
          have h := (hpcInv'.pc_k2 j).symm.trans ((hpc2_ne j hne).trans (hpcInv.pc_k2 j))
          have e := congrArg pcStageK2 h
          rw [pcStageK2_cursor demoStreamBuffers 0 _ j (hpcInv'.s2_le j),
              pcStageK2_cursor demoStreamBuffers 0 3 j (hpcInv.s2_le j)] at e; exact e
        have hge0' : 3 ≤ st'.s2 0 := by
          rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
          · rw [hs2_idx]; omega
          · obtain rfl : q = 0 := Subsingleton.elim q 0
            rw [hs2_ne 0 (by decide)]; exact hge0
        have hge1' : 2 ≤ st'.s2 1 := by
          rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
          · rw [hs2_ne 1 (by decide)]; exact hge1
          · obtain rfl : q = 0 := Subsingleton.elim q 0
            rw [Fin.succ_zero_eq_one] at hs2_idx; rw [hs2_idx]; omega
        have hle0' : st'.s2 0 ≤ 18 := by
          rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
          · rw [hs2_idx]; omega
          · obtain rfl : q = 0 := Subsingleton.elim q 0
            rw [hs2_ne 0 (by decide)]; exact hle0
        have hle1' : st'.s2 1 ≤ 18 := by
          rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
          · rw [hs2_ne 1 (by decide)]; exact hle1
          · obtain rfl : q = 0 := Subsingleton.elim q 0
            rw [Fin.succ_zero_eq_one] at hs2_idx hlt18; rw [hs2_idx]; omega
        have hm' : 36 - st'.s2 0 - st'.s2 1 ≤ m := by
          rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨q, rfl⟩
          · rw [hs2_idx, hs2_ne 1 (by decide)]; omega
          · obtain rfl : q = 0 := Subsingleton.elim q 0
            rw [Fin.succ_zero_eq_one] at hs2_idx hs2_ne hlt18
            rw [hs2_idx, hs2_ne 0 (by decide)]; omega
        have hnoI' := routing_stream_no_initiate_step hpcInv hnoI hstep
        obtain ⟨rest, g, hrest, g1, g2, g3, g4, g5⟩ :=
          ih f' st' hm' hge0' hge1' hle0' hle1' hpcInv' hnt' hg0' hg1' hnoI'
        exact ⟨.agent (k2Thread 0 3 idx) :: rest, g, Run.cons hstep hrest, g1, g2, g3, g4, g5⟩
      · exact ih f st (by omega) hge0 hge1 hle0 hle1 hpcInv hntTmp hg0 hg1 hnoI
  obtain ⟨rest, g, hrest, hpc_p5, hntTmp_g, hg0, hg1, hnoI_g⟩ :=
    hrec 31 f2 st2 (by omega) (by omega) (by omega) (by omega) (by omega) hinv2 hntTmp2
      (by simp [f2, f1, f₀, Launch.initial])
      (by simp [f2, f1, f₀, Launch.initial])
      hnoI2
  -- Final step: K2 thread 0 runs `.k2Phase5`, publishing corrupted `ntiles[0] = 110`!
  set seg5 := k2Phase5Seg demoCfg demoStreamBuffers 1 2 4 (demoSwizSched.map Fin.val) 0 3
  have hcode5 : (l₀.program (k2Thread 0 3 0)).segment .k2Phase5 = seg5 := by
    simp [l₀, routingConsumerLaunch, h3,
      (k1Thread_ne_k2Thread 0 3 0 0).symm, (k1Thread_ne_k2Thread 0 3 1 0).symm, seg5]
  obtain ⟨mem_end, hmem_end⟩ : ∃ m, seg5.run g.mem = some m := ⟨_, rfl⟩
  let gEnd : Config StreamPC := { g with
    mem := mem_end
    history := g.history ++ [.segment (k2Thread 0 3 0) (seg5.reads g.mem) (seg5.writes g.mem)]
    pc := Function.update g.pc (k2Thread 0 3 0) (((l₀.program (k2Thread 0 3 0)).next .k2Phase5 g.mem).cursor) }
  have hstep5 : step l₀ g (.agent (k2Thread 0 3 0)) gEnd :=
    step.segment hpc_p5 hcode5 rfl (fun p hp => by
      refine ⟨accessibleAt_own_global symm _ p ?_, not_inFlight_of_no_initiate hnoI_g p⟩
      simp only [seg5, k2Phase5Seg, cellSeg, Set.mem_union, regionRange, Set.mem_setOf_eq] at hp
      repeat' (first | (rcases hp with hp | hp) | exact hp.1)) hmem_end
  have hrun₀ : Run l₀ f₀ ([.agent (k2Thread 0 3 0), .agent (k1Thread 0 3 0)] ++ rest ++ [.agent (k2Thread 0 3 0)]) gEnd :=
    run_append (Run.cons hstep0 (Run.cons hstep1 hrest)) (Run.cons hstep5 (Run.nil gEnd))
  have hrun_l : Run l (l.initial demoStreamInitState)
      ([.agent (k2Thread 0 3 0), .agent (k1Thread 0 3 0)] ++ rest ++ [.agent (k2Thread 0 3 0)]) gEnd :=
    run_to_start hrun₀
  have hlen_g : 1 < g.history.length := by
    cases hlen : g.history[1]? with
    | none => rw [hg1] at hlen; cases hlen
    | some _ => exact (List.getElem?_eq_some_iff.mp hlen).1
  have hget0 : gEnd.history[0]? = some (.segment (k2Thread 0 3 0) (seg0.reads f₀.mem) (seg0.writes f₀.mem)) := by
    simp only [gEnd]; rw [getElem?_append_old (by omega)]; exact hg0
  have hget1 : gEnd.history[1]? = some (.segment (k1Thread 0 3 0) (seg1.reads mem1) (seg1.writes mem1)) := by
    simp only [gEnd]; rw [getElem?_append_old hlen_g]; exact hg1
  have hr0 : (⟨.global 0, demoStreamBuffers.hist, 0⟩ : Addr) ∈ seg0.reads f₀.mem := by
    simp only [seg0, k2Phase1Seg, cellSeg, regionRange, Set.mem_setOf_eq]
    exact ⟨trivial, trivial, by decide⟩
  have hw1 : (⟨.global 0, demoStreamBuffers.hist, 0⟩ : Addr) ∈ seg1.writes mem1 := by
    simp only [seg1, k1Phase1Seg, cellSeg, regionRange, Set.mem_setOf_eq]
    exact ⟨trivial, trivial, by decide⟩
  have hrace : DataRace l gEnd.history :=
    ⟨0, 1, _, _, ⟨.global 0, demoStreamBuffers.hist, 0⟩, .load, .store, .plain, .plain,
      Nat.zero_lt_one, hget0, hget1,
      segment_access_iff.mpr ⟨rfl, Or.inl ⟨rfl, hr0⟩⟩,
      segment_access_iff.mpr ⟨rfl, Or.inr ⟨rfl, hw1⟩⟩,
      Or.inr rfl, by simp [Mode.AtomicFor],
      not_hb_succ_segments (k1Thread_ne_k2Thread 0 3 0 0).symm hget0 hget1⟩
  have hnt_corrupt : readCellInt gEnd.mem 0 demoStreamBuffers.ntiles 0 = 110 := by
    have h := (k2Phase5_mem demoStreamBuffers_valid hmem_end).1
    change readCellInt mem_end 0 demoStreamBuffers.ntiles 0 = 110
    rw [h, hntTmp_g]; rfl
  have hnt_ne : readCellInt gEnd.mem 0 demoStreamBuffers.ntiles 0 ≠ (demoSwizRes.2.ntiles : Int) := by
    rw [hnt_corrupt, demoSwizRes_vals.1]; decide
  exact ⟨hsound, fun hdrf => hdrf _ gEnd hrun_l hrace,
    _, gEnd, hrun_l, hrace, hnt_corrupt, hnt_ne⟩

#axiomsClean dropped_k1_to_k2_stream_order_not_drf

/--
info: Trust assumptions used by dropped_k1_to_k2_stream_order_not_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions dropped_k1_to_k2_stream_order_not_drf

end VeriTile.Bench.MoeAGGroupGemm.StreamHandoff

