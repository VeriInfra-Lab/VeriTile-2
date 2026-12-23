import VeriTile.Dist.Spec.MoE
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.tilelang.deepep_v1.ParametricDispatchContract
import bench.tilelang.deepep_v1.CachedDispatchContract
import bench.tilelang.deepep_v1.NotifyRepairContract
import bench.tilelang.deepep_v1_combine.Parametric
import bench.tilelang.deepep_v1_combine.ParametricS4
import bench.tilelang.deepep_v1_combine.NotifyCombineContract

/-! # DeepEP v1 End-to-End S4 Repaired Pipeline Composition (`#2600` Part 2)

UNSIGNED. Composes the repaired DeepEP v1 intranode dispatch and combine S4 launches end to end
(`K23 → K25 → E → K27 → K28` and cached `K25 post → K24 → K26 → E → K27 → K28`), with all three
former Part 1 notify placeholder hypotheses (`K23`, `K24`, `K27`) discharged by the landed `#2640`
(`#2599`) S4 contracts (`bench/tilelang/deepep_v1/NotifyRepairContract.lean` and
`bench/tilelang/deepep_v1_combine/NotifyCombineContract.lean`) and K28 composed through landed
`#2670`'s parametric N-agent S4 launch (`bench/tilelang/deepep_v1_combine/ParametricS4.lean`).

## Architecture & Proved Theorems (`#2600`, Owner List 72 Item 2.7 + Owner List 73 Waiting Item 30)

1. **Arbitrary-expert MoE algebra (§1):**
   `moeCombine_of_moeDispatch_general` generalises signed `#70` `moeCombine_of_moeDispatch`
   (`VeriTile/Dist/Spec/MoE.lean`) from identity experts (`R.weight s t d * x`) to any per-token
   expert function `expert : Fin numRanks → Fin numTokens → Fin numRanks → ι → ℝ → ℝ`, recovering
   the signed identity-expert theorem as an exact specialisation
   (`moeCombine_of_moeDispatch_general_identity`).
2. **Per-expert transform `E : Fin P.numExperts → ℝ → ℝ`, local evaluation, & `#2613` / `#2640` →
   `#2670` S4 bridges (§2):**
   - `rankExpertContribution P E` computes rank `d`'s gated contribution for token `(s, t)` under
     arbitrary per-expert transform `E : Fin P.numExperts → ℝ → ℝ`, recovering
     `P.routing.weight s t d * x` for identity `E` (`rankExpertContribution_id`) and summing across
     `d ∈ P.routing.dest s t` to the exact global top-k MoE sum when `P.numRanks ∣ P.numExperts`
     (`sum_rankExpertContribution_eq_topk_sum`).
   - `evalLocalExperts P E σ d row` reads ONLY rank `d`'s S4 memory cells (`recv_x`,
     `recv_topk_idx`, `recv_topk_weights`) at `row` and equals `rankExpertContribution P E` on
     every assigned row of any complete K25 or K26 post-state
     (`evalLocalExperts_eq_rankExpertContribution_of_k25`,
     `evalLocalExperts_eq_rankExpertContribution_of_k26`) and is preserved across the factored
     `k25SendHeadLaunch` pass (`k25SendHead_preserves_evalLocalExperts`).
   - `afterNotifyCombineState_to_s4` discharges `#2670`'s `ParametricS4.AfterNotifyS4` directly
     from `#2640`'s `AfterNotifyCombineState` on `f27.mem`.
   - `dispatchParams_pos_routeToken_eq` and `dispatch_with_expert_satisfies_rowLayoutS4` prove that
     `#2613`'s K25/K26 receive layout satisfies `#2670`'s `ParametricS4.RowLayoutS4`.
   - `CombineStageS4Bridge` and `mkCombineS4StartState_satisfies_bridge` state and inhabit the
     inter-stage `DistState` handshake from K25/K26 + `E` + K27 into S4 K28 (`σ_k28`).
3. **Full end-to-end repaired S4 pipeline (`deepep_end_to_end_repaired`, §3):**
   Composes repaired K23 (`NotifyRepairContract.repairedK23Launch`), repaired K25 payload
   (`Parametric.parametricDispatchLaunch`) + K25 `send_head` (`NotifyRepairContract.k25SendHeadLaunch`),
   rank-local expert evaluation `evalLocalExperts P E`, repaired K27
   (`NotifyCombineContract.repairedK27Launch`), and repaired S4 K28
   (`ParametricS4.parametricCombineS4Launch`), establishing S4 `Safe` (`SoundLaunch`, `DRF`,
   `¬ Fault`), `¬ DataRace`, `¬ Fault`, channel drain, and exact arbitrary-expert MoE output
   (`moeCombine` and exact Finset/top-k sum), plus symbolic completeness
   `deepep_end_to_end_repaired_completes` and identity-expert specialisation
   `deepep_end_to_end_repaired_identity`.
4. **Cached end-to-end repaired S4 pipeline (`deepep_cached_end_to_end_repaired`, §4):**
   Starting from a complete K25 post-state `f25` (`K25DispatchPost P σ_k25 f25`,
   `f25.mem.numRanks = P.numRanks`), for ANY new payload `newPayload` and ANY per-expert transform
   `E`, chains repaired K24 → repaired K26 (+ `send_head`) → `evalLocalExperts` (reading fresh
   `recv_x` and cached `recv_topk_idx`/`recv_topk_weights`) → repaired K27 → repaired S4 K28,
   plus symbolic completeness `deepep_cached_end_to_end_repaired_completes`.
5. **Negative controls (§5) and zero-binder concrete non-vacuity witnesses (§6):**
   Single-change S4 negative controls across K23, K24, K25, K26, K27, and K28 (`headStoreRelaxed`,
   `symmOn`), plus zero-binder concrete witnesses running all S4 launches (including S4 K28 with
   `¬ DataRace` and `¬ Fault`) for BOTH identity `E` and non-identity `E (e) (v) = (e + 2) * v + 1`
   on both the full and cached pipelines.

## Explicit Premises & Scope Boundaries

- **Explicit premises of the headline theorems:**
  1. Stage `Run` and `Complete` hypotheses for every composed stage (`K23`, `K25`, `K25 send_head`,
     `K27`, `K28`, or `K24`, `K26`, `K26 send_head`, `K27`, `K28`), plus `0 < cap`,
     `σ₀.numRanks = P.numRanks` (or `f25.mem.numRanks = P.numRanks`), and `P.numRanks ∣ P.numExperts`
     for the global top-k sum corollary (`topkExpertEval`).
  2. `CombineStageS4Bridge P E σ_disp f27.mem σ_k28` on a free K28 start state `σ_k28 : DistState`:
     inherits `channel_head_idx`, `channel_tail_idx`, and `send_head` from `f27.mem` (discharging
     `AfterNotifyS4`), sets `xAddr d row` to `MemCell.real (evalLocalExperts P E σ_disp d row)`
     (discharging `RowLayoutS4`; the expert stage itself is a pure function `evalLocalExperts` rather
     than an S4 kernel launch), and carries `StartS4 P.numRanks σ_k28` (K28's own CTA-shared zeroing
     of `shared_channel_tail_idx` and `warp_channel_head_idx`, `DC:230–237`). Proved non-empty by
     `mkCombineS4StartState_satisfies_bridge`.
  3. For `deepep_cached_end_to_end_repaired*`: starts from `K25DispatchPost P σ_k25 f25`, which is
     the state **immediately after K25** — NOT after a full first iteration
     (`K25 send_head → K27 → K28`). Survival of cached `recv_topk_idx`, `recv_topk_weights`, and
     `rank_prefix_matrix` across `K25 send_head`, `K27`, and `K28` is not proved here.
- **K28 S4 coordinator schedule restriction (`ParametricS4.lean`, lines 69–78):**
  `parametricCombineS4Launch` uses a blocking `.wait` on `warp_channel_head_idx ≥ newTail` before
  publishing `newTail` to `channel_head_idx` and exits without a final head publish when
  `newTail = count`. Its S4 judgments (`DRF`, `¬ Fault`, `Safe`, `Completes`, `ImplementsAll`)
  therefore cover a narrower set of coordinator schedules than `DC:239–265`.
- **K22 is a boundary (not composed):**
  K22 (`get_dispatch_layout_main`) is NOT composed into this chain; K23 and K25 read `P.routing`
  directly rather than K22's `is_token_in_rank`/`num_tokens_per_rank` outputs. Full K22 proofs
  (naming both DL-85 and the block-wide `T.clear` ordering premise `DL85ClearOrdering` at `DL:89`,
  `DL:120`) live separately in `#2680` (`k22_correct_for_dispatchParams`). The explicit-barrier
  patch artifact `layout-explicit-barriers.patch` against pinned
  `tile-ai/tilescale@9ba8a605d347f600a95d0275e2639cb00122c084` (patch SHA-256
  `6c3785bf8de3a7ea21ca19f6709cf72c280113f6d992e13313f9b5bd5dca3a00`, patched
  `intranode/get_dispatch_layout.py` SHA-256
  `bb09e4ddfa604895ebc9ea944f2721ab17e48281c8d3706650612e6616b90ebc`) is retained alongside this
  module as a source repair artifact verified by `check_sources.py`.
- **Stage-level S4 composition, single-channel geometry (`#2671`), & no automated translation
  (`#1606` / `#2610`):**
  K25/K26's payload transfer (`#2613`) and `send_head` writes (`#2640`) are factored into two S4
  launches with disjoint write footprints (`"send_head"` vs non-`"send_head"`), bridged via frame
  preservation. K25/K26 and K28 use the fixed single-channel `#2613`/`#2670` geometry
  (`num_sms = 2`, 1 channel, `num_max_send_tokens = 1`); the multi-channel and chunked K25/K26
  contracts (`#2671`) are outside this chain. No theorem translates the pinned TileScale
  Python/CUDA source into the hand-written Lean stage launches (`#1606` / `#2610`).
- **Arithmetic & stated boundaries:** Exact real payloads (`ℝ`) with arbitrary
  `E : Fin P.numExperts → ℝ → ℝ`; floating-point rounding is outside scope. Unrepaired K22–K28
  remain stated boundaries in `TargetLedger.md`.
- **Zero trust assumptions:** Every public theorem passes `#axiomsClean` and
  `#guard_msgs in #print_trust_assumptions` (`none`), with zero `CountingEdge`s, zero
  `open private`, zero `sorry`, and zero `native_decide`. -/

namespace VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEnd

open scoped BigOperators
open VeriTile.Dist
open VeriTile.Triton (MemCell)
open VeriTile.Bench.TileScaleDeepEPV1.Parametric
  (DispatchParams RingPC RingVariant RingSchema ringLaunch repairedRingVariant
   unrepairedHeadModeRingVariant parametricDispatchLaunch parametricCachedDispatchLaunch
   K25DispatchPost K26CachedDispatchPost recvXOfState readRealCell readRealCell_real
   twoRankFixtureParams canonicalCellWrites)
open VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract
  (K23PC K24PC K25SendHeadPC NotifyVariant repairedNotifyVariant unrepairedBarrierVariant
   repairedK23Launch repairedK24Launch k24PeerProbeLaunch k25SendHeadLaunch
   repairedK23_correct repairedK23_completes repairedK23_discharges_parametricDispatch
   repairedK24_correct repairedK24_completes
   k25_then_repairedK24_discharges_parametricCachedDispatch
   k25SendHead_correct k25SendHead_completes k25SendHead_implementsAll k25SendHead_frame
   PostDispatchSendHeadState InitSendHeadNeg mkGarbageSendHeadState
   neg_k23_droppedExitAcquire_not_drf
   neg_k24_droppedExitAcquire_no_cross_rank_hb neg_k24_droppedExitAcquire_not_drf)
open VeriTile.Bench.TileScaleDeepEPV1Combine.NotifyCombineContract
  (K27PC K27Variant repairedK27Variant unrepairedK27BarrierVariant
   repairedK27Launch k27PeerProbeLaunch
   combineNotifyViewOfState AfterNotifyCombine AfterNotifyCombineState
   k27SendHead_eq_parametric
   repairedK27_correct repairedK27_completes repairedK27_implementsAll
   neg_k27_droppedExitAcquire_no_cross_rank_hb neg_k27_droppedExitAcquire_not_drf
   neg_k27_without_k25_fails_afterNotify)
open VeriTile.Bench.TileScaleDeepEPV1Combine.ParametricS4
  (S4PC xAddr channelHead channelTail sharedTail warpHead
   parametricCombineS4Launch parametricCombineS4LaunchWith
   AfterNotifyS4 RowLayoutS4 StartS4 combineOfS4State
   parametricCombineS4_soundLaunch parametricCombineS4_drf parametricCombineS4_noFault
   parametricCombineS4_safe parametricCombineS4_completes parametricCombineS4_implementsAll
   parametricCombineS4_relaxedHead_not_drf parametricCombineS4_nonSymm_fault)

/-! ## 1. Generalised MoE Dispatch → Arbitrary Expert → Combine Composition (`#70` Follow-Up) -/

/-- UNSIGNED (`#2600` / `#70` generalisation).
Combine after dispatch with an **arbitrary per-token expert function**
`expert : Fin numRanks → Fin numTokens → Fin numRanks → ι → ℝ → ℝ`: rank `d` transforms each
received row `p` holding `(s, t)` via `expert s t d j (recv d (p, j))`. Holds for every
schedule-dependent row assignment `rows` and every reduction tree `order` whose leaves lie in
`R.dest s t`. -/
theorem moeCombine_of_moeDispatch_general {numRanks numTokens : Nat} {ι : Type}
    (R : MoERouting numRanks numTokens) (rows : MoERows numRanks numTokens)
    (order : Fin numRanks → Fin numTokens → ReduceOrder (Fin numRanks))
    (tokens : RankTensor numRanks (Fin numTokens × ι))
    (recv results : RankTensor numRanks (Nat × ι))
    (back : Fin numRanks → RankTensor numRanks (Fin numTokens × ι))
    (expert : Fin numRanks → Fin numTokens → Fin numRanks → ι → ℝ → ℝ)
    (hdispatch : MoEDispatch R rows tokens recv)
    (hexpert : ∀ d p s t, rows d p = some (s, t) → ∀ j,
      results d (p, j) = expert s t d j (recv d (p, j)))
    (hback : MoEStoreBack rows results back)
    (horder : ∀ s t, ∀ d ∈ (order s t).leaves, d ∈ R.dest s t) :
    moeCombine order back =
      fun s i => (order s i.1).eval fun d => expert s i.1 d i.2 (tokens s i) := by
  funext s ⟨t, j⟩
  simp only [moeCombine, ReduceOrder.eval_eq_sum_leaves]
  apply congrArg List.sum
  apply List.map_congr_left
  intro d hd
  obtain ⟨p, row, _⟩ := hdispatch.1.existsUnique_row s t d (horder s t d hd)
  rw [hback d p s t row j, hexpert d p s t row j, hdispatch.2 d p s t row j]

/-- UNSIGNED. Per-token corollary when `(order s t).CoversOn (R.dest s t)` (no duplicate leaves):
the combined output equals the exact Finset sum of the expert outputs over `R.dest s t`. -/
theorem moeCombine_token_general {numRanks numTokens : Nat} {ι : Type}
    (R : MoERouting numRanks numTokens) (rows : MoERows numRanks numTokens)
    (order : Fin numRanks → Fin numTokens → ReduceOrder (Fin numRanks))
    (tokens : RankTensor numRanks (Fin numTokens × ι))
    (recv results : RankTensor numRanks (Nat × ι))
    (back : Fin numRanks → RankTensor numRanks (Fin numTokens × ι))
    (expert : Fin numRanks → Fin numTokens → Fin numRanks → ι → ℝ → ℝ)
    (hdispatch : MoEDispatch R rows tokens recv)
    (hexpert : ∀ d p s t, rows d p = some (s, t) → ∀ j,
      results d (p, j) = expert s t d j (recv d (p, j)))
    (hback : MoEStoreBack rows results back)
    (s : Fin numRanks) (t : Fin numTokens)
    (hcover : (order s t).CoversOn (R.dest s t)) (j : ι) :
    moeCombine order back s (t, j) =
      ∑ d ∈ R.dest s t, expert s t d j (tokens s (t, j)) := by
  have h := moeCombine_of_moeDispatch_general R rows
    (fun s' t' => if s' = s ∧ t' = t then order s t else .zero)
    tokens recv results back expert hdispatch hexpert hback
    (by
      intro s' t' d hd
      by_cases hst : s' = s ∧ t' = t
      · rcases hst with ⟨rfl, rfl⟩
        simp only [and_self, ↓reduceIte] at hd
        exact (hcover.2 d).mp hd
      · simp [hst, ReduceOrder.leaves] at hd)
  have hAt := congrFun (congrFun h s) (t, j)
  simpa [moeCombine, ReduceOrder.eval_eq_sum_of_coversOn _ hcover] using hAt

/-- UNSIGNED. Exact specialisation recovering signed `#70` `moeCombine_of_moeDispatch` when
`expert s t d _ x = R.weight s t d * x`. -/
theorem moeCombine_of_moeDispatch_general_identity {numRanks numTokens : Nat} {ι : Type}
    (R : MoERouting numRanks numTokens) (rows : MoERows numRanks numTokens)
    (order : Fin numRanks → Fin numTokens → ReduceOrder (Fin numRanks))
    (tokens : RankTensor numRanks (Fin numTokens × ι))
    (recv results : RankTensor numRanks (Nat × ι))
    (back : Fin numRanks → RankTensor numRanks (Fin numTokens × ι))
    (hdispatch : MoEDispatch R rows tokens recv)
    (hexpert : ∀ d p s t, rows d p = some (s, t) → ∀ j,
      results d (p, j) = R.weight s t d * recv d (p, j))
    (hback : MoEStoreBack rows results back)
    (horder : ∀ s t, ∀ d ∈ (order s t).leaves, d ∈ R.dest s t) :
    moeCombine order back =
      fun s i => (order s i.1).eval fun d => R.weight s i.1 d * tokens s i :=
  moeCombine_of_moeDispatch_general R rows order tokens recv results back
    (fun s t d _ x => R.weight s t d * x) hdispatch hexpert hback horder

/-! ## 2. Per-Expert Transform `E`, Rank-Local Evaluation, & `#2613` / `#2640` → `#2670` S4 Bridges -/

/-- UNSIGNED. Rank `d`'s gated expert contribution for token `(s, t)` with value `x : ℝ` under an
arbitrary per-expert transform `E : Fin P.numExperts → ℝ → ℝ`: sums `P.topkWeight s t j * E e x`
over every top-k slot `j` whose selected expert `e` is block-owned by rank `d`. -/
noncomputable def rankExpertContribution (P : DispatchParams)
    (E : Fin P.numExperts → ℝ → ℝ)
    (s : Fin P.numRanks) (t : Fin P.numTokens) (d : Fin P.numRanks) (x : ℝ) : ℝ :=
  ∑ j : Fin P.topK,
    match P.topkIdx s t j with
    | some e => if P.ownsExpert d e then P.topkWeight s t j * E e x else 0
    | none => 0

/-- UNSIGNED. Exact specialisation of `rankExpertContribution` to the identity expert
`E := fun _ x => x`, recovering signed `#70`'s `P.routing.weight s t d * x`. -/
theorem rankExpertContribution_id (P : DispatchParams)
    (s : Fin P.numRanks) (t : Fin P.numTokens) (d : Fin P.numRanks) (x : ℝ) :
    rankExpertContribution P (fun _ v => v) s t d x = P.routing.weight s t d * x := by
  unfold rankExpertContribution
  rw [← P.sum_localExpertWeight_eq_routing_weight s t d, Finset.sum_mul]
  refine Finset.sum_congr rfl fun j _ => ?_
  unfold DispatchParams.localExpertWeight
  cases P.topkIdx s t j with
  | none => simp
  | some e => by_cases h : P.ownsExpert d e <;> simp [h]

/-- UNSIGNED. Global top-k MoE evaluation formula for token `(s, t)` under per-expert transform
`E : Fin P.numExperts → ℝ → ℝ` and value `x : ℝ`. -/
noncomputable def topkExpertEval (P : DispatchParams) (E : Fin P.numExperts → ℝ → ℝ)
    (s : Fin P.numRanks) (t : Fin P.numTokens) (x : ℝ) : ℝ :=
  ∑ j : Fin P.topK,
    match P.topkIdx s t j with
    | some e => P.topkWeight s t j * E e x
    | none => 0

/-- UNSIGNED. Whenever `P.numRanks ∣ P.numExperts` (every expert belongs to a unique rank's block
`[d * numLocalExperts, (d + 1) * numLocalExperts)`), summing `rankExpertContribution P E` over
all destination ranks `d ∈ P.routing.dest s t` equals the exact global top-k MoE formula
`topkExpertEval P E s t x`. -/
theorem sum_rankExpertContribution_eq_topk_sum (P : DispatchParams)
    (hdiv : P.numRanks ∣ P.numExperts) (E : Fin P.numExperts → ℝ → ℝ)
    (s : Fin P.numRanks) (t : Fin P.numTokens) (x : ℝ) :
    ∑ d ∈ P.routing.dest s t, rankExpertContribution P E s t d x =
      topkExpertEval P E s t x := by
  unfold rankExpertContribution topkExpertEval
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  cases hsel : P.topkIdx s t j with
  | none => simp
  | some e =>
    have hmul : P.numRanks * P.numLocalExperts = P.numExperts :=
      Nat.mul_div_cancel' hdiv
    have hLpos : 0 < P.numLocalExperts := by
      by_contra h0
      have hL0 : P.numLocalExperts = 0 := by omega
      rw [hL0, Nat.mul_zero] at hmul
      have hlt0 : e.val < 0 := by rw [hmul]; exact e.isLt
      omega
    have hd_lt : e.val / P.numLocalExperts < P.numRanks := by
      have : (e.val / P.numLocalExperts) * P.numLocalExperts < P.numRanks * P.numLocalExperts := by
        calc (e.val / P.numLocalExperts) * P.numLocalExperts
            ≤ e.val := Nat.div_mul_le_self e.val P.numLocalExperts
          _ < P.numExperts := e.isLt
          _ = P.numRanks * P.numLocalExperts := hmul.symm
      exact Nat.lt_of_mul_lt_mul_right this
    let d0 : Fin P.numRanks := ⟨e.val / P.numLocalExperts, hd_lt⟩
    have howns0 : P.ownsExpert d0 e := by
      refine ⟨Nat.div_mul_le_self e.val P.numLocalExperts, ?_⟩
      dsimp only [d0]
      rw [Nat.add_mul, Nat.one_mul]
      have hmod : e.val % P.numLocalExperts < P.numLocalExperts := Nat.mod_lt e.val hLpos
      have hdiv_eq : P.numLocalExperts * (e.val / P.numLocalExperts) + e.val % P.numLocalExperts = e.val :=
        Nat.div_add_mod e.val P.numLocalExperts
      rw [Nat.mul_comm] at hdiv_eq
      omega
    have hmem0 : d0 ∈ P.routing.dest s t := by
      rw [P.mem_routing_dest, P.tokenToRank_eq_true]
      exact ⟨j, e, hsel, howns0⟩
    rw [Finset.sum_eq_single d0]
    · simp [howns0]
    · intro d _ hne
      have hnot : ¬ P.ownsExpert d e := by
        rintro ⟨hlo, hhi⟩
        have hq : e.val / P.numLocalExperts = d.val := by
          apply Nat.div_eq_of_lt_le hlo
          simpa [Nat.add_mul, Nat.one_mul] using hhi
        exact hne (Fin.ext hq.symm)
      simp [hnot]
    · intro hnot; exact absurd hmem0 hnot

/-- UNSIGNED. Read an `Int` cell out of S4 memory (defaulting to `-1` for unselected slots). -/
def readIntCell (c : MemCell) : Int :=
  (c.readAs .int).getD (-1)

@[simp] theorem readIntCell_of_int (z : Int) : readIntCell (.of .int z) = z := by
  simp [readIntCell, MemCell.readAs_of_same]

/-- UNSIGNED. Rank-local expert evaluation reading ONLY rank `d`'s S4 memory cells (`recv_x`,
`recv_topk_idx`, `recv_topk_weights`) at receive row `row`: reconstructs global expert index
`d * numLocalExperts + local_idx` whenever `local_idx ≥ 0`, evaluates `E`, multiplies by the
delivered gate weight, and sums over `j : Fin P.topK`. -/
noncomputable def evalLocalExperts (P : DispatchParams) (E : Fin P.numExperts → ℝ → ℝ)
    (σ : DistState) (d : Fin P.numRanks) (row : Nat) : ℝ :=
  let x := recvXOfState P.numRanks σ d (row, ())
  ∑ j : Fin P.topK,
    let idx := readIntCell (σ.cell (VeriTile.Bench.TileScaleDeepEPV1.Parametric.recvTopkIdxAddr d.val row j.val))
    let w := readRealCell (σ.cell (VeriTile.Bench.TileScaleDeepEPV1.Parametric.recvTopkWeightAddr d.val row j.val))
    if _ : 0 ≤ idx then
      let ge := d.val * P.numLocalExperts + idx.toNat
      if hlt : ge < P.numExperts then w * E ⟨ge, hlt⟩ x else 0
    else 0

private theorem evalLocalExperts_eq_of_cells (P : DispatchParams) (E : Fin P.numExperts → ℝ → ℝ)
    (σ : DistState) (d : Fin P.numRanks) (row : Nat) (s : Fin P.numRanks) (t : Fin P.numTokens)
    (hx : recvXOfState P.numRanks σ d (row, ()) = P.payload s t)
    (hidx : ∀ j : Fin P.topK,
      σ.cell (VeriTile.Bench.TileScaleDeepEPV1.Parametric.recvTopkIdxAddr d.val row j.val) =
        .of .int (P.localExpertIdx s t d j))
    (hwt : ∀ j : Fin P.topK,
      σ.cell (VeriTile.Bench.TileScaleDeepEPV1.Parametric.recvTopkWeightAddr d.val row j.val) =
        MemCell.real (P.localExpertWeight s t d j)) :
    evalLocalExperts P E σ d row = rankExpertContribution P E s t d (P.payload s t) := by
  unfold evalLocalExperts rankExpertContribution
  simp only [hx]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [hidx j, hwt j, readIntCell_of_int, readRealCell_real]
  cases hsel : P.topkIdx s t j with
  | none =>
    have h1 : P.localExpertIdx s t d j = -1 := by simp [DispatchParams.localExpertIdx, hsel]
    rw [h1]
    simp
  | some e =>
    by_cases hown : P.ownsExpert d e
    · have h1 : P.localExpertIdx s t d j = ((e.val - d.val * P.numLocalExperts : Nat) : Int) := by
        simp [DispatchParams.localExpertIdx, hsel, hown]
      have h2 : P.localExpertWeight s t d j = P.topkWeight s t j := by
        simp [DispatchParams.localExpertWeight, hsel, hown]
      have hge_eq : d.val * P.numLocalExperts + (e.val - d.val * P.numLocalExperts) = e.val :=
        Nat.add_sub_of_le hown.1
      have hlt : d.val * P.numLocalExperts + (e.val - d.val * P.numLocalExperts) < P.numExperts := by
        rw [hge_eq]; exact e.isLt
      have hfin : (⟨d.val * P.numLocalExperts + (e.val - d.val * P.numLocalExperts), hlt⟩ : Fin P.numExperts) = e :=
        Fin.ext hge_eq
      rw [h1, h2]
      simp only [Nat.cast_nonneg, ↓reduceDIte, Int.toNat_natCast, hlt, hfin, if_pos hown]
    · have h1 : P.localExpertIdx s t d j = -1 := by simp [DispatchParams.localExpertIdx, hsel, hown]
      rw [h1]
      simp [hown]

/-- UNSIGNED. On EVERY complete K25 post-state `f25`, rank-local `evalLocalExperts P E f25.mem`
at any assigned row `P.rows d row = some (s, t)` equals `rankExpertContribution P E s t d (P.payload s t)`. -/
theorem evalLocalExperts_eq_rankExpertContribution_of_k25 (P : DispatchParams)
    (E : Fin P.numExperts → ℝ → ℝ) (σ₀ : DistState) {f25 : Config RingPC}
    (hK25 : K25DispatchPost P σ₀ f25)
    (d : Fin P.numRanks) (row : Nat) (s : Fin P.numRanks) (t : Fin P.numTokens)
    (hRow : P.rows d row = some (s, t)) :
    evalLocalExperts P E f25.mem d row = rankExpertContribution P E s t d (P.payload s t) := by
  obtain ⟨k, hk, rfl, hTok⟩ := (P.rows_eq_some_iff d row s t).mp hRow
  have hx : recvXOfState P.numRanks f25.mem d (P.startOffset s d + k, ()) = P.payload s t :=
    hK25.1.2 d (P.startOffset s d + k) s t hRow ()
  refine evalLocalExperts_eq_of_cells P E f25.mem d (P.startOffset s d + k) s t hx ?_ ?_
  · intro j; rw [← hTok]; exact hK25.2.2.1 s d k hk j
  · intro j; rw [← hTok]; exact hK25.2.2.2.1 s d k hk j

/-- UNSIGNED. On EVERY complete K26 post-state `f26`, rank-local `evalLocalExperts P E f26.mem`
reads fresh `recv_x` AND cached `recv_topk_idx`/`recv_topk_weights`, equalling
`rankExpertContribution P E s t d (P.payload s t)`. -/
theorem evalLocalExperts_eq_rankExpertContribution_of_k26 (P : DispatchParams)
    (E : Fin P.numExperts → ℝ → ℝ) (σ₀ : DistState) {f26 : Config RingPC}
    (hK26 : K26CachedDispatchPost P σ₀ f26)
    (d : Fin P.numRanks) (row : Nat) (s : Fin P.numRanks) (t : Fin P.numTokens)
    (hRow : P.rows d row = some (s, t)) :
    evalLocalExperts P E f26.mem d row = rankExpertContribution P E s t d (P.payload s t) := by
  obtain ⟨k, hk, rfl, hTok⟩ := (P.rows_eq_some_iff d row s t).mp hRow
  have hx : recvXOfState P.numRanks f26.mem d (P.startOffset s d + k, ()) = P.payload s t :=
    hK26.1.2 d (P.startOffset s d + k) s t hRow ()
  refine evalLocalExperts_eq_of_cells P E f26.mem d (P.startOffset s d + k) s t hx ?_ ?_
  · intro j; rw [← hTok]; exact (hK26.2.2.1 s d k hk j).2
  · intro j; rw [← hTok]; exact (hK26.2.2.2.1 s d k hk j).2

/-- UNSIGNED. Frame bridge across K25/K26's factored `send_head` pass (`k25SendHeadLaunch`):
because `k25SendHeadLaunch` writes only `"send_head"` cells, `evalLocalExperts P E` is
identical before and after `k25SendHeadLaunch`. -/
theorem k25SendHead_preserves_evalLocalExperts (P : DispatchParams)
    (E : Fin P.numExperts → ℝ → ℝ) (σ : DistState)
    {sched : Schedule} {fsh : Config K25SendHeadPC}
    (runsh : Run (k25SendHeadLaunch P.numRanks P.numTokens P.routing)
      ((k25SendHeadLaunch P.numRanks P.numTokens P.routing).initial σ) sched fsh)
    (d : Fin P.numRanks) (row : Nat) :
    evalLocalExperts P E fsh.mem d row = evalLocalExperts P E σ d row := by
  have hx : recvXOfState P.numRanks fsh.mem d (row, ()) = recvXOfState P.numRanks σ d (row, ()) := by
    unfold recvXOfState
    rw [k25SendHead_frame P.numRanks P.numTokens P.routing σ runsh
      (by simp [VeriTile.Bench.TileScaleDeepEPV1.Parametric.recvXAddr])]
  unfold evalLocalExperts
  simp only [hx]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [k25SendHead_frame P.numRanks P.numTokens P.routing σ runsh
        (by simp [VeriTile.Bench.TileScaleDeepEPV1.Parametric.recvTopkIdxAddr]),
      k25SendHead_frame P.numRanks P.numTokens P.routing σ runsh
        (by simp [VeriTile.Bench.TileScaleDeepEPV1.Parametric.recvTopkWeightAddr])]

/-! ### Exact `#2613` / `#2640` → `#2670` S4 Bridges & `numRanks` Preservation -/

/-- UNSIGNED. Direct S4 bridge discharging `#2670`'s `ParametricS4.AfterNotifyS4` from `#2640`'s
`AfterNotifyCombineState` on K27's post-state `σ` (or any S4 state agreeing with `σ` on
`channel_head_idx`, `channel_tail_idx`, and `send_head`). -/
theorem afterNotifyCombineState_to_s4 {n T : Nat} {R : MoERouting n T} {σ σ_k28 : DistState}
    (h : AfterNotifyCombineState n T R σ)
    (hHead : ∀ s d : Fin n, σ_k28.cell (channelHead s.val d.val) = σ.cell (channelHead s.val d.val))
    (hTail : ∀ s d : Fin n, σ_k28.cell (channelTail s.val d.val) = σ.cell (channelTail s.val d.val))
    (hSH : ∀ (s : Fin n) (t : Fin T) (d : Fin n),
      σ_k28.cell (ParametricS4.sendHeadAddr n s.val t.val d.val) =
        σ.cell (ParametricS4.sendHeadAddr n s.val t.val d.val)) :
    AfterNotifyS4 n T R σ_k28 where
  head s d := by rw [hHead s d]; exact (h.2.1 d s).1
  tail s d := by rw [hTail s d]; exact (h.2.1 d s).2
  sendHead s t d := by
    rw [hSH s t d, ← k27SendHead_eq_parametric R s t d]
    exact h.2.2 s t d

private theorem pos_eq_finset_card {n T : Nat} (R : MoERouting n T) (s d : Fin n) (m : Nat) :
    VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.pos R s d m =
      (Finset.univ.filter fun t : Fin T => t.val < m ∧ d ∈ R.dest s t).card := by
  induction m with
  | zero => simp [VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.pos]
  | succ m ih =>
    rw [VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.pos, ih]
    by_cases hm : m < T
    · by_cases hd : d ∈ R.dest s ⟨m, hm⟩
      · have hset :
            Finset.univ.filter (fun t : Fin T => t.val < m + 1 ∧ d ∈ R.dest s t) =
              insert ⟨m, hm⟩ (Finset.univ.filter fun t : Fin T => t.val < m ∧ d ∈ R.dest s t) := by
          ext x
          simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert]
          constructor
          · rintro ⟨hlt, hmem⟩
            by_cases hx : x.val = m
            · exact Or.inl (Fin.ext hx)
            · exact Or.inr ⟨by omega, hmem⟩
          · rintro (rfl | ⟨hlt, hmem⟩)
            · exact ⟨Nat.lt_succ_self m, hd⟩
            · exact ⟨by omega, hmem⟩
        rw [hset, Finset.card_insert_of_notMem (by simp)]
        simp [hm, hd]
      · have hset :
            Finset.univ.filter (fun t : Fin T => t.val < m + 1 ∧ d ∈ R.dest s t) =
              Finset.univ.filter (fun t : Fin T => t.val < m ∧ d ∈ R.dest s t) := by
          ext x
          simp only [Finset.mem_filter, Finset.mem_univ, true_and]
          constructor
          · rintro ⟨hlt, hmem⟩
            refine ⟨?_, hmem⟩
            by_contra hge
            have hx : x = ⟨m, hm⟩ := Fin.ext (by simp only; omega)
            exact hd (hx ▸ hmem)
          · rintro ⟨hlt, hmem⟩; exact ⟨by omega, hmem⟩
        rw [hset]; simp [hm, hd]
    · have hset :
          Finset.univ.filter (fun t : Fin T => t.val < m + 1 ∧ d ∈ R.dest s t) =
            Finset.univ.filter (fun t : Fin T => t.val < m ∧ d ∈ R.dest s t) := by
        ext x
        simp only [Finset.mem_filter, Finset.mem_univ, true_and]
        have := x.isLt
        constructor <;> rintro ⟨_, h⟩ <;> exact ⟨by omega, h⟩
      rw [hset]; simp [hm]

private theorem pos_eq_countP_lt {n T : Nat} (R : MoERouting n T) (s d : Fin n) (m : Nat) :
    VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.pos R s d m =
      ((List.finRange T).filter (fun t => decide (t.val < m ∧ d ∈ R.dest s t))).length := by
  rw [pos_eq_finset_card]
  have hnd : ((List.finRange T).filter (fun t => decide (t.val < m ∧ d ∈ R.dest s t))).Nodup :=
    (List.nodup_finRange T).filter _
  rw [← List.toFinset_card_of_nodup hnd]
  congr 1
  ext t
  simp

private theorem list_filter_strictMono_lt_count {T : Nat} (p : Fin T → Bool)
    (l : List (Fin T)) (hsort : l.Pairwise (· < ·))
    (k : Nat) (hk : k < (l.filter p).length) :
    (l.filter (fun t => decide (t.val < ((l.filter p)[k]'hk).val ∧ p t = Bool.true))).length = k := by
  induction l generalizing k with
  | nil => simp at hk
  | cons a tl ih =>
    rw [List.pairwise_cons] at hsort
    cases hp : p a
    · simp only [List.filter_cons, hp, Bool.false_eq_true, ↓reduceIte] at hk ⊢
      have hk' : k < (tl.filter p).length := hk
      simp only [and_false, decide_false, Bool.false_eq_true, ↓reduceIte]
      exact ih hsort.2 k hk'
    · simp only [List.filter_cons, hp, ↓reduceIte] at hk ⊢
      cases k with
      | zero =>
        simp only [List.getElem_cons_zero, Nat.lt_irrefl, false_and, decide_false,
          Bool.false_eq_true, ↓reduceIte]
        rw [List.length_eq_zero_iff, List.filter_eq_nil_iff]
        intro x hx
        have hgt : a.val < x.val := hsort.1 x hx
        simp [show ¬ (x.val < a.val) by omega]
      | succ k' =>
        simp only [List.getElem_cons_succ, List.length_cons] at hk ⊢
        have hk' : k' < (tl.filter p).length := Nat.lt_of_succ_lt_succ hk
        have hmem : (tl.filter p)[k']'hk' ∈ tl := (List.mem_filter.mp (List.getElem_mem hk')).1
        have hlt_a : a.val < ((tl.filter p)[k']'hk').val := hsort.1 _ hmem
        simp only [hlt_a, and_self, decide_true, ↓reduceIte, List.length_cons]
        exact congrArg Nat.succ (ih hsort.2 k' hk')

private theorem finRange_pairwise_lt (T : Nat) : (List.finRange T).Pairwise (· < ·) := by
  rw [List.pairwise_iff_getElem]
  intro i j hi hj hij
  simp only [List.getElem_finRange]
  exact hij

/-- UNSIGNED. Exact `#2613` ↔ `#2607`/`#2670` position identity: for every symbolic
`P : DispatchParams`, every route `(s, d)`, and every `k < P.routeLen s d`, `#2607`'s channel
position `pos P.routing s d` evaluated at `#2613`'s `k`-th routed token `P.routeToken s d k hk`
equals `k`. -/
theorem dispatchParams_pos_routeToken_eq (P : DispatchParams) (s d : Fin P.numRanks)
    (k : Nat) (hk : k < P.routeLen s d) :
    VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.pos P.routing s d (P.routeToken s d k hk).val = k := by
  rw [pos_eq_countP_lt]
  have hcongr :
      (List.finRange P.numTokens).filter
          (fun t => decide (t.val < (P.routeToken s d k hk).val ∧ d ∈ P.routing.dest s t)) =
      (List.finRange P.numTokens).filter
          (fun t => decide (t.val < (P.routeToken s d k hk).val ∧ P.tokenToRank s t d = Bool.true)) := by
    apply List.filter_congr
    intro t _
    simp [P.mem_routing_dest]
  rw [hcongr]
  exact list_filter_strictMono_lt_count (fun t => P.tokenToRank s t d)
    (List.finRange P.numTokens) (finRange_pairwise_lt P.numTokens) k hk

/-- UNSIGNED. Applying ANY per-token expert function `expert` to the received `recv_x` rows of a
complete `#2613` K25 (or K26) dispatch and placing the result in S4 memory `xAddr d row`
satisfies `#2670`'s `ParametricS4.RowLayoutS4`. -/
theorem dispatch_with_expert_satisfies_rowLayoutS4 (P : DispatchParams)
    (recv : RankTensor P.numRanks (Nat × Unit))
    (expert : Fin P.numRanks → Fin P.numTokens → Fin P.numRanks → ℝ → ℝ)
    (hMoE : MoEDispatch P.routing P.rows P.tokens recv)
    (σ_k28 : DistState)
    (hExpertMem : ∀ (d : Fin P.numRanks) (row : Nat) (s : Fin P.numRanks) (t : Fin P.numTokens),
      P.rows d row = some (s, t) →
        σ_k28.cell (xAddr d.val row) = MemCell.real (expert s t d (recv d (row, ())))) :
    RowLayoutS4 P.numRanks P.numTokens P.routing
      (fun d s => P.startOffset s d)
      (fun s d i => expert s i.1 d (P.payload s i.1)) σ_k28 := by
  intro s t d hd
  have hMem : t ∈ P.routeTokens s d := (P.mem_routeTokens s d t).mpr hd
  obtain ⟨k, hk, hGet⟩ := List.mem_iff_getElem.mp hMem
  have hPos : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.pos P.routing s d t.val = k := by
    have hTok : P.routeToken s d k hk = t := hGet
    rw [← hTok]
    exact dispatchParams_pos_routeToken_eq P s d k hk
  rw [hPos]
  have hRow : P.rows d (P.startOffset s d + k) = some (s, t) := by
    rw [P.rows_at s d k hk]
    exact congrArg (fun x => some (s, x)) hGet
  rw [hExpertMem d (P.startOffset s d + k) s t hRow, hMoE.2 d (P.startOffset s d + k) s t hRow ()]
  rfl

private theorem foldl_putCell_numRanks (L : List (Addr × MemCell)) (σ : DistState) :
    (L.foldl (fun acc (pv : Addr × MemCell) => canonicalCellWrites.put acc pv.1 pv.2) σ).numRanks =
      σ.numRanks := by
  induction L generalizing σ with
  | nil => rfl
  | cons _ tl ih => exact ih _

private theorem fire_canonical_numRanks {P : Type} {l : Launch P}
    (hcells : l.cells = canonicalCellWrites) {s : Machine} {x : Emission}
    {mem : DistState} {pend : List Outstanding} {v : Option MemCell}
    (hf : Fire l s x mem pend v) :
    mem.numRanks = s.mem.numRanks := by
  cases hf with
  | load => rfl
  | store => rw [hcells]; rfl
  | update => rw [hcells]; rfl
  | fence => rfl
  | wait => rfl
  | bump _ b _ _ =>
    rw [hcells]
    cases b with
    | mk bc _ _ _ =>
      cases bc with
      | word _ => rfl
      | phase _ _ => rfl
      | rendezvous _ => rfl
      | delivered _ => rfl
  | discardAdd => rw [hcells]; rfl
  | initiate => rfl

private theorem fireGroup_canonical_numRanks {P : Type} {l : Launch P}
    (hcells : l.cells = canonicalCellWrites) {a : Agent} {s : Machine} {xs : List Emission}
    {final : Machine} {vs : List (Option MemCell)}
    (hfg : FireGroup l a s xs final vs) :
    final.mem.numRanks = s.mem.numRanks := by
  induction hfg with
  | nil => rfl
  | cons _ _ _ hf _ ih => exact ih.trans (fire_canonical_numRanks hcells hf)

/-- UNSIGNED. Every S4 `Run` of `ringLaunch S v` (covering both K25 and K26) preserves
`mem.numRanks`. -/
theorem ringLaunch_run_numRanks (S : RingSchema) (v : RingVariant) (σ : DistState)
    {sched : Schedule} {f : Config RingPC}
    (run : Run (ringLaunch S v) ((ringLaunch S v).initial σ) sched f) :
    f.mem.numRanks = σ.numRanks := by
  have hgo : ∀ {s u : Config RingPC} {cs : Schedule},
      Run (ringLaunch S v) s cs u → u.mem.numRanks = s.mem.numRanks := by
    intro s u cs r
    induction r with
    | nil _ => rfl
    | @cons s t u ch cs mv _ ih =>
      refine ih.trans ?_
      cases mv with
      | segment _ hcode _ _ hsucc =>
        rw [hcode] at hsucc
        simp only [ringLaunch, VeriTile.Bench.TileScaleDeepEPV1.Parametric.ringProgram,
          Option.some.injEq] at hsucc
        rw [hsucc]
      | fire _ _ hfg =>
        exact fireGroup_canonical_numRanks rfl hfg
      | @deliver pre post o b old _ _ _ _ _ _ _ =>
        cases b with
        | mk bc _ _ _ =>
          cases bc with
          | word _ => exact foldl_putCell_numRanks _ s.mem
          | phase _ _ => exact foldl_putCell_numRanks _ s.mem
          | rendezvous _ => exact foldl_putCell_numRanks _ s.mem
          | delivered _ => exact foldl_putCell_numRanks _ s.mem
  exact hgo run

/-- UNSIGNED. Inter-stage S4 bridge connecting K25/K26 + rank-local expert `E` (`σ_disp`) +
repaired K27's S4 final state (`σ_k27`) into `#2670`'s S4 K28 start state `σ_k28`:
- `headEq`, `tailEq`, `sendHeadEq`: `σ_k28` inherits K27's `channel_head_idx`, `channel_tail_idx`,
  and `send_head` cells directly from `σ_k27` (discharging `AfterNotifyS4`);
- `expertXEq`: rank `d`'s S4 `"x"` input buffer at `row` holds
  `MemCell.real (evalLocalExperts P E σ_disp d row)` (discharging `RowLayoutS4`; the expert stage
  is modelled as the pure function `evalLocalExperts` rather than an S4 kernel launch);
- `k28Start`: `StartS4 P.numRanks σ_k28` (K28's own CTA-shared zeroing of
  `shared_channel_tail_idx` and `warp_channel_head_idx` at `DC:230–237`). -/
structure CombineStageS4Bridge (P : DispatchParams)
    (E : Fin P.numExperts → ℝ → ℝ) (σ_disp σ_k27 σ_k28 : DistState) : Prop where
  headEq : ∀ s d : Fin P.numRanks,
    σ_k28.cell (channelHead s.val d.val) = σ_k27.cell (channelHead s.val d.val)
  tailEq : ∀ s d : Fin P.numRanks,
    σ_k28.cell (channelTail s.val d.val) = σ_k27.cell (channelTail s.val d.val)
  sendHeadEq : ∀ (s : Fin P.numRanks) (t : Fin P.numTokens) (d : Fin P.numRanks),
    σ_k28.cell (ParametricS4.sendHeadAddr P.numRanks s.val t.val d.val) =
      σ_k27.cell (ParametricS4.sendHeadAddr P.numRanks s.val t.val d.val)
  expertXEq : ∀ (d : Fin P.numRanks) (row : Nat),
    σ_k28.cell (xAddr d.val row) = MemCell.real (evalLocalExperts P E σ_disp d row)
  k28Start : StartS4 P.numRanks σ_k28

/-- UNSIGNED. Canonical S4 K28 start state constructed from `σ_k27` by writing each rank `d`'s
`evalLocalExperts P E σ_disp d row` into `xAddr d row` and zeroing CTA-shared
`shared_channel_tail_idx` / `warp_channel_head_idx`, leaving `channel_head_idx`,
`channel_tail_idx`, and `send_head` untouched from `σ_k27`. Proves `CombineStageS4Bridge` is always
non-empty. -/
noncomputable def mkCombineS4StartState (P : DispatchParams)
    (E : Fin P.numExperts → ℝ → ℝ) (σ_disp σ_k27 : DistState) : DistState where
  numRanks := σ_k27.numRanks
  cell p :=
    if p.region.name = "x" then
      match p.space with
      | .global d =>
        if hd : d < P.numRanks then MemCell.real (evalLocalExperts P E σ_disp ⟨d, hd⟩ p.offset)
        else σ_k27.cell p
      | _ => σ_k27.cell p
    else if p.region.name = "shared_channel_tail_idx" ∨ p.region.name = "warp_channel_head_idx" then
      .of .nat 0
    else σ_k27.cell p
  context := σ_k27.context

/-- UNSIGNED. `mkCombineS4StartState` satisfies `CombineStageS4Bridge` for every `P`, `E`, `σ_disp`,
and `σ_k27`. -/
theorem mkCombineS4StartState_satisfies_bridge (P : DispatchParams)
    (E : Fin P.numExperts → ℝ → ℝ) (σ_disp σ_k27 : DistState) :
    CombineStageS4Bridge P E σ_disp σ_k27 (mkCombineS4StartState P E σ_disp σ_k27) where
  headEq s d := by simp [mkCombineS4StartState, channelHead]
  tailEq s d := by simp [mkCombineS4StartState, channelTail]
  sendHeadEq s t d := by simp [mkCombineS4StartState, ParametricS4.sendHeadAddr]
  expertXEq d row := by simp [mkCombineS4StartState, xAddr, d.isLt]
  k28Start := {
    sharedTail := fun s d => by simp [mkCombineS4StartState, sharedTail]
    warpHead := fun s d => by simp [mkCombineS4StartState, warpHead]
  }

/-! ## 3. Full End-to-End Repaired S4 Pipeline (`K23 → K25 → E → K27 → K28`) -/

/-- UNSIGNED (`#2600` Part 2).
**General per-token-expert end-to-end repaired DeepEP v1 S4 composition** (`K23 → K25 (payload +
send_head) → expert → K27 → S4 K28`), with all three Part 1 notify placeholder hypotheses
discharged by `#2640` and K28 composed through landed `#2670` (`parametricCombineS4Launch`).

**Explicit premises:**
- `P : DispatchParams`, `cap : Nat`, `hcap : 0 < cap`, per-token `expert`, initial S4 state
  `σ₀ : DistState` with `hnum : σ₀.numRanks = P.numRanks`;
- complete S4 runs `run23`/`comp23` (`repairedK23Launch`), `run25`/`comp25`
  (`parametricDispatchLaunch`), `run25sh`/`comp25sh` (`k25SendHeadLaunch`), `run27`/`comp27`
  (`repairedK27Launch`);
- K28 start state `σ_k28 : DistState` inheriting `channel_head_idx`/`channel_tail_idx`/`send_head`
  from `f27.mem` (`hHead`, `hTail`, `hSendHead`), holding `expert` outputs at `xAddr` (`hExpertMem`),
  and satisfying `StartS4 P.numRanks σ_k28` (`hStart`, `DC:230–237`);
- complete S4 run `run28`/`comp28` of `#2670`'s `parametricCombineS4Launch` from `σ_k28` (under
  `#2670`'s narrower coordinator schedule, `ParametricS4.lean:69–78`).

K22 is outside this chain (boundary; see `#2680`). K25 uses the fixed single-channel `#2613`
geometry (`#2671` multi-channel/chunked contracts are outside this chain). -/
theorem deepep_end_to_end_repaired_general
    (P : DispatchParams) (cap : Nat) (hcap : 0 < cap)
    (expert : Fin P.numRanks → Fin P.numTokens → Fin P.numRanks → ℝ → ℝ)
    (σ₀ : DistState) (hnum : σ₀.numRanks = P.numRanks)
    {sched23 : Schedule} {f23 : Config K23PC}
    (run23 : Run (repairedK23Launch P.numRanks P.numTokens P.routing repairedNotifyVariant)
      ((repairedK23Launch P.numRanks P.numTokens P.routing repairedNotifyVariant).initial σ₀)
      sched23 f23)
    (comp23 : Complete f23)
    {sched25 : Schedule} {f25 : Config RingPC}
    (run25 : Run (parametricDispatchLaunch P repairedRingVariant)
      ((parametricDispatchLaunch P repairedRingVariant).initial f23.mem) sched25 f25)
    (comp25 : Complete f25)
    {sched25sh : Schedule} {f25sh : Config K25SendHeadPC}
    (run25sh : Run (k25SendHeadLaunch P.numRanks P.numTokens P.routing)
      ((k25SendHeadLaunch P.numRanks P.numTokens P.routing).initial f25.mem) sched25sh f25sh)
    (comp25sh : Complete f25sh)
    {sched27 : Schedule} {f27 : Config K27PC}
    (run27 : Run (repairedK27Launch P.numRanks P.numTokens repairedK27Variant)
      ((repairedK27Launch P.numRanks P.numTokens repairedK27Variant).initial f25sh.mem) sched27 f27)
    (comp27 : Complete f27)
    (σ_k28 : DistState)
    (hHead : ∀ s d : Fin P.numRanks,
      σ_k28.cell (channelHead s.val d.val) = f27.mem.cell (channelHead s.val d.val))
    (hTail : ∀ s d : Fin P.numRanks,
      σ_k28.cell (channelTail s.val d.val) = f27.mem.cell (channelTail s.val d.val))
    (hSendHead : ∀ (s : Fin P.numRanks) (t : Fin P.numTokens) (d : Fin P.numRanks),
      σ_k28.cell (ParametricS4.sendHeadAddr P.numRanks s.val t.val d.val) =
        f27.mem.cell (ParametricS4.sendHeadAddr P.numRanks s.val t.val d.val))
    (hExpertMem : ∀ (d : Fin P.numRanks) (row : Nat) (s : Fin P.numRanks) (t : Fin P.numTokens),
      P.rows d row = some (s, t) →
        σ_k28.cell (xAddr d.val row) =
          MemCell.real (expert s t d (recvXOfState P.numRanks f25.mem d (row, ()))))
    (hStart : StartS4 P.numRanks σ_k28)
    {sched28 : Schedule} {f28 : Config S4PC}
    (run28 : Run (parametricCombineS4Launch P.numRanks P.numTokens cap hcap P.routing
        (fun d s => P.startOffset s d))
      ((parametricCombineS4Launch P.numRanks P.numTokens cap hcap P.routing
        (fun d s => P.startOffset s d)).initial σ_k28) sched28 f28)
    (comp28 : Complete f28) :
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.AfterNotifyDispatchState P f23.mem ∧
    K25DispatchPost P f23.mem f25 ∧
    PostDispatchSendHeadState P.numRanks P.numTokens P.routing f25sh.mem ∧
    AfterNotifyCombineState P.numRanks P.numTokens P.routing f27.mem ∧
    AfterNotifyS4 P.numRanks P.numTokens P.routing σ_k28 ∧
    Safe (parametricCombineS4Launch P.numRanks P.numTokens cap hcap P.routing
      (fun d s => P.startOffset s d)) σ_k28 ∧
    ¬ DataRace (parametricCombineS4Launch P.numRanks P.numTokens cap hcap P.routing
      (fun d s => P.startOffset s d)) f28.history ∧
    ¬ Fault (parametricCombineS4Launch P.numRanks P.numTokens cap hcap P.routing
      (fun d s => P.startOffset s d)) f28 ∧
    (∀ s d : Fin P.numRanks,
      ParametricS4.readNatCell (f28.mem.cell (channelTail s.val d.val)) =
        VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.count P.routing s d) ∧
    (∀ order : Fin P.numRanks → Fin P.numTokens → ReduceOrder (Fin P.numRanks),
      (∀ s t, (order s t).CoversOn (P.routing.dest s t)) →
      ∀ s t,
        combineOfS4State P.numRanks P.numTokens f28.mem s (t, ()) =
          moeCombine order (fun s' d i => expert s' i.1 d (P.payload s' i.1)) s (t, ()) ∧
        combineOfS4State P.numRanks P.numTokens f28.mem s (t, ()) =
          ∑ d ∈ P.routing.dest s t, expert s t d (P.payload s t)) := by
  -- 1. Repaired K23 discharges `#2613`'s `AfterNotifyDispatchState P f23.mem`
  have hAfter23 : VeriTile.Bench.TileScaleDeepEPV1.Parametric.AfterNotifyDispatchState P f23.mem :=
    (repairedK23_discharges_parametricDispatch P σ₀ hnum).2 sched23 f23 run23 comp23
  -- 2. Repaired K25 establishes `K25DispatchPost` (including frozen `MoEDispatch`) & preserves `numRanks`
  have hK25Post : K25DispatchPost P f23.mem f25 :=
    (VeriTile.Bench.TileScaleDeepEPV1.Parametric.parametricDispatch_implementsAll P f23.mem hAfter23).2
      sched25 f25 run25 comp25
  have hnum25 : f25.mem.numRanks = P.numRanks :=
    (ringLaunch_run_numRanks _ repairedRingVariant f23.mem run25).trans hAfter23.numRanksEq
  -- 3. K25 `send_head` pass establishes `PostDispatchSendHeadState` (no `InitSendHeadNeg` premise)
  have hPostSH : PostDispatchSendHeadState P.numRanks P.numTokens P.routing f25sh.mem :=
    ((k25SendHead_implementsAll P.numRanks P.numTokens P.routing f25.mem hnum25).2
      sched25sh f25sh run25sh comp25sh).1
  -- 4. Repaired K27 discharges `AfterNotifyCombineState` & `#2670`'s `AfterNotifyS4`
  have hK27End :=
    (repairedK27_implementsAll P.numRanks P.numTokens P.routing f25sh.mem hPostSH).2
      sched27 f27 run27 comp27
  have hAfterS4 : AfterNotifyS4 P.numRanks P.numTokens P.routing σ_k28 :=
    afterNotifyCombineState_to_s4 hK27End.1 hHead hTail hSendHead
  -- 5. Expert-transformed `recv_x` in `σ_k28` satisfies `#2670`'s `RowLayoutS4`
  have hLayoutS4 := dispatch_with_expert_satisfies_rowLayoutS4 P
    (recvXOfState P.numRanks f25.mem) expert hK25Post.1 σ_k28 hExpertMem
  -- 6. Repaired S4 K28 (`#2670`) establishes `Safe`, `¬ DataRace`, `¬ Fault`, drain, & MoE output
  have hK28Impl := parametricCombineS4_implementsAll P.numRanks P.numTokens cap hcap P.routing
    (fun d s => P.startOffset s d) (fun s' d i => expert s' i.1 d (P.payload s' i.1)) σ_k28
    hAfterS4 hLayoutS4 hStart
  have hK28Safe := hK28Impl.1
  have hK28Post := hK28Impl.2 sched28 f28 run28 comp28
  refine ⟨hAfter23, hK25Post, hPostSH, hK27End.1, hAfterS4, hK28Safe,
    hK28Safe.2.1 sched28 f28 run28, hK28Safe.2.2 sched28 f28 run28, hK28Post.2,
    fun order hcov s t => ?_⟩
  have hEq := hK28Post.1 order hcov s t
  refine ⟨hEq, hEq.trans ?_⟩
  exact ReduceOrder.eval_eq_sum_of_coversOn (fun d => expert s t d (P.payload s t)) (hcov s t)

/-- UNSIGNED (`#2600` Part 2 — HEADLINE FULL S4 PIPELINE THEOREM).
**Full end-to-end repaired DeepEP v1 S4 composition (`K23 → K25 → E → K27 → S4 K28`):**
Composes repaired K23, repaired K25 (payload + `send_head`), rank-local expert evaluation
`evalLocalExperts P E`, repaired K27, and `#2670`'s repaired S4 K28 (`parametricCombineS4Launch`)
for ANY symbolic `P : DispatchParams`, ANY `cap > 0`, ANY per-expert transform
`E : Fin P.numExperts → ℝ → ℝ`, and EVERY complete S4 schedule of every stage (under `#2670`'s
narrower K28 coordinator schedule, `ParametricS4.lean:69–78`).

**Explicit premises:**
- `hcap : 0 < cap`, `hnum : σ₀.numRanks = P.numRanks`,
- stage `Run`/`Complete` hypotheses for K23, K25, K25 `send_head`, K27, and S4 K28,
- `hBridge : CombineStageS4Bridge P E f25sh.mem f27.mem σ_k28` on a K28 start state `σ_k28`
  (inheriting `channel_head_idx`/`channel_tail_idx`/`send_head` from `f27.mem`, placing
  `evalLocalExperts P E f25sh.mem` at `xAddr`, and carrying `StartS4 P.numRanks σ_k28` for
  `DC:230–237`; proved inhabited by `mkCombineS4StartState_satisfies_bridge`),
- and `P.numRanks ∣ P.numExperts` for the `topkExpertEval` global sum corollary.

K22 is outside this chain (boundary; see `#2680`). K25/K28 use the fixed single-channel
`#2613`/`#2670` geometry (`#2671` multi-channel/chunked contracts are outside this chain). -/
theorem deepep_end_to_end_repaired
    (P : DispatchParams) (cap : Nat) (hcap : 0 < cap)
    (E : Fin P.numExperts → ℝ → ℝ)
    (σ₀ : DistState) (hnum : σ₀.numRanks = P.numRanks)
    {sched23 : Schedule} {f23 : Config K23PC}
    (run23 : Run (repairedK23Launch P.numRanks P.numTokens P.routing repairedNotifyVariant)
      ((repairedK23Launch P.numRanks P.numTokens P.routing repairedNotifyVariant).initial σ₀)
      sched23 f23)
    (comp23 : Complete f23)
    {sched25 : Schedule} {f25 : Config RingPC}
    (run25 : Run (parametricDispatchLaunch P repairedRingVariant)
      ((parametricDispatchLaunch P repairedRingVariant).initial f23.mem) sched25 f25)
    (comp25 : Complete f25)
    {sched25sh : Schedule} {f25sh : Config K25SendHeadPC}
    (run25sh : Run (k25SendHeadLaunch P.numRanks P.numTokens P.routing)
      ((k25SendHeadLaunch P.numRanks P.numTokens P.routing).initial f25.mem) sched25sh f25sh)
    (comp25sh : Complete f25sh)
    {sched27 : Schedule} {f27 : Config K27PC}
    (run27 : Run (repairedK27Launch P.numRanks P.numTokens repairedK27Variant)
      ((repairedK27Launch P.numRanks P.numTokens repairedK27Variant).initial f25sh.mem) sched27 f27)
    (comp27 : Complete f27)
    (σ_k28 : DistState)
    (hBridge : CombineStageS4Bridge P E f25sh.mem f27.mem σ_k28)
    {sched28 : Schedule} {f28 : Config S4PC}
    (run28 : Run (parametricCombineS4Launch P.numRanks P.numTokens cap hcap P.routing
        (fun d s => P.startOffset s d))
      ((parametricCombineS4Launch P.numRanks P.numTokens cap hcap P.routing
        (fun d s => P.startOffset s d)).initial σ_k28) sched28 f28)
    (comp28 : Complete f28) :
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.AfterNotifyDispatchState P f23.mem ∧
    K25DispatchPost P f23.mem f25 ∧
    PostDispatchSendHeadState P.numRanks P.numTokens P.routing f25sh.mem ∧
    AfterNotifyCombineState P.numRanks P.numTokens P.routing f27.mem ∧
    AfterNotifyS4 P.numRanks P.numTokens P.routing σ_k28 ∧
    Safe (parametricCombineS4Launch P.numRanks P.numTokens cap hcap P.routing
      (fun d s => P.startOffset s d)) σ_k28 ∧
    ¬ DataRace (parametricCombineS4Launch P.numRanks P.numTokens cap hcap P.routing
      (fun d s => P.startOffset s d)) f28.history ∧
    ¬ Fault (parametricCombineS4Launch P.numRanks P.numTokens cap hcap P.routing
      (fun d s => P.startOffset s d)) f28 ∧
    (∀ s d : Fin P.numRanks,
      ParametricS4.readNatCell (f28.mem.cell (channelTail s.val d.val)) =
        VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.count P.routing s d) ∧
    (∀ order : Fin P.numRanks → Fin P.numTokens → ReduceOrder (Fin P.numRanks),
      (∀ s t, (order s t).CoversOn (P.routing.dest s t)) →
      ∀ s t,
        combineOfS4State P.numRanks P.numTokens f28.mem s (t, ()) =
          moeCombine order
            (fun s' d i => rankExpertContribution P E s' i.1 d (P.payload s' i.1)) s (t, ()) ∧
        combineOfS4State P.numRanks P.numTokens f28.mem s (t, ()) =
          ∑ d ∈ P.routing.dest s t, rankExpertContribution P E s t d (P.payload s t) ∧
        (P.numRanks ∣ P.numExperts →
          combineOfS4State P.numRanks P.numTokens f28.mem s (t, ()) =
            topkExpertEval P E s t (P.payload s t))) := by
  have hAfter23 : VeriTile.Bench.TileScaleDeepEPV1.Parametric.AfterNotifyDispatchState P f23.mem :=
    (repairedK23_discharges_parametricDispatch P σ₀ hnum).2 sched23 f23 run23 comp23
  have hK25Post : K25DispatchPost P f23.mem f25 :=
    (VeriTile.Bench.TileScaleDeepEPV1.Parametric.parametricDispatch_implementsAll P f23.mem hAfter23).2
      sched25 f25 run25 comp25
  have hExpertMem : ∀ (d : Fin P.numRanks) (row : Nat) (s : Fin P.numRanks) (t : Fin P.numTokens),
      P.rows d row = some (s, t) →
        σ_k28.cell (xAddr d.val row) =
          MemCell.real (rankExpertContribution P E s t d (recvXOfState P.numRanks f25.mem d (row, ()))) := by
    intro d row s t hRow
    rw [hBridge.expertXEq d row,
        k25SendHead_preserves_evalLocalExperts P E f25.mem run25sh d row,
        evalLocalExperts_eq_rankExpertContribution_of_k25 P E f23.mem hK25Post d row s t hRow,
        hK25Post.1.2 d row s t hRow ()]
    rfl
  have hGen := deepep_end_to_end_repaired_general P cap hcap
    (rankExpertContribution P E) σ₀ hnum run23 comp23 run25 comp25 run25sh comp25sh
    run27 comp27 σ_k28 hBridge.headEq hBridge.tailEq hBridge.sendHeadEq hExpertMem
    hBridge.k28Start run28 comp28
  rcases hGen with ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10⟩
  refine ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, fun order hcov s t => ?_⟩
  obtain ⟨ha, hb⟩ := h10 order hcov s t
  exact ⟨ha, hb, fun hdiv => hb.trans (sum_rankExpertContribution_eq_topk_sum P hdiv E s t (P.payload s t))⟩

/-- UNSIGNED. Exact specialisation of `deepep_end_to_end_repaired` to the identity expert
`E := fun _ v => v`, recovering signed `#70`'s weighted sum
`∑ d ∈ P.routing.dest s t, P.routing.weight s t d * P.payload s t` on the S4 K28 output.
Explicit premises match `deepep_end_to_end_repaired` (`hcap`, `hnum`, stage `Run`/`Complete`,
`CombineStageS4Bridge`, and covering `order`). -/
theorem deepep_end_to_end_repaired_identity
    (P : DispatchParams) (cap : Nat) (hcap : 0 < cap)
    (σ₀ : DistState) (hnum : σ₀.numRanks = P.numRanks)
    {sched23 : Schedule} {f23 : Config K23PC}
    (run23 : Run (repairedK23Launch P.numRanks P.numTokens P.routing repairedNotifyVariant)
      ((repairedK23Launch P.numRanks P.numTokens P.routing repairedNotifyVariant).initial σ₀)
      sched23 f23)
    (comp23 : Complete f23)
    {sched25 : Schedule} {f25 : Config RingPC}
    (run25 : Run (parametricDispatchLaunch P repairedRingVariant)
      ((parametricDispatchLaunch P repairedRingVariant).initial f23.mem) sched25 f25)
    (comp25 : Complete f25)
    {sched25sh : Schedule} {f25sh : Config K25SendHeadPC}
    (run25sh : Run (k25SendHeadLaunch P.numRanks P.numTokens P.routing)
      ((k25SendHeadLaunch P.numRanks P.numTokens P.routing).initial f25.mem) sched25sh f25sh)
    (comp25sh : Complete f25sh)
    {sched27 : Schedule} {f27 : Config K27PC}
    (run27 : Run (repairedK27Launch P.numRanks P.numTokens repairedK27Variant)
      ((repairedK27Launch P.numRanks P.numTokens repairedK27Variant).initial f25sh.mem) sched27 f27)
    (comp27 : Complete f27)
    (σ_k28 : DistState)
    (hBridge : CombineStageS4Bridge P (fun _ v => v) f25sh.mem f27.mem σ_k28)
    {sched28 : Schedule} {f28 : Config S4PC}
    (run28 : Run (parametricCombineS4Launch P.numRanks P.numTokens cap hcap P.routing
        (fun d s => P.startOffset s d))
      ((parametricCombineS4Launch P.numRanks P.numTokens cap hcap P.routing
        (fun d s => P.startOffset s d)).initial σ_k28) sched28 f28)
    (comp28 : Complete f28)
    (order : Fin P.numRanks → Fin P.numTokens → ReduceOrder (Fin P.numRanks))
    (hcov : ∀ s t, (order s t).CoversOn (P.routing.dest s t))
    (s : Fin P.numRanks) (t : Fin P.numTokens) :
    combineOfS4State P.numRanks P.numTokens f28.mem s (t, ()) =
      moeCombine order (fun s' d i => P.routing.weight s' i.1 d * P.payload s' i.1) s (t, ()) ∧
    combineOfS4State P.numRanks P.numTokens f28.mem s (t, ()) =
      ∑ d ∈ P.routing.dest s t, P.routing.weight s t d * P.payload s t := by
  have h := deepep_end_to_end_repaired P cap hcap (fun _ v => v) σ₀ hnum
    run23 comp23 run25 comp25 run25sh comp25sh run27 comp27 σ_k28 hBridge run28 comp28
  obtain ⟨h1, h2, -⟩ := h.2.2.2.2.2.2.2.2.2 order hcov s t
  have hfun : (fun s' d (i : Fin P.numTokens × Unit) =>
      rankExpertContribution P (fun _ v => v) s' i.1 d (P.payload s' i.1)) =
      (fun s' d i => P.routing.weight s' i.1 d * P.payload s' i.1) := by
    funext s' d i; exact rankExpertContribution_id P s' i.1 d (P.payload s' i.1)
  rw [hfun] at h1
  refine ⟨h1, h2.trans ?_⟩
  exact Finset.sum_congr rfl fun d _ => rankExpertContribution_id P s t d (P.payload s t)

/-- UNSIGNED. **Symbolic end-to-end S4 pipeline completeness (`#2600`):**
For ANY symbolic `P : DispatchParams`, ANY `cap > 0`, ANY per-expert transform
`E : Fin P.numExperts → ℝ → ℝ`, and ANY initial state `σ₀` with `σ₀.numRanks = P.numRanks`,
there EXIST race-free completing S4 runs of every stage (`K23 → K25 → K25 send_head → E → K27 →
S4 K28`, using `mkCombineS4StartState` as the K28 start state, with `¬ DataRace` on every stage
and `¬ Fault` on S4 K28) delivering the exact arbitrary-expert MoE output. -/
theorem deepep_end_to_end_repaired_completes
    (P : DispatchParams) (cap : Nat) (hcap : 0 < cap)
    (E : Fin P.numExperts → ℝ → ℝ)
    (σ₀ : DistState) (hnum : σ₀.numRanks = P.numRanks) :
    ∃ (sched23 : Schedule) (f23 : Config K23PC)
      (sched25 : Schedule) (f25 : Config RingPC)
      (sched25sh : Schedule) (f25sh : Config K25SendHeadPC)
      (sched27 : Schedule) (f27 : Config K27PC)
      (sched28 : Schedule) (f28 : Config S4PC),
      Run (repairedK23Launch P.numRanks P.numTokens P.routing repairedNotifyVariant)
        ((repairedK23Launch P.numRanks P.numTokens P.routing repairedNotifyVariant).initial σ₀)
        sched23 f23 ∧
      Complete f23 ∧
      ¬ DataRace (repairedK23Launch P.numRanks P.numTokens P.routing repairedNotifyVariant) f23.history ∧
      Run (parametricDispatchLaunch P repairedRingVariant)
        ((parametricDispatchLaunch P repairedRingVariant).initial f23.mem) sched25 f25 ∧
      Complete f25 ∧
      ¬ DataRace (parametricDispatchLaunch P repairedRingVariant) f25.history ∧
      Run (k25SendHeadLaunch P.numRanks P.numTokens P.routing)
        ((k25SendHeadLaunch P.numRanks P.numTokens P.routing).initial f25.mem) sched25sh f25sh ∧
      Complete f25sh ∧
      ¬ DataRace (k25SendHeadLaunch P.numRanks P.numTokens P.routing) f25sh.history ∧
      Run (repairedK27Launch P.numRanks P.numTokens repairedK27Variant)
        ((repairedK27Launch P.numRanks P.numTokens repairedK27Variant).initial f25sh.mem) sched27 f27 ∧
      Complete f27 ∧
      ¬ DataRace (repairedK27Launch P.numRanks P.numTokens repairedK27Variant) f27.history ∧
      Run (parametricCombineS4Launch P.numRanks P.numTokens cap hcap P.routing
          (fun d s => P.startOffset s d))
        ((parametricCombineS4Launch P.numRanks P.numTokens cap hcap P.routing
          (fun d s => P.startOffset s d)).initial
          (mkCombineS4StartState P E f25sh.mem f27.mem)) sched28 f28 ∧
      Complete f28 ∧
      ¬ DataRace (parametricCombineS4Launch P.numRanks P.numTokens cap hcap P.routing
          (fun d s => P.startOffset s d)) f28.history ∧
      ¬ Fault (parametricCombineS4Launch P.numRanks P.numTokens cap hcap P.routing
          (fun d s => P.startOffset s d)) f28 ∧
      (∀ s t,
        combineOfS4State P.numRanks P.numTokens f28.mem s (t, ()) =
          ∑ d ∈ P.routing.dest s t, rankExpertContribution P E s t d (P.payload s t) ∧
        (P.numRanks ∣ P.numExperts →
          combineOfS4State P.numRanks P.numTokens f28.mem s (t, ()) =
            topkExpertEval P E s t (P.payload s t))) := by
  obtain ⟨sched23, f23, run23, comp23, hdrf23⟩ :=
    repairedK23_completes P.numRanks P.numTokens P.routing σ₀
  have hAfter23 : VeriTile.Bench.TileScaleDeepEPV1.Parametric.AfterNotifyDispatchState P f23.mem :=
    (repairedK23_discharges_parametricDispatch P σ₀ hnum).2 sched23 f23 run23 comp23
  obtain ⟨sched25, f25, run25, comp25, hdrf25⟩ :=
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.parametricDispatch_completes P f23.mem hAfter23
  have hK25Post : K25DispatchPost P f23.mem f25 :=
    (VeriTile.Bench.TileScaleDeepEPV1.Parametric.parametricDispatch_implementsAll P f23.mem hAfter23).2
      sched25 f25 run25 comp25
  have hnum25 : f25.mem.numRanks = P.numRanks :=
    (ringLaunch_run_numRanks _ repairedRingVariant f23.mem run25).trans hAfter23.numRanksEq
  obtain ⟨sched25sh, f25sh, run25sh, comp25sh, hdrf25sh⟩ :=
    k25SendHead_completes P.numRanks P.numTokens P.routing f25.mem
  have hPostSH : PostDispatchSendHeadState P.numRanks P.numTokens P.routing f25sh.mem :=
    ((k25SendHead_implementsAll P.numRanks P.numTokens P.routing f25.mem hnum25).2
      sched25sh f25sh run25sh comp25sh).1
  obtain ⟨sched27, f27, run27, comp27, hdrf27⟩ :=
    repairedK27_completes P.numRanks P.numTokens f25sh.mem
  have hK27End :=
    (repairedK27_implementsAll P.numRanks P.numTokens P.routing f25sh.mem hPostSH).2
      sched27 f27 run27 comp27
  let σ_k28 := mkCombineS4StartState P E f25sh.mem f27.mem
  have hBridge := mkCombineS4StartState_satisfies_bridge P E f25sh.mem f27.mem
  have hAfterS4 : AfterNotifyS4 P.numRanks P.numTokens P.routing σ_k28 :=
    afterNotifyCombineState_to_s4 hK27End.1 hBridge.headEq hBridge.tailEq hBridge.sendHeadEq
  have hLayoutS4 : RowLayoutS4 P.numRanks P.numTokens P.routing
      (fun d s => P.startOffset s d)
      (fun s d i => rankExpertContribution P E s i.1 d (P.payload s i.1)) σ_k28 := by
    refine dispatch_with_expert_satisfies_rowLayoutS4 P (recvXOfState P.numRanks f25.mem)
      (rankExpertContribution P E) hK25Post.1 σ_k28 fun d row s t hRow => ?_
    rw [hBridge.expertXEq d row,
        k25SendHead_preserves_evalLocalExperts P E f25.mem run25sh d row,
        evalLocalExperts_eq_rankExpertContribution_of_k25 P E f23.mem hK25Post d row s t hRow,
        hK25Post.1.2 d row s t hRow ()]
    rfl
  obtain ⟨sched28, f28, run28, comp28, hdrf28⟩ :=
    parametricCombineS4_completes P.numRanks P.numTokens cap hcap P.routing
      (fun d s => P.startOffset s d)
      (fun s' d i => rankExpertContribution P E s' i.1 d (P.payload s' i.1)) σ_k28
      hAfterS4 hLayoutS4 hBridge.k28Start
  have hE2E := deepep_end_to_end_repaired P cap hcap E σ₀ hnum
    run23 comp23 run25 comp25 run25sh comp25sh run27 comp27 σ_k28 hBridge run28 comp28
  have hnf28 := hE2E.2.2.2.2.2.2.2.1
  refine ⟨sched23, f23, sched25, f25, sched25sh, f25sh, sched27, f27, sched28, f28,
    run23, comp23, hdrf23, run25, comp25, hdrf25, run25sh, comp25sh, hdrf25sh,
    run27, comp27, hdrf27, run28, comp28, hdrf28, hnf28, fun s t => ?_⟩
  let ord : Fin P.numRanks → Fin P.numTokens → ReduceOrder (Fin P.numRanks) :=
    fun s' t' => ReduceOrder.ofList (P.routing.dest s' t').toList
  have hcov : ∀ s' t', (ord s' t').CoversOn (P.routing.dest s' t') := by
    intro s' t'
    constructor
    · simp only [ord, ReduceOrder.leaves_ofList]
      exact Finset.nodup_toList _
    · intro d
      simp only [ord, ReduceOrder.leaves_ofList, Finset.mem_toList]
  obtain ⟨-, hsum, htopk⟩ := hE2E.2.2.2.2.2.2.2.2.2 ord hcov s t
  exact ⟨hsum, htopk⟩

/-! ## 4. Cached End-to-End Repaired S4 Pipeline (`K25 post → K24 → K26 → E → K27 → S4 K28`) -/

/-- UNSIGNED (`#2600` Part 2).
**General per-token-expert cached end-to-end repaired S4 composition** (`K25 post → K24 →
K26 (payload + send_head) → expert → K27 → S4 K28`), with notify contracts discharged by `#2640`
and K28 composed through landed `#2670` (`parametricCombineS4Launch`).

**Explicit premises:**
- Starts from `hK25 : K25DispatchPost P σ_k25 f25` and `hnum25 : f25.mem.numRanks = P.numRanks`,
  which is the state **right after K25** (NOT after a full first iteration
  `K25 send_head → K27 → K28`; survival of cached `recv_topk_idx`, `recv_topk_weights`, and
  `rank_prefix_matrix` across those stages is not proved here);
- `newPayload`, `cap > 0`, per-token `expert`, complete S4 runs of repaired K24, repaired K26,
  K26 `send_head`, repaired K27, and S4 K28 (`parametricCombineS4Launch`, under `#2670`'s narrower
  coordinator schedule `ParametricS4.lean:69–78`);
- K28 start state `σ_k28 : DistState` satisfying `hHead`/`hTail`/`hSendHead` from `f27.mem`,
  `hExpertMem` at `xAddr`, and `hStart : StartS4`. -/
theorem deepep_cached_end_to_end_repaired_general
    (P : DispatchParams) (σ_k25 : DistState)
    (newPayload : Fin P.numRanks → Fin P.numTokens → ℝ)
    (cap : Nat) (hcap : 0 < cap)
    (expert : Fin P.numRanks → Fin P.numTokens → Fin P.numRanks → ℝ → ℝ)
    {f25 : Config RingPC}
    (hK25 : K25DispatchPost P σ_k25 f25)
    (hnum25 : f25.mem.numRanks = P.numRanks)
    {sched24 : Schedule} {f24 : Config K24PC}
    (run24 : Run (repairedK24Launch P.numRanks repairedNotifyVariant)
      ((repairedK24Launch P.numRanks repairedNotifyVariant).initial f25.mem) sched24 f24)
    (comp24 : Complete f24)
    {sched26 : Schedule} {f26 : Config RingPC}
    (run26 : Run (parametricCachedDispatchLaunch (P.withPayload newPayload) repairedRingVariant)
      ((parametricCachedDispatchLaunch (P.withPayload newPayload) repairedRingVariant).initial f24.mem)
      sched26 f26)
    (comp26 : Complete f26)
    {sched26sh : Schedule} {f26sh : Config K25SendHeadPC}
    (run26sh : Run (k25SendHeadLaunch (P.withPayload newPayload).numRanks
        (P.withPayload newPayload).numTokens (P.withPayload newPayload).routing)
      ((k25SendHeadLaunch (P.withPayload newPayload).numRanks
        (P.withPayload newPayload).numTokens (P.withPayload newPayload).routing).initial f26.mem)
      sched26sh f26sh)
    (comp26sh : Complete f26sh)
    {sched27 : Schedule} {f27 : Config K27PC}
    (run27 : Run (repairedK27Launch (P.withPayload newPayload).numRanks
        (P.withPayload newPayload).numTokens repairedK27Variant)
      ((repairedK27Launch (P.withPayload newPayload).numRanks
        (P.withPayload newPayload).numTokens repairedK27Variant).initial f26sh.mem) sched27 f27)
    (comp27 : Complete f27)
    (σ_k28 : DistState)
    (hHead : ∀ s d : Fin (P.withPayload newPayload).numRanks,
      σ_k28.cell (channelHead s.val d.val) = f27.mem.cell (channelHead s.val d.val))
    (hTail : ∀ s d : Fin (P.withPayload newPayload).numRanks,
      σ_k28.cell (channelTail s.val d.val) = f27.mem.cell (channelTail s.val d.val))
    (hSendHead : ∀ (s : Fin (P.withPayload newPayload).numRanks)
        (t : Fin (P.withPayload newPayload).numTokens) (d : Fin (P.withPayload newPayload).numRanks),
      σ_k28.cell (ParametricS4.sendHeadAddr (P.withPayload newPayload).numRanks s.val t.val d.val) =
        f27.mem.cell (ParametricS4.sendHeadAddr (P.withPayload newPayload).numRanks s.val t.val d.val))
    (hExpertMem : ∀ (d : Fin (P.withPayload newPayload).numRanks) (row : Nat)
      (s : Fin (P.withPayload newPayload).numRanks) (t : Fin (P.withPayload newPayload).numTokens),
      (P.withPayload newPayload).rows d row = some (s, t) →
        σ_k28.cell (xAddr d.val row) =
          MemCell.real (expert s t d (recvXOfState (P.withPayload newPayload).numRanks f26.mem d (row, ()))))
    (hStart : StartS4 (P.withPayload newPayload).numRanks σ_k28)
    {sched28 : Schedule} {f28 : Config S4PC}
    (run28 : Run (parametricCombineS4Launch (P.withPayload newPayload).numRanks
        (P.withPayload newPayload).numTokens cap hcap (P.withPayload newPayload).routing
        (fun d s => (P.withPayload newPayload).startOffset s d))
      ((parametricCombineS4Launch (P.withPayload newPayload).numRanks
        (P.withPayload newPayload).numTokens cap hcap (P.withPayload newPayload).routing
        (fun d s => (P.withPayload newPayload).startOffset s d)).initial σ_k28) sched28 f28)
    (comp28 : Complete f28) :
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.AfterNotifyCachedDispatchState
      (P.withPayload newPayload) f24.mem ∧
    K26CachedDispatchPost (P.withPayload newPayload) f24.mem f26 ∧
    PostDispatchSendHeadState (P.withPayload newPayload).numRanks
      (P.withPayload newPayload).numTokens (P.withPayload newPayload).routing f26sh.mem ∧
    AfterNotifyCombineState (P.withPayload newPayload).numRanks
      (P.withPayload newPayload).numTokens (P.withPayload newPayload).routing f27.mem ∧
    AfterNotifyS4 (P.withPayload newPayload).numRanks
      (P.withPayload newPayload).numTokens (P.withPayload newPayload).routing σ_k28 ∧
    Safe (parametricCombineS4Launch (P.withPayload newPayload).numRanks
      (P.withPayload newPayload).numTokens cap hcap (P.withPayload newPayload).routing
      (fun d s => (P.withPayload newPayload).startOffset s d)) σ_k28 ∧
    ¬ DataRace (parametricCombineS4Launch (P.withPayload newPayload).numRanks
      (P.withPayload newPayload).numTokens cap hcap (P.withPayload newPayload).routing
      (fun d s => (P.withPayload newPayload).startOffset s d)) f28.history ∧
    ¬ Fault (parametricCombineS4Launch (P.withPayload newPayload).numRanks
      (P.withPayload newPayload).numTokens cap hcap (P.withPayload newPayload).routing
      (fun d s => (P.withPayload newPayload).startOffset s d)) f28 ∧
    (∀ s d : Fin (P.withPayload newPayload).numRanks,
      ParametricS4.readNatCell (f28.mem.cell (channelTail s.val d.val)) =
        VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.count
          (P.withPayload newPayload).routing s d) ∧
    (∀ order : Fin P.numRanks → Fin P.numTokens → ReduceOrder (Fin P.numRanks),
      (∀ s t, (order s t).CoversOn ((P.withPayload newPayload).routing.dest s t)) →
      ∀ s t,
        combineOfS4State (P.withPayload newPayload).numRanks (P.withPayload newPayload).numTokens
          f28.mem s (t, ()) =
          moeCombine order (fun s' d i => expert s' i.1 d (newPayload s' i.1)) s (t, ()) ∧
        combineOfS4State (P.withPayload newPayload).numRanks (P.withPayload newPayload).numTokens
          f28.mem s (t, ()) =
          ∑ d ∈ (P.withPayload newPayload).routing.dest s t, expert s t d (newPayload s t)) := by
  let P' := P.withPayload newPayload
  -- 1. Repaired K24 discharges `AfterNotifyCachedDispatchState P' f24.mem`
  have hAfter24 : VeriTile.Bench.TileScaleDeepEPV1.Parametric.AfterNotifyCachedDispatchState P' f24.mem :=
    (k25_then_repairedK24_discharges_parametricCachedDispatch P σ_k25 newPayload hK25 hnum25).2
      sched24 f24 run24 comp24
  -- 2. Repaired K26 establishes `K26CachedDispatchPost P' f24.mem f26` & preserves `numRanks`
  have hK26Post : K26CachedDispatchPost P' f24.mem f26 :=
    (VeriTile.Bench.TileScaleDeepEPV1.Parametric.parametricCachedDispatch_implementsAll P' f24.mem hAfter24).2
      sched26 f26 run26 comp26
  have hnum26 : f26.mem.numRanks = P'.numRanks :=
    (ringLaunch_run_numRanks _ repairedRingVariant f24.mem run26).trans hAfter24.numRanksEq
  -- 3. K26 `send_head` pass establishes `PostDispatchSendHeadState`
  have hPostSH : PostDispatchSendHeadState P'.numRanks P'.numTokens P'.routing f26sh.mem :=
    ((k25SendHead_implementsAll P'.numRanks P'.numTokens P'.routing f26.mem hnum26).2
      sched26sh f26sh run26sh comp26sh).1
  -- 4. Repaired K27 discharges `AfterNotifyCombineState` & `#2670`'s `AfterNotifyS4`
  have hK27End :=
    (repairedK27_implementsAll P'.numRanks P'.numTokens P'.routing f26sh.mem hPostSH).2
      sched27 f27 run27 comp27
  have hAfterS4 : AfterNotifyS4 P'.numRanks P'.numTokens P'.routing σ_k28 :=
    afterNotifyCombineState_to_s4 hK27End.1 hHead hTail hSendHead
  -- 5. Expert-transformed `recv_x` in `σ_k28` satisfies `#2670`'s `RowLayoutS4`
  have hLayoutS4 := dispatch_with_expert_satisfies_rowLayoutS4 P'
    (recvXOfState P'.numRanks f26.mem) expert hK26Post.1 σ_k28 hExpertMem
  -- 6. Repaired S4 K28 (`#2670`) establishes `Safe`, `¬ DataRace`, `¬ Fault`, drain, & MoE output
  have hK28Impl := parametricCombineS4_implementsAll P'.numRanks P'.numTokens cap hcap P'.routing
    (fun d s => P'.startOffset s d) (fun s' d i => expert s' i.1 d (P'.payload s' i.1)) σ_k28
    hAfterS4 hLayoutS4 hStart
  have hK28Safe := hK28Impl.1
  have hK28Post := hK28Impl.2 sched28 f28 run28 comp28
  refine ⟨hAfter24, hK26Post, hPostSH, hK27End.1, hAfterS4, hK28Safe,
    hK28Safe.2.1 sched28 f28 run28, hK28Safe.2.2 sched28 f28 run28, hK28Post.2,
    fun order hcov s t => ?_⟩
  have hEq := hK28Post.1 order hcov s t
  refine ⟨hEq, hEq.trans ?_⟩
  exact ReduceOrder.eval_eq_sum_of_coversOn (fun d => expert s t d (newPayload s t)) (hcov s t)

/-- UNSIGNED (`#2600` Part 2 — HEADLINE CACHED S4 PIPELINE THEOREM).
**Cached end-to-end repaired DeepEP v1 S4 composition (`K25 post → K24 → K26 → E → K27 → S4 K28`):**
Composes repaired K24, repaired K26 (payload + `send_head`), rank-local `evalLocalExperts`
(reading fresh `recv_x` and cached `recv_topk_idx`/`recv_topk_weights`), repaired K27, and `#2670`'s
repaired S4 K28 (`parametricCombineS4Launch`) for ANY `newPayload`, ANY `cap > 0`, and ANY
per-expert transform `E : Fin P.numExperts → ℝ → ℝ`.

**Explicit premises:**
- Starts from `hK25 : K25DispatchPost P σ_k25 f25` and `hnum25 : f25.mem.numRanks = P.numRanks`
  (the state immediately after K25 — NOT after a full first iteration `K25 send_head → K27 → K28`;
  survival of cached `recv_topk_*` and `rank_prefix_matrix` across those stages is not proved here);
- `hcap : 0 < cap`, stage `Run`/`Complete` hypotheses for K24, K26, K26 `send_head`, K27, and S4 K28
  (under `#2670`'s narrower coordinator schedule, `ParametricS4.lean:69–78`);
- `hBridge : CombineStageS4Bridge (P.withPayload newPayload) E f26sh.mem f27.mem σ_k28` on a K28
  start state `σ_k28` (carrying `AfterNotifyS4` from `f27.mem`, `RowLayoutS4` from `evalLocalExperts`
  on `f26sh.mem`, and `StartS4` for `DC:230–237`; proved inhabited by
  `mkCombineS4StartState_satisfies_bridge`);
- and `P.numRanks ∣ P.numExperts` for the `topkExpertEval` global sum corollary.

K26/K28 use the fixed single-channel `#2613`/`#2670` geometry (`#2671` multi-channel/chunked
contracts are outside this chain). -/
theorem deepep_cached_end_to_end_repaired
    (P : DispatchParams) (σ_k25 : DistState)
    (newPayload : Fin P.numRanks → Fin P.numTokens → ℝ)
    (cap : Nat) (hcap : 0 < cap)
    (E : Fin P.numExperts → ℝ → ℝ)
    {f25 : Config RingPC}
    (hK25 : K25DispatchPost P σ_k25 f25)
    (hnum25 : f25.mem.numRanks = P.numRanks)
    {sched24 : Schedule} {f24 : Config K24PC}
    (run24 : Run (repairedK24Launch P.numRanks repairedNotifyVariant)
      ((repairedK24Launch P.numRanks repairedNotifyVariant).initial f25.mem) sched24 f24)
    (comp24 : Complete f24)
    {sched26 : Schedule} {f26 : Config RingPC}
    (run26 : Run (parametricCachedDispatchLaunch (P.withPayload newPayload) repairedRingVariant)
      ((parametricCachedDispatchLaunch (P.withPayload newPayload) repairedRingVariant).initial f24.mem)
      sched26 f26)
    (comp26 : Complete f26)
    {sched26sh : Schedule} {f26sh : Config K25SendHeadPC}
    (run26sh : Run (k25SendHeadLaunch (P.withPayload newPayload).numRanks
        (P.withPayload newPayload).numTokens (P.withPayload newPayload).routing)
      ((k25SendHeadLaunch (P.withPayload newPayload).numRanks
        (P.withPayload newPayload).numTokens (P.withPayload newPayload).routing).initial f26.mem)
      sched26sh f26sh)
    (comp26sh : Complete f26sh)
    {sched27 : Schedule} {f27 : Config K27PC}
    (run27 : Run (repairedK27Launch (P.withPayload newPayload).numRanks
        (P.withPayload newPayload).numTokens repairedK27Variant)
      ((repairedK27Launch (P.withPayload newPayload).numRanks
        (P.withPayload newPayload).numTokens repairedK27Variant).initial f26sh.mem) sched27 f27)
    (comp27 : Complete f27)
    (σ_k28 : DistState)
    (hBridge : CombineStageS4Bridge (P.withPayload newPayload) E f26sh.mem f27.mem σ_k28)
    {sched28 : Schedule} {f28 : Config S4PC}
    (run28 : Run (parametricCombineS4Launch (P.withPayload newPayload).numRanks
        (P.withPayload newPayload).numTokens cap hcap (P.withPayload newPayload).routing
        (fun d s => (P.withPayload newPayload).startOffset s d))
      ((parametricCombineS4Launch (P.withPayload newPayload).numRanks
        (P.withPayload newPayload).numTokens cap hcap (P.withPayload newPayload).routing
        (fun d s => (P.withPayload newPayload).startOffset s d)).initial σ_k28) sched28 f28)
    (comp28 : Complete f28) :
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.AfterNotifyCachedDispatchState
      (P.withPayload newPayload) f24.mem ∧
    K26CachedDispatchPost (P.withPayload newPayload) f24.mem f26 ∧
    PostDispatchSendHeadState (P.withPayload newPayload).numRanks
      (P.withPayload newPayload).numTokens (P.withPayload newPayload).routing f26sh.mem ∧
    AfterNotifyCombineState (P.withPayload newPayload).numRanks
      (P.withPayload newPayload).numTokens (P.withPayload newPayload).routing f27.mem ∧
    AfterNotifyS4 (P.withPayload newPayload).numRanks
      (P.withPayload newPayload).numTokens (P.withPayload newPayload).routing σ_k28 ∧
    Safe (parametricCombineS4Launch (P.withPayload newPayload).numRanks
      (P.withPayload newPayload).numTokens cap hcap (P.withPayload newPayload).routing
      (fun d s => (P.withPayload newPayload).startOffset s d)) σ_k28 ∧
    ¬ DataRace (parametricCombineS4Launch (P.withPayload newPayload).numRanks
      (P.withPayload newPayload).numTokens cap hcap (P.withPayload newPayload).routing
      (fun d s => (P.withPayload newPayload).startOffset s d)) f28.history ∧
    ¬ Fault (parametricCombineS4Launch (P.withPayload newPayload).numRanks
      (P.withPayload newPayload).numTokens cap hcap (P.withPayload newPayload).routing
      (fun d s => (P.withPayload newPayload).startOffset s d)) f28 ∧
    (∀ s d : Fin (P.withPayload newPayload).numRanks,
      ParametricS4.readNatCell (f28.mem.cell (channelTail s.val d.val)) =
        VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.count
          (P.withPayload newPayload).routing s d) ∧
    (∀ order : Fin P.numRanks → Fin P.numTokens → ReduceOrder (Fin P.numRanks),
      (∀ s t, (order s t).CoversOn ((P.withPayload newPayload).routing.dest s t)) →
      ∀ s t,
        combineOfS4State (P.withPayload newPayload).numRanks (P.withPayload newPayload).numTokens
          f28.mem s (t, ()) =
          moeCombine order
            (fun s' d i => rankExpertContribution (P.withPayload newPayload) E s' i.1 d (newPayload s' i.1))
            s (t, ()) ∧
        combineOfS4State (P.withPayload newPayload).numRanks (P.withPayload newPayload).numTokens
          f28.mem s (t, ()) =
          ∑ d ∈ (P.withPayload newPayload).routing.dest s t,
            rankExpertContribution (P.withPayload newPayload) E s t d (newPayload s t) ∧
        (P.numRanks ∣ P.numExperts →
          combineOfS4State (P.withPayload newPayload).numRanks (P.withPayload newPayload).numTokens
            f28.mem s (t, ()) =
            topkExpertEval (P.withPayload newPayload) E s t (newPayload s t))) := by
  let P' := P.withPayload newPayload
  have hAfter24 : VeriTile.Bench.TileScaleDeepEPV1.Parametric.AfterNotifyCachedDispatchState P' f24.mem :=
    (k25_then_repairedK24_discharges_parametricCachedDispatch P σ_k25 newPayload hK25 hnum25).2
      sched24 f24 run24 comp24
  have hK26Post : K26CachedDispatchPost P' f24.mem f26 :=
    (VeriTile.Bench.TileScaleDeepEPV1.Parametric.parametricCachedDispatch_implementsAll P' f24.mem hAfter24).2
      sched26 f26 run26 comp26
  have hExpertMem : ∀ (d : Fin P'.numRanks) (row : Nat) (s : Fin P'.numRanks) (t : Fin P'.numTokens),
      P'.rows d row = some (s, t) →
        σ_k28.cell (xAddr d.val row) =
          MemCell.real (rankExpertContribution P' E s t d (recvXOfState P'.numRanks f26.mem d (row, ()))) := by
    intro d row s t hRow
    rw [hBridge.expertXEq d row,
        k25SendHead_preserves_evalLocalExperts P' E f26.mem run26sh d row,
        evalLocalExperts_eq_rankExpertContribution_of_k26 P' E f24.mem hK26Post d row s t hRow,
        hK26Post.1.2 d row s t hRow ()]
    rfl
  have hGen := deepep_cached_end_to_end_repaired_general P σ_k25 newPayload cap hcap
    (rankExpertContribution P' E) hK25 hnum25 run24 comp24 run26 comp26 run26sh comp26sh
    run27 comp27 σ_k28 hBridge.headEq hBridge.tailEq hBridge.sendHeadEq hExpertMem
    hBridge.k28Start run28 comp28
  rcases hGen with ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10⟩
  refine ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, fun order hcov s t => ?_⟩
  obtain ⟨ha, hb⟩ := h10 order hcov s t
  exact ⟨ha, hb, fun hdiv => hb.trans (sum_rankExpertContribution_eq_topk_sum P' hdiv E s t (newPayload s t))⟩

/-- UNSIGNED. **Symbolic cached end-to-end S4 pipeline completeness (`#2600`):**
From ANY `P : DispatchParams`, ANY `newPayload`, ANY `cap > 0`, ANY `E`, and ANY initial state
`σ₀` with `σ₀.numRanks = P.numRanks`, there EXIST race-free completing S4 runs of K23 → K25
followed immediately by the cached pipeline K24 → K26 → K26 `send_head` → `E` → K27 → S4 K28
(with `¬ DataRace` on K24, K26, K27, and S4 K28, and `¬ Fault` on S4 K28) delivering the exact
arbitrary-expert MoE output on `newPayload`. Note: K24 starts directly from K25's post-state
`f25.mem`, not after a first iteration's `K25 send_head → K27 → K28`. -/
theorem deepep_cached_end_to_end_repaired_completes
    (P : DispatchParams) (newPayload : Fin P.numRanks → Fin P.numTokens → ℝ)
    (cap : Nat) (hcap : 0 < cap)
    (E : Fin P.numExperts → ℝ → ℝ)
    (σ₀ : DistState) (hnum : σ₀.numRanks = P.numRanks) :
    ∃ (sched23 : Schedule) (f23 : Config K23PC)
      (sched25 : Schedule) (f25 : Config RingPC)
      (sched24 : Schedule) (f24 : Config K24PC)
      (sched26 : Schedule) (f26 : Config RingPC)
      (sched26sh : Schedule) (f26sh : Config K25SendHeadPC)
      (sched27 : Schedule) (f27 : Config K27PC)
      (sched28 : Schedule) (f28 : Config S4PC),
      Run (repairedK23Launch P.numRanks P.numTokens P.routing repairedNotifyVariant)
        ((repairedK23Launch P.numRanks P.numTokens P.routing repairedNotifyVariant).initial σ₀)
        sched23 f23 ∧ Complete f23 ∧
      Run (parametricDispatchLaunch P repairedRingVariant)
        ((parametricDispatchLaunch P repairedRingVariant).initial f23.mem) sched25 f25 ∧
      Complete f25 ∧
      Run (repairedK24Launch P.numRanks repairedNotifyVariant)
        ((repairedK24Launch P.numRanks repairedNotifyVariant).initial f25.mem) sched24 f24 ∧
      Complete f24 ∧
      ¬ DataRace (repairedK24Launch P.numRanks repairedNotifyVariant) f24.history ∧
      Run (parametricCachedDispatchLaunch (P.withPayload newPayload) repairedRingVariant)
        ((parametricCachedDispatchLaunch (P.withPayload newPayload) repairedRingVariant).initial f24.mem)
        sched26 f26 ∧
      Complete f26 ∧
      ¬ DataRace (parametricCachedDispatchLaunch (P.withPayload newPayload) repairedRingVariant) f26.history ∧
      Run (k25SendHeadLaunch (P.withPayload newPayload).numRanks
          (P.withPayload newPayload).numTokens (P.withPayload newPayload).routing)
        ((k25SendHeadLaunch (P.withPayload newPayload).numRanks
          (P.withPayload newPayload).numTokens (P.withPayload newPayload).routing).initial f26.mem)
        sched26sh f26sh ∧
      Complete f26sh ∧
      Run (repairedK27Launch (P.withPayload newPayload).numRanks
          (P.withPayload newPayload).numTokens repairedK27Variant)
        ((repairedK27Launch (P.withPayload newPayload).numRanks
          (P.withPayload newPayload).numTokens repairedK27Variant).initial f26sh.mem) sched27 f27 ∧
      Complete f27 ∧
      ¬ DataRace (repairedK27Launch (P.withPayload newPayload).numRanks
          (P.withPayload newPayload).numTokens repairedK27Variant) f27.history ∧
      Run (parametricCombineS4Launch (P.withPayload newPayload).numRanks
          (P.withPayload newPayload).numTokens cap hcap (P.withPayload newPayload).routing
          (fun d s => (P.withPayload newPayload).startOffset s d))
        ((parametricCombineS4Launch (P.withPayload newPayload).numRanks
          (P.withPayload newPayload).numTokens cap hcap (P.withPayload newPayload).routing
          (fun d s => (P.withPayload newPayload).startOffset s d)).initial
          (mkCombineS4StartState (P.withPayload newPayload) E f26sh.mem f27.mem)) sched28 f28 ∧
      Complete f28 ∧
      ¬ DataRace (parametricCombineS4Launch (P.withPayload newPayload).numRanks
          (P.withPayload newPayload).numTokens cap hcap (P.withPayload newPayload).routing
          (fun d s => (P.withPayload newPayload).startOffset s d)) f28.history ∧
      ¬ Fault (parametricCombineS4Launch (P.withPayload newPayload).numRanks
          (P.withPayload newPayload).numTokens cap hcap (P.withPayload newPayload).routing
          (fun d s => (P.withPayload newPayload).startOffset s d)) f28 ∧
      K26CachedDispatchPost (P.withPayload newPayload) f24.mem f26 ∧
      (∀ s t,
        combineOfS4State (P.withPayload newPayload).numRanks (P.withPayload newPayload).numTokens
          f28.mem s (t, ()) =
          ∑ d ∈ (P.withPayload newPayload).routing.dest s t,
            rankExpertContribution (P.withPayload newPayload) E s t d (newPayload s t) ∧
        (P.numRanks ∣ P.numExperts →
          combineOfS4State (P.withPayload newPayload).numRanks (P.withPayload newPayload).numTokens
            f28.mem s (t, ()) =
            topkExpertEval (P.withPayload newPayload) E s t (newPayload s t))) := by
  let P' := P.withPayload newPayload
  obtain ⟨sched23, f23, run23, comp23, -⟩ :=
    repairedK23_completes P.numRanks P.numTokens P.routing σ₀
  have hAfter23 := (repairedK23_discharges_parametricDispatch P σ₀ hnum).2 sched23 f23 run23 comp23
  obtain ⟨sched25, f25, run25, comp25, -⟩ :=
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.parametricDispatch_completes P f23.mem hAfter23
  have hK25Post :=
    (VeriTile.Bench.TileScaleDeepEPV1.Parametric.parametricDispatch_implementsAll P f23.mem hAfter23).2
      sched25 f25 run25 comp25
  have hnum25 : f25.mem.numRanks = P.numRanks :=
    (ringLaunch_run_numRanks _ repairedRingVariant f23.mem run25).trans hAfter23.numRanksEq
  obtain ⟨sched24, f24, run24, comp24, hdrf24⟩ := repairedK24_completes P.numRanks f25.mem
  have hAfter24 :=
    (k25_then_repairedK24_discharges_parametricCachedDispatch P f23.mem newPayload hK25Post hnum25).2
      sched24 f24 run24 comp24
  obtain ⟨sched26, f26, run26, comp26, hdrf26⟩ :=
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.parametricCachedDispatch_completes P' f24.mem hAfter24
  have hK26Post :=
    (VeriTile.Bench.TileScaleDeepEPV1.Parametric.parametricCachedDispatch_implementsAll P' f24.mem hAfter24).2
      sched26 f26 run26 comp26
  have hnum26 : f26.mem.numRanks = P'.numRanks :=
    (ringLaunch_run_numRanks _ repairedRingVariant f24.mem run26).trans hAfter24.numRanksEq
  obtain ⟨sched26sh, f26sh, run26sh, comp26sh, -⟩ :=
    k25SendHead_completes P'.numRanks P'.numTokens P'.routing f26.mem
  have hPostSH :=
    ((k25SendHead_implementsAll P'.numRanks P'.numTokens P'.routing f26.mem hnum26).2
      sched26sh f26sh run26sh comp26sh).1
  obtain ⟨sched27, f27, run27, comp27, hdrf27⟩ :=
    repairedK27_completes P'.numRanks P'.numTokens f26sh.mem
  have hK27End :=
    (repairedK27_implementsAll P'.numRanks P'.numTokens P'.routing f26sh.mem hPostSH).2
      sched27 f27 run27 comp27
  let σ_k28 := mkCombineS4StartState P' E f26sh.mem f27.mem
  have hBridge := mkCombineS4StartState_satisfies_bridge P' E f26sh.mem f27.mem
  have hAfterS4 : AfterNotifyS4 P'.numRanks P'.numTokens P'.routing σ_k28 :=
    afterNotifyCombineState_to_s4 hK27End.1 hBridge.headEq hBridge.tailEq hBridge.sendHeadEq
  have hLayoutS4 : RowLayoutS4 P'.numRanks P'.numTokens P'.routing
      (fun d s => P'.startOffset s d)
      (fun s d i => rankExpertContribution P' E s i.1 d (P'.payload s i.1)) σ_k28 := by
    refine dispatch_with_expert_satisfies_rowLayoutS4 P' (recvXOfState P'.numRanks f26.mem)
      (rankExpertContribution P' E) hK26Post.1 σ_k28 fun d row s t hRow => ?_
    rw [hBridge.expertXEq d row,
        k25SendHead_preserves_evalLocalExperts P' E f26.mem run26sh d row,
        evalLocalExperts_eq_rankExpertContribution_of_k26 P' E f24.mem hK26Post d row s t hRow,
        hK26Post.1.2 d row s t hRow ()]
    rfl
  obtain ⟨sched28, f28, run28, comp28, hdrf28⟩ :=
    parametricCombineS4_completes P'.numRanks P'.numTokens cap hcap P'.routing
      (fun d s => P'.startOffset s d)
      (fun s' d i => rankExpertContribution P' E s' i.1 d (P'.payload s' i.1)) σ_k28
      hAfterS4 hLayoutS4 hBridge.k28Start
  have hE2E := deepep_cached_end_to_end_repaired P f23.mem newPayload cap hcap E
    hK25Post hnum25 run24 comp24 run26 comp26 run26sh comp26sh run27 comp27 σ_k28 hBridge run28 comp28
  have hnf28 := hE2E.2.2.2.2.2.2.2.1
  refine ⟨sched23, f23, sched25, f25, sched24, f24, sched26, f26, sched26sh, f26sh,
    sched27, f27, sched28, f28, run23, comp23, run25, comp25, run24, comp24, hdrf24,
    run26, comp26, hdrf26, run26sh, comp26sh, run27, comp27, hdrf27, run28, comp28, hdrf28, hnf28,
    hK26Post, fun s t => ?_⟩
  let ord : Fin P'.numRanks → Fin P'.numTokens → ReduceOrder (Fin P'.numRanks) :=
    fun s' t' => ReduceOrder.ofList (P'.routing.dest s' t').toList
  have hcov : ∀ s' t', (ord s' t').CoversOn (P'.routing.dest s' t') := by
    intro s' t'
    constructor
    · simp only [ord, ReduceOrder.leaves_ofList]
      exact Finset.nodup_toList _
    · intro d
      simp only [ord, ReduceOrder.leaves_ofList, Finset.mem_toList]
  obtain ⟨-, hsum, htopk⟩ := hE2E.2.2.2.2.2.2.2.2.2 ord hcov s t
  exact ⟨hsum, htopk⟩

/-! ## 5. Pipeline Single-Change Negative Controls (K23, K24, K25, K26, K27, K28) -/

/-- UNSIGNED. Negative control (K23): dropping the barrier-exit acquire fence (`DD:70`) breaks
cross-rank `DRF` for every multi-rank configuration (`2 ≤ P.numRanks`). -/
theorem neg_e2e_k23_droppedBarrierExitAcquire_not_drf (P : DispatchParams)
    (h2 : 2 ≤ P.numRanks) (σ₀ : DistState) :
    ¬ DRF (repairedK23Launch P.numRanks P.numTokens P.routing unrepairedBarrierVariant) σ₀ :=
  neg_k23_droppedExitAcquire_not_drf P.numRanks P.numTokens h2 P.routing σ₀

/-- UNSIGNED. Negative control (K24): dropping the barrier-exit acquire fence (`DD:208`) loses
cross-rank `HB` in every K24 run and breaks cross-rank `DRF` on `k24PeerProbeLaunch` for every
`2 ≤ P.numRanks`. -/
theorem neg_e2e_k24_droppedBarrierExitAcquire_no_hb_and_not_drf (P : DispatchParams)
    (h2 : 2 ≤ P.numRanks) (σ₀ : DistState) :
    (∀ {sched : Schedule} {f : Config K24PC},
      Run (repairedK24Launch P.numRanks unrepairedBarrierVariant)
        ((repairedK24Launch P.numRanks unrepairedBarrierVariant).initial σ₀) sched f →
      ∀ {i j : Nat} {x y : Occurrence} {p : Addr},
        f.history[i]? = some x → f.history[j]? = some y → x.owner ≠ y.owner →
        ¬ HB (repairedK24Launch P.numRanks unrepairedBarrierVariant) f.history p i j) ∧
    ¬ DRF (k24PeerProbeLaunch P.numRanks unrepairedBarrierVariant) σ₀ :=
  ⟨by intro _ _ run _ _ _ _ _ hx hy hne
      exact neg_k24_droppedExitAcquire_no_cross_rank_hb P.numRanks σ₀ run hx hy hne,
   neg_k24_droppedExitAcquire_not_drf P.numRanks h2 σ₀⟩

/-- UNSIGNED. Negative control (K25 G2(a)): even after a complete repaired K23 run, dropping
K25's `channel_head_idx` store (`DD:511`) from `sem="release"` back to `sem="relaxed"` breaks
`DRF` (`¬ DRF`) on any cross-rank route wrapping the ring (`P.ringCap < P.routeLen s₀ d₀`). -/
theorem neg_e2e_k25_droppedHeadRelease_not_drf (P : DispatchParams)
    (σ₀ : DistState) (hnum : σ₀.numRanks = P.numRanks)
    {sched23 : Schedule} {f23 : Config K23PC}
    (run23 : Run (repairedK23Launch P.numRanks P.numTokens P.routing repairedNotifyVariant)
      ((repairedK23Launch P.numRanks P.numTokens P.routing repairedNotifyVariant).initial σ₀)
      sched23 f23)
    (comp23 : Complete f23)
    (s₀ d₀ : Fin P.numRanks) (hne : s₀ ≠ d₀) (hWrap : P.ringCap < P.routeLen s₀ d₀) :
    ¬ DRF (parametricDispatchLaunch P unrepairedHeadModeRingVariant) f23.mem := by
  have hAfter23 := (repairedK23_discharges_parametricDispatch P σ₀ hnum).2 sched23 f23 run23 comp23
  exact VeriTile.Bench.TileScaleDeepEPV1.Parametric.neg_k25_unrepairedHeadMode_not_drf
    P f23.mem hAfter23 s₀ d₀ hne hWrap

/-- UNSIGNED. Negative control (K26 G2(a)): even after a complete K25 → repaired K24 handoff,
dropping K26's `channel_head_idx` store (`DD:740`) from `sem="release"` back to `sem="relaxed"`
breaks `DRF` (`¬ DRF`) on any cross-rank route wrapping the ring. -/
theorem neg_e2e_k26_droppedHeadRelease_not_drf (P : DispatchParams) (σ_k25 : DistState)
    (newPayload : Fin P.numRanks → Fin P.numTokens → ℝ)
    {f25 : Config RingPC} (hK25 : K25DispatchPost P σ_k25 f25) (hnum25 : f25.mem.numRanks = P.numRanks)
    {sched24 : Schedule} {f24 : Config K24PC}
    (run24 : Run (repairedK24Launch P.numRanks repairedNotifyVariant)
      ((repairedK24Launch P.numRanks repairedNotifyVariant).initial f25.mem) sched24 f24)
    (comp24 : Complete f24)
    (s₀ d₀ : Fin (P.withPayload newPayload).numRanks) (hne : s₀ ≠ d₀)
    (hWrap : (P.withPayload newPayload).ringCap < (P.withPayload newPayload).routeLen s₀ d₀) :
    ¬ DRF (parametricCachedDispatchLaunch (P.withPayload newPayload) unrepairedHeadModeRingVariant) f24.mem := by
  have hAfter24 :=
    (k25_then_repairedK24_discharges_parametricCachedDispatch P σ_k25 newPayload hK25 hnum25).2
      sched24 f24 run24 comp24
  exact VeriTile.Bench.TileScaleDeepEPV1.Parametric.neg_k26_unrepairedHeadMode_not_drf
    (P.withPayload newPayload) f24.mem hAfter24 s₀ d₀ hne hWrap

/-- UNSIGNED. Negative control (K27): dropping K27's barrier-exit acquire fence (`DC:39`) loses
cross-rank `HB` in every K27 run and breaks cross-rank `DRF` on `k27PeerProbeLaunch`, and
omitting K25/K26 `send_head` writes fails `AfterNotifyCombine` on every routed token. -/
theorem neg_e2e_k27_controls (P : DispatchParams) (h2 : 2 ≤ P.numRanks) (σ₀ : DistState)
    (hnum : σ₀.numRanks = P.numRanks) (hneg : InitSendHeadNeg P.numRanks P.numTokens σ₀)
    {s₀ d₀ : Fin P.numRanks} {t₀ : Fin P.numTokens} (hrouted : d₀ ∈ P.routing.dest s₀ t₀) :
    (∀ {sched : Schedule} {f : Config K27PC},
      Run (repairedK27Launch P.numRanks P.numTokens unrepairedK27BarrierVariant)
        ((repairedK27Launch P.numRanks P.numTokens unrepairedK27BarrierVariant).initial σ₀) sched f →
      ∀ {i j : Nat} {x y : Occurrence} {p : Addr},
        f.history[i]? = some x → f.history[j]? = some y → x.owner ≠ y.owner →
        ¬ HB (repairedK27Launch P.numRanks P.numTokens unrepairedK27BarrierVariant) f.history p i j) ∧
    ¬ DRF (k27PeerProbeLaunch P.numRanks P.numTokens unrepairedK27BarrierVariant) σ₀ ∧
    (∀ sched f,
      Run (repairedK27Launch P.numRanks P.numTokens repairedK27Variant)
        ((repairedK27Launch P.numRanks P.numTokens repairedK27Variant).initial σ₀) sched f →
      Complete f →
      ¬ AfterNotifyCombine P.routing (combineNotifyViewOfState P.numRanks P.numTokens f.mem)) :=
  ⟨by intro _ _ run _ _ _ _ _ hx hy hne
      exact neg_k27_droppedExitAcquire_no_cross_rank_hb P.numRanks P.numTokens σ₀ run hx hy hne,
   neg_k27_droppedExitAcquire_not_drf P.numRanks P.numTokens h2 σ₀,
   fun sched f run comp =>
      (neg_k27_without_k25_fails_afterNotify P.numRanks P.numTokens P.routing σ₀ hnum hneg hrouted
        sched f run comp).2.2⟩

/-- UNSIGNED. Negative control (K28 G2(a)): even after a complete K23 → K25 → `send_head` → K27 →
`CombineStageS4Bridge` handoff, toggling ONLY K28's `DC:265` `channel_head_idx` store from
`sem="release"` back to `sem="relaxed"` (`headStoreRelaxed := true` in
`parametricCombineS4LaunchWith`) breaks S4 `DRF` (`¬ DRF`) on any channel with ring reuse
(`cap < count P.routing s₀ d₀`). -/
theorem neg_e2e_k28_droppedHeadRelease_not_drf (P : DispatchParams) (cap : Nat) (hcap : 0 < cap)
    (E : Fin P.numExperts → ℝ → ℝ) (σ₀ : DistState) (hnum : σ₀.numRanks = P.numRanks)
    {sched23 : Schedule} {f23 : Config K23PC}
    (run23 : Run (repairedK23Launch P.numRanks P.numTokens P.routing repairedNotifyVariant)
      ((repairedK23Launch P.numRanks P.numTokens P.routing repairedNotifyVariant).initial σ₀)
      sched23 f23)
    (comp23 : Complete f23)
    {sched25 : Schedule} {f25 : Config RingPC}
    (run25 : Run (parametricDispatchLaunch P repairedRingVariant)
      ((parametricDispatchLaunch P repairedRingVariant).initial f23.mem) sched25 f25)
    (comp25 : Complete f25)
    {sched25sh : Schedule} {f25sh : Config K25SendHeadPC}
    (run25sh : Run (k25SendHeadLaunch P.numRanks P.numTokens P.routing)
      ((k25SendHeadLaunch P.numRanks P.numTokens P.routing).initial f25.mem) sched25sh f25sh)
    (comp25sh : Complete f25sh)
    {sched27 : Schedule} {f27 : Config K27PC}
    (run27 : Run (repairedK27Launch P.numRanks P.numTokens repairedK27Variant)
      ((repairedK27Launch P.numRanks P.numTokens repairedK27Variant).initial f25sh.mem) sched27 f27)
    (comp27 : Complete f27)
    (σ_k28 : DistState)
    (hBridge : CombineStageS4Bridge P E f25sh.mem f27.mem σ_k28)
    (s₀ d₀ : Fin P.numRanks)
    (hreuse : cap < VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.count P.routing s₀ d₀) :
    ¬ DRF (parametricCombineS4LaunchWith P.numRanks P.numTokens cap hcap P.routing
      (fun d s => P.startOffset s d) Bool.true Bool.true) σ_k28 := by
  have hAfter23 := (repairedK23_discharges_parametricDispatch P σ₀ hnum).2 sched23 f23 run23 comp23
  have hK25Post :=
    (VeriTile.Bench.TileScaleDeepEPV1.Parametric.parametricDispatch_implementsAll P f23.mem hAfter23).2
      sched25 f25 run25 comp25
  have hnum25 : f25.mem.numRanks = P.numRanks :=
    (ringLaunch_run_numRanks _ repairedRingVariant f23.mem run25).trans hAfter23.numRanksEq
  have hPostSH :=
    ((k25SendHead_implementsAll P.numRanks P.numTokens P.routing f25.mem hnum25).2
      sched25sh f25sh run25sh comp25sh).1
  have hK27End :=
    (repairedK27_implementsAll P.numRanks P.numTokens P.routing f25sh.mem hPostSH).2
      sched27 f27 run27 comp27
  have hAfterS4 : AfterNotifyS4 P.numRanks P.numTokens P.routing σ_k28 :=
    afterNotifyCombineState_to_s4 hK27End.1 hBridge.headEq hBridge.tailEq hBridge.sendHeadEq
  have hLayoutS4 : RowLayoutS4 P.numRanks P.numTokens P.routing
      (fun d s => P.startOffset s d)
      (fun s d i => rankExpertContribution P E s i.1 d (P.payload s i.1)) σ_k28 := by
    refine dispatch_with_expert_satisfies_rowLayoutS4 P (recvXOfState P.numRanks f25.mem)
      (rankExpertContribution P E) hK25Post.1 σ_k28 fun d row s t hRow => ?_
    rw [hBridge.expertXEq d row,
        k25SendHead_preserves_evalLocalExperts P E f25.mem run25sh d row,
        evalLocalExperts_eq_rankExpertContribution_of_k25 P E f23.mem hK25Post d row s t hRow,
        hK25Post.1.2 d row s t hRow ()]
    rfl
  exact parametricCombineS4_relaxedHead_not_drf P.numRanks P.numTokens cap hcap P.routing
    (fun d s => P.startOffset s d)
    (fun s d i => rankExpertContribution P E s i.1 d (P.payload s i.1)) σ_k28
    hAfterS4 hLayoutS4 hBridge.k28Start s₀ d₀ hreuse

/-- UNSIGNED. Negative control (K28 symmetric heap): toggling `symmOn := false` in
`parametricCombineS4LaunchWith` produces a 1-step S4 `Fault` and `¬ Safe` on any cross-rank routed
channel (`s₀ ≠ d₀` with `0 < count P.routing s₀ d₀`). -/
theorem neg_e2e_k28_nonSymm_fault (P : DispatchParams) (cap : Nat) (hcap : 0 < cap)
    (σ_k28 : DistState) (s₀ d₀ : Fin P.numRanks) (hne : s₀ ≠ d₀)
    (hcnt : 0 < VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.count P.routing s₀ d₀) :
    ¬ Safe (parametricCombineS4LaunchWith P.numRanks P.numTokens cap hcap P.routing
      (fun d s => P.startOffset s d) Bool.false Bool.false) σ_k28 :=
  (parametricCombineS4_nonSymm_fault P.numRanks P.numTokens cap hcap P.routing
    (fun d s => P.startOffset s d) σ_k28 s₀ d₀ hne hcnt).2

/-! ## 6. Zero-Binder Concrete Non-Vacuity Witnesses (Full S4 Chain, Identity & Non-Identity Experts) -/

/-- UNSIGNED. Identity expert transform on `twoRankFixtureParams` (`numExperts = 2`). -/
def witnessExpertId : Fin 2 → ℝ → ℝ := fun _ v => v

/-- UNSIGNED. Non-identity per-expert affine transform on `twoRankFixtureParams`:
expert `0` maps `v ↦ 2 * v + 1`, expert `1` maps `v ↦ 3 * v + 1`. -/
noncomputable def witnessExpertNonId : Fin 2 → ℝ → ℝ :=
  fun e v => ((e.val + 2 : Nat) : ℝ) * v + 1

/-- UNSIGNED. Distinct cached-path payload (`payload + 100`: `111, 113, 121, 123`) exercising K26's
fresh payload transfer while reusing K25's cached routing and top-k metadata. -/
noncomputable def witnessCachedPayload : Fin 2 → Fin 2 → ℝ :=
  fun s t => twoRankFixtureParams.payload s t + 100

private theorem sum_fixture_topK (f : Fin twoRankFixtureParams.topK → ℝ) :
    (∑ j : Fin twoRankFixtureParams.topK, f j) = f ⟨0, by decide⟩ + f ⟨1, by decide⟩ := by
  have h : (Finset.univ : Finset (Fin twoRankFixtureParams.topK)) =
      {⟨0, by decide⟩, ⟨1, by decide⟩} := by
    ext ⟨i, hi⟩
    simp only [Finset.mem_univ, Finset.mem_insert, Finset.mem_singleton, true_iff, Fin.ext_iff]
    have : i < 2 := hi
    omega
  rw [h, Finset.sum_pair (by decide)]

private theorem fixture_topkExpertEval_id :
    topkExpertEval twoRankFixtureParams witnessExpertId ⟨0, by decide⟩ ⟨0, by decide⟩
      (twoRankFixtureParams.payload ⟨0, by decide⟩ ⟨0, by decide⟩) = 11 ∧
    topkExpertEval twoRankFixtureParams witnessExpertId ⟨0, by decide⟩ ⟨1, by decide⟩
      (twoRankFixtureParams.payload ⟨0, by decide⟩ ⟨1, by decide⟩) = 13 ∧
    topkExpertEval twoRankFixtureParams witnessExpertId ⟨1, by decide⟩ ⟨0, by decide⟩
      (twoRankFixtureParams.payload ⟨1, by decide⟩ ⟨0, by decide⟩) = 21 ∧
    topkExpertEval twoRankFixtureParams witnessExpertId ⟨1, by decide⟩ ⟨1, by decide⟩
      (twoRankFixtureParams.payload ⟨1, by decide⟩ ⟨1, by decide⟩) = 23 := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;>
    (unfold topkExpertEval
     rw [sum_fixture_topK]
     simp only [twoRankFixtureParams, witnessExpertId, VeriTile.Bench.TileScaleDeepEPV1.fixtureTokenVal]
     norm_num)

private theorem fixture_topkExpertEval_nonId :
    topkExpertEval twoRankFixtureParams witnessExpertNonId ⟨0, by decide⟩ ⟨0, by decide⟩
      (twoRankFixtureParams.payload ⟨0, by decide⟩ ⟨0, by decide⟩) = (57 : ℝ) / 2 ∧
    topkExpertEval twoRankFixtureParams witnessExpertNonId ⟨0, by decide⟩ ⟨1, by decide⟩
      (twoRankFixtureParams.payload ⟨0, by decide⟩ ⟨1, by decide⟩) = 40 ∧
    topkExpertEval twoRankFixtureParams witnessExpertNonId ⟨1, by decide⟩ ⟨0, by decide⟩
      (twoRankFixtureParams.payload ⟨1, by decide⟩ ⟨0, by decide⟩) = 43 ∧
    topkExpertEval twoRankFixtureParams witnessExpertNonId ⟨1, by decide⟩ ⟨1, by decide⟩
      (twoRankFixtureParams.payload ⟨1, by decide⟩ ⟨1, by decide⟩) = (117 : ℝ) / 2 := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;>
    (unfold topkExpertEval
     rw [sum_fixture_topK]
     simp only [twoRankFixtureParams, witnessExpertNonId, VeriTile.Bench.TileScaleDeepEPV1.fixtureTokenVal]
     norm_num)

private theorem fixture_topkExpertEval_cached_nonId :
    topkExpertEval (twoRankFixtureParams.withPayload witnessCachedPayload) witnessExpertNonId
      ⟨0, by decide⟩ ⟨0, by decide⟩ (witnessCachedPayload 0 0) = (557 : ℝ) / 2 ∧
    topkExpertEval (twoRankFixtureParams.withPayload witnessCachedPayload) witnessExpertNonId
      ⟨0, by decide⟩ ⟨1, by decide⟩ (witnessCachedPayload 0 1) = 340 ∧
    topkExpertEval (twoRankFixtureParams.withPayload witnessCachedPayload) witnessExpertNonId
      ⟨1, by decide⟩ ⟨0, by decide⟩ (witnessCachedPayload 1 0) = 243 ∧
    topkExpertEval (twoRankFixtureParams.withPayload witnessCachedPayload) witnessExpertNonId
      ⟨1, by decide⟩ ⟨1, by decide⟩ (witnessCachedPayload 1 1) = (617 : ℝ) / 2 := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;>
    (unfold topkExpertEval
     dsimp only [DispatchParams.withPayload]
     rw [sum_fixture_topK]
     simp only [twoRankFixtureParams, witnessExpertNonId, witnessCachedPayload,
       VeriTile.Bench.TileScaleDeepEPV1.fixtureTokenVal]
     norm_num)

/-- UNSIGNED. **Zero-binder concrete non-vacuity witness (Full S4 Pipeline, Identity Expert AND
Non-Identity Expert):**
Instantiates `deepep_end_to_end_repaired_completes` on `twoRankFixtureParams` (`cap := 1`, starting
from uninitialized garbage `999` `send_head` memory) through ALL S4 launches including `#2670`'s
`parametricCombineS4Launch` (proving `¬ DataRace` and `¬ Fault`) for BOTH:
1. Identity expert `witnessExpertId` (`outputs = 11, 13, 21, 23`), AND
2. Non-identity expert `witnessExpertNonId` (`e ↦ (e + 2) * v + 1`, `outputs = 57/2, 40, 43, 117/2`),
proving every non-identity output differs from the identity output. -/
theorem deepep_end_to_end_repaired_concrete_witness :
    (∃ (sched23 : Schedule) (f23 : Config K23PC)
       (sched25 : Schedule) (f25 : Config RingPC)
       (sched25sh : Schedule) (f25sh : Config K25SendHeadPC)
       (sched27 : Schedule) (f27 : Config K27PC)
       (sched28 : Schedule) (f28_id : Config S4PC),
       Run (repairedK23Launch 2 2 twoRankFixtureParams.routing repairedNotifyVariant)
         ((repairedK23Launch 2 2 twoRankFixtureParams.routing repairedNotifyVariant).initial
           (mkGarbageSendHeadState 2)) sched23 f23 ∧ Complete f23 ∧
       Run (parametricDispatchLaunch twoRankFixtureParams repairedRingVariant)
         ((parametricDispatchLaunch twoRankFixtureParams repairedRingVariant).initial f23.mem)
         sched25 f25 ∧ Complete f25 ∧
       Run (k25SendHeadLaunch 2 2 twoRankFixtureParams.routing)
         ((k25SendHeadLaunch 2 2 twoRankFixtureParams.routing).initial f25.mem)
         sched25sh f25sh ∧ Complete f25sh ∧
       Run (repairedK27Launch 2 2 repairedK27Variant)
         ((repairedK27Launch 2 2 repairedK27Variant).initial f25sh.mem)
         sched27 f27 ∧ Complete f27 ∧
       Run (parametricCombineS4Launch 2 2 1 Nat.zero_lt_one twoRankFixtureParams.routing
           (fun d s => twoRankFixtureParams.startOffset s d))
         ((parametricCombineS4Launch 2 2 1 Nat.zero_lt_one twoRankFixtureParams.routing
           (fun d s => twoRankFixtureParams.startOffset s d)).initial
           (mkCombineS4StartState twoRankFixtureParams witnessExpertId f25sh.mem f27.mem))
         sched28 f28_id ∧ Complete f28_id ∧
       ¬ DataRace (parametricCombineS4Launch 2 2 1 Nat.zero_lt_one twoRankFixtureParams.routing
           (fun d s => twoRankFixtureParams.startOffset s d)) f28_id.history ∧
       ¬ Fault (parametricCombineS4Launch 2 2 1 Nat.zero_lt_one twoRankFixtureParams.routing
           (fun d s => twoRankFixtureParams.startOffset s d)) f28_id ∧
       combineOfS4State 2 2 f28_id.mem 0 (0, ()) = 11 ∧
       combineOfS4State 2 2 f28_id.mem 0 (1, ()) = 13 ∧
       combineOfS4State 2 2 f28_id.mem 1 (0, ()) = 21 ∧
       combineOfS4State 2 2 f28_id.mem 1 (1, ()) = 23) ∧
    (∃ (sched23 : Schedule) (f23 : Config K23PC)
       (sched25 : Schedule) (f25 : Config RingPC)
       (sched25sh : Schedule) (f25sh : Config K25SendHeadPC)
       (sched27 : Schedule) (f27 : Config K27PC)
       (sched28 : Schedule) (f28_ni : Config S4PC),
       Run (repairedK23Launch 2 2 twoRankFixtureParams.routing repairedNotifyVariant)
         ((repairedK23Launch 2 2 twoRankFixtureParams.routing repairedNotifyVariant).initial
           (mkGarbageSendHeadState 2)) sched23 f23 ∧ Complete f23 ∧
       Run (parametricDispatchLaunch twoRankFixtureParams repairedRingVariant)
         ((parametricDispatchLaunch twoRankFixtureParams repairedRingVariant).initial f23.mem)
         sched25 f25 ∧ Complete f25 ∧
       Run (k25SendHeadLaunch 2 2 twoRankFixtureParams.routing)
         ((k25SendHeadLaunch 2 2 twoRankFixtureParams.routing).initial f25.mem)
         sched25sh f25sh ∧ Complete f25sh ∧
       Run (repairedK27Launch 2 2 repairedK27Variant)
         ((repairedK27Launch 2 2 repairedK27Variant).initial f25sh.mem)
         sched27 f27 ∧ Complete f27 ∧
       Run (parametricCombineS4Launch 2 2 1 Nat.zero_lt_one twoRankFixtureParams.routing
           (fun d s => twoRankFixtureParams.startOffset s d))
         ((parametricCombineS4Launch 2 2 1 Nat.zero_lt_one twoRankFixtureParams.routing
           (fun d s => twoRankFixtureParams.startOffset s d)).initial
           (mkCombineS4StartState twoRankFixtureParams witnessExpertNonId f25sh.mem f27.mem))
         sched28 f28_ni ∧ Complete f28_ni ∧
       ¬ DataRace (parametricCombineS4Launch 2 2 1 Nat.zero_lt_one twoRankFixtureParams.routing
           (fun d s => twoRankFixtureParams.startOffset s d)) f28_ni.history ∧
       ¬ Fault (parametricCombineS4Launch 2 2 1 Nat.zero_lt_one twoRankFixtureParams.routing
           (fun d s => twoRankFixtureParams.startOffset s d)) f28_ni ∧
       combineOfS4State 2 2 f28_ni.mem 0 (0, ()) = (57 : ℝ) / 2 ∧
       combineOfS4State 2 2 f28_ni.mem 0 (1, ()) = 40 ∧
       combineOfS4State 2 2 f28_ni.mem 1 (0, ()) = 43 ∧
       combineOfS4State 2 2 f28_ni.mem 1 (1, ()) = (117 : ℝ) / 2 ∧
       combineOfS4State 2 2 f28_ni.mem 0 (0, ()) ≠ 11 ∧
       combineOfS4State 2 2 f28_ni.mem 0 (1, ()) ≠ 13 ∧
       combineOfS4State 2 2 f28_ni.mem 1 (0, ()) ≠ 21 ∧
       combineOfS4State 2 2 f28_ni.mem 1 (1, ()) ≠ 23) := by
  have hdiv : twoRankFixtureParams.numRanks ∣ twoRankFixtureParams.numExperts := ⟨1, rfl⟩
  constructor
  · obtain ⟨s23, f23, s25, f25, s25sh, f25sh, s27, f27, s28, f28,
      r23, c23, -, r25, c25, -, r25sh, c25sh, -, r27, c27, -, r28, c28, hdrf28, hnf28, hout⟩ :=
      deepep_end_to_end_repaired_completes twoRankFixtureParams 1 Nat.zero_lt_one
        witnessExpertId (mkGarbageSendHeadState 2) rfl
    obtain ⟨h00, h01, h10, h11⟩ := fixture_topkExpertEval_id
    exact ⟨s23, f23, s25, f25, s25sh, f25sh, s27, f27, s28, f28,
      r23, c23, r25, c25, r25sh, c25sh, r27, c27, r28, c28, hdrf28, hnf28,
      (hout ⟨0, by decide⟩ ⟨0, by decide⟩).2 hdiv |>.trans h00,
      (hout ⟨0, by decide⟩ ⟨1, by decide⟩).2 hdiv |>.trans h01,
      (hout ⟨1, by decide⟩ ⟨0, by decide⟩).2 hdiv |>.trans h10,
      (hout ⟨1, by decide⟩ ⟨1, by decide⟩).2 hdiv |>.trans h11⟩
  · obtain ⟨s23, f23, s25, f25, s25sh, f25sh, s27, f27, s28, f28,
      r23, c23, -, r25, c25, -, r25sh, c25sh, -, r27, c27, -, r28, c28, hdrf28, hnf28, hout⟩ :=
      deepep_end_to_end_repaired_completes twoRankFixtureParams 1 Nat.zero_lt_one
        witnessExpertNonId (mkGarbageSendHeadState 2) rfl
    obtain ⟨h00, h01, h10, h11⟩ := fixture_topkExpertEval_nonId
    have e00 : combineOfS4State 2 2 f28.mem 0 (0, ()) = (57 : ℝ) / 2 :=
      (hout ⟨0, by decide⟩ ⟨0, by decide⟩).2 hdiv |>.trans h00
    have e01 : combineOfS4State 2 2 f28.mem 0 (1, ()) = 40 :=
      (hout ⟨0, by decide⟩ ⟨1, by decide⟩).2 hdiv |>.trans h01
    have e10 : combineOfS4State 2 2 f28.mem 1 (0, ()) = 43 :=
      (hout ⟨1, by decide⟩ ⟨0, by decide⟩).2 hdiv |>.trans h10
    have e11 : combineOfS4State 2 2 f28.mem 1 (1, ()) = (117 : ℝ) / 2 :=
      (hout ⟨1, by decide⟩ ⟨1, by decide⟩).2 hdiv |>.trans h11
    exact ⟨s23, f23, s25, f25, s25sh, f25sh, s27, f27, s28, f28,
      r23, c23, r25, c25, r25sh, c25sh, r27, c27, r28, c28, hdrf28, hnf28,
      e00, e01, e10, e11,
      by rw [e00]; norm_num, by rw [e01]; norm_num,
      by rw [e10]; norm_num, by rw [e11]; norm_num⟩

/-- UNSIGNED. **Zero-binder concrete non-vacuity witness (Cached S4 Pipeline, Non-Identity Expert):**
Instantiates `deepep_cached_end_to_end_repaired_completes` on `twoRankFixtureParams` with fresh
`witnessCachedPayload` (`111, 113, 121, 123`) and non-identity expert `witnessExpertNonId`
(`outputs = 557/2, 340, 243, 617/2`) through ALL S4 launches including `#2670`'s
`parametricCombineS4Launch` (`¬ DataRace`, `¬ Fault`) while preserving cached `recv_topk_idx`,
`recv_topk_weights`, and `rank_prefix_matrix`. -/
theorem deepep_cached_end_to_end_repaired_concrete_witness :
    ∃ (sched23 : Schedule) (f23 : Config K23PC)
      (sched25 : Schedule) (f25 : Config RingPC)
      (sched24 : Schedule) (f24 : Config K24PC)
      (sched26 : Schedule) (f26 : Config RingPC)
      (sched26sh : Schedule) (f26sh : Config K25SendHeadPC)
      (sched27 : Schedule) (f27 : Config K27PC)
      (sched28 : Schedule) (f28 : Config S4PC),
      Run (repairedK23Launch 2 2 twoRankFixtureParams.routing repairedNotifyVariant)
        ((repairedK23Launch 2 2 twoRankFixtureParams.routing repairedNotifyVariant).initial
          (mkGarbageSendHeadState 2)) sched23 f23 ∧ Complete f23 ∧
      Run (parametricDispatchLaunch twoRankFixtureParams repairedRingVariant)
        ((parametricDispatchLaunch twoRankFixtureParams repairedRingVariant).initial f23.mem)
        sched25 f25 ∧ Complete f25 ∧
      Run (repairedK24Launch 2 repairedNotifyVariant)
        ((repairedK24Launch 2 repairedNotifyVariant).initial f25.mem) sched24 f24 ∧ Complete f24 ∧
      Run (parametricCachedDispatchLaunch
          (twoRankFixtureParams.withPayload witnessCachedPayload) repairedRingVariant)
        ((parametricCachedDispatchLaunch
          (twoRankFixtureParams.withPayload witnessCachedPayload) repairedRingVariant).initial f24.mem)
        sched26 f26 ∧ Complete f26 ∧
      Run (k25SendHeadLaunch 2 2 (twoRankFixtureParams.withPayload witnessCachedPayload).routing)
        ((k25SendHeadLaunch 2 2 (twoRankFixtureParams.withPayload witnessCachedPayload).routing).initial
          f26.mem) sched26sh f26sh ∧ Complete f26sh ∧
      Run (repairedK27Launch 2 2 repairedK27Variant)
        ((repairedK27Launch 2 2 repairedK27Variant).initial f26sh.mem) sched27 f27 ∧ Complete f27 ∧
      Run (parametricCombineS4Launch 2 2 1 Nat.zero_lt_one
          (twoRankFixtureParams.withPayload witnessCachedPayload).routing
          (fun d s => (twoRankFixtureParams.withPayload witnessCachedPayload).startOffset s d))
        ((parametricCombineS4Launch 2 2 1 Nat.zero_lt_one
          (twoRankFixtureParams.withPayload witnessCachedPayload).routing
          (fun d s => (twoRankFixtureParams.withPayload witnessCachedPayload).startOffset s d)).initial
          (mkCombineS4StartState (twoRankFixtureParams.withPayload witnessCachedPayload)
            witnessExpertNonId f26sh.mem f27.mem)) sched28 f28 ∧ Complete f28 ∧
      ¬ DataRace (parametricCombineS4Launch 2 2 1 Nat.zero_lt_one
          (twoRankFixtureParams.withPayload witnessCachedPayload).routing
          (fun d s => (twoRankFixtureParams.withPayload witnessCachedPayload).startOffset s d))
        f28.history ∧
      ¬ Fault (parametricCombineS4Launch 2 2 1 Nat.zero_lt_one
          (twoRankFixtureParams.withPayload witnessCachedPayload).routing
          (fun d s => (twoRankFixtureParams.withPayload witnessCachedPayload).startOffset s d)) f28 ∧
      K26CachedDispatchPost (twoRankFixtureParams.withPayload witnessCachedPayload) f24.mem f26 ∧
      combineOfS4State 2 2 f28.mem 0 (0, ()) = (557 : ℝ) / 2 ∧
      combineOfS4State 2 2 f28.mem 0 (1, ()) = 340 ∧
      combineOfS4State 2 2 f28.mem 1 (0, ()) = 243 ∧
      combineOfS4State 2 2 f28.mem 1 (1, ()) = (617 : ℝ) / 2 := by
  have hdiv : twoRankFixtureParams.numRanks ∣ twoRankFixtureParams.numExperts := ⟨1, rfl⟩
  obtain ⟨s23, f23, s25, f25, s24, f24, s26, f26, s26sh, f26sh, s27, f27, s28, f28,
    r23, c23, r25, c25, r24, c24, -, r26, c26, -, r26sh, c26sh, r27, c27, -,
    r28, c28, hdrf28, hnf28, hK26Post, hout⟩ :=
    deepep_cached_end_to_end_repaired_completes twoRankFixtureParams witnessCachedPayload
      1 Nat.zero_lt_one witnessExpertNonId (mkGarbageSendHeadState 2) rfl
  obtain ⟨h00, h01, h10, h11⟩ := fixture_topkExpertEval_cached_nonId
  exact ⟨s23, f23, s25, f25, s24, f24, s26, f26, s26sh, f26sh, s27, f27, s28, f28,
    r23, c23, r25, c25, r24, c24, r26, c26, r26sh, c26sh, r27, c27, r28, c28, hdrf28, hnf28, hK26Post,
    (hout ⟨0, by decide⟩ ⟨0, by decide⟩).2 hdiv |>.trans h00,
    (hout ⟨0, by decide⟩ ⟨1, by decide⟩).2 hdiv |>.trans h01,
    (hout ⟨1, by decide⟩ ⟨0, by decide⟩).2 hdiv |>.trans h10,
    (hout ⟨1, by decide⟩ ⟨1, by decide⟩).2 hdiv |>.trans h11⟩

/-! ## 7. Axiom & Trust-Assumption Audits (Every Public Theorem) -/

#axiomsClean moeCombine_of_moeDispatch_general
#axiomsClean moeCombine_token_general
#axiomsClean moeCombine_of_moeDispatch_general_identity
#axiomsClean rankExpertContribution_id
#axiomsClean sum_rankExpertContribution_eq_topk_sum
#axiomsClean readIntCell_of_int
#axiomsClean evalLocalExperts_eq_rankExpertContribution_of_k25
#axiomsClean evalLocalExperts_eq_rankExpertContribution_of_k26
#axiomsClean k25SendHead_preserves_evalLocalExperts
#axiomsClean afterNotifyCombineState_to_s4
#axiomsClean dispatchParams_pos_routeToken_eq
#axiomsClean dispatch_with_expert_satisfies_rowLayoutS4
#axiomsClean ringLaunch_run_numRanks
#axiomsClean mkCombineS4StartState_satisfies_bridge
#axiomsClean deepep_end_to_end_repaired_general
#axiomsClean deepep_end_to_end_repaired
#axiomsClean deepep_end_to_end_repaired_identity
#axiomsClean deepep_end_to_end_repaired_completes
#axiomsClean deepep_cached_end_to_end_repaired_general
#axiomsClean deepep_cached_end_to_end_repaired
#axiomsClean deepep_cached_end_to_end_repaired_completes
#axiomsClean neg_e2e_k23_droppedBarrierExitAcquire_not_drf
#axiomsClean neg_e2e_k24_droppedBarrierExitAcquire_no_hb_and_not_drf
#axiomsClean neg_e2e_k25_droppedHeadRelease_not_drf
#axiomsClean neg_e2e_k26_droppedHeadRelease_not_drf
#axiomsClean neg_e2e_k27_controls
#axiomsClean neg_e2e_k28_droppedHeadRelease_not_drf
#axiomsClean neg_e2e_k28_nonSymm_fault
#axiomsClean deepep_end_to_end_repaired_concrete_witness
#axiomsClean deepep_cached_end_to_end_repaired_concrete_witness

/--
info: Trust assumptions used by moeCombine_of_moeDispatch_general:
  none
-/
#guard_msgs in #print_trust_assumptions moeCombine_of_moeDispatch_general

/--
info: Trust assumptions used by moeCombine_token_general:
  none
-/
#guard_msgs in #print_trust_assumptions moeCombine_token_general

/--
info: Trust assumptions used by moeCombine_of_moeDispatch_general_identity:
  none
-/
#guard_msgs in #print_trust_assumptions moeCombine_of_moeDispatch_general_identity

/--
info: Trust assumptions used by rankExpertContribution_id:
  none
-/
#guard_msgs in #print_trust_assumptions rankExpertContribution_id

/--
info: Trust assumptions used by sum_rankExpertContribution_eq_topk_sum:
  none
-/
#guard_msgs in #print_trust_assumptions sum_rankExpertContribution_eq_topk_sum

/--
info: Trust assumptions used by evalLocalExperts_eq_rankExpertContribution_of_k25:
  none
-/
#guard_msgs in #print_trust_assumptions evalLocalExperts_eq_rankExpertContribution_of_k25

/--
info: Trust assumptions used by evalLocalExperts_eq_rankExpertContribution_of_k26:
  none
-/
#guard_msgs in #print_trust_assumptions evalLocalExperts_eq_rankExpertContribution_of_k26

/--
info: Trust assumptions used by k25SendHead_preserves_evalLocalExperts:
  none
-/
#guard_msgs in #print_trust_assumptions k25SendHead_preserves_evalLocalExperts

/--
info: Trust assumptions used by afterNotifyCombineState_to_s4:
  none
-/
#guard_msgs in #print_trust_assumptions afterNotifyCombineState_to_s4

/--
info: Trust assumptions used by dispatchParams_pos_routeToken_eq:
  none
-/
#guard_msgs in #print_trust_assumptions dispatchParams_pos_routeToken_eq

/--
info: Trust assumptions used by dispatch_with_expert_satisfies_rowLayoutS4:
  none
-/
#guard_msgs in #print_trust_assumptions dispatch_with_expert_satisfies_rowLayoutS4

/--
info: Trust assumptions used by ringLaunch_run_numRanks:
  none
-/
#guard_msgs in #print_trust_assumptions ringLaunch_run_numRanks

/--
info: Trust assumptions used by mkCombineS4StartState_satisfies_bridge:
  none
-/
#guard_msgs in #print_trust_assumptions mkCombineS4StartState_satisfies_bridge

/--
info: Trust assumptions used by deepep_end_to_end_repaired_general:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_end_to_end_repaired_general

/--
info: Trust assumptions used by deepep_end_to_end_repaired:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_end_to_end_repaired

/--
info: Trust assumptions used by deepep_end_to_end_repaired_identity:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_end_to_end_repaired_identity

/--
info: Trust assumptions used by deepep_end_to_end_repaired_completes:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_end_to_end_repaired_completes

/--
info: Trust assumptions used by deepep_cached_end_to_end_repaired_general:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_cached_end_to_end_repaired_general

/--
info: Trust assumptions used by deepep_cached_end_to_end_repaired:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_cached_end_to_end_repaired

/--
info: Trust assumptions used by deepep_cached_end_to_end_repaired_completes:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_cached_end_to_end_repaired_completes

/--
info: Trust assumptions used by neg_e2e_k23_droppedBarrierExitAcquire_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions neg_e2e_k23_droppedBarrierExitAcquire_not_drf

/--
info: Trust assumptions used by neg_e2e_k24_droppedBarrierExitAcquire_no_hb_and_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions neg_e2e_k24_droppedBarrierExitAcquire_no_hb_and_not_drf

/--
info: Trust assumptions used by neg_e2e_k25_droppedHeadRelease_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions neg_e2e_k25_droppedHeadRelease_not_drf

/--
info: Trust assumptions used by neg_e2e_k26_droppedHeadRelease_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions neg_e2e_k26_droppedHeadRelease_not_drf

/--
info: Trust assumptions used by neg_e2e_k27_controls:
  none
-/
#guard_msgs in #print_trust_assumptions neg_e2e_k27_controls

/--
info: Trust assumptions used by neg_e2e_k28_droppedHeadRelease_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions neg_e2e_k28_droppedHeadRelease_not_drf

/--
info: Trust assumptions used by neg_e2e_k28_nonSymm_fault:
  none
-/
#guard_msgs in #print_trust_assumptions neg_e2e_k28_nonSymm_fault

/--
info: Trust assumptions used by deepep_end_to_end_repaired_concrete_witness:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_end_to_end_repaired_concrete_witness

/--
info: Trust assumptions used by deepep_cached_end_to_end_repaired_concrete_witness:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_cached_end_to_end_repaired_concrete_witness

end VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEnd
