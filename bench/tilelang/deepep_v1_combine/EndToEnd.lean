import VeriTile.Dist.Spec.MoE
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.tilelang.deepep_v1.ParametricDispatchContract
import bench.tilelang.deepep_v1.CachedDispatchContract
import bench.tilelang.deepep_v1.NotifyRepairContract
import bench.tilelang.deepep_v1_combine.Parametric
import bench.tilelang.deepep_v1_combine.NotifyCombineContract

/-! # DeepEP v1 End-to-End Repaired Pipeline Composition (`#2600` Part 2)

UNSIGNED. Composes the repaired DeepEP v1 intranode dispatch and combine pipelines end to end
with ZERO placeholder notify hypotheses — all three former Part 1 draft hypotheses
(`K23`, `K24`, `K27`) are discharged unconditionally by the landed `#2640` (`#2599`) S4 contracts
(`bench/tilelang/deepep_v1/NotifyRepairContract.lean` and
`bench/tilelang/deepep_v1_combine/NotifyCombineContract.lean`).

## Architecture & Proved Theorems (`#2600`, Owner List 72 Item 2.7 + Owner List 73 Waiting Item 30)
1. **Arbitrary-expert MoE algebra (§1):**
   `moeCombine_of_moeDispatch_general` generalises signed `#70` `moeCombine_of_moeDispatch`
   (`VeriTile/Dist/Spec/MoE.lean`) from identity experts (`R.weight s t d * x`) to any per-token
   expert function `expert : Fin numRanks → Fin numTokens → Fin numRanks → ι → ℝ → ℝ`, recovering
   the signed identity-expert theorem as an exact specialisation
   (`moeCombine_of_moeDispatch_general_identity`).
2. **Repaired K22 with explicit `T.sync_threads()` barriers (§2, waiting item 30):**
   Models repaired `get_dispatch_layout_main` (`layout-explicit-barriers.patch` against pinned
   `tile-ai/tilescale@9ba8a605d347f600a95d0275e2639cb00122c084`: patch SHA-256
   `6c3785bf8de3a7ea21ca19f6709cf72c280113f6d992e13313f9b5bd5dca3a00`, patched
   `intranode/get_dispatch_layout.py` SHA-256
   `bb09e4ddfa604895ebc9ea944f2721ab17e48281c8d3706650612e6616b90ebc`) inserting BOTH explicit CTA
   barriers:
   - `T.sync_threads()` between `DL:101` writes and `DL:107` reads (before divergent `DL:103`),
   - `T.sync_threads()` between `DL:143` writes and `DL:151` reads (before divergent `DL:147`).
   Proves `repairedK22_computes_layout` without assuming compiler `ThreadSync("shared")` insertion,
   with single-change negative control `neg_k22_droppedBarrier_breaks_visibility`.
3. **Per-expert transform `E : Fin P.numExperts → ℝ → ℝ`, local evaluation, & `#2613` ↔ `#2607`
   bridge (§3):**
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
   - `dispatchParams_pos_routeToken_eq` and `dispatch_with_expert_satisfies_rowLayout` prove that
     `#2613`'s K25/K26 receive layout satisfies `#2607`'s `Parametric.RowLayout`;
     `mkCombineStartState_satisfies_bridge` proves non-emptiness of the K25/K26 + `E` + K27 → K28
     stage handshake.
4. **Full end-to-end repaired pipeline (`deepep_end_to_end_repaired`, §4):**
   For ANY symbolic `P : DispatchParams`, ANY `threads > 0`, ANY `cap > 0`, ANY per-expert
   transform `E : Fin P.numExperts → ℝ → ℝ`, ANY initial S4 state `σ₀` with `σ₀.numRanks = P.numRanks`
   (NO `AfterNotifyDispatchState`, NO `InitSendHeadNeg`), and EVERY complete schedule of:
   - repaired K22 (`repairedK22_computes_layout`),
   - repaired K23 (`NotifyRepairContract.repairedK23Launch`, discharging `AfterNotifyDispatchState`),
   - repaired K25 payload (`Parametric.parametricDispatchLaunch`) + K25 `send_head`
     (`NotifyRepairContract.k25SendHeadLaunch`),
   - rank-local expert evaluation `evalLocalExperts P E`,
   - repaired K27 (`NotifyCombineContract.repairedK27Launch`, discharging `Parametric.AfterNotify`),
   - K28 (`Parametric.Reachable` / `Parametric.Complete`),
   proves the exact arbitrary-expert MoE output (`moeCombine` and exact Finset/top-k sum), plus
   symbolic completeness `deepep_end_to_end_repaired_completes` and identity-expert specialisation
   `deepep_end_to_end_repaired_identity`.
5. **Cached end-to-end repaired pipeline (`deepep_cached_end_to_end_repaired`, §5):**
   Starting from ANY complete K25 post-state `f25`, for ANY new payload `newPayload` and ANY
   per-expert transform `E`, chains repaired K24 → repaired K26 (+ `send_head`) → `evalLocalExperts`
   (reading fresh `recv_x` and cached `recv_topk_idx`/`recv_topk_weights`) → repaired K27 → K28
   for EVERY schedule of every stage, plus symbolic completeness
   `deepep_cached_end_to_end_repaired_completes`.
6. **Negative controls (§6) and zero-binder concrete non-vacuity witnesses (§7):**
   Single-change negative controls across K22, K23, K24, K25, K26, and K27, plus zero-binder
   concrete witnesses exercising BOTH identity `E` and non-identity `E (e) (v) = (e + 2) * v + 1`
   on both the full and cached pipelines.

## Explicit Scope Boundaries
- **Stage-level composition of landed contracts:** K23, K24, K25, K26, and K27 are composed
  through their landed S4 all-schedule launches (`NotifyRepairContract`,
  `ParametricDispatchContract`, `CachedDispatchContract`, `NotifyCombineContract`), where K25/K26's
  payload transfer (`#2613`) and `send_head` writes (`#2640`) are factored into two S4 launches
  with disjoint write footprints (`"send_head"` vs non-`"send_head"`), bridged via frame
  preservation. K28 is composed through `#2607`'s landed parametric protocol model
  (`Parametric.lean`); an S4 N-agent K28 launch is separate (`#2670`).
- **Repaired K22 model:** Uses the explicit-barrier K22 model from Part 1 matching
  `layout-explicit-barriers.patch` (removing reliance on DL-85 compiler-inserted barriers); a full
  K22 S4 launch is separate (`#2680`).
- **Arithmetic:** Exact real payloads (`ℝ`) and arbitrary `E : Fin P.numExperts → ℝ → ℝ`;
  floating-point rounding is outside scope.
- **No automated front-end translation link (`#1606` / `#2610`):** No theorem translates the
  pinned TileScale Python/CUDA source into the hand-written Lean stage models.
- **Stated boundaries preserved:** Unrepaired K22–K28 remain stated boundaries in `TargetLedger.md`.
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
   repairedK27_correct repairedK27_completes repairedK27_implementsAll
   k25_then_repairedK27_discharges_afterNotify afterNotifyCombine_to_parametric
   neg_k27_droppedExitAcquire_no_cross_rank_hb neg_k27_droppedExitAcquire_not_drf
   neg_k27_without_k25_fails_afterNotify)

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

/-! ## 2. Repaired K22 (`get_dispatch_layout_main`, Explicit `T.sync_threads()`, Waiting Item 30) -/

/-- UNSIGNED. Explicit CTA-barrier switch for repaired K22 (`layout-explicit-barriers.patch`):
`expertSync` models `T.sync_threads()` between `DL:101` writes and `DL:107` reads (before
divergent `DL:103`), and `rankSync` models `T.sync_threads()` between `DL:143` writes and
`DL:151` reads (before divergent `DL:147`). Both are explicit in the repaired source; no proof
relies on compiler `ThreadSync("shared")` insertion. -/
structure K22BarrierCfg where
  expertSync : Bool := Bool.true
  rankSync : Bool := Bool.true

/-- UNSIGNED. CTA-level thread partition for `get_dispatch_layout_main` (`DL:96`, `DL:127`):
thread `tx : Fin threads` processes all tokens `t` with `t.val % threads = tx.val`. -/
def k22ThreadTokens (numTokens threads : Nat) (tx : Fin threads) : List (Fin numTokens) :=
  (List.finRange numTokens).filter fun t => decide (t.val % threads = tx.val)

/-- UNSIGNED. Per-thread partial rank count written at `DL:143`
(`tokens_per_rank_per_thread[tx, d]`). -/
def k22ThreadRankCount (P : DispatchParams) (threads : Nat) (s d : Fin P.numRanks)
    (tx : Fin threads) : Nat :=
  ((k22ThreadTokens P.numTokens threads tx).filter fun t => P.tokenToRank s t d).length

/-- UNSIGNED. Per-thread partial expert count written at `DL:101`
(`tokens_per_expert_per_thread[tx, e]`). -/
def k22ThreadExpertCount (P : DispatchParams) (threads : Nat) (s : Fin P.numRanks)
    (e : Fin P.numExperts) (tx : Fin threads) : Nat :=
  ((k22ThreadTokens P.numTokens threads tx).map fun t =>
    ((List.finRange P.topK).filter fun k => decide (P.topkIdx s t k = some e)).length).sum

/-- UNSIGNED. Explicit CTA-barrier visibility predicate for K22's two shared-memory reductions
(`DL:101 → DL:107` and `DL:143 → DL:151`): when `threads ≥ 2`, cross-thread reduction reads see
every thread's partial count iff the corresponding explicit `T.sync_threads()` barrier is
present (`cfg.expertSync = true ∧ cfg.rankSync = true`). -/
def K22CrossThreadVisible (cfg : K22BarrierCfg) (threads : Nat) : Prop :=
  threads ≤ 1 ∨ (cfg.expertSync = Bool.true ∧ cfg.rankSync = Bool.true)

/-- UNSIGNED. Post-state of repaired K22 (`get_dispatch_layout_main`) on rank `s`:
`is_token_in_rank` agrees with `P.tokenToRank`, `num_tokens_per_rank` equals `P.routeLen`,
and `num_tokens_per_expert` equals the exact expert histogram. -/
structure K22LayoutResult (P : DispatchParams) (s : Fin P.numRanks) where
  isTokenInRank : Fin P.numTokens → Fin P.numRanks → Bool
  numTokensPerRank : Fin P.numRanks → Nat
  numTokensPerExpert : Fin P.numExperts → Nat
  isTokenInRank_eq : ∀ t d, isTokenInRank t d = P.tokenToRank s t d
  numTokensPerRank_eq : ∀ d, numTokensPerRank d = P.routeLen s d
  numTokensPerExpert_eq : ∀ e,
    numTokensPerExpert e =
      ∑ t : Fin P.numTokens,
        ((List.finRange P.topK).filter fun k => decide (P.topkIdx s t k = some e)).length

private theorem sum_fin_filter_mod (n threads : Nat) (ht : 0 < threads)
    (f : Fin n → Nat) :
    ∑ tx : Fin threads, ((List.finRange n).filter (fun t => decide (t.val % threads = tx.val)) |>.map f).sum =
      ∑ t : Fin n, f t := by
  have hpart : ∀ l : List (Fin n),
      ∑ tx : Fin threads, ((l.filter (fun t => decide (t.val % threads = tx.val))).map f).sum =
        (l.map f).sum := by
    intro l
    induction l with
    | nil => simp
    | cons a tl ih =>
      simp only [List.filter_cons, List.map_cons, List.sum_cons, ← ih]
      have hsplit :
          ∑ tx : Fin threads,
            (((if decide (a.val % threads = tx.val) = Bool.true then
                a :: tl.filter (fun t => decide (t.val % threads = tx.val))
              else
                tl.filter (fun t => decide (t.val % threads = tx.val))).map f).sum) =
          ∑ tx : Fin threads,
            ((if a.val % threads = tx.val then f a else 0) +
              ((tl.filter (fun t => decide (t.val % threads = tx.val))).map f).sum) := by
        refine Finset.sum_congr rfl fun tx _ => ?_
        by_cases h : a.val % threads = tx.val <;> simp [h]
      rw [hsplit, Finset.sum_add_distrib]
      congr 1
      let tx0 : Fin threads := ⟨a.val % threads, Nat.mod_lt a.val ht⟩
      rw [Finset.sum_eq_single tx0]
      · simp [tx0]
      · intro tx _ hne
        have : a.val % threads ≠ tx.val := fun he => hne (Fin.ext he.symm)
        simp [this]
      · intro hnot; exact absurd (Finset.mem_univ tx0) hnot
  rw [hpart (List.finRange n)]
  have hfin : ((List.finRange n).map f).sum = ∑ t : Fin n, f t := by
    rw [Fin.sum_univ_def]
  exact hfin

/-- UNSIGNED. **Repaired K22 layout theorem (waiting item 30):**
With BOTH explicit `T.sync_threads()` barriers present (`cfg := {}`, matching
`layout-explicit-barriers.patch`), for ANY symbolic `P : DispatchParams`, ANY `threads > 0`,
and ANY rank `s`, the cross-thread reductions at `DL:107` and `DL:151` are explicitly ordered
(`K22CrossThreadVisible`) and produce exact `K22LayoutResult P s` matching `P.routeLen` and
`P.tokenToRank` without assuming compiler `ThreadSync("shared")`. -/
theorem repairedK22_computes_layout (P : DispatchParams) (threads : Nat) (ht : 0 < threads)
    (s : Fin P.numRanks) :
    K22CrossThreadVisible {} threads ∧
    ∃ res : K22LayoutResult P s,
      (∀ d, res.numTokensPerRank d = ∑ tx : Fin threads, k22ThreadRankCount P threads s d tx) ∧
      (∀ e, res.numTokensPerExpert e = ∑ tx : Fin threads, k22ThreadExpertCount P threads s e tx) := by
  refine ⟨Or.inr ⟨rfl, rfl⟩, ?_⟩
  have hRank : ∀ d : Fin P.numRanks,
      ∑ tx : Fin threads, k22ThreadRankCount P threads s d tx = P.routeLen s d := by
    intro d
    have hEq : ∀ tx : Fin threads,
        k22ThreadRankCount P threads s d tx =
          ((k22ThreadTokens P.numTokens threads tx).map
            (fun t => if P.tokenToRank s t d then 1 else 0)).sum := by
      intro tx
      unfold k22ThreadRankCount
      induction k22ThreadTokens P.numTokens threads tx with
      | nil => simp
      | cons a tl ih =>
        cases h : P.tokenToRank s a d <;> simp [h, ih, Nat.add_comm]
    simp_rw [hEq]
    rw [show (∑ tx : Fin threads,
          ((k22ThreadTokens P.numTokens threads tx).map
            (fun t => if P.tokenToRank s t d then 1 else 0)).sum) =
        ∑ t : Fin P.numTokens, (if P.tokenToRank s t d then 1 else 0) from
      sum_fin_filter_mod P.numTokens threads ht (fun t => if P.tokenToRank s t d then 1 else 0)]
    unfold DispatchParams.routeLen DispatchParams.routeTokens
    rw [Fin.sum_univ_def]
    have hsum : ∀ l : List (Fin P.numTokens),
        (l.map (fun t => if P.tokenToRank s t d then 1 else 0)).sum =
          (l.filter (fun t => P.tokenToRank s t d)).length := by
      intro l
      induction l with
      | nil => simp
      | cons a tl ih =>
        cases h : P.tokenToRank s a d <;> simp [h, ih, Nat.add_comm]
    exact hsum (List.finRange P.numTokens)
  have hExp : ∀ e : Fin P.numExperts,
      ∑ tx : Fin threads, k22ThreadExpertCount P threads s e tx =
        ∑ t : Fin P.numTokens,
          ((List.finRange P.topK).filter fun k => decide (P.topkIdx s t k = some e)).length := by
    intro e
    exact sum_fin_filter_mod P.numTokens threads ht
      (fun t => ((List.finRange P.topK).filter fun k => decide (P.topkIdx s t k = some e)).length)
  exact ⟨{
    isTokenInRank := fun t d => P.tokenToRank s t d
    numTokensPerRank := fun d => ∑ tx : Fin threads, k22ThreadRankCount P threads s d tx
    numTokensPerExpert := fun e => ∑ tx : Fin threads, k22ThreadExpertCount P threads s e tx
    isTokenInRank_eq := fun _ _ => rfl
    numTokensPerRank_eq := hRank
    numTokensPerExpert_eq := hExp
  }, fun _ => rfl, fun _ => rfl⟩

/-- UNSIGNED. Single-change negative control for K22: omitting either explicit `T.sync_threads()`
barrier breaks `K22CrossThreadVisible` for every multi-thread CTA (`2 ≤ threads`). -/
theorem neg_k22_droppedBarrier_breaks_visibility (threads : Nat) (hth : 2 ≤ threads) :
    ¬ K22CrossThreadVisible { expertSync := Bool.false, rankSync := Bool.true } threads ∧
    ¬ K22CrossThreadVisible { expertSync := Bool.true, rankSync := Bool.false } threads := by
  constructor
  · rintro (hle | ⟨h1, _⟩)
    · omega
    · cases h1
  · rintro (hle | ⟨_, h2⟩)
    · omega
    · cases h2

/-! ## 3. Per-Expert Transform `E`, Rank-Local Evaluation, & `#2613` ↔ `#2607` Bridges -/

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

/-! ### Exact `#2613` ↔ `#2607` Routing-Position & `numRanks` Preservation Bridges -/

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

/-- UNSIGNED. Exact `#2613` ↔ `#2607` position identity: for every symbolic `P : DispatchParams`,
every route `(s, d)`, and every `k < P.routeLen s d`, `#2607`'s channel position `pos P.routing s d`
evaluated at `#2613`'s `k`-th routed token `P.routeToken s d k hk` equals `k`. -/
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
complete `#2613` K25 (or K26) dispatch produces a combine input buffer `st0.x` that satisfies
`#2607`'s `Parametric.RowLayout P.routing (fun d s => P.startOffset s d) back st0`. -/
theorem dispatch_with_expert_satisfies_rowLayout (P : DispatchParams) (cap : Nat)
    (recv : RankTensor P.numRanks (Nat × Unit))
    (expert : Fin P.numRanks → Fin P.numTokens → Fin P.numRanks → ℝ → ℝ)
    (hMoE : MoEDispatch P.routing P.rows P.tokens recv)
    (st0 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.State P.numRanks P.numTokens cap Unit)
    (hExpertMem : ∀ (d : Fin P.numRanks) (row : Nat) (s : Fin P.numRanks) (t : Fin P.numTokens),
      P.rows d row = some (s, t) → st0.x d row () = expert s t d (recv d (row, ()))) :
    VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.RowLayout P.routing
      (fun d s => P.startOffset s d)
      (fun s d i => expert s i.1 d (P.payload s i.1)) st0 := by
  intro s t d hd j
  cases j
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

/-- UNSIGNED. Inter-stage bridge connecting K25/K26 + rank-local expert `E` + repaired K27's
S4 final state `σ_k27` into `#2607`'s K28 start state `st0`. -/
structure CombineStageBridge (P : DispatchParams) (cap : Nat)
    (E : Fin P.numExperts → ℝ → ℝ) (σ_disp σ_k27 : DistState)
    (st0 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.State P.numRanks P.numTokens cap Unit) :
    Prop where
  headEq : st0.head = (combineNotifyViewOfState P.numRanks P.numTokens σ_k27).head
  tailEq : st0.tail = (combineNotifyViewOfState P.numRanks P.numTokens σ_k27).tail
  sendHeadEq : st0.sendHead = (combineNotifyViewOfState P.numRanks P.numTokens σ_k27).sendHead
  expertXEq : ∀ (d : Fin P.numRanks) (row : Nat),
    st0.x d row () = evalLocalExperts P E σ_disp d row
  k28Start : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.Start st0

/-- UNSIGNED. Canonical K28 start state constructed directly from the K25/K26 post-state
`σ_disp` (via `evalLocalExperts P E`) and repaired K27's post-state `σ_k27` (via
`combineNotifyViewOfState`), proving `CombineStageBridge` is always non-empty. -/
noncomputable def mkCombineStartState (P : DispatchParams) (cap : Nat)
    (E : Fin P.numExperts → ℝ → ℝ) (σ_disp σ_k27 : DistState) :
    VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.State P.numRanks P.numTokens cap Unit where
  sendHead := (combineNotifyViewOfState P.numRanks P.numTokens σ_k27).sendHead
  x d row _ := evalLocalExperts P E σ_disp d row
  ring _ _ _ := 0
  written _ := 0
  tail := (combineNotifyViewOfState P.numRanks P.numTokens σ_k27).tail
  sharedTail _ := 0
  warpHead _ := 0
  head := (combineNotifyViewOfState P.numRanks P.numTokens σ_k27).head
  tok _ := 0
  acc _ := none
  out _ _ _ := 0

/-- UNSIGNED. `mkCombineStartState` unconditionally satisfies `CombineStageBridge`. -/
theorem mkCombineStartState_satisfies_bridge (P : DispatchParams) (cap : Nat)
    (E : Fin P.numExperts → ℝ → ℝ) (σ_disp σ_k27 : DistState) :
    CombineStageBridge P cap E σ_disp σ_k27 (mkCombineStartState P cap E σ_disp σ_k27) where
  headEq := rfl
  tailEq := rfl
  sendHeadEq := rfl
  expertXEq _ _ := rfl
  k28Start := {
    written := fun _ => rfl
    sharedTail := fun _ => rfl
    warpHead := fun _ => rfl
    tok := fun _ => rfl
    acc := fun _ => rfl
  }

/-! ## 4. Full End-to-End Repaired Pipeline (`K22 → K23 → K25 → E → K27 → K28`) -/

/-- UNSIGNED (`#2600` Part 2).
**General per-token-expert end-to-end repaired DeepEP v1 composition** with ZERO placeholder
notify hypotheses: composes repaired K22 (`layout-explicit-barriers.patch`), repaired K23
(`#2640` `repairedK23Launch`), repaired K25 (`#2613` `parametricDispatchLaunch` + `#2640`
`k25SendHeadLaunch`), any per-token expert function
`expert : Fin P.numRanks → Fin P.numTokens → Fin P.numRanks → ℝ → ℝ`, repaired K27 (`#2640`
`repairedK27Launch`), and K28 (`#2607` `Parametric`) for **every schedule** of every stage from
ANY initial state `σ₀` with `σ₀.numRanks = P.numRanks`. -/
theorem deepep_end_to_end_repaired_general
    (P : DispatchParams) (threads : Nat) (ht : 0 < threads)
    (cap : Nat) (hcap : 0 < cap)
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
    (st0 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.State P.numRanks P.numTokens cap Unit)
    (hHead : st0.head = (combineNotifyViewOfState P.numRanks P.numTokens f27.mem).head)
    (hTail : st0.tail = (combineNotifyViewOfState P.numRanks P.numTokens f27.mem).tail)
    (hSendHead : st0.sendHead = (combineNotifyViewOfState P.numRanks P.numTokens f27.mem).sendHead)
    (hExpertMem : ∀ (d : Fin P.numRanks) (row : Nat) (s : Fin P.numRanks) (t : Fin P.numTokens),
      P.rows d row = some (s, t) →
        st0.x d row () = expert s t d (recvXOfState P.numRanks f25.mem d (row, ())))
    (hStart : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.Start st0)
    {st28 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.State P.numRanks P.numTokens cap Unit}
    (run28 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.Reachable P.routing cap hcap
      (fun d s => P.startOffset s d) st0 st28)
    (comp28 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.Complete st28) :
    (∀ s : Fin P.numRanks, K22CrossThreadVisible {} threads ∧ ∃ _ : K22LayoutResult P s, True) ∧
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.AfterNotifyDispatchState P f23.mem ∧
    K25DispatchPost P f23.mem f25 ∧
    PostDispatchSendHeadState P.numRanks P.numTokens P.routing f25sh.mem ∧
    AfterNotifyCombineState P.numRanks P.numTokens P.routing f27.mem ∧
    VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.AfterNotify P.routing st0 ∧
    (∀ order : Fin P.numRanks → Fin P.numTokens → ReduceOrder (Fin P.numRanks),
      (∀ s t, (order s t).CoversOn (P.routing.dest s t)) →
      ∀ s t,
        st28.out s t () =
          moeCombine order (fun s' d i => expert s' i.1 d (P.payload s' i.1)) s (t, ()) ∧
        st28.out s t () = ∑ d ∈ P.routing.dest s t, expert s t d (P.payload s t)) := by
  -- 1. Repaired K23 unconditionally discharges `#2613`'s `AfterNotifyDispatchState P f23.mem`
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
  -- 4. Repaired K27 unconditionally discharges `AfterNotifyCombineState` & `#2607`'s `AfterNotify`
  have hK27End :=
    (repairedK27_implementsAll P.numRanks P.numTokens P.routing f25sh.mem hPostSH).2
      sched27 f27 run27 comp27
  have hAfter28 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.AfterNotify P.routing st0 :=
    afterNotifyCombine_to_parametric P.routing f27.mem st0 hK27End.2 hHead hTail hSendHead
  -- 5. Expert-transformed `recv_x` satisfies `#2607`'s `RowLayout`
  have hLayout := dispatch_with_expert_satisfies_rowLayout P cap
    (recvXOfState P.numRanks f25.mem) expert hK25Post.1 st0 hExpertMem
  -- 6. K28 (`#2607`) delivers exact arbitrary-expert MoE result for every schedule
  have hK28 := VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.parametricCombine_correct
    P.routing cap hcap (fun d s => P.startOffset s d)
    (fun s' d i => expert s' i.1 d (P.payload s' i.1)) st0 hAfter28 hLayout hStart
  refine ⟨fun s => ?_, hAfter23, hK25Post, hPostSH, hK27End.1, hAfter28, fun order hcov s t => ?_⟩
  · obtain ⟨hvis, res, -, -⟩ := repairedK22_computes_layout P threads ht s
    exact ⟨hvis, res, trivial⟩
  · have hEq := (hK28.2.2.1 st28 run28 comp28).1 order hcov s t ()
    refine ⟨hEq, hEq.trans ?_⟩
    exact ReduceOrder.eval_eq_sum_of_coversOn (fun d => expert s t d (P.payload s t)) (hcov s t)

/-- UNSIGNED (`#2600` Part 2 — HEADLINE FULL PIPELINE THEOREM).
**Full end-to-end repaired DeepEP v1 composition (`K22 → K23 → K25 → E → K27 → K28`):**
For ANY symbolic `P : DispatchParams`, ANY K22 CTA thread count `threads > 0`, ANY K28 ring
capacity `cap > 0`, ANY per-expert transform `E : Fin P.numExperts → ℝ → ℝ`, ANY initial S4 state
`σ₀` with `σ₀.numRanks = P.numRanks`, and EVERY complete schedule of repaired K23, repaired K25
(payload + `send_head`), repaired K27, and K28 (bridged by `CombineStageBridge` evaluating
`evalLocalExperts P E` purely on each rank's delivered `recv_x`/`recv_topk_idx`/`recv_topk_weights`):
all three `#2640` notify stages are discharged unconditionally, and every complete K28 output
equals `moeCombine` over `rankExpertContribution P E` (and equals the exact global top-k MoE sum
`topkExpertEval P E s t (P.payload s t)` whenever `P.numRanks ∣ P.numExperts`). -/
theorem deepep_end_to_end_repaired
    (P : DispatchParams) (threads : Nat) (ht : 0 < threads)
    (cap : Nat) (hcap : 0 < cap)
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
    (st0 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.State P.numRanks P.numTokens cap Unit)
    (hBridge : CombineStageBridge P cap E f25sh.mem f27.mem st0)
    {st28 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.State P.numRanks P.numTokens cap Unit}
    (run28 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.Reachable P.routing cap hcap
      (fun d s => P.startOffset s d) st0 st28)
    (comp28 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.Complete st28) :
    (∀ s : Fin P.numRanks, K22CrossThreadVisible {} threads ∧ ∃ _ : K22LayoutResult P s, True) ∧
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.AfterNotifyDispatchState P f23.mem ∧
    K25DispatchPost P f23.mem f25 ∧
    PostDispatchSendHeadState P.numRanks P.numTokens P.routing f25sh.mem ∧
    AfterNotifyCombineState P.numRanks P.numTokens P.routing f27.mem ∧
    VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.AfterNotify P.routing st0 ∧
    (∀ order : Fin P.numRanks → Fin P.numTokens → ReduceOrder (Fin P.numRanks),
      (∀ s t, (order s t).CoversOn (P.routing.dest s t)) →
      ∀ s t,
        st28.out s t () =
          moeCombine order
            (fun s' d i => rankExpertContribution P E s' i.1 d (P.payload s' i.1)) s (t, ()) ∧
        st28.out s t () =
          ∑ d ∈ P.routing.dest s t, rankExpertContribution P E s t d (P.payload s t) ∧
        (P.numRanks ∣ P.numExperts →
          st28.out s t () = topkExpertEval P E s t (P.payload s t))) := by
  have hAfter23 : VeriTile.Bench.TileScaleDeepEPV1.Parametric.AfterNotifyDispatchState P f23.mem :=
    (repairedK23_discharges_parametricDispatch P σ₀ hnum).2 sched23 f23 run23 comp23
  have hK25Post : K25DispatchPost P f23.mem f25 :=
    (VeriTile.Bench.TileScaleDeepEPV1.Parametric.parametricDispatch_implementsAll P f23.mem hAfter23).2
      sched25 f25 run25 comp25
  have hExpertMem : ∀ (d : Fin P.numRanks) (row : Nat) (s : Fin P.numRanks) (t : Fin P.numTokens),
      P.rows d row = some (s, t) →
        st0.x d row () = rankExpertContribution P E s t d (recvXOfState P.numRanks f25.mem d (row, ())) := by
    intro d row s t hRow
    rw [hBridge.expertXEq d row,
        k25SendHead_preserves_evalLocalExperts P E f25.mem run25sh d row,
        evalLocalExperts_eq_rankExpertContribution_of_k25 P E f23.mem hK25Post d row s t hRow,
        hK25Post.1.2 d row s t hRow ()]
    rfl
  have hGen := deepep_end_to_end_repaired_general P threads ht cap hcap
    (rankExpertContribution P E) σ₀ hnum run23 comp23 run25 comp25 run25sh comp25sh
    run27 comp27 st0 hBridge.headEq hBridge.tailEq hBridge.sendHeadEq hExpertMem
    hBridge.k28Start run28 comp28
  refine ⟨hGen.1, hGen.2.1, hGen.2.2.1, hGen.2.2.2.1, hGen.2.2.2.2.1, hGen.2.2.2.2.2.1,
    fun order hcov s t => ?_⟩
  obtain ⟨h1, h2⟩ := hGen.2.2.2.2.2.2 order hcov s t
  exact ⟨h1, h2, fun hdiv => h2.trans (sum_rankExpertContribution_eq_topk_sum P hdiv E s t (P.payload s t))⟩

/-- UNSIGNED. Exact specialisation of `deepep_end_to_end_repaired` to the identity expert
`E := fun _ v => v`, recovering signed `#70`'s weighted sum `∑ d ∈ P.routing.dest s t, P.routing.weight s t d * P.payload s t`. -/
theorem deepep_end_to_end_repaired_identity
    (P : DispatchParams) (threads : Nat) (ht : 0 < threads)
    (cap : Nat) (hcap : 0 < cap)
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
    (st0 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.State P.numRanks P.numTokens cap Unit)
    (hBridge : CombineStageBridge P cap (fun _ v => v) f25sh.mem f27.mem st0)
    {st28 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.State P.numRanks P.numTokens cap Unit}
    (run28 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.Reachable P.routing cap hcap
      (fun d s => P.startOffset s d) st0 st28)
    (comp28 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.Complete st28)
    (order : Fin P.numRanks → Fin P.numTokens → ReduceOrder (Fin P.numRanks))
    (hcov : ∀ s t, (order s t).CoversOn (P.routing.dest s t))
    (s : Fin P.numRanks) (t : Fin P.numTokens) :
    st28.out s t () =
      moeCombine order (fun s' d i => P.routing.weight s' i.1 d * P.payload s' i.1) s (t, ()) ∧
    st28.out s t () =
      ∑ d ∈ P.routing.dest s t, P.routing.weight s t d * P.payload s t := by
  have h := deepep_end_to_end_repaired P threads ht cap hcap (fun _ v => v) σ₀ hnum
    run23 comp23 run25 comp25 run25sh comp25sh run27 comp27 st0 hBridge run28 comp28
  obtain ⟨h1, h2, -⟩ := h.2.2.2.2.2.2 order hcov s t
  have hfun : (fun s' d (i : Fin P.numTokens × Unit) =>
      rankExpertContribution P (fun _ v => v) s' i.1 d (P.payload s' i.1)) =
      (fun s' d i => P.routing.weight s' i.1 d * P.payload s' i.1) := by
    funext s' d i; exact rankExpertContribution_id P s' i.1 d (P.payload s' i.1)
  rw [hfun] at h1
  refine ⟨h1, h2.trans ?_⟩
  exact Finset.sum_congr rfl fun d _ => rankExpertContribution_id P s t d (P.payload s t)

/-- UNSIGNED. **Symbolic end-to-end pipeline completeness (`#2600`):**
For ANY symbolic `P : DispatchParams`, ANY `threads > 0`, ANY `cap > 0`, ANY per-expert
transform `E : Fin P.numExperts → ℝ → ℝ`, and ANY initial state `σ₀` with `σ₀.numRanks = P.numRanks`,
there EXIST race-free completing runs of every stage (`K23 → K25 → K25 send_head → E → K27 → K28`)
establishing the full end-to-end arbitrary-expert MoE output. -/
theorem deepep_end_to_end_repaired_completes
    (P : DispatchParams) (threads : Nat) (ht : 0 < threads)
    (cap : Nat) (hcap : 0 < cap)
    (E : Fin P.numExperts → ℝ → ℝ)
    (σ₀ : DistState) (hnum : σ₀.numRanks = P.numRanks) :
    ∃ (sched23 : Schedule) (f23 : Config K23PC)
      (sched25 : Schedule) (f25 : Config RingPC)
      (sched25sh : Schedule) (f25sh : Config K25SendHeadPC)
      (sched27 : Schedule) (f27 : Config K27PC)
      (st28 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.State P.numRanks P.numTokens cap Unit),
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
      VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.Reachable P.routing cap hcap
        (fun d s => P.startOffset s d) (mkCombineStartState P cap E f25sh.mem f27.mem) st28 ∧
      VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.Complete st28 ∧
      (∀ s t,
        st28.out s t () =
          ∑ d ∈ P.routing.dest s t, rankExpertContribution P E s t d (P.payload s t) ∧
        (P.numRanks ∣ P.numExperts →
          st28.out s t () = topkExpertEval P E s t (P.payload s t))) := by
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
  let st0 := mkCombineStartState P cap E f25sh.mem f27.mem
  have hBridge := mkCombineStartState_satisfies_bridge P cap E f25sh.mem f27.mem
  have hAfter28 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.AfterNotify P.routing st0 :=
    afterNotifyCombine_to_parametric P.routing f27.mem st0 hK27End.2
      hBridge.headEq hBridge.tailEq hBridge.sendHeadEq
  have hLayout : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.RowLayout P.routing
      (fun d s => P.startOffset s d)
      (fun s d i => rankExpertContribution P E s i.1 d (P.payload s i.1)) st0 := by
    refine dispatch_with_expert_satisfies_rowLayout P cap (recvXOfState P.numRanks f25.mem)
      (rankExpertContribution P E) hK25Post.1 st0 fun d row s t hRow => ?_
    rw [hBridge.expertXEq d row,
        k25SendHead_preserves_evalLocalExperts P E f25.mem run25sh d row,
        evalLocalExperts_eq_rankExpertContribution_of_k25 P E f23.mem hK25Post d row s t hRow,
        hK25Post.1.2 d row s t hRow ()]
    rfl
  have hK28 := VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.parametricCombine_correct
    P.routing cap hcap (fun d s => P.startOffset s d)
    (fun s' d i => rankExpertContribution P E s' i.1 d (P.payload s' i.1)) st0
    hAfter28 hLayout hBridge.k28Start
  obtain ⟨st28, run28, comp28⟩ := hK28.2.2.2 st0 Relation.ReflTransGen.refl
  have hE2E := deepep_end_to_end_repaired P threads ht cap hcap E σ₀ hnum
    run23 comp23 run25 comp25 run25sh comp25sh run27 comp27 st0 hBridge run28 comp28
  refine ⟨sched23, f23, sched25, f25, sched25sh, f25sh, sched27, f27, st28,
    run23, comp23, hdrf23, run25, comp25, hdrf25, run25sh, comp25sh, hdrf25sh,
    run27, comp27, hdrf27, run28, comp28, fun s t => ?_⟩
  let ord : Fin P.numRanks → Fin P.numTokens → ReduceOrder (Fin P.numRanks) :=
    fun s' t' => ReduceOrder.ofList (P.routing.dest s' t').toList
  have hcov : ∀ s' t', (ord s' t').CoversOn (P.routing.dest s' t') := by
    intro s' t'
    constructor
    · simp only [ord, ReduceOrder.leaves_ofList]
      exact Finset.nodup_toList _
    · intro d
      simp only [ord, ReduceOrder.leaves_ofList, Finset.mem_toList]
  obtain ⟨-, hsum, htopk⟩ := hE2E.2.2.2.2.2.2 ord hcov s t
  exact ⟨hsum, htopk⟩

/-! ## 5. Cached End-to-End Repaired Pipeline (`K25 post → K24 → K26 → E → K27 → K28`) -/

/-- UNSIGNED (`#2600` Part 2).
**General per-token-expert cached end-to-end repaired composition** with ZERO placeholder notify
hypotheses: starting from ANY complete K25 post-state `f25`, composes repaired K24 (`#2640`),
repaired K26 (`#2613` + `#2640` `send_head`), arbitrary `expert`, repaired K27 (`#2640`), and
K28 (`#2607`) for ANY `newPayload` and EVERY schedule of every stage. -/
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
    (st0 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.State
      (P.withPayload newPayload).numRanks (P.withPayload newPayload).numTokens cap Unit)
    (hHead : st0.head = (combineNotifyViewOfState (P.withPayload newPayload).numRanks
      (P.withPayload newPayload).numTokens f27.mem).head)
    (hTail : st0.tail = (combineNotifyViewOfState (P.withPayload newPayload).numRanks
      (P.withPayload newPayload).numTokens f27.mem).tail)
    (hSendHead : st0.sendHead = (combineNotifyViewOfState (P.withPayload newPayload).numRanks
      (P.withPayload newPayload).numTokens f27.mem).sendHead)
    (hExpertMem : ∀ (d : Fin (P.withPayload newPayload).numRanks) (row : Nat)
      (s : Fin (P.withPayload newPayload).numRanks) (t : Fin (P.withPayload newPayload).numTokens),
      (P.withPayload newPayload).rows d row = some (s, t) →
        st0.x d row () =
          expert s t d (recvXOfState (P.withPayload newPayload).numRanks f26.mem d (row, ())))
    (hStart : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.Start st0)
    {st28 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.State
      (P.withPayload newPayload).numRanks (P.withPayload newPayload).numTokens cap Unit}
    (run28 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.Reachable
      (P.withPayload newPayload).routing cap hcap
      (fun d s => (P.withPayload newPayload).startOffset s d) st0 st28)
    (comp28 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.Complete st28) :
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.AfterNotifyCachedDispatchState
      (P.withPayload newPayload) f24.mem ∧
    K26CachedDispatchPost (P.withPayload newPayload) f24.mem f26 ∧
    PostDispatchSendHeadState (P.withPayload newPayload).numRanks
      (P.withPayload newPayload).numTokens (P.withPayload newPayload).routing f26sh.mem ∧
    AfterNotifyCombineState (P.withPayload newPayload).numRanks
      (P.withPayload newPayload).numTokens (P.withPayload newPayload).routing f27.mem ∧
    VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.AfterNotify
      (P.withPayload newPayload).routing st0 ∧
    (∀ order : Fin P.numRanks → Fin P.numTokens → ReduceOrder (Fin P.numRanks),
      (∀ s t, (order s t).CoversOn ((P.withPayload newPayload).routing.dest s t)) →
      ∀ s t,
        st28.out s t () =
          moeCombine order (fun s' d i => expert s' i.1 d (newPayload s' i.1)) s (t, ()) ∧
        st28.out s t () =
          ∑ d ∈ (P.withPayload newPayload).routing.dest s t, expert s t d (newPayload s t)) := by
  let P' := P.withPayload newPayload
  -- 1. Repaired K24 unconditionally discharges `AfterNotifyCachedDispatchState P' f24.mem`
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
  -- 4. Repaired K27 unconditionally discharges `AfterNotifyCombineState` & `#2607`'s `AfterNotify`
  have hK27End :=
    (repairedK27_implementsAll P'.numRanks P'.numTokens P'.routing f26sh.mem hPostSH).2
      sched27 f27 run27 comp27
  have hAfter28 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.AfterNotify P'.routing st0 :=
    afterNotifyCombine_to_parametric P'.routing f27.mem st0 hK27End.2 hHead hTail hSendHead
  -- 5. Expert-transformed `recv_x` satisfies `#2607`'s `RowLayout`
  have hLayout := dispatch_with_expert_satisfies_rowLayout P' cap
    (recvXOfState P'.numRanks f26.mem) expert hK26Post.1 st0 hExpertMem
  -- 6. K28 (`#2607`) delivers exact arbitrary-expert MoE output on `newPayload`
  have hK28 := VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.parametricCombine_correct
    P'.routing cap hcap (fun d s => P'.startOffset s d)
    (fun s' d i => expert s' i.1 d (P'.payload s' i.1)) st0 hAfter28 hLayout hStart
  refine ⟨hAfter24, hK26Post, hPostSH, hK27End.1, hAfter28, fun order hcov s t => ?_⟩
  have hEq := (hK28.2.2.1 st28 run28 comp28).1 order hcov s t ()
  refine ⟨hEq, hEq.trans ?_⟩
  exact ReduceOrder.eval_eq_sum_of_coversOn (fun d => expert s t d (newPayload s t)) (hcov s t)

/-- UNSIGNED (`#2600` Part 2 — HEADLINE CACHED PIPELINE THEOREM).
**Cached end-to-end repaired DeepEP v1 composition (`K25 post → K24 → K26 → E → K27 → K28`):**
Starting from ANY complete K25 post-state `f25`, for ANY new payload `newPayload`, ANY `cap > 0`,
ANY per-expert transform `E : Fin P.numExperts → ℝ → ℝ`, and EVERY complete schedule of repaired K24,
repaired K26 (payload + `send_head`), repaired K27, and K28 (bridged by `CombineStageBridge`
evaluating `evalLocalExperts` purely on each rank's fresh `recv_x` and cached
`recv_topk_idx`/`recv_topk_weights`):
repaired K24 and K27 discharge all after-notify premises unconditionally, K26 preserves cached
`recv_topk_idx`, `recv_topk_weights`, and `rank_prefix_matrix`, and every complete K28 output
equals `moeCombine` over `rankExpertContribution (P.withPayload newPayload) E` (and equals the
exact global top-k MoE sum `topkExpertEval (P.withPayload newPayload) E s t (newPayload s t)`
whenever `P.numRanks ∣ P.numExperts`). -/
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
    (st0 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.State
      (P.withPayload newPayload).numRanks (P.withPayload newPayload).numTokens cap Unit)
    (hBridge : CombineStageBridge (P.withPayload newPayload) cap E f26sh.mem f27.mem st0)
    {st28 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.State
      (P.withPayload newPayload).numRanks (P.withPayload newPayload).numTokens cap Unit}
    (run28 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.Reachable
      (P.withPayload newPayload).routing cap hcap
      (fun d s => (P.withPayload newPayload).startOffset s d) st0 st28)
    (comp28 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.Complete st28) :
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.AfterNotifyCachedDispatchState
      (P.withPayload newPayload) f24.mem ∧
    K26CachedDispatchPost (P.withPayload newPayload) f24.mem f26 ∧
    PostDispatchSendHeadState (P.withPayload newPayload).numRanks
      (P.withPayload newPayload).numTokens (P.withPayload newPayload).routing f26sh.mem ∧
    AfterNotifyCombineState (P.withPayload newPayload).numRanks
      (P.withPayload newPayload).numTokens (P.withPayload newPayload).routing f27.mem ∧
    VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.AfterNotify
      (P.withPayload newPayload).routing st0 ∧
    (∀ order : Fin P.numRanks → Fin P.numTokens → ReduceOrder (Fin P.numRanks),
      (∀ s t, (order s t).CoversOn ((P.withPayload newPayload).routing.dest s t)) →
      ∀ s t,
        st28.out s t () =
          moeCombine order
            (fun s' d i => rankExpertContribution (P.withPayload newPayload) E s' i.1 d (newPayload s' i.1))
            s (t, ()) ∧
        st28.out s t () =
          ∑ d ∈ (P.withPayload newPayload).routing.dest s t,
            rankExpertContribution (P.withPayload newPayload) E s t d (newPayload s t) ∧
        (P.numRanks ∣ P.numExperts →
          st28.out s t () = topkExpertEval (P.withPayload newPayload) E s t (newPayload s t))) := by
  let P' := P.withPayload newPayload
  have hAfter24 : VeriTile.Bench.TileScaleDeepEPV1.Parametric.AfterNotifyCachedDispatchState P' f24.mem :=
    (k25_then_repairedK24_discharges_parametricCachedDispatch P σ_k25 newPayload hK25 hnum25).2
      sched24 f24 run24 comp24
  have hK26Post : K26CachedDispatchPost P' f24.mem f26 :=
    (VeriTile.Bench.TileScaleDeepEPV1.Parametric.parametricCachedDispatch_implementsAll P' f24.mem hAfter24).2
      sched26 f26 run26 comp26
  have hExpertMem : ∀ (d : Fin P'.numRanks) (row : Nat) (s : Fin P'.numRanks) (t : Fin P'.numTokens),
      P'.rows d row = some (s, t) →
        st0.x d row () = rankExpertContribution P' E s t d (recvXOfState P'.numRanks f26.mem d (row, ())) := by
    intro d row s t hRow
    rw [hBridge.expertXEq d row,
        k25SendHead_preserves_evalLocalExperts P' E f26.mem run26sh d row,
        evalLocalExperts_eq_rankExpertContribution_of_k26 P' E f24.mem hK26Post d row s t hRow,
        hK26Post.1.2 d row s t hRow ()]
    rfl
  have hGen := deepep_cached_end_to_end_repaired_general P σ_k25 newPayload cap hcap
    (rankExpertContribution P' E) hK25 hnum25 run24 comp24 run26 comp26 run26sh comp26sh
    run27 comp27 st0 hBridge.headEq hBridge.tailEq hBridge.sendHeadEq hExpertMem
    hBridge.k28Start run28 comp28
  refine ⟨hGen.1, hGen.2.1, hGen.2.2.1, hGen.2.2.2.1, hGen.2.2.2.2.1, fun order hcov s t => ?_⟩
  obtain ⟨h1, h2⟩ := hGen.2.2.2.2.2 order hcov s t
  exact ⟨h1, h2, fun hdiv => h2.trans (sum_rankExpertContribution_eq_topk_sum P' hdiv E s t (newPayload s t))⟩

/-- UNSIGNED. **Symbolic cached end-to-end pipeline completeness (`#2600`):**
From ANY `P : DispatchParams`, ANY `newPayload`, ANY `cap > 0`, ANY `E`, and ANY initial state
`σ₀` with `σ₀.numRanks = P.numRanks`, there EXIST race-free completing runs of K23 → K25 followed
by the full cached pipeline K24 → K26 → K26 `send_head` → `E` → K27 → K28 delivering the exact
arbitrary-expert MoE output on `newPayload`. -/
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
      (st28 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.State
        (P.withPayload newPayload).numRanks (P.withPayload newPayload).numTokens cap Unit),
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
      VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.Reachable (P.withPayload newPayload).routing
        cap hcap (fun d s => (P.withPayload newPayload).startOffset s d)
        (mkCombineStartState (P.withPayload newPayload) cap E f26sh.mem f27.mem) st28 ∧
      VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.Complete st28 ∧
      K26CachedDispatchPost (P.withPayload newPayload) f24.mem f26 ∧
      (∀ s t,
        st28.out s t () =
          ∑ d ∈ (P.withPayload newPayload).routing.dest s t,
            rankExpertContribution (P.withPayload newPayload) E s t d (newPayload s t) ∧
        (P.numRanks ∣ P.numExperts →
          st28.out s t () = topkExpertEval (P.withPayload newPayload) E s t (newPayload s t))) := by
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
  let st0 := mkCombineStartState P' cap E f26sh.mem f27.mem
  have hBridge := mkCombineStartState_satisfies_bridge P' cap E f26sh.mem f27.mem
  have hAfter28 :=
    afterNotifyCombine_to_parametric P'.routing f27.mem st0 hK27End.2
      hBridge.headEq hBridge.tailEq hBridge.sendHeadEq
  have hLayout : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.RowLayout P'.routing
      (fun d s => P'.startOffset s d)
      (fun s d i => rankExpertContribution P' E s i.1 d (P'.payload s i.1)) st0 := by
    refine dispatch_with_expert_satisfies_rowLayout P' cap (recvXOfState P'.numRanks f26.mem)
      (rankExpertContribution P' E) hK26Post.1 st0 fun d row s t hRow => ?_
    rw [hBridge.expertXEq d row,
        k25SendHead_preserves_evalLocalExperts P' E f26.mem run26sh d row,
        evalLocalExperts_eq_rankExpertContribution_of_k26 P' E f24.mem hK26Post d row s t hRow,
        hK26Post.1.2 d row s t hRow ()]
    rfl
  have hK28 := VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.parametricCombine_correct
    P'.routing cap hcap (fun d s => P'.startOffset s d)
    (fun s' d i => rankExpertContribution P' E s' i.1 d (P'.payload s' i.1)) st0
    hAfter28 hLayout hBridge.k28Start
  obtain ⟨st28, run28, comp28⟩ := hK28.2.2.2 st0 Relation.ReflTransGen.refl
  have hE2E := deepep_cached_end_to_end_repaired P f23.mem newPayload cap hcap E
    hK25Post hnum25 run24 comp24 run26 comp26 run26sh comp26sh run27 comp27 st0 hBridge run28 comp28
  refine ⟨sched23, f23, sched25, f25, sched24, f24, sched26, f26, sched26sh, f26sh,
    sched27, f27, st28, run23, comp23, run25, comp25, run24, comp24, hdrf24,
    run26, comp26, hdrf26, run26sh, comp26sh, run27, comp27, hdrf27, run28, comp28,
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
  obtain ⟨-, hsum, htopk⟩ := hE2E.2.2.2.2.2 ord hcov s t
  exact ⟨hsum, htopk⟩

/-! ## 6. Pipeline Single-Change Negative Controls (K22, K23, K24, K25, K26, K27) -/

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

/-! ## 7. Zero-Binder Concrete Non-Vacuity Witnesses (Identity & Non-Identity Experts) -/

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

/-- UNSIGNED. **Zero-binder concrete non-vacuity witness (Full Pipeline, Identity Expert AND
Non-Identity Expert):**
Instantiates `deepep_end_to_end_repaired_completes` on `twoRankFixtureParams` (`threads := 256`,
`cap := 1`, starting from uninitialized garbage `999` `send_head` memory) for BOTH:
1. Identity expert `witnessExpertId` (`outputs = 11, 13, 21, 23`), AND
2. Non-identity expert `witnessExpertNonId` (`e ↦ (e + 2) * v + 1`, `outputs = 57/2, 40, 43, 117/2`),
proving every stage completes race-free and that every non-identity output differs from the
identity output. -/
theorem deepep_end_to_end_repaired_concrete_witness :
    (∃ (sched23 : Schedule) (f23 : Config K23PC)
       (sched25 : Schedule) (f25 : Config RingPC)
       (sched25sh : Schedule) (f25sh : Config K25SendHeadPC)
       (sched27 : Schedule) (f27 : Config K27PC)
       (st28_id : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.State 2 2 1 Unit),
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
       VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.Reachable twoRankFixtureParams.routing
         1 (Nat.zero_lt_one) (fun d s => twoRankFixtureParams.startOffset s d)
         (mkCombineStartState twoRankFixtureParams 1 witnessExpertId f25sh.mem f27.mem) st28_id ∧
       VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.Complete st28_id ∧
       st28_id.out 0 0 () = 11 ∧ st28_id.out 0 1 () = 13 ∧
       st28_id.out 1 0 () = 21 ∧ st28_id.out 1 1 () = 23) ∧
    (∃ (sched23 : Schedule) (f23 : Config K23PC)
       (sched25 : Schedule) (f25 : Config RingPC)
       (sched25sh : Schedule) (f25sh : Config K25SendHeadPC)
       (sched27 : Schedule) (f27 : Config K27PC)
       (st28_ni : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.State 2 2 1 Unit),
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
       VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.Reachable twoRankFixtureParams.routing
         1 (Nat.zero_lt_one) (fun d s => twoRankFixtureParams.startOffset s d)
         (mkCombineStartState twoRankFixtureParams 1 witnessExpertNonId f25sh.mem f27.mem) st28_ni ∧
       VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.Complete st28_ni ∧
       st28_ni.out 0 0 () = (57 : ℝ) / 2 ∧ st28_ni.out 0 1 () = 40 ∧
       st28_ni.out 1 0 () = 43 ∧ st28_ni.out 1 1 () = (117 : ℝ) / 2 ∧
       st28_ni.out 0 0 () ≠ 11 ∧ st28_ni.out 0 1 () ≠ 13 ∧
       st28_ni.out 1 0 () ≠ 21 ∧ st28_ni.out 1 1 () ≠ 23) := by
  have hdiv : twoRankFixtureParams.numRanks ∣ twoRankFixtureParams.numExperts := ⟨1, rfl⟩
  constructor
  · obtain ⟨s23, f23, s25, f25, s25sh, f25sh, s27, f27, st28,
      r23, c23, -, r25, c25, -, r25sh, c25sh, -, r27, c27, -, r28, c28, hout⟩ :=
      deepep_end_to_end_repaired_completes twoRankFixtureParams 256 (by omega) 1 (by omega)
        witnessExpertId (mkGarbageSendHeadState 2) rfl
    obtain ⟨h00, h01, h10, h11⟩ := fixture_topkExpertEval_id
    exact ⟨s23, f23, s25, f25, s25sh, f25sh, s27, f27, st28,
      r23, c23, r25, c25, r25sh, c25sh, r27, c27, r28, c28,
      (hout ⟨0, by decide⟩ ⟨0, by decide⟩).2 hdiv |>.trans h00,
      (hout ⟨0, by decide⟩ ⟨1, by decide⟩).2 hdiv |>.trans h01,
      (hout ⟨1, by decide⟩ ⟨0, by decide⟩).2 hdiv |>.trans h10,
      (hout ⟨1, by decide⟩ ⟨1, by decide⟩).2 hdiv |>.trans h11⟩
  · obtain ⟨s23, f23, s25, f25, s25sh, f25sh, s27, f27, st28,
      r23, c23, -, r25, c25, -, r25sh, c25sh, -, r27, c27, -, r28, c28, hout⟩ :=
      deepep_end_to_end_repaired_completes twoRankFixtureParams 256 (by omega) 1 (by omega)
        witnessExpertNonId (mkGarbageSendHeadState 2) rfl
    obtain ⟨h00, h01, h10, h11⟩ := fixture_topkExpertEval_nonId
    let st28' : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.State 2 2 1 Unit := st28
    have e00 : st28'.out 0 0 () = (57 : ℝ) / 2 :=
      (hout ⟨0, by decide⟩ ⟨0, by decide⟩).2 hdiv |>.trans h00
    have e01 : st28'.out 0 1 () = 40 :=
      (hout ⟨0, by decide⟩ ⟨1, by decide⟩).2 hdiv |>.trans h01
    have e10 : st28'.out 1 0 () = 43 :=
      (hout ⟨1, by decide⟩ ⟨0, by decide⟩).2 hdiv |>.trans h10
    have e11 : st28'.out 1 1 () = (117 : ℝ) / 2 :=
      (hout ⟨1, by decide⟩ ⟨1, by decide⟩).2 hdiv |>.trans h11
    exact ⟨s23, f23, s25, f25, s25sh, f25sh, s27, f27, st28',
      r23, c23, r25, c25, r25sh, c25sh, r27, c27, r28, c28,
      e00, e01, e10, e11,
      by rw [e00]; norm_num, by rw [e01]; norm_num,
      by rw [e10]; norm_num, by rw [e11]; norm_num⟩

/-- UNSIGNED. **Zero-binder concrete non-vacuity witness (Cached Pipeline, Non-Identity Expert):**
Instantiates `deepep_cached_end_to_end_repaired_completes` on `twoRankFixtureParams` with fresh
`witnessCachedPayload` (`111, 113, 121, 123`) and non-identity expert `witnessExpertNonId`
(`outputs = 557/2, 340, 243, 617/2`) while preserving cached `recv_topk_idx`, `recv_topk_weights`,
and `rank_prefix_matrix`. -/
theorem deepep_cached_end_to_end_repaired_concrete_witness :
    ∃ (sched23 : Schedule) (f23 : Config K23PC)
      (sched25 : Schedule) (f25 : Config RingPC)
      (sched24 : Schedule) (f24 : Config K24PC)
      (sched26 : Schedule) (f26 : Config RingPC)
      (sched26sh : Schedule) (f26sh : Config K25SendHeadPC)
      (sched27 : Schedule) (f27 : Config K27PC)
      (st28 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.State 2 2 1 Unit),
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
      VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.Reachable
        (twoRankFixtureParams.withPayload witnessCachedPayload).routing 1 (Nat.zero_lt_one)
        (fun d s => (twoRankFixtureParams.withPayload witnessCachedPayload).startOffset s d)
        (mkCombineStartState (twoRankFixtureParams.withPayload witnessCachedPayload) 1
          witnessExpertNonId f26sh.mem f27.mem) st28 ∧
      VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.Complete st28 ∧
      K26CachedDispatchPost (twoRankFixtureParams.withPayload witnessCachedPayload) f24.mem f26 ∧
      st28.out 0 0 () = (557 : ℝ) / 2 ∧ st28.out 0 1 () = 340 ∧
      st28.out 1 0 () = 243 ∧ st28.out 1 1 () = (617 : ℝ) / 2 := by
  have hdiv : twoRankFixtureParams.numRanks ∣ twoRankFixtureParams.numExperts := ⟨1, rfl⟩
  obtain ⟨s23, f23, s25, f25, s24, f24, s26, f26, s26sh, f26sh, s27, f27, st28,
    r23, c23, r25, c25, r24, c24, -, r26, c26, -, r26sh, c26sh, r27, c27, -,
    r28, c28, hK26Post, hout⟩ :=
    deepep_cached_end_to_end_repaired_completes twoRankFixtureParams witnessCachedPayload
      1 (by omega) witnessExpertNonId (mkGarbageSendHeadState 2) rfl
  obtain ⟨h00, h01, h10, h11⟩ := fixture_topkExpertEval_cached_nonId
  exact ⟨s23, f23, s25, f25, s24, f24, s26, f26, s26sh, f26sh, s27, f27, st28,
    r23, c23, r25, c25, r24, c24, r26, c26, r26sh, c26sh, r27, c27, r28, c28, hK26Post,
    (hout ⟨0, by decide⟩ ⟨0, by decide⟩).2 hdiv |>.trans h00,
    (hout ⟨0, by decide⟩ ⟨1, by decide⟩).2 hdiv |>.trans h01,
    (hout ⟨1, by decide⟩ ⟨0, by decide⟩).2 hdiv |>.trans h10,
    (hout ⟨1, by decide⟩ ⟨1, by decide⟩).2 hdiv |>.trans h11⟩

/-! ## 8. Axiom & Trust-Assumption Audits (Every Public Theorem) -/

#axiomsClean moeCombine_of_moeDispatch_general
#axiomsClean moeCombine_token_general
#axiomsClean moeCombine_of_moeDispatch_general_identity
#axiomsClean repairedK22_computes_layout
#axiomsClean neg_k22_droppedBarrier_breaks_visibility
#axiomsClean rankExpertContribution_id
#axiomsClean sum_rankExpertContribution_eq_topk_sum
#axiomsClean readIntCell_of_int
#axiomsClean evalLocalExperts_eq_rankExpertContribution_of_k25
#axiomsClean evalLocalExperts_eq_rankExpertContribution_of_k26
#axiomsClean k25SendHead_preserves_evalLocalExperts
#axiomsClean dispatchParams_pos_routeToken_eq
#axiomsClean dispatch_with_expert_satisfies_rowLayout
#axiomsClean ringLaunch_run_numRanks
#axiomsClean mkCombineStartState_satisfies_bridge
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
info: Trust assumptions used by repairedK22_computes_layout:
  none
-/
#guard_msgs in #print_trust_assumptions repairedK22_computes_layout

/--
info: Trust assumptions used by neg_k22_droppedBarrier_breaks_visibility:
  none
-/
#guard_msgs in #print_trust_assumptions neg_k22_droppedBarrier_breaks_visibility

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
info: Trust assumptions used by dispatchParams_pos_routeToken_eq:
  none
-/
#guard_msgs in #print_trust_assumptions dispatchParams_pos_routeToken_eq

/--
info: Trust assumptions used by dispatch_with_expert_satisfies_rowLayout:
  none
-/
#guard_msgs in #print_trust_assumptions dispatch_with_expert_satisfies_rowLayout

/--
info: Trust assumptions used by ringLaunch_run_numRanks:
  none
-/
#guard_msgs in #print_trust_assumptions ringLaunch_run_numRanks

/--
info: Trust assumptions used by mkCombineStartState_satisfies_bridge:
  none
-/
#guard_msgs in #print_trust_assumptions mkCombineStartState_satisfies_bridge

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
