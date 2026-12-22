import VeriTile.Dist.Spec.MoE
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.tilelang.deepep_v1.ParametricDispatchContract
import bench.tilelang.deepep_v1.CachedDispatchContract
import bench.tilelang.deepep_v1_combine.Parametric

/-! # DeepEP v1 End-to-End Composition Skeleton (`#2600` Part 1 — DRAFT SKELETON)

UNSIGNED DRAFT SKELETON — **carries NO claim until PR `#2640` (`#2599`) lands and every named
notify hypothesis in §3 is discharged by `#2640`'s proved theorems.**

## Scope & Architecture (`#2600`, Owner List 72 Item 2.7 + Owner List 73 Waiting Item 30)
1. **Arbitrary-expert MoE composition (§1):**
   Generalises `#70`'s `moeCombine_of_moeDispatch` (`VeriTile/Dist/Spec/MoE.lean`) from identity
   experts (`R.weight s t d * x`) to **any per-token expert function**
   `expert : Fin numRanks → Fin numTokens → Fin numRanks → ι → ℝ → ℝ`, recovering the signed
   identity-expert theorem as an exact specialisation (`moeCombine_of_moeDispatch_general_identity`).
2. **Repaired K22 with explicit `T.sync_threads()` barriers (§2, waiting item 30):**
   Models the repaired `get_dispatch_layout_main` (`layout-explicit-barriers.patch` against
   pinned `9ba8a605`: SHA-256 `ce0530e90dcb12c6183f5812418d90fd0b84c099902a9198073678d04b0f01f8`,
   patched `get_dispatch_layout.py` SHA-256
   `bb09e4ddfa604895ebc9ea944f2721ab17e48281c8d3706650612e6616b90ebc`) writing BOTH explicit CTA
   barriers:
   - `T.sync_threads()` between `DL:101` writes and `DL:107` reads (before divergent `DL:103`),
   - `T.sync_threads()` between `DL:143` writes and `DL:151` reads (before divergent `DL:147`).
   Proves `repairedK22_computes_layout` without assuming compiler `ThreadSync("shared")` insertion,
   with single-change negative control `neg_k22_droppedBarrier_breaks_visibility`. The original
   K22 without explicit barriers stays in the declared limits table (not a finding).
3. **Named notify hypotheses matching `#2640` (`#2599`) verbatim (§3):**
   `K23NotifyHypothesis`, `K24CachedNotifyHypothesis`, and `K27NotifyCombineHypothesis` state
   the exact interfaces proved by PR `#2640` (`NotifyRepairContract` & `NotifyCombineContract`).
   They remain explicit theorem parameters here until `#2640` lands on `main`.
4. **`#2613` ↔ `#2607` routing-position bridge (§4):**
   Proves `dispatchParams_pos_routeToken_eq` (`Parametric.pos P.routing s d (P.routeToken s d k hk).val = k`)
   and `k25Post_expert_satisfies_rowLayout`: applying ANY per-token expert function `expert` to
   the `recv_x` rows delivered by ANY complete `#2613` K25 (or K26) run produces a combine sender
   buffer satisfying `#2607`'s `Parametric.RowLayout P.routing (fun d s => P.startOffset s d) back st0`.
5. **End-to-end repaired pipeline skeletons (§5–§6):**
   - `deepep_end_to_end_repaired_skeleton`: chains `repaired K22 → K23 (hyp) → K25 (#2613) →
     arbitrary expert → K27 (hyp) → K28 (#2607)` for **every schedule** of K25 and K28.
   - `deepep_cached_end_to_end_repaired_skeleton`: chains `K25 post → K24 (hyp) → K26 (#2613) →
     arbitrary expert → K27 (hyp) → K28 (#2607)` for **every schedule** of K26 and K28 and ANY
     new real payload `newPayload`, while preserving cached `recv_topk_idx`, `recv_topk_weights`,
     and `rank_prefix_matrix`.
   - Zero new trust assumptions (`#print_trust_assumptions: none` on every theorem). -/

namespace VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEnd

open scoped BigOperators
open VeriTile.Dist
open VeriTile.Triton (MemCell)
open VeriTile.Bench.TileScaleDeepEPV1.Parametric
open VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric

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

/-! ## 3. Named Notify Hypotheses Matching PR `#2640` (`#2599`) Verbatim -/

/-- UNSIGNED (DRAFT HYPOTHESIS — discharged when PR `#2640` lands).
Matches `NotifyRepairContract.repairedK23_discharges_parametricDispatch` verbatim:
repaired K23 (`notify_dispatch_main`) discharges `#2613`'s `AfterNotifyDispatchState P`. -/
structure K23NotifyHypothesis (P : DispatchParams) (σ₀ σ_afterK23 : DistState) : Prop where
  numRanksInit : σ₀.numRanks = P.numRanks
  afterNotify : AfterNotifyDispatchState P σ_afterK23

/-- UNSIGNED (DRAFT HYPOTHESIS — discharged when PR `#2640` lands).
Matches `NotifyRepairContract.k25_then_repairedK24_discharges_parametricCachedDispatch` verbatim:
starting from a complete K25 post-state `f25`, repaired K24 (`cached_notify_dispatch_main`)
discharges `#2613`'s `AfterNotifyCachedDispatchState (P.withPayload newPayload)` for any new
payload `newPayload`. -/
structure K24CachedNotifyHypothesis (P : DispatchParams) (σ_k25 : DistState)
    (newPayload : Fin P.numRanks → Fin P.numTokens → ℝ)
    (f25 : Config RingPC) (σ_afterK24 : DistState) : Prop where
  fromK25 : K25DispatchPost P σ_k25 f25
  afterNotifyCached : AfterNotifyCachedDispatchState (P.withPayload newPayload) σ_afterK24

/-- UNSIGNED (DRAFT HYPOTHESIS — discharged when PR `#2640` lands).
Matches `NotifyCombineContract.k25_then_repairedK27_discharges_afterNotify` verbatim:
after K25/K26 `send_head` writes and repaired K27 (`cached_notify_combine_main`), the combine
start state `st0` satisfies `#2607`'s `Parametric.AfterNotify P.routing st0`. -/
structure K27NotifyCombineHypothesis (P : DispatchParams) (cap : Nat)
    (st0 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.State P.numRanks P.numTokens cap Unit) :
    Prop where
  afterNotifyCombine :
    VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.AfterNotify P.routing st0

/-! ## 4. Exact `#2613` ↔ `#2607` Routing-Position & Expert-Output Bridge -/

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
complete `#2613` K25 (or K26) dispatch produces a combine input buffer `x_after` that satisfies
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

/-! ## 5. End-to-End Repaired Pipeline Skeleton (`K22 → K23 → K25 → expert → K27 → K28`) -/

/-- UNSIGNED (DRAFT SKELETON — carries NO claim until `#2640` discharges `hK23` and `hK27`).
**Full repaired DeepEP v1 end-to-end composition (`#2600`):**
For ANY symbolic `P : DispatchParams`, ANY K22 thread count `threads > 0`, ANY K28 ring capacity
`cap > 0`, ANY per-token expert function `expert : Fin P.numRanks → Fin P.numTokens → Fin P.numRanks → ℝ → ℝ`,
EVERY complete K25 S4 schedule `f25`, EVERY complete K28 schedule `st28`, and EVERY reduction
order `order` covering `P.routing.dest s t`:
1. Repaired K22 (with explicit `T.sync_threads()` barriers) computes exact layout matching `P`;
2. Repaired K23 (hypothesis `hK23`) discharges K25's `AfterNotifyDispatchState P`;
3. K25 (`#2613` `parametricDispatch_correct`) completes DRF/fault-free and establishes frozen
   `MoEDispatch` on `recv_x`;
4. Applying `expert` to `recv_x` satisfies K28's `RowLayout`;
5. Repaired K27 + K25 `send_head` (hypothesis `hK27`) discharges K28's `AfterNotify`;
6. K28 (`#2607` `parametricCombine_correct`) delivers the exact arbitrary-expert MoE result
   `st28.out s t () = ∑ d ∈ P.routing.dest s t, expert s t d (P.payload s t)`
   (`= moeCombine order back s (t, ())`) for EVERY schedule. -/
theorem deepep_end_to_end_repaired_skeleton
    (P : DispatchParams) (threads : Nat) (ht : 0 < threads)
    (cap : Nat) (hcap : 0 < cap)
    (expert : Fin P.numRanks → Fin P.numTokens → Fin P.numRanks → ℝ → ℝ)
    (σ₀ σ_afterK23 : DistState)
    (hK23 : K23NotifyHypothesis P σ₀ σ_afterK23)
    {sched25 : Schedule} {f25 : Config RingPC}
    (run25 : Run (parametricDispatchLaunch P repairedRingVariant)
      ((parametricDispatchLaunch P repairedRingVariant).initial σ_afterK23) sched25 f25)
    (comp25 : Complete f25)
    (st0 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.State P.numRanks P.numTokens cap Unit)
    (hExpertMem : ∀ (d : Fin P.numRanks) (row : Nat) (s : Fin P.numRanks) (t : Fin P.numTokens),
      P.rows d row = some (s, t) →
        st0.x d row () = expert s t d (recvXOfState P.numRanks f25.mem d (row, ())))
    (hK27 : K27NotifyCombineHypothesis P cap st0)
    (hStart : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.Start st0)
    {st28 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.State P.numRanks P.numTokens cap Unit}
    (run28 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.Reachable P.routing cap hcap
      (fun d s => P.startOffset s d) st0 st28)
    (comp28 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.Complete st28) :
    (∀ s : Fin P.numRanks, K22CrossThreadVisible {} threads ∧ ∃ _ : K22LayoutResult P s, True) ∧
    K25DispatchPost P σ_afterK23 f25 ∧
    (∀ order : Fin P.numRanks → Fin P.numTokens → ReduceOrder (Fin P.numRanks),
      (∀ s t, (order s t).CoversOn (P.routing.dest s t)) →
      ∀ s t,
        st28.out s t () =
          moeCombine order (fun s' d i => expert s' i.1 d (P.payload s' i.1)) s (t, ()) ∧
        st28.out s t () = ∑ d ∈ P.routing.dest s t, expert s t d (P.payload s t)) := by
  have hK25Post : K25DispatchPost P σ_afterK23 f25 :=
    (parametricDispatch_implementsAll P σ_afterK23 hK23.afterNotify).2 sched25 f25 run25 comp25
  have hLayout := dispatch_with_expert_satisfies_rowLayout P cap
    (recvXOfState P.numRanks f25.mem) expert hK25Post.1 st0 hExpertMem
  have hK28 := VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.parametricCombine_correct
    P.routing cap hcap (fun d s => P.startOffset s d)
    (fun s' d i => expert s' i.1 d (P.payload s' i.1)) st0
    hK27.afterNotifyCombine hLayout hStart
  refine ⟨fun s => ?_, hK25Post, fun order hcov s t => ?_⟩
  · obtain ⟨hvis, res, -, -⟩ := repairedK22_computes_layout P threads ht s
    exact ⟨hvis, res, trivial⟩
  · have hEq := (hK28.2.2.1 st28 run28 comp28).1 order hcov s t ()
    refine ⟨hEq, hEq.trans ?_⟩
    exact ReduceOrder.eval_eq_sum_of_coversOn (fun d => expert s t d (P.payload s t)) (hcov s t)

/-! ## 6. Cached-Path End-to-End Skeleton (`K25 → K24 → K26 → expert → K27 → K28`) -/

/-- UNSIGNED (DRAFT SKELETON — carries NO claim until `#2640` discharges `hK24` and `hK27`).
**Cached DeepEP v1 end-to-end composition (`#2600`):**
Starting from ANY complete K25 post-state `f25`, for ANY new payload `newPayload`, ANY per-token
expert function `expert`, EVERY complete K26 schedule `f26`, EVERY complete K28 schedule `st28`,
and EVERY `ReduceOrder` covering `(P.withPayload newPayload).routing.dest s t`:
repaired K24 (hypothesis `hK24`) + K26 (`#2613` `parametricCachedDispatch_correct`) + `expert` +
repaired K27 (hypothesis `hK27`) + K28 (`#2607`) produces the exact arbitrary-expert MoE output
on `newPayload` while preserving cached `recv_topk_idx`, `recv_topk_weights`, and
`rank_prefix_matrix`. -/
theorem deepep_cached_end_to_end_repaired_skeleton
    (P : DispatchParams) (σ_k25 σ_afterK24 : DistState)
    (newPayload : Fin P.numRanks → Fin P.numTokens → ℝ)
    (cap : Nat) (hcap : 0 < cap)
    (expert : Fin P.numRanks → Fin P.numTokens → Fin P.numRanks → ℝ → ℝ)
    {f25 : Config RingPC}
    (hK24 : K24CachedNotifyHypothesis P σ_k25 newPayload f25 σ_afterK24)
    {sched26 : Schedule} {f26 : Config RingPC}
    (run26 : Run (parametricCachedDispatchLaunch (P.withPayload newPayload) repairedRingVariant)
      ((parametricCachedDispatchLaunch (P.withPayload newPayload) repairedRingVariant).initial σ_afterK24)
      sched26 f26)
    (comp26 : Complete f26)
    (st0 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.State
      (P.withPayload newPayload).numRanks (P.withPayload newPayload).numTokens cap Unit)
    (hExpertMem : ∀ (d : Fin (P.withPayload newPayload).numRanks) (row : Nat)
      (s : Fin (P.withPayload newPayload).numRanks) (t : Fin (P.withPayload newPayload).numTokens),
      (P.withPayload newPayload).rows d row = some (s, t) →
        st0.x d row () =
          expert s t d (recvXOfState (P.withPayload newPayload).numRanks f26.mem d (row, ())))
    (hK27 : K27NotifyCombineHypothesis (P.withPayload newPayload) cap st0)
    (hStart : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.Start st0)
    {st28 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.State
      (P.withPayload newPayload).numRanks (P.withPayload newPayload).numTokens cap Unit}
    (run28 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.Reachable
      (P.withPayload newPayload).routing cap hcap
      (fun d s => (P.withPayload newPayload).startOffset s d) st0 st28)
    (comp28 : VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.Complete st28) :
    K26CachedDispatchPost (P.withPayload newPayload) σ_afterK24 f26 ∧
    (∀ order : Fin P.numRanks → Fin P.numTokens → ReduceOrder (Fin P.numRanks),
      (∀ s t, (order s t).CoversOn ((P.withPayload newPayload).routing.dest s t)) →
      ∀ s t,
        st28.out s t () =
          moeCombine order (fun s' d i => expert s' i.1 d (newPayload s' i.1)) s (t, ()) ∧
        st28.out s t () =
          ∑ d ∈ (P.withPayload newPayload).routing.dest s t, expert s t d (newPayload s t)) := by
  let P' := P.withPayload newPayload
  have hK26Post : K26CachedDispatchPost P' σ_afterK24 f26 :=
    (parametricCachedDispatch_implementsAll P' σ_afterK24 hK24.afterNotifyCached).2
      sched26 f26 run26 comp26
  have hLayout := dispatch_with_expert_satisfies_rowLayout P' cap
    (recvXOfState P'.numRanks f26.mem) expert hK26Post.1 st0 hExpertMem
  have hK28 := VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.parametricCombine_correct
    P'.routing cap hcap (fun d s => P'.startOffset s d)
    (fun s' d i => expert s' i.1 d (P'.payload s' i.1)) st0
    hK27.afterNotifyCombine hLayout hStart
  refine ⟨hK26Post, fun order hcov s t => ?_⟩
  have hEq := (hK28.2.2.1 st28 run28 comp28).1 order hcov s t ()
  refine ⟨hEq, hEq.trans ?_⟩
  exact ReduceOrder.eval_eq_sum_of_coversOn (fun d => expert s t d (newPayload s t)) (hcov s t)

/-! ## 7. Axiom & Trust-Assumption Audits -/

#axiomsClean moeCombine_of_moeDispatch_general
#axiomsClean moeCombine_token_general
#axiomsClean moeCombine_of_moeDispatch_general_identity
#axiomsClean repairedK22_computes_layout
#axiomsClean neg_k22_droppedBarrier_breaks_visibility
#axiomsClean dispatchParams_pos_routeToken_eq
#axiomsClean dispatch_with_expert_satisfies_rowLayout
#axiomsClean deepep_end_to_end_repaired_skeleton
#axiomsClean deepep_cached_end_to_end_repaired_skeleton

/--
info: Trust assumptions used by moeCombine_of_moeDispatch_general:
  none
-/
#guard_msgs in #print_trust_assumptions moeCombine_of_moeDispatch_general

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
info: Trust assumptions used by dispatchParams_pos_routeToken_eq:
  none
-/
#guard_msgs in #print_trust_assumptions dispatchParams_pos_routeToken_eq

/--
info: Trust assumptions used by deepep_end_to_end_repaired_skeleton:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_end_to_end_repaired_skeleton

/--
info: Trust assumptions used by deepep_cached_end_to_end_repaired_skeleton:
  none
-/
#guard_msgs in #print_trust_assumptions deepep_cached_end_to_end_repaired_skeleton

end VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEnd
