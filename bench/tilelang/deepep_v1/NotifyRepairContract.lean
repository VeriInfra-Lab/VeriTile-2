import VeriTile.Dist.HB
import VeriTile.Dist.Judgment
import VeriTile.Dist.Roster
import VeriTile.Dist.Slice
import VeriTile.Dist.Protocol.Basic
import VeriTile.Dist.Spec.MoE
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.tilelang.deepep_v1.Kernels
import bench.tilelang.deepep_v1.ParametricDispatchContract
import bench.tilelang.deepep_v1.CachedDispatchContract
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Finset.Card
import Mathlib.Tactic.FinCases

/-! # DeepEP v1 Repaired Notify Path (K23, K24) & K25/K26 `send_head` (`#2599`)

Fully symbolic S4 contracts (parametric in `numRanks`, `numTokens`, `numExperts`, `topK`,
and arbitrary routing `R : MoERouting numRanks numTokens`) for:
1. **Repaired `T.barrier_blocks` exit acquire (`E-TS19` repair, `notify-barrier-acquire.patch`):**
   upgrades the `.plain` exit wait of `Rows.TileScale.«barrier_blocks»` (`DD:70, 99, 208`) to
   `.atomic .sys .acquire`, establishing cross-rank `SyncEdge` and `RoundEdge` (contrasted
   directly with unrepaired `.plain` exit having neither). For every `0 < numRanks`,
   `repairedK23_barrier1_matches_lower`, `repairedK23_barrier2_matches_lower`,
   `repairedK24_barrier_matches_lower`, and (in `NotifyCombineContract.lean`)
   `repairedK27_barrier_matches_lower` prove that `repairedBarrierBlocksLower` returns the exact
   `.bump`/`.wait` event pair emitted by `repairedK23Launch`, `repairedK24Launch`, and
   `repairedK27Launch` at each repaired barrier site (`DD:70, 99, 208`, `DC:39`).
2. **Repaired K23 (`notify_dispatch_main`, `DD:37–120`):** exchanges per-rank counts,
   synchronizes via repaired `T.barrier_blocks` (`DD:70`), computes inclusive prefix sums
   `rank_prefix_matrix[s, d] = endOffset R s d`, zeroes all four channel control words
   (`channel_{start_offset,end_offset,head_idx,tail_idx}`), and synchronizes via repaired
   `T.barrier_blocks` (`DD:99`). Discharges `AfterNotifyDispatchState` unconditionally
   (`SoundLaunch`, `DRF`, `¬ Fault`, `CanCompleteFromEveryPrefix`, `Completes`,
   `ImplementsAll`, plus cross-rank `HB` visibility) with single-change negative controls
   for dropped exit acquire (`¬ DRF`, where K23's post-`DD:70` read `readPrefix` is a real
   source read) and non-symmetric heap (`¬ Safe`).
3. **Repaired K24 (`cached_notify_dispatch_main`, `DD:192–210`):** zeroes the four channel
   control words while preserving `rank_prefix_matrix`, `recv_topk_idx`, `recv_topk_weights`,
   and all other non-control memory (`repairedK24_frame`, `AfterNotifyCachedDispatchFrame`),
   followed by repaired `T.barrier_blocks` (`DD:208`). Discharges the one-state cached-values
   predicate `AfterNotifyCachedDispatchState` (from prior cached metadata with arbitrary/dirty
   channel control words) unconditionally, with negative controls for dropped exit acquire
   (`¬ HB` and post-barrier peer-probe `¬ DRF`) and non-symmetric heap (`¬ Safe`).
   Note on `neg_k24_droppedExitAcquire_not_drf`: it is proved on `k24PeerProbeLaunch`, which
   appends a post-barrier peer load not present in K24 itself (representing the consumer in the
   next kernel); without that probe harness, K24 touches only own-rank cells, so within isolated
   K24 the barrier-exit repair matters only through that consumer harness (in contrast to K23's
   `neg_k23_droppedExitAcquire_not_drf`, whose post-`DD:70` read `readPrefix` is a real source
   read).
4. **K25/K26 `send_head` writer (`DD:347–349`, `DD:616`):** models EVERY `(s, t, d)` store in
   `T.if_then_else(is_token_in_rank[...], cached_channel_tail_idx, -1)` — writing
   `(pos R s d t : Int)` on routed tokens and `(-1 : Int)` on unrouted tokens — proves the exact
   one-channel identity (`cached_channel_tail_idx = pos R s d t`) by induction on `t`, and
   packages an unconditional S4 launch (`k25SendHeadLaunch`) discharging
   `PostDispatchSendHeadState` from ANY initial state `σ₀` with `σ₀.numRanks = numRanks`
   (no `InitSendHeadNeg` premise; matches `torch.empty` at `DD:841`) while preserving all
   non-`send_head` memory.

## Fixed in this model
- **Single-channel geometry (`num_sms = 2`):** one channel (`channel = 0`), with one CTA
  per rank (`notifyAgent r := .cta ⟨r.val, [0]⟩`, `gridRank _ := 1`) for K23/K24 and one
  warp group per `(src, dst)` peer pair (`sendHeadGroup s d := .group ⟨s.val, [0]⟩ d.val`)
  for K25/K26 `send_head`.
- **Singleton S4 event steps:** every transition emits one S4 event (`t = []`) on
  `idleSegment a`, with `reach := .global` and zero asynchronous `Transfer`s (zero
  `CountingEdge`s; cross-rank barrier ordering uses `RoundEdge` exclusively).
- **Barrier counter abstraction:** `T.barrier_blocks` is modeled on rendezvous counter
  `.rendezvous 2` (`4 * 0 + 2`) with cumulative thresholds `1 * numRanks` and
  `2 * numRanks`; `T.sync_blocks` (`DD:61, 201`) carries no ordering and is not relied on.
  The per-thread acquire load (`T.ld(barrier_signal[tx], barrier_acq, sem="acquire", scope="sys")`)
  and following `T.sync_threads()` in `notify-barrier-acquire.patch` are folded into one
  CTA-level acquire wait (A5(a) granularity); this folding is not proved and is part of the
  `#2610` source-link gap.
- **Unbounded integer/natural cell carriers:** `Nat` cells hold counts, prefix offsets,
  and zeroed channel control words; `Int` cells hold `send_head` entries; per-expert
  counts are summarized into `MoERouting` (`routingOfTopK`).
- **Direct `#2613` bridge (item 2.3 premise drop):** this module imports
  `ParametricDispatchContract.lean` and `CachedDispatchContract.lean` directly, aligns every
  address formula (`startOff`, `endOff`, `headAddr`, `tailAddr`, `rankPrefixAddr`,
  `recvTopkIdxAddr`, `recvTopkWeightAddr`), proves `count P.routing = P.routeLen`,
  `prefixSum P.routing = P.startOffset`, and `endOffset P.routing = P.endOffset`, and directly
  discharges `#2613`'s `Parametric.AfterNotifyDispatchState P` (from repaired K23) and
  `Parametric.AfterNotifyCachedDispatchState P` (from repaired K24, including after any complete
  K25 run via `k25_then_repairedK24_parametricCachedDispatch_correct`), dropping the after-notify
  premises of `Parametric.parametricDispatch_correct` and
  `Parametric.parametricCachedDispatch_correct`.

## Repaired source patch & no proved link to pinned source / `#2610`
- Explicit unified diff against pinned `9ba8a605`:
  `bench/tilelang/deepep_v1/notify-barrier-acquire.patch`
  (SHA-256 `de91769e064af4d461a89f97db0f2182564d5c09b34af5aae048845b468f5bea`;
  patched `intranode/dispatch.py` SHA-256
  `8fa323d155998722f95ebb938d72234ddc8d74f12c1ba95a3000b981d4bb8edb`),
  verified by `bench/tilelang/deepep_v1/check_sources.py`.
- TileScale front-end admission (`#1606`) is owner-deferred, and there is **no proved
  translation link (`#2610`)** from the pinned Python source
  `tile-ai/tilescale@9ba8a605d347f600a95d0275e2639cb00122c084`
  (`examples/distributed/deepseek_deepep/intranode/dispatch.py`, `DD:37–120`, `DD:192–210`,
  `DD:347–349`, `DD:616`, `DD:841`, or the patched variant) to the hand-written Lean launches
  in this file.
- Unrepaired K23/K24 at `9ba8a605` remain stated boundaries under E-TS19; the positive
  theorems in this module apply to the **repaired** variant with an explicit system-scope
  acquire after `T.barrier_blocks` exit. -/

namespace VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract

open VeriTile.Dist
open VeriTile.Dist.Protocol
open VeriTile.Triton (MemCell)
open VeriTile.Bench.TileScaleDeepEPV1
open scoped BigOperators

/-! ## 1. Routing, Offsets, Addresses, and Exact `#2613` / `#2607` Interfaces -/

/-- Number of local experts per rank under block expert ownership (`DD:261, 379–386`). -/
def numLocalExperts (numRanks numExperts : Nat) : Nat := numExperts / numRanks

/-- Block expert ownership (`DD:261, 379–386`): rank `d` owns expert `e` iff
`d * numLocalExperts ≤ e < (d + 1) * numLocalExperts`. -/
def ownsExpert (numRanks numExperts : Nat) (d : Fin numRanks) (e : Fin numExperts) : Prop :=
  d.val * numLocalExperts numRanks numExperts ≤ e.val ∧
    e.val < (d.val + 1) * numLocalExperts numRanks numExperts

instance (numRanks numExperts : Nat) (d : Fin numRanks) (e : Fin numExperts) :
    Decidable (ownsExpert numRanks numExperts d e) := by
  unfold ownsExpert; infer_instance

/-- Derive a `MoERouting numRanks numTokens` from per-token `topK` expert indices and
gate weights using block expert ownership (`DD:261, 379–386`). -/
noncomputable def routingOfTopK (numRanks numTokens numExperts topK : Nat)
    (topkIdx : Fin numRanks → Fin numTokens → Fin topK → Fin numExperts)
    (topkWeight : Fin numRanks → Fin numTokens → Fin topK → ℝ) :
    MoERouting numRanks numTokens where
  dest s t := Finset.univ.filter fun d : Fin numRanks =>
    ∃ k : Fin topK, ownsExpert numRanks numExperts d (topkIdx s t k)
  weight s t d :=
    ∑ k ∈ Finset.univ.filter (fun k : Fin topK => ownsExpert numRanks numExperts d (topkIdx s t k)),
      topkWeight s t k

theorem routingOfTopK_mem_dest (numRanks numTokens numExperts topK : Nat)
    (topkIdx : Fin numRanks → Fin numTokens → Fin topK → Fin numExperts)
    (topkWeight : Fin numRanks → Fin numTokens → Fin topK → ℝ)
    (s d : Fin numRanks) (t : Fin numTokens) :
    d ∈ (routingOfTopK numRanks numTokens numExperts topK topkIdx topkWeight).dest s t ↔
      ∃ k : Fin topK, ownsExpert numRanks numExperts d (topkIdx s t k) := by
  simp [routingOfTopK]

/-- Count of tokens `t' < t` on source rank `s` routed to destination rank `d`
(matching `#2607`'s `pos R s d t`). -/
def pos {n T : Nat} (R : MoERouting n T) (s d : Fin n) (t : Nat) : Nat :=
  (Finset.univ.filter fun t' : Fin T => t'.val < t ∧ d ∈ R.dest s t').card

/-- Total number of tokens on source rank `s` routed to destination rank `d`
(matching `#2607`'s `count R s d := pos R s d T`). -/
def count {n T : Nat} (R : MoERouting n T) (s d : Fin n) : Nat :=
  pos R s d T

theorem pos_zero {n T : Nat} (R : MoERouting n T) (s d : Fin n) :
    pos R s d 0 = 0 := by
  simp [pos]

theorem pos_succ {n T : Nat} (R : MoERouting n T) (s d : Fin n) (t : Nat) :
    pos R s d (t + 1) =
      pos R s d t + (if h : t < T then if d ∈ R.dest s ⟨t, h⟩ then 1 else 0 else 0) := by
  unfold pos
  by_cases ht : t < T
  · by_cases hd : d ∈ R.dest s ⟨t, ht⟩
    · have hset :
          Finset.univ.filter (fun t' : Fin T => t'.val < t + 1 ∧ d ∈ R.dest s t') =
            insert ⟨t, ht⟩ (Finset.univ.filter fun t' : Fin T => t'.val < t ∧ d ∈ R.dest s t') := by
        ext x
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert]
        constructor
        · rintro ⟨hlt, hmem⟩
          by_cases hx : x.val = t
          · exact Or.inl (Fin.ext hx)
          · exact Or.inr ⟨by omega, hmem⟩
        · rintro (rfl | ⟨hlt, hmem⟩)
          · exact ⟨Nat.lt_succ_self t, hd⟩
          · exact ⟨by omega, hmem⟩
      rw [hset, Finset.card_insert_of_notMem]
      · simp [ht, hd]
      · simp
    · have hset :
          Finset.univ.filter (fun t' : Fin T => t'.val < t + 1 ∧ d ∈ R.dest s t') =
            Finset.univ.filter (fun t' : Fin T => t'.val < t ∧ d ∈ R.dest s t') := by
        ext x
        simp only [Finset.mem_filter, Finset.mem_univ, true_and]
        constructor
        · rintro ⟨hlt, hmem⟩
          refine ⟨?_, hmem⟩
          by_contra hge
          have hx : x = ⟨t, ht⟩ := Fin.ext (by simp only; omega)
          exact hd (hx ▸ hmem)
        · rintro ⟨hlt, hmem⟩
          exact ⟨by omega, hmem⟩
      rw [hset]
      simp [ht, hd]
  · have hset :
        Finset.univ.filter (fun t' : Fin T => t'.val < t + 1 ∧ d ∈ R.dest s t') =
          Finset.univ.filter (fun t' : Fin T => t'.val < t ∧ d ∈ R.dest s t') := by
      ext x
      simp only [Finset.mem_filter, Finset.mem_univ, true_and]
      have := x.isLt
      constructor <;> rintro ⟨_, hmem⟩ <;> exact ⟨by omega, hmem⟩
    rw [hset]
    simp [ht]

theorem pos_succ_of_mem {n T : Nat} (R : MoERouting n T) (s d : Fin n) (t : Fin T)
    (h : d ∈ R.dest s t) : pos R s d (t.val + 1) = pos R s d t.val + 1 := by
  rw [pos_succ]
  simp [t.isLt, h]

theorem pos_succ_of_not_mem {n T : Nat} (R : MoERouting n T) (s d : Fin n) (t : Fin T)
    (h : d ∉ R.dest s t) : pos R s d (t.val + 1) = pos R s d t.val := by
  rw [pos_succ]
  simp [t.isLt, h]

theorem pos_mono {n T : Nat} (R : MoERouting n T) (s d : Fin n) {a b : Nat} (hab : a ≤ b) :
    pos R s d a ≤ pos R s d b := by
  unfold pos
  apply Finset.card_le_card
  intro x hx
  simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hx ⊢
  exact ⟨by omega, hx.2⟩

theorem pos_le_count {n T : Nat} (R : MoERouting n T) (s d : Fin n) (t : Nat) :
    pos R s d t ≤ count R s d := by
  unfold count pos
  apply Finset.card_le_card
  intro x hx
  simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hx ⊢
  exact ⟨x.isLt, hx.2⟩

theorem pos_eq_of_ge {n T : Nat} (R : MoERouting n T) (s d : Fin n) {t : Nat} (ht : T ≤ t) :
    pos R s d t = count R s d := by
  unfold count pos
  congr 1
  ext x
  simp only [Finset.mem_filter, Finset.mem_univ, true_and]
  have := x.isLt
  constructor <;> rintro ⟨_, h⟩ <;> exact ⟨by omega, h⟩

/-- Exclusive prefix sum over source ranks `< k` destined for rank `d` (`DD:72–97`). -/
def prefixSum {n T : Nat} (R : MoERouting n T) (k : Nat) (d : Fin n) : Nat :=
  ∑ s' ∈ Finset.univ.filter (fun s' : Fin n => s'.val < k), count R s' d

/-- Inclusive prefix sum `rank_prefix_matrix[s, d]` (`DD:72–97`, matching `#2613`'s `endOffset`). -/
def endOffset {n T : Nat} (R : MoERouting n T) (s d : Fin n) : Nat :=
  ∑ s' ∈ Finset.univ.filter (fun s' : Fin n => s'.val ≤ s.val), count R s' d

theorem prefixSum_zero {n T : Nat} (R : MoERouting n T) (d : Fin n) :
    prefixSum R 0 d = 0 := by
  simp [prefixSum]

theorem prefixSum_succ {n T : Nat} (R : MoERouting n T) (k : Nat) (hk : k < n) (d : Fin n) :
    prefixSum R (k + 1) d = prefixSum R k d + count R ⟨k, hk⟩ d := by
  unfold prefixSum
  have hset :
      Finset.univ.filter (fun s' : Fin n => s'.val < k + 1) =
        insert ⟨k, hk⟩ (Finset.univ.filter fun s' : Fin n => s'.val < k) := by
    ext x
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert]
    constructor
    · intro hlt
      by_cases hx : x.val = k
      · exact Or.inl (Fin.ext hx)
      · exact Or.inr (by omega)
    · rintro (rfl | hlt)
      · exact Nat.lt_succ_self k
      · omega
  rw [hset, Finset.sum_insert (by simp)]
  omega

theorem endOffset_eq_prefixSum_succ {n T : Nat} (R : MoERouting n T) (s d : Fin n) :
    endOffset R s d = prefixSum R (s.val + 1) d := by
  unfold endOffset prefixSum
  congr 1
  ext x
  simp only [Finset.mem_filter, Finset.mem_univ, true_and]
  omega

/-! ### Physical Global Addresses (Verbatim `#2613` `ParametricRing.lean:352–374` Formulas) -/

def startOff (src dst : Nat) : Addr := ⟨.global dst, "channel_start_offset", src⟩
def endOff (src dst : Nat) : Addr := ⟨.global dst, "channel_end_offset", src⟩
def tailAddr (src dst : Nat) : Addr := ⟨.global dst, "channel_tail_idx", src⟩
def headAddr (src dst : Nat) : Addr := ⟨.global dst, "channel_head_idx", src⟩
def rankPrefixAddr (src dst : Nat) : Addr := ⟨.global dst, "rank_prefix_matrix", src⟩
def perRankBufAddr (src dst : Nat) : Addr := ⟨.global dst, "per_rank_buffer", src⟩
def sendHeadAddr (numRanks s t d : Nat) : Addr := ⟨.global s, "send_head", t * numRanks + d⟩
def recvTopkIdxAddr (dst row j : Nat) : Addr := ⟨.global dst, "recv_topk_idx", Nat.pair row j⟩
def recvTopkWeightAddr (dst row j : Nat) : Addr := ⟨.global dst, "recv_topk_weights", Nat.pair row j⟩

/-- Indexed accessor for the four channel control words on rank `d` for source `s`. -/
def ctrlAddr (s d : Nat) : Fin 4 → Addr
  | ⟨0, _⟩ => startOff s d
  | ⟨1, _⟩ => endOff s d
  | ⟨2, _⟩ => headAddr s d
  | ⟨3, _⟩ => tailAddr s d

/-- Predicate classifying the four channel control word addresses on any rank `< numRanks`. -/
def IsChannelCtrlAddr (numRanks : Nat) (p : Addr) : Prop :=
  ∃ s d : Fin numRanks, ∃ slot : Fin 4, p = ctrlAddr s.val d.val slot

theorem ctrlAddr_ne_rankPrefixAddr (s d s' d' : Nat) (slot : Fin 4) :
    ctrlAddr s d slot ≠ rankPrefixAddr s' d' := by
  fin_cases slot <;> simp [ctrlAddr, startOff, endOff, headAddr, tailAddr, rankPrefixAddr]

theorem ctrlAddr_ne_perRankBufAddr (s d s' d' : Nat) (slot : Fin 4) :
    ctrlAddr s d slot ≠ perRankBufAddr s' d' := by
  fin_cases slot <;> simp [ctrlAddr, startOff, endOff, headAddr, tailAddr, perRankBufAddr]

theorem ctrlAddr_ne_recvTopkIdxAddr (s d d' row j : Nat) (slot : Fin 4) :
    ctrlAddr s d slot ≠ recvTopkIdxAddr d' row j := by
  fin_cases slot <;> simp [ctrlAddr, startOff, endOff, headAddr, tailAddr, recvTopkIdxAddr]

theorem ctrlAddr_ne_recvTopkWeightAddr (s d d' row j : Nat) (slot : Fin 4) :
    ctrlAddr s d slot ≠ recvTopkWeightAddr d' row j := by
  fin_cases slot <;> simp [ctrlAddr, startOff, endOff, headAddr, tailAddr, recvTopkWeightAddr]

theorem ctrlAddr_ne_sendHeadAddr (numRanks s d s' t' d' : Nat) (slot : Fin 4) :
    ctrlAddr s d slot ≠ sendHeadAddr numRanks s' t' d' := by
  fin_cases slot <;> simp [ctrlAddr, startOff, endOff, headAddr, tailAddr, sendHeadAddr]

theorem rankPrefixAddr_ne_perRankBufAddr (s d s' d' : Nat) :
    rankPrefixAddr s d ≠ perRankBufAddr s' d' := by
  intro h; simp [rankPrefixAddr, perRankBufAddr] at h

theorem perRankBufAddr_inj {s₁ d₁ s₂ d₂ : Nat}
    (h : perRankBufAddr s₁ d₁ = perRankBufAddr s₂ d₂) : s₁ = s₂ ∧ d₁ = d₂ := by
  simp [perRankBufAddr] at h; exact ⟨h.2, h.1⟩

theorem rankPrefixAddr_inj {s₁ d₁ s₂ d₂ : Nat}
    (h : rankPrefixAddr s₁ d₁ = rankPrefixAddr s₂ d₂) : s₁ = s₂ ∧ d₁ = d₂ := by
  simp [rankPrefixAddr] at h; exact ⟨h.2, h.1⟩

theorem sendHeadAddr_inj {numRanks s₁ t₁ d₁ s₂ t₂ d₂ : Nat}
    (hd₁ : d₁ < numRanks) (hd₂ : d₂ < numRanks)
    (h : sendHeadAddr numRanks s₁ t₁ d₁ = sendHeadAddr numRanks s₂ t₂ d₂) :
    s₁ = s₂ ∧ t₁ = t₂ ∧ d₁ = d₂ := by
  simp only [sendHeadAddr, Addr.mk.injEq, Space.global.injEq] at h
  obtain ⟨hs, -, hoff⟩ := h
  have ht : t₁ = t₂ := by
    have hq1 : (t₁ * numRanks + d₁) / numRanks = t₁ := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hd₁, Nat.zero_add]
    have hq2 : (t₂ * numRanks + d₂) / numRanks = t₂ := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hd₂, Nat.zero_add]
    rw [← hq1, ← hq2, hoff]
  subst ht
  exact ⟨hs, rfl, by omega⟩

theorem ctrlAddr_space (s d : Nat) (slot : Fin 4) : (ctrlAddr s d slot).space = .global d := by
  fin_cases slot <;> rfl

theorem ctrlAddr_inj {s₁ d₁ s₂ d₂ : Nat} {slot₁ slot₂ : Fin 4}
    (h : ctrlAddr s₁ d₁ slot₁ = ctrlAddr s₂ d₂ slot₂) :
    s₁ = s₂ ∧ d₁ = d₂ ∧ slot₁ = slot₂ := by
  fin_cases slot₁ <;> fin_cases slot₂ <;>
    simp [ctrlAddr, startOff, endOff, headAddr, tailAddr] at h ⊢
  all_goals exact ⟨h.2, h.1⟩

/-- All four channel control words equal `.of .nat 0` for all `s d : Fin numRanks`
(bridged directly to `#2613`'s `Parametric.RingChannelZero` in §6). -/
def RingChannelZero (numRanks : Nat) (σ : DistState) : Prop :=
  ∀ s d : Fin numRanks,
    σ.cell (startOff s.val d.val) = .of .nat 0 ∧
    σ.cell (endOff s.val d.val) = .of .nat 0 ∧
    σ.cell (headAddr s.val d.val) = .of .nat 0 ∧
    σ.cell (tailAddr s.val d.val) = .of .nat 0

/-- Post-notify dispatch state discharged by repaired K23 (`notify_dispatch_main`),
bridged directly to `#2613`'s `Parametric.AfterNotifyDispatchState` in §6. -/
def AfterNotifyDispatchState (numRanks numTokens : Nat)
    (R : MoERouting numRanks numTokens) (σ : DistState) : Prop :=
  σ.numRanks = numRanks ∧
  RingChannelZero numRanks σ ∧
  ∀ s d : Fin numRanks, σ.cell (rankPrefixAddr s.val d.val) = .of .nat (endOffset R s d)

/-- Cached metadata carried from a prior K23+K25 dispatch into K24 (`rank_prefix_matrix`,
`recv_topk_idx`, and `recv_topk_weights`, without requiring `RingChannelZero` before K24). -/
def CachedDispatchMetadata (numRanks numTokens topK : Nat)
    (R : MoERouting numRanks numTokens)
    (cachedTopkIdx : ∀ s d : Fin numRanks, ∀ k, k < count R s d → Fin topK → Int)
    (cachedTopkWeight : ∀ s d : Fin numRanks, ∀ k, k < count R s d → Fin topK → ℝ)
    (σ : DistState) : Prop :=
  (∀ s d : Fin numRanks, σ.cell (rankPrefixAddr s.val d.val) = .of .nat (endOffset R s d)) ∧
  (∀ s d : Fin numRanks, ∀ k (hk : k < count R s d) (j : Fin topK),
    σ.cell (recvTopkIdxAddr d.val (prefixSum R s.val d + k) j.val) =
      .of .int (cachedTopkIdx s d k hk j)) ∧
  (∀ s d : Fin numRanks, ∀ k (hk : k < count R s d) (j : Fin topK),
    σ.cell (recvTopkWeightAddr d.val (prefixSum R s.val d + k) j.val) =
      MemCell.real (cachedTopkWeight s d k hk j))

/-- One-state post-notify cached-dispatch predicate discharged by repaired K24
(`cached_notify_dispatch_main`), bridged directly to `#2613`'s
`Parametric.AfterNotifyCachedDispatchState` in §6. -/
def AfterNotifyCachedDispatchState (numRanks numTokens topK : Nat)
    (R : MoERouting numRanks numTokens)
    (cachedTopkIdx : ∀ s d : Fin numRanks, ∀ k, k < count R s d → Fin topK → Int)
    (cachedTopkWeight : ∀ s d : Fin numRanks, ∀ k, k < count R s d → Fin topK → ℝ)
    (σ : DistState) : Prop :=
  σ.numRanks = numRanks ∧
  RingChannelZero numRanks σ ∧
  CachedDispatchMetadata numRanks numTokens topK R cachedTopkIdx cachedTopkWeight σ

/-- Two-state frame relation for repaired K24 (`cached_notify_dispatch_main`):
re-zeroes `RingChannelZero` while preserving `rank_prefix_matrix`, `recv_topk_idx`, and
`recv_topk_weights` at every `(d, row, j)` from the pre-K24 state `σ₀`. -/
def AfterNotifyCachedDispatchFrame (numRanks : Nat) (σ₀ σ : DistState) : Prop :=
  σ.numRanks = numRanks ∧
  RingChannelZero numRanks σ ∧
  (∀ s d : Fin numRanks, σ.cell (rankPrefixAddr s.val d.val) = σ₀.cell (rankPrefixAddr s.val d.val)) ∧
  (∀ d : Fin numRanks, ∀ row j : Nat, σ.cell (recvTopkIdxAddr d.val row j) = σ₀.cell (recvTopkIdxAddr d.val row j)) ∧
  (∀ d : Fin numRanks, ∀ row j : Nat, σ.cell (recvTopkWeightAddr d.val row j) = σ₀.cell (recvTopkWeightAddr d.val row j))

/-- Pure post-dispatch `send_head` predicate (`DD:347–349`, `DD:616`): routed entries hold
`(pos R s d t.val : Int)` and unrouted entries hold a negative integer (`-1`, `< 0`). -/
def PostDispatchSendHead {n T : Nat} (R : MoERouting n T)
    (sh : Fin n → Fin T → Fin n → Int) : Prop :=
  ∀ s t d,
    (d ∈ R.dest s t → sh s t d = (pos R s d t.val : Int)) ∧
    (d ∉ R.dest s t → sh s t d < 0)

/-- S4 memory predicate for `PostDispatchSendHead`: every routed `send_head[s, t, d]` cell
holds `.of .int (pos R s d t.val : Int)` and every unrouted cell holds `.of .int z` with `z < 0`. -/
def PostDispatchSendHeadState (numRanks numTokens : Nat)
    (R : MoERouting numRanks numTokens) (σ : DistState) : Prop :=
  σ.numRanks = numRanks ∧
  ∀ (s : Fin numRanks) (t : Fin numTokens) (d : Fin numRanks),
    (d ∈ R.dest s t → σ.cell (sendHeadAddr numRanks s.val t.val d.val) = .of .int (pos R s d t.val : Int)) ∧
    (d ∉ R.dest s t → ∃ z : Int, z < 0 ∧ σ.cell (sendHeadAddr numRanks s.val t.val d.val) = .of .int z)

/-- Negative `send_head` state predicate used ONLY by the K27-without-K25 negative control
(`NotifyCombineContract.neg_k27_without_k25_fails_afterNotify`); NOT required by
`k25SendHeadLaunch`, which explicitly writes `-1` to every unrouted `send_head` cell. -/
def InitSendHeadNeg (numRanks numTokens : Nat) (σ : DistState) : Prop :=
  ∀ (s : Fin numRanks) (t : Fin numTokens) (d : Fin numRanks),
    ∃ z : Int, z < 0 ∧ σ.cell (sendHeadAddr numRanks s.val t.val d.val) = .of .int z

/-- Standard S1.5 cell writer used by all launches in this module. -/
def notifyCellWrites : CellWrites := Protocol.Examples.writes

/-! ## 2. Repaired `T.barrier_blocks` Lowering & Reusable S4 Singleton/Barrier Toolkit -/

/-- Repaired `T.barrier_blocks` lowering (E-TS19 repair for `DD:70, 99, 208` and `DC:39`):
retains the `.atomic .sys .release` arrival bump and upgrades the exit wait from `.plain`
to `.atomic .sys .acquire`. -/
def repairedBarrierBlocksLower (args : Primitive.Args) : Option Primitive.Instance :=
  if 0 < args.epoch ∧ 0 < args.count then
    some (.barrier
      (.bump ⟨.rendezvous (4 * args.key + 2), .add, 1, .atomic .sys .release⟩)
      (.wait (.rendezvous (4 * args.key + 2)) .ge (args.epoch * args.count) (.atomic .sys .acquire))
      Bool.false)
  else
    none

theorem repairedBarrierBlocks_lower_eq (args : Primitive.Args)
    (he : 0 < args.epoch) (hc : 0 < args.count) :
    repairedBarrierBlocksLower args =
      some (.barrier
        (.bump ⟨.rendezvous (4 * args.key + 2), .add, 1, .atomic .sys .release⟩)
        (.wait (.rendezvous (4 * args.key + 2)) .ge (args.epoch * args.count) (.atomic .sys .acquire))
        Bool.false) := by
  simp [repairedBarrierBlocksLower, he, hc]

/-- **Positive `SyncEdge` (E-TS19 repair):** upgrading `T.barrier_blocks` exit wait to
`.atomic .sys .acquire` forms a valid cross-rank `SyncEdge` for arbitrary reach, cell,
rendezvous key, epoch, count, and agents. -/
theorem repaired_barrier_blocks_syncEdge (reach : ShmemReach) (q : Addr)
    (key epoch count : Nat) (a b : Agent) :
    SyncEdge reach q
      (a, .bump ⟨.rendezvous (4 * key + 2), .add, 1, .atomic .sys .release⟩)
      (b, .wait (.rendezvous (4 * key + 2)) .ge (epoch * count) (.atomic .sys .acquire)) :=
  ⟨.rendezvous (4 * key + 2), .atomic .sys .release, .atomic .sys .acquire,
    rfl, rfl, by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]⟩

/-- **Negative control (E-TS19 unrepaired `RoundEdge`):** a `.plain` exit wait on
`T.barrier_blocks` never satisfies `RoundEdge` (because `Mode.Pairs` is `False` for `.plain`). -/
theorem unrepaired_barrier_blocks_no_roundEdge {P : Type} (l : Launch P) (h : History) (p : Addr)
    (i j key epoch count : Nat) (b : Agent)
    (hj : (h[j]? >>= Occurrence.event?) =
      some (b, .wait (.rendezvous (4 * key + 2)) .ge (epoch * count) .plain)) :
    ¬ RoundEdge l h p i j := by
  rintro ⟨c, a', b', m, m', members, k, _, _, _, _, _, _, _, _, _, dst, _, _, hpairs⟩
  rw [hj] at dst
  simp only [Option.some.injEq, Prod.mk.injEq, Event.wait.injEq] at dst
  obtain ⟨-, -, -, -, rfl⟩ := dst
  cases m <;> exact hpairs

/-- Direct side-by-side contrast of unrepaired `T.barrier_blocks` (`¬ SyncEdge`, from
`Kernels.notify_barrier_blocks_no_exit_acquire`) and repaired `T.barrier_blocks` (`SyncEdge`). -/
theorem unrepaired_vs_repaired_barrier_blocks (reach : ShmemReach) (q : Addr)
    (key epoch count : Nat) (a b : Agent) :
    ¬ SyncEdge reach q
        (a, .bump ⟨.rendezvous (4 * key + 2), .add, 1, .atomic .sys .release⟩)
        (b, .wait (.rendezvous (4 * key + 2)) .ge (epoch * count) .plain) ∧
      SyncEdge reach q
        (a, .bump ⟨.rendezvous (4 * key + 2), .add, 1, .atomic .sys .release⟩)
        (b, .wait (.rendezvous (4 * key + 2)) .ge (epoch * count) (.atomic .sys .acquire)) :=
  ⟨notify_barrier_blocks_no_exit_acquire reach q key epoch count _ b,
   repaired_barrier_blocks_syncEdge reach q key epoch count a b⟩

/-- Barrier rendezvous counter shared by K23 (`DD:70, 99`), K24 (`DD:208`), and K27 (`DC:39`)
for `key = 0` (`4 * 0 + 2 = 2`). -/
def notifyBarrierCounter : Counter := .rendezvous 2

/-- Block 0 CTA agent on rank `r` (`gridRank _ = 1`, `pid = [0]`). -/
def notifyAgent {numRanks : Nat} (r : Fin numRanks) : Agent := .cta ⟨r.val, [0]⟩

/-- Roster of all `numRanks` rank-0 CTAs participating in `T.barrier_blocks`. -/
def notifyRoster (numRanks : Nat) : List Agent :=
  (List.finRange numRanks).map notifyAgent

theorem notifyAgent_injective {numRanks : Nat} : Function.Injective (@notifyAgent numRanks) := by
  intro r₁ r₂ h
  simp only [notifyAgent, Agent.cta.injEq, Cta.mk.injEq] at h
  exact Fin.ext h.1

theorem notifyRoster_nodup (numRanks : Nat) : (notifyRoster numRanks).Nodup :=
  (List.nodup_finRange numRanks).map notifyAgent_injective

theorem notifyRoster_length (numRanks : Nat) : (notifyRoster numRanks).length = numRanks := by
  simp [notifyRoster]

theorem mem_notifyRoster {numRanks : Nat} (r : Fin numRanks) :
    notifyAgent r ∈ notifyRoster numRanks :=
  List.mem_map.mpr ⟨r, List.mem_finRange r, rfl⟩

theorem of_mem_notifyRoster {numRanks : Nat} {a : Agent} (ha : a ∈ notifyRoster numRanks) :
    ∃ r : Fin numRanks, a = notifyAgent r := by
  obtain ⟨r, -, rfl⟩ := List.mem_map.mp ha
  exact ⟨r, rfl⟩

/-- Decode an agent to its rank `Fin numRanks` if it is a participating `notifyAgent`. -/
def notifyRank? (numRanks : Nat) : Agent → Option (Fin numRanks)
  | .cta ⟨r, [0]⟩ => if h : r < numRanks then some ⟨r, h⟩ else none
  | _ => none

@[simp] theorem notifyRank?_notifyAgent {numRanks : Nat} (r : Fin numRanks) :
    notifyRank? numRanks (notifyAgent r) = some r := by
  simp [notifyRank?, notifyAgent, r.isLt]

theorem notifyRank?_eq_some_iff {numRanks : Nat} {a : Agent} {r : Fin numRanks} :
    notifyRank? numRanks a = some r ↔ a = notifyAgent r := by
  constructor
  · intro h
    cases a with
    | cta c =>
      rcases c with ⟨rk, pid⟩
      cases pid with
      | nil => simp [notifyRank?] at h
      | cons p ps =>
        cases p with
        | zero =>
          cases ps with
          | nil =>
            simp only [notifyRank?] at h
            split at h
            · cases h; rfl
            · cases h
          | cons _ _ => simp [notifyRank?] at h
        | succ _ => simp [notifyRank?] at h
    | _ => simp [notifyRank?] at h
  · rintro rfl; exact notifyRank?_notifyAgent r

/-- `idleSegment a` is `FootprintSound` for every agent `a`. -/
theorem idleSegment_footprintSound (a : Agent) : (idleSegment a).FootprintSound := by
  constructor
  · intro s s' h p _; cases h; rfl
  · intro s s' h
    cases h
    exact ⟨⟨s.view a, (s.setView_view a).symm⟩, fun _ _ _ => rfl⟩
  · intro s t _ localEq
    refine ⟨rfl, rfl, ?_⟩
    intro u h; cases h
    exact ⟨t, rfl, fun _ hp => False.elim hp, localEq⟩

theorem agent_within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]

theorem Run.trans {P : Type} {l : Launch P} {s t u : Config P} {cs₁ cs₂ : Schedule}
    (r₁ : Run l s cs₁ t) (r₂ : Run l t cs₂ u) : Run l s (cs₁ ++ cs₂) u := by
  induction r₁ with
  | nil => exact r₂
  | cons mv _ ih => exact .cons mv (ih r₂)

theorem Run.history_prefix {P : Type} {l : Launch P} {s t : Config P} {cs : Schedule}
    (r : Run l s cs t) : ∃ ext, t.history = s.history ++ ext := by
  induction r with
  | nil => exact ⟨[], by simp⟩
  | @cons s₁ _ _ _ _ mv _ ih =>
    obtain ⟨ext, hext⟩ := ih
    cases mv with
    | @segment a _ seg _ _ _ _ _ _ =>
      exact ⟨Occurrence.segment a (seg.reads s₁.mem) (seg.writes s₁.mem) :: ext, by simp [hext, List.append_assoc]⟩
    | fire _ _ hevs =>
      have hfg : ∀ {a m es m' vs}, FireGroup l a m es m' vs → ∃ e, m'.history = m.history ++ e := by
        intro a m es m' vs g
        induction g with
        | nil => exact ⟨[], by simp⟩
        | @cons _ x _ _ _ _ _ _ _ _ _ _ _ ihg =>
          obtain ⟨e, he⟩ := ihg
          exact ⟨Occurrence.issued a x :: e, by simp [he, List.append_assoc]⟩
      obtain ⟨e, he⟩ := hfg hevs
      exact ⟨e ++ ext, by rw [hext, he, List.append_assoc]⟩
    | @deliver _ _ o _ _ _ _ _ _ _ _ _ =>
      exact ⟨Occurrence.delivered o.owner o.transfer o.start :: ext, by simp [hext, List.append_assoc]⟩

/-- Snoc-induction principle for `Run`: at each step `f → g`, the prefix `Run l s₀ cs f` is
available alongside the invariant `Q f`. -/
theorem Run.induction_snoc {P : Type} {l : Launch P} {s₀ : Config P} (Q : Config P → Prop)
    (base : Q s₀)
    (step_ih : ∀ {cs f g c}, Run l s₀ cs f → Q f → step l f c g → Q g)
    {cs f} (r : Run l s₀ cs f) : Q f := by
  have go : ∀ {cs₁ s cs₂ u}, Run l s₀ cs₁ s → Q s → Run l s cs₂ u → Q u := by
    intro cs₁ s cs₂ u r₁ hs r₂
    induction r₂ generalizing cs₁ with
    | nil => exact hs
    | cons mv _ ih => exact ih (Run.trans r₁ (.cons mv (.nil _))) (step_ih r₁ hs mv)
  exact go (.nil s₀) base r

/-- Structural characterization of transfer-free singleton-emission S4 launches. -/
structure SingletonLaunch {P : Type} (l : Launch P) : Prop where
  seg : ∀ a pc, (l.program a).segment pc = idleSegment a
  next_indep : ∀ a pc σ τ, (l.program a).next pc σ = (l.program a).next pc τ
  singleton : ∀ a pc σ h t k, (l.program a).next pc σ = .emitGroup h t k →
    h.actor = a ∧ t = [] ∧ ∀ tr, h.event ≠ .initiate tr
  grid : ∀ a c, (l.start a).isSome → a.cta? = some c → c.pid.length = l.gridRank c.rank
  cells_eq : l.cells = notifyCellWrites

theorem SingletonLaunch.run_invariants {P : Type} {l : Launch P} (sl : SingletonLaunch l)
    {σ : DistState} {sched : Schedule} {f : Config P} (run : Run l (l.initial σ) sched f) :
    f.pending = [] ∧
    f.mem.numRanks = σ.numRanks ∧
    (∀ o ∈ f.history, o.program? = some o.owner ∧
      (∀ a t s, o ≠ .delivered a t s) ∧
      (∀ a t, o.event? ≠ some (a, .initiate t))) ∧
    (∀ a h t k, f.pc a = some (.waiting h t k) →
      h.actor = a ∧ t = [] ∧ ∀ tr, h.event ≠ .initiate tr) := by
  refine Run.induction_snoc (fun s =>
      s.pending = [] ∧ s.mem.numRanks = σ.numRanks ∧
      (∀ o ∈ s.history, o.program? = some o.owner ∧
        (∀ a t st, o ≠ .delivered a t st) ∧
        (∀ a t, o.event? ≠ some (a, .initiate t))) ∧
      (∀ a h t k, s.pc a = some (.waiting h t k) →
        h.actor = a ∧ t = [] ∧ ∀ tr, h.event ≠ .initiate tr)) ?_ ?_ run
  · exact ⟨rfl, rfl, fun _ ho => by simp [Launch.initial] at ho,
      fun a _ _ _ hpc => by cases hs : l.start a <;> simp [Launch.initial, hs] at hpc⟩
  · intro cs s u ch _ ⟨hp, hnr, hhist, hwait⟩ mv
    cases mv with
    | @segment a pc seg mem atPC hcode _ _ hsucc =>
      rw [sl.seg] at hcode; subst hcode
      simp [idleSegment] at hsucc; subst hsucc
      refine ⟨hp, hnr, ?_, ?_⟩
      · intro o ho
        simp only [List.mem_append, List.mem_singleton] at ho
        rcases ho with ho | rfl
        · exact hhist o ho
        · exact ⟨rfl, (fun _ _ _ h => by cases h), (fun _ _ h => by simp [Occurrence.event?] at h)⟩
      · intro b h' t' k' hpc
        by_cases hb : b = a
        · subst hb
          simp only [Function.update_self] at hpc
          cases hnx : (l.program b).next pc s.mem with
          | finish => simp [hnx, Next.cursor] at hpc
          | emitGroup h0 t0 k0 =>
            simp only [hnx, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            obtain ⟨rfl, rfl, rfl⟩ := hpc
            exact sl.singleton b pc s.mem h0 t0 k0 hnx
        · simp only [Function.update_of_ne hb] at hpc
          exact hwait b h' t' k' hpc
    | @fire a h' t' k' final vals atPC _ hevs =>
      obtain ⟨hact, rfl, hni⟩ := hwait a h' t' k' atPC
      cases hevs with
      | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
        cases hrest
        have hmem_nr : mem.numRanks = s.mem.numRanks ∧ pend = [] := by
          cases hfire with
          | load => exact ⟨rfl, hp⟩
          | store => rw [sl.cells_eq]; exact ⟨rfl, hp⟩
          | update => rw [sl.cells_eq]; exact ⟨rfl, hp⟩
          | fence => exact ⟨rfl, hp⟩
          | wait => exact ⟨rfl, hp⟩
          | bump _ b _ _ =>
            cases b with
            | mk bc bop bamt bm =>
              cases bc with
              | word p => rw [sl.cells_eq]; exact ⟨rfl, hp⟩
              | phase _ _ => exact ⟨rfl, hp⟩
              | rendezvous _ => exact ⟨rfl, hp⟩
              | delivered _ => exact ⟨rfl, hp⟩
          | discardAdd => rw [sl.cells_eq]; exact ⟨rfl, hp⟩
          | initiate _ tr _ => exact absurd rfl (hni tr)
        refine ⟨hmem_nr.2, hmem_nr.1.trans hnr, ?_, ?_⟩
        · intro o ho
          simp only [List.mem_append, List.mem_singleton] at ho
          rcases ho with ho | rfl
          · exact hhist o ho
          · refine ⟨by simp [Occurrence.program?, Occurrence.owner, hact],
              (fun _ _ _ h => by cases h),
              (fun a' tr hev => by simp [Occurrence.event?] at hev; exact hni tr hev.2)⟩
        · intro b h0 t0 k0 hpc
          by_cases hb : b = a
          · subst hb; simp at hpc
          · simp only [Function.update_of_ne hb] at hpc
            exact hwait b h0 t0 k0 hpc
    | deliver hout _ _ _ _ _ _ => rw [hp] at hout; simp at hout

theorem SingletonLaunch.no_pending {P : Type} {l : Launch P} (sl : SingletonLaunch l)
    {σ : DistState} {sched : Schedule} {f : Config P} (run : Run l (l.initial σ) sched f) :
    f.pending = [] := (sl.run_invariants run).1

theorem SingletonLaunch.soundLaunch_of_rosters {P : Type} {l : Launch P} (sl : SingletonLaunch l)
    (hrosters : ∀ s sched f, Run l (l.initial s) sched f → RosterDiscipline l f.trace) :
    SoundLaunch l where
  localNext a pc σ τ _ _ := sl.next_indep a pc σ τ
  footprints a pc := sl.seg a pc ▸ idleSegment_footprintSound a
  pidLength := sl.grid
  groups a pc s h t k nx := by
    obtain ⟨hact, rfl, -⟩ := sl.singleton a pc s h t k nx
    refine ⟨Or.inl rfl, fun x hx => ?_⟩
    simp only [List.mem_singleton] at hx
    subst hx; rw [hact]; exact agent_within_self a
  nestedPath s sched f run x hx y hy a hpx hpy := by
    obtain ⟨-, -, hhist, -⟩ := sl.run_invariants run
    have h1 := (hhist x hx).1; rw [h1] at hpx
    have h2 := (hhist y hy).1; rw [h2] at hpy
    have hown : x.owner = y.owner := (Option.some.inj hpx).trans (Option.some.inj hpy).symm
    rw [hown]; exact Or.inl (agent_within_self y.owner)
  uniqueThreadPath s sched f run x hx y hy c g t hox hoy a b hpa hpb := by
    obtain ⟨-, -, hhist, -⟩ := sl.run_invariants run
    have h1 := (hhist x hx).1; rw [h1, hox] at hpa
    have h2 := (hhist y hy).1; rw [h2, hoy] at hpb
    exact (Option.some.inj hpa).symm.trans (Option.some.inj hpb)
  rosters := hrosters

theorem SingletonLaunch.not_inFlight {P : Type} {l : Launch P} (sl : SingletonLaunch l)
    {σ : DistState} {sched : Schedule} {f : Config P} (run : Run l (l.initial σ) sched f)
    (p : Addr) : ¬ InFlight f.trace p := by
  obtain ⟨-, -, hhist, -⟩ := sl.run_invariants run
  rintro ⟨t, hpos, -⟩
  have hzero : Transfer.pending t f.trace = 0 := by
    unfold Transfer.pending
    have h0 : ∀ x ∈ f.trace, x.2 ≠ .initiate t := by
      intro x hx heq
      obtain ⟨o, ho, heo⟩ := List.mem_filterMap.mp hx
      have hpair : o.event? = some (x.1, .initiate t) := by
        rw [heo]; congr 1; exact Prod.ext rfl heq
      exact (hhist o ho).2.2 x.1 t hpair
    have hc : f.trace.countP (fun x => decide (x.2 = .initiate t)) = 0 := by
      rw [List.countP_eq_zero]
      intro x hx; simp [h0 x hx]
    rw [hc]; simp
  rw [hzero] at hpos
  exact Nat.not_lt_zero 0 hpos

theorem SingletonLaunch.not_pendingFence {P : Type} {l : Launch P} (sl : SingletonLaunch l)
    {σ : DistState} {sched : Schedule} {f : Config P} (run : Run l (l.initial σ) sched f)
    (x : Emission) : ¬ PendingFence f.toMachine x := by
  have hp := sl.no_pending run
  rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [hp] at ho

theorem SingletonLaunch.step_segment {P : Type} {l : Launch P} (sl : SingletonLaunch l)
    {σ : DistState} {sched : Schedule} {f : Config P} (_run : Run l (l.initial σ) sched f)
    {a : Agent} {pc : P} (hat : f.pc a = some (.ready pc)) :
    step l f (.agent a)
      { f with
        history := f.history ++ [Occurrence.segment a ∅ ∅]
        pc := Function.update f.pc a (((l.program a).next pc f.mem).cursor) } :=
  step.segment hat (sl.seg a pc).symm rfl (fun p hp => by simp [idleSegment] at hp) rfl

theorem SingletonLaunch.step_fire_singleton {P : Type} {l : Launch P} (sl : SingletonLaunch l)
    {σ : DistState} {sched : Schedule} {f : Config P} (run : Run l (l.initial σ) sched f)
    {a : Agent} {h : Emission} {k : List (Option MemCell) → P}
    (hat : f.pc a = some (.waiting h [] k))
    (hacc : h.event.AccessibleBy l.symm h.actor)
    {mem : DistState} {v : Option MemCell}
    (hfire : Fire l f.toMachine h mem f.pending v) :
    step l f (.agent a)
      { mem := mem, history := f.history ++ [.issued a h], pending := f.pending,
        pc := Function.update f.pc a (some (.ready (k [v]))) } := by
  obtain ⟨-, -, -, hwait⟩ := sl.run_invariants run
  obtain ⟨hact, -, -⟩ := hwait a h [] k hat
  refine step.fire hat (fun x hx => by simp at hx; subst hx; rw [hact]; exact agent_within_self a) ?_
  exact FireGroup.cons hacc (fun _ p _ _ => sl.not_inFlight run p)
    (sl.not_pendingFence run h) hfire (FireGroup.nil _)

/-- Generic fault-freedom lemma for `SingletonLaunch`: if every reachable waiting emission
is accessible and is a load, store, non-word bump, or non-word wait, then `¬ Fault l f`. -/
theorem SingletonLaunch.noFault_of_waiting {P : Type} {l : Launch P} (sl : SingletonLaunch l)
    {σ : DistState} {sched : Schedule} {f : Config P} (run : Run l (l.initial σ) sched f)
    (hwell : ∀ a h k, f.pc a = some (.waiting h [] k) →
      h.event.AccessibleBy l.symm h.actor ∧
      ((∃ p m, h.event = .access .load p m ∧ h.data = .noValue) ∨
       (∃ p m val, h.event = .access .store p m ∧ h.data = .store val) ∨
       (∃ id op amt m, h.event = .bump ⟨.rendezvous id, op, amt, m⟩ ∧ h.data = .noValue) ∨
       (∃ id cmp n m, h.event = .wait (.rendezvous id) cmp n m ∧ h.data = .noValue))) :
    ¬ Fault l f := by
  obtain ⟨hp, -, -, hwait⟩ := sl.run_invariants run
  rintro (⟨a, cursor, hat, hnostep, hbad⟩ | ⟨o, ho, -⟩)
  · cases cursor with
    | ready pc =>
      exact hnostep ⟨_, sl.step_segment run hat⟩
    | waiting h t k =>
      obtain ⟨hact, rfl, -⟩ := hwait a h t k hat
      obtain ⟨hacc, hform⟩ := hwell a h k hat
      rcases hform with ⟨p, m, hev, hdat⟩ | ⟨p, m, val, hev, hdat⟩ |
          ⟨id, op, amt, m, hev, hdat⟩ | ⟨id, cmp, n, m, hev, hdat⟩
      · cases h; simp at hev hdat; subst hev; subst hdat
        exact hnostep ⟨_, sl.step_fire_singleton run hat hacc (Fire.load _ p m)⟩
      · cases h; simp at hev hdat; subst hev; subst hdat
        exact hnostep ⟨_, sl.step_fire_singleton run hat hacc (Fire.store _ p m val)⟩
      · cases h; simp at hev hdat; subst hev; subst hdat
        exact hnostep ⟨_, sl.step_fire_singleton run hat hacc
          (Fire.bump _ ⟨.rendezvous id, op, amt, m⟩
            (Counter.value l.initialCount f.trace (.rendezvous id)) (fun _ => rfl))⟩
      · cases h; simp at hev hdat; subst hev; subst hdat
        by_cases hholds : cmp.holds (Counter.value l.initialCount f.trace (.rendezvous id)) n
        · exact hnostep ⟨_, sl.step_fire_singleton run hat hacc
            (Fire.wait _ (.rendezvous id) cmp n m _ rfl hholds)⟩
        · apply hbad
          refine ⟨fun x hx => by simp at hx; subst hx; rw [hact]; exact agent_within_self a,
            [], _, [], f.toMachine, [], rfl, FireGroup.nil _, hacc,
            fun _ p _ _ => sl.not_inFlight run p,
            Or.inr ⟨.rendezvous id, cmp, n, m, Counter.value l.initialCount f.trace (.rendezvous id),
              rfl, rfl, rfl, hholds⟩⟩
  · simp [hp] at ho

private theorem sum_indicator_mem {members : List Agent} (hnodup : members.Nodup) {a : Agent}
    (ha : a ∈ members) : (members.map fun z => if a = z then 1 else 0).sum = 1 := by
  induction members with
  | nil => cases ha
  | cons z zs ih =>
    rw [List.nodup_cons] at hnodup
    simp only [List.map_cons, List.sum_cons]
    by_cases haz : a = z
    · subst haz
      have h0 : (zs.map fun u => if a = u then 1 else 0).sum = 0 := by
        rw [List.sum_eq_zero_iff]
        intro k hk
        obtain ⟨u, hu, rfl⟩ := List.mem_map.mp hk
        rw [if_neg (fun (e : a = u) => hnodup.1 (e.symm ▸ hu))]
      simp [h0]
    · rw [if_neg haz, ih hnodup.2 ((List.mem_cons.mp ha).resolve_left haz)]

theorem counterValue_eq_sum_arrivals {init : Counter → Nat} {c : Counter} {members : List Agent}
    (hnodup : members.Nodup) {tr : Trace}
    (hadds : ∀ x ∈ tr, ∀ b, x.2.bump? = some b → b.counter = c →
      x.1 ∈ members ∧ b.op = .add ∧ b.amount = 1) :
    Counter.value init tr c = init c + (members.map fun z => Trace.arrivals tr z c).sum := by
  induction tr using List.reverseRecOn with
  | nil => simp [Counter.value, Trace.arrivals]
  | append_singleton tr x ih =>
    have ih' := ih (fun y hy => hadds y (by simp [hy]))
    have hv : Counter.value init (tr ++ [x]) c =
        match x.2.bump? with
        | some b => if b.counter = c then b.op.apply (Counter.value init tr c) b.amount
          else Counter.value init tr c
        | none => Counter.value init tr c := by
      unfold Counter.value; rw [List.foldl_append]; rfl
    have ha : ∀ z, Trace.arrivals (tr ++ [x]) z c =
        Trace.arrivals tr z c + if x.1 = z ∧ x.2.bump?.map Bump.counter = some c then 1 else 0 := by
      intro z; simp [Trace.arrivals, List.countP_append]
    cases hb : x.2.bump? with
    | none =>
      have hstep : Counter.value init (tr ++ [x]) c = Counter.value init tr c := by rw [hv, hb]
      rw [hstep, ih']
      simp only [ha, List.sum_map_add, hb, Option.map_none]
      have h0 : (members.map fun z => if x.1 = z ∧ (none : Option Counter) = some c then 1 else 0).sum = 0 := by
        induction members with | nil => rfl | cons _ _ ih => simp [ih]
      rw [h0, Nat.add_zero]
    | some b =>
      by_cases hc : b.counter = c
      · obtain ⟨hmem, hop, hamt⟩ := hadds x (by simp) b hb hc
        have hstep : Counter.value init (tr ++ [x]) c = Counter.value init tr c + 1 := by
          rw [hv, hb]; simp [hc, hop, hamt, SignalOp.apply]
        rw [hstep, ih']
        simp only [ha, List.sum_map_add, hb, Option.map_some, hc, and_true]
        rw [sum_indicator_mem hnodup hmem]
        omega
      · have hstep : Counter.value init (tr ++ [x]) c = Counter.value init tr c := by
          rw [hv, hb]; simp [hc]
        rw [hstep, ih']
        simp only [ha, List.sum_map_add, hb, Option.map_some]
        have h0 : (members.map fun z => if x.1 = z ∧ some b.counter = some c then 1 else 0).sum = 0 := by
          induction members with | nil => rfl | cons _ _ ih => simp [hc, ih]
        rw [h0, Nat.add_zero]

theorem sum_ge_mul_length {members : List Agent} {f : Agent → Nat} {k : Nat}
    (hge : ∀ z ∈ members, k ≤ f z) : k * members.length ≤ (members.map f).sum := by
  induction members with
  | nil => simp
  | cons z zs ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.mul_succ]
    have hz := hge z (.head _)
    have hrest := ih (fun u hu => hge u (.tail _ hu))
    omega

/-- Reusable `RoundEdge` + `HB` constructor for any `SoundLaunch` with a rostered
repaired `.rendezvous` barrier: given `a`'s `k`-th arrival at `i` and `b`'s round-`k`
exit wait at `j` (with `Mode.Pairs`), proves `i < j`, `RoundEdge l f.history p i j`,
and `HB l f.history p i j` via `SoundLaunch.no_lag`. -/
theorem roundEdge_of_barrier {P : Type} {l : Launch P} (sound : SoundLaunch l)
    {σ : DistState} {sched : Schedule} {f : Config P}
    (run : Run l (l.initial σ) sched f)
    {id k i j : Nat} {a b : Agent} {m m' : Mode} {members : List Agent} {p : Addr}
    (hroster : l.roster (.rendezvous id) = some members)
    (hnodup : members.Nodup)
    (ha : a ∈ members) (hb : b ∈ members)
    (hinit : l.initialCount (.rendezvous id) = 0)
    (hk : 0 < k)
    (hi : (f.history[i]? >>= Occurrence.event?) = some (a, .bump ⟨.rendezvous id, .add, 1, m⟩))
    (hj : (f.history[j]? >>= Occurrence.event?) =
      some (b, .wait (.rendezvous id) .ge (k * members.length) m'))
    (honly : ∀ x ∈ f.history, ∀ ae ∈ x.event?, ∀ bump ∈ ae.2.bump?,
      bump.counter = .rendezvous id → ae.1 ∈ members ∧ ae.2 = .bump ⟨.rendezvous id, .add, 1, m⟩)
    (harr_i : ((f.history.take (i + 1)).filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = a ∧ ae.2.bump? = some ⟨.rendezvous id, .add, 1, m⟩)) = k)
    (hpairs : Mode.Pairs l.reach p a b m m') :
    i < j ∧ RoundEdge l f.history p i j ∧ HB l f.history p i j := by
  obtain ⟨x, hx, hex⟩ := Option.bind_eq_some_iff.mp hi
  obtain ⟨y, hy, hey⟩ := Option.bind_eq_some_iff.mp hj
  have hj_lt : j < f.history.length := (List.getElem?_eq_some_iff.mp hy).1
  have hsplit_hist : f.history = f.history.take j ++ y :: f.history.drop (j + 1) := by
    have h1 := List.take_append_drop j f.history
    have h2 : f.history.drop j = y :: f.history.drop (j + 1) := by
      rw [List.drop_eq_getElem_cons hj_lt]
      congr 1
      exact Option.some.inj ((List.getElem?_eq_getElem hj_lt).symm.trans hy)
    rw [← h2]; exact h1.symm
  have hsplit_trace :
      f.trace = (f.history.take j).filterMap Occurrence.event? ++
        (b, .wait (.rendezvous id) .ge (k * members.length) m') ::
        (f.history.drop (j + 1)).filterMap Occurrence.event? := by
    unfold Machine.trace
    conv_lhs => rw [hsplit_hist]
    simp [List.filterMap_append, hey]
  let pre := (f.history.take j).filterMap Occurrence.event?
  have hdisc := sound.rosters σ sched f run pre _ _ hsplit_trace (.rendezvous id) trivial
  have hwait_disc := hdisc.2 .ge (k * members.length) m' members rfl hroster
  have hlen_pos : 0 < members.length := List.length_pos_of_mem hb
  have hkb : Trace.arrivals pre b (.rendezvous id) = k :=
    Nat.eq_of_mul_eq_mul_right hlen_pos hwait_disc.2.2.2.symm
  have hnolag := sound.no_lag run (c := .rendezvous id) trivial hroster pre b .ge
    (k * members.length) m' _ hsplit_trace
  have hcount_eq : ∀ (n : Nat) (who : Agent),
      ((f.history.take n).filterMap Occurrence.event?).countP
        (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨.rendezvous id, .add, 1, m⟩)) =
      Trace.arrivals ((f.history.take n).filterMap Occurrence.event?) who (.rendezvous id) := by
    intro n who
    unfold Trace.arrivals
    apply List.countP_congr
    intro ae hae
    obtain ⟨o, ho, heo⟩ := List.mem_filterMap.mp hae
    have ho_mem : o ∈ f.history := List.mem_of_mem_take ho
    by_cases hwho : ae.1 = who
    · simp only [hwho, true_and, decide_eq_true_eq]
      constructor
      · intro hb'; rw [hb']; rfl
      · intro hmap
        obtain ⟨bm, hbm, hbc⟩ := Option.map_eq_some_iff.mp hmap
        obtain ⟨_, hev⟩ := honly o ho_mem ae heo bm hbm hbc
        rw [hev]; rfl
    · simp [hwho]
  have hall_k : ∀ who ∈ members,
      k ≤ ((f.history.take j).filterMap Occurrence.event?).countP
        (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨.rendezvous id, .add, 1, m⟩)) := by
    intro who hwho
    rw [hcount_eq j who, ← hkb]
    exact hnolag who hwho
  have hij : i < j := by
    by_contra hge
    have hji : j ≤ i := Nat.le_of_not_gt hge
    have hsplit_i : f.history.take (i + 1) = f.history.take i ++ [x] := by
      rw [List.take_add_one, hx]; simp
    have hstep_i :
        ((f.history.take (i + 1)).filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = a ∧ ae.2.bump? = some ⟨.rendezvous id, .add, 1, m⟩)) =
        ((f.history.take i).filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = a ∧ ae.2.bump? = some ⟨.rendezvous id, .add, 1, m⟩)) + 1 := by
      rw [hsplit_i, List.filterMap_append, List.filterMap_cons, hex, List.filterMap_nil,
        List.countP_append]
      simp [Event.bump?]
    have hle_ji :
        ((f.history.take j).filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = a ∧ ae.2.bump? = some ⟨.rendezvous id, .add, 1, m⟩)) ≤
        ((f.history.take i).filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = a ∧ ae.2.bump? = some ⟨.rendezvous id, .add, 1, m⟩)) := by
      have hpre : f.history.take j <+: f.history.take i := by
        refine ⟨(f.history.take i).drop j, ?_⟩
        have ht : f.history.take j = (f.history.take i).take j := by
          rw [List.take_take, Nat.min_eq_left hji]
        rw [ht]
        exact List.take_append_drop j (f.history.take i)
      exact (hpre.sublist.filterMap _).countP_le
    have := hall_k a ha
    omega
  have hround : RoundEdge l f.history p i j := by
    refine ⟨.rendezvous id, a, b, m, m', members, k, trivial, hroster, hnodup, ha, hb,
      hinit, hk, hij, hi, hj, ?_, ⟨harr_i, hall_k⟩, hpairs⟩
    intro o ho ae hae bm hbm hbc
    exact honly o (List.mem_of_mem_take ho) ae hae bm hbm hbc
  exact ⟨hij, hround, .single ⟨x, y, hx, hy, hij, Or.inr (Or.inl hround)⟩⟩

/-- Program-order `HB` helper for two history positions belonging to the same program agent. -/
theorem hb_of_program_order {P : Type} {l : Launch P} {h : History} {p : Addr}
    {i j : Nat} {x y : Occurrence} {a : Agent}
    (hx : h[i]? = some x) (hy : h[j]? = some y) (hij : i < j)
    (hpx : x.program? = some a) (hpy : y.program? = some a) :
    HB l h p i j :=
  .single ⟨x, y, hx, hy, hij, Or.inl ⟨a, hpx, hpy⟩⟩

/-- Reusable negative-control lemma: if every occurrence in `h` is program-owned (`program? =
some owner`), has no transfers, every non-barrier event is a `.plain` access (no `bump?`),
and every barrier wait uses `.plain` mode, then `HB` never crosses between distinct owners. -/
theorem hb_same_owner_of_plain_barrier {P : Type} {l : Launch P} {h : History} {p : Addr}
    (hprog : ∀ o ∈ h, o.program? = some o.owner)
    (hnoDel : ∀ o ∈ h, ∀ a t s, o ≠ .delivered a t s)
    (hnoInit : ∀ o ∈ h, ∀ a t, o.event? ≠ some (a, .initiate t))
    (hplainWait : ∀ o ∈ h, ∀ a c cmp n m, o.event? = some (a, .wait c cmp n m) → m = .plain)
    (hplainNonBar : ∀ o ∈ h, ∀ a e, o.event? = some (a, e) →
      (∀ c m, e.releaseOf? = some (c, m) → ¬ c.IsBarrier → m = .plain) ∧
      (∀ b, e.bump? = some b → b.counter.IsBarrier)) :
    ∀ {i j : Nat} {x y : Occurrence},
      HB l h p i j → h[i]? = some x → h[j]? = some y → x.owner = y.owner := by
  have hdirect : ∀ {i j : Nat} {x y : Occurrence},
      DirectHB l h p i j → h[i]? = some x → h[j]? = some y → x.owner = y.owner := by
    intro i j x y hd hx hy
    obtain ⟨x', y', hx', hy', -, hcases⟩ := hd
    rw [hx] at hx'; cases hx'
    rw [hy] at hy'; cases hy'
    have hx_mem : x ∈ h := List.mem_of_getElem? hx
    have hy_mem : y ∈ h := List.mem_of_getElem? hy
    rcases hcases with ⟨a, hpx, hpy⟩ | hround | ⟨a, t, hinit, -⟩ |
        ⟨a, b, c, m, hex, hey, hrel, hrf, hsync⟩ | hcount | hm6 | hquiet
    · rw [hprog x hx_mem] at hpx; rw [hprog y hy_mem] at hpy
      exact (Option.some.inj hpx).trans (Option.some.inj hpy).symm
    · obtain ⟨c, a', b', m, m', members, k, -, -, -, -, -, -, -, -, -, hdst, -, -, hpairs⟩ := hround
      rw [hy] at hdst
      have hm' : m' = .plain := hplainWait y hy_mem b' c .ge (k * members.length) m' hdst
      subst hm'; cases m <;> exact hpairs.elim
    · exact absurd hinit (hnoInit x hx_mem a t)
    · have hm : m = .plain := (hplainNonBar x hx_mem a.1 a.2 (by simpa using hex)).1 c m hrel hrf.2.2
      subst hm
      exact absurd hsync (not_syncEdge_of_plain (c := c) (Or.inl hrel))
    · obtain ⟨a, ev, b, c, amt, m, cmp, n, m', -, hsrc, hbump, -, -, hnotbar, -, -⟩ := hcount
      rw [hx] at hsrc
      exact absurd ((hplainNonBar x hx_mem a ev hsrc).2 _ hbump) hnotbar
    · obtain ⟨a, t, s, -, -, -, hdel, -⟩ := hm6
      rw [hx] at hdel; cases hdel
      exact absurd rfl (hnoDel _ hx_mem a t s)
    · obtain ⟨a, t, s, -, -, -, -, -, hdel, -⟩ := hquiet
      rw [hx] at hdel; cases hdel
      exact absurd rfl (hnoDel _ hx_mem a t s)
  intro i j x y hhb
  induction hhb generalizing y with
  | single d => intro hx hy; exact hdirect d hx hy
  | @tail b c _ d_step ih =>
    intro hx hc
    have hstep := d_step
    obtain ⟨z, _, hz, -, -, -⟩ := hstep
    exact (ih hx hz).trans (hdirect d_step hz hc)

theorem dataRace_of_plain_cross_owner {P : Type} {l : Launch P} {h : History} {p : Addr}
    {i j : Nat} {x y : Occurrence} {k k' : AccessKind}
    (hprog : ∀ o ∈ h, o.program? = some o.owner)
    (hnoDel : ∀ o ∈ h, ∀ a t s, o ≠ .delivered a t s)
    (hnoInit : ∀ o ∈ h, ∀ a t, o.event? ≠ some (a, .initiate t))
    (hplainWait : ∀ o ∈ h, ∀ a c cmp n m, o.event? = some (a, .wait c cmp n m) → m = .plain)
    (hplainNonBar : ∀ o ∈ h, ∀ a e, o.event? = some (a, e) →
      (∀ c m, e.releaseOf? = some (c, m) → ¬ c.IsBarrier → m = .plain) ∧
      (∀ b, e.bump? = some b → b.counter.IsBarrier))
    (hij : i < j) (hx : h[i]? = some x) (hy : h[j]? = some y)
    (haccx : x.access p k .plain) (haccy : y.access p k' .plain)
    (hwr : k.writes = Bool.true ∨ k'.writes = Bool.true)
    (hne : x.owner ≠ y.owner) :
    DataRace l h :=
  ⟨i, j, x, y, p, k, k', .plain, .plain, hij, hx, hy, haccx, haccy, hwr,
    by simp [Mode.AtomicFor],
    fun hhb => hne (hb_same_owner_of_plain_barrier hprog hnoDel hnoInit hplainWait hplainNonBar hhb hx hy)⟩

/-- Helper for proving `RosterDiscipline` on a single actor's trace whose barrier events on
`.rendezvous id` follow the 1-round or 2-round discipline. -/
theorem rosterDiscipline_of_actor_rounds {P : Type} {l : Launch P} {tr : Trace}
    {id : Nat} {members : List Agent} {who : Agent} {rel acq : Mode}
    (hroster : l.roster (.rendezvous id) = some members)
    (hnodup : members.Nodup) (hinit : l.initialCount (.rendezvous id) = 0)
    (hwho : who ∈ members)
    (hactor : ∀ x ∈ tr, x.1 = who)
    (honly_c : ∀ x ∈ tr,
      (∀ b, x.2.bump? = some b → b.counter.IsBarrier → b = ⟨.rendezvous id, .add, 1, rel⟩) ∧
      (∀ c cmp n m, x.2 = .wait c cmp n m → c.IsBarrier →
        c = .rendezvous id ∧ cmp = .ge ∧ m = acq))
    (hseq : ∀ pre x post, tr = pre ++ x :: post →
      (x.2.bump? = some ⟨.rendezvous id, .add, 1, rel⟩ →
        Trace.arrivals pre who (.rendezvous id) = 0 ∨
          (who, .wait (.rendezvous id) .ge
            (Trace.arrivals pre who (.rendezvous id) * members.length) acq) ∈ pre) ∧
      (∀ n, x.2 = .wait (.rendezvous id) .ge n acq →
        0 < Trace.arrivals pre who (.rendezvous id) ∧
          n = Trace.arrivals pre who (.rendezvous id) * members.length)) :
    RosterDiscipline l tr := by
  intro pre x post heq c hbar
  have hx_mem : x ∈ tr := by rw [heq]; simp
  have hx_who : x.1 = who := hactor x hx_mem
  obtain ⟨hb_only, hw_only⟩ := honly_c x hx_mem
  obtain ⟨harr_rule, hwait_rule⟩ := hseq pre x post heq
  refine ⟨?_, ?_⟩
  · intro b hb hc
    have hb_eq := hb_only b hb (hc ▸ hbar)
    have hc_eq : c = .rendezvous id := by rw [← hc, hb_eq]
    subst hc_eq
    refine ⟨members, rel, hroster, hnodup, hinit, hx_who ▸ hwho, hb_eq, ?_⟩
    rw [hx_who]
    exact (harr_rule (hb_eq ▸ hb)).imp (fun h => h) fun hm => ⟨acq, hm⟩
  · intro cmp n m ms hw hr
    obtain ⟨rfl, rfl, rfl⟩ := hw_only c cmp n m hw hbar
    rw [hroster] at hr; cases hr
    rw [hx_who]
    obtain ⟨hpos, hn⟩ := hwait_rule n hw
    exact ⟨hwho, rfl, hpos, hn⟩

/-- Extract the history index of a barrier event from its trace membership. -/
theorem exists_history_idx_of_trace_mem {h : History} {ae : Agent × Event}
    (hmem : ae ∈ h.filterMap Occurrence.event?) :
    ∃ i < h.length, (h[i]? >>= Occurrence.event?) = some ae := by
  induction h with
  | nil => simp at hmem
  | cons o os ih =>
    simp only [List.filterMap_cons] at hmem
    cases ho : o.event? with
    | none =>
      simp only [ho] at hmem
      obtain ⟨i, hi_lt, hi⟩ := ih hmem
      exact ⟨i + 1, by simp; omega, hi⟩
    | some e =>
      simp only [ho, List.mem_cons] at hmem
      rcases hmem with rfl | hmem
      · exact ⟨0, by simp, by simp [ho]⟩
      · obtain ⟨i, hi_lt, hi⟩ := ih hmem
        exact ⟨i + 1, by simp; omega, hi⟩

/-- Boolean classifier for barrier counters (`.phase` or `.rendezvous`). -/
def isBarrierCounterBool : Counter → Bool
  | .phase .. | .rendezvous .. => Bool.true
  | _ => Bool.false

/-- Boolean classifier for barrier events (bump or wait on a barrier counter). -/
def isBarrierEventBool (e : Event) : Bool :=
  e.bump?.any (fun b => isBarrierCounterBool b.counter) ||
    match e with
    | .wait c _ _ _ => isBarrierCounterBool c
    | _ => Bool.false

/-- The barrier-only events of `a` in trace `tr` (on any phase or rendezvous counter). -/
def barrierTraceOf (a : Agent) (tr : Trace) : Trace :=
  tr.filter fun x => decide (x.1 = a) && isBarrierEventBool x.2

theorem barrierTraceOf_snoc_nonbar {a b : Agent} {e : Event} {tr : Trace}
    (hnb : (∀ bm, e.bump? = some bm → ¬ bm.counter.IsBarrier) ∧
      (∀ c cmp n m, e = .wait c cmp n m → ¬ c.IsBarrier)) :
    barrierTraceOf a (tr ++ [(b, e)]) = barrierTraceOf a tr := by
  unfold barrierTraceOf
  rw [List.filter_append]
  have hf : isBarrierEventBool e = Bool.false := by
    unfold isBarrierEventBool
    have h1 : e.bump?.any (fun bm => isBarrierCounterBool bm.counter) = Bool.false := by
      cases hbm : e.bump? with
      | none => rfl
      | some bm =>
        have hbar := hnb.1 bm hbm
        cases hbc : bm.counter <;> simp [isBarrierCounterBool, Counter.IsBarrier, hbc] at hbar ⊢
    have h2 : (match e with | .wait c _ _ _ => isBarrierCounterBool c | _ => Bool.false) = Bool.false := by
      cases he : e with
      | wait c cmp n m =>
        have hbar := hnb.2 c cmp n m he
        cases hc : c <;> simp [isBarrierCounterBool, Counter.IsBarrier, hc] at hbar ⊢
      | _ => rfl
    rw [h1, h2]; rfl
  simp [hf]

theorem barrierTraceOf_snoc_ne {a b : Agent} {e : Event} {tr : Trace} (hne : b ≠ a) :
    barrierTraceOf a (tr ++ [(b, e)]) = barrierTraceOf a tr := by
  unfold barrierTraceOf
  rw [List.filter_append]
  simp [hne]

theorem barrierTraceOf_snoc_bar_eq {a : Agent} {e : Event} {tr : Trace}
    (hb : (∃ id op amt m, e = .bump ⟨.rendezvous id, op, amt, m⟩) ∨
          (∃ id cmp n m, e = .wait (.rendezvous id) cmp n m)) :
    barrierTraceOf a (tr ++ [(a, e)]) = barrierTraceOf a tr ++ [(a, e)] := by
  unfold barrierTraceOf
  rw [List.filter_append]
  rcases hb with ⟨id, op, amt, m, rfl⟩ | ⟨id, cmp, n, m, rfl⟩ <;>
    simp [isBarrierEventBool, isBarrierCounterBool, Event.bump?]

theorem trace_arrivals_eq_barrierTraceOf (a : Agent) (id : Nat) (tr : Trace) :
    Trace.arrivals tr a (.rendezvous id) = Trace.arrivals (barrierTraceOf a tr) a (.rendezvous id) := by
  unfold Trace.arrivals barrierTraceOf
  rw [List.countP_filter]
  apply List.countP_congr
  intro x _
  by_cases h1 : x.1 = a
  · cases hb : x.2.bump? with
    | none => simp [h1]
    | some bm =>
      cases hbc : bm.counter <;> simp [h1, hb, hbc, isBarrierEventBool, isBarrierCounterBool]
  · simp [h1]

theorem mem_barrierTraceOf_wait_iff {a : Agent} {id n : Nat} {m : Mode} {tr : Trace} :
    (a, .wait (.rendezvous id) .ge n m) ∈ barrierTraceOf a tr ↔
      (a, .wait (.rendezvous id) .ge n m) ∈ tr := by
  simp [barrierTraceOf, isBarrierEventBool, isBarrierCounterBool]

/-- Expected prefix of a 2-round `.rendezvous 2` barrier sequence for `who` at stage `st ∈ 0..4`. -/
def expectedTwoRoundBar (numRanks : Nat) (acq : Mode) (who : Agent) (st : Nat) : Trace :=
  [(who, .bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩),
   (who, .wait notifyBarrierCounter .ge (1 * numRanks) acq),
   (who, .bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩),
   (who, .wait notifyBarrierCounter .ge (2 * numRanks) acq)].take st

/-- Reusable `RosterDiscipline` proof for any single-actor trace whose barrier events match
`expectedTwoRoundBar numRanks acq who st` (covers both 1-round `st ≤ 2` and 2-round `st ≤ 4`!). -/
theorem rosterDiscipline_of_expectedTwoRoundBar {P : Type} {l : Launch P} {tr : Trace}
    {numRanks st : Nat} {who : Agent} {acq : Mode}
    (hroster : l.roster notifyBarrierCounter = some (notifyRoster numRanks))
    (hinit : l.initialCount notifyBarrierCounter = 0)
    (hwho : who ∈ notifyRoster numRanks)
    (hactor : ∀ x ∈ tr, x.1 = who)
    (honly : ∀ x ∈ tr,
      (∀ b, x.2.bump? = some b → b.counter.IsBarrier →
        b = ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩) ∧
      (∀ c cmp n m, x.2 = .wait c cmp n m → c.IsBarrier →
        c = notifyBarrierCounter ∧ cmp = .ge ∧ m = acq))
    (hbar : barrierTraceOf who tr = expectedTwoRoundBar numRanks acq who st)
    (hst : st ≤ 4) :
    RosterDiscipline l tr := by
  refine rosterDiscipline_of_actor_rounds (id := 2) (members := notifyRoster numRanks)
    (who := who) (rel := .atomic .sys .release) (acq := acq)
    hroster (notifyRoster_nodup numRanks) hinit hwho hactor honly ?_
  intro pre x post heq
  have hbar_split :
      barrierTraceOf who pre ++ barrierTraceOf who [x] ++ barrierTraceOf who post =
      expectedTwoRoundBar numRanks acq who st := by
    rw [← hbar, heq]
    simp only [barrierTraceOf, List.filter_append, List.filter_cons, List.filter_nil, List.append_assoc]
    cases (decide (x.1 = who) && isBarrierEventBool x.2) <;> simp
  have hlen : (notifyRoster numRanks).length = numRanks := notifyRoster_length numRanks
  have harr_eq : Trace.arrivals pre who (.rendezvous 2) =
      Trace.arrivals (barrierTraceOf who pre) who (.rendezvous 2) :=
    trace_arrivals_eq_barrierTraceOf who 2 pre
  have hmem_eq : ∀ n, (who, .wait (.rendezvous 2) .ge n acq) ∈ pre ↔
      (who, .wait (.rendezvous 2) .ge n acq) ∈ barrierTraceOf who pre :=
    fun _ => mem_barrierTraceOf_wait_iff.symm
  have hx_who : x.1 = who := hactor x (by rw [heq]; simp)
  constructor
  · intro hbump
    have hx_bar : barrierTraceOf who [x] = [x] := by
      cases x with | mk x1 x2 =>
      dsimp only at hx_who hbump
      subst hx_who
      simp [barrierTraceOf, isBarrierEventBool, isBarrierCounterBool, hbump, Option.any]
    rw [hx_bar] at hbar_split
    have hmem_exp : x ∈ expectedTwoRoundBar numRanks acq who st := by rw [← hbar_split]; simp
    have hmem_full : x ∈ expectedTwoRoundBar numRanks acq who 4 := by
      unfold expectedTwoRoundBar at hmem_exp ⊢
      exact (List.take_prefix_take_left hst).subset hmem_exp
    have hx_ev : x.2 = .bump ⟨.rendezvous 2, .add, 1, .atomic .sys .release⟩ := by
      simp only [expectedTwoRoundBar, List.take_succ_cons, List.take_zero, List.mem_cons,
        List.not_mem_nil, or_false] at hmem_full
      rcases hmem_full with rfl | rfl | rfl | rfl
      · rfl
      · simp [Event.bump?] at hbump
      · rfl
      · simp [Event.bump?] at hbump
    have hx_eq : x = (who, .bump ⟨.rendezvous 2, .add, 1, .atomic .sys .release⟩) :=
      Prod.ext hx_who hx_ev
    rw [hx_eq] at hbar_split
    rw [harr_eq, hlen, hmem_eq]
    have hne_rw : ∀ n, (who, Event.bump ⟨.rendezvous 2, .add, 1, .atomic .sys .release⟩) ≠
        (who, Event.wait (.rendezvous 2) .ge n acq) := fun _ h => by cases h
    match st with
    | 0 => simp [expectedTwoRoundBar] at hbar_split
    | 1 =>
      simp only [expectedTwoRoundBar, List.take_succ_cons, List.take_zero, List.append_assoc,
        List.cons_append, List.nil_append] at hbar_split
      cases hpre : barrierTraceOf who pre with
      | nil => left; simp [Trace.arrivals]
      | cons _ zs =>
        rw [hpre] at hbar_split; simp only [List.cons_append, List.cons.injEq] at hbar_split
        have := congrArg List.length hbar_split.2; simp at this
    | 2 =>
      simp only [expectedTwoRoundBar, List.take_succ_cons, List.take_zero, List.append_assoc,
        List.cons_append, List.nil_append] at hbar_split
      cases hpre : barrierTraceOf who pre with
      | nil => left; simp [Trace.arrivals]
      | cons _ zs =>
        rw [hpre] at hbar_split
        cases zs with
        | nil =>
          simp only [List.cons_append, List.nil_append, List.cons.injEq] at hbar_split
          exact absurd hbar_split.2.1 (hne_rw (1 * numRanks))
        | cons _ _ =>
          simp only [List.cons_append, List.cons.injEq] at hbar_split
          have := congrArg List.length hbar_split.2.2; simp at this
    | 3 =>
      simp only [expectedTwoRoundBar, List.take_succ_cons, List.take_zero, List.append_assoc,
        List.cons_append, List.nil_append] at hbar_split
      cases hpre : barrierTraceOf who pre with
      | nil => left; simp [Trace.arrivals]
      | cons _ zs1 =>
        rw [hpre] at hbar_split
        cases zs1 with
        | nil =>
          simp only [List.cons_append, List.nil_append, List.cons.injEq] at hbar_split
          exact absurd hbar_split.2.1 (hne_rw (1 * numRanks))
        | cons _ zs2 =>
          cases zs2 with
          | nil =>
            simp only [List.cons_append, List.nil_append, List.cons.injEq] at hbar_split
            obtain ⟨rfl, rfl, -, -⟩ := hbar_split
            right; simp [Trace.arrivals, Event.bump?, notifyBarrierCounter]
          | cons _ _ =>
            simp only [List.cons_append, List.cons.injEq] at hbar_split
            have := congrArg List.length hbar_split.2.2.2; simp at this
    | 4 =>
      simp only [expectedTwoRoundBar, List.take_succ_cons, List.take_zero, List.append_assoc,
        List.cons_append, List.nil_append] at hbar_split
      cases hpre : barrierTraceOf who pre with
      | nil => left; simp [Trace.arrivals]
      | cons _ zs1 =>
        rw [hpre] at hbar_split
        cases zs1 with
        | nil =>
          simp only [List.cons_append, List.nil_append, List.cons.injEq] at hbar_split
          exact absurd hbar_split.2.1 (hne_rw (1 * numRanks))
        | cons _ zs2 =>
          cases zs2 with
          | nil =>
            simp only [List.cons_append, List.nil_append, List.cons.injEq] at hbar_split
            obtain ⟨rfl, rfl, -, -⟩ := hbar_split
            right; simp [Trace.arrivals, Event.bump?, notifyBarrierCounter]
          | cons _ zs3 =>
            cases zs3 with
            | nil =>
              simp only [List.cons_append, List.nil_append, List.cons.injEq] at hbar_split
              exact absurd hbar_split.2.2.2.1 (hne_rw (2 * numRanks))
            | cons _ _ =>
              simp only [List.cons_append, List.cons.injEq] at hbar_split
              have := congrArg List.length hbar_split.2.2.2.2; simp at this
    | _ + 5 => omega
  · intro n hwait
    have hx_eq : x = (who, .wait (.rendezvous 2) .ge n acq) := Prod.ext hx_who hwait
    have hx_bar : barrierTraceOf who [x] = [x] := by
      rw [hx_eq]; simp [barrierTraceOf, isBarrierEventBool, isBarrierCounterBool]
    rw [hx_bar] at hbar_split
    rw [hx_eq] at hbar_split
    rw [harr_eq, hlen]
    have hne_wr : (who, Event.wait (.rendezvous 2) .ge n acq) ≠
        (who, Event.bump ⟨.rendezvous 2, .add, 1, .atomic .sys .release⟩) := fun h => by cases h
    match st with
    | 0 => simp [expectedTwoRoundBar] at hbar_split
    | 1 =>
      simp only [expectedTwoRoundBar, List.take_succ_cons, List.take_zero, List.append_assoc,
        List.cons_append, List.nil_append] at hbar_split
      cases hpre : barrierTraceOf who pre with
      | nil => rw [hpre] at hbar_split; simp at hbar_split
      | cons _ _ =>
        rw [hpre] at hbar_split; simp only [List.cons_append, List.cons.injEq] at hbar_split
        have := congrArg List.length hbar_split.2; simp at this
    | 2 =>
      simp only [expectedTwoRoundBar, List.take_succ_cons, List.take_zero, List.append_assoc,
        List.cons_append, List.nil_append] at hbar_split
      cases hpre : barrierTraceOf who pre with
      | nil => rw [hpre] at hbar_split; simp at hbar_split
      | cons _ zs1 =>
        rw [hpre] at hbar_split
        cases zs1 with
        | nil =>
          simp only [List.cons_append, List.nil_append, List.cons.injEq] at hbar_split
          obtain ⟨rfl, hw', -⟩ := hbar_split
          simp only [Prod.mk.injEq, Event.wait.injEq] at hw'
          obtain ⟨-, -, -, rfl, -⟩ := hw'
          simp [Trace.arrivals, Event.bump?, notifyBarrierCounter]
        | cons _ _ =>
          simp only [List.cons_append, List.cons.injEq] at hbar_split
          have := congrArg List.length hbar_split.2.2; simp at this
    | 3 =>
      simp only [expectedTwoRoundBar, List.take_succ_cons, List.take_zero, List.append_assoc,
        List.cons_append, List.nil_append] at hbar_split
      cases hpre : barrierTraceOf who pre with
      | nil => rw [hpre] at hbar_split; simp at hbar_split
      | cons _ zs1 =>
        rw [hpre] at hbar_split
        cases zs1 with
        | nil =>
          simp only [List.cons_append, List.nil_append, List.cons.injEq] at hbar_split
          obtain ⟨rfl, hw', -⟩ := hbar_split
          simp only [Prod.mk.injEq, Event.wait.injEq] at hw'
          obtain ⟨-, -, -, rfl, -⟩ := hw'
          simp [Trace.arrivals, Event.bump?, notifyBarrierCounter]
        | cons _ zs2 =>
          cases zs2 with
          | nil =>
            simp only [List.cons_append, List.nil_append, List.cons.injEq] at hbar_split
            exact absurd hbar_split.2.2.1 hne_wr
          | cons _ _ =>
            simp only [List.cons_append, List.cons.injEq] at hbar_split
            have := congrArg List.length hbar_split.2.2.2; simp at this
    | 4 =>
      simp only [expectedTwoRoundBar, List.take_succ_cons, List.take_zero, List.append_assoc,
        List.cons_append, List.nil_append] at hbar_split
      cases hpre : barrierTraceOf who pre with
      | nil => rw [hpre] at hbar_split; simp at hbar_split
      | cons _ zs1 =>
        rw [hpre] at hbar_split
        cases zs1 with
        | nil =>
          simp only [List.cons_append, List.nil_append, List.cons.injEq] at hbar_split
          obtain ⟨rfl, hw', -⟩ := hbar_split
          simp only [Prod.mk.injEq, Event.wait.injEq] at hw'
          obtain ⟨-, -, -, rfl, -⟩ := hw'
          simp [Trace.arrivals, Event.bump?, notifyBarrierCounter]
        | cons _ zs2 =>
          cases zs2 with
          | nil =>
            simp only [List.cons_append, List.nil_append, List.cons.injEq] at hbar_split
            exact absurd hbar_split.2.2.1 hne_wr
          | cons _ zs3 =>
            cases zs3 with
            | nil =>
              simp only [List.cons_append, List.nil_append, List.cons.injEq] at hbar_split
              obtain ⟨rfl, rfl, rfl, hw', -⟩ := hbar_split
              simp only [Prod.mk.injEq, Event.wait.injEq] at hw'
              obtain ⟨-, -, -, rfl, -⟩ := hw'
              simp [Trace.arrivals, Event.bump?, notifyBarrierCounter]
            | cons _ _ =>
              simp only [List.cons_append, List.cons.injEq] at hbar_split
              have := congrArg List.length hbar_split.2.2.2.2; simp at this
    | _ + 5 => omega

theorem arrivals_of_expectedTwoRoundBar (numRanks : Nat) (acq : Mode) (who : Agent)
    {tr : Trace} {st : Nat}
    (hbar : barrierTraceOf who tr = expectedTwoRoundBar numRanks acq who st) :
    Trace.arrivals tr who notifyBarrierCounter =
      match st with | 0 => 0 | 1 | 2 => 1 | _ => 2 := by
  have h1 : Trace.arrivals tr who (.rendezvous 2) =
      Trace.arrivals (expectedTwoRoundBar numRanks acq who st) who (.rendezvous 2) := by
    rw [trace_arrivals_eq_barrierTraceOf who 2 tr, hbar]
  change Trace.arrivals tr who (.rendezvous 2) = _
  rw [h1]
  match st with
  | 0 | 1 | 2 | 3 => simp [expectedTwoRoundBar, Trace.arrivals, Event.bump?, notifyBarrierCounter]
  | st' + 4 =>
    unfold expectedTwoRoundBar
    rw [List.take_of_length_le (by simp)]
    simp [Trace.arrivals, Event.bump?, notifyBarrierCounter]

/-- Find the history index `i` of `a`'s `k`-th bump to `.rendezvous id` (with `k > 0`) in a
transfer-free history (`hnoDel`). -/
theorem exists_kth_bump_idx_of_noDel {h : History} {id k : Nat} {a : Agent} {m : Mode}
    (hnoDel : ∀ o ∈ h, ∀ a' t s, o ≠ .delivered a' t s)
    (hnoComplete : ∀ o ∈ h, ∀ a' t, o.event? ≠ some (a', .complete t))
    (hk : 0 < k)
    (hge : k ≤ (h.filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = a ∧ ae.2.bump? = some ⟨.rendezvous id, .add, 1, m⟩))) :
    ∃ i < h.length,
      (h[i]? >>= Occurrence.event?) = some (a, .bump ⟨.rendezvous id, .add, 1, m⟩) ∧
      ((h.take (i + 1)).filterMap Occurrence.event?).countP
        (fun ae => decide (ae.1 = a ∧ ae.2.bump? = some ⟨.rendezvous id, .add, 1, m⟩)) = k := by
  induction h using List.reverseRecOn with
  | nil => simp at hge; omega
  | append_singleton h o ih =>
    by_cases hprev : k ≤ (h.filterMap Occurrence.event?).countP
        (fun ae => decide (ae.1 = a ∧ ae.2.bump? = some ⟨.rendezvous id, .add, 1, m⟩))
    · obtain ⟨i, hi_lt, hi_ev, hi_cnt⟩ :=
        ih (fun o' ho' => hnoDel o' (by simp [ho'])) (fun o' ho' => hnoComplete o' (by simp [ho'])) hprev
      refine ⟨i, by simp; omega, ?_, ?_⟩
      · rw [List.getElem?_append_left hi_lt]; exact hi_ev
      · rw [List.take_append_of_le_length (by omega)]; exact hi_cnt
    · cases ho : o.event? with
      | none =>
        have h0 : ((h ++ [o]).filterMap Occurrence.event?).countP
            (fun ae => decide (ae.1 = a ∧ ae.2.bump? = some ⟨.rendezvous id, .add, 1, m⟩)) =
          (h.filterMap Occurrence.event?).countP
            (fun ae => decide (ae.1 = a ∧ ae.2.bump? = some ⟨.rendezvous id, .add, 1, m⟩)) := by
          rw [List.filterMap_append, List.countP_append]; simp [ho]
        rw [h0] at hge; omega
      | some ae =>
        have h1_snoc : ((h ++ [o]).filterMap Occurrence.event?).countP
            (fun ae => decide (ae.1 = a ∧ ae.2.bump? = some ⟨.rendezvous id, .add, 1, m⟩)) =
          (h.filterMap Occurrence.event?).countP
            (fun ae => decide (ae.1 = a ∧ ae.2.bump? = some ⟨.rendezvous id, .add, 1, m⟩)) +
          (if ae.1 = a ∧ ae.2.bump? = some ⟨.rendezvous id, .add, 1, m⟩ then 1 else 0) := by
          rw [List.filterMap_append, List.countP_append]; simp [ho]
        rw [h1_snoc] at hge
        split_ifs at hge with hae
        · refine ⟨h.length, by simp, ?_, ?_⟩
          · rw [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self]
            change o.event? = _
            rw [ho]; congr 1
            obtain ⟨h1, h2⟩ := hae
            cases h2' : ae.2 with
            | bump bm =>
              simp [h2', Event.bump?] at h2
              exact Prod.ext h1 (by rw [h2', h2])
            | complete tr =>
              exact absurd (by rw [ho]; congr 1; exact Prod.ext rfl h2') (hnoComplete o (by simp) ae.1 tr)
            | _ => simp [h2', Event.bump?] at h2
          · rw [List.take_of_length_le (by simp), h1_snoc]
            simp only [hae, and_self, ite_true]
            omega
        · omega

theorem SingletonLaunch.no_complete {P : Type} {l : Launch P} (sl : SingletonLaunch l)
    {σ : DistState} {sched : Schedule} {f : Config P} (run : Run l (l.initial σ) sched f)
    (hnoCompEmit : ∀ a pc σ h t k, (l.program a).next pc σ = .emitGroup h t k →
      ∀ tr, h.event ≠ .complete tr) :
    ∀ o ∈ f.history, ∀ a t, o.event? ≠ some (a, .complete t) := by
  refine Run.induction_snoc (fun s =>
      (∀ o ∈ s.history, ∀ a t, o.event? ≠ some (a, .complete t)) ∧
      (∀ a h t k, s.pc a = some (.waiting h t k) → ∀ tr, h.event ≠ .complete tr)) ?_ ?_ run |>.1
  · exact ⟨fun _ ho => by simp [Launch.initial] at ho,
      fun a _ _ _ hpc => by cases hs : l.start a <;> simp [Launch.initial, hs] at hpc⟩
  · intro cs s u ch r₁ ⟨hh, hw⟩ mv
    have hp := sl.no_pending r₁
    cases mv with
    | @segment a pc seg mem atPC hcode _ _ hsucc =>
      rw [sl.seg] at hcode; subst hcode; simp [idleSegment] at hsucc; subst hsucc
      refine ⟨fun o ho a' t' hev => ?_, fun b h' t' k' hpc tr => ?_⟩
      · simp only [List.mem_append, List.mem_singleton] at ho
        rcases ho with ho | rfl
        · exact hh o ho a' t' hev
        · simp [Occurrence.event?] at hev
      · by_cases hb : b = a
        · subst hb; simp only [Function.update_self] at hpc
          cases hnx : (l.program b).next pc s.mem with
          | finish => simp [hnx, Next.cursor] at hpc
          | emitGroup h0 t0 k0 =>
            simp only [hnx, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            obtain ⟨rfl, rfl, rfl⟩ := hpc
            exact hnoCompEmit b pc s.mem h0 t0 k0 hnx tr
        · simp only [Function.update_of_ne hb] at hpc; exact hw b h' t' k' hpc tr
    | @fire a h' t' k' final vals atPC _ hevs =>
      obtain ⟨-, -, -, hwait⟩ := sl.run_invariants r₁
      obtain ⟨-, rfl, -⟩ := hwait a h' t' k' atPC
      cases hevs with
      | cons _ _ _ _ hrest =>
        cases hrest
        refine ⟨fun o ho a' tr hev => ?_, fun b h0 t0 k0 hpc tr => ?_⟩
        · simp only [List.mem_append, List.mem_singleton] at ho
          rcases ho with ho | rfl
          · exact hh o ho a' tr hev
          · simp [Occurrence.event?] at hev
            exact hw a h' [] k' atPC tr hev.2
        · by_cases hb : b = a
          · subst hb; simp at hpc
          · simp only [Function.update_of_ne hb] at hpc; exact hw b h0 t0 k0 hpc tr
    | deliver hout _ _ _ _ _ _ => rw [hp] at hout; simp at hout

/-! ## 3. Repaired K23 (`notify_dispatch_main`, `DD:37–120`) -/

/-- Protocol variant for K23/K24 notify kernels (repaired exit acquire vs single-change
negative controls). -/
structure NotifyVariant where
  /-- Exit wait mode of `T.barrier_blocks` (`DD:70, 99, 208`):
  `.atomic .sys .acquire` (repaired E-TS19) vs `.plain` (unrepaired). -/
  barrierExitMode : Mode := .atomic .sys .acquire
  /-- Symmetric heap accessibility across ranks (`false` triggers cross-rank fault). -/
  symmetric : Bool := Bool.true
  deriving DecidableEq, Repr

def repairedNotifyVariant : NotifyVariant := {}
def unrepairedBarrierVariant : NotifyVariant := { barrierExitMode := .plain }
def nonSymmetricNotifyVariant : NotifyVariant := { symmetric := Bool.false }

/-- Program counter for K23 (`notify_dispatch_main`, `DD:37–120`). -/
inductive K23PC where
  | sendCount (d : Nat)
  | barrier1Arrive
  | barrier1Wait
  | readPrefix (s : Nat) (acc : Nat)
  | writePrefix (s : Nat) (acc : Nat)
  | zeroCtrl (s : Nat) (slot : Fin 4)
  | barrier2Arrive
  | barrier2Wait
  | done
  deriving DecidableEq

/-- Transition function of `notifyAgent r` in K23 (singleton emissions, symbolic in
`numRanks`, `numTokens`, `R`). -/
def k23Next (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens)
    (v : NotifyVariant) (r : Fin numRanks) : K23PC → Next K23PC
  | .sendCount d =>
    if hd : d < numRanks then
      .emitGroup
        ⟨notifyAgent r, .access .store (perRankBufAddr r.val d) .plain,
          .store (.of .nat (count R r ⟨d, hd⟩))⟩ []
        (fun _ => if d + 1 < numRanks then .sendCount (d + 1) else .barrier1Arrive)
    else .finish
  | .barrier1Arrive =>
    .emitGroup
      ⟨notifyAgent r, .bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩, .noValue⟩ []
      (fun _ => .barrier1Wait)
  | .barrier1Wait =>
    .emitGroup
      ⟨notifyAgent r, .wait notifyBarrierCounter .ge (1 * numRanks) v.barrierExitMode, .noValue⟩ []
      (fun _ => .readPrefix 0 0)
  | .readPrefix s acc =>
    .emitGroup
      ⟨notifyAgent r, .access .load (perRankBufAddr s r.val) .plain, .noValue⟩ []
      (fun res =>
        match res with
        | [some cell] => .writePrefix s (acc + (cell.readAs .nat).getD 0)
        | _ => .writePrefix s acc)
  | .writePrefix s acc =>
    .emitGroup
      ⟨notifyAgent r, .access .store (rankPrefixAddr s r.val) .plain, .store (.of .nat acc)⟩ []
      (fun _ => if s + 1 < numRanks then .readPrefix (s + 1) acc else .zeroCtrl 0 ⟨0, by decide⟩)
  | .zeroCtrl s slot =>
    .emitGroup
      ⟨notifyAgent r, .access .store (ctrlAddr s r.val slot) .plain, .store (.of .nat 0)⟩ []
      (fun _ =>
        if h : slot.val + 1 < 4 then .zeroCtrl s ⟨slot.val + 1, h⟩
        else if s + 1 < numRanks then .zeroCtrl (s + 1) ⟨0, by decide⟩
        else .barrier2Arrive)
  | .barrier2Arrive =>
    .emitGroup
      ⟨notifyAgent r, .bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩, .noValue⟩ []
      (fun _ => .barrier2Wait)
  | .barrier2Wait =>
    .emitGroup
      ⟨notifyAgent r, .wait notifyBarrierCounter .ge (2 * numRanks) v.barrierExitMode, .noValue⟩ []
      (fun _ => .done)
  | .done => .finish

/-- Sound S4 launch for repaired (or variant) K23 `notify_dispatch_main` (`DD:37–120`). -/
def repairedK23Launch (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens)
    (v : NotifyVariant := repairedNotifyVariant) : Launch K23PC where
  program a :=
    ⟨fun _ => idleSegment a,
     fun pc _ =>
       match notifyRank? numRanks a with
       | some r => k23Next numRanks numTokens R v r pc
       | none => .finish⟩
  start a := if (notifyRank? numRanks a).isSome then some (.sendCount 0) else none
  symm _ := v.symmetric
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster c := if c = notifyBarrierCounter then some (notifyRoster numRanks) else none
  cells := notifyCellWrites

theorem repairedK23_singleton (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens)
    (v : NotifyVariant) : SingletonLaunch (repairedK23Launch numRanks numTokens R v) where
  seg _ _ := rfl
  next_indep _ _ _ _ := rfl
  singleton a pc _ h t k hnx := by
    simp only [repairedK23Launch] at hnx
    cases hr : notifyRank? numRanks a with
    | none => simp [hr] at hnx
    | some r =>
      have ha : a = notifyAgent r := (notifyRank?_eq_some_iff).mp hr
      simp only [hr] at hnx
      match pc with
      | .sendCount d =>
        simp only [k23Next] at hnx
        split at hnx
        · cases hnx; exact ⟨ha.symm, rfl, fun _ hc => by cases hc⟩
        · cases hnx
      | .barrier1Arrive | .barrier1Wait | .readPrefix _ _ | .writePrefix _ _ |
        .zeroCtrl _ _ | .barrier2Arrive | .barrier2Wait =>
        simp only [k23Next] at hnx; cases hnx
        exact ⟨ha.symm, rfl, fun _ hc => by cases hc⟩
      | .done => simp [k23Next] at hnx
  grid a c hstart hcta := by
    simp only [repairedK23Launch] at hstart ⊢
    cases hr : notifyRank? numRanks a with
    | none => simp [hr] at hstart
    | some r =>
      have ha := (notifyRank?_eq_some_iff).mp hr
      rw [ha, notifyAgent, Agent.cta?] at hcta
      cases hcta; rfl
  cells_eq := rfl

private theorem k23_noCompEmit (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens)
    (v : NotifyVariant) :
    ∀ a pc σ h t k, (repairedK23Launch numRanks numTokens R v |>.program a).next pc σ = .emitGroup h t k →
      ∀ tr, h.event ≠ .complete tr := by
  intro a pc _ h t k hnx tr
  simp only [repairedK23Launch] at hnx
  cases hr : notifyRank? numRanks a with
  | none => simp [hr] at hnx
  | some r =>
    simp only [hr] at hnx
    cases pc with
    | sendCount d =>
      simp only [k23Next] at hnx; split at hnx <;> cases hnx; intro hc; cases hc
    | done => simp [k23Next] at hnx
    | _ => simp only [k23Next] at hnx; cases hnx; intro hc; cases hc

/-- Monotone step index of a K23 PC (0 .. `7 * numRanks + 4`). -/
def k23Idx (numRanks : Nat) : K23PC → Nat
  | .sendCount d => d
  | .barrier1Arrive => numRanks
  | .barrier1Wait => numRanks + 1
  | .readPrefix s _ => numRanks + 2 + 2 * s
  | .writePrefix s _ => numRanks + 2 + 2 * s + 1
  | .zeroCtrl s slot => 3 * numRanks + 2 + 4 * s + slot.val
  | .barrier2Arrive => 7 * numRanks + 2
  | .barrier2Wait => 7 * numRanks + 3
  | .done => 7 * numRanks + 4

/-- Barrier phase of a K23 PC (0..4). -/
def k23BarStage : K23PC → Nat
  | .sendCount _ | .barrier1Arrive => 0
  | .barrier1Wait => 1
  | .readPrefix _ _ | .writePrefix _ _ | .zeroCtrl _ _ | .barrier2Arrive => 2
  | .barrier2Wait => 3
  | .done => 4

/-- Valid K23 PC bounds. -/
def k23PCValid (numRanks : Nat) : K23PC → Prop
  | .sendCount d => d < numRanks
  | .readPrefix s _ | .writePrefix s _ | .zeroCtrl s _ => s < numRanks
  | _ => True

/-- Current PC underlying a K23 cursor (`none` when agent is finished). -/
def k23CursorPC (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens)
    (v : NotifyVariant) (r : Fin numRanks) (c : Option (Cursor K23PC)) : Option K23PC → Prop
  | some pc =>
    k23PCValid numRanks pc ∧
      (c = some (.ready pc) ∨
        ∃ h k, k23Next numRanks numTokens R v r pc = .emitGroup h [] k ∧ c = some (.waiting h [] k))
  | none => c = none

private theorem k23_cursorPC_unique {numRanks numTokens : Nat} {R : MoERouting numRanks numTokens}
    {v : NotifyVariant} {r : Fin numRanks} {c : Option (Cursor K23PC)} {opc₁ opc₂ : Option K23PC}
    (h1 : k23CursorPC numRanks numTokens R v r c opc₁)
    (h2 : k23CursorPC numRanks numTokens R v r c opc₂) : opc₁ = opc₂ := by
  cases opc₁ with
  | none =>
    cases opc₂ with
    | none => rfl
    | some pc₂ =>
      obtain ⟨-, hr | ⟨_, _, -, hw⟩⟩ := h2 <;> rw [h1] at * <;> cases ‹_›
  | some pc₁ =>
    cases opc₂ with
    | none =>
      obtain ⟨-, hr | ⟨_, _, -, hw⟩⟩ := h1 <;> rw [h2] at * <;> cases ‹_›
    | some pc₂ =>
      congr 1
      obtain ⟨hv1, hr1 | ⟨h1', k1', hnx1, hw1⟩⟩ := h1 <;>
        obtain ⟨hv2, hr2 | ⟨h2', k2', hnx2, hw2⟩⟩ := h2
      · rw [hr1] at hr2; cases hr2; rfl
      · rw [hr1] at hw2; cases hw2
      · rw [hw1] at hr2; cases hr2
      · rw [hw1] at hw2
        simp only [Option.some.injEq, Cursor.waiting.injEq] at hw2
        obtain ⟨rfl, -, rfl⟩ := hw2
        have hnx : k23Next numRanks numTokens R v r pc₁ = k23Next numRanks numTokens R v r pc₂ :=
          hnx1.trans hnx2.symm
        cases pc₁ <;> cases pc₂
        all_goals simp only [k23PCValid] at hv1 hv2
        all_goals simp only [k23Next, hv1, hv2, dite_true] at hnx
        all_goals first
          | rfl
          | (have hk0 := congrFun (Next.emitGroup.inj hnx).2.2 []; exact absurd hk0 (by decide))
          | (cases hnx <;> rfl)
          | (simp only [Next.emitGroup.injEq, Emission.mk.injEq, Event.access.injEq,
               AccessValue.store.injEq, MemCell.of, Sigma.mk.injEq, heq_eq_eq, true_and, and_true] at hnx
             first
             | (obtain ⟨⟨haddr, -⟩, -⟩ := hnx
                first
                | (obtain ⟨-, rfl⟩ := perRankBufAddr_inj haddr; rfl)
                | exact absurd haddr (ctrlAddr_ne_perRankBufAddr _ _ _ _ _).symm
                | exact absurd haddr (ctrlAddr_ne_perRankBufAddr _ _ _ _ _)
                | exact absurd haddr (ctrlAddr_ne_rankPrefixAddr _ _ _ _ _).symm
                | exact absurd haddr (ctrlAddr_ne_rankPrefixAddr _ _ _ _ _)
                | exact absurd haddr (rankPrefixAddr_ne_perRankBufAddr _ _ _ _).symm
                | exact absurd haddr (rankPrefixAddr_ne_perRankBufAddr _ _ _ _))
             | (obtain ⟨⟨haddr, hval⟩, hk⟩ := hnx
                first
                | (obtain ⟨rfl, -⟩ := rankPrefixAddr_inj haddr; subst hval; rfl)
                | (obtain ⟨rfl, -, rfl⟩ := ctrlAddr_inj haddr; rfl))
             | (obtain ⟨haddr, hk⟩ := hnx
                first
                | (obtain ⟨rfl, -, rfl⟩ := ctrlAddr_inj haddr; rfl)
                | (obtain ⟨rfl, -⟩ := perRankBufAddr_inj haddr
                   have hk0 := congrFun hk [none]; simp at hk0; subst hk0; rfl)))

/-- Structural & roster invariant maintained on every reachable configuration of K23. -/
def K23StructInv (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens)
    (v : NotifyVariant) (f : Config K23PC) : Prop :=
  (∀ a, notifyRank? numRanks a = none → f.pc a = none) ∧
  (∀ x ∈ f.trace, ∃ r : Fin numRanks, x.1 = notifyAgent r) ∧
  (∀ x ∈ f.trace,
    (∀ b, x.2.bump? = some b → b.counter.IsBarrier →
      b = ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩) ∧
    (∀ c cmp n m, x.2 = .wait c cmp n m →
      c = notifyBarrierCounter ∧ cmp = .ge ∧ m = v.barrierExitMode) ∧
    (∀ c m, x.2.releaseOf? = some (c, m) → ¬ c.IsBarrier → m = .plain) ∧
    (∀ b, x.2.bump? = some b → b.counter.IsBarrier)) ∧
  (∀ r : Fin numRanks, ∃ opc : Option K23PC,
    k23CursorPC numRanks numTokens R v r (f.pc (notifyAgent r)) opc ∧
    barrierTraceOf (notifyAgent r) f.trace =
      expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r)
        (match opc with | some pc => k23BarStage pc | none => 4)) ∧
  (∀ o ∈ f.history, ∀ k p m, o.access p k m →
    (∃ s d : Fin numRanks, p = perRankBufAddr s.val d.val ∧
      ((o.owner = notifyAgent s ∧ k = .store ∧ m = .plain) ∨
       (o.owner = notifyAgent d ∧ k = .load ∧ m = .plain))) ∨
    (∃ s d : Fin numRanks, p = rankPrefixAddr s.val d.val ∧
      o.owner = notifyAgent d ∧ k = .store ∧ m = .plain) ∨
    (∃ s d : Fin numRanks, ∃ slot : Fin 4, p = ctrlAddr s.val d.val slot ∧
      o.owner = notifyAgent d ∧ k = .store ∧ m = .plain))

theorem k23StructInv_of_run (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens)
    (v : NotifyVariant) (σ : DistState) {sched : Schedule} {f : Config K23PC}
    (run : Run (repairedK23Launch numRanks numTokens R v)
      ((repairedK23Launch numRanks numTokens R v).initial σ) sched f) :
    K23StructInv numRanks numTokens R v f := by
  have sl := repairedK23_singleton numRanks numTokens R v
  refine Run.induction_snoc (K23StructInv numRanks numTokens R v) ?_ ?_ run
  · refine ⟨fun a ha => by simp [Launch.initial, repairedK23Launch, ha],
      fun _ hx => by simp [Launch.initial, Machine.trace] at hx,
      fun _ hx => by simp [Launch.initial, Machine.trace] at hx,
      fun r => ⟨some (.sendCount 0), ⟨Nat.zero_lt_of_lt r.isLt, Or.inl (by simp [Launch.initial, repairedK23Launch])⟩,
        by simp [Launch.initial, Machine.trace, barrierTraceOf, expectedTwoRoundBar, k23BarStage]⟩,
      fun _ ho => by simp [Launch.initial] at ho⟩
  · intro cs s u ch r₁ ⟨hnone, htr_rank, htr_bar, hcur, hacc⟩ mv
    have hp := sl.no_pending r₁
    cases mv with
    | @segment a pc seg mem atPC hcode _ _ hsucc =>
      have hseg : seg = idleSegment a := by rw [hcode]; rfl
      subst hseg; simp [idleSegment] at hsucc; subst hsucc
      have htr_eq : ∀ pc', ({ s with
          history := s.history ++ [Occurrence.segment a ((idleSegment a).reads s.mem) ((idleSegment a).writes s.mem)],
          pc := pc' } : Config K23PC).trace = s.trace := fun _ => by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      refine ⟨?_, ?_, ?_, ?_, ?_⟩
      · intro b hb
        by_cases hba : b = a
        · subst hba; rw [hnone b hb] at atPC; cases atPC
        · simp [Function.update_of_ne hba, hnone b hb]
      · intro x hx; rw [htr_eq] at hx; exact htr_rank x hx
      · intro x hx; rw [htr_eq] at hx; exact htr_bar x hx
      · intro r
        rw [htr_eq]
        obtain ⟨opc, hpc_r, hbar_r⟩ := hcur r
        by_cases hra : notifyAgent r = a
        · rw [hra] at hpc_r hbar_r ⊢
          simp only [Function.update_self]
          cases opc with
          | none => rw [hpc_r] at atPC; cases atPC
          | some pc' =>
            obtain ⟨hval, hready | ⟨h, k, -, hwaiting⟩⟩ := hpc_r
            · rw [atPC] at hready; cases hready
              have hr_eq : notifyRank? numRanks a = some r := by rw [← hra]; exact notifyRank?_notifyAgent r
              cases hnx : k23Next numRanks numTokens R v r pc with
              | finish =>
                cases pc with
                | sendCount d => simp [k23PCValid] at hval; simp [k23Next, hval] at hnx
                | done =>
                  refine ⟨none, by simp [k23CursorPC, repairedK23Launch, hr_eq, hnx, Next.cursor], hbar_r⟩
                | _ => simp [k23Next] at hnx
              | emitGroup h0 t0 k0 =>
                have ht0 : t0 = [] := by
                  cases pc with
                  | sendCount d => simp [k23PCValid] at hval; simp [k23Next, hval] at hnx; exact hnx.2.1
                  | done => simp [k23Next] at hnx
                  | _ => simp [k23Next] at hnx; exact hnx.2.1
                subst ht0
                exact ⟨some pc, ⟨hval, Or.inr ⟨h0, k0, hnx, by simp [repairedK23Launch, hr_eq, hnx, Next.cursor]⟩⟩, hbar_r⟩
            · rw [atPC] at hwaiting; cases hwaiting
        · simp only [Function.update_of_ne hra]; exact ⟨opc, hpc_r, hbar_r⟩
      · intro o ho k p m hoacc
        simp only [List.mem_append, List.mem_singleton] at ho
        rcases ho with ho | rfl
        · exact hacc o ho k p m hoacc
        · cases k <;> cases m <;> simp [Occurrence.access, idleSegment] at hoacc
    | @fire a h t k final vals atPC _ hevs =>
      have hr_some : ∃ r : Fin numRanks, a = notifyAgent r := by
        cases hr : notifyRank? numRanks a with
        | none => rw [hnone a hr] at atPC; cases atPC
        | some r => exact ⟨r, (notifyRank?_eq_some_iff).mp hr⟩
      obtain ⟨r₀, rfl⟩ := hr_some
      obtain ⟨opc₀, hpc₀, hbar₀⟩ := hcur r₀
      cases opc₀ with
      | none => rw [hpc₀] at atPC; cases atPC
      | some pc₀ =>
        obtain ⟨hval₀, hready | ⟨h', k', hnx₀, hwait₀⟩⟩ := hpc₀
        · rw [atPC] at hready; cases hready
        · rw [atPC] at hwait₀
          simp only [Option.some.injEq, Cursor.waiting.injEq] at hwait₀
          obtain ⟨rfl, rfl, rfl⟩ := hwait₀
          cases hevs with
          | cons _ _ _ hfire hrest =>
            cases hrest
            have htr_u : ∀ (m' : DistState) (p' : List Outstanding) (pc' : Agent → Option (Cursor K23PC)),
                ({ mem := m', history := s.history ++ [Occurrence.issued (notifyAgent r₀) h],
                   pending := p', pc := pc' } : Config K23PC).trace = s.trace ++ [(h.actor, h.event)] :=
              fun _ _ _ => by simp [Machine.trace, List.filterMap_append, Occurrence.event?]
            cases pc₀ with
            | sendCount d =>
              simp only [k23PCValid] at hval₀
              simp only [k23Next, hval₀, dite_true, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, rfl⟩ := hnx₀
              refine ⟨fun b hb => by
                  have hne : b ≠ notifyAgent r₀ := fun e => by rw [e, notifyRank?_notifyAgent] at hb; cases hb
                  simp [Function.update_of_ne hne, hnone b hb],
                fun x hx => by
                  rw [htr_u, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact htr_rank x hx
                  · exact ⟨r₀, rfl⟩,
                fun x hx => by
                  rw [htr_u, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact htr_bar x hx
                  · exact ⟨(fun _ hb => by simp [Event.bump?] at hb), (fun _ _ _ _ hw => by cases hw),
                      (fun _ _ hr _ => by simp [Event.releaseOf?, AccessKind.writes] at hr; exact hr.2.symm),
                      (fun _ hb => by simp [Event.bump?] at hb)⟩,
                fun r => by
                  rw [htr_u, barrierTraceOf_snoc_nonbar ⟨fun _ hb => by simp [Event.bump?] at hb, fun _ _ _ _ hw => by cases hw⟩]
                  by_cases hr : r = r₀
                  · subst hr; simp only [Function.update_self]
                    by_cases hd1 : d + 1 < numRanks
                    · exact ⟨some (.sendCount (d + 1)), ⟨hd1, Or.inl (by simp [hd1])⟩, hbar₀⟩
                    · exact ⟨some .barrier1Arrive, ⟨trivial, Or.inl (by simp [hd1])⟩, hbar₀⟩
                  · simp only [Function.update_of_ne (fun e => hr (notifyAgent_injective e))]; exact hcur r,
                fun o ho k p m hoacc => by
                  simp only [List.mem_append, List.mem_singleton] at ho
                  rcases ho with ho | rfl
                  · exact hacc o ho k p m hoacc
                  · simp [Occurrence.access, Event.accesses] at hoacc
                    obtain ⟨rfl, rfl, rfl⟩ := hoacc
                    exact Or.inl ⟨r₀, ⟨d, hval₀⟩, rfl, Or.inl ⟨rfl, rfl, rfl⟩⟩⟩
            | barrier1Arrive =>
              simp only [k23Next, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, rfl⟩ := hnx₀
              refine ⟨fun b hb => by
                  have hne : b ≠ notifyAgent r₀ := fun e => by rw [e, notifyRank?_notifyAgent] at hb; cases hb
                  simp [Function.update_of_ne hne, hnone b hb],
                fun x hx => by
                  rw [htr_u, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact htr_rank x hx
                  · exact ⟨r₀, rfl⟩,
                fun x hx => by
                  rw [htr_u, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact htr_bar x hx
                  · exact ⟨(fun b hb _ => by simp [Event.bump?] at hb; exact hb.symm),
                      (fun _ _ _ _ hw => by cases hw),
                      (fun c _ hr hnb => by simp [Event.releaseOf?] at hr; exact absurd (hr.1 ▸ (trivial : notifyBarrierCounter.IsBarrier)) hnb),
                      (fun b hb => by simp [Event.bump?] at hb; rw [← hb]; trivial)⟩,
                fun r => by
                  rw [htr_u]
                  by_cases hr : r = r₀
                  · subst hr
                    simp only [Function.update_self]
                    refine ⟨some .barrier1Wait, ⟨trivial, Or.inl rfl⟩, ?_⟩
                    simp only [notifyBarrierCounter]
                    rw [barrierTraceOf_snoc_bar_eq (Or.inl ⟨2, .add, 1, .atomic .sys .release, rfl⟩)]
                    change barrierTraceOf (notifyAgent r) s.trace ++ _ = _
                    rw [hbar₀]; rfl
                  · rw [barrierTraceOf_snoc_ne (fun e => hr (notifyAgent_injective e).symm)]
                    simp only [Function.update_of_ne (fun e => hr (notifyAgent_injective e))]; exact hcur r,
                fun o ho k p m hoacc => by
                  simp only [List.mem_append, List.mem_singleton] at ho
                  rcases ho with ho | rfl
                  · exact hacc o ho k p m hoacc
                  · simp [Occurrence.access, Event.accesses, Bump.accesses, notifyBarrierCounter] at hoacc⟩
            | barrier1Wait =>
              simp only [k23Next, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, rfl⟩ := hnx₀
              refine ⟨fun b hb => by
                  have hne : b ≠ notifyAgent r₀ := fun e => by rw [e, notifyRank?_notifyAgent] at hb; cases hb
                  simp [Function.update_of_ne hne, hnone b hb],
                fun x hx => by
                  rw [htr_u, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact htr_rank x hx
                  · exact ⟨r₀, rfl⟩,
                fun x hx => by
                  rw [htr_u, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact htr_bar x hx
                  · exact ⟨(fun _ hb => by simp [Event.bump?] at hb),
                      (fun _ _ _ _ hw => by cases hw; exact ⟨rfl, rfl, rfl⟩),
                      (fun _ _ hr _ => by simp [Event.releaseOf?] at hr),
                      (fun _ hb => by simp [Event.bump?] at hb)⟩,
                fun r => by
                  rw [htr_u]
                  by_cases hr : r = r₀
                  · subst hr
                    simp only [Function.update_self]
                    refine ⟨some (.readPrefix 0 0), ⟨Nat.zero_lt_of_lt r.isLt, Or.inl rfl⟩, ?_⟩
                    simp only [notifyBarrierCounter]
                    rw [barrierTraceOf_snoc_bar_eq (Or.inr ⟨2, .ge, 1 * numRanks, v.barrierExitMode, rfl⟩)]
                    change barrierTraceOf (notifyAgent r) s.trace ++ _ = _
                    rw [hbar₀]; rfl
                  · rw [barrierTraceOf_snoc_ne (fun e => hr (notifyAgent_injective e).symm)]
                    simp only [Function.update_of_ne (fun e => hr (notifyAgent_injective e))]; exact hcur r,
                fun o ho k p m hoacc => by
                  simp only [List.mem_append, List.mem_singleton] at ho
                  rcases ho with ho | rfl
                  · exact hacc o ho k p m hoacc
                  · simp [Occurrence.access, Event.accesses, notifyBarrierCounter] at hoacc⟩
            | readPrefix s' acc =>
              simp only [k23PCValid] at hval₀
              simp only [k23Next, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, rfl⟩ := hnx₀
              refine ⟨fun b hb => by
                  have hne : b ≠ notifyAgent r₀ := fun e => by rw [e, notifyRank?_notifyAgent] at hb; cases hb
                  simp [Function.update_of_ne hne, hnone b hb],
                fun x hx => by
                  rw [htr_u, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact htr_rank x hx
                  · exact ⟨r₀, rfl⟩,
                fun x hx => by
                  rw [htr_u, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact htr_bar x hx
                  · exact ⟨(fun _ hb => by simp [Event.bump?] at hb), (fun _ _ _ _ hw => by cases hw),
                      (fun _ _ hr _ => by simp [Event.releaseOf?, AccessKind.writes] at hr),
                      (fun _ hb => by simp [Event.bump?] at hb)⟩,
                fun r => by
                  rw [htr_u, barrierTraceOf_snoc_nonbar ⟨fun _ hb => by simp [Event.bump?] at hb, fun _ _ _ _ hw => by cases hw⟩]
                  by_cases hr : r = r₀
                  · subst hr; simp only [Function.update_self]; cases hfire
                    exact ⟨some (.writePrefix s' (acc + ((s.mem.cell (perRankBufAddr s' r.val)).readAs .nat).getD 0)),
                      ⟨hval₀, Or.inl rfl⟩, hbar₀⟩
                  · simp only [Function.update_of_ne (fun e => hr (notifyAgent_injective e))]; exact hcur r,
                fun o ho k p m hoacc => by
                  simp only [List.mem_append, List.mem_singleton] at ho
                  rcases ho with ho | rfl
                  · exact hacc o ho k p m hoacc
                  · simp [Occurrence.access, Event.accesses] at hoacc
                    obtain ⟨rfl, rfl, rfl⟩ := hoacc
                    exact Or.inl ⟨⟨s', hval₀⟩, r₀, rfl, Or.inr ⟨rfl, rfl, rfl⟩⟩⟩
            | writePrefix s' acc =>
              simp only [k23PCValid] at hval₀
              simp only [k23Next, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, rfl⟩ := hnx₀
              refine ⟨fun b hb => by
                  have hne : b ≠ notifyAgent r₀ := fun e => by rw [e, notifyRank?_notifyAgent] at hb; cases hb
                  simp [Function.update_of_ne hne, hnone b hb],
                fun x hx => by
                  rw [htr_u, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact htr_rank x hx
                  · exact ⟨r₀, rfl⟩,
                fun x hx => by
                  rw [htr_u, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact htr_bar x hx
                  · exact ⟨(fun _ hb => by simp [Event.bump?] at hb), (fun _ _ _ _ hw => by cases hw),
                      (fun _ _ hr _ => by simp [Event.releaseOf?, AccessKind.writes] at hr; exact hr.2.symm),
                      (fun _ hb => by simp [Event.bump?] at hb)⟩,
                fun r => by
                  rw [htr_u, barrierTraceOf_snoc_nonbar ⟨fun _ hb => by simp [Event.bump?] at hb, fun _ _ _ _ hw => by cases hw⟩]
                  by_cases hr : r = r₀
                  · subst hr; simp only [Function.update_self]
                    by_cases hs1 : s' + 1 < numRanks
                    · exact ⟨some (.readPrefix (s' + 1) acc), ⟨hs1, Or.inl (by simp [hs1])⟩, hbar₀⟩
                    · exact ⟨some (.zeroCtrl 0 ⟨0, by decide⟩), ⟨Nat.zero_lt_of_lt r.isLt, Or.inl (by simp [hs1])⟩, hbar₀⟩
                  · simp only [Function.update_of_ne (fun e => hr (notifyAgent_injective e))]; exact hcur r,
                fun o ho k p m hoacc => by
                  simp only [List.mem_append, List.mem_singleton] at ho
                  rcases ho with ho | rfl
                  · exact hacc o ho k p m hoacc
                  · simp [Occurrence.access, Event.accesses] at hoacc
                    obtain ⟨rfl, rfl, rfl⟩ := hoacc
                    exact Or.inr (Or.inl ⟨⟨s', hval₀⟩, r₀, rfl, rfl, rfl, rfl⟩)⟩
            | zeroCtrl s' slot =>
              simp only [k23PCValid] at hval₀
              simp only [k23Next, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, rfl⟩ := hnx₀
              refine ⟨fun b hb => by
                  have hne : b ≠ notifyAgent r₀ := fun e => by rw [e, notifyRank?_notifyAgent] at hb; cases hb
                  simp [Function.update_of_ne hne, hnone b hb],
                fun x hx => by
                  rw [htr_u, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact htr_rank x hx
                  · exact ⟨r₀, rfl⟩,
                fun x hx => by
                  rw [htr_u, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact htr_bar x hx
                  · exact ⟨(fun _ hb => by simp [Event.bump?] at hb), (fun _ _ _ _ hw => by cases hw),
                      (fun _ _ hr _ => by simp [Event.releaseOf?, AccessKind.writes] at hr; exact hr.2.symm),
                      (fun _ hb => by simp [Event.bump?] at hb)⟩,
                fun r => by
                  rw [htr_u, barrierTraceOf_snoc_nonbar ⟨fun _ hb => by simp [Event.bump?] at hb, fun _ _ _ _ hw => by cases hw⟩]
                  by_cases hr : r = r₀
                  · subst hr; simp only [Function.update_self]
                    by_cases hslot : slot.val + 1 < 4
                    · exact ⟨some (.zeroCtrl s' ⟨slot.val + 1, hslot⟩), ⟨hval₀, Or.inl (by simp [hslot])⟩, hbar₀⟩
                    · by_cases hs1 : s' + 1 < numRanks
                      · exact ⟨some (.zeroCtrl (s' + 1) ⟨0, by decide⟩), ⟨hs1, Or.inl (by simp [hslot, hs1])⟩, hbar₀⟩
                      · exact ⟨some .barrier2Arrive, ⟨trivial, Or.inl (by simp [hslot, hs1])⟩, hbar₀⟩
                  · simp only [Function.update_of_ne (fun e => hr (notifyAgent_injective e))]; exact hcur r,
                fun o ho k p m hoacc => by
                  simp only [List.mem_append, List.mem_singleton] at ho
                  rcases ho with ho | rfl
                  · exact hacc o ho k p m hoacc
                  · simp [Occurrence.access, Event.accesses] at hoacc
                    obtain ⟨rfl, rfl, rfl⟩ := hoacc
                    exact Or.inr (Or.inr ⟨⟨s', hval₀⟩, r₀, slot, rfl, rfl, rfl, rfl⟩)⟩
            | barrier2Arrive =>
              simp only [k23Next, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, rfl⟩ := hnx₀
              refine ⟨fun b hb => by
                  have hne : b ≠ notifyAgent r₀ := fun e => by rw [e, notifyRank?_notifyAgent] at hb; cases hb
                  simp [Function.update_of_ne hne, hnone b hb],
                fun x hx => by
                  rw [htr_u, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact htr_rank x hx
                  · exact ⟨r₀, rfl⟩,
                fun x hx => by
                  rw [htr_u, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact htr_bar x hx
                  · exact ⟨(fun b hb _ => by simp [Event.bump?] at hb; exact hb.symm),
                      (fun _ _ _ _ hw => by cases hw),
                      (fun c _ hr hnb => by simp [Event.releaseOf?] at hr; exact absurd (hr.1 ▸ (trivial : notifyBarrierCounter.IsBarrier)) hnb),
                      (fun b hb => by simp [Event.bump?] at hb; rw [← hb]; trivial)⟩,
                fun r => by
                  rw [htr_u]
                  by_cases hr : r = r₀
                  · subst hr
                    simp only [Function.update_self]
                    refine ⟨some .barrier2Wait, ⟨trivial, Or.inl rfl⟩, ?_⟩
                    simp only [notifyBarrierCounter]
                    rw [barrierTraceOf_snoc_bar_eq (Or.inl ⟨2, .add, 1, .atomic .sys .release, rfl⟩)]
                    change barrierTraceOf (notifyAgent r) s.trace ++ _ = _
                    rw [hbar₀]; rfl
                  · rw [barrierTraceOf_snoc_ne (fun e => hr (notifyAgent_injective e).symm)]
                    simp only [Function.update_of_ne (fun e => hr (notifyAgent_injective e))]; exact hcur r,
                fun o ho k p m hoacc => by
                  simp only [List.mem_append, List.mem_singleton] at ho
                  rcases ho with ho | rfl
                  · exact hacc o ho k p m hoacc
                  · simp [Occurrence.access, Event.accesses, Bump.accesses, notifyBarrierCounter] at hoacc⟩
            | barrier2Wait =>
              simp only [k23Next, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, rfl⟩ := hnx₀
              refine ⟨fun b hb => by
                  have hne : b ≠ notifyAgent r₀ := fun e => by rw [e, notifyRank?_notifyAgent] at hb; cases hb
                  simp [Function.update_of_ne hne, hnone b hb],
                fun x hx => by
                  rw [htr_u, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact htr_rank x hx
                  · exact ⟨r₀, rfl⟩,
                fun x hx => by
                  rw [htr_u, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact htr_bar x hx
                  · exact ⟨(fun _ hb => by simp [Event.bump?] at hb),
                      (fun _ _ _ _ hw => by cases hw; exact ⟨rfl, rfl, rfl⟩),
                      (fun _ _ hr _ => by simp [Event.releaseOf?] at hr),
                      (fun _ hb => by simp [Event.bump?] at hb)⟩,
                fun r => by
                  rw [htr_u]
                  by_cases hr : r = r₀
                  · subst hr
                    simp only [Function.update_self]
                    refine ⟨some .done, ⟨trivial, Or.inl rfl⟩, ?_⟩
                    simp only [notifyBarrierCounter]
                    rw [barrierTraceOf_snoc_bar_eq (Or.inr ⟨2, .ge, 2 * numRanks, v.barrierExitMode, rfl⟩)]
                    change barrierTraceOf (notifyAgent r) s.trace ++ _ = _
                    rw [hbar₀]; rfl
                  · rw [barrierTraceOf_snoc_ne (fun e => hr (notifyAgent_injective e).symm)]
                    simp only [Function.update_of_ne (fun e => hr (notifyAgent_injective e))]; exact hcur r,
                fun o ho k p m hoacc => by
                  simp only [List.mem_append, List.mem_singleton] at ho
                  rcases ho with ho | rfl
                  · exact hacc o ho k p m hoacc
                  · simp [Occurrence.access, Event.accesses, notifyBarrierCounter] at hoacc⟩
            | done => simp [k23Next] at hnx₀
    | deliver hout _ _ _ _ _ _ => rw [hp] at hout; simp at hout

/-- `SoundLaunch` holds unconditionally for K23 for ALL `numRanks`, `numTokens`, `R`, and
ALL `v : NotifyVariant`. -/
theorem repairedK23_soundLaunch (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens)
    (v : NotifyVariant) : SoundLaunch (repairedK23Launch numRanks numTokens R v) := by
  refine (repairedK23_singleton numRanks numTokens R v).soundLaunch_of_rosters ?_
  intro σ sched f run
  have hinv := k23StructInv_of_run numRanks numTokens R v σ run
  apply RosterDiscipline.of_actors
  intro a
  cases hr : notifyRank? numRanks a with
  | none =>
    apply RosterDiscipline.of_quiet
    intro x hx
    have hmem := (List.mem_filter.mp hx).1
    have heq : x.1 = a := of_decide_eq_true (List.mem_filter.mp hx).2
    obtain ⟨r, hr'⟩ := hinv.2.1 x hmem
    rw [heq] at hr'; rw [hr', notifyRank?_notifyAgent] at hr; cases hr
  | some r =>
    have ha : a = notifyAgent r := (notifyRank?_eq_some_iff).mp hr
    subst ha
    obtain ⟨opc, -, hbar⟩ := hinv.2.2.2.1 r
    have hbar_filt : barrierTraceOf (notifyAgent r) (f.trace.filter fun y => decide (y.1 = notifyAgent r)) =
        barrierTraceOf (notifyAgent r) f.trace := by
      unfold barrierTraceOf; rw [List.filter_filter]
      apply List.filter_congr; intro x _; by_cases h : x.1 = notifyAgent r <;> simp [h]
    have hst : (match opc with | some pc => k23BarStage pc | none => 4) ≤ 4 := by
      cases opc with
      | none => exact Nat.le_refl 4
      | some pc => cases pc <;> simp [k23BarStage]
    exact rosterDiscipline_of_expectedTwoRoundBar
      (by simp [repairedK23Launch]) rfl (mem_notifyRoster r)
      (fun x hx => of_decide_eq_true (List.mem_filter.mp hx).2)
      (fun x hx => ⟨(hinv.2.2.1 x (List.mem_filter.mp hx).1).1,
        fun c cmp n m hw _ => (hinv.2.2.1 x (List.mem_filter.mp hx).1).2.1 c cmp n m hw⟩)
      (hbar_filt.trans hbar) hst

/-- Data + phase-ordering invariant on reachable K23 runs. -/
def K23DataInv (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens)
    (v : NotifyVariant) (f : Config K23PC) : Prop :=
  (∀ s d : Fin numRanks,
    (∀ pc, k23CursorPC numRanks numTokens R v s (f.pc (notifyAgent s)) (some pc) →
      d.val < k23Idx numRanks pc → f.mem.cell (perRankBufAddr s.val d.val) = .of .nat (count R s d)) ∧
    (f.pc (notifyAgent s) = none → f.mem.cell (perRankBufAddr s.val d.val) = .of .nat (count R s d))) ∧
  (∀ r : Fin numRanks,
    (∀ s acc, k23CursorPC numRanks numTokens R v r (f.pc (notifyAgent r)) (some (.readPrefix s acc)) →
      acc = prefixSum R s r ∧
      ∀ s' : Fin numRanks, s'.val < s → f.mem.cell (rankPrefixAddr s'.val r.val) = .of .nat (endOffset R s' r)) ∧
    (∀ s acc, k23CursorPC numRanks numTokens R v r (f.pc (notifyAgent r)) (some (.writePrefix s acc)) →
      acc = prefixSum R (s + 1) r ∧
      ∀ s' : Fin numRanks, s'.val < s → f.mem.cell (rankPrefixAddr s'.val r.val) = .of .nat (endOffset R s' r)) ∧
    (∀ pc, k23CursorPC numRanks numTokens R v r (f.pc (notifyAgent r)) (some pc) →
      3 * numRanks + 2 ≤ k23Idx numRanks pc →
      ∀ s' : Fin numRanks, f.mem.cell (rankPrefixAddr s'.val r.val) = .of .nat (endOffset R s' r)) ∧
    (f.pc (notifyAgent r) = none →
      ∀ s' : Fin numRanks, f.mem.cell (rankPrefixAddr s'.val r.val) = .of .nat (endOffset R s' r))) ∧
  (∀ r : Fin numRanks,
    (∀ s slot, k23CursorPC numRanks numTokens R v r (f.pc (notifyAgent r)) (some (.zeroCtrl s slot)) →
      ∀ (s' : Fin numRanks) (slot' : Fin 4),
        s'.val < s ∨ (s'.val = s ∧ slot'.val < slot.val) →
        f.mem.cell (ctrlAddr s'.val r.val slot') = .of .nat 0) ∧
    (∀ pc, k23CursorPC numRanks numTokens R v r (f.pc (notifyAgent r)) (some pc) →
      7 * numRanks + 2 ≤ k23Idx numRanks pc →
      ∀ (s' : Fin numRanks) (slot' : Fin 4), f.mem.cell (ctrlAddr s'.val r.val slot') = .of .nat 0) ∧
    (f.pc (notifyAgent r) = none →
      ∀ (s' : Fin numRanks) (slot' : Fin 4), f.mem.cell (ctrlAddr s'.val r.val slot') = .of .nat 0)) ∧
  (∀ i o, f.history[i]? = some o →
    (∀ s d : Fin numRanks, o.access (perRankBufAddr s.val d.val) .store .plain →
      ((f.history.take (i + 1)).filterMap Occurrence.event?).countP
        (fun ae => decide (ae.1 = notifyAgent s ∧
          ae.2.bump? = some ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)) = 0) ∧
    (∀ s d : Fin numRanks, o.access (perRankBufAddr s.val d.val) .load .plain →
      ∃ j < i, (f.history[j]? >>= Occurrence.event?) =
        some (notifyAgent d, .wait notifyBarrierCounter .ge (1 * numRanks) v.barrierExitMode)) ∧
    (∀ s d : Fin numRanks,
      (o.access (rankPrefixAddr s.val d.val) .store .plain ∨
       ∃ slot : Fin 4, o.access (ctrlAddr s.val d.val slot) .store .plain) →
      ((f.history.take (i + 1)).filterMap Occurrence.event?).countP
        (fun ae => decide (ae.1 = notifyAgent d ∧
          ae.2.bump? = some ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)) = 1))

private theorem k23_countP_eq_arrivals (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens)
    (v : NotifyVariant) (σ : DistState) {sched : Schedule} {f : Config K23PC}
    (run : Run (repairedK23Launch numRanks numTokens R v)
      ((repairedK23Launch numRanks numTokens R v).initial σ) sched f)
    (r : Fin numRanks) :
    (f.history.filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = notifyAgent r ∧
        ae.2.bump? = some ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)) =
    Trace.arrivals f.trace (notifyAgent r) notifyBarrierCounter := by
  have hinv := k23StructInv_of_run numRanks numTokens R v σ run
  unfold Trace.arrivals Machine.trace
  apply List.countP_congr
  intro ae hae
  by_cases h1 : ae.1 = notifyAgent r
  · simp only [h1, true_and, decide_eq_true_eq]
    constructor
    · intro h; rw [h]; rfl
    · intro h
      obtain ⟨bm, hbm, hbc⟩ := Option.map_eq_some_iff.mp h
      rw [hbm, (hinv.2.2.1 ae hae).1 bm hbm (by rw [hbc]; trivial)]
  · simp [h1]

private theorem k23_all_arrived_round1_of_wait1 (numRanks numTokens : Nat)
    (R : MoERouting numRanks numTokens) (v : NotifyVariant) (σ : DistState)
    {sched : Schedule} {f : Config K23PC}
    (run : Run (repairedK23Launch numRanks numTokens R v)
      ((repairedK23Launch numRanks numTokens R v).initial σ) sched f)
    {d : Fin numRanks}
    (hwait1 : (notifyAgent d, .wait notifyBarrierCounter .ge (1 * numRanks) v.barrierExitMode) ∈ f.trace) :
    ∀ s : Fin numRanks, 1 ≤ Trace.arrivals f.trace (notifyAgent s) notifyBarrierCounter := by
  have hsound := repairedK23_soundLaunch numRanks numTokens R v
  obtain ⟨pre, post, hsplit⟩ := List.append_of_mem hwait1
  have hdisc := hsound.rosters σ sched f run pre _ post hsplit notifyBarrierCounter trivial
  have hwd := hdisc.2 .ge (1 * numRanks) v.barrierExitMode (notifyRoster numRanks) rfl
    (by simp [repairedK23Launch])
  have hlen : (notifyRoster numRanks).length = numRanks := notifyRoster_length numRanks
  have hkd : Trace.arrivals pre (notifyAgent d) notifyBarrierCounter = 1 := by
    have h := hwd.2.2.2; rw [hlen] at h; exact Nat.eq_of_mul_eq_mul_right (Nat.zero_lt_of_lt d.isLt) h.symm
  intro s
  have hnl := hsound.no_lag run (c := notifyBarrierCounter) trivial
    (by simp [repairedK23Launch]) pre (notifyAgent d) .ge (1 * numRanks) v.barrierExitMode post hsplit
    (notifyAgent s) (mem_notifyRoster s)
  rw [hkd] at hnl
  have hmono : Trace.arrivals pre (notifyAgent s) notifyBarrierCounter ≤
      Trace.arrivals f.trace (notifyAgent s) notifyBarrierCounter := by
    rw [hsplit]; exact (List.prefix_append pre _).sublist.countP_le
  omega

private theorem k23_perRankBuf_ready_of_stage_ge_1 {numRanks numTokens : Nat}
    {R : MoERouting numRanks numTokens} {v : NotifyVariant} {f : Config K23PC}
    (hstruct : K23StructInv numRanks numTokens R v f)
    (hdata : K23DataInv numRanks numTokens R v f)
    {s : Fin numRanks}
    (harr : 1 ≤ Trace.arrivals f.trace (notifyAgent s) notifyBarrierCounter) :
    ∀ d : Fin numRanks, f.mem.cell (perRankBufAddr s.val d.val) = .of .nat (count R s d) := by
  intro d
  obtain ⟨opc, hpc, hbar⟩ := hstruct.2.2.2.1 s
  have ha := arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent s) hbar
  cases opc with
  | none => exact (hdata.1 s d).2 hpc
  | some pc =>
    have hidx : numRanks ≤ k23Idx numRanks pc := by
      cases pc <;> simp [k23BarStage] at ha <;> simp [k23Idx] <;> omega
    exact (hdata.1 s d).1 pc hpc (by omega)

theorem k23DataInv_of_run (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens)
    (v : NotifyVariant) (σ : DistState) {sched : Schedule} {f : Config K23PC}
    (run : Run (repairedK23Launch numRanks numTokens R v)
      ((repairedK23Launch numRanks numTokens R v).initial σ) sched f) :
    K23DataInv numRanks numTokens R v f := by
  have sl := repairedK23_singleton numRanks numTokens R v
  refine Run.induction_snoc (K23DataInv numRanks numTokens R v) ?_ ?_ run
  · refine ⟨?_, ?_, ?_, ?_⟩
    · intro s d
      have h0 : k23CursorPC numRanks numTokens R v s
          ((repairedK23Launch numRanks numTokens R v).initial σ |>.pc (notifyAgent s)) (some (.sendCount 0)) :=
        ⟨Nat.zero_lt_of_lt s.isLt, Or.inl (by simp [Launch.initial, repairedK23Launch])⟩
      exact ⟨(fun pc hpc hlt => by
        have := Option.some.inj (k23_cursorPC_unique hpc h0); subst this; simp [k23Idx] at hlt),
        (fun hn => by simp [Launch.initial, repairedK23Launch] at hn)⟩
    · intro r
      have h0 : k23CursorPC numRanks numTokens R v r
          ((repairedK23Launch numRanks numTokens R v).initial σ |>.pc (notifyAgent r)) (some (.sendCount 0)) :=
        ⟨Nat.zero_lt_of_lt r.isLt, Or.inl (by simp [Launch.initial, repairedK23Launch])⟩
      exact ⟨(fun _ _ hpc => by have := Option.some.inj (k23_cursorPC_unique hpc h0); cases this),
        (fun _ _ hpc => by have := Option.some.inj (k23_cursorPC_unique hpc h0); cases this),
        (fun pc hpc hge => by have := Option.some.inj (k23_cursorPC_unique hpc h0); subst this; simp [k23Idx] at hge),
        (fun hn => by simp [Launch.initial, repairedK23Launch] at hn)⟩
    · intro r
      have h0 : k23CursorPC numRanks numTokens R v r
          ((repairedK23Launch numRanks numTokens R v).initial σ |>.pc (notifyAgent r)) (some (.sendCount 0)) :=
        ⟨Nat.zero_lt_of_lt r.isLt, Or.inl (by simp [Launch.initial, repairedK23Launch])⟩
      exact ⟨(fun _ _ hpc => by have := Option.some.inj (k23_cursorPC_unique hpc h0); cases this),
        (fun pc hpc hge => by have := Option.some.inj (k23_cursorPC_unique hpc h0); subst this; simp [k23Idx] at hge),
        (fun hn => by simp [Launch.initial, repairedK23Launch] at hn)⟩
    · intro _ _ hi; simp [Launch.initial] at hi
  · intro cs s u ch r₁ hdata mv
    have hstruct := k23StructInv_of_run numRanks numTokens R v σ r₁
    have hp := sl.no_pending r₁
    obtain ⟨hbuf, hpref, hctrl, hhist⟩ := hdata
    cases mv with
    | @segment a pc seg mem atPC hcode _ _ hsucc =>
      have hseg : seg = idleSegment a := by rw [hcode]; rfl
      subst hseg; simp [idleSegment] at hsucc; subst hsucc
      -- Segment does not change memory, and keeps same PC (except `.done -> none`)
      have hpc_pres : ∀ (r : Fin numRanks) (pc' : K23PC),
          k23CursorPC numRanks numTokens R v r
            (Function.update s.pc a (((repairedK23Launch numRanks numTokens R v).program a).next pc s.mem).cursor (notifyAgent r))
            (some pc') →
          k23CursorPC numRanks numTokens R v r (s.pc (notifyAgent r)) (some pc') := by
        intro r pc' hpc'
        by_cases hra : notifyAgent r = a
        · rw [hra] at hpc' ⊢
          simp only [Function.update_self] at hpc'
          have hr_eq : notifyRank? numRanks a = some r := by rw [← hra]; exact notifyRank?_notifyAgent r
          obtain ⟨opc_s, hpc_s, -⟩ := hstruct.2.2.2.1 r
          rw [hra] at hpc_s
          cases opc_s with
          | none => rw [hpc_s] at atPC; cases atPC
          | some pc_s =>
            obtain ⟨hval_s, hr_s | ⟨_, _, -, hw_s⟩⟩ := hpc_s
            · rw [atPC] at hr_s; cases hr_s
              cases hnx : k23Next numRanks numTokens R v r pc with
              | finish =>
                simp [repairedK23Launch, hr_eq, hnx, Next.cursor] at hpc'
                obtain ⟨-, h1 | ⟨_, _, -, h2⟩⟩ := hpc' <;> cases ‹_›
              | emitGroup h0 t0 k0 =>
                have ht0 : t0 = [] := by
                  cases pc with
                  | sendCount d => simp [k23PCValid] at hval_s; simp [k23Next, hval_s] at hnx; exact hnx.2.1
                  | done => simp [k23Next] at hnx
                  | _ => simp [k23Next] at hnx; exact hnx.2.1
                subst ht0
                have hcur0 : k23CursorPC numRanks numTokens R v r
                    (some (.waiting h0 [] k0)) (some pc) := ⟨hval_s, Or.inr ⟨h0, k0, hnx, rfl⟩⟩
                simp only [repairedK23Launch, hr_eq, hnx, Next.cursor] at hpc'
                have heq := Option.some.inj (k23_cursorPC_unique hpc' hcur0)
                subst heq; exact ⟨hval_s, Or.inl atPC⟩
            · rw [atPC] at hw_s; cases hw_s
        · simp only [Function.update_of_ne hra] at hpc'; exact hpc'
      have hnone_pres : ∀ (r : Fin numRanks),
          Function.update s.pc a (((repairedK23Launch numRanks numTokens R v).program a).next pc s.mem).cursor (notifyAgent r) = none →
          s.pc (notifyAgent r) = none ∨
            k23CursorPC numRanks numTokens R v r (s.pc (notifyAgent r)) (some .done) := by
        intro r hn
        by_cases hra : notifyAgent r = a
        · rw [hra] at hn ⊢; simp only [Function.update_self] at hn
          have hr_eq : notifyRank? numRanks a = some r := by rw [← hra]; exact notifyRank?_notifyAgent r
          obtain ⟨opc_s, hpc_s, -⟩ := hstruct.2.2.2.1 r
          rw [hra] at hpc_s
          cases opc_s with
          | none => exact Or.inl hpc_s
          | some pc_s =>
            obtain ⟨hval_s, hr_s | ⟨_, _, -, hw_s⟩⟩ := hpc_s
            · rw [atPC] at hr_s; cases hr_s
              cases pc with
              | sendCount d => simp [k23PCValid] at hval_s; simp [repairedK23Launch, hr_eq, k23Next, hval_s, Next.cursor] at hn
              | done => exact Or.inr ⟨trivial, Or.inl atPC⟩
              | _ => simp [repairedK23Launch, hr_eq, k23Next, Next.cursor] at hn
            · rw [atPC] at hw_s; cases hw_s
        · simp only [Function.update_of_ne hra] at hn; exact Or.inl hn
      refine ⟨?_, ?_, ?_, ?_⟩
      · intro s' d'
        refine ⟨fun pc' hpc' hlt => (hbuf s' d').1 pc' (hpc_pres s' pc' hpc') hlt, fun hn => ?_⟩
        rcases hnone_pres s' hn with hn' | hdone
        · exact (hbuf s' d').2 hn'
        · exact (hbuf s' d').1 .done hdone (by simp [k23Idx]; omega)
      · intro r
        refine ⟨fun s' acc hpc' => (hpref r).1 s' acc (hpc_pres r _ hpc'),
          fun s' acc hpc' => (hpref r).2.1 s' acc (hpc_pres r _ hpc'),
          fun pc' hpc' hge => (hpref r).2.2.1 pc' (hpc_pres r pc' hpc') hge,
          fun hn => ?_⟩
        rcases hnone_pres r hn with hn' | hdone
        · exact (hpref r).2.2.2 hn'
        · exact (hpref r).2.2.1 .done hdone (by simp [k23Idx]; omega)
      · intro r
        refine ⟨fun s' slot hpc' => (hctrl r).1 s' slot (hpc_pres r _ hpc'),
          fun pc' hpc' hge => (hctrl r).2.1 pc' (hpc_pres r pc' hpc') hge,
          fun hn => ?_⟩
        rcases hnone_pres r hn with hn' | hdone
        · exact (hctrl r).2.2 hn'
        · exact (hctrl r).2.1 .done hdone (by simp [k23Idx])
      · intro i o hi
        by_cases hilt : i < s.history.length
        · rw [List.getElem?_append_left hilt] at hi
          have htake : (s.history ++ [Occurrence.segment a ((idleSegment a).reads s.mem) ((idleSegment a).writes s.mem)]).take (i + 1) =
              s.history.take (i + 1) :=
            List.take_append_of_le_length (by omega)
          obtain ⟨h1, h2, h3⟩ := hhist i o hi
          refine ⟨fun s' d' ha => by rw [htake]; exact h1 s' d' ha,
            fun s' d' ha => by
              obtain ⟨j, hji, hj⟩ := h2 s' d' ha
              exact ⟨j, hji, by rw [List.getElem?_append_left (by omega)]; exact hj⟩,
            fun s' d' ha => by rw [htake]; exact h3 s' d' ha⟩
        · have hi_eq : i = s.history.length := by
            have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
          subst hi_eq
          rw [List.getElem?_append_right (Nat.le_refl _)] at hi
          simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hi
          subst hi
          exact ⟨(fun _ _ ha => by simp [Occurrence.access, idleSegment] at ha),
            (fun _ _ ha => by simp [Occurrence.access, idleSegment] at ha),
            (fun _ _ ha => by rcases ha with ha | ⟨_, ha⟩ <;> simp [Occurrence.access, idleSegment] at ha)⟩
    | @fire a h t k final vals atPC _ hevs =>
      have hr_some : ∃ r : Fin numRanks, a = notifyAgent r := by
        cases hr : notifyRank? numRanks a with
        | none => rw [hstruct.1 a hr] at atPC; cases atPC
        | some r => exact ⟨r, (notifyRank?_eq_some_iff).mp hr⟩
      obtain ⟨r₀, rfl⟩ := hr_some
      obtain ⟨opc₀, hpc₀, hbar₀⟩ := hstruct.2.2.2.1 r₀
      cases opc₀ with
      | none => rw [hpc₀] at atPC; cases atPC
      | some pc₀ =>
        obtain ⟨hval₀, hready | ⟨h', k', hnx₀, hwait₀⟩⟩ := hpc₀
        · rw [atPC] at hready; cases hready
        · rw [atPC] at hwait₀
          simp only [Option.some.injEq, Cursor.waiting.injEq] at hwait₀
          obtain ⟨rfl, rfl, rfl⟩ := hwait₀
          cases hevs with
          | cons _ _ _ hfire hrest =>
            cases hrest
            -- Helper for preserving history clauses on earlier indices `i < s.history.length`
            have hhist_old : ∀ i o, i < s.history.length →
                (s.history ++ [Occurrence.issued (notifyAgent r₀) h])[i]? = some o →
                (∀ s' d' : Fin numRanks, o.access (perRankBufAddr s'.val d'.val) .store .plain →
                  (((s.history ++ [Occurrence.issued (notifyAgent r₀) h]).take (i + 1)).filterMap Occurrence.event?).countP
                    (fun ae => decide (ae.1 = notifyAgent s' ∧
                      ae.2.bump? = some ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)) = 0) ∧
                (∀ s' d' : Fin numRanks, o.access (perRankBufAddr s'.val d'.val) .load .plain →
                  ∃ j < i, ((s.history ++ [Occurrence.issued (notifyAgent r₀) h])[j]? >>= Occurrence.event?) =
                    some (notifyAgent d', .wait notifyBarrierCounter .ge (1 * numRanks) v.barrierExitMode)) ∧
                (∀ s' d' : Fin numRanks,
                  (o.access (rankPrefixAddr s'.val d'.val) .store .plain ∨
                   ∃ slot : Fin 4, o.access (ctrlAddr s'.val d'.val slot) .store .plain) →
                  (((s.history ++ [Occurrence.issued (notifyAgent r₀) h]).take (i + 1)).filterMap Occurrence.event?).countP
                    (fun ae => decide (ae.1 = notifyAgent d' ∧
                      ae.2.bump? = some ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)) = 1) := by
              intro i o hilt hi
              rw [List.getElem?_append_left hilt] at hi
              have htake : (s.history ++ [Occurrence.issued (notifyAgent r₀) h]).take (i + 1) = s.history.take (i + 1) :=
                List.take_append_of_le_length (by omega)
              obtain ⟨h1, h2, h3⟩ := hhist i o hi
              exact ⟨(fun s' d' ha => by rw [htake]; exact h1 s' d' ha),
                (fun s' d' ha => by
                  obtain ⟨j, hji, hj⟩ := h2 s' d' ha
                  exact ⟨j, hji, by rw [List.getElem?_append_left (by omega)]; exact hj⟩),
                (fun s' d' ha => by rw [htake]; exact h3 s' d' ha)⟩
            -- Helper for extracting `r₀`'s new PC uniquely
            have hnew_pc : ∀ (pc_next : K23PC) (pc' : K23PC),
                k23CursorPC numRanks numTokens R v r₀ (some (.ready pc_next)) (some pc') → pc' = pc_next := by
              intro pc_next pc' hcur
              obtain ⟨-, hr | ⟨_, _, -, hw⟩⟩ := hcur
              · cases hr; rfl
              · cases hw
            cases pc₀ with
            | sendCount d =>
              simp only [k23PCValid] at hval₀
              simp only [k23Next, hval₀, dite_true, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, rfl⟩ := hnx₀
              cases hfire
              have hcell_ne_pref : ∀ s' d', (s.mem.putCell (perRankBufAddr r₀.val d) (.of .nat (count R r₀ ⟨d, hval₀⟩))).cell (rankPrefixAddr s' d') = s.mem.cell (rankPrefixAddr s' d') :=
                fun s' d' => DistState.cell_putCell_ne _ (rankPrefixAddr_ne_perRankBufAddr s' d' r₀.val d) _
              have hcell_ne_ctrl : ∀ s' d' slot, (s.mem.putCell (perRankBufAddr r₀.val d) (.of .nat (count R r₀ ⟨d, hval₀⟩))).cell (ctrlAddr s' d' slot) = s.mem.cell (ctrlAddr s' d' slot) :=
                fun s' d' slot => DistState.cell_putCell_ne _ (ctrlAddr_ne_perRankBufAddr s' d' r₀.val d slot) _
              have harr0 : (s.history.filterMap Occurrence.event?).countP
                  (fun ae => decide (ae.1 = notifyAgent r₀ ∧
                    ae.2.bump? = some ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)) = 0 := by
                rw [k23_countP_eq_arrivals numRanks numTokens R v σ r₁ r₀,
                  arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r₀) hbar₀]
                rfl
              refine ⟨?_, ?_, ?_, ?_⟩
              · intro s' d'
                refine ⟨fun pc' hpc' hlt => ?_, fun hn => ?_⟩
                · by_cases hs : s' = r₀
                  · subst hs
                    simp only [Function.update_self] at hpc'
                    have hpc_eq := hnew_pc _ pc' hpc'
                    subst hpc_eq
                    by_cases hd_eq : d'.val = d
                    · have : d' = ⟨d, hval₀⟩ := Fin.ext hd_eq
                      subst this; simp [repairedK23Launch, notifyCellWrites, Protocol.Examples.writes]
                    · dsimp only [repairedK23Launch]
                      rw [show (notifyCellWrites.put s.mem (perRankBufAddr s'.val d) (.of .nat (count R s' ⟨d, hval₀⟩))).cell (perRankBufAddr s'.val d'.val) =
                          s.mem.cell (perRankBufAddr s'.val d'.val) from
                        DistState.cell_putCell_ne _ (fun e => hd_eq (perRankBufAddr_inj e).2) _]
                      have hlt_old : d'.val < d := by
                        by_cases hd1 : d + 1 < numRanks <;> simp [hd1, k23Idx] at hlt <;> omega
                      exact (hbuf s' d').1 (.sendCount d) ⟨hval₀, Or.inr ⟨_, _, by simp [k23Next, hval₀], atPC⟩⟩ hlt_old
                  · simp only [Function.update_of_ne (fun e => hs (notifyAgent_injective e))] at hpc'
                    dsimp only [repairedK23Launch]
                    rw [show (notifyCellWrites.put s.mem (perRankBufAddr r₀.val d) (.of .nat (count R r₀ ⟨d, hval₀⟩))).cell (perRankBufAddr s'.val d'.val) =
                        s.mem.cell (perRankBufAddr s'.val d'.val) from
                      DistState.cell_putCell_ne _ (fun e => hs (Fin.ext (perRankBufAddr_inj e).1)) _]
                    exact (hbuf s' d').1 pc' hpc' hlt
                · by_cases hs : s' = r₀
                  · subst hs; simp at hn
                  · simp only [Function.update_of_ne (fun e => hs (notifyAgent_injective e))] at hn
                    dsimp only [repairedK23Launch]
                    rw [show (notifyCellWrites.put s.mem (perRankBufAddr r₀.val d) (.of .nat (count R r₀ ⟨d, hval₀⟩))).cell (perRankBufAddr s'.val d'.val) =
                        s.mem.cell (perRankBufAddr s'.val d'.val) from
                      DistState.cell_putCell_ne _ (fun e => hs (Fin.ext (perRankBufAddr_inj e).1)) _]
                    exact (hbuf s' d').2 hn
              · intro r
                by_cases hr : r = r₀
                · subst hr
                  refine ⟨(fun _ _ hpc' => by
                      simp only [Function.update_self] at hpc'
                      have h := hnew_pc _ _ hpc'; split at h <;> cases h),
                    (fun _ _ hpc' => by
                      simp only [Function.update_self] at hpc'
                      have h := hnew_pc _ _ hpc'; split at h <;> cases h),
                    (fun pc' hpc' hge => by
                      simp only [Function.update_self] at hpc'
                      have h := hnew_pc _ _ hpc'; subst h
                      by_cases hd1 : d + 1 < numRanks <;> simp [hd1, k23Idx] at hge <;> omega),
                    (fun hn => by simp at hn)⟩
                · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                  refine ⟨fun s' acc hpc' => by
                      simp only [Function.update_of_ne hne] at hpc'
                      obtain ⟨h1, h2⟩ := (hpref r).1 s' acc hpc'
                      exact ⟨h1, fun s'' hlt => (hcell_ne_pref _ _).trans (h2 s'' hlt)⟩,
                    fun s' acc hpc' => by
                      simp only [Function.update_of_ne hne] at hpc'
                      obtain ⟨h1, h2⟩ := (hpref r).2.1 s' acc hpc'
                      exact ⟨h1, fun s'' hlt => (hcell_ne_pref _ _).trans (h2 s'' hlt)⟩,
                    fun pc' hpc' hge s'' => by
                      simp only [Function.update_of_ne hne] at hpc'
                      exact (hcell_ne_pref _ _).trans ((hpref r).2.2.1 pc' hpc' hge s''),
                    fun hn s'' => by
                      simp only [Function.update_of_ne hne] at hn
                      exact (hcell_ne_pref _ _).trans ((hpref r).2.2.2 hn s'')⟩
              · intro r
                by_cases hr : r = r₀
                · subst hr
                  refine ⟨(fun _ _ hpc' => by
                      simp only [Function.update_self] at hpc'
                      have h := hnew_pc _ _ hpc'; split at h <;> cases h),
                    (fun pc' hpc' hge => by
                      simp only [Function.update_self] at hpc'
                      have h := hnew_pc _ _ hpc'; subst h
                      by_cases hd1 : d + 1 < numRanks <;> simp [hd1, k23Idx] at hge <;> omega),
                    (fun hn => by simp at hn)⟩
                · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                  refine ⟨fun s' slot hpc' s'' slot' hlt => by
                      simp only [Function.update_of_ne hne] at hpc'
                      exact (hcell_ne_ctrl _ _ _).trans ((hctrl r).1 s' slot hpc' s'' slot' hlt),
                    fun pc' hpc' hge s'' slot' => by
                      simp only [Function.update_of_ne hne] at hpc'
                      exact (hcell_ne_ctrl _ _ _).trans ((hctrl r).2.1 pc' hpc' hge s'' slot'),
                    fun hn s'' slot' => by
                      simp only [Function.update_of_ne hne] at hn
                      exact (hcell_ne_ctrl _ _ _).trans ((hctrl r).2.2 hn s'' slot')⟩
              · intro i o hi
                by_cases hilt : i < s.history.length
                · exact hhist_old i o hilt hi
                · have hi_eq : i = s.history.length := by
                    have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
                  subst hi_eq
                  rw [List.getElem?_append_right (Nat.le_refl _)] at hi
                  simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hi
                  subst hi
                  refine ⟨fun s' d' ha => ?_, fun _ _ ha => by simp [Occurrence.access, Event.accesses] at ha,
                    fun _ _ ha => by
                      rcases ha with ha | ⟨slot, ha⟩
                      · simp [Occurrence.access, Event.accesses] at ha
                        exact absurd ha (rankPrefixAddr_ne_perRankBufAddr _ _ _ _)
                      · simp [Occurrence.access, Event.accesses] at ha
                        exact absurd ha (ctrlAddr_ne_perRankBufAddr _ _ _ _ slot)⟩
                  simp [Occurrence.access, Event.accesses] at ha
                  obtain ⟨hs', -⟩ := perRankBufAddr_inj ha
                  have : s' = r₀ := Fin.ext hs'
                  subst this
                  rw [List.take_of_length_le (by simp), List.filterMap_append, List.countP_append]
                  simp [Occurrence.event?, Event.bump?] at harr0 ⊢
                  exact harr0
            | barrier1Arrive =>
              simp only [k23Next, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, rfl⟩ := hnx₀
              cases hfire
              refine ⟨?_, ?_, ?_, ?_⟩
              · intro s' d'
                refine ⟨fun pc' hpc' hlt => ?_, fun hn => ?_⟩
                · by_cases hs : s' = r₀
                  · subst hs; simp only [Function.update_self] at hpc'
                    have h := hnew_pc _ _ hpc'; subst h
                    exact (hbuf s' d').1 .barrier1Arrive ⟨trivial, Or.inr ⟨_, _, rfl, atPC⟩⟩ (by simp [k23Idx])
                  · simp only [Function.update_of_ne (fun e => hs (notifyAgent_injective e))] at hpc'
                    exact (hbuf s' d').1 pc' hpc' hlt
                · by_cases hs : s' = r₀
                  · subst hs; simp at hn
                  · simp only [Function.update_of_ne (fun e => hs (notifyAgent_injective e))] at hn
                    exact (hbuf s' d').2 hn
              · intro r
                by_cases hr : r = r₀
                · subst hr
                  exact ⟨(fun _ _ hpc' => by simp only [Function.update_self] at hpc'; cases hnew_pc _ _ hpc'),
                    (fun _ _ hpc' => by simp only [Function.update_self] at hpc'; cases hnew_pc _ _ hpc'),
                    (fun pc' hpc' hge => by simp only [Function.update_self] at hpc'; have h := hnew_pc _ _ hpc'; subst h; have := r.isLt; simp [k23Idx] at hge; omega),
                    fun hn => by simp at hn⟩
                · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                  exact ⟨fun s' acc hpc' => by simp only [Function.update_of_ne hne] at hpc'; exact (hpref r).1 s' acc hpc',
                    fun s' acc hpc' => by simp only [Function.update_of_ne hne] at hpc'; exact (hpref r).2.1 s' acc hpc',
                    fun pc' hpc' hge => by simp only [Function.update_of_ne hne] at hpc'; exact (hpref r).2.2.1 pc' hpc' hge,
                    fun hn => by simp only [Function.update_of_ne hne] at hn; exact (hpref r).2.2.2 hn⟩
              · intro r
                by_cases hr : r = r₀
                · subst hr
                  exact ⟨(fun _ _ hpc' => by simp only [Function.update_self] at hpc'; cases hnew_pc _ _ hpc'),
                    (fun pc' hpc' hge => by simp only [Function.update_self] at hpc'; have h := hnew_pc _ _ hpc'; subst h; have := r.isLt; simp [k23Idx] at hge; omega),
                    fun hn => by simp at hn⟩
                · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                  exact ⟨fun s' slot hpc' => by simp only [Function.update_of_ne hne] at hpc'; exact (hctrl r).1 s' slot hpc',
                    fun pc' hpc' hge => by simp only [Function.update_of_ne hne] at hpc'; exact (hctrl r).2.1 pc' hpc' hge,
                    fun hn => by simp only [Function.update_of_ne hne] at hn; exact (hctrl r).2.2 hn⟩
              · intro i o hi
                by_cases hilt : i < s.history.length
                · exact hhist_old i o hilt hi
                · have hi_eq : i = s.history.length := by
                    have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
                  subst hi_eq; rw [List.getElem?_append_right (Nat.le_refl _)] at hi
                  simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hi; subst hi
                  exact ⟨fun _ _ ha => by simp [Occurrence.access, Event.accesses, Bump.accesses, notifyBarrierCounter] at ha,
                    fun _ _ ha => by simp [Occurrence.access, Event.accesses, Bump.accesses, notifyBarrierCounter] at ha,
                    fun _ _ ha => by rcases ha with ha | ⟨_, ha⟩ <;> simp [Occurrence.access, Event.accesses, Bump.accesses, notifyBarrierCounter] at ha⟩
            | barrier1Wait =>
              simp only [k23Next, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, rfl⟩ := hnx₀
              cases hfire
              refine ⟨?_, ?_, ?_, ?_⟩
              · intro s' d'
                refine ⟨fun pc' hpc' hlt => ?_, fun hn => ?_⟩
                · by_cases hs : s' = r₀
                  · subst hs; simp only [Function.update_self] at hpc'
                    have h := hnew_pc _ _ hpc'; subst h
                    exact (hbuf s' d').1 .barrier1Wait ⟨trivial, Or.inr ⟨_, _, rfl, atPC⟩⟩ (by simp [k23Idx])
                  · simp only [Function.update_of_ne (fun e => hs (notifyAgent_injective e))] at hpc'
                    exact (hbuf s' d').1 pc' hpc' hlt
                · by_cases hs : s' = r₀
                  · subst hs; simp at hn
                  · simp only [Function.update_of_ne (fun e => hs (notifyAgent_injective e))] at hn
                    exact (hbuf s' d').2 hn
              · intro r
                by_cases hr : r = r₀
                · subst hr
                  exact ⟨fun s' acc hpc' => by
                      simp only [Function.update_self] at hpc'
                      have h := hnew_pc _ _ hpc'; cases h
                      exact ⟨(prefixSum_zero R r).symm, fun _ hlt => by omega⟩,
                    (fun _ _ hpc' => by simp only [Function.update_self] at hpc'; cases hnew_pc _ _ hpc'),
                    (fun pc' hpc' hge => by simp only [Function.update_self] at hpc'; have h := hnew_pc _ _ hpc'; subst h; have := r.isLt; simp [k23Idx] at hge; omega),
                    fun hn => by simp at hn⟩
                · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                  exact ⟨fun s' acc hpc' => by simp only [Function.update_of_ne hne] at hpc'; exact (hpref r).1 s' acc hpc',
                    fun s' acc hpc' => by simp only [Function.update_of_ne hne] at hpc'; exact (hpref r).2.1 s' acc hpc',
                    fun pc' hpc' hge => by simp only [Function.update_of_ne hne] at hpc'; exact (hpref r).2.2.1 pc' hpc' hge,
                    fun hn => by simp only [Function.update_of_ne hne] at hn; exact (hpref r).2.2.2 hn⟩
              · intro r
                by_cases hr : r = r₀
                · subst hr
                  exact ⟨(fun _ _ hpc' => by simp only [Function.update_self] at hpc'; cases hnew_pc _ _ hpc'),
                    (fun pc' hpc' hge => by simp only [Function.update_self] at hpc'; have h := hnew_pc _ _ hpc'; subst h; have := r.isLt; simp [k23Idx] at hge; omega),
                    fun hn => by simp at hn⟩
                · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                  exact ⟨fun s' slot hpc' => by simp only [Function.update_of_ne hne] at hpc'; exact (hctrl r).1 s' slot hpc',
                    fun pc' hpc' hge => by simp only [Function.update_of_ne hne] at hpc'; exact (hctrl r).2.1 pc' hpc' hge,
                    fun hn => by simp only [Function.update_of_ne hne] at hn; exact (hctrl r).2.2 hn⟩
              · intro i o hi
                by_cases hilt : i < s.history.length
                · exact hhist_old i o hilt hi
                · have hi_eq : i = s.history.length := by
                    have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
                  subst hi_eq; rw [List.getElem?_append_right (Nat.le_refl _)] at hi
                  simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hi; subst hi
                  exact ⟨fun _ _ ha => by simp [Occurrence.access, Event.accesses, notifyBarrierCounter] at ha,
                    fun _ _ ha => by simp [Occurrence.access, Event.accesses, notifyBarrierCounter] at ha,
                    fun _ _ ha => by rcases ha with ha | ⟨_, ha⟩ <;> simp [Occurrence.access, Event.accesses, notifyBarrierCounter] at ha⟩
            | readPrefix s' acc =>
              simp only [k23PCValid] at hval₀
              simp only [k23Next, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, rfl⟩ := hnx₀
              cases hfire
              -- Crucial step: r₀ has passed barrier1Wait, so perRankBufAddr s' r₀ holds count R s' r₀!
              have hwait1_mem : (notifyAgent r₀, .wait notifyBarrierCounter .ge (1 * numRanks) v.barrierExitMode) ∈ s.trace := by
                change (notifyAgent r₀, .wait (.rendezvous 2) .ge (1 * numRanks) v.barrierExitMode) ∈ s.trace
                rw [← mem_barrierTraceOf_wait_iff, hbar₀]
                simp [expectedTwoRoundBar, k23BarStage, notifyBarrierCounter]
              have hall1 := k23_all_arrived_round1_of_wait1 numRanks numTokens R v σ r₁ hwait1_mem
              have hcell_val : s.mem.cell (perRankBufAddr s' r₀.val) = .of .nat (count R ⟨s', hval₀⟩ r₀) :=
                k23_perRankBuf_ready_of_stage_ge_1 hstruct ⟨hbuf, hpref, hctrl, hhist⟩ (hall1 ⟨s', hval₀⟩) r₀
              have hacc_old := (hpref r₀).1 s' acc ⟨hval₀, Or.inr ⟨_, _, rfl, atPC⟩⟩
              refine ⟨?_, ?_, ?_, ?_⟩
              · intro s'' d'
                refine ⟨fun pc' hpc' hlt => ?_, fun hn => ?_⟩
                · by_cases hs : s'' = r₀
                  · subst hs; simp only [Function.update_self] at hpc'
                    have h := hnew_pc _ _ hpc'; subst h
                    exact (hbuf s'' d').1 (.readPrefix s' acc) ⟨hval₀, Or.inr ⟨_, _, rfl, atPC⟩⟩ (by simp [k23Idx]; omega)
                  · simp only [Function.update_of_ne (fun e => hs (notifyAgent_injective e))] at hpc'
                    exact (hbuf s'' d').1 pc' hpc' hlt
                · by_cases hs : s'' = r₀
                  · subst hs; simp at hn
                  · simp only [Function.update_of_ne (fun e => hs (notifyAgent_injective e))] at hn
                    exact (hbuf s'' d').2 hn
              · intro r
                by_cases hr : r = r₀
                · subst hr
                  refine ⟨(fun _ _ hpc' => by simp only [Function.update_self] at hpc'; cases hnew_pc _ _ hpc'),
                    fun s'' acc' hpc' => by
                      simp only [Function.update_self] at hpc'
                      have h := hnew_pc _ _ hpc'; cases h
                      rw [hcell_val, MemCell.readAs_of_same, Option.getD_some, hacc_old.1]
                      exact ⟨(prefixSum_succ R s' hval₀ r).symm, hacc_old.2⟩,
                    fun pc' hpc' hge => by
                      simp only [Function.update_self] at hpc'
                      have h := hnew_pc _ _ hpc'; subst h; simp [k23Idx] at hge; omega,
                    fun hn => by simp at hn⟩
                · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                  exact ⟨fun s'' acc' hpc' => by simp only [Function.update_of_ne hne] at hpc'; exact (hpref r).1 s'' acc' hpc',
                    fun s'' acc' hpc' => by simp only [Function.update_of_ne hne] at hpc'; exact (hpref r).2.1 s'' acc' hpc',
                    fun pc' hpc' hge => by simp only [Function.update_of_ne hne] at hpc'; exact (hpref r).2.2.1 pc' hpc' hge,
                    fun hn => by simp only [Function.update_of_ne hne] at hn; exact (hpref r).2.2.2 hn⟩
              · intro r
                by_cases hr : r = r₀
                · subst hr
                  exact ⟨(fun _ _ hpc' => by simp only [Function.update_self] at hpc'; cases hnew_pc _ _ hpc'),
                    (fun pc' hpc' hge => by simp only [Function.update_self] at hpc'; have h := hnew_pc _ _ hpc'; subst h; have := r.isLt; simp [k23Idx] at hge; omega),
                    fun hn => by simp at hn⟩
                · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                  exact ⟨fun s'' slot hpc' => by simp only [Function.update_of_ne hne] at hpc'; exact (hctrl r).1 s'' slot hpc',
                    fun pc' hpc' hge => by simp only [Function.update_of_ne hne] at hpc'; exact (hctrl r).2.1 pc' hpc' hge,
                    fun hn => by simp only [Function.update_of_ne hne] at hn; exact (hctrl r).2.2 hn⟩
              · intro i o hi
                by_cases hilt : i < s.history.length
                · exact hhist_old i o hilt hi
                · have hi_eq : i = s.history.length := by
                    have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
                  subst hi_eq; rw [List.getElem?_append_right (Nat.le_refl _)] at hi
                  simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hi; subst hi
                  refine ⟨fun _ _ ha => by simp [Occurrence.access, Event.accesses] at ha,
                    fun s'' d' ha => ?_,
                    fun _ _ ha => by rcases ha with ha | ⟨_, ha⟩ <;> simp [Occurrence.access, Event.accesses] at ha⟩
                  simp [Occurrence.access, Event.accesses] at ha
                  obtain ⟨-, hd'⟩ := perRankBufAddr_inj ha
                  have : d' = r₀ := Fin.ext hd'
                  subst this
                  obtain ⟨j, hj_lt, hj_ev⟩ := exists_history_idx_of_trace_mem hwait1_mem
                  exact ⟨j, hj_lt, by rw [List.getElem?_append_left hj_lt]; exact hj_ev⟩
            | writePrefix s' acc =>
              simp only [k23PCValid] at hval₀
              simp only [k23Next, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, rfl⟩ := hnx₀
              cases hfire
              have hacc_old := (hpref r₀).2.1 s' acc ⟨hval₀, Or.inr ⟨_, _, rfl, atPC⟩⟩
              have hend_eq : acc = endOffset R ⟨s', hval₀⟩ r₀ :=
                hacc_old.1.trans (endOffset_eq_prefixSum_succ R ⟨s', hval₀⟩ r₀).symm
              have hcell_ne_buf : ∀ a b, (s.mem.putCell (rankPrefixAddr s' r₀.val) (.of .nat acc)).cell (perRankBufAddr a b) = s.mem.cell (perRankBufAddr a b) :=
                fun a b => DistState.cell_putCell_ne _ (rankPrefixAddr_ne_perRankBufAddr s' r₀.val a b).symm _
              have hcell_ne_ctrl : ∀ a b slot, (s.mem.putCell (rankPrefixAddr s' r₀.val) (.of .nat acc)).cell (ctrlAddr a b slot) = s.mem.cell (ctrlAddr a b slot) :=
                fun a b slot => DistState.cell_putCell_ne _ (ctrlAddr_ne_rankPrefixAddr a b s' r₀.val slot) _
              have harr1 : (s.history.filterMap Occurrence.event?).countP
                  (fun ae => decide (ae.1 = notifyAgent r₀ ∧
                    ae.2.bump? = some ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)) = 1 := by
                rw [k23_countP_eq_arrivals numRanks numTokens R v σ r₁ r₀,
                  arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r₀) hbar₀]
                rfl
              have hpref_up_to : ∀ s'' : Fin numRanks, s''.val < s' + 1 →
                  (notifyCellWrites.put s.mem (rankPrefixAddr s' r₀.val) (.of .nat acc)).cell (rankPrefixAddr s''.val r₀.val) =
                    .of .nat (endOffset R s'' r₀) := by
                intro s'' hlt
                by_cases heq : s''.val = s'
                · have : s'' = ⟨s', hval₀⟩ := Fin.ext heq; subst this
                  simp [notifyCellWrites, Protocol.Examples.writes, hend_eq]
                · rw [show (notifyCellWrites.put s.mem (rankPrefixAddr s' r₀.val) (.of .nat acc)).cell (rankPrefixAddr s''.val r₀.val) =
                      s.mem.cell (rankPrefixAddr s''.val r₀.val) from
                    DistState.cell_putCell_ne _ (fun e => heq (rankPrefixAddr_inj e).1) _]
                  exact hacc_old.2 s'' (by omega)
              refine ⟨?_, ?_, ?_, ?_⟩
              · intro s'' d'
                refine ⟨fun pc' hpc' hlt => ?_, fun hn => ?_⟩
                · dsimp only [repairedK23Launch]
                  rw [show (notifyCellWrites.put s.mem (rankPrefixAddr s' r₀.val) (.of .nat acc)).cell (perRankBufAddr s''.val d'.val) =
                      s.mem.cell (perRankBufAddr s''.val d'.val) from hcell_ne_buf _ _]
                  by_cases hs : s'' = r₀
                  · subst hs; simp only [Function.update_self] at hpc'
                    exact (hbuf s'' d').1 (.writePrefix s' acc) ⟨hval₀, Or.inr ⟨_, _, rfl, atPC⟩⟩ (by simp [k23Idx]; omega)
                  · simp only [Function.update_of_ne (fun e => hs (notifyAgent_injective e))] at hpc'
                    exact (hbuf s'' d').1 pc' hpc' hlt
                · dsimp only [repairedK23Launch]
                  rw [show (notifyCellWrites.put s.mem (rankPrefixAddr s' r₀.val) (.of .nat acc)).cell (perRankBufAddr s''.val d'.val) =
                      s.mem.cell (perRankBufAddr s''.val d'.val) from hcell_ne_buf _ _]
                  by_cases hs : s'' = r₀
                  · subst hs; simp at hn
                  · simp only [Function.update_of_ne (fun e => hs (notifyAgent_injective e))] at hn
                    exact (hbuf s'' d').2 hn
              · intro r
                by_cases hr : r = r₀
                · subst hr
                  refine ⟨fun s'' acc' hpc' => ?_, fun _ _ hpc' => ?_, fun pc' hpc' hge s'' => ?_, fun hn => by simp at hn⟩
                  · simp only [Function.update_self] at hpc'
                    have h := hnew_pc _ _ hpc'
                    by_cases hs1 : s' + 1 < numRanks
                    · simp only [hs1, ite_true] at h; cases h
                      exact ⟨hacc_old.1, hpref_up_to⟩
                    · simp only [hs1, ite_false] at h; cases h
                  · simp only [Function.update_self] at hpc'
                    have h := hnew_pc _ _ hpc'; split at h <;> cases h
                  · simp only [Function.update_self] at hpc'
                    have h := hnew_pc _ _ hpc'
                    by_cases hs1 : s' + 1 < numRanks
                    · simp only [hs1, ite_true] at h; subst h; simp [k23Idx] at hge; omega
                    · simp only [hs1, ite_false] at h; subst h
                      exact hpref_up_to s'' (by omega)
                · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                  have hcell_ne_r : ∀ s'', (notifyCellWrites.put s.mem (rankPrefixAddr s' r₀.val) (.of .nat acc)).cell (rankPrefixAddr s'' r.val) =
                      s.mem.cell (rankPrefixAddr s'' r.val) :=
                    fun s'' => DistState.cell_putCell_ne _ (fun e => hr (Fin.ext (rankPrefixAddr_inj e).2)) _
                  exact ⟨fun s'' acc' hpc' => by
                      simp only [Function.update_of_ne hne] at hpc'
                      obtain ⟨h1, h2⟩ := (hpref r).1 s'' acc' hpc'
                      exact ⟨h1, fun x hx => (hcell_ne_r _).trans (h2 x hx)⟩,
                    fun s'' acc' hpc' => by
                      simp only [Function.update_of_ne hne] at hpc'
                      obtain ⟨h1, h2⟩ := (hpref r).2.1 s'' acc' hpc'
                      exact ⟨h1, fun x hx => (hcell_ne_r _).trans (h2 x hx)⟩,
                    fun pc' hpc' hge x => by
                      simp only [Function.update_of_ne hne] at hpc'
                      exact (hcell_ne_r _).trans ((hpref r).2.2.1 pc' hpc' hge x),
                    fun hn x => by
                      simp only [Function.update_of_ne hne] at hn
                      exact (hcell_ne_r _).trans ((hpref r).2.2.2 hn x)⟩
              · intro r
                by_cases hr : r = r₀
                · subst hr
                  refine ⟨fun s'' slot hpc' x slot' hlt => ?_, fun pc' hpc' hge => ?_, fun hn => by simp at hn⟩
                  · simp only [Function.update_self] at hpc'
                    have h := hnew_pc _ _ hpc'
                    by_cases hs1 : s' + 1 < numRanks
                    · simp only [hs1, ite_true] at h; cases h
                    · simp only [hs1, ite_false] at h; cases h; simp at hlt
                  · simp only [Function.update_self] at hpc'
                    have h := hnew_pc _ _ hpc'
                    by_cases hs1 : s' + 1 < numRanks <;> simp only [hs1, ite_true, ite_false] at h <;>
                      subst h <;> simp [k23Idx] at hge <;> omega
                · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                  exact ⟨fun s'' slot hpc' x slot' hlt => by
                      simp only [Function.update_of_ne hne] at hpc'
                      exact (hcell_ne_ctrl _ _ _).trans ((hctrl r).1 s'' slot hpc' x slot' hlt),
                    fun pc' hpc' hge x slot' => by
                      simp only [Function.update_of_ne hne] at hpc'
                      exact (hcell_ne_ctrl _ _ _).trans ((hctrl r).2.1 pc' hpc' hge x slot'),
                    fun hn x slot' => by
                      simp only [Function.update_of_ne hne] at hn
                      exact (hcell_ne_ctrl _ _ _).trans ((hctrl r).2.2 hn x slot')⟩
              · intro i o hi
                by_cases hilt : i < s.history.length
                · exact hhist_old i o hilt hi
                · have hi_eq : i = s.history.length := by
                    have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
                  subst hi_eq; rw [List.getElem?_append_right (Nat.le_refl _)] at hi
                  simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hi; subst hi
                  refine ⟨fun _ _ ha => by
                      simp [Occurrence.access, Event.accesses] at ha
                      exact absurd ha (rankPrefixAddr_ne_perRankBufAddr _ _ _ _).symm,
                    fun _ _ ha => by simp [Occurrence.access, Event.accesses] at ha,
                    fun s'' d' ha => ?_⟩
                  rcases ha with ha | ⟨slot, ha⟩
                  · simp [Occurrence.access, Event.accesses] at ha
                    have : d' = r₀ := Fin.ext (rankPrefixAddr_inj ha).2
                    subst this
                    rw [List.take_of_length_le (by simp), List.filterMap_append, List.countP_append]
                    simp [Occurrence.event?, Event.bump?] at harr1 ⊢
                    exact harr1
                  · simp [Occurrence.access, Event.accesses] at ha
                    exact absurd ha (ctrlAddr_ne_rankPrefixAddr _ _ _ _ slot)
            | zeroCtrl s' slot =>
              simp only [k23PCValid] at hval₀
              simp only [k23Next, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, rfl⟩ := hnx₀
              cases hfire
              have hctrl_old := (hctrl r₀).1 s' slot ⟨hval₀, Or.inr ⟨_, _, rfl, atPC⟩⟩
              have hcell_ne_buf : ∀ a b, (notifyCellWrites.put s.mem (ctrlAddr s' r₀.val slot) (.of .nat 0)).cell (perRankBufAddr a b) = s.mem.cell (perRankBufAddr a b) :=
                fun a b => DistState.cell_putCell_ne _ (ctrlAddr_ne_perRankBufAddr s' r₀.val a b slot).symm _
              have hcell_ne_pref : ∀ a b, (notifyCellWrites.put s.mem (ctrlAddr s' r₀.val slot) (.of .nat 0)).cell (rankPrefixAddr a b) = s.mem.cell (rankPrefixAddr a b) :=
                fun a b => DistState.cell_putCell_ne _ (ctrlAddr_ne_rankPrefixAddr s' r₀.val a b slot).symm _
              have harr1 : (s.history.filterMap Occurrence.event?).countP
                  (fun ae => decide (ae.1 = notifyAgent r₀ ∧
                    ae.2.bump? = some ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)) = 1 := by
                rw [k23_countP_eq_arrivals numRanks numTokens R v σ r₁ r₀,
                  arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r₀) hbar₀]
                rfl
              have hctrl_up_to : ∀ (x : Fin numRanks) (slot' : Fin 4),
                  (x.val < s' ∨ (x.val = s' ∧ slot'.val ≤ slot.val)) →
                  (notifyCellWrites.put s.mem (ctrlAddr s' r₀.val slot) (.of .nat 0)).cell (ctrlAddr x.val r₀.val slot') =
                    .of .nat 0 := by
                intro x slot' hle
                by_cases heq : x.val = s' ∧ slot' = slot
                · obtain ⟨hx, hs⟩ := heq; rw [hx, hs]; simp [notifyCellWrites, Protocol.Examples.writes]
                · rw [show (notifyCellWrites.put s.mem (ctrlAddr s' r₀.val slot) (.of .nat 0)).cell (ctrlAddr x.val r₀.val slot') =
                      s.mem.cell (ctrlAddr x.val r₀.val slot') from
                    DistState.cell_putCell_ne _ (fun e => by
                      obtain ⟨h1, -, h3⟩ := ctrlAddr_inj e; exact heq ⟨h1, h3⟩) _]
                  apply hctrl_old x slot'
                  rcases hle with hlt | ⟨hx, hsl⟩
                  · exact Or.inl hlt
                  · refine Or.inr ⟨hx, ?_⟩
                    have hne_slot : slot' ≠ slot := fun e => heq ⟨hx, e⟩
                    have : slot'.val ≠ slot.val := fun e => hne_slot (Fin.ext e)
                    omega
              refine ⟨?_, ?_, ?_, ?_⟩
              · intro s'' d'
                refine ⟨fun pc' hpc' hlt => ?_, fun hn => ?_⟩
                · dsimp only [repairedK23Launch]
                  rw [hcell_ne_buf]
                  by_cases hs : s'' = r₀
                  · subst hs; simp only [Function.update_self] at hpc'
                    exact (hbuf s'' d').1 (.zeroCtrl s' slot) ⟨hval₀, Or.inr ⟨_, _, rfl, atPC⟩⟩ (by simp [k23Idx]; omega)
                  · simp only [Function.update_of_ne (fun e => hs (notifyAgent_injective e))] at hpc'
                    exact (hbuf s'' d').1 pc' hpc' hlt
                · dsimp only [repairedK23Launch]
                  rw [hcell_ne_buf]
                  by_cases hs : s'' = r₀
                  · subst hs; simp at hn
                  · simp only [Function.update_of_ne (fun e => hs (notifyAgent_injective e))] at hn
                    exact (hbuf s'' d').2 hn
              · intro r
                by_cases hr : r = r₀
                · subst hr
                  refine ⟨fun _ _ hpc' => ?_, fun _ _ hpc' => ?_, fun pc' hpc' _ x => ?_, fun hn => by simp at hn⟩
                  · simp only [Function.update_self] at hpc'
                    have h := hnew_pc _ _ hpc'; split at h
                    · cases h
                    · split at h <;> cases h
                  · simp only [Function.update_self] at hpc'
                    have h := hnew_pc _ _ hpc'; split at h
                    · cases h
                    · split at h <;> cases h
                  · dsimp only [repairedK23Launch]
                    rw [hcell_ne_pref]
                    exact (hpref r).2.2.1 (.zeroCtrl s' slot) ⟨hval₀, Or.inr ⟨_, _, rfl, atPC⟩⟩ (by simp [k23Idx]; omega) x
                · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                  exact ⟨fun s'' acc' hpc' => by
                      simp only [Function.update_of_ne hne] at hpc'
                      obtain ⟨h1, h2⟩ := (hpref r).1 s'' acc' hpc'
                      exact ⟨h1, fun x hx => (hcell_ne_pref _ _).trans (h2 x hx)⟩,
                    fun s'' acc' hpc' => by
                      simp only [Function.update_of_ne hne] at hpc'
                      obtain ⟨h1, h2⟩ := (hpref r).2.1 s'' acc' hpc'
                      exact ⟨h1, fun x hx => (hcell_ne_pref _ _).trans (h2 x hx)⟩,
                    fun pc' hpc' hge x => by
                      simp only [Function.update_of_ne hne] at hpc'
                      exact (hcell_ne_pref _ _).trans ((hpref r).2.2.1 pc' hpc' hge x),
                    fun hn x => by
                      simp only [Function.update_of_ne hne] at hn
                      exact (hcell_ne_pref _ _).trans ((hpref r).2.2.2 hn x)⟩
              · intro r
                by_cases hr : r = r₀
                · subst hr
                  refine ⟨fun s'' slot'' hpc' x slot' hlt => ?_, fun pc' hpc' hge x slot' => ?_, fun hn => by simp at hn⟩
                  · simp only [Function.update_self] at hpc'
                    have h := hnew_pc _ _ hpc'
                    by_cases hsl : slot.val + 1 < 4
                    · simp only [hsl, dite_true] at h; cases h
                      apply hctrl_up_to x slot'
                      rcases hlt with h1 | ⟨h1, h2⟩
                      · exact Or.inl h1
                      · exact Or.inr ⟨h1, by dsimp only at h2; omega⟩
                    · simp only [hsl, dite_false] at h
                      by_cases hs1 : s' + 1 < numRanks
                      · simp only [hs1, ite_true] at h; cases h
                        apply hctrl_up_to x slot'
                        rcases hlt with h1 | ⟨-, h2⟩
                        · by_cases hxs : x.val = s'
                          · have := slot.isLt; have := slot'.isLt; exact Or.inr ⟨hxs, by omega⟩
                          · exact Or.inl (by omega)
                        · simp at h2
                      · simp only [hs1, ite_false] at h; cases h
                  · simp only [Function.update_self] at hpc'
                    have h := hnew_pc _ _ hpc'
                    by_cases hsl : slot.val + 1 < 4
                    · simp only [hsl, dite_true] at h; subst h; simp [k23Idx] at hge; omega
                    · simp only [hsl, dite_false] at h
                      by_cases hs1 : s' + 1 < numRanks
                      · simp only [hs1, ite_true] at h; subst h; simp [k23Idx] at hge; omega
                      · simp only [hs1, ite_false] at h; subst h
                        apply hctrl_up_to x slot'
                        by_cases hxs : x.val = s'
                        · exact Or.inr ⟨hxs, by omega⟩
                        · exact Or.inl (by omega)
                · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                  have hcell_ne_r : ∀ a slot', (notifyCellWrites.put s.mem (ctrlAddr s' r₀.val slot) (.of .nat 0)).cell (ctrlAddr a r.val slot') =
                      s.mem.cell (ctrlAddr a r.val slot') :=
                    fun a slot' => DistState.cell_putCell_ne _ (fun e => hr (Fin.ext (ctrlAddr_inj e).2.1)) _
                  exact ⟨fun s'' slot'' hpc' x slot' hlt => by
                      simp only [Function.update_of_ne hne] at hpc'
                      exact (hcell_ne_r _ _).trans ((hctrl r).1 s'' slot'' hpc' x slot' hlt),
                    fun pc' hpc' hge x slot' => by
                      simp only [Function.update_of_ne hne] at hpc'
                      exact (hcell_ne_r _ _).trans ((hctrl r).2.1 pc' hpc' hge x slot'),
                    fun hn x slot' => by
                      simp only [Function.update_of_ne hne] at hn
                      exact (hcell_ne_r _ _).trans ((hctrl r).2.2 hn x slot')⟩
              · intro i o hi
                by_cases hilt : i < s.history.length
                · exact hhist_old i o hilt hi
                · have hi_eq : i = s.history.length := by
                    have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
                  subst hi_eq; rw [List.getElem?_append_right (Nat.le_refl _)] at hi
                  simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hi; subst hi
                  refine ⟨fun _ _ ha => by
                      simp [Occurrence.access, Event.accesses] at ha
                      exact absurd ha (ctrlAddr_ne_perRankBufAddr _ _ _ _ slot).symm,
                    fun _ _ ha => by simp [Occurrence.access, Event.accesses] at ha,
                    fun _ d' ha => ?_⟩
                  rcases ha with ha | ⟨slot', ha⟩
                  · simp [Occurrence.access, Event.accesses] at ha
                    exact absurd ha (ctrlAddr_ne_rankPrefixAddr _ _ _ _ slot).symm
                  · simp [Occurrence.access, Event.accesses] at ha
                    have : d' = r₀ := Fin.ext (ctrlAddr_inj ha).2.1
                    subst this
                    rw [List.take_of_length_le (by simp), List.filterMap_append, List.countP_append]
                    simp [Occurrence.event?, Event.bump?] at harr1 ⊢
                    exact harr1
            | barrier2Arrive =>
              simp only [k23Next, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, rfl⟩ := hnx₀
              cases hfire
              refine ⟨?_, ?_, ?_, ?_⟩
              · intro s' d'
                refine ⟨fun pc' hpc' hlt => ?_, fun hn => ?_⟩
                · by_cases hs : s' = r₀
                  · subst hs; simp only [Function.update_self] at hpc'
                    exact (hbuf s' d').1 .barrier2Arrive ⟨trivial, Or.inr ⟨_, _, rfl, atPC⟩⟩ (by simp [k23Idx]; omega)
                  · simp only [Function.update_of_ne (fun e => hs (notifyAgent_injective e))] at hpc'
                    exact (hbuf s' d').1 pc' hpc' hlt
                · by_cases hs : s' = r₀
                  · subst hs; simp at hn
                  · simp only [Function.update_of_ne (fun e => hs (notifyAgent_injective e))] at hn
                    exact (hbuf s' d').2 hn
              · intro r
                by_cases hr : r = r₀
                · subst hr
                  exact ⟨(fun _ _ hpc' => by simp only [Function.update_self] at hpc'; cases hnew_pc _ _ hpc'),
                    (fun _ _ hpc' => by simp only [Function.update_self] at hpc'; cases hnew_pc _ _ hpc'),
                    fun _ _ _ x => (hpref r).2.2.1 .barrier2Arrive ⟨trivial, Or.inr ⟨_, _, rfl, atPC⟩⟩ (by simp [k23Idx]; omega) x,
                    fun hn => by simp at hn⟩
                · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                  exact ⟨fun s' acc hpc' => by simp only [Function.update_of_ne hne] at hpc'; exact (hpref r).1 s' acc hpc',
                    fun s' acc hpc' => by simp only [Function.update_of_ne hne] at hpc'; exact (hpref r).2.1 s' acc hpc',
                    fun pc' hpc' hge => by simp only [Function.update_of_ne hne] at hpc'; exact (hpref r).2.2.1 pc' hpc' hge,
                    fun hn => by simp only [Function.update_of_ne hne] at hn; exact (hpref r).2.2.2 hn⟩
              · intro r
                by_cases hr : r = r₀
                · subst hr
                  exact ⟨(fun _ _ hpc' => by simp only [Function.update_self] at hpc'; cases hnew_pc _ _ hpc'),
                    fun _ _ _ x slot' => (hctrl r).2.1 .barrier2Arrive ⟨trivial, Or.inr ⟨_, _, rfl, atPC⟩⟩ (by simp [k23Idx]) x slot',
                    fun hn => by simp at hn⟩
                · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                  exact ⟨fun s' slot hpc' => by simp only [Function.update_of_ne hne] at hpc'; exact (hctrl r).1 s' slot hpc',
                    fun pc' hpc' hge => by simp only [Function.update_of_ne hne] at hpc'; exact (hctrl r).2.1 pc' hpc' hge,
                    fun hn => by simp only [Function.update_of_ne hne] at hn; exact (hctrl r).2.2 hn⟩
              · intro i o hi
                by_cases hilt : i < s.history.length
                · exact hhist_old i o hilt hi
                · have hi_eq : i = s.history.length := by
                    have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
                  subst hi_eq; rw [List.getElem?_append_right (Nat.le_refl _)] at hi
                  simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hi; subst hi
                  exact ⟨fun _ _ ha => by simp [Occurrence.access, Event.accesses, Bump.accesses, notifyBarrierCounter] at ha,
                    fun _ _ ha => by simp [Occurrence.access, Event.accesses, Bump.accesses, notifyBarrierCounter] at ha,
                    fun _ _ ha => by rcases ha with ha | ⟨_, ha⟩ <;> simp [Occurrence.access, Event.accesses, Bump.accesses, notifyBarrierCounter] at ha⟩
            | barrier2Wait =>
              simp only [k23Next, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, rfl⟩ := hnx₀
              cases hfire
              refine ⟨?_, ?_, ?_, ?_⟩
              · intro s' d'
                refine ⟨fun pc' hpc' hlt => ?_, fun hn => ?_⟩
                · by_cases hs : s' = r₀
                  · subst hs; simp only [Function.update_self] at hpc'
                    exact (hbuf s' d').1 .barrier2Wait ⟨trivial, Or.inr ⟨_, _, rfl, atPC⟩⟩ (by have := d'.isLt; simp [k23Idx]; omega)
                  · simp only [Function.update_of_ne (fun e => hs (notifyAgent_injective e))] at hpc'
                    exact (hbuf s' d').1 pc' hpc' hlt
                · by_cases hs : s' = r₀
                  · subst hs; simp at hn
                  · simp only [Function.update_of_ne (fun e => hs (notifyAgent_injective e))] at hn
                    exact (hbuf s' d').2 hn
              · intro r
                by_cases hr : r = r₀
                · subst hr
                  exact ⟨(fun _ _ hpc' => by simp only [Function.update_self] at hpc'; cases hnew_pc _ _ hpc'),
                    (fun _ _ hpc' => by simp only [Function.update_self] at hpc'; cases hnew_pc _ _ hpc'),
                    fun _ _ _ x => (hpref r).2.2.1 .barrier2Wait ⟨trivial, Or.inr ⟨_, _, rfl, atPC⟩⟩ (by simp [k23Idx]; omega) x,
                    fun hn => by simp at hn⟩
                · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                  exact ⟨fun s' acc hpc' => by simp only [Function.update_of_ne hne] at hpc'; exact (hpref r).1 s' acc hpc',
                    fun s' acc hpc' => by simp only [Function.update_of_ne hne] at hpc'; exact (hpref r).2.1 s' acc hpc',
                    fun pc' hpc' hge => by simp only [Function.update_of_ne hne] at hpc'; exact (hpref r).2.2.1 pc' hpc' hge,
                    fun hn => by simp only [Function.update_of_ne hne] at hn; exact (hpref r).2.2.2 hn⟩
              · intro r
                by_cases hr : r = r₀
                · subst hr
                  exact ⟨(fun _ _ hpc' => by simp only [Function.update_self] at hpc'; cases hnew_pc _ _ hpc'),
                    fun _ _ _ x slot' => (hctrl r).2.1 .barrier2Wait ⟨trivial, Or.inr ⟨_, _, rfl, atPC⟩⟩ (by simp [k23Idx]) x slot',
                    fun hn => by simp at hn⟩
                · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                  exact ⟨fun s' slot hpc' => by simp only [Function.update_of_ne hne] at hpc'; exact (hctrl r).1 s' slot hpc',
                    fun pc' hpc' hge => by simp only [Function.update_of_ne hne] at hpc'; exact (hctrl r).2.1 pc' hpc' hge,
                    fun hn => by simp only [Function.update_of_ne hne] at hn; exact (hctrl r).2.2 hn⟩
              · intro i o hi
                by_cases hilt : i < s.history.length
                · exact hhist_old i o hilt hi
                · have hi_eq : i = s.history.length := by
                    have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
                  subst hi_eq; rw [List.getElem?_append_right (Nat.le_refl _)] at hi
                  simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hi; subst hi
                  exact ⟨fun _ _ ha => by simp [Occurrence.access, Event.accesses, notifyBarrierCounter] at ha,
                    fun _ _ ha => by simp [Occurrence.access, Event.accesses, notifyBarrierCounter] at ha,
                    fun _ _ ha => by rcases ha with ha | ⟨_, ha⟩ <;> simp [Occurrence.access, Event.accesses, notifyBarrierCounter] at ha⟩
            | done => simp [k23Next] at hnx₀
    | deliver hout _ _ _ _ _ _ => rw [hp] at hout; simp at hout

/-- `DRF` for repaired K23: every cross-rank `per_rank_buffer` write/read pair is ordered
by `PO ; RoundEdge ; PO` through repaired `T.barrier_blocks` (`DD:70`). -/
theorem repairedK23_drf (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens)
    (σ : DistState) : DRF (repairedK23Launch numRanks numTokens R repairedNotifyVariant) σ := by
  intro sched f run
  have sl := repairedK23_singleton numRanks numTokens R repairedNotifyVariant
  have hsound := repairedK23_soundLaunch numRanks numTokens R repairedNotifyVariant
  have hstruct := k23StructInv_of_run numRanks numTokens R repairedNotifyVariant σ run
  have hdata := k23DataInv_of_run numRanks numTokens R repairedNotifyVariant σ run
  obtain ⟨-, -, hrun_hist, -⟩ := sl.run_invariants run
  have hnoComp := sl.no_complete run (k23_noCompEmit numRanks numTokens R repairedNotifyVariant)
  rintro ⟨i, j, x, y, p, k, k', m, m', hij, hx, hy, haccx, haccy, -, -, hnohb⟩
  apply hnohb
  have hx_mem : x ∈ f.history := List.mem_of_getElem? hx
  have hy_mem : y ∈ f.history := List.mem_of_getElem? hy
  by_cases hown : x.owner = y.owner
  · exact hb_of_program_order hx hy hij (hrun_hist x hx_mem).1 (hown ▸ (hrun_hist y hy_mem).1)
  · -- Cross-owner conflict must be on `perRankBufAddr s d` with one store (by s) and one load (by d)
    have hax := hstruct.2.2.2.2 x hx_mem k p m haccx
    have hay := hstruct.2.2.2.2 y hy_mem k' p m' haccy
    have hhelper : ∀ (idx_st idx_ld : Nat) (o_st o_ld : Occurrence) (s d : Fin numRanks),
        f.history[idx_st]? = some o_st → f.history[idx_ld]? = some o_ld →
        o_st.owner = notifyAgent s → o_ld.owner = notifyAgent d →
        o_st.access (perRankBufAddr s.val d.val) .store .plain →
        o_ld.access (perRankBufAddr s.val d.val) .load .plain →
        HB (repairedK23Launch numRanks numTokens R repairedNotifyVariant) f.history
          (perRankBufAddr s.val d.val) idx_st idx_ld := by
      intro idx_st idx_ld o_st o_ld s d hst hld host hold hast hald
      have hcnt0 := (hdata.2.2.2 idx_st o_st hst).1 s d hast
      obtain ⟨j_w, hj_lt, hj_ev⟩ := (hdata.2.2.2 idx_ld o_ld hld).2.1 s d hald
      -- `notifyAgent d` fired wait1 at `j_w`, so wait1 ∈ f.trace, hence `notifyAgent s` has ≥ 1 arrival
      obtain ⟨yw, hyw, heyw⟩ := Option.bind_eq_some_iff.mp hj_ev
      have hwait1_mem : (notifyAgent d, .wait notifyBarrierCounter .ge (1 * numRanks) (.atomic .sys .acquire)) ∈ f.trace :=
        List.mem_filterMap.mpr ⟨yw, List.mem_of_getElem? hyw, heyw⟩
      have hall1 := k23_all_arrived_round1_of_wait1 numRanks numTokens R repairedNotifyVariant σ run hwait1_mem s
      rw [← k23_countP_eq_arrivals numRanks numTokens R repairedNotifyVariant σ run s] at hall1
      obtain ⟨i_arr, hi_lt, hi_ev, hi_cnt⟩ :=
        exists_kth_bump_idx_of_noDel (fun o ho => (hrun_hist o ho).2.1) hnoComp (by decide) hall1
      obtain ⟨xa, hxa, hexa⟩ := Option.bind_eq_some_iff.mp hi_ev
      have hre := roundEdge_of_barrier hsound run (id := 2) (k := 1) (i := i_arr) (j := j_w)
        (a := notifyAgent s) (b := notifyAgent d) (m := .atomic .sys .release) (m' := .atomic .sys .acquire)
        (members := notifyRoster numRanks) (p := perRankBufAddr s.val d.val)
        (by simp [repairedK23Launch, notifyBarrierCounter]) (notifyRoster_nodup numRanks)
        (mem_notifyRoster s) (mem_notifyRoster d) rfl (by decide) hi_ev
        (by rw [notifyRoster_length]; exact hj_ev)
        (fun o ho ae hae bm hbm hbc => by
          have hmem_tr : ae ∈ f.trace := List.mem_filterMap.mpr ⟨o, ho, hae⟩
          obtain ⟨r, hr⟩ := hstruct.2.1 ae hmem_tr
          have hbm_eq := (hstruct.2.2.1 ae hmem_tr).1 bm hbm (by rw [hbc]; trivial)
          have hae_ev : ae.2 = .bump ⟨.rendezvous 2, .add, 1, .atomic .sys .release⟩ := by
            cases hev : ae.2 with
            | bump bm' => simp [hev, Event.bump?] at hbm; rw [hbm, hbm_eq]; rfl
            | complete tr =>
              exact absurd (by rw [hae]; congr 1; exact Prod.ext rfl hev) (hnoComp o ho ae.1 tr)
            | _ => simp [hev, Event.bump?] at hbm
          exact ⟨hr ▸ mem_notifyRoster r, hae_ev⟩)
        hi_cnt (by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers])
      have hst_lt_arr : idx_st < i_arr := by
        by_contra hge
        have hle : i_arr + 1 ≤ idx_st + 1 := by omega
        have hpre : f.history.take (i_arr + 1) <+: f.history.take (idx_st + 1) := by
          refine ⟨(f.history.take (idx_st + 1)).drop (i_arr + 1), ?_⟩
          have ht : f.history.take (i_arr + 1) = (f.history.take (idx_st + 1)).take (i_arr + 1) := by
            rw [List.take_take, Nat.min_eq_left hle]
          rw [ht]; exact List.take_append_drop _ _
        have hmono :
            ((f.history.take (i_arr + 1)).filterMap Occurrence.event?).countP
              (fun ae => decide (ae.1 = notifyAgent s ∧
                ae.2.bump? = some ⟨.rendezvous 2, .add, 1, .atomic .sys .release⟩)) ≤
            ((f.history.take (idx_st + 1)).filterMap Occurrence.event?).countP
              (fun ae => decide (ae.1 = notifyAgent s ∧
                ae.2.bump? = some ⟨.rendezvous 2, .add, 1, .atomic .sys .release⟩)) :=
          (hpre.sublist.filterMap Occurrence.event?).countP_le
        have hbad : 1 ≤ 0 := by rw [← hi_cnt, ← hcnt0]; exact hmono
        exact absurd hbad (by decide)
      have hpo1 : HB (repairedK23Launch numRanks numTokens R repairedNotifyVariant) f.history (perRankBufAddr s.val d.val) idx_st i_arr := by
        have hxa_own : xa.owner = notifyAgent s := by
          cases xa with
          | segment => simp [Occurrence.event?] at hexa
          | issued _ em => simp [Occurrence.event?] at hexa; exact hexa.1
          | delivered a t st => exact absurd rfl ((hrun_hist _ (List.mem_of_getElem? hxa)).2.1 a t st)
        exact hb_of_program_order hst hxa hst_lt_arr
          (host ▸ (hrun_hist o_st (List.mem_of_getElem? hst)).1)
          (hxa_own ▸ (hrun_hist xa (List.mem_of_getElem? hxa)).1)
      have hpo2 : HB (repairedK23Launch numRanks numTokens R repairedNotifyVariant) f.history (perRankBufAddr s.val d.val) j_w idx_ld := by
        have hyw_own : yw.owner = notifyAgent d := by
          cases yw with
          | segment => simp [Occurrence.event?] at heyw
          | issued _ em => simp [Occurrence.event?] at heyw; exact heyw.1
          | delivered a t st => exact absurd rfl ((hrun_hist _ (List.mem_of_getElem? hyw)).2.1 a t st)
        exact hb_of_program_order hyw hld hj_lt
          (hyw_own ▸ (hrun_hist yw (List.mem_of_getElem? hyw)).1)
          (hold ▸ (hrun_hist o_ld (List.mem_of_getElem? hld)).1)
      exact (hpo1.trans hre.2.2).trans hpo2
    rcases hax with ⟨s₁, d₁, rfl, ⟨hxown, rfl, rfl⟩ | ⟨hxown, rfl, rfl⟩⟩ |
        ⟨s₁, d₁, rfl, hxown, -, -⟩ | ⟨s₁, d₁, slot₁, rfl, hxown, -, -⟩
    · rcases hay with ⟨s₂, d₂, hp_eq, ⟨hyown, -, -⟩ | ⟨hyown, rfl, rfl⟩⟩ |
          ⟨_, _, hp_eq, _⟩ | ⟨_, _, slot₂, hp_eq, _⟩
      · obtain ⟨hs, -⟩ := perRankBufAddr_inj hp_eq
        exact absurd (hxown.trans (congrArg notifyAgent (Fin.ext hs) |>.trans hyown.symm)) hown
      · obtain ⟨hs, hd⟩ := perRankBufAddr_inj hp_eq
        have : s₁ = s₂ := Fin.ext hs; have : d₁ = d₂ := Fin.ext hd; subst this; subst ‹s₁ = s₂›
        exact hhelper i j x y s₁ d₁ hx hy hxown hyown haccx haccy
      · exact absurd hp_eq (rankPrefixAddr_ne_perRankBufAddr _ _ _ _).symm
      · exact absurd hp_eq (ctrlAddr_ne_perRankBufAddr _ _ _ _ slot₂).symm
    · rcases hay with ⟨s₂, d₂, hp_eq, ⟨hyown, rfl, rfl⟩ | ⟨hyown, -, -⟩⟩ |
          ⟨_, _, hp_eq, _⟩ | ⟨_, _, slot₂, hp_eq, _⟩
      · obtain ⟨hs, hd⟩ := perRankBufAddr_inj hp_eq
        have : s₁ = s₂ := Fin.ext hs; have : d₁ = d₂ := Fin.ext hd; subst this; subst ‹s₁ = s₂›
        have hba := hhelper j i y x s₁ d₁ hy hx hyown hxown haccy haccx
        exact absurd hba.lt (by omega)
      · obtain ⟨-, hd⟩ := perRankBufAddr_inj hp_eq
        exact absurd (hxown.trans (congrArg notifyAgent (Fin.ext hd) |>.trans hyown.symm)) hown
      · exact absurd hp_eq (rankPrefixAddr_ne_perRankBufAddr _ _ _ _).symm
      · exact absurd hp_eq (ctrlAddr_ne_perRankBufAddr _ _ _ _ slot₂).symm
    · rcases hay with ⟨_, _, hp_eq, _⟩ | ⟨_, d₂, hp_eq, hyown, -, -⟩ | ⟨_, _, slot₂, hp_eq, _⟩
      · exact absurd hp_eq (rankPrefixAddr_ne_perRankBufAddr _ _ _ _)
      · obtain ⟨-, hd⟩ := rankPrefixAddr_inj hp_eq
        exact absurd (hxown.trans (congrArg notifyAgent (Fin.ext hd) |>.trans hyown.symm)) hown
      · exact absurd hp_eq (ctrlAddr_ne_rankPrefixAddr _ _ _ _ slot₂).symm
    · rcases hay with ⟨_, _, hp_eq, _⟩ | ⟨_, _, hp_eq, _⟩ | ⟨_, d₂, _, hp_eq, hyown, -, -⟩
      · exact absurd hp_eq (ctrlAddr_ne_perRankBufAddr _ _ _ _ slot₁)
      · exact absurd hp_eq (ctrlAddr_ne_rankPrefixAddr _ _ _ _ slot₁)
      · obtain ⟨-, hd, -⟩ := ctrlAddr_inj hp_eq
        exact absurd (hxown.trans (congrArg notifyAgent (Fin.ext hd) |>.trans hyown.symm)) hown

/-- Fault freedom (`¬ Fault`) for repaired K23 on every reachable configuration. -/
theorem repairedK23_noFault (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens)
    (v : NotifyVariant) (hsym : v.symmetric = Bool.true)
    (σ : DistState) {sched : Schedule} {f : Config K23PC}
    (run : Run (repairedK23Launch numRanks numTokens R v)
      ((repairedK23Launch numRanks numTokens R v).initial σ) sched f) :
    ¬ Fault (repairedK23Launch numRanks numTokens R v) f := by
  have sl := repairedK23_singleton numRanks numTokens R v
  have hstruct := k23StructInv_of_run numRanks numTokens R v σ run
  refine sl.noFault_of_waiting run fun a h k hat => ?_
  cases hr : notifyRank? numRanks a with
  | none => rw [hstruct.1 a hr] at hat; cases hat
  | some r =>
    have ha := (notifyRank?_eq_some_iff).mp hr
    subst ha
    obtain ⟨opc, hpc, -⟩ := hstruct.2.2.2.1 r
    cases opc with
    | none => rw [hpc] at hat; cases hat
    | some pc =>
      obtain ⟨hval, h1 | ⟨h', k', hnx, h2⟩⟩ := hpc
      · rw [hat] at h1; cases h1
      · rw [hat] at h2; cases h2
        have hacc_global : ∀ (p : Addr), (∃ rk, p.space = .global rk) →
            AccessibleAt (repairedK23Launch numRanks numTokens R v).symm (notifyAgent r) p := by
          rintro ⟨sp, reg, off⟩ ⟨rk, rfl⟩
          exact ⟨trivial, Or.inr hsym⟩
        match pc with
        | .sendCount d =>
          simp only [k23PCValid] at hval; simp only [k23Next, hval, dite_true, Next.emitGroup.injEq] at hnx
          obtain ⟨rfl, -, -⟩ := hnx
          refine ⟨fun _ p _ hm => by
            simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm
            exact hacc_global _ ⟨d, rfl⟩,
            Or.inr (Or.inl ⟨_, .plain, _, rfl, rfl⟩)⟩
        | .barrier1Arrive | .barrier2Arrive =>
          simp only [k23Next, Next.emitGroup.injEq] at hnx
          obtain ⟨rfl, -, -⟩ := hnx
          exact ⟨fun _ _ _ hm => by simp [Event.accesses, Bump.accesses, notifyBarrierCounter] at hm,
            Or.inr (Or.inr (Or.inl ⟨2, .add, 1, .atomic .sys .release, rfl, rfl⟩))⟩
        | .barrier1Wait | .barrier2Wait =>
          simp only [k23Next, Next.emitGroup.injEq] at hnx
          obtain ⟨rfl, -, -⟩ := hnx
          exact ⟨fun _ _ _ hm => by simp [Event.accesses, notifyBarrierCounter] at hm,
            Or.inr (Or.inr (Or.inr ⟨2, .ge, _, v.barrierExitMode, rfl, rfl⟩))⟩
        | .readPrefix s' acc =>
          simp only [k23Next, Next.emitGroup.injEq] at hnx
          obtain ⟨rfl, -, -⟩ := hnx
          exact ⟨fun _ p _ hm => by
            simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm
            exact hacc_global _ ⟨r.val, rfl⟩,
            Or.inl ⟨_, .plain, rfl, rfl⟩⟩
        | .writePrefix s' acc =>
          simp only [k23Next, Next.emitGroup.injEq] at hnx
          obtain ⟨rfl, -, -⟩ := hnx
          exact ⟨fun _ p _ hm => by
            simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm
            exact hacc_global _ ⟨r.val, rfl⟩,
            Or.inr (Or.inl ⟨_, .plain, _, rfl, rfl⟩)⟩
        | .zeroCtrl s' slot =>
          simp only [k23Next, Next.emitGroup.injEq] at hnx
          obtain ⟨rfl, -, -⟩ := hnx
          exact ⟨fun _ p _ hm => by
            simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm
            exact hacc_global _ ⟨r.val, ctrlAddr_space _ _ _⟩,
            Or.inr (Or.inl ⟨_, .plain, _, rfl, rfl⟩)⟩
        | .done => simp [k23Next] at hnx

/-- Remaining step measure for a single K23 agent (strictly decreasing on every step). -/
private def k23RemOne (numRanks : Nat) (c : Option (Cursor K23PC)) (opc : Option K23PC) : Nat :=
  let maxIdx := 7 * numRanks + 4
  match opc, c with
  | none, _ => 0
  | some pc, some (.ready _) => 2 * (maxIdx - k23Idx numRanks pc) + 2
  | some pc, some (.waiting _ _ _) => 2 * (maxIdx - k23Idx numRanks pc) + 1
  | some _, none => 0

private theorem k23_idx_le_max (numRanks : Nat) {pc : K23PC} (hval : k23PCValid numRanks pc) :
    k23Idx numRanks pc ≤ 7 * numRanks + 4 := by
  cases pc <;> simp [k23PCValid] at hval <;> simp [k23Idx] <;> omega

/-- `CanCompleteFromEveryPrefix` for K23 (any `v` with `v.symmetric = true`): from any
reachable prefix, repeatedly pick an active agent with minimal `k23Idx`; either it is
`.ready`, a non-wait emission (immediately enabled), or at a barrier wait whose round is
met by every rank (since no rank has a smaller `k23Idx`). -/
theorem repairedK23_canCompleteFromEveryPrefix (numRanks numTokens : Nat)
    (R : MoERouting numRanks numTokens) (v : NotifyVariant) (hsym : v.symmetric = Bool.true)
    (σ : DistState) :
    CanCompleteFromEveryPrefix (repairedK23Launch numRanks numTokens R v) σ := by
  classical
  let l := repairedK23Launch numRanks numTokens R v
  have sl := repairedK23_singleton numRanks numTokens R v
  intro sched f run
  -- Measure: sum over r : Fin numRanks of k23RemOne
  let pcOf (s : Config K23PC) (r : Fin numRanks) : Option K23PC :=
    if h : ∃ opc, k23CursorPC numRanks numTokens R v r (s.pc (notifyAgent r)) opc then h.choose else none
  let meas (s : Config K23PC) : Nat :=
    ∑ r : Fin numRanks, k23RemOne numRanks (s.pc (notifyAgent r)) (pcOf s r)
  have hpcOf_spec : ∀ s (r : Fin numRanks), K23StructInv numRanks numTokens R v s →
      k23CursorPC numRanks numTokens R v r (s.pc (notifyAgent r)) (pcOf s r) := by
    intro s r hst
    have hex : ∃ opc, k23CursorPC numRanks numTokens R v r (s.pc (notifyAgent r)) opc := by
      obtain ⟨opc, hpc, -⟩ := hst.2.2.2.1 r; exact ⟨opc, hpc⟩
    simp only [pcOf, hex, dite_true]; exact hex.choose_spec
  suffices hgo : ∀ m (cs : Schedule) (s : Config K23PC),
      Run l (l.initial σ) cs s → meas s = m → ∃ rest g, Run l s rest g ∧ Complete g by
    exact hgo (meas f) sched f run rfl
  intro m
  induction m using Nat.strong_induction_on with
  | _ m ih =>
    intro cs s rs hm
    have hstruct := k23StructInv_of_run numRanks numTokens R v σ rs
    have hp := sl.no_pending rs
    by_cases hdone : ∀ r : Fin numRanks, s.pc (notifyAgent r) = none
    · refine ⟨[], s, .nil s, ⟨fun a => ?_, by simp [hp]⟩⟩
      cases hr : notifyRank? numRanks a with
      | none => exact hstruct.1 a hr
      | some r => rw [(notifyRank?_eq_some_iff).mp hr]; exact hdone r
    · -- Pick an active rank `r₀` minimizing `k23Idx`
      push Not at hdone
      let active : Finset (Fin numRanks) := Finset.univ.filter fun r => s.pc (notifyAgent r) ≠ none
      have hact_ne : active.Nonempty := by
        obtain ⟨r, hr⟩ := hdone; exact ⟨r, Finset.mem_filter.mpr ⟨Finset.mem_univ r, hr⟩⟩
      let rankIdx (r : Fin numRanks) : Nat :=
        match pcOf s r with | some pc => k23Idx numRanks pc | none => 7 * numRanks + 5
      obtain ⟨r₀, hr₀_mem, hr₀_min⟩ := active.exists_min_image rankIdx hact_ne
      have hr₀_act : s.pc (notifyAgent r₀) ≠ none := (Finset.mem_filter.mp hr₀_mem).2
      have hpc₀ := hpcOf_spec s r₀ hstruct
      -- `pcOf s r₀` must be `some pc₀`
      cases hopt₀ : pcOf s r₀ with
      | none => rw [hopt₀] at hpc₀; exact absurd hpc₀ hr₀_act
      | some pc₀ =>
        rw [hopt₀] at hpc₀
        obtain ⟨hval₀, hready₀ | ⟨h₀, k₀, hnx₀, hwait₀⟩⟩ := hpc₀
        · -- Take `step.segment` for `notifyAgent r₀`
          let s' := { s with
            history := s.history ++ [Occurrence.segment (notifyAgent r₀) ∅ ∅],
            pc := Function.update s.pc (notifyAgent r₀) (((l.program (notifyAgent r₀)).next pc₀ s.mem).cursor) }
          have hmv : step l s (.agent (notifyAgent r₀)) s' := sl.step_segment rs hready₀
          have rs' : Run l (l.initial σ) (cs ++ [.agent (notifyAgent r₀)]) s' := Run.trans rs (.cons hmv (.nil s'))
          have hstruct' := k23StructInv_of_run numRanks numTokens R v σ rs'
          have hlt_meas : meas s' < m := by
            rw [← hm]
            have hdec : k23RemOne numRanks (s'.pc (notifyAgent r₀)) (pcOf s' r₀) <
                k23RemOne numRanks (s.pc (notifyAgent r₀)) (pcOf s r₀) := by
              have hpc' := hpcOf_spec s' r₀ hstruct'
              have hcur_s' : s'.pc (notifyAgent r₀) = (k23Next numRanks numTokens R v r₀ pc₀).cursor := by
                simp [s', l, repairedK23Launch]
              cases hnx' : k23Next numRanks numTokens R v r₀ pc₀ with
              | finish =>
                cases pc₀ with
                | done =>
                  have hn' : s'.pc (notifyAgent r₀) = none := by rw [hcur_s', hnx']; rfl
                  have hopt' : pcOf s' r₀ = none := k23_cursorPC_unique hpc' hn'
                  simp [k23RemOne, hopt₀, hready₀, hopt', hn']
                | sendCount d => simp [k23PCValid] at hval₀; simp [k23Next, hval₀] at hnx'
                | _ => simp [k23Next] at hnx'
              | emitGroup h1 t1 k1 =>
                have ht1 : t1 = [] := by
                  cases pc₀ with
                  | sendCount d => simp [k23PCValid] at hval₀; simp [k23Next, hval₀] at hnx'; exact hnx'.2.1
                  | done => simp [k23Next] at hnx'
                  | _ => simp [k23Next] at hnx'; exact hnx'.2.1
                subst ht1
                have hw' : s'.pc (notifyAgent r₀) = some (.waiting h1 [] k1) := by rw [hcur_s', hnx']; rfl
                have hopt' : pcOf s' r₀ = some pc₀ := k23_cursorPC_unique hpc' ⟨hval₀, Or.inr ⟨h1, k1, hnx', hw'⟩⟩
                simp [k23RemOne, hopt₀, hready₀, hopt', hw']
            apply Finset.sum_lt_sum
            · intro r _
              by_cases hr : r = r₀
              · subst hr; omega
              · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                have hpc_eq : s'.pc (notifyAgent r) = s.pc (notifyAgent r) := by
                  simp [s', Function.update_of_ne hne]
                have hopt_eq : pcOf s' r = pcOf s r :=
                  k23_cursorPC_unique (hpc_eq ▸ hpcOf_spec s' r hstruct') (hpcOf_spec s r hstruct)
                rw [hpc_eq, hopt_eq]
            · exact ⟨r₀, Finset.mem_univ r₀, hdec⟩
          obtain ⟨rest, g, rrest, hcomp⟩ := ih (meas s') hlt_meas _ s' rs' rfl
          exact ⟨.agent (notifyAgent r₀) :: rest, g, .cons hmv rrest, hcomp⟩
        · -- `notifyAgent r₀` is `.waiting h₀ [] k₀`; show `step.fire` is enabled (including barrier waits!)
          have hacc₀ : h₀.event.AccessibleBy l.symm h₀.actor := by
            have hnf := repairedK23_noFault numRanks numTokens R v hsym σ rs
            match pc₀ with
            | .sendCount d =>
              simp only [k23PCValid] at hval₀; simp only [k23Next, hval₀, dite_true, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, -⟩ := hnx₀
              intro _ p _ hm; simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm
              exact ⟨trivial, Or.inr hsym⟩
            | .barrier1Arrive | .barrier2Arrive =>
              simp only [k23Next, Next.emitGroup.injEq] at hnx₀; obtain ⟨rfl, -, -⟩ := hnx₀
              intro _ _ _ hm; simp [Event.accesses, Bump.accesses, notifyBarrierCounter] at hm
            | .barrier1Wait | .barrier2Wait =>
              simp only [k23Next, Next.emitGroup.injEq] at hnx₀; obtain ⟨rfl, -, -⟩ := hnx₀
              intro _ _ _ hm; simp [Event.accesses, notifyBarrierCounter] at hm
            | .readPrefix _ _ | .writePrefix _ _ =>
              simp only [k23Next, Next.emitGroup.injEq] at hnx₀; obtain ⟨rfl, -, -⟩ := hnx₀
              intro _ p _ hm; simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm
              exact ⟨trivial, Or.inr hsym⟩
            | .zeroCtrl _ slot =>
              simp only [k23Next, Next.emitGroup.injEq] at hnx₀; obtain ⟨rfl, -, -⟩ := hnx₀
              intro _ p _ hm; simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm
              rw [AccessibleAt, ctrlAddr_space]; exact ⟨trivial, Or.inr hsym⟩
            | .done => simp [k23Next] at hnx₀
          -- Helper: for any barrier round k_req (1 or 2) when r₀ is minimal at barrier{1,2}Wait,
          -- every rank r has at least k_req arrivals, so Counter.value ≥ k_req * numRanks!
          have hbar_ready : ∀ (k_req : Nat),
              (∀ r : Fin numRanks, k_req ≤ Trace.arrivals s.trace (notifyAgent r) notifyBarrierCounter) →
              k_req * numRanks ≤ Counter.value l.initialCount s.trace notifyBarrierCounter := by
            intro k_req hall
            have hval_sum := counterValue_eq_sum_arrivals (init := l.initialCount)
              (c := notifyBarrierCounter) (members := notifyRoster numRanks) (notifyRoster_nodup numRanks)
              (tr := s.trace) (fun x hx b hb hc => by
                obtain ⟨r, hr⟩ := hstruct.2.1 x hx
                have hb_eq := (hstruct.2.2.1 x hx).1 b hb (hc ▸ trivial)
                exact ⟨hr ▸ mem_notifyRoster r, by rw [hb_eq], by rw [hb_eq]⟩)
            rw [hval_sum, show l.initialCount notifyBarrierCounter = 0 from rfl, Nat.zero_add]
            have hge := sum_ge_mul_length (members := notifyRoster numRanks)
              (f := fun z => Trace.arrivals s.trace z notifyBarrierCounter) (k := k_req)
              (fun z hz => by obtain ⟨r, rfl⟩ := of_mem_notifyRoster hz; exact hall r)
            rw [notifyRoster_length] at hge; exact hge
          -- Construct `Fire` witness and prove next PC has strictly larger `k23Idx`
          have hex_fire : ∃ mem val, Fire l s.toMachine h₀ mem s.pending val ∧
              k23Idx numRanks pc₀ < k23Idx numRanks (k₀ [val]) := by
            cases pc₀ with
            | sendCount d =>
              simp only [k23PCValid] at hval₀; simp only [k23Next, hval₀, dite_true, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, rfl⟩ := hnx₀
              refine ⟨_, _, Fire.store _ _ _ _, ?_⟩
              by_cases hd1 : d + 1 < numRanks <;> simp [hd1, k23Idx] <;> omega
            | barrier1Arrive =>
              simp only [k23Next, Next.emitGroup.injEq] at hnx₀; obtain ⟨rfl, -, rfl⟩ := hnx₀
              exact ⟨_, _, Fire.bump _ _ (Counter.value l.initialCount s.trace notifyBarrierCounter) (fun _ => rfl),
                by simp [k23Idx]⟩
            | barrier1Wait =>
              simp only [k23Next, Next.emitGroup.injEq] at hnx₀; obtain ⟨rfl, -, rfl⟩ := hnx₀
              have hall1 : ∀ r : Fin numRanks, 1 ≤ Trace.arrivals s.trace (notifyAgent r) notifyBarrierCounter := by
                intro r
                obtain ⟨opc_r, hpc_r, hbar_r⟩ := hstruct.2.2.2.1 r
                rw [arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hbar_r]
                cases opc_r with
                | none => simp
                | some pc_r =>
                  have hact_r : r ∈ active := by
                    refine Finset.mem_filter.mpr ⟨Finset.mem_univ r, ?_⟩
                    rcases hpc_r.2 with h1 | ⟨_, _, -, h2⟩
                    · simp [h1]
                    · simp [h2]
                  have hle := hr₀_min r hact_r
                  have hopt_r : pcOf s r = some pc_r := k23_cursorPC_unique (hpcOf_spec s r hstruct) hpc_r
                  simp only [rankIdx, hopt₀, hopt_r] at hle
                  match pc_r with
                  | .sendCount d' =>
                    have hd' : d' < numRanks := hpc_r.1
                    simp [k23Idx] at hle; omega
                  | .barrier1Arrive => simp [k23Idx] at hle
                  | .barrier1Wait | .readPrefix _ _ | .writePrefix _ _ | .zeroCtrl _ _ |
                    .barrier2Arrive | .barrier2Wait | .done => simp [k23BarStage]
              exact ⟨_, _, Fire.wait _ notifyBarrierCounter .ge (1 * numRanks) v.barrierExitMode _ rfl
                (hbar_ready 1 hall1), by simp [k23Idx]⟩
            | readPrefix s' acc =>
              simp only [k23PCValid] at hval₀; simp only [k23Next, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, rfl⟩ := hnx₀
              exact ⟨_, _, Fire.load _ _ _, by simp [k23Idx]⟩
            | writePrefix s' acc =>
              simp only [k23PCValid] at hval₀; simp only [k23Next, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, rfl⟩ := hnx₀
              refine ⟨_, _, Fire.store _ _ _ _, ?_⟩
              by_cases hs1 : s' + 1 < numRanks <;> simp [hs1, k23Idx] <;> omega
            | zeroCtrl s' slot =>
              simp only [k23PCValid] at hval₀; simp only [k23Next, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, rfl⟩ := hnx₀
              refine ⟨_, _, Fire.store _ _ _ _, ?_⟩
              by_cases hsl : slot.val + 1 < 4
              · simp [hsl, k23Idx]
              · by_cases hs1 : s' + 1 < numRanks <;> simp [hsl, hs1, k23Idx] <;> omega
            | barrier2Arrive =>
              simp only [k23Next, Next.emitGroup.injEq] at hnx₀; obtain ⟨rfl, -, rfl⟩ := hnx₀
              exact ⟨_, _, Fire.bump _ _ (Counter.value l.initialCount s.trace notifyBarrierCounter) (fun _ => rfl),
                by simp [k23Idx]⟩
            | barrier2Wait =>
              simp only [k23Next, Next.emitGroup.injEq] at hnx₀; obtain ⟨rfl, -, rfl⟩ := hnx₀
              have hall2 : ∀ r : Fin numRanks, 2 ≤ Trace.arrivals s.trace (notifyAgent r) notifyBarrierCounter := by
                intro r
                obtain ⟨opc_r, hpc_r, hbar_r⟩ := hstruct.2.2.2.1 r
                rw [arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hbar_r]
                cases opc_r with
                | none => simp
                | some pc_r =>
                  have hact_r : r ∈ active := by
                    refine Finset.mem_filter.mpr ⟨Finset.mem_univ r, ?_⟩
                    rcases hpc_r.2 with h1 | ⟨_, _, -, h2⟩
                    · simp [h1]
                    · simp [h2]
                  have hle := hr₀_min r hact_r
                  have hopt_r : pcOf s r = some pc_r := k23_cursorPC_unique (hpcOf_spec s r hstruct) hpc_r
                  simp only [rankIdx, hopt₀, hopt_r] at hle
                  have hvr := hpc_r.1
                  match pc_r with
                  | .sendCount _ | .readPrefix _ _ | .writePrefix _ _ | .zeroCtrl _ _ =>
                    simp only [k23PCValid] at hvr; simp [k23Idx] at hle; omega
                  | .barrier1Arrive | .barrier1Wait | .barrier2Arrive => simp [k23Idx] at hle; try omega
                  | .barrier2Wait | .done => simp [k23BarStage]
              exact ⟨_, _, Fire.wait _ notifyBarrierCounter .ge (2 * numRanks) v.barrierExitMode _ rfl
                (hbar_ready 2 hall2), by simp [k23Idx]⟩
            | done => simp [k23Next] at hnx₀
          obtain ⟨mem', val', hfire, hidx_lt⟩ := hex_fire
          let s' : Config K23PC :=
            { mem := mem', history := s.history ++ [.issued (notifyAgent r₀) h₀], pending := s.pending,
              pc := Function.update s.pc (notifyAgent r₀) (some (.ready (k₀ [val']))) }
          have hmv : step l s (.agent (notifyAgent r₀)) s' :=
            sl.step_fire_singleton rs hwait₀ hacc₀ hfire
          have rs' : Run l (l.initial σ) (cs ++ [.agent (notifyAgent r₀)]) s' := Run.trans rs (.cons hmv (.nil s'))
          have hstruct' := k23StructInv_of_run numRanks numTokens R v σ rs'
          have hlt_meas : meas s' < m := by
            rw [← hm]
            apply Finset.sum_lt_sum
            · intro r _
              by_cases hr : r = r₀
              · subst hr
                have hpc' := hpcOf_spec s' r hstruct'
                have hs'_pc : s'.pc (notifyAgent r) = some (.ready (k₀ [val'])) := by simp [s']
                have hopt' : pcOf s' r = some (k₀ [val']) := by
                  cases hq : pcOf s' r with
                  | none => rw [hq] at hpc'; rw [hs'_pc] at hpc'; cases hpc'
                  | some pc' =>
                    rw [hq] at hpc'
                    obtain ⟨-, h1 | ⟨_, _, -, h2⟩⟩ := hpc'
                    · rw [hs'_pc] at h1; cases h1; rfl
                    · rw [hs'_pc] at h2; cases h2
                have hmax0 := k23_idx_le_max numRanks hval₀
                have hval' : k23PCValid numRanks (k₀ [val']) := by rw [hopt'] at hpc'; exact hpc'.1
                have hmax' := k23_idx_le_max numRanks hval'
                simp only [k23RemOne, hopt₀, hwait₀, hopt', hs'_pc]; omega
              · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                have hpc_eq : s'.pc (notifyAgent r) = s.pc (notifyAgent r) := by
                  simp [s', Function.update_of_ne hne]
                have hopt_eq : pcOf s' r = pcOf s r :=
                  k23_cursorPC_unique (hpc_eq ▸ hpcOf_spec s' r hstruct') (hpcOf_spec s r hstruct)
                rw [hpc_eq, hopt_eq]
            · refine ⟨r₀, Finset.mem_univ r₀, ?_⟩
              have hpc' := hpcOf_spec s' r₀ hstruct'
              have hs'_pc : s'.pc (notifyAgent r₀) = some (.ready (k₀ [val'])) := by simp [s']
              have hopt' : pcOf s' r₀ = some (k₀ [val']) := by
                cases hq : pcOf s' r₀ with
                | none => rw [hq] at hpc'; rw [hs'_pc] at hpc'; cases hpc'
                | some pc' =>
                  rw [hq] at hpc'
                  obtain ⟨-, h1 | ⟨_, _, -, h2⟩⟩ := hpc'
                  · rw [hs'_pc] at h1; cases h1; rfl
                  · rw [hs'_pc] at h2; cases h2
              have hmax0 := k23_idx_le_max numRanks hval₀
              have hval' : k23PCValid numRanks (k₀ [val']) := by rw [hopt'] at hpc'; exact hpc'.1
              have hmax' := k23_idx_le_max numRanks hval'
              simp only [k23RemOne, hopt₀, hwait₀, hopt', hs'_pc]; omega
          obtain ⟨rest, g, rrest, hcomp⟩ := ih (meas s') hlt_meas _ s' rs' rfl
          exact ⟨.agent (notifyAgent r₀) :: rest, g, .cons hmv rrest, hcomp⟩

theorem repairedK23_completes (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens)
    (σ : DistState) : Completes (repairedK23Launch numRanks numTokens R repairedNotifyVariant) σ := by
  obtain ⟨sched, f, run, hcomp⟩ :=
    repairedK23_canCompleteFromEveryPrefix numRanks numTokens R repairedNotifyVariant rfl σ [] _ (.nil _)
  exact ⟨sched, f, run, hcomp, repairedK23_drf numRanks numTokens R σ sched f run⟩

/-- `ImplementsAll` for repaired K23: EVERY complete run from any initial state `σ` with
`σ.numRanks = numRanks` unconditionally ends in `AfterNotifyDispatchState numRanks numTokens R f.mem`! -/
theorem repairedK23_implementsAll (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens)
    (σ : DistState) (hnum : σ.numRanks = numRanks) :
    ImplementsAll (repairedK23Launch numRanks numTokens R repairedNotifyVariant) σ
      (fun f => AfterNotifyDispatchState numRanks numTokens R f.mem) := by
  refine ⟨⟨repairedK23_soundLaunch numRanks numTokens R repairedNotifyVariant,
    repairedK23_drf numRanks numTokens R σ,
    fun sched f run => repairedK23_noFault numRanks numTokens R repairedNotifyVariant rfl σ run⟩, ?_⟩
  intro sched f run hcomp
  have sl := repairedK23_singleton numRanks numTokens R repairedNotifyVariant
  have hdata := k23DataInv_of_run numRanks numTokens R repairedNotifyVariant σ run
  refine ⟨(sl.run_invariants run).2.1.trans hnum, ?_, ?_⟩
  · intro s d
    have hz := (hdata.2.2.1 d).2.2 (hcomp.1 (notifyAgent d)) s
    exact ⟨hz ⟨0, by decide⟩, hz ⟨1, by decide⟩, hz ⟨2, by decide⟩, hz ⟨3, by decide⟩⟩
  · intro s d
    exact (hdata.2.1 d).2.2.2 (hcomp.1 (notifyAgent d)) s

/-- Cross-rank `HB` visibility theorem for repaired K23: in every complete run, every
write to `rank_prefix_matrix` or any channel control word on rank `s` happens-before
EVERY peer rank `d`'s exit from the final repaired `T.barrier_blocks` (`DD:99`). -/
theorem repairedK23_cross_rank_hb (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens)
    (σ : DistState) {sched : Schedule} {f : Config K23PC}
    (run : Run (repairedK23Launch numRanks numTokens R repairedNotifyVariant)
      ((repairedK23Launch numRanks numTokens R repairedNotifyVariant).initial σ) sched f)
    (hcomp : Complete f) (s d : Fin numRanks)
    {i : Nat} {o : Occurrence} {p : Addr}
    (hi : f.history[i]? = some o)
    (hp : (∃ s' : Fin numRanks, p = rankPrefixAddr s'.val s.val ∧ o.access p .store .plain) ∨
          (∃ s' : Fin numRanks, ∃ slot : Fin 4, p = ctrlAddr s'.val s.val slot ∧ o.access p .store .plain)) :
    ∃ j, (f.history[j]? >>= Occurrence.event?) =
      some (notifyAgent d, .wait notifyBarrierCounter .ge (2 * numRanks) (.atomic .sys .acquire)) ∧
      HB (repairedK23Launch numRanks numTokens R repairedNotifyVariant) f.history p i j := by
  have sl := repairedK23_singleton numRanks numTokens R repairedNotifyVariant
  have hsound := repairedK23_soundLaunch numRanks numTokens R repairedNotifyVariant
  have hstruct := k23StructInv_of_run numRanks numTokens R repairedNotifyVariant σ run
  have hdata := k23DataInv_of_run numRanks numTokens R repairedNotifyVariant σ run
  obtain ⟨-, -, hrun_hist, -⟩ := sl.run_invariants run
  have hnoComp := sl.no_complete run (k23_noCompEmit numRanks numTokens R repairedNotifyVariant)
  -- `notifyAgent d` is complete (`none`), so its barrier trace has all 4 events including wait2
  obtain ⟨opc_d, hpc_d, hbar_d⟩ := hstruct.2.2.2.1 d
  have hopt_d : opc_d = none := k23_cursorPC_unique hpc_d (hcomp.1 (notifyAgent d))
  subst hopt_d
  have hwait2_mem : (notifyAgent d, .wait notifyBarrierCounter .ge (2 * numRanks) (.atomic .sys .acquire)) ∈ f.trace := by
    change (notifyAgent d, .wait (.rendezvous 2) .ge (2 * numRanks) (.atomic .sys .acquire)) ∈ f.trace
    rw [← mem_barrierTraceOf_wait_iff, hbar_d]
    simp [expectedTwoRoundBar, notifyBarrierCounter, repairedNotifyVariant]
  obtain ⟨j, hj_lt, hj_ev⟩ := exists_history_idx_of_trace_mem hwait2_mem
  -- `notifyAgent s` is also complete (`none`), so it has 2 arrivals; take its 2nd arrival `i_arr`
  obtain ⟨opc_s, hpc_s, hbar_s⟩ := hstruct.2.2.2.1 s
  have hopt_s : opc_s = none := k23_cursorPC_unique hpc_s (hcomp.1 (notifyAgent s))
  subst hopt_s
  have harr2 : 2 ≤ (f.history.filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = notifyAgent s ∧
        ae.2.bump? = some ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)) := by
    rw [k23_countP_eq_arrivals numRanks numTokens R repairedNotifyVariant σ run s,
      arrivals_of_expectedTwoRoundBar numRanks (.atomic .sys .acquire) (notifyAgent s) hbar_s]
  obtain ⟨i_arr, hi_arr_lt, hi_arr_ev, hi_arr_cnt⟩ :=
    exists_kth_bump_idx_of_noDel (fun o' ho' => (hrun_hist o' ho').2.1) hnoComp (by decide) harr2
  obtain ⟨xa, hxa, hexa⟩ := Option.bind_eq_some_iff.mp hi_arr_ev
  have hre := roundEdge_of_barrier hsound run (id := 2) (k := 2) (i := i_arr) (j := j)
    (a := notifyAgent s) (b := notifyAgent d) (m := .atomic .sys .release) (m' := .atomic .sys .acquire)
    (members := notifyRoster numRanks) (p := p)
    (by simp [repairedK23Launch, notifyBarrierCounter]) (notifyRoster_nodup numRanks)
    (mem_notifyRoster s) (mem_notifyRoster d) rfl (by decide) hi_arr_ev
    (by rw [notifyRoster_length]; exact hj_ev)
    (fun o' ho' ae hae bm hbm hbc => by
      have hmem_tr : ae ∈ f.trace := List.mem_filterMap.mpr ⟨o', ho', hae⟩
      obtain ⟨r, hr⟩ := hstruct.2.1 ae hmem_tr
      have hbm_eq := (hstruct.2.2.1 ae hmem_tr).1 bm hbm (by rw [hbc]; trivial)
      have hae_ev : ae.2 = .bump ⟨.rendezvous 2, .add, 1, .atomic .sys .release⟩ := by
        cases hev : ae.2 with
        | bump bm' => simp [hev, Event.bump?] at hbm; rw [hbm, hbm_eq]; rfl
        | complete tr =>
          exact absurd (by rw [hae]; congr 1; exact Prod.ext rfl hev) (hnoComp o' ho' ae.1 tr)
        | _ => simp [hev, Event.bump?] at hbm
      exact ⟨hr ▸ mem_notifyRoster r, hae_ev⟩)
    hi_arr_cnt (by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers])
  -- Show `i < i_arr` and `o.owner = notifyAgent s`
  have hcnt1 : ((f.history.take (i + 1)).filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = notifyAgent s ∧
        ae.2.bump? = some ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)) = 1 := by
    rcases hp with ⟨s', rfl, ha⟩ | ⟨s', slot, rfl, ha⟩
    · exact (hdata.2.2.2 i o hi).2.2 s' s (Or.inl ha)
    · exact (hdata.2.2.2 i o hi).2.2 s' s (Or.inr ⟨slot, ha⟩)
  have ho_own : o.owner = notifyAgent s := by
    have ho_mem : o ∈ f.history := List.mem_of_getElem? hi
    rcases hp with ⟨s', rfl, ha⟩ | ⟨s', slot, rfl, ha⟩
    · rcases hstruct.2.2.2.2 o ho_mem .store (rankPrefixAddr s'.val s.val) .plain ha with
        ⟨_, _, heq, _⟩ | ⟨_, d', heq, hown, -, -⟩ | ⟨_, _, slot', heq, _⟩
      · exact absurd heq (rankPrefixAddr_ne_perRankBufAddr _ _ _ _)
      · have : s = d' := Fin.ext (rankPrefixAddr_inj heq).2; rw [hown, this]
      · exact absurd heq (ctrlAddr_ne_rankPrefixAddr _ _ _ _ slot').symm
    · rcases hstruct.2.2.2.2 o ho_mem .store (ctrlAddr s'.val s.val slot) .plain ha with
        ⟨_, _, heq, _⟩ | ⟨_, _, heq, _⟩ | ⟨_, d', _, heq, hown, -, -⟩
      · exact absurd heq (ctrlAddr_ne_perRankBufAddr _ _ _ _ slot)
      · exact absurd heq (ctrlAddr_ne_rankPrefixAddr _ _ _ _ slot)
      · have : s = d' := Fin.ext (ctrlAddr_inj heq).2.1; rw [hown, this]
  have hi_lt_arr : i < i_arr := by
    by_contra hge
    have hle : i_arr + 1 ≤ i + 1 := by omega
    have hpre : f.history.take (i_arr + 1) <+: f.history.take (i + 1) := by
      refine ⟨(f.history.take (i + 1)).drop (i_arr + 1), ?_⟩
      have ht : f.history.take (i_arr + 1) = (f.history.take (i + 1)).take (i_arr + 1) := by
        rw [List.take_take, Nat.min_eq_left hle]
      rw [ht]; exact List.take_append_drop _ _
    have hmono :
        ((f.history.take (i_arr + 1)).filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = notifyAgent s ∧
            ae.2.bump? = some ⟨.rendezvous 2, .add, 1, .atomic .sys .release⟩)) ≤
        ((f.history.take (i + 1)).filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = notifyAgent s ∧
            ae.2.bump? = some ⟨.rendezvous 2, .add, 1, .atomic .sys .release⟩)) :=
      (hpre.sublist.filterMap Occurrence.event?).countP_le
    have hbad : 2 ≤ 1 := by
      dsimp only [notifyBarrierCounter] at hcnt1
      exact Nat.le_trans (Nat.le_of_eq hi_arr_cnt.symm) (Nat.le_trans hmono (Nat.le_of_eq hcnt1))
    exact absurd hbad (by decide)
  have hxa_own : xa.owner = notifyAgent s := by
    cases xa with
    | segment => simp [Occurrence.event?] at hexa
    | issued _ em => simp [Occurrence.event?] at hexa; exact hexa.1
    | delivered a t st => exact absurd rfl ((hrun_hist _ (List.mem_of_getElem? hxa)).2.1 a t st)
  have hpo : HB (repairedK23Launch numRanks numTokens R repairedNotifyVariant) f.history p i i_arr :=
    hb_of_program_order hi hxa hi_lt_arr
      (ho_own ▸ (hrun_hist o (List.mem_of_getElem? hi)).1)
      (hxa_own ▸ (hrun_hist xa (List.mem_of_getElem? hxa)).1)
  exact ⟨j, hj_ev, hpo.trans hre.2.2⟩

/-- Bundled unconditional S4 correctness theorem for repaired K23 (`notify_dispatch_main`,
`DD:37–120`), fully symbolic in `numRanks`, `numTokens`, and routing `R`. -/
theorem repairedK23_correct (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens)
    (σ : DistState) (hnum : σ.numRanks = numRanks) :
    SoundLaunch (repairedK23Launch numRanks numTokens R repairedNotifyVariant) ∧
    DRF (repairedK23Launch numRanks numTokens R repairedNotifyVariant) σ ∧
    (∀ sched f, Run (repairedK23Launch numRanks numTokens R repairedNotifyVariant)
      ((repairedK23Launch numRanks numTokens R repairedNotifyVariant).initial σ) sched f →
      ¬ Fault (repairedK23Launch numRanks numTokens R repairedNotifyVariant) f) ∧
    CanCompleteFromEveryPrefix (repairedK23Launch numRanks numTokens R repairedNotifyVariant) σ ∧
    Completes (repairedK23Launch numRanks numTokens R repairedNotifyVariant) σ ∧
    ImplementsAll (repairedK23Launch numRanks numTokens R repairedNotifyVariant) σ
      (fun f => AfterNotifyDispatchState numRanks numTokens R f.mem) :=
  ⟨repairedK23_soundLaunch numRanks numTokens R repairedNotifyVariant,
   repairedK23_drf numRanks numTokens R σ,
   fun _ _ run => repairedK23_noFault numRanks numTokens R repairedNotifyVariant rfl σ run,
   repairedK23_canCompleteFromEveryPrefix numRanks numTokens R repairedNotifyVariant rfl σ,
   repairedK23_completes numRanks numTokens R σ,
   repairedK23_implementsAll numRanks numTokens R σ hnum⟩

/-- **Negative control (K23-a — dropped exit acquire, E-TS19):** changing ONLY
`barrierExitMode` from `.atomic .sys .acquire` to `.plain` (`unrepairedBarrierVariant`)
breaks cross-rank `DRF` (`¬ DRF`) for EVERY `numRanks ≥ 2`, `numTokens`, `R`, `σ`. -/
theorem neg_k23_droppedExitAcquire_not_drf (numRanks numTokens : Nat) (h2 : 2 ≤ numRanks)
    (R : MoERouting numRanks numTokens) (σ : DistState) :
    ¬ DRF (repairedK23Launch numRanks numTokens R unrepairedBarrierVariant) σ := by
  let l := repairedK23Launch numRanks numTokens R unrepairedBarrierVariant
  have sl := repairedK23_singleton numRanks numTokens R unrepairedBarrierVariant
  -- Step 1: advance a single rank `r` from `sendCount d` through `sendCount (numRanks-1)` and `barrier1Arrive`
  have hrun_send : ∀ (r : Fin numRanks) (d : Nat) (hd : d < numRanks) (cs : Schedule) (s : Config K23PC),
      Run l (l.initial σ) cs s →
      s.pc (notifyAgent r) = some (.ready (.sendCount d)) →
      ∃ cs' s', Run l s cs' s' ∧
        (∀ b, b ≠ notifyAgent r → s'.pc b = s.pc b) ∧
        s'.pc (notifyAgent r) = some (.ready .barrier1Wait) ∧
        (∀ d' : Fin numRanks, d ≤ d'.val →
          ∃ i < s'.history.length,
            s'.history[i]? = some (.issued (notifyAgent r)
              ⟨notifyAgent r, .access .store (perRankBufAddr r.val d'.val) .plain,
                .store (.of .nat (count R r d'))⟩)) := by
    intro r d
    induction hrem : numRanks - d generalizing d with
    | zero => intro hd; omega
    | succ k ih =>
      intro hd cs s rs hpc
      let s1 := { s with
        history := s.history ++ [Occurrence.segment (notifyAgent r) ∅ ∅],
        pc := Function.update s.pc (notifyAgent r) (((l.program (notifyAgent r)).next (.sendCount d) s.mem).cursor) }
      have mv1 : step l s (.agent (notifyAgent r)) s1 := sl.step_segment rs hpc
      have rs1 : Run l (l.initial σ) (cs ++ [.agent (notifyAgent r)]) s1 := Run.trans rs (.cons mv1 (.nil s1))
      have hw1 : s1.pc (notifyAgent r) = some (.waiting
          ⟨notifyAgent r, .access .store (perRankBufAddr r.val d) .plain,
            .store (.of .nat (count R r ⟨d, hd⟩))⟩ []
          (fun _ => if d + 1 < numRanks then .sendCount (d + 1) else .barrier1Arrive)) := by
        simp [s1, l, repairedK23Launch, k23Next, hd, Next.cursor]
      have hacc1 : (Event.access .store (perRankBufAddr r.val d) .plain).AccessibleBy l.symm (notifyAgent r) := by
        intro _ p _ hm; simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm
        exact ⟨trivial, Or.inr rfl⟩
      let ev_d : Emission :=
        ⟨notifyAgent r, .access .store (perRankBufAddr r.val d) .plain,
          .store (.of .nat (count R r ⟨d, hd⟩))⟩
      let s2 : Config K23PC := {
        mem := l.cells.put s1.mem (perRankBufAddr r.val d) (.of .nat (count R r ⟨d, hd⟩)),
        history := s1.history ++ [.issued (notifyAgent r) ev_d],
        pending := s1.pending,
        pc := Function.update s1.pc (notifyAgent r) (some (.ready (if d + 1 < numRanks then .sendCount (d + 1) else .barrier1Arrive))) }
      have mv2 : step l s1 (.agent (notifyAgent r)) s2 := sl.step_fire_singleton rs1 hw1 hacc1 (Fire.store _ _ _ _)
      have rs2 : Run l (l.initial σ) ((cs ++ [.agent (notifyAgent r)]) ++ [.agent (notifyAgent r)]) s2 :=
        Run.trans rs1 (.cons mv2 (.nil s2))
      have hidx_d : s2.history[s1.history.length]? = some (.issued (notifyAgent r) ev_d) ∧
          s1.history.length < s2.history.length := by
        simp [s2]
      have hpc_other2 : ∀ b, b ≠ notifyAgent r → s2.pc b = s.pc b := by
        intro b hne; simp [s2, s1, Function.update_of_ne hne]
      by_cases hd1 : d + 1 < numRanks
      · have hpc2 : s2.pc (notifyAgent r) = some (.ready (.sendCount (d + 1))) := by simp [s2, hd1]
        obtain ⟨cs', s', rrest, hoth', hpc', hrec⟩ := ih (d + 1) (by omega) hd1 _ s2 rs2 hpc2
        refine ⟨[.agent (notifyAgent r), .agent (notifyAgent r)] ++ cs', s',
          .cons mv1 (.cons mv2 rrest),
          fun b hne => (hoth' b hne).trans (hpc_other2 b hne), hpc', ?_⟩
        intro d' hle
        by_cases heq : d'.val = d
        · have : d' = ⟨d, hd⟩ := Fin.ext heq; subst this
          obtain ⟨ext, hext⟩ := Run.history_prefix rrest
          refine ⟨s1.history.length, by rw [hext]; simp; omega, ?_⟩
          rw [hext, List.getElem?_append_left hidx_d.2]; exact hidx_d.1
        · exact hrec d' (by omega)
      · -- d + 1 = numRanks: execute barrier1Arrive
        have hpc2 : s2.pc (notifyAgent r) = some (.ready .barrier1Arrive) := by simp [s2, hd1]
        let s3 := { s2 with
          history := s2.history ++ [Occurrence.segment (notifyAgent r) ∅ ∅],
          pc := Function.update s2.pc (notifyAgent r) (((l.program (notifyAgent r)).next .barrier1Arrive s2.mem).cursor) }
        have mv3 : step l s2 (.agent (notifyAgent r)) s3 := sl.step_segment rs2 hpc2
        have rs3 : Run l (l.initial σ) _ s3 := Run.trans rs2 (.cons mv3 (.nil s3))
        have hw3 : s3.pc (notifyAgent r) = some (.waiting
            ⟨notifyAgent r, .bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩, .noValue⟩ []
            (fun _ => .barrier1Wait)) := by
          simp [s3, l, repairedK23Launch, k23Next, Next.cursor]
        have hacc3 : (Event.bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩).AccessibleBy l.symm (notifyAgent r) := by
          intro _ _ _ hm; simp [Event.accesses, Bump.accesses, notifyBarrierCounter] at hm
        let s4 : Config K23PC := {
          mem := s3.mem,
          history := s3.history ++ [.issued (notifyAgent r)
            ⟨notifyAgent r, .bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩, .noValue⟩],
          pending := s3.pending,
          pc := Function.update s3.pc (notifyAgent r) (some (.ready .barrier1Wait)) }
        have mv4 : step l s3 (.agent (notifyAgent r)) s4 :=
          sl.step_fire_singleton rs3 hw3 hacc3 (Fire.bump _ _ (Counter.value l.initialCount s3.trace notifyBarrierCounter) (fun _ => rfl))
        refine ⟨[.agent (notifyAgent r), .agent (notifyAgent r), .agent (notifyAgent r), .agent (notifyAgent r)],
          s4, .cons mv1 (.cons mv2 (.cons mv3 (.cons mv4 (.nil s4)))),
          fun b hne => by simp [s4, s3, Function.update_of_ne hne, hpc_other2 b hne],
          by simp [s4], ?_⟩
        intro d' hle
        have hd'lt : d'.val < numRanks := d'.isLt
        have : d' = ⟨d, hd⟩ := Fin.ext (by dsimp only; omega); subst this
        refine ⟨s1.history.length, by simp [s4, s3, s2], ?_⟩
        have hlt2 : s1.history.length < s2.history.length := hidx_d.2
        have hlt3 : s1.history.length < s3.history.length := by simp [s3]; omega
        rw [show s4.history = s3.history ++ _ from rfl, List.getElem?_append_left hlt3,
          show s3.history = s2.history ++ _ from rfl, List.getElem?_append_left hlt2]
        exact hidx_d.1
  -- Step 2: advance all ranks `0 .. m-1` to `barrier1Wait`
  let r0_fin : Fin numRanks := ⟨0, by omega⟩
  let r1_fin : Fin numRanks := ⟨1, by omega⟩
  have hrun_all : ∀ m (hm : m ≤ numRanks),
      ∃ cs s, Run l (l.initial σ) cs s ∧
        (∀ r : Fin numRanks, r.val < m → s.pc (notifyAgent r) = some (.ready .barrier1Wait)) ∧
        (∀ r : Fin numRanks, m ≤ r.val → s.pc (notifyAgent r) = some (.ready (.sendCount 0))) ∧
        (0 < m → ∃ i < s.history.length,
          s.history[i]? = some (.issued (notifyAgent r0_fin)
            ⟨notifyAgent r0_fin, .access .store (perRankBufAddr 0 1) .plain,
              .store (.of .nat (count R r0_fin r1_fin))⟩)) := by
    intro m
    induction m with
    | zero =>
      intro _
      exact ⟨[], l.initial σ, .nil _, fun _ h => by omega,
        fun r _ => by simp [Launch.initial, l, repairedK23Launch], fun h => by omega⟩
    | succ m ih =>
      intro hm
      obtain ⟨cs, s, rs, hdone, hready, hidx0⟩ := ih (by omega)
      let rm : Fin numRanks := ⟨m, by omega⟩
      obtain ⟨cs', s', rrest, hoth, hpc_m, hrec⟩ :=
        hrun_send rm 0 (by omega) cs s rs (hready rm (Nat.le_refl m))
      refine ⟨cs ++ cs', s', Run.trans rs rrest, ?_, ?_, ?_⟩
      · intro r hlt
        by_cases hrm : r.val = m
        · have : r = rm := Fin.ext hrm; subst this; exact hpc_m
        · rw [hoth (notifyAgent r) (fun e => hrm (congrArg Fin.val (notifyAgent_injective e)))]
          exact hdone r (by omega)
      · intro r hge
        have hne : notifyAgent r ≠ notifyAgent rm :=
          fun e => by have := congrArg Fin.val (notifyAgent_injective e); dsimp [rm] at this; omega
        rw [hoth (notifyAgent r) hne]
        exact hready r (by omega)
      · intro _
        by_cases hm0 : m = 0
        · subst hm0
          exact hrec ⟨1, by omega⟩ (by omega)
        · obtain ⟨i, hilt, hi⟩ := hidx0 (by omega)
          obtain ⟨ext, hext⟩ := Run.history_prefix rrest
          refine ⟨i, by rw [hext]; simp; omega, ?_⟩
          rw [hext, List.getElem?_append_left hilt]; exact hi
  obtain ⟨cs_all, s_all, rs_all, hall_wait, -, hst01⟩ := hrun_all numRanks (Nat.le_refl numRanks)
  obtain ⟨i_st, hi_st_lt, hi_st⟩ := hst01 (by omega)
  -- Step 3: all ranks have arrived once, so `notifyAgent 1` fires `.plain` barrier1Wait, then `readPrefix 0 0`!
  have hstruct_all := k23StructInv_of_run numRanks numTokens R unrepairedBarrierVariant σ rs_all
  have hcnt_all : 1 * numRanks ≤ Counter.value l.initialCount s_all.trace notifyBarrierCounter := by
    have hsum := counterValue_eq_sum_arrivals (init := l.initialCount)
      (c := notifyBarrierCounter) (members := notifyRoster numRanks) (notifyRoster_nodup numRanks)
      (tr := s_all.trace) (fun x hx b hb hc => by
        obtain ⟨r, hr⟩ := hstruct_all.2.1 x hx
        have hb_eq := (hstruct_all.2.2.1 x hx).1 b hb (hc ▸ trivial)
        exact ⟨hr ▸ mem_notifyRoster r, by rw [hb_eq], by rw [hb_eq]⟩)
    rw [hsum, show l.initialCount notifyBarrierCounter = 0 from rfl, Nat.zero_add]
    have hge := sum_ge_mul_length (members := notifyRoster numRanks)
      (f := fun z => Trace.arrivals s_all.trace z notifyBarrierCounter) (k := 1)
      (fun z hz => by
        obtain ⟨r, rfl⟩ := of_mem_notifyRoster hz
        obtain ⟨opc, hpc, hbar⟩ := hstruct_all.2.2.2.1 r
        have hopt : opc = some .barrier1Wait :=
          k23_cursorPC_unique hpc ⟨trivial, Or.inl (hall_wait r r.isLt)⟩
        subst hopt
        dsimp only
        rw [arrivals_of_expectedTwoRoundBar numRanks .plain (notifyAgent r) hbar]; simp [k23BarStage])
    rw [notifyRoster_length] at hge; exact hge
  let r1 : Fin numRanks := ⟨1, by omega⟩
  -- segment at barrier1Wait
  let s_w1 := { s_all with
    history := s_all.history ++ [Occurrence.segment (notifyAgent r1) ∅ ∅],
    pc := Function.update s_all.pc (notifyAgent r1) (((l.program (notifyAgent r1)).next .barrier1Wait s_all.mem).cursor) }
  have mv_w1 : step l s_all (.agent (notifyAgent r1)) s_w1 := sl.step_segment rs_all (hall_wait r1 r1.isLt)
  have rs_w1 := Run.trans rs_all (.cons mv_w1 (.nil s_w1))
  have hw_w1 : s_w1.pc (notifyAgent r1) = some (.waiting
      ⟨notifyAgent r1, .wait notifyBarrierCounter .ge (1 * numRanks) .plain, .noValue⟩ []
      (fun _ => .readPrefix 0 0)) := by
    simp [s_w1, l, repairedK23Launch, k23Next, unrepairedBarrierVariant, Next.cursor]
  have htr_w1 : s_w1.trace = s_all.trace := by
    simp [s_w1, Machine.trace, List.filterMap_append, Occurrence.event?]
  -- fire barrier1Wait (`.plain`!)
  let s_w2 : Config K23PC := {
    mem := s_w1.mem,
    history := s_w1.history ++ [.issued (notifyAgent r1)
      ⟨notifyAgent r1, .wait notifyBarrierCounter .ge (1 * numRanks) .plain, .noValue⟩],
    pending := s_w1.pending,
    pc := Function.update s_w1.pc (notifyAgent r1) (some (.ready (.readPrefix 0 0))) }
  have mv_w2 : step l s_w1 (.agent (notifyAgent r1)) s_w2 :=
    sl.step_fire_singleton rs_w1 hw_w1
      (fun _ _ _ hm => by simp [Event.accesses, notifyBarrierCounter] at hm)
      (Fire.wait _ notifyBarrierCounter .ge (1 * numRanks) .plain _ rfl (by rw [htr_w1]; exact hcnt_all))
  have rs_w2 := Run.trans rs_w1 (.cons mv_w2 (.nil s_w2))
  -- segment at readPrefix 0 0
  let s_r1 := { s_w2 with
    history := s_w2.history ++ [Occurrence.segment (notifyAgent r1) ∅ ∅],
    pc := Function.update s_w2.pc (notifyAgent r1) (((l.program (notifyAgent r1)).next (.readPrefix 0 0) s_w2.mem).cursor) }
  have mv_r1 : step l s_w2 (.agent (notifyAgent r1)) s_r1 := sl.step_segment rs_w2 (by simp [s_w2])
  have rs_r1 := Run.trans rs_w2 (.cons mv_r1 (.nil s_r1))
  let k_rp : List (Option MemCell) → K23PC := fun res =>
    match res with
    | [some cell] => .writePrefix 0 (0 + (cell.readAs .nat).getD 0)
    | _ => .writePrefix 0 0
  have hw_r1 : s_r1.pc (notifyAgent r1) = some (.waiting
      ⟨notifyAgent r1, .access .load (perRankBufAddr 0 1) .plain, .noValue⟩ [] k_rp) := by
    simp [s_r1, l, repairedK23Launch, k23Next, r1, k_rp, Next.cursor]
  -- fire readPrefix 0 0 (plain load of `perRankBufAddr 0 1` by rank 1!)
  let ev_ld : Emission := ⟨notifyAgent r1, .access .load (perRankBufAddr 0 1) .plain, .noValue⟩
  let s_fin : Config K23PC := {
    mem := s_r1.mem,
    history := s_r1.history ++ [.issued (notifyAgent r1) ev_ld],
    pending := s_r1.pending,
    pc := Function.update s_r1.pc (notifyAgent r1) (some (.ready (k_rp [some (s_r1.mem.cell (perRankBufAddr 0 1))]))) }
  have mv_r2 : step l s_r1 (.agent (notifyAgent r1)) s_fin :=
    sl.step_fire_singleton rs_r1 hw_r1
      (fun _ p _ hm => by simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm; exact ⟨trivial, Or.inr rfl⟩)
      (Fire.load _ (perRankBufAddr 0 1) .plain)
  have rs_fin := Run.trans rs_r1 (.cons mv_r2 (.nil s_fin))
  -- Apply `dataRace_of_plain_cross_owner`!
  intro hdrf
  apply hdrf _ s_fin rs_fin
  obtain ⟨-, -, hrun_hist, -⟩ := sl.run_invariants rs_fin
  have hstruct_fin := k23StructInv_of_run numRanks numTokens R unrepairedBarrierVariant σ rs_fin
  have hst_fin : s_fin.history[i_st]? = some (.issued (notifyAgent r0_fin)
      ⟨notifyAgent r0_fin, .access .store (perRankBufAddr 0 1) .plain,
        .store (.of .nat (count R r0_fin r1_fin))⟩) := by
    have hlt1 : i_st < s_w1.history.length := by simp [s_w1]; omega
    have hlt2 : i_st < s_w2.history.length := by simp [s_w2]; omega
    have hlt3 : i_st < s_r1.history.length := by simp [s_r1]; omega
    rw [show s_fin.history = s_r1.history ++ _ from rfl, List.getElem?_append_left hlt3,
      show s_r1.history = s_w2.history ++ _ from rfl, List.getElem?_append_left hlt2,
      show s_w2.history = s_w1.history ++ _ from rfl, List.getElem?_append_left hlt1,
      show s_w1.history = s_all.history ++ _ from rfl, List.getElem?_append_left hi_st_lt]
    exact hi_st
  have hld_fin : s_fin.history[s_r1.history.length]? = some (.issued (notifyAgent r1) ev_ld) := by
    simp [s_fin]
  have hij : i_st < s_r1.history.length := by simp [s_r1, s_w2, s_w1]; omega
  refine dataRace_of_plain_cross_owner
    (p := perRankBufAddr 0 1) (k := .store) (k' := .load)
    (fun o ho => (hrun_hist o ho).1)
    (fun o ho => (hrun_hist o ho).2.1)
    (fun o ho => (hrun_hist o ho).2.2)
    (fun o ho a c cmp n m hev => by
      have hmem_tr : (a, .wait c cmp n m) ∈ s_fin.trace := List.mem_filterMap.mpr ⟨o, ho, hev⟩
      exact (hstruct_fin.2.2.1 (a, .wait c cmp n m) hmem_tr).2.1 c cmp n m rfl |>.2.2)
    (fun o ho a e hev => by
      have hmem_tr : (a, e) ∈ s_fin.trace := List.mem_filterMap.mpr ⟨o, ho, hev⟩
      exact ⟨(hstruct_fin.2.2.1 (a, e) hmem_tr).2.2.1, (hstruct_fin.2.2.1 (a, e) hmem_tr).2.2.2⟩)
    hij hst_fin hld_fin
    (by simp [Occurrence.access, Event.accesses])
    (by simp [Occurrence.access, Event.accesses, ev_ld])
    (Or.inl rfl)
    (by simp [Occurrence.owner, notifyAgent, r1, ev_ld])

/-- **Negative control (K23-b — non-symmetric heap):** changing ONLY `symmetric` from `true`
to `false` (`nonSymmetricNotifyVariant`) triggers a 4-step S4 `Fault` (`¬ Safe`) when rank 0
attempts to store `per_rank_buffer` to rank 1 (`numRanks ≥ 2`). -/
theorem neg_k23_nonSymmetric_fault (numRanks numTokens : Nat) (h2 : 2 ≤ numRanks)
    (R : MoERouting numRanks numTokens) (σ : DistState) :
    (∃ sched f, Run (repairedK23Launch numRanks numTokens R nonSymmetricNotifyVariant)
      ((repairedK23Launch numRanks numTokens R nonSymmetricNotifyVariant).initial σ) sched f ∧
      Fault (repairedK23Launch numRanks numTokens R nonSymmetricNotifyVariant) f) ∧
    ¬ Safe (repairedK23Launch numRanks numTokens R nonSymmetricNotifyVariant) σ := by
  let l := repairedK23Launch numRanks numTokens R nonSymmetricNotifyVariant
  have sl := repairedK23_singleton numRanks numTokens R nonSymmetricNotifyVariant
  let r0 : Fin numRanks := ⟨0, by omega⟩
  have hpc0 : (l.initial σ).pc (notifyAgent r0) = some (.ready (.sendCount 0)) := by
    simp [Launch.initial, l, repairedK23Launch]
  -- Step 1: segment at sendCount 0
  let s1 := { l.initial σ with
    history := (l.initial σ).history ++ [Occurrence.segment (notifyAgent r0) ∅ ∅],
    pc := Function.update (l.initial σ).pc (notifyAgent r0) (((l.program (notifyAgent r0)).next (.sendCount 0) σ).cursor) }
  have mv1 : step l (l.initial σ) (.agent (notifyAgent r0)) s1 := sl.step_segment (.nil _) hpc0
  have rs1 : Run l (l.initial σ) [.agent (notifyAgent r0)] s1 := .cons mv1 (.nil s1)
  have hw1 : s1.pc (notifyAgent r0) = some (.waiting
      ⟨notifyAgent r0, .access .store (perRankBufAddr 0 0) .plain, .store (.of .nat (count R r0 r0))⟩ []
      (fun _ => if 0 + 1 < numRanks then .sendCount 1 else .barrier1Arrive)) := by
    simp [s1, l, repairedK23Launch, k23Next, r0, show 0 < numRanks by omega, Next.cursor]
  have hacc1 : (Event.access .store (perRankBufAddr 0 0) .plain).AccessibleBy l.symm (notifyAgent r0) := by
    intro _ p _ hm; simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm
    exact ⟨trivial, Or.inl rfl⟩
  -- Step 2: fire sendCount 0 (local rank 0 = 0 succeeds even without symm)
  let s2 : Config K23PC := {
    mem := l.cells.put s1.mem (perRankBufAddr 0 0) (.of .nat (count R r0 r0)),
    history := s1.history ++ [.issued (notifyAgent r0)
      ⟨notifyAgent r0, .access .store (perRankBufAddr 0 0) .plain, .store (.of .nat (count R r0 r0))⟩],
    pending := s1.pending,
    pc := Function.update s1.pc (notifyAgent r0) (some (.ready (if 0 + 1 < numRanks then .sendCount 1 else .barrier1Arrive))) }
  have mv2 : step l s1 (.agent (notifyAgent r0)) s2 := sl.step_fire_singleton rs1 hw1 hacc1 (Fire.store _ _ _ _)
  have rs2 : Run l (l.initial σ) [.agent (notifyAgent r0), .agent (notifyAgent r0)] s2 := .cons mv1 (.cons mv2 (.nil s2))
  have hpc2 : s2.pc (notifyAgent r0) = some (.ready (.sendCount 1)) := by
    simp [s2, show 0 + 1 < numRanks by omega]
  -- Step 3: segment at sendCount 1 → waiting on cross-rank store to rank 1
  let s3 := { s2 with
    history := s2.history ++ [Occurrence.segment (notifyAgent r0) ∅ ∅],
    pc := Function.update s2.pc (notifyAgent r0) (((l.program (notifyAgent r0)).next (.sendCount 1) s2.mem).cursor) }
  have mv3 : step l s2 (.agent (notifyAgent r0)) s3 := sl.step_segment rs2 hpc2
  have rs3 : Run l (l.initial σ) [.agent (notifyAgent r0), .agent (notifyAgent r0), .agent (notifyAgent r0)] s3 :=
    .cons mv1 (.cons mv2 (.cons mv3 (.nil s3)))
  have hw3 : s3.pc (notifyAgent r0) = some (.waiting
      ⟨notifyAgent r0, .access .store (perRankBufAddr 0 1) .plain, .store (.of .nat (count R r0 ⟨1, by omega⟩))⟩ []
      (fun _ => if 1 + 1 < numRanks then .sendCount 2 else .barrier1Arrive)) := by
    simp [s3, l, repairedK23Launch, k23Next, r0, show 1 < numRanks by omega, Next.cursor]
  have hnotacc : ¬ (Event.access .store (perRankBufAddr 0 1) .plain).AccessibleBy l.symm (notifyAgent r0) := by
    intro hacc
    have h1 := hacc .store (perRankBufAddr 0 1) .plain (by simp [Event.accesses])
    simp [AccessibleAt, perRankBufAddr, notifyAgent, r0, Agent.rankOf, l, repairedK23Launch, nonSymmetricNotifyVariant] at h1
  have hfault : Fault l s3 := by
    left
    refine ⟨notifyAgent r0, _, hw3, ?_, ?_⟩
    · rintro ⟨next, mv⟩
      cases mv with
      | segment hat _ _ _ _ => rw [hw3] at hat; cases hat
      | fire hat _ hevs =>
        rw [hw3] at hat; cases hat
        cases hevs with
        | cons hacc _ _ _ _ => exact hnotacc hacc
    · rintro ⟨-, pre, x, post, mid, vs, heq, -, hbm⟩
      cases pre with
      | nil => simp at heq; obtain ⟨rfl, -⟩ := heq; exact hnotacc hbm.1
      | cons _ _ => simp at heq
  exact ⟨⟨_, s3, rs3, hfault⟩, fun hsafe => hsafe.2.2 _ s3 rs3 hfault⟩

/-- Concrete initial `DistState` factory with `numRanks` ranks and cell function `cell`. -/
def mkNotifyState (numRanks : Nat) (cell : Addr → MemCell := fun _ => .of .nat 0) : DistState where
  numRanks := numRanks
  cell := cell
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩

/-- Concrete 2-rank, 2-token, 4-expert, top-2 expert assignment witnessing `routingOfTopK`. -/
def sampleTopkIdx : Fin 2 → Fin 2 → Fin 2 → Fin 4
  | ⟨0, _⟩, ⟨0, _⟩, ⟨0, _⟩ => ⟨0, by decide⟩
  | ⟨0, _⟩, ⟨0, _⟩, ⟨1, _⟩ => ⟨2, by decide⟩
  | ⟨0, _⟩, ⟨1, _⟩, ⟨0, _⟩ => ⟨2, by decide⟩
  | ⟨0, _⟩, ⟨1, _⟩, ⟨1, _⟩ => ⟨3, by decide⟩
  | ⟨1, _⟩, ⟨0, _⟩, ⟨0, _⟩ => ⟨0, by decide⟩
  | ⟨1, _⟩, ⟨0, _⟩, ⟨1, _⟩ => ⟨1, by decide⟩
  | ⟨1, _⟩, ⟨1, _⟩, ⟨0, _⟩ => ⟨1, by decide⟩
  | _, _, _ => ⟨3, by decide⟩

noncomputable def sampleRouting : MoERouting 2 2 :=
  routingOfTopK 2 2 4 2 sampleTopkIdx (fun _ _ _ => 1)

/-- Premise satisfiability witness for `repairedK23_correct`. -/
theorem repairedK23_premises_satisfiable :
    ∃ (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens) (σ : DistState),
      σ.numRanks = numRanks ∧
      ImplementsAll (repairedK23Launch numRanks numTokens R repairedNotifyVariant) σ
        (fun f => AfterNotifyDispatchState numRanks numTokens R f.mem) :=
  ⟨2, 2, sampleRouting, mkNotifyState 2, rfl,
    repairedK23_implementsAll 2 2 sampleRouting (mkNotifyState 2) rfl⟩

/-- Concrete instantiation example of `repairedK23_correct` on the 2-rank, 2-token, 4-expert
`sampleRouting`. -/
example :
    ImplementsAll (repairedK23Launch 2 2 sampleRouting repairedNotifyVariant) (mkNotifyState 2)
      (fun f => AfterNotifyDispatchState 2 2 sampleRouting f.mem) :=
  (repairedK23_correct 2 2 sampleRouting (mkNotifyState 2) rfl).2.2.2.2.2

/-! ## 4. Repaired K24 (`cached_notify_dispatch_main`, `DD:192–210`) -/

/-- Program counter for K24 (`cached_notify_dispatch_main`, `DD:192–210`): zeroes all four
channel control words (`startOff`, `endOff`, `headAddr`, `tailAddr`), executes repaired
`T.barrier_blocks` (`DD:208`), and optionally (`withPeerProbe = true`) performs a
post-barrier peer read of `startOff r ((r + 1) % numRanks)` to witness the cross-rank
ordering / race boundary. -/
inductive K24PC where
  | zeroCtrl (s : Nat) (slot : Fin 4)
  | barrierArrive
  | barrierWait
  | peerProbe
  | done
  deriving DecidableEq

/-- Transition function for K24 (`withPeerProbe = false` for exact K24; `true` adds a
post-barrier peer observation of `startOff r ((r + 1) % numRanks)`). -/
def k24Next (numRanks : Nat) (v : NotifyVariant) (withPeerProbe : Bool)
    (r : Fin numRanks) : K24PC → Next K24PC
  | .zeroCtrl s slot =>
    .emitGroup
      ⟨notifyAgent r, .access .store (ctrlAddr s r.val slot) .plain, .store (.of .nat 0)⟩ []
      (fun _ =>
        if h : slot.val + 1 < 4 then .zeroCtrl s ⟨slot.val + 1, h⟩
        else if s + 1 < numRanks then .zeroCtrl (s + 1) ⟨0, by decide⟩
        else .barrierArrive)
  | .barrierArrive =>
    .emitGroup
      ⟨notifyAgent r, .bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩, .noValue⟩ []
      (fun _ => .barrierWait)
  | .barrierWait =>
    .emitGroup
      ⟨notifyAgent r, .wait notifyBarrierCounter .ge (1 * numRanks) v.barrierExitMode, .noValue⟩ []
      (fun _ => if withPeerProbe then .peerProbe else .done)
  | .peerProbe =>
    .emitGroup
      ⟨notifyAgent r, .access .load (startOff r.val ((r.val + 1) % numRanks)) .plain, .noValue⟩ []
      (fun _ => .done)
  | .done => .finish

/-- Sound S4 launch for K24 (`withPeerProbe = false`) and its post-barrier peer-probe
harness (`withPeerProbe = true`). -/
def k24Launch (numRanks : Nat) (v : NotifyVariant := repairedNotifyVariant)
    (withPeerProbe : Bool := Bool.false) : Launch K24PC where
  program a :=
    ⟨fun _ => idleSegment a,
     fun pc _ =>
       match notifyRank? numRanks a with
       | some r => k24Next numRanks v withPeerProbe r pc
       | none => .finish⟩
  start a := if (notifyRank? numRanks a).isSome then some (.zeroCtrl 0 ⟨0, by decide⟩) else none
  symm _ := v.symmetric
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster c := if c = notifyBarrierCounter then some (notifyRoster numRanks) else none
  cells := notifyCellWrites

/-- Exact repaired K24 (`cached_notify_dispatch_main`, `DD:192–210`) S4 launch. -/
abbrev repairedK24Launch (numRanks : Nat) (v : NotifyVariant := repairedNotifyVariant) : Launch K24PC :=
  k24Launch numRanks v Bool.false

/-- K24 + post-barrier peer observation harness for cross-rank `DRF` / `¬ DRF` controls. -/
abbrev k24PeerProbeLaunch (numRanks : Nat) (v : NotifyVariant := repairedNotifyVariant) : Launch K24PC :=
  k24Launch numRanks v Bool.true

theorem k24_singleton (numRanks : Nat) (v : NotifyVariant) (withPeerProbe : Bool) :
    SingletonLaunch (k24Launch numRanks v withPeerProbe) where
  seg _ _ := rfl
  next_indep _ _ _ _ := rfl
  singleton a pc _ h t k hnx := by
    simp only [k24Launch] at hnx
    cases hr : notifyRank? numRanks a with
    | none => simp [hr] at hnx
    | some r =>
      have ha := (notifyRank?_eq_some_iff).mp hr
      simp only [hr] at hnx
      cases pc with
      | done => simp [k24Next] at hnx
      | _ => simp only [k24Next] at hnx; cases hnx; exact ⟨ha.symm, rfl, fun _ hc => by cases hc⟩
  grid a c hstart hcta := by
    simp only [k24Launch] at hstart ⊢
    cases hr : notifyRank? numRanks a with
    | none => simp [hr] at hstart
    | some r =>
      have ha := (notifyRank?_eq_some_iff).mp hr
      rw [ha, notifyAgent, Agent.cta?] at hcta; cases hcta; rfl
  cells_eq := rfl

private theorem k24_noCompEmit (numRanks : Nat) (v : NotifyVariant) (withPeerProbe : Bool) :
    ∀ a pc σ h t k, (k24Launch numRanks v withPeerProbe |>.program a).next pc σ = .emitGroup h t k →
      ∀ tr, h.event ≠ .complete tr := by
  intro a pc _ h t k hnx tr
  simp only [k24Launch] at hnx
  cases hr : notifyRank? numRanks a with
  | none => simp [hr] at hnx
  | some r =>
    simp only [hr] at hnx
    cases pc with
    | done => simp [k24Next] at hnx
    | _ => simp only [k24Next] at hnx; cases hnx; intro hc; cases hc

def k24Idx (numRanks : Nat) : K24PC → Nat
  | .zeroCtrl s slot => 4 * s + slot.val
  | .barrierArrive => 4 * numRanks
  | .barrierWait => 4 * numRanks + 1
  | .peerProbe => 4 * numRanks + 2
  | .done => 4 * numRanks + 3

def k24BarStage : K24PC → Nat
  | .zeroCtrl _ _ | .barrierArrive => 0
  | .barrierWait => 1
  | .peerProbe | .done => 2

def k24PCValid (numRanks : Nat) : K24PC → Prop
  | .zeroCtrl s _ => s < numRanks
  | _ => True

def k24CursorPC (numRanks : Nat) (v : NotifyVariant) (withPeerProbe : Bool)
    (r : Fin numRanks) (c : Option (Cursor K24PC)) : Option K24PC → Prop
  | some pc =>
    k24PCValid numRanks pc ∧
      (c = some (.ready pc) ∨
        ∃ h k, k24Next numRanks v withPeerProbe r pc = .emitGroup h [] k ∧ c = some (.waiting h [] k))
  | none => c = none

private theorem k24_cursorPC_unique {numRanks : Nat} {v : NotifyVariant} {wp : Bool}
    {r : Fin numRanks} {c : Option (Cursor K24PC)} {opc₁ opc₂ : Option K24PC}
    (h1 : k24CursorPC numRanks v wp r c opc₁) (h2 : k24CursorPC numRanks v wp r c opc₂) :
    opc₁ = opc₂ := by
  cases opc₁ with
  | none =>
    cases opc₂ with
    | none => rfl
    | some _ => obtain ⟨-, hr | ⟨_, _, -, hw⟩⟩ := h2 <;> rw [h1] at * <;> cases ‹_›
  | some pc₁ =>
    cases opc₂ with
    | none => obtain ⟨-, hr | ⟨_, _, -, hw⟩⟩ := h1 <;> rw [h2] at * <;> cases ‹_›
    | some pc₂ =>
      congr 1
      obtain ⟨_, hr1 | ⟨h1', k1', hnx1, hw1⟩⟩ := h1 <;>
        obtain ⟨_, hr2 | ⟨h2', k2', hnx2, hw2⟩⟩ := h2
      · rw [hr1] at hr2; cases hr2; rfl
      · rw [hr1] at hw2; cases hw2
      · rw [hw1] at hr2; cases hr2
      · rw [hw1] at hw2; simp only [Option.some.injEq, Cursor.waiting.injEq] at hw2
        obtain ⟨rfl, -, rfl⟩ := hw2
        have hnx : k24Next numRanks v wp r pc₁ = k24Next numRanks v wp r pc₂ := hnx1.trans hnx2.symm
        cases pc₁ <;> cases pc₂
        all_goals simp only [k24Next] at hnx
        all_goals first
          | rfl
          | (simp only [Next.emitGroup.injEq, Emission.mk.injEq, Event.access.injEq, true_and, and_true] at hnx
             obtain ⟨⟨haddr, -⟩, -⟩ := hnx
             obtain ⟨rfl, -, rfl⟩ := ctrlAddr_inj haddr; rfl)
          | (simp only [Next.emitGroup.injEq, Emission.mk.injEq, Event.access.injEq, true_and, and_true] at hnx
             obtain ⟨haddr, -⟩ := hnx
             obtain ⟨rfl, -, rfl⟩ := ctrlAddr_inj haddr; rfl)
          | cases hnx

/-- Combined structural, frame, and ordering invariant for K24 (`withPeerProbe` = false or true). -/
def K24Inv (numRanks : Nat) (v : NotifyVariant) (wp : Bool) (σ₀ : DistState)
    (f : Config K24PC) : Prop :=
  (∀ a, notifyRank? numRanks a = none → f.pc a = none) ∧
  (∀ x ∈ f.trace, ∃ r : Fin numRanks, x.1 = notifyAgent r) ∧
  (∀ x ∈ f.trace,
    (∀ b, x.2.bump? = some b → b.counter.IsBarrier →
      b = ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩) ∧
    (∀ c cmp n m, x.2 = .wait c cmp n m →
      c = notifyBarrierCounter ∧ cmp = .ge ∧ m = v.barrierExitMode) ∧
    (∀ c m, x.2.releaseOf? = some (c, m) → ¬ c.IsBarrier → m = .plain) ∧
    (∀ b, x.2.bump? = some b → b.counter.IsBarrier)) ∧
  (∀ r : Fin numRanks, ∃ opc : Option K24PC,
    k24CursorPC numRanks v wp r (f.pc (notifyAgent r)) opc ∧
    barrierTraceOf (notifyAgent r) f.trace =
      expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r)
        (match opc with | some pc => k24BarStage pc | none => 2)) ∧
  -- Frame: every non-channel-control cell is untouched!
  (∀ p, ¬ IsChannelCtrlAddr numRanks p → f.mem.cell p = σ₀.cell p) ∧
  -- Zeroed channel control words
  (∀ r : Fin numRanks,
    (∀ s slot, k24CursorPC numRanks v wp r (f.pc (notifyAgent r)) (some (.zeroCtrl s slot)) →
      ∀ (s' : Fin numRanks) (slot' : Fin 4),
        s'.val < s ∨ (s'.val = s ∧ slot'.val < slot.val) →
        f.mem.cell (ctrlAddr s'.val r.val slot') = .of .nat 0) ∧
    (∀ pc, k24CursorPC numRanks v wp r (f.pc (notifyAgent r)) (some pc) →
      4 * numRanks ≤ k24Idx numRanks pc →
      ∀ (s' : Fin numRanks) (slot' : Fin 4), f.mem.cell (ctrlAddr s'.val r.val slot') = .of .nat 0) ∧
    (f.pc (notifyAgent r) = none →
      ∀ (s' : Fin numRanks) (slot' : Fin 4), f.mem.cell (ctrlAddr s'.val r.val slot') = .of .nat 0)) ∧
  -- Access classification + phase ordering in history
  (∀ i o, f.history[i]? = some o →
    (∀ k p m, o.access p k m →
      (∃ s d : Fin numRanks, ∃ slot : Fin 4, p = ctrlAddr s.val d.val slot ∧
        o.owner = notifyAgent d ∧ k = .store ∧ m = .plain) ∨
      (∃ s : Fin numRanks, p = startOff s.val ((s.val + 1) % numRanks) ∧
        o.owner = notifyAgent s ∧ k = .load ∧ m = .plain)) ∧
    (∀ s d : Fin numRanks, ∀ slot : Fin 4, o.access (ctrlAddr s.val d.val slot) .store .plain →
      ((f.history.take (i + 1)).filterMap Occurrence.event?).countP
        (fun ae => decide (ae.1 = notifyAgent d ∧
          ae.2.bump? = some ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)) = 0) ∧
    (∀ s : Fin numRanks, o.access (startOff s.val ((s.val + 1) % numRanks)) .load .plain →
      ∃ j < i, (f.history[j]? >>= Occurrence.event?) =
        some (notifyAgent s, .wait notifyBarrierCounter .ge (1 * numRanks) v.barrierExitMode)))

private theorem k24_countP_eq_arrivals (numRanks : Nat) (v : NotifyVariant) (wp : Bool)
    {f : Config K24PC} (hinv : K24Inv numRanks v wp σ₀ f) (r : Fin numRanks) :
    (f.history.filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = notifyAgent r ∧
        ae.2.bump? = some ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)) =
    Trace.arrivals f.trace (notifyAgent r) notifyBarrierCounter := by
  unfold Trace.arrivals Machine.trace
  apply List.countP_congr
  intro ae hae
  by_cases h1 : ae.1 = notifyAgent r
  · simp only [h1, true_and, decide_eq_true_eq]
    constructor
    · intro h; rw [h]; rfl
    · intro h
      obtain ⟨bm, hbm, hbc⟩ := Option.map_eq_some_iff.mp h
      rw [hbm, (hinv.2.2.1 ae hae).1 bm hbm (by rw [hbc]; trivial)]
  · simp [h1]

theorem k24Inv_of_run (numRanks : Nat) (v : NotifyVariant) (wp : Bool) (σ₀ : DistState)
    {sched : Schedule} {f : Config K24PC}
    (run : Run (k24Launch numRanks v wp) ((k24Launch numRanks v wp).initial σ₀) sched f) :
    K24Inv numRanks v wp σ₀ f := by
  have sl := k24_singleton numRanks v wp
  refine Run.induction_snoc (K24Inv numRanks v wp σ₀) ?_ ?_ run
  · refine ⟨fun a ha => by simp [Launch.initial, k24Launch, ha],
      fun _ hx => by simp [Launch.initial, Machine.trace] at hx,
      fun _ hx => by simp [Launch.initial, Machine.trace] at hx,
      fun r => ⟨some (.zeroCtrl 0 ⟨0, by decide⟩),
        ⟨Nat.zero_lt_of_lt r.isLt, Or.inl (by simp [Launch.initial, k24Launch])⟩,
        by simp [Launch.initial, Machine.trace, barrierTraceOf, expectedTwoRoundBar, k24BarStage]⟩,
      fun _ _ => rfl,
      fun r => by
        have h0 : k24CursorPC numRanks v wp r ((k24Launch numRanks v wp).initial σ₀ |>.pc (notifyAgent r))
            (some (.zeroCtrl 0 ⟨0, by decide⟩)) := ⟨Nat.zero_lt_of_lt r.isLt, Or.inl (by simp [Launch.initial, k24Launch])⟩
        exact ⟨(fun s slot hpc _ _ hlt => by
            have := Option.some.inj (k24_cursorPC_unique hpc h0); cases this; simp at hlt),
          (fun pc hpc hge => by
            have := Option.some.inj (k24_cursorPC_unique hpc h0); subst this; have := r.isLt; simp [k24Idx] at hge; omega),
          (fun hn => by simp [Launch.initial, k24Launch] at hn)⟩,
      fun _ _ hi => by simp [Launch.initial] at hi⟩
  · intro cs s u ch r₁ hinv mv
    have hp := sl.no_pending r₁
    obtain ⟨hnone, htr_rank, htr_bar, hcur, hframe, hctrl, hhist⟩ := hinv
    cases mv with
    | @segment a pc seg mem atPC hcode _ _ hsucc =>
      have hseg : seg = idleSegment a := by rw [hcode]; rfl
      subst hseg; simp [idleSegment] at hsucc; subst hsucc
      have htr_eq : ∀ pc', ({ s with
          history := s.history ++ [Occurrence.segment a ((idleSegment a).reads s.mem) ((idleSegment a).writes s.mem)],
          pc := pc' } : Config K24PC).trace = s.trace := fun _ => by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      have hpc_pres : ∀ (r : Fin numRanks) (pc' : K24PC),
          k24CursorPC numRanks v wp r
            (Function.update s.pc a (((k24Launch numRanks v wp).program a).next pc s.mem).cursor (notifyAgent r))
            (some pc') →
          k24CursorPC numRanks v wp r (s.pc (notifyAgent r)) (some pc') := by
        intro r pc' hpc'
        by_cases hra : notifyAgent r = a
        · rw [hra] at hpc' ⊢; simp only [Function.update_self] at hpc'
          have hr_eq : notifyRank? numRanks a = some r := by rw [← hra]; exact notifyRank?_notifyAgent r
          obtain ⟨opc_s, hpc_s, -⟩ := hcur r; rw [hra] at hpc_s
          cases opc_s with
          | none => rw [hpc_s] at atPC; cases atPC
          | some pc_s =>
            obtain ⟨hval_s, hr_s | ⟨_, _, -, hw_s⟩⟩ := hpc_s
            · rw [atPC] at hr_s; cases hr_s
              cases hnx : k24Next numRanks v wp r pc with
              | finish =>
                simp [k24Launch, hr_eq, hnx, Next.cursor] at hpc'
                obtain ⟨-, h1 | ⟨_, _, -, h2⟩⟩ := hpc' <;> cases ‹_›
              | emitGroup h0 t0 k0 =>
                have ht0 : t0 = [] := by
                  cases pc with
                  | done => simp [k24Next] at hnx
                  | _ => simp [k24Next] at hnx; exact hnx.2.1
                subst ht0
                have hcur0 : k24CursorPC numRanks v wp r (some (.waiting h0 [] k0)) (some pc) :=
                  ⟨hval_s, Or.inr ⟨h0, k0, hnx, rfl⟩⟩
                simp only [k24Launch, hr_eq, hnx, Next.cursor] at hpc'
                have heq := Option.some.inj (k24_cursorPC_unique hpc' hcur0)
                subst heq; exact ⟨hval_s, Or.inl atPC⟩
            · rw [atPC] at hw_s; cases hw_s
        · simp only [Function.update_of_ne hra] at hpc'; exact hpc'
      have hnone_pres : ∀ (r : Fin numRanks),
          Function.update s.pc a (((k24Launch numRanks v wp).program a).next pc s.mem).cursor (notifyAgent r) = none →
          s.pc (notifyAgent r) = none ∨ k24CursorPC numRanks v wp r (s.pc (notifyAgent r)) (some .done) := by
        intro r hn
        by_cases hra : notifyAgent r = a
        · rw [hra] at hn ⊢; simp only [Function.update_self] at hn
          have hr_eq : notifyRank? numRanks a = some r := by rw [← hra]; exact notifyRank?_notifyAgent r
          obtain ⟨opc_s, hpc_s, -⟩ := hcur r; rw [hra] at hpc_s
          cases opc_s with
          | none => exact Or.inl hpc_s
          | some pc_s =>
            obtain ⟨-, hr_s | ⟨_, _, -, hw_s⟩⟩ := hpc_s
            · rw [atPC] at hr_s; cases hr_s
              cases pc with
              | done => exact Or.inr ⟨trivial, Or.inl atPC⟩
              | _ => simp [k24Launch, hr_eq, k24Next, Next.cursor] at hn
            · rw [atPC] at hw_s; cases hw_s
        · simp only [Function.update_of_ne hra] at hn; exact Or.inl hn
      refine ⟨fun b hb => by
          by_cases hba : b = a
          · subst hba; rw [hnone b hb] at atPC; cases atPC
          · simp [Function.update_of_ne hba, hnone b hb],
        fun x hx => by rw [htr_eq] at hx; exact htr_rank x hx,
        fun x hx => by rw [htr_eq] at hx; exact htr_bar x hx,
        fun r => by
          rw [htr_eq]
          obtain ⟨opc, hpc_r, hbar_r⟩ := hcur r
          by_cases hra : notifyAgent r = a
          · rw [hra] at hpc_r hbar_r ⊢; simp only [Function.update_self]
            have hr_eq : notifyRank? numRanks a = some r := by rw [← hra]; exact notifyRank?_notifyAgent r
            cases opc with
            | none => rw [hpc_r] at atPC; cases atPC
            | some pc' =>
              obtain ⟨hval, hr_s | ⟨_, _, -, hw_s⟩⟩ := hpc_r
              · rw [atPC] at hr_s; cases hr_s
                cases hnx : k24Next numRanks v wp r pc with
                | finish =>
                  cases pc with
                  | done => exact ⟨none, by simp [k24CursorPC, k24Launch, hr_eq, hnx, Next.cursor], hbar_r⟩
                  | _ => simp [k24Next] at hnx
                | emitGroup h0 t0 k0 =>
                  have ht0 : t0 = [] := by
                    cases pc with
                    | done => simp [k24Next] at hnx
                    | _ => simp [k24Next] at hnx; exact hnx.2.1
                  subst ht0
                  exact ⟨some pc, ⟨hval, Or.inr ⟨h0, k0, hnx, by simp [k24Launch, hr_eq, hnx, Next.cursor]⟩⟩, hbar_r⟩
              · rw [atPC] at hw_s; cases hw_s
          · simp only [Function.update_of_ne hra]; exact ⟨opc, hpc_r, hbar_r⟩,
        hframe,
        fun r => ⟨fun s' slot hpc' => (hctrl r).1 s' slot (hpc_pres r _ hpc'),
          fun pc' hpc' hge => (hctrl r).2.1 pc' (hpc_pres r pc' hpc') hge,
          fun hn => by
            rcases hnone_pres r hn with hn' | hdone
            · exact (hctrl r).2.2 hn'
            · exact (hctrl r).2.1 .done hdone (by simp [k24Idx])⟩,
        fun i o hi => by
          by_cases hilt : i < s.history.length
          · rw [List.getElem?_append_left hilt] at hi
            have htake : (s.history ++ [Occurrence.segment a ((idleSegment a).reads s.mem) ((idleSegment a).writes s.mem)]).take (i + 1) = s.history.take (i + 1) :=
              List.take_append_of_le_length (by omega)
            obtain ⟨h1, h2, h3⟩ := hhist i o hi
            exact ⟨h1, (fun s' d' slot ha => by rw [htake]; exact h2 s' d' slot ha),
              (fun s' ha => by
                obtain ⟨j, hji, hj⟩ := h3 s' ha
                exact ⟨j, hji, by rw [List.getElem?_append_left (by omega)]; exact hj⟩)⟩
          · have hi_eq : i = s.history.length := by
              have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
            subst hi_eq; rw [List.getElem?_append_right (Nat.le_refl _)] at hi
            simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hi; subst hi
            exact ⟨(fun k _ m ha => by cases k <;> cases m <;> simp [Occurrence.access, idleSegment] at ha),
              (fun _ _ _ ha => by simp [Occurrence.access, idleSegment] at ha),
              (fun _ ha => by simp [Occurrence.access, idleSegment] at ha)⟩⟩
    | @fire a h t k final vals atPC _ hevs =>
      have hr_some : ∃ r : Fin numRanks, a = notifyAgent r := by
        cases hr : notifyRank? numRanks a with
        | none => rw [hnone a hr] at atPC; cases atPC
        | some r => exact ⟨r, (notifyRank?_eq_some_iff).mp hr⟩
      obtain ⟨r₀, rfl⟩ := hr_some
      obtain ⟨opc₀, hpc₀, hbar₀⟩ := hcur r₀
      cases opc₀ with
      | none => rw [hpc₀] at atPC; cases atPC
      | some pc₀ =>
        obtain ⟨hval₀, hready | ⟨h', k', hnx₀, hwait₀⟩⟩ := hpc₀
        · rw [atPC] at hready; cases hready
        · rw [atPC] at hwait₀
          simp only [Option.some.injEq, Cursor.waiting.injEq] at hwait₀
          obtain ⟨rfl, rfl, rfl⟩ := hwait₀
          cases hevs with
          | cons _ _ _ hfire hrest =>
            cases hrest
            have htr_u : ∀ (m' : DistState) (p' : List Outstanding) (pc' : Agent → Option (Cursor K24PC)),
                ({ mem := m', history := s.history ++ [Occurrence.issued (notifyAgent r₀) h],
                   pending := p', pc := pc' } : Config K24PC).trace = s.trace ++ [(h.actor, h.event)] :=
              fun _ _ _ => by simp [Machine.trace, List.filterMap_append, Occurrence.event?]
            have hnew_pc : ∀ (pc_next pc' : K24PC),
                k24CursorPC numRanks v wp r₀ (some (.ready pc_next)) (some pc') → pc' = pc_next := by
              intro pc_next pc' hc; obtain ⟨-, hr | ⟨_, _, -, hw⟩⟩ := hc
              · cases hr; rfl
              · cases hw
            have hhist_old : ∀ i o, i < s.history.length →
                (s.history ++ [Occurrence.issued (notifyAgent r₀) h])[i]? = some o →
                (∀ k p m, o.access p k m →
                  (∃ s' d' : Fin numRanks, ∃ slot : Fin 4, p = ctrlAddr s'.val d'.val slot ∧
                    o.owner = notifyAgent d' ∧ k = .store ∧ m = .plain) ∨
                  (∃ s' : Fin numRanks, p = startOff s'.val ((s'.val + 1) % numRanks) ∧
                    o.owner = notifyAgent s' ∧ k = .load ∧ m = .plain)) ∧
                (∀ s' d' : Fin numRanks, ∀ slot : Fin 4, o.access (ctrlAddr s'.val d'.val slot) .store .plain →
                  (((s.history ++ [Occurrence.issued (notifyAgent r₀) h]).take (i + 1)).filterMap Occurrence.event?).countP
                    (fun ae => decide (ae.1 = notifyAgent d' ∧
                      ae.2.bump? = some ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)) = 0) ∧
                (∀ s' : Fin numRanks, o.access (startOff s'.val ((s'.val + 1) % numRanks)) .load .plain →
                  ∃ j < i, ((s.history ++ [Occurrence.issued (notifyAgent r₀) h])[j]? >>= Occurrence.event?) =
                    some (notifyAgent s', .wait notifyBarrierCounter .ge (1 * numRanks) v.barrierExitMode)) := by
              intro i o hilt hi
              rw [List.getElem?_append_left hilt] at hi
              have htake : (s.history ++ [Occurrence.issued (notifyAgent r₀) h]).take (i + 1) = s.history.take (i + 1) :=
                List.take_append_of_le_length (by omega)
              obtain ⟨h1, h2, h3⟩ := hhist i o hi
              exact ⟨h1, (fun s' d' slot ha => by rw [htake]; exact h2 s' d' slot ha),
                (fun s' ha => by
                  obtain ⟨j, hji, hj⟩ := h3 s' ha
                  exact ⟨j, hji, by rw [List.getElem?_append_left (by omega)]; exact hj⟩)⟩
            cases pc₀ with
            | zeroCtrl s' slot =>
              simp only [k24PCValid] at hval₀
              simp only [k24Next, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, rfl⟩ := hnx₀
              cases hfire
              have hctrl_old := (hctrl r₀).1 s' slot ⟨hval₀, Or.inr ⟨_, _, rfl, atPC⟩⟩
              have harr0 : (s.history.filterMap Occurrence.event?).countP
                  (fun ae => decide (ae.1 = notifyAgent r₀ ∧
                    ae.2.bump? = some ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)) = 0 := by
                rw [k24_countP_eq_arrivals numRanks v wp ⟨hnone, htr_rank, htr_bar, hcur, hframe, hctrl, hhist⟩ r₀,
                  arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r₀) hbar₀]
                rfl
              have hctrl_up_to : ∀ (x : Fin numRanks) (slot' : Fin 4),
                  (x.val < s' ∨ (x.val = s' ∧ slot'.val ≤ slot.val)) →
                  (notifyCellWrites.put s.mem (ctrlAddr s' r₀.val slot) (.of .nat 0)).cell (ctrlAddr x.val r₀.val slot') =
                    .of .nat 0 := by
                intro x slot' hle
                by_cases heq : x.val = s' ∧ slot' = slot
                · obtain ⟨hx, hs⟩ := heq; rw [hx, hs]; simp [notifyCellWrites, Protocol.Examples.writes]
                · rw [show (notifyCellWrites.put s.mem (ctrlAddr s' r₀.val slot) (.of .nat 0)).cell (ctrlAddr x.val r₀.val slot') =
                      s.mem.cell (ctrlAddr x.val r₀.val slot') from
                    DistState.cell_putCell_ne _ (fun e => by obtain ⟨h1, -, h3⟩ := ctrlAddr_inj e; exact heq ⟨h1, h3⟩) _]
                  apply hctrl_old x slot'
                  rcases hle with hlt | ⟨hx, hsl⟩
                  · exact Or.inl hlt
                  · refine Or.inr ⟨hx, ?_⟩
                    have : slot'.val ≠ slot.val := fun e => heq ⟨hx, Fin.ext e⟩
                    omega
              refine ⟨fun b hb => by
                  have hne : b ≠ notifyAgent r₀ := fun e => by rw [e, notifyRank?_notifyAgent] at hb; cases hb
                  simp [Function.update_of_ne hne, hnone b hb],
                fun x hx => by
                  rw [htr_u, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl; exact htr_rank x hx; exact ⟨r₀, rfl⟩,
                fun x hx => by
                  rw [htr_u, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact htr_bar x hx
                  · exact ⟨(fun _ hb => by simp [Event.bump?] at hb), (fun _ _ _ _ hw => by cases hw),
                      (fun _ _ hr _ => by simp [Event.releaseOf?, AccessKind.writes] at hr; exact hr.2.symm),
                      (fun _ hb => by simp [Event.bump?] at hb)⟩,
                fun r => by
                  rw [htr_u, barrierTraceOf_snoc_nonbar ⟨fun _ hb => by simp [Event.bump?] at hb, fun _ _ _ _ hw => by cases hw⟩]
                  by_cases hr : r = r₀
                  · subst hr; simp only [Function.update_self]
                    by_cases hsl : slot.val + 1 < 4
                    · exact ⟨some (.zeroCtrl s' ⟨slot.val + 1, hsl⟩), ⟨hval₀, Or.inl (by simp [hsl])⟩, hbar₀⟩
                    · by_cases hs1 : s' + 1 < numRanks
                      · exact ⟨some (.zeroCtrl (s' + 1) ⟨0, by decide⟩), ⟨hs1, Or.inl (by simp [hsl, hs1])⟩, hbar₀⟩
                      · exact ⟨some .barrierArrive, ⟨trivial, Or.inl (by simp [hsl, hs1])⟩, hbar₀⟩
                  · simp only [Function.update_of_ne (fun e => hr (notifyAgent_injective e))]; exact hcur r,
                fun p hnp => by
                  have hne : p ≠ ctrlAddr s' r₀.val slot := fun e => hnp ⟨⟨s', hval₀⟩, r₀, slot, e⟩
                  exact (DistState.cell_putCell_ne _ hne _).trans (hframe p hnp),
                fun r => by
                  by_cases hr : r = r₀
                  · subst hr
                    refine ⟨fun s'' slot'' hpc' x slot' hlt => ?_, fun pc' hpc' hge x slot' => ?_, fun hn => by simp at hn⟩
                    · simp only [Function.update_self] at hpc'
                      have h := hnew_pc _ _ hpc'
                      by_cases hsl : slot.val + 1 < 4
                      · simp only [hsl, dite_true] at h; cases h
                        apply hctrl_up_to x slot'
                        rcases hlt with h1 | ⟨h1, h2⟩
                        · exact Or.inl h1
                        · exact Or.inr ⟨h1, by dsimp only at h2; omega⟩
                      · simp only [hsl, dite_false] at h
                        by_cases hs1 : s' + 1 < numRanks
                        · simp only [hs1, ite_true] at h; cases h
                          apply hctrl_up_to x slot'
                          rcases hlt with h1 | ⟨-, h2⟩
                          · by_cases hxs : x.val = s'
                            · exact Or.inr ⟨hxs, by omega⟩
                            · exact Or.inl (by omega)
                          · simp at h2
                        · simp only [hs1, ite_false] at h; cases h
                    · simp only [Function.update_self] at hpc'
                      have h := hnew_pc _ _ hpc'
                      by_cases hsl : slot.val + 1 < 4
                      · simp only [hsl, dite_true] at h; subst h; simp [k24Idx] at hge; omega
                      · simp only [hsl, dite_false] at h
                        by_cases hs1 : s' + 1 < numRanks
                        · simp only [hs1, ite_true] at h; subst h; simp [k24Idx] at hge; omega
                        · simp only [hs1, ite_false] at h; subst h
                          apply hctrl_up_to x slot'
                          by_cases hxs : x.val = s'
                          · exact Or.inr ⟨hxs, by omega⟩
                          · exact Or.inl (by omega)
                  · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                    have hcell_ne : ∀ a slot', (notifyCellWrites.put s.mem (ctrlAddr s' r₀.val slot) (.of .nat 0)).cell (ctrlAddr a r.val slot') =
                        s.mem.cell (ctrlAddr a r.val slot') :=
                      fun a slot' => DistState.cell_putCell_ne _ (fun e => hr (Fin.ext (ctrlAddr_inj e).2.1)) _
                    exact ⟨fun s'' slot'' hpc' x slot' hlt => by
                        simp only [Function.update_of_ne hne] at hpc'
                        exact (hcell_ne _ _).trans ((hctrl r).1 s'' slot'' hpc' x slot' hlt),
                      fun pc' hpc' hge x slot' => by
                        simp only [Function.update_of_ne hne] at hpc'
                        exact (hcell_ne _ _).trans ((hctrl r).2.1 pc' hpc' hge x slot'),
                      fun hn x slot' => by
                        simp only [Function.update_of_ne hne] at hn
                        exact (hcell_ne _ _).trans ((hctrl r).2.2 hn x slot')⟩,
                fun i o hi => by
                  by_cases hilt : i < s.history.length
                  · exact hhist_old i o hilt hi
                  · have hi_eq : i = s.history.length := by
                      have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
                    subst hi_eq; rw [List.getElem?_append_right (Nat.le_refl _)] at hi
                    simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hi; subst hi
                    refine ⟨fun k p m ha => by
                        simp [Occurrence.access, Event.accesses] at ha
                        obtain ⟨rfl, rfl, rfl⟩ := ha
                        exact Or.inl ⟨⟨s', hval₀⟩, r₀, slot, rfl, rfl, rfl, rfl⟩,
                      fun _ d' _ ha => by
                        simp [Occurrence.access, Event.accesses] at ha
                        have : d' = r₀ := Fin.ext (ctrlAddr_inj ha).2.1
                        subst this
                        rw [List.take_of_length_le (by simp), List.filterMap_append, List.countP_append]
                        simp [Occurrence.event?, Event.bump?] at harr0 ⊢
                        exact harr0,
                      fun _ ha => by simp [Occurrence.access, Event.accesses] at ha⟩⟩
            | barrierArrive =>
              simp only [k24Next, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, rfl⟩ := hnx₀
              cases hfire
              refine ⟨fun b hb => by
                  have hne : b ≠ notifyAgent r₀ := fun e => by rw [e, notifyRank?_notifyAgent] at hb; cases hb
                  simp [Function.update_of_ne hne, hnone b hb],
                fun x hx => by
                  rw [htr_u, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl; exact htr_rank x hx; exact ⟨r₀, rfl⟩,
                fun x hx => by
                  rw [htr_u, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact htr_bar x hx
                  · exact ⟨(fun b hb _ => by simp [Event.bump?] at hb; exact hb.symm),
                      (fun _ _ _ _ hw => by cases hw),
                      (fun c _ hr hnb => by simp [Event.releaseOf?] at hr; exact absurd (hr.1 ▸ (trivial : notifyBarrierCounter.IsBarrier)) hnb),
                      (fun b hb => by simp [Event.bump?] at hb; rw [← hb]; trivial)⟩,
                fun r => by
                  rw [htr_u]
                  by_cases hr : r = r₀
                  · subst hr
                    simp only [Function.update_self]
                    refine ⟨some .barrierWait, ⟨trivial, Or.inl rfl⟩, ?_⟩
                    simp only [notifyBarrierCounter]
                    rw [barrierTraceOf_snoc_bar_eq (Or.inl ⟨2, .add, 1, .atomic .sys .release, rfl⟩)]
                    change barrierTraceOf (notifyAgent r) s.trace ++ _ = _
                    rw [hbar₀]; rfl
                  · rw [barrierTraceOf_snoc_ne (fun e => hr (notifyAgent_injective e).symm)]
                    simp only [Function.update_of_ne (fun e => hr (notifyAgent_injective e))]; exact hcur r,
                hframe,
                fun r => by
                  by_cases hr : r = r₀
                  · subst hr
                    exact ⟨(fun _ _ hpc' => by simp only [Function.update_self] at hpc'; cases hnew_pc _ _ hpc'),
                      fun _ _ _ x slot' => (hctrl r).2.1 .barrierArrive ⟨trivial, Or.inr ⟨_, _, rfl, atPC⟩⟩ (by simp [k24Idx]) x slot',
                      fun hn => by simp at hn⟩
                  · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                    exact ⟨fun s' slot hpc' => by simp only [Function.update_of_ne hne] at hpc'; exact (hctrl r).1 s' slot hpc',
                      fun pc' hpc' hge => by simp only [Function.update_of_ne hne] at hpc'; exact (hctrl r).2.1 pc' hpc' hge,
                      fun hn => by simp only [Function.update_of_ne hne] at hn; exact (hctrl r).2.2 hn⟩,
                fun i o hi => by
                  by_cases hilt : i < s.history.length
                  · exact hhist_old i o hilt hi
                  · have hi_eq : i = s.history.length := by
                      have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
                    subst hi_eq; rw [List.getElem?_append_right (Nat.le_refl _)] at hi
                    simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hi; subst hi
                    exact ⟨fun _ _ _ ha => by simp [Occurrence.access, Event.accesses, Bump.accesses, notifyBarrierCounter] at ha,
                      fun _ _ _ ha => by simp [Occurrence.access, Event.accesses, Bump.accesses, notifyBarrierCounter] at ha,
                      fun _ ha => by simp [Occurrence.access, Event.accesses, Bump.accesses, notifyBarrierCounter] at ha⟩⟩
            | barrierWait =>
              simp only [k24Next, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, rfl⟩ := hnx₀
              cases hfire
              refine ⟨fun b hb => by
                  have hne : b ≠ notifyAgent r₀ := fun e => by rw [e, notifyRank?_notifyAgent] at hb; cases hb
                  simp [Function.update_of_ne hne, hnone b hb],
                fun x hx => by
                  rw [htr_u, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl; exact htr_rank x hx; exact ⟨r₀, rfl⟩,
                fun x hx => by
                  rw [htr_u, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact htr_bar x hx
                  · exact ⟨fun _ hb => by simp [Event.bump?] at hb,
                      fun _ _ _ _ hw => by cases hw; exact ⟨rfl, rfl, rfl⟩,
                      fun _ _ hr _ => by simp [Event.releaseOf?] at hr,
                      fun _ hb => by simp [Event.bump?] at hb⟩,
                fun r => by
                  rw [htr_u]
                  by_cases hr : r = r₀
                  · subst hr
                    simp only [Function.update_self]
                    refine ⟨some (if wp then .peerProbe else .done), ⟨by cases wp <;> trivial, Or.inl rfl⟩, ?_⟩
                    simp only [notifyBarrierCounter]
                    rw [barrierTraceOf_snoc_bar_eq (Or.inr ⟨2, .ge, 1 * numRanks, v.barrierExitMode, rfl⟩)]
                    change barrierTraceOf (notifyAgent r) s.trace ++ _ = _
                    rw [hbar₀]; cases wp <;> rfl
                  · rw [barrierTraceOf_snoc_ne (fun e => hr (notifyAgent_injective e).symm)]
                    simp only [Function.update_of_ne (fun e => hr (notifyAgent_injective e))]; exact hcur r,
                hframe,
                fun r => by
                  by_cases hr : r = r₀
                  · subst hr
                    exact ⟨(fun _ _ hpc' => by
                        simp only [Function.update_self] at hpc'
                        have h := hnew_pc _ _ hpc'; cases wp <;> cases h),
                      (fun _ _ _ x slot' => (hctrl r).2.1 .barrierWait ⟨trivial, Or.inr ⟨_, _, rfl, atPC⟩⟩ (by simp [k24Idx]) x slot'),
                      (fun hn => by simp at hn)⟩
                  · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                    exact ⟨fun s' slot hpc' => by simp only [Function.update_of_ne hne] at hpc'; exact (hctrl r).1 s' slot hpc',
                      fun pc' hpc' hge => by simp only [Function.update_of_ne hne] at hpc'; exact (hctrl r).2.1 pc' hpc' hge,
                      fun hn => by simp only [Function.update_of_ne hne] at hn; exact (hctrl r).2.2 hn⟩,
                fun i o hi => by
                  by_cases hilt : i < s.history.length
                  · exact hhist_old i o hilt hi
                  · have hi_eq : i = s.history.length := by
                      have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
                    subst hi_eq; rw [List.getElem?_append_right (Nat.le_refl _)] at hi
                    simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hi; subst hi
                    exact ⟨fun _ _ _ ha => by simp [Occurrence.access, Event.accesses, notifyBarrierCounter] at ha,
                      fun _ _ _ ha => by simp [Occurrence.access, Event.accesses, notifyBarrierCounter] at ha,
                      fun _ ha => by simp [Occurrence.access, Event.accesses, notifyBarrierCounter] at ha⟩⟩
            | peerProbe =>
              simp only [k24Next, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, rfl⟩ := hnx₀
              cases hfire
              have hwait_mem : (notifyAgent r₀, .wait notifyBarrierCounter .ge (1 * numRanks) v.barrierExitMode) ∈ s.trace := by
                change (notifyAgent r₀, .wait (.rendezvous 2) .ge (1 * numRanks) v.barrierExitMode) ∈ s.trace
                rw [← mem_barrierTraceOf_wait_iff, hbar₀]
                simp [expectedTwoRoundBar, k24BarStage, notifyBarrierCounter]
              refine ⟨fun b hb => by
                  have hne : b ≠ notifyAgent r₀ := fun e => by rw [e, notifyRank?_notifyAgent] at hb; cases hb
                  simp [Function.update_of_ne hne, hnone b hb],
                fun x hx => by
                  rw [htr_u, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl; exact htr_rank x hx; exact ⟨r₀, rfl⟩,
                fun x hx => by
                  rw [htr_u, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact htr_bar x hx
                  · exact ⟨(fun _ hb => by simp [Event.bump?] at hb), (fun _ _ _ _ hw => by cases hw),
                      (fun _ _ hr _ => by simp [Event.releaseOf?, AccessKind.writes] at hr),
                      (fun _ hb => by simp [Event.bump?] at hb)⟩,
                fun r => by
                  rw [htr_u, barrierTraceOf_snoc_nonbar ⟨fun _ hb => by simp [Event.bump?] at hb, fun _ _ _ _ hw => by cases hw⟩]
                  by_cases hr : r = r₀
                  · subst hr; simp only [Function.update_self]
                    exact ⟨some .done, ⟨trivial, Or.inl rfl⟩, hbar₀⟩
                  · simp only [Function.update_of_ne (fun e => hr (notifyAgent_injective e))]; exact hcur r,
                hframe,
                fun r => by
                  by_cases hr : r = r₀
                  · subst hr
                    exact ⟨(fun _ _ hpc' => by simp only [Function.update_self] at hpc'; cases hnew_pc _ _ hpc'),
                      fun _ _ _ x slot' => (hctrl r).2.1 .peerProbe ⟨trivial, Or.inr ⟨_, _, rfl, atPC⟩⟩ (by simp [k24Idx]) x slot',
                      fun hn => by simp at hn⟩
                  · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                    exact ⟨fun s' slot hpc' => by simp only [Function.update_of_ne hne] at hpc'; exact (hctrl r).1 s' slot hpc',
                      fun pc' hpc' hge => by simp only [Function.update_of_ne hne] at hpc'; exact (hctrl r).2.1 pc' hpc' hge,
                      fun hn => by simp only [Function.update_of_ne hne] at hn; exact (hctrl r).2.2 hn⟩,
                fun i o hi => by
                  by_cases hilt : i < s.history.length
                  · exact hhist_old i o hilt hi
                  · have hi_eq : i = s.history.length := by
                      have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
                    subst hi_eq; rw [List.getElem?_append_right (Nat.le_refl _)] at hi
                    simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hi; subst hi
                    refine ⟨fun k p m ha => by
                        simp [Occurrence.access, Event.accesses] at ha
                        obtain ⟨rfl, rfl, rfl⟩ := ha
                        exact Or.inr ⟨r₀, rfl, rfl, rfl, rfl⟩,
                      fun _ _ _ ha => by simp [Occurrence.access, Event.accesses] at ha,
                      fun s' ha => by
                        simp [Occurrence.access, Event.accesses] at ha
                        have : s' = r₀ := Fin.ext (ctrlAddr_inj (slot₁ := ⟨0, by decide⟩) (slot₂ := ⟨0, by decide⟩) ha).1
                        subst this
                        obtain ⟨j, hj_lt, hj_ev⟩ := exists_history_idx_of_trace_mem hwait_mem
                        exact ⟨j, hj_lt, by rw [List.getElem?_append_left hj_lt]; exact hj_ev⟩⟩⟩
            | done => simp [k24Next] at hnx₀
    | deliver hout _ _ _ _ _ _ => rw [hp] at hout; simp at hout

/-- `SoundLaunch` holds unconditionally for K24 (`withPeerProbe` = false or true) for ALL
`numRanks` and ALL `v : NotifyVariant`. -/
theorem k24_soundLaunch (numRanks : Nat) (v : NotifyVariant) (wp : Bool) :
    SoundLaunch (k24Launch numRanks v wp) := by
  refine (k24_singleton numRanks v wp).soundLaunch_of_rosters ?_
  intro σ sched f run
  have hinv := k24Inv_of_run numRanks v wp σ run
  apply RosterDiscipline.of_actors
  intro a
  cases hr : notifyRank? numRanks a with
  | none =>
    apply RosterDiscipline.of_quiet
    intro x hx
    have hmem := (List.mem_filter.mp hx).1
    have heq : x.1 = a := of_decide_eq_true (List.mem_filter.mp hx).2
    obtain ⟨r, hr'⟩ := hinv.2.1 x hmem
    rw [heq] at hr'; rw [hr', notifyRank?_notifyAgent] at hr; cases hr
  | some r =>
    have ha := (notifyRank?_eq_some_iff).mp hr
    subst ha
    obtain ⟨opc, -, hbar⟩ := hinv.2.2.2.1 r
    have hbar_filt : barrierTraceOf (notifyAgent r) (f.trace.filter fun y => decide (y.1 = notifyAgent r)) =
        barrierTraceOf (notifyAgent r) f.trace := by
      unfold barrierTraceOf; rw [List.filter_filter]
      apply List.filter_congr; intro x _; by_cases h : x.1 = notifyAgent r <;> simp [h]
    have hst : (match opc with | some pc => k24BarStage pc | none => 2) ≤ 4 := by
      cases opc with
      | none => decide
      | some pc => cases pc <;> simp [k24BarStage]
    exact rosterDiscipline_of_expectedTwoRoundBar
      (by simp [k24Launch]) rfl (mem_notifyRoster r)
      (fun x hx => of_decide_eq_true (List.mem_filter.mp hx).2)
      (fun x hx => ⟨(hinv.2.2.1 x (List.mem_filter.mp hx).1).1,
        fun c cmp n m hw _ => (hinv.2.2.1 x (List.mem_filter.mp hx).1).2.1 c cmp n m hw⟩)
      (hbar_filt.trans hbar) hst

theorem repairedK24_soundLaunch (numRanks : Nat) (v : NotifyVariant) :
    SoundLaunch (repairedK24Launch numRanks v) := k24_soundLaunch numRanks v Bool.false

/-- `DRF` for repaired K24 (both exact `withPeerProbe = false` and peer-probe `true`):
repaired `T.barrier_blocks` (`DD:208`) orders every rank's zeroing stores before any
post-barrier peer read. -/
theorem k24_drf (numRanks : Nat) (wp : Bool) (σ : DistState) :
    DRF (k24Launch numRanks repairedNotifyVariant wp) σ := by
  intro sched f run
  have sl := k24_singleton numRanks repairedNotifyVariant wp
  have hsound := k24_soundLaunch numRanks repairedNotifyVariant wp
  have hinv := k24Inv_of_run numRanks repairedNotifyVariant wp σ run
  obtain ⟨-, -, hrun_hist, -⟩ := sl.run_invariants run
  have hnoComp := sl.no_complete run (k24_noCompEmit numRanks repairedNotifyVariant wp)
  rintro ⟨i, j, x, y, p, k, k', m, m', hij, hx, hy, haccx, haccy, -, -, hnohb⟩
  apply hnohb
  have hx_mem : x ∈ f.history := List.mem_of_getElem? hx
  have hy_mem : y ∈ f.history := List.mem_of_getElem? hy
  by_cases hown : x.owner = y.owner
  · exact hb_of_program_order hx hy hij (hrun_hist x hx_mem).1 (hown ▸ (hrun_hist y hy_mem).1)
  · have hax := (hinv.2.2.2.2.2.2 i x hx).1 k p m haccx
    have hay := (hinv.2.2.2.2.2.2 j y hy).1 k' p m' haccy
    have hhelper : ∀ (idx_st idx_ld : Nat) (o_st o_ld : Occurrence) (s d : Fin numRanks),
        f.history[idx_st]? = some o_st → f.history[idx_ld]? = some o_ld →
        o_st.owner = notifyAgent d → o_ld.owner = notifyAgent s →
        d.val = (s.val + 1) % numRanks →
        o_st.access (startOff s.val d.val) .store .plain →
        o_ld.access (startOff s.val d.val) .load .plain →
        HB (k24Launch numRanks repairedNotifyVariant wp) f.history (startOff s.val d.val) idx_st idx_ld := by
      intro idx_st idx_ld o_st o_ld s d hst hld host hold hd_eq hast hald
      have hcnt0 := (hinv.2.2.2.2.2.2 idx_st o_st hst).2.1 s d ⟨0, by decide⟩ hast
      obtain ⟨j_w, hj_lt, hj_ev⟩ := (hinv.2.2.2.2.2.2 idx_ld o_ld hld).2.2 s (hd_eq ▸ hald)
      obtain ⟨yw, hyw, heyw⟩ := Option.bind_eq_some_iff.mp hj_ev
      have hwait_mem : (notifyAgent s, .wait notifyBarrierCounter .ge (1 * numRanks) (.atomic .sys .acquire)) ∈ f.trace :=
        List.mem_filterMap.mpr ⟨yw, List.mem_of_getElem? hyw, heyw⟩
      obtain ⟨pre, post, hsplit⟩ := List.append_of_mem hwait_mem
      have hdisc := hsound.rosters σ sched f run pre _ post hsplit notifyBarrierCounter trivial
      have hwd := hdisc.2 .ge (1 * numRanks) (.atomic .sys .acquire) (notifyRoster numRanks) rfl
        (by simp [k24Launch])
      have hks : Trace.arrivals pre (notifyAgent s) notifyBarrierCounter = 1 := by
        have h := hwd.2.2.2; rw [notifyRoster_length] at h; exact Nat.eq_of_mul_eq_mul_right (Nat.zero_lt_of_lt s.isLt) h.symm
      have hnl := hsound.no_lag run (c := notifyBarrierCounter) trivial (by simp [k24Launch])
        pre (notifyAgent s) .ge (1 * numRanks) (.atomic .sys .acquire) post hsplit (notifyAgent d) (mem_notifyRoster d)
      rw [hks] at hnl
      have hd_arr : 1 ≤ Trace.arrivals f.trace (notifyAgent d) notifyBarrierCounter := by
        have hmono : Trace.arrivals pre (notifyAgent d) notifyBarrierCounter ≤
            Trace.arrivals f.trace (notifyAgent d) notifyBarrierCounter := by
          rw [hsplit]; exact (List.prefix_append pre _).sublist.countP_le
        omega
      rw [← k24_countP_eq_arrivals numRanks repairedNotifyVariant wp hinv d] at hd_arr
      obtain ⟨i_arr, _, hi_ev, hi_cnt⟩ :=
        exists_kth_bump_idx_of_noDel (fun o ho => (hrun_hist o ho).2.1) hnoComp (by decide) hd_arr
      obtain ⟨xa, hxa, hexa⟩ := Option.bind_eq_some_iff.mp hi_ev
      have hre := roundEdge_of_barrier hsound run (id := 2) (k := 1) (i := i_arr) (j := j_w)
        (a := notifyAgent d) (b := notifyAgent s) (m := .atomic .sys .release) (m' := .atomic .sys .acquire)
        (members := notifyRoster numRanks) (p := startOff s.val d.val)
        (by simp [k24Launch, notifyBarrierCounter]) (notifyRoster_nodup numRanks)
        (mem_notifyRoster d) (mem_notifyRoster s) rfl (by decide) hi_ev
        (by rw [notifyRoster_length]; exact hj_ev)
        (fun o ho ae hae bm hbm hbc => by
          have hmem_tr : ae ∈ f.trace := List.mem_filterMap.mpr ⟨o, ho, hae⟩
          obtain ⟨r, hr⟩ := hinv.2.1 ae hmem_tr
          have hbm_eq := (hinv.2.2.1 ae hmem_tr).1 bm hbm (by rw [hbc]; trivial)
          have hae_ev : ae.2 = .bump ⟨.rendezvous 2, .add, 1, .atomic .sys .release⟩ := by
            cases hev : ae.2 with
            | bump bm' => simp [hev, Event.bump?] at hbm; rw [hbm, hbm_eq]; rfl
            | complete tr => exact absurd (by rw [hae]; congr 1; exact Prod.ext rfl hev) (hnoComp o ho ae.1 tr)
            | _ => simp [hev, Event.bump?] at hbm
          exact ⟨hr ▸ mem_notifyRoster r, hae_ev⟩)
        hi_cnt (by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers])
      have hst_lt_arr : idx_st < i_arr := by
        by_contra hge
        have hpre : f.history.take (i_arr + 1) <+: f.history.take (idx_st + 1) := by
          refine ⟨(f.history.take (idx_st + 1)).drop (i_arr + 1), ?_⟩
          have ht : f.history.take (i_arr + 1) = (f.history.take (idx_st + 1)).take (i_arr + 1) := by
            rw [List.take_take, Nat.min_eq_left (by omega)]
          rw [ht]; exact List.take_append_drop _ _
        have hmono :
            ((f.history.take (i_arr + 1)).filterMap Occurrence.event?).countP
              (fun ae => decide (ae.1 = notifyAgent d ∧
                ae.2.bump? = some ⟨.rendezvous 2, .add, 1, .atomic .sys .release⟩)) ≤
            ((f.history.take (idx_st + 1)).filterMap Occurrence.event?).countP
              (fun ae => decide (ae.1 = notifyAgent d ∧
                ae.2.bump? = some ⟨.rendezvous 2, .add, 1, .atomic .sys .release⟩)) :=
          (hpre.sublist.filterMap Occurrence.event?).countP_le
        have hbad : 1 ≤ 0 := by rw [← hi_cnt, ← hcnt0]; exact hmono
        exact absurd hbad (by decide)
      have hxa_own : xa.owner = notifyAgent d := by
        cases xa with
        | segment => simp [Occurrence.event?] at hexa
        | issued _ em => simp [Occurrence.event?] at hexa; exact hexa.1
        | delivered a t st => exact absurd rfl ((hrun_hist _ (List.mem_of_getElem? hxa)).2.1 a t st)
      have hyw_own : yw.owner = notifyAgent s := by
        cases yw with
        | segment => simp [Occurrence.event?] at heyw
        | issued _ em => simp [Occurrence.event?] at heyw; exact heyw.1
        | delivered a t st => exact absurd rfl ((hrun_hist _ (List.mem_of_getElem? hyw)).2.1 a t st)
      have hpo1 : HB (k24Launch numRanks repairedNotifyVariant wp) f.history (startOff s.val d.val) idx_st i_arr :=
        hb_of_program_order hst hxa hst_lt_arr
          (host ▸ (hrun_hist o_st (List.mem_of_getElem? hst)).1)
          (hxa_own ▸ (hrun_hist xa (List.mem_of_getElem? hxa)).1)
      have hpo2 : HB (k24Launch numRanks repairedNotifyVariant wp) f.history (startOff s.val d.val) j_w idx_ld :=
        hb_of_program_order hyw hld hj_lt
          (hyw_own ▸ (hrun_hist yw (List.mem_of_getElem? hyw)).1)
          (hold ▸ (hrun_hist o_ld (List.mem_of_getElem? hld)).1)
      exact (hpo1.trans hre.2.2).trans hpo2
    rcases hax with ⟨s₁, d₁, slot₁, rfl, hxown, rfl, rfl⟩ | ⟨s₁, rfl, hxown, rfl, rfl⟩
    · rcases hay with ⟨_, d₂, _, hp_eq, hyown, -, -⟩ | ⟨s₂, hp_eq, hyown, rfl, rfl⟩
      · obtain ⟨-, hd, -⟩ := ctrlAddr_inj hp_eq
        exact absurd (hxown.trans (congrArg notifyAgent (Fin.ext hd) |>.trans hyown.symm)) hown
      · obtain ⟨hs, hd, hslot⟩ := ctrlAddr_inj (slot₂ := ⟨0, by decide⟩) hp_eq
        subst hslot; have : s₁ = s₂ := Fin.ext hs; subst this
        exact hhelper i j x y s₁ d₁ hx hy hxown hyown hd haccx (hd ▸ haccy)
    · rcases hay with ⟨s₂, d₂, slot₂, hp_eq, hyown, rfl, rfl⟩ | ⟨s₂, hp_eq, hyown, -, -⟩
      · obtain ⟨hs, hd, hslot⟩ := ctrlAddr_inj (slot₁ := ⟨0, by decide⟩) hp_eq
        subst hslot; have : s₁ = s₂ := Fin.ext hs; subst this
        have hba := hhelper j i y x s₁ d₂ hy hx hyown hxown hd.symm (hd.symm ▸ haccy) (hd.symm ▸ haccx)
        exact absurd hba.lt (by omega)
      · obtain ⟨hs, -, -⟩ := ctrlAddr_inj (slot₁ := ⟨0, by decide⟩) (slot₂ := ⟨0, by decide⟩) hp_eq
        exact absurd (hxown.trans (congrArg notifyAgent (Fin.ext hs) |>.trans hyown.symm)) hown

theorem repairedK24_drf (numRanks : Nat) (σ : DistState) :
    DRF (repairedK24Launch numRanks repairedNotifyVariant) σ := k24_drf numRanks Bool.false σ

theorem repairedK24PeerProbe_drf (numRanks : Nat) (σ : DistState) :
    DRF (k24PeerProbeLaunch numRanks repairedNotifyVariant) σ := k24_drf numRanks Bool.true σ

theorem k24_noFault (numRanks : Nat) (v : NotifyVariant) (wp : Bool) (hsym : v.symmetric = Bool.true)
    (σ : DistState) {sched : Schedule} {f : Config K24PC}
    (run : Run (k24Launch numRanks v wp) ((k24Launch numRanks v wp).initial σ) sched f) :
    ¬ Fault (k24Launch numRanks v wp) f := by
  have sl := k24_singleton numRanks v wp
  have hinv := k24Inv_of_run numRanks v wp σ run
  refine sl.noFault_of_waiting run fun a h k hat => ?_
  cases hr : notifyRank? numRanks a with
  | none => rw [hinv.1 a hr] at hat; cases hat
  | some r =>
    have ha := (notifyRank?_eq_some_iff).mp hr; subst ha
    obtain ⟨opc, hpc, -⟩ := hinv.2.2.2.1 r
    cases opc with
    | none => rw [hpc] at hat; cases hat
    | some pc =>
      obtain ⟨-, h1 | ⟨h', k', hnx, h2⟩⟩ := hpc
      · rw [hat] at h1; cases h1
      · rw [hat] at h2; cases h2
        cases pc with
        | zeroCtrl s' slot =>
          simp only [k24Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
          exact ⟨fun _ p _ hm => by
              simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm
              rw [AccessibleAt, ctrlAddr_space]; exact ⟨trivial, Or.inr hsym⟩,
            Or.inr (Or.inl ⟨_, .plain, _, rfl, rfl⟩)⟩
        | barrierArrive =>
          simp only [k24Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
          exact ⟨fun _ _ _ hm => by simp [Event.accesses, Bump.accesses, notifyBarrierCounter] at hm,
            Or.inr (Or.inr (Or.inl ⟨2, .add, 1, .atomic .sys .release, rfl, rfl⟩))⟩
        | barrierWait =>
          simp only [k24Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
          exact ⟨fun _ _ _ hm => by simp [Event.accesses, notifyBarrierCounter] at hm,
            Or.inr (Or.inr (Or.inr ⟨2, .ge, _, v.barrierExitMode, rfl, rfl⟩))⟩
        | peerProbe =>
          simp only [k24Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
          exact ⟨fun _ p _ hm => by
              simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm
              exact ⟨trivial, Or.inr hsym⟩,
            Or.inl ⟨_, .plain, rfl, rfl⟩⟩
        | done => simp [k24Next] at hnx

private def k24RemOne (numRanks : Nat) (c : Option (Cursor K24PC)) (opc : Option K24PC) : Nat :=
  let maxIdx := 4 * numRanks + 3
  match opc, c with
  | none, _ => 0
  | some pc, some (.ready _) => 2 * (maxIdx - k24Idx numRanks pc) + 2
  | some pc, some (.waiting _ _ _) => 2 * (maxIdx - k24Idx numRanks pc) + 1
  | some _, none => 0

private theorem k24_idx_le_max (numRanks : Nat) {pc : K24PC} (hval : k24PCValid numRanks pc) :
    k24Idx numRanks pc ≤ 4 * numRanks + 3 := by
  cases pc <;> simp [k24PCValid] at hval <;> simp [k24Idx] <;> omega

theorem k24_canCompleteFromEveryPrefix (numRanks : Nat) (v : NotifyVariant) (wp : Bool)
    (hsym : v.symmetric = Bool.true) (σ : DistState) :
    CanCompleteFromEveryPrefix (k24Launch numRanks v wp) σ := by
  classical
  let l := k24Launch numRanks v wp
  have sl := k24_singleton numRanks v wp
  intro sched f run
  let pcOf (s : Config K24PC) (r : Fin numRanks) : Option K24PC :=
    if h : ∃ opc, k24CursorPC numRanks v wp r (s.pc (notifyAgent r)) opc then h.choose else none
  let meas (s : Config K24PC) : Nat :=
    ∑ r : Fin numRanks, k24RemOne numRanks (s.pc (notifyAgent r)) (pcOf s r)
  have hpcOf_spec : ∀ s (r : Fin numRanks), K24Inv numRanks v wp σ s →
      k24CursorPC numRanks v wp r (s.pc (notifyAgent r)) (pcOf s r) := by
    intro s r hi
    have hex : ∃ opc, k24CursorPC numRanks v wp r (s.pc (notifyAgent r)) opc := by
      obtain ⟨opc, hpc, -⟩ := hi.2.2.2.1 r; exact ⟨opc, hpc⟩
    simp only [pcOf, hex, dite_true]; exact hex.choose_spec
  suffices hgo : ∀ m cs s, Run l (l.initial σ) cs s → meas s = m → ∃ rest g, Run l s rest g ∧ Complete g by
    exact hgo (meas f) sched f run rfl
  intro m
  induction m using Nat.strong_induction_on with
  | _ m ih =>
    intro cs s rs hm
    have hinv := k24Inv_of_run numRanks v wp σ rs
    have hp := sl.no_pending rs
    by_cases hdone : ∀ r : Fin numRanks, s.pc (notifyAgent r) = none
    · refine ⟨[], s, .nil s, ⟨fun a => ?_, by simp [hp]⟩⟩
      cases hr : notifyRank? numRanks a with
      | none => exact hinv.1 a hr
      | some r => rw [(notifyRank?_eq_some_iff).mp hr]; exact hdone r
    · push Not at hdone
      let active : Finset (Fin numRanks) := Finset.univ.filter fun r => s.pc (notifyAgent r) ≠ none
      have hact_ne : active.Nonempty := by
        obtain ⟨r, hr⟩ := hdone; exact ⟨r, Finset.mem_filter.mpr ⟨Finset.mem_univ r, hr⟩⟩
      let rankIdx (r : Fin numRanks) : Nat :=
        match pcOf s r with | some pc => k24Idx numRanks pc | none => 4 * numRanks + 4
      obtain ⟨r₀, hr₀_mem, hr₀_min⟩ := active.exists_min_image rankIdx hact_ne
      have hr₀_act : s.pc (notifyAgent r₀) ≠ none := (Finset.mem_filter.mp hr₀_mem).2
      have hpc₀ := hpcOf_spec s r₀ hinv
      cases hopt₀ : pcOf s r₀ with
      | none => rw [hopt₀] at hpc₀; exact absurd hpc₀ hr₀_act
      | some pc₀ =>
        rw [hopt₀] at hpc₀
        obtain ⟨hval₀, hready₀ | ⟨h₀, k₀, hnx₀, hwait₀⟩⟩ := hpc₀
        · let s' := { s with
            history := s.history ++ [Occurrence.segment (notifyAgent r₀) ∅ ∅],
            pc := Function.update s.pc (notifyAgent r₀) (((l.program (notifyAgent r₀)).next pc₀ s.mem).cursor) }
          have hmv : step l s (.agent (notifyAgent r₀)) s' := sl.step_segment rs hready₀
          have rs' := Run.trans rs (.cons hmv (.nil s'))
          have hinv' := k24Inv_of_run numRanks v wp σ rs'
          have hlt_meas : meas s' < m := by
            rw [← hm]
            have hdec : k24RemOne numRanks (s'.pc (notifyAgent r₀)) (pcOf s' r₀) <
                k24RemOne numRanks (s.pc (notifyAgent r₀)) (pcOf s r₀) := by
              have hpc' := hpcOf_spec s' r₀ hinv'
              have hcur_s' : s'.pc (notifyAgent r₀) = (k24Next numRanks v wp r₀ pc₀).cursor := by
                simp [s', l, k24Launch]
              cases hnx' : k24Next numRanks v wp r₀ pc₀ with
              | finish =>
                cases pc₀ with
                | done =>
                  have hn' : s'.pc (notifyAgent r₀) = none := by rw [hcur_s', hnx']; rfl
                  have hopt' : pcOf s' r₀ = none := k24_cursorPC_unique hpc' hn'
                  simp [k24RemOne, hopt₀, hready₀, hopt', hn']
                | _ => simp [k24Next] at hnx'
              | emitGroup h1 t1 k1 =>
                have ht1 : t1 = [] := by
                  cases pc₀ with
                  | done => simp [k24Next] at hnx'
                  | _ => simp [k24Next] at hnx'; exact hnx'.2.1
                subst ht1
                have hw' : s'.pc (notifyAgent r₀) = some (.waiting h1 [] k1) := by rw [hcur_s', hnx']; rfl
                have hopt' : pcOf s' r₀ = some pc₀ := k24_cursorPC_unique hpc' ⟨hval₀, Or.inr ⟨h1, k1, hnx', hw'⟩⟩
                simp [k24RemOne, hopt₀, hready₀, hopt', hw']
            apply Finset.sum_lt_sum
            · intro r _
              by_cases hr : r = r₀
              · subst hr; omega
              · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                have hpc_eq : s'.pc (notifyAgent r) = s.pc (notifyAgent r) := by simp [s', Function.update_of_ne hne]
                have hopt_eq : pcOf s' r = pcOf s r :=
                  k24_cursorPC_unique (hpc_eq ▸ hpcOf_spec s' r hinv') (hpcOf_spec s r hinv)
                rw [hpc_eq, hopt_eq]
            · exact ⟨r₀, Finset.mem_univ r₀, hdec⟩
          obtain ⟨rest, g, rrest, hcomp⟩ := ih (meas s') hlt_meas _ s' rs' rfl
          exact ⟨.agent (notifyAgent r₀) :: rest, g, .cons hmv rrest, hcomp⟩
        · have hacc₀ : h₀.event.AccessibleBy l.symm h₀.actor := by
            cases pc₀ with
            | zeroCtrl _ _ =>
              simp only [k24Next, Next.emitGroup.injEq] at hnx₀; obtain ⟨rfl, -, -⟩ := hnx₀
              intro _ p _ hm; simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm
              rw [AccessibleAt, ctrlAddr_space]; exact ⟨trivial, Or.inr hsym⟩
            | barrierArrive =>
              simp only [k24Next, Next.emitGroup.injEq] at hnx₀; obtain ⟨rfl, -, -⟩ := hnx₀
              intro _ _ _ hm; simp [Event.accesses, Bump.accesses, notifyBarrierCounter] at hm
            | barrierWait =>
              simp only [k24Next, Next.emitGroup.injEq] at hnx₀; obtain ⟨rfl, -, -⟩ := hnx₀
              intro _ _ _ hm; simp [Event.accesses, notifyBarrierCounter] at hm
            | peerProbe =>
              simp only [k24Next, Next.emitGroup.injEq] at hnx₀; obtain ⟨rfl, -, -⟩ := hnx₀
              intro _ p _ hm; simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm
              exact ⟨trivial, Or.inr hsym⟩
            | done => simp [k24Next] at hnx₀
          have hex_fire : ∃ mem val, Fire l s.toMachine h₀ mem s.pending val ∧
              k24Idx numRanks pc₀ < k24Idx numRanks (k₀ [val]) := by
            cases pc₀ with
            | zeroCtrl s' slot =>
              simp only [k24PCValid] at hval₀; simp only [k24Next, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, rfl⟩ := hnx₀
              refine ⟨_, _, Fire.store _ _ _ _, ?_⟩
              by_cases hsl : slot.val + 1 < 4
              · simp [hsl, k24Idx]
              · by_cases hs1 : s' + 1 < numRanks <;> simp [hsl, hs1, k24Idx] <;> omega
            | barrierArrive =>
              simp only [k24Next, Next.emitGroup.injEq] at hnx₀; obtain ⟨rfl, -, rfl⟩ := hnx₀
              exact ⟨_, _, Fire.bump _ _ (Counter.value l.initialCount s.trace notifyBarrierCounter) (fun _ => rfl),
                by simp [k24Idx]⟩
            | barrierWait =>
              simp only [k24Next, Next.emitGroup.injEq] at hnx₀; obtain ⟨rfl, -, rfl⟩ := hnx₀
              have hsum := counterValue_eq_sum_arrivals (init := l.initialCount)
                (c := notifyBarrierCounter) (members := notifyRoster numRanks) (notifyRoster_nodup numRanks)
                (tr := s.trace) (fun x hx b hb hc => by
                  obtain ⟨r, hr⟩ := hinv.2.1 x hx
                  have hb_eq := (hinv.2.2.1 x hx).1 b hb (hc ▸ trivial)
                  exact ⟨hr ▸ mem_notifyRoster r, by rw [hb_eq], by rw [hb_eq]⟩)
              have hge : 1 * numRanks ≤ Counter.value l.initialCount s.trace notifyBarrierCounter := by
                rw [hsum, show l.initialCount notifyBarrierCounter = 0 from rfl, Nat.zero_add]
                have h1 := sum_ge_mul_length (members := notifyRoster numRanks)
                  (f := fun z => Trace.arrivals s.trace z notifyBarrierCounter) (k := 1)
                  (fun z hz => by
                    obtain ⟨r, rfl⟩ := of_mem_notifyRoster hz
                    obtain ⟨opc_r, hpc_r, hbar_r⟩ := hinv.2.2.2.1 r
                    dsimp only
                    rw [arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hbar_r]
                    cases opc_r with
                    | none => simp
                    | some pc_r =>
                      have hact_r : r ∈ active := Finset.mem_filter.mpr ⟨Finset.mem_univ r, by
                        rcases hpc_r.2 with h1 | ⟨_, _, -, h2⟩
                        · simp [h1]
                        · simp [h2]⟩
                      have hle := hr₀_min r hact_r
                      have hopt_r := k24_cursorPC_unique (hpcOf_spec s r hinv) hpc_r
                      simp only [rankIdx, hopt₀, hopt_r] at hle
                      have hvr := hpc_r.1
                      match pc_r with
                      | .zeroCtrl _ _ => simp only [k24PCValid] at hvr; simp [k24Idx] at hle; omega
                      | .barrierArrive => simp [k24Idx] at hle
                      | .barrierWait | .peerProbe | .done => simp [k24BarStage])
                rw [notifyRoster_length] at h1; exact h1
              refine ⟨_, _, Fire.wait _ notifyBarrierCounter .ge (1 * numRanks) v.barrierExitMode _ rfl hge, ?_⟩
              cases wp <;> simp [k24Idx]
            | peerProbe =>
              simp only [k24Next, Next.emitGroup.injEq] at hnx₀; obtain ⟨rfl, -, rfl⟩ := hnx₀
              exact ⟨_, _, Fire.load _ _ _, by simp [k24Idx]⟩
            | done => simp [k24Next] at hnx₀
          obtain ⟨mem', val', hfire, hidx_lt⟩ := hex_fire
          let s' : Config K24PC :=
            { mem := mem', history := s.history ++ [.issued (notifyAgent r₀) h₀], pending := s.pending,
              pc := Function.update s.pc (notifyAgent r₀) (some (.ready (k₀ [val']))) }
          have hmv : step l s (.agent (notifyAgent r₀)) s' := sl.step_fire_singleton rs hwait₀ hacc₀ hfire
          have rs' := Run.trans rs (.cons hmv (.nil s'))
          have hinv' := k24Inv_of_run numRanks v wp σ rs'
          have hlt_meas : meas s' < m := by
            rw [← hm]
            have hdec : k24RemOne numRanks (s'.pc (notifyAgent r₀)) (pcOf s' r₀) <
                k24RemOne numRanks (s.pc (notifyAgent r₀)) (pcOf s r₀) := by
              have hpc' := hpcOf_spec s' r₀ hinv'
              have hs'_pc : s'.pc (notifyAgent r₀) = some (.ready (k₀ [val'])) := by simp [s']
              have hopt' : pcOf s' r₀ = some (k₀ [val']) := by
                cases hq : pcOf s' r₀ with
                | none => rw [hq] at hpc'; rw [hs'_pc] at hpc'; cases hpc'
                | some pc' =>
                  rw [hq] at hpc'; obtain ⟨-, h1 | ⟨_, _, -, h2⟩⟩ := hpc'
                  · rw [hs'_pc] at h1; cases h1; rfl
                  · rw [hs'_pc] at h2; cases h2
              have hmax0 := k24_idx_le_max numRanks hval₀
              have hmax' := k24_idx_le_max numRanks (by rw [hopt'] at hpc'; exact hpc'.1)
              simp only [k24RemOne, hopt₀, hwait₀, hopt', hs'_pc]; omega
            apply Finset.sum_lt_sum
            · intro r _
              by_cases hr : r = r₀
              · subst hr; omega
              · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                have hpc_eq : s'.pc (notifyAgent r) = s.pc (notifyAgent r) := by simp [s', Function.update_of_ne hne]
                have hopt_eq : pcOf s' r = pcOf s r :=
                  k24_cursorPC_unique (hpc_eq ▸ hpcOf_spec s' r hinv') (hpcOf_spec s r hinv)
                rw [hpc_eq, hopt_eq]
            · exact ⟨r₀, Finset.mem_univ r₀, hdec⟩
          obtain ⟨rest, g, rrest, hcomp⟩ := ih (meas s') hlt_meas _ s' rs' rfl
          exact ⟨.agent (notifyAgent r₀) :: rest, g, .cons hmv rrest, hcomp⟩

theorem repairedK24_completes (numRanks : Nat) (σ : DistState) :
    Completes (repairedK24Launch numRanks repairedNotifyVariant) σ := by
  obtain ⟨sched, f, run, hcomp⟩ :=
    k24_canCompleteFromEveryPrefix numRanks repairedNotifyVariant Bool.false rfl σ [] _ (.nil _)
  exact ⟨sched, f, run, hcomp, repairedK24_drf numRanks σ sched f run⟩

/-- Frame theorem for repaired K24: every cell outside `IsChannelCtrlAddr numRanks`
(including `rank_prefix_matrix`, `recv_topk_idx`, `recv_topk_weights`, `recv_x`, and
`send_head`) is unchanged by every reachable run of K24. -/
theorem repairedK24_frame (numRanks : Nat) (σ : DistState) {sched : Schedule} {f : Config K24PC}
    (run : Run (repairedK24Launch numRanks repairedNotifyVariant)
      ((repairedK24Launch numRanks repairedNotifyVariant).initial σ) sched f)
    {p : Addr} (hp : ¬ IsChannelCtrlAddr numRanks p) :
    f.mem.cell p = σ.cell p :=
  (k24Inv_of_run numRanks repairedNotifyVariant Bool.false σ run).2.2.2.2.1 p hp

/-- Two-state frame `ImplementsAll` for repaired K24: EVERY complete run from any `σ` with
`σ.numRanks = numRanks` ends in `AfterNotifyCachedDispatchFrame numRanks σ f.mem` (zeroing all
channel control words while preserving `rank_prefix_matrix`, `recv_topk_idx`, and
`recv_topk_weights`). -/
theorem repairedK24_implementsAll_frame (numRanks : Nat) (σ : DistState) (hnum : σ.numRanks = numRanks) :
    ImplementsAll (repairedK24Launch numRanks repairedNotifyVariant) σ
      (fun f => AfterNotifyCachedDispatchFrame numRanks σ f.mem) := by
  refine ⟨⟨repairedK24_soundLaunch numRanks repairedNotifyVariant,
    repairedK24_drf numRanks σ,
    fun _ _ run => k24_noFault numRanks repairedNotifyVariant Bool.false rfl σ run⟩, ?_⟩
  intro sched f run hcomp
  have sl := k24_singleton numRanks repairedNotifyVariant Bool.false
  have hinv := k24Inv_of_run numRanks repairedNotifyVariant Bool.false σ run
  refine ⟨(sl.run_invariants run).2.1.trans hnum, ?_, ?_, ?_, ?_⟩
  · intro s d
    have hz := (hinv.2.2.2.2.2.1 d).2.2 (hcomp.1 (notifyAgent d)) s
    exact ⟨hz ⟨0, by decide⟩, hz ⟨1, by decide⟩, hz ⟨2, by decide⟩, hz ⟨3, by decide⟩⟩
  · intro s d
    exact hinv.2.2.2.2.1 _ (fun ⟨_, _, slot, heq⟩ => ctrlAddr_ne_rankPrefixAddr _ _ _ _ slot heq.symm)
  · intro d row j
    exact hinv.2.2.2.2.1 _ (fun ⟨_, _, slot, heq⟩ => ctrlAddr_ne_recvTopkIdxAddr _ _ _ _ _ slot heq.symm)
  · intro d row j
    exact hinv.2.2.2.2.1 _ (fun ⟨_, _, slot, heq⟩ => ctrlAddr_ne_recvTopkWeightAddr _ _ _ _ _ slot heq.symm)

/-- One-state cached-values `ImplementsAll` for repaired K24: from ANY pre-K24 state `σ` with
`σ.numRanks = numRanks` holding `CachedDispatchMetadata` from a prior dispatch (even with dirty,
non-zero channel control words!), EVERY complete run ends in the one-state predicate
`AfterNotifyCachedDispatchState ... f.mem` (matching `#2613`'s `AfterNotifyCachedDispatchState`
shape) AND preserves the two-state frame `AfterNotifyCachedDispatchFrame`. -/
theorem repairedK24_implementsAll (numRanks numTokens topK : Nat)
    (R : MoERouting numRanks numTokens)
    (cachedTopkIdx : ∀ s d : Fin numRanks, ∀ k, k < count R s d → Fin topK → Int)
    (cachedTopkWeight : ∀ s d : Fin numRanks, ∀ k, k < count R s d → Fin topK → ℝ)
    (σ : DistState) (hnum : σ.numRanks = numRanks)
    (hcached : CachedDispatchMetadata numRanks numTokens topK R cachedTopkIdx cachedTopkWeight σ) :
    ImplementsAll (repairedK24Launch numRanks repairedNotifyVariant) σ
      (fun f => AfterNotifyCachedDispatchState numRanks numTokens topK R
        cachedTopkIdx cachedTopkWeight f.mem ∧
        AfterNotifyCachedDispatchFrame numRanks σ f.mem) := by
  have hfr := repairedK24_implementsAll_frame numRanks σ hnum
  refine ⟨hfr.1, fun sched f run hcomp => ?_⟩
  have hf := hfr.2 sched f run hcomp
  refine ⟨⟨hf.1, hf.2.1,
    fun s d => (hf.2.2.1 s d).trans (hcached.1 s d),
    fun s d k hk j => (hf.2.2.2.1 d (prefixSum R s.val d + k) j.val).trans (hcached.2.1 s d k hk j),
    fun s d k hk j => (hf.2.2.2.2 d (prefixSum R s.val d + k) j.val).trans (hcached.2.2 s d k hk j)⟩,
    hf⟩

/-- Cross-rank `HB` visibility for repaired K24 (`DD:208`): every channel-control zeroing
store on rank `d` happens-before every peer rank `s`'s exit from repaired `T.barrier_blocks`. -/
theorem repairedK24_cross_rank_hb (numRanks : Nat) (σ : DistState) {sched : Schedule}
    {f : Config K24PC}
    (run : Run (repairedK24Launch numRanks repairedNotifyVariant)
      ((repairedK24Launch numRanks repairedNotifyVariant).initial σ) sched f)
    (hcomp : Complete f) (s d : Fin numRanks) (slot : Fin 4) {i : Nat} {o : Occurrence}
    (hi : f.history[i]? = some o)
    (hacc : o.access (ctrlAddr s.val d.val slot) .store .plain) :
    ∀ peer : Fin numRanks,
      ∃ j, (f.history[j]? >>= Occurrence.event?) =
        some (notifyAgent peer, .wait notifyBarrierCounter .ge (1 * numRanks) (.atomic .sys .acquire)) ∧
        HB (repairedK24Launch numRanks repairedNotifyVariant) f.history (ctrlAddr s.val d.val slot) i j := by
  intro peer
  have sl := k24_singleton numRanks repairedNotifyVariant Bool.false
  have hsound := repairedK24_soundLaunch numRanks repairedNotifyVariant
  have hinv := k24Inv_of_run numRanks repairedNotifyVariant Bool.false σ run
  obtain ⟨-, -, hrun_hist, -⟩ := sl.run_invariants run
  have hnoComp := sl.no_complete run (k24_noCompEmit numRanks repairedNotifyVariant Bool.false)
  obtain ⟨opc_p, hpc_p, hbar_p⟩ := hinv.2.2.2.1 peer
  have hopt_p : opc_p = none := k24_cursorPC_unique hpc_p (hcomp.1 (notifyAgent peer))
  subst hopt_p
  have hwait_mem : (notifyAgent peer, .wait notifyBarrierCounter .ge (1 * numRanks) (.atomic .sys .acquire)) ∈ f.trace := by
    change (notifyAgent peer, .wait (.rendezvous 2) .ge (1 * numRanks) (.atomic .sys .acquire)) ∈ f.trace
    rw [← mem_barrierTraceOf_wait_iff, hbar_p]
    simp [expectedTwoRoundBar, notifyBarrierCounter, repairedNotifyVariant]
  obtain ⟨j, -, hj_ev⟩ := exists_history_idx_of_trace_mem hwait_mem
  obtain ⟨opc_d, hpc_d, hbar_d⟩ := hinv.2.2.2.1 d
  have hopt_d : opc_d = none := k24_cursorPC_unique hpc_d (hcomp.1 (notifyAgent d))
  subst hopt_d
  have harr1 : 1 ≤ (f.history.filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = notifyAgent d ∧
        ae.2.bump? = some ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)) := by
    rw [k24_countP_eq_arrivals numRanks repairedNotifyVariant Bool.false hinv d,
      arrivals_of_expectedTwoRoundBar numRanks (.atomic .sys .acquire) (notifyAgent d) hbar_d]
  obtain ⟨i_arr, -, hi_arr_ev, hi_arr_cnt⟩ :=
    exists_kth_bump_idx_of_noDel (fun o' ho' => (hrun_hist o' ho').2.1) hnoComp (by decide) harr1
  obtain ⟨xa, hxa, hexa⟩ := Option.bind_eq_some_iff.mp hi_arr_ev
  have hre := roundEdge_of_barrier hsound run (id := 2) (k := 1) (i := i_arr) (j := j)
    (a := notifyAgent d) (b := notifyAgent peer) (m := .atomic .sys .release) (m' := .atomic .sys .acquire)
    (members := notifyRoster numRanks) (p := ctrlAddr s.val d.val slot)
    (by simp [k24Launch, notifyBarrierCounter]) (notifyRoster_nodup numRanks)
    (mem_notifyRoster d) (mem_notifyRoster peer) rfl (by decide) hi_arr_ev
    (by rw [notifyRoster_length]; exact hj_ev)
    (fun o' ho' ae hae bm hbm hbc => by
      have hmem_tr : ae ∈ f.trace := List.mem_filterMap.mpr ⟨o', ho', hae⟩
      obtain ⟨r, hr⟩ := hinv.2.1 ae hmem_tr
      have hbm_eq := (hinv.2.2.1 ae hmem_tr).1 bm hbm (by rw [hbc]; trivial)
      have hae_ev : ae.2 = .bump ⟨.rendezvous 2, .add, 1, .atomic .sys .release⟩ := by
        cases hev : ae.2 with
        | bump bm' => simp [hev, Event.bump?] at hbm; rw [hbm, hbm_eq]; rfl
        | complete tr => exact absurd (by rw [hae]; congr 1; exact Prod.ext rfl hev) (hnoComp o' ho' ae.1 tr)
        | _ => simp [hev, Event.bump?] at hbm
      exact ⟨hr ▸ mem_notifyRoster r, hae_ev⟩)
    hi_arr_cnt (by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers])
  have hcnt0 := (hinv.2.2.2.2.2.2 i o hi).2.1 s d slot hacc
  have hi_lt_arr : i < i_arr := by
    by_contra hge
    have hpre : f.history.take (i_arr + 1) <+: f.history.take (i + 1) := by
      refine ⟨(f.history.take (i + 1)).drop (i_arr + 1), ?_⟩
      have ht : f.history.take (i_arr + 1) = (f.history.take (i + 1)).take (i_arr + 1) := by
        rw [List.take_take, Nat.min_eq_left (by omega)]
      rw [ht]; exact List.take_append_drop _ _
    have hmono :
        ((f.history.take (i_arr + 1)).filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = notifyAgent d ∧
            ae.2.bump? = some ⟨.rendezvous 2, .add, 1, .atomic .sys .release⟩)) ≤
        ((f.history.take (i + 1)).filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = notifyAgent d ∧
            ae.2.bump? = some ⟨.rendezvous 2, .add, 1, .atomic .sys .release⟩)) :=
      (hpre.sublist.filterMap Occurrence.event?).countP_le
    have hbad : 1 ≤ 0 := by
      dsimp only [notifyBarrierCounter] at hcnt0
      rw [← hi_arr_cnt, ← hcnt0]; exact hmono
    exact absurd hbad (by decide)
  have ho_own : o.owner = notifyAgent d := by
    rcases (hinv.2.2.2.2.2.2 i o hi).1 .store (ctrlAddr s.val d.val slot) .plain hacc with
      ⟨_, d', _, heq, hown, -, -⟩ | ⟨_, _, -, hkl, -⟩
    · have : d = d' := Fin.ext (ctrlAddr_inj heq).2.1; rw [hown, this]
    · cases hkl
  have hxa_own : xa.owner = notifyAgent d := by
    cases xa with
    | segment => simp [Occurrence.event?] at hexa
    | issued _ em => simp [Occurrence.event?] at hexa; exact hexa.1
    | delivered a t st => exact absurd rfl ((hrun_hist _ (List.mem_of_getElem? hxa)).2.1 a t st)
  have hpo : HB (repairedK24Launch numRanks repairedNotifyVariant) f.history (ctrlAddr s.val d.val slot) i i_arr :=
    hb_of_program_order hi hxa hi_lt_arr
      (ho_own ▸ (hrun_hist o (List.mem_of_getElem? hi)).1)
      (hxa_own ▸ (hrun_hist xa (List.mem_of_getElem? hxa)).1)
  exact ⟨j, hj_ev, hpo.trans hre.2.2⟩

/-- Bundled unconditional S4 correctness theorem for repaired K24
(`cached_notify_dispatch_main`, `DD:192–210`), fully symbolic in `numRanks`, `numTokens`, `topK`,
`R`, and cached `recv_topk_idx`/`recv_topk_weights` values. -/
theorem repairedK24_correct (numRanks numTokens topK : Nat)
    (R : MoERouting numRanks numTokens)
    (cachedTopkIdx : ∀ s d : Fin numRanks, ∀ k, k < count R s d → Fin topK → Int)
    (cachedTopkWeight : ∀ s d : Fin numRanks, ∀ k, k < count R s d → Fin topK → ℝ)
    (σ : DistState) (hnum : σ.numRanks = numRanks)
    (hcached : CachedDispatchMetadata numRanks numTokens topK R cachedTopkIdx cachedTopkWeight σ) :
    SoundLaunch (repairedK24Launch numRanks repairedNotifyVariant) ∧
    DRF (repairedK24Launch numRanks repairedNotifyVariant) σ ∧
    (∀ sched f, Run (repairedK24Launch numRanks repairedNotifyVariant)
      ((repairedK24Launch numRanks repairedNotifyVariant).initial σ) sched f →
      ¬ Fault (repairedK24Launch numRanks repairedNotifyVariant) f) ∧
    CanCompleteFromEveryPrefix (repairedK24Launch numRanks repairedNotifyVariant) σ ∧
    Completes (repairedK24Launch numRanks repairedNotifyVariant) σ ∧
    ImplementsAll (repairedK24Launch numRanks repairedNotifyVariant) σ
      (fun f => AfterNotifyCachedDispatchState numRanks numTokens topK R
        cachedTopkIdx cachedTopkWeight f.mem ∧
        AfterNotifyCachedDispatchFrame numRanks σ f.mem) :=
  ⟨repairedK24_soundLaunch numRanks repairedNotifyVariant,
   repairedK24_drf numRanks σ,
   fun _ _ run => k24_noFault numRanks repairedNotifyVariant Bool.false rfl σ run,
   k24_canCompleteFromEveryPrefix numRanks repairedNotifyVariant Bool.false rfl σ,
   repairedK24_completes numRanks σ,
   repairedK24_implementsAll numRanks numTokens topK R cachedTopkIdx cachedTopkWeight σ hnum hcached⟩

/-- **Negative control (K24-a — dropped exit acquire loses cross-rank `HB`):** with
`unrepairedBarrierVariant` (`.plain` exit wait at `DD:208`), no `HB` edge crosses between
distinct ranks in ANY reachable K24 run. -/
theorem neg_k24_droppedExitAcquire_no_cross_rank_hb (numRanks : Nat) (σ : DistState)
    {sched : Schedule} {f : Config K24PC}
    (run : Run (repairedK24Launch numRanks unrepairedBarrierVariant)
      ((repairedK24Launch numRanks unrepairedBarrierVariant).initial σ) sched f)
    {i j : Nat} {x y : Occurrence} {p : Addr}
    (hx : f.history[i]? = some x) (hy : f.history[j]? = some y) (hne : x.owner ≠ y.owner) :
    ¬ HB (repairedK24Launch numRanks unrepairedBarrierVariant) f.history p i j := by
  have sl := k24_singleton numRanks unrepairedBarrierVariant Bool.false
  obtain ⟨-, -, hrun_hist, -⟩ := sl.run_invariants run
  have hinv := k24Inv_of_run numRanks unrepairedBarrierVariant Bool.false σ run
  intro hhb
  exact hne (hb_same_owner_of_plain_barrier
    (fun o ho => (hrun_hist o ho).1) (fun o ho => (hrun_hist o ho).2.1)
    (fun o ho => (hrun_hist o ho).2.2)
    (fun o ho a c cmp n m hev =>
      (hinv.2.2.1 (a, .wait c cmp n m) (List.mem_filterMap.mpr ⟨o, ho, hev⟩)).2.1 c cmp n m rfl |>.2.2)
    (fun o ho a e hev =>
      let ht := hinv.2.2.1 (a, e) (List.mem_filterMap.mpr ⟨o, ho, hev⟩)
      ⟨ht.2.2.1, ht.2.2.2⟩)
    hhb hx hy)

/-- **Negative control (K24-b — dropped exit acquire breaks cross-rank `DRF`):** in
`k24PeerProbeLaunch` (K24 followed by a peer's post-barrier load of `startOff 0 1`),
repaired exit acquire is DRF (`repairedK24PeerProbe_drf`), whereas changing ONLY
`barrierExitMode` to `.plain` (`unrepairedBarrierVariant`) gives `¬ DRF` for every `numRanks ≥ 2`! -/
theorem neg_k24_droppedExitAcquire_not_drf (numRanks : Nat) (h2 : 2 ≤ numRanks) (σ : DistState) :
    ¬ DRF (k24PeerProbeLaunch numRanks unrepairedBarrierVariant) σ := by
  let l := k24PeerProbeLaunch numRanks unrepairedBarrierVariant
  have sl := k24_singleton numRanks unrepairedBarrierVariant Bool.true
  -- Complete all ranks using `k24_canCompleteFromEveryPrefix` (which holds for `symmetric = true`!)
  obtain ⟨sched, f, run, hcomp⟩ :=
    k24_canCompleteFromEveryPrefix numRanks unrepairedBarrierVariant Bool.true rfl σ [] _ (.nil _)
  obtain ⟨-, -, hrun_hist, -⟩ := sl.run_invariants run
  have hinv := k24Inv_of_run numRanks unrepairedBarrierVariant Bool.true σ run
  -- In a complete run, rank 1 stored `startOff 0 1` before barrier and rank 0 loaded `startOff 0 1` after barrier!
  let r0 : Fin numRanks := ⟨0, by omega⟩
  let r1 : Fin numRanks := ⟨1, by omega⟩
  have hst_mem : (notifyAgent r1, .access .store (startOff 0 1) .plain) ∈ f.trace := by
    -- By induction on the run, since rank 1 started at zeroCtrl 0 0 and ended at none, it fired zeroCtrl 0 0!
    have hgo : ∀ {cs' s'}, Run l (l.initial σ) cs' s' →
        (s'.pc (notifyAgent r1) ≠ some (.ready (.zeroCtrl 0 ⟨0, by decide⟩)) ∧
         ∀ h k, k24Next numRanks unrepairedBarrierVariant Bool.true r1 (.zeroCtrl 0 ⟨0, by decide⟩) =
           .emitGroup h [] k → s'.pc (notifyAgent r1) ≠ some (.waiting h [] k)) →
        (notifyAgent r1, .access .store (startOff 0 1) .plain) ∈ s'.trace := by
      intro cs' s' r'
      refine Run.induction_snoc (fun s =>
          (s.pc (notifyAgent r1) ≠ some (.ready (.zeroCtrl 0 ⟨0, by decide⟩)) ∧
           ∀ h k, k24Next numRanks unrepairedBarrierVariant Bool.true r1 (.zeroCtrl 0 ⟨0, by decide⟩) =
             .emitGroup h [] k → s.pc (notifyAgent r1) ≠ some (.waiting h [] k)) →
          (notifyAgent r1, .access .store (startOff 0 1) .plain) ∈ s.trace) ?_ ?_ r'
      · rintro ⟨hne, -⟩
        exact absurd (by simp [Launch.initial, l, k24PeerProbeLaunch, k24Launch]) hne
      · intro cs₁ s₁ u₁ ch r₁ ih mv hnot
        have hp₁ := sl.no_pending r₁
        have hinv₁ := k24Inv_of_run numRanks unrepairedBarrierVariant Bool.true σ r₁
        cases mv with
        | @segment a pc seg mem atPC hcode _ _ hsucc =>
          have hseg : seg = idleSegment a := by rw [hcode]; rfl
          subst hseg; simp [idleSegment] at hsucc; subst hsucc
          have htr_eq : ∀ pc', ({ s₁ with
              history := s₁.history ++ [Occurrence.segment a ((idleSegment a).reads s₁.mem) ((idleSegment a).writes s₁.mem)],
              pc := pc' } : Config K24PC).trace = s₁.trace := fun _ => by
            simp [Machine.trace, List.filterMap_append, Occurrence.event?]
          rw [htr_eq]
          apply ih
          refine ⟨fun hr => ?_, fun h k hnx hw => ?_⟩
          · by_cases ha : a = notifyAgent r1
            · subst ha; rw [hr] at atPC; cases atPC
              exact hnot.2 _ _ rfl (by simp [l, k24Launch, k24Next, Next.cursor])
            · exact hnot.1 (by simp [Function.update_of_ne (Ne.symm ha), hr])
          · by_cases ha : a = notifyAgent r1
            · subst ha; rw [hw] at atPC; cases atPC
            · exact hnot.2 h k hnx (by simp [Function.update_of_ne (Ne.symm ha), hw])
        | @fire a h t k final vals atPC _ hevs =>
          obtain ⟨-, -, -, hwait₁⟩ := sl.run_invariants r₁
          obtain ⟨-, rfl, -⟩ := hwait₁ a h t k atPC
          cases hevs with
          | cons _ _ _ _ hrest =>
            cases hrest
            have htr_u : (s₁.history ++ [Occurrence.issued a h]).filterMap Occurrence.event? = s₁.trace ++ [(h.actor, h.event)] := by
              simp [Machine.trace, List.filterMap_append, Occurrence.event?]
            rw [show Machine.trace { mem := _, history := s₁.history ++ [.issued a h], pending := _ } =
                s₁.trace ++ [(h.actor, h.event)] from htr_u, List.mem_append, List.mem_singleton]
            by_cases hhit : a = notifyAgent r1 ∧
                k24Next numRanks unrepairedBarrierVariant Bool.true r1 (.zeroCtrl 0 ⟨0, by decide⟩) = .emitGroup h [] k
            · obtain ⟨rfl, hnx⟩ := hhit
              right; simp [k24Next] at hnx; obtain ⟨rfl, -⟩ := hnx; rfl
            · left; apply ih
              refine ⟨fun hr => ?_, fun h' k' hnx hw => ?_⟩
              · by_cases ha : a = notifyAgent r1
                · subst ha; rw [hr] at atPC; cases atPC
                · exact hnot.1 (by simp [Function.update_of_ne (Ne.symm ha), hr])
              · by_cases ha : a = notifyAgent r1
                · subst ha; rw [hw] at atPC; cases atPC
                  exact hhit ⟨rfl, hnx⟩
                · exact hnot.2 h' k' hnx (by simp [Function.update_of_ne (Ne.symm ha), hw])
        | deliver hout _ _ _ _ _ _ => rw [hp₁] at hout; simp at hout
    exact hgo run ⟨by simp [hcomp.1 (notifyAgent r1)], fun _ _ _ => by simp [hcomp.1 (notifyAgent r1)]⟩
  have hld_mem : (notifyAgent r0, .access .load (startOff 0 1) .plain) ∈ f.trace := by
    have hmod : (0 + 1) % numRanks = 1 := Nat.mod_eq_of_lt (by omega)
    have hgo : ∀ {cs' s'}, Run l (l.initial σ) cs' s' →
        (s'.pc (notifyAgent r0) = none ∨ s'.pc (notifyAgent r0) = some (.ready .done)) →
        (notifyAgent r0, .access .load (startOff 0 1) .plain) ∈ s'.trace := by
      intro cs' s' r'
      refine Run.induction_snoc (fun s =>
          (s.pc (notifyAgent r0) = none ∨ s.pc (notifyAgent r0) = some (.ready .done)) →
          (notifyAgent r0, .access .load (startOff 0 1) .plain) ∈ s.trace) ?_ ?_ r'
      · intro h; rcases h with h | h <;> simp [Launch.initial, l, k24Launch] at h
      · intro cs₁ s₁ u₁ ch r₁ ih mv hdone
        have hp₁ := sl.no_pending r₁
        have hinv₁ := k24Inv_of_run numRanks unrepairedBarrierVariant Bool.true σ r₁
        cases mv with
        | @segment a pc seg mem atPC hcode _ _ hsucc =>
          have hseg : seg = idleSegment a := by rw [hcode]; rfl
          subst hseg; simp [idleSegment] at hsucc; subst hsucc
          have htr_eq : ∀ pc', ({ s₁ with
              history := s₁.history ++ [Occurrence.segment a ((idleSegment a).reads s₁.mem) ((idleSegment a).writes s₁.mem)],
              pc := pc' } : Config K24PC).trace = s₁.trace := fun _ => by
            simp [Machine.trace, List.filterMap_append, Occurrence.event?]
          rw [htr_eq]
          apply ih
          by_cases ha : a = notifyAgent r0
          · subst ha
            rcases hdone with hn | hr
            · simp only [Function.update_self] at hn
              cases pc with
              | done => exact Or.inr atPC
              | _ => simp [l, k24Launch, k24Next, Next.cursor] at hn
            · simp only [Function.update_self] at hr
              cases pc <;> simp [l, k24Launch, k24Next, Next.cursor] at hr
          · rcases hdone with hn | hr
            · exact Or.inl (by simp [Function.update_of_ne (Ne.symm ha)] at hn; exact hn)
            · exact Or.inr (by simp [Function.update_of_ne (Ne.symm ha)] at hr; exact hr)
        | @fire a h t k final vals atPC _ hevs =>
          obtain ⟨-, -, -, hwait₁⟩ := sl.run_invariants r₁
          obtain ⟨-, rfl, -⟩ := hwait₁ a h t k atPC
          cases hevs with
          | cons _ _ _ _ hrest =>
            cases hrest
            have htr_u : (s₁.history ++ [Occurrence.issued a h]).filterMap Occurrence.event? = s₁.trace ++ [(h.actor, h.event)] := by
              simp [Machine.trace, List.filterMap_append, Occurrence.event?]
            rw [show Machine.trace { mem := _, history := s₁.history ++ [.issued a h], pending := _ } =
                s₁.trace ++ [(h.actor, h.event)] from htr_u, List.mem_append, List.mem_singleton]
            by_cases ha : a = notifyAgent r0
            · subst ha
              rcases hdone with hn | hr
              · simp at hn
              · simp only [Function.update_self, Option.some.injEq, Cursor.ready.injEq] at hr
                obtain ⟨opc, hpc, -⟩ := hinv₁.2.2.2.1 r0
                cases opc with
                | none => rw [hpc] at atPC; cases atPC
                | some pc =>
                  obtain ⟨-, h1 | ⟨h', k', hnx, h2⟩⟩ := hpc
                  · rw [atPC] at h1; cases h1
                  · rw [atPC] at h2; cases h2
                    cases pc with
                    | zeroCtrl s' slot =>
                      simp only [k24Next, Next.emitGroup.injEq] at hnx; obtain ⟨-, -, rfl⟩ := hnx
                      by_cases hsl : slot.val + 1 < 4
                      · simp [hsl] at hr
                      · by_cases hs1 : s' + 1 < numRanks <;> simp [hsl, hs1] at hr
                    | barrierArrive => simp only [k24Next, Next.emitGroup.injEq] at hnx; obtain ⟨-, -, rfl⟩ := hnx; cases hr
                    | barrierWait => simp only [k24Next, Next.emitGroup.injEq] at hnx; obtain ⟨-, -, rfl⟩ := hnx; simp at hr
                    | peerProbe =>
                      simp only [k24Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                      right; simp [r0, hmod]
                    | done => simp [k24Next] at hnx
            · left; apply ih
              rcases hdone with hn | hr
              · exact Or.inl (by simp [Function.update_of_ne (Ne.symm ha)] at hn; exact hn)
              · exact Or.inr (by simp [Function.update_of_ne (Ne.symm ha)] at hr; exact hr)
        | deliver hout _ _ _ _ _ _ => rw [hp₁] at hout; simp at hout
    exact hgo run (Or.inl (hcomp.1 (notifyAgent r0)))
  obtain ⟨i_st, hi_st_lt, hi_st_ev⟩ := exists_history_idx_of_trace_mem hst_mem
  obtain ⟨i_ld, hi_ld_lt, hi_ld_ev⟩ := exists_history_idx_of_trace_mem hld_mem
  obtain ⟨x_st, hx_st, hex_st⟩ := Option.bind_eq_some_iff.mp hi_st_ev
  obtain ⟨x_ld, hx_ld, hex_ld⟩ := Option.bind_eq_some_iff.mp hi_ld_ev
  have hx_st_own : x_st.owner = notifyAgent r1 := by
    cases x_st with
    | segment => simp [Occurrence.event?] at hex_st
    | issued _ em => simp [Occurrence.event?] at hex_st; exact hex_st.1
    | delivered a t st => exact absurd rfl ((hrun_hist _ (List.mem_of_getElem? hx_st)).2.1 a t st)
  have hx_ld_own : x_ld.owner = notifyAgent r0 := by
    cases x_ld with
    | segment => simp [Occurrence.event?] at hex_ld
    | issued _ em => simp [Occurrence.event?] at hex_ld; exact hex_ld.1
    | delivered a t st => exact absurd rfl ((hrun_hist _ (List.mem_of_getElem? hx_ld)).2.1 a t st)
  have hacc_st : x_st.access (startOff 0 1) .store .plain := by
    cases x_st with
    | segment => simp [Occurrence.event?] at hex_st
    | issued _ em => simp [Occurrence.event?] at hex_st; simp [Occurrence.access, hex_st.2, Event.accesses]
    | delivered a t st => exact absurd rfl ((hrun_hist _ (List.mem_of_getElem? hx_st)).2.1 a t st)
  have hacc_ld : x_ld.access (startOff 0 1) .load .plain := by
    cases x_ld with
    | segment => simp [Occurrence.event?] at hex_ld
    | issued _ em => simp [Occurrence.event?] at hex_ld; simp [Occurrence.access, hex_ld.2, Event.accesses]
    | delivered a t st => exact absurd rfl ((hrun_hist _ (List.mem_of_getElem? hx_ld)).2.1 a t st)
  have hne_idx : i_st ≠ i_ld := by
    intro heq; subst heq; rw [hx_st] at hx_ld; cases hx_ld
    have : notifyAgent r1 = notifyAgent r0 := hx_st_own.symm.trans hx_ld_own
    simp [notifyAgent, r0, r1] at this
  intro hdrf
  apply hdrf sched f run
  have hne_own : x_st.owner ≠ x_ld.owner := by rw [hx_st_own, hx_ld_own]; simp [notifyAgent, r0, r1]
  have hpw : ∀ o ∈ f.history, ∀ a c cmp n m, o.event? = some (a, .wait c cmp n m) → m = .plain :=
    fun o ho a c cmp n m hev =>
      (hinv.2.2.1 (a, .wait c cmp n m) (List.mem_filterMap.mpr ⟨o, ho, hev⟩)).2.1 c cmp n m rfl |>.2.2
  have hpnb : ∀ o ∈ f.history, ∀ a e, o.event? = some (a, e) →
      (∀ c m, e.releaseOf? = some (c, m) → ¬ c.IsBarrier → m = .plain) ∧
      (∀ b, e.bump? = some b → b.counter.IsBarrier) :=
    fun o ho a e hev =>
      let ht := hinv.2.2.1 (a, e) (List.mem_filterMap.mpr ⟨o, ho, hev⟩)
      ⟨ht.2.2.1, ht.2.2.2⟩
  rcases Nat.lt_or_gt_of_ne hne_idx with hlt | hgt
  · exact dataRace_of_plain_cross_owner (fun o ho => (hrun_hist o ho).1)
      (fun o ho => (hrun_hist o ho).2.1) (fun o ho => (hrun_hist o ho).2.2)
      hpw hpnb hlt hx_st hx_ld hacc_st hacc_ld (Or.inl rfl) hne_own
  · exact dataRace_of_plain_cross_owner (fun o ho => (hrun_hist o ho).1)
      (fun o ho => (hrun_hist o ho).2.1) (fun o ho => (hrun_hist o ho).2.2)
      hpw hpnb hgt hx_ld hx_st hacc_ld hacc_st (Or.inr rfl) hne_own.symm

/-- Concrete pre-K24 state with DIRTY (non-zero = 42) channel control words and cached
`rank_prefix_matrix`, `recv_topk_idx`, and `recv_topk_weights` from a prior dispatch of `R`. -/
noncomputable def mkDirtyCachedDispatchState {numRanks numTokens : Nat}
    (R : MoERouting numRanks numTokens) : DistState :=
  mkNotifyState numRanks (fun p =>
    if p.region.name = "rank_prefix_matrix" then
      match p.space with
      | .global d =>
        if hd : d < numRanks then
          if hs : p.offset < numRanks then .of .nat (endOffset R ⟨p.offset, hs⟩ ⟨d, hd⟩)
          else .of .nat 42
        else .of .nat 42
      | _ => .of .nat 42
    else if p.region.name = "recv_topk_idx" then .of .int 0
    else if p.region.name = "recv_topk_weights" then MemCell.real 1
    else .of .nat 42)

theorem mkDirtyCachedDispatchState_metadata {numRanks numTokens topK : Nat}
    (R : MoERouting numRanks numTokens) :
    CachedDispatchMetadata numRanks numTokens topK R
      (fun _ _ _ _ _ => 0) (fun _ _ _ _ _ => 1) (mkDirtyCachedDispatchState R) := by
  refine ⟨fun s d => ?_, fun s d k hk j => ?_, fun s d k hk j => ?_⟩
  · simp [mkDirtyCachedDispatchState, mkNotifyState, rankPrefixAddr, s.isLt, d.isLt]
  · simp [mkDirtyCachedDispatchState, mkNotifyState, recvTopkIdxAddr]
  · simp [mkDirtyCachedDispatchState, mkNotifyState, recvTopkWeightAddr]

/-- Premise satisfiability witness for `repairedK24_correct` (starting from dirty non-zero
channel control words and discharging the one-state `AfterNotifyCachedDispatchState`). -/
theorem repairedK24_premises_satisfiable :
    ∃ (numRanks numTokens topK : Nat) (R : MoERouting numRanks numTokens)
      (cachedTopkIdx : ∀ s d : Fin numRanks, ∀ k, k < count R s d → Fin topK → Int)
      (cachedTopkWeight : ∀ s d : Fin numRanks, ∀ k, k < count R s d → Fin topK → ℝ)
      (σ : DistState),
      σ.numRanks = numRanks ∧
      CachedDispatchMetadata numRanks numTokens topK R cachedTopkIdx cachedTopkWeight σ ∧
      ImplementsAll (repairedK24Launch numRanks repairedNotifyVariant) σ
        (fun f => AfterNotifyCachedDispatchState numRanks numTokens topK R
          cachedTopkIdx cachedTopkWeight f.mem ∧
          AfterNotifyCachedDispatchFrame numRanks σ f.mem) :=
  ⟨2, 2, 1, sampleRouting, (fun _ _ _ _ _ => 0), (fun _ _ _ _ _ => 1),
    mkDirtyCachedDispatchState sampleRouting, rfl,
    mkDirtyCachedDispatchState_metadata sampleRouting,
    repairedK24_implementsAll 2 2 1 sampleRouting (fun _ _ _ _ _ => 0) (fun _ _ _ _ _ => 1)
      (mkDirtyCachedDispatchState sampleRouting) rfl
      (mkDirtyCachedDispatchState_metadata sampleRouting)⟩

example :
    ImplementsAll (repairedK24Launch 2 repairedNotifyVariant)
      (mkDirtyCachedDispatchState sampleRouting)
      (fun f => AfterNotifyCachedDispatchState 2 2 1 sampleRouting
        (fun _ _ _ _ _ => 0) (fun _ _ _ _ _ => 1) f.mem ∧
        AfterNotifyCachedDispatchFrame 2 (mkDirtyCachedDispatchState sampleRouting) f.mem) :=
  (repairedK24_correct 2 2 1 sampleRouting (fun _ _ _ _ _ => 0) (fun _ _ _ _ _ => 1)
    (mkDirtyCachedDispatchState sampleRouting) rfl
    (mkDirtyCachedDispatchState_metadata sampleRouting)).2.2.2.2.2

/-! ## 5. K25/K26 `send_head` Writer (`DD:347–349`, `DD:616`, `DD:841`) -/

/-- Pure one-channel K25/K26 `send_head` write pass (`DD:347–349`, `DD:616`) over tokens
`0 .. k - 1` for source rank `s` and peer `d`: returns `(tail, sh)` where EVERY token `t < k`
is written — routed tokens receive `(tail : Int)` (then `tail := tail + 1`) and unrouted tokens
receive `(-1 : Int)`, matching `T.if_then_else(is_token_in_rank[...], cached_channel_tail_idx, -1)`. -/
def k25SendHeadPass {n T : Nat} (R : MoERouting n T) (s d : Fin n)
    (sh₀ : Fin T → Int) : Nat → Nat × (Fin T → Int)
  | 0 => (0, sh₀)
  | k + 1 =>
    let (tail, sh) := k25SendHeadPass R s d sh₀ k
    if hk : k < T then
      let tok : Fin T := ⟨k, hk⟩
      if d ∈ R.dest s tok then
        (tail + 1, Function.update sh tok (tail : Int))
      else
        (tail, Function.update sh tok (-1 : Int))
    else
      (tail, sh)

/-- **One-channel dispatch tail identity (`DD:347–349`, `DD:616`):** by induction on `k`,
after scanning tokens `0 .. k - 1`, `cached_channel_tail_idx` equals `pos R s d k`,
every routed token `t < k` has `send_head = pos R s d t.val`, every unrouted token `t < k`
has `send_head = -1`, and unvisited tokens `t ≥ k` retain `sh₀ t`. -/
theorem k25SendHeadPass_spec {n T : Nat} (R : MoERouting n T) (s d : Fin n)
    (sh₀ : Fin T → Int) (k : Nat) :
    (k25SendHeadPass R s d sh₀ k).1 = pos R s d k ∧
    ∀ t : Fin T,
      (t.val < k → d ∈ R.dest s t → (k25SendHeadPass R s d sh₀ k).2 t = (pos R s d t.val : Int)) ∧
      (t.val < k → d ∉ R.dest s t → (k25SendHeadPass R s d sh₀ k).2 t = (-1 : Int)) ∧
      (k ≤ t.val → (k25SendHeadPass R s d sh₀ k).2 t = sh₀ t) := by
  induction k with
  | zero =>
    refine ⟨(pos_zero R s d).symm, fun t => ⟨fun h => by omega, fun h => by omega, fun _ => rfl⟩⟩
  | succ k ih =>
    obtain ⟨htail, hsh⟩ := ih
    simp only [k25SendHeadPass]
    by_cases hk : k < T
    · by_cases hd : d ∈ R.dest s ⟨k, hk⟩
      · simp only [hk, dite_true, hd, ite_true]
        refine ⟨by rw [pos_succ]; simp [hk, hd, htail], fun t => ⟨?_, ?_, ?_⟩⟩
        · intro hlt hmem
          by_cases htk : t.val = k
          · have : t = ⟨k, hk⟩ := Fin.ext htk; subst this
            simp [Function.update_self, htail]
          · rw [Function.update_of_ne (fun e => htk (congrArg Fin.val e))]
            exact (hsh t).1 (by omega) hmem
        · intro hlt hnd
          have hne : t ≠ ⟨k, hk⟩ := fun e => hnd (e ▸ hd)
          rw [Function.update_of_ne hne]
          exact (hsh t).2.1 (by have : t.val ≠ k := fun e => hne (Fin.ext e); omega) hnd
        · intro hge
          have hne : t ≠ ⟨k, hk⟩ := fun e => by rw [e] at hge; simp only at hge; omega
          rw [Function.update_of_ne hne]
          exact (hsh t).2.2 (by omega)
      · simp only [hk, dite_true, hd, ite_false]
        refine ⟨by rw [pos_succ]; simp [hk, hd, htail], fun t => ⟨?_, ?_, ?_⟩⟩
        · intro hlt hmem
          have hne : t ≠ ⟨k, hk⟩ := fun e => hd (e ▸ hmem)
          rw [Function.update_of_ne hne]
          exact (hsh t).1 (by have : t.val ≠ k := fun e => hne (Fin.ext e); omega) hmem
        · intro hlt hnd
          by_cases htk : t.val = k
          · have : t = ⟨k, hk⟩ := Fin.ext htk; subst this
            simp [Function.update_self]
          · rw [Function.update_of_ne (fun e => htk (congrArg Fin.val e))]
            exact (hsh t).2.1 (by omega) hnd
        · intro hge
          have hne : t ≠ ⟨k, hk⟩ := fun e => by rw [e] at hge; simp only at hge; omega
          rw [Function.update_of_ne hne]
          exact (hsh t).2.2 (by omega)
    · simp only [hk, dite_false]
      refine ⟨by rw [pos_succ]; simp [hk, htail], fun t => ⟨?_, ?_, ?_⟩⟩
      · intro _ hmem; exact (hsh t).1 (by omega) hmem
      · intro _ hnd; exact (hsh t).2.1 (by omega) hnd
      · intro hge; exact (hsh t).2.2 (by omega)

/-- Full-pass corollary: running `k25SendHeadPass` over all `T` tokens from ANY initial
`send_head` table `sh₀` (no negative-init premise; models `torch.empty` at `DD:841`) yields
final tail `count R s d` and `PostDispatchSendHead R`. -/
theorem k25SendHeadPass_postDispatch {n T : Nat} (R : MoERouting n T)
    (sh₀ : Fin n → Fin T → Fin n → Int) :
    (∀ s d, (k25SendHeadPass R s d (fun t => sh₀ s t d) T).1 = count R s d) ∧
    PostDispatchSendHead R (fun s t d => (k25SendHeadPass R s d (fun t' => sh₀ s t' d) T).2 t) := by
  refine ⟨fun s d => (k25SendHeadPass_spec R s d _ T).1, fun s t d => ?_⟩
  have hspec := (k25SendHeadPass_spec R s d (fun t' => sh₀ s t' d) T).2 t
  exact ⟨fun hd => hspec.1 t.isLt hd, fun hnd => by dsimp only; rw [hspec.2.1 t.isLt hnd]; omega⟩

/-! ### S4 Launch for K25/K26 `send_head` Writer (`DD:347–349`, `DD:616`, `DD:841`) -/

/-- Per-peer sender warp group (`DD:306`, matching `DispatchContract.senderGroup`):
even CTA `0` on rank `s`, warp group `d`. -/
def sendHeadGroup {numRanks : Nat} (s d : Fin numRanks) : Agent := .group ⟨s.val, [0]⟩ d.val

def sendHeadGroup? (numRanks : Nat) : Agent → Option (Fin numRanks × Fin numRanks)
  | .group ⟨s, [0]⟩ d => if hs : s < numRanks then if hd : d < numRanks then some (⟨s, hs⟩, ⟨d, hd⟩) else none else none
  | _ => none

@[simp] theorem sendHeadGroup?_self {numRanks : Nat} (s d : Fin numRanks) :
    sendHeadGroup? numRanks (sendHeadGroup s d) = some (s, d) := by
  simp [sendHeadGroup?, sendHeadGroup, s.isLt, d.isLt]

theorem sendHeadGroup_injective {numRanks : Nat} {s₁ d₁ s₂ d₂ : Fin numRanks}
    (h : sendHeadGroup s₁ d₁ = sendHeadGroup s₂ d₂) : s₁ = s₂ ∧ d₁ = d₂ := by
  simp only [sendHeadGroup, Agent.group.injEq, Cta.mk.injEq] at h
  exact ⟨Fin.ext h.1.1, Fin.ext h.2⟩

theorem sendHeadGroup?_eq_some_iff {numRanks : Nat} {a : Agent} {s d : Fin numRanks} :
    sendHeadGroup? numRanks a = some (s, d) ↔ a = sendHeadGroup s d := by
  constructor
  · intro h
    cases a with
    | group c g =>
      rcases c with ⟨rk, pid⟩
      cases pid with
      | nil => simp [sendHeadGroup?] at h
      | cons p ps =>
        cases p with
        | zero =>
          cases ps with
          | nil =>
            simp only [sendHeadGroup?] at h
            split at h
            · split at h
              · cases h; rfl
              · cases h
            · cases h
          | cons _ _ => simp [sendHeadGroup?] at h
        | succ _ => simp [sendHeadGroup?] at h
    | _ => simp [sendHeadGroup?] at h
  · rintro rfl; exact sendHeadGroup?_self s d

/-- Program counter `(nextToken, currentTail)` for K25/K26 `send_head` writer. -/
abbrev K25SendHeadPC := Nat × Nat

/-- Transition function for `sendHeadGroup s d` (`DD:347–349`, `DD:616`): visits EVERY token
`t = 0, 1, ..., numTokens - 1`; stores `(tail : Int)` and increments `tail` when `d ∈ R.dest s t`,
and stores `(-1 : Int)` without incrementing `tail` when `d ∉ R.dest s t`. -/
def k25SendHeadNext (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens)
    (s d : Fin numRanks) : K25SendHeadPC → Next K25SendHeadPC
  | (t, tail) =>
    if ht : t < numTokens then
      if d ∈ R.dest s ⟨t, ht⟩ then
        .emitGroup
          ⟨sendHeadGroup s d, .access .store (sendHeadAddr numRanks s.val t d.val) .plain,
            .store (.of .int (tail : Int))⟩ []
          (fun _ => (t + 1, tail + 1))
      else
        .emitGroup
          ⟨sendHeadGroup s d, .access .store (sendHeadAddr numRanks s.val t d.val) .plain,
            .store (.of .int (-1 : Int))⟩ []
          (fun _ => (t + 1, tail))
    else
      .finish

/-- Sound S4 launch for K25/K26 `send_head` writes (`DD:347–349`, `DD:616`),
fully symbolic in `numRanks`, `numTokens`, and `R`. -/
def k25SendHeadLaunch (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens) :
    Launch K25SendHeadPC where
  program a :=
    ⟨fun _ => idleSegment a,
     fun pc _ =>
       match sendHeadGroup? numRanks a with
       | some (s, d) => k25SendHeadNext numRanks numTokens R s d pc
       | none => .finish⟩
  start a := if (sendHeadGroup? numRanks a).isSome then some (0, 0) else none
  symm _ := Bool.true
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := notifyCellWrites

theorem k25SendHead_singleton (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens) :
    SingletonLaunch (k25SendHeadLaunch numRanks numTokens R) where
  seg _ _ := rfl
  next_indep _ _ _ _ := rfl
  singleton a pc _ h t k hnx := by
    simp only [k25SendHeadLaunch] at hnx
    cases hsd : sendHeadGroup? numRanks a with
    | none => simp [hsd] at hnx
    | some sd =>
      rcases sd with ⟨s, d⟩
      have ha := (sendHeadGroup?_eq_some_iff).mp hsd
      simp only [hsd, k25SendHeadNext] at hnx
      split at hnx
      · split at hnx <;> (cases hnx; exact ⟨ha.symm, rfl, fun _ hc => by cases hc⟩)
      · cases hnx
  grid a c hstart hcta := by
    simp only [k25SendHeadLaunch] at hstart ⊢
    cases hsd : sendHeadGroup? numRanks a with
    | none => simp [hsd] at hstart
    | some sd =>
      rcases sd with ⟨s, d⟩
      have ha := (sendHeadGroup?_eq_some_iff).mp hsd
      rw [ha, sendHeadGroup, Agent.cta?] at hcta; cases hcta; rfl
  cells_eq := rfl

theorem k25SendHead_soundLaunch (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens) :
    SoundLaunch (k25SendHeadLaunch numRanks numTokens R) := by
  refine (k25SendHead_singleton numRanks numTokens R).soundLaunch_of_rosters ?_
  refine Launch.BarrierFree.rosters ?_
  rintro x ⟨a, pc, σ, h, t, k, hnx, hx⟩
  simp only [k25SendHeadLaunch] at hnx
  cases hsd : sendHeadGroup? numRanks a with
  | none => simp [hsd] at hnx
  | some sd =>
    rcases sd with ⟨s, d⟩
    simp only [hsd, k25SendHeadNext] at hnx
    split at hnx
    · split at hnx <;>
        (cases hnx; simp only [List.mem_singleton] at hx; subst hx;
         exact ⟨(fun _ hb => by simp [Event.bump?] at hb), (fun _ _ _ _ hw => by cases hw), (fun _ _ hi => by cases hi)⟩)
    · cases hnx

/-- Invariant on reachable configurations of `k25SendHeadLaunch`: tracks the one-channel
identity `tail = pos R s d cur`, all written routed (`pos R s d t`) and unrouted (`-1`) entries
`< cur`, full frame outside `"send_head"`, and pairwise-disjoint ownership of accesses. -/
def K25SendHeadInv (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens)
    (σ₀ : DistState) (f : Config K25SendHeadPC) : Prop :=
  (∀ a, sendHeadGroup? numRanks a = none → f.pc a = none) ∧
  (∀ p, p.region.name ≠ "send_head" → f.mem.cell p = σ₀.cell p) ∧
  (∀ s d : Fin numRanks,
    (∀ pc, f.pc (sendHeadGroup s d) = some (.ready pc) →
      pc.1 ≤ numTokens ∧ pc.2 = pos R s d pc.1 ∧
      ∀ t : Fin numTokens, t.val < pc.1 →
        (d ∈ R.dest s t → f.mem.cell (sendHeadAddr numRanks s.val t.val d.val) = .of .int (pos R s d t.val : Int)) ∧
        (d ∉ R.dest s t → f.mem.cell (sendHeadAddr numRanks s.val t.val d.val) = .of .int (-1 : Int))) ∧
    (∀ h k, f.pc (sendHeadGroup s d) = some (.waiting h [] k) →
      ∃ pc, pc.1 < numTokens ∧ pc.2 = pos R s d pc.1 ∧
        k25SendHeadNext numRanks numTokens R s d pc = .emitGroup h [] k ∧
        ∀ t : Fin numTokens, t.val < pc.1 →
          (d ∈ R.dest s t → f.mem.cell (sendHeadAddr numRanks s.val t.val d.val) = .of .int (pos R s d t.val : Int)) ∧
          (d ∉ R.dest s t → f.mem.cell (sendHeadAddr numRanks s.val t.val d.val) = .of .int (-1 : Int))) ∧
    (f.pc (sendHeadGroup s d) = none →
      ∀ t : Fin numTokens,
        (d ∈ R.dest s t → f.mem.cell (sendHeadAddr numRanks s.val t.val d.val) = .of .int (pos R s d t.val : Int)) ∧
        (d ∉ R.dest s t → f.mem.cell (sendHeadAddr numRanks s.val t.val d.val) = .of .int (-1 : Int)))) ∧
  (∀ o ∈ f.history, ∀ k p m, o.access p k m →
    ∃ (s d : Fin numRanks) (t : Fin numTokens),
      p = sendHeadAddr numRanks s.val t.val d.val ∧ o.owner = sendHeadGroup s d)

theorem k25SendHeadInv_of_run (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens)
    (σ₀ : DistState) {sched : Schedule} {f : Config K25SendHeadPC}
    (run : Run (k25SendHeadLaunch numRanks numTokens R)
      ((k25SendHeadLaunch numRanks numTokens R).initial σ₀) sched f) :
    K25SendHeadInv numRanks numTokens R σ₀ f := by
  have sl := k25SendHead_singleton numRanks numTokens R
  refine Run.induction_snoc (K25SendHeadInv numRanks numTokens R σ₀) ?_ ?_ run
  · refine ⟨fun a ha => by simp [Launch.initial, k25SendHeadLaunch, ha],
      fun _ _ => rfl,
      fun s d => ⟨fun pc hpc => by
          simp [Launch.initial, k25SendHeadLaunch] at hpc; subst hpc
          exact ⟨Nat.zero_le _, (pos_zero R s d).symm, fun t h => by omega⟩,
        fun _ _ hw => by simp [Launch.initial, k25SendHeadLaunch] at hw,
        fun hn => by simp [Launch.initial, k25SendHeadLaunch] at hn⟩,
      fun _ ho => by simp [Launch.initial] at ho⟩
  · intro cs s u ch r₁ ⟨hnone, hframe, hsd, hacc⟩ mv
    have hp := sl.no_pending r₁
    cases mv with
    | @segment a pc seg mem atPC hcode _ _ hsucc =>
      have hseg : seg = idleSegment a := by rw [hcode]; rfl
      subst hseg; simp [idleSegment] at hsucc; subst hsucc
      refine ⟨fun b hb => by
          by_cases hba : b = a
          · subst hba; rw [hnone b hb] at atPC; cases atPC
          · simp [Function.update_of_ne hba, hnone b hb],
        hframe,
        fun s' d' => by
          by_cases heq : sendHeadGroup s' d' = a
          · subst heq
            have hsd_a : sendHeadGroup? numRanks (sendHeadGroup s' d') = some (s', d') := sendHeadGroup?_self s' d'
            obtain ⟨hle, htail, hcells⟩ := (hsd s' d').1 pc atPC
            by_cases hlt : pc.1 < numTokens
            · by_cases hmem : d' ∈ R.dest s' ⟨pc.1, hlt⟩
              · have hnx : k25SendHeadNext numRanks numTokens R s' d' pc =
                    .emitGroup ⟨sendHeadGroup s' d', .access .store (sendHeadAddr numRanks s'.val pc.1 d'.val) .plain,
                      .store (.of .int (pc.2 : Int))⟩ [] (fun _ => (pc.1 + 1, pc.2 + 1)) := by
                  simp [k25SendHeadNext, hlt, hmem]
                have hcur_w : (((k25SendHeadLaunch numRanks numTokens R).program (sendHeadGroup s' d')).next pc s.mem).cursor =
                    some (.waiting ⟨sendHeadGroup s' d', .access .store (sendHeadAddr numRanks s'.val pc.1 d'.val) .plain,
                      .store (.of .int (pc.2 : Int))⟩ [] (fun _ => (pc.1 + 1, pc.2 + 1))) := by
                  simp [k25SendHeadLaunch, hsd_a, hnx, Next.cursor]
                refine ⟨fun _ hr => by simp [hcur_w] at hr,
                  fun h k hw => by
                    simp only [Function.update_self, hcur_w, Option.some.injEq, Cursor.waiting.injEq] at hw
                    obtain ⟨rfl, -, rfl⟩ := hw
                    exact ⟨pc, hlt, htail, hnx, hcells⟩,
                  fun hn => by simp [hcur_w] at hn⟩
              · have hnx : k25SendHeadNext numRanks numTokens R s' d' pc =
                    .emitGroup ⟨sendHeadGroup s' d', .access .store (sendHeadAddr numRanks s'.val pc.1 d'.val) .plain,
                      .store (.of .int (-1 : Int))⟩ [] (fun _ => (pc.1 + 1, pc.2)) := by
                  simp [k25SendHeadNext, hlt, hmem]
                have hcur_w : (((k25SendHeadLaunch numRanks numTokens R).program (sendHeadGroup s' d')).next pc s.mem).cursor =
                    some (.waiting ⟨sendHeadGroup s' d', .access .store (sendHeadAddr numRanks s'.val pc.1 d'.val) .plain,
                      .store (.of .int (-1 : Int))⟩ [] (fun _ => (pc.1 + 1, pc.2))) := by
                  simp [k25SendHeadLaunch, hsd_a, hnx, Next.cursor]
                refine ⟨fun _ hr => by simp [hcur_w] at hr,
                  fun h k hw => by
                    simp only [Function.update_self, hcur_w, Option.some.injEq, Cursor.waiting.injEq] at hw
                    obtain ⟨rfl, -, rfl⟩ := hw
                    exact ⟨pc, hlt, htail, hnx, hcells⟩,
                  fun hn => by simp [hcur_w] at hn⟩
            · have hpc_eq : pc.1 = numTokens := by omega
              have hcur_none : (((k25SendHeadLaunch numRanks numTokens R).program (sendHeadGroup s' d')).next pc s.mem).cursor = none := by
                simp [k25SendHeadLaunch, hsd_a, k25SendHeadNext, hlt, Next.cursor]
              refine ⟨fun _ hr => by simp [hcur_none] at hr,
                fun _ _ hw => by simp [hcur_none] at hw,
                fun _ t => hcells t (by omega)⟩
          · simp only [Function.update_of_ne heq]; exact hsd s' d',
        fun o ho k p m hoacc => by
          simp only [List.mem_append, List.mem_singleton] at ho
          rcases ho with ho | rfl
          · exact hacc o ho k p m hoacc
          · cases k <;> cases m <;> simp [Occurrence.access, idleSegment] at hoacc⟩
    | @fire a h t k final vals atPC _ hevs =>
      have hsd_some : ∃ s₀ d₀ : Fin numRanks, a = sendHeadGroup s₀ d₀ := by
        cases hq : sendHeadGroup? numRanks a with
        | none => rw [hnone a hq] at atPC; cases atPC
        | some sd => exact ⟨sd.1, sd.2, (sendHeadGroup?_eq_some_iff).mp hq⟩
      obtain ⟨s₀, d₀, rfl⟩ := hsd_some
      obtain ⟨-, -, -, hwait⟩ := sl.run_invariants r₁
      obtain ⟨-, rfl, -⟩ := hwait _ h t k atPC
      obtain ⟨pc, hlt, htail, hnx, hcells⟩ := (hsd s₀ d₀).2.1 h k atPC
      let curTok : Fin numTokens := ⟨pc.1, hlt⟩
      by_cases hmem : d₀ ∈ R.dest s₀ curTok
      · simp only [k25SendHeadNext, hlt, dite_true, curTok, hmem, ite_true, Next.emitGroup.injEq] at hnx
        obtain ⟨rfl, -, rfl⟩ := hnx
        cases hevs with
        | cons _ _ _ hfire hrest =>
          cases hrest
          cases hfire
          have hpos_succ : pos R s₀ d₀ (pc.1 + 1) = pc.2 + 1 := by
            rw [pos_succ_of_mem R s₀ d₀ curTok hmem, htail]
          refine ⟨fun b hb => by
              have hne : b ≠ sendHeadGroup s₀ d₀ := fun e => by rw [e, sendHeadGroup?_self] at hb; cases hb
              simp [Function.update_of_ne hne, hnone b hb],
            fun p hreg => by
              have hne : p ≠ sendHeadAddr numRanks s₀.val pc.1 d₀.val := fun e => hreg (by rw [e]; rfl)
              exact (DistState.cell_putCell_ne _ hne _).trans (hframe p hreg),
            fun s' d' => by
              by_cases heq : s' = s₀ ∧ d' = d₀
              · obtain ⟨rfl, rfl⟩ := heq
                refine ⟨fun pc' hr => ?_, fun _ _ hw => by simp at hw, fun hn => by simp at hn⟩
                simp only [Function.update_self, Option.some.injEq, Cursor.ready.injEq] at hr
                subst hr
                refine ⟨by omega, hpos_succ.symm, fun tok htok_lt => ?_⟩
                by_cases htok : tok = curTok
                · subst htok
                  refine ⟨fun _ => ?_, fun hnd => absurd hmem hnd⟩
                  simp [k25SendHeadLaunch, notifyCellWrites, Protocol.Examples.writes, curTok, htail]
                · have hlt_old : tok.val < pc.1 := by
                    have : tok.val ≠ pc.1 := fun e => htok (Fin.ext e)
                    omega
                  have hne_addr : sendHeadAddr numRanks s'.val tok.val d'.val ≠ sendHeadAddr numRanks s'.val pc.1 d'.val :=
                    fun e => htok (Fin.ext (sendHeadAddr_inj d'.isLt d'.isLt e).2.1)
                  exact ⟨fun hd => (DistState.cell_putCell_ne _ hne_addr _).trans ((hcells tok hlt_old).1 hd),
                    fun hnd => (DistState.cell_putCell_ne _ hne_addr _).trans ((hcells tok hlt_old).2 hnd)⟩
              · have hne_g : sendHeadGroup s' d' ≠ sendHeadGroup s₀ d₀ := fun e => heq (sendHeadGroup_injective e)
                have hcell_ne : ∀ tok : Fin numTokens,
                    (notifyCellWrites.put s.mem (sendHeadAddr numRanks s₀.val pc.1 d₀.val) (.of .int (pc.2 : Int))).cell
                      (sendHeadAddr numRanks s'.val tok.val d'.val) =
                    s.mem.cell (sendHeadAddr numRanks s'.val tok.val d'.val) := fun tok =>
                  DistState.cell_putCell_ne _ (fun e => by
                    obtain ⟨hs, -, hd⟩ := sendHeadAddr_inj d'.isLt d₀.isLt e
                    exact heq ⟨Fin.ext hs, Fin.ext hd⟩) _
                simp only [Function.update_of_ne hne_g]
                exact ⟨fun pc' hr => by
                    obtain ⟨h1, h2, h3⟩ := (hsd s' d').1 pc' hr
                    exact ⟨h1, h2, fun tok hlt' => ⟨fun hd => (hcell_ne tok).trans ((h3 tok hlt').1 hd),
                      fun hnd => (hcell_ne tok).trans ((h3 tok hlt').2 hnd)⟩⟩,
                  fun h' k' hw => by
                    obtain ⟨pc', h1, h2, h3, h4⟩ := (hsd s' d').2.1 h' k' hw
                    exact ⟨pc', h1, h2, h3, fun tok hlt' => ⟨fun hd => (hcell_ne tok).trans ((h4 tok hlt').1 hd),
                      fun hnd => (hcell_ne tok).trans ((h4 tok hlt').2 hnd)⟩⟩,
                  fun hn tok => ⟨fun hd => (hcell_ne tok).trans (((hsd s' d').2.2 hn tok).1 hd),
                    fun hnd => (hcell_ne tok).trans (((hsd s' d').2.2 hn tok).2 hnd)⟩⟩,
            fun o ho k p m hoacc => by
              simp only [List.mem_append, List.mem_singleton] at ho
              rcases ho with ho | rfl
              · exact hacc o ho k p m hoacc
              · simp [Occurrence.access, Event.accesses] at hoacc
                obtain ⟨-, rfl, -⟩ := hoacc
                exact ⟨s₀, d₀, curTok, rfl, rfl⟩⟩
      · simp only [k25SendHeadNext, hlt, dite_true, curTok, hmem, ite_false, Next.emitGroup.injEq] at hnx
        obtain ⟨rfl, -, rfl⟩ := hnx
        cases hevs with
        | cons _ _ _ hfire hrest =>
          cases hrest
          cases hfire
          have hpos_succ : pos R s₀ d₀ (pc.1 + 1) = pc.2 := by
            rw [pos_succ_of_not_mem R s₀ d₀ curTok hmem, htail]
          refine ⟨fun b hb => by
              have hne : b ≠ sendHeadGroup s₀ d₀ := fun e => by rw [e, sendHeadGroup?_self] at hb; cases hb
              simp [Function.update_of_ne hne, hnone b hb],
            fun p hreg => by
              have hne : p ≠ sendHeadAddr numRanks s₀.val pc.1 d₀.val := fun e => hreg (by rw [e]; rfl)
              exact (DistState.cell_putCell_ne _ hne _).trans (hframe p hreg),
            fun s' d' => by
              by_cases heq : s' = s₀ ∧ d' = d₀
              · obtain ⟨rfl, rfl⟩ := heq
                refine ⟨fun pc' hr => ?_, fun _ _ hw => by simp at hw, fun hn => by simp at hn⟩
                simp only [Function.update_self, Option.some.injEq, Cursor.ready.injEq] at hr
                subst hr
                refine ⟨by omega, hpos_succ.symm, fun tok htok_lt => ?_⟩
                by_cases htok : tok = curTok
                · subst htok
                  refine ⟨fun hd => absurd hd hmem, fun _ => ?_⟩
                  simp [k25SendHeadLaunch, notifyCellWrites, Protocol.Examples.writes, curTok]
                · have hlt_old : tok.val < pc.1 := by
                    have : tok.val ≠ pc.1 := fun e => htok (Fin.ext e)
                    omega
                  have hne_addr : sendHeadAddr numRanks s'.val tok.val d'.val ≠ sendHeadAddr numRanks s'.val pc.1 d'.val :=
                    fun e => htok (Fin.ext (sendHeadAddr_inj d'.isLt d'.isLt e).2.1)
                  exact ⟨fun hd => (DistState.cell_putCell_ne _ hne_addr _).trans ((hcells tok hlt_old).1 hd),
                    fun hnd => (DistState.cell_putCell_ne _ hne_addr _).trans ((hcells tok hlt_old).2 hnd)⟩
              · have hne_g : sendHeadGroup s' d' ≠ sendHeadGroup s₀ d₀ := fun e => heq (sendHeadGroup_injective e)
                have hcell_ne : ∀ tok : Fin numTokens,
                    (notifyCellWrites.put s.mem (sendHeadAddr numRanks s₀.val pc.1 d₀.val) (.of .int (-1 : Int))).cell
                      (sendHeadAddr numRanks s'.val tok.val d'.val) =
                    s.mem.cell (sendHeadAddr numRanks s'.val tok.val d'.val) := fun tok =>
                  DistState.cell_putCell_ne _ (fun e => by
                    obtain ⟨hs, -, hd⟩ := sendHeadAddr_inj d'.isLt d₀.isLt e
                    exact heq ⟨Fin.ext hs, Fin.ext hd⟩) _
                simp only [Function.update_of_ne hne_g]
                exact ⟨fun pc' hr => by
                    obtain ⟨h1, h2, h3⟩ := (hsd s' d').1 pc' hr
                    exact ⟨h1, h2, fun tok hlt' => ⟨fun hd => (hcell_ne tok).trans ((h3 tok hlt').1 hd),
                      fun hnd => (hcell_ne tok).trans ((h3 tok hlt').2 hnd)⟩⟩,
                  fun h' k' hw => by
                    obtain ⟨pc', h1, h2, h3, h4⟩ := (hsd s' d').2.1 h' k' hw
                    exact ⟨pc', h1, h2, h3, fun tok hlt' => ⟨fun hd => (hcell_ne tok).trans ((h4 tok hlt').1 hd),
                      fun hnd => (hcell_ne tok).trans ((h4 tok hlt').2 hnd)⟩⟩,
                  fun hn tok => ⟨fun hd => (hcell_ne tok).trans (((hsd s' d').2.2 hn tok).1 hd),
                    fun hnd => (hcell_ne tok).trans (((hsd s' d').2.2 hn tok).2 hnd)⟩⟩,
            fun o ho k p m hoacc => by
              simp only [List.mem_append, List.mem_singleton] at ho
              rcases ho with ho | rfl
              · exact hacc o ho k p m hoacc
              · simp [Occurrence.access, Event.accesses] at hoacc
                obtain ⟨-, rfl, -⟩ := hoacc
                exact ⟨s₀, d₀, curTok, rfl, rfl⟩⟩
    | deliver hout _ _ _ _ _ _ => rw [hp] at hout; simp at hout

theorem k25SendHead_drf (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens)
    (σ : DistState) : DRF (k25SendHeadLaunch numRanks numTokens R) σ := by
  intro sched f run
  have sl := k25SendHead_singleton numRanks numTokens R
  obtain ⟨-, -, hrun_hist, -⟩ := sl.run_invariants run
  have hinv := k25SendHeadInv_of_run numRanks numTokens R σ run
  rintro ⟨i, j, x, y, p, k, k', m, m', hij, hx, hy, haccx, haccy, -, -, hnohb⟩
  apply hnohb
  have hx_mem : x ∈ f.history := List.mem_of_getElem? hx
  have hy_mem : y ∈ f.history := List.mem_of_getElem? hy
  obtain ⟨s₁, d₁, t₁, rfl, hxown⟩ := hinv.2.2.2 x hx_mem k p m haccx
  obtain ⟨s₂, d₂, t₂, heq, hyown⟩ := hinv.2.2.2 y hy_mem k' _ m' haccy
  obtain ⟨hs, -, hd⟩ := sendHeadAddr_inj d₁.isLt d₂.isLt heq
  have hown : x.owner = y.owner := by
    rw [hxown, hyown, show s₁ = s₂ from Fin.ext hs, show d₁ = d₂ from Fin.ext hd]
  exact hb_of_program_order hx hy hij (hrun_hist x hx_mem).1 (hown ▸ (hrun_hist y hy_mem).1)

theorem k25SendHead_noFault (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens)
    (σ : DistState) {sched : Schedule} {f : Config K25SendHeadPC}
    (run : Run (k25SendHeadLaunch numRanks numTokens R)
      ((k25SendHeadLaunch numRanks numTokens R).initial σ) sched f) :
    ¬ Fault (k25SendHeadLaunch numRanks numTokens R) f := by
  have sl := k25SendHead_singleton numRanks numTokens R
  have hinv := k25SendHeadInv_of_run numRanks numTokens R σ run
  refine sl.noFault_of_waiting run fun a h k hat => ?_
  cases hsd : sendHeadGroup? numRanks a with
  | none => rw [hinv.1 a hsd] at hat; cases hat
  | some sd =>
    rcases sd with ⟨s, d⟩
    have ha := (sendHeadGroup?_eq_some_iff).mp hsd; subst ha
    obtain ⟨pc, hlt, -, hnx, -⟩ := (hinv.2.2.1 s d).2.1 h k hat
    by_cases hmem : d ∈ R.dest s ⟨pc.1, hlt⟩
    · simp only [k25SendHeadNext, hlt, dite_true, hmem, ite_true, Next.emitGroup.injEq] at hnx
      obtain ⟨rfl, -, -⟩ := hnx
      exact ⟨fun _ p _ hm => by
          simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm
          exact ⟨trivial, Or.inl rfl⟩,
        Or.inr (Or.inl ⟨_, .plain, _, rfl, rfl⟩)⟩
    · simp only [k25SendHeadNext, hlt, dite_true, hmem, ite_false, Next.emitGroup.injEq] at hnx
      obtain ⟨rfl, -, -⟩ := hnx
      exact ⟨fun _ p _ hm => by
          simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm
          exact ⟨trivial, Or.inl rfl⟩,
        Or.inr (Or.inl ⟨_, .plain, _, rfl, rfl⟩)⟩

theorem k25SendHead_canCompleteFromEveryPrefix (numRanks numTokens : Nat)
    (R : MoERouting numRanks numTokens) (σ : DistState) :
    CanCompleteFromEveryPrefix (k25SendHeadLaunch numRanks numTokens R) σ := by
  let l := k25SendHeadLaunch numRanks numTokens R
  have sl := k25SendHead_singleton numRanks numTokens R
  intro sched f run
  let remOne (c : Option (Cursor K25SendHeadPC)) : Nat :=
    match c with
    | none => 0
    | some (.ready pc) => 2 * (numTokens - pc.1) + 2
    | some (.waiting _ _ k) => 2 * (numTokens - (k []).1) + 3
  let meas (s : Config K25SendHeadPC) : Nat :=
    ∑ sd : Fin numRanks × Fin numRanks, remOne (s.pc (sendHeadGroup sd.1 sd.2))
  suffices hgo : ∀ m cs s, Run l (l.initial σ) cs s → meas s = m → ∃ rest g, Run l s rest g ∧ Complete g by
    exact hgo (meas f) sched f run rfl
  intro m
  induction m using Nat.strong_induction_on with
  | _ m ih =>
    intro cs s rs hm
    have hinv := k25SendHeadInv_of_run numRanks numTokens R σ rs
    have hp := sl.no_pending rs
    by_cases hdone : ∀ sd : Fin numRanks × Fin numRanks, s.pc (sendHeadGroup sd.1 sd.2) = none
    · refine ⟨[], s, .nil s, ⟨fun a => ?_, by simp [hp]⟩⟩
      cases hsd : sendHeadGroup? numRanks a with
      | none => exact hinv.1 a hsd
      | some sd => rw [(sendHeadGroup?_eq_some_iff).mp hsd]; exact hdone sd
    · push Not at hdone
      obtain ⟨⟨s₀, d₀⟩, hact⟩ := hdone
      cases hcur : s.pc (sendHeadGroup s₀ d₀) with
      | none => exact absurd hcur hact
      | some cursor =>
        cases cursor with
        | ready pc =>
          obtain ⟨hle, -, -⟩ := (hinv.2.2.1 s₀ d₀).1 pc hcur
          let s' := { s with
            history := s.history ++ [Occurrence.segment (sendHeadGroup s₀ d₀) ∅ ∅],
            pc := Function.update s.pc (sendHeadGroup s₀ d₀) (((l.program (sendHeadGroup s₀ d₀)).next pc s.mem).cursor) }
          have hmv : step l s (.agent (sendHeadGroup s₀ d₀)) s' := sl.step_segment rs hcur
          have rs' := Run.trans rs (.cons hmv (.nil s'))
          have hdec : remOne (s'.pc (sendHeadGroup s₀ d₀)) < remOne (s.pc (sendHeadGroup s₀ d₀)) := by
            simp only [s', Function.update_self, hcur, l, k25SendHeadLaunch, sendHeadGroup?_self, k25SendHeadNext]
            by_cases hlt : pc.1 < numTokens
            · by_cases hmem : d₀ ∈ R.dest s₀ ⟨pc.1, hlt⟩ <;>
                (simp only [hlt, dite_true, hmem, ite_true, ite_false, Next.cursor, remOne]; omega)
            · simp [hlt, Next.cursor, remOne]
          have hlt_meas : meas s' < m := by
            rw [← hm]
            apply Finset.sum_lt_sum
            · intro sd _
              by_cases hsd : sd = (s₀, d₀)
              · subst hsd; dsimp only; omega
              · have hne : sendHeadGroup sd.1 sd.2 ≠ sendHeadGroup s₀ d₀ := fun e => by
                  obtain ⟨h1, h2⟩ := sendHeadGroup_injective e; exact hsd (Prod.ext h1 h2)
                simp [s', Function.update_of_ne hne]
            · exact ⟨(s₀, d₀), Finset.mem_univ _, hdec⟩
          obtain ⟨rest, g, rrest, hcomp⟩ := ih (meas s') hlt_meas _ s' rs' rfl
          exact ⟨.agent (sendHeadGroup s₀ d₀) :: rest, g, .cons hmv rrest, hcomp⟩
        | waiting h t k =>
          obtain ⟨-, -, -, hwait⟩ := sl.run_invariants rs
          obtain ⟨-, rfl, -⟩ := hwait _ h t k hcur
          obtain ⟨pc, hlt, -, hnx, -⟩ := (hinv.2.2.1 s₀ d₀).2.1 h k hcur
          by_cases hmem : d₀ ∈ R.dest s₀ ⟨pc.1, hlt⟩
          · simp only [k25SendHeadNext, hlt, dite_true, hmem, ite_true, Next.emitGroup.injEq] at hnx
            obtain ⟨rfl, -, rfl⟩ := hnx
            let s' : Config K25SendHeadPC :=
              { mem := l.cells.put s.mem (sendHeadAddr numRanks s₀.val pc.1 d₀.val) (.of .int (pc.2 : Int)),
                history := s.history ++ [.issued (sendHeadGroup s₀ d₀)
                  ⟨sendHeadGroup s₀ d₀, .access .store (sendHeadAddr numRanks s₀.val pc.1 d₀.val) .plain,
                    .store (.of .int (pc.2 : Int))⟩],
                pending := s.pending,
                pc := Function.update s.pc (sendHeadGroup s₀ d₀) (some (.ready (pc.1 + 1, pc.2 + 1))) }
            have hmv : step l s (.agent (sendHeadGroup s₀ d₀)) s' :=
              sl.step_fire_singleton rs hcur
                (fun _ p _ hm => by simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm; exact ⟨trivial, Or.inl rfl⟩)
                (Fire.store _ _ _ _)
            have rs' := Run.trans rs (.cons hmv (.nil s'))
            have hdec : remOne (s'.pc (sendHeadGroup s₀ d₀)) < remOne (s.pc (sendHeadGroup s₀ d₀)) := by
              simp only [s', Function.update_self, hcur, remOne]; omega
            have hlt_meas : meas s' < m := by
              rw [← hm]
              apply Finset.sum_lt_sum
              · intro sd _
                by_cases hsd : sd = (s₀, d₀)
                · subst hsd; dsimp only; omega
                · have hne : sendHeadGroup sd.1 sd.2 ≠ sendHeadGroup s₀ d₀ := fun e => by
                    obtain ⟨h1, h2⟩ := sendHeadGroup_injective e; exact hsd (Prod.ext h1 h2)
                  simp [s', Function.update_of_ne hne]
              · exact ⟨(s₀, d₀), Finset.mem_univ _, hdec⟩
            obtain ⟨rest, g, rrest, hcomp⟩ := ih (meas s') hlt_meas _ s' rs' rfl
            exact ⟨.agent (sendHeadGroup s₀ d₀) :: rest, g, .cons hmv rrest, hcomp⟩
          · simp only [k25SendHeadNext, hlt, dite_true, hmem, ite_false, Next.emitGroup.injEq] at hnx
            obtain ⟨rfl, -, rfl⟩ := hnx
            let s' : Config K25SendHeadPC :=
              { mem := l.cells.put s.mem (sendHeadAddr numRanks s₀.val pc.1 d₀.val) (.of .int (-1 : Int)),
                history := s.history ++ [.issued (sendHeadGroup s₀ d₀)
                  ⟨sendHeadGroup s₀ d₀, .access .store (sendHeadAddr numRanks s₀.val pc.1 d₀.val) .plain,
                    .store (.of .int (-1 : Int))⟩],
                pending := s.pending,
                pc := Function.update s.pc (sendHeadGroup s₀ d₀) (some (.ready (pc.1 + 1, pc.2))) }
            have hmv : step l s (.agent (sendHeadGroup s₀ d₀)) s' :=
              sl.step_fire_singleton rs hcur
                (fun _ p _ hm => by simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm; exact ⟨trivial, Or.inl rfl⟩)
                (Fire.store _ _ _ _)
            have rs' := Run.trans rs (.cons hmv (.nil s'))
            have hdec : remOne (s'.pc (sendHeadGroup s₀ d₀)) < remOne (s.pc (sendHeadGroup s₀ d₀)) := by
              simp only [s', Function.update_self, hcur, remOne]; omega
            have hlt_meas : meas s' < m := by
              rw [← hm]
              apply Finset.sum_lt_sum
              · intro sd _
                by_cases hsd : sd = (s₀, d₀)
                · subst hsd; dsimp only; omega
                · have hne : sendHeadGroup sd.1 sd.2 ≠ sendHeadGroup s₀ d₀ := fun e => by
                    obtain ⟨h1, h2⟩ := sendHeadGroup_injective e; exact hsd (Prod.ext h1 h2)
                  simp [s', Function.update_of_ne hne]
              · exact ⟨(s₀, d₀), Finset.mem_univ _, hdec⟩
            obtain ⟨rest, g, rrest, hcomp⟩ := ih (meas s') hlt_meas _ s' rs' rfl
            exact ⟨.agent (sendHeadGroup s₀ d₀) :: rest, g, .cons hmv rrest, hcomp⟩

theorem k25SendHead_completes (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens)
    (σ : DistState) : Completes (k25SendHeadLaunch numRanks numTokens R) σ := by
  obtain ⟨sched, f, run, hcomp⟩ :=
    k25SendHead_canCompleteFromEveryPrefix numRanks numTokens R σ [] _ (.nil _)
  exact ⟨sched, f, run, hcomp, k25SendHead_drf numRanks numTokens R σ sched f run⟩

/-- Frame theorem for K25/K26 `send_head` writer: every cell outside region `"send_head"`
(including `recv_x`, `rank_prefix_matrix`, `recv_topk_idx`, `recv_topk_weights`, and all
channel control words) is preserved unchanged. -/
theorem k25SendHead_frame (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens)
    (σ : DistState) {sched : Schedule} {f : Config K25SendHeadPC}
    (run : Run (k25SendHeadLaunch numRanks numTokens R)
      ((k25SendHeadLaunch numRanks numTokens R).initial σ) sched f)
    {p : Addr} (hp : p.region.name ≠ "send_head") :
    f.mem.cell p = σ.cell p :=
  (k25SendHeadInv_of_run numRanks numTokens R σ run).2.1 p hp

/-- `ImplementsAll` for K25/K26 `send_head` writer: from ANY initial state `σ` with
`σ.numRanks = numRanks` (NO `InitSendHeadNeg` premise; models `torch.empty` at `DD:841`!),
EVERY complete run ends in `PostDispatchSendHeadState numRanks numTokens R f.mem` AND preserves
every non-`send_head` cell! -/
theorem k25SendHead_implementsAll (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens)
    (σ : DistState) (hnum : σ.numRanks = numRanks) :
    ImplementsAll (k25SendHeadLaunch numRanks numTokens R) σ
      (fun f => PostDispatchSendHeadState numRanks numTokens R f.mem ∧
        ∀ p, p.region.name ≠ "send_head" → f.mem.cell p = σ.cell p) := by
  refine ⟨⟨k25SendHead_soundLaunch numRanks numTokens R,
    k25SendHead_drf numRanks numTokens R σ,
    fun _ _ run => k25SendHead_noFault numRanks numTokens R σ run⟩, ?_⟩
  intro sched f run hcomp
  have sl := k25SendHead_singleton numRanks numTokens R
  have hinv := k25SendHeadInv_of_run numRanks numTokens R σ run
  refine ⟨⟨(sl.run_invariants run).2.1.trans hnum, fun s t d => ?_⟩, hinv.2.1⟩
  have hdone := (hinv.2.2.1 s d).2.2 (hcomp.1 (sendHeadGroup s d)) t
  exact ⟨hdone.1, fun hnd => ⟨-1, by omega, hdone.2 hnd⟩⟩

/-- Bundled unconditional S4 correctness theorem for K25/K26 `send_head` writer
(`DD:347–349`, `DD:616`, `DD:841`), fully symbolic in `numRanks`, `numTokens`, and `R`,
requiring ONLY `σ.numRanks = numRanks` (no `InitSendHeadNeg` premise). -/
theorem k25SendHead_correct (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens)
    (σ : DistState) (hnum : σ.numRanks = numRanks) :
    SoundLaunch (k25SendHeadLaunch numRanks numTokens R) ∧
    DRF (k25SendHeadLaunch numRanks numTokens R) σ ∧
    (∀ sched f, Run (k25SendHeadLaunch numRanks numTokens R)
      ((k25SendHeadLaunch numRanks numTokens R).initial σ) sched f →
      ¬ Fault (k25SendHeadLaunch numRanks numTokens R) f) ∧
    CanCompleteFromEveryPrefix (k25SendHeadLaunch numRanks numTokens R) σ ∧
    Completes (k25SendHeadLaunch numRanks numTokens R) σ ∧
    ImplementsAll (k25SendHeadLaunch numRanks numTokens R) σ
      (fun f => PostDispatchSendHeadState numRanks numTokens R f.mem ∧
        ∀ p, p.region.name ≠ "send_head" → f.mem.cell p = σ.cell p) :=
  ⟨k25SendHead_soundLaunch numRanks numTokens R,
   k25SendHead_drf numRanks numTokens R σ,
   fun _ _ run => k25SendHead_noFault numRanks numTokens R σ run,
   k25SendHead_canCompleteFromEveryPrefix numRanks numTokens R σ,
   k25SendHead_completes numRanks numTokens R σ,
   k25SendHead_implementsAll numRanks numTokens R σ hnum⟩

/-- Concrete initial state with all `send_head` cells initialized to `-1 : Int`
(used by `NotifyCombineContract.neg_k27_without_k25_fails_afterNotify`). -/
def mkNegSendHeadState (numRanks : Nat) : DistState :=
  mkNotifyState numRanks (fun p => if p.region.name = "send_head" then .of .int (-1) else .of .nat 0)

theorem mkNegSendHeadState_initNeg (numRanks numTokens : Nat) :
    InitSendHeadNeg numRanks numTokens (mkNegSendHeadState numRanks) :=
  fun _ _ _ => ⟨-1, by omega, by simp [mkNegSendHeadState, mkNotifyState, sendHeadAddr]⟩

/-- Concrete uninitialized (`torch.empty`, `DD:841`) initial state with positive garbage (`999`)
in every `send_head` cell, witnessing that `k25SendHeadLaunch` genuinely overwrites unrouted
entries with `-1` without needing `InitSendHeadNeg`. -/
def mkGarbageSendHeadState (numRanks : Nat) : DistState :=
  mkNotifyState numRanks (fun p => if p.region.name = "send_head" then .of .int 999 else .of .nat 0)

/-- Premise satisfiability witness for `k25SendHead_correct` (from garbage `999` `send_head`). -/
theorem k25SendHead_premises_satisfiable :
    ∃ (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens) (σ : DistState),
      σ.numRanks = numRanks ∧
      ImplementsAll (k25SendHeadLaunch numRanks numTokens R) σ
        (fun f => PostDispatchSendHeadState numRanks numTokens R f.mem ∧
          ∀ p, p.region.name ≠ "send_head" → f.mem.cell p = σ.cell p) :=
  ⟨2, 2, sampleRouting, mkGarbageSendHeadState 2, rfl,
    k25SendHead_implementsAll 2 2 sampleRouting (mkGarbageSendHeadState 2) rfl⟩

example :
    ImplementsAll (k25SendHeadLaunch 2 2 sampleRouting) (mkGarbageSendHeadState 2)
      (fun f => PostDispatchSendHeadState 2 2 sampleRouting f.mem ∧
        ∀ p, p.region.name ≠ "send_head" → f.mem.cell p = (mkGarbageSendHeadState 2).cell p) :=
  (k25SendHead_correct 2 2 sampleRouting (mkGarbageSendHeadState 2) rfl).2.2.2.2.2

/-! ## 6. Direct Bridge to `#2613` Parametric K25 and K26 Contracts -/

/-- Exact route-count equality linking `NotifyRepairContract.count P.routing` to `#2613`'s
`P.routeLen` for every symbolic `P : Parametric.DispatchParams`. -/
theorem count_dispatchParams_eq_routeLen (P : Parametric.DispatchParams)
    (s d : Fin P.numRanks) :
    count P.routing s d = P.routeLen s d := by
  unfold count pos Parametric.DispatchParams.routeLen Parametric.DispatchParams.routeTokens
  have hnd : ((List.finRange P.numTokens).filter (fun t => P.tokenToRank s t d)).Nodup :=
    (List.nodup_finRange P.numTokens).filter _
  rw [← List.toFinset_card_of_nodup hnd]
  congr 1
  ext t
  simp [P.mem_routing_dest]

/-- Exact exclusive prefix-sum equality linking `NotifyRepairContract.prefixSum P.routing` to
`#2613`'s `P.startOffset` for every symbolic `P : Parametric.DispatchParams`. -/
theorem prefixSum_dispatchParams_eq_startOffset (P : Parametric.DispatchParams)
    (s d : Fin P.numRanks) :
    prefixSum P.routing s.val d = P.startOffset s d := by
  unfold prefixSum Parametric.DispatchParams.startOffset
  refine Finset.sum_congr (by ext x; simp) fun x _ => ?_
  exact count_dispatchParams_eq_routeLen P x d

/-- Exact inclusive prefix-sum equality linking `NotifyRepairContract.endOffset P.routing` to
`#2613`'s `P.endOffset` for every symbolic `P : Parametric.DispatchParams`. -/
theorem endOffset_dispatchParams_eq_endOffset (P : Parametric.DispatchParams)
    (s d : Fin P.numRanks) :
    endOffset P.routing s d = P.endOffset s d := by
  rw [endOffset_eq_prefixSum_succ, prefixSum_succ P.routing s.val s.isLt d]
  simp only [Fin.eta]
  rw [prefixSum_dispatchParams_eq_startOffset, count_dispatchParams_eq_routeLen]
  rfl

/-- Bridge from `NotifyRepairContract.RingChannelZero` to `#2613`'s `Parametric.RingChannelZero`
(address formulas are definitionally identical). -/
theorem ringChannelZero_to_parametric {numRanks : Nat} {σ : DistState}
    (h : RingChannelZero numRanks σ) :
    Parametric.RingChannelZero numRanks σ where
  startOffZero s d := (h s d).1
  endOffZero s d := (h s d).2.1
  tailZero s d := (h s d).2.2.2
  headZero s d := (h s d).2.2.1

/-- Bridge from `NotifyRepairContract.AfterNotifyDispatchState` to `#2613`'s
`Parametric.AfterNotifyDispatchState P`. -/
theorem afterNotifyDispatchState_to_parametric (P : Parametric.DispatchParams)
    {σ : DistState} (h : AfterNotifyDispatchState P.numRanks P.numTokens P.routing σ) :
    Parametric.AfterNotifyDispatchState P σ where
  numRanksEq := h.1
  channelZero := ringChannelZero_to_parametric h.2.1
  rankPrefix s d :=
    (h.2.2 s d).trans (congrArg (MemCell.of .nat) (endOffset_dispatchParams_eq_endOffset P s d))

/-- **Direct K23 → `#2613` K25 discharge:** EVERY complete run of repaired K23 from ANY initial
state `σ₀` with `σ₀.numRanks = P.numRanks` directly satisfies `#2613`'s
`Parametric.AfterNotifyDispatchState P f.mem`. -/
theorem repairedK23_discharges_parametricDispatch (P : Parametric.DispatchParams)
    (σ₀ : DistState) (hnum : σ₀.numRanks = P.numRanks) :
    ImplementsAll (repairedK23Launch P.numRanks P.numTokens P.routing repairedNotifyVariant) σ₀
      (fun f => Parametric.AfterNotifyDispatchState P f.mem) := by
  have h := repairedK23_implementsAll P.numRanks P.numTokens P.routing σ₀ hnum
  exact ⟨h.1, fun sched f run hcomp => afterNotifyDispatchState_to_parametric P (h.2 sched f run hcomp)⟩

/-- **Repaired K23 → K25 end-to-end premise drop (`#2599` discharging `#2613`):**
starting from ANY initial state `σ₀` with `σ₀.numRanks = P.numRanks`, after ANY complete run of
repaired K23, `#2613`'s full symbolic K25 theorem `Parametric.parametricDispatch_correct P f.mem`
holds with ZERO `AfterNotifyDispatchState` premise remaining. -/
theorem repairedK23_parametricDispatch_correct (P : Parametric.DispatchParams)
    (σ₀ : DistState) (hnum : σ₀.numRanks = P.numRanks)
    {sched : Schedule} {f : Config K23PC}
    (run : Run (repairedK23Launch P.numRanks P.numTokens P.routing repairedNotifyVariant)
      ((repairedK23Launch P.numRanks P.numTokens P.routing repairedNotifyVariant).initial σ₀) sched f)
    (hcomp : Complete f) :
    SoundLaunch (Parametric.parametricDispatchLaunch P Parametric.repairedRingVariant) ∧
    DRF (Parametric.parametricDispatchLaunch P Parametric.repairedRingVariant) f.mem ∧
    (∀ s' g',
      Run (Parametric.parametricDispatchLaunch P Parametric.repairedRingVariant)
        ((Parametric.parametricDispatchLaunch P Parametric.repairedRingVariant).initial f.mem) s' g' →
      ¬ Fault (Parametric.parametricDispatchLaunch P Parametric.repairedRingVariant) g') ∧
    CanCompleteFromEveryPrefix (Parametric.parametricDispatchLaunch P Parametric.repairedRingVariant) f.mem ∧
    Completes (Parametric.parametricDispatchLaunch P Parametric.repairedRingVariant) f.mem ∧
    ImplementsAll (Parametric.parametricDispatchLaunch P Parametric.repairedRingVariant) f.mem
      (Parametric.K25DispatchPost P f.mem) :=
  Parametric.parametricDispatch_correct P f.mem
    ((repairedK23_discharges_parametricDispatch P σ₀ hnum).2 sched f run hcomp)

private theorem not_isChannelCtrlAddr_of_not_isControlAddr (numRanks : Nat) {p : Addr}
    (h : ¬ Parametric.IsControlAddr p) : ¬ IsChannelCtrlAddr numRanks p := by
  rintro ⟨s, d, slot, rfl⟩
  apply h
  fin_cases slot <;> simp [Parametric.IsControlAddr, ctrlAddr, startOff, endOff, headAddr, tailAddr]

/-- **Direct K24 → `#2613` K26 discharge (from arbitrary cached metadata + dirty control words):**
EVERY complete run of repaired K24 from any `σ₀` holding cached `rank_prefix_matrix`,
`recv_topk_idx`, and `recv_topk_weights` (with arbitrary/dirty channel control words) directly
satisfies `#2613`'s `Parametric.AfterNotifyCachedDispatchState P f.mem`. -/
theorem repairedK24_discharges_parametricCachedDispatch (P : Parametric.DispatchParams)
    (σ₀ : DistState) (hnum : σ₀.numRanks = P.numRanks)
    (hRankPrefix : ∀ s d : Fin P.numRanks,
      σ₀.cell (Parametric.rankPrefixAddr s.val d.val) = .of .nat (P.endOffset s d))
    (hTopkIdx : ∀ s d : Fin P.numRanks, ∀ k (hk : k < P.routeLen s d) (j : Fin P.topK),
      σ₀.cell (Parametric.recvTopkIdxAddr d.val (P.startOffset s d + k) j.val) =
        .of .int (P.localExpertIdx s (P.routeToken s d k hk) d j))
    (hTopkWt : ∀ s d : Fin P.numRanks, ∀ k (hk : k < P.routeLen s d) (j : Fin P.topK),
      σ₀.cell (Parametric.recvTopkWeightAddr d.val (P.startOffset s d + k) j.val) =
        MemCell.real (P.localExpertWeight s (P.routeToken s d k hk) d j)) :
    ImplementsAll (repairedK24Launch P.numRanks repairedNotifyVariant) σ₀
      (fun f => Parametric.AfterNotifyCachedDispatchState P f.mem) := by
  have h := repairedK24_implementsAll_frame P.numRanks σ₀ hnum
  refine ⟨h.1, fun sched f run hcomp => ?_⟩
  rcases h.2 sched f run hcomp with ⟨hranks, hzero, hRP, hIdx, hWt⟩
  exact
    { numRanksEq := hranks
      channelZero := ringChannelZero_to_parametric hzero
      cachedRankPrefix := fun s d => (hRP s d).trans (hRankPrefix s d)
      cachedRecvTopkIdx := fun s d k hk j => (hIdx d (P.startOffset s d + k) j.val).trans (hTopkIdx s d k hk j)
      cachedRecvTopkWeight := fun s d k hk j => (hWt d (P.startOffset s d + k) j.val).trans (hTopkWt s d k hk j) }

/-- **Repaired K24 → K26 end-to-end premise drop (`#2599` discharging `#2613`):**
after ANY complete run of repaired K24 from cached metadata (with arbitrary dirty channel control
words), `#2613`'s full symbolic K26 theorem `Parametric.parametricCachedDispatch_correct P f.mem`
holds with ZERO `AfterNotifyCachedDispatchState` premise remaining. -/
theorem repairedK24_parametricCachedDispatch_correct (P : Parametric.DispatchParams)
    (σ₀ : DistState) (hnum : σ₀.numRanks = P.numRanks)
    (hRankPrefix : ∀ s d : Fin P.numRanks,
      σ₀.cell (Parametric.rankPrefixAddr s.val d.val) = .of .nat (P.endOffset s d))
    (hTopkIdx : ∀ s d : Fin P.numRanks, ∀ k (hk : k < P.routeLen s d) (j : Fin P.topK),
      σ₀.cell (Parametric.recvTopkIdxAddr d.val (P.startOffset s d + k) j.val) =
        .of .int (P.localExpertIdx s (P.routeToken s d k hk) d j))
    (hTopkWt : ∀ s d : Fin P.numRanks, ∀ k (hk : k < P.routeLen s d) (j : Fin P.topK),
      σ₀.cell (Parametric.recvTopkWeightAddr d.val (P.startOffset s d + k) j.val) =
        MemCell.real (P.localExpertWeight s (P.routeToken s d k hk) d j))
    {sched : Schedule} {f : Config K24PC}
    (run : Run (repairedK24Launch P.numRanks repairedNotifyVariant)
      ((repairedK24Launch P.numRanks repairedNotifyVariant).initial σ₀) sched f)
    (hcomp : Complete f) :
    SoundLaunch (Parametric.parametricCachedDispatchLaunch P Parametric.repairedRingVariant) ∧
    DRF (Parametric.parametricCachedDispatchLaunch P Parametric.repairedRingVariant) f.mem ∧
    (∀ s' g',
      Run (Parametric.parametricCachedDispatchLaunch P Parametric.repairedRingVariant)
        ((Parametric.parametricCachedDispatchLaunch P Parametric.repairedRingVariant).initial f.mem) s' g' →
      ¬ Fault (Parametric.parametricCachedDispatchLaunch P Parametric.repairedRingVariant) g') ∧
    CanCompleteFromEveryPrefix (Parametric.parametricCachedDispatchLaunch P Parametric.repairedRingVariant) f.mem ∧
    Completes (Parametric.parametricCachedDispatchLaunch P Parametric.repairedRingVariant) f.mem ∧
    ImplementsAll (Parametric.parametricCachedDispatchLaunch P Parametric.repairedRingVariant) f.mem
      (Parametric.K26CachedDispatchPost P f.mem) :=
  Parametric.parametricCachedDispatch_correct P f.mem
    ((repairedK24_discharges_parametricCachedDispatch P σ₀ hnum hRankPrefix hTopkIdx hTopkWt).2
      sched f run hcomp)

/-- **K25 → repaired K24 → `#2613` K26 handoff discharge:** starting from ANY complete K25
post-state `f25` (`Parametric.K25DispatchPost P σ_k25 f25` with `f25.mem.numRanks = P.numRanks`),
EVERY complete run of repaired K24 directly satisfies
`Parametric.AfterNotifyCachedDispatchState (P.withPayload newPayload) f24.mem` for ANY new real
payload `newPayload`. -/
theorem k25_then_repairedK24_discharges_parametricCachedDispatch
    (P : Parametric.DispatchParams) (σ_k25 : DistState)
    (newPayload : Fin P.numRanks → Fin P.numTokens → ℝ)
    {f25 : Config Parametric.RingPC}
    (hK25 : Parametric.K25DispatchPost P σ_k25 f25)
    (hnum : f25.mem.numRanks = P.numRanks) :
    ImplementsAll (repairedK24Launch P.numRanks repairedNotifyVariant) f25.mem
      (fun f24 => Parametric.AfterNotifyCachedDispatchState (P.withPayload newPayload) f24.mem) := by
  have h := repairedK24_implementsAll_frame P.numRanks f25.mem hnum
  refine ⟨h.1, fun sched f24 run hcomp => ?_⟩
  rcases h.2 sched f24 run hcomp with ⟨hranks, hzero, -, -, -⟩
  exact Parametric.k25_post_rezero_satisfies_afterNotifyCached P σ_k25 f24.mem newPayload hK25
    hranks (ringChannelZero_to_parametric hzero)
    (fun p hp => repairedK24_frame P.numRanks f25.mem run
      (not_isChannelCtrlAddr_of_not_isControlAddr P.numRanks hp))

/-- **K25 → repaired K24 → K26 end-to-end correctness (`#2599` discharging `#2613`):**
starting from ANY complete K25 post-state `f25`, after ANY complete run of repaired K24, `#2613`'s
full symbolic K26 theorem holds for ANY new payload `newPayload` with ZERO remaining
`AfterNotifyCachedDispatchState` premise. -/
theorem k25_then_repairedK24_parametricCachedDispatch_correct
    (P : Parametric.DispatchParams) (σ_k25 : DistState)
    (newPayload : Fin P.numRanks → Fin P.numTokens → ℝ)
    {f25 : Config Parametric.RingPC}
    (hK25 : Parametric.K25DispatchPost P σ_k25 f25)
    (hnum : f25.mem.numRanks = P.numRanks)
    {sched : Schedule} {f24 : Config K24PC}
    (run : Run (repairedK24Launch P.numRanks repairedNotifyVariant)
      ((repairedK24Launch P.numRanks repairedNotifyVariant).initial f25.mem) sched f24)
    (hcomp : Complete f24) :
    SoundLaunch (Parametric.parametricCachedDispatchLaunch (P.withPayload newPayload) Parametric.repairedRingVariant) ∧
    DRF (Parametric.parametricCachedDispatchLaunch (P.withPayload newPayload) Parametric.repairedRingVariant) f24.mem ∧
    (∀ s' g',
      Run (Parametric.parametricCachedDispatchLaunch (P.withPayload newPayload) Parametric.repairedRingVariant)
        ((Parametric.parametricCachedDispatchLaunch (P.withPayload newPayload) Parametric.repairedRingVariant).initial f24.mem) s' g' →
      ¬ Fault (Parametric.parametricCachedDispatchLaunch (P.withPayload newPayload) Parametric.repairedRingVariant) g') ∧
    CanCompleteFromEveryPrefix (Parametric.parametricCachedDispatchLaunch (P.withPayload newPayload) Parametric.repairedRingVariant) f24.mem ∧
    Completes (Parametric.parametricCachedDispatchLaunch (P.withPayload newPayload) Parametric.repairedRingVariant) f24.mem ∧
    ImplementsAll (Parametric.parametricCachedDispatchLaunch (P.withPayload newPayload) Parametric.repairedRingVariant) f24.mem
      (Parametric.K26CachedDispatchPost (P.withPayload newPayload) f24.mem) :=
  Parametric.parametricCachedDispatch_correct (P.withPayload newPayload) f24.mem
    ((k25_then_repairedK24_discharges_parametricCachedDispatch P σ_k25 newPayload hK25 hnum).2
      sched f24 run hcomp)

/-- Premise satisfiability witness for the direct `#2613` bridges (`repairedK23` → K25 and
`repairedK24` from dirty channel control words → K26) on `Parametric.twoRankFixtureParams`. -/
theorem repairedK23_repairedK24_parametric_premises_satisfiable :
    ∃ (P : Parametric.DispatchParams) (σ₀ : DistState)
      (sched23 : Schedule) (f23 : Config K23PC),
      Run (repairedK23Launch P.numRanks P.numTokens P.routing repairedNotifyVariant)
        ((repairedK23Launch P.numRanks P.numTokens P.routing repairedNotifyVariant).initial σ₀)
        sched23 f23 ∧
      Complete f23 ∧
      Parametric.AfterNotifyDispatchState P f23.mem ∧
      (∃ (σ_dirty : DistState) (sched24 : Schedule) (f24 : Config K24PC),
        σ_dirty.cell (Parametric.tailAddr 0 1) = .of .nat 42 ∧
        Run (repairedK24Launch P.numRanks repairedNotifyVariant)
          ((repairedK24Launch P.numRanks repairedNotifyVariant).initial σ_dirty)
          sched24 f24 ∧
        Complete f24 ∧
        Parametric.AfterNotifyCachedDispatchState P f24.mem) := by
  let P := Parametric.twoRankFixtureParams
  let σ₀ := mkNotifyState P.numRanks (fun _ => .of .nat 0)
  obtain ⟨sched23, f23, run23, hcomp23, -⟩ := repairedK23_completes P.numRanks P.numTokens P.routing σ₀
  have hAfter23 : Parametric.AfterNotifyDispatchState P f23.mem :=
    (repairedK23_discharges_parametricDispatch P σ₀ rfl).2 sched23 f23 run23 hcomp23
  let σ_base := Parametric.witnessCachedDispatchState P σ₀
  let σ_dirty : DistState :=
    { numRanks := P.numRanks
      cell := fun p =>
        if p.region = "channel_start_offset" ∨ p.region = "channel_end_offset" ∨
           p.region = "channel_head_idx" ∨ p.region = "channel_tail_idx" then .of .nat 42
        else σ_base.cell p
      context := σ₀.context }
  have hBase := Parametric.afterNotifyCachedDispatch_satisfiable P σ₀
  obtain ⟨sched24, f24, run24, hcomp24, -⟩ := repairedK24_completes P.numRanks σ_dirty
  have hAfter24 : Parametric.AfterNotifyCachedDispatchState P f24.mem :=
    (repairedK24_discharges_parametricCachedDispatch P σ_dirty rfl
      (fun s d => by
        have := hBase.cachedRankPrefix s d
        simpa [σ_dirty, Parametric.rankPrefixAddr] using this)
      (fun s d k hk j => by
        have := hBase.cachedRecvTopkIdx s d k hk j
        simpa [σ_dirty, Parametric.recvTopkIdxAddr] using this)
      (fun s d k hk j => by
        have := hBase.cachedRecvTopkWeight s d k hk j
        simpa [σ_dirty, Parametric.recvTopkWeightAddr] using this)).2 sched24 f24 run24 hcomp24
  exact ⟨P, σ₀, sched23, f23, run23, hcomp23, hAfter23,
    σ_dirty, sched24, f24, by simp [σ_dirty, Parametric.tailAddr], run24, hcomp24, hAfter24⟩

/-- Exact link between `repairedBarrierBlocksLower` and K23 barrier 1 (`DD:70`, epoch 1):
for any `0 < numRanks` and `r : Fin numRanks`, `repairedBarrierBlocksLower` returns the exact
`.bump` and `.wait` events emitted by `repairedK23Launch` at `.barrier1Arrive` and `.barrier1Wait`. -/
theorem repairedK23_barrier1_matches_lower (numRanks numTokens : Nat) (hpos : 0 < numRanks)
    (R : MoERouting numRanks numTokens) (r : Fin numRanks) (w : Addr) :
    ∃ (b : Event) (wt : Event),
      repairedBarrierBlocksLower
        { issuer := notifyAgent r, cells := [], src := [], dst := [], word := w,
          key := 0, epoch := 1, count := numRanks } =
        some (.barrier b wt Bool.false) ∧
      k23Next numRanks numTokens R repairedNotifyVariant r .barrier1Arrive =
        .emitGroup ⟨notifyAgent r, b, .noValue⟩ [] (fun _ => .barrier1Wait) ∧
      k23Next numRanks numTokens R repairedNotifyVariant r .barrier1Wait =
        .emitGroup ⟨notifyAgent r, wt, .noValue⟩ [] (fun _ => .readPrefix 0 0) :=
  ⟨.bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩,
   .wait notifyBarrierCounter .ge (1 * numRanks) (.atomic .sys .acquire),
   by simp [repairedBarrierBlocksLower, notifyBarrierCounter, hpos],
   rfl, rfl⟩

/-- Exact link between `repairedBarrierBlocksLower` and K23 barrier 2 (`DD:99`, epoch 2):
for any `0 < numRanks` and `r : Fin numRanks`, `repairedBarrierBlocksLower` returns the exact
`.bump` and `.wait` events emitted by `repairedK23Launch` at `.barrier2Arrive` and `.barrier2Wait`. -/
theorem repairedK23_barrier2_matches_lower (numRanks numTokens : Nat) (hpos : 0 < numRanks)
    (R : MoERouting numRanks numTokens) (r : Fin numRanks) (w : Addr) :
    ∃ (b : Event) (wt : Event),
      repairedBarrierBlocksLower
        { issuer := notifyAgent r, cells := [], src := [], dst := [], word := w,
          key := 0, epoch := 2, count := numRanks } =
        some (.barrier b wt Bool.false) ∧
      k23Next numRanks numTokens R repairedNotifyVariant r .barrier2Arrive =
        .emitGroup ⟨notifyAgent r, b, .noValue⟩ [] (fun _ => .barrier2Wait) ∧
      k23Next numRanks numTokens R repairedNotifyVariant r .barrier2Wait =
        .emitGroup ⟨notifyAgent r, wt, .noValue⟩ [] (fun _ => .done) :=
  ⟨.bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩,
   .wait notifyBarrierCounter .ge (2 * numRanks) (.atomic .sys .acquire),
   by simp [repairedBarrierBlocksLower, notifyBarrierCounter, hpos],
   rfl, rfl⟩

/-- Exact link between `repairedBarrierBlocksLower` and K24 barrier (`DD:208`, epoch 1):
for any `0 < numRanks` and `r : Fin numRanks`, `repairedBarrierBlocksLower` returns the exact
`.bump` and `.wait` events emitted by `repairedK24Launch` at `.barrierArrive` and `.barrierWait`. -/
theorem repairedK24_barrier_matches_lower (numRanks : Nat) (hpos : 0 < numRanks)
    (withPeerProbe : Bool) (r : Fin numRanks) (w : Addr) :
    ∃ (b : Event) (wt : Event),
      repairedBarrierBlocksLower
        { issuer := notifyAgent r, cells := [], src := [], dst := [], word := w,
          key := 0, epoch := 1, count := numRanks } =
        some (.barrier b wt Bool.false) ∧
      k24Next numRanks repairedNotifyVariant withPeerProbe r .barrierArrive =
        .emitGroup ⟨notifyAgent r, b, .noValue⟩ [] (fun _ => .barrierWait) ∧
      k24Next numRanks repairedNotifyVariant withPeerProbe r .barrierWait =
        .emitGroup ⟨notifyAgent r, wt, .noValue⟩ [] (fun _ => if withPeerProbe then .peerProbe else .done) :=
  ⟨.bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩,
   .wait notifyBarrierCounter .ge (1 * numRanks) (.atomic .sys .acquire),
   by simp [repairedBarrierBlocksLower, notifyBarrierCounter, hpos],
   rfl, rfl⟩

end VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract
