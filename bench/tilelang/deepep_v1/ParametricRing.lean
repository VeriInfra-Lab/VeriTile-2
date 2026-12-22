import VeriTile.Dist.HB
import VeriTile.Dist.Judgment
import VeriTile.Dist.Slice
import VeriTile.Dist.Spec.MoE
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Nat.Pairing

/-! # Parametric DeepEP v1 Intranode Ring-Buffer S4 Engine (`#2598`)

Fully symbolic, kernel-checked S4 ring-buffer channel engine shared by:
- **K25** `dispatch_main` (`DD:270-516`) in `ParametricDispatchContract.lean`, and
- **K26** `cached_dispatch_main` (`DD:547-747`) in `CachedDispatchContract.lean`.

## All Parameters Are Symbolic Variables
`DispatchParams` makes every dimension and payload symbolic:
1. `numRanks : Nat` — arbitrary rank count,
2. `numTokens : Nat` — arbitrary tokens per rank,
3. `numExperts : Nat` — arbitrary expert count (block-owned per rank via `numLocalExperts = numExperts / numRanks`, `DD:261, 379–386`),
4. `topK : Nat` — arbitrary `top_k` (with arbitrary `topkIdx` / `topkWeight`),
5. `ringCap : Nat` with `hCap : 1 ≤ ringCap` — arbitrary positive ring capacity,
6. `payload : Fin numRanks → Fin numTokens → ℝ` — arbitrary real-valued token payloads.

## Architecture
- `RingSchema` abstracts the per-round fields copied across the `ringCap`-slot ring buffer
  (K25 transfers `2 + 2 * topK` fields: `recv_x`, `recv_src_idx`, `recv_topk_idx[0..topK-1]`,
  `recv_topk_weights[0..topK-1]`; K26 transfers `2` fields: `recv_x` and `recv_src_idx` only,
  preserving cached top-k cells via `ringLaunch_frame`).
- Every S4 theorem (`SoundLaunch`, `DRF`, `¬ Fault`, `CanCompleteFromEveryPrefix`, `Completes`,
  `ImplementsAll`, plus exact frame preservation) is proved unconditionally by induction over
  arbitrary `Run`s with zero `fin_cases`, zero `#guard`-only claims, no unproven obligations, and
  zero custom axioms.

## Fixed in this model
The following structural aspects of the pinned TileScale source (`DD:270–516`, `DD:547–747`) are
fixed or idealized in this S4 model:
- (a) `num_sms = 2` (one channel); `channel_prefix_matrix` is never read, and the per-channel
  token split (`DD:304`, `DD:313–325`) is absent.
- (b) `num_max_send_tokens = 1`; the room wait is `k + 1 - ringCap` (`DD:334–338` with chunk 1),
  and the tail is published once per token (`DD:410–418`).
- (c) One sender agent and one receiver agent per peer; the source has
  `num_warps_per_rank = 24 / num_ranks` warps (`DD:264`), interleaves tokens across them
  (`DD:346`, `DD:360`, `DD:467`, `DD:481–483`, `DD:493`), and joins with `T.sync_threads`
  (`DD:410`, `DD:461`, `DD:509`) and shared tail (`DD:445–462`).
- (d) The receiver takes one token per tail wait and emits one head store per token; the source
  drains a whole batch `tail - head` (`DD:466`, `DD:507–511`).
- (e) `hidden = 1` (each row is one real cell); the source moves `hidden` elements with
  `T.put_warp` (`DD:363–370`, `DD:471–478`); BF16 is modelled as an exact real (`ℝ`), and
  floating-point rounding waits for upstream work.
- (f) Counters are `Nat` and the offset sentinel code is `k + 1`; the source uses `int32` and
  `-k - 1` (`DD:314–316`, `DD:435–436`).
- (g) Not modelled: `send_head` (`DD:346–349`, K26 `DD:615–618`) and `recv_channel_offset`
  (`DD:437–438`, `DD:679–680`). Item 2.5 (`#2599`) needs `send_head` because `#2607`'s
  `AfterNotify.sendHead` takes its routed entries from these lines.
- (h) The receiver never reads `rank_prefix_matrix`; the source adds
  `rank_offset = rank_prefix_matrix[s - 1, d]` on the receiver (`DD:425`, `DD:441`), whereas this
  model writes the global `P.startOffset` from the sender (`startVal := P.startOffset`), so the S4
  proofs use `AfterNotifyDispatchState.rankPrefix` only for the frame clause.
- (i) Where this model is more general than the source: any `numRanks` (the source allows at most
  8, `buffer.py:57`, needing `768 / num_ranks` threads) and any `topK` (the source copies with
  `lane_id < num_topk`, `DD:377`, so at most 32).

## Link to Pinned Source (`#2610`)
No theorem links `parametricDispatchLaunch` / `parametricCachedDispatchLaunch` to the S4 launch of
`Kernels.lean` or to the pinned source; faithfulness rests on the cited `DD` lines. That link is
`#2610`. Unlike `#2607`, `SoundLaunch`, `DRF`, and `¬ Fault` are proved here for `N` agents
(covering `#2610`'s first bullet for dispatch). -/

namespace VeriTile.Bench.TileScaleDeepEPV1.Parametric

open scoped BigOperators
open VeriTile.Dist
open VeriTile.Triton (MemCell)

local instance (c : Cmp) (v n : Nat) : Decidable (c.holds v n) := by
  cases c <;> simp only [Cmp.holds] <;> infer_instance

private theorem or_skip2 {A B C : Prop} (h : C) : A ∨ B ∨ C :=
  Or.inr (Or.inr h)

private theorem or_fifth {P1 P2 P3 P4 P5 P6 : Prop} (h : P5) :
    P1 ∨ P2 ∨ P3 ∨ P4 ∨ P5 ∨ P6 :=
  or_skip2 (or_skip2 (Or.inl h))

/-! ## 1. Symbolic Dispatch Parameters and Canonical `MoERouting` / `MoERows` -/

/-- Fully symbolic parameter bundle for DeepEP v1 intranode dispatch (K25 and K26).
Every parameter is an unrestricted variable (with `1 ≤ ringCap`). -/
structure DispatchParams where
  /-- Number of ranks in the intranode domain (`WORLD_SIZE`). -/
  numRanks : Nat
  /-- Number of input tokens per rank. -/
  numTokens : Nat
  /-- Number of experts across the domain. -/
  numExperts : Nat
  /-- Number of top-k routing slots per token (`num_topk`). -/
  topK : Nat
  /-- Ring buffer capacity in slots per `(src, dst)` channel queue. -/
  ringCap : Nat
  /-- Ring buffer holds at least one slot (`ringCap ≥ 1`). -/
  hCap : 1 ≤ ringCap
  /-- Per-rank, per-token top-k expert selections (`none` models DeepEP's `-1` unselected slot). -/
  topkIdx : Fin numRanks → Fin numTokens → Fin topK → Option (Fin numExperts)
  /-- Per-rank, per-token top-k gate weights. -/
  topkWeight : Fin numRanks → Fin numTokens → Fin topK → ℝ
  /-- Arbitrary real-valued token payloads (`x`). -/
  payload : Fin numRanks → Fin numTokens → ℝ

namespace DispatchParams

/-- Number of local experts per rank (`num_local_experts = num_experts // num_ranks`, `DD:261`). -/
def numLocalExperts (P : DispatchParams) : Nat :=
  P.numExperts / P.numRanks

/-- Block expert ownership matching `[recv_expert_begin, recv_expert_end)` at `DD:379–386`:
rank `d` owns expert `e` iff `d * numLocalExperts ≤ e < (d + 1) * numLocalExperts`.
Experts `≥ numRanks * numLocalExperts` (or any expert when `numLocalExperts = 0`) are owned by
no rank, matching `DD:379–386`. -/
abbrev ownsExpert (P : DispatchParams) (d : Fin P.numRanks) (e : Fin P.numExperts) : Prop :=
  d.val * P.numLocalExperts ≤ e.val ∧ e.val < (d.val + 1) * P.numLocalExperts

/-- Boolean indicator `is_token_in_rank[s, t, d]`: true iff token `t` on rank `s`
selects at least one expert in rank `d`'s owned block `[recv_expert_begin, recv_expert_end)`. -/
def tokenToRank (P : DispatchParams) (s : Fin P.numRanks) (t : Fin P.numTokens)
    (d : Fin P.numRanks) : Bool :=
  (List.finRange P.topK).any fun k =>
    match P.topkIdx s t k with
    | some e => decide (P.ownsExpert d e)
    | none => false

theorem tokenToRank_eq_true (P : DispatchParams) (s : Fin P.numRanks) (t : Fin P.numTokens)
    (d : Fin P.numRanks) :
    P.tokenToRank s t d = true ↔
      ∃ k : Fin P.topK, ∃ e : Fin P.numExperts, P.topkIdx s t k = some e ∧ P.ownsExpert d e := by
  simp only [tokenToRank, List.any_eq_true, List.mem_finRange, true_and]
  constructor
  · rintro ⟨k, hk⟩
    cases h : P.topkIdx s t k with
    | none => simp [h] at hk
    | some e =>
      simp [h] at hk
      exact ⟨k, e, h, hk⟩
  · rintro ⟨k, e, hk, ho⟩
    exact ⟨k, by simp [hk, ho]⟩

/-- Frozen `MoERouting` induced by block expert ownership (`DD:261, 379–396`), `P.topkIdx`,
and `P.topkWeight`. -/
noncomputable def routing (P : DispatchParams) : MoERouting P.numRanks P.numTokens where
  dest s t := Finset.univ.filter fun d => P.tokenToRank s t d = true
  weight s t d :=
    ∑ k : Fin P.topK,
      match P.topkIdx s t k with
      | some e => if P.ownsExpert d e then P.topkWeight s t k else 0
      | none => 0

theorem mem_routing_dest (P : DispatchParams) (s : Fin P.numRanks) (t : Fin P.numTokens)
    (d : Fin P.numRanks) :
    d ∈ P.routing.dest s t ↔ P.tokenToRank s t d = true := by
  simp [routing]

/-- Ordered, deduplicated list of tokens on rank `s` routed to rank `d` (increasing token index,
matching `DD:342–375`). -/
def routeTokens (P : DispatchParams) (s d : Fin P.numRanks) : List (Fin P.numTokens) :=
  (List.finRange P.numTokens).filter fun t => P.tokenToRank s t d

theorem routeTokens_nodup (P : DispatchParams) (s d : Fin P.numRanks) :
    (P.routeTokens s d).Nodup :=
  (List.nodup_finRange P.numTokens).filter _

theorem mem_routeTokens (P : DispatchParams) (s d : Fin P.numRanks) (t : Fin P.numTokens) :
    t ∈ P.routeTokens s d ↔ d ∈ P.routing.dest s t := by
  simp [routeTokens, mem_routing_dest]

/-- Number of tokens sent on route `s → d`. -/
def routeLen (P : DispatchParams) (s d : Fin P.numRanks) : Nat :=
  (P.routeTokens s d).length

/-- The `k`-th token sent on route `s → d`. -/
def routeToken (P : DispatchParams) (s d : Fin P.numRanks) (k : Nat) (hk : k < P.routeLen s d) :
    Fin P.numTokens :=
  (P.routeTokens s d)[k]'hk

/-- Exclusive source-rank prefix offset on destination `d` (`channel_start_offset[s, d]`):
sum of `routeLen s' d` over all `s' < s`. -/
def startOffset (P : DispatchParams) (s d : Fin P.numRanks) : Nat :=
  ∑ s' ∈ Finset.univ.filter (fun s' : Fin P.numRanks => s' < s), P.routeLen s' d

/-- Inclusive source-rank prefix offset on destination `d` (`channel_end_offset[s, d]` /
`rank_prefix_matrix[s, d]`): `startOffset s d + routeLen s d`. -/
def endOffset (P : DispatchParams) (s d : Fin P.numRanks) : Nat :=
  P.startOffset s d + P.routeLen s d

theorem endOffset_le_startOffset_of_lt (P : DispatchParams) {s₁ s₂ : Fin P.numRanks}
    (d : Fin P.numRanks) (hlt : s₁ < s₂) :
    P.endOffset s₁ d ≤ P.startOffset s₂ d := by
  unfold endOffset startOffset
  have hNotMem : s₁ ∉ Finset.univ.filter (fun s' : Fin P.numRanks => s' < s₁) := by simp
  have hSub : insert s₁ (Finset.univ.filter (fun s' : Fin P.numRanks => s' < s₁)) ⊆
      Finset.univ.filter (fun s' : Fin P.numRanks => s' < s₂) := by
    intro x hx
    simp only [Finset.mem_insert, Finset.mem_filter, Finset.mem_univ, true_and] at hx ⊢
    rcases hx with rfl | hx
    · exact hlt
    · exact lt_trans hx hlt
  have hIns := Finset.sum_insert (f := fun s' => P.routeLen s' d) hNotMem
  have hLe := Finset.sum_le_sum_of_subset (f := fun s' => P.routeLen s' d) hSub
  calc
    (∑ s' ∈ Finset.univ.filter (fun s' : Fin P.numRanks => s' < s₁), P.routeLen s' d) + P.routeLen s₁ d
        = P.routeLen s₁ d + ∑ s' ∈ Finset.univ.filter (fun s' : Fin P.numRanks => s' < s₁), P.routeLen s' d := Nat.add_comm _ _
    _ = ∑ s' ∈ insert s₁ (Finset.univ.filter (fun s' : Fin P.numRanks => s' < s₁)), P.routeLen s' d := hIns.symm
    _ ≤ ∑ s' ∈ Finset.univ.filter (fun s' : Fin P.numRanks => s' < s₂), P.routeLen s' d := hLe

/-- Output row ranges `[startOffset s d, endOffset s d)` are pairwise disjoint across source ranks. -/
theorem row_range_disjoint (P : DispatchParams) (d s₁ s₂ : Fin P.numRanks) {k₁ k₂ : Nat}
    (hk₁ : k₁ < P.routeLen s₁ d) (hk₂ : k₂ < P.routeLen s₂ d)
    (hEq : P.startOffset s₁ d + k₁ = P.startOffset s₂ d + k₂) :
    s₁ = s₂ ∧ k₁ = k₂ := by
  rcases lt_trichotomy s₁ s₂ with hlt | rfl | hgt
  · have := P.endOffset_le_startOffset_of_lt d hlt
    unfold endOffset at this
    omega
  · exact ⟨rfl, by omega⟩
  · have := P.endOffset_le_startOffset_of_lt d hgt
    unfold endOffset at this
    omega

/-- Deterministic DeepEP v1 receive row assignment (`MoERows`): grouped by source rank `s`,
then increasing token index `t`. -/
def rows (P : DispatchParams) : MoERows P.numRanks P.numTokens :=
  fun d p =>
    ((List.finRange P.numRanks).find? fun s =>
      decide (P.startOffset s d ≤ p ∧ p < P.endOffset s d)).bind fun s =>
        ((P.routeTokens s d)[p - P.startOffset s d]?).map fun t => (s, t)

theorem rows_at (P : DispatchParams) (s d : Fin P.numRanks) (k : Nat) (hk : k < P.routeLen s d) :
    P.rows d (P.startOffset s d + k) = some (s, P.routeToken s d k hk) := by
  unfold rows
  have hFind :
      (List.finRange P.numRanks).find?
        (fun s' => decide (P.startOffset s' d ≤ P.startOffset s d + k ∧
          P.startOffset s d + k < P.endOffset s' d)) = some s := by
    have hMem : s ∈ List.finRange P.numRanks := List.mem_finRange s
    have hSat : decide (P.startOffset s d ≤ P.startOffset s d + k ∧
        P.startOffset s d + k < P.endOffset s d) = true := by
      simp [endOffset, hk]
    cases hF : (List.finRange P.numRanks).find?
        (fun s' => decide (P.startOffset s' d ≤ P.startOffset s d + k ∧
          P.startOffset s d + k < P.endOffset s' d)) with
    | none =>
      exact absurd hSat (by simpa using List.find?_eq_none.mp hF s hMem)
    | some s' =>
      have hSat' := List.find?_some hF
      simp only [decide_eq_true_eq, endOffset] at hSat'
      have hDisj := P.row_range_disjoint d s' s (k₁ := P.startOffset s d + k - P.startOffset s' d)
        (k₂ := k) (by omega) hk (by omega)
      rw [hDisj.1]
  rw [hFind]
  simp [routeToken, Nat.add_sub_cancel_left, hk]

theorem rows_eq_some_iff (P : DispatchParams) (d : Fin P.numRanks) (p : Nat)
    (s : Fin P.numRanks) (t : Fin P.numTokens) :
    P.rows d p = some (s, t) ↔
      ∃ (k : Nat) (hk : k < P.routeLen s d), p = P.startOffset s d + k ∧ P.routeToken s d k hk = t := by
  constructor
  · intro hp
    unfold rows at hp
    cases hF : (List.finRange P.numRanks).find?
        (fun s' => decide (P.startOffset s' d ≤ p ∧ p < P.endOffset s' d)) with
    | none => rw [hF] at hp; cases hp
    | some s' =>
      rw [hF] at hp
      have hSat := List.find?_some hF
      simp only [decide_eq_true_eq, endOffset] at hSat
      have hk : p - P.startOffset s' d < P.routeLen s' d := by omega
      simp only [Option.bind_some, List.getElem?_eq_getElem hk, Option.map_some,
        Option.some.injEq, Prod.mk.injEq] at hp
      rcases hp with ⟨rfl, rfl⟩
      exact ⟨p - P.startOffset s' d, hk, by omega, rfl⟩
  · rintro ⟨k, hk, rfl, rfl⟩
    exact P.rows_at s d k hk

/-- Canonical prefix-sum layout satisfies frozen `MoERouting.Assigns` for ALL symbolic
`numRanks`, `numTokens`, `numExperts`, `topK`, and `topkIdx`. -/
theorem rows_assigns (P : DispatchParams) : P.routing.Assigns P.rows where
  existsUnique_row s t d hd := by
    have hMem : t ∈ P.routeTokens s d := (P.mem_routeTokens s d t).mpr hd
    obtain ⟨k, hk, hGet⟩ := List.mem_iff_getElem.mp hMem
    refine ⟨P.startOffset s d + k, ?_, ?_⟩
    · dsimp only; rw [P.rows_at s d k hk]; exact congrArg (fun x => some (s, x)) hGet
    · intro p hp
      obtain ⟨k', hk', rfl, hGet'⟩ := (P.rows_eq_some_iff d p s t).mp hp
      have hEq : (P.routeTokens s d)[k']'hk' = (P.routeTokens s d)[k]'hk := hGet'.trans hGet.symm
      have hkEq : k' = k := ((List.Nodup.getElem_inj_iff (P.routeTokens_nodup s d)).mp hEq)
      rw [hkEq]
  mem_dest d p s t hp := by
    obtain ⟨k, hk, _, hGet⟩ := (P.rows_eq_some_iff d p s t).mp hp
    rw [← P.mem_routeTokens s d t, ← hGet]
    exact List.getElem_mem hk

/-- Input token tensor matching frozen `VeriTile.Dist.RankTensor`. -/
def tokens (P : DispatchParams) : RankTensor P.numRanks (Fin P.numTokens × Unit) :=
  fun s i => P.payload s i.1

/-- Filtered rank-local expert index delivered to rank `d` for slot `j` of token `(s, t)`:
`((e.val - d.val * P.numLocalExperts : Nat) : Int)` when `e ∈ [d * numLocalExperts, (d + 1) * numLocalExperts)`
(`DD:261, 379–385`), and `-1` otherwise (`DD:386`). -/
def localExpertIdx (P : DispatchParams) (s : Fin P.numRanks) (t : Fin P.numTokens)
    (d : Fin P.numRanks) (j : Fin P.topK) : Int :=
  match P.topkIdx s t j with
  | some e =>
    if P.ownsExpert d e then ((e.val - d.val * P.numLocalExperts : Nat) : Int) else -1
  | none => -1

/-- Filtered gate weight delivered to rank `d` for slot `j` of token `(s, t)`:
`topkWeight s t j` when `e ∈ [d * numLocalExperts, (d + 1) * numLocalExperts)`
(`DD:261, 379–396`), and `0` otherwise. -/
def localExpertWeight (P : DispatchParams) (s : Fin P.numRanks) (t : Fin P.numTokens)
    (d : Fin P.numRanks) (j : Fin P.topK) : ℝ :=
  match P.topkIdx s t j with
  | some e => if P.ownsExpert d e then P.topkWeight s t j else 0
  | none => 0

/-- The sum of the delivered per-slot weights on rank `d` equals `P.routing.weight s t d`. -/
theorem sum_localExpertWeight_eq_routing_weight (P : DispatchParams)
    (s : Fin P.numRanks) (t : Fin P.numTokens) (d : Fin P.numRanks) :
    ∑ j : Fin P.topK, P.localExpertWeight s t d j = P.routing.weight s t d :=
  rfl

end DispatchParams

/-! ## 2. Global Memory Addresses, Agents, and Disjointness -/

/-- Sender warp group for peer `d` inside even CTA `0` on rank `s` (`DD:306`, `DD:576`). -/
def senderGroup (s d : Nat) : Agent := .group ⟨s, [0]⟩ d

/-- Receiver warp group for source `s` inside odd CTA `1` on rank `d` (`DD:420`, `DD:663`). -/
def recvGroup (d s : Nat) : Agent := .group ⟨d, [1]⟩ s

theorem senderGroup_inj {s₁ d₁ s₂ d₂ : Nat} (h : senderGroup s₁ d₁ = senderGroup s₂ d₂) :
    s₁ = s₂ ∧ d₁ = d₂ := by
  simp [senderGroup] at h; exact h

theorem recvGroup_inj {d₁ s₁ d₂ s₂ : Nat} (h : recvGroup d₁ s₁ = recvGroup d₂ s₂) :
    d₁ = d₂ ∧ s₁ = s₂ := by
  simp [recvGroup] at h; exact h

theorem senderGroup_ne_recvGroup (s d d' s' : Nat) : senderGroup s d ≠ recvGroup d' s' := by
  simp [senderGroup, recvGroup]

-- Channel metadata buffers (4 zeroed per-route words established by K23/K24)
def startOff (src dst : Nat) : Addr := ⟨.global dst, "channel_start_offset", src⟩
def endOff (src dst : Nat) : Addr := ⟨.global dst, "channel_end_offset", src⟩
def tailAddr (src dst : Nat) : Addr := ⟨.global dst, "channel_tail_idx", src⟩
def headAddr (src dst : Nat) : Addr := ⟨.global dst, "channel_head_idx", src⟩

-- Prefix-matrix metadata buffer established by K23 and cached across K24/K26
def rankPrefixAddr (src dst : Nat) : Addr := ⟨.global dst, "rank_prefix_matrix", src⟩

-- Ring-buffer slot regions (matching DeepEP v1 buffer names)
def slotXAddr (src dst slot : Nat) : Addr :=
  ⟨.global dst, "channel_x_buffers", Nat.pair src slot⟩
def slotSrcIdxAddr (src dst slot : Nat) : Addr :=
  ⟨.global dst, "channel_src_idx_buffers", Nat.pair src slot⟩
def slotTopkIdxAddr (src dst slot j : Nat) : Addr :=
  ⟨.global dst, "channel_topk_idx_buffers", Nat.pair src (Nat.pair slot j)⟩
def slotTopkWeightAddr (src dst slot j : Nat) : Addr :=
  ⟨.global dst, "channel_topk_weights_buffers", Nat.pair src (Nat.pair slot j)⟩

-- Receive output buffer regions (matching DeepEP v1 output tensor names)
def recvXAddr (dst row : Nat) : Addr := ⟨.global dst, "recv_x", row⟩
def recvSrcIdxAddr (dst row : Nat) : Addr := ⟨.global dst, "recv_src_idx", row⟩
def recvTopkIdxAddr (dst row j : Nat) : Addr := ⟨.global dst, "recv_topk_idx", Nat.pair row j⟩
def recvTopkWeightAddr (dst row j : Nat) : Addr := ⟨.global dst, "recv_topk_weights", Nat.pair row j⟩

/-- Offset sentinel encoding (`k ↦ k + 1`, non-zero counterpart of `-k - 1` vs `0`). -/
def encodeOffset (k : Nat) : Nat := k + 1

/-- Offset sentinel decoding (`v ↦ v - 1`). -/
def decodeOffset (v : Nat) : Nat := v - 1

@[simp] theorem decodeOffset_encodeOffset (k : Nat) : decodeOffset (encodeOffset k) = k := by
  simp [decodeOffset, encodeOffset]

/-- Extract real value stored in a `MemCell` (defaulting to `0` if untyped). -/
noncomputable def readRealCell (c : MemCell) : ℝ :=
  match c.readAs .real with
  | some (some x) => x
  | _ => 0

@[simp] theorem readRealCell_real (x : ℝ) : readRealCell (MemCell.real x) = x := rfl

/-- Read the real-valued `recv_x` tensor out of a `DistState` for `numRanks` ranks. -/
noncomputable def recvXOfState (numRanks : Nat) (σ : DistState) : RankTensor numRanks (Nat × Unit) :=
  fun d i => readRealCell (σ.cell (recvXAddr d.val i.1))

theorem startOff_inj {s₁ d₁ s₂ d₂ : Nat} (h : startOff s₁ d₁ = startOff s₂ d₂) : s₁ = s₂ ∧ d₁ = d₂ := by
  simp [startOff] at h; exact ⟨h.2, h.1⟩

theorem endOff_inj {s₁ d₁ s₂ d₂ : Nat} (h : endOff s₁ d₁ = endOff s₂ d₂) : s₁ = s₂ ∧ d₁ = d₂ := by
  simp [endOff] at h; exact ⟨h.2, h.1⟩

theorem tailAddr_inj {s₁ d₁ s₂ d₂ : Nat} (h : tailAddr s₁ d₁ = tailAddr s₂ d₂) : s₁ = s₂ ∧ d₁ = d₂ := by
  simp [tailAddr] at h; exact ⟨h.2, h.1⟩

theorem headAddr_inj {s₁ d₁ s₂ d₂ : Nat} (h : headAddr s₁ d₁ = headAddr s₂ d₂) : s₁ = s₂ ∧ d₁ = d₂ := by
  simp [headAddr] at h; exact ⟨h.2, h.1⟩

/-! ## 3. Generic Parametric Ring-Buffer Schema & Protocol Variants -/

/-- Control-address predicate covering the 4 channel metadata words (`startOff`, `endOff`,
`tailAddr`, `headAddr`) of any `(src, dst)`. -/
def IsControlAddr (p : Addr) : Prop :=
  p.region = "channel_start_offset" ∨ p.region = "channel_end_offset" ∨
  p.region = "channel_tail_idx" ∨ p.region = "channel_head_idx"

/-- Schema instantiating the parametric ring-buffer engine for a concrete kernel (K25 or K26). -/
structure RingSchema where
  numRanks : Nat
  ringCap : Nat
  hCap : 1 ≤ ringCap
  numFields : Nat
  routeLen : Fin numRanks → Fin numRanks → Nat
  startVal : Fin numRanks → Fin numRanks → Nat
  /-- Slot address on rank `d` for route `s → d`, ring slot `slot`, field `f`. -/
  slotAddr : Nat → Nat → Nat → Fin numFields → Addr
  /-- Output address on rank `d` for output row `row`, field `f`. -/
  outAddr : Nat → Nat → Fin numFields → Addr
  /-- Exact `MemCell` payload transferred for route `(s, d)`, round `k`, field `f`. -/
  itemVal : Fin numRanks → Fin numRanks → Nat → Fin numFields → MemCell
  /-- Output ranges `[startVal s d, startVal s d + routeLen s d)` are pairwise disjoint per `d`. -/
  rowDisjoint : ∀ (d s₁ s₂ : Fin numRanks) {k₁ k₂ : Nat},
    k₁ < routeLen s₁ d → k₂ < routeLen s₂ d →
    startVal s₁ d + k₁ = startVal s₂ d + k₂ → s₁ = s₂ ∧ k₁ = k₂
  slotAddr_space : ∀ s d slot f, (slotAddr s d slot f).space = .global d
  outAddr_space : ∀ d row f, (outAddr d row f).space = .global d
  slotAddr_not_control : ∀ s d slot f, ¬ IsControlAddr (slotAddr s d slot f)
  outAddr_not_control : ∀ d row f, ¬ IsControlAddr (outAddr d row f)
  slotAddr_ne_outAddr : ∀ s d slot f d' row f', slotAddr s d slot f ≠ outAddr d' row f'
  slotAddr_inj : ∀ {s₁ d₁ slot₁ f₁ s₂ d₂ slot₂ f₂},
    slotAddr s₁ d₁ slot₁ f₁ = slotAddr s₂ d₂ slot₂ f₂ →
    s₁ = s₂ ∧ d₁ = d₂ ∧ slot₁ = slot₂ ∧ f₁ = f₂
  outAddr_inj : ∀ {d₁ row₁ f₁ d₂ row₂ f₂},
    outAddr d₁ row₁ f₁ = outAddr d₂ row₂ f₂ →
    d₁ = d₂ ∧ row₁ = row₂ ∧ f₁ = f₂

def RingSchema.endVal (S : RingSchema) (s d : Fin S.numRanks) : Nat :=
  S.startVal s d + S.routeLen s d

/-- Protocol variant knobs (positive repaired configuration + single-change negative controls). -/
structure RingVariant where
  /-- Enable `T.wait_ne(..., 0)` on cross-rank offsets (`DD:431, 433` / `DD:673, 675`). -/
  offsetWait : Bool := true
  /-- Enable `T.wait_ge(head, k + 1 - ringCap)` room wait before ring-slot reuse
  (`DD:334–338` / `DD:603–607`). -/
  roomWait : Bool := true
  /-- Mode of receiver `channel_head_idx` store (`DD:511` / `DD:740`):
  `.atomic .sys .release` in G2(a) `dispatch-release.patch`, `.atomic .sys .relaxed` unrepaired. -/
  headMode : Mode := .atomic .sys .release
  /-- Mode of receiver volatile offset load (`DD:432, 434` / `DD:674, 676`):
  `.atomic .sys .relaxed` in `dispatch-release.patch`, `.atomic .gpu .relaxed` unmodified (A7). -/
  offsetLdMode : Mode := .atomic .sys .relaxed
  /-- Symmetric heap accessibility across ranks (`false` triggers cross-rank fault). -/
  symmetric : Bool := true
  /-- Whether each peer group has an elected leader publishing `channel_tail_idx`
  (models K26's `T.shuffle_elect(96)` hazard at `DD:653` when a peer group gets 0 leaders). -/
  tailLeader : Bool := true
  deriving DecidableEq, Repr

def repairedRingVariant : RingVariant := {}
def droppedOffsetSyncRingVariant : RingVariant := { offsetWait := false }
def droppedRoomWaitRingVariant : RingVariant := { roomWait := false }
def unrepairedHeadModeRingVariant : RingVariant := { headMode := .atomic .sys .relaxed }
def unmodifiedOffsetLdRingVariant : RingVariant := { offsetLdMode := .atomic .gpu .relaxed }
def nonSymmetricRingVariant : RingVariant := { symmetric := false }
def missingTailLeaderRingVariant : RingVariant := { tailLeader := false }

/-! ## 4. Parametric Singleton-Event S4 Launch -/

/-- Program counter for sender and receiver warp groups in the parametric ring engine. -/
inductive RingPC where
  | sStartOff
  | sEndOff
  | sWaitHead (k : Nat)
  | sWriteField (k f : Nat)
  | sTail (k : Nat)
  | rWaitStart
  | rLdStart
  | rWaitEnd (off : Nat)
  | rLdEnd (off : Nat)
  | rWaitTail (off rem k : Nat)
  | rLdField (off rem k f : Nat)
  | rStOut (off rem k f : Nat) (val : MemCell)
  | rStHead (off rem k : Nat)
  | done

private def readNatD (v : Option MemCell) : Nat :=
  match v with
  | some c => (c.readAs .nat).getD 0
  | none => 0

private def sysRlx : Mode := .atomic .sys .relaxed
private def sysRel : Mode := .atomic .sys .release
private def sysAcq : Mode := .atomic .sys .acquire

private def stNat (a : Agent) (p : Addr) (m : Mode) (n : Nat) : Emission :=
  ⟨a, .access .store p m, .store (.of .nat n)⟩

private def stCell (a : Agent) (p : Addr) (m : Mode) (v : MemCell) : Emission :=
  ⟨a, .access .store p m, .store v⟩

private def ldCell (a : Agent) (p : Addr) (m : Mode) : Emission :=
  ⟨a, .access .load p m, .noValue⟩

private def waitNeZero (a : Agent) (p : Addr) : Emission :=
  ⟨a, .wait (.word p) .ne 0 sysAcq, .noValue⟩

private def waitGe (a : Agent) (p : Addr) (n : Nat) : Emission :=
  ⟨a, .wait (.word p) .ge n sysAcq, .noValue⟩

/-- Helper selecting the entry PC for sender round `k`. -/
def senderEnterRound (S : RingSchema) (v : RingVariant) (k : Nat) : RingPC :=
  if v.roomWait && decide (S.ringCap ≤ k) then
    .sWaitHead k
  else if 0 < S.numFields then
    .sWriteField k 0
  else
    .sTail k

/-- Singleton-event transitions for sender warp group `senderGroup s.val d.val`. -/
def ringSenderNext (S : RingSchema) (v : RingVariant) (s d : Fin S.numRanks) (a : Agent) :
    RingPC → Next RingPC
  | .sStartOff =>
    .emitGroup (stNat a (startOff s.val d.val) sysRlx (encodeOffset (S.startVal s d))) []
      (fun _ => .sEndOff)
  | .sEndOff =>
    .emitGroup (stNat a (endOff s.val d.val) sysRlx (encodeOffset (S.endVal s d))) []
      (fun _ => if 0 < S.routeLen s d then senderEnterRound S v 0 else .done)
  | .sWaitHead k =>
    .emitGroup (waitGe a (headAddr s.val d.val) (k + 1 - S.ringCap)) []
      (fun _ => if 0 < S.numFields then .sWriteField k 0 else .sTail k)
  | .sWriteField k f =>
    if hf : f < S.numFields then
      .emitGroup
        (stCell a (S.slotAddr s.val d.val (k % S.ringCap) ⟨f, hf⟩) .plain
          (S.itemVal s d k ⟨f, hf⟩)) []
        (fun _ => if f + 1 < S.numFields then .sWriteField k (f + 1) else .sTail k)
    else
      .finish
  | .sTail k =>
    if v.tailLeader then
      .emitGroup (stNat a (tailAddr s.val d.val) sysRel (k + 1)) []
        (fun _ => if k + 1 < S.routeLen s d then senderEnterRound S v (k + 1) else .done)
    else
      .finish
  | _ => .finish

/-- Singleton-event transitions for receiver warp group `recvGroup d.val s.val`. -/
def ringRecvNext (S : RingSchema) (v : RingVariant) (s d : Fin S.numRanks) (a : Agent) :
    RingPC → Next RingPC
  | .rWaitStart =>
    .emitGroup (waitNeZero a (startOff s.val d.val)) []
      (fun _ => .rLdStart)
  | .rLdStart =>
    .emitGroup (ldCell a (startOff s.val d.val) v.offsetLdMode) []
      (fun vs =>
        let off := decodeOffset (readNatD (vs[0]?.join))
        if v.offsetWait then .rWaitEnd off else .rLdEnd off)
  | .rWaitEnd off =>
    .emitGroup (waitNeZero a (endOff s.val d.val)) []
      (fun _ => .rLdEnd off)
  | .rLdEnd off =>
    .emitGroup (ldCell a (endOff s.val d.val) v.offsetLdMode) []
      (fun vs =>
        let endV := decodeOffset (readNatD (vs[0]?.join))
        let rem := endV - off
        if 0 < rem then .rWaitTail off rem 0 else .done)
  | .rWaitTail off rem k =>
    .emitGroup (waitGe a (tailAddr s.val d.val) (k + 1)) []
      (fun _ => if 0 < S.numFields then .rLdField off rem k 0 else .rStHead off rem k)
  | .rLdField off rem k f =>
    if hf : f < S.numFields then
      .emitGroup (ldCell a (S.slotAddr s.val d.val (k % S.ringCap) ⟨f, hf⟩) .plain) []
        (fun vs => .rStOut off rem k f ((vs[0]?.join).getD (MemCell.of .nat 0)))
    else
      .finish
  | .rStOut off rem k f val =>
    if hf : f < S.numFields then
      .emitGroup (stCell a (S.outAddr d.val (off + k) ⟨f, hf⟩) .plain val) []
        (fun _ => if f + 1 < S.numFields then .rLdField off rem k (f + 1) else .rStHead off rem k)
    else
      .finish
  | .rStHead off rem k =>
    .emitGroup (stNat a (headAddr s.val d.val) v.headMode (k + 1)) []
      (fun _ => if k + 1 < rem then .rWaitTail off rem (k + 1) else .done)
  | _ => .finish

def ringProgram (S : RingSchema) (v : RingVariant) (a : Agent) : AgentProgram RingPC where
  segment _ := ⟨a, some, fun _ => ∅, fun _ => ∅⟩
  next pc _ :=
    match a with
    | .group ⟨s, [0]⟩ d =>
      if hs : s < S.numRanks then
        if hd : d < S.numRanks then ringSenderNext S v ⟨s, hs⟩ ⟨d, hd⟩ a pc else .finish
      else .finish
    | .group ⟨d, [1]⟩ s =>
      if hd : d < S.numRanks then
        if hs : s < S.numRanks then ringRecvNext S v ⟨s, hs⟩ ⟨d, hd⟩ a pc else .finish
      else .finish
    | _ => .finish

def canonicalCellWrites : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := DistState.cell_putCell_ne s h v
  local_frame s p v a := by
    unfold DistState.SameLocal DistState.view
    cases a <;> rfl
  commute s _ _ u v h := DistState.putCell_commute s h u v

/-- Parametric S4 launch for `S : RingSchema` and variant `v : RingVariant`:
`2 * S.numRanks^2` concurrent per-peer warp-group agents (`senderGroup s d`, `recvGroup d s`),
`gridRank := 1`, singleton event groups, `reach := .global`, zero `Transfer`s, zero `CountingEdge`s. -/
def ringLaunch (S : RingSchema) (v : RingVariant) : Launch RingPC where
  program := ringProgram S v
  start a :=
    match a with
    | .group ⟨s, [0]⟩ d => if s < S.numRanks ∧ d < S.numRanks then some .sStartOff else none
    | .group ⟨d, [1]⟩ s =>
      if d < S.numRanks ∧ s < S.numRanks then
        some (if v.offsetWait then .rWaitStart else .rLdStart)
      else none
    | _ => none
  symm _ := v.symmetric
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := canonicalCellWrites

/-- Minimal post-notify channel precondition required by the ring engine: the four channel
metadata buffers start at `0` for every route `(s, d)`. -/
structure RingChannelZero (numRanks : Nat) (σ : DistState) : Prop where
  startOffZero : ∀ s d : Fin numRanks, σ.cell (startOff s.val d.val) = .of .nat 0
  endOffZero : ∀ s d : Fin numRanks, σ.cell (endOff s.val d.val) = .of .nat 0
  tailZero : ∀ s d : Fin numRanks, σ.cell (tailAddr s.val d.val) = .of .nat 0
  headZero : ∀ s d : Fin numRanks, σ.cell (headAddr s.val d.val) = .of .nat 0

/-! ## 5. Unconditional `SoundLaunch` Proof (All Schemas & Variants) -/

private theorem agent_within_refl : ∀ a : Agent, a.within a
  | .rank _ => rfl
  | .cta _ => rfl
  | .group _ _ => ⟨rfl, rfl⟩
  | .thread _ _ _ => rfl

private theorem ringSenderNext_singleton (S : RingSchema) (v : RingVariant) (s d : Fin S.numRanks)
    (a : Agent) (pc : RingPC) (h : Emission) (t : List Emission)
    (k : List (Option MemCell) → RingPC)
    (heq : ringSenderNext S v s d a pc = .emitGroup h t k) :
    t = [] ∧ h.actor = a ∧
    ¬ (∃ b, h.event.bump? = some b ∧ b.counter.IsBarrier) ∧
    ¬ (∃ c cmp n m, h.event = .wait c cmp n m ∧ c.IsBarrier) ∧
    ¬ (∃ tr, h.event = .initiate tr) := by
  cases pc with
  | sStartOff | sEndOff | sWaitHead _ =>
    simp [ringSenderNext, stNat, waitGe] at heq
    rcases heq with ⟨rfl, rfl, _⟩
    refine ⟨rfl, rfl, ?_, ?_, ?_⟩
    · rintro ⟨b, hb, _⟩; simp [Event.bump?] at hb
    · rintro ⟨c, cmp, n, m, hw, hbar⟩; simp at hw
      try (rcases hw with ⟨rfl, _⟩; simp [Counter.IsBarrier] at hbar)
    · rintro ⟨tr, ht⟩; simp at ht
  | sWriteField _ f =>
    simp only [ringSenderNext] at heq
    by_cases hf : f < S.numFields
    · simp only [dif_pos hf, Next.emitGroup.injEq] at heq
      rcases heq with ⟨rfl, rfl, _⟩
      refine ⟨rfl, rfl, ?_, ?_, ?_⟩
      · rintro ⟨b, hb, _⟩; simp [stCell, Event.bump?] at hb
      · rintro ⟨c, cmp, n, m, hw, _⟩; simp [stCell] at hw
      · rintro ⟨tr, ht⟩; simp [stCell] at ht
    · simp only [dif_neg hf] at heq; cases heq
  | sTail _ =>
    simp only [ringSenderNext] at heq
    cases ht : v.tailLeader
    · simp [ht] at heq
    · simp only [ht, ↓reduceIte, Next.emitGroup.injEq] at heq
      rcases heq with ⟨rfl, rfl, _⟩
      refine ⟨rfl, rfl, ?_, ?_, ?_⟩
      · rintro ⟨b, hb, _⟩; simp [stNat, Event.bump?] at hb
      · rintro ⟨c, cmp, n, m, hw, _⟩; simp [stNat] at hw
      · rintro ⟨tr, htr⟩; simp [stNat] at htr
  | _ => simp [ringSenderNext] at heq

private theorem ringRecvNext_singleton (S : RingSchema) (v : RingVariant) (s d : Fin S.numRanks)
    (a : Agent) (pc : RingPC) (h : Emission) (t : List Emission)
    (k : List (Option MemCell) → RingPC)
    (heq : ringRecvNext S v s d a pc = .emitGroup h t k) :
    t = [] ∧ h.actor = a ∧
    ¬ (∃ b, h.event.bump? = some b ∧ b.counter.IsBarrier) ∧
    ¬ (∃ c cmp n m, h.event = .wait c cmp n m ∧ c.IsBarrier) ∧
    ¬ (∃ tr, h.event = .initiate tr) := by
  cases pc with
  | rWaitStart | rLdStart | rWaitEnd _ | rLdEnd _ | rWaitTail _ _ _ | rStHead _ _ _ =>
    simp [ringRecvNext, stNat, ldCell, waitNeZero, waitGe] at heq
    rcases heq with ⟨rfl, rfl, _⟩
    refine ⟨rfl, rfl, ?_, ?_, ?_⟩
    · rintro ⟨b, hb, _⟩; simp [Event.bump?] at hb
    · rintro ⟨c, cmp, n, m, hw, hbar⟩; simp at hw
      try (rcases hw with ⟨rfl, _⟩; simp [Counter.IsBarrier] at hbar)
    · rintro ⟨tr, ht⟩; simp at ht
  | rLdField _ _ _ f | rStOut _ _ _ f _ =>
    simp only [ringRecvNext] at heq
    by_cases hf : f < S.numFields
    · simp only [dif_pos hf, Next.emitGroup.injEq] at heq
      rcases heq with ⟨rfl, rfl, _⟩
      refine ⟨rfl, rfl, ?_, ?_, ?_⟩
      · rintro ⟨b, hb, _⟩; simp [ldCell, stCell, Event.bump?] at hb
      · rintro ⟨c, cmp, n, m, hw, _⟩; simp [ldCell, stCell] at hw
      · rintro ⟨tr, ht⟩; simp [ldCell, stCell] at ht
    · simp only [dif_neg hf] at heq; cases heq
  | _ => simp [ringRecvNext] at heq

private theorem ringProgram_singleton (S : RingSchema) (v : RingVariant) (a : Agent)
    (pc : RingPC) (s : DistState) (h : Emission) (t : List Emission)
    (k : List (Option MemCell) → RingPC)
    (heq : (ringProgram S v a).next pc s = .emitGroup h t k) :
    t = [] ∧ h.actor = a ∧ (∃ c g, a = .group c g) ∧
    ¬ (∃ b, h.event.bump? = some b ∧ b.counter.IsBarrier) ∧
    ¬ (∃ c cmp n m, h.event = .wait c cmp n m ∧ c.IsBarrier) ∧
    ¬ (∃ tr, h.event = .initiate tr) := by
  dsimp [ringProgram] at heq
  cases a with
  | rank _ | cta _ | thread _ _ _ => simp at heq
  | group c g =>
    rcases c with ⟨r, pid⟩
    cases pid with
    | nil => simp at heq
    | cons x xs =>
      cases xs with
      | cons _ _ => simp at heq
      | nil =>
        cases x with
        | zero =>
          by_cases hr : r < S.numRanks
          · by_cases hg : g < S.numRanks
            · simp [hr, hg] at heq
              obtain ⟨ht, ha, hb, hw, hi⟩ :=
                ringSenderNext_singleton S v ⟨r, hr⟩ ⟨g, hg⟩ _ pc h t k heq
              exact ⟨ht, ha, ⟨⟨r, [0]⟩, g, rfl⟩, hb, hw, hi⟩
            · simp [hr, hg] at heq
          · simp [hr] at heq
        | succ x' =>
          cases x' with
          | zero =>
            by_cases hr : r < S.numRanks
            · by_cases hg : g < S.numRanks
              · simp [hr, hg] at heq
                obtain ⟨ht, ha, hb, hw, hi⟩ :=
                  ringRecvNext_singleton S v ⟨g, hg⟩ ⟨r, hr⟩ _ pc h t k heq
                exact ⟨ht, ha, ⟨⟨r, [1]⟩, g, rfl⟩, hb, hw, hi⟩
              · simp [hr, hg] at heq
            · simp [hr] at heq
          | succ _ => simp at heq

private def SoundInv (S : RingSchema) (_v : RingVariant) (c : Config RingPC) : Prop :=
  c.pending = [] ∧
  (∀ a h t k, c.pc a = some (.waiting h t k) →
    t = [] ∧ h.actor = a ∧ (∃ ct g, a = .group ct g) ∧
    ¬ (∃ b, h.event.bump? = some b ∧ b.counter.IsBarrier) ∧
    ¬ (∃ ctr cmp n m, h.event = .wait ctr cmp n m ∧ ctr.IsBarrier) ∧
    ¬ (∃ tr, h.event = .initiate tr)) ∧
  (∀ a pc, c.pc a = some (.ready pc) → ∃ ct g, a = .group ct g) ∧
  (∀ x ∈ c.history,
    (∀ a, x.program? = some a → x.owner = a) ∧
    (∀ ct g t, x.owner ≠ .thread ct g t) ∧
    (∀ e, x.event? = some e →
      (∀ b, e.2.bump? = some b → ¬ b.counter.IsBarrier) ∧
      (∀ ctr cmp n m, e.2 = .wait ctr cmp n m → ¬ ctr.IsBarrier)))

private theorem soundInv_init (S : RingSchema) (v : RingVariant) (σ : DistState) :
    SoundInv S v ((ringLaunch S v).initial σ) := by
  refine ⟨rfl, ?_, ?_, ?_⟩
  · intro a h t k hp
    simp only [Launch.initial, ringLaunch] at hp
    match a with
    | .group ⟨s, [0]⟩ d => simp at hp
    | .group ⟨d, [1]⟩ s => simp at hp
    | .group ⟨_, []⟩ _ | .group ⟨_, _ :: _ :: _⟩ _ | .group ⟨_, (_ + 2) :: []⟩ _
    | .rank _ | .cta _ | .thread _ _ _ => simp at hp
  · intro a pc hp
    simp only [Launch.initial, ringLaunch] at hp
    match a with
    | .group c g => exact ⟨c, g, rfl⟩
    | .rank _ | .cta _ | .thread _ _ _ => simp at hp
  · intro x hx; cases hx

private theorem soundInv_step {S : RingSchema} {v : RingVariant} {c c' : Config RingPC} {ch : Choice}
    (hi : SoundInv S v c) (hs : step (ringLaunch S v) c ch c') : SoundInv S v c' := by
  rcases hi with ⟨hPend, hWait, hReady, hHist⟩
  cases hs with
  | @segment a pc seg mem atPC =>
    obtain ⟨ct, g, rfl⟩ := hReady a pc atPC
    refine ⟨hPend, ?_, ?_, ?_⟩
    · intro b h t k hp
      by_cases hb : b = .group ct g
      · subst hb
        simp only [Function.update_self] at hp
        cases hn : (ringProgram S v (.group ct g)).next pc c.mem with
        | finish => simp [ringLaunch, hn, Next.cursor] at hp
        | emitGroup h' t' k' =>
          simp [ringLaunch, hn, Next.cursor] at hp
          rcases hp with ⟨rfl, rfl, _⟩
          exact ringProgram_singleton S v (.group ct g) pc c.mem _ _ _ hn
      · simp only [Function.update_of_ne hb] at hp
        exact hWait b h t k hp
    · intro b pc' hp
      by_cases hb : b = .group ct g
      · subst hb; exact ⟨ct, g, rfl⟩
      · simp only [Function.update_of_ne hb] at hp
        exact hReady b pc' hp
    · intro x hx
      rw [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact hHist x hx
      · refine ⟨fun b hb => ?_, fun _ _ _ hne => by simp [Occurrence.owner] at hne,
          fun _ he => by cases he⟩
        simp [Occurrence.program?, Occurrence.owner] at hb ⊢
        exact hb
  | @fire a h t k final values atPC owned events =>
    obtain ⟨rfl, hAct, ⟨ct, g, rfl⟩, hNoBar, hNoWaitBar, hNoInit⟩ := hWait a h t k atPC
    cases events with
    | @cons _ _ mem pend _ _ _ _ _ _ _ f1 frest =>
      cases frest
      have hPend' : pend = [] := by
        cases f1 with
        | initiate _ _ _ => exact absurd ⟨_, rfl⟩ hNoInit
        | _ => exact hPend
      refine ⟨hPend', ?_, ?_, ?_⟩
      · intro b h' t' k' hp
        by_cases hb : b = .group ct g
        · subst hb; simp at hp
        · simp only [Function.update_of_ne hb] at hp
          exact hWait b h' t' k' hp
      · intro b pc' hp
        by_cases hb : b = .group ct g
        · subst hb; exact ⟨ct, g, rfl⟩
        · simp only [Function.update_of_ne hb] at hp
          exact hReady b pc' hp
      · intro x hx
        rw [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hHist x hx
        · refine ⟨fun b hb => ?_, fun _ _ _ hne => ?_, fun e he => ?_⟩
          · simp [Occurrence.program?, Occurrence.owner, hAct] at hb ⊢
            exact hb
          · simp [Occurrence.owner, hAct] at hne
          · simp [Occurrence.event?] at he
            rcases he with rfl
            exact ⟨fun b hb hbar => hNoBar ⟨b, hb, hbar⟩,
                   fun ctr cmp n m hw hbar => hNoWaitBar ⟨ctr, cmp, n, m, hw, hbar⟩⟩
  | @deliver pre post o _ _ hEq =>
    rw [hPend] at hEq; cases pre <;> cases hEq

private theorem soundInv_run {S : RingSchema} {v : RingVariant} {σ : DistState} {sched : Schedule}
    {f : Config RingPC} (hRun : Run (ringLaunch S v) ((ringLaunch S v).initial σ) sched f) :
    SoundInv S v f := by
  have hGo : ∀ {u w : Config RingPC} {cs : Schedule},
      Run (ringLaunch S v) u cs w → SoundInv S v u → SoundInv S v w := by
    intro u w cs hR hU
    induction hR with
    | nil => exact hU
    | cons hst _ ih => exact ih (soundInv_step hU hst)
  exact hGo hRun (soundInv_init S v σ)

/-- **`SoundLaunch` holds unconditionally for `ringLaunch S v`** (for every `S : RingSchema`
and every `v : RingVariant`). -/
theorem ringLaunch_soundLaunch (S : RingSchema) (v : RingVariant) :
    SoundLaunch (ringLaunch S v) where
  localNext _ _ _ _ _ _ := rfl
  footprints a _ := by
    change Segment.FootprintSound ⟨a, some, fun _ => ∅, fun _ => ∅⟩
    constructor
    · intro s t run; cases run; intro _ _; rfl
    · intro s t run; cases run
      exact ⟨⟨s.view a, (s.setView_view a).symm⟩, fun _ _ _ => rfl⟩
    · intro s t _ same
      refine ⟨rfl, rfl, ?_⟩; intro z run; cases run
      exact ⟨t, rfl, fun _ h => h.elim, same⟩
  pidLength a c hStart hCta := by
    simp only [ringLaunch] at hStart ⊢
    match a with
    | .group ⟨s, [0]⟩ d =>
      simp [Agent.cta?] at hCta; subst hCta; rfl
    | .group ⟨d, [1]⟩ s =>
      simp [Agent.cta?] at hCta; subst hCta; rfl
    | .group ⟨_, []⟩ _ | .group ⟨_, _ :: _ :: _⟩ _ | .group ⟨_, (_ + 2) :: []⟩ _
    | .rank _ | .cta _ | .thread _ _ _ => simp at hStart
  groups a pc s h t k heq := by
    obtain ⟨rfl, hAct, -, -, -, -⟩ := ringProgram_singleton S v a pc s h t k heq
    refine ⟨Or.inl rfl, ?_⟩
    intro x hx
    simp only [List.mem_singleton] at hx
    subst hx
    rw [hAct]
    exact agent_within_refl a
  nestedPath s sched f hRun x hx y hy a hpx hpy := by
    have ⟨_, _, _, hHist⟩ := soundInv_run hRun
    have hox := (hHist x hx).1 a hpx
    have hoy := (hHist y hy).1 a hpy
    rw [hox, hoy]
    exact Or.inl (agent_within_refl a)
  uniqueThreadPath s sched f hRun x hx _ _ ct g t hox := by
    have ⟨_, _, _, hHist⟩ := soundInv_run hRun
    exact absurd hox ((hHist x hx).2.1 ct g t)
  rosters s sched f hRun := by
    have ⟨_, _, _, hHist⟩ := soundInv_run hRun
    intro pre x post hTr c hBar
    have hMem : x ∈ f.history.filterMap Occurrence.event? := by
      change x ∈ f.trace; rw [hTr]; simp
    obtain ⟨occ, hOcc, hEv⟩ := List.mem_filterMap.mp hMem
    have hBarFree := (hHist occ hOcc).2.2 x hEv
    refine ⟨fun b hb hbc => ?_, fun cmp n m _ hw _ => ?_⟩
    · subst hbc; exact absurd hBar (hBarFree.1 b hb)
    · exact absurd hBar (hBarFree.2 c cmp n m hw)

/-! ## 6. Algebraic Route Phases, Inductive Invariant, and History Witnessing -/

/-- Exact phase of sender warp group `senderGroup s.val d.val` in `repairedRingVariant`. -/
inductive SenderPhase where
  | startOff (waiting : Bool)
  | endOff (waiting : Bool)
  | waitHead (k : Nat) (waiting : Bool)
  | writeField (k f : Nat) (waiting : Bool)
  | writeTail (k : Nat) (waiting : Bool)
  | done (finished : Bool)
  deriving DecidableEq

/-- Exact phase of receiver warp group `recvGroup d.val s.val` in `repairedRingVariant`. -/
inductive RecvPhase where
  | waitStart (waiting : Bool)
  | ldStart (waiting : Bool)
  | waitEnd (waiting : Bool)
  | ldEnd (waiting : Bool)
  | waitTail (k : Nat) (waiting : Bool)
  | ldField (k f : Nat) (waiting : Bool)
  | stOut (k f : Nat) (waiting : Bool)
  | stHead (k : Nat) (waiting : Bool)
  | done (finished : Bool)
  deriving DecidableEq

/-- Exact S4 cursor corresponding to `SenderPhase` in `repairedRingVariant`. -/
def senderPhaseCursor (S : RingSchema) (s d : Fin S.numRanks) :
    SenderPhase → Option (Cursor RingPC)
  | .startOff false => some (.ready .sStartOff)
  | .startOff true =>
    let a := senderGroup s.val d.val
    some (.waiting (stNat a (startOff s.val d.val) sysRlx (encodeOffset (S.startVal s d))) []
      (fun _ => .sEndOff))
  | .endOff false => some (.ready .sEndOff)
  | .endOff true =>
    let a := senderGroup s.val d.val
    some (.waiting (stNat a (endOff s.val d.val) sysRlx (encodeOffset (S.endVal s d))) []
      (fun _ => if 0 < S.routeLen s d then senderEnterRound S repairedRingVariant 0 else .done))
  | .waitHead k false => some (.ready (.sWaitHead k))
  | .waitHead k true =>
    let a := senderGroup s.val d.val
    some (.waiting (waitGe a (headAddr s.val d.val) (k + 1 - S.ringCap)) []
      (fun _ => if 0 < S.numFields then .sWriteField k 0 else .sTail k))
  | .writeField k f false => some (.ready (.sWriteField k f))
  | .writeField k f true =>
    if hf : f < S.numFields then
      let a := senderGroup s.val d.val
      some (.waiting
        (stCell a (S.slotAddr s.val d.val (k % S.ringCap) ⟨f, hf⟩) .plain
          (S.itemVal s d k ⟨f, hf⟩)) []
        (fun _ => if f + 1 < S.numFields then .sWriteField k (f + 1) else .sTail k))
    else none
  | .writeTail k false => some (.ready (.sTail k))
  | .writeTail k true =>
    let a := senderGroup s.val d.val
    some (.waiting (stNat a (tailAddr s.val d.val) sysRel (k + 1)) []
      (fun _ => if k + 1 < S.routeLen s d then senderEnterRound S repairedRingVariant (k + 1) else .done))
  | .done false => some (.ready .done)
  | .done true => none

/-- Exact S4 cursor corresponding to `RecvPhase` in `repairedRingVariant`. -/
def recvPhaseCursor (S : RingSchema) (s d : Fin S.numRanks) :
    RecvPhase → Option (Cursor RingPC)
  | .waitStart false => some (.ready .rWaitStart)
  | .waitStart true =>
    let a := recvGroup d.val s.val
    some (.waiting (waitNeZero a (startOff s.val d.val)) [] (fun _ => .rLdStart))
  | .ldStart false => some (.ready .rLdStart)
  | .ldStart true =>
    let a := recvGroup d.val s.val
    some (.waiting (ldCell a (startOff s.val d.val) sysRlx) []
      (fun vs => .rWaitEnd (decodeOffset (readNatD (vs[0]?.join)))))
  | .waitEnd false => some (.ready (.rWaitEnd (S.startVal s d)))
  | .waitEnd true =>
    let a := recvGroup d.val s.val
    some (.waiting (waitNeZero a (endOff s.val d.val)) []
      (fun _ => .rLdEnd (S.startVal s d)))
  | .ldEnd false => some (.ready (.rLdEnd (S.startVal s d)))
  | .ldEnd true =>
    let a := recvGroup d.val s.val
    some (.waiting (ldCell a (endOff s.val d.val) sysRlx) []
      (fun vs =>
        let endV := decodeOffset (readNatD (vs[0]?.join))
        let rem := endV - S.startVal s d
        if 0 < rem then .rWaitTail (S.startVal s d) rem 0 else .done))
  | .waitTail k false => some (.ready (.rWaitTail (S.startVal s d) (S.routeLen s d) k))
  | .waitTail k true =>
    let a := recvGroup d.val s.val
    some (.waiting (waitGe a (tailAddr s.val d.val) (k + 1)) []
      (fun _ =>
        if 0 < S.numFields then .rLdField (S.startVal s d) (S.routeLen s d) k 0
        else .rStHead (S.startVal s d) (S.routeLen s d) k))
  | .ldField k f false => some (.ready (.rLdField (S.startVal s d) (S.routeLen s d) k f))
  | .ldField k f true =>
    if hf : f < S.numFields then
      let a := recvGroup d.val s.val
      some (.waiting (ldCell a (S.slotAddr s.val d.val (k % S.ringCap) ⟨f, hf⟩) .plain) []
        (fun vs =>
          .rStOut (S.startVal s d) (S.routeLen s d) k f ((vs[0]?.join).getD (MemCell.of .nat 0))))
    else none
  | .stOut k f false =>
    if hf : f < S.numFields then
      some (.ready (.rStOut (S.startVal s d) (S.routeLen s d) k f (S.itemVal s d k ⟨f, hf⟩)))
    else none
  | .stOut k f true =>
    if hf : f < S.numFields then
      let a := recvGroup d.val s.val
      some (.waiting
        (stCell a (S.outAddr d.val (S.startVal s d + k) ⟨f, hf⟩) .plain (S.itemVal s d k ⟨f, hf⟩)) []
        (fun _ =>
          if f + 1 < S.numFields then .rLdField (S.startVal s d) (S.routeLen s d) k (f + 1)
          else .rStHead (S.startVal s d) (S.routeLen s d) k))
    else none
  | .stHead k false => some (.ready (.rStHead (S.startVal s d) (S.routeLen s d) k))
  | .stHead k true =>
    let a := recvGroup d.val s.val
    some (.waiting (stNat a (headAddr s.val d.val) sysRel (k + 1)) []
      (fun _ =>
        if k + 1 < S.routeLen s d then .rWaitTail (S.startVal s d) (S.routeLen s d) (k + 1)
        else .done))
  | .done false => some (.ready .done)
  | .done true => none

/-- Bounds validity of `SenderPhase` relative to route length `len`, `ringCap`, and `numFields`. -/
def SenderPhase.Valid (len ringCap numFields : Nat) : SenderPhase → Prop
  | .startOff _ => True
  | .endOff _ => True
  | .waitHead k _ => k < len ∧ ringCap ≤ k
  | .writeField k f _ => k < len ∧ f < numFields
  | .writeTail k _ => k < len
  | .done _ => True

/-- Bounds validity of `RecvPhase` relative to route length `len` and `numFields`. -/
def RecvPhase.Valid (len numFields : Nat) : RecvPhase → Prop
  | .waitStart _ => True
  | .ldStart _ => True
  | .waitEnd _ => True
  | .ldEnd _ => True
  | .waitTail k _ => k < len
  | .ldField k f _ => k < len ∧ f < numFields
  | .stOut k f _ => k < len ∧ f < numFields
  | .stHead k _ => k < len
  | .done _ => True

-- Exact phase projections (counters & boolean predicates)

def SenderPhase.startDone : SenderPhase → Bool
  | .startOff _ => false
  | _ => true

def SenderPhase.endDone : SenderPhase → Bool
  | .startOff _ | .endOff _ => false
  | _ => true

def SenderPhase.tailCount (len : Nat) : SenderPhase → Nat
  | .startOff _ | .endOff _ => 0
  | .waitHead k _ | .writeField k _ _ | .writeTail k _ => k
  | .done _ => len

def SenderPhase.fieldWritten (len : Nat) (f : Nat) : SenderPhase → Nat
  | .startOff _ | .endOff _ => 0
  | .waitHead k _ => k
  | .writeField k f' _ => if f < f' then k + 1 else k
  | .writeTail k _ => k + 1
  | .done _ => len

def SenderPhase.headWaited (len : Nat) : SenderPhase → Nat
  | .startOff _ | .endOff _ => 0
  | .waitHead k _ => k
  | .writeField k _ _ | .writeTail k _ => k + 1
  | .done _ => len

def RecvPhase.startWaited : RecvPhase → Bool
  | .waitStart _ => false
  | _ => true

def RecvPhase.endWaited : RecvPhase → Bool
  | .waitStart _ | .ldStart _ | .waitEnd _ => false
  | _ => true

def RecvPhase.headCount (len : Nat) : RecvPhase → Nat
  | .waitStart _ | .ldStart _ | .waitEnd _ | .ldEnd _ => 0
  | .waitTail k _ | .ldField k _ _ | .stOut k _ _ | .stHead k _ => k
  | .done _ => len

def RecvPhase.tailWaited (len : Nat) : RecvPhase → Nat
  | .waitStart _ | .ldStart _ | .waitEnd _ | .ldEnd _ => 0
  | .waitTail k _ => k
  | .ldField k _ _ | .stOut k _ _ | .stHead k _ => k + 1
  | .done _ => len

def RecvPhase.slotRead (len : Nat) (f : Nat) : RecvPhase → Nat
  | .waitStart _ | .ldStart _ | .waitEnd _ | .ldEnd _ => 0
  | .waitTail k _ => k
  | .ldField k f' _ => if f < f' then k + 1 else k
  | .stOut k f' _ => if f ≤ f' then k + 1 else k
  | .stHead k _ => k + 1
  | .done _ => len

def RecvPhase.outWritten (len : Nat) (f : Nat) : RecvPhase → Nat
  | .waitStart _ | .ldStart _ | .waitEnd _ | .ldEnd _ => 0
  | .waitTail k _ => k
  | .ldField k f' _ => if f < f' then k + 1 else k
  | .stOut k f' _ => if f < f' then k + 1 else k
  | .stHead k _ => k + 1
  | .done _ => len

/-- Exact remaining step count for a sender phase (strictly decreases on every sender step). -/
def SenderPhase.remSteps (len numFields : Nat) : SenderPhase → Nat
  | .startOff false => (len * (2 * numFields + 4)) + 5
  | .startOff true => (len * (2 * numFields + 4)) + 4
  | .endOff false => (len * (2 * numFields + 4)) + 3
  | .endOff true => (len * (2 * numFields + 4)) + 2
  | .waitHead k false => ((len - 1 - k) * (2 * numFields + 4)) + (2 * numFields + 5)
  | .waitHead k true => ((len - 1 - k) * (2 * numFields + 4)) + (2 * numFields + 4)
  | .writeField k f false => ((len - 1 - k) * (2 * numFields + 4)) + 2 * (numFields - f) + 3
  | .writeField k f true => ((len - 1 - k) * (2 * numFields + 4)) + 2 * (numFields - f) + 2
  | .writeTail k false => ((len - 1 - k) * (2 * numFields + 4)) + 3
  | .writeTail k true => ((len - 1 - k) * (2 * numFields + 4)) + 2
  | .done false => 1
  | .done true => 0

/-- Exact remaining step count for a receiver phase (strictly decreases on every receiver step). -/
def RecvPhase.remSteps (len numFields : Nat) : RecvPhase → Nat
  | .waitStart false => (len * (4 * numFields + 4)) + 9
  | .waitStart true => (len * (4 * numFields + 4)) + 8
  | .ldStart false => (len * (4 * numFields + 4)) + 7
  | .ldStart true => (len * (4 * numFields + 4)) + 6
  | .waitEnd false => (len * (4 * numFields + 4)) + 5
  | .waitEnd true => (len * (4 * numFields + 4)) + 4
  | .ldEnd false => (len * (4 * numFields + 4)) + 3
  | .ldEnd true => (len * (4 * numFields + 4)) + 2
  | .waitTail k false => ((len - 1 - k) * (4 * numFields + 4)) + (4 * numFields + 5)
  | .waitTail k true => ((len - 1 - k) * (4 * numFields + 4)) + (4 * numFields + 4)
  | .ldField k f false => ((len - 1 - k) * (4 * numFields + 4)) + 4 * (numFields - f) + 3
  | .ldField k f true => ((len - 1 - k) * (4 * numFields + 4)) + 4 * (numFields - f) + 2
  | .stOut k f false => ((len - 1 - k) * (4 * numFields + 4)) + 4 * (numFields - f) + 1
  | .stOut k f true => ((len - 1 - k) * (4 * numFields + 4)) + 4 * (numFields - f)
  | .stHead k false => ((len - 1 - k) * (4 * numFields + 4)) + 3
  | .stHead k true => ((len - 1 - k) * (4 * numFields + 4)) + 2
  | .done false => 1
  | .done true => 0

-- Useful arithmetic inequalities between phase projections
private theorem senderPhase_proj_bounds {len ringCap numFields : Nat} {ph : SenderPhase}
    (hv : ph.Valid len ringCap numFields) (f : Nat) :
    ph.tailCount len ≤ ph.fieldWritten len f ∧
    ph.fieldWritten len f ≤ ph.headWaited len ∧
    ph.headWaited len ≤ len ∧
    ph.fieldWritten len f ≤ ph.tailCount len + 1 ∧
    (ph.headWaited len > 0 → ph.endDone = true) ∧
    (ph.endDone = true → ph.startDone = true) := by
  cases ph with
  | startOff _ => simp [SenderPhase.tailCount, SenderPhase.fieldWritten, SenderPhase.headWaited,
      SenderPhase.startDone, SenderPhase.endDone]
  | endOff _ => simp [SenderPhase.tailCount, SenderPhase.fieldWritten, SenderPhase.headWaited,
      SenderPhase.startDone, SenderPhase.endDone]
  | waitHead k _ =>
    simp only [SenderPhase.Valid] at hv
    rcases hv with ⟨hk, _⟩
    simp [SenderPhase.tailCount, SenderPhase.fieldWritten, SenderPhase.headWaited,
      SenderPhase.startDone, SenderPhase.endDone]; omega
  | writeField k f' _ =>
    simp only [SenderPhase.Valid] at hv
    rcases hv with ⟨hk, _⟩
    simp only [SenderPhase.tailCount, SenderPhase.fieldWritten, SenderPhase.headWaited,
      SenderPhase.startDone, SenderPhase.endDone]
    exact ⟨by split_ifs <;> omega, by split_ifs <;> omega, by omega, by split_ifs <;> omega,
      fun _ => trivial, fun _ => trivial⟩
  | writeTail k _ =>
    simp only [SenderPhase.Valid] at hv
    simp [SenderPhase.tailCount, SenderPhase.fieldWritten, SenderPhase.headWaited,
      SenderPhase.startDone, SenderPhase.endDone]; omega
  | done _ =>
    simp [SenderPhase.tailCount, SenderPhase.fieldWritten, SenderPhase.headWaited,
      SenderPhase.startDone, SenderPhase.endDone]

private theorem recvPhase_proj_bounds {len numFields : Nat} {ph : RecvPhase}
    (hv : ph.Valid len numFields) (f : Nat) :
    ph.headCount len ≤ ph.outWritten len f ∧
    ph.outWritten len f ≤ ph.slotRead len f ∧
    ph.slotRead len f ≤ ph.tailWaited len ∧
    ph.tailWaited len ≤ len ∧
    (ph.endWaited = true → ph.startWaited = true) := by
  cases ph with
  | waitStart _ | ldStart _ | waitEnd _ | ldEnd _ =>
    simp [RecvPhase.headCount, RecvPhase.outWritten, RecvPhase.slotRead, RecvPhase.tailWaited,
      RecvPhase.startWaited, RecvPhase.endWaited]
  | waitTail k _ =>
    simp only [RecvPhase.Valid] at hv
    simp [RecvPhase.headCount, RecvPhase.outWritten, RecvPhase.slotRead, RecvPhase.tailWaited,
      RecvPhase.startWaited, RecvPhase.endWaited]; omega
  | ldField k f' _ =>
    simp only [RecvPhase.Valid] at hv
    rcases hv with ⟨hk, _⟩
    simp only [RecvPhase.headCount, RecvPhase.outWritten, RecvPhase.slotRead, RecvPhase.tailWaited,
      RecvPhase.startWaited, RecvPhase.endWaited]
    exact ⟨by split_ifs <;> omega, by split_ifs <;> omega, by split_ifs <;> omega, by omega,
      fun _ => trivial⟩
  | stOut k f' _ =>
    simp only [RecvPhase.Valid] at hv
    rcases hv with ⟨hk, _⟩
    simp only [RecvPhase.headCount, RecvPhase.outWritten, RecvPhase.slotRead, RecvPhase.tailWaited,
      RecvPhase.startWaited, RecvPhase.endWaited]
    exact ⟨by split_ifs <;> omega, by split_ifs <;> omega, by split_ifs <;> omega, by omega,
      fun _ => trivial⟩
  | stHead k _ =>
    simp only [RecvPhase.Valid] at hv
    simp [RecvPhase.headCount, RecvPhase.outWritten, RecvPhase.slotRead, RecvPhase.tailWaited,
      RecvPhase.startWaited, RecvPhase.endWaited]; omega
  | done _ =>
    simp [RecvPhase.headCount, RecvPhase.outWritten, RecvPhase.slotRead, RecvPhase.tailWaited,
      RecvPhase.startWaited, RecvPhase.endWaited]

/-- `ReadsFrom` is monotone under appending future occurrences to `h`. -/
theorem readsFrom_append {h ext : History} {i j : Nat} {c : Counter}
    (hRF : ReadsFrom h i j c) (hj : j ≤ h.length) :
    ReadsFrom (h ++ ext) i j c := by
  rcases hRF with ⟨hij, hMid, hNotBar⟩
  refine ⟨hij, fun k x hik hkj hAt => ?_, hNotBar⟩
  have hkLen : k < h.length := by omega
  rw [List.getElem?_append_left hkLen] at hAt
  exact hMid k x hik hkj hAt

/-- Key ring-buffer modular arithmetic lemma: if `a < b` and `a % R = b % R` with `1 ≤ R`,
then `a + R ≤ b`. -/
private theorem add_le_of_lt_of_mod_eq {a b R : Nat} (hR : 1 ≤ R) (hlt : a < b)
    (hmod : a % R = b % R) : a + R ≤ b := by
  have hDiv : a / R < b / R := by
    by_contra hGe
    have hLe : b / R ≤ a / R := Nat.not_lt.mp hGe
    have h1 := Nat.div_add_mod a R
    have h2 := Nat.div_add_mod b R
    have hMul : R * (b / R) ≤ R * (a / R) := Nat.mul_le_mul_left R hLe
    omega
  have h1 := Nat.div_add_mod a R
  have h2 := Nat.div_add_mod b R
  have hMul : R * (a / R + 1) ≤ R * (b / R) := Nat.mul_le_mul_left R hDiv
  rw [Nat.mul_add, Nat.mul_one] at hMul
  omega

/-- Dual modular uniqueness lemma: if `a ≤ b < a + R` and `a % R = b % R`, then `a = b`. -/
private theorem eq_of_le_of_lt_add_of_mod_eq {a b R : Nat} (hR : 1 ≤ R) (hle : a ≤ b)
    (hlt : b < a + R) (hmod : a % R = b % R) : a = b := by
  by_contra hne
  have := add_le_of_lt_of_mod_eq hR (Nat.lt_of_le_of_ne hle hne) hmod
  omega

/-- Per-route history witness log for route `(s, d)` in `repairedRingVariant`.
Tracks exact history indices and `ReadsFrom` witnesses for every ring-slot access,
tail publication/wait, head publication/wait, and output write. -/
structure RouteLog (S : RingSchema) (s d : Fin S.numRanks) (h : History)
    (sPh : SenderPhase) (rPh : RecvPhase) where
  idxW : Nat → Fin S.numFields → Nat
  idxT : Nat → Nat
  idxWT : Nat → Nat
  idxR : Nat → Fin S.numFields → Nat
  idxH : Nat → Nat
  idxWH : Nat → Nat
  idxOut : Nat → Fin S.numFields → Nat
  -- Exact occurrences at recorded indices
  atW : ∀ k (f : Fin S.numFields), k < sPh.fieldWritten (S.routeLen s d) f.val →
    idxW k f < h.length ∧
    h[idxW k f]? = some (.issued (senderGroup s.val d.val)
      (stCell (senderGroup s.val d.val) (S.slotAddr s.val d.val (k % S.ringCap) f) .plain
        (S.itemVal s d k f)))
  atT : ∀ k, k < sPh.tailCount (S.routeLen s d) →
    idxT k < h.length ∧
    h[idxT k]? = some (.issued (senderGroup s.val d.val)
      (stNat (senderGroup s.val d.val) (tailAddr s.val d.val) sysRel (k + 1)))
  atWT : ∀ k, k < rPh.tailWaited (S.routeLen s d) →
    idxWT k < h.length ∧
    h[idxWT k]? = some (.issued (recvGroup d.val s.val)
      (waitGe (recvGroup d.val s.val) (tailAddr s.val d.val) (k + 1)))
  atR : ∀ k (f : Fin S.numFields), k < rPh.slotRead (S.routeLen s d) f.val →
    idxR k f < h.length ∧
    h[idxR k f]? = some (.issued (recvGroup d.val s.val)
      (ldCell (recvGroup d.val s.val) (S.slotAddr s.val d.val (k % S.ringCap) f) .plain))
  atH : ∀ k, k < rPh.headCount (S.routeLen s d) →
    idxH k < h.length ∧
    h[idxH k]? = some (.issued (recvGroup d.val s.val)
      (stNat (recvGroup d.val s.val) (headAddr s.val d.val) sysRel (k + 1)))
  atWH : ∀ k, S.ringCap ≤ k → k < sPh.headWaited (S.routeLen s d) →
    idxWH k < h.length ∧
    h[idxWH k]? = some (.issued (senderGroup s.val d.val)
      (waitGe (senderGroup s.val d.val) (headAddr s.val d.val) (k + 1 - S.ringCap)))
  -- Ordering within each agent's program order
  ordW_T : ∀ k (f : Fin S.numFields), k < sPh.tailCount (S.routeLen s d) → idxW k f < idxT k
  ordT_mono : ∀ {k₁ k₂}, k₁ < k₂ → k₂ < sPh.tailCount (S.routeLen s d) → idxT k₁ < idxT k₂
  ordWT_R : ∀ k (f : Fin S.numFields), k < rPh.slotRead (S.routeLen s d) f.val → idxWT k < idxR k f
  ordR_H : ∀ k (f : Fin S.numFields), k < rPh.headCount (S.routeLen s d) → idxR k f < idxH k
  ordH_mono : ∀ {k₁ k₂}, k₁ < k₂ → k₂ < rPh.headCount (S.routeLen s d) → idxH k₁ < idxH k₂
  ordWH_W : ∀ k (f : Fin S.numFields), S.ringCap ≤ k →
    k < sPh.fieldWritten (S.routeLen s d) f.val → idxWH k < idxW k f
  -- Cross-agent `ReadsFrom` witnesses captured at wait firing time
  rfTail : ∀ k, k < rPh.tailWaited (S.routeLen s d) →
    ∃ m, k ≤ m ∧ m < sPh.tailCount (S.routeLen s d) ∧
      ReadsFrom h (idxT m) (idxWT k) (.word (tailAddr s.val d.val))
  rfHead : ∀ k, S.ringCap ≤ k → k < sPh.headWaited (S.routeLen s d) →
    ∃ m, k - S.ringCap ≤ m ∧ m < rPh.headCount (S.routeLen s d) ∧
      ReadsFrom h (idxH m) (idxWH k) (.word (headAddr s.val d.val))
  -- Last-write bounds for `tailAddr` and `headAddr` (enabling `ReadsFrom` on future waits)
  tailWriteBound : ∀ i x k m, h[i]? = some x → x.access (tailAddr s.val d.val) k m →
    k.writes = true →
    0 < sPh.tailCount (S.routeLen s d) ∧ i ≤ idxT (sPh.tailCount (S.routeLen s d) - 1)
  headWriteBound : ∀ i x k m, h[i]? = some x → x.access (headAddr s.val d.val) k m →
    k.writes = true →
    0 < rPh.headCount (S.routeLen s d) ∧ i ≤ idxH (rPh.headCount (S.routeLen s d) - 1)
  -- Exhaustive classification of all plain accesses to this route's slots and outputs
  slotOnly : ∀ slot (f : Fin S.numFields) i x k m, h[i]? = some x →
    x.access (S.slotAddr s.val d.val slot f) k m →
    (∃ r, r < sPh.fieldWritten (S.routeLen s d) f.val ∧ r % S.ringCap = slot ∧ i = idxW r f) ∨
    (∃ r, r < rPh.slotRead (S.routeLen s d) f.val ∧ r % S.ringCap = slot ∧ i = idxR r f)
  outOnly : ∀ r (hr : r < S.routeLen s d) (f : Fin S.numFields) i x k m, h[i]? = some x →
    x.access (S.outAddr d.val (S.startVal s d + r) f) k m →
    r < rPh.outWritten (S.routeLen s d) f.val ∧ i = idxOut r f

/-- Global per-occurrence cleanliness predicate: every memory access in `h` is either a
`sys`-scoped atomic, a ring-slot access, or a routed output access. -/
def OccClean (S : RingSchema) (h : History) : Prop :=
  ∀ (i : Nat) (x : Occurrence) (p : Addr) (k : AccessKind) (m : Mode), h[i]? = some x → x.access p k m →
    (∃ o, m = .atomic .sys o) ∨
    (∃ s d : Fin S.numRanks, ∃ (slot : Nat) (f : Fin S.numFields), p = S.slotAddr s.val d.val slot f) ∨
    (∃ s d : Fin S.numRanks, ∃ r, r < S.routeLen s d ∧ ∃ f : Fin S.numFields,
      p = S.outAddr d.val (S.startVal s d + r) f)

/-- Full inductive invariant on reachable configurations of `ringLaunch S repairedRingVariant`
from any initial state `σ₀` satisfying `RingChannelZero S.numRanks σ₀`. -/
structure RingInv (S : RingSchema) (σ₀ : DistState) (c : Config RingPC) where
  pendingEmpty : c.pending = []
  noInit : ∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t)
  sPh : Fin S.numRanks → Fin S.numRanks → SenderPhase
  rPh : Fin S.numRanks → Fin S.numRanks → RecvPhase
  validS : ∀ s d, (sPh s d).Valid (S.routeLen s d) S.ringCap S.numFields
  validR : ∀ s d, (rPh s d).Valid (S.routeLen s d) S.numFields
  pcS : ∀ s d, c.pc (senderGroup s.val d.val) = senderPhaseCursor S s d (sPh s d)
  pcR : ∀ s d, c.pc (recvGroup d.val s.val) = recvPhaseCursor S s d (rPh s d)
  pcOther : ∀ a,
    (∀ s d : Fin S.numRanks, a ≠ senderGroup s.val d.val) →
    (∀ d s : Fin S.numRanks, a ≠ recvGroup d.val s.val) → c.pc a = none
  -- Cross-agent ordering
  ordStart : ∀ s d, (rPh s d).startWaited = true → (sPh s d).startDone = true
  ordEnd : ∀ s d, (rPh s d).endWaited = true → (sPh s d).endDone = true
  ordTail : ∀ s d, (rPh s d).tailWaited (S.routeLen s d) ≤ (sPh s d).tailCount (S.routeLen s d)
  ordHead : ∀ s d, (sPh s d).headWaited (S.routeLen s d) ≤
    (rPh s d).headCount (S.routeLen s d) + S.ringCap
  -- Exact physical memory values
  memStart : ∀ s d, c.mem.cell (startOff s.val d.val) =
    .of .nat (if (sPh s d).startDone then encodeOffset (S.startVal s d) else 0)
  memEnd : ∀ s d, c.mem.cell (endOff s.val d.val) =
    .of .nat (if (sPh s d).endDone then encodeOffset (S.endVal s d) else 0)
  memTail : ∀ s d, c.mem.cell (tailAddr s.val d.val) =
    .of .nat ((sPh s d).tailCount (S.routeLen s d))
  memHead : ∀ s d, c.mem.cell (headAddr s.val d.val) =
    .of .nat ((rPh s d).headCount (S.routeLen s d))
  memSlot : ∀ s d slot (f : Fin S.numFields) k,
    k % S.ringCap = slot →
    k < (sPh s d).fieldWritten (S.routeLen s d) f.val →
    (sPh s d).fieldWritten (S.routeLen s d) f.val ≤ k + S.ringCap →
    c.mem.cell (S.slotAddr s.val d.val slot f) = S.itemVal s d k f
  memOut : ∀ s d (f : Fin S.numFields) k,
    k < (rPh s d).outWritten (S.routeLen s d) f.val →
    c.mem.cell (S.outAddr d.val (S.startVal s d + k) f) = S.itemVal s d k f
  -- Exact frame preservation on every address outside control / slot / routed output addresses
  memFrame : ∀ p,
    ¬ IsControlAddr p →
    (∀ s d : Fin S.numRanks, ∀ slot (f : Fin S.numFields), p ≠ S.slotAddr s.val d.val slot f) →
    (∀ s d : Fin S.numRanks, ∀ r (_ : r < S.routeLen s d) (f : Fin S.numFields),
      p ≠ S.outAddr d.val (S.startVal s d + r) f) →
    c.mem.cell p = σ₀.cell p
  -- History logs & cleanliness
  routeLog : ∀ s d, RouteLog S s d c.history (sPh s d) (rPh s d)
  occClean : OccClean S c.history

/-! ## 7. Helper Lemmas for Extending `RouteLog`, `OccClean`, and `RingInv` -/

private def routeLog_cast {S : RingSchema} {s d : Fin S.numRanks} {h : History}
    {sPh sPh' : SenderPhase} {rPh rPh' : RecvPhase} (L : RouteLog S s d h sPh rPh)
    (hTC : sPh'.tailCount (S.routeLen s d) = sPh.tailCount (S.routeLen s d))
    (hFW : ∀ f : Fin S.numFields, sPh'.fieldWritten (S.routeLen s d) f.val = sPh.fieldWritten (S.routeLen s d) f.val)
    (hHW : sPh'.headWaited (S.routeLen s d) = sPh.headWaited (S.routeLen s d))
    (hHC : rPh'.headCount (S.routeLen s d) = rPh.headCount (S.routeLen s d))
    (hTW : rPh'.tailWaited (S.routeLen s d) = rPh.tailWaited (S.routeLen s d))
    (hSR : ∀ f : Fin S.numFields, rPh'.slotRead (S.routeLen s d) f.val = rPh.slotRead (S.routeLen s d) f.val)
    (hOW : ∀ f : Fin S.numFields, rPh'.outWritten (S.routeLen s d) f.val = rPh.outWritten (S.routeLen s d) f.val) :
    RouteLog S s d h sPh' rPh' where
  idxW := L.idxW; idxT := L.idxT; idxWT := L.idxWT; idxR := L.idxR
  idxH := L.idxH; idxWH := L.idxWH; idxOut := L.idxOut
  atW k f hk := L.atW k f (by rwa [hFW f] at hk)
  atT k hk := L.atT k (by rwa [hTC] at hk)
  atWT k hk := L.atWT k (by rwa [hTW] at hk)
  atR k f hk := L.atR k f (by rwa [hSR f] at hk)
  atH k hk := L.atH k (by rwa [hHC] at hk)
  atWH k hc hk := L.atWH k hc (by rwa [hHW] at hk)
  ordW_T k f hk := L.ordW_T k f (by rwa [hTC] at hk)
  ordT_mono hlt hk := L.ordT_mono hlt (by rwa [hTC] at hk)
  ordWT_R k f hk := L.ordWT_R k f (by rwa [hSR f] at hk)
  ordR_H k f hk := L.ordR_H k f (by rwa [hHC] at hk)
  ordH_mono hlt hk := L.ordH_mono hlt (by rwa [hHC] at hk)
  ordWH_W k f hc hk := L.ordWH_W k f hc (by rwa [hFW f] at hk)
  rfTail k hk := by
    obtain ⟨m, h1, h2, h3⟩ := L.rfTail k (by rwa [hTW] at hk)
    exact ⟨m, h1, by rwa [hTC], h3⟩
  rfHead k hc hk := by
    obtain ⟨m, h1, h2, h3⟩ := L.rfHead k hc (by rwa [hHW] at hk)
    exact ⟨m, h1, by rwa [hHC], h3⟩
  tailWriteBound i x k m ha hacc hw := by
    have ⟨h1, h2⟩ := L.tailWriteBound i x k m ha hacc hw
    exact ⟨by rwa [hTC], by rwa [hTC]⟩
  headWriteBound i x k m ha hacc hw := by
    have ⟨h1, h2⟩ := L.headWriteBound i x k m ha hacc hw
    exact ⟨by rwa [hHC], by rwa [hHC]⟩
  slotOnly slot f i x k m ha hacc := by
    rcases L.slotOnly slot f i x k m ha hacc with ⟨r, hr, hm, hi⟩ | ⟨r, hr, hm, hi⟩
    · exact Or.inl ⟨r, by rwa [hFW f], hm, hi⟩
    · exact Or.inr ⟨r, by rwa [hSR f], hm, hi⟩
  outOnly r hr f i x k m ha hacc := by
    have ⟨h1, h2⟩ := L.outOnly r hr f i x k m ha hacc
    exact ⟨by rwa [hOW f], h2⟩

private def routeLog_append_irrel {S : RingSchema} {s d : Fin S.numRanks} {h : History}
    {sPh : SenderPhase} {rPh : RecvPhase} (L : RouteLog S s d h sPh rPh) {occ : Occurrence}
    (hNoTail : ∀ k m, occ.access (tailAddr s.val d.val) k m → k.writes = false)
    (hNoHead : ∀ k m, occ.access (headAddr s.val d.val) k m → k.writes = false)
    (hNoSlot : ∀ slot f k m, ¬ occ.access (S.slotAddr s.val d.val slot f) k m)
    (hNoOut : ∀ r (_ : r < S.routeLen s d) f k m,
      ¬ occ.access (S.outAddr d.val (S.startVal s d + r) f) k m) :
    RouteLog S s d (h ++ [occ]) sPh rPh where
  idxW := L.idxW
  idxT := L.idxT
  idxWT := L.idxWT
  idxR := L.idxR
  idxH := L.idxH
  idxWH := L.idxWH
  idxOut := L.idxOut
  atW k f hk := by
    have ⟨hlt, hat⟩ := L.atW k f hk
    exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
  atT k hk := by
    have ⟨hlt, hat⟩ := L.atT k hk
    exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
  atWT k hk := by
    have ⟨hlt, hat⟩ := L.atWT k hk
    exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
  atR k f hk := by
    have ⟨hlt, hat⟩ := L.atR k f hk
    exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
  atH k hk := by
    have ⟨hlt, hat⟩ := L.atH k hk
    exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
  atWH k hcap hk := by
    have ⟨hlt, hat⟩ := L.atWH k hcap hk
    exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
  ordW_T := L.ordW_T
  ordT_mono := L.ordT_mono
  ordWT_R := L.ordWT_R
  ordR_H := L.ordR_H
  ordH_mono := L.ordH_mono
  ordWH_W := L.ordWH_W
  rfTail k hk := by
    obtain ⟨m, hkm, hm, hrf⟩ := L.rfTail k hk
    exact ⟨m, hkm, hm, readsFrom_append hrf (Nat.le_of_lt (L.atWT k hk).1)⟩
  rfHead k hcap hk := by
    obtain ⟨m, hkm, hm, hrf⟩ := L.rfHead k hcap hk
    exact ⟨m, hkm, hm, readsFrom_append hrf (Nat.le_of_lt (L.atWH k hcap hk).1)⟩
  tailWriteBound i x k m hAt hAcc hW := by
    by_cases hi : i < h.length
    · rw [List.getElem?_append_left hi] at hAt
      exact L.tailWriteBound i x k m hAt hAcc hW
    · have hEq : i = h.length := by
        have hlt : i < (h ++ [occ]).length := by
          by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at hAt; cases hAt
        simp at hlt; omega
      subst hEq
      simp at hAt; subst hAt
      have := hNoTail k m hAcc; simp [this] at hW
  headWriteBound i x k m hAt hAcc hW := by
    by_cases hi : i < h.length
    · rw [List.getElem?_append_left hi] at hAt
      exact L.headWriteBound i x k m hAt hAcc hW
    · have hEq : i = h.length := by
        have hlt : i < (h ++ [occ]).length := by
          by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at hAt; cases hAt
        simp at hlt; omega
      subst hEq
      simp at hAt; subst hAt
      have := hNoHead k m hAcc; simp [this] at hW
  slotOnly slot f i x k m hAt hAcc := by
    by_cases hi : i < h.length
    · rw [List.getElem?_append_left hi] at hAt
      exact L.slotOnly slot f i x k m hAt hAcc
    · have hEq : i = h.length := by
        have hlt : i < (h ++ [occ]).length := by
          by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at hAt; cases hAt
        simp at hlt; omega
      subst hEq
      simp at hAt; subst hAt
      exact absurd hAcc (hNoSlot slot f k m)
  outOnly r hr f i x k m hAt hAcc := by
    by_cases hi : i < h.length
    · rw [List.getElem?_append_left hi] at hAt
      exact L.outOnly r hr f i x k m hAt hAcc
    · have hEq : i = h.length := by
        have hlt : i < (h ++ [occ]).length := by
          by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at hAt; cases hAt
        simp at hlt; omega
      subst hEq
      simp at hAt; subst hAt
      exact absurd hAcc (hNoOut r hr f k m)

private theorem occClean_append {S : RingSchema} {h : History} (hc : OccClean S h) {occ : Occurrence}
    (hNew : ∀ p k m, occ.access p k m →
      (∃ o, m = .atomic .sys o) ∨
      (∃ s d : Fin S.numRanks, ∃ (slot : Nat) (f : Fin S.numFields), p = S.slotAddr s.val d.val slot f) ∨
      (∃ s d : Fin S.numRanks, ∃ r, r < S.routeLen s d ∧ ∃ f : Fin S.numFields,
        p = S.outAddr d.val (S.startVal s d + r) f)) :
    OccClean S (h ++ [occ]) := by
  intro i x p k m hAt hAcc
  by_cases hi : i < h.length
  · rw [List.getElem?_append_left hi] at hAt
    exact hc i x p k m hAt hAcc
  · have hEq : i = h.length := by
      have hlt : i < (h ++ [occ]).length := by
        by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at hAt; cases hAt
      simp at hlt; omega
    subst hEq; simp at hAt; subst hAt
    exact hNew p k m hAcc

private theorem empty_segment_no_access (a : Agent) (p : Addr) (k : AccessKind) (m : Mode) :
    ¬ (Occurrence.segment a ∅ ∅).access p k m := by
  cases k <;> cases m <;> simp [Occurrence.access]

private theorem isControlAddr_startOff (s d : Nat) : IsControlAddr (startOff s d) :=
  Or.inl rfl

private theorem isControlAddr_endOff (s d : Nat) : IsControlAddr (endOff s d) :=
  Or.inr (Or.inl rfl)

private theorem isControlAddr_tailAddr (s d : Nat) : IsControlAddr (tailAddr s d) :=
  Or.inr (Or.inr (Or.inl rfl))

private theorem isControlAddr_headAddr (s d : Nat) : IsControlAddr (headAddr s d) :=
  Or.inr (Or.inr (Or.inr rfl))

private theorem routeLog_cast_idxH {S : RingSchema} {s d : Fin S.numRanks} {h : History}
    {s1 s2 : SenderPhase} {rPh : RecvPhase} (hs : s1 = s2) (L : RouteLog S s d h s1 rPh) :
    (hs ▸ L).idxH = L.idxH := by cases hs; rfl

private theorem routeLog_cast_idxT {S : RingSchema} {s d : Fin S.numRanks} {h : History}
    {sPh : SenderPhase} {r1 r2 : RecvPhase} (hr : r1 = r2) (L : RouteLog S s d h sPh r1) :
    (hr ▸ L).idxT = L.idxT := by cases hr; rfl

/-- Initial configuration satisfies `RingInv` whenever `RingChannelZero S.numRanks σ₀`. -/
private noncomputable def ringInv_init (S : RingSchema) (σ₀ : DistState)
    (hZero : RingChannelZero S.numRanks σ₀) :
    RingInv S σ₀ ((ringLaunch S repairedRingVariant).initial σ₀) where
  pendingEmpty := rfl
  noInit _ hx := by cases hx
  sPh _ _ := .startOff false
  rPh _ _ := .waitStart false
  validS _ _ := trivial
  validR _ _ := trivial
  pcS s d := by simp [Launch.initial, ringLaunch, senderGroup, senderPhaseCursor, s.isLt, d.isLt]
  pcR s d := by
    simp [Launch.initial, ringLaunch, recvGroup, recvPhaseCursor, repairedRingVariant, s.isLt, d.isLt]
  pcOther a hS hR := by
    simp only [Launch.initial, ringLaunch, repairedRingVariant]
    cases a with
    | rank _ | cta _ | thread _ _ _ => rfl
    | group c g =>
      rcases c with ⟨r, pid⟩
      cases pid with
      | nil => simp
      | cons x xs =>
        cases xs with
        | cons _ _ => simp
        | nil =>
          cases x with
          | zero =>
            by_cases h : r < S.numRanks ∧ g < S.numRanks
            · exact absurd rfl (hS ⟨r, h.1⟩ ⟨g, h.2⟩)
            · simp [h]
          | succ x' =>
            cases x' with
            | zero =>
              by_cases h : r < S.numRanks ∧ g < S.numRanks
              · exact absurd rfl (hR ⟨r, h.1⟩ ⟨g, h.2⟩)
              · simp [h]
            | succ _ => simp
  ordStart _ _ h := by cases h
  ordEnd _ _ h := by cases h
  ordTail _ _ := Nat.le_refl 0
  ordHead _ _ := Nat.zero_le _
  memStart s d := by simpa [SenderPhase.startDone] using hZero.startOffZero s d
  memEnd s d := by simpa [SenderPhase.endDone] using hZero.endOffZero s d
  memTail s d := by simpa [SenderPhase.tailCount] using hZero.tailZero s d
  memHead s d := by simpa [RecvPhase.headCount] using hZero.headZero s d
  memSlot _ _ _ _ _ _ hk := by simp [SenderPhase.fieldWritten] at hk
  memOut _ _ _ _ hk := by simp [RecvPhase.outWritten] at hk
  memFrame _ _ _ _ := rfl
  routeLog s d :=
    { idxW := fun _ _ => 0, idxT := fun _ => 0, idxWT := fun _ => 0,
      idxR := fun _ _ => 0, idxH := fun _ => 0, idxWH := fun _ => 0, idxOut := fun _ _ => 0
      atW := fun _ _ h => by simp [SenderPhase.fieldWritten] at h
      atT := fun _ h => by simp [SenderPhase.tailCount] at h
      atWT := fun _ h => by simp [RecvPhase.tailWaited] at h
      atR := fun _ _ h => by simp [RecvPhase.slotRead] at h
      atH := fun _ h => by simp [RecvPhase.headCount] at h
      atWH := fun _ _ h => by simp [SenderPhase.headWaited] at h
      ordW_T := fun _ _ h => by simp [SenderPhase.tailCount] at h
      ordT_mono := fun _ h => by simp [SenderPhase.tailCount] at h
      ordWT_R := fun _ _ h => by simp [RecvPhase.slotRead] at h
      ordR_H := fun _ _ h => by simp [RecvPhase.headCount] at h
      ordH_mono := fun _ h => by simp [RecvPhase.headCount] at h
      ordWH_W := fun _ _ _ h => by simp [SenderPhase.fieldWritten] at h
      rfTail := fun _ h => by simp [RecvPhase.tailWaited] at h
      rfHead := fun _ _ h => by simp [SenderPhase.headWaited] at h
      tailWriteBound := fun _ _ _ _ h => by simp [Launch.initial] at h
      headWriteBound := fun _ _ _ _ h => by simp [Launch.initial] at h
      slotOnly := fun _ _ _ _ _ _ h => by simp [Launch.initial] at h
      outOnly := fun _ _ _ _ _ _ _ h => by simp [Launch.initial] at h }
  occClean := fun _ _ _ _ _ h _ => by simp [Launch.initial] at h

/-! ## 8. Step Preservation of `RingInv` (Sender & Receiver Transitions) -/

-- Helper to classify which agent stepped
private theorem classify_agent {S : RingSchema} {σ₀ : DistState} {c : Config RingPC}
    (inv : RingInv S σ₀ c) {a : Agent} {cur : Cursor RingPC} (hAt : c.pc a = some cur) :
    (∃ s d : Fin S.numRanks, a = senderGroup s.val d.val) ∨
    (∃ s d : Fin S.numRanks, a = recvGroup d.val s.val) := by
  by_contra hNeither
  push Not at hNeither
  have hNone := inv.pcOther a hNeither.1 (fun d s => hNeither.2 s d)
  rw [hNone] at hAt; cases hAt

-- Helper for updating a 2-argument function at `(s₀, d₀)`
private def upd2 {α : Type} {n : Nat} (f : Fin n → Fin n → α) (s₀ d₀ : Fin n) (v : α) :
    Fin n → Fin n → α :=
  fun s d => if s = s₀ ∧ d = d₀ then v else f s d

@[simp] private theorem upd2_self {α : Type} {n : Nat} (f : Fin n → Fin n → α) (s₀ d₀ : Fin n)
    (v : α) : upd2 f s₀ d₀ v s₀ d₀ = v := by simp [upd2]

private theorem upd2_ne {α : Type} {n : Nat} (f : Fin n → Fin n → α) {s₀ d₀ s d : Fin n} (v : α)
    (h : ¬ (s = s₀ ∧ d = d₀)) : upd2 f s₀ d₀ v s d = f s d := by simp [upd2, h]

/-- Sender segment step preserves `RingInv`. -/
private noncomputable def ringInv_step_sender_segment {S : RingSchema} {σ₀ : DistState}
    {c : Config RingPC} (inv : RingInv S σ₀ c) (s₀ d₀ : Fin S.numRanks)
    {pc : RingPC} {mem : DistState}
    (hAt : c.pc (senderGroup s₀.val d₀.val) = some (.ready pc))
    (hRun : (((ringLaunch S repairedRingVariant).program (senderGroup s₀.val d₀.val)).segment pc).run c.mem = some mem) :
    RingInv S σ₀
      { c with
        mem := mem
        history := c.history ++ [.segment (senderGroup s₀.val d₀.val) ∅ ∅]
        pc := Function.update c.pc (senderGroup s₀.val d₀.val)
          (((ringLaunch S repairedRingVariant).program (senderGroup s₀.val d₀.val)).next pc c.mem).cursor } := by
  have hMem : mem = c.mem := by
    simp [ringLaunch, ringProgram] at hRun
    exact hRun.symm
  subst hMem
  have hPC : senderPhaseCursor S s₀ d₀ (inv.sPh s₀ d₀) = some (.ready pc) := by
    rw [← inv.pcS s₀ d₀]; exact hAt
  have hVal := inv.validS s₀ d₀
  -- Define new sender phase `ph'` with the exact same projections and new cursor
  let ph' : SenderPhase :=
    match inv.sPh s₀ d₀ with
    | .startOff false => .startOff true
    | .endOff false => .endOff true
    | .waitHead k false => .waitHead k true
    | .writeField k f false => .writeField k f true
    | .writeTail k false => .writeTail k true
    | .done false => .done true
    | p => p
  have hProps :
      ph'.Valid (S.routeLen s₀ d₀) S.ringCap S.numFields ∧
      senderPhaseCursor S s₀ d₀ ph' =
        (((ringLaunch S repairedRingVariant).program (senderGroup s₀.val d₀.val)).next pc c.mem).cursor ∧
      ph'.startDone = (inv.sPh s₀ d₀).startDone ∧
      ph'.endDone = (inv.sPh s₀ d₀).endDone ∧
      ph'.tailCount (S.routeLen s₀ d₀) = (inv.sPh s₀ d₀).tailCount (S.routeLen s₀ d₀) ∧
      (∀ f, ph'.fieldWritten (S.routeLen s₀ d₀) f = (inv.sPh s₀ d₀).fieldWritten (S.routeLen s₀ d₀) f) ∧
      ph'.headWaited (S.routeLen s₀ d₀) = (inv.sPh s₀ d₀).headWaited (S.routeLen s₀ d₀) := by
    cases hS : inv.sPh s₀ d₀ with
    | startOff w =>
      cases w
      · simp [hS, senderPhaseCursor] at hPC; subst hPC
        simp only [ph', hS]
        refine ⟨trivial, ?_, rfl, rfl, rfl, fun _ => rfl, rfl⟩
        simp [senderPhaseCursor, ringLaunch, ringProgram, senderGroup, s₀.isLt, d₀.isLt,
          ringSenderNext, Next.cursor]
      · simp [hS, senderPhaseCursor] at hPC
    | endOff w =>
      cases w
      · simp [hS, senderPhaseCursor] at hPC; subst hPC
        simp only [ph', hS]
        refine ⟨trivial, ?_, rfl, rfl, rfl, fun _ => rfl, rfl⟩
        simp [senderPhaseCursor, ringLaunch, ringProgram, senderGroup, s₀.isLt, d₀.isLt,
          ringSenderNext, Next.cursor]
      · simp [hS, senderPhaseCursor] at hPC
    | waitHead k w =>
      cases w
      · simp [hS, senderPhaseCursor] at hPC; subst hPC
        rw [hS] at hVal; simp only [ph', hS]
        refine ⟨hVal, ?_, rfl, rfl, rfl, fun _ => rfl, rfl⟩
        simp [senderPhaseCursor, ringLaunch, ringProgram, senderGroup, s₀.isLt, d₀.isLt,
          ringSenderNext, Next.cursor]
      · simp [hS, senderPhaseCursor] at hPC
    | writeField k f w =>
      cases w
      · simp [hS, senderPhaseCursor] at hPC; subst hPC
        rw [hS] at hVal; simp only [ph', hS]
        have hf : f < S.numFields := hVal.2
        refine ⟨hVal, ?_, rfl, rfl, rfl, fun _ => rfl, rfl⟩
        simp [senderPhaseCursor, ringLaunch, ringProgram, senderGroup, s₀.isLt, d₀.isLt,
          ringSenderNext, Next.cursor, hf]
      · simp only [hS, senderPhaseCursor] at hPC
        split_ifs at hPC <;> cases hPC
    | writeTail k w =>
      cases w
      · simp [hS, senderPhaseCursor] at hPC; subst hPC
        rw [hS] at hVal; simp only [ph', hS]
        refine ⟨hVal, ?_, rfl, rfl, rfl, fun _ => rfl, rfl⟩
        simp [senderPhaseCursor, ringLaunch, ringProgram, senderGroup, s₀.isLt, d₀.isLt,
          ringSenderNext, repairedRingVariant, Next.cursor]
      · simp [hS, senderPhaseCursor] at hPC
    | done w =>
      cases w
      · simp [hS, senderPhaseCursor] at hPC; subst hPC
        simp only [ph', hS]
        refine ⟨trivial, ?_, rfl, rfl, rfl, fun _ => rfl, rfl⟩
        simp [senderPhaseCursor, ringLaunch, ringProgram, senderGroup, s₀.isLt, d₀.isLt,
          ringSenderNext, Next.cursor]
      · simp [hS, senderPhaseCursor] at hPC
  rcases hProps with ⟨hVal', hCur', hSD, hED, hTC, hFW, hHW⟩
  refine
    { pendingEmpty := inv.pendingEmpty
      noInit := fun x hx => by
        rw [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact inv.noInit x hx
        · intro _ _ h; cases h
      sPh := upd2 inv.sPh s₀ d₀ ph'
      rPh := inv.rPh
      validS := fun s d => by
        by_cases h : s = s₀ ∧ d = d₀
        · rcases h with ⟨rfl, rfl⟩; simpa using hVal'
        · rw [upd2_ne _ _ h]; exact inv.validS s d
      validR := inv.validR
      pcS := fun s d => by
        by_cases h : s = s₀ ∧ d = d₀
        · rcases h with ⟨rfl, rfl⟩
          simp [hCur']
        · dsimp only; rw [upd2_ne _ _ h, Function.update_of_ne, inv.pcS s d]
          intro heq; have ⟨hs, hd⟩ := senderGroup_inj heq
          exact h ⟨Fin.ext hs, Fin.ext hd⟩
      pcR := fun s d => by
        dsimp only; rw [Function.update_of_ne (senderGroup_ne_recvGroup _ _ _ _).symm]
        exact inv.pcR s d
      pcOther := fun a hS hR => by
        dsimp only; rw [Function.update_of_ne (hS s₀ d₀)]
        exact inv.pcOther a hS hR
      ordStart := fun s d hr => by
        by_cases h : s = s₀ ∧ d = d₀
        · rcases h with ⟨rfl, rfl⟩; simp [hSD]; exact inv.ordStart s d hr
        · rw [upd2_ne _ _ h]; exact inv.ordStart s d hr
      ordEnd := fun s d hr => by
        by_cases h : s = s₀ ∧ d = d₀
        · rcases h with ⟨rfl, rfl⟩; simp [hED]; exact inv.ordEnd s d hr
        · rw [upd2_ne _ _ h]; exact inv.ordEnd s d hr
      ordTail := fun s d => by
        by_cases h : s = s₀ ∧ d = d₀
        · rcases h with ⟨rfl, rfl⟩; simp [hTC]; exact inv.ordTail s d
        · rw [upd2_ne _ _ h]; exact inv.ordTail s d
      ordHead := fun s d => by
        by_cases h : s = s₀ ∧ d = d₀
        · rcases h with ⟨rfl, rfl⟩; simp [hHW]; exact inv.ordHead s d
        · rw [upd2_ne _ _ h]; exact inv.ordHead s d
      memStart := fun s d => by
        by_cases h : s = s₀ ∧ d = d₀
        · rcases h with ⟨rfl, rfl⟩; simp [hSD]; exact inv.memStart s d
        · rw [upd2_ne _ _ h]; exact inv.memStart s d
      memEnd := fun s d => by
        by_cases h : s = s₀ ∧ d = d₀
        · rcases h with ⟨rfl, rfl⟩; simp [hED]; exact inv.memEnd s d
        · rw [upd2_ne _ _ h]; exact inv.memEnd s d
      memTail := fun s d => by
        by_cases h : s = s₀ ∧ d = d₀
        · rcases h with ⟨rfl, rfl⟩; simp [hTC]; exact inv.memTail s d
        · rw [upd2_ne _ _ h]; exact inv.memTail s d
      memHead := inv.memHead
      memSlot := fun s d slot f k hmod hlt hle => by
        by_cases h : s = s₀ ∧ d = d₀
        · rcases h with ⟨rfl, rfl⟩
          simp [hFW] at hlt hle
          exact inv.memSlot s d slot f k hmod hlt hle
        · rw [upd2_ne _ _ h] at hlt hle
          exact inv.memSlot s d slot f k hmod hlt hle
      memOut := inv.memOut
      memFrame := inv.memFrame
      routeLog := fun s d => by
        have hL := routeLog_append_irrel (inv.routeLog s d)
          (occ := .segment (senderGroup s₀.val d₀.val) ∅ ∅)
          (fun _ _ ha => absurd ha (empty_segment_no_access _ _ _ _))
          (fun _ _ ha => absurd ha (empty_segment_no_access _ _ _ _))
          (fun _ _ _ _ ha => empty_segment_no_access _ _ _ _ ha)
          (fun _ _ _ _ _ ha => empty_segment_no_access _ _ _ _ ha)
        by_cases h : s = s₀ ∧ d = d₀
        · rcases h with ⟨rfl, rfl⟩
          simp only [upd2_self]
          exact
            { idxW := hL.idxW, idxT := hL.idxT, idxWT := hL.idxWT, idxR := hL.idxR,
              idxH := hL.idxH, idxWH := hL.idxWH, idxOut := hL.idxOut
              atW := fun k f hk => hL.atW k f (by rwa [hFW] at hk)
              atT := fun k hk => hL.atT k (by rwa [hTC] at hk)
              atWT := hL.atWT
              atR := hL.atR
              atH := hL.atH
              atWH := fun k hc hk => hL.atWH k hc (by rwa [hHW] at hk)
              ordW_T := fun k f hk => hL.ordW_T k f (by rwa [hTC] at hk)
              ordT_mono := fun hlt hk => hL.ordT_mono hlt (by rwa [hTC] at hk)
              ordWT_R := hL.ordWT_R
              ordR_H := hL.ordR_H
              ordH_mono := hL.ordH_mono
              ordWH_W := fun k f hc hk => hL.ordWH_W k f hc (by rwa [hFW] at hk)
              rfTail := fun k hk => by
                obtain ⟨m, h1, h2, h3⟩ := hL.rfTail k hk
                exact ⟨m, h1, by rwa [hTC], h3⟩
              rfHead := fun k hc hk => hL.rfHead k hc (by rwa [hHW] at hk)
              tailWriteBound := fun i x k m ha hacc hw => by
                have ⟨h1, h2⟩ := hL.tailWriteBound i x k m ha hacc hw
                exact ⟨by rwa [hTC], by rwa [hTC]⟩
              headWriteBound := hL.headWriteBound
              slotOnly := fun slot f i x k m ha hacc => by
                rcases hL.slotOnly slot f i x k m ha hacc with ⟨r, hr, hm, hi⟩ | hR
                · exact Or.inl ⟨r, by rwa [hFW], hm, hi⟩
                · exact Or.inr hR
              outOnly := hL.outOnly }
        · rw [upd2_ne _ _ h]; exact hL
      occClean := occClean_append inv.occClean (fun _ _ _ ha =>
        absurd ha (empty_segment_no_access _ _ _ _)) }

/-- Receiver segment step preserves `RingInv`. -/
private noncomputable def ringInv_step_recv_segment {S : RingSchema} {σ₀ : DistState}
    {c : Config RingPC} (inv : RingInv S σ₀ c) (s₀ d₀ : Fin S.numRanks)
    {pc : RingPC} {mem : DistState}
    (hAt : c.pc (recvGroup d₀.val s₀.val) = some (.ready pc))
    (hRun : (((ringLaunch S repairedRingVariant).program (recvGroup d₀.val s₀.val)).segment pc).run c.mem = some mem) :
    RingInv S σ₀
      { c with
        mem := mem
        history := c.history ++ [.segment (recvGroup d₀.val s₀.val) ∅ ∅]
        pc := Function.update c.pc (recvGroup d₀.val s₀.val)
          (((ringLaunch S repairedRingVariant).program (recvGroup d₀.val s₀.val)).next pc c.mem).cursor } := by
  have hMem : mem = c.mem := by
    simp [ringLaunch, ringProgram] at hRun
    exact hRun.symm
  subst hMem
  have hPC : recvPhaseCursor S s₀ d₀ (inv.rPh s₀ d₀) = some (.ready pc) := by
    rw [← inv.pcR s₀ d₀]; exact hAt
  have hVal := inv.validR s₀ d₀
  let ph' : RecvPhase :=
    match inv.rPh s₀ d₀ with
    | .waitStart false => .waitStart true
    | .ldStart false => .ldStart true
    | .waitEnd false => .waitEnd true
    | .ldEnd false => .ldEnd true
    | .waitTail k false => .waitTail k true
    | .ldField k f false => .ldField k f true
    | .stOut k f false => .stOut k f true
    | .stHead k false => .stHead k true
    | .done false => .done true
    | p => p
  have hProps :
      ph'.Valid (S.routeLen s₀ d₀) S.numFields ∧
      recvPhaseCursor S s₀ d₀ ph' =
        (((ringLaunch S repairedRingVariant).program (recvGroup d₀.val s₀.val)).next pc c.mem).cursor ∧
      ph'.startWaited = (inv.rPh s₀ d₀).startWaited ∧
      ph'.endWaited = (inv.rPh s₀ d₀).endWaited ∧
      ph'.headCount (S.routeLen s₀ d₀) = (inv.rPh s₀ d₀).headCount (S.routeLen s₀ d₀) ∧
      ph'.tailWaited (S.routeLen s₀ d₀) = (inv.rPh s₀ d₀).tailWaited (S.routeLen s₀ d₀) ∧
      (∀ f, ph'.slotRead (S.routeLen s₀ d₀) f = (inv.rPh s₀ d₀).slotRead (S.routeLen s₀ d₀) f) ∧
      (∀ f, ph'.outWritten (S.routeLen s₀ d₀) f = (inv.rPh s₀ d₀).outWritten (S.routeLen s₀ d₀) f) := by
    cases hR : inv.rPh s₀ d₀ with
    | waitStart w =>
      cases w
      · simp [hR, recvPhaseCursor] at hPC; subst hPC; simp only [ph', hR]
        refine ⟨trivial, ?_, rfl, rfl, rfl, rfl, fun _ => rfl, fun _ => rfl⟩
        simp [recvPhaseCursor, ringLaunch, ringProgram, recvGroup, s₀.isLt, d₀.isLt,
          ringRecvNext, Next.cursor]
      · simp [hR, recvPhaseCursor] at hPC
    | ldStart w =>
      cases w
      · simp [hR, recvPhaseCursor] at hPC; subst hPC; simp only [ph', hR]
        refine ⟨trivial, ?_, rfl, rfl, rfl, rfl, fun _ => rfl, fun _ => rfl⟩
        simp [recvPhaseCursor, ringLaunch, ringProgram, recvGroup, s₀.isLt, d₀.isLt,
          ringRecvNext, repairedRingVariant, sysRlx, Next.cursor]
      · simp [hR, recvPhaseCursor] at hPC
    | waitEnd w =>
      cases w
      · simp [hR, recvPhaseCursor] at hPC; subst hPC; simp only [ph', hR]
        refine ⟨trivial, ?_, rfl, rfl, rfl, rfl, fun _ => rfl, fun _ => rfl⟩
        simp [recvPhaseCursor, ringLaunch, ringProgram, recvGroup, s₀.isLt, d₀.isLt,
          ringRecvNext, Next.cursor]
      · simp [hR, recvPhaseCursor] at hPC
    | ldEnd w =>
      cases w
      · simp [hR, recvPhaseCursor] at hPC; subst hPC; simp only [ph', hR]
        refine ⟨trivial, ?_, rfl, rfl, rfl, rfl, fun _ => rfl, fun _ => rfl⟩
        simp [recvPhaseCursor, ringLaunch, ringProgram, recvGroup, s₀.isLt, d₀.isLt,
          ringRecvNext, repairedRingVariant, sysRlx, Next.cursor]
      · simp [hR, recvPhaseCursor] at hPC
    | waitTail k w =>
      cases w
      · simp [hR, recvPhaseCursor] at hPC; subst hPC
        rw [hR] at hVal; simp only [ph', hR]
        refine ⟨hVal, ?_, rfl, rfl, rfl, rfl, fun _ => rfl, fun _ => rfl⟩
        simp [recvPhaseCursor, ringLaunch, ringProgram, recvGroup, s₀.isLt, d₀.isLt,
          ringRecvNext, Next.cursor]
      · simp [hR, recvPhaseCursor] at hPC
    | ldField k f w =>
      cases w
      · simp [hR, recvPhaseCursor] at hPC; subst hPC
        rw [hR] at hVal; simp only [ph', hR]
        have hf : f < S.numFields := hVal.2
        refine ⟨hVal, ?_, rfl, rfl, rfl, rfl, fun _ => rfl, fun _ => rfl⟩
        simp [recvPhaseCursor, ringLaunch, ringProgram, recvGroup, s₀.isLt, d₀.isLt,
          ringRecvNext, Next.cursor, hf]
      · simp only [hR, recvPhaseCursor] at hPC
        split_ifs at hPC <;> cases hPC
    | stOut k f w =>
      cases w
      · rw [hR] at hVal
        have hf : f < S.numFields := hVal.2
        simp [hR, recvPhaseCursor, hf] at hPC; subst hPC; simp only [ph', hR]
        refine ⟨hVal, ?_, rfl, rfl, rfl, rfl, fun _ => rfl, fun _ => rfl⟩
        simp [recvPhaseCursor, ringLaunch, ringProgram, recvGroup, s₀.isLt, d₀.isLt,
          ringRecvNext, Next.cursor, hf]
      · simp only [hR, recvPhaseCursor] at hPC
        split_ifs at hPC <;> cases hPC
    | stHead k w =>
      cases w
      · simp [hR, recvPhaseCursor] at hPC; subst hPC
        rw [hR] at hVal; simp only [ph', hR]
        refine ⟨hVal, ?_, rfl, rfl, rfl, rfl, fun _ => rfl, fun _ => rfl⟩
        simp [recvPhaseCursor, ringLaunch, ringProgram, recvGroup, s₀.isLt, d₀.isLt,
          ringRecvNext, repairedRingVariant, sysRel, Next.cursor]
      · simp [hR, recvPhaseCursor] at hPC
    | done w =>
      cases w
      · simp [hR, recvPhaseCursor] at hPC; subst hPC; simp only [ph', hR]
        refine ⟨trivial, ?_, rfl, rfl, rfl, rfl, fun _ => rfl, fun _ => rfl⟩
        simp [recvPhaseCursor, ringLaunch, ringProgram, recvGroup, s₀.isLt, d₀.isLt,
          ringRecvNext, Next.cursor]
      · simp [hR, recvPhaseCursor] at hPC
  rcases hProps with ⟨hVal', hCur', hSW, hEW, hHC, hTW, hSR, hOW⟩
  refine
    { pendingEmpty := inv.pendingEmpty
      noInit := fun x hx => by
        rw [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact inv.noInit x hx
        · intro _ _ h; cases h
      sPh := inv.sPh
      rPh := upd2 inv.rPh s₀ d₀ ph'
      validS := inv.validS
      validR := fun s d => by
        by_cases h : s = s₀ ∧ d = d₀
        · rcases h with ⟨rfl, rfl⟩; simpa using hVal'
        · rw [upd2_ne _ _ h]; exact inv.validR s d
      pcS := fun s d => by
        dsimp only; rw [Function.update_of_ne (senderGroup_ne_recvGroup _ _ _ _)]
        exact inv.pcS s d
      pcR := fun s d => by
        by_cases h : s = s₀ ∧ d = d₀
        · rcases h with ⟨rfl, rfl⟩; simp [hCur']
        · dsimp only; rw [upd2_ne _ _ h, Function.update_of_ne, inv.pcR s d]
          intro heq; have ⟨hd, hs⟩ := recvGroup_inj heq
          exact h ⟨Fin.ext hs, Fin.ext hd⟩
      pcOther := fun a hS hR => by
        dsimp only; rw [Function.update_of_ne (hR d₀ s₀)]
        exact inv.pcOther a hS hR
      ordStart := fun s d hr => by
        by_cases h : s = s₀ ∧ d = d₀
        · rcases h with ⟨rfl, rfl⟩; simp [hSW] at hr; exact inv.ordStart s d hr
        · rw [upd2_ne _ _ h] at hr; exact inv.ordStart s d hr
      ordEnd := fun s d hr => by
        by_cases h : s = s₀ ∧ d = d₀
        · rcases h with ⟨rfl, rfl⟩; simp [hEW] at hr; exact inv.ordEnd s d hr
        · rw [upd2_ne _ _ h] at hr; exact inv.ordEnd s d hr
      ordTail := fun s d => by
        by_cases h : s = s₀ ∧ d = d₀
        · rcases h with ⟨rfl, rfl⟩; simp [hTW]; exact inv.ordTail s d
        · rw [upd2_ne _ _ h]; exact inv.ordTail s d
      ordHead := fun s d => by
        by_cases h : s = s₀ ∧ d = d₀
        · rcases h with ⟨rfl, rfl⟩; simp [hHC]; exact inv.ordHead s d
        · rw [upd2_ne _ _ h]; exact inv.ordHead s d
      memStart := inv.memStart
      memEnd := inv.memEnd
      memTail := inv.memTail
      memHead := fun s d => by
        by_cases h : s = s₀ ∧ d = d₀
        · rcases h with ⟨rfl, rfl⟩; simp [hHC]; exact inv.memHead s d
        · rw [upd2_ne _ _ h]; exact inv.memHead s d
      memSlot := inv.memSlot
      memOut := fun s d f k hk => by
        by_cases h : s = s₀ ∧ d = d₀
        · rcases h with ⟨rfl, rfl⟩; simp [hOW] at hk; exact inv.memOut s d f k hk
        · rw [upd2_ne _ _ h] at hk; exact inv.memOut s d f k hk
      memFrame := inv.memFrame
      routeLog := fun s d => by
        have hL := routeLog_append_irrel (inv.routeLog s d)
          (occ := .segment (recvGroup d₀.val s₀.val) ∅ ∅)
          (fun _ _ ha => absurd ha (empty_segment_no_access _ _ _ _))
          (fun _ _ ha => absurd ha (empty_segment_no_access _ _ _ _))
          (fun _ _ _ _ ha => empty_segment_no_access _ _ _ _ ha)
          (fun _ _ _ _ _ ha => empty_segment_no_access _ _ _ _ ha)
        by_cases h : s = s₀ ∧ d = d₀
        · rcases h with ⟨rfl, rfl⟩
          simp only [upd2_self]
          exact
            { idxW := hL.idxW, idxT := hL.idxT, idxWT := hL.idxWT, idxR := hL.idxR,
              idxH := hL.idxH, idxWH := hL.idxWH, idxOut := hL.idxOut
              atW := hL.atW
              atT := hL.atT
              atWT := fun k hk => hL.atWT k (by rwa [hTW] at hk)
              atR := fun k f hk => hL.atR k f (by rwa [hSR] at hk)
              atH := fun k hk => hL.atH k (by rwa [hHC] at hk)
              atWH := hL.atWH
              ordW_T := hL.ordW_T
              ordT_mono := hL.ordT_mono
              ordWT_R := fun k f hk => hL.ordWT_R k f (by rwa [hSR] at hk)
              ordR_H := fun k f hk => hL.ordR_H k f (by rwa [hHC] at hk)
              ordH_mono := fun hlt hk => hL.ordH_mono hlt (by rwa [hHC] at hk)
              ordWH_W := hL.ordWH_W
              rfTail := fun k hk => hL.rfTail k (by rwa [hTW] at hk)
              rfHead := fun k hc hk => by
                obtain ⟨m, h1, h2, h3⟩ := hL.rfHead k hc hk
                exact ⟨m, h1, by rwa [hHC], h3⟩
              tailWriteBound := hL.tailWriteBound
              headWriteBound := fun i x k m ha hacc hw => by
                have ⟨h1, h2⟩ := hL.headWriteBound i x k m ha hacc hw
                exact ⟨by rwa [hHC], by rwa [hHC]⟩
              slotOnly := fun slot f i x k m ha hacc => by
                rcases hL.slotOnly slot f i x k m ha hacc with hW | ⟨r, hr, hm, hi⟩
                · exact Or.inl hW
                · exact Or.inr ⟨r, by rwa [hSR], hm, hi⟩
              outOnly := fun r hr f i x k m ha hacc => by
                have ⟨h1, h2⟩ := hL.outOnly r hr f i x k m ha hacc
                exact ⟨by rwa [hOW], h2⟩ }
        · rw [upd2_ne _ _ h]; exact hL
      occClean := occClean_append inv.occClean (fun _ _ _ ha =>
        absurd ha (empty_segment_no_access _ _ _ _)) }

-- Helper: `senderEnterRound S repairedRingVariant k` corresponds to an exact `SenderPhase`
private def enterRoundPhase (S : RingSchema) (k : Nat) : SenderPhase :=
  if S.ringCap ≤ k then .waitHead k false
  else if 0 < S.numFields then .writeField k 0 false
  else .writeTail k false

private theorem enterRoundPhase_props (S : RingSchema) (s d : Fin S.numRanks) {k : Nat}
    (hk : k < S.routeLen s d) :
    (enterRoundPhase S k).Valid (S.routeLen s d) S.ringCap S.numFields ∧
    senderPhaseCursor S s d (enterRoundPhase S k) =
      some (.ready (senderEnterRound S repairedRingVariant k)) ∧
    (enterRoundPhase S k).startDone = true ∧
    (enterRoundPhase S k).endDone = true ∧
    (enterRoundPhase S k).tailCount (S.routeLen s d) = k ∧
    (∀ f : Fin S.numFields, (enterRoundPhase S k).fieldWritten (S.routeLen s d) f.val = k) ∧
    (enterRoundPhase S k).headWaited (S.routeLen s d) =
      (if S.ringCap ≤ k then k else k + 1) := by
  unfold enterRoundPhase senderEnterRound
  by_cases hcap : S.ringCap ≤ k
  · simp [hcap, repairedRingVariant, SenderPhase.Valid, hk, senderPhaseCursor,
      SenderPhase.startDone, SenderPhase.endDone, SenderPhase.tailCount,
      SenderPhase.fieldWritten, SenderPhase.headWaited]
  · by_cases hnf : 0 < S.numFields
    · simp [hcap, hnf, repairedRingVariant, SenderPhase.Valid, hk, senderPhaseCursor,
        SenderPhase.startDone, SenderPhase.endDone, SenderPhase.tailCount,
        SenderPhase.fieldWritten, SenderPhase.headWaited]
    · simp [hcap, hnf, repairedRingVariant, SenderPhase.Valid, hk, senderPhaseCursor,
        SenderPhase.startDone, SenderPhase.endDone, SenderPhase.tailCount,
        SenderPhase.fieldWritten, SenderPhase.headWaited]
      intro f; exact absurd f.isLt (by omega)

/-- Sender fire step preserves `RingInv`. -/
private theorem ringInv_step_sender_fire {S : RingSchema} {σ₀ : DistState}
    {c : Config RingPC} (inv : RingInv S σ₀ c) (s₀ d₀ : Fin S.numRanks)
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → RingPC}
    {final : Machine} {values : List (Option MemCell)}
    (hAt : c.pc (senderGroup s₀.val d₀.val) = some (.waiting h t k))
    (hFG : FireGroup (ringLaunch S repairedRingVariant) (senderGroup s₀.val d₀.val)
      c.toMachine (h :: t) final values) :
    Nonempty (RingInv S σ₀ { final with pc := Function.update c.pc (senderGroup s₀.val d₀.val) (some (.ready (k values))) }) := by
  have hPC : senderPhaseCursor S s₀ d₀ (inv.sPh s₀ d₀) = some (.waiting h t k) := by
    rw [← inv.pcS s₀ d₀]; exact hAt
  have hVal := inv.validS s₀ d₀
  cases hS : inv.sPh s₀ d₀ with
  | startOff w =>
    cases w
    · simp [hS, senderPhaseCursor] at hPC
    · simp [hS, senderPhaseCursor] at hPC
      rcases hPC with ⟨rfl, rfl, rfl⟩
      cases hFG with
      | cons _ _ _ f1 frest =>
        cases frest; cases f1
        refine Nonempty.intro
          { pendingEmpty := inv.pendingEmpty
            noInit := fun x hx => by
              rw [List.mem_append, List.mem_singleton] at hx
              rcases hx with hx | rfl
              · exact inv.noInit x hx
              · intro _ _ he; simp [Occurrence.event?, stNat] at he
            sPh := upd2 inv.sPh s₀ d₀ (.endOff false)
            rPh := inv.rPh
            validS := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simp [SenderPhase.Valid]
              · rw [upd2_ne _ _ h]; exact inv.validS s d
            validR := inv.validR
            pcS := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simp only [upd2_self, Function.update_self]; rfl
              · dsimp only; rw [upd2_ne _ _ h, Function.update_of_ne, inv.pcS s d]
                intro heq; have ⟨hs, hd⟩ := senderGroup_inj heq
                exact h ⟨Fin.ext hs, Fin.ext hd⟩
            pcR := fun s d => by
              dsimp only; rw [Function.update_of_ne (senderGroup_ne_recvGroup _ _ _ _).symm]; exact inv.pcR s d
            pcOther := fun a hS' hR' => by
              dsimp only; rw [Function.update_of_ne (hS' s₀ d₀)]; exact inv.pcOther a hS' hR'
            ordStart := fun s d hr => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simp [SenderPhase.startDone]
              · rw [upd2_ne _ _ h]; exact inv.ordStart s d hr
            ordEnd := fun s d hr => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩
                have := inv.ordEnd s d hr; rw [hS] at this; cases this
              · rw [upd2_ne _ _ h]; exact inv.ordEnd s d hr
            ordTail := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simp only [upd2_self]
                have := inv.ordTail s d; rw [hS] at this; exact this
              · rw [upd2_ne _ _ h]; exact inv.ordTail s d
            ordHead := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simp [SenderPhase.headWaited]
              · rw [upd2_ne _ _ h]; exact inv.ordHead s d
            memStart := fun s d => by
              change (c.mem.putCell (startOff s₀.val d₀.val) _).cell (startOff s.val d.val) = _
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simp [SenderPhase.startDone]
              · rw [upd2_ne _ _ h, DistState.cell_putCell_ne _ (fun heq => by
                  have ⟨hs, hd⟩ := startOff_inj heq; exact h ⟨Fin.ext hs, Fin.ext hd⟩)]
                exact inv.memStart s d
            memEnd := fun s d => by
              change (c.mem.putCell (startOff s₀.val d₀.val) _).cell (endOff s.val d.val) = _
              rw [DistState.cell_putCell_ne _ (by simp [startOff, endOff])]
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simpa [hS, SenderPhase.endDone] using inv.memEnd s d
              · rw [upd2_ne _ _ h]; exact inv.memEnd s d
            memTail := fun s d => by
              change (c.mem.putCell (startOff s₀.val d₀.val) _).cell (tailAddr s.val d.val) = _
              rw [DistState.cell_putCell_ne _ (by simp [startOff, tailAddr])]
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simpa [hS, SenderPhase.tailCount] using inv.memTail s d
              · rw [upd2_ne _ _ h]; exact inv.memTail s d
            memHead := fun s d => by
              change (c.mem.putCell (startOff s₀.val d₀.val) _).cell (headAddr s.val d.val) = _
              rw [DistState.cell_putCell_ne _ (by simp [startOff, headAddr])]
              exact inv.memHead s d
            memSlot := fun s d slot f r hmod hlt hle => by
              change (c.mem.putCell (startOff s₀.val d₀.val) _).cell (S.slotAddr s.val d.val slot f) = _
              rw [DistState.cell_putCell_ne _ (fun heq =>
                S.slotAddr_not_control s.val d.val slot f (by rw [heq]; exact isControlAddr_startOff s₀.val d₀.val))]
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simp [SenderPhase.fieldWritten] at hlt
              · rw [upd2_ne _ _ h] at hlt hle; exact inv.memSlot s d slot f r hmod hlt hle
            memOut := fun s d f r hk => by
              change (c.mem.putCell (startOff s₀.val d₀.val) _).cell _ = _
              rw [DistState.cell_putCell_ne _ (fun heq =>
                S.outAddr_not_control d.val _ f (by rw [heq]; exact isControlAddr_startOff s₀.val d₀.val))]
              exact inv.memOut s d f r hk
            memFrame := fun p hCtrl hSlot hOut => by
              change (c.mem.putCell (startOff s₀.val d₀.val) _).cell p = _
              rw [DistState.cell_putCell_ne _ (fun heq => hCtrl (by rw [heq]; exact isControlAddr_startOff s₀.val d₀.val))]
              exact inv.memFrame p hCtrl hSlot hOut
            routeLog := fun s d => by
              have hL := routeLog_append_irrel (inv.routeLog s d)
                (occ := .issued (senderGroup s₀.val d₀.val)
                  (stNat (senderGroup s₀.val d₀.val) (startOff s₀.val d₀.val) sysRlx (encodeOffset (S.startVal s₀ d₀))))
                (fun _ _ ha => by simp [Occurrence.access, stNat, Event.accesses, startOff, tailAddr] at ha)
                (fun _ _ ha => by simp [Occurrence.access, stNat, Event.accesses, startOff, headAddr] at ha)
                (fun slot f _ _ ha => by
                  simp [Occurrence.access, stNat, Event.accesses] at ha
                  exact S.slotAddr_not_control s.val d.val slot f (ha.2.1 ▸ isControlAddr_startOff s₀.val d₀.val))
                (fun r _ f _ _ ha => by
                  simp [Occurrence.access, stNat, Event.accesses] at ha
                  exact S.outAddr_not_control d.val _ f (ha.2.1 ▸ isControlAddr_startOff s₀.val d₀.val))
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; rw [hS] at hL; simp only [upd2_self]
                exact routeLog_cast hL rfl (fun _ => rfl) rfl rfl rfl (fun _ => rfl) (fun _ => rfl)
              · rw [upd2_ne _ _ h]; exact hL
            occClean := occClean_append inv.occClean (fun p k m ha => by
              simp [Occurrence.access, stNat, Event.accesses, sysRlx] at ha
              exact Or.inl ⟨.relaxed, ha.2.2⟩) }
  | endOff w =>
    cases w
    · simp [hS, senderPhaseCursor] at hPC
    · simp [hS, senderPhaseCursor] at hPC
      rcases hPC with ⟨rfl, rfl, rfl⟩
      cases hFG with
      | cons _ _ _ f1 frest =>
        cases frest; cases f1
        let ph' : SenderPhase :=
          if 0 < S.routeLen s₀ d₀ then enterRoundPhase S 0 else .done false
        have hPhProps :
            ph'.Valid (S.routeLen s₀ d₀) S.ringCap S.numFields ∧
            senderPhaseCursor S s₀ d₀ ph' =
              some (.ready (if 0 < S.routeLen s₀ d₀ then senderEnterRound S repairedRingVariant 0 else .done)) ∧
            ph'.startDone = true ∧
            ph'.endDone = true ∧
            ph'.tailCount (S.routeLen s₀ d₀) = 0 ∧
            (∀ f : Fin S.numFields, ph'.fieldWritten (S.routeLen s₀ d₀) f.val = 0) ∧
            ph'.headWaited (S.routeLen s₀ d₀) ≤ S.ringCap ∧
            (∀ r, S.ringCap ≤ r → ¬ r < ph'.headWaited (S.routeLen s₀ d₀)) := by
          by_cases hlen : 0 < S.routeLen s₀ d₀
          · have hER := enterRoundPhase_props S s₀ d₀ hlen
            have hCapGt : ¬ S.ringCap ≤ 0 := by have := S.hCap; omega
            simp only [ph', if_pos hlen]
            refine ⟨hER.1, by simp [hlen, hER.2.1], hER.2.2.1, hER.2.2.2.1, hER.2.2.2.2.1,
              hER.2.2.2.2.2.1, ?_, ?_⟩
            · rw [hER.2.2.2.2.2.2, if_neg hCapGt]; exact S.hCap
            · intro r hr hlt; rw [hER.2.2.2.2.2.2, if_neg hCapGt] at hlt; have := S.hCap; omega
          · have hlen0 : S.routeLen s₀ d₀ = 0 := by omega
            simp [ph', hlen, hlen0, SenderPhase.Valid, senderPhaseCursor, SenderPhase.startDone,
              SenderPhase.endDone, SenderPhase.tailCount, SenderPhase.fieldWritten,
              SenderPhase.headWaited]
        rcases hPhProps with ⟨hVal', hCur', hSD', hED', hTC', hFW', hHWLe, hNoWH⟩
        refine Nonempty.intro
          { pendingEmpty := inv.pendingEmpty
            noInit := fun x hx => by
              rw [List.mem_append, List.mem_singleton] at hx
              rcases hx with hx | rfl
              · exact inv.noInit x hx
              · intro _ _ he; simp [Occurrence.event?, stNat] at he
            sPh := upd2 inv.sPh s₀ d₀ ph'
            rPh := inv.rPh
            validS := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simpa using hVal'
              · rw [upd2_ne _ _ h]; exact inv.validS s d
            validR := inv.validR
            pcS := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simp [hCur']
              · dsimp only; rw [upd2_ne _ _ h, Function.update_of_ne, inv.pcS s d]
                intro heq; have ⟨hs, hd⟩ := senderGroup_inj heq
                exact h ⟨Fin.ext hs, Fin.ext hd⟩
            pcR := fun s d => by
              dsimp only; rw [Function.update_of_ne (senderGroup_ne_recvGroup _ _ _ _).symm]; exact inv.pcR s d
            pcOther := fun a hS' hR' => by
              dsimp only; rw [Function.update_of_ne (hS' s₀ d₀)]; exact inv.pcOther a hS' hR'
            ordStart := fun s d hr => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simpa using hSD'
              · rw [upd2_ne _ _ h]; exact inv.ordStart s d hr
            ordEnd := fun s d hr => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simpa using hED'
              · rw [upd2_ne _ _ h]; exact inv.ordEnd s d hr
            ordTail := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simp [hTC']
                have := inv.ordTail s d; rw [hS] at this; simpa [SenderPhase.tailCount] using this
              · rw [upd2_ne _ _ h]; exact inv.ordTail s d
            ordHead := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simp; omega
              · rw [upd2_ne _ _ h]; exact inv.ordHead s d
            memStart := fun s d => by
              change (c.mem.putCell (endOff s₀.val d₀.val) _).cell (startOff s.val d.val) = _
              rw [DistState.cell_putCell_ne _ (by simp [endOff, startOff])]
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩
                rw [upd2_self, hSD']; have := inv.memStart s d; rw [hS] at this; exact this
              · rw [upd2_ne _ _ h]; exact inv.memStart s d
            memEnd := fun s d => by
              change (c.mem.putCell (endOff s₀.val d₀.val) _).cell (endOff s.val d.val) = _
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simp [hED']
              · rw [upd2_ne _ _ h, DistState.cell_putCell_ne _ (fun heq => by
                  have ⟨hs, hd⟩ := endOff_inj heq; exact h ⟨Fin.ext hs, Fin.ext hd⟩)]
                exact inv.memEnd s d
            memTail := fun s d => by
              change (c.mem.putCell (endOff s₀.val d₀.val) _).cell (tailAddr s.val d.val) = _
              rw [DistState.cell_putCell_ne _ (by simp [endOff, tailAddr])]
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩
                rw [upd2_self, hTC']; have := inv.memTail s d; rw [hS] at this; exact this
              · rw [upd2_ne _ _ h]; exact inv.memTail s d
            memHead := fun s d => by
              change (c.mem.putCell (endOff s₀.val d₀.val) _).cell (headAddr s.val d.val) = _
              rw [DistState.cell_putCell_ne _ (by simp [endOff, headAddr])]
              exact inv.memHead s d
            memSlot := fun s d slot f r hmod hlt hle => by
              change (c.mem.putCell (endOff s₀.val d₀.val) _).cell (S.slotAddr s.val d.val slot f) = _
              rw [DistState.cell_putCell_ne _ (fun heq =>
                S.slotAddr_not_control s.val d.val slot f (by rw [heq]; exact isControlAddr_endOff s₀.val d₀.val))]
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simp [hFW'] at hlt
              · rw [upd2_ne _ _ h] at hlt hle; exact inv.memSlot s d slot f r hmod hlt hle
            memOut := fun s d f r hk => by
              change (c.mem.putCell (endOff s₀.val d₀.val) _).cell _ = _
              rw [DistState.cell_putCell_ne _ (fun heq =>
                S.outAddr_not_control d.val _ f (by rw [heq]; exact isControlAddr_endOff s₀.val d₀.val))]
              exact inv.memOut s d f r hk
            memFrame := fun p hCtrl hSlot hOut => by
              change (c.mem.putCell (endOff s₀.val d₀.val) _).cell p = _
              rw [DistState.cell_putCell_ne _ (fun heq => hCtrl (by rw [heq]; exact isControlAddr_endOff s₀.val d₀.val))]
              exact inv.memFrame p hCtrl hSlot hOut
            routeLog := fun s d => by
              have hL := routeLog_append_irrel (inv.routeLog s d)
                (occ := .issued (senderGroup s₀.val d₀.val)
                  (stNat (senderGroup s₀.val d₀.val) (endOff s₀.val d₀.val) sysRlx (encodeOffset (S.endVal s₀ d₀))))
                (fun _ _ ha => by simp [Occurrence.access, stNat, Event.accesses, endOff, tailAddr] at ha)
                (fun _ _ ha => by simp [Occurrence.access, stNat, Event.accesses, endOff, headAddr] at ha)
                (fun slot f _ _ ha => by
                  simp [Occurrence.access, stNat, Event.accesses] at ha
                  exact S.slotAddr_not_control s.val d.val slot f (ha.2.1 ▸ isControlAddr_endOff s₀.val d₀.val))
                (fun r _ f _ _ ha => by
                  simp [Occurrence.access, stNat, Event.accesses] at ha
                  exact S.outAddr_not_control d.val _ f (ha.2.1 ▸ isControlAddr_endOff s₀.val d₀.val))
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩
                rw [hS] at hL
                simp only [upd2_self]
                exact
                  { idxW := hL.idxW, idxT := hL.idxT, idxWT := hL.idxWT, idxR := hL.idxR,
                    idxH := hL.idxH, idxWH := hL.idxWH, idxOut := hL.idxOut
                    atW := fun r f hr => by rw [hFW'] at hr; omega
                    atT := fun r hr => by rw [hTC'] at hr; omega
                    atWT := hL.atWT
                    atR := hL.atR
                    atH := hL.atH
                    atWH := fun r hcap hr => absurd hr (hNoWH r hcap)
                    ordW_T := fun r _ hr => by rw [hTC'] at hr; omega
                    ordT_mono := fun _ hr => by rw [hTC'] at hr; omega
                    ordWT_R := hL.ordWT_R
                    ordR_H := hL.ordR_H
                    ordH_mono := hL.ordH_mono
                    ordWH_W := fun r f _ hr => by rw [hFW'] at hr; omega
                    rfTail := fun r hr => by
                      obtain ⟨m, _, hm, _⟩ := hL.rfTail r hr
                      simp [SenderPhase.tailCount] at hm
                    rfHead := fun r hcap hr => absurd hr (hNoWH r hcap)
                    tailWriteBound := fun i x k m ha hacc hw => by
                      have ⟨h1, _⟩ := hL.tailWriteBound i x k m ha hacc hw
                      simp [SenderPhase.tailCount] at h1
                    headWriteBound := hL.headWriteBound
                    slotOnly := fun slot f i x k m ha hacc => by
                      rcases hL.slotOnly slot f i x k m ha hacc with ⟨r, hr, _⟩ | hR
                      · simp [SenderPhase.fieldWritten] at hr
                      · exact Or.inr hR
                    outOnly := hL.outOnly }
              · rw [upd2_ne _ _ h]; exact hL
            occClean := occClean_append inv.occClean (fun p k m ha => by
              simp [Occurrence.access, stNat, Event.accesses, sysRlx] at ha
              exact Or.inl ⟨.relaxed, ha.2.2⟩) }
  | waitHead k0 w =>
    cases w
    · simp [hS, senderPhaseCursor] at hPC
    · simp [hS, senderPhaseCursor] at hPC
      rcases hPC with ⟨rfl, rfl, rfl⟩
      rw [hS] at hVal
      rcases hVal with ⟨hk0, hcap0⟩
      cases hFG with
      | cons _ _ _ f1 frest =>
        cases frest
        cases f1 with
        | wait _ _ _ _ _ old hRead hHolds =>
          have hHeadMem := inv.memHead s₀ d₀
          simp [Machine.count?, hHeadMem] at hRead
          subst hRead
          simp only [Cmp.holds] at hHolds
          -- `k0 + 1 - S.ringCap ≤ (inv.rPh s₀ d₀).headCount (S.routeLen s₀ d₀)`
          have hHeadPos : 0 < (inv.rPh s₀ d₀).headCount (S.routeLen s₀ d₀) := by omega
          let ph' : SenderPhase :=
            if 0 < S.numFields then .writeField k0 0 false else .writeTail k0 false
          have hPhProps :
              ph'.Valid (S.routeLen s₀ d₀) S.ringCap S.numFields ∧
              senderPhaseCursor S s₀ d₀ ph' =
                some (.ready (if 0 < S.numFields then .sWriteField k0 0 else .sTail k0)) ∧
              ph'.startDone = true ∧
              ph'.endDone = true ∧
              ph'.tailCount (S.routeLen s₀ d₀) = k0 ∧
              (∀ f : Fin S.numFields, ph'.fieldWritten (S.routeLen s₀ d₀) f.val = k0) ∧
              ph'.headWaited (S.routeLen s₀ d₀) = k0 + 1 := by
            by_cases hnf : 0 < S.numFields
            · simp [ph', hnf, SenderPhase.Valid, hk0, senderPhaseCursor,
                SenderPhase.startDone, SenderPhase.endDone, SenderPhase.tailCount,
                SenderPhase.fieldWritten, SenderPhase.headWaited]
            · simp [ph', hnf, SenderPhase.Valid, hk0, senderPhaseCursor,
                SenderPhase.startDone, SenderPhase.endDone, SenderPhase.tailCount,
                SenderPhase.fieldWritten, SenderPhase.headWaited]
              intro f; exact absurd f.isLt (by omega)
          rcases hPhProps with ⟨hVal', hCur', hSD', hED', hTC', hFW', hHW'⟩
          -- Build `ReadsFrom` from the latest head write `m := headCount - 1` to `c.history.length`!
          let L0 := inv.routeLog s₀ d₀
          let mHead := (inv.rPh s₀ d₀).headCount (S.routeLen s₀ d₀) - 1
          have hmLt : mHead < (inv.rPh s₀ d₀).headCount (S.routeLen s₀ d₀) := by omega
          have hRFNew :
              ReadsFrom
                (c.history ++ [.issued (senderGroup s₀.val d₀.val)
                  (waitGe (senderGroup s₀.val d₀.val) (headAddr s₀.val d₀.val) (k0 + 1 - S.ringCap))])
                (L0.idxH mHead) c.history.length (.word (headAddr s₀.val d₀.val)) := by
            have hIdxLt := (L0.atH mHead hmLt).1
            refine ⟨hIdxLt, fun p x hp1 hp2 hAt => ?_, by simp [Counter.IsBarrier]⟩
            rw [List.getElem?_append_left hp2] at hAt
            intro ak am hAcc hW
            have hBound := (L0.headWriteBound p x ak am hAt hAcc hW).2
            dsimp only [mHead] at hp1; omega
          refine Nonempty.intro
            { pendingEmpty := inv.pendingEmpty
              noInit := fun x hx => by
                rw [List.mem_append, List.mem_singleton] at hx
                rcases hx with hx | rfl
                · exact inv.noInit x hx
                · intro _ _ he; simp [Occurrence.event?, waitGe] at he
              sPh := upd2 inv.sPh s₀ d₀ ph'
              rPh := inv.rPh
              validS := fun s d => by
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩; simpa using hVal'
                · rw [upd2_ne _ _ h]; exact inv.validS s d
              validR := inv.validR
              pcS := fun s d => by
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩; simp [hCur']
                · dsimp only; rw [upd2_ne _ _ h, Function.update_of_ne, inv.pcS s d]
                  intro heq; have ⟨hs, hd⟩ := senderGroup_inj heq
                  exact h ⟨Fin.ext hs, Fin.ext hd⟩
              pcR := fun s d => by
                dsimp only; rw [Function.update_of_ne (senderGroup_ne_recvGroup _ _ _ _).symm]; exact inv.pcR s d
              pcOther := fun a hS' hR' => by
                dsimp only; rw [Function.update_of_ne (hS' s₀ d₀)]; exact inv.pcOther a hS' hR'
              ordStart := fun s d hr => by
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩; simpa using hSD'
                · rw [upd2_ne _ _ h]; exact inv.ordStart s d hr
              ordEnd := fun s d hr => by
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩; simpa using hED'
                · rw [upd2_ne _ _ h]; exact inv.ordEnd s d hr
              ordTail := fun s d => by
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩
                  rw [upd2_self, hTC']; have := inv.ordTail s d; rw [hS] at this; exact this
                · rw [upd2_ne _ _ h]; exact inv.ordTail s d
              ordHead := fun s d => by
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩; rw [upd2_self, hHW']; omega
                · rw [upd2_ne _ _ h]; exact inv.ordHead s d
              memStart := fun s d => by
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩
                  rw [upd2_self, hSD']; have := inv.memStart s d; rw [hS] at this; exact this
                · rw [upd2_ne _ _ h]; exact inv.memStart s d
              memEnd := fun s d => by
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩
                  rw [upd2_self, hED']; have := inv.memEnd s d; rw [hS] at this; exact this
                · rw [upd2_ne _ _ h]; exact inv.memEnd s d
              memTail := fun s d => by
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩
                  rw [upd2_self, hTC']; have := inv.memTail s d; rw [hS] at this; exact this
                · rw [upd2_ne _ _ h]; exact inv.memTail s d
              memHead := inv.memHead
              memSlot := fun s d slot f r hmod hlt hle => by
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩
                  simp only [upd2_self, hFW'] at hlt hle
                  have := inv.memSlot s d slot f r hmod
                  rw [hS] at this; exact this hlt hle
                · rw [upd2_ne _ _ h] at hlt hle; exact inv.memSlot s d slot f r hmod hlt hle
              memOut := inv.memOut
              memFrame := inv.memFrame
              routeLog := fun s d => by
                let hL := routeLog_append_irrel (inv.routeLog s d)
                  (occ := .issued (senderGroup s₀.val d₀.val)
                    (waitGe (senderGroup s₀.val d₀.val) (headAddr s₀.val d₀.val) (k0 + 1 - S.ringCap)))
                  (fun _ _ ha => by simp [Occurrence.access, waitGe, Event.accesses, headAddr, tailAddr] at ha)
                  (fun ak _ ha => by simp [Occurrence.access, waitGe, Event.accesses] at ha; simp [ha.1, AccessKind.writes])
                  (fun slot f _ _ ha => by
                    simp [Occurrence.access, waitGe, Event.accesses] at ha
                    exact S.slotAddr_not_control s.val d.val slot f (ha.2.1 ▸ isControlAddr_headAddr s₀.val d₀.val))
                  (fun r _ f _ _ ha => by
                    simp [Occurrence.access, waitGe, Event.accesses] at ha
                    exact S.outAddr_not_control d.val _ f (ha.2.1 ▸ isControlAddr_headAddr s₀.val d₀.val))
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩
                  let hL' : RouteLog S s d _ (.waitHead k0 true) (inv.rPh s d) := hS ▸ hL
                  have hIdxEq : hL'.idxH = L0.idxH := routeLog_cast_idxH hS hL
                  simp only [upd2_self]
                  exact
                    { idxW := hL'.idxW
                      idxT := hL'.idxT
                      idxWT := hL'.idxWT
                      idxR := hL'.idxR
                      idxH := hL'.idxH
                      idxWH := fun r => if r = k0 then c.history.length else hL'.idxWH r
                      idxOut := hL'.idxOut
                      atW := fun r f hr => hL'.atW r f (by rwa [hFW' f] at hr)
                      atT := fun r hr => hL'.atT r (by rwa [hTC'] at hr)
                      atWT := hL'.atWT
                      atR := hL'.atR
                      atH := hL'.atH
                      atWH := fun r hcap hr => by
                        rw [hHW'] at hr
                        by_cases hrk : r = k0
                        · subst hrk; simp
                        · simp only [if_neg hrk]
                          exact hL'.atWH r hcap (by simp [SenderPhase.headWaited]; omega)
                      ordW_T := fun r f hr => hL'.ordW_T r f (by rwa [hTC'] at hr)
                      ordT_mono := fun hlt hr => hL'.ordT_mono hlt (by rwa [hTC'] at hr)
                      ordWT_R := hL'.ordWT_R
                      ordR_H := hL'.ordR_H
                      ordH_mono := hL'.ordH_mono
                      ordWH_W := fun r f hcap hr => by
                        rw [hFW' f] at hr
                        have hne : r ≠ k0 := by omega
                        simp only [if_neg hne]
                        exact hL'.ordWH_W r f hcap hr
                      rfTail := fun r hr => by
                        obtain ⟨m, h1, h2, h3⟩ := hL'.rfTail r hr
                        exact ⟨m, h1, by rwa [hTC'], h3⟩
                      rfHead := fun r hcap hr => by
                        rw [hHW'] at hr
                        by_cases hrk : r = k0
                        · rcases hrk with rfl
                          refine ⟨mHead, by omega, hmLt, ?_⟩
                          dsimp only; rw [if_pos rfl, hIdxEq]
                          exact hRFNew
                        · simp only [if_neg hrk]
                          exact hL'.rfHead r hcap (by simp [SenderPhase.headWaited]; omega)
                      tailWriteBound := fun i x ak am ha hacc hw => by
                        have ⟨h1, h2⟩ := hL'.tailWriteBound i x ak am ha hacc hw
                        exact ⟨by rwa [hTC'], by rwa [hTC']⟩
                      headWriteBound := hL'.headWriteBound
                      slotOnly := fun slot f i x ak am ha hacc => by
                        rcases hL'.slotOnly slot f i x ak am ha hacc with ⟨r, hr, hm, hi⟩ | hR
                        · exact Or.inl ⟨r, by rwa [hFW' f], hm, hi⟩
                        · exact Or.inr hR
                      outOnly := hL'.outOnly }
                · rw [upd2_ne _ _ h]; exact hL
              occClean := occClean_append inv.occClean (fun p ak am ha => by
                simp [Occurrence.access, waitGe, Event.accesses, sysAcq] at ha
                exact Or.inl ⟨.acquire, ha.2.2⟩) }
  | writeField k0 f0 w =>
    cases w
    · simp [hS, senderPhaseCursor] at hPC
    · rw [hS] at hVal
      rcases hVal with ⟨hk0, hf0⟩
      simp [hS, senderPhaseCursor, hf0] at hPC
      rcases hPC with ⟨rfl, rfl, rfl⟩
      cases hFG with
      | cons _ _ _ f1 frest =>
        cases frest; cases f1
        let f0Fin : Fin S.numFields := ⟨f0, hf0⟩
        let ph' : SenderPhase :=
          if f0 + 1 < S.numFields then .writeField k0 (f0 + 1) false else .writeTail k0 false
        have hPhProps :
            ph'.Valid (S.routeLen s₀ d₀) S.ringCap S.numFields ∧
            senderPhaseCursor S s₀ d₀ ph' =
              some (.ready (if f0 + 1 < S.numFields then .sWriteField k0 (f0 + 1) else .sTail k0)) ∧
            ph'.startDone = true ∧
            ph'.endDone = true ∧
            ph'.tailCount (S.routeLen s₀ d₀) = k0 ∧
            (∀ f : Fin S.numFields, ph'.fieldWritten (S.routeLen s₀ d₀) f.val =
              if f.val = f0 then k0 + 1 else (SenderPhase.writeField k0 f0 true).fieldWritten (S.routeLen s₀ d₀) f.val) ∧
            ph'.headWaited (S.routeLen s₀ d₀) = k0 + 1 := by
          by_cases hfNext : f0 + 1 < S.numFields
          · refine ⟨by simp [ph', hfNext, SenderPhase.Valid, hk0],
              by simp [ph', hfNext, senderPhaseCursor],
              by simp [ph', hfNext, SenderPhase.startDone],
              by simp [ph', hfNext, SenderPhase.endDone],
              by simp [ph', hfNext, SenderPhase.tailCount],
              fun f => by
                simp only [ph', hfNext, ↓reduceIte, SenderPhase.fieldWritten]
                split_ifs <;> omega,
              by simp [ph', hfNext, SenderPhase.headWaited]⟩
          · refine ⟨by simp [ph', hfNext, SenderPhase.Valid, hk0],
              by simp [ph', hfNext, senderPhaseCursor],
              by simp [ph', hfNext, SenderPhase.startDone],
              by simp [ph', hfNext, SenderPhase.endDone],
              by simp [ph', hfNext, SenderPhase.tailCount],
              fun f => by
                simp only [ph', hfNext, ↓reduceIte, SenderPhase.fieldWritten]
                have := f.isLt
                split_ifs <;> omega,
              by simp [ph', hfNext, SenderPhase.headWaited]⟩
        rcases hPhProps with ⟨hVal', hCur', hSD', hED', hTC', hFW', hHW'⟩
        refine Nonempty.intro
          { pendingEmpty := inv.pendingEmpty
            noInit := fun x hx => by
              rw [List.mem_append, List.mem_singleton] at hx
              rcases hx with hx | rfl
              · exact inv.noInit x hx
              · intro _ _ he; simp [Occurrence.event?, stCell] at he
            sPh := upd2 inv.sPh s₀ d₀ ph'
            rPh := inv.rPh
            validS := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simpa using hVal'
              · rw [upd2_ne _ _ h]; exact inv.validS s d
            validR := inv.validR
            pcS := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simp [hCur']
              · dsimp only; rw [upd2_ne _ _ h, Function.update_of_ne, inv.pcS s d]
                intro heq; have ⟨hs, hd⟩ := senderGroup_inj heq
                exact h ⟨Fin.ext hs, Fin.ext hd⟩
            pcR := fun s d => by
              dsimp only; rw [Function.update_of_ne (senderGroup_ne_recvGroup _ _ _ _).symm]; exact inv.pcR s d
            pcOther := fun a hS' hR' => by
              dsimp only; rw [Function.update_of_ne (hS' s₀ d₀)]; exact inv.pcOther a hS' hR'
            ordStart := fun s d hr => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simpa using hSD'
              · rw [upd2_ne _ _ h]; exact inv.ordStart s d hr
            ordEnd := fun s d hr => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simpa using hED'
              · rw [upd2_ne _ _ h]; exact inv.ordEnd s d hr
            ordTail := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩
                rw [upd2_self, hTC']; have := inv.ordTail s d; rw [hS] at this; exact this
              · rw [upd2_ne _ _ h]; exact inv.ordTail s d
            ordHead := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩
                rw [upd2_self, hHW']; have := inv.ordHead s d; rw [hS] at this; exact this
              · rw [upd2_ne _ _ h]; exact inv.ordHead s d
            memStart := fun s d => by
              change (c.mem.putCell (S.slotAddr s₀.val d₀.val (k0 % S.ringCap) f0Fin) _).cell _ = _
              rw [DistState.cell_putCell_ne _ (fun heq =>
                S.slotAddr_not_control s₀.val d₀.val _ f0Fin (heq.symm ▸ isControlAddr_startOff s.val d.val))]
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩
                rw [upd2_self, hSD']; have := inv.memStart s d; rw [hS] at this; exact this
              · rw [upd2_ne _ _ h]; exact inv.memStart s d
            memEnd := fun s d => by
              change (c.mem.putCell (S.slotAddr s₀.val d₀.val (k0 % S.ringCap) f0Fin) _).cell _ = _
              rw [DistState.cell_putCell_ne _ (fun heq =>
                S.slotAddr_not_control s₀.val d₀.val _ f0Fin (heq.symm ▸ isControlAddr_endOff s.val d.val))]
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩
                rw [upd2_self, hED']; have := inv.memEnd s d; rw [hS] at this; exact this
              · rw [upd2_ne _ _ h]; exact inv.memEnd s d
            memTail := fun s d => by
              change (c.mem.putCell (S.slotAddr s₀.val d₀.val (k0 % S.ringCap) f0Fin) _).cell _ = _
              rw [DistState.cell_putCell_ne _ (fun heq =>
                S.slotAddr_not_control s₀.val d₀.val _ f0Fin (heq.symm ▸ isControlAddr_tailAddr s.val d.val))]
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩
                rw [upd2_self, hTC']; have := inv.memTail s d; rw [hS] at this; exact this
              · rw [upd2_ne _ _ h]; exact inv.memTail s d
            memHead := fun s d => by
              change (c.mem.putCell (S.slotAddr s₀.val d₀.val (k0 % S.ringCap) f0Fin) _).cell _ = _
              rw [DistState.cell_putCell_ne _ (fun heq =>
                S.slotAddr_not_control s₀.val d₀.val _ f0Fin (heq.symm ▸ isControlAddr_headAddr s.val d.val))]
              exact inv.memHead s d
            memSlot := fun s d slot f r hmod hlt hle => by
              change (c.mem.putCell (S.slotAddr s₀.val d₀.val (k0 % S.ringCap) f0Fin) _).cell
                (S.slotAddr s.val d.val slot f) = _
              by_cases hSame : s = s₀ ∧ d = d₀ ∧ slot = k0 % S.ringCap ∧ f = f0Fin
              · rcases hSame with ⟨rfl, rfl, rfl, rfl⟩
                have hFW0 := hFW' f0Fin; simp [f0Fin] at hFW0
                rw [upd2_self, hFW0] at hlt hle
                have hrEq : r = k0 := eq_of_le_of_lt_add_of_mod_eq S.hCap (by omega) (by omega) hmod
                subst hrEq
                exact DistState.cell_putCell _ _ _
              · have hNe : S.slotAddr s.val d.val slot f ≠
                    S.slotAddr s₀.val d₀.val (k0 % S.ringCap) f0Fin := by
                  intro heq
                  obtain ⟨hs, hd, hsl, hf⟩ := S.slotAddr_inj heq
                  exact hSame ⟨Fin.ext hs, Fin.ext hd, hsl, hf⟩
                rw [DistState.cell_putCell_ne _ hNe]
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩
                  simp only [upd2_self, hFW'] at hlt hle
                  have hPrev := inv.memSlot s d slot f r hmod
                  rw [hS] at hPrev
                  by_cases hff : f.val = f0
                  · simp only [if_pos hff] at hlt hle
                    have hrNe : r ≠ k0 := by
                      intro hrEq; subst hrEq
                      exact hSame ⟨rfl, rfl, hmod.symm, Fin.ext hff⟩
                    have hFWold : (SenderPhase.writeField k0 f0 true).fieldWritten (S.routeLen s d) f.val = k0 := by
                      simp [SenderPhase.fieldWritten, hff]
                    rw [hFWold] at hPrev
                    exact hPrev (by omega) (by omega)
                  · simp only [if_neg hff] at hlt hle
                    exact hPrev hlt hle
                · rw [upd2_ne _ _ h] at hlt hle
                  exact inv.memSlot s d slot f r hmod hlt hle
            memOut := fun s d f r hk => by
              change (c.mem.putCell (S.slotAddr s₀.val d₀.val (k0 % S.ringCap) f0Fin) _).cell _ = _
              rw [DistState.cell_putCell_ne _ (S.slotAddr_ne_outAddr _ _ _ _ _ _ _).symm]
              exact inv.memOut s d f r hk
            memFrame := fun p hCtrl hSlot hOut => by
              change (c.mem.putCell (S.slotAddr s₀.val d₀.val (k0 % S.ringCap) f0Fin) _).cell p = _
              rw [DistState.cell_putCell_ne _ (hSlot s₀ d₀ (k0 % S.ringCap) f0Fin)]
              exact inv.memFrame p hCtrl hSlot hOut
            routeLog := fun s d => by
              let occ := Occurrence.issued (senderGroup s₀.val d₀.val)
                (stCell (senderGroup s₀.val d₀.val)
                  (S.slotAddr s₀.val d₀.val (k0 % S.ringCap) f0Fin) .plain (S.itemVal s₀ d₀ k0 f0Fin))
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩
                let L0 := inv.routeLog s d
                rw [hS] at L0
                simp only [upd2_self]
                exact
                  { idxW := fun r f => if r = k0 ∧ f = f0Fin then c.history.length else L0.idxW r f
                    idxT := L0.idxT
                    idxWT := L0.idxWT
                    idxR := L0.idxR
                    idxH := L0.idxH
                    idxWH := L0.idxWH
                    idxOut := L0.idxOut
                    atW := fun r f hr => by
                      rw [hFW'] at hr
                      by_cases hrf : r = k0 ∧ f = f0Fin
                      · rcases hrf with ⟨hrEq, hfEq⟩; subst hrEq; subst hfEq
                        simp only [and_self, ↓reduceIte]
                        exact ⟨by simp, by rw [List.getElem?_append_right (Nat.le_refl _)]; simp [occ, f0Fin]⟩
                      · simp only [if_neg hrf]
                        have hrOld : r < (SenderPhase.writeField k0 f0 true).fieldWritten (S.routeLen s d) f.val := by
                          by_cases hff : f.val = f0
                          · have : r ≠ k0 := fun heq => hrf ⟨heq, Fin.ext hff⟩
                            simp [hff] at hr; simp [SenderPhase.fieldWritten, hff]; omega
                          · simpa [hff] using hr
                        have ⟨hlt, hat⟩ := L0.atW r f hrOld
                        exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
                    atT := fun r hr => by
                      rw [hTC'] at hr
                      have ⟨hlt, hat⟩ := L0.atT r hr
                      exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
                    atWT := fun r hr => by
                      have ⟨hlt, hat⟩ := L0.atWT r hr
                      exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
                    atR := fun r f hr => by
                      have ⟨hlt, hat⟩ := L0.atR r f hr
                      exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
                    atH := fun r hr => by
                      have ⟨hlt, hat⟩ := L0.atH r hr
                      exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
                    atWH := fun r hcap hr => by
                      rw [hHW'] at hr
                      have ⟨hlt, hat⟩ := L0.atWH r hcap hr
                      exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
                    ordW_T := fun r f hr => by
                      rw [hTC'] at hr
                      have hne : ¬ (r = k0 ∧ f = f0Fin) := fun h' => by omega
                      simp only [if_neg hne]
                      exact L0.ordW_T r f hr
                    ordT_mono := fun hlt hr => L0.ordT_mono hlt (by rwa [hTC'] at hr)
                    ordWT_R := L0.ordWT_R
                    ordR_H := L0.ordR_H
                    ordH_mono := L0.ordH_mono
                    ordWH_W := fun r f hcap hr => by
                      rw [hFW'] at hr
                      by_cases hrf : r = k0 ∧ f = f0Fin
                      · rcases hrf with ⟨hrEq, hfEq⟩
                        subst hrEq; subst hfEq
                        simp only [if_pos (And.intro rfl rfl)]
                        exact (L0.atWH r hcap (by simp [SenderPhase.headWaited])).1
                      · simp only [if_neg hrf]
                        have hrOld : r < (SenderPhase.writeField k0 f0 true).fieldWritten (S.routeLen s d) f.val := by
                          by_cases hff : f.val = f0
                          · have : r ≠ k0 := fun heq => hrf ⟨heq, Fin.ext hff⟩
                            simp [hff] at hr; simp [SenderPhase.fieldWritten, hff]; omega
                          · simpa [hff] using hr
                        exact L0.ordWH_W r f hcap hrOld
                    rfTail := fun r hr => by
                      obtain ⟨m, h1, h2, h3⟩ := L0.rfTail r hr
                      exact ⟨m, h1, by rwa [hTC'], readsFrom_append h3 (Nat.le_of_lt (L0.atWT r hr).1)⟩
                    rfHead := fun r hcap hr => by
                      rw [hHW'] at hr
                      obtain ⟨m, h1, h2, h3⟩ := L0.rfHead r hcap hr
                      exact ⟨m, h1, h2, readsFrom_append h3 (Nat.le_of_lt (L0.atWH r hcap hr).1)⟩
                    tailWriteBound := fun i x ak am ha hacc hw => by
                      by_cases hi : i < c.history.length
                      · rw [List.getElem?_append_left hi] at ha
                        have ⟨h1, h2⟩ := L0.tailWriteBound i x ak am ha hacc hw
                        exact ⟨by rwa [hTC'], by rwa [hTC']⟩
                      · have hEq : i = c.history.length := by
                          have hlt : i < (c.history ++ [occ]).length := by
                            by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at ha; cases ha
                          simp at hlt; omega
                        subst hEq; simp at ha; subst ha
                        simp [occ, Occurrence.access, stCell, Event.accesses] at hacc
                        exact absurd (hacc.2.1.symm ▸ isControlAddr_tailAddr s.val d.val)
                          (S.slotAddr_not_control s.val d.val _ f0Fin)
                    headWriteBound := fun i x ak am ha hacc hw => by
                      by_cases hi : i < c.history.length
                      · rw [List.getElem?_append_left hi] at ha
                        exact L0.headWriteBound i x ak am ha hacc hw
                      · have hEq : i = c.history.length := by
                          have hlt : i < (c.history ++ [occ]).length := by
                            by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at ha; cases ha
                          simp at hlt; omega
                        subst hEq; simp at ha; subst ha
                        simp [occ, Occurrence.access, stCell, Event.accesses] at hacc
                        exact absurd (hacc.2.1.symm ▸ isControlAddr_headAddr s.val d.val)
                          (S.slotAddr_not_control s.val d.val _ f0Fin)
                    slotOnly := fun slot f i x ak am ha hacc => by
                      by_cases hi : i < c.history.length
                      · rw [List.getElem?_append_left hi] at ha
                        rcases L0.slotOnly slot f i x ak am ha hacc with ⟨r, hr, hm, hiEq⟩ | hR
                        · refine Or.inl ⟨r, ?_, hm, ?_⟩
                          · rw [hFW']; split_ifs with hff
                            · simp [SenderPhase.fieldWritten, hff] at hr; omega
                            · exact hr
                          · have hne : ¬ (r = k0 ∧ f = f0Fin) := by
                              rintro ⟨rfl, rfl⟩; simp [SenderPhase.fieldWritten, f0Fin] at hr
                            simp [hne, hiEq]
                        · exact Or.inr hR
                      · have hEq : i = c.history.length := by
                          have hlt : i < (c.history ++ [occ]).length := by
                            by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at ha; cases ha
                          simp at hlt; omega
                        subst hEq; simp at ha; subst ha
                        simp [occ, Occurrence.access, stCell, Event.accesses] at hacc
                        obtain ⟨_, _, hsl, hfEq⟩ := S.slotAddr_inj hacc.2.1
                        subst hsl; subst hfEq
                        refine Or.inl ⟨k0, ?_, rfl, ?_⟩
                        · have hFW0 := hFW' f0Fin; simp [f0Fin] at hFW0; rw [hFW0]; omega
                        · dsimp only; rw [if_pos (And.intro rfl rfl)]
                    outOnly := fun r hr f i x ak am ha hacc => by
                      by_cases hi : i < c.history.length
                      · rw [List.getElem?_append_left hi] at ha
                        exact L0.outOnly r hr f i x ak am ha hacc
                      · have hEq : i = c.history.length := by
                          have hlt : i < (c.history ++ [occ]).length := by
                            by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at ha; cases ha
                          simp at hlt; omega
                        subst hEq; simp at ha; subst ha
                        simp [occ, Occurrence.access, stCell, Event.accesses] at hacc
                        exact absurd hacc.2.1.symm (S.slotAddr_ne_outAddr _ _ _ _ _ _ _) }
              · rw [upd2_ne _ _ h]
                exact routeLog_append_irrel (inv.routeLog s d) (occ := occ)
                  (fun _ _ ha => by
                    simp [occ, Occurrence.access, stCell, Event.accesses] at ha
                    exact absurd (ha.2.1.symm ▸ isControlAddr_tailAddr s.val d.val)
                      (S.slotAddr_not_control s₀.val d₀.val _ f0Fin))
                  (fun _ _ ha => by
                    simp [occ, Occurrence.access, stCell, Event.accesses] at ha
                    exact absurd (ha.2.1.symm ▸ isControlAddr_headAddr s.val d.val)
                      (S.slotAddr_not_control s₀.val d₀.val _ f0Fin))
                  (fun slot f _ _ ha => by
                    simp [occ, Occurrence.access, stCell, Event.accesses] at ha
                    obtain ⟨hs, hd, _, _⟩ := S.slotAddr_inj ha.2.1
                    exact h ⟨Fin.ext hs, Fin.ext hd⟩)
                  (fun r _ f _ _ ha => by
                    simp [occ, Occurrence.access, stCell, Event.accesses] at ha
                    exact S.slotAddr_ne_outAddr _ _ _ _ _ _ _ ha.2.1.symm)
            occClean := occClean_append inv.occClean (fun p ak am ha => by
              simp [Occurrence.access, stCell, Event.accesses] at ha
              exact Or.inr (Or.inl ⟨s₀, d₀, k0 % S.ringCap, f0Fin, ha.2.1⟩)) }
  | writeTail k0 w =>
    cases w
    · simp [hS, senderPhaseCursor] at hPC
    · rw [hS] at hVal; simp only [SenderPhase.Valid] at hVal
      simp [hS, senderPhaseCursor] at hPC
      rcases hPC with ⟨rfl, rfl, rfl⟩
      cases hFG with
      | cons _ _ _ f1 frest =>
        cases frest; cases f1
        let ph' : SenderPhase :=
          if k0 + 1 < S.routeLen s₀ d₀ then enterRoundPhase S (k0 + 1) else .done false
        have hPhProps :
            ph'.Valid (S.routeLen s₀ d₀) S.ringCap S.numFields ∧
            senderPhaseCursor S s₀ d₀ ph' =
              some (.ready (if k0 + 1 < S.routeLen s₀ d₀ then
                senderEnterRound S repairedRingVariant (k0 + 1) else .done)) ∧
            ph'.startDone = true ∧
            ph'.endDone = true ∧
            ph'.tailCount (S.routeLen s₀ d₀) = k0 + 1 ∧
            (∀ f : Fin S.numFields, ph'.fieldWritten (S.routeLen s₀ d₀) f.val = k0 + 1) ∧
            ph'.headWaited (S.routeLen s₀ d₀) ≤ (inv.rPh s₀ d₀).headCount (S.routeLen s₀ d₀) + S.ringCap ∧
            (∀ r, S.ringCap ≤ r → r < ph'.headWaited (S.routeLen s₀ d₀) → r < k0 + 1) := by
          by_cases hkNext : k0 + 1 < S.routeLen s₀ d₀
          · have hER := enterRoundPhase_props S s₀ d₀ hkNext
            simp only [ph', if_pos hkNext]
            refine ⟨hER.1, by simp [hkNext, hER.2.1], hER.2.2.1, hER.2.2.2.1, hER.2.2.2.2.1,
              hER.2.2.2.2.2.1, ?_, ?_⟩
            · rw [hER.2.2.2.2.2.2]
              split_ifs with hcap
              · have := inv.ordHead s₀ d₀; rw [hS] at this
                simpa [SenderPhase.headWaited] using this
              · omega
            · intro r hcap hr
              rw [hER.2.2.2.2.2.2] at hr
              split_ifs at hr with hcap'
              · exact hr
              · omega
          · have hEqLen : S.routeLen s₀ d₀ = k0 + 1 := by omega
            have hOH := inv.ordHead s₀ d₀; rw [hS] at hOH
            simp only [ph', if_neg hkNext, SenderPhase.Valid, senderPhaseCursor,
              SenderPhase.startDone, SenderPhase.endDone, SenderPhase.tailCount,
              SenderPhase.fieldWritten, SenderPhase.headWaited, hEqLen]
            refine ⟨trivial, by simp [hkNext], trivial, trivial, trivial, fun _ => trivial, ?_, fun _ _ hr => hr⟩
            simp only [SenderPhase.headWaited, hEqLen] at hOH
            exact hOH
        rcases hPhProps with ⟨hVal', hCur', hSD', hED', hTC', hFW', hOH', hHWSub⟩
        let occ := Occurrence.issued (senderGroup s₀.val d₀.val)
          (stNat (senderGroup s₀.val d₀.val) (tailAddr s₀.val d₀.val) sysRel (k0 + 1))
        refine Nonempty.intro
          { pendingEmpty := inv.pendingEmpty
            noInit := fun x hx => by
              rw [List.mem_append, List.mem_singleton] at hx
              rcases hx with hx | rfl
              · exact inv.noInit x hx
              · intro _ _ he; simp [occ, Occurrence.event?, stNat] at he
            sPh := upd2 inv.sPh s₀ d₀ ph'
            rPh := inv.rPh
            validS := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simpa using hVal'
              · rw [upd2_ne _ _ h]; exact inv.validS s d
            validR := inv.validR
            pcS := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simp [hCur']
              · dsimp only; rw [upd2_ne _ _ h, Function.update_of_ne, inv.pcS s d]
                intro heq; have ⟨hs, hd⟩ := senderGroup_inj heq
                exact h ⟨Fin.ext hs, Fin.ext hd⟩
            pcR := fun s d => by
              dsimp only; rw [Function.update_of_ne (senderGroup_ne_recvGroup _ _ _ _).symm]; exact inv.pcR s d
            pcOther := fun a hS' hR' => by
              dsimp only; rw [Function.update_of_ne (hS' s₀ d₀)]; exact inv.pcOther a hS' hR'
            ordStart := fun s d hr => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simpa using hSD'
              · rw [upd2_ne _ _ h]; exact inv.ordStart s d hr
            ordEnd := fun s d hr => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simpa using hED'
              · rw [upd2_ne _ _ h]; exact inv.ordEnd s d hr
            ordTail := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩
                have := inv.ordTail s d; rw [hS] at this
                simp [hTC']; simp [SenderPhase.tailCount] at this; omega
              · rw [upd2_ne _ _ h]; exact inv.ordTail s d
            ordHead := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simpa using hOH'
              · rw [upd2_ne _ _ h]; exact inv.ordHead s d
            memStart := fun s d => by
              change (c.mem.putCell (tailAddr s₀.val d₀.val) _).cell (startOff s.val d.val) = _
              rw [DistState.cell_putCell_ne _ (by simp [tailAddr, startOff])]
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩
                rw [upd2_self, hSD']; have := inv.memStart s d; rw [hS] at this; exact this
              · rw [upd2_ne _ _ h]; exact inv.memStart s d
            memEnd := fun s d => by
              change (c.mem.putCell (tailAddr s₀.val d₀.val) _).cell (endOff s.val d.val) = _
              rw [DistState.cell_putCell_ne _ (by simp [tailAddr, endOff])]
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩
                rw [upd2_self, hED']; have := inv.memEnd s d; rw [hS] at this; exact this
              · rw [upd2_ne _ _ h]; exact inv.memEnd s d
            memTail := fun s d => by
              change (c.mem.putCell (tailAddr s₀.val d₀.val) _).cell (tailAddr s.val d.val) = _
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simp [hTC']
              · rw [upd2_ne _ _ h, DistState.cell_putCell_ne _ (fun heq => by
                  have ⟨hs, hd⟩ := tailAddr_inj heq; exact h ⟨Fin.ext hs, Fin.ext hd⟩)]
                exact inv.memTail s d
            memHead := fun s d => by
              change (c.mem.putCell (tailAddr s₀.val d₀.val) _).cell (headAddr s.val d.val) = _
              rw [DistState.cell_putCell_ne _ (by simp [tailAddr, headAddr])]
              exact inv.memHead s d
            memSlot := fun s d slot f r hmod hlt hle => by
              change (c.mem.putCell (tailAddr s₀.val d₀.val) _).cell (S.slotAddr s.val d.val slot f) = _
              rw [DistState.cell_putCell_ne _ (fun heq =>
                S.slotAddr_not_control s.val d.val slot f (by rw [heq]; exact isControlAddr_tailAddr s₀.val d₀.val))]
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩
                simp only [upd2_self, hFW'] at hlt hle
                have := inv.memSlot s d slot f r hmod; rw [hS] at this
                exact this hlt hle
              · rw [upd2_ne _ _ h] at hlt hle; exact inv.memSlot s d slot f r hmod hlt hle
            memOut := fun s d f r hk => by
              change (c.mem.putCell (tailAddr s₀.val d₀.val) _).cell _ = _
              rw [DistState.cell_putCell_ne _ (fun heq =>
                S.outAddr_not_control d.val _ f (by rw [heq]; exact isControlAddr_tailAddr s₀.val d₀.val))]
              exact inv.memOut s d f r hk
            memFrame := fun p hCtrl hSlot hOut => by
              change (c.mem.putCell (tailAddr s₀.val d₀.val) _).cell p = _
              rw [DistState.cell_putCell_ne _ (fun heq => hCtrl (by rw [heq]; exact isControlAddr_tailAddr s₀.val d₀.val))]
              exact inv.memFrame p hCtrl hSlot hOut
            routeLog := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩
                let L0 := inv.routeLog s d
                rw [hS] at L0
                simp only [upd2_self]
                exact
                  { idxW := L0.idxW
                    idxT := fun r => if r = k0 then c.history.length else L0.idxT r
                    idxWT := L0.idxWT
                    idxR := L0.idxR
                    idxH := L0.idxH
                    idxWH := L0.idxWH
                    idxOut := L0.idxOut
                    atW := fun r f hr => by
                      rw [hFW'] at hr
                      have ⟨hlt, hat⟩ := L0.atW r f hr
                      exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
                    atT := fun r hr => by
                      rw [hTC'] at hr
                      by_cases hrk : r = k0
                      · subst hrk; simp [occ]
                      · simp only [if_neg hrk]
                        have ⟨hlt, hat⟩ := L0.atT r (by simp [SenderPhase.tailCount]; omega)
                        exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
                    atWT := fun r hr => by
                      have ⟨hlt, hat⟩ := L0.atWT r hr
                      exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
                    atR := fun r f hr => by
                      have ⟨hlt, hat⟩ := L0.atR r f hr
                      exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
                    atH := fun r hr => by
                      have ⟨hlt, hat⟩ := L0.atH r hr
                      exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
                    atWH := fun r hcap hr => by
                      have hr' := hHWSub r hcap hr
                      have ⟨hlt, hat⟩ := L0.atWH r hcap hr'
                      exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
                    ordW_T := fun r f hr => by
                      rw [hTC'] at hr
                      by_cases hrk : r = k0
                      · subst hrk; simp only [if_pos rfl]
                        exact (L0.atW r f (by simp [SenderPhase.fieldWritten])).1
                      · simp only [if_neg hrk]
                        exact L0.ordW_T r f (by simp [SenderPhase.tailCount]; omega)
                    ordT_mono := fun {k₁ k₂} hlt hr => by
                      rw [hTC'] at hr
                      have h1ne : k₁ ≠ k0 := by omega
                      simp only [if_neg h1ne]
                      by_cases h2k : k₂ = k0
                      · subst h2k; simp only [if_pos rfl]
                        exact (L0.atT k₁ (by simp [SenderPhase.tailCount]; omega)).1
                      · simp only [if_neg h2k]
                        exact L0.ordT_mono hlt (by simp [SenderPhase.tailCount]; omega)
                    ordWT_R := L0.ordWT_R
                    ordR_H := L0.ordR_H
                    ordH_mono := L0.ordH_mono
                    ordWH_W := fun r f hcap hr => by
                      rw [hFW'] at hr; exact L0.ordWH_W r f hcap hr
                    rfTail := fun r hr => by
                      obtain ⟨m, h1, h2, h3⟩ := L0.rfTail r hr
                      have hmNe : m ≠ k0 := by simp [SenderPhase.tailCount] at h2; omega
                      refine ⟨m, h1, by rw [hTC']; simp [SenderPhase.tailCount] at h2; omega, ?_⟩
                      simp only [if_neg hmNe]
                      exact readsFrom_append h3 (Nat.le_of_lt (L0.atWT r hr).1)
                    rfHead := fun r hcap hr => by
                      have hr' := hHWSub r hcap hr
                      obtain ⟨m, h1, h2, h3⟩ := L0.rfHead r hcap hr'
                      exact ⟨m, h1, h2, readsFrom_append h3 (Nat.le_of_lt (L0.atWH r hcap hr').1)⟩
                    tailWriteBound := fun i x ak am ha hacc hw => by
                      rw [hTC', Nat.add_sub_cancel]
                      change 0 < k0 + 1 ∧ i ≤ if k0 = k0 then c.history.length else L0.idxT k0
                      rw [if_pos rfl]
                      refine ⟨Nat.succ_pos _, ?_⟩
                      have hlt : i < (c.history ++ [occ]).length := by
                        by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at ha; cases ha
                      simp at hlt; omega
                    headWriteBound := fun i x ak am ha hacc hw => by
                      by_cases hi : i < c.history.length
                      · rw [List.getElem?_append_left hi] at ha
                        exact L0.headWriteBound i x ak am ha hacc hw
                      · have hEq : i = c.history.length := by
                          have hlt : i < (c.history ++ [occ]).length := by
                            by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at ha; cases ha
                          simp at hlt; omega
                        subst hEq; simp at ha; subst ha
                        simp [occ, Occurrence.access, stNat, Event.accesses, tailAddr, headAddr] at hacc
                    slotOnly := fun slot f i x ak am ha hacc => by
                      by_cases hi : i < c.history.length
                      · rw [List.getElem?_append_left hi] at ha
                        rcases L0.slotOnly slot f i x ak am ha hacc with ⟨r, hr, hm, hiEq⟩ | hR
                        · exact Or.inl ⟨r, by rwa [hFW'], hm, hiEq⟩
                        · exact Or.inr hR
                      · have hEq : i = c.history.length := by
                          have hlt : i < (c.history ++ [occ]).length := by
                            by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at ha; cases ha
                          simp at hlt; omega
                        subst hEq; simp at ha; subst ha
                        simp [occ, Occurrence.access, stNat, Event.accesses] at hacc
                        exact absurd (hacc.2.1 ▸ isControlAddr_tailAddr s.val d.val)
                          (S.slotAddr_not_control s.val d.val slot f)
                    outOnly := fun r hr f i x ak am ha hacc => by
                      by_cases hi : i < c.history.length
                      · rw [List.getElem?_append_left hi] at ha
                        exact L0.outOnly r hr f i x ak am ha hacc
                      · have hEq : i = c.history.length := by
                          have hlt : i < (c.history ++ [occ]).length := by
                            by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at ha; cases ha
                          simp at hlt; omega
                        subst hEq; simp at ha; subst ha
                        simp [occ, Occurrence.access, stNat, Event.accesses] at hacc
                        exact absurd (hacc.2.1 ▸ isControlAddr_tailAddr s.val d.val)
                          (S.outAddr_not_control d.val _ f) }
              · rw [upd2_ne _ _ h]
                exact routeLog_append_irrel (inv.routeLog s d) (occ := occ)
                  (fun _ _ ha => by
                    simp [occ, Occurrence.access, stNat, Event.accesses] at ha
                    have ⟨hs, hd⟩ := tailAddr_inj ha.2.1
                    exact absurd ⟨Fin.ext hs, Fin.ext hd⟩ h)
                  (fun _ _ ha => by simp [occ, Occurrence.access, stNat, Event.accesses, tailAddr, headAddr] at ha)
                  (fun slot f _ _ ha => by
                    simp [occ, Occurrence.access, stNat, Event.accesses] at ha
                    exact S.slotAddr_not_control s.val d.val slot f (ha.2.1 ▸ isControlAddr_tailAddr s₀.val d₀.val))
                  (fun r _ f _ _ ha => by
                    simp [occ, Occurrence.access, stNat, Event.accesses] at ha
                    exact S.outAddr_not_control d.val _ f (ha.2.1 ▸ isControlAddr_tailAddr s₀.val d₀.val))
            occClean := occClean_append inv.occClean (fun p ak am ha => by
              simp [occ, Occurrence.access, stNat, Event.accesses, sysRel] at ha
              exact Or.inl ⟨.release, ha.2.2⟩) }
  | done w =>
    cases w <;> simp [hS, senderPhaseCursor] at hPC

/-- Receiver fire step preserves `RingInv`. -/
private theorem ringInv_step_recv_fire {S : RingSchema} {σ₀ : DistState}
    {c : Config RingPC} (inv : RingInv S σ₀ c) (s₀ d₀ : Fin S.numRanks)
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → RingPC}
    {final : Machine} {values : List (Option MemCell)}
    (hAt : c.pc (recvGroup d₀.val s₀.val) = some (.waiting h t k))
    (hFG : FireGroup (ringLaunch S repairedRingVariant) (recvGroup d₀.val s₀.val)
      c.toMachine (h :: t) final values) :
    Nonempty (RingInv S σ₀ { final with pc := Function.update c.pc (recvGroup d₀.val s₀.val) (some (.ready (k values))) }) := by
  have hPC : recvPhaseCursor S s₀ d₀ (inv.rPh s₀ d₀) = some (.waiting h t k) := by
    rw [← inv.pcR s₀ d₀]; exact hAt
  have hVal := inv.validR s₀ d₀
  cases hR : inv.rPh s₀ d₀ with
  | waitStart w =>
    cases w
    · simp [hR, recvPhaseCursor] at hPC
    · simp [hR, recvPhaseCursor] at hPC
      rcases hPC with ⟨rfl, rfl, rfl⟩
      cases hFG with
      | cons _ _ _ f1 frest =>
        cases frest
        cases f1 with
        | wait _ _ _ _ _ old hRead hHolds =>
          have hStartMem := inv.memStart s₀ d₀
          have hSD : (inv.sPh s₀ d₀).startDone = true := by
            cases hsd : (inv.sPh s₀ d₀).startDone
            · rw [hsd] at hStartMem; simp [Machine.count?, hStartMem] at hRead
              subst hRead; simp [Cmp.holds] at hHolds
            · rfl
          refine Nonempty.intro
            { pendingEmpty := inv.pendingEmpty
              noInit := fun x hx => by
                rw [List.mem_append, List.mem_singleton] at hx
                rcases hx with hx | rfl
                · exact inv.noInit x hx
                · intro _ _ he; simp [Occurrence.event?, waitNeZero] at he
              sPh := inv.sPh
              rPh := upd2 inv.rPh s₀ d₀ (.ldStart false)
              validS := inv.validS
              validR := fun s d => by
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩; simp [RecvPhase.Valid]
                · rw [upd2_ne _ _ h]; exact inv.validR s d
              pcS := fun s d => by
                dsimp only; rw [Function.update_of_ne (senderGroup_ne_recvGroup _ _ _ _)]; exact inv.pcS s d
              pcR := fun s d => by
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩; simp only [upd2_self, Function.update_self]; rfl
                · dsimp only; rw [upd2_ne _ _ h, Function.update_of_ne, inv.pcR s d]
                  intro heq; have ⟨hd, hs⟩ := recvGroup_inj heq; exact h ⟨Fin.ext hs, Fin.ext hd⟩
              pcOther := fun a hS' hR' => by
                dsimp only; rw [Function.update_of_ne (hR' d₀ s₀)]; exact inv.pcOther a hS' hR'
              ordStart := fun s d hr => by
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩; exact hSD
                · rw [upd2_ne _ _ h] at hr; exact inv.ordStart s d hr
              ordEnd := fun s d hr => by
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩; simp [RecvPhase.endWaited] at hr
                · rw [upd2_ne _ _ h] at hr; exact inv.ordEnd s d hr
              ordTail := fun s d => by
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩; simp [RecvPhase.tailWaited]
                · rw [upd2_ne _ _ h]; exact inv.ordTail s d
              ordHead := fun s d => by
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩
                  have := inv.ordHead s d; rw [hR] at this; simpa [RecvPhase.headCount] using this
                · rw [upd2_ne _ _ h]; exact inv.ordHead s d
              memStart := inv.memStart
              memEnd := inv.memEnd
              memTail := inv.memTail
              memHead := fun s d => by
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩; simpa [hR, RecvPhase.headCount] using inv.memHead s d
                · rw [upd2_ne _ _ h]; exact inv.memHead s d
              memSlot := inv.memSlot
              memOut := fun s d f r hr => by
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩; simp [RecvPhase.outWritten] at hr
                · rw [upd2_ne _ _ h] at hr; exact inv.memOut s d f r hr
              memFrame := inv.memFrame
              routeLog := fun s d => by
                have hL := routeLog_append_irrel (inv.routeLog s d)
                  (occ := .issued (recvGroup d₀.val s₀.val)
                    (waitNeZero (recvGroup d₀.val s₀.val) (startOff s₀.val d₀.val)))
                  (fun _ _ ha => by simp [Occurrence.access, waitNeZero, Event.accesses, startOff, tailAddr] at ha)
                  (fun _ _ ha => by simp [Occurrence.access, waitNeZero, Event.accesses, startOff, headAddr] at ha)
                  (fun slot f _ _ ha => by
                    simp [Occurrence.access, waitNeZero, Event.accesses] at ha
                    exact S.slotAddr_not_control s.val d.val slot f (ha.2.1 ▸ isControlAddr_startOff s₀.val d₀.val))
                  (fun r _ f _ _ ha => by
                    simp [Occurrence.access, waitNeZero, Event.accesses] at ha
                    exact S.outAddr_not_control d.val _ f (ha.2.1 ▸ isControlAddr_startOff s₀.val d₀.val))
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩; rw [hR] at hL; simp only [upd2_self]
                  exact routeLog_cast hL rfl (fun _ => rfl) rfl rfl rfl (fun _ => rfl) (fun _ => rfl)
                · rw [upd2_ne _ _ h]; exact hL
              occClean := occClean_append inv.occClean (fun p ak am ha => by
                simp [Occurrence.access, waitNeZero, Event.accesses, sysAcq] at ha
                exact Or.inl ⟨.acquire, ha.2.2⟩) }
  | ldStart w =>
    cases w
    · simp [hR, recvPhaseCursor] at hPC
    · simp [hR, recvPhaseCursor] at hPC
      rcases hPC with ⟨rfl, rfl, rfl⟩
      cases hFG with
      | cons _ _ _ f1 frest =>
        cases frest; cases f1
        have hSD : (inv.sPh s₀ d₀).startDone = true := inv.ordStart s₀ d₀ (by rw [hR]; rfl)
        have hStartMem := inv.memStart s₀ d₀
        rw [hSD] at hStartMem
        refine Nonempty.intro
          { pendingEmpty := inv.pendingEmpty
            noInit := fun x hx => by
              rw [List.mem_append, List.mem_singleton] at hx
              rcases hx with hx | rfl
              · exact inv.noInit x hx
              · intro _ _ he; simp [Occurrence.event?, ldCell] at he
            sPh := inv.sPh
            rPh := upd2 inv.rPh s₀ d₀ (.waitEnd false)
            validS := inv.validS
            validR := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simp [RecvPhase.Valid]
              · rw [upd2_ne _ _ h]; exact inv.validR s d
            pcS := fun s d => by
              dsimp only; rw [Function.update_of_ne (senderGroup_ne_recvGroup _ _ _ _)]; exact inv.pcS s d
            pcR := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩
                simp [recvPhaseCursor, hStartMem, readNatD]
              · dsimp only; rw [upd2_ne _ _ h, Function.update_of_ne, inv.pcR s d]
                intro heq; have ⟨hd, hs⟩ := recvGroup_inj heq; exact h ⟨Fin.ext hs, Fin.ext hd⟩
            pcOther := fun a hS' hR' => by
              dsimp only; rw [Function.update_of_ne (hR' d₀ s₀)]; exact inv.pcOther a hS' hR'
            ordStart := fun s d hr => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; exact hSD
              · rw [upd2_ne _ _ h] at hr; exact inv.ordStart s d hr
            ordEnd := fun s d hr => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simp [RecvPhase.endWaited] at hr
              · rw [upd2_ne _ _ h] at hr; exact inv.ordEnd s d hr
            ordTail := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simp [RecvPhase.tailWaited]
              · rw [upd2_ne _ _ h]; exact inv.ordTail s d
            ordHead := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩
                have := inv.ordHead s d; rw [hR] at this; simpa [RecvPhase.headCount] using this
              · rw [upd2_ne _ _ h]; exact inv.ordHead s d
            memStart := inv.memStart
            memEnd := inv.memEnd
            memTail := inv.memTail
            memHead := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simpa [hR, RecvPhase.headCount] using inv.memHead s d
              · rw [upd2_ne _ _ h]; exact inv.memHead s d
            memSlot := inv.memSlot
            memOut := fun s d f r hr => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simp [RecvPhase.outWritten] at hr
              · rw [upd2_ne _ _ h] at hr; exact inv.memOut s d f r hr
            memFrame := inv.memFrame
            routeLog := fun s d => by
              have hL := routeLog_append_irrel (inv.routeLog s d)
                (occ := .issued (recvGroup d₀.val s₀.val)
                  (ldCell (recvGroup d₀.val s₀.val) (startOff s₀.val d₀.val) sysRlx))
                (fun _ _ ha => by simp [Occurrence.access, ldCell, Event.accesses, startOff, tailAddr] at ha)
                (fun _ _ ha => by simp [Occurrence.access, ldCell, Event.accesses, startOff, headAddr] at ha)
                (fun slot f _ _ ha => by
                  simp [Occurrence.access, ldCell, Event.accesses] at ha
                  exact S.slotAddr_not_control s.val d.val slot f (ha.2.1 ▸ isControlAddr_startOff s₀.val d₀.val))
                (fun r _ f _ _ ha => by
                  simp [Occurrence.access, ldCell, Event.accesses] at ha
                  exact S.outAddr_not_control d.val _ f (ha.2.1 ▸ isControlAddr_startOff s₀.val d₀.val))
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; rw [hR] at hL; simp only [upd2_self]
                exact routeLog_cast hL rfl (fun _ => rfl) rfl rfl rfl (fun _ => rfl) (fun _ => rfl)
              · rw [upd2_ne _ _ h]; exact hL
            occClean := occClean_append inv.occClean (fun p ak am ha => by
              simp [Occurrence.access, ldCell, Event.accesses, sysRlx] at ha
              exact Or.inl ⟨.relaxed, ha.2.2⟩) }
  | waitEnd w =>
    cases w
    · simp [hR, recvPhaseCursor] at hPC
    · simp [hR, recvPhaseCursor] at hPC
      rcases hPC with ⟨rfl, rfl, rfl⟩
      cases hFG with
      | cons _ _ _ f1 frest =>
        cases frest
        cases f1 with
        | wait _ _ _ _ _ old hRead hHolds =>
          have hEndMem := inv.memEnd s₀ d₀
          have hED : (inv.sPh s₀ d₀).endDone = true := by
            cases hed : (inv.sPh s₀ d₀).endDone
            · rw [hed] at hEndMem; simp [Machine.count?, hEndMem] at hRead
              subst hRead; simp [Cmp.holds] at hHolds
            · rfl
          have hSD : (inv.sPh s₀ d₀).startDone = true := inv.ordStart s₀ d₀ (by rw [hR]; rfl)
          refine Nonempty.intro
            { pendingEmpty := inv.pendingEmpty
              noInit := fun x hx => by
                rw [List.mem_append, List.mem_singleton] at hx
                rcases hx with hx | rfl
                · exact inv.noInit x hx
                · intro _ _ he; simp [Occurrence.event?, waitNeZero] at he
              sPh := inv.sPh
              rPh := upd2 inv.rPh s₀ d₀ (.ldEnd false)
              validS := inv.validS
              validR := fun s d => by
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩; simp [RecvPhase.Valid]
                · rw [upd2_ne _ _ h]; exact inv.validR s d
              pcS := fun s d => by
                dsimp only; rw [Function.update_of_ne (senderGroup_ne_recvGroup _ _ _ _)]; exact inv.pcS s d
              pcR := fun s d => by
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩; simp only [upd2_self, Function.update_self]; rfl
                · dsimp only; rw [upd2_ne _ _ h, Function.update_of_ne, inv.pcR s d]
                  intro heq; have ⟨hd, hs⟩ := recvGroup_inj heq; exact h ⟨Fin.ext hs, Fin.ext hd⟩
              pcOther := fun a hS' hR' => by
                dsimp only; rw [Function.update_of_ne (hR' d₀ s₀)]; exact inv.pcOther a hS' hR'
              ordStart := fun s d hr => by
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩; exact hSD
                · rw [upd2_ne _ _ h] at hr; exact inv.ordStart s d hr
              ordEnd := fun s d hr => by
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩; exact hED
                · rw [upd2_ne _ _ h] at hr; exact inv.ordEnd s d hr
              ordTail := fun s d => by
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩; simp [RecvPhase.tailWaited]
                · rw [upd2_ne _ _ h]; exact inv.ordTail s d
              ordHead := fun s d => by
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩
                  have := inv.ordHead s d; rw [hR] at this; simpa [RecvPhase.headCount] using this
                · rw [upd2_ne _ _ h]; exact inv.ordHead s d
              memStart := inv.memStart
              memEnd := inv.memEnd
              memTail := inv.memTail
              memHead := fun s d => by
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩; simpa [hR, RecvPhase.headCount] using inv.memHead s d
                · rw [upd2_ne _ _ h]; exact inv.memHead s d
              memSlot := inv.memSlot
              memOut := fun s d f r hr => by
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩; simp [RecvPhase.outWritten] at hr
                · rw [upd2_ne _ _ h] at hr; exact inv.memOut s d f r hr
              memFrame := inv.memFrame
              routeLog := fun s d => by
                have hL := routeLog_append_irrel (inv.routeLog s d)
                  (occ := .issued (recvGroup d₀.val s₀.val)
                    (waitNeZero (recvGroup d₀.val s₀.val) (endOff s₀.val d₀.val)))
                  (fun _ _ ha => by simp [Occurrence.access, waitNeZero, Event.accesses, endOff, tailAddr] at ha)
                  (fun _ _ ha => by simp [Occurrence.access, waitNeZero, Event.accesses, endOff, headAddr] at ha)
                  (fun slot f _ _ ha => by
                    simp [Occurrence.access, waitNeZero, Event.accesses] at ha
                    exact S.slotAddr_not_control s.val d.val slot f (ha.2.1 ▸ isControlAddr_endOff s₀.val d₀.val))
                  (fun r _ f _ _ ha => by
                    simp [Occurrence.access, waitNeZero, Event.accesses] at ha
                    exact S.outAddr_not_control d.val _ f (ha.2.1 ▸ isControlAddr_endOff s₀.val d₀.val))
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩; rw [hR] at hL; simp only [upd2_self]
                  exact routeLog_cast hL rfl (fun _ => rfl) rfl rfl rfl (fun _ => rfl) (fun _ => rfl)
                · rw [upd2_ne _ _ h]; exact hL
              occClean := occClean_append inv.occClean (fun p ak am ha => by
                simp [Occurrence.access, waitNeZero, Event.accesses, sysAcq] at ha
                exact Or.inl ⟨.acquire, ha.2.2⟩) }
  | ldEnd w =>
    cases w
    · simp [hR, recvPhaseCursor] at hPC
    · simp [hR, recvPhaseCursor] at hPC
      rcases hPC with ⟨rfl, rfl, rfl⟩
      cases hFG with
      | cons _ _ _ f1 frest =>
        cases frest; cases f1
        have hED : (inv.sPh s₀ d₀).endDone = true := inv.ordEnd s₀ d₀ (by rw [hR]; rfl)
        have hSD : (inv.sPh s₀ d₀).startDone = true := inv.ordStart s₀ d₀ (by rw [hR]; rfl)
        have hEndMem := inv.memEnd s₀ d₀
        rw [hED] at hEndMem
        let ph' : RecvPhase := if 0 < S.routeLen s₀ d₀ then .waitTail 0 false else .done false
        have hPhProps :
            ph'.Valid (S.routeLen s₀ d₀) S.numFields ∧
            recvPhaseCursor S s₀ d₀ ph' =
              some (.ready (if 0 < S.endVal s₀ d₀ - S.startVal s₀ d₀ then
                .rWaitTail (S.startVal s₀ d₀) (S.endVal s₀ d₀ - S.startVal s₀ d₀) 0 else .done)) ∧
            ph'.headCount (S.routeLen s₀ d₀) = 0 ∧
            ph'.tailWaited (S.routeLen s₀ d₀) = 0 ∧
            (∀ f, ph'.slotRead (S.routeLen s₀ d₀) f = 0) ∧
            (∀ f, ph'.outWritten (S.routeLen s₀ d₀) f = 0) := by
          have hSub : S.endVal s₀ d₀ - S.startVal s₀ d₀ = S.routeLen s₀ d₀ := by
            simp [RingSchema.endVal]
          rw [hSub]
          by_cases hlen : 0 < S.routeLen s₀ d₀
          · simp [ph', hlen, RecvPhase.Valid, recvPhaseCursor, RecvPhase.headCount,
              RecvPhase.tailWaited, RecvPhase.slotRead, RecvPhase.outWritten]
          · have hlen0 : S.routeLen s₀ d₀ = 0 := by omega
            simp [ph', hlen, hlen0, RecvPhase.Valid, recvPhaseCursor, RecvPhase.headCount,
              RecvPhase.tailWaited, RecvPhase.slotRead, RecvPhase.outWritten]
        rcases hPhProps with ⟨hVal', hCur', hHC', hTW', hSR', hOW'⟩
        refine Nonempty.intro
          { pendingEmpty := inv.pendingEmpty
            noInit := fun x hx => by
              rw [List.mem_append, List.mem_singleton] at hx
              rcases hx with hx | rfl
              · exact inv.noInit x hx
              · intro _ _ he; simp [Occurrence.event?, ldCell] at he
            sPh := inv.sPh
            rPh := upd2 inv.rPh s₀ d₀ ph'
            validS := inv.validS
            validR := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simpa using hVal'
              · rw [upd2_ne _ _ h]; exact inv.validR s d
            pcS := fun s d => by
              dsimp only; rw [Function.update_of_ne (senderGroup_ne_recvGroup _ _ _ _)]; exact inv.pcS s d
            pcR := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩
                simpa [upd2_self, Function.update_self, hEndMem, readNatD] using hCur'.symm
              · dsimp only; rw [upd2_ne _ _ h, Function.update_of_ne, inv.pcR s d]
                intro heq; have ⟨hd, hs⟩ := recvGroup_inj heq; exact h ⟨Fin.ext hs, Fin.ext hd⟩
            pcOther := fun a hS' hR' => by
              dsimp only; rw [Function.update_of_ne (hR' d₀ s₀)]; exact inv.pcOther a hS' hR'
            ordStart := fun s d hr => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; exact hSD
              · rw [upd2_ne _ _ h] at hr; exact inv.ordStart s d hr
            ordEnd := fun s d hr => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; exact hED
              · rw [upd2_ne _ _ h] at hr; exact inv.ordEnd s d hr
            ordTail := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simp [hTW']
              · rw [upd2_ne _ _ h]; exact inv.ordTail s d
            ordHead := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩
                rw [upd2_self, hHC']; have := inv.ordHead s d; rw [hR] at this; exact this
              · rw [upd2_ne _ _ h]; exact inv.ordHead s d
            memStart := inv.memStart
            memEnd := inv.memEnd
            memTail := inv.memTail
            memHead := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩
                rw [upd2_self, hHC']; have := inv.memHead s d; rw [hR] at this; exact this
              · rw [upd2_ne _ _ h]; exact inv.memHead s d
            memSlot := inv.memSlot
            memOut := fun s d f r hr => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simp [hOW'] at hr
              · rw [upd2_ne _ _ h] at hr; exact inv.memOut s d f r hr
            memFrame := inv.memFrame
            routeLog := fun s d => by
              have hL := routeLog_append_irrel (inv.routeLog s d)
                (occ := .issued (recvGroup d₀.val s₀.val)
                  (ldCell (recvGroup d₀.val s₀.val) (endOff s₀.val d₀.val) sysRlx))
                (fun _ _ ha => by simp [Occurrence.access, ldCell, Event.accesses, endOff, tailAddr] at ha)
                (fun _ _ ha => by simp [Occurrence.access, ldCell, Event.accesses, endOff, headAddr] at ha)
                (fun slot f _ _ ha => by
                  simp [Occurrence.access, ldCell, Event.accesses] at ha
                  exact S.slotAddr_not_control s.val d.val slot f (ha.2.1 ▸ isControlAddr_endOff s₀.val d₀.val))
                (fun r _ f _ _ ha => by
                  simp [Occurrence.access, ldCell, Event.accesses] at ha
                  exact S.outAddr_not_control d.val _ f (ha.2.1 ▸ isControlAddr_endOff s₀.val d₀.val))
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩
                rw [hR] at hL
                simp only [upd2_self]
                exact
                  { idxW := hL.idxW, idxT := hL.idxT, idxWT := hL.idxWT, idxR := hL.idxR,
                    idxH := hL.idxH, idxWH := hL.idxWH, idxOut := hL.idxOut
                    atW := hL.atW
                    atT := hL.atT
                    atWT := fun r hr => by rw [hTW'] at hr; omega
                    atR := fun r f hr => by rw [hSR'] at hr; omega
                    atH := fun r hr => by rw [hHC'] at hr; omega
                    atWH := hL.atWH
                    ordW_T := hL.ordW_T
                    ordT_mono := hL.ordT_mono
                    ordWT_R := fun r f hr => by rw [hSR'] at hr; omega
                    ordR_H := fun r f hr => by rw [hHC'] at hr; omega
                    ordH_mono := fun _ hr => by rw [hHC'] at hr; omega
                    ordWH_W := hL.ordWH_W
                    rfTail := fun r hr => by rw [hTW'] at hr; omega
                    rfHead := fun r hcap hr => by
                      obtain ⟨m, _, hm, _⟩ := hL.rfHead r hcap hr
                      simp [RecvPhase.headCount] at hm
                    tailWriteBound := hL.tailWriteBound
                    headWriteBound := fun i x ak am ha hacc hw => by
                      have ⟨h1, _⟩ := hL.headWriteBound i x ak am ha hacc hw
                      simp [RecvPhase.headCount] at h1
                    slotOnly := fun slot f i x ak am ha hacc => by
                      rcases hL.slotOnly slot f i x ak am ha hacc with hW | ⟨r, hr, _⟩
                      · exact Or.inl hW
                      · simp [RecvPhase.slotRead] at hr
                    outOnly := fun r hr f i x ak am ha hacc => by
                      have ⟨h1, _⟩ := hL.outOnly r hr f i x ak am ha hacc
                      simp [RecvPhase.outWritten] at h1 }
              · rw [upd2_ne _ _ h]; exact hL
            occClean := occClean_append inv.occClean (fun p ak am ha => by
              simp [Occurrence.access, ldCell, Event.accesses, sysRlx] at ha
              exact Or.inl ⟨.relaxed, ha.2.2⟩) }
  | waitTail k0 w =>
    cases w
    · simp [hR, recvPhaseCursor] at hPC
    · simp [hR, recvPhaseCursor] at hPC
      rcases hPC with ⟨rfl, rfl, rfl⟩
      rw [hR] at hVal
      cases hFG with
      | cons _ _ _ f1 frest =>
        cases frest
        cases f1 with
        | wait _ _ _ _ _ old hRead hHolds =>
          have hTailMem := inv.memTail s₀ d₀
          simp [Machine.count?, hTailMem] at hRead
          subst hRead
          simp only [Cmp.holds] at hHolds
          have hTailPos : 0 < (inv.sPh s₀ d₀).tailCount (S.routeLen s₀ d₀) := by omega
          have hSD : (inv.sPh s₀ d₀).startDone = true := inv.ordStart s₀ d₀ (by rw [hR]; rfl)
          have hED : (inv.sPh s₀ d₀).endDone = true := inv.ordEnd s₀ d₀ (by rw [hR]; rfl)
          let ph' : RecvPhase :=
            if 0 < S.numFields then .ldField k0 0 false else .stHead k0 false
          have hPhProps :
              ph'.Valid (S.routeLen s₀ d₀) S.numFields ∧
              recvPhaseCursor S s₀ d₀ ph' =
                some (.ready (if 0 < S.numFields then
                  .rLdField (S.startVal s₀ d₀) (S.routeLen s₀ d₀) k0 0
                else .rStHead (S.startVal s₀ d₀) (S.routeLen s₀ d₀) k0)) ∧
              ph'.headCount (S.routeLen s₀ d₀) = k0 ∧
              ph'.tailWaited (S.routeLen s₀ d₀) = k0 + 1 ∧
              (∀ f : Fin S.numFields, ph'.slotRead (S.routeLen s₀ d₀) f.val = k0) ∧
              (∀ f : Fin S.numFields, ph'.outWritten (S.routeLen s₀ d₀) f.val = k0) := by
            by_cases hnf : 0 < S.numFields
            · simp only [RecvPhase.Valid] at hVal
              simp [ph', hnf, RecvPhase.Valid, hVal, recvPhaseCursor, RecvPhase.headCount,
                RecvPhase.tailWaited, RecvPhase.slotRead, RecvPhase.outWritten]
            · simp only [RecvPhase.Valid] at hVal
              simp [ph', hnf, RecvPhase.Valid, hVal, recvPhaseCursor, RecvPhase.headCount,
                RecvPhase.tailWaited, RecvPhase.slotRead, RecvPhase.outWritten]
              exact fun f => absurd f.isLt (by omega)
          rcases hPhProps with ⟨hVal', hCur', hHC', hTW', hSR', hOW'⟩
          let L0 := inv.routeLog s₀ d₀
          let mTail := (inv.sPh s₀ d₀).tailCount (S.routeLen s₀ d₀) - 1
          have hmLt : mTail < (inv.sPh s₀ d₀).tailCount (S.routeLen s₀ d₀) := by omega
          have hRFNew :
              ReadsFrom
                (c.history ++ [.issued (recvGroup d₀.val s₀.val)
                  (waitGe (recvGroup d₀.val s₀.val) (tailAddr s₀.val d₀.val) (k0 + 1))])
                (L0.idxT mTail) c.history.length (.word (tailAddr s₀.val d₀.val)) := by
            have hIdxLt := (L0.atT mTail hmLt).1
            refine ⟨hIdxLt, fun p x hp1 hp2 hAt => ?_, by simp [Counter.IsBarrier]⟩
            rw [List.getElem?_append_left hp2] at hAt
            intro ak am hAcc hW
            have hBound := (L0.tailWriteBound p x ak am hAt hAcc hW).2
            dsimp only [mTail] at hp1; omega
          refine Nonempty.intro
            { pendingEmpty := inv.pendingEmpty
              noInit := fun x hx => by
                rw [List.mem_append, List.mem_singleton] at hx
                rcases hx with hx | rfl
                · exact inv.noInit x hx
                · intro _ _ he; simp [Occurrence.event?, waitGe] at he
              sPh := inv.sPh
              rPh := upd2 inv.rPh s₀ d₀ ph'
              validS := inv.validS
              validR := fun s d => by
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩; simpa using hVal'
                · rw [upd2_ne _ _ h]; exact inv.validR s d
              pcS := fun s d => by
                dsimp only; rw [Function.update_of_ne (senderGroup_ne_recvGroup _ _ _ _)]; exact inv.pcS s d
              pcR := fun s d => by
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩; simp [hCur']
                · dsimp only; rw [upd2_ne _ _ h, Function.update_of_ne, inv.pcR s d]
                  intro heq; have ⟨hd, hs⟩ := recvGroup_inj heq; exact h ⟨Fin.ext hs, Fin.ext hd⟩
              pcOther := fun a hS' hR' => by
                dsimp only; rw [Function.update_of_ne (hR' d₀ s₀)]; exact inv.pcOther a hS' hR'
              ordStart := fun s d hr => by
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩; exact hSD
                · rw [upd2_ne _ _ h] at hr; exact inv.ordStart s d hr
              ordEnd := fun s d hr => by
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩; exact hED
                · rw [upd2_ne _ _ h] at hr; exact inv.ordEnd s d hr
              ordTail := fun s d => by
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩; simp [hTW']; omega
                · rw [upd2_ne _ _ h]; exact inv.ordTail s d
              ordHead := fun s d => by
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩
                  rw [upd2_self, hHC']; have := inv.ordHead s d; rw [hR] at this; exact this
                · rw [upd2_ne _ _ h]; exact inv.ordHead s d
              memStart := inv.memStart
              memEnd := inv.memEnd
              memTail := inv.memTail
              memHead := fun s d => by
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩
                  rw [upd2_self, hHC']; have := inv.memHead s d; rw [hR] at this; exact this
                · rw [upd2_ne _ _ h]; exact inv.memHead s d
              memSlot := inv.memSlot
              memOut := fun s d f r hr => by
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩
                  simp only [upd2_self, hOW'] at hr
                  have := inv.memOut s d f r; rw [hR] at this; exact this hr
                · rw [upd2_ne _ _ h] at hr; exact inv.memOut s d f r hr
              memFrame := inv.memFrame
              routeLog := fun s d => by
                let hL := routeLog_append_irrel (inv.routeLog s d)
                  (occ := .issued (recvGroup d₀.val s₀.val)
                    (waitGe (recvGroup d₀.val s₀.val) (tailAddr s₀.val d₀.val) (k0 + 1)))
                  (fun ak _ ha => by simp [Occurrence.access, waitGe, Event.accesses] at ha; simp [ha.1, AccessKind.writes])
                  (fun _ _ ha => by simp [Occurrence.access, waitGe, Event.accesses, tailAddr, headAddr] at ha)
                  (fun slot f _ _ ha => by
                    simp [Occurrence.access, waitGe, Event.accesses] at ha
                    exact S.slotAddr_not_control s.val d.val slot f (ha.2.1 ▸ isControlAddr_tailAddr s₀.val d₀.val))
                  (fun r _ f _ _ ha => by
                    simp [Occurrence.access, waitGe, Event.accesses] at ha
                    exact S.outAddr_not_control d.val _ f (ha.2.1 ▸ isControlAddr_tailAddr s₀.val d₀.val))
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩
                  let hL' : RouteLog S s d _ (inv.sPh s d) (.waitTail k0 true) := hR ▸ hL
                  have hIdxEq : hL'.idxT = L0.idxT := routeLog_cast_idxT hR hL
                  simp only [upd2_self]
                  exact
                    { idxW := hL'.idxW
                      idxT := hL'.idxT
                      idxWT := fun r => if r = k0 then c.history.length else hL'.idxWT r
                      idxR := hL'.idxR
                      idxH := hL'.idxH
                      idxWH := hL'.idxWH
                      idxOut := hL'.idxOut
                      atW := hL'.atW
                      atT := hL'.atT
                      atWT := fun r hr => by
                        rw [hTW'] at hr
                        by_cases hrk : r = k0
                        · subst hrk; simp
                        · simp only [if_neg hrk]
                          exact hL'.atWT r (by simp [RecvPhase.tailWaited]; omega)
                      atR := fun r f hr => hL'.atR r f (by rwa [hSR' f] at hr)
                      atH := fun r hr => hL'.atH r (by rwa [hHC'] at hr)
                      atWH := hL'.atWH
                      ordW_T := hL'.ordW_T
                      ordT_mono := hL'.ordT_mono
                      ordWT_R := fun r f hr => by
                        rw [hSR' f] at hr
                        have hne : r ≠ k0 := by omega
                        simp only [if_neg hne]
                        exact hL'.ordWT_R r f hr
                      ordR_H := fun r f hr => hL'.ordR_H r f (by rwa [hHC'] at hr)
                      ordH_mono := fun hlt hr => hL'.ordH_mono hlt (by rwa [hHC'] at hr)
                      ordWH_W := hL'.ordWH_W
                      rfTail := fun r hr => by
                        rw [hTW'] at hr
                        by_cases hrk : r = k0
                        · rcases hrk with rfl
                          refine ⟨mTail, by omega, hmLt, ?_⟩
                          dsimp only; rw [if_pos rfl, hIdxEq]
                          exact hRFNew
                        · simp only [if_neg hrk]
                          exact hL'.rfTail r (by simp [RecvPhase.tailWaited]; omega)
                      rfHead := fun r hcap hr => by
                        obtain ⟨m, h1, h2, h3⟩ := hL'.rfHead r hcap hr
                        exact ⟨m, h1, by rwa [hHC'], h3⟩
                      tailWriteBound := hL'.tailWriteBound
                      headWriteBound := fun i x ak am ha hacc hw => by
                        have ⟨h1, h2⟩ := hL'.headWriteBound i x ak am ha hacc hw
                        exact ⟨by rwa [hHC'], by rwa [hHC']⟩
                      slotOnly := fun slot f i x ak am ha hacc => by
                        rcases hL'.slotOnly slot f i x ak am ha hacc with hW | ⟨r, hr, hm, hi⟩
                        · exact Or.inl hW
                        · exact Or.inr ⟨r, by rwa [hSR' f], hm, hi⟩
                      outOnly := fun r hr f i x ak am ha hacc => by
                        have ⟨h1, h2⟩ := hL'.outOnly r hr f i x ak am ha hacc
                        exact ⟨by rwa [hOW' f], h2⟩ }
                · rw [upd2_ne _ _ h]; exact hL
              occClean := occClean_append inv.occClean (fun p ak am ha => by
                simp [Occurrence.access, waitGe, Event.accesses, sysAcq] at ha
                exact Or.inl ⟨.acquire, ha.2.2⟩) }
  | ldField k0 f0 w =>
    cases w
    · simp [hR, recvPhaseCursor] at hPC
    · rw [hR] at hVal
      rcases hVal with ⟨hk0, hf0⟩
      simp [hR, recvPhaseCursor, hf0] at hPC
      rcases hPC with ⟨rfl, rfl, rfl⟩
      cases hFG with
      | cons _ _ _ f1 frest =>
        cases frest; cases f1
        let f0Fin : Fin S.numFields := ⟨f0, hf0⟩
        -- Crucial slot-value check: `c.mem.cell (S.slotAddr s₀ d₀ (k0 % ringCap) f0Fin) = S.itemVal s₀ d₀ k0 f0Fin`!
        have hSB := senderPhase_proj_bounds (inv.validS s₀ d₀) f0Fin.val
        have hOT := inv.ordTail s₀ d₀; rw [hR] at hOT; simp [RecvPhase.tailWaited] at hOT
        have hOH := inv.ordHead s₀ d₀; rw [hR] at hOH; simp [RecvPhase.headCount] at hOH
        have hSlotEq : c.mem.cell (S.slotAddr s₀.val d₀.val (k0 % S.ringCap) f0Fin) =
            S.itemVal s₀ d₀ k0 f0Fin :=
          inv.memSlot s₀ d₀ (k0 % S.ringCap) f0Fin k0 rfl (by omega) (by omega)
        have hSD : (inv.sPh s₀ d₀).startDone = true := inv.ordStart s₀ d₀ (by rw [hR]; rfl)
        have hED : (inv.sPh s₀ d₀).endDone = true := inv.ordEnd s₀ d₀ (by rw [hR]; rfl)
        let occ := Occurrence.issued (recvGroup d₀.val s₀.val)
          (ldCell (recvGroup d₀.val s₀.val) (S.slotAddr s₀.val d₀.val (k0 % S.ringCap) f0Fin) .plain)
        refine Nonempty.intro
          { pendingEmpty := inv.pendingEmpty
            noInit := fun x hx => by
              rw [List.mem_append, List.mem_singleton] at hx
              rcases hx with hx | rfl
              · exact inv.noInit x hx
              · intro _ _ he; simp [occ, Occurrence.event?, ldCell] at he
            sPh := inv.sPh
            rPh := upd2 inv.rPh s₀ d₀ (.stOut k0 f0 false)
            validS := inv.validS
            validR := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simp only [upd2_self, RecvPhase.Valid]; exact ⟨hk0, hf0⟩
              · rw [upd2_ne _ _ h]; exact inv.validR s d
            pcS := fun s d => by
              dsimp only; rw [Function.update_of_ne (senderGroup_ne_recvGroup _ _ _ _)]; exact inv.pcS s d
            pcR := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩
                simp [recvPhaseCursor, hf0, hSlotEq, f0Fin]
              · dsimp only; rw [upd2_ne _ _ h, Function.update_of_ne, inv.pcR s d]
                intro heq; have ⟨hd, hs⟩ := recvGroup_inj heq; exact h ⟨Fin.ext hs, Fin.ext hd⟩
            pcOther := fun a hS' hR' => by
              dsimp only; rw [Function.update_of_ne (hR' d₀ s₀)]; exact inv.pcOther a hS' hR'
            ordStart := fun s d hr => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; exact hSD
              · rw [upd2_ne _ _ h] at hr; exact inv.ordStart s d hr
            ordEnd := fun s d hr => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; exact hED
              · rw [upd2_ne _ _ h] at hr; exact inv.ordEnd s d hr
            ordTail := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simp [RecvPhase.tailWaited]; exact hOT
              · rw [upd2_ne _ _ h]; exact inv.ordTail s d
            ordHead := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simp [RecvPhase.headCount]; exact hOH
              · rw [upd2_ne _ _ h]; exact inv.ordHead s d
            memStart := inv.memStart
            memEnd := inv.memEnd
            memTail := inv.memTail
            memHead := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simpa [hR, RecvPhase.headCount] using inv.memHead s d
              · rw [upd2_ne _ _ h]; exact inv.memHead s d
            memSlot := inv.memSlot
            memOut := fun s d f r hr => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩
                have := inv.memOut s d f r; rw [hR] at this
                exact this (by simpa [RecvPhase.outWritten] using hr)
              · rw [upd2_ne _ _ h] at hr; exact inv.memOut s d f r hr
            memFrame := inv.memFrame
            routeLog := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩
                let L0 := inv.routeLog s d
                rw [hR] at L0
                simp only [upd2_self]
                exact
                  { idxW := L0.idxW
                    idxT := L0.idxT
                    idxWT := L0.idxWT
                    idxR := fun r f => if r = k0 ∧ f = f0Fin then c.history.length else L0.idxR r f
                    idxH := L0.idxH
                    idxWH := L0.idxWH
                    idxOut := L0.idxOut
                    atW := fun r f hr => by
                      have ⟨hlt, hat⟩ := L0.atW r f hr
                      exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
                    atT := fun r hr => by
                      have ⟨hlt, hat⟩ := L0.atT r hr
                      exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
                    atWT := fun r hr => by
                      have ⟨hlt, hat⟩ := L0.atWT r hr
                      exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
                    atR := fun r f hr => by
                      by_cases hrf : r = k0 ∧ f = f0Fin
                      · rcases hrf with ⟨hrEq, hfEq⟩; subst hrEq; subst hfEq
                        simp only [and_self, ↓reduceIte]
                        exact ⟨by simp, by rw [List.getElem?_append_right (Nat.le_refl _)]; simp [occ, f0Fin]⟩
                      · simp only [if_neg hrf]
                        have hrOld : r < (RecvPhase.ldField k0 f0 true).slotRead (S.routeLen s d) f.val := by
                          simp only [RecvPhase.slotRead] at hr ⊢
                          by_cases hff : f.val = f0
                          · have : r ≠ k0 := fun heq => hrf ⟨heq, Fin.ext hff⟩
                            split_ifs at hr ⊢ <;> omega
                          · split_ifs at hr ⊢ <;> omega
                        have ⟨hlt, hat⟩ := L0.atR r f hrOld
                        exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
                    atH := fun r hr => by
                      have ⟨hlt, hat⟩ := L0.atH r hr
                      exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
                    atWH := fun r hcap hr => by
                      have ⟨hlt, hat⟩ := L0.atWH r hcap hr
                      exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
                    ordW_T := L0.ordW_T
                    ordT_mono := L0.ordT_mono
                    ordWT_R := fun r f hr => by
                      by_cases hrf : r = k0 ∧ f = f0Fin
                      · rcases hrf with ⟨hrEq, hfEq⟩; subst hrEq; subst hfEq
                        simp only [if_pos (And.intro rfl rfl)]
                        exact (L0.atWT r (by simp [RecvPhase.tailWaited])).1
                      · simp only [if_neg hrf]
                        have hrOld : r < (RecvPhase.ldField k0 f0 true).slotRead (S.routeLen s d) f.val := by
                          simp only [RecvPhase.slotRead] at hr ⊢
                          by_cases hff : f.val = f0
                          · have : r ≠ k0 := fun heq => hrf ⟨heq, Fin.ext hff⟩
                            split_ifs at hr ⊢ <;> omega
                          · split_ifs at hr ⊢ <;> omega
                        exact L0.ordWT_R r f hrOld
                    ordR_H := fun r f hr => by
                      have hne : ¬ (r = k0 ∧ f = f0Fin) := by
                        rintro ⟨rfl, _⟩; simp [RecvPhase.headCount] at hr
                      simp only [if_neg hne]
                      exact L0.ordR_H r f hr
                    ordH_mono := L0.ordH_mono
                    ordWH_W := L0.ordWH_W
                    rfTail := fun r hr => by
                      obtain ⟨m, h1, h2, h3⟩ := L0.rfTail r hr
                      exact ⟨m, h1, h2, readsFrom_append h3 (Nat.le_of_lt (L0.atWT r hr).1)⟩
                    rfHead := fun r hcap hr => by
                      obtain ⟨m, h1, h2, h3⟩ := L0.rfHead r hcap hr
                      exact ⟨m, h1, h2, readsFrom_append h3 (Nat.le_of_lt (L0.atWH r hcap hr).1)⟩
                    tailWriteBound := fun i x ak am ha hacc hw => by
                      by_cases hi : i < c.history.length
                      · rw [List.getElem?_append_left hi] at ha
                        exact L0.tailWriteBound i x ak am ha hacc hw
                      · have hEq : i = c.history.length := by
                          have hlt : i < (c.history ++ [occ]).length := by
                            by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at ha; cases ha
                          simp at hlt; omega
                        subst hEq; simp at ha; subst ha
                        simp [occ, Occurrence.access, ldCell, Event.accesses] at hacc
                        exact absurd (hacc.2.1.symm ▸ isControlAddr_tailAddr s.val d.val)
                          (S.slotAddr_not_control s.val d.val _ f0Fin)
                    headWriteBound := fun i x ak am ha hacc hw => by
                      by_cases hi : i < c.history.length
                      · rw [List.getElem?_append_left hi] at ha
                        exact L0.headWriteBound i x ak am ha hacc hw
                      · have hEq : i = c.history.length := by
                          have hlt : i < (c.history ++ [occ]).length := by
                            by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at ha; cases ha
                          simp at hlt; omega
                        subst hEq; simp at ha; subst ha
                        simp [occ, Occurrence.access, ldCell, Event.accesses] at hacc
                        exact absurd (hacc.2.1.symm ▸ isControlAddr_headAddr s.val d.val)
                          (S.slotAddr_not_control s.val d.val _ f0Fin)
                    slotOnly := fun slot f i x ak am ha hacc => by
                      by_cases hi : i < c.history.length
                      · rw [List.getElem?_append_left hi] at ha
                        rcases L0.slotOnly slot f i x ak am ha hacc with hW | ⟨r, hr, hm, hiEq⟩
                        · exact Or.inl hW
                        · refine Or.inr ⟨r, ?_, hm, ?_⟩
                          · simp only [RecvPhase.slotRead] at hr ⊢; split_ifs at hr ⊢ <;> omega
                          · have hne : ¬ (r = k0 ∧ f = f0Fin) := by
                              rintro ⟨rfl, rfl⟩; simp [RecvPhase.slotRead, f0Fin] at hr
                            simp [hne, hiEq]
                      · have hEq : i = c.history.length := by
                          have hlt : i < (c.history ++ [occ]).length := by
                            by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at ha; cases ha
                          simp at hlt; omega
                        subst hEq; simp at ha; subst ha
                        simp [occ, Occurrence.access, ldCell, Event.accesses] at hacc
                        obtain ⟨_, _, hsl, hfEq⟩ := S.slotAddr_inj hacc.2.1
                        subst hsl; subst hfEq
                        refine Or.inr ⟨k0, by simp [RecvPhase.slotRead, f0Fin], rfl, ?_⟩
                        dsimp only; rw [if_pos (And.intro rfl rfl)]
                    outOnly := fun r hr f i x ak am ha hacc => by
                      by_cases hi : i < c.history.length
                      · rw [List.getElem?_append_left hi] at ha
                        exact L0.outOnly r hr f i x ak am ha hacc
                      · have hEq : i = c.history.length := by
                          have hlt : i < (c.history ++ [occ]).length := by
                            by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at ha; cases ha
                          simp at hlt; omega
                        subst hEq; simp at ha; subst ha
                        simp [occ, Occurrence.access, ldCell, Event.accesses] at hacc
                        exact absurd hacc.2.1.symm (S.slotAddr_ne_outAddr _ _ _ _ _ _ _) }
              · rw [upd2_ne _ _ h]
                exact routeLog_append_irrel (inv.routeLog s d) (occ := occ)
                  (fun _ _ ha => by
                    simp [occ, Occurrence.access, ldCell, Event.accesses] at ha
                    exact absurd (ha.2.1.symm ▸ isControlAddr_tailAddr s.val d.val)
                      (S.slotAddr_not_control s₀.val d₀.val _ f0Fin))
                  (fun _ _ ha => by
                    simp [occ, Occurrence.access, ldCell, Event.accesses] at ha
                    exact absurd (ha.2.1.symm ▸ isControlAddr_headAddr s.val d.val)
                      (S.slotAddr_not_control s₀.val d₀.val _ f0Fin))
                  (fun slot f _ _ ha => by
                    simp [occ, Occurrence.access, ldCell, Event.accesses] at ha
                    obtain ⟨hs, hd, _, _⟩ := S.slotAddr_inj ha.2.1
                    exact h ⟨Fin.ext hs, Fin.ext hd⟩)
                  (fun r _ f _ _ ha => by
                    simp [occ, Occurrence.access, ldCell, Event.accesses] at ha
                    exact S.slotAddr_ne_outAddr _ _ _ _ _ _ _ ha.2.1.symm)
            occClean := occClean_append inv.occClean (fun p ak am ha => by
              simp [occ, Occurrence.access, ldCell, Event.accesses] at ha
              exact Or.inr (Or.inl ⟨s₀, d₀, k0 % S.ringCap, f0Fin, ha.2.1⟩)) }
  | stOut k0 f0 w =>
    cases w
    · rw [hR] at hVal; simp [hR, recvPhaseCursor, hVal.2] at hPC
    · rw [hR] at hVal
      rcases hVal with ⟨hk0, hf0⟩
      simp [hR, recvPhaseCursor, hf0] at hPC
      rcases hPC with ⟨rfl, rfl, rfl⟩
      cases hFG with
      | cons _ _ _ f1 frest =>
        cases frest; cases f1
        let f0Fin : Fin S.numFields := ⟨f0, hf0⟩
        have hSD : (inv.sPh s₀ d₀).startDone = true := inv.ordStart s₀ d₀ (by rw [hR]; rfl)
        have hED : (inv.sPh s₀ d₀).endDone = true := inv.ordEnd s₀ d₀ (by rw [hR]; rfl)
        let ph' : RecvPhase :=
          if f0 + 1 < S.numFields then .ldField k0 (f0 + 1) false else .stHead k0 false
        have hPhProps :
            ph'.Valid (S.routeLen s₀ d₀) S.numFields ∧
            recvPhaseCursor S s₀ d₀ ph' =
              some (.ready (if f0 + 1 < S.numFields then
                .rLdField (S.startVal s₀ d₀) (S.routeLen s₀ d₀) k0 (f0 + 1)
              else .rStHead (S.startVal s₀ d₀) (S.routeLen s₀ d₀) k0)) ∧
            ph'.headCount (S.routeLen s₀ d₀) = k0 ∧
            ph'.tailWaited (S.routeLen s₀ d₀) = k0 + 1 ∧
            (∀ f : Fin S.numFields, ph'.slotRead (S.routeLen s₀ d₀) f.val =
              (RecvPhase.stOut k0 f0 true).slotRead (S.routeLen s₀ d₀) f.val) ∧
            (∀ f : Fin S.numFields, ph'.outWritten (S.routeLen s₀ d₀) f.val =
              if f.val = f0 then k0 + 1 else (RecvPhase.stOut k0 f0 true).outWritten (S.routeLen s₀ d₀) f.val) := by
          by_cases hfNext : f0 + 1 < S.numFields
          · refine ⟨by simp [ph', hfNext, RecvPhase.Valid, hk0],
              by simp [ph', hfNext, recvPhaseCursor],
              by simp [ph', hfNext, RecvPhase.headCount],
              by simp [ph', hfNext, RecvPhase.tailWaited],
              fun f => by simp only [ph', hfNext, ↓reduceIte, RecvPhase.slotRead]; split_ifs <;> omega,
              fun f => by simp only [ph', hfNext, ↓reduceIte, RecvPhase.outWritten]; split_ifs <;> omega⟩
          · refine ⟨by simp [ph', hfNext, RecvPhase.Valid, hk0],
              by simp [ph', hfNext, recvPhaseCursor],
              by simp [ph', hfNext, RecvPhase.headCount],
              by simp [ph', hfNext, RecvPhase.tailWaited],
              fun f => by
                have := f.isLt
                simp only [ph', hfNext, ↓reduceIte, RecvPhase.slotRead]; split_ifs <;> omega,
              fun f => by
                have := f.isLt
                simp only [ph', hfNext, ↓reduceIte, RecvPhase.outWritten]; split_ifs <;> omega⟩
        rcases hPhProps with ⟨hVal', hCur', hHC', hTW', hSR', hOW'⟩
        let occ := Occurrence.issued (recvGroup d₀.val s₀.val)
          (stCell (recvGroup d₀.val s₀.val)
            (S.outAddr d₀.val (S.startVal s₀ d₀ + k0) f0Fin) .plain (S.itemVal s₀ d₀ k0 f0Fin))
        refine Nonempty.intro
          { pendingEmpty := inv.pendingEmpty
            noInit := fun x hx => by
              rw [List.mem_append, List.mem_singleton] at hx
              rcases hx with hx | rfl
              · exact inv.noInit x hx
              · intro _ _ he; simp [occ, Occurrence.event?, stCell] at he
            sPh := inv.sPh
            rPh := upd2 inv.rPh s₀ d₀ ph'
            validS := inv.validS
            validR := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simpa using hVal'
              · rw [upd2_ne _ _ h]; exact inv.validR s d
            pcS := fun s d => by
              dsimp only; rw [Function.update_of_ne (senderGroup_ne_recvGroup _ _ _ _)]; exact inv.pcS s d
            pcR := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simp [hCur']
              · dsimp only; rw [upd2_ne _ _ h, Function.update_of_ne, inv.pcR s d]
                intro heq; have ⟨hd, hs⟩ := recvGroup_inj heq; exact h ⟨Fin.ext hs, Fin.ext hd⟩
            pcOther := fun a hS' hR' => by
              dsimp only; rw [Function.update_of_ne (hR' d₀ s₀)]; exact inv.pcOther a hS' hR'
            ordStart := fun s d hr => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; exact hSD
              · rw [upd2_ne _ _ h] at hr; exact inv.ordStart s d hr
            ordEnd := fun s d hr => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; exact hED
              · rw [upd2_ne _ _ h] at hr; exact inv.ordEnd s d hr
            ordTail := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩
                rw [upd2_self, hTW']; have := inv.ordTail s d; rw [hR] at this; exact this
              · rw [upd2_ne _ _ h]; exact inv.ordTail s d
            ordHead := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩
                rw [upd2_self, hHC']; have := inv.ordHead s d; rw [hR] at this; exact this
              · rw [upd2_ne _ _ h]; exact inv.ordHead s d
            memStart := fun s d => by
              change (c.mem.putCell (S.outAddr d₀.val (S.startVal s₀ d₀ + k0) f0Fin) _).cell _ = _
              rw [DistState.cell_putCell_ne _ (fun heq =>
                S.outAddr_not_control d₀.val _ f0Fin (heq.symm ▸ isControlAddr_startOff s.val d.val))]
              exact inv.memStart s d
            memEnd := fun s d => by
              change (c.mem.putCell (S.outAddr d₀.val (S.startVal s₀ d₀ + k0) f0Fin) _).cell _ = _
              rw [DistState.cell_putCell_ne _ (fun heq =>
                S.outAddr_not_control d₀.val _ f0Fin (heq.symm ▸ isControlAddr_endOff s.val d.val))]
              exact inv.memEnd s d
            memTail := fun s d => by
              change (c.mem.putCell (S.outAddr d₀.val (S.startVal s₀ d₀ + k0) f0Fin) _).cell _ = _
              rw [DistState.cell_putCell_ne _ (fun heq =>
                S.outAddr_not_control d₀.val _ f0Fin (heq.symm ▸ isControlAddr_tailAddr s.val d.val))]
              exact inv.memTail s d
            memHead := fun s d => by
              change (c.mem.putCell (S.outAddr d₀.val (S.startVal s₀ d₀ + k0) f0Fin) _).cell _ = _
              rw [DistState.cell_putCell_ne _ (fun heq =>
                S.outAddr_not_control d₀.val _ f0Fin (heq.symm ▸ isControlAddr_headAddr s.val d.val))]
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩
                rw [upd2_self, hHC']; have := inv.memHead s d; rw [hR] at this; exact this
              · rw [upd2_ne _ _ h]; exact inv.memHead s d
            memSlot := fun s d slot f r hmod hlt hle => by
              change (c.mem.putCell (S.outAddr d₀.val (S.startVal s₀ d₀ + k0) f0Fin) _).cell _ = _
              rw [DistState.cell_putCell_ne _ (S.slotAddr_ne_outAddr _ _ _ _ _ _ _)]
              exact inv.memSlot s d slot f r hmod hlt hle
            memOut := fun s d f r hr => by
              change (c.mem.putCell (S.outAddr d₀.val (S.startVal s₀ d₀ + k0) f0Fin) _).cell _ = _
              by_cases hSame : s = s₀ ∧ d = d₀ ∧ r = k0 ∧ f = f0Fin
              · rcases hSame with ⟨rfl, rfl, rfl, rfl⟩; exact DistState.cell_putCell _ _ _
              · have hNe : S.outAddr d.val (S.startVal s d + r) f ≠
                    S.outAddr d₀.val (S.startVal s₀ d₀ + k0) f0Fin := by
                  intro heq
                  obtain ⟨hd, hrow, hf⟩ := S.outAddr_inj heq
                  have hdEq : d = d₀ := Fin.ext hd
                  subst hdEq
                  have hrLt : r < S.routeLen s d := by
                    by_cases hsd : s = s₀ ∧ d = d
                    · rcases hsd with ⟨rfl, _⟩
                      simp only [upd2_self, hOW'] at hr
                      split_ifs at hr with hff
                      · omega
                      · have hValR := inv.validR s d; rw [hR] at hValR
                        have hB := recvPhase_proj_bounds hValR f.val
                        omega
                    · rw [upd2_ne _ _ hsd] at hr
                      have hB := recvPhase_proj_bounds (inv.validR s d) f.val
                      omega
                  have ⟨hsEq, hrEq⟩ := S.rowDisjoint d s s₀ hrLt hk0 hrow
                  exact hSame ⟨hsEq, rfl, hrEq, hf⟩
                rw [DistState.cell_putCell_ne _ hNe]
                by_cases h : s = s₀ ∧ d = d₀
                · rcases h with ⟨rfl, rfl⟩
                  simp only [upd2_self, hOW'] at hr
                  have hPrev := inv.memOut s d f r; rw [hR] at hPrev
                  by_cases hff : f.val = f0
                  · simp only [if_pos hff] at hr
                    have hrNe : r ≠ k0 := fun heq => hSame ⟨rfl, rfl, heq, Fin.ext hff⟩
                    exact hPrev (by simp [RecvPhase.outWritten, hff]; omega)
                  · simp only [if_neg hff] at hr; exact hPrev hr
                · rw [upd2_ne _ _ h] at hr; exact inv.memOut s d f r hr
            memFrame := fun p hCtrl hSlot hOut => by
              change (c.mem.putCell (S.outAddr d₀.val (S.startVal s₀ d₀ + k0) f0Fin) _).cell p = _
              rw [DistState.cell_putCell_ne _ (hOut s₀ d₀ k0 hk0 f0Fin)]
              exact inv.memFrame p hCtrl hSlot hOut
            routeLog := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩
                let L0 := inv.routeLog s d
                rw [hR] at L0
                simp only [upd2_self]
                exact
                  { idxW := L0.idxW, idxT := L0.idxT, idxWT := L0.idxWT,
                    idxR := L0.idxR, idxH := L0.idxH, idxWH := L0.idxWH
                    idxOut := fun r f => if r = k0 ∧ f = f0Fin then c.history.length else L0.idxOut r f
                    atW := fun r f hr => by
                      have ⟨hlt, hat⟩ := L0.atW r f hr
                      exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
                    atT := fun r hr => by
                      have ⟨hlt, hat⟩ := L0.atT r hr
                      exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
                    atWT := fun r hr => by
                      rw [hTW'] at hr
                      have ⟨hlt, hat⟩ := L0.atWT r hr
                      exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
                    atR := fun r f hr => by
                      rw [hSR'] at hr
                      have ⟨hlt, hat⟩ := L0.atR r f hr
                      exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
                    atH := fun r hr => by
                      rw [hHC'] at hr
                      have ⟨hlt, hat⟩ := L0.atH r hr
                      exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
                    atWH := fun r hcap hr => by
                      have ⟨hlt, hat⟩ := L0.atWH r hcap hr
                      exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
                    ordW_T := L0.ordW_T
                    ordT_mono := L0.ordT_mono
                    ordWT_R := fun r f hr => L0.ordWT_R r f (by rwa [hSR'] at hr)
                    ordR_H := fun r f hr => L0.ordR_H r f (by rwa [hHC'] at hr)
                    ordH_mono := fun hlt hr => L0.ordH_mono hlt (by rwa [hHC'] at hr)
                    ordWH_W := L0.ordWH_W
                    rfTail := fun r hr => by
                      rw [hTW'] at hr
                      obtain ⟨m, h1, h2, h3⟩ := L0.rfTail r hr
                      exact ⟨m, h1, h2, readsFrom_append h3 (Nat.le_of_lt (L0.atWT r hr).1)⟩
                    rfHead := fun r hcap hr => by
                      obtain ⟨m, h1, h2, h3⟩ := L0.rfHead r hcap hr
                      exact ⟨m, h1, by rwa [hHC'], readsFrom_append h3 (Nat.le_of_lt (L0.atWH r hcap hr).1)⟩
                    tailWriteBound := fun i x ak am ha hacc hw => by
                      by_cases hi : i < c.history.length
                      · rw [List.getElem?_append_left hi] at ha
                        exact L0.tailWriteBound i x ak am ha hacc hw
                      · have hEq : i = c.history.length := by
                          have hlt : i < (c.history ++ [occ]).length := by
                            by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at ha; cases ha
                          simp at hlt; omega
                        subst hEq; simp at ha; subst ha
                        simp [occ, Occurrence.access, stCell, Event.accesses] at hacc
                        exact absurd (hacc.2.1.symm ▸ isControlAddr_tailAddr s.val d.val)
                          (S.outAddr_not_control d.val _ f0Fin)
                    headWriteBound := fun i x ak am ha hacc hw => by
                      by_cases hi : i < c.history.length
                      · rw [List.getElem?_append_left hi] at ha
                        have ⟨h1, h2⟩ := L0.headWriteBound i x ak am ha hacc hw
                        exact ⟨by rwa [hHC'], by rwa [hHC']⟩
                      · have hEq : i = c.history.length := by
                          have hlt : i < (c.history ++ [occ]).length := by
                            by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at ha; cases ha
                          simp at hlt; omega
                        subst hEq; simp at ha; subst ha
                        simp [occ, Occurrence.access, stCell, Event.accesses] at hacc
                        exact absurd (hacc.2.1.symm ▸ isControlAddr_headAddr s.val d.val)
                          (S.outAddr_not_control d.val _ f0Fin)
                    slotOnly := fun slot f i x ak am ha hacc => by
                      by_cases hi : i < c.history.length
                      · rw [List.getElem?_append_left hi] at ha
                        rcases L0.slotOnly slot f i x ak am ha hacc with hW | ⟨r, hr, hm, hiEq⟩
                        · exact Or.inl hW
                        · exact Or.inr ⟨r, by rwa [hSR'], hm, hiEq⟩
                      · have hEq : i = c.history.length := by
                          have hlt : i < (c.history ++ [occ]).length := by
                            by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at ha; cases ha
                          simp at hlt; omega
                        subst hEq; simp at ha; subst ha
                        simp [occ, Occurrence.access, stCell, Event.accesses] at hacc
                        exact absurd hacc.2.1 (S.slotAddr_ne_outAddr _ _ _ _ _ _ _)
                    outOnly := fun r hr f i x ak am ha hacc => by
                      by_cases hi : i < c.history.length
                      · rw [List.getElem?_append_left hi] at ha
                        have ⟨h1, h2⟩ := L0.outOnly r hr f i x ak am ha hacc
                        have hne : ¬ (r = k0 ∧ f = f0Fin) := by
                          rintro ⟨rfl, rfl⟩; simp [RecvPhase.outWritten, f0Fin] at h1
                        refine ⟨?_, by simp [hne, h2]⟩
                        rw [hOW']; split_ifs with hff
                        · simp [RecvPhase.outWritten, hff] at h1; omega
                        · exact h1
                      · have hEq : i = c.history.length := by
                          have hlt : i < (c.history ++ [occ]).length := by
                            by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at ha; cases ha
                          simp at hlt; omega
                        subst hEq; simp at ha; subst ha
                        simp [occ, Occurrence.access, stCell, Event.accesses] at hacc
                        obtain ⟨_, hrow, hfEq⟩ := S.outAddr_inj hacc.2.1
                        have hrEq : r = k0 := by omega
                        subst hrEq; subst hfEq
                        refine ⟨?_, ?_⟩
                        · have hOW0 := hOW' f0Fin; simp [f0Fin] at hOW0; rw [hOW0]; omega
                        · dsimp only; rw [if_pos (And.intro rfl rfl)] }
              · rw [upd2_ne _ _ h]
                exact routeLog_append_irrel (inv.routeLog s d) (occ := occ)
                  (fun _ _ ha => by
                    simp [occ, Occurrence.access, stCell, Event.accesses] at ha
                    exact absurd (ha.2.1.symm ▸ isControlAddr_tailAddr s.val d.val)
                      (S.outAddr_not_control d₀.val _ f0Fin))
                  (fun _ _ ha => by
                    simp [occ, Occurrence.access, stCell, Event.accesses] at ha
                    exact absurd (ha.2.1.symm ▸ isControlAddr_headAddr s.val d.val)
                      (S.outAddr_not_control d₀.val _ f0Fin))
                  (fun slot f _ _ ha => by
                    simp [occ, Occurrence.access, stCell, Event.accesses] at ha
                    exact S.slotAddr_ne_outAddr _ _ _ _ _ _ _ ha.2.1)
                  (fun r hr f _ _ ha => by
                    simp [occ, Occurrence.access, stCell, Event.accesses] at ha
                    obtain ⟨hd, hrow, _⟩ := S.outAddr_inj ha.2.1
                    have hdEq : d = d₀ := Fin.ext hd
                    subst hdEq
                    have ⟨hsEq, _⟩ := S.rowDisjoint d s s₀ hr hk0 hrow
                    exact h ⟨hsEq, rfl⟩)
            occClean := occClean_append inv.occClean (fun p ak am ha => by
              simp [occ, Occurrence.access, stCell, Event.accesses] at ha
              exact Or.inr (Or.inr ⟨s₀, d₀, k0, hk0, ⟨f0Fin, ha.2.1⟩⟩)) }
  | stHead k0 w =>
    cases w
    · simp [hR, recvPhaseCursor] at hPC
    · rw [hR] at hVal; simp only [RecvPhase.Valid] at hVal
      simp [hR, recvPhaseCursor] at hPC
      rcases hPC with ⟨rfl, rfl, rfl⟩
      cases hFG with
      | cons _ _ _ f1 frest =>
        cases frest; cases f1
        have hSD : (inv.sPh s₀ d₀).startDone = true := inv.ordStart s₀ d₀ (by rw [hR]; rfl)
        have hED : (inv.sPh s₀ d₀).endDone = true := inv.ordEnd s₀ d₀ (by rw [hR]; rfl)
        let ph' : RecvPhase :=
          if k0 + 1 < S.routeLen s₀ d₀ then .waitTail (k0 + 1) false else .done false
        have hPhProps :
            ph'.Valid (S.routeLen s₀ d₀) S.numFields ∧
            recvPhaseCursor S s₀ d₀ ph' =
              some (.ready (if k0 + 1 < S.routeLen s₀ d₀ then
                .rWaitTail (S.startVal s₀ d₀) (S.routeLen s₀ d₀) (k0 + 1) else .done)) ∧
            ph'.headCount (S.routeLen s₀ d₀) = k0 + 1 ∧
            ph'.tailWaited (S.routeLen s₀ d₀) = k0 + 1 ∧
            (∀ f, ph'.slotRead (S.routeLen s₀ d₀) f = k0 + 1) ∧
            (∀ f, ph'.outWritten (S.routeLen s₀ d₀) f = k0 + 1) := by
          by_cases hkNext : k0 + 1 < S.routeLen s₀ d₀
          · simp [ph', hkNext, RecvPhase.Valid, recvPhaseCursor, RecvPhase.headCount,
              RecvPhase.tailWaited, RecvPhase.slotRead, RecvPhase.outWritten]
          · have hEqLen : S.routeLen s₀ d₀ = k0 + 1 := by omega
            simp [ph', hkNext, hEqLen, RecvPhase.Valid, recvPhaseCursor, RecvPhase.headCount,
              RecvPhase.tailWaited, RecvPhase.slotRead, RecvPhase.outWritten]
        rcases hPhProps with ⟨hVal', hCur', hHC', hTW', hSR', hOW'⟩
        let occ := Occurrence.issued (recvGroup d₀.val s₀.val)
          (stNat (recvGroup d₀.val s₀.val) (headAddr s₀.val d₀.val) sysRel (k0 + 1))
        refine Nonempty.intro
          { pendingEmpty := inv.pendingEmpty
            noInit := fun x hx => by
              rw [List.mem_append, List.mem_singleton] at hx
              rcases hx with hx | rfl
              · exact inv.noInit x hx
              · intro _ _ he; simp [occ, Occurrence.event?, stNat] at he
            sPh := inv.sPh
            rPh := upd2 inv.rPh s₀ d₀ ph'
            validS := inv.validS
            validR := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simpa using hVal'
              · rw [upd2_ne _ _ h]; exact inv.validR s d
            pcS := fun s d => by
              dsimp only; rw [Function.update_of_ne (senderGroup_ne_recvGroup _ _ _ _)]; exact inv.pcS s d
            pcR := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simp [hCur']
              · dsimp only; rw [upd2_ne _ _ h, Function.update_of_ne, inv.pcR s d]
                intro heq; have ⟨hd, hs⟩ := recvGroup_inj heq; exact h ⟨Fin.ext hs, Fin.ext hd⟩
            pcOther := fun a hS' hR' => by
              dsimp only; rw [Function.update_of_ne (hR' d₀ s₀)]; exact inv.pcOther a hS' hR'
            ordStart := fun s d hr => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; exact hSD
              · rw [upd2_ne _ _ h] at hr; exact inv.ordStart s d hr
            ordEnd := fun s d hr => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; exact hED
              · rw [upd2_ne _ _ h] at hr; exact inv.ordEnd s d hr
            ordTail := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩
                rw [upd2_self, hTW']; have := inv.ordTail s d; rw [hR] at this; exact this
              · rw [upd2_ne _ _ h]; exact inv.ordTail s d
            ordHead := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩
                have := inv.ordHead s d; rw [hR] at this
                simp [hHC']; simp [RecvPhase.headCount] at this; omega
              · rw [upd2_ne _ _ h]; exact inv.ordHead s d
            memStart := fun s d => by
              change (c.mem.putCell (headAddr s₀.val d₀.val) _).cell (startOff s.val d.val) = _
              rw [DistState.cell_putCell_ne _ (by simp [headAddr, startOff])]
              exact inv.memStart s d
            memEnd := fun s d => by
              change (c.mem.putCell (headAddr s₀.val d₀.val) _).cell (endOff s.val d.val) = _
              rw [DistState.cell_putCell_ne _ (by simp [headAddr, endOff])]
              exact inv.memEnd s d
            memTail := fun s d => by
              change (c.mem.putCell (headAddr s₀.val d₀.val) _).cell (tailAddr s.val d.val) = _
              rw [DistState.cell_putCell_ne _ (by simp [headAddr, tailAddr])]
              exact inv.memTail s d
            memHead := fun s d => by
              change (c.mem.putCell (headAddr s₀.val d₀.val) _).cell (headAddr s.val d.val) = _
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩; simp [hHC']
              · rw [upd2_ne _ _ h, DistState.cell_putCell_ne _ (fun heq => by
                  have ⟨hs, hd⟩ := headAddr_inj heq; exact h ⟨Fin.ext hs, Fin.ext hd⟩)]
                exact inv.memHead s d
            memSlot := fun s d slot f r hmod hlt hle => by
              change (c.mem.putCell (headAddr s₀.val d₀.val) _).cell (S.slotAddr s.val d.val slot f) = _
              rw [DistState.cell_putCell_ne _ (fun heq =>
                S.slotAddr_not_control s.val d.val slot f (by rw [heq]; exact isControlAddr_headAddr s₀.val d₀.val))]
              exact inv.memSlot s d slot f r hmod hlt hle
            memOut := fun s d f r hr => by
              change (c.mem.putCell (headAddr s₀.val d₀.val) _).cell _ = _
              rw [DistState.cell_putCell_ne _ (fun heq =>
                S.outAddr_not_control d.val _ f (by rw [heq]; exact isControlAddr_headAddr s₀.val d₀.val))]
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩
                simp only [upd2_self, hOW'] at hr
                have := inv.memOut s d f r; rw [hR] at this; exact this hr
              · rw [upd2_ne _ _ h] at hr; exact inv.memOut s d f r hr
            memFrame := fun p hCtrl hSlot hOut => by
              change (c.mem.putCell (headAddr s₀.val d₀.val) _).cell p = _
              rw [DistState.cell_putCell_ne _ (fun heq => hCtrl (by rw [heq]; exact isControlAddr_headAddr s₀.val d₀.val))]
              exact inv.memFrame p hCtrl hSlot hOut
            routeLog := fun s d => by
              by_cases h : s = s₀ ∧ d = d₀
              · rcases h with ⟨rfl, rfl⟩
                let L0 := inv.routeLog s d
                rw [hR] at L0
                simp only [upd2_self]
                exact
                  { idxW := L0.idxW, idxT := L0.idxT, idxWT := L0.idxWT, idxR := L0.idxR
                    idxH := fun r => if r = k0 then c.history.length else L0.idxH r
                    idxWH := L0.idxWH, idxOut := L0.idxOut
                    atW := fun r f hr => by
                      have ⟨hlt, hat⟩ := L0.atW r f hr
                      exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
                    atT := fun r hr => by
                      have ⟨hlt, hat⟩ := L0.atT r hr
                      exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
                    atWT := fun r hr => by
                      rw [hTW'] at hr
                      have ⟨hlt, hat⟩ := L0.atWT r hr
                      exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
                    atR := fun r f hr => by
                      rw [hSR'] at hr
                      have ⟨hlt, hat⟩ := L0.atR r f hr
                      exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
                    atH := fun r hr => by
                      rw [hHC'] at hr
                      by_cases hrk : r = k0
                      · subst hrk; simp [occ]
                      · simp only [if_neg hrk]
                        have ⟨hlt, hat⟩ := L0.atH r (by simp [RecvPhase.headCount]; omega)
                        exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
                    atWH := fun r hcap hr => by
                      have ⟨hlt, hat⟩ := L0.atWH r hcap hr
                      exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact hat⟩
                    ordW_T := L0.ordW_T
                    ordT_mono := L0.ordT_mono
                    ordWT_R := fun r f hr => L0.ordWT_R r f (by rwa [hSR'] at hr)
                    ordR_H := fun r f hr => by
                      rw [hHC'] at hr
                      by_cases hrk : r = k0
                      · subst hrk; simp only [if_pos rfl]
                        exact (L0.atR r f (by simp [RecvPhase.slotRead])).1
                      · simp only [if_neg hrk]
                        exact L0.ordR_H r f (by simp [RecvPhase.headCount]; omega)
                    ordH_mono := fun {k₁ k₂} hlt hr => by
                      rw [hHC'] at hr
                      have h1ne : k₁ ≠ k0 := by omega
                      simp only [if_neg h1ne]
                      by_cases h2k : k₂ = k0
                      · subst h2k; simp only [if_pos rfl]
                        exact (L0.atH k₁ (by simp [RecvPhase.headCount]; omega)).1
                      · simp only [if_neg h2k]
                        exact L0.ordH_mono hlt (by simp [RecvPhase.headCount]; omega)
                    ordWH_W := L0.ordWH_W
                    rfTail := fun r hr => by
                      rw [hTW'] at hr
                      obtain ⟨m, h1, h2, h3⟩ := L0.rfTail r hr
                      exact ⟨m, h1, h2, readsFrom_append h3 (Nat.le_of_lt (L0.atWT r hr).1)⟩
                    rfHead := fun r hcap hr => by
                      obtain ⟨m, h1, h2, h3⟩ := L0.rfHead r hcap hr
                      have hmNe : m ≠ k0 := by simp [RecvPhase.headCount] at h2; omega
                      refine ⟨m, h1, by rw [hHC']; simp [RecvPhase.headCount] at h2; omega, ?_⟩
                      simp only [if_neg hmNe]
                      exact readsFrom_append h3 (Nat.le_of_lt (L0.atWH r hcap hr).1)
                    tailWriteBound := fun i x ak am ha hacc hw => by
                      by_cases hi : i < c.history.length
                      · rw [List.getElem?_append_left hi] at ha
                        exact L0.tailWriteBound i x ak am ha hacc hw
                      · have hEq : i = c.history.length := by
                          have hlt : i < (c.history ++ [occ]).length := by
                            by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at ha; cases ha
                          simp at hlt; omega
                        subst hEq; simp at ha; subst ha
                        simp [occ, Occurrence.access, stNat, Event.accesses, headAddr, tailAddr] at hacc
                    headWriteBound := fun i x ak am ha hacc hw => by
                      rw [hHC', Nat.add_sub_cancel]
                      change 0 < k0 + 1 ∧ i ≤ if k0 = k0 then c.history.length else L0.idxH k0
                      rw [if_pos rfl]
                      refine ⟨Nat.succ_pos _, ?_⟩
                      have hlt : i < (c.history ++ [occ]).length := by
                        by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at ha; cases ha
                      simp at hlt; omega
                    slotOnly := fun slot f i x ak am ha hacc => by
                      by_cases hi : i < c.history.length
                      · rw [List.getElem?_append_left hi] at ha
                        rcases L0.slotOnly slot f i x ak am ha hacc with hW | ⟨r, hr, hm, hiEq⟩
                        · exact Or.inl hW
                        · exact Or.inr ⟨r, by rwa [hSR'], hm, hiEq⟩
                      · have hEq : i = c.history.length := by
                          have hlt : i < (c.history ++ [occ]).length := by
                            by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at ha; cases ha
                          simp at hlt; omega
                        subst hEq; simp at ha; subst ha
                        simp [occ, Occurrence.access, stNat, Event.accesses] at hacc
                        exact absurd (hacc.2.1 ▸ isControlAddr_headAddr s.val d.val)
                          (S.slotAddr_not_control s.val d.val slot f)
                    outOnly := fun r hr f i x ak am ha hacc => by
                      by_cases hi : i < c.history.length
                      · rw [List.getElem?_append_left hi] at ha
                        have ⟨h1, h2⟩ := L0.outOnly r hr f i x ak am ha hacc
                        exact ⟨by rwa [hOW'], h2⟩
                      · have hEq : i = c.history.length := by
                          have hlt : i < (c.history ++ [occ]).length := by
                            by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at ha; cases ha
                          simp at hlt; omega
                        subst hEq; simp at ha; subst ha
                        simp [occ, Occurrence.access, stNat, Event.accesses] at hacc
                        exact absurd (hacc.2.1 ▸ isControlAddr_headAddr s.val d.val)
                          (S.outAddr_not_control d.val _ f) }
              · rw [upd2_ne _ _ h]
                exact routeLog_append_irrel (inv.routeLog s d) (occ := occ)
                  (fun _ _ ha => by simp [occ, Occurrence.access, stNat, Event.accesses, headAddr, tailAddr] at ha)
                  (fun _ _ ha => by
                    simp [occ, Occurrence.access, stNat, Event.accesses] at ha
                    have ⟨hs, hd⟩ := headAddr_inj ha.2.1
                    exact absurd ⟨Fin.ext hs, Fin.ext hd⟩ h)
                  (fun slot f _ _ ha => by
                    simp [occ, Occurrence.access, stNat, Event.accesses] at ha
                    exact S.slotAddr_not_control s.val d.val slot f (ha.2.1 ▸ isControlAddr_headAddr s₀.val d₀.val))
                  (fun r _ f _ _ ha => by
                    simp [occ, Occurrence.access, stNat, Event.accesses] at ha
                    exact S.outAddr_not_control d.val _ f (ha.2.1 ▸ isControlAddr_headAddr s₀.val d₀.val))
            occClean := occClean_append inv.occClean (fun p ak am ha => by
              simp [occ, Occurrence.access, stNat, Event.accesses, sysRel] at ha
              exact Or.inl ⟨.release, ha.2.2⟩) }
  | done w =>
    cases w <;> simp [hR, recvPhaseCursor] at hPC

/-- Any single S4 `step` preserves `RingInv`. -/
private theorem ringInv_step {S : RingSchema} {σ₀ : DistState} {c c' : Config RingPC} {ch : Choice}
    (inv : RingInv S σ₀ c) (hst : step (ringLaunch S repairedRingVariant) c ch c') :
    Nonempty (RingInv S σ₀ c') := by
  cases hst with
  | @segment a pc seg mem hAt hCode _ _ hRun =>
    subst hCode
    rcases classify_agent inv hAt with ⟨s, d, rfl⟩ | ⟨s, d, rfl⟩
    · exact ⟨ringInv_step_sender_segment inv s d hAt hRun⟩
    · exact ⟨ringInv_step_recv_segment inv s d hAt hRun⟩
  | @fire a h t k final values hAt _ hFG =>
    rcases classify_agent inv hAt with ⟨s, d, rfl⟩ | ⟨s, d, rfl⟩
    · exact ringInv_step_sender_fire inv s d hAt hFG
    · exact ringInv_step_recv_fire inv s d hAt hFG
  | @deliver pre post o _ _ hPend =>
    rw [inv.pendingEmpty] at hPend; cases pre <;> cases hPend

private theorem ringInv_run {S : RingSchema} {σ₀ : DistState}
    (hZero : RingChannelZero S.numRanks σ₀) {sched : Schedule} {f : Config RingPC}
    (hRun : Run (ringLaunch S repairedRingVariant) ((ringLaunch S repairedRingVariant).initial σ₀) sched f) :
    Nonempty (RingInv S σ₀ f) := by
  have hGo : ∀ {u w : Config RingPC} {cs : Schedule},
      Run (ringLaunch S repairedRingVariant) u cs w →
      Nonempty (RingInv S σ₀ u) → Nonempty (RingInv S σ₀ w) := by
    intro u w cs hR hU
    induction hR with
    | nil => exact hU
    | cons hst _ ih =>
      obtain ⟨invU⟩ := hU
      exact ih (ringInv_step invU hst)
  exact hGo hRun ⟨ringInv_init S σ₀ hZero⟩

/-! ## 9. Unconditional `DRF`, `¬ Fault`, `CanCompleteFromEveryPrefix`, `Completes`, `ImplementsAll` -/

private theorem hb_po {l : Launch RingPC} {h : History} {p : Addr} {i j : Nat}
    {x y : Occurrence} {a : Agent}
    (hi : h[i]? = some x) (hj : h[j]? = some y) (hlt : i < j)
    (hpx : x.program? = some a) (hpy : y.program? = some a) :
    HB l h p i j :=
  .single ⟨x, y, hi, hj, hlt, Or.inl ⟨a, hpx, hpy⟩⟩

private theorem hb_trans {l : Launch RingPC} {h : History} {p : Addr} {i j k : Nat}
    (h1 : HB l h p i j) (h2 : HB l h p j k) : HB l h p i k :=
  Relation.TransGen.trans h1 h2

/-- **Unconditional `DRF`** for `ringLaunch S repairedRingVariant` from ANY `σ₀` satisfying
`RingChannelZero S.numRanks σ₀`, for ALL symbolic `numRanks`, `ringCap ≥ 1`, `numFields`,
`routeLen`, and `itemVal`. -/
theorem ringLaunch_drf (S : RingSchema) (σ₀ : DistState) (hZero : RingChannelZero S.numRanks σ₀) :
    DRF (ringLaunch S repairedRingVariant) σ₀ := by
  intro sched f hRun hRace
  obtain ⟨inv⟩ := ringInv_run hZero hRun
  rcases hRace with ⟨i, j, x, y, p, kx, ky, mx, my, hij, hxi, hyj, hAccX, hAccY, _, hNotAtom, hNotHB⟩
  rcases inv.occClean i x p kx mx hxi hAccX with
    ⟨ox, rfl⟩ | ⟨s, d, slot, fld, rfl⟩ | ⟨s, d, r, hr, fld, rfl⟩
  · -- Case 1: `x` is a `sys`-scoped atomic; then `y` must also be `sys`-scoped atomic!
    rcases inv.occClean j y p ky my hyj hAccY with
      ⟨oy, rfl⟩ | ⟨s, d, slot, fld, rfl⟩ | ⟨s, d, r, hr, fld, rfl⟩
    · exact hNotAtom (by simp [Mode.AtomicFor, Scope.covers])
    · -- `x` accessed `slotAddr`, so by `slotOnly`, `x` is a `.plain` load/store, contradicting `.atomic`
      have L := inv.routeLog s d
      rcases L.slotOnly slot fld i x kx (.atomic .sys ox) hxi hAccX with
        ⟨r, hr, _, rfl⟩ | ⟨r, hr, _, rfl⟩
      · have hat := (L.atW r fld hr).2; rw [hxi] at hat; cases hat
        simp [Occurrence.access, stCell, Event.accesses] at hAccX
      · have hat := (L.atR r fld hr).2; rw [hxi] at hat; cases hat
        simp [Occurrence.access, ldCell, Event.accesses] at hAccX
    · -- `x` accessed `outAddr`, contradicting `outOnly` / `i < j`
      have L := inv.routeLog s d
      have h1 := (L.outOnly r hr fld i x kx (.atomic .sys ox) hxi hAccX).2
      have h2 := (L.outOnly r hr fld j y ky my hyj hAccY).2
      omega
  · -- Case 2: Both `x` and `y` access `S.slotAddr s.val d.val slot fld`!
    have L := inv.routeLog s d
    have hX := L.slotOnly slot fld i x kx mx hxi hAccX
    have hY := L.slotOnly slot fld j y ky my hyj hAccY
    rcases hX with ⟨k1, hk1, hmod1, rfl⟩ | ⟨k1, hk1, hmod1, rfl⟩
    · rcases hY with ⟨k2, hk2, hmod2, rfl⟩ | ⟨k2, hk2, hmod2, rfl⟩
      · -- (W k1, W k2): same agent `senderGroup s d` → PO HB!
        have hx := (L.atW k1 fld hk1).2
        have hy := (L.atW k2 fld hk2).2
        exact hNotHB (hb_po hx hy hij rfl rfl)
      · -- (W k1 at `i`, R k2 at `j` with `i < j`):
        have hle : k1 ≤ k2 := by
          by_contra hgt
          have hlt : k2 < k1 := Nat.lt_of_not_le hgt
          have hAdd := add_le_of_lt_of_mod_eq S.hCap hlt (hmod2.trans hmod1.symm)
          have hcap1 : S.ringCap ≤ k1 := by omega
          have hHW1 : k1 < (inv.sPh s d).headWaited (S.routeLen s d) :=
            Nat.lt_of_lt_of_le hk1 (senderPhase_proj_bounds (inv.validS s d) fld.val).2.1
          obtain ⟨m, hkm, hmLt, hrfH⟩ := L.rfHead k1 hcap1 hHW1
          have h1 : L.idxWH k1 < L.idxW k1 fld := L.ordWH_W k1 fld hcap1 hk1
          have h2 : L.idxH m < L.idxWH k1 := hrfH.1
          have h3 : L.idxR k2 fld < L.idxH k2 := L.ordR_H k2 fld (by omega)
          have h4 : L.idxH k2 ≤ L.idxH m := by
            by_cases heq : k2 = m
            · subst heq; exact Nat.le_refl _
            · exact Nat.le_of_lt (L.ordH_mono (by omega) hmLt)
          omega
        -- `k1 ≤ k2`: W k1 <PO T m <Sync WT k2 <PO R k2!
        have hTW2 : k2 < (inv.rPh s d).tailWaited (S.routeLen s d) :=
          Nat.lt_of_lt_of_le hk2 (recvPhase_proj_bounds (inv.validR s d) fld.val).2.2.1
        obtain ⟨m, hkm, hmLt, hrfT⟩ := L.rfTail k2 hTW2
        have hW_Tm : L.idxW k1 fld < L.idxT m := by
          have hWT := L.ordW_T k1 fld (by omega)
          by_cases heq : k1 = m
          · subst heq; exact hWT
          · exact Nat.lt_trans hWT (L.ordT_mono (by omega) hmLt)
        have hHB1 : HB (ringLaunch S repairedRingVariant) f.history
            (S.slotAddr s.val d.val slot fld) (L.idxW k1 fld) (L.idxT m) :=
          hb_po (L.atW k1 fld hk1).2 (L.atT m hmLt).2 hW_Tm rfl rfl
        have hSyncT : SyncEdge (ringLaunch S repairedRingVariant).reach
            (S.slotAddr s.val d.val slot fld)
            (senderGroup s.val d.val, .access .store (tailAddr s.val d.val) sysRel)
            (recvGroup d.val s.val, .wait (.word (tailAddr s.val d.val)) .ge (k2 + 1) sysAcq) :=
          ⟨.word (tailAddr s.val d.val), sysRel, sysAcq, rfl, rfl,
            by simp [Mode.Pairs, sysRel, sysAcq, MemOrder.releases, MemOrder.acquires, Scope.covers]⟩
        have hHB2 : HB (ringLaunch S repairedRingVariant) f.history
            (S.slotAddr s.val d.val slot fld) (L.idxT m) (L.idxWT k2) :=
          SyncEdge.hb_of_readsFrom hSyncT
            (by rw [(L.atT m hmLt).2]; rfl)
            (by rw [(L.atWT k2 hTW2).2]; rfl)
            rfl hrfT
        have hHB3 : HB (ringLaunch S repairedRingVariant) f.history
            (S.slotAddr s.val d.val slot fld) (L.idxWT k2) (L.idxR k2 fld) :=
          hb_po (L.atWT k2 hTW2).2 (L.atR k2 fld hk2).2 (L.ordWT_R k2 fld hk2) rfl rfl
        exact hNotHB (hb_trans hHB1 (hb_trans hHB2 hHB3))
    · rcases hY with ⟨k2, hk2, hmod2, rfl⟩ | ⟨k2, hk2, hmod2, rfl⟩
      · -- (R k1 at `i`, W k2 at `j` with `i < j`):
        have hlt : k1 < k2 := by
          by_contra hge
          have hle : k2 ≤ k1 := Nat.le_of_not_lt hge
          have hTW1 : k1 < (inv.rPh s d).tailWaited (S.routeLen s d) :=
            Nat.lt_of_lt_of_le hk1 (recvPhase_proj_bounds (inv.validR s d) fld.val).2.2.1
          obtain ⟨m, hkm, hmLt, hrfT⟩ := L.rfTail k1 hTW1
          have h1 : L.idxWT k1 < L.idxR k1 fld := L.ordWT_R k1 fld hk1
          have h2 : L.idxT m < L.idxWT k1 := hrfT.1
          have h3 : L.idxW k2 fld < L.idxT k2 := L.ordW_T k2 fld (by omega)
          have h4 : L.idxT k2 ≤ L.idxT m := by
            by_cases heq : k2 = m
            · subst heq; exact Nat.le_refl _
            · exact Nat.le_of_lt (L.ordT_mono (by omega) hmLt)
          omega
        -- `k1 < k2` and `k1 % ringCap = k2 % ringCap`: `k1 + ringCap ≤ k2`!
        have hAdd := add_le_of_lt_of_mod_eq S.hCap hlt (hmod1.trans hmod2.symm)
        have hcap2 : S.ringCap ≤ k2 := by omega
        have hHW2 : k2 < (inv.sPh s d).headWaited (S.routeLen s d) :=
          Nat.lt_of_lt_of_le hk2 (senderPhase_proj_bounds (inv.validS s d) fld.val).2.1
        obtain ⟨m, hkm, hmLt, hrfH⟩ := L.rfHead k2 hcap2 hHW2
        have hR_Hm : L.idxR k1 fld < L.idxH m := by
          have hRH := L.ordR_H k1 fld (by omega)
          by_cases heq : k1 = m
          · subst heq; exact hRH
          · exact Nat.lt_trans hRH (L.ordH_mono (by omega) hmLt)
        have hHB1 : HB (ringLaunch S repairedRingVariant) f.history
            (S.slotAddr s.val d.val slot fld) (L.idxR k1 fld) (L.idxH m) :=
          hb_po (L.atR k1 fld hk1).2 (L.atH m hmLt).2 hR_Hm rfl rfl
        have hSyncH : SyncEdge (ringLaunch S repairedRingVariant).reach
            (S.slotAddr s.val d.val slot fld)
            (recvGroup d.val s.val, .access .store (headAddr s.val d.val) sysRel)
            (senderGroup s.val d.val, .wait (.word (headAddr s.val d.val)) .ge (k2 + 1 - S.ringCap) sysAcq) :=
          ⟨.word (headAddr s.val d.val), sysRel, sysAcq, rfl, rfl,
            by simp [Mode.Pairs, sysRel, sysAcq, MemOrder.releases, MemOrder.acquires, Scope.covers]⟩
        have hHB2 : HB (ringLaunch S repairedRingVariant) f.history
            (S.slotAddr s.val d.val slot fld) (L.idxH m) (L.idxWH k2) :=
          SyncEdge.hb_of_readsFrom hSyncH
            (by rw [(L.atH m hmLt).2]; rfl)
            (by rw [(L.atWH k2 hcap2 hHW2).2]; rfl)
            rfl hrfH
        have hHB3 : HB (ringLaunch S repairedRingVariant) f.history
            (S.slotAddr s.val d.val slot fld) (L.idxWH k2) (L.idxW k2 fld) :=
          hb_po (L.atWH k2 hcap2 hHW2).2 (L.atW k2 fld hk2).2 (L.ordWH_W k2 fld hcap2 hk2) rfl rfl
        exact hNotHB (hb_trans hHB1 (hb_trans hHB2 hHB3))
      · -- (R k1, R k2): same agent `recvGroup d s` → PO HB!
        have hx := (L.atR k1 fld hk1).2
        have hy := (L.atR k2 fld hk2).2
        exact hNotHB (hb_po hx hy hij rfl rfl)
  · -- Case 3: Both access `S.outAddr d.val (S.startVal s d + r) fld`, unique index contradicts `i < j`!
    have L := inv.routeLog s d
    have h1 := (L.outOnly r hr fld i x kx mx hxi hAccX).2
    have h2 := (L.outOnly r hr fld j y ky my hyj hAccY).2
    omega

-- Generic step constructors (reusable across positive progress & negative controls!)
private theorem not_inFlight_of_pending_empty {h : History}
    (hNoInit : ∀ x ∈ h, ∀ a t, x.event? ≠ some (a, .initiate t)) (p : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) p := by
  rintro ⟨tr, hPend, _⟩
  have hPos : 0 < (h.filterMap Occurrence.event?).countP (fun x => x.2 = .initiate tr) := by
    unfold Transfer.pending at hPend; omega
  rw [List.countP_pos_iff] at hPos
  obtain ⟨⟨a, ev⟩, hMem, hEq⟩ := hPos
  simp only [decide_eq_true_eq] at hEq
  subst hEq
  rw [List.mem_filterMap] at hMem
  obtain ⟨x, hx, hEv⟩ := hMem
  exact hNoInit x hx a tr hEv

private theorem not_pendingFence_of_empty {c : Config RingPC} (hp : c.pending = []) (e : Emission) :
    ¬ PendingFence c.toMachine e := by
  rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> (rw [hp] at ho; cases ho)

theorem step_segment_of_ready {S : RingSchema} {v : RingVariant} {c : Config RingPC}
    {a : Agent} {pc : RingPC} (hAt : c.pc a = some (.ready pc)) :
    step (ringLaunch S v) c (.agent a)
      { c with
        history := c.history ++ [.segment a ∅ ∅]
        pc := Function.update c.pc a (((ringLaunch S v).program a).next pc c.mem).cursor } :=
  step.segment hAt rfl rfl (fun _ hp => by simp [ringLaunch, ringProgram] at hp) rfl

theorem step_fire_store_symm {S : RingSchema} {v : RingVariant} (hSymm : v.symmetric = true)
    {c : Config RingPC} (hp : c.pending = [])
    (hNoInit : ∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t))
    {a : Agent} {p : Addr} {r : Nat} (hGlob : p.space = .global r)
    {md : Mode} {val : MemCell} {k : List (Option MemCell) → RingPC}
    (hAt : c.pc a = some (.waiting (stCell a p md val) [] k)) :
    step (ringLaunch S v) c (.agent a)
      { mem := c.mem.putCell p val
        history := c.history ++ [.issued a (stCell a p md val)]
        pending := c.pending
        pc := Function.update c.pc a (some (.ready (k [none]))) } := by
  refine step.fire hAt (fun x hx => by simp at hx; subst hx; exact agent_within_refl a) ?_
  refine FireGroup.cons
    (fun _ q _ hq => by
      simp [stCell, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
      simp [AccessibleAt, Accessible, hGlob, ringLaunch, hSymm])
    (fun _ q _ hq => by
      simp [stCell, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
      exact not_inFlight_of_pending_empty hNoInit q)
    (not_pendingFence_of_empty hp _)
    (Fire.store a p md val)
    (FireGroup.nil _)

theorem step_fire_load_symm {S : RingSchema} {v : RingVariant} (hSymm : v.symmetric = true)
    {c : Config RingPC} (hp : c.pending = [])
    (hNoInit : ∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t))
    {a : Agent} {p : Addr} {r : Nat} (hGlob : p.space = .global r)
    {md : Mode} {k : List (Option MemCell) → RingPC}
    (hAt : c.pc a = some (.waiting (ldCell a p md) [] k)) :
    step (ringLaunch S v) c (.agent a)
      { mem := c.mem
        history := c.history ++ [.issued a (ldCell a p md)]
        pending := c.pending
        pc := Function.update c.pc a (some (.ready (k [some (c.mem.cell p)]))) } := by
  refine step.fire hAt (fun x hx => by simp at hx; subst hx; exact agent_within_refl a) ?_
  refine FireGroup.cons
    (fun _ q _ hq => by
      simp [ldCell, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
      simp [AccessibleAt, Accessible, hGlob, ringLaunch, hSymm])
    (fun _ q _ hq => by
      simp [ldCell, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
      exact not_inFlight_of_pending_empty hNoInit q)
    (not_pendingFence_of_empty hp _)
    (Fire.load a p md)
    (FireGroup.nil _)

theorem step_fire_wait_symm {S : RingSchema} {v : RingVariant} (hSymm : v.symmetric = true)
    {c : Config RingPC} (hp : c.pending = [])
    (hNoInit : ∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t))
    {a : Agent} {p : Addr} {r : Nat} (hGlob : p.space = .global r)
    {cmp : Cmp} {n old : Nat} {md : Mode} {k : List (Option MemCell) → RingPC}
    (hAt : c.pc a = some (.waiting ⟨a, .wait (.word p) cmp n md, .noValue⟩ [] k))
    (hRead : (c.mem.cell p).readAs .nat = some old) (hHolds : cmp.holds old n) :
    step (ringLaunch S v) c (.agent a)
      { mem := c.mem
        history := c.history ++ [.issued a ⟨a, .wait (.word p) cmp n md, .noValue⟩]
        pending := c.pending
        pc := Function.update c.pc a (some (.ready (k [some (.of .nat old)]))) } := by
  refine step.fire hAt (fun x hx => by simp at hx; subst hx; exact agent_within_refl a) ?_
  refine FireGroup.cons
    (fun _ q _ hq => by
      simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
      simp [AccessibleAt, Accessible, hGlob, ringLaunch, hSymm])
    (fun _ q _ hq => by
      simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
      exact not_inFlight_of_pending_empty hNoInit q)
    (not_pendingFence_of_empty hp _)
    (Fire.wait a (.word p) cmp n md old hRead hHolds)
    (FireGroup.nil _)

private theorem blocked_wait_symm {S : RingSchema} {c : Config RingPC} (hp : c.pending = [])
    (hNoInit : ∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t))
    {a : Agent} {p : Addr} {r : Nat} (hGlob : p.space = .global r)
    {cmp : Cmp} {n actual : Nat} {md : Mode}
    (hRead : (c.mem.cell p).readAs .nat = some actual) (hNotHolds : ¬ cmp.holds actual n) :
    BlockedGroup (ringLaunch S repairedRingVariant) a c.toMachine
      [⟨a, .wait (.word p) cmp n md, .noValue⟩] := by
  refine ⟨[], ⟨a, .wait (.word p) cmp n md, .noValue⟩, [], c.toMachine, [], rfl,
    FireGroup.nil _, ?_, ?_, ?_⟩
  · intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
    simp [AccessibleAt, Accessible, hGlob, ringLaunch, repairedRingVariant]
  · intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
    exact not_inFlight_of_pending_empty hNoInit q
  · exact Or.inr ⟨.word p, cmp, n, md, actual, rfl, rfl, hRead, hNotHolds⟩

/-- **Unconditional fault freedom (`¬ Fault`)** on every reachable configuration of
`ringLaunch S repairedRingVariant`. -/
theorem ringLaunch_noFault (S : RingSchema) (σ₀ : DistState) (hZero : RingChannelZero S.numRanks σ₀)
    (sched : Schedule) (f : Config RingPC)
    (hRun : Run (ringLaunch S repairedRingVariant)
      ((ringLaunch S repairedRingVariant).initial σ₀) sched f) :
    ¬ Fault (ringLaunch S repairedRingVariant) f := by
  obtain ⟨inv⟩ := ringInv_run hZero hRun
  rintro (⟨a, cur, hAt, hNoStep, hBad⟩ | ⟨o, ho, _⟩)
  · cases cur with
    | ready pc => exact hNoStep ⟨_, step_segment_of_ready hAt⟩
    | waiting h t k =>
      rcases classify_agent inv hAt with ⟨s, d, rfl⟩ | ⟨s, d, rfl⟩
      · have hPC := inv.pcS s d; rw [hAt] at hPC
        have hVal := inv.validS s d
        cases hS : inv.sPh s d with
        | startOff w =>
          cases w
          · simp [hS, senderPhaseCursor] at hPC
          · simp [hS, senderPhaseCursor] at hPC; rcases hPC with ⟨rfl, rfl, rfl⟩
            exact hNoStep ⟨_, step_fire_store_symm rfl inv.pendingEmpty inv.noInit (r := d.val) rfl hAt⟩
        | endOff w =>
          cases w
          · simp [hS, senderPhaseCursor] at hPC
          · simp [hS, senderPhaseCursor] at hPC; rcases hPC with ⟨rfl, rfl, rfl⟩
            exact hNoStep ⟨_, step_fire_store_symm rfl inv.pendingEmpty inv.noInit (r := d.val) rfl hAt⟩
        | waitHead k0 w =>
          cases w
          · simp [hS, senderPhaseCursor] at hPC
          · simp [hS, senderPhaseCursor] at hPC; rcases hPC with ⟨rfl, rfl, rfl⟩
            have hm := inv.memHead s d
            by_cases hH : Cmp.ge.holds ((inv.rPh s d).headCount (S.routeLen s d)) (k0 + 1 - S.ringCap)
            · exact hNoStep ⟨_, step_fire_wait_symm rfl inv.pendingEmpty inv.noInit
                (r := d.val) rfl hAt (by rw [hm]; rfl) hH⟩
            · exact hBad ⟨fun x hx => by simp at hx; subst hx; exact agent_within_refl _,
                blocked_wait_symm inv.pendingEmpty inv.noInit (r := d.val) rfl (by rw [hm]; rfl) hH⟩
        | writeField k0 f0 w =>
          cases w
          · simp [hS, senderPhaseCursor] at hPC
          · rw [hS] at hVal; simp [hS, senderPhaseCursor, hVal.2] at hPC; rcases hPC with ⟨rfl, rfl, rfl⟩
            exact hNoStep ⟨_, step_fire_store_symm rfl inv.pendingEmpty inv.noInit
              (S.slotAddr_space s.val d.val (k0 % S.ringCap) ⟨f0, hVal.2⟩) hAt⟩
        | writeTail k0 w =>
          cases w
          · simp [hS, senderPhaseCursor] at hPC
          · simp [hS, senderPhaseCursor] at hPC; rcases hPC with ⟨rfl, rfl, rfl⟩
            exact hNoStep ⟨_, step_fire_store_symm rfl inv.pendingEmpty inv.noInit (r := d.val) rfl hAt⟩
        | done w =>
          cases w <;> simp [hS, senderPhaseCursor] at hPC
      · have hPC := inv.pcR s d; rw [hAt] at hPC
        have hVal := inv.validR s d
        cases hR : inv.rPh s d with
        | waitStart w =>
          cases w
          · simp [hR, recvPhaseCursor] at hPC
          · simp [hR, recvPhaseCursor] at hPC; rcases hPC with ⟨rfl, rfl, rfl⟩
            have hm := inv.memStart s d
            by_cases hH : Cmp.ne.holds (if (inv.sPh s d).startDone then encodeOffset (S.startVal s d) else 0) 0
            · exact hNoStep ⟨_, step_fire_wait_symm rfl inv.pendingEmpty inv.noInit
                (r := d.val) rfl hAt (by rw [hm]; rfl) hH⟩
            · exact hBad ⟨fun x hx => by simp at hx; subst hx; exact agent_within_refl _,
                blocked_wait_symm inv.pendingEmpty inv.noInit (r := d.val) rfl (by rw [hm]; rfl) hH⟩
        | ldStart w =>
          cases w
          · simp [hR, recvPhaseCursor] at hPC
          · simp [hR, recvPhaseCursor] at hPC; rcases hPC with ⟨rfl, rfl, rfl⟩
            exact hNoStep ⟨_, step_fire_load_symm rfl inv.pendingEmpty inv.noInit (r := d.val) rfl hAt⟩
        | waitEnd w =>
          cases w
          · simp [hR, recvPhaseCursor] at hPC
          · simp [hR, recvPhaseCursor] at hPC; rcases hPC with ⟨rfl, rfl, rfl⟩
            have hm := inv.memEnd s d
            by_cases hH : Cmp.ne.holds (if (inv.sPh s d).endDone then encodeOffset (S.endVal s d) else 0) 0
            · exact hNoStep ⟨_, step_fire_wait_symm rfl inv.pendingEmpty inv.noInit
                (r := d.val) rfl hAt (by rw [hm]; rfl) hH⟩
            · exact hBad ⟨fun x hx => by simp at hx; subst hx; exact agent_within_refl _,
                blocked_wait_symm inv.pendingEmpty inv.noInit (r := d.val) rfl (by rw [hm]; rfl) hH⟩
        | ldEnd w =>
          cases w
          · simp [hR, recvPhaseCursor] at hPC
          · simp [hR, recvPhaseCursor] at hPC; rcases hPC with ⟨rfl, rfl, rfl⟩
            exact hNoStep ⟨_, step_fire_load_symm rfl inv.pendingEmpty inv.noInit (r := d.val) rfl hAt⟩
        | waitTail k0 w =>
          cases w
          · simp [hR, recvPhaseCursor] at hPC
          · simp [hR, recvPhaseCursor] at hPC; rcases hPC with ⟨rfl, rfl, rfl⟩
            have hm := inv.memTail s d
            by_cases hH : Cmp.ge.holds ((inv.sPh s d).tailCount (S.routeLen s d)) (k0 + 1)
            · exact hNoStep ⟨_, step_fire_wait_symm rfl inv.pendingEmpty inv.noInit
                (r := d.val) rfl hAt (by rw [hm]; rfl) hH⟩
            · exact hBad ⟨fun x hx => by simp at hx; subst hx; exact agent_within_refl _,
                blocked_wait_symm inv.pendingEmpty inv.noInit (r := d.val) rfl (by rw [hm]; rfl) hH⟩
        | ldField k0 f0 w =>
          cases w
          · simp [hR, recvPhaseCursor] at hPC
          · rw [hR] at hVal; simp [hR, recvPhaseCursor, hVal.2] at hPC; rcases hPC with ⟨rfl, rfl, rfl⟩
            exact hNoStep ⟨_, step_fire_load_symm rfl inv.pendingEmpty inv.noInit
              (S.slotAddr_space s.val d.val (k0 % S.ringCap) ⟨f0, hVal.2⟩) hAt⟩
        | stOut k0 f0 w =>
          cases w
          · rw [hR] at hVal; simp [hR, recvPhaseCursor, hVal.2] at hPC
          · rw [hR] at hVal; simp [hR, recvPhaseCursor, hVal.2] at hPC; rcases hPC with ⟨rfl, rfl, rfl⟩
            exact hNoStep ⟨_, step_fire_store_symm rfl inv.pendingEmpty inv.noInit
              (S.outAddr_space d.val (S.startVal s d + k0) ⟨f0, hVal.2⟩) hAt⟩
        | stHead k0 w =>
          cases w
          · simp [hR, recvPhaseCursor] at hPC
          · simp [hR, recvPhaseCursor] at hPC; rcases hPC with ⟨rfl, rfl, rfl⟩
            exact hNoStep ⟨_, step_fire_store_symm rfl inv.pendingEmpty inv.noInit (r := d.val) rfl hAt⟩
        | done w =>
          cases w <;> simp [hR, recvPhaseCursor] at hPC
  · rw [inv.pendingEmpty] at ho; cases ho

/-! ### Progress Measure, `CanCompleteFromEveryPrefix`, and `Completes` -/

/-- Total remaining steps across all `2 * S.numRanks^2` agents. -/
private def remWork {S : RingSchema} {σ₀ : DistState} {c : Config RingPC}
    (inv : RingInv S σ₀ c) : Nat :=
  ∑ s : Fin S.numRanks, ∑ d : Fin S.numRanks,
    ((inv.sPh s d).remSteps (S.routeLen s d) S.numFields +
     (inv.rPh s d).remSteps (S.routeLen s d) S.numFields)

private def decodeSenderCursor (S : RingSchema) (s d : Fin S.numRanks) :
    Option (Cursor RingPC) → SenderPhase
  | none => .done true
  | some (.ready .sStartOff) => .startOff false
  | some (.ready .sEndOff) => .endOff false
  | some (.ready (.sWaitHead k)) => .waitHead k false
  | some (.ready (.sWriteField k f)) => .writeField k f false
  | some (.ready (.sTail k)) => .writeTail k false
  | some (.ready .done) => .done false
  | some (.waiting h _ k) =>
    match h.event, h.data with
    | .wait _ _ n _, _ => .waitHead (n + S.ringCap - 1) true
    | .access .store _ .plain, _ =>
      match k [] with
      | .sWriteField k0 f1 => .writeField k0 (f1 - 1) true
      | .sTail k0 => .writeField k0 (S.numFields - 1) true
      | _ => .done true
    | .access .store p (.atomic .sys .relaxed), _ =>
      if p = startOff s.val d.val then .startOff true else .endOff true
    | .access .store _ (.atomic .sys .release), .store v =>
      .writeTail ((v.readAs .nat).getD 0 - 1) true
    | _, _ => .done true
  | _ => .done true

private theorem decodeSenderCursor_leftInv {S : RingSchema} {s d : Fin S.numRanks}
    {p : SenderPhase} (hp : p.Valid (S.routeLen s d) S.ringCap S.numFields) :
    decodeSenderCursor S s d (senderPhaseCursor S s d p) = p := by
  cases p with
  | startOff w => cases w <;> simp [senderPhaseCursor, decodeSenderCursor, stNat, sysRlx]
  | endOff w => cases w <;> simp [senderPhaseCursor, decodeSenderCursor, stNat, sysRlx, endOff, startOff]
  | waitHead k w =>
    simp only [SenderPhase.Valid] at hp
    cases w
    · rfl
    · simp only [senderPhaseCursor, decodeSenderCursor, waitGe]
      congr 1; omega
  | writeField k f w =>
    simp only [SenderPhase.Valid] at hp
    cases w
    · rfl
    · simp only [senderPhaseCursor, hp.2, ↓reduceDIte, decodeSenderCursor, stCell]
      by_cases hNext : f + 1 < S.numFields
      · simp [hNext]
      · simp only [hNext, ↓reduceIte]
        congr 1; omega
  | writeTail k w =>
    cases w
    · rfl
    · simp [senderPhaseCursor, decodeSenderCursor, stNat, sysRel]
  | done w => cases w <;> rfl

private theorem senderPhaseCursor_inj {S : RingSchema} {s d : Fin S.numRanks}
    {p₁ p₂ : SenderPhase} (h₁ : p₁.Valid (S.routeLen s d) S.ringCap S.numFields)
    (h₂ : p₂.Valid (S.routeLen s d) S.ringCap S.numFields)
    (hEq : senderPhaseCursor S s d p₁ = senderPhaseCursor S s d p₂) : p₁ = p₂ := by
  have := congrArg (decodeSenderCursor S s d) hEq
  rw [decodeSenderCursor_leftInv h₁, decodeSenderCursor_leftInv h₂] at this
  exact this

private def decodeRecvCursor (S : RingSchema) (s d : Fin S.numRanks) :
    Option (Cursor RingPC) → RecvPhase
  | none => .done true
  | some (.ready .rWaitStart) => .waitStart false
  | some (.ready .rLdStart) => .ldStart false
  | some (.ready (.rWaitEnd _)) => .waitEnd false
  | some (.ready (.rLdEnd _)) => .ldEnd false
  | some (.ready (.rWaitTail _ _ k)) => .waitTail k false
  | some (.ready (.rLdField _ _ k f)) => .ldField k f false
  | some (.ready (.rStOut _ _ k f _)) => .stOut k f false
  | some (.ready (.rStHead _ _ k)) => .stHead k false
  | some (.ready .done) => .done false
  | some (.waiting h _ k) =>
    match h.event, h.data with
    | .wait (.word p) .ne _ _, _ =>
      if p = startOff s.val d.val then .waitStart true else .waitEnd true
    | .wait (.word _) .ge n _, _ => .waitTail (n - 1) true
    | .access .load p (.atomic .sys .relaxed), _ =>
      if p = startOff s.val d.val then .ldStart true else .ldEnd true
    | .access .load _ .plain, _ =>
      match k [] with
      | .rStOut _ _ k0 f0 _ => .ldField k0 f0 true
      | _ => .done true
    | .access .store _ .plain, _ =>
      match k [] with
      | .rLdField _ _ k0 f1 => .stOut k0 (f1 - 1) true
      | .rStHead _ _ k0 => .stOut k0 (S.numFields - 1) true
      | _ => .done true
    | .access .store _ (.atomic .sys .release), .store v =>
      .stHead ((v.readAs .nat).getD 0 - 1) true
    | _, _ => .done true
  | _ => .done true

private theorem decodeRecvCursor_leftInv {S : RingSchema} {s d : Fin S.numRanks}
    {p : RecvPhase} (hp : p.Valid (S.routeLen s d) S.numFields) :
    decodeRecvCursor S s d (recvPhaseCursor S s d p) = p := by
  cases p with
  | waitStart w => cases w <;> simp [recvPhaseCursor, decodeRecvCursor, waitNeZero]
  | ldStart w => cases w <;> simp [recvPhaseCursor, decodeRecvCursor, ldCell, sysRlx]
  | waitEnd w => cases w <;> simp [recvPhaseCursor, decodeRecvCursor, waitNeZero, endOff, startOff]
  | ldEnd w => cases w <;> simp [recvPhaseCursor, decodeRecvCursor, ldCell, sysRlx, endOff, startOff]
  | waitTail k w => cases w <;> simp [recvPhaseCursor, decodeRecvCursor, waitGe]
  | ldField k f w =>
    simp only [RecvPhase.Valid] at hp
    cases w
    · rfl
    · simp [recvPhaseCursor, hp.2, decodeRecvCursor, ldCell]
  | stOut k f w =>
    simp only [RecvPhase.Valid] at hp
    cases w
    · simp [recvPhaseCursor, hp.2, decodeRecvCursor]
    · simp only [recvPhaseCursor, hp.2, ↓reduceDIte, decodeRecvCursor, stCell]
      by_cases hNext : f + 1 < S.numFields
      · simp [hNext]
      · simp only [hNext, ↓reduceIte]
        congr 1; omega
  | stHead k w => cases w <;> simp [recvPhaseCursor, decodeRecvCursor, stNat, sysRel]
  | done w => cases w <;> rfl

private theorem recvPhaseCursor_inj {S : RingSchema} {s d : Fin S.numRanks}
    {p₁ p₂ : RecvPhase} (h₁ : p₁.Valid (S.routeLen s d) S.numFields)
    (h₂ : p₂.Valid (S.routeLen s d) S.numFields)
    (hEq : recvPhaseCursor S s d p₁ = recvPhaseCursor S s d p₂) : p₁ = p₂ := by
  have := congrArg (decodeRecvCursor S s d) hEq
  rw [decodeRecvCursor_leftInv h₁, decodeRecvCursor_leftInv h₂] at this
  exact this

private theorem sum_lt_of_pointwise_lt {n : Nat} {f g : Fin n → Fin n → Nat}
    (s₀ d₀ : Fin n) (hlt : f s₀ d₀ < g s₀ d₀)
    (hle : ∀ s d, f s d ≤ g s d) :
    (∑ s : Fin n, ∑ d : Fin n, f s d) < ∑ s : Fin n, ∑ d : Fin n, g s d := by
  apply Finset.sum_lt_sum (fun s _ => Finset.sum_le_sum fun d _ => hle s d)
  refine ⟨s₀, Finset.mem_univ s₀, ?_⟩
  apply Finset.sum_lt_sum (fun d _ => hle s₀ d)
  exact ⟨d₀, Finset.mem_univ d₀, hlt⟩

private theorem remSteps_enterRound_lt_endOff (S : RingSchema) (s d : Fin S.numRanks)
    (hlen : 0 < S.routeLen s d) :
    (enterRoundPhase S 0).remSteps (S.routeLen s d) S.numFields <
      (SenderPhase.endOff true).remSteps (S.routeLen s d) S.numFields := by
  unfold enterRoundPhase
  have hCap : ¬ S.ringCap ≤ 0 := by have := S.hCap; omega
  rw [if_neg hCap]
  split_ifs with hnf
  · simp only [SenderPhase.remSteps, Nat.sub_zero]
    have hMul : (S.routeLen s d - 1) * (2 * S.numFields + 4) + (2 * S.numFields + 4) =
        S.routeLen s d * (2 * S.numFields + 4) := by
      have : S.routeLen s d - 1 + 1 = S.routeLen s d := by omega
      rw [← Nat.succ_mul]; simpa [Nat.succ_eq_add_one, this]
    omega
  · simp only [SenderPhase.remSteps, Nat.sub_zero]
    have hMul : (S.routeLen s d - 1) * (2 * S.numFields + 4) + (2 * S.numFields + 4) =
        S.routeLen s d * (2 * S.numFields + 4) := by
      have : S.routeLen s d - 1 + 1 = S.routeLen s d := by omega
      rw [← Nat.succ_mul]; simpa [Nat.succ_eq_add_one, this]
    omega

private theorem remSteps_enterRound_lt_writeTail (S : RingSchema) (s d : Fin S.numRanks)
    {k : Nat} (hk : k + 1 < S.routeLen s d) :
    (enterRoundPhase S (k + 1)).remSteps (S.routeLen s d) S.numFields <
      (SenderPhase.writeTail k true).remSteps (S.routeLen s d) S.numFields := by
  have hMul : (S.routeLen s d - 1 - (k + 1)) * (2 * S.numFields + 4) + (2 * S.numFields + 4) =
      (S.routeLen s d - 1 - k) * (2 * S.numFields + 4) := by
    have : S.routeLen s d - 1 - (k + 1) + 1 = S.routeLen s d - 1 - k := by omega
    rw [← Nat.succ_mul]; simpa [Nat.succ_eq_add_one, this]
  unfold enterRoundPhase
  split_ifs <;> simp only [SenderPhase.remSteps] <;> omega

private theorem progress_step_sender {S : RingSchema} {σ₀ : DistState} {c : Config RingPC}
    (inv : RingInv S σ₀ c) (s₀ d₀ : Fin S.numRanks)
    {ch c'} (hst : step (ringLaunch S repairedRingVariant) c ch c')
    (hStepOtherS : ∀ s d : Fin S.numRanks, ¬ (s = s₀ ∧ d = d₀) →
      c'.pc (senderGroup s.val d.val) = c.pc (senderGroup s.val d.val))
    (hStepOtherR : ∀ s d : Fin S.numRanks, c'.pc (recvGroup d.val s.val) = c.pc (recvGroup d.val s.val))
    (hNew : ∃ ph', ph'.Valid (S.routeLen s₀ d₀) S.ringCap S.numFields ∧
      c'.pc (senderGroup s₀.val d₀.val) = senderPhaseCursor S s₀ d₀ ph' ∧
      ph'.remSteps (S.routeLen s₀ d₀) S.numFields <
        (inv.sPh s₀ d₀).remSteps (S.routeLen s₀ d₀) S.numFields) :
    ∃ ch' c'', step (ringLaunch S repairedRingVariant) c ch' c'' ∧
      ∃ inv' : RingInv S σ₀ c'', remWork inv' < remWork inv := by
  rcases hNew with ⟨ph', hVal', hCur', hLt⟩
  obtain ⟨inv'⟩ := ringInv_step inv hst
  refine ⟨ch, c', hst, inv', ?_⟩
  have hEqR : ∀ s d, inv'.rPh s d = inv.rPh s d := fun s d =>
    recvPhaseCursor_inj (inv'.validR s d) (inv.validR s d) (by rw [← inv'.pcR, hStepOtherR, inv.pcR])
  have hEqS : ∀ s d, ¬ (s = s₀ ∧ d = d₀) → inv'.sPh s d = inv.sPh s d := fun s d hne =>
    senderPhaseCursor_inj (inv'.validS s d) (inv.validS s d)
      (by rw [← inv'.pcS, hStepOtherS s d hne, inv.pcS])
  have hEqS0 : inv'.sPh s₀ d₀ = ph' :=
    senderPhaseCursor_inj (inv'.validS s₀ d₀) hVal' (by rw [← inv'.pcS, hCur'])
  unfold remWork
  apply sum_lt_of_pointwise_lt s₀ d₀
  · rw [hEqS0, hEqR s₀ d₀]; omega
  · intro s d
    by_cases h : s = s₀ ∧ d = d₀
    · rcases h with ⟨rfl, rfl⟩; rw [hEqS0, hEqR s d]; omega
    · rw [hEqS s d h, hEqR s d]

private theorem progress_step_recv {S : RingSchema} {σ₀ : DistState} {c : Config RingPC}
    (inv : RingInv S σ₀ c) (s₀ d₀ : Fin S.numRanks)
    {ch c'} (hst : step (ringLaunch S repairedRingVariant) c ch c')
    (hStepOtherS : ∀ s d : Fin S.numRanks, c'.pc (senderGroup s.val d.val) = c.pc (senderGroup s.val d.val))
    (hStepOtherR : ∀ s d : Fin S.numRanks, ¬ (s = s₀ ∧ d = d₀) →
      c'.pc (recvGroup d.val s.val) = c.pc (recvGroup d.val s.val))
    (hNew : ∃ ph', ph'.Valid (S.routeLen s₀ d₀) S.numFields ∧
      c'.pc (recvGroup d₀.val s₀.val) = recvPhaseCursor S s₀ d₀ ph' ∧
      ph'.remSteps (S.routeLen s₀ d₀) S.numFields <
        (inv.rPh s₀ d₀).remSteps (S.routeLen s₀ d₀) S.numFields) :
    ∃ ch' c'', step (ringLaunch S repairedRingVariant) c ch' c'' ∧
      ∃ inv' : RingInv S σ₀ c'', remWork inv' < remWork inv := by
  rcases hNew with ⟨ph', hVal', hCur', hLt⟩
  obtain ⟨inv'⟩ := ringInv_step inv hst
  refine ⟨ch, c', hst, inv', ?_⟩
  have hEqS : ∀ s d, inv'.sPh s d = inv.sPh s d := fun s d =>
    senderPhaseCursor_inj (inv'.validS s d) (inv.validS s d) (by rw [← inv'.pcS, hStepOtherS, inv.pcS])
  have hEqR : ∀ s d, ¬ (s = s₀ ∧ d = d₀) → inv'.rPh s d = inv.rPh s d := fun s d hne =>
    recvPhaseCursor_inj (inv'.validR s d) (inv.validR s d)
      (by rw [← inv'.pcR, hStepOtherR s d hne, inv.pcR])
  have hEqR0 : inv'.rPh s₀ d₀ = ph' :=
    recvPhaseCursor_inj (inv'.validR s₀ d₀) hVal' (by rw [← inv'.pcR, hCur'])
  unfold remWork
  apply sum_lt_of_pointwise_lt s₀ d₀
  · rw [hEqR0, hEqS s₀ d₀]; omega
  · intro s d
    by_cases h : s = s₀ ∧ d = d₀
    · rcases h with ⟨rfl, rfl⟩; rw [hEqR0, hEqS s d]; omega
    · rw [hEqR s d h, hEqS s d]

private theorem progress_step {S : RingSchema} {σ₀ : DistState} {c : Config RingPC}
    (inv : RingInv S σ₀ c) (hPos : 0 < remWork inv) :
    ∃ ch c', step (ringLaunch S repairedRingVariant) c ch c' ∧
      ∃ inv' : RingInv S σ₀ c', remWork inv' < remWork inv := by
  -- Find an unfinished route `(s, d)`
  have hEx : ∃ s d : Fin S.numRanks,
      0 < (inv.sPh s d).remSteps (S.routeLen s d) S.numFields +
          (inv.rPh s d).remSteps (S.routeLen s d) S.numFields := by
    by_contra hAll
    push Not at hAll
    have hZero : remWork inv = 0 := by
      unfold remWork
      apply Finset.sum_eq_zero; intro s _
      apply Finset.sum_eq_zero; intro d _
      exact Nat.eq_zero_of_le_zero (hAll s d)
    omega
  obtain ⟨s, d, hWork⟩ := hEx
  have hOtherS_updS : ∀ (cur : Option (Cursor RingPC)) (s' d' : Fin S.numRanks), ¬ (s' = s ∧ d' = d) →
      Function.update c.pc (senderGroup s.val d.val) cur (senderGroup s'.val d'.val) =
      c.pc (senderGroup s'.val d'.val) := fun cur s' d' hne => by
    rw [Function.update_of_ne]; intro heq
    have ⟨hs, hd⟩ := senderGroup_inj heq; exact hne ⟨Fin.ext hs, Fin.ext hd⟩
  have hOtherR_updS : ∀ (cur : Option (Cursor RingPC)) (s' d' : Fin S.numRanks),
      Function.update c.pc (senderGroup s.val d.val) cur (recvGroup d'.val s'.val) =
      c.pc (recvGroup d'.val s'.val) := fun cur s' d' => by
    rw [Function.update_of_ne (senderGroup_ne_recvGroup _ _ _ _).symm]
  have hOtherS_updR : ∀ (cur : Option (Cursor RingPC)) (s' d' : Fin S.numRanks),
      Function.update c.pc (recvGroup d.val s.val) cur (senderGroup s'.val d'.val) =
      c.pc (senderGroup s'.val d'.val) := fun cur s' d' => by
    rw [Function.update_of_ne (senderGroup_ne_recvGroup _ _ _ _)]
  have hOtherR_updR : ∀ (cur : Option (Cursor RingPC)) (s' d' : Fin S.numRanks), ¬ (s' = s ∧ d' = d) →
      Function.update c.pc (recvGroup d.val s.val) cur (recvGroup d'.val s'.val) =
      c.pc (recvGroup d'.val s'.val) := fun cur s' d' hne => by
    rw [Function.update_of_ne]; intro heq
    have ⟨hd, hs⟩ := recvGroup_inj heq; exact hne ⟨Fin.ext hs, Fin.ext hd⟩
  -- Helper: step receiver whenever sender is either done or blocked on `waitHead k`
  have stepRecv : (inv.sPh s d).startDone = true → (inv.sPh s d).endDone = true →
      (inv.rPh s d).headCount (S.routeLen s d) < (inv.sPh s d).tailCount (S.routeLen s d) ∨
      (inv.sPh s d).tailCount (S.routeLen s d) = S.routeLen s d →
      0 < (inv.rPh s d).remSteps (S.routeLen s d) S.numFields →
      ∃ ch c', step (ringLaunch S repairedRingVariant) c ch c' ∧
        ∃ inv' : RingInv S σ₀ c', remWork inv' < remWork inv := by
    intro hSD hED hTailReady hRPos
    have hAtR := inv.pcR s d
    have hValR := inv.validR s d
    cases hR : inv.rPh s d with
    | waitStart w =>
      cases w
      · simp [hR, recvPhaseCursor] at hAtR
        exact progress_step_recv inv s d (step_segment_of_ready hAtR) (hOtherS_updR _) (hOtherR_updR _)
          ⟨.waitStart true, trivial, by simp [recvPhaseCursor, ringLaunch, ringProgram, recvGroup, s.isLt, d.isLt, ringRecvNext, Next.cursor],
           by simp [hR, RecvPhase.remSteps]⟩
      · simp [hR, recvPhaseCursor] at hAtR
        have hm := inv.memStart s d; rw [hSD] at hm
        exact progress_step_recv inv s d
          (step_fire_wait_symm rfl inv.pendingEmpty inv.noInit (r := d.val) rfl hAtR
            (by rw [hm]; rfl) (by simp [Cmp.holds, encodeOffset]))
          (hOtherS_updR _) (hOtherR_updR _)
          ⟨.ldStart false, trivial, by simp [recvPhaseCursor], by simp [hR, RecvPhase.remSteps]⟩
    | ldStart w =>
      cases w
      · simp [hR, recvPhaseCursor] at hAtR
        exact progress_step_recv inv s d (step_segment_of_ready hAtR) (hOtherS_updR _) (hOtherR_updR _)
          ⟨.ldStart true, trivial, by simp [recvPhaseCursor, ringLaunch, ringProgram, recvGroup, s.isLt, d.isLt, ringRecvNext, repairedRingVariant, sysRlx, Next.cursor],
           by simp [hR, RecvPhase.remSteps]⟩
      · simp [hR, recvPhaseCursor] at hAtR
        have hm := inv.memStart s d; rw [hSD] at hm
        exact progress_step_recv inv s d
          (step_fire_load_symm rfl inv.pendingEmpty inv.noInit (r := d.val) rfl hAtR)
          (hOtherS_updR _) (hOtherR_updR _)
          ⟨.waitEnd false, trivial, by simp [recvPhaseCursor, hm, readNatD], by simp [hR, RecvPhase.remSteps]⟩
    | waitEnd w =>
      cases w
      · simp [hR, recvPhaseCursor] at hAtR
        exact progress_step_recv inv s d (step_segment_of_ready hAtR) (hOtherS_updR _) (hOtherR_updR _)
          ⟨.waitEnd true, trivial, by simp [recvPhaseCursor, ringLaunch, ringProgram, recvGroup, s.isLt, d.isLt, ringRecvNext, Next.cursor],
           by simp [hR, RecvPhase.remSteps]⟩
      · simp [hR, recvPhaseCursor] at hAtR
        have hm := inv.memEnd s d; rw [hED] at hm
        exact progress_step_recv inv s d
          (step_fire_wait_symm rfl inv.pendingEmpty inv.noInit (r := d.val) rfl hAtR
            (by rw [hm]; rfl) (by simp [Cmp.holds, encodeOffset]))
          (hOtherS_updR _) (hOtherR_updR _)
          ⟨.ldEnd false, trivial, by simp [recvPhaseCursor], by simp [hR, RecvPhase.remSteps]⟩
    | ldEnd w =>
      cases w
      · simp [hR, recvPhaseCursor] at hAtR
        exact progress_step_recv inv s d (step_segment_of_ready hAtR) (hOtherS_updR _) (hOtherR_updR _)
          ⟨.ldEnd true, trivial, by simp [recvPhaseCursor, ringLaunch, ringProgram, recvGroup, s.isLt, d.isLt, ringRecvNext, repairedRingVariant, sysRlx, Next.cursor],
           by simp [hR, RecvPhase.remSteps]⟩
      · simp [hR, recvPhaseCursor] at hAtR
        have hm := inv.memEnd s d; rw [hED] at hm
        refine progress_step_recv inv s d
          (step_fire_load_symm rfl inv.pendingEmpty inv.noInit (r := d.val) rfl hAtR)
          (hOtherS_updR _) (hOtherR_updR _) ?_
        by_cases hlen : 0 < S.routeLen s d
        · refine ⟨.waitTail 0 false, hlen, ?_, ?_⟩
          · simp [recvPhaseCursor, hm, readNatD, RingSchema.endVal, hlen]
          · simp only [hR, RecvPhase.remSteps, Nat.sub_zero]
            have hMul : (S.routeLen s d - 1) * (4 * S.numFields + 4) + (4 * S.numFields + 4) =
                S.routeLen s d * (4 * S.numFields + 4) := by
              have : S.routeLen s d - 1 + 1 = S.routeLen s d := by omega
              rw [← Nat.succ_mul]; simpa [Nat.succ_eq_add_one, this]
            omega
        · refine ⟨.done false, trivial, ?_, ?_⟩
          · simp [recvPhaseCursor, hm, readNatD, RingSchema.endVal, hlen]
          · simp [hR, RecvPhase.remSteps]
    | waitTail k0 w =>
      rw [hR] at hValR; simp only [RecvPhase.Valid] at hValR
      cases w
      · simp [hR, recvPhaseCursor] at hAtR
        exact progress_step_recv inv s d (step_segment_of_ready hAtR) (hOtherS_updR _) (hOtherR_updR _)
          ⟨.waitTail k0 true, hValR, by simp [recvPhaseCursor, ringLaunch, ringProgram, recvGroup, s.isLt, d.isLt, ringRecvNext, Next.cursor],
           by simp [hR, RecvPhase.remSteps]⟩
      · simp [hR, recvPhaseCursor] at hAtR
        have hm := inv.memTail s d
        have hGe : k0 + 1 ≤ (inv.sPh s d).tailCount (S.routeLen s d) := by
          rw [hR] at hTailReady; simp [RecvPhase.headCount] at hTailReady
          rcases hTailReady with hlt | heq <;> omega
        refine progress_step_recv inv s d
          (step_fire_wait_symm rfl inv.pendingEmpty inv.noInit (r := d.val) rfl hAtR
            (by rw [hm]; rfl) hGe)
          (hOtherS_updR _) (hOtherR_updR _) ?_
        by_cases hnf : 0 < S.numFields
        · exact ⟨.ldField k0 0 false, ⟨hValR, hnf⟩, by simp [recvPhaseCursor, hnf],
            by simp [hR, RecvPhase.remSteps]; omega⟩
        · exact ⟨.stHead k0 false, hValR, by simp [recvPhaseCursor, hnf],
            by simp [hR, RecvPhase.remSteps]⟩
    | ldField k0 f0 w =>
      rw [hR] at hValR; rcases hValR with ⟨hk0, hf0⟩
      cases w
      · simp [hR, recvPhaseCursor] at hAtR
        exact progress_step_recv inv s d (step_segment_of_ready hAtR) (hOtherS_updR _) (hOtherR_updR _)
          ⟨.ldField k0 f0 true, ⟨hk0, hf0⟩,
           by simp [recvPhaseCursor, ringLaunch, ringProgram, recvGroup, s.isLt, d.isLt, ringRecvNext, hf0, Next.cursor],
           by simp [hR, RecvPhase.remSteps]⟩
      · simp [hR, recvPhaseCursor, hf0] at hAtR
        have hSB := senderPhase_proj_bounds (inv.validS s d) (⟨f0, hf0⟩ : Fin S.numFields).val
        have hOT := inv.ordTail s d; rw [hR] at hOT; simp [RecvPhase.tailWaited] at hOT
        have hOH := inv.ordHead s d; rw [hR] at hOH; simp [RecvPhase.headCount] at hOH
        have hSlotEq : c.mem.cell (S.slotAddr s.val d.val (k0 % S.ringCap) ⟨f0, hf0⟩) =
            S.itemVal s d k0 ⟨f0, hf0⟩ :=
          inv.memSlot s d (k0 % S.ringCap) ⟨f0, hf0⟩ k0 rfl (by omega) (by omega)
        exact progress_step_recv inv s d
          (step_fire_load_symm rfl inv.pendingEmpty inv.noInit
            (S.slotAddr_space s.val d.val (k0 % S.ringCap) ⟨f0, hf0⟩) hAtR)
          (hOtherS_updR _) (hOtherR_updR _)
          ⟨.stOut k0 f0 false, ⟨hk0, hf0⟩, by simp [recvPhaseCursor, hf0, hSlotEq],
           by simp [hR, RecvPhase.remSteps]⟩
    | stOut k0 f0 w =>
      rw [hR] at hValR; rcases hValR with ⟨hk0, hf0⟩
      cases w
      · simp [hR, recvPhaseCursor, hf0] at hAtR
        exact progress_step_recv inv s d (step_segment_of_ready hAtR) (hOtherS_updR _) (hOtherR_updR _)
          ⟨.stOut k0 f0 true, ⟨hk0, hf0⟩,
           by simp [recvPhaseCursor, ringLaunch, ringProgram, recvGroup, s.isLt, d.isLt, ringRecvNext, hf0, Next.cursor],
           by simp [hR, RecvPhase.remSteps]⟩
      · simp [hR, recvPhaseCursor, hf0] at hAtR
        refine progress_step_recv inv s d
          (step_fire_store_symm rfl inv.pendingEmpty inv.noInit
            (S.outAddr_space d.val (S.startVal s d + k0) ⟨f0, hf0⟩) hAtR)
          (hOtherS_updR _) (hOtherR_updR _) ?_
        by_cases hfNext : f0 + 1 < S.numFields
        · exact ⟨.ldField k0 (f0 + 1) false, ⟨hk0, hfNext⟩, by simp [recvPhaseCursor, hfNext],
            by simp [hR, RecvPhase.remSteps]; omega⟩
        · exact ⟨.stHead k0 false, hk0, by simp [recvPhaseCursor, hfNext],
            by simp [hR, RecvPhase.remSteps]; omega⟩
    | stHead k0 w =>
      rw [hR] at hValR
      cases w
      · simp [hR, recvPhaseCursor] at hAtR
        exact progress_step_recv inv s d (step_segment_of_ready hAtR) (hOtherS_updR _) (hOtherR_updR _)
          ⟨.stHead k0 true, hValR,
           by simp [recvPhaseCursor, ringLaunch, ringProgram, recvGroup, s.isLt, d.isLt, ringRecvNext, repairedRingVariant, sysRel, Next.cursor],
           by simp [hR, RecvPhase.remSteps]⟩
      · simp [hR, recvPhaseCursor] at hAtR
        refine progress_step_recv inv s d
          (step_fire_store_symm rfl inv.pendingEmpty inv.noInit (r := d.val) rfl hAtR)
          (hOtherS_updR _) (hOtherR_updR _) ?_
        by_cases hkNext : k0 + 1 < S.routeLen s d
        · refine ⟨.waitTail (k0 + 1) false, hkNext, by simp [recvPhaseCursor, hkNext], ?_⟩
          simp only [hR, RecvPhase.remSteps]
          have hMul : (S.routeLen s d - 1 - (k0 + 1)) * (4 * S.numFields + 4) + (4 * S.numFields + 4) =
              (S.routeLen s d - 1 - k0) * (4 * S.numFields + 4) := by
            have : S.routeLen s d - 1 - (k0 + 1) + 1 = S.routeLen s d - 1 - k0 := by omega
            rw [← Nat.succ_mul]; simpa [Nat.succ_eq_add_one, this]
          omega
        · exact ⟨.done false, trivial, by simp [recvPhaseCursor, hkNext],
            by simp [hR, RecvPhase.remSteps]⟩
    | done w =>
      cases w
      · simp [hR, recvPhaseCursor] at hAtR
        exact progress_step_recv inv s d (step_segment_of_ready hAtR) (hOtherS_updR _) (hOtherR_updR _)
          ⟨.done true, trivial,
           by simp [recvPhaseCursor, ringLaunch, ringProgram, recvGroup, s.isLt, d.isLt, ringRecvNext, Next.cursor],
           by simp [hR, RecvPhase.remSteps]⟩
      · simp [hR, RecvPhase.remSteps] at hRPos
  -- Now inspect sender phase of route `(s, d)`
  have hAtS := inv.pcS s d
  have hValS := inv.validS s d
  cases hS : inv.sPh s d with
  | startOff w =>
    cases w
    · simp [hS, senderPhaseCursor] at hAtS
      exact progress_step_sender inv s d (step_segment_of_ready hAtS) (hOtherS_updS _) (hOtherR_updS _)
        ⟨.startOff true, trivial,
         by simp [senderPhaseCursor, ringLaunch, ringProgram, senderGroup, s.isLt, d.isLt, ringSenderNext, Next.cursor],
         by simp [hS, SenderPhase.remSteps]⟩
    · simp [hS, senderPhaseCursor] at hAtS
      exact progress_step_sender inv s d
        (step_fire_store_symm rfl inv.pendingEmpty inv.noInit (r := d.val) rfl hAtS)
        (hOtherS_updS _) (hOtherR_updS _)
        ⟨.endOff false, trivial, by simp [senderPhaseCursor], by simp [hS, SenderPhase.remSteps]⟩
  | endOff w =>
    cases w
    · simp [hS, senderPhaseCursor] at hAtS
      exact progress_step_sender inv s d (step_segment_of_ready hAtS) (hOtherS_updS _) (hOtherR_updS _)
        ⟨.endOff true, trivial,
         by simp [senderPhaseCursor, ringLaunch, ringProgram, senderGroup, s.isLt, d.isLt, ringSenderNext, Next.cursor],
         by simp [hS, SenderPhase.remSteps]⟩
    · simp [hS, senderPhaseCursor] at hAtS
      refine progress_step_sender inv s d
        (step_fire_store_symm rfl inv.pendingEmpty inv.noInit (r := d.val) rfl hAtS)
        (hOtherS_updS _) (hOtherR_updS _) ?_
      by_cases hlen : 0 < S.routeLen s d
      · have hER := enterRoundPhase_props S s d hlen
        exact ⟨enterRoundPhase S 0, hER.1, by simp [hlen, hER.2.1],
          by rw [hS]; exact remSteps_enterRound_lt_endOff S s d hlen⟩
      · exact ⟨.done false, trivial, by simp [hlen, senderPhaseCursor],
          by simp [hS, SenderPhase.remSteps]⟩
  | waitHead k0 w =>
    rw [hS] at hValS; rcases hValS with ⟨hk0, hcap0⟩
    cases w
    · simp [hS, senderPhaseCursor] at hAtS
      exact progress_step_sender inv s d (step_segment_of_ready hAtS) (hOtherS_updS _) (hOtherR_updS _)
        ⟨.waitHead k0 true, ⟨hk0, hcap0⟩,
         by simp [senderPhaseCursor, ringLaunch, ringProgram, senderGroup, s.isLt, d.isLt, ringSenderNext, Next.cursor],
         by simp [hS, SenderPhase.remSteps]⟩
    · simp [hS, senderPhaseCursor] at hAtS
      by_cases hH : k0 + 1 - S.ringCap ≤ (inv.rPh s d).headCount (S.routeLen s d)
      · have hm := inv.memHead s d
        refine progress_step_sender inv s d
          (step_fire_wait_symm rfl inv.pendingEmpty inv.noInit (r := d.val) rfl hAtS
            (by rw [hm]; rfl) hH)
          (hOtherS_updS _) (hOtherR_updS _) ?_
        by_cases hnf : 0 < S.numFields
        · exact ⟨.writeField k0 0 false, ⟨hk0, hnf⟩, by simp [senderPhaseCursor, hnf],
            by simp [hS, SenderPhase.remSteps]; omega⟩
        · exact ⟨.writeTail k0 false, hk0, by simp [senderPhaseCursor, hnf],
            by simp [hS, SenderPhase.remSteps]⟩
      · -- Sender is blocked on `head`, so `headCount < k0 + 1 - ringCap ≤ k0 = tailCount`!
        -- Therefore receiver is NOT done and its `tail` wait is satisfied!
        have hHeadLt : (inv.rPh s d).headCount (S.routeLen s d) < k0 := by have := S.hCap; omega
        have hRPos : 0 < (inv.rPh s d).remSteps (S.routeLen s d) S.numFields := by
          have hVR := inv.validR s d
          cases hR' : inv.rPh s d with
          | done w' =>
            cases w'
            · simp [RecvPhase.remSteps]
            · rw [hR'] at hHeadLt; simp [RecvPhase.headCount] at hHeadLt; omega
          | stOut k' f' w' =>
            rw [hR'] at hVR; simp only [RecvPhase.Valid] at hVR
            cases w' <;> simp [RecvPhase.remSteps] <;> omega
          | waitStart w' | ldStart w' | waitEnd w' | ldEnd w'
          | waitTail _ w' | ldField _ _ w' | stHead _ w' =>
            cases w' <;> simp [RecvPhase.remSteps]
        exact stepRecv (by rw [hS]; rfl) (by rw [hS]; rfl)
          (Or.inl (by rw [hS]; simpa [SenderPhase.tailCount] using hHeadLt)) hRPos
  | writeField k0 f0 w =>
    rw [hS] at hValS; rcases hValS with ⟨hk0, hf0⟩
    cases w
    · simp [hS, senderPhaseCursor] at hAtS
      exact progress_step_sender inv s d (step_segment_of_ready hAtS) (hOtherS_updS _) (hOtherR_updS _)
        ⟨.writeField k0 f0 true, ⟨hk0, hf0⟩,
         by simp [senderPhaseCursor, ringLaunch, ringProgram, senderGroup, s.isLt, d.isLt, ringSenderNext, hf0, Next.cursor],
         by simp [hS, SenderPhase.remSteps]⟩
    · simp [hS, senderPhaseCursor, hf0] at hAtS
      refine progress_step_sender inv s d
        (step_fire_store_symm rfl inv.pendingEmpty inv.noInit
          (S.slotAddr_space s.val d.val (k0 % S.ringCap) ⟨f0, hf0⟩) hAtS)
        (hOtherS_updS _) (hOtherR_updS _) ?_
      by_cases hfNext : f0 + 1 < S.numFields
      · exact ⟨.writeField k0 (f0 + 1) false, ⟨hk0, hfNext⟩, by simp [senderPhaseCursor, hfNext],
          by simp [hS, SenderPhase.remSteps]; omega⟩
      · exact ⟨.writeTail k0 false, hk0, by simp [senderPhaseCursor, hfNext],
          by simp [hS, SenderPhase.remSteps]; omega⟩
  | writeTail k0 w =>
    rw [hS] at hValS
    cases w
    · simp [hS, senderPhaseCursor] at hAtS
      exact progress_step_sender inv s d (step_segment_of_ready hAtS) (hOtherS_updS _) (hOtherR_updS _)
        ⟨.writeTail k0 true, hValS,
         by simp [senderPhaseCursor, ringLaunch, ringProgram, senderGroup, s.isLt, d.isLt, ringSenderNext, repairedRingVariant, Next.cursor],
         by simp [hS, SenderPhase.remSteps]⟩
    · simp [hS, senderPhaseCursor] at hAtS
      refine progress_step_sender inv s d
        (step_fire_store_symm rfl inv.pendingEmpty inv.noInit (r := d.val) rfl hAtS)
        (hOtherS_updS _) (hOtherR_updS _) ?_
      by_cases hkNext : k0 + 1 < S.routeLen s d
      · have hER := enterRoundPhase_props S s d hkNext
        exact ⟨enterRoundPhase S (k0 + 1), hER.1, by simp [hkNext, hER.2.1],
          by rw [hS]; exact remSteps_enterRound_lt_writeTail S s d hkNext⟩
      · exact ⟨.done false, trivial, by simp [hkNext, senderPhaseCursor],
          by simp [hS, SenderPhase.remSteps]⟩
  | done w =>
    cases w
    · simp [hS, senderPhaseCursor] at hAtS
      exact progress_step_sender inv s d (step_segment_of_ready hAtS) (hOtherS_updS _) (hOtherR_updS _)
        ⟨.done true, trivial,
         by simp [senderPhaseCursor, ringLaunch, ringProgram, senderGroup, s.isLt, d.isLt, ringSenderNext, Next.cursor],
         by simp [hS, SenderPhase.remSteps]⟩
    · rw [hS] at hWork; simp [SenderPhase.remSteps] at hWork
      exact stepRecv (by rw [hS]; rfl) (by rw [hS]; rfl)
        (Or.inr (by rw [hS]; rfl)) hWork

private theorem complete_of_remWork_zero {S : RingSchema} {σ₀ : DistState} {c : Config RingPC}
    (inv : RingInv S σ₀ c) (hZero : remWork inv = 0) : Complete c := by
  have hEach : ∀ s d : Fin S.numRanks,
      (inv.sPh s d).remSteps (S.routeLen s d) S.numFields = 0 ∧
      (inv.rPh s d).remSteps (S.routeLen s d) S.numFields = 0 := by
    intro s d
    unfold remWork at hZero
    have hs := Finset.sum_eq_zero_iff.mp hZero s (Finset.mem_univ s)
    have hd := Finset.sum_eq_zero_iff.mp hs d (Finset.mem_univ d)
    omega
  refine ⟨fun a => ?_, fun o ho => by rw [inv.pendingEmpty] at ho; cases ho⟩
  by_cases hS : ∃ s d : Fin S.numRanks, a = senderGroup s.val d.val
  · rcases hS with ⟨s, d, rfl⟩
    have h0 := (hEach s d).1
    rw [inv.pcS s d]
    cases hPh : inv.sPh s d with
    | done w =>
      cases w
      · simp [hPh, SenderPhase.remSteps] at h0
      · rfl
    | startOff w | endOff w | waitHead _ w | writeField _ _ w | writeTail _ w =>
      cases w <;> simp [hPh, SenderPhase.remSteps] at h0
  · by_cases hR : ∃ d s : Fin S.numRanks, a = recvGroup d.val s.val
    · rcases hR with ⟨d, s, rfl⟩
      have h0 := (hEach s d).2
      rw [inv.pcR s d]
      have hVR := inv.validR s d
      cases hPh : inv.rPh s d with
      | done w =>
        cases w
        · simp [hPh, RecvPhase.remSteps] at h0
        · rfl
      | stOut k' f' w =>
        rw [hPh] at hVR; simp only [RecvPhase.Valid] at hVR
        cases w <;> simp [hPh, RecvPhase.remSteps] at h0 <;> omega
      | waitStart w | ldStart w | waitEnd w | ldEnd w
      | waitTail _ w | ldField _ _ w | stHead _ w =>
        cases w <;> simp [hPh, RecvPhase.remSteps] at h0
    · exact inv.pcOther a (fun s d h => hS ⟨s, d, h⟩) (fun d s h => hR ⟨d, s, h⟩)

private theorem run_trans {P : Type} {l : Launch P} {s t u : Config P} {cs ds : Schedule}
    (r1 : Run l s cs t) (r2 : Run l t ds u) : Run l s (cs ++ ds) u := by
  induction r1 with
  | nil => exact r2
  | cons st _ ih => exact .cons st (ih r2)

/-- **Unconditional `CanCompleteFromEveryPrefix`** for `ringLaunch S repairedRingVariant`. -/
theorem ringLaunch_canComplete (S : RingSchema) (σ₀ : DistState)
    (hZero : RingChannelZero S.numRanks σ₀) :
    CanCompleteFromEveryPrefix (ringLaunch S repairedRingVariant) σ₀ := by
  suffices hAux : ∀ n (sched : Schedule) (c : Config RingPC)
      (hRun : Run (ringLaunch S repairedRingVariant)
        ((ringLaunch S repairedRingVariant).initial σ₀) sched c)
      (inv : RingInv S σ₀ c), remWork inv ≤ n →
      ∃ rest g, Run (ringLaunch S repairedRingVariant) c rest g ∧ Complete g by
    intro sched c hRun
    obtain ⟨inv⟩ := ringInv_run hZero hRun
    exact hAux (remWork inv) sched c hRun inv (Nat.le_refl _)
  intro n
  induction n with
  | zero =>
    intro _ c _ inv hle
    exact ⟨[], c, .nil c, complete_of_remWork_zero inv (Nat.eq_zero_of_le_zero hle)⟩
  | succ k ih =>
    intro sched c hRun inv hle
    by_cases h0 : remWork inv = 0
    · exact ⟨[], c, .nil c, complete_of_remWork_zero inv h0⟩
    · obtain ⟨ch, c', st, inv', hlt⟩ := progress_step inv (by omega)
      have hRun' : Run (ringLaunch S repairedRingVariant)
          ((ringLaunch S repairedRingVariant).initial σ₀) (sched ++ [ch]) c' :=
        run_trans hRun (.cons st (.nil c'))
      obtain ⟨rest, g, hRest, hComp⟩ := ih (sched ++ [ch]) c' hRun' inv' (by omega)
      exact ⟨ch :: rest, g, .cons st hRest, hComp⟩

/-- **Unconditional `Completes`** for `ringLaunch S repairedRingVariant`. -/
theorem ringLaunch_completes (S : RingSchema) (σ₀ : DistState)
    (hZero : RingChannelZero S.numRanks σ₀) :
    Completes (ringLaunch S repairedRingVariant) σ₀ := by
  obtain ⟨sched, f, hRun, hComp⟩ := ringLaunch_canComplete S σ₀ hZero [] _ (.nil _)
  exact ⟨sched, f, hRun, hComp, ringLaunch_drf S σ₀ hZero sched f hRun⟩

/-- Exact postcondition of every complete run of `ringLaunch S repairedRingVariant`:
1. Every routed output cell `(s, d, k, f)` holds `S.itemVal s d k f`,
2. Every channel `tail` and `head` equals `S.routeLen s d`,
3. **Frame:** every address outside channel metadata, ring slots, and routed output cells
   retains its exact initial value in `σ₀`. -/
def RingPost (S : RingSchema) (σ₀ : DistState) (f : Config RingPC) : Prop :=
  (∀ s d : Fin S.numRanks, ∀ k, k < S.routeLen s d → ∀ fld : Fin S.numFields,
    f.mem.cell (S.outAddr d.val (S.startVal s d + k) fld) = S.itemVal s d k fld) ∧
  (∀ s d : Fin S.numRanks,
    f.mem.cell (tailAddr s.val d.val) = .of .nat (S.routeLen s d) ∧
    f.mem.cell (headAddr s.val d.val) = .of .nat (S.routeLen s d)) ∧
  (∀ p, ¬ IsControlAddr p →
    (∀ s d : Fin S.numRanks, ∀ slot (fld : Fin S.numFields), p ≠ S.slotAddr s.val d.val slot fld) →
    (∀ s d : Fin S.numRanks, ∀ r (_ : r < S.routeLen s d) (fld : Fin S.numFields),
      p ≠ S.outAddr d.val (S.startVal s d + r) fld) →
    f.mem.cell p = σ₀.cell p)

theorem ringLaunch_complete_post (S : RingSchema) (σ₀ : DistState)
    (hZero : RingChannelZero S.numRanks σ₀) {sched : Schedule} {f : Config RingPC}
    (hRun : Run (ringLaunch S repairedRingVariant)
      ((ringLaunch S repairedRingVariant).initial σ₀) sched f)
    (hComp : Complete f) :
    RingPost S σ₀ f := by
  obtain ⟨inv⟩ := ringInv_run hZero hRun
  have hSDone : ∀ s d : Fin S.numRanks, inv.sPh s d = .done true := by
    intro s d
    have hpc := hComp.1 (senderGroup s.val d.val)
    rw [inv.pcS s d] at hpc
    exact senderPhaseCursor_inj (inv.validS s d) trivial hpc
  have hRDone : ∀ s d : Fin S.numRanks, inv.rPh s d = .done true := by
    intro s d
    have hpc := hComp.1 (recvGroup d.val s.val)
    rw [inv.pcR s d] at hpc
    exact recvPhaseCursor_inj (inv.validR s d) trivial hpc
  refine ⟨fun s d k hk fld => ?_, fun s d => ⟨?_, ?_⟩, inv.memFrame⟩
  · have := inv.memOut s d fld k
    rw [hRDone s d] at this
    exact this hk
  · have := inv.memTail s d
    rw [hSDone s d] at this
    exact this
  · have := inv.memHead s d
    rw [hRDone s d] at this
    exact this

/-- **Unconditional `ImplementsAll`** for `ringLaunch S repairedRingVariant`. -/
theorem ringLaunch_implementsAll (S : RingSchema) (σ₀ : DistState)
    (hZero : RingChannelZero S.numRanks σ₀) :
    ImplementsAll (ringLaunch S repairedRingVariant) σ₀ (RingPost S σ₀) :=
  ⟨⟨ringLaunch_soundLaunch S repairedRingVariant,
    ringLaunch_drf S σ₀ hZero,
    ringLaunch_noFault S σ₀ hZero⟩,
   fun _ _ hRun hComp => ringLaunch_complete_post S σ₀ hZero hRun hComp⟩

/-! ## 10. Generic Parametric Negative-Control Helpers (Shared by K25 & K26) -/

private def modeNoRelease : Mode → Bool
  | .plain => true
  | .atomic _ o => !o.releases
  | .shmem o => !o.releases

private theorem not_modePairs_of_noRelease {reach : ShmemReach} {p : Addr} {a b : Agent}
    {m m' : Mode} (hm : modeNoRelease m = true) : ¬ Mode.Pairs reach p a b m m' := by
  cases m with
  | plain => cases m' <;> simp [Mode.Pairs]
  | atomic sc o =>
    cases m' <;> simp [Mode.Pairs]
    intro hRel; simp [modeNoRelease, hRel] at hm
  | shmem o =>
    cases m' <;> simp [Mode.Pairs]
    intro hRel; simp [modeNoRelease, hRel] at hm

private def eventNoRelease (e : Event) : Bool :=
  match e.releaseOf? with
  | none => true
  | some (_, m) => modeNoRelease m

/-- Generic `¬ HB` helper: if agent `a` never emits a releasing event in `h`, no `HB` chain
starting at an occurrence of `a` can ever reach a different agent `b ≠ a`. -/
theorem no_hb_out_of_agent {l : Launch RingPC} {h : History} {p : Addr} {a : Agent}
    (hNoRel : ∀ (k : Nat) (x : Occurrence), h[k]? = some x → x.program? = some a →
      (∀ e, x.event? = some e →
        eventNoRelease e.2 = true ∧ e.2.bump? = none ∧ (∀ t, e.2 ≠ .initiate t)) ∧
      (∀ b t st, x ≠ .delivered b t st))
    {i j : Nat} {xi xj : Occurrence}
    (hi : h[i]? = some xi) (hpi : xi.program? = some a)
    (hj : h[j]? = some xj) (hHB : HB l h p i j) :
    xj.program? = some a := by
  induction hHB generalizing xj with
  | single d =>
    rcases d with ⟨x, y, hx, hy, -, hEdge⟩
    rw [hi] at hx; cases hx
    rw [hj] at hy; cases hy
    have hNR := hNoRel i xi hi hpi
    rcases hEdge with ⟨c, hpx, hpy⟩ | hRound | ⟨c, t, hInit, _⟩ |
      ⟨ea, eb, c, m, hEv, _, hRel, _, hSync⟩ | hCount | hBar | hQuiet
    · rw [hpi] at hpx; cases hpx; exact hpy
    · rcases hRound with ⟨c, ca, cb, m, m', mems, k', _, _, _, _, _, _, _, _, hAt, _⟩
      rw [hi] at hAt
      have hBump := (hNR.1 _ hAt).2.1
      simp [Event.bump?] at hBump
    · exact absurd rfl ((hNR.1 _ hInit).2.2 t)
    · have hNoR := (hNR.1 _ hEv).1
      simp [eventNoRelease, hRel] at hNoR
      obtain ⟨_, m1, m2, hr1, _, hPairs⟩ := hSync
      rw [hRel] at hr1; cases hr1
      exact absurd hPairs (not_modePairs_of_noRelease hNoR)
    · rcases hCount with ⟨ca, ev, _, _, _, _, _, _, _, _, hAt, hBump, _⟩
      rw [hi] at hAt
      have := (hNR.1 _ hAt).2.1; rw [hBump] at this; cases this
    · rcases hBar with ⟨ca, t, st, _, _, _, hDel, _⟩
      rw [hi] at hDel; cases hDel; exact absurd rfl (hNR.2 ca t st)
    · rcases hQuiet with ⟨ca, t, st, _, _, _, _, _, hDel, _⟩
      rw [hi] at hDel; cases hDel; exact absurd rfl (hNR.2 ca t st)
  | @tail m k _ d ih =>
    rcases d with ⟨x, y, hx, hy, -, hEdge⟩
    rw [hj] at hy; cases hy
    have hpm : x.program? = some a := ih hx
    have hNR := hNoRel m x hx hpm
    rcases hEdge with ⟨c, hpx, hpy⟩ | hRound | ⟨c, t, hInit, _⟩ |
      ⟨ea, eb, c, m', hEv, _, hRel, _, hSync⟩ | hCount | hBar | hQuiet
    · rw [hpm] at hpx; cases hpx; exact hpy
    · rcases hRound with ⟨c, ca, cb, m1, m2, mems, k', _, _, _, _, _, _, _, _, hAt, _⟩
      rw [hx] at hAt
      have hBump := (hNR.1 _ hAt).2.1
      simp [Event.bump?] at hBump
    · exact absurd rfl ((hNR.1 _ hInit).2.2 t)
    · have hNoR := (hNR.1 _ hEv).1
      simp [eventNoRelease, hRel] at hNoR
      obtain ⟨_, m1, m2, hr1, _, hPairs⟩ := hSync
      rw [hRel] at hr1; cases hr1
      exact absurd hPairs (not_modePairs_of_noRelease hNoR)
    · rcases hCount with ⟨ca, ev, _, _, _, _, _, _, _, _, hAt, hBump, _⟩
      rw [hx] at hAt
      have := (hNR.1 _ hAt).2.1; rw [hBump] at this; cases this
    · rcases hBar with ⟨ca, t, st, _, _, _, hDel, _⟩
      rw [hx] at hDel; cases hDel; exact absurd rfl (hNR.2 ca t st)
    · rcases hQuiet with ⟨ca, t, st, _, _, _, _, _, hDel, _⟩
      rw [hx] at hDel; cases hDel; exact absurd rfl (hNR.2 ca t st)

/-- **Generic negative control (v) — non-symmetric heap (`symmetric := false`):**
for ANY schema with a cross-rank pair `s ≠ d`, `ringLaunch S nonSymmetricRingVariant` hits a
1-step `Fault` when `senderGroup s d` attempts to store to `startOff s d` on peer rank `d`. -/
theorem neg_ring_nonSymmetric_fault (S : RingSchema) (σ₀ : DistState)
    (s d : Fin S.numRanks) (hne : s ≠ d) :
    ∃ sched f,
      Run (ringLaunch S nonSymmetricRingVariant)
        ((ringLaunch S nonSymmetricRingVariant).initial σ₀) sched f ∧
      Fault (ringLaunch S nonSymmetricRingVariant) f := by
  let l := ringLaunch S nonSymmetricRingVariant
  let a := senderGroup s.val d.val
  have hAt0 : (l.initial σ₀).pc a = some (.ready .sStartOff) := by
    simp [l, Launch.initial, ringLaunch, a, senderGroup, s.isLt, d.isLt]
  have hStep1 := step_segment_of_ready (S := S) (v := nonSymmetricRingVariant) hAt0
  refine ⟨[.agent a], _, .cons hStep1 (.nil _),
    Or.inl ⟨a, .waiting (stNat a (startOff s.val d.val) sysRlx (encodeOffset (S.startVal s d))) [] (fun _ => .sEndOff), ?_, ?_, ?_⟩⟩
  · simp [l, ringLaunch, ringProgram, a, senderGroup, s.isLt, d.isLt, ringSenderNext, Next.cursor]
  · rintro ⟨next, hst⟩
    cases hst with
    | segment hAt' _ _ _ _ =>
      simp [l, ringLaunch, ringProgram, a, senderGroup, s.isLt, d.isLt, ringSenderNext, Next.cursor] at hAt'
    | fire hAt' _ hFG =>
      simp [l, ringLaunch, ringProgram, a, senderGroup, s.isLt, d.isLt, ringSenderNext, Next.cursor] at hAt'
      rcases hAt' with ⟨rfl, rfl, _⟩
      cases hFG with
      | cons hAcc _ _ _ _ =>
        have hBad := hAcc .store (startOff s.val d.val) sysRlx (by simp [stNat, Event.accesses])
        simp [AccessibleAt, Accessible, startOff, a, senderGroup, Agent.rankOf, stNat, l, ringLaunch,
          nonSymmetricRingVariant] at hBad
        exact hne (Fin.ext hBad.symm)
  · rintro ⟨_, pre, x, post, mid, vs, hEq, hPre, hAcc, _, _⟩
    cases pre with
    | nil =>
      simp at hEq; rcases hEq with ⟨rfl, _⟩
      have hBad := hAcc .store (startOff s.val d.val) sysRlx (by simp [stNat, Event.accesses])
      simp [AccessibleAt, Accessible, startOff, a, senderGroup, Agent.rankOf, stNat, l, ringLaunch,
        nonSymmetricRingVariant] at hBad
      exact hne (Fin.ext hBad.symm)
    | cons _ _ => simp at hEq

/-- **Generic negative control (iv) — unmodified `scope="gpu"` offset load (A7):**
for ANY schema with a cross-rank pair `s ≠ d`, `ringLaunch S unmodifiedOffsetLdRingVariant`
exhibits a concrete cross-rank `DataRace` (`¬ DRF`) on `startOff s d` in 6 steps! -/
theorem neg_ring_unmodifiedOffsetLd_not_drf (S : RingSchema) (σ₀ : DistState)
    (hZero : RingChannelZero S.numRanks σ₀) (s d : Fin S.numRanks) (hne : s ≠ d) :
    ¬ DRF (ringLaunch S unmodifiedOffsetLdRingVariant) σ₀ := by
  intro hDRF
  let l := ringLaunch S unmodifiedOffsetLdRingVariant
  let sA := senderGroup s.val d.val
  let rA := recvGroup d.val s.val
  let c0 := l.initial σ₀
  have hAtS0 : c0.pc sA = some (.ready .sStartOff) := by
    simp [c0, l, Launch.initial, ringLaunch, sA, senderGroup, s.isLt, d.isLt]
  have h1 := step_segment_of_ready (S := S) (v := unmodifiedOffsetLdRingVariant) hAtS0
  let c1 : Config RingPC := { c0 with
    history := c0.history ++ [.segment sA ∅ ∅]
    pc := Function.update c0.pc sA (((ringLaunch S unmodifiedOffsetLdRingVariant).program sA).next .sStartOff c0.mem).cursor }
  -- Step 2: sender fires `stNat sA (startOff s d) sysRlx (encodeOffset (S.startVal s d))`
  have hAtS1 : c1.pc sA = some (.waiting (stNat sA (startOff s.val d.val) sysRlx (encodeOffset (S.startVal s d))) [] (fun _ => .sEndOff)) := by
    simp [c1, ringLaunch, ringProgram, sA, senderGroup, s.isLt, d.isLt, ringSenderNext, Next.cursor]
  have h2 := step_fire_store_symm (S := S) (v := unmodifiedOffsetLdRingVariant) rfl (c := c1) rfl
    (fun x hx => by simp [c1, c0, l, Launch.initial] at hx; subst hx; intro _ _ h; cases h)
    (r := d.val) rfl hAtS1
  let c2 : Config RingPC := {
    mem := c1.mem.putCell (startOff s.val d.val) (.of .nat (encodeOffset (S.startVal s d)))
    history := c1.history ++ [.issued sA (stNat sA (startOff s.val d.val) sysRlx (encodeOffset (S.startVal s d)))]
    pending := c1.pending
    pc := Function.update c1.pc sA (some (.ready .sEndOff)) }
  -- Step 3: receiver segments `.rWaitStart`
  have hAtR0 : c2.pc rA = some (.ready .rWaitStart) := by
    dsimp only [c2, c1]
    rw [Function.update_of_ne (senderGroup_ne_recvGroup _ _ _ _).symm,
        Function.update_of_ne (senderGroup_ne_recvGroup _ _ _ _).symm]
    simp [c0, l, Launch.initial, ringLaunch, unmodifiedOffsetLdRingVariant, rA, recvGroup, s.isLt, d.isLt]
  have h3 := step_segment_of_ready (S := S) (v := unmodifiedOffsetLdRingVariant) hAtR0
  let c3 : Config RingPC := { c2 with
    history := c2.history ++ [.segment rA ∅ ∅]
    pc := Function.update c2.pc rA (((ringLaunch S unmodifiedOffsetLdRingVariant).program rA).next .rWaitStart c2.mem).cursor }
  -- Step 4: receiver fires `waitNeZero rA (startOff s d)` (passes since sender wrote `encodeOffset ≥ 1`!)
  have hAtR1 : c3.pc rA = some (.waiting (waitNeZero rA (startOff s.val d.val)) [] (fun _ => .rLdStart)) := by
    simp [c3, ringLaunch, ringProgram, rA, recvGroup, s.isLt, d.isLt, ringRecvNext, Next.cursor]
  have h4 := step_fire_wait_symm (S := S) (v := unmodifiedOffsetLdRingVariant) rfl (c := c3) rfl
    (fun x hx => by
      simp [c3, c2, c1, c0, l, Launch.initial] at hx
      rcases hx with rfl | rfl | rfl <;> intro _ _ h <;> simp [Occurrence.event?, stNat] at h)
    (r := d.val) rfl hAtR1
    (old := encodeOffset (S.startVal s d))
    (by simp [c3, c2, Machine.count?, DistState.cell_putCell])
    (by simp [Cmp.holds, encodeOffset])
  let c4 : Config RingPC := {
    mem := c3.mem
    history := c3.history ++ [.issued rA (waitNeZero rA (startOff s.val d.val))]
    pending := c3.pending
    pc := Function.update c3.pc rA (some (.ready .rLdStart)) }
  -- Step 5: receiver segments `.rLdStart`
  have hAtR2 : c4.pc rA = some (.ready .rLdStart) := by simp [c4]
  have h5 := step_segment_of_ready (S := S) (v := unmodifiedOffsetLdRingVariant) hAtR2
  let c5 : Config RingPC := { c4 with
    history := c4.history ++ [.segment rA ∅ ∅]
    pc := Function.update c4.pc rA (((ringLaunch S unmodifiedOffsetLdRingVariant).program rA).next .rLdStart c4.mem).cursor }
  -- Step 6: receiver fires `ldCell rA (startOff s d) (.atomic .gpu .relaxed)`
  have hAtR3 : c5.pc rA = some (.waiting (ldCell rA (startOff s.val d.val) (.atomic .gpu .relaxed)) []
      (fun vs => .rWaitEnd (decodeOffset (readNatD (vs[0]?.join))))) := by
    simp [c5, ringLaunch, ringProgram, rA, recvGroup, s.isLt, d.isLt, ringRecvNext,
      unmodifiedOffsetLdRingVariant, Next.cursor]
  have h6 := step_fire_load_symm (S := S) (v := unmodifiedOffsetLdRingVariant) rfl (c := c5) rfl
    (fun x hx => by
      simp [c5, c4, c3, c2, c1, c0, l, Launch.initial] at hx
      rcases hx with rfl | rfl | rfl | rfl | rfl <;> intro _ _ h <;> simp [Occurrence.event?, stNat, waitNeZero] at h)
    (r := d.val) rfl hAtR3
  let hRun : Run l (l.initial σ₀) _ _ :=
    .cons h1 (.cons h2 (.cons h3 (.cons h4 (.cons h5 (.cons h6 (.nil _))))))
  apply hDRF _ _ hRun
  -- History indices: 0 = seg sA, 1 = stNat sA (startOff), 2 = seg rA, 3 = waitNe rA, 4 = seg rA, 5 = ldCell rA (gpu)
  refine ⟨1, 5,
    .issued sA (stNat sA (startOff s.val d.val) sysRlx (encodeOffset (S.startVal s d))),
    .issued rA (ldCell rA (startOff s.val d.val) (.atomic .gpu .relaxed)),
    startOff s.val d.val, .store, .load, sysRlx, .atomic .gpu .relaxed,
    by omega, by simp [c5, c4, c3, c2, c1, c0, l, Launch.initial], by simp [c5, c4, c3, c2, c1, c0, l, Launch.initial],
    by simp [Occurrence.access, stNat, Event.accesses],
    by simp [Occurrence.access, ldCell, Event.accesses],
    Or.inl rfl, ?_, ?_⟩
  · simp [Occurrence.owner, stNat, ldCell, sA, rA, senderGroup, recvGroup, Mode.AtomicFor,
      Scope.covers, Agent.rankOf, sysRlx]
    exact fun h => hne (Fin.ext h)
  · intro hHB
    have hProg := no_hb_out_of_agent (a := sA)
      (xi := .issued sA (stNat sA (startOff s.val d.val) sysRlx (encodeOffset (S.startVal s d))))
      (xj := .issued rA (ldCell rA (startOff s.val d.val) (.atomic .gpu .relaxed)))
      (hNoRel := fun k x hk hp => by
        simp [c5, c4, c3, c2, c1, c0, l, Launch.initial] at hk
        match k with
        | 0 => simp at hk; subst hk; exact ⟨fun _ he => (by cases he), fun _ _ _ h => (by cases h)⟩
        | 1 =>
          simp at hk; subst hk
          refine ⟨fun e he => ?_, fun _ _ _ h => (by cases h)⟩
          simp [Occurrence.event?, stNat] at he; subst he
          simp [eventNoRelease, Event.releaseOf?, modeNoRelease, sysRlx, Event.bump?, stNat,
            AccessKind.writes, MemOrder.releases]
        | 2 => simp at hk; subst hk; simp [Occurrence.program?] at hp; exact absurd hp.symm (senderGroup_ne_recvGroup _ _ _ _)
        | 3 => simp at hk; subst hk; simp [Occurrence.program?] at hp; exact absurd hp.symm (senderGroup_ne_recvGroup _ _ _ _)
        | 4 => simp at hk; subst hk; simp [Occurrence.program?] at hp; exact absurd hp.symm (senderGroup_ne_recvGroup _ _ _ _)
        | 5 => simp at hk; subst hk; simp [Occurrence.program?] at hp; exact absurd hp.symm (senderGroup_ne_recvGroup _ _ _ _)
        | _ + 6 => simp at hk)
      (hi := by simp [c5, c4, c3, c2, c1, c0, l, Launch.initial]) (hpi := rfl)
      (hj := by simp [c5, c4, c3, c2, c1, c0, l, Launch.initial]) hHB
    simp [Occurrence.program?] at hProg
    exact senderGroup_ne_recvGroup s.val d.val d.val s.val hProg.symm

/-- **Generic negative control (vi) — missing tail leader (`tailLeader := false`):**
for ANY schema with a route `(s, d)` having `0 < S.routeLen s d`, `ringLaunch S missingTailLeaderRingVariant`
can never complete (`¬ Completes`): the sender finishes without publishing `channel_tail_idx`,
leaving `recvGroup d s` permanently blocked at `waitGe (tailAddr s d) 1`. -/
theorem neg_ring_missingTailLeader_not_completes (S : RingSchema) (σ₀ : DistState)
    (hZero : RingChannelZero S.numRanks σ₀) (s₀ d₀ : Fin S.numRanks) (hPos : 0 < S.routeLen s₀ d₀) :
    ¬ Completes (ringLaunch S missingTailLeaderRingVariant) σ₀ := by
  rintro ⟨sched, final, hRun, hComp, _⟩
  let l := ringLaunch S missingTailLeaderRingVariant
  -- Invariant on every reachable config of `missingTailLeaderRingVariant`:
  -- `tailAddr s₀ d₀` stays `0`, and `recvGroup d₀ s₀` never passes `.rWaitTail (S.startVal s₀ d₀) (S.routeLen s₀ d₀) 0`!
  let BadInv (c : Config RingPC) : Prop :=
    c.mem.cell (tailAddr s₀.val d₀.val) = .of .nat 0 ∧
    (c.mem.cell (startOff s₀.val d₀.val) = .of .nat 0 ∨
     c.mem.cell (startOff s₀.val d₀.val) = .of .nat (encodeOffset (S.startVal s₀ d₀))) ∧
    (c.mem.cell (endOff s₀.val d₀.val) = .of .nat 0 ∨
     c.mem.cell (endOff s₀.val d₀.val) = .of .nat (encodeOffset (S.endVal s₀ d₀))) ∧
    (c.pc (recvGroup d₀.val s₀.val) = some (.ready .rWaitStart) ∨
     c.pc (recvGroup d₀.val s₀.val) = some (.waiting (waitNeZero (recvGroup d₀.val s₀.val) (startOff s₀.val d₀.val)) [] (fun _ => .rLdStart)) ∨
     c.pc (recvGroup d₀.val s₀.val) = some (.ready .rLdStart) ∨
     c.pc (recvGroup d₀.val s₀.val) = some (.waiting (ldCell (recvGroup d₀.val s₀.val) (startOff s₀.val d₀.val) sysRlx) [] (fun vs => .rWaitEnd (decodeOffset (readNatD (vs[0]?.join))))) ∨
     c.pc (recvGroup d₀.val s₀.val) = some (.ready (.rWaitEnd (S.startVal s₀ d₀))) ∨
     c.pc (recvGroup d₀.val s₀.val) = some (.waiting (waitNeZero (recvGroup d₀.val s₀.val) (endOff s₀.val d₀.val)) [] (fun _ => .rLdEnd (S.startVal s₀ d₀))) ∨
     c.pc (recvGroup d₀.val s₀.val) = some (.ready (.rLdEnd (S.startVal s₀ d₀))) ∨
     c.pc (recvGroup d₀.val s₀.val) = some (.waiting (ldCell (recvGroup d₀.val s₀.val) (endOff s₀.val d₀.val) sysRlx) [] (fun vs => let endV := decodeOffset (readNatD (vs[0]?.join)); let rem := endV - S.startVal s₀ d₀; if 0 < rem then .rWaitTail (S.startVal s₀ d₀) rem 0 else .done)) ∨
     c.pc (recvGroup d₀.val s₀.val) = some (.ready (.rWaitTail (S.startVal s₀ d₀) (S.routeLen s₀ d₀) 0)) ∨
     c.pc (recvGroup d₀.val s₀.val) = some (.waiting (waitGe (recvGroup d₀.val s₀.val) (tailAddr s₀.val d₀.val) 1) [] (fun _ => if 0 < S.numFields then .rLdField (S.startVal s₀ d₀) (S.routeLen s₀ d₀) 0 0 else .rStHead (S.startVal s₀ d₀) (S.routeLen s₀ d₀) 0))) ∧
    (c.pc (recvGroup d₀.val s₀.val) = some (.ready .rLdStart) ∨
     c.pc (recvGroup d₀.val s₀.val) = some (.waiting (ldCell (recvGroup d₀.val s₀.val) (startOff s₀.val d₀.val) sysRlx) [] (fun vs => .rWaitEnd (decodeOffset (readNatD (vs[0]?.join))))) →
     c.mem.cell (startOff s₀.val d₀.val) = .of .nat (encodeOffset (S.startVal s₀ d₀))) ∧
    (c.pc (recvGroup d₀.val s₀.val) = some (.ready (.rLdEnd (S.startVal s₀ d₀))) ∨
     c.pc (recvGroup d₀.val s₀.val) = some (.waiting (ldCell (recvGroup d₀.val s₀.val) (endOff s₀.val d₀.val) sysRlx) [] (fun vs => let endV := decodeOffset (readNatD (vs[0]?.join)); let rem := endV - S.startVal s₀ d₀; if 0 < rem then .rWaitTail (S.startVal s₀ d₀) rem 0 else .done)) →
     c.mem.cell (endOff s₀.val d₀.val) = .of .nat (encodeOffset (S.endVal s₀ d₀))) ∧
    c.pending = [] ∧
    (∀ a h t k, c.pc a = some (.waiting h t k) →
      t = [] ∧
      ((∃ p m, h.event = .access .load p m) ∨
       (∃ p m v, h.event = .access .store p m ∧ h.data = .store v ∧
         p ≠ tailAddr s₀.val d₀.val ∧
         (p = startOff s₀.val d₀.val → v = .of .nat (encodeOffset (S.startVal s₀ d₀))) ∧
         (p = endOff s₀.val d₀.val → v = .of .nat (encodeOffset (S.endVal s₀ d₀)))) ∨
       (∃ ctr cmp n m, h.event = .wait ctr cmp n m)))
  have hInit : BadInv (l.initial σ₀) := by
    refine ⟨hZero.tailZero s₀ d₀, Or.inl (hZero.startOffZero s₀ d₀), Or.inl (hZero.endOffZero s₀ d₀),
      Or.inl ?_, fun h => ?_, fun h => ?_, rfl, ?_⟩
    · simp [l, Launch.initial, ringLaunch, missingTailLeaderRingVariant, recvGroup, s₀.isLt, d₀.isLt]
    · simp [l, Launch.initial, ringLaunch, missingTailLeaderRingVariant, recvGroup, s₀.isLt, d₀.isLt] at h
    · simp [l, Launch.initial, ringLaunch, missingTailLeaderRingVariant, recvGroup, s₀.isLt, d₀.isLt] at h
    · intro a h t k hp
      simp [l, Launch.initial, ringLaunch] at hp
  have hStep : ∀ {u w : Config RingPC} {ch : Choice}, BadInv u → step l u ch w → BadInv w := by
    intro u w ch ⟨hTail, hStM, hEnM, hRPc, hStR, hEnR, hPend, hWait⟩ hst
    cases hst with
    | @segment a pc seg mem hAt hCode _ _ hRun' =>
      subst hCode
      have hMemEq : mem = u.mem := by simp [l, ringLaunch, ringProgram] at hRun'; exact hRun'.symm
      subst hMemEq
      have hWait' : ∀ b h t k, Function.update u.pc a ((l.program a).next pc u.mem).cursor b = some (.waiting h t k) →
          t = [] ∧
          ((∃ p m, h.event = .access .load p m) ∨
           (∃ p m v, h.event = .access .store p m ∧ h.data = .store v ∧
             p ≠ tailAddr s₀.val d₀.val ∧
             (p = startOff s₀.val d₀.val → v = .of .nat (encodeOffset (S.startVal s₀ d₀))) ∧
             (p = endOff s₀.val d₀.val → v = .of .nat (encodeOffset (S.endVal s₀ d₀)))) ∨
           (∃ ctr cmp n m, h.event = .wait ctr cmp n m)) := by
        intro b h t k hp
        by_cases hb : b = a
        · subst hb; simp only [Function.update_self] at hp
          cases hn : (l.program b).next pc u.mem with
          | finish => simp [hn, Next.cursor] at hp
          | emitGroup h' t' k' =>
            simp [hn, Next.cursor] at hp; rcases hp with ⟨rfl, rfl, _⟩
            dsimp [l, ringLaunch, ringProgram] at hn
            cases b with
            | rank _ | cta _ | thread _ _ _ => simp at hn
            | group ct g =>
              rcases ct with ⟨r, pid⟩
              cases pid with
              | nil => simp at hn
              | cons x xs =>
                cases xs with
                | cons _ _ => simp at hn
                | nil =>
                  cases x with
                  | zero =>
                    by_cases hr : r < S.numRanks
                    · by_cases hg : g < S.numRanks
                      · simp only [hr, hg, ↓reduceDIte] at hn
                        cases pc <;> simp [ringSenderNext, missingTailLeaderRingVariant] at hn
                        · rcases hn with ⟨rfl, rfl, _⟩
                          refine ⟨rfl, Or.inr (Or.inl ⟨_, _, _, rfl, rfl, by simp [startOff, tailAddr], fun heq => ?_, by simp [startOff, endOff]⟩)⟩
                          have ⟨hs, hd'⟩ := startOff_inj heq
                          have hsEq : (⟨r, hr⟩ : Fin S.numRanks) = s₀ := Fin.ext hs
                          have hdEq : (⟨g, hg⟩ : Fin S.numRanks) = d₀ := Fin.ext hd'
                          rw [hsEq, hdEq]
                        · rcases hn with ⟨rfl, rfl, _⟩
                          refine ⟨rfl, Or.inr (Or.inl ⟨_, _, _, rfl, rfl, by simp [endOff, tailAddr], by simp [endOff, startOff], fun heq => ?_⟩)⟩
                          have ⟨hs, hd'⟩ := endOff_inj heq
                          have hsEq : (⟨r, hr⟩ : Fin S.numRanks) = s₀ := Fin.ext hs
                          have hdEq : (⟨g, hg⟩ : Fin S.numRanks) = d₀ := Fin.ext hd'
                          rw [hsEq, hdEq]
                        · rcases hn with ⟨rfl, rfl, _⟩
                          exact ⟨rfl, Or.inr (Or.inr ⟨_, _, _, _, rfl⟩)⟩
                        · split at hn
                          · rcases hn with ⟨rfl, rfl, _⟩
                            exact ⟨rfl, Or.inr (Or.inl ⟨_, _, _, rfl, rfl,
                              fun heq => S.slotAddr_not_control _ _ _ _ (heq ▸ isControlAddr_tailAddr _ _),
                              fun heq => absurd (heq ▸ isControlAddr_startOff _ _) (S.slotAddr_not_control _ _ _ _),
                              fun heq => absurd (heq ▸ isControlAddr_endOff _ _) (S.slotAddr_not_control _ _ _ _)⟩)⟩
                          · cases hn
                      · simp [hr, hg] at hn
                    · simp [hr] at hn
                  | succ x' =>
                    cases x' with
                    | zero =>
                      by_cases hr : r < S.numRanks
                      · by_cases hg : g < S.numRanks
                        · simp only [hr, hg, ↓reduceDIte] at hn
                          cases pc <;> simp [ringRecvNext] at hn
                          · rcases hn with ⟨rfl, rfl, _⟩; exact ⟨rfl, Or.inr (Or.inr ⟨_, _, _, _, rfl⟩)⟩
                          · rcases hn with ⟨rfl, rfl, _⟩; exact ⟨rfl, Or.inl ⟨_, _, rfl⟩⟩
                          · rcases hn with ⟨rfl, rfl, _⟩; exact ⟨rfl, Or.inr (Or.inr ⟨_, _, _, _, rfl⟩)⟩
                          · rcases hn with ⟨rfl, rfl, _⟩; exact ⟨rfl, Or.inl ⟨_, _, rfl⟩⟩
                          · rcases hn with ⟨rfl, rfl, _⟩; exact ⟨rfl, Or.inr (Or.inr ⟨_, _, _, _, rfl⟩)⟩
                          · split at hn
                            · rcases hn with ⟨rfl, rfl, _⟩; exact ⟨rfl, Or.inl ⟨_, _, rfl⟩⟩
                            · cases hn
                          · split at hn
                            · rcases hn with ⟨rfl, rfl, _⟩
                              exact ⟨rfl, Or.inr (Or.inl ⟨_, _, _, rfl, rfl,
                                fun heq => S.outAddr_not_control _ _ _ (heq ▸ isControlAddr_tailAddr _ _),
                                fun heq => absurd (heq ▸ isControlAddr_startOff _ _) (S.outAddr_not_control _ _ _),
                                fun heq => absurd (heq ▸ isControlAddr_endOff _ _) (S.outAddr_not_control _ _ _)⟩)⟩
                            · cases hn
                          · rcases hn with ⟨rfl, rfl, _⟩
                            exact ⟨rfl, Or.inr (Or.inl ⟨_, _, _, rfl, rfl,
                              by simp [headAddr, tailAddr], by simp [headAddr, startOff], by simp [headAddr, endOff]⟩)⟩
                        · simp [hr, hg] at hn
                      · simp [hr] at hn
                    | succ _ => simp at hn
        · simp only [Function.update_of_ne hb] at hp; exact hWait b h t k hp
      by_cases ha : a = recvGroup d₀.val s₀.val
      · subst ha
        rcases hRPc with h0 | h1 | h2 | h3 | h4 | h5 | h6 | h7 | h8 | h9
        · rw [h0] at hAt; cases hAt
          refine ⟨hTail, hStM, hEnM, Or.inr (Or.inl ?_), fun h => ?_, fun h => ?_, hPend, hWait'⟩
          · simp [l, ringLaunch, ringProgram, recvGroup, s₀.isLt, d₀.isLt, ringRecvNext, Next.cursor]
          · simp [l, ringLaunch, ringProgram, recvGroup, s₀.isLt, d₀.isLt, ringRecvNext, Next.cursor, waitNeZero, ldCell] at h
          · simp [l, ringLaunch, ringProgram, recvGroup, s₀.isLt, d₀.isLt, ringRecvNext, Next.cursor, waitNeZero, ldCell] at h
        · rw [h1] at hAt; cases hAt
        · rw [h2] at hAt; cases hAt
          have hSOK := hStR (Or.inl h2)
          refine ⟨hTail, hStM, hEnM, Or.inr (Or.inr (Or.inr (Or.inl ?_))), fun _ => hSOK, fun h => ?_, hPend, hWait'⟩
          · simp [l, ringLaunch, ringProgram, recvGroup, s₀.isLt, d₀.isLt, ringRecvNext, missingTailLeaderRingVariant, sysRlx, Next.cursor]
          · simp [l, ringLaunch, ringProgram, recvGroup, s₀.isLt, d₀.isLt, ringRecvNext, missingTailLeaderRingVariant, sysRlx, Next.cursor, ldCell, startOff, endOff] at h
        · rw [h3] at hAt; cases hAt
        · rw [h4] at hAt; cases hAt
          refine ⟨hTail, hStM, hEnM, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ?_))))), fun h => ?_, fun h => ?_, hPend, hWait'⟩
          · simp [l, ringLaunch, ringProgram, recvGroup, s₀.isLt, d₀.isLt, ringRecvNext, Next.cursor]
          · simp [l, ringLaunch, ringProgram, recvGroup, s₀.isLt, d₀.isLt, ringRecvNext, Next.cursor, waitNeZero, ldCell] at h
          · simp [l, ringLaunch, ringProgram, recvGroup, s₀.isLt, d₀.isLt, ringRecvNext, Next.cursor, waitNeZero, ldCell] at h
        · rw [h5] at hAt; cases hAt
        · rw [h6] at hAt; cases hAt
          have hEOK := hEnR (Or.inl h6)
          refine ⟨hTail, hStM, hEnM, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ?_))))))), fun h => ?_, fun _ => hEOK, hPend, hWait'⟩
          · simp [l, ringLaunch, ringProgram, recvGroup, s₀.isLt, d₀.isLt, ringRecvNext, missingTailLeaderRingVariant, sysRlx, Next.cursor]
          · simp [l, ringLaunch, ringProgram, recvGroup, s₀.isLt, d₀.isLt, ringRecvNext, missingTailLeaderRingVariant, sysRlx, Next.cursor, ldCell, startOff, endOff] at h
        · rw [h7] at hAt; cases hAt
        · rw [h8] at hAt; cases hAt
          refine ⟨hTail, hStM, hEnM, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ?_)))))))), fun h => ?_, fun h => ?_, hPend, hWait'⟩
          · simp [l, ringLaunch, ringProgram, recvGroup, s₀.isLt, d₀.isLt, ringRecvNext, Next.cursor]
          · simp [l, ringLaunch, ringProgram, recvGroup, s₀.isLt, d₀.isLt, ringRecvNext, Next.cursor, waitGe, ldCell] at h
          · simp [l, ringLaunch, ringProgram, recvGroup, s₀.isLt, d₀.isLt, ringRecvNext, Next.cursor, waitGe, ldCell] at h
        · rw [h9] at hAt; cases hAt
      · refine ⟨hTail, hStM, hEnM, ?_, ?_, ?_, hPend, hWait'⟩
        · simpa [Function.update_of_ne (Ne.symm ha)] using hRPc
        · simpa [Function.update_of_ne (Ne.symm ha)] using hStR
        · simpa [Function.update_of_ne (Ne.symm ha)] using hEnR
    | @fire a h t k final values hAt _ hFG =>
      obtain ⟨rfl, hKind⟩ := hWait a h t k hAt
      cases hFG with
      | cons _ _ _ f1 frest =>
        cases frest
        have hMemKeep : ∀ {mem' : DistState} {pend' : List Outstanding} {v1 : Option MemCell},
            Fire l u.toMachine h mem' pend' v1 →
            mem'.cell (tailAddr s₀.val d₀.val) = .of .nat 0 ∧
            (mem'.cell (startOff s₀.val d₀.val) = .of .nat 0 ∨
             mem'.cell (startOff s₀.val d₀.val) = .of .nat (encodeOffset (S.startVal s₀ d₀))) ∧
            (mem'.cell (endOff s₀.val d₀.val) = .of .nat 0 ∨
             mem'.cell (endOff s₀.val d₀.val) = .of .nat (encodeOffset (S.endVal s₀ d₀))) ∧
            (u.mem.cell (startOff s₀.val d₀.val) = .of .nat (encodeOffset (S.startVal s₀ d₀)) →
             mem'.cell (startOff s₀.val d₀.val) = .of .nat (encodeOffset (S.startVal s₀ d₀))) ∧
            (u.mem.cell (endOff s₀.val d₀.val) = .of .nat (encodeOffset (S.endVal s₀ d₀)) →
             mem'.cell (endOff s₀.val d₀.val) = .of .nat (encodeOffset (S.endVal s₀ d₀))) ∧
            pend' = [] := by
          intro mem' pend' v1 hf
          cases hf with
          | load | fence | wait => exact ⟨hTail, hStM, hEnM, id, id, hPend⟩
          | store _ p md val =>
            rcases hKind with ⟨_, _, he⟩ | ⟨_, _, _, he, hd, hNeT, hStV, hEnV⟩ | ⟨_, _, _, _, he⟩
            · simp at he
            · simp at he hd; rcases he with ⟨rfl, _⟩; subst hd
              dsimp only [l, ringLaunch, canonicalCellWrites]
              refine ⟨by rw [DistState.cell_putCell_ne _ hNeT.symm]; exact hTail,
                ?_, ?_, ?_, ?_, hPend⟩
              · by_cases hp : p = startOff s₀.val d₀.val
                · subst hp; right; simp [hStV rfl]
                · rw [DistState.cell_putCell_ne _ (Ne.symm hp)]; exact hStM
              · by_cases hp : p = endOff s₀.val d₀.val
                · subst hp; right; simp [hEnV rfl]
                · rw [DistState.cell_putCell_ne _ (Ne.symm hp)]; exact hEnM
              · intro hOld
                by_cases hp : p = startOff s₀.val d₀.val
                · subst hp; simp [hStV rfl]
                · rw [DistState.cell_putCell_ne _ (Ne.symm hp)]; exact hOld
              · intro hOld
                by_cases hp : p = endOff s₀.val d₀.val
                · subst hp; simp [hEnV rfl]
                · rw [DistState.cell_putCell_ne _ (Ne.symm hp)]; exact hOld
            · simp at he
          | update => rcases hKind with ⟨_, _, he⟩ | ⟨_, _, _, he, _⟩ | ⟨_, _, _, _, he⟩ <;> simp at he
          | bump => rcases hKind with ⟨_, _, he⟩ | ⟨_, _, _, he, _⟩ | ⟨_, _, _, _, he⟩ <;> simp at he
          | discardAdd => rcases hKind with ⟨_, _, he⟩ | ⟨_, _, _, he, _⟩ | ⟨_, _, _, _, he⟩ <;> simp at he
          | initiate => rcases hKind with ⟨_, _, he⟩ | ⟨_, _, _, he, _⟩ | ⟨_, _, _, _, he⟩ <;> simp at he
        rcases hMemKeep f1 with ⟨hTail', hStM', hEnM', hStPres, hEnPres, hPend'⟩
        have hWait' : ∀ (vs : List (Option MemCell)) b h' t' k',
            Function.update u.pc a (some (.ready (k vs))) b = some (.waiting h' t' k') →
            t' = [] ∧
            ((∃ p m, h'.event = .access .load p m) ∨
             (∃ p m v, h'.event = .access .store p m ∧ h'.data = .store v ∧
               p ≠ tailAddr s₀.val d₀.val ∧
               (p = startOff s₀.val d₀.val → v = .of .nat (encodeOffset (S.startVal s₀ d₀))) ∧
               (p = endOff s₀.val d₀.val → v = .of .nat (encodeOffset (S.endVal s₀ d₀)))) ∨
             (∃ ctr cmp n m, h'.event = .wait ctr cmp n m)) := by
          intro vs b h' t' k' hp
          by_cases hb : b = a
          · subst hb; simp at hp
          · simp only [Function.update_of_ne hb] at hp; exact hWait b h' t' k' hp
        by_cases ha : a = recvGroup d₀.val s₀.val
        · subst ha
          rcases hRPc with h0 | h1 | h2 | h3 | h4 | h5 | h6 | h7 | h8 | h9
          · rw [h0] at hAt; cases hAt
          · rw [h1] at hAt; cases hAt
            cases f1 with
            | wait _ _ _ _ _ old hRead hHolds =>
              have hSOK : u.mem.cell (startOff s₀.val d₀.val) = .of .nat (encodeOffset (S.startVal s₀ d₀)) := by
                rcases hStM with h0' | h1'
                · simp [Machine.count?, h0'] at hRead; subst hRead; simp [Cmp.holds] at hHolds
                · exact h1'
              refine ⟨hTail', hStM', hEnM', Or.inr (Or.inr (Or.inl (by simp))),
                fun _ => hStPres hSOK, fun h => by simp at h, hPend', hWait' [none]⟩
          · rw [h2] at hAt; cases hAt
          · rw [h3] at hAt; cases hAt
            cases f1 with
            | load =>
              have hSOK := hStR (Or.inr h3)
              refine ⟨hTail', hStM', hEnM', or_fifth ?_,
                fun h => by simp at h, fun h => by simp at h, hPend', hWait' _⟩
              simp [hSOK, readNatD]
          · rw [h4] at hAt; cases hAt
          · rw [h5] at hAt; cases hAt
            cases f1 with
            | wait _ _ _ _ _ old hRead hHolds =>
              have hEOK : u.mem.cell (endOff s₀.val d₀.val) = .of .nat (encodeOffset (S.endVal s₀ d₀)) := by
                rcases hEnM with h0' | h1'
                · simp [Machine.count?, h0'] at hRead; subst hRead; simp [Cmp.holds] at hHolds
                · exact h1'
              refine ⟨hTail', hStM', hEnM', Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (by simp))))))),
                fun h => by simp at h, fun _ => hEnPres hEOK, hPend', hWait' [none]⟩
          · rw [h6] at hAt; cases hAt
          · rw [h7] at hAt; cases hAt
            cases f1 with
            | load =>
              have hEOK := hEnR (Or.inr h7)
              refine ⟨hTail', hStM', hEnM', Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ?_)))))))),
                fun h => by simp [hEOK, readNatD, RingSchema.endVal, hPos] at h,
                fun h => by simp [hEOK, readNatD, RingSchema.endVal, hPos] at h, hPend', hWait' _⟩
              simp [hEOK, readNatD, RingSchema.endVal, hPos]
          · rw [h8] at hAt; cases hAt
          · rw [h9] at hAt; cases hAt
            cases f1 with
            | wait _ _ _ _ _ old hRead hHolds =>
              simp [Machine.count?, hTail] at hRead; subst hRead; simp [Cmp.holds] at hHolds
        · refine ⟨hTail', hStM', hEnM', ?_, ?_, ?_, hPend', hWait' _⟩
          · simpa [Function.update_of_ne (Ne.symm ha)] using hRPc
          · intro h'; dsimp only at h' ⊢; rw [Function.update_of_ne (Ne.symm ha)] at h'; exact hStPres (hStR h')
          · intro h'; dsimp only at h' ⊢; rw [Function.update_of_ne (Ne.symm ha)] at h'; exact hEnPres (hEnR h')
    | deliver hPend' _ _ _ _ _ _ =>
      rw [hPend] at hPend'
      exact absurd hPend'.symm (List.append_ne_nil_of_right_ne_nil _ (List.cons_ne_nil _ _))
  have hGo : ∀ {u w : Config RingPC} {cs : Schedule}, Run l u cs w → BadInv u → BadInv w := by
    intro u w cs r hu
    induction r with
    | nil => exact hu
    | cons st _ ih => exact ih (hStep hu st)
  have hFin := hGo hRun hInit
  have hNone := hComp.1 (recvGroup d₀.val s₀.val)
  rcases hFin.2.2.2.1 with h | h | h | h | h | h | h | h | h | h <;> rw [h] at hNone <;> cases hNone

/-! ## 11. Reusable Single-Route Execution Builders & Remaining Generic Negative Controls -/

/-- Helper: `Run` is transitive (`run_trans` is already defined above; expose convenient step builders). -/
private theorem step_done_of_ready {S : RingSchema} {v : RingVariant} {c : Config RingPC}
    {a : Agent} (hAt : c.pc a = some (.ready .done))
    (hNext : ((ringLaunch S v).program a).next .done c.mem = .finish) :
    step (ringLaunch S v) c (.agent a)
      { c with
        history := c.history ++ [.segment a ∅ ∅]
        pc := Function.update c.pc a none } := by
  have h := step_segment_of_ready (S := S) (v := v) hAt
  simpa [hNext, Next.cursor] using h

/-- Execute one sender field write `f` (segment + fire store) at round `k`. -/
private theorem sender_step_field {S : RingSchema} {v : RingVariant} (hSymm : v.symmetric = true)
    {c : Config RingPC} (hp : c.pending = [])
    (hNoInit : ∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t))
    (s d : Fin S.numRanks) (k f : Nat) (hf : f < S.numFields)
    (hAt : c.pc (senderGroup s.val d.val) = some (.ready (.sWriteField k f))) :
    ∃ cs c', Run (ringLaunch S v) c cs c' ∧
      c'.pending = [] ∧
      (∀ x ∈ c'.history, ∀ a t, x.event? ≠ some (a, .initiate t)) ∧
      c'.pc = Function.update c.pc (senderGroup s.val d.val)
        (some (.ready (if f + 1 < S.numFields then .sWriteField k (f + 1) else .sTail k))) ∧
      c'.mem = c.mem.putCell (S.slotAddr s.val d.val (k % S.ringCap) ⟨f, hf⟩)
        (S.itemVal s d k ⟨f, hf⟩) ∧
      (∀ (i : Nat) x, c.history[i]? = some x → c'.history[i]? = some x) ∧
      (∃ j, c.history.length ≤ j ∧ j < c'.history.length ∧
        c'.history[j]? = some (.issued (senderGroup s.val d.val)
          (stCell (senderGroup s.val d.val) (S.slotAddr s.val d.val (k % S.ringCap) ⟨f, hf⟩)
            .plain (S.itemVal s d k ⟨f, hf⟩)))) ∧
      (∀ (i : Nat) x, c.history.length ≤ i → c'.history[i]? = some x →
        x.program? = some (senderGroup s.val d.val)) := by
  let a := senderGroup s.val d.val
  have h1 := step_segment_of_ready (S := S) (v := v) hAt
  let c1 : Config RingPC := { c with
    history := c.history ++ [.segment a ∅ ∅]
    pc := Function.update c.pc a (((ringLaunch S v).program a).next (.sWriteField k f) c.mem).cursor }
  have hAt1 : c1.pc a = some (.waiting
      (stCell a (S.slotAddr s.val d.val (k % S.ringCap) ⟨f, hf⟩) .plain (S.itemVal s d k ⟨f, hf⟩)) []
      (fun _ => if f + 1 < S.numFields then .sWriteField k (f + 1) else .sTail k)) := by
    simp [c1, ringLaunch, ringProgram, a, senderGroup, s.isLt, d.isLt, ringSenderNext, hf, Next.cursor]
  have hNoInit1 : ∀ x ∈ c1.history, ∀ a' t, x.event? ≠ some (a', .initiate t) := by
    intro x hx; simp [c1] at hx
    rcases hx with hx | rfl
    · exact hNoInit x hx
    · intro _ _ h; cases h
  have h2 := step_fire_store_symm (S := S) (v := v) hSymm (c := c1) hp hNoInit1
    (S.slotAddr_space s.val d.val (k % S.ringCap) ⟨f, hf⟩) hAt1
  refine ⟨[.agent a, .agent a], _, .cons h1 (.cons h2 (.nil _)), hp, ?_, ?_, rfl, ?_, ?_, ?_⟩
  · intro x hx; simp [c1] at hx
    rcases hx with hx | rfl | rfl
    · exact hNoInit x hx
    · intro _ _ h; cases h
    · intro _ _ h; simp [Occurrence.event?, stCell] at h
  · funext b; by_cases hb : b = a
    · subst hb; dsimp only [c1, a]; simp [Function.update_self]
    · dsimp only [c1, a]; simp [Function.update_of_ne hb]
  · intro i x hi
    have hlt : i < c.history.length := by
      by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at hi; cases hi
    simp only [c1, List.append_assoc]
    rw [List.getElem?_append_left hlt]; exact hi
  · refine ⟨c.history.length + 1, by omega, by simp [c1], ?_⟩
    simp only [c1, List.append_assoc]
    rw [List.getElem?_append_right (by omega)]
    rw [Nat.add_sub_cancel_left]; rfl
  · intro i x hge hi
    simp only [c1, List.append_assoc] at hi
    rw [List.getElem?_append_right hge] at hi
    match hsub : i - c.history.length with
    | 0 => rw [hsub] at hi; simp at hi; subst hi; rfl
    | 1 => rw [hsub] at hi; simp at hi; subst hi; rfl
    | _ + 2 => rw [hsub] at hi; simp at hi

/-- Execute sender fields `f .. S.numFields - 1` of round `k` to reach `.sTail k`. -/
private theorem sender_run_fields {S : RingSchema} {v : RingVariant} (hSymm : v.symmetric = true)
    (s d : Fin S.numRanks) (k : Nat) :
    ∀ n f, f + n = S.numFields → 0 < n →
    ∀ {c : Config RingPC}, c.pending = [] →
      (∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t)) →
      c.pc (senderGroup s.val d.val) = some (.ready (.sWriteField k f)) →
      ∃ cs c', Run (ringLaunch S v) c cs c' ∧
        c'.pending = [] ∧
        (∀ x ∈ c'.history, ∀ a t, x.event? ≠ some (a, .initiate t)) ∧
        c'.pc = Function.update c.pc (senderGroup s.val d.val) (some (.ready (.sTail k))) ∧
        (∀ p, (∀ fld : Fin S.numFields, f ≤ fld.val → p ≠ S.slotAddr s.val d.val (k % S.ringCap) fld) →
          c'.mem.cell p = c.mem.cell p) ∧
        (∀ fld : Fin S.numFields, f ≤ fld.val →
          c'.mem.cell (S.slotAddr s.val d.val (k % S.ringCap) fld) = S.itemVal s d k fld) ∧
        (∀ (i : Nat) x, c.history[i]? = some x → c'.history[i]? = some x) ∧
        (∀ fld : Fin S.numFields, f ≤ fld.val →
          ∃ j, c.history.length ≤ j ∧ j < c'.history.length ∧
            c'.history[j]? = some (.issued (senderGroup s.val d.val)
              (stCell (senderGroup s.val d.val) (S.slotAddr s.val d.val (k % S.ringCap) fld)
                .plain (S.itemVal s d k fld)))) ∧
        (∀ (i : Nat) x, c.history.length ≤ i → c'.history[i]? = some x →
          x.program? = some (senderGroup s.val d.val)) := by
  intro n
  induction n with
  | zero => intro _ _ hpos; omega
  | succ m ih =>
    intro f hfn _ c hp hNoInit hAt
    have hf : f < S.numFields := by omega
    obtain ⟨cs1, c1, hR1, hp1, hNI1, hPc1, hMem1, hHist1, hOcc1, hProg1⟩ :=
      sender_step_field hSymm hp hNoInit s d k f hf hAt
    have hLen1 : c.history.length ≤ c1.history.length := by
      obtain ⟨j, hj1, hj2, _⟩ := hOcc1; omega
    cases m with
    | zero =>
      have hNotNext : ¬ (f + 1 < S.numFields) := by omega
      simp only [if_neg hNotNext] at hPc1
      refine ⟨cs1, c1, hR1, hp1, hNI1, hPc1, ?_, ?_, hHist1, ?_, hProg1⟩
      · intro p hne; rw [hMem1, DistState.cell_putCell_ne _ (hne ⟨f, hf⟩ (Nat.le_refl _))]
      · intro fld hge
        have hEq : fld = ⟨f, hf⟩ := Fin.ext (by dsimp only; have := fld.isLt; omega)
        subst hEq; rw [hMem1, DistState.cell_putCell]
      · intro fld hge
        have hEq : fld = ⟨f, hf⟩ := Fin.ext (by dsimp only; have := fld.isLt; omega)
        subst hEq; exact hOcc1
    | succ m' =>
      have hNext : f + 1 < S.numFields := by omega
      simp only [if_pos hNext] at hPc1
      have hAt1 : c1.pc (senderGroup s.val d.val) = some (.ready (.sWriteField k (f + 1))) := by
        rw [hPc1, Function.update_self]
      obtain ⟨cs2, c2, hR2, hp2, hNI2, hPc2, hMem2, hSlot2, hHist2, hOcc2, hProg2⟩ :=
        ih (f + 1) (by omega) (Nat.succ_pos _) hp1 hNI1 hAt1
      have hLen2 : c1.history.length ≤ c2.history.length := by
        obtain ⟨j, hj1, hj2, _⟩ := hOcc2 ⟨f + 1, hNext⟩ (by simp); omega
      refine ⟨cs1 ++ cs2, c2, run_trans hR1 hR2, hp2, hNI2, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · rw [hPc2, hPc1]; funext b; by_cases hb : b = senderGroup s.val d.val
        · subst hb; simp
        · simp [Function.update_of_ne hb]
      · intro p hne
        rw [hMem2 p (fun fld hge => hne fld (by omega)), hMem1,
          DistState.cell_putCell_ne _ (hne ⟨f, hf⟩ (Nat.le_refl _))]
      · intro fld hge
        by_cases hEq : fld.val = f
        · have hF : fld = ⟨f, hf⟩ := Fin.ext hEq
          subst hF
          rw [hMem2 _ (fun fld' hge' heq => by
                obtain ⟨_, _, _, hfEq⟩ := S.slotAddr_inj heq
                have : f = fld'.val := congrArg Fin.val hfEq
                omega),
              hMem1, DistState.cell_putCell]
        · exact hSlot2 fld (by omega)
      · intro i x hi; exact hHist2 i x (hHist1 i x hi)
      · intro fld hge
        by_cases hEq : fld.val = f
        · have hF : fld = ⟨f, hf⟩ := Fin.ext hEq
          subst hF
          obtain ⟨j, hj1, hj2, hjAt⟩ := hOcc1
          exact ⟨j, hj1, by omega, hHist2 j _ hjAt⟩
        · obtain ⟨j, hj1, hj2, hjAt⟩ := hOcc2 fld (by omega)
          exact ⟨j, by omega, hj2, hjAt⟩
      · intro i x hge hi
        by_cases h1 : i < c1.history.length
        · have hSome : c1.history[i]? = some x := by
            cases hci : c1.history[i]? with
            | none => exact absurd (List.getElem?_eq_none_iff.mp hci) (Nat.not_le.mpr h1)
            | some y =>
              have hy := hHist2 i y hci; rw [hi] at hy; cases hy; rfl
          exact hProg1 i x hge hSome
        · exact hProg2 i x (Nat.not_lt.mp h1) hi

/-- Execute sender header (`sStartOff` and `sEndOff`) for route `(s, d)`. -/
private theorem sender_run_header {S : RingSchema} {v : RingVariant} (hSymm : v.symmetric = true)
    {c : Config RingPC} (hp : c.pending = [])
    (hNoInit : ∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t))
    (s d : Fin S.numRanks)
    (hAt : c.pc (senderGroup s.val d.val) = some (.ready .sStartOff)) :
    ∃ cs c', Run (ringLaunch S v) c cs c' ∧
      c'.pending = [] ∧
      (∀ x ∈ c'.history, ∀ a t, x.event? ≠ some (a, .initiate t)) ∧
      c'.pc = Function.update c.pc (senderGroup s.val d.val)
        (some (.ready (if 0 < S.routeLen s d then senderEnterRound S v 0 else .done))) ∧
      c'.mem = (c.mem.putCell (startOff s.val d.val) (.of .nat (encodeOffset (S.startVal s d)))).putCell
        (endOff s.val d.val) (.of .nat (encodeOffset (S.endVal s d))) ∧
      (∀ (i : Nat) x, c.history[i]? = some x → c'.history[i]? = some x) ∧
      (∀ (i : Nat) x, c.history.length ≤ i → c'.history[i]? = some x →
        x.program? = some (senderGroup s.val d.val)) := by
  let a := senderGroup s.val d.val
  have h1 := step_segment_of_ready (S := S) (v := v) hAt
  let c1 : Config RingPC := { c with
    history := c.history ++ [.segment a ∅ ∅]
    pc := Function.update c.pc a (((ringLaunch S v).program a).next .sStartOff c.mem).cursor }
  have hAt1 : c1.pc a = some (.waiting (stNat a (startOff s.val d.val) sysRlx (encodeOffset (S.startVal s d))) [] (fun _ => .sEndOff)) := by
    simp [c1, ringLaunch, ringProgram, a, senderGroup, s.isLt, d.isLt, ringSenderNext, Next.cursor]
  have h2 := step_fire_store_symm (S := S) (v := v) hSymm (c := c1) hp
    (fun x hx => by simp [c1] at hx; rcases hx with hx | rfl; exact hNoInit x hx; intro _ _ h; cases h)
    (r := d.val) rfl hAt1
  let c2 : Config RingPC := {
    mem := c1.mem.putCell (startOff s.val d.val) (.of .nat (encodeOffset (S.startVal s d)))
    history := c1.history ++ [.issued a (stNat a (startOff s.val d.val) sysRlx (encodeOffset (S.startVal s d)))]
    pending := c1.pending
    pc := Function.update c1.pc a (some (.ready .sEndOff)) }
  have hAt2 : c2.pc a = some (.ready .sEndOff) := by simp [c2]
  have h3 := step_segment_of_ready (S := S) (v := v) hAt2
  let c3 : Config RingPC := { c2 with
    history := c2.history ++ [.segment a ∅ ∅]
    pc := Function.update c2.pc a (((ringLaunch S v).program a).next .sEndOff c2.mem).cursor }
  have hAt3 : c3.pc a = some (.waiting (stNat a (endOff s.val d.val) sysRlx (encodeOffset (S.endVal s d))) []
      (fun _ => if 0 < S.routeLen s d then senderEnterRound S v 0 else .done)) := by
    simp [c3, ringLaunch, ringProgram, a, senderGroup, s.isLt, d.isLt, ringSenderNext, Next.cursor]
  have h4 := step_fire_store_symm (S := S) (v := v) hSymm (c := c3) hp
    (fun x hx => by
      simp [c3, c2, c1] at hx
      rcases hx with hx | rfl | rfl | rfl
      · exact hNoInit x hx
      · intro _ _ h; cases h
      · intro _ _ h; simp [Occurrence.event?, stNat] at h
      · intro _ _ h; cases h)
    (r := d.val) rfl hAt3
  refine ⟨[.agent a, .agent a, .agent a, .agent a], _,
    .cons h1 (.cons h2 (.cons h3 (.cons h4 (.nil _)))), hp, ?_, ?_, rfl, ?_, ?_⟩
  · intro x hx; simp [c3, c2, c1] at hx
    rcases hx with hx | rfl | rfl | rfl | rfl
    · exact hNoInit x hx
    · intro _ _ h; cases h
    · intro _ _ h; simp [Occurrence.event?, stNat, stCell] at h
    · intro _ _ h; cases h
    · intro _ _ h; simp [Occurrence.event?, stNat, stCell] at h
  · funext b; by_cases hb : b = a
    · subst hb; dsimp only [c3, c2, c1, a]; simp [Function.update_self]
    · dsimp only [c3, c2, c1, a]; simp [Function.update_of_ne hb]
  · intro i x hi
    have hlt : i < c.history.length := by
      by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at hi; cases hi
    simp only [c3, c2, c1, List.append_assoc]
    rw [List.getElem?_append_left hlt]; exact hi
  · intro i x hge hi
    simp only [c3, c2, c1, List.append_assoc] at hi
    rw [List.getElem?_append_right hge] at hi
    match hsub : i - c.history.length with
    | 0 | 1 | 2 | 3 => rw [hsub] at hi; simp at hi; subst hi; rfl
    | _ + 4 => rw [hsub] at hi; simp at hi

/-- Execute one sender round `k` (from `senderEnterRound S v k` through `sTail k`) when
`v.symmetric = true`, `v.tailLeader = true`, and either no head wait is needed or `headAddr` is ready. -/
private theorem sender_run_one_round {S : RingSchema} {v : RingVariant}
    (hSymm : v.symmetric = true) (hTail : v.tailLeader = true)
    {c : Config RingPC} (hp : c.pending = [])
    (hNoInit : ∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t))
    (s d : Fin S.numRanks) (k : Nat) (hk : k < S.routeLen s d)
    (hAt : c.pc (senderGroup s.val d.val) = some (.ready (senderEnterRound S v k)))
    (hHead : v.roomWait = true → S.ringCap ≤ k →
      ∃ hv, c.mem.cell (headAddr s.val d.val) = .of .nat hv ∧ k + 1 - S.ringCap ≤ hv) :
    ∃ cs c', Run (ringLaunch S v) c cs c' ∧
      c'.pending = [] ∧
      (∀ x ∈ c'.history, ∀ a t, x.event? ≠ some (a, .initiate t)) ∧
      c'.pc = Function.update c.pc (senderGroup s.val d.val)
        (some (.ready (if k + 1 < S.routeLen s d then senderEnterRound S v (k + 1) else .done))) ∧
      (∀ p, p ≠ tailAddr s.val d.val →
        (∀ fld : Fin S.numFields, p ≠ S.slotAddr s.val d.val (k % S.ringCap) fld) →
        c'.mem.cell p = c.mem.cell p) ∧
      c'.mem.cell (tailAddr s.val d.val) = .of .nat (k + 1) ∧
      (∀ fld : Fin S.numFields,
        c'.mem.cell (S.slotAddr s.val d.val (k % S.ringCap) fld) = S.itemVal s d k fld) ∧
      (∀ (i : Nat) x, c.history[i]? = some x → c'.history[i]? = some x) ∧
      (∀ fld : Fin S.numFields,
        ∃ j, c.history.length ≤ j ∧ j < c'.history.length ∧
          c'.history[j]? = some (.issued (senderGroup s.val d.val)
            (stCell (senderGroup s.val d.val) (S.slotAddr s.val d.val (k % S.ringCap) fld)
              .plain (S.itemVal s d k fld)))) ∧
      (∀ (i : Nat) x, c.history.length ≤ i → c'.history[i]? = some x →
        x.program? = some (senderGroup s.val d.val)) := by
  let a := senderGroup s.val d.val
  -- Stage 1: optionally pass `.sWaitHead k` to reach `.sWriteField k 0` (or `.sTail k` if `numFields = 0`)
  have hAfterWait : ∃ cs1 c1, Run (ringLaunch S v) c cs1 c1 ∧
      c1.pending = [] ∧
      (∀ x ∈ c1.history, ∀ a' t, x.event? ≠ some (a', .initiate t)) ∧
      c1.pc = Function.update c.pc a (some (.ready (if 0 < S.numFields then .sWriteField k 0 else .sTail k))) ∧
      c1.mem = c.mem ∧
      (∀ (i : Nat) x, c.history[i]? = some x → c1.history[i]? = some x) ∧
      c.history.length ≤ c1.history.length ∧
      (∀ (i : Nat) x, c.history.length ≤ i → c1.history[i]? = some x → x.program? = some a) := by
    unfold senderEnterRound at hAt
    by_cases hW : v.roomWait = true ∧ S.ringCap ≤ k
    · rcases hW with ⟨hRW, hCap⟩
      simp only [hRW, hCap, and_self, ↓reduceIte] at hAt
      obtain ⟨hv, hHMem, hHGe⟩ := hHead hRW hCap
      have h1 := step_segment_of_ready (S := S) (v := v) hAt
      let c1 : Config RingPC := { c with
        history := c.history ++ [.segment a ∅ ∅]
        pc := Function.update c.pc a (((ringLaunch S v).program a).next (.sWaitHead k) c.mem).cursor }
      have hAt1 : c1.pc a = some (.waiting (waitGe a (headAddr s.val d.val) (k + 1 - S.ringCap)) []
          (fun _ => if 0 < S.numFields then .sWriteField k 0 else .sTail k)) := by
        simp [c1, ringLaunch, ringProgram, a, senderGroup, s.isLt, d.isLt, ringSenderNext, Next.cursor]
      have h2 := step_fire_wait_symm (S := S) (v := v) hSymm (c := c1) hp
        (fun x hx => by simp [c1] at hx; rcases hx with hx | rfl; exact hNoInit x hx; intro _ _ h; cases h)
        (r := d.val) rfl hAt1 (old := hv) (by simp [c1, Machine.count?, hHMem]) hHGe
      refine ⟨[.agent a, .agent a], _, .cons h1 (.cons h2 (.nil _)), hp, ?_, ?_, rfl, ?_, by simp [c1], ?_⟩
      · intro x hx; simp [c1] at hx
        rcases hx with hx | rfl | rfl
        · exact hNoInit x hx
        · intro _ _ h; cases h
        · intro _ _ h; simp [Occurrence.event?, waitGe] at h
      · funext b; by_cases hb : b = a
        · subst hb; dsimp only [c1, a]; simp [Function.update_self]
        · dsimp only [c1, a]; simp [Function.update_of_ne hb]
      · intro i x hi
        have hlt : i < c.history.length := by
          by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at hi; cases hi
        simp only [c1, List.append_assoc]; rw [List.getElem?_append_left hlt]; exact hi
      · intro i x hge hi
        simp only [c1, List.append_assoc] at hi
        rw [List.getElem?_append_right hge] at hi
        match hsub : i - c.history.length with
        | 0 | 1 => rw [hsub] at hi; simp at hi; subst hi; rfl
        | _ + 2 => rw [hsub] at hi; simp at hi
    · simp [hW] at hAt
      refine ⟨[], c, .nil c, hp, hNoInit, ?_, rfl, fun _ _ h => h, Nat.le_refl _, ?_⟩
      · funext b; by_cases hb : b = a
        · subst hb; simp [a, hAt]
        · simp [Function.update_of_ne hb]
      · intro i x hge hi
        rw [List.getElem?_eq_none hge] at hi; cases hi
  obtain ⟨cs1, c1, hR1, hp1, hNI1, hPc1, hMem1, hHist1, hLen1, hProg1⟩ := hAfterWait
  -- Stage 2: run all fields `0 .. S.numFields - 1` to reach `.sTail k`
  have hAfterFields : ∃ cs2 c2, Run (ringLaunch S v) c1 cs2 c2 ∧
      c2.pending = [] ∧
      (∀ x ∈ c2.history, ∀ a' t, x.event? ≠ some (a', .initiate t)) ∧
      c2.pc = Function.update c1.pc a (some (.ready (.sTail k))) ∧
      (∀ p, (∀ fld : Fin S.numFields, p ≠ S.slotAddr s.val d.val (k % S.ringCap) fld) →
        c2.mem.cell p = c1.mem.cell p) ∧
      (∀ fld : Fin S.numFields,
        c2.mem.cell (S.slotAddr s.val d.val (k % S.ringCap) fld) = S.itemVal s d k fld) ∧
      (∀ (i : Nat) x, c1.history[i]? = some x → c2.history[i]? = some x) ∧
      c1.history.length ≤ c2.history.length ∧
      (∀ fld : Fin S.numFields,
        ∃ j, c1.history.length ≤ j ∧ j < c2.history.length ∧
          c2.history[j]? = some (.issued a
            (stCell a (S.slotAddr s.val d.val (k % S.ringCap) fld) .plain (S.itemVal s d k fld)))) ∧
      (∀ (i : Nat) x, c1.history.length ≤ i → c2.history[i]? = some x → x.program? = some a) := by
    by_cases hnf : 0 < S.numFields
    · have hAtF : c1.pc a = some (.ready (.sWriteField k 0)) := by rw [hPc1, Function.update_self, if_pos hnf]
      obtain ⟨cs2, c2, hR2, hp2, hNI2, hPc2, hMem2, hSlot2, hHist2, hOcc2, hProg2⟩ :=
        sender_run_fields hSymm s d k S.numFields 0 (Nat.zero_add _) hnf hp1 hNI1 hAtF
      have hLen2 : c1.history.length ≤ c2.history.length := by
        obtain ⟨j, hj1, hj2, _⟩ := hOcc2 ⟨0, hnf⟩ (Nat.zero_le _); omega
      exact ⟨cs2, c2, hR2, hp2, hNI2, hPc2,
        fun p hne => hMem2 p (fun fld _ => hne fld),
        fun fld => hSlot2 fld (Nat.zero_le _), hHist2, hLen2,
        fun fld => hOcc2 fld (Nat.zero_le _), hProg2⟩
    · have hAtT : c1.pc a = some (.ready (.sTail k)) := by rw [hPc1, Function.update_self, if_neg hnf]
      refine ⟨[], c1, .nil c1, hp1, hNI1, ?_, fun _ _ => rfl, fun fld => absurd fld.isLt (by omega),
        fun _ _ h => h, Nat.le_refl _, fun fld => absurd fld.isLt (by omega),
        fun i x hge hi => by rw [List.getElem?_eq_none hge] at hi; cases hi⟩
      funext b; by_cases hb : b = a
      · subst hb; simp [hAtT]
      · simp [Function.update_of_ne hb]
  obtain ⟨cs2, c2, hR2, hp2, hNI2, hPc2, hMem2, hSlot2, hHist2, hLen2, hOcc2, hProg2⟩ := hAfterFields
  -- Stage 3: publish `tailAddr s d := k + 1`
  have hAtT : c2.pc a = some (.ready (.sTail k)) := by rw [hPc2, Function.update_self]
  have h3 := step_segment_of_ready (S := S) (v := v) hAtT
  let c3 : Config RingPC := { c2 with
    history := c2.history ++ [.segment a ∅ ∅]
    pc := Function.update c2.pc a (((ringLaunch S v).program a).next (.sTail k) c2.mem).cursor }
  have hAt3 : c3.pc a = some (.waiting (stNat a (tailAddr s.val d.val) sysRel (k + 1)) []
      (fun _ => if k + 1 < S.routeLen s d then senderEnterRound S v (k + 1) else .done)) := by
    simp [c3, ringLaunch, ringProgram, a, senderGroup, s.isLt, d.isLt, ringSenderNext, hTail, Next.cursor]
  have h4 := step_fire_store_symm (S := S) (v := v) hSymm (c := c3) hp2
    (fun x hx => by simp [c3] at hx; rcases hx with hx | rfl; exact hNI2 x hx; intro _ _ h; cases h)
    (r := d.val) rfl hAt3
  have hStep34 : Run (ringLaunch S v) c2 [.agent a, .agent a] _ := .cons h3 (.cons h4 (.nil _))
  refine ⟨cs1 ++ cs2 ++ [.agent a, .agent a], _,
    run_trans (run_trans hR1 hR2) hStep34, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact hp2
  · intro x hx; simp [c3] at hx
    rcases hx with hx | rfl | rfl
    · exact hNI2 x hx
    · intro _ _ h; cases h
    · intro _ _ h; simp [Occurrence.event?, stNat, stCell] at h
  · dsimp only [c3]; rw [hPc2, hPc1]; funext b; by_cases hb : b = a
    · subst hb; dsimp only [a]; simp [Function.update_self]
    · dsimp only [a]; simp [Function.update_of_ne hb]
  · intro p hneT hneSl
    change (c2.mem.putCell (tailAddr s.val d.val) _).cell p = c.mem.cell p
    rw [DistState.cell_putCell_ne _ hneT, hMem2 p hneSl, hMem1]
  · change (c2.mem.putCell (tailAddr s.val d.val) _).cell _ = _; exact DistState.cell_putCell _ _ _
  · intro fld
    change (c2.mem.putCell (tailAddr s.val d.val) _).cell _ = _
    rw [DistState.cell_putCell_ne _ (fun heq => S.slotAddr_not_control s.val d.val _ fld (heq ▸ isControlAddr_tailAddr s.val d.val))]
    exact hSlot2 fld
  · intro i x hi
    have h2' := hHist2 i x (hHist1 i x hi)
    have hlt : i < c2.history.length := by
      by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at h2'; cases h2'
    simp only [c3, List.append_assoc]; rw [List.getElem?_append_left hlt]; exact h2'
  · intro fld
    obtain ⟨j, hj1, hj2, hjAt⟩ := hOcc2 fld
    refine ⟨j, by omega, by simp [c3]; omega, ?_⟩
    simp only [c3, List.append_assoc]; rw [List.getElem?_append_left hj2]; exact hjAt
  · intro i x hge hi
    simp only [c3, List.append_assoc] at hi
    by_cases hlt2 : i < c2.history.length
    · rw [List.getElem?_append_left hlt2] at hi
      by_cases hlt1 : i < c1.history.length
      · have hSome : c1.history[i]? = some x := by
          cases hci : c1.history[i]? with
          | none => exact absurd (List.getElem?_eq_none_iff.mp hci) (Nat.not_le.mpr hlt1)
          | some y => have hy := hHist2 i y hci; rw [hi] at hy; cases hy; rfl
        exact hProg1 i x hge hSome
      · exact hProg2 i x (Nat.not_lt.mp hlt1) hi
    · rw [List.getElem?_append_right (Nat.not_lt.mp hlt2)] at hi
      match hsub : i - c2.history.length with
      | 0 | 1 => rw [hsub] at hi; simp at hi; subst hi; rfl
      | _ + 2 => rw [hsub] at hi; simp at hi

/-- Execute sender rounds `k0 .. k0 + n - 1` whenever no head wait is needed
(`v.roomWait = false ∨ k0 + n ≤ S.ringCap`). -/
private theorem sender_run_rounds_noHead {S : RingSchema} {v : RingVariant}
    (hSymm : v.symmetric = true) (hTail : v.tailLeader = true)
    (s d : Fin S.numRanks) :
    ∀ n k0, k0 + n ≤ S.routeLen s d → (v.roomWait = false ∨ k0 + n ≤ S.ringCap) →
    ∀ {c : Config RingPC}, c.pending = [] →
      (∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t)) →
      (0 < n → c.pc (senderGroup s.val d.val) = some (.ready (senderEnterRound S v k0))) →
      ∃ cs c', Run (ringLaunch S v) c cs c' ∧
        c'.pending = [] ∧
        (∀ x ∈ c'.history, ∀ a t, x.event? ≠ some (a, .initiate t)) ∧
        (0 < n → c'.pc = Function.update c.pc (senderGroup s.val d.val)
          (some (.ready (if k0 + n < S.routeLen s d then senderEnterRound S v (k0 + n) else .done)))) ∧
        (n = 0 → c' = c) ∧
        (∀ p, p ≠ tailAddr s.val d.val →
          (∀ slot (fld : Fin S.numFields), p ≠ S.slotAddr s.val d.val slot fld) →
          c'.mem.cell p = c.mem.cell p) ∧
        (0 < n → c'.mem.cell (tailAddr s.val d.val) = .of .nat (k0 + n)) ∧
        (0 < n → ∀ fld : Fin S.numFields,
          c'.mem.cell (S.slotAddr s.val d.val ((k0 + n - 1) % S.ringCap) fld) =
            S.itemVal s d (k0 + n - 1) fld) ∧
        (∀ (i : Nat) x, c.history[i]? = some x → c'.history[i]? = some x) ∧
        (∀ (i : Nat) x, c.history.length ≤ i → c'.history[i]? = some x →
          x.program? = some (senderGroup s.val d.val)) := by
  intro n
  induction n with
  | zero =>
    intro k0 _ _ c hp hNI _
    exact ⟨[], c, .nil c, hp, hNI, fun h => (by omega), fun _ => rfl, fun _ _ _ => rfl,
      fun h => (by omega), fun h => (by omega), fun _ _ h => h,
      fun i x hge hi => (by rw [List.getElem?_eq_none hge] at hi; cases hi)⟩
  | succ m ih =>
    intro k0 hle hNoH c hp hNI hAt
    have hHeadAux : v.roomWait = true → S.ringCap ≤ k0 →
        ∃ hv, c.mem.cell (headAddr s.val d.val) = .of .nat hv ∧ k0 + 1 - S.ringCap ≤ hv := by
      intro hRW hCap
      rcases hNoH with hF | hLe
      · rw [hRW] at hF; cases hF
      · omega
    obtain ⟨cs1, c1, hR1, hp1, hNI1, hPc1, hMem1, hTail1, hSlot1, hHist1, _, hProg1⟩ :=
      sender_run_one_round hSymm hTail hp hNI s d k0 (by omega) (hAt (Nat.succ_pos _)) hHeadAux
    cases m with
    | zero =>
      refine ⟨cs1, c1, hR1, hp1, hNI1, fun _ => hPc1, fun h => (by cases h),
        fun p hneT hneSl => hMem1 p hneT (fun fld => hneSl _ fld),
        fun _ => hTail1, fun _ fld => by simpa using hSlot1 fld, hHist1, hProg1⟩
    | succ m' =>
      have hkNext : k0 + 1 < S.routeLen s d := by omega
      simp only [if_pos hkNext] at hPc1
      have hAt1 : c1.pc (senderGroup s.val d.val) = some (.ready (senderEnterRound S v (k0 + 1))) := by
        rw [hPc1, Function.update_self]
      obtain ⟨cs2, c2, hR2, hp2, hNI2, hPc2, _, hMem2, hTail2, hSlot2, hHist2, hProg2⟩ :=
        ih (k0 + 1) (by omega) (by rcases hNoH with h | h; exact Or.inl h; exact Or.inr (by omega))
          hp1 hNI1 (fun _ => hAt1)
      have hPc2' := hPc2 (Nat.succ_pos _)
      refine ⟨cs1 ++ cs2, c2, run_trans hR1 hR2, hp2, hNI2, fun _ => ?_, fun h => (by cases h),
        fun p hneT hneSl => by rw [hMem2 p hneT hneSl, hMem1 p hneT (fun fld => hneSl _ fld)],
        fun _ => by simpa [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using hTail2 (Nat.succ_pos _),
        fun _ fld => by
          have := hSlot2 (Nat.succ_pos _) fld
          have hEq : k0 + 1 + (m' + 1) - 1 = k0 + (m' + 1 + 1) - 1 := by omega
          simpa [hEq] using this,
        fun i x hi => hHist2 i x (hHist1 i x hi), ?_⟩
      · rw [hPc2', hPc1]; funext b; by_cases hb : b = senderGroup s.val d.val
        · subst hb; simp [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]
        · simp [Function.update_of_ne hb]
      · intro i x hge hi
        by_cases hlt1 : i < c1.history.length
        · have hSome : c1.history[i]? = some x := by
            cases hci : c1.history[i]? with
            | none => exact absurd (List.getElem?_eq_none_iff.mp hci) (Nat.not_le.mpr hlt1)
            | some y => have hy := hHist2 i y hci; rw [hi] at hy; cases hy; rfl
          exact hProg1 i x hge hSome
        · exact hProg2 i x (Nat.not_lt.mp hlt1) hi

/-- Predicate: every occurrence of agent `a` appended in `[start, h.length)` has no releasing event. -/
private def AppendedNoRelease (a : Agent) (start : Nat) (h : History) : Prop :=
  ∀ k x, start ≤ k → h[k]? = some x → x.program? = some a →
    (∀ e, x.event? = some e →
      eventNoRelease e.2 = true ∧ e.2.bump? = none ∧ (∀ t, e.2 ≠ .initiate t)) ∧
    (∀ b t st, x ≠ .delivered b t st)

/-- Execute receiver header (`rWaitStart`/`rLdStart`/`rWaitEnd`/`rLdEnd`) when `startOff` and `endOff`
are already populated with `encodeOffset (S.startVal s d)` and `encodeOffset (S.endVal s d)`. -/
private theorem recv_run_header {S : RingSchema} {v : RingVariant} (hSymm : v.symmetric = true)
    {c : Config RingPC} (hp : c.pending = [])
    (hNoInit : ∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t))
    (s d : Fin S.numRanks)
    (hAt : c.pc (recvGroup d.val s.val) = some (.ready (if v.offsetWait then .rWaitStart else .rLdStart)))
    (hStart : c.mem.cell (startOff s.val d.val) = .of .nat (encodeOffset (S.startVal s d)))
    (hEnd : c.mem.cell (endOff s.val d.val) = .of .nat (encodeOffset (S.endVal s d))) :
    ∃ cs c', Run (ringLaunch S v) c cs c' ∧
      c'.pending = [] ∧
      (∀ x ∈ c'.history, ∀ a t, x.event? ≠ some (a, .initiate t)) ∧
      c'.pc = Function.update c.pc (recvGroup d.val s.val)
        (some (.ready (if 0 < S.routeLen s d then .rWaitTail (S.startVal s d) (S.routeLen s d) 0 else .done))) ∧
      c'.mem = c.mem ∧
      (∀ (i : Nat) x, c.history[i]? = some x → c'.history[i]? = some x) ∧
      c.history.length ≤ c'.history.length ∧
      (∀ (i : Nat) x, c.history.length ≤ i → c'.history[i]? = some x →
        x.program? = some (recvGroup d.val s.val)) ∧
      AppendedNoRelease (recvGroup d.val s.val) c.history.length c'.history := by
  let a := recvGroup d.val s.val
  -- Helper: run optional `waitNeZero` + `ldCell` for startOff
  have hStepStart : ∃ cs1 c1, Run (ringLaunch S v) c cs1 c1 ∧
      c1.pending = [] ∧ (∀ x ∈ c1.history, ∀ a' t, x.event? ≠ some (a', .initiate t)) ∧
      c1.pc = Function.update c.pc a (some (.ready (if v.offsetWait then .rWaitEnd (S.startVal s d) else .rLdEnd (S.startVal s d)))) ∧
      c1.mem = c.mem ∧ (∀ (i : Nat) x, c.history[i]? = some x → c1.history[i]? = some x) ∧
      c.history.length ≤ c1.history.length ∧
      (∀ (i : Nat) x, c.history.length ≤ i → c1.history[i]? = some x → x.program? = some a) ∧
      AppendedNoRelease a c.history.length c1.history := by
    -- First pass optional `rWaitStart` -> `rLdStart`
    have hToLd : ∃ cs0 c0, Run (ringLaunch S v) c cs0 c0 ∧
        c0.pending = [] ∧ (∀ x ∈ c0.history, ∀ a' t, x.event? ≠ some (a', .initiate t)) ∧
        c0.pc = Function.update c.pc a (some (.ready .rLdStart)) ∧
        c0.mem = c.mem ∧ (∀ (i : Nat) x, c.history[i]? = some x → c0.history[i]? = some x) ∧
        c.history.length ≤ c0.history.length ∧
        (∀ (i : Nat) x, c.history.length ≤ i → c0.history[i]? = some x → x.program? = some a) ∧
        AppendedNoRelease a c.history.length c0.history := by
      cases hOW : v.offsetWait
      · simp only [hOW] at hAt
        refine ⟨[], c, .nil c, hp, hNoInit, ?_, rfl, fun _ _ h => h, Nat.le_refl _,
          fun i x hge hi => (by rw [List.getElem?_eq_none hge] at hi; cases hi),
          fun k x hge hk _ => (by rw [List.getElem?_eq_none hge] at hk; cases hk)⟩
        funext b; by_cases hb : b = a
        · subst hb; simp [a, hAt]
        · simp [Function.update_of_ne hb]
      · simp only [hOW] at hAt
        have h1 := step_segment_of_ready (S := S) (v := v) hAt
        let c1 : Config RingPC := { c with
          history := c.history ++ [.segment a ∅ ∅]
          pc := Function.update c.pc a (((ringLaunch S v).program a).next .rWaitStart c.mem).cursor }
        have hAt1 : c1.pc a = some (.waiting (waitNeZero a (startOff s.val d.val)) [] (fun _ => .rLdStart)) := by
          simp [c1, ringLaunch, ringProgram, a, recvGroup, s.isLt, d.isLt, ringRecvNext, Next.cursor]
        have h2 := step_fire_wait_symm (S := S) (v := v) hSymm (c := c1) hp
          (fun x hx => by simp [c1] at hx; rcases hx with hx | rfl; exact hNoInit x hx; intro _ _ h; cases h)
          (r := d.val) rfl hAt1 (old := encodeOffset (S.startVal s d))
          (by simp [c1, Machine.count?, hStart]) (by simp [Cmp.holds, encodeOffset])
        refine ⟨[.agent a, .agent a], _, .cons h1 (.cons h2 (.nil _)), hp, ?_, ?_, rfl, ?_, by simp [c1], ?_, ?_⟩
        · intro x hx; simp [c1] at hx
          rcases hx with hx | rfl | rfl
          · exact hNoInit x hx
          · intro _ _ h; cases h
          · intro _ _ h; simp [Occurrence.event?, waitNeZero] at h
        · funext b; by_cases hb : b = a
          · subst hb; dsimp only [c1, a]; simp [Function.update_self]
          · dsimp only [c1, a]; simp [Function.update_of_ne hb]
        · intro i x hi
          have hlt : i < c.history.length := by
            by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at hi; cases hi
          simp only [c1, List.append_assoc]; rw [List.getElem?_append_left hlt]; exact hi
        · intro i x hge hi
          simp only [c1, List.append_assoc] at hi; rw [List.getElem?_append_right hge] at hi
          match hsub : i - c.history.length with
          | 0 | 1 => rw [hsub] at hi; simp at hi; subst hi; rfl
          | _ + 2 => rw [hsub] at hi; simp at hi
        · intro k x hge hk _
          simp only [c1, List.append_assoc] at hk; rw [List.getElem?_append_right hge] at hk
          match hsub : k - c.history.length with
          | 0 => rw [hsub] at hk; simp at hk; subst hk; exact ⟨fun _ h => (by cases h), fun _ _ _ h => (by cases h)⟩
          | 1 =>
            rw [hsub] at hk; simp at hk; subst hk
            refine ⟨fun e he => ?_, fun _ _ _ h => (by cases h)⟩
            simp [Occurrence.event?, waitNeZero] at he; subst he
            simp [eventNoRelease, Event.releaseOf?, Event.bump?, waitNeZero]
          | _ + 2 => rw [hsub] at hk; simp at hk
    obtain ⟨cs0, c0, hR0, hp0, hNI0, hPc0, hMem0, hHist0, hLen0, hProg0, hNR0⟩ := hToLd
    have hAt0 : c0.pc a = some (.ready .rLdStart) := by rw [hPc0, Function.update_self]
    have h1 := step_segment_of_ready (S := S) (v := v) hAt0
    let c1 : Config RingPC := { c0 with
      history := c0.history ++ [.segment a ∅ ∅]
      pc := Function.update c0.pc a (((ringLaunch S v).program a).next .rLdStart c0.mem).cursor }
    have hAt1 : c1.pc a = some (.waiting (ldCell a (startOff s.val d.val) v.offsetLdMode) []
        (fun vs => let sv := decodeOffset (readNatD (vs[0]?.join));
          if v.offsetWait then .rWaitEnd sv else .rLdEnd sv)) := by
      simp [c1, ringLaunch, ringProgram, a, recvGroup, s.isLt, d.isLt, ringRecvNext, Next.cursor]
    have h2 := step_fire_load_symm (S := S) (v := v) hSymm (c := c1) hp0
      (fun x hx => by simp [c1] at hx; rcases hx with hx | rfl; exact hNI0 x hx; intro _ _ h; cases h)
      (r := d.val) rfl hAt1
    have hStep12 : Run (ringLaunch S v) c0 [.agent a, .agent a] _ := .cons h1 (.cons h2 (.nil _))
    refine ⟨cs0 ++ [.agent a, .agent a], _, run_trans hR0 hStep12,
      ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · exact hp0
    · intro x hx; simp [c1] at hx
      rcases hx with hx | rfl | rfl
      · exact hNI0 x hx
      · intro _ _ h; cases h
      · intro _ _ h; simp [Occurrence.event?, ldCell] at h
    · dsimp only [c1]; rw [hPc0]; funext b; by_cases hb : b = a
      · subst hb; simp [hMem0, hStart, readNatD, Function.update_self]
      · simp [Function.update_of_ne hb]
    · exact hMem0
    · intro i x hi
      have h0 := hHist0 i x hi
      have hlt : i < c0.history.length := by
        by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at h0; cases h0
      simp only [c1, List.append_assoc]; rw [List.getElem?_append_left hlt]; exact h0
    · simp only [c1, List.length_append, List.length_singleton]; omega
    · intro i x hge hi
      simp only [c1, List.append_assoc] at hi
      by_cases hlt0 : i < c0.history.length
      · rw [List.getElem?_append_left hlt0] at hi; exact hProg0 i x hge hi
      · rw [List.getElem?_append_right (Nat.not_lt.mp hlt0)] at hi
        match hsub : i - c0.history.length with
        | 0 | 1 => rw [hsub] at hi; simp at hi; subst hi; rfl
        | _ + 2 => rw [hsub] at hi; simp at hi
    · intro k x hge hk hp'
      simp only [c1, List.append_assoc] at hk
      by_cases hlt0 : k < c0.history.length
      · rw [List.getElem?_append_left hlt0] at hk; exact hNR0 k x hge hk hp'
      · rw [List.getElem?_append_right (Nat.not_lt.mp hlt0)] at hk
        match hsub : k - c0.history.length with
        | 0 => rw [hsub] at hk; simp at hk; subst hk; exact ⟨fun _ h => (by cases h), fun _ _ _ h => (by cases h)⟩
        | 1 =>
          rw [hsub] at hk; simp at hk; subst hk
          refine ⟨fun e he => ?_, fun _ _ _ h => (by cases h)⟩
          simp [Occurrence.event?, ldCell] at he; subst he
          simp [eventNoRelease, Event.releaseOf?, Event.bump?, ldCell, AccessKind.writes]
        | _ + 2 => rw [hsub] at hk; simp at hk
  obtain ⟨cs1, c1, hR1, hp1, hNI1, hPc1, hMem1, hHist1, hLen1, hProg1, hNR1⟩ := hStepStart
  -- Second pass: optional `rWaitEnd` -> `rLdEnd`
  have hToLdE : ∃ cs2 c2, Run (ringLaunch S v) c1 cs2 c2 ∧
      c2.pending = [] ∧ (∀ x ∈ c2.history, ∀ a' t, x.event? ≠ some (a', .initiate t)) ∧
      c2.pc = Function.update c1.pc a (some (.ready (.rLdEnd (S.startVal s d)))) ∧
      c2.mem = c1.mem ∧ (∀ (i : Nat) x, c1.history[i]? = some x → c2.history[i]? = some x) ∧
      c1.history.length ≤ c2.history.length ∧
      (∀ (i : Nat) x, c1.history.length ≤ i → c2.history[i]? = some x → x.program? = some a) ∧
      AppendedNoRelease a c1.history.length c2.history := by
    cases hOW : v.offsetWait
    · have hAt1 : c1.pc a = some (.ready (.rLdEnd (S.startVal s d))) := by rw [hPc1, Function.update_self, hOW]; rfl
      refine ⟨[], c1, .nil c1, hp1, hNI1, ?_, rfl, fun _ _ h => h, Nat.le_refl _,
        fun i x hge hi => (by rw [List.getElem?_eq_none hge] at hi; cases hi),
        fun k x hge hk _ => (by rw [List.getElem?_eq_none hge] at hk; cases hk)⟩
      funext b; by_cases hb : b = a
      · subst hb; simp [hAt1]
      · simp [Function.update_of_ne hb]
    · have hAt1 : c1.pc a = some (.ready (.rWaitEnd (S.startVal s d))) := by rw [hPc1, Function.update_self, hOW]; rfl
      have h1 := step_segment_of_ready (S := S) (v := v) hAt1
      let c2 : Config RingPC := { c1 with
        history := c1.history ++ [.segment a ∅ ∅]
        pc := Function.update c1.pc a (((ringLaunch S v).program a).next (.rWaitEnd (S.startVal s d)) c1.mem).cursor }
      have hAt2 : c2.pc a = some (.waiting (waitNeZero a (endOff s.val d.val)) [] (fun _ => .rLdEnd (S.startVal s d))) := by
        simp [c2, ringLaunch, ringProgram, a, recvGroup, s.isLt, d.isLt, ringRecvNext, Next.cursor]
      have h2 := step_fire_wait_symm (S := S) (v := v) hSymm (c := c2) hp1
        (fun x hx => by simp [c2] at hx; rcases hx with hx | rfl; exact hNI1 x hx; intro _ _ h; cases h)
        (r := d.val) rfl hAt2 (old := encodeOffset (S.endVal s d))
        (by simp [c2, hMem1, Machine.count?, hEnd]) (by simp [Cmp.holds, encodeOffset])
      refine ⟨[.agent a, .agent a], _, .cons h1 (.cons h2 (.nil _)), hp1, ?_, ?_, rfl, ?_, by simp [c2], ?_, ?_⟩
      · intro x hx; simp [c2] at hx
        rcases hx with hx | rfl | rfl
        · exact hNI1 x hx
        · intro _ _ h; cases h
        · intro _ _ h; simp [Occurrence.event?, waitNeZero] at h
      · funext b; by_cases hb : b = a
        · subst hb; dsimp only [c2]; simp [Function.update_self]
        · dsimp only [c2]; simp [Function.update_of_ne hb]
      · intro i x hi
        have hlt : i < c1.history.length := by
          by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at hi; cases hi
        simp only [c2, List.append_assoc]; rw [List.getElem?_append_left hlt]; exact hi
      · intro i x hge hi
        simp only [c2, List.append_assoc] at hi; rw [List.getElem?_append_right hge] at hi
        match hsub : i - c1.history.length with
        | 0 | 1 => rw [hsub] at hi; simp at hi; subst hi; rfl
        | _ + 2 => rw [hsub] at hi; simp at hi
      · intro k x hge hk _
        simp only [c2, List.append_assoc] at hk; rw [List.getElem?_append_right hge] at hk
        match hsub : k - c1.history.length with
        | 0 => rw [hsub] at hk; simp at hk; subst hk; exact ⟨fun _ h => (by cases h), fun _ _ _ h => (by cases h)⟩
        | 1 =>
          rw [hsub] at hk; simp at hk; subst hk
          refine ⟨fun e he => ?_, fun _ _ _ h => (by cases h)⟩
          simp [Occurrence.event?, waitNeZero] at he; subst he
          simp [eventNoRelease, Event.releaseOf?, Event.bump?, waitNeZero]
        | _ + 2 => rw [hsub] at hk; simp at hk
  obtain ⟨cs2, c2, hR2, hp2, hNI2, hPc2, hMem2, hHist2, hLen2, hProg2, hNR2⟩ := hToLdE
  -- Finally `rLdEnd`
  have hAt2 : c2.pc a = some (.ready (.rLdEnd (S.startVal s d))) := by rw [hPc2, Function.update_self]
  have h3 := step_segment_of_ready (S := S) (v := v) hAt2
  let c3 : Config RingPC := { c2 with
    history := c2.history ++ [.segment a ∅ ∅]
    pc := Function.update c2.pc a (((ringLaunch S v).program a).next (.rLdEnd (S.startVal s d)) c2.mem).cursor }
  have hAt3 : c3.pc a = some (.waiting (ldCell a (endOff s.val d.val) v.offsetLdMode) []
      (fun vs => let endV := decodeOffset (readNatD (vs[0]?.join));
        let rem := endV - S.startVal s d;
        if 0 < rem then .rWaitTail (S.startVal s d) rem 0 else .done)) := by
    simp [c3, ringLaunch, ringProgram, a, recvGroup, s.isLt, d.isLt, ringRecvNext, Next.cursor]
  have h4 := step_fire_load_symm (S := S) (v := v) hSymm (c := c3) hp2
    (fun x hx => by simp [c3] at hx; rcases hx with hx | rfl; exact hNI2 x hx; intro _ _ h; cases h)
    (r := d.val) rfl hAt3
  have hStep34 : Run (ringLaunch S v) c2 [.agent a, .agent a] _ := .cons h3 (.cons h4 (.nil _))
  refine ⟨cs1 ++ cs2 ++ [.agent a, .agent a], _,
    run_trans (run_trans hR1 hR2) hStep34,
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact hp2
  · intro x hx; simp [c3] at hx
    rcases hx with hx | rfl | rfl
    · exact hNI2 x hx
    · intro _ _ h; cases h
    · intro _ _ h; simp [Occurrence.event?, ldCell] at h
  · dsimp only [c3]; rw [hPc2, hPc1]; funext b; by_cases hb : b = a
    · subst hb; dsimp only [a]; simp [hMem2, hMem1, hEnd, readNatD, RingSchema.endVal, Function.update_self]
    · dsimp only [a] at hb ⊢; simp [Function.update_of_ne hb]
  · change c2.mem = c.mem; rw [hMem2, hMem1]
  · intro i x hi
    have h2' := hHist2 i x (hHist1 i x hi)
    have hlt : i < c2.history.length := by
      by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at h2'; cases h2'
    simp only [c3, List.append_assoc]; rw [List.getElem?_append_left hlt]; exact h2'
  · simp only [c3, List.length_append, List.length_singleton]; omega
  · intro i x hge hi
    simp only [c3, List.append_assoc] at hi
    by_cases hlt2 : i < c2.history.length
    · rw [List.getElem?_append_left hlt2] at hi
      by_cases hlt1 : i < c1.history.length
      · have hSome : c1.history[i]? = some x := by
          cases hci : c1.history[i]? with
          | none => exact absurd (List.getElem?_eq_none_iff.mp hci) (Nat.not_le.mpr hlt1)
          | some y => have hy := hHist2 i y hci; rw [hi] at hy; cases hy; rfl
        exact hProg1 i x hge hSome
      · exact hProg2 i x (Nat.not_lt.mp hlt1) hi
    · rw [List.getElem?_append_right (Nat.not_lt.mp hlt2)] at hi
      match hsub : i - c2.history.length with
      | 0 | 1 => rw [hsub] at hi; simp at hi; subst hi; rfl
      | _ + 2 => rw [hsub] at hi; simp at hi
  · intro k x hge hk hp'
    simp only [c3, List.append_assoc] at hk
    by_cases hlt2 : k < c2.history.length
    · rw [List.getElem?_append_left hlt2] at hk
      by_cases hlt1 : k < c1.history.length
      · have hSome : c1.history[k]? = some x := by
          cases hci : c1.history[k]? with
          | none => exact absurd (List.getElem?_eq_none_iff.mp hci) (Nat.not_le.mpr hlt1)
          | some y => have hy := hHist2 k y hci; rw [hk] at hy; cases hy; rfl
        exact hNR1 k x hge hSome hp'
      · exact hNR2 k x (Nat.not_lt.mp hlt1) hk hp'
    · rw [List.getElem?_append_right (Nat.not_lt.mp hlt2)] at hk
      match hsub : k - c2.history.length with
      | 0 => rw [hsub] at hk; simp at hk; subst hk; exact ⟨fun _ h => (by cases h), fun _ _ _ h => (by cases h)⟩
      | 1 =>
        rw [hsub] at hk; simp at hk; subst hk
        refine ⟨fun e he => ?_, fun _ _ _ h => (by cases h)⟩
        simp [Occurrence.event?, ldCell] at he; subst he
        simp [eventNoRelease, Event.releaseOf?, Event.bump?, ldCell, AccessKind.writes]
      | _ + 2 => rw [hsub] at hk; simp at hk

/-- Execute receiver fields `f .. S.numFields - 1` of round `k` (`rLdField` + `rStOut` pairs). -/
private theorem recv_run_fields {S : RingSchema} {v : RingVariant} (hSymm : v.symmetric = true)
    (s d : Fin S.numRanks) (k : Nat) :
    ∀ n f, f + n = S.numFields → 0 < n →
    ∀ {c : Config RingPC}, c.pending = [] →
      (∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t)) →
      c.pc (recvGroup d.val s.val) = some (.ready (.rLdField (S.startVal s d) (S.routeLen s d) k f)) →
      ∃ cs c', Run (ringLaunch S v) c cs c' ∧
        c'.pending = [] ∧
        (∀ x ∈ c'.history, ∀ a t, x.event? ≠ some (a, .initiate t)) ∧
        c'.pc = Function.update c.pc (recvGroup d.val s.val)
          (some (.ready (.rStHead (S.startVal s d) (S.routeLen s d) k))) ∧
        (∀ p, (∀ fld : Fin S.numFields, f ≤ fld.val → p ≠ S.outAddr d.val (S.startVal s d + k) fld) →
          c'.mem.cell p = c.mem.cell p) ∧
        (∀ fld : Fin S.numFields, f ≤ fld.val →
          c'.mem.cell (S.outAddr d.val (S.startVal s d + k) fld) =
            c.mem.cell (S.slotAddr s.val d.val (k % S.ringCap) fld)) ∧
        (∀ (i : Nat) x, c.history[i]? = some x → c'.history[i]? = some x) ∧
        (∀ fld : Fin S.numFields, f ≤ fld.val →
          ∃ j, c.history.length ≤ j ∧ j < c'.history.length ∧
            c'.history[j]? = some (.issued (recvGroup d.val s.val)
              (ldCell (recvGroup d.val s.val) (S.slotAddr s.val d.val (k % S.ringCap) fld) .plain))) ∧
        (∀ (i : Nat) x, c.history.length ≤ i → c'.history[i]? = some x →
          x.program? = some (recvGroup d.val s.val)) ∧
        AppendedNoRelease (recvGroup d.val s.val) c.history.length c'.history := by
  intro n
  induction n with
  | zero => intro _ _ hpos; omega
  | succ m ih =>
    intro f hfn _ c hp hNI hAt
    let a := recvGroup d.val s.val
    have hf : f < S.numFields := by omega
    let fFin : Fin S.numFields := ⟨f, hf⟩
    -- 4 steps: seg ldField, fire ldField, seg stOut, fire stOut
    have h1 := step_segment_of_ready (S := S) (v := v) hAt
    let c1 : Config RingPC := { c with
      history := c.history ++ [.segment a ∅ ∅]
      pc := Function.update c.pc a (((ringLaunch S v).program a).next (.rLdField (S.startVal s d) (S.routeLen s d) k f) c.mem).cursor }
    have hAt1 : c1.pc a = some (.waiting (ldCell a (S.slotAddr s.val d.val (k % S.ringCap) fFin) .plain) []
        (fun vs => .rStOut (S.startVal s d) (S.routeLen s d) k f (vs[0]?.join.getD (.of .nat 0)))) := by
      simp [c1, ringLaunch, ringProgram, a, recvGroup, s.isLt, d.isLt, ringRecvNext, hf, fFin, Next.cursor]
    have h2 := step_fire_load_symm (S := S) (v := v) hSymm (c := c1) hp
      (fun x hx => by simp [c1] at hx; rcases hx with hx | rfl; exact hNI x hx; intro _ _ h; cases h)
      (S.slotAddr_space s.val d.val (k % S.ringCap) fFin) hAt1
    let valF := c.mem.cell (S.slotAddr s.val d.val (k % S.ringCap) fFin)
    let c2 : Config RingPC := {
      mem := c1.mem
      history := c1.history ++ [.issued a (ldCell a (S.slotAddr s.val d.val (k % S.ringCap) fFin) .plain)]
      pending := c1.pending
      pc := Function.update c1.pc a (some (.ready (.rStOut (S.startVal s d) (S.routeLen s d) k f valF))) }
    have hAt2 : c2.pc a = some (.ready (.rStOut (S.startVal s d) (S.routeLen s d) k f valF)) := by simp [c2]
    have h3 := step_segment_of_ready (S := S) (v := v) hAt2
    let c3 : Config RingPC := { c2 with
      history := c2.history ++ [.segment a ∅ ∅]
      pc := Function.update c2.pc a (((ringLaunch S v).program a).next (.rStOut (S.startVal s d) (S.routeLen s d) k f valF) c2.mem).cursor }
    have hAt3 : c3.pc a = some (.waiting (stCell a (S.outAddr d.val (S.startVal s d + k) fFin) .plain valF) []
        (fun _ => if f + 1 < S.numFields then .rLdField (S.startVal s d) (S.routeLen s d) k (f + 1)
          else .rStHead (S.startVal s d) (S.routeLen s d) k)) := by
      simp [c3, ringLaunch, ringProgram, a, recvGroup, s.isLt, d.isLt, ringRecvNext, hf, fFin, Next.cursor]
    have h4 := step_fire_store_symm (S := S) (v := v) hSymm (c := c3) hp
      (fun x hx => by
        simp [c3, c2, c1] at hx
        rcases hx with hx | rfl | rfl | rfl
        · exact hNI x hx
        · intro _ _ h; cases h
        · intro _ _ h; simp [Occurrence.event?, ldCell] at h
        · intro _ _ h; cases h)
      (S.outAddr_space d.val (S.startVal s d + k) fFin) hAt3
    let c4 : Config RingPC := {
      mem := c3.mem.putCell (S.outAddr d.val (S.startVal s d + k) fFin) valF
      history := c3.history ++ [.issued a (stCell a (S.outAddr d.val (S.startVal s d + k) fFin) .plain valF)]
      pending := c3.pending
      pc := Function.update c3.pc a (some (.ready (if f + 1 < S.numFields then .rLdField (S.startVal s d) (S.routeLen s d) k (f + 1)
        else .rStHead (S.startVal s d) (S.routeLen s d) k))) }
    have hRStep : Run (ringLaunch S v) c [.agent a, .agent a, .agent a, .agent a] c4 :=
      .cons h1 (.cons h2 (.cons h3 (.cons h4 (.nil _))))
    have hNI4 : ∀ x ∈ c4.history, ∀ a' t, x.event? ≠ some (a', .initiate t) := by
      intro x hx; simp [c4, c3, c2, c1] at hx
      rcases hx with hx | rfl | rfl | rfl | rfl
      · exact hNI x hx
      · intro _ _ h; cases h
      · intro _ _ h; simp [Occurrence.event?, ldCell] at h
      · intro _ _ h; cases h
      · intro _ _ h; simp [Occurrence.event?, stCell] at h
    have hHist4 : ∀ (i : Nat) x, c.history[i]? = some x → c4.history[i]? = some x := by
      intro i x hi
      have hlt : i < c.history.length := by
        by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at hi; cases hi
      simp only [c4, c3, c2, c1, List.append_assoc]; rw [List.getElem?_append_left hlt]; exact hi
    have hOcc4 : c.history.length + 1 < c4.history.length ∧
        c4.history[c.history.length + 1]? = some (.issued a (ldCell a (S.slotAddr s.val d.val (k % S.ringCap) fFin) .plain)) := by
      refine ⟨by simp [c4, c3, c2, c1], ?_⟩
      simp only [c4, c3, c2, c1, List.append_assoc]
      rw [List.getElem?_append_right (by omega)]; rw [Nat.add_sub_cancel_left]; rfl
    have hProg4 : ∀ (i : Nat) x, c.history.length ≤ i → c4.history[i]? = some x → x.program? = some a := by
      intro i x hge hi
      simp only [c4, c3, c2, c1, List.append_assoc] at hi
      rw [List.getElem?_append_right hge] at hi
      match hsub : i - c.history.length with
      | 0 | 1 | 2 | 3 => rw [hsub] at hi; simp at hi; subst hi; rfl
      | _ + 4 => rw [hsub] at hi; simp at hi
    have hNR4 : AppendedNoRelease a c.history.length c4.history := by
      intro k' x hge hk' _
      simp only [c4, c3, c2, c1, List.append_assoc] at hk'
      rw [List.getElem?_append_right hge] at hk'
      match hsub : k' - c.history.length with
      | 0 | 2 => rw [hsub] at hk'; simp at hk'; subst hk'; exact ⟨fun _ h => (by cases h), fun _ _ _ h => (by cases h)⟩
      | 1 =>
        rw [hsub] at hk'; simp at hk'; subst hk'
        refine ⟨fun e he => ?_, fun _ _ _ h => (by cases h)⟩
        simp [Occurrence.event?, ldCell] at he; subst he
        simp [eventNoRelease, Event.releaseOf?, Event.bump?, ldCell, AccessKind.writes]
      | 3 =>
        rw [hsub] at hk'; simp at hk'; subst hk'
        refine ⟨fun e he => ?_, fun _ _ _ h => (by cases h)⟩
        simp [Occurrence.event?, stCell] at he; subst he
        simp [eventNoRelease, Event.releaseOf?, modeNoRelease, Event.bump?, stCell, AccessKind.writes]
      | _ + 4 => rw [hsub] at hk'; simp at hk'
    cases m with
    | zero =>
      have hNotNext : ¬ (f + 1 < S.numFields) := by omega
      refine ⟨_, c4, hRStep, hp, hNI4, ?_, ?_, ?_, hHist4, ?_, hProg4, hNR4⟩
      · funext b; by_cases hb : b = a
        · subst hb; dsimp only [c4, c3, c2, c1, a]; simp [hNotNext, Function.update_self]
        · dsimp only [c4, c3, c2, c1, a] at hb ⊢; simp [Function.update_of_ne hb]
      · intro p hne
        change (c.mem.putCell (S.outAddr d.val (S.startVal s d + k) fFin) valF).cell p = _
        rw [DistState.cell_putCell_ne _ (hne fFin (Nat.le_refl _))]
      · intro fld hge
        have hEq : fld = fFin := Fin.ext (by dsimp only [fFin]; have := fld.isLt; omega)
        subst hEq; exact DistState.cell_putCell _ _ _
      · intro fld hge
        have hEq : fld = fFin := Fin.ext (by dsimp only [fFin]; have := fld.isLt; omega)
        subst hEq; exact ⟨c.history.length + 1, by omega, hOcc4.1, hOcc4.2⟩
    | succ m' =>
      have hNext : f + 1 < S.numFields := by omega
      have hAt4 : c4.pc a = some (.ready (.rLdField (S.startVal s d) (S.routeLen s d) k (f + 1))) := by
        simp [c4, hNext]
      obtain ⟨cs5, c5, hR5, hp5, hNI5, hPc5, hMem5, hOut5, hHist5, hOcc5, hProg5, hNR5⟩ :=
        ih (f + 1) (by omega) (Nat.succ_pos _) (c := c4) hp hNI4 hAt4
      have hLen45 : c4.history.length ≤ c5.history.length := by
        obtain ⟨j, hj1, hj2, _⟩ := hOcc5 ⟨f + 1, hNext⟩ (by simp); omega
      refine ⟨_ ++ cs5, c5, run_trans hRStep hR5, hp5, hNI5, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · rw [hPc5]; funext b; by_cases hb : b = a
        · subst hb; dsimp only [c4, c3, c2, c1, a]; simp [Function.update_self]
        · dsimp only [c4, c3, c2, c1, a]; simp [Function.update_of_ne hb]
      · intro p hne
        rw [hMem5 p (fun fld hge => hne fld (by omega))]
        change (c.mem.putCell (S.outAddr d.val (S.startVal s d + k) fFin) valF).cell p = _
        rw [DistState.cell_putCell_ne _ (hne fFin (Nat.le_refl _))]
      · intro fld hge
        by_cases hEq : fld.val = f
        · have hF : fld = fFin := Fin.ext hEq
          subst hF
          rw [hMem5 _ (fun fld' hge' heq => by
                obtain ⟨_, _, hfEq⟩ := S.outAddr_inj heq
                have : f = fld'.val := congrArg Fin.val hfEq
                omega)]
          exact DistState.cell_putCell _ _ _
        · rw [hOut5 fld (by omega)]
          change (c.mem.putCell (S.outAddr d.val (S.startVal s d + k) fFin) valF).cell _ = _
          rw [DistState.cell_putCell_ne _ (S.slotAddr_ne_outAddr _ _ _ _ _ _ _)]
      · intro i x hi; exact hHist5 i x (hHist4 i x hi)
      · intro fld hge
        by_cases hEq : fld.val = f
        · have hF : fld = fFin := Fin.ext hEq
          subst hF
          exact ⟨c.history.length + 1, by omega, by omega, hHist5 _ _ hOcc4.2⟩
        · obtain ⟨j, hj1, hj2, hjAt⟩ := hOcc5 fld (by omega)
          have hLen4 : c.history.length ≤ c4.history.length := by omega
          exact ⟨j, by omega, hj2, hjAt⟩
      · intro i x hge hi
        by_cases hlt4 : i < c4.history.length
        · have hSome : c4.history[i]? = some x := by
            cases hci : c4.history[i]? with
            | none => exact absurd (List.getElem?_eq_none_iff.mp hci) (Nat.not_le.mpr hlt4)
            | some y => have hy := hHist5 i y hci; rw [hi] at hy; cases hy; rfl
          exact hProg4 i x hge hSome
        · exact hProg5 i x (Nat.not_lt.mp hlt4) hi
      · intro k' x hge hk' hp'
        by_cases hlt4 : k' < c4.history.length
        · have hSome : c4.history[k']? = some x := by
            cases hci : c4.history[k']? with
            | none => exact absurd (List.getElem?_eq_none_iff.mp hci) (Nat.not_le.mpr hlt4)
            | some y => have hy := hHist5 k' y hci; rw [hk'] at hy; cases hy; rfl
          exact hNR4 k' x hge hSome hp'
        · exact hNR5 k' x (Nat.not_lt.mp hlt4) hk' hp'

/-- Execute one receiver round `k` (`rWaitTail k`, all fields, `rStHead k`) when `tailAddr ≥ k + 1`. -/
private theorem recv_run_one_round {S : RingSchema} {v : RingVariant} (hSymm : v.symmetric = true)
    {c : Config RingPC} (hp : c.pending = [])
    (hNoInit : ∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t))
    (s d : Fin S.numRanks) (k : Nat) (hk : k < S.routeLen s d)
    (hAt : c.pc (recvGroup d.val s.val) = some (.ready (.rWaitTail (S.startVal s d) (S.routeLen s d) k)))
    (tv : Nat) (hTailMem : c.mem.cell (tailAddr s.val d.val) = .of .nat tv) (hTailGe : k + 1 ≤ tv) :
    ∃ cs c', Run (ringLaunch S v) c cs c' ∧
      c'.pending = [] ∧
      (∀ x ∈ c'.history, ∀ a t, x.event? ≠ some (a, .initiate t)) ∧
      c'.pc = Function.update c.pc (recvGroup d.val s.val)
        (some (.ready (if k + 1 < S.routeLen s d then .rWaitTail (S.startVal s d) (S.routeLen s d) (k + 1) else .done))) ∧
      (∀ p, p ≠ headAddr s.val d.val →
        (∀ fld : Fin S.numFields, p ≠ S.outAddr d.val (S.startVal s d + k) fld) →
        c'.mem.cell p = c.mem.cell p) ∧
      c'.mem.cell (headAddr s.val d.val) = .of .nat (k + 1) ∧
      (∀ fld : Fin S.numFields,
        c'.mem.cell (S.outAddr d.val (S.startVal s d + k) fld) =
          c.mem.cell (S.slotAddr s.val d.val (k % S.ringCap) fld)) ∧
      (∀ (i : Nat) x, c.history[i]? = some x → c'.history[i]? = some x) ∧
      (∀ fld : Fin S.numFields,
        ∃ j, c.history.length ≤ j ∧ j < c'.history.length ∧
          c'.history[j]? = some (.issued (recvGroup d.val s.val)
            (ldCell (recvGroup d.val s.val) (S.slotAddr s.val d.val (k % S.ringCap) fld) .plain))) ∧
      (∀ (i : Nat) x, c.history.length ≤ i → c'.history[i]? = some x →
        x.program? = some (recvGroup d.val s.val)) ∧
      (modeNoRelease v.headMode = true → AppendedNoRelease (recvGroup d.val s.val) c.history.length c'.history) := by
  let a := recvGroup d.val s.val
  -- Stage 1: waitTail k
  have h1 := step_segment_of_ready (S := S) (v := v) hAt
  let c1 : Config RingPC := { c with
    history := c.history ++ [.segment a ∅ ∅]
    pc := Function.update c.pc a (((ringLaunch S v).program a).next (.rWaitTail (S.startVal s d) (S.routeLen s d) k) c.mem).cursor }
  have hAt1 : c1.pc a = some (.waiting (waitGe a (tailAddr s.val d.val) (k + 1)) []
      (fun _ => if 0 < S.numFields then .rLdField (S.startVal s d) (S.routeLen s d) k 0
        else .rStHead (S.startVal s d) (S.routeLen s d) k)) := by
    simp [c1, ringLaunch, ringProgram, a, recvGroup, s.isLt, d.isLt, ringRecvNext, Next.cursor]
  have h2 := step_fire_wait_symm (S := S) (v := v) hSymm (c := c1) hp
    (fun x hx => by simp [c1] at hx; rcases hx with hx | rfl; exact hNoInit x hx; intro _ _ h; cases h)
    (r := d.val) rfl hAt1 (old := tv) (by simp [c1, Machine.count?, hTailMem]) hTailGe
  let c2 : Config RingPC := {
    mem := c1.mem
    history := c1.history ++ [.issued a (waitGe a (tailAddr s.val d.val) (k + 1))]
    pending := c1.pending
    pc := Function.update c1.pc a (some (.ready (if 0 < S.numFields then .rLdField (S.startVal s d) (S.routeLen s d) k 0
      else .rStHead (S.startVal s d) (S.routeLen s d) k))) }
  have hR12 : Run (ringLaunch S v) c [.agent a, .agent a] c2 := .cons h1 (.cons h2 (.nil _))
  have hNI2 : ∀ x ∈ c2.history, ∀ a' t, x.event? ≠ some (a', .initiate t) := by
    intro x hx; simp [c2, c1] at hx
    rcases hx with hx | rfl | rfl
    · exact hNoInit x hx
    · intro _ _ h; cases h
    · intro _ _ h; simp [Occurrence.event?, waitGe] at h
  have hHist2 : ∀ (i : Nat) x, c.history[i]? = some x → c2.history[i]? = some x := by
    intro i x hi
    have hlt : i < c.history.length := by
      by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at hi; cases hi
    simp only [c2, c1, List.append_assoc]; rw [List.getElem?_append_left hlt]; exact hi
  have hProg2 : ∀ (i : Nat) x, c.history.length ≤ i → c2.history[i]? = some x → x.program? = some a := by
    intro i x hge hi
    simp only [c2, c1, List.append_assoc] at hi; rw [List.getElem?_append_right hge] at hi
    match hsub : i - c.history.length with
    | 0 | 1 => rw [hsub] at hi; simp at hi; subst hi; rfl
    | _ + 2 => rw [hsub] at hi; simp at hi
  have hNR2 : AppendedNoRelease a c.history.length c2.history := by
    intro k' x hge hk' _
    simp only [c2, c1, List.append_assoc] at hk'; rw [List.getElem?_append_right hge] at hk'
    match hsub : k' - c.history.length with
    | 0 => rw [hsub] at hk'; simp at hk'; subst hk'; exact ⟨fun _ h => (by cases h), fun _ _ _ h => (by cases h)⟩
    | 1 =>
      rw [hsub] at hk'; simp at hk'; subst hk'
      refine ⟨fun e he => ?_, fun _ _ _ h => (by cases h)⟩
      simp [Occurrence.event?, waitGe] at he; subst he
      simp [eventNoRelease, Event.releaseOf?, Event.bump?, waitGe]
    | _ + 2 => rw [hsub] at hk'; simp at hk'
  -- Stage 2: run all fields `0 .. S.numFields - 1`
  have hAfterF : ∃ cs3 c3, Run (ringLaunch S v) c2 cs3 c3 ∧
      c3.pending = [] ∧ (∀ x ∈ c3.history, ∀ a' t, x.event? ≠ some (a', .initiate t)) ∧
      c3.pc = Function.update c2.pc a (some (.ready (.rStHead (S.startVal s d) (S.routeLen s d) k))) ∧
      (∀ p, (∀ fld : Fin S.numFields, p ≠ S.outAddr d.val (S.startVal s d + k) fld) →
        c3.mem.cell p = c2.mem.cell p) ∧
      (∀ fld : Fin S.numFields,
        c3.mem.cell (S.outAddr d.val (S.startVal s d + k) fld) =
          c2.mem.cell (S.slotAddr s.val d.val (k % S.ringCap) fld)) ∧
      (∀ (i : Nat) x, c2.history[i]? = some x → c3.history[i]? = some x) ∧
      c2.history.length ≤ c3.history.length ∧
      (∀ fld : Fin S.numFields,
        ∃ j, c2.history.length ≤ j ∧ j < c3.history.length ∧
          c3.history[j]? = some (.issued a (ldCell a (S.slotAddr s.val d.val (k % S.ringCap) fld) .plain))) ∧
      (∀ (i : Nat) x, c2.history.length ≤ i → c3.history[i]? = some x → x.program? = some a) ∧
      AppendedNoRelease a c2.history.length c3.history := by
    by_cases hnf : 0 < S.numFields
    · have hAtF : c2.pc a = some (.ready (.rLdField (S.startVal s d) (S.routeLen s d) k 0)) := by simp [c2, hnf]
      obtain ⟨cs3, c3, hR3, hp3, hNI3, hPc3, hMem3, hOut3, hHist3, hOcc3, hProg3, hNR3⟩ :=
        recv_run_fields hSymm s d k S.numFields 0 (Nat.zero_add _) hnf (c := c2) hp hNI2 hAtF
      have hLen3 : c2.history.length ≤ c3.history.length := by
        obtain ⟨j, hj1, hj2, _⟩ := hOcc3 ⟨0, hnf⟩ (Nat.zero_le _); omega
      exact ⟨cs3, c3, hR3, hp3, hNI3, hPc3,
        fun p hne => hMem3 p (fun fld _ => hne fld),
        fun fld => hOut3 fld (Nat.zero_le _), hHist3, hLen3,
        fun fld => hOcc3 fld (Nat.zero_le _), hProg3, hNR3⟩
    · have hAtH : c2.pc a = some (.ready (.rStHead (S.startVal s d) (S.routeLen s d) k)) := by simp [c2, hnf]
      refine ⟨[], c2, .nil c2, hp, hNI2, ?_, fun _ _ => rfl, fun fld => absurd fld.isLt (by omega),
        fun _ _ h => h, Nat.le_refl _, fun fld => absurd fld.isLt (by omega),
        fun i x hge hi => (by rw [List.getElem?_eq_none hge] at hi; cases hi),
        fun k' x hge hk' _ => (by rw [List.getElem?_eq_none hge] at hk'; cases hk')⟩
      funext b; by_cases hb : b = a
      · subst hb; simp [hAtH]
      · simp [Function.update_of_ne hb]
  obtain ⟨cs3, c3, hR3, hp3, hNI3, hPc3, hMem3, hOut3, hHist3, hLen3, hOcc3, hProg3, hNR3⟩ := hAfterF
  -- Stage 3: publish `headAddr s d := k + 1` in mode `v.headMode`
  have hAt3 : c3.pc a = some (.ready (.rStHead (S.startVal s d) (S.routeLen s d) k)) := by rw [hPc3, Function.update_self]
  have h4 := step_segment_of_ready (S := S) (v := v) hAt3
  let c4 : Config RingPC := { c3 with
    history := c3.history ++ [.segment a ∅ ∅]
    pc := Function.update c3.pc a (((ringLaunch S v).program a).next (.rStHead (S.startVal s d) (S.routeLen s d) k) c3.mem).cursor }
  have hAt4 : c4.pc a = some (.waiting (stNat a (headAddr s.val d.val) v.headMode (k + 1)) []
      (fun _ => if k + 1 < S.routeLen s d then .rWaitTail (S.startVal s d) (S.routeLen s d) (k + 1) else .done)) := by
    simp [c4, ringLaunch, ringProgram, a, recvGroup, s.isLt, d.isLt, ringRecvNext, Next.cursor]
  have h5 := step_fire_store_symm (S := S) (v := v) hSymm (c := c4) hp3
    (fun x hx => by simp [c4] at hx; rcases hx with hx | rfl; exact hNI3 x hx; intro _ _ h; cases h)
    (r := d.val) rfl hAt4
  have hLen12 : c.history.length ≤ c2.history.length := by simp [c2, c1]
  have hStep45 : Run (ringLaunch S v) c3 [.agent a, .agent a] _ := .cons h4 (.cons h5 (.nil _))
  refine ⟨[.agent a, .agent a] ++ cs3 ++ [.agent a, .agent a], _,
    run_trans (run_trans hR12 hR3) hStep45,
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact hp3
  · intro x hx; simp [c4] at hx
    rcases hx with hx | rfl | rfl
    · exact hNI3 x hx
    · intro _ _ h; cases h
    · intro _ _ h; simp [Occurrence.event?, stNat, stCell] at h
  · dsimp only [c4]; rw [hPc3]; funext b; by_cases hb : b = a
    · subst hb; dsimp only [c2, c1, a]; simp [Function.update_self]
    · dsimp only [c2, c1, a]; simp [Function.update_of_ne hb]
  · intro p hneH hneOut
    change (c3.mem.putCell (headAddr s.val d.val) _).cell p = c.mem.cell p
    rw [DistState.cell_putCell_ne _ hneH, hMem3 p hneOut]
  · change (c3.mem.putCell (headAddr s.val d.val) _).cell _ = _; exact DistState.cell_putCell _ _ _
  · intro fld
    change (c3.mem.putCell (headAddr s.val d.val) _).cell _ = _
    rw [DistState.cell_putCell_ne _ (fun heq => S.outAddr_not_control d.val _ fld (heq ▸ isControlAddr_headAddr s.val d.val))]
    exact hOut3 fld
  · intro i x hi
    have h3' := hHist3 i x (hHist2 i x hi)
    have hlt : i < c3.history.length := by
      by_contra hge; rw [List.getElem?_eq_none (Nat.not_lt.mp hge)] at h3'; cases h3'
    simp only [c4, List.append_assoc]; rw [List.getElem?_append_left hlt]; exact h3'
  · intro fld
    obtain ⟨j, hj1, hj2, hjAt⟩ := hOcc3 fld
    refine ⟨j, by omega, by simp [c4]; omega, ?_⟩
    simp only [c4, List.append_assoc]; rw [List.getElem?_append_left hj2]; exact hjAt
  · intro i x hge hi
    simp only [c4, List.append_assoc] at hi
    by_cases hlt3 : i < c3.history.length
    · rw [List.getElem?_append_left hlt3] at hi
      by_cases hlt2 : i < c2.history.length
      · have hSome : c2.history[i]? = some x := by
          cases hci : c2.history[i]? with
          | none => exact absurd (List.getElem?_eq_none_iff.mp hci) (Nat.not_le.mpr hlt2)
          | some y => have hy := hHist3 i y hci; rw [hi] at hy; cases hy; rfl
        exact hProg2 i x hge hSome
      · exact hProg3 i x (Nat.not_lt.mp hlt2) hi
    · rw [List.getElem?_append_right (Nat.not_lt.mp hlt3)] at hi
      match hsub : i - c3.history.length with
      | 0 | 1 => rw [hsub] at hi; simp at hi; subst hi; rfl
      | _ + 2 => rw [hsub] at hi; simp at hi
  · intro hModeNR k' x hge hk' hp'
    simp only [c4, List.append_assoc] at hk'
    by_cases hlt3 : k' < c3.history.length
    · rw [List.getElem?_append_left hlt3] at hk'
      by_cases hlt2 : k' < c2.history.length
      · have hSome : c2.history[k']? = some x := by
          cases hci : c2.history[k']? with
          | none => exact absurd (List.getElem?_eq_none_iff.mp hci) (Nat.not_le.mpr hlt2)
          | some y => have hy := hHist3 k' y hci; rw [hk'] at hy; cases hy; rfl
        exact hNR2 k' x hge hSome hp'
      · exact hNR3 k' x (Nat.not_lt.mp hlt2) hk' hp'
    · rw [List.getElem?_append_right (Nat.not_lt.mp hlt3)] at hk'
      match hsub : k' - c3.history.length with
      | 0 => rw [hsub] at hk'; simp at hk'; subst hk'; exact ⟨fun _ h => (by cases h), fun _ _ _ h => (by cases h)⟩
      | 1 =>
        rw [hsub] at hk'; simp at hk'; subst hk'
        refine ⟨fun e he => ?_, fun _ _ _ h => (by cases h)⟩
        simp [Occurrence.event?, stNat] at he; subst he
        simp [eventNoRelease, Event.releaseOf?, Event.bump?, stNat, stCell, AccessKind.writes, hModeNR]
      | _ + 2 => rw [hsub] at hk'; simp at hk'

/-- Finish a complete route `(s, d)` (both `senderGroup s d` and `recvGroup d s` reach `none`)
by alternating 1 round of sender + 1 round of receiver (works for ANY `v` with `symmetric = true`,
`tailLeader = true`, regardless of `offsetWait` or `roomWait` or `ringCap ≥ 1`!), preserving all
other agents' PCs and all memory cells outside route `(s, d)`! -/
private theorem run_route_complete_alternating {S : RingSchema} {v : RingVariant}
    (hSymm : v.symmetric = true) (hTail : v.tailLeader = true)
    {c : Config RingPC} (hp : c.pending = [])
    (hNoInit : ∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t))
    (s d : Fin S.numRanks)
    (hAtS : c.pc (senderGroup s.val d.val) = some (.ready .sStartOff))
    (hAtR : c.pc (recvGroup d.val s.val) = some (.ready (if v.offsetWait then .rWaitStart else .rLdStart))) :
    ∃ cs c', Run (ringLaunch S v) c cs c' ∧
      c'.pending = [] ∧
      (∀ x ∈ c'.history, ∀ a t, x.event? ≠ some (a, .initiate t)) ∧
      c'.pc (senderGroup s.val d.val) = none ∧
      c'.pc (recvGroup d.val s.val) = none ∧
      (∀ a, a ≠ senderGroup s.val d.val → a ≠ recvGroup d.val s.val → c'.pc a = c.pc a) ∧
      (∀ p, ¬ IsControlAddr p →
        (∀ slot fld, p ≠ S.slotAddr s.val d.val slot fld) →
        (∀ r, r < S.routeLen s d → ∀ fld, p ≠ S.outAddr d.val (S.startVal s d + r) fld) →
        c'.mem.cell p = c.mem.cell p) := by
  let sA := senderGroup s.val d.val
  let rA := recvGroup d.val s.val
  have hSR : sA ≠ rA := senderGroup_ne_recvGroup _ _ _ _
  -- 1. Sender header
  obtain ⟨cs1, c1, hR1, hp1, hNI1, hPc1, hMem1, _, _⟩ := sender_run_header hSymm hp hNoInit s d hAtS
  have hAtR1 : c1.pc rA = some (.ready (if v.offsetWait then .rWaitStart else .rLdStart)) := by
    rw [hPc1, Function.update_of_ne hSR.symm]; exact hAtR
  have hSt1 : c1.mem.cell (startOff s.val d.val) = .of .nat (encodeOffset (S.startVal s d)) := by
    rw [hMem1, DistState.cell_putCell_ne _ (by simp [startOff, endOff]), DistState.cell_putCell]
  have hEn1 : c1.mem.cell (endOff s.val d.val) = .of .nat (encodeOffset (S.endVal s d)) := by
    rw [hMem1, DistState.cell_putCell]
  -- 2. Receiver header
  obtain ⟨cs2, c2, hR2, hp2, hNI2, hPc2, hMem2, _, _, _, _⟩ :=
    recv_run_header hSymm hp1 hNI1 s d hAtR1 hSt1 hEn1
  -- 3. Alternate rounds `k = 0 .. S.routeLen s d - 1`
  have hAlt : ∀ n k0, k0 + n = S.routeLen s d →
      ∀ {u : Config RingPC}, u.pending = [] →
        (∀ x ∈ u.history, ∀ a t, x.event? ≠ some (a, .initiate t)) →
        u.pc sA = some (.ready (if k0 < S.routeLen s d then senderEnterRound S v k0 else .done)) →
        u.pc rA = some (.ready (if k0 < S.routeLen s d then .rWaitTail (S.startVal s d) (S.routeLen s d) k0 else .done)) →
        (0 < k0 → u.mem.cell (headAddr s.val d.val) = .of .nat k0) →
        ∃ cs' u', Run (ringLaunch S v) u cs' u' ∧
          u'.pending = [] ∧
          (∀ x ∈ u'.history, ∀ a t, x.event? ≠ some (a, .initiate t)) ∧
          u'.pc sA = some (.ready .done) ∧
          u'.pc rA = some (.ready .done) ∧
          (∀ a, a ≠ sA → a ≠ rA → u'.pc a = u.pc a) ∧
          (∀ p, ¬ IsControlAddr p →
            (∀ slot fld, p ≠ S.slotAddr s.val d.val slot fld) →
            (∀ r, r < S.routeLen s d → ∀ fld, p ≠ S.outAddr d.val (S.startVal s d + r) fld) →
            u'.mem.cell p = u.mem.cell p) := by
    intro n
    induction n with
    | zero =>
      intro k0 hEq u hpu hNIu hSu hRu _
      have hNotLt : ¬ (k0 < S.routeLen s d) := by omega
      simp only [if_neg hNotLt] at hSu hRu
      exact ⟨[], u, .nil u, hpu, hNIu, hSu, hRu, fun _ _ _ => rfl, fun _ _ _ _ => rfl⟩
    | succ m ih =>
      intro k0 hEq u hpu hNIu hSu hRu hHeadu
      have hk0 : k0 < S.routeLen s d := by omega
      simp only [if_pos hk0] at hSu hRu
      obtain ⟨csS, u1, hRS, hpS, hNIS, hPcS, hMemS, hTailS, _, _, _, _⟩ :=
        sender_run_one_round hSymm hTail hpu hNIu s d k0 hk0 hSu
          (fun _ hCap => ⟨k0, hHeadu (by have := S.hCap; omega), by have := S.hCap; omega⟩)
      have hRu1 : u1.pc rA = some (.ready (.rWaitTail (S.startVal s d) (S.routeLen s d) k0)) := by
        rw [hPcS, Function.update_of_ne hSR.symm]; exact hRu
      obtain ⟨csR, u2, hRR, hpR, hNIR, hPcR, hMemR, hHeadR, _, _, _, _, _⟩ :=
        recv_run_one_round hSymm hpS hNIS s d k0 hk0 hRu1 (k0 + 1) hTailS (Nat.le_refl _)
      have hSu2 : u2.pc sA = some (.ready (if k0 + 1 < S.routeLen s d then senderEnterRound S v (k0 + 1) else .done)) := by
        rw [hPcR, Function.update_of_ne hSR, hPcS, Function.update_self]
      have hRu2 : u2.pc rA = some (.ready (if k0 + 1 < S.routeLen s d then .rWaitTail (S.startVal s d) (S.routeLen s d) (k0 + 1) else .done)) := by
        rw [hPcR, Function.update_self]
      obtain ⟨csRest, u3, hRRest, hp3, hNI3, hS3, hR3, hOther3, hMem3⟩ :=
        ih (k0 + 1) (by omega) hpR hNIR hSu2 hRu2 (fun _ => hHeadR)
      refine ⟨csS ++ csR ++ csRest, u3, run_trans (run_trans hRS hRR) hRRest,
        hp3, hNI3, hS3, hR3, ?_, ?_⟩
      · intro a haS haR
        rw [hOther3 a haS haR, hPcR, Function.update_of_ne haR, hPcS, Function.update_of_ne haS]
      · intro p hCtrl hSl hOut
        rw [hMem3 p hCtrl hSl hOut,
          hMemR p (fun heq => hCtrl (heq ▸ isControlAddr_headAddr _ _)) (fun fld => hOut k0 hk0 fld),
          hMemS p (fun heq => hCtrl (heq ▸ isControlAddr_tailAddr _ _)) (fun fld => hSl _ fld)]
  have hS2 : c2.pc sA = some (.ready (if 0 < S.routeLen s d then senderEnterRound S v 0 else .done)) := by
    rw [hPc2, Function.update_of_ne hSR, hPc1, Function.update_self]
  have hR2' : c2.pc rA = some (.ready (if 0 < S.routeLen s d then .rWaitTail (S.startVal s d) (S.routeLen s d) 0 else .done)) := by
    rw [hPc2, Function.update_self]
  obtain ⟨cs3, c3, hR3, hp3, hNI3, hS3, hR3', hOther3, hMem3⟩ :=
    hAlt (S.routeLen s d) 0 (Nat.zero_add _) hp2 hNI2 hS2 hR2' (fun h => by omega)
  -- 4. Finish both `.done` steps
  have hDoneS := step_done_of_ready (S := S) (v := v) hS3
    (by simp [ringLaunch, ringProgram, sA, senderGroup, s.isLt, d.isLt, ringSenderNext])
  let c4 : Config RingPC := { c3 with
    history := c3.history ++ [.segment sA ∅ ∅]
    pc := Function.update c3.pc sA none }
  have hR4 : c4.pc rA = some (.ready .done) := by
    simp [c4, Function.update_of_ne hSR.symm, hR3']
  have hDoneR := step_done_of_ready (S := S) (v := v) hR4
    (by simp [ringLaunch, ringProgram, rA, recvGroup, s.isLt, d.isLt, ringRecvNext])
  have hStepDone : Run (ringLaunch S v) c3 [.agent sA, .agent rA] _ := .cons hDoneS (.cons hDoneR (.nil _))
  refine ⟨cs1 ++ cs2 ++ cs3 ++ [.agent sA, .agent rA], _,
    run_trans (run_trans (run_trans hR1 hR2) hR3) hStepDone,
    ?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact hp3
  · intro x hx; simp [c4] at hx
    rcases hx with hx | rfl | rfl
    · exact hNI3 x hx
    · intro _ _ h; cases h
    · intro _ _ h; cases h
  · dsimp only [c4]; rw [Function.update_of_ne hSR]; dsimp only [sA]; simp [Function.update_self]
  · dsimp only [c4, rA]; simp [Function.update_self]
  · intro a haS haR
    dsimp only [c4]
    rw [Function.update_of_ne haR, Function.update_of_ne haS, hOther3 a haS haR, hPc2,
      Function.update_of_ne haR, hPc1, Function.update_of_ne haS]
  · intro p hCtrl hSl hOut
    change c3.mem.cell p = c.mem.cell p
    rw [hMem3 p hCtrl hSl hOut, hMem2, hMem1,
      DistState.cell_putCell_ne _ (fun heq => hCtrl (by rw [heq]; exact isControlAddr_endOff _ _)),
      DistState.cell_putCell_ne _ (fun heq => hCtrl (by rw [heq]; exact isControlAddr_startOff _ _))]

/-- Finish a list of distinct routes `(s, d)` (each ≠ `(s₀, d₀)`) starting from a config where all
routes in the list are still at their initial ready PCs, preserving `S.outAddr d₀ (S.startVal s₀ d₀) f0`! -/
private theorem run_route_list_complete {S : RingSchema} {v : RingVariant}
    (hSymm : v.symmetric = true) (hTail : v.tailLeader = true)
    (s₀ d₀ : Fin S.numRanks) (hPos : 0 < S.routeLen s₀ d₀) (f0 : Fin S.numFields) :
    ∀ (routes : List (Fin S.numRanks × Fin S.numRanks)),
      routes.Nodup →
      (∀ p ∈ routes, p ≠ (s₀, d₀)) →
      ∀ {c : Config RingPC}, c.pending = [] →
        (∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t)) →
        (∀ p ∈ routes,
          c.pc (senderGroup p.1.val p.2.val) = some (.ready .sStartOff) ∧
          c.pc (recvGroup p.2.val p.1.val) = some (.ready (if v.offsetWait then .rWaitStart else .rLdStart))) →
        ∃ cs c', Run (ringLaunch S v) c cs c' ∧
          c'.pending = [] ∧
          (∀ x ∈ c'.history, ∀ a t, x.event? ≠ some (a, .initiate t)) ∧
          (∀ p ∈ routes, c'.pc (senderGroup p.1.val p.2.val) = none ∧ c'.pc (recvGroup p.2.val p.1.val) = none) ∧
          (∀ a, (∀ p ∈ routes, a ≠ senderGroup p.1.val p.2.val ∧ a ≠ recvGroup p.2.val p.1.val) →
            c'.pc a = c.pc a) ∧
          c'.mem.cell (S.outAddr d₀.val (S.startVal s₀ d₀) f0) =
            c.mem.cell (S.outAddr d₀.val (S.startVal s₀ d₀) f0) := by
  intro routes
  induction routes with
  | nil =>
    intro _ _ c hp hNI _
    exact ⟨[], c, .nil c, hp, hNI, fun _ h => (by cases h), fun _ _ => rfl, rfl⟩
  | cons hd tl ih =>
    intro hNodup hNe0 c hp hNI hAtAll
    rw [List.nodup_cons] at hNodup
    obtain ⟨hAtS, hAtR⟩ := hAtAll hd (List.mem_cons_self ..)
    obtain ⟨cs1, c1, hR1, hp1, hNI1, hS1, hR1', hOther1, hMem1⟩ :=
      run_route_complete_alternating hSymm hTail hp hNI hd.1 hd.2 hAtS hAtR
    have hAtTl : ∀ p ∈ tl,
        c1.pc (senderGroup p.1.val p.2.val) = some (.ready .sStartOff) ∧
        c1.pc (recvGroup p.2.val p.1.val) = some (.ready (if v.offsetWait then .rWaitStart else .rLdStart)) := by
      intro p hp'
      have hNePair : p ≠ hd := fun heq => hNodup.1 (heq ▸ hp')
      have hNeS : senderGroup p.1.val p.2.val ≠ senderGroup hd.1.val hd.2.val := fun heq => by
        have ⟨hs, hd'⟩ := senderGroup_inj heq
        exact hNePair (Prod.ext (Fin.ext hs) (Fin.ext hd'))
      have hNeR : recvGroup p.2.val p.1.val ≠ recvGroup hd.2.val hd.1.val := fun heq => by
        have ⟨hd', hs⟩ := recvGroup_inj heq
        exact hNePair (Prod.ext (Fin.ext hs) (Fin.ext hd'))
      have ⟨hS0, hR0⟩ := hAtAll p (List.mem_cons_of_mem _ hp')
      exact ⟨by rw [hOther1 _ hNeS (senderGroup_ne_recvGroup _ _ _ _)]; exact hS0,
        by rw [hOther1 _ (senderGroup_ne_recvGroup _ _ _ _).symm hNeR]; exact hR0⟩
    obtain ⟨cs2, c2, hR2, hp2, hNI2, hDone2, hOther2, hMem2⟩ :=
      ih hNodup.2 (fun p hp' => hNe0 p (List.mem_cons_of_mem _ hp')) hp1 hNI1 hAtTl
    have hMem0Eq : c1.mem.cell (S.outAddr d₀.val (S.startVal s₀ d₀) f0) =
        c.mem.cell (S.outAddr d₀.val (S.startVal s₀ d₀) f0) := by
      apply hMem1
      · exact S.outAddr_not_control d₀.val _ f0
      · intro slot fld; exact (S.slotAddr_ne_outAddr _ _ _ _ _ _ _).symm
      · intro r hr fld heq
        obtain ⟨hdEq, hRowEq, _⟩ := S.outAddr_inj heq
        have hdF : hd.2 = d₀ := Fin.ext hdEq.symm
        rw [hdF] at hRowEq hr
        have ⟨hsEq, _⟩ := S.rowDisjoint d₀ hd.1 s₀ hr hPos (by omega)
        exact hNe0 hd (List.mem_cons_self ..) (Prod.ext hsEq hdF)
    refine ⟨cs1 ++ cs2, c2, run_trans hR1 hR2, hp2, hNI2, ?_, ?_, by rw [hMem2, hMem0Eq]⟩
    · intro p hp'
      rw [List.mem_cons] at hp'
      rcases hp' with rfl | hpTl
      · have hNotInTl : ∀ q ∈ tl,
            senderGroup p.1.val p.2.val ≠ senderGroup q.1.val q.2.val ∧
            senderGroup p.1.val p.2.val ≠ recvGroup q.2.val q.1.val := fun q hq =>
          ⟨fun heq => by
            have ⟨hs, hd'⟩ := senderGroup_inj heq
            exact hNodup.1 (Prod.ext (Fin.ext hs.symm) (Fin.ext hd'.symm) ▸ hq),
           senderGroup_ne_recvGroup _ _ _ _⟩
        have hNotInTlR : ∀ q ∈ tl,
            recvGroup p.2.val p.1.val ≠ senderGroup q.1.val q.2.val ∧
            recvGroup p.2.val p.1.val ≠ recvGroup q.2.val q.1.val := fun q hq =>
          ⟨(senderGroup_ne_recvGroup _ _ _ _).symm,
           fun heq => by
            have ⟨hd', hs⟩ := recvGroup_inj heq
            exact hNodup.1 (Prod.ext (Fin.ext hs.symm) (Fin.ext hd'.symm) ▸ hq)⟩
        exact ⟨by rw [hOther2 _ hNotInTl]; exact hS1, by rw [hOther2 _ hNotInTlR]; exact hR1'⟩
      · exact hDone2 p hpTl
    · intro a ha
      rw [hOther2 a (fun p hp' => ha p (List.mem_cons_of_mem _ hp')),
        hOther1 a (ha hd (List.mem_cons_self ..)).1 (ha hd (List.mem_cons_self ..)).2]

/-- Exhaustive deduplicated list of all routes `(s, d) ≠ (s₀, d₀)`. -/
private def otherRoutes (N : Nat) (s₀ d₀ : Fin N) : List (Fin N × Fin N) :=
  ((List.finRange N).flatMap fun s => (List.finRange N).map fun d => (s, d)).filter (· != (s₀, d₀))

private theorem otherRoutes_nodup (N : Nat) (s₀ d₀ : Fin N) : (otherRoutes N s₀ d₀).Nodup := by
  unfold otherRoutes
  apply List.Nodup.filter
  rw [List.nodup_flatMap]
  refine ⟨fun s _ => (List.nodup_finRange N).map (fun _ _ h => by cases h; rfl), ?_⟩
  have hP := List.nodup_iff_pairwise_ne.mp (List.nodup_finRange N)
  exact hP.imp fun {s1 s2} hne x hx hy => by
    rw [List.mem_map] at hx hy
    obtain ⟨_, _, rfl⟩ := hx
    obtain ⟨_, _, hEq⟩ := hy
    cases hEq; exact hne rfl

private theorem mem_otherRoutes_iff (N : Nat) (s₀ d₀ s d : Fin N) :
    (s, d) ∈ otherRoutes N s₀ d₀ ↔ (s, d) ≠ (s₀, d₀) := by
  simp [otherRoutes, List.mem_flatMap, List.mem_finRange]

/-- Helper: if `senderGroup s d` and `recvGroup d s` are `none` for all `s, d`, and all other agents
remain at their initial `none` PC, and `pending = []`, then `Complete c`. -/
private theorem complete_of_all_routes_done (S : RingSchema) (v : RingVariant) {c : Config RingPC}
    (hp : c.pending = [])
    (hS : ∀ s d : Fin S.numRanks, c.pc (senderGroup s.val d.val) = none)
    (hR : ∀ s d : Fin S.numRanks, c.pc (recvGroup d.val s.val) = none)
    (hOther : ∀ a, (∀ s d : Fin S.numRanks, a ≠ senderGroup s.val d.val) →
      (∀ s d : Fin S.numRanks, a ≠ recvGroup d.val s.val) → c.pc a = none) :
    Complete c := by
  refine ⟨fun a => ?_, fun o ho => by rw [hp] at ho; cases ho⟩
  by_cases hs : ∃ s d : Fin S.numRanks, a = senderGroup s.val d.val
  · rcases hs with ⟨s, d, rfl⟩; exact hS s d
  · by_cases hr : ∃ s d : Fin S.numRanks, a = recvGroup d.val s.val
    · rcases hr with ⟨s, d, rfl⟩; exact hR s d
    · exact hOther a (fun s d h => hs ⟨s, d, h⟩) (fun s d h => hr ⟨s, d, h⟩)

private theorem initial_pc_other_none (S : RingSchema) (v : RingVariant) (σ₀ : DistState)
    (a : Agent) (hS : ∀ s d : Fin S.numRanks, a ≠ senderGroup s.val d.val)
    (hR : ∀ s d : Fin S.numRanks, a ≠ recvGroup d.val s.val) :
    ((ringLaunch S v).initial σ₀).pc a = none := by
  simp only [Launch.initial, ringLaunch]
  cases a with
  | rank _ | cta _ | thread _ _ _ => rfl
  | group c g =>
    rcases c with ⟨r, pid⟩
    cases pid with
    | nil => simp
    | cons x xs =>
      cases xs with
      | cons _ _ => simp
      | nil =>
        cases x with
        | zero =>
          by_cases h : r < S.numRanks ∧ g < S.numRanks
          · exact absurd rfl (hS ⟨r, h.1⟩ ⟨g, h.2⟩)
          · simp [h]
        | succ x' =>
          cases x' with
          | zero =>
            by_cases h : r < S.numRanks ∧ g < S.numRanks
            · exact absurd rfl (hR ⟨g, h.2⟩ ⟨r, h.1⟩)
            · simp [h]
          | succ _ => simp

/-- **Generic negative control (i) — dropped offset synchronization (`offsetWait := false`):**
for ANY schema `S`, ANY `ringCap ≥ 1`, ANY route `(s₀, d₀)` with `0 < S.routeLen s₀ d₀`, and ANY
field `f0 : Fin S.numFields` whose initial cell differs from `S.itemVal s₀ d₀ 0 f0`,
`ringLaunch S droppedOffsetSyncRingVariant` CANNOT satisfy both `CanCompleteFromEveryPrefix` and
`ImplementsAll` on the routed output cell (specifically: when `routeLen ≤ ringCap` it admits an
explicit complete run leaving `outAddr` stale; when `ringCap < routeLen` its early-exit prefix
deadlocks `senderGroup s₀ d₀` on `headAddr = 0`). -/
theorem neg_ring_droppedOffsetSync_breaks_contract (S : RingSchema) (σ₀ : DistState)
    (hZero : RingChannelZero S.numRanks σ₀)
    (s₀ d₀ : Fin S.numRanks) (hPos : 0 < S.routeLen s₀ d₀) (f0 : Fin S.numFields)
    (Q : MemCell → Prop) (hNotQ : ¬ Q (σ₀.cell (S.outAddr d₀.val (S.startVal s₀ d₀) f0))) :
    ¬ (CanCompleteFromEveryPrefix (ringLaunch S droppedOffsetSyncRingVariant) σ₀ ∧
       ImplementsAll (ringLaunch S droppedOffsetSyncRingVariant) σ₀
         (fun f => Q (f.mem.cell (S.outAddr d₀.val (S.startVal s₀ d₀) f0)))) := by
  rintro ⟨hCanComp, hImpl⟩
  let v := droppedOffsetSyncRingVariant
  let l := ringLaunch S v
  let sA := senderGroup s₀.val d₀.val
  let rA := recvGroup d₀.val s₀.val
  have hSR : sA ≠ rA := senderGroup_ne_recvGroup _ _ _ _
  -- Execute 5-step early-exit prefix of `rA` before `sA` writes offsets!
  let c0 := l.initial σ₀
  have hAtR0 : c0.pc rA = some (.ready .rLdStart) := by
    simp [c0, l, Launch.initial, ringLaunch, v, droppedOffsetSyncRingVariant, rA, recvGroup, s₀.isLt, d₀.isLt]
  have h1 := step_segment_of_ready (S := S) (v := v) hAtR0
  let c1 : Config RingPC := { c0 with
    history := c0.history ++ [.segment rA ∅ ∅]
    pc := Function.update c0.pc rA (((ringLaunch S v).program rA).next .rLdStart c0.mem).cursor }
  have hAtR1 : c1.pc rA = some (.waiting (ldCell rA (startOff s₀.val d₀.val) sysRlx) []
      (fun vs => .rLdEnd (decodeOffset (readNatD (vs[0]?.join))))) := by
    simp [c1, ringLaunch, ringProgram, v, droppedOffsetSyncRingVariant, sysRlx, rA, recvGroup, s₀.isLt, d₀.isLt, ringRecvNext, Next.cursor]
  have h2 := step_fire_load_symm (S := S) (v := v) rfl (c := c1) rfl
    (fun x hx => by simp [c1, c0, l, Launch.initial] at hx; subst hx; intro _ _ h; cases h)
    (r := d₀.val) rfl hAtR1
  let c2 : Config RingPC := {
    mem := c1.mem
    history := c1.history ++ [.issued rA (ldCell rA (startOff s₀.val d₀.val) sysRlx)]
    pending := c1.pending
    pc := Function.update c1.pc rA (some (.ready (.rLdEnd 0))) }
  have hAtR2 : c2.pc rA = some (.ready (.rLdEnd 0)) := by simp [c2]
  have hSt0 : c0.mem.cell (startOff s₀.val d₀.val) = .of .nat 0 := hZero.startOffZero s₀ d₀
  have h2' : step l c1 (.agent rA) c2 := by
    simpa [l, c2, c1, hSt0, readNatD, decodeOffset] using h2
  have h3 := step_segment_of_ready (S := S) (v := v) hAtR2
  let c3 : Config RingPC := { c2 with
    history := c2.history ++ [.segment rA ∅ ∅]
    pc := Function.update c2.pc rA (((ringLaunch S v).program rA).next (.rLdEnd 0) c2.mem).cursor }
  have hAtR3 : c3.pc rA = some (.waiting (ldCell rA (endOff s₀.val d₀.val) sysRlx) []
      (fun vs => let endV := decodeOffset (readNatD (vs[0]?.join));
        let rem := endV - 0; if 0 < rem then .rWaitTail 0 rem 0 else .done)) := by
    simp [c3, ringLaunch, ringProgram, v, droppedOffsetSyncRingVariant, sysRlx, rA, recvGroup, s₀.isLt, d₀.isLt, ringRecvNext, Next.cursor]
  have h4 := step_fire_load_symm (S := S) (v := v) rfl (c := c3) rfl
    (fun x hx => by
      simp [c3, c2, c1, c0, l, Launch.initial] at hx
      rcases hx with rfl | rfl | rfl <;> intro _ _ h <;> simp [Occurrence.event?, ldCell] at h)
    (r := d₀.val) rfl hAtR3
  let c4 : Config RingPC := {
    mem := c3.mem
    history := c3.history ++ [.issued rA (ldCell rA (endOff s₀.val d₀.val) sysRlx)]
    pending := c3.pending
    pc := Function.update c3.pc rA (some (.ready .done)) }
  have hEn0 : c2.mem.cell (endOff s₀.val d₀.val) = .of .nat 0 := hZero.endOffZero s₀ d₀
  have h4' : step l c3 (.agent rA) c4 := by
    simpa [l, c4, c3, hEn0, readNatD, decodeOffset] using h4
  have hAtR4 : c4.pc rA = some (.ready .done) := by simp [c4]
  have h5 := step_done_of_ready (S := S) (v := v) hAtR4
    (by simp [ringLaunch, ringProgram, rA, recvGroup, s₀.isLt, d₀.isLt, ringRecvNext])
  let c5 : Config RingPC := { c4 with
    history := c4.history ++ [.segment rA ∅ ∅]
    pc := Function.update c4.pc rA none }
  have hRun5 : Run l c0 [.agent rA, .agent rA, .agent rA, .agent rA, .agent rA] c5 :=
    .cons h1 (.cons h2' (.cons h3 (.cons h4' (.cons h5 (.nil _)))))
  have hNI5 : ∀ x ∈ c5.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
    intro x hx; simp [c5, c4, c3, c2, c1, c0, l, Launch.initial] at hx
    rcases hx with rfl | rfl | rfl | rfl | rfl <;> intro _ _ h <;> simp [Occurrence.event?, ldCell] at h
  by_cases hLenCap : S.routeLen s₀ d₀ ≤ S.ringCap
  · -- Case 1: `routeLen ≤ ringCap`: finish `sA` (no head wait!) and all other routes -> Complete run with stale outAddr!
    have hAtS5 : c5.pc sA = some (.ready .sStartOff) := by
      dsimp only [c5, c4, c3, c2, c1]
      simp only [Function.update_of_ne hSR]
      simp [c0, l, Launch.initial, ringLaunch, sA, senderGroup, s₀.isLt, d₀.isLt]
    obtain ⟨csH, c6, hR6, hp6, hNI6, hPc6, hMem6, _, _⟩ := sender_run_header (v := v) rfl rfl hNI5 s₀ d₀ hAtS5
    have hAtS6 : c6.pc sA = some (.ready (senderEnterRound S v 0)) := by rw [hPc6, Function.update_self, if_pos hPos]
    obtain ⟨csS, c7, hR7, hp7, hNI7, hPc7, _, hMem7, _, _, _, _⟩ :=
      sender_run_rounds_noHead (v := v) rfl rfl s₀ d₀ (S.routeLen s₀ d₀) 0 (by omega)
        (Or.inr (by omega)) hp6 hNI6 (fun _ => hAtS6)
    have hAtS7 : c7.pc sA = some (.ready .done) := by
      rw [hPc7 hPos, Function.update_self]; simp
    have hDoneS7 := step_done_of_ready (S := S) (v := v) hAtS7
      (by simp [ringLaunch, ringProgram, sA, senderGroup, s₀.isLt, d₀.isLt, ringSenderNext])
    let c8 : Config RingPC := { c7 with
      history := c7.history ++ [.segment sA ∅ ∅]
      pc := Function.update c7.pc sA none }
    have hNI8 : ∀ x ∈ c8.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
      intro x hx; simp [c8] at hx; rcases hx with hx | rfl; exact hNI7 x hx; intro _ _ h; cases h
    -- Finish all other routes
    have hOtherAt8 : ∀ p ∈ otherRoutes S.numRanks s₀ d₀,
        c8.pc (senderGroup p.1.val p.2.val) = some (.ready .sStartOff) ∧
        c8.pc (recvGroup p.2.val p.1.val) = some (.ready (if v.offsetWait then .rWaitStart else .rLdStart)) := by
      intro p hp'
      have hneP : p ≠ (s₀, d₀) := (mem_otherRoutes_iff _ _ _ _ _).mp hp'
      have hneS : senderGroup p.1.val p.2.val ≠ sA := fun heq => by
        have ⟨hs, hd⟩ := senderGroup_inj heq; exact hneP (Prod.ext (Fin.ext hs) (Fin.ext hd))
      have hneR : recvGroup p.2.val p.1.val ≠ rA := fun heq => by
        have ⟨hd, hs⟩ := recvGroup_inj heq; exact hneP (Prod.ext (Fin.ext hs) (Fin.ext hd))
      have hPc7' := hPc7 hPos
      refine ⟨?_, ?_⟩
      · dsimp only [c8]
        rw [Function.update_of_ne hneS, hPc7', Function.update_of_ne hneS, hPc6, Function.update_of_ne hneS]
        dsimp only [c5, c4, c3, c2, c1, rA]
        simp only [Function.update_of_ne (senderGroup_ne_recvGroup p.1.val p.2.val d₀.val s₀.val)]
        simp [c0, l, Launch.initial, ringLaunch, senderGroup, p.1.isLt, p.2.isLt]
      · dsimp only [c8]
        rw [Function.update_of_ne (senderGroup_ne_recvGroup s₀.val d₀.val p.2.val p.1.val).symm,
          hPc7', Function.update_of_ne (senderGroup_ne_recvGroup s₀.val d₀.val p.2.val p.1.val).symm,
          hPc6, Function.update_of_ne (senderGroup_ne_recvGroup s₀.val d₀.val p.2.val p.1.val).symm]
        dsimp only [c5, c4, c3, c2, c1]
        simp only [Function.update_of_ne hneR]
        simp [c0, l, Launch.initial, ringLaunch, recvGroup, p.1.isLt, p.2.isLt]
    obtain ⟨csO, c9, hR9, hp9, _, hDoneO, hOtherO, hMem9⟩ :=
      run_route_list_complete (v := v) rfl rfl s₀ d₀ hPos f0
        (otherRoutes S.numRanks s₀ d₀) (otherRoutes_nodup _ _ _)
        (fun p hp' => (mem_otherRoutes_iff _ _ _ _ _).mp hp') (c := c8) hp7 hNI8 hOtherAt8
    have hComp9 : Complete c9 := complete_of_all_routes_done S v hp9
      (fun s d => by
        by_cases h : (s, d) = (s₀, d₀)
        · rcases Prod.mk.inj h with ⟨rfl, rfl⟩
          rw [hOtherO sA (fun p hp' => ⟨fun heq => by
              have ⟨hs, hd⟩ := senderGroup_inj heq
              exact (mem_otherRoutes_iff _ _ _ _ _).mp hp' (Prod.ext (Fin.ext hs.symm) (Fin.ext hd.symm)),
              senderGroup_ne_recvGroup _ _ _ _⟩)]
          dsimp only [c8, sA]; simp [Function.update_self]
        · exact (hDoneO (s, d) ((mem_otherRoutes_iff _ _ _ _ _).mpr h)).1)
      (fun s d => by
        by_cases h : (s, d) = (s₀, d₀)
        · rcases Prod.mk.inj h with ⟨rfl, rfl⟩
          rw [hOtherO rA (fun p hp' => ⟨(senderGroup_ne_recvGroup _ _ _ _).symm,
              fun heq => by
                have ⟨hd, hs⟩ := recvGroup_inj heq
                exact (mem_otherRoutes_iff _ _ _ _ _).mp hp' (Prod.ext (Fin.ext hs.symm) (Fin.ext hd.symm))⟩)]
          have hPc7' := hPc7 hPos
          dsimp only [c8]
          rw [Function.update_of_ne hSR.symm, hPc7', Function.update_of_ne hSR.symm, hPc6, Function.update_of_ne hSR.symm]
          dsimp only [c5, rA]; simp [Function.update_self]
        · exact (hDoneO (s, d) ((mem_otherRoutes_iff _ _ _ _ _).mpr h)).2)
      (fun a haS haR => by
        rw [hOtherO a (fun p _ => ⟨haS p.1 p.2, haR p.1 p.2⟩)]
        have hPc7' := hPc7 hPos
        dsimp only [c8]
        rw [Function.update_of_ne (haS s₀ d₀), hPc7', Function.update_of_ne (haS s₀ d₀),
          hPc6, Function.update_of_ne (haS s₀ d₀)]
        dsimp only [c5, c4, c3, c2, c1, rA]
        simp only [Function.update_of_ne (haR s₀ d₀)]
        exact initial_pc_other_none S v σ₀ a haS haR)
    have hRunAll : Run l c0 _ c9 :=
      run_trans (run_trans (run_trans (run_trans hRun5 hR6) hR7) (.cons hDoneS7 (.nil _))) hR9
    have hPost := hImpl.2 _ _ hRunAll hComp9
    have hEqMem : c9.mem.cell (S.outAddr d₀.val (S.startVal s₀ d₀) f0) =
        σ₀.cell (S.outAddr d₀.val (S.startVal s₀ d₀) f0) := by
      rw [hMem9]
      change c7.mem.cell _ = _
      rw [hMem7 _ (fun heq => S.outAddr_not_control d₀.val _ f0 (heq ▸ isControlAddr_tailAddr _ _))
        (fun slot fld => (S.slotAddr_ne_outAddr _ _ _ _ _ _ _).symm)]
      rw [hMem6,
        DistState.cell_putCell_ne _ (fun heq => S.outAddr_not_control d₀.val _ f0 (heq ▸ isControlAddr_endOff _ _)),
        DistState.cell_putCell_ne _ (fun heq => S.outAddr_not_control d₀.val _ f0 (heq ▸ isControlAddr_startOff _ _))]
      rfl
    exact hNotQ (hEqMem ▸ hPost)
  · -- Case 2: `S.ringCap < S.routeLen s₀ d₀`: from `c5`, `rA` is `none` and `headAddr s₀ d₀ = 0` forever,
    -- so `sA` can never pass `.sWaitHead S.ringCap`, contradicting `CanCompleteFromEveryPrefix`!
    obtain ⟨rest, g, hRest, hCompG⟩ := hCanComp _ _ hRun5
    -- Simple invariant from `c5`: `rA` stays `none`, `headAddr s₀ d₀` stays `0`, `sA` never reaches `none`!
    let StuckInv (u : Config RingPC) : Prop :=
      u.pending = [] ∧
      u.pc rA = none ∧
      u.mem.cell (headAddr s₀.val d₀.val) = .of .nat 0 ∧
      (u.pc sA = some (.ready .sStartOff) ∨
       u.pc sA = some (.waiting (stNat sA (startOff s₀.val d₀.val) sysRlx (encodeOffset (S.startVal s₀ d₀))) [] (fun _ => .sEndOff)) ∨
       u.pc sA = some (.ready .sEndOff) ∨
       u.pc sA = some (.waiting (stNat sA (endOff s₀.val d₀.val) sysRlx (encodeOffset (S.endVal s₀ d₀))) [] (fun _ => senderEnterRound S v 0)) ∨
       (∃ k f, k < S.ringCap ∧ f < S.numFields ∧ u.pc sA = some (.ready (.sWriteField k f))) ∨
       (∃ k h' t' k', k < S.ringCap ∧ u.pc sA = some (.waiting h' t' k') ∧
         (∀ vs, k' vs = .sTail k ∨ ∃ f', f' < S.numFields ∧ k' vs = .sWriteField k f')) ∨
       (∃ k, k < S.ringCap ∧ u.pc sA = some (.ready (.sTail k))) ∨
       (∃ k h' t' k', k < S.ringCap ∧ u.pc sA = some (.waiting h' t' k') ∧
         (∀ vs, (k + 1 < S.ringCap ∧ k' vs = senderEnterRound S v (k + 1)) ∨
                (k + 1 = S.ringCap ∧ k' vs = .sWaitHead S.ringCap))) ∨
       u.pc sA = some (.ready (.sWaitHead S.ringCap)) ∨
       u.pc sA = some (.waiting (waitGe sA (headAddr s₀.val d₀.val) (S.ringCap + 1 - S.ringCap)) []
         (fun _ => if 0 < S.numFields then .sWriteField S.ringCap 0 else .sTail S.ringCap))) ∧
      (∀ a h t k, u.pc a = some (.waiting h t k) →
        t = [] ∧
        ((∃ p m, h.event = .access .load p m) ∨
         (∃ p m val, h.event = .access .store p m ∧ h.data = .store val ∧ p ≠ headAddr s₀.val d₀.val) ∨
         (∃ ctr cmp n m, h.event = .wait ctr cmp n m)))
    have hInitS : StuckInv c5 := by
      refine ⟨rfl, by simp [c5], hZero.headZero s₀ d₀, Or.inl ?_, ?_⟩
      · dsimp only [c5, c4, c3, c2, c1]; simp only [Function.update_of_ne hSR]
        simp [c0, l, Launch.initial, ringLaunch, sA, senderGroup, s₀.isLt, d₀.isLt]
      · intro a h t k hp
        by_cases ha : a = rA
        · subst ha; simp [c5] at hp
        · simp only [c5, c4, c3, c2, c1, Function.update_of_ne ha] at hp
          simp [c0, l, Launch.initial, ringLaunch] at hp
    have hStepS : ∀ {u w : Config RingPC} {ch : Choice}, StuckInv u → step l u ch w → StuckInv w := by
      intro u w ch ⟨hPend, hRNone, hHead0, hSA, hWait⟩ hst
      cases hst with
      | @segment a pc seg mem hAt hCode _ _ hRun' =>
        subst hCode
        have hMemEq : mem = u.mem := by simp [l, ringLaunch, ringProgram] at hRun'; exact hRun'.symm
        subst hMemEq
        have hNeR : a ≠ rA := fun heq => by rw [heq, hRNone] at hAt; cases hAt
        have hWait' : ∀ b h t k, Function.update u.pc a ((l.program a).next pc u.mem).cursor b = some (.waiting h t k) →
            t = [] ∧
            ((∃ p m, h.event = .access .load p m) ∨
             (∃ p m val, h.event = .access .store p m ∧ h.data = .store val ∧ p ≠ headAddr s₀.val d₀.val) ∨
             (∃ ctr cmp n m, h.event = .wait ctr cmp n m)) := by
          intro b h t k hp
          by_cases hb : b = a
          · subst hb; simp only [Function.update_self] at hp
            cases hn : (l.program b).next pc u.mem with
            | finish => simp [hn, Next.cursor] at hp
            | emitGroup h' t' k' =>
              simp [hn, Next.cursor] at hp; rcases hp with ⟨rfl, rfl, rfl⟩
              dsimp [l, ringLaunch, ringProgram] at hn
              cases b with
              | rank _ | cta _ | thread _ _ _ => simp at hn
              | group ct g =>
                rcases ct with ⟨r, pid⟩
                cases pid with
                | nil => simp at hn
                | cons x xs =>
                  cases xs with
                  | cons _ _ => simp at hn
                  | nil =>
                    cases x with
                    | zero =>
                      by_cases hr : r < S.numRanks
                      · by_cases hg : g < S.numRanks
                        · simp only [hr, hg, ↓reduceDIte] at hn
                          cases pc <;> simp [ringSenderNext] at hn
                          · rcases hn with ⟨rfl, rfl, rfl⟩; exact ⟨rfl, Or.inr (Or.inl ⟨_, _, _, rfl, rfl, by simp [startOff, headAddr]⟩)⟩
                          · rcases hn with ⟨rfl, rfl, rfl⟩; exact ⟨rfl, Or.inr (Or.inl ⟨_, _, _, rfl, rfl, by simp [endOff, headAddr]⟩)⟩
                          · rcases hn with ⟨rfl, rfl, rfl⟩; exact ⟨rfl, Or.inr (Or.inr ⟨_, _, _, _, rfl⟩)⟩
                          · split at hn
                            · rcases hn with ⟨rfl, rfl, rfl⟩
                              exact ⟨rfl, Or.inr (Or.inl ⟨_, _, _, rfl, rfl, fun heq => S.slotAddr_not_control _ _ _ _ (heq ▸ isControlAddr_headAddr _ _)⟩)⟩
                            · cases hn
                          · split at hn
                            · rcases hn with ⟨rfl, rfl, rfl⟩; exact ⟨rfl, Or.inr (Or.inl ⟨_, _, _, rfl, rfl, by simp [tailAddr, headAddr]⟩)⟩
                            · cases hn
                        · simp [hr, hg] at hn
                      · simp [hr] at hn
                    | succ x' =>
                      cases x' with
                      | zero =>
                        by_cases hr : r < S.numRanks
                        · by_cases hg : g < S.numRanks
                          · simp only [hr, hg, ↓reduceDIte] at hn
                            cases pc <;> simp [ringRecvNext] at hn
                            · rcases hn with ⟨rfl, rfl, rfl⟩; exact ⟨rfl, Or.inr (Or.inr ⟨_, _, _, _, rfl⟩)⟩
                            · rcases hn with ⟨rfl, rfl, rfl⟩; exact ⟨rfl, Or.inl ⟨_, _, rfl⟩⟩
                            · rcases hn with ⟨rfl, rfl, rfl⟩; exact ⟨rfl, Or.inr (Or.inr ⟨_, _, _, _, rfl⟩)⟩
                            · rcases hn with ⟨rfl, rfl, rfl⟩; exact ⟨rfl, Or.inl ⟨_, _, rfl⟩⟩
                            · rcases hn with ⟨rfl, rfl, rfl⟩; exact ⟨rfl, Or.inr (Or.inr ⟨_, _, _, _, rfl⟩)⟩
                            · split at hn
                              · rcases hn with ⟨rfl, rfl, rfl⟩; exact ⟨rfl, Or.inl ⟨_, _, rfl⟩⟩
                              · cases hn
                            · split at hn
                              · rcases hn with ⟨rfl, rfl, rfl⟩
                                exact ⟨rfl, Or.inr (Or.inl ⟨_, _, _, rfl, rfl, fun heq => S.outAddr_not_control _ _ _ (heq ▸ isControlAddr_headAddr _ _)⟩)⟩
                              · cases hn
                            · rcases hn with ⟨rfl, rfl, rfl⟩
                              refine ⟨rfl, Or.inr (Or.inl ⟨_, _, _, rfl, rfl, fun heq => ?_⟩)⟩
                              have ⟨hs, hd⟩ := headAddr_inj heq
                              exact hNeR (by simp [rA, recvGroup, hs, hd])
                          · simp [hr, hg] at hn
                        · simp [hr] at hn
                      | succ _ => simp at hn
          · rw [Function.update_of_ne hb] at hp; exact hWait b h t k hp
        refine ⟨hPend, by dsimp only; rw [Function.update_of_ne hNeR.symm]; exact hRNone, hHead0, ?_, hWait'⟩
        by_cases haS : a = sA
        · subst haS
          rcases hSA with h0 | h1 | h2 | h3 | ⟨k, f, hk, hf, h4⟩ | ⟨k, h', t', k', hk, h5, _⟩ |
            ⟨k, hk, h6⟩ | ⟨k, h', t', k', hk, h7, _⟩ | h8 | h9
          · rw [h0] at hAt; cases hAt
            right; left; simp [l, ringLaunch, ringProgram, sA, senderGroup, s₀.isLt, d₀.isLt, ringSenderNext, Next.cursor]
          · rw [h1] at hAt; cases hAt
          · rw [h2] at hAt; cases hAt
            right; right; right; left
            simp [l, ringLaunch, ringProgram, sA, senderGroup, s₀.isLt, d₀.isLt, ringSenderNext, hPos, Next.cursor]
          · rw [h3] at hAt; cases hAt
          · rw [h4] at hAt; cases hAt
            right; right; right; right; right; left
            refine ⟨k,
              stCell sA (S.slotAddr s₀.val d₀.val (k % S.ringCap) ⟨f, hf⟩) .plain (S.itemVal s₀ d₀ k ⟨f, hf⟩),
              [], (fun _ => if f + 1 < S.numFields then .sWriteField k (f + 1) else .sTail k), hk, ?_,
              fun _ => by split_ifs with hf' <;> [exact Or.inr ⟨f + 1, hf', rfl⟩; exact Or.inl rfl]⟩
            simp [l, ringLaunch, ringProgram, sA, senderGroup, s₀.isLt, d₀.isLt, ringSenderNext, hf, Next.cursor]
          · rw [h5] at hAt; cases hAt
          · rw [h6] at hAt; cases hAt
            right; right; right; right; right; right; right; left
            have hNextLt : k + 1 < S.routeLen s₀ d₀ := by omega
            refine ⟨k,
              stNat sA (tailAddr s₀.val d₀.val) sysRel (k + 1), [],
              (fun _ => if k + 1 < S.routeLen s₀ d₀ then senderEnterRound S v (k + 1) else .done),
              hk, ?_, fun _ => ?_⟩
            · simp [l, ringLaunch, ringProgram, sA, senderGroup, s₀.isLt, d₀.isLt, ringSenderNext, v, droppedOffsetSyncRingVariant, Next.cursor]
            · dsimp only; rw [if_pos hNextLt]
              by_cases hEqCap : k + 1 = S.ringCap
              · right; refine ⟨hEqCap, ?_⟩
                simp [senderEnterRound, v, droppedOffsetSyncRingVariant, hEqCap]
              · left; exact ⟨by omega, rfl⟩
          · rw [h7] at hAt; cases hAt
          · rw [h8] at hAt; cases hAt
            right; right; right; right; right; right; right; right; right
            simp [l, ringLaunch, ringProgram, sA, senderGroup, s₀.isLt, d₀.isLt, ringSenderNext, Next.cursor]
          · rw [h9] at hAt; cases hAt
        · simpa [Function.update_of_ne (Ne.symm haS)] using hSA
      | @fire a h t k final values hAt _ hFG =>
        obtain ⟨rfl, hKind⟩ := hWait a h t k hAt
        have hNeR : a ≠ rA := fun heq => by rw [heq, hRNone] at hAt; cases hAt
        cases hFG with
        | cons _ _ _ f1 frest =>
          cases frest
          have hMemKeep : ∀ {mem' : DistState} {pend' : List Outstanding} {v1 : Option MemCell},
              Fire l u.toMachine h mem' pend' v1 →
              mem'.cell (headAddr s₀.val d₀.val) = .of .nat 0 ∧ pend' = [] := by
            intro mem' pend' v1 hf
            cases hf with
            | load | fence | wait => exact ⟨hHead0, hPend⟩
            | store _ p md val =>
              rcases hKind with ⟨_, _, he⟩ | ⟨_, _, _, he, _, hNeH⟩ | ⟨_, _, _, _, he⟩
              · simp at he
              · simp at he; rcases he with ⟨rfl, _⟩
                dsimp only [l, ringLaunch, canonicalCellWrites]
                exact ⟨by rw [DistState.cell_putCell_ne _ hNeH.symm]; exact hHead0, hPend⟩
              · simp at he
            | update => rcases hKind with ⟨_, _, he⟩ | ⟨_, _, _, he, _⟩ | ⟨_, _, _, _, he⟩ <;> simp at he
            | bump => rcases hKind with ⟨_, _, he⟩ | ⟨_, _, _, he, _⟩ | ⟨_, _, _, _, he⟩ <;> simp at he
            | discardAdd => rcases hKind with ⟨_, _, he⟩ | ⟨_, _, _, he, _⟩ | ⟨_, _, _, _, he⟩ <;> simp at he
            | initiate => rcases hKind with ⟨_, _, he⟩ | ⟨_, _, _, he, _⟩ | ⟨_, _, _, _, he⟩ <;> simp at he
          obtain ⟨hHead', hPend'⟩ := hMemKeep f1
          have hWait' : ∀ (vs : List (Option MemCell)) b h' t' k',
              Function.update u.pc a (some (.ready (k vs))) b = some (.waiting h' t' k') →
              t' = [] ∧
              ((∃ p m, h'.event = .access .load p m) ∨
               (∃ p m val, h'.event = .access .store p m ∧ h'.data = .store val ∧ p ≠ headAddr s₀.val d₀.val) ∨
               (∃ ctr cmp n m, h'.event = .wait ctr cmp n m)) := by
            intro vs b h' t' k' hp
            by_cases hb : b = a
            · subst hb; simp at hp
            · rw [Function.update_of_ne hb] at hp; exact hWait b h' t' k' hp
          refine ⟨hPend', by dsimp only; rw [Function.update_of_ne hNeR.symm]; exact hRNone, hHead', ?_, hWait' _⟩
          by_cases haS : a = sA
          · subst haS
            suffices hStepVs : ∀ (v1 : Option MemCell),
                (Function.update u.pc sA (some (.ready (k [v1]))) sA = some (.ready .sStartOff) ∨
                 Function.update u.pc sA (some (.ready (k [v1]))) sA = some (.waiting (stNat sA (startOff s₀.val d₀.val) sysRlx (encodeOffset (S.startVal s₀ d₀))) [] (fun _ => .sEndOff)) ∨
                 Function.update u.pc sA (some (.ready (k [v1]))) sA = some (.ready .sEndOff) ∨
                 Function.update u.pc sA (some (.ready (k [v1]))) sA = some (.waiting (stNat sA (endOff s₀.val d₀.val) sysRlx (encodeOffset (S.endVal s₀ d₀))) [] (fun _ => senderEnterRound S v 0)) ∨
                 (∃ k0 f, k0 < S.ringCap ∧ f < S.numFields ∧ Function.update u.pc sA (some (.ready (k [v1]))) sA = some (.ready (.sWriteField k0 f))) ∨
                 (∃ k0 h' t' k', k0 < S.ringCap ∧ Function.update u.pc sA (some (.ready (k [v1]))) sA = some (.waiting h' t' k') ∧
                   (∀ vs, k' vs = .sTail k0 ∨ ∃ f', f' < S.numFields ∧ k' vs = .sWriteField k0 f')) ∨
                 (∃ k0, k0 < S.ringCap ∧ Function.update u.pc sA (some (.ready (k [v1]))) sA = some (.ready (.sTail k0))) ∨
                 (∃ k0 h' t' k', k0 < S.ringCap ∧ Function.update u.pc sA (some (.ready (k [v1]))) sA = some (.waiting h' t' k') ∧
                   (∀ vs, (k0 + 1 < S.ringCap ∧ k' vs = senderEnterRound S v (k0 + 1)) ∨
                          (k0 + 1 = S.ringCap ∧ k' vs = .sWaitHead S.ringCap))) ∨
                 Function.update u.pc sA (some (.ready (k [v1]))) sA = some (.ready (.sWaitHead S.ringCap)) ∨
                 Function.update u.pc sA (some (.ready (k [v1]))) sA = some (.waiting (waitGe sA (headAddr s₀.val d₀.val) (S.ringCap + 1 - S.ringCap)) []
                   (fun _ => if 0 < S.numFields then .sWriteField S.ringCap 0 else .sTail S.ringCap))) by
              exact hStepVs _
            intro v1
            rcases hSA with h0 | h1 | h2 | h3 | ⟨k0, f, hk0, hf, h4⟩ | ⟨k0, h', t', k', hk0, h5, hNext5⟩ |
              ⟨k0, hk0, h6⟩ | ⟨k0, h', t', k', hk0, h7, hNext7⟩ | h8 | h9
            · rw [h0] at hAt; cases hAt
            · rw [h1] at hAt; cases hAt
              right; right; left; simp
            · rw [h2] at hAt; cases hAt
            · rw [h3] at hAt; cases hAt
              have hCapPos : 0 < S.ringCap := by have := S.hCap; omega
              have hNotCap : ¬ (S.ringCap ≤ 0) := by omega
              have hNf : 0 < S.numFields := Nat.lt_of_le_of_lt (Nat.zero_le _) f0.isLt
              exact or_fifth ⟨0, 0, hCapPos, hNf,
                by rw [Function.update_self]; simp [senderEnterRound, hNotCap, hNf]⟩
            · rw [h4] at hAt; cases hAt
            · rw [h5] at hAt; cases hAt
              rcases hNext5 [v1] with hT | ⟨f', hf', hF'⟩
              · right; right; right; right; right; right; left
                exact ⟨k0, hk0, by rw [Function.update_self, hT]⟩
              · exact or_fifth ⟨k0, f', hk0, hf', by rw [Function.update_self, hF']⟩
            · rw [h6] at hAt; cases hAt
            · rw [h7] at hAt; cases hAt
              rcases hNext7 [v1] with ⟨hLt, hER⟩ | ⟨hEq, hWH⟩
              · have hNotCap : ¬ (v.roomWait = true ∧ S.ringCap ≤ k0 + 1) := by omega
                have hNf : 0 < S.numFields := Nat.lt_of_le_of_lt (Nat.zero_le _) f0.isLt
                exact or_fifth ⟨k0 + 1, 0, hLt, hNf,
                  by rw [Function.update_self, hER]; simp [senderEnterRound, hNotCap, hNf]⟩
              · right; right; right; right; right; right; right; right; left
                rw [Function.update_self, hWH]
            · rw [h8] at hAt; cases hAt
            · rw [h9] at hAt; cases hAt
              cases f1 with
              | wait _ _ _ _ _ old hRead hHolds =>
                simp [Machine.count?, hHead0] at hRead; subst hRead
                simp [Cmp.holds] at hHolds
          · simpa [Function.update_of_ne (Ne.symm haS)] using hSA
      | deliver hPend' _ _ _ _ _ _ =>
        rw [hPend] at hPend'
        exact absurd hPend'.symm (List.append_ne_nil_of_right_ne_nil _ (List.cons_ne_nil _ _))
    have hGoS : ∀ {u w : Config RingPC} {cs : Schedule}, Run l u cs w → StuckInv u → StuckInv w := by
      intro u w cs r hu
      induction r with
      | nil => exact hu
      | cons st _ ih => exact ih (hStepS hu st)
    have hFinS := hGoS hRest hInitS
    have hNoneS := hCompG.1 sA
    rcases hFinS.2.2.2.1 with h | h | h | h | ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, _, h, _⟩ |
      ⟨_, _, h⟩ | ⟨_, _, _, _, _, h, _⟩ | h | h <;> rw [h] at hNoneS <;> cases hNoneS

/-- Helper: execute receiver rounds `k0 .. k0 + n - 1` when `tailAddr` is already `S.routeLen s d`,
preserving `S.outAddr d (S.startVal s d) f0` whenever `1 ≤ k0`. -/
private theorem recv_run_rounds_after0 {S : RingSchema} {v : RingVariant} (hSymm : v.symmetric = true)
    (s d : Fin S.numRanks) (f0 : Fin S.numFields) :
    ∀ n k0, 1 ≤ k0 → k0 + n = S.routeLen s d →
    ∀ {c : Config RingPC}, c.pending = [] →
      (∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t)) →
      c.pc (recvGroup d.val s.val) = some (.ready (if k0 < S.routeLen s d then .rWaitTail (S.startVal s d) (S.routeLen s d) k0 else .done)) →
      c.mem.cell (tailAddr s.val d.val) = .of .nat (S.routeLen s d) →
      ∃ cs c', Run (ringLaunch S v) c cs c' ∧
        c'.pending = [] ∧
        (∀ x ∈ c'.history, ∀ a t, x.event? ≠ some (a, .initiate t)) ∧
        c'.pc = Function.update c.pc (recvGroup d.val s.val) (some (.ready .done)) ∧
        c'.mem.cell (S.outAddr d.val (S.startVal s d) f0) =
          c.mem.cell (S.outAddr d.val (S.startVal s d) f0) := by
  intro n
  induction n with
  | zero =>
    intro k0 _ hEq c hp hNI hAt _
    have hNotLt : ¬ (k0 < S.routeLen s d) := by omega
    simp only [if_neg hNotLt] at hAt
    refine ⟨[], c, .nil c, hp, hNI, ?_, rfl⟩
    funext b; by_cases hb : b = recvGroup d.val s.val
    · subst hb; simp [hAt]
    · simp [Function.update_of_ne hb]
  | succ m ih =>
    intro k0 hGe1 hEq c hp hNI hAt hTailMem
    have hk0 : k0 < S.routeLen s d := by omega
    simp only [if_pos hk0] at hAt
    obtain ⟨cs1, c1, hR1, hp1, hNI1, hPc1, hMem1, _, _, _, _, _, _⟩ :=
      recv_run_one_round hSymm hp hNI s d k0 hk0 hAt (S.routeLen s d) hTailMem (by omega)
    have hAt1 : c1.pc (recvGroup d.val s.val) =
        some (.ready (if k0 + 1 < S.routeLen s d then .rWaitTail (S.startVal s d) (S.routeLen s d) (k0 + 1) else .done)) := by
      rw [hPc1, Function.update_self]
    have hTail1 : c1.mem.cell (tailAddr s.val d.val) = .of .nat (S.routeLen s d) := by
      rw [hMem1 _ (by simp [tailAddr, headAddr])
        (fun fld heq => S.outAddr_not_control d.val _ fld (heq.symm ▸ isControlAddr_tailAddr _ _))]
      exact hTailMem
    obtain ⟨cs2, c2, hR2, hp2, hNI2, hPc2, hMem2⟩ :=
      ih (k0 + 1) (by omega) (by omega) hp1 hNI1 hAt1 hTail1
    have hOut1 : c1.mem.cell (S.outAddr d.val (S.startVal s d) f0) =
        c.mem.cell (S.outAddr d.val (S.startVal s d) f0) := by
      apply hMem1
      · exact fun heq => S.outAddr_not_control d.val _ f0 (heq ▸ isControlAddr_headAddr _ _)
      · intro fld heq
        obtain ⟨_, hRow, _⟩ := S.outAddr_inj heq
        omega
    refine ⟨cs1 ++ cs2, c2, run_trans hR1 hR2, hp2, hNI2, ?_, by rw [hMem2, hOut1]⟩
    rw [hPc2, hPc1]; funext b; by_cases hb : b = recvGroup d.val s.val <;> simp [Function.update, hb]

/-- **Generic negative control (ii) — dropped room wait (`roomWait := false`):**
for ANY schema `S`, ANY `ringCap ≥ 1`, ANY route `(s₀, d₀)` wrapping the ring (`S.ringCap < S.routeLen s₀ d₀`),
and ANY field `f0 : Fin S.numFields` with distinct round-0 and round-`ringCap` payloads
(`S.itemVal s₀ d₀ 0 f0 ≠ S.itemVal s₀ d₀ S.ringCap f0`), `ringLaunch S droppedRoomWaitRingVariant`
admits an explicit `Complete` run whose output row `0` holds round `S.ringCap`'s value instead of
round `0`'s value — directly breaking `ImplementsAll`! -/
theorem neg_ring_droppedRoomWait_breaks_implementsAll (S : RingSchema) (σ₀ : DistState)
    (hZero : RingChannelZero S.numRanks σ₀)
    (s₀ d₀ : Fin S.numRanks) (hWrap : S.ringCap < S.routeLen s₀ d₀) (f0 : Fin S.numFields)
    (Q : MemCell → Prop) (hNotQ : ¬ Q (S.itemVal s₀ d₀ S.ringCap f0)) :
    ¬ ImplementsAll (ringLaunch S droppedRoomWaitRingVariant) σ₀
        (fun f => Q (f.mem.cell (S.outAddr d₀.val (S.startVal s₀ d₀) f0))) := by
  intro hImpl
  let v := droppedRoomWaitRingVariant
  let l := ringLaunch S v
  let sA := senderGroup s₀.val d₀.val
  let rA := recvGroup d₀.val s₀.val
  have hSR : sA ≠ rA := senderGroup_ne_recvGroup _ _ _ _
  have hPos : 0 < S.routeLen s₀ d₀ := by have := S.hCap; omega
  let c0 := l.initial σ₀
  -- 1. Sender header + rounds `0 .. S.ringCap` (possible since `roomWait = false`!)
  have hAtS0 : c0.pc sA = some (.ready .sStartOff) := by
    simp [c0, l, Launch.initial, ringLaunch, sA, senderGroup, s₀.isLt, d₀.isLt]
  obtain ⟨cs1, c1, hR1, hp1, hNI1, hPc1, hMem1, _, _⟩ :=
    sender_run_header (v := v) rfl rfl (fun _ hx => by cases hx) s₀ d₀ hAtS0
  have hAtS1 : c1.pc sA = some (.ready (senderEnterRound S v 0)) := by rw [hPc1, Function.update_self, if_pos hPos]
  obtain ⟨cs2, c2, hR2, hp2, hNI2, hPc2, _, hMem2, hTail2, hSlot2, _, _⟩ :=
    sender_run_rounds_noHead (v := v) rfl rfl s₀ d₀ (S.ringCap + 1) 0 (by omega) (Or.inl rfl) hp1 hNI1 (fun _ => hAtS1)
  have hPc2' := hPc2 (Nat.succ_pos _)
  -- Now `slot 0` (`S.ringCap % S.ringCap = 0`) holds `S.itemVal s₀ d₀ S.ringCap f0`!
  have hSlot0Corrupt : c2.mem.cell (S.slotAddr s₀.val d₀.val 0 f0) = S.itemVal s₀ d₀ S.ringCap f0 := by
    have := hSlot2 (Nat.succ_pos _) f0
    simpa [Nat.mod_self] using this
  have hSt2 : c2.mem.cell (startOff s₀.val d₀.val) = .of .nat (encodeOffset (S.startVal s₀ d₀)) := by
    rw [hMem2 _ (by simp [startOff, tailAddr]) (fun sl fld heq => S.slotAddr_not_control _ _ sl fld (heq.symm ▸ isControlAddr_startOff _ _)),
      hMem1, DistState.cell_putCell_ne _ (by simp [startOff, endOff]), DistState.cell_putCell]
  have hEn2 : c2.mem.cell (endOff s₀.val d₀.val) = .of .nat (encodeOffset (S.endVal s₀ d₀)) := by
    rw [hMem2 _ (by simp [endOff, tailAddr]) (fun sl fld heq => S.slotAddr_not_control _ _ sl fld (heq.symm ▸ isControlAddr_endOff _ _)),
      hMem1, DistState.cell_putCell]
  -- 2. Receiver header + round 0 (copies corrupted `slot 0` into `outAddr d₀ (startVal s₀ d₀) f0`!)
  have hAtR2 : c2.pc rA = some (.ready (if v.offsetWait then .rWaitStart else .rLdStart)) := by
    rw [hPc2', Function.update_of_ne hSR.symm, hPc1, Function.update_of_ne hSR.symm]
    simp [c0, l, Launch.initial, ringLaunch, rA, recvGroup, s₀.isLt, d₀.isLt]
  obtain ⟨cs3, c3, hR3, hp3, hNI3, hPc3, hMem3, _, _, _, _⟩ :=
    recv_run_header (v := v) rfl hp2 hNI2 s₀ d₀ hAtR2 hSt2 hEn2
  have hAtR3 : c3.pc rA = some (.ready (.rWaitTail (S.startVal s₀ d₀) (S.routeLen s₀ d₀) 0)) := by
    rw [hPc3, Function.update_self, if_pos hPos]
  have hTail3 : c3.mem.cell (tailAddr s₀.val d₀.val) = .of .nat (S.ringCap + 1) := by
    rw [hMem3]; simpa using hTail2 (Nat.succ_pos _)
  obtain ⟨cs4, c4, hR4, hp4, hNI4, hPc4, hMem4, _, hOut4, _, _, _, _⟩ :=
    recv_run_one_round (v := v) rfl hp3 hNI3 s₀ d₀ 0 hPos hAtR3 (S.ringCap + 1) hTail3 (by omega)
  have hOut4Corrupt : c4.mem.cell (S.outAddr d₀.val (S.startVal s₀ d₀) f0) = S.itemVal s₀ d₀ S.ringCap f0 := by
    have := hOut4 f0; simpa [hMem3, hSlot0Corrupt] using this
  -- 3. Finish remaining sender rounds `S.ringCap + 1 .. routeLen - 1` + `.done`
  have hAtS4 : c4.pc sA = some (.ready (if S.ringCap + 1 < S.routeLen s₀ d₀ then senderEnterRound S v (S.ringCap + 1) else .done)) := by
    rw [hPc4, Function.update_of_ne hSR, hPc3, Function.update_of_ne hSR, hPc2', Function.update_self]
    simp
  let remS := S.routeLen s₀ d₀ - (S.ringCap + 1)
  obtain ⟨cs5, c5, hR5, hp5, hNI5, hPc5, hEq5, hMem5, hTail5, _, _, _⟩ :=
    sender_run_rounds_noHead (v := v) rfl rfl s₀ d₀ remS (S.ringCap + 1) (by omega) (Or.inl rfl) hp4 hNI4
      (fun hpos => by rw [hAtS4, if_pos (by omega)])
  have hPc5S : c5.pc sA = some (.ready .done) := by
    by_cases hrem : 0 < remS
    · rw [hPc5 hrem, Function.update_self, if_neg (by omega)]
    · rw [hEq5 (by omega), hAtS4, if_neg (by omega)]
  have hTail5Eq : c5.mem.cell (tailAddr s₀.val d₀.val) = .of .nat (S.routeLen s₀ d₀) := by
    by_cases hrem : 0 < remS
    · have := hTail5 hrem; rwa [show S.ringCap + 1 + remS = S.routeLen s₀ d₀ by omega] at this
    · rw [hEq5 (by omega), hMem4 _ (by simp [tailAddr, headAddr])
        (fun fld heq => S.outAddr_not_control d₀.val _ fld (heq.symm ▸ isControlAddr_tailAddr _ _)),
        hTail3, show S.ringCap + 1 = S.routeLen s₀ d₀ by omega]
  have hDoneS5 := step_done_of_ready (S := S) (v := v) hPc5S
    (by simp [ringLaunch, ringProgram, sA, senderGroup, s₀.isLt, d₀.isLt, ringSenderNext])
  let c6 : Config RingPC := { c5 with
    history := c5.history ++ [.segment sA ∅ ∅]
    pc := Function.update c5.pc sA none }
  have hNI6 : ∀ x ∈ c6.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
    intro x hx; simp [c6] at hx; rcases hx with hx | rfl; exact hNI5 x hx; intro _ _ h; cases h
  -- 4. Finish remaining receiver rounds `1 .. routeLen - 1` + `.done`
  have hPc5Other : ∀ a, a ≠ sA → c5.pc a = c4.pc a := fun a ha => by
    by_cases hrem : 0 < remS
    · rw [hPc5 hrem, Function.update_of_ne ha]
    · rw [hEq5 (by omega)]
  have hAtR6 : c6.pc rA = some (.ready (if 1 < S.routeLen s₀ d₀ then .rWaitTail (S.startVal s₀ d₀) (S.routeLen s₀ d₀) 1 else .done)) := by
    dsimp only [c6]
    rw [Function.update_of_ne hSR.symm, hPc5Other rA hSR.symm, hPc4, Function.update_self]
  obtain ⟨cs7, c7, hR7, hp7, hNI7, hPc7, hOut7⟩ :=
    recv_run_rounds_after0 (v := v) rfl s₀ d₀ f0 (S.routeLen s₀ d₀ - 1) 1 (Nat.le_refl _) (by omega)
      (c := c6) hp5 hNI6 hAtR6 hTail5Eq
  have hAtR7 : c7.pc rA = some (.ready .done) := by rw [hPc7, Function.update_self]
  have hDoneR7 := step_done_of_ready (S := S) (v := v) hAtR7
    (by simp [ringLaunch, ringProgram, rA, recvGroup, s₀.isLt, d₀.isLt, ringRecvNext])
  let c8 : Config RingPC := { c7 with
    history := c7.history ++ [.segment rA ∅ ∅]
    pc := Function.update c7.pc rA none }
  have hNI8 : ∀ x ∈ c8.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
    intro x hx; simp [c8] at hx; rcases hx with hx | rfl; exact hNI7 x hx; intro _ _ h; cases h
  -- 5. Finish all other routes
  have hOtherAt8 : ∀ p ∈ otherRoutes S.numRanks s₀ d₀,
      c8.pc (senderGroup p.1.val p.2.val) = some (.ready .sStartOff) ∧
      c8.pc (recvGroup p.2.val p.1.val) = some (.ready (if v.offsetWait then .rWaitStart else .rLdStart)) := by
    intro p hp'
    have hneP : p ≠ (s₀, d₀) := (mem_otherRoutes_iff _ _ _ _ _).mp hp'
    have hneS : senderGroup p.1.val p.2.val ≠ sA := fun heq => by
      have ⟨hs, hd⟩ := senderGroup_inj heq; exact hneP (Prod.ext (Fin.ext hs) (Fin.ext hd))
    have hneR : recvGroup p.2.val p.1.val ≠ rA := fun heq => by
      have ⟨hd, hs⟩ := recvGroup_inj heq; exact hneP (Prod.ext (Fin.ext hs) (Fin.ext hd))
    refine ⟨?_, ?_⟩
    · dsimp only [c8]
      rw [Function.update_of_ne (senderGroup_ne_recvGroup p.1.val p.2.val d₀.val s₀.val),
        hPc7, Function.update_of_ne (senderGroup_ne_recvGroup p.1.val p.2.val d₀.val s₀.val)]
      dsimp only [c6]
      rw [Function.update_of_ne hneS, hPc5Other _ hneS,
        hPc4, Function.update_of_ne (senderGroup_ne_recvGroup p.1.val p.2.val d₀.val s₀.val),
        hPc3, Function.update_of_ne (senderGroup_ne_recvGroup p.1.val p.2.val d₀.val s₀.val),
        hPc2', Function.update_of_ne hneS, hPc1, Function.update_of_ne hneS]
      simp [c0, l, Launch.initial, ringLaunch, senderGroup, p.1.isLt, p.2.isLt]
    · dsimp only [c8]
      rw [Function.update_of_ne hneR, hPc7, Function.update_of_ne hneR]
      dsimp only [c6]
      rw [Function.update_of_ne (senderGroup_ne_recvGroup s₀.val d₀.val p.2.val p.1.val).symm,
        hPc5Other _ (senderGroup_ne_recvGroup s₀.val d₀.val p.2.val p.1.val).symm,
        hPc4, Function.update_of_ne hneR, hPc3, Function.update_of_ne hneR,
        hPc2', Function.update_of_ne (senderGroup_ne_recvGroup s₀.val d₀.val p.2.val p.1.val).symm,
        hPc1, Function.update_of_ne (senderGroup_ne_recvGroup s₀.val d₀.val p.2.val p.1.val).symm]
      simp [c0, l, Launch.initial, ringLaunch, recvGroup, p.1.isLt, p.2.isLt]
  obtain ⟨csO, c9, hR9, hp9, _, hDoneO, hOtherO, hMem9⟩ :=
    run_route_list_complete (v := v) rfl rfl s₀ d₀ hPos f0
      (otherRoutes S.numRanks s₀ d₀) (otherRoutes_nodup _ _ _)
      (fun p hp' => (mem_otherRoutes_iff _ _ _ _ _).mp hp') (c := c8) hp7 hNI8 hOtherAt8
  have hComp9 : Complete c9 := complete_of_all_routes_done S v hp9
    (fun s d => by
      by_cases h : (s, d) = (s₀, d₀)
      · rcases Prod.mk.inj h with ⟨rfl, rfl⟩
        rw [hOtherO sA (fun p hp' => ⟨fun heq => by
            have ⟨hs, hd⟩ := senderGroup_inj heq
            exact (mem_otherRoutes_iff _ _ _ _ _).mp hp' (Prod.ext (Fin.ext hs.symm) (Fin.ext hd.symm)),
            senderGroup_ne_recvGroup _ _ _ _⟩)]
        dsimp only [c8]
        rw [Function.update_of_ne hSR, hPc7, Function.update_of_ne hSR]
        dsimp only [c6]; simp
      · exact (hDoneO (s, d) ((mem_otherRoutes_iff _ _ _ _ _).mpr h)).1)
    (fun s d => by
      by_cases h : (s, d) = (s₀, d₀)
      · rcases Prod.mk.inj h with ⟨rfl, rfl⟩
        rw [hOtherO rA (fun p hp' => ⟨(senderGroup_ne_recvGroup _ _ _ _).symm,
            fun heq => by
              have ⟨hd, hs⟩ := recvGroup_inj heq
              exact (mem_otherRoutes_iff _ _ _ _ _).mp hp' (Prod.ext (Fin.ext hs.symm) (Fin.ext hd.symm))⟩)]
        dsimp only [c8]; simp
      · exact (hDoneO (s, d) ((mem_otherRoutes_iff _ _ _ _ _).mpr h)).2)
    (fun a haS haR => by
      rw [hOtherO a (fun p _ => ⟨haS p.1 p.2, haR p.1 p.2⟩)]
      dsimp only [c8]
      rw [Function.update_of_ne (haR s₀ d₀), hPc7, Function.update_of_ne (haR s₀ d₀)]
      dsimp only [c6]
      rw [Function.update_of_ne (haS s₀ d₀), hPc5Other a (haS s₀ d₀),
        hPc4, Function.update_of_ne (haR s₀ d₀), hPc3, Function.update_of_ne (haR s₀ d₀),
        hPc2', Function.update_of_ne (haS s₀ d₀), hPc1, Function.update_of_ne (haS s₀ d₀)]
      exact initial_pc_other_none S v σ₀ a haS haR)
  have hRunAll : Run l c0 _ c9 :=
    run_trans (run_trans (run_trans (run_trans (run_trans (run_trans (run_trans
      hR1 hR2) hR3) hR4) hR5) (.cons hDoneS5 (.nil _))) (run_trans hR7 (.cons hDoneR7 (.nil _)))) hR9
  have hPost := hImpl.2 _ _ hRunAll hComp9
  have hOut9 : c9.mem.cell (S.outAddr d₀.val (S.startVal s₀ d₀) f0) = S.itemVal s₀ d₀ S.ringCap f0 := by
    rw [hMem9]; change c7.mem.cell _ = _; rw [hOut7]
    change c5.mem.cell _ = _
    rw [hMem5 _ (fun heq => S.outAddr_not_control d₀.val _ f0 (heq ▸ isControlAddr_tailAddr _ _))
      (fun sl fld => (S.slotAddr_ne_outAddr _ _ _ _ _ _ _).symm)]
    exact hOut4Corrupt
  exact hNotQ (hOut9 ▸ hPost)

/-- **Generic negative control (iii) — unrepaired relaxed head publication (`headMode := sysRlx`, G2(a)):**
for ANY schema `S`, ANY `ringCap ≥ 1`, ANY cross-rank route `s₀ ≠ d₀` wrapping the ring
(`S.ringCap < S.routeLen s₀ d₀`), and ANY field `f0 : Fin S.numFields`,
`ringLaunch S unrepairedHeadModeRingVariant` exhibits a concrete cross-rank `DataRace` (`¬ DRF`)
on ring slot `0` (`S.slotAddr s₀ d₀ 0 f0`) between receiver round `0`'s plain load and
sender round `S.ringCap`'s plain store! -/
theorem neg_ring_unrepairedHeadMode_not_drf (S : RingSchema) (σ₀ : DistState)
    (hZero : RingChannelZero S.numRanks σ₀)
    (s₀ d₀ : Fin S.numRanks) (hne : s₀ ≠ d₀) (hWrap : S.ringCap < S.routeLen s₀ d₀)
    (f0 : Fin S.numFields) :
    ¬ DRF (ringLaunch S unrepairedHeadModeRingVariant) σ₀ := by
  intro hDRF
  let v := unrepairedHeadModeRingVariant
  let l := ringLaunch S v
  let sA := senderGroup s₀.val d₀.val
  let rA := recvGroup d₀.val s₀.val
  have hSR : sA ≠ rA := senderGroup_ne_recvGroup _ _ _ _
  have hPos : 0 < S.routeLen s₀ d₀ := by have := S.hCap; omega
  have hCapPos : 0 < S.ringCap := by have := S.hCap; omega
  let c0 := l.initial σ₀
  -- 1. Sender header + rounds `0 .. S.ringCap - 1` (none wait on `head`!)
  have hAtS0 : c0.pc sA = some (.ready .sStartOff) := by
    simp [c0, l, Launch.initial, ringLaunch, sA, senderGroup, s₀.isLt, d₀.isLt]
  obtain ⟨cs1, c1, hR1, hp1, hNI1, hPc1, hMem1, _, hProg1⟩ :=
    sender_run_header (v := v) rfl rfl (fun _ hx => by cases hx) s₀ d₀ hAtS0
  have hAtS1 : c1.pc sA = some (.ready (senderEnterRound S v 0)) := by rw [hPc1, Function.update_self, if_pos hPos]
  obtain ⟨cs2, c2, hR2, hp2, hNI2, hPc2, _, hMem2, hTail2, _, hHist2, hProg2⟩ :=
    sender_run_rounds_noHead (v := v) rfl rfl s₀ d₀ S.ringCap 0 (by omega) (Or.inr (by omega)) hp1 hNI1 (fun _ => hAtS1)
  have hPc2' := hPc2 hCapPos
  -- Every occurrence in `c2.history` belongs to `sA` (none to `rA`!)
  have hAllS2 : ∀ (i : Nat) (x : Occurrence), c2.history[i]? = some x → x.program? = some sA := by
    intro i x hi
    by_cases hlt1 : i < c1.history.length
    · have hSome : c1.history[i]? = some x := by
        cases hci : c1.history[i]? with
        | none => exact absurd (List.getElem?_eq_none_iff.mp hci) (Nat.not_le.mpr hlt1)
        | some y => have hy := hHist2 i y hci; rw [hi] at hy; cases hy; rfl
      exact hProg1 i x (by simp [c0, l, Launch.initial]) hSome
    · exact hProg2 i x (Nat.not_lt.mp hlt1) hi
  -- 2. Receiver header + round 0 (writes `headAddr := 1` in RELAXED mode `sysRlx`!)
  have hSt2 : c2.mem.cell (startOff s₀.val d₀.val) = .of .nat (encodeOffset (S.startVal s₀ d₀)) := by
    rw [hMem2 _ (by simp [startOff, tailAddr]) (fun sl fld heq => S.slotAddr_not_control _ _ sl fld (heq.symm ▸ isControlAddr_startOff _ _)),
      hMem1, DistState.cell_putCell_ne _ (by simp [startOff, endOff]), DistState.cell_putCell]
  have hEn2 : c2.mem.cell (endOff s₀.val d₀.val) = .of .nat (encodeOffset (S.endVal s₀ d₀)) := by
    rw [hMem2 _ (by simp [endOff, tailAddr]) (fun sl fld heq => S.slotAddr_not_control _ _ sl fld (heq.symm ▸ isControlAddr_endOff _ _)),
      hMem1, DistState.cell_putCell]
  have hAtR2 : c2.pc rA = some (.ready (if v.offsetWait then .rWaitStart else .rLdStart)) := by
    rw [hPc2', Function.update_of_ne hSR.symm, hPc1, Function.update_of_ne hSR.symm]
    simp [c0, l, Launch.initial, ringLaunch, rA, recvGroup, s₀.isLt, d₀.isLt]
  obtain ⟨cs3, c3, hR3, hp3, hNI3, hPc3, hMem3, hHist3, hLen23, _, hNR3⟩ :=
    recv_run_header (v := v) rfl hp2 hNI2 s₀ d₀ hAtR2 hSt2 hEn2
  have hAtR3 : c3.pc rA = some (.ready (.rWaitTail (S.startVal s₀ d₀) (S.routeLen s₀ d₀) 0)) := by
    rw [hPc3, Function.update_self, if_pos hPos]
  have hTail3 : c3.mem.cell (tailAddr s₀.val d₀.val) = .of .nat S.ringCap := by
    rw [hMem3]; simpa using hTail2 hCapPos
  obtain ⟨cs4, c4, hR4, hp4, hNI4, hPc4, _, hHead4, _, hHist4, hOccR4, _, hNR4⟩ :=
    recv_run_one_round (v := v) rfl hp3 hNI3 s₀ d₀ 0 hPos hAtR3 S.ringCap hTail3 hCapPos
  have hModeNR : modeNoRelease v.headMode = true := by
    simp [v, unrepairedHeadModeRingVariant, sysRlx, modeNoRelease, MemOrder.releases]
  have hNR4' := hNR4 hModeNR
  obtain ⟨idxR, hIdxRGe, hIdxRLt, hAtIdxR⟩ := hOccR4 f0
  -- 3. Sender round `S.ringCap` (passes `waitHead` since `head = 1 ≥ S.ringCap + 1 - S.ringCap`, writes `slot 0`!)
  have hAtS4 : c4.pc sA = some (.ready (senderEnterRound S v S.ringCap)) := by
    rw [hPc4, Function.update_of_ne hSR, hPc3, Function.update_of_ne hSR, hPc2', Function.update_self]
    simp [hWrap]
  obtain ⟨cs5, c5, hR5, _, _, _, _, _, _, hHist5, hOccW5, hProg5⟩ :=
    sender_run_one_round (v := v) rfl rfl hp4 hNI4 s₀ d₀ S.ringCap hWrap hAtS4
      (fun _ _ => ⟨1, hHead4, by omega⟩)
  obtain ⟨idxW, hIdxWGe, hIdxWLt, hAtIdxW⟩ := hOccW5 f0
  have hRun5 : Run l c0 _ c5 := run_trans (run_trans (run_trans (run_trans hR1 hR2) hR3) hR4) hR5
  apply hDRF _ _ hRun5
  -- DataRace between `idxR` (`rA` plain load of `slot 0`) and `idxW` (`sA` plain store to `slot 0`)!
  refine ⟨idxR, idxW,
    .issued rA (ldCell rA (S.slotAddr s₀.val d₀.val 0 f0) .plain),
    .issued sA (stCell sA (S.slotAddr s₀.val d₀.val 0 f0) .plain (S.itemVal s₀ d₀ S.ringCap f0)),
    S.slotAddr s₀.val d₀.val 0 f0, .load, .store, .plain, .plain,
    by omega,
    by simpa using hHist5 idxR _ hAtIdxR,
    by simpa [Nat.mod_self] using hAtIdxW,
    by simp [Occurrence.access, ldCell, Event.accesses],
    by simp [Occurrence.access, stCell, Event.accesses],
    Or.inr rfl,
    by simp [Mode.AtomicFor],
    ?_⟩
  intro hHB
  have hProg := no_hb_out_of_agent (a := rA)
    (xi := .issued rA (ldCell rA (S.slotAddr s₀.val d₀.val 0 f0) .plain))
    (xj := .issued sA (stCell sA (S.slotAddr s₀.val d₀.val 0 f0) .plain (S.itemVal s₀ d₀ S.ringCap f0)))
    (hNoRel := fun k x hk hp => by
      by_cases hlt4 : k < c4.history.length
      · have hSome4 : c4.history[k]? = some x := by
          cases hck : c4.history[k]? with
          | none => exact absurd (List.getElem?_eq_none_iff.mp hck) (Nat.not_le.mpr hlt4)
          | some y => have hy := hHist5 k y hck; rw [hk] at hy; cases hy; rfl
        by_cases hlt3 : k < c3.history.length
        · have hSome3 : c3.history[k]? = some x := by
            cases hck : c3.history[k]? with
            | none => exact absurd (List.getElem?_eq_none_iff.mp hck) (Nat.not_le.mpr hlt3)
            | some y => have hy := hHist4 k y hck; rw [hSome4] at hy; cases hy; rfl
          by_cases hlt2 : k < c2.history.length
          · have hSome2 : c2.history[k]? = some x := by
              cases hck : c2.history[k]? with
              | none => exact absurd (List.getElem?_eq_none_iff.mp hck) (Nat.not_le.mpr hlt2)
              | some y => have hy := hHist3 k y hck; rw [hSome3] at hy; cases hy; rfl
            have hS := hAllS2 k x hSome2
            rw [hp] at hS; exact absurd (Option.some.inj hS).symm hSR
          · exact hNR3 k x (Nat.not_lt.mp hlt2) hSome3 hp
        · exact hNR4' k x (Nat.not_lt.mp hlt3) hSome4 hp
      · have hS := hProg5 k x (Nat.not_lt.mp hlt4) hk
        rw [hp] at hS; exact absurd (Option.some.inj hS).symm hSR)
    (hi := by simpa using hHist5 idxR _ hAtIdxR) (hpi := rfl)
    (hj := by simpa [Nat.mod_self] using hAtIdxW) hHB
  simp [Occurrence.program?] at hProg
  exact hSR hProg

end VeriTile.Bench.TileScaleDeepEPV1.Parametric
