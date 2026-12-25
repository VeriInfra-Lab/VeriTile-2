import bench.tilelang.deepep_v1_combine.ParametricS4Extended
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # DeepEP v1 K28 General Non-Blocking Coordinator & Real `warp_retired` S4 (`#2600` Gap 4)

UNSIGNED. Additive module outside the signed claim; does NOT modify `ParametricS4Extended.lean`,
`EndToEnd.lean`, `EndToEndK22Extended.lean`, `EndToEndMultiChannelChain.lean`, or any signed/frozen
file.

`ParametricS4Extended.lean` (`#2610`) proved the multi-channel, multi-hidden, chunked,
multi-reduction-warp K28 S4 theorems under two documented idealizations (`DC:239–265`, `DC:230–232`,
`DC:350`):
1. A narrower per-chunk blocking coordinator (`extCoordNext`) that waited for each chunk's tail and
   each warp's fixed lagging target `chTargetHead = chChunkEnd - (numRedWarps - 1)`.
2. A retirement substitution (`retireWH`) storing `chCount` into `warp_channel_head_idx` in place of
   the source's `warp_retired` flag array (`DC:230–232`, `DC:350`).

This module closes both idealizations simultaneously in `generalCombineS4Launch` for the repaired
G2(a) + G3 (`#636`, `combine-cta.patch` + `dispatch-release.patch`) variant:
1. **Real `warp_retired` array (`DC:230–232`, `DC:350`):** CTA-shared
   `extWarpRetired c s w := ⟨.shared (extRecvCta c s), "warp_retired", w⟩` initialized to `0`.
   Each reduction warp executes its round-robin tokens and on exit stores `extWarpRetired c s w := 1`
   with `cta`-release ordering (or `.plain` when `ctaSharedPlain = true` or `warpRetiredPlain = true`),
   completely eliminating `retireWH`.
2. **Exact non-blocking `DC:239–265` coordinator loop (`genCoordNext`) with ZERO schedule
   restriction:**
   - Acquires `warp_retired[w]` (`cta`-acquire) for all `w : Fin numRedWarps`; if all nonzero, exits.
   - Otherwise `sys`-acquires `channel_tail_idx[c, d]` and `cta`-releases `shared_channel_tail_idx[d]`.
   - Loops `w : Fin numRedWarps`, `cta`-acquires `warp_retired[w]`, and for each non-retired `w`
     (`val == 0`) `cta`-acquires `warp_channel_head_idx[w, d]` and tracks the running minimum
     `min_head`.
   - If at least one warp was non-retired and `min_head > lastHead`, publishes
     `channel_head_idx[c, d] := min_head` (`sys`-release in G2(a) repair, `sys`-relaxed when
     `headStoreRelaxed = true`) and updates `lastHead := min_head`; then loops back.
3. **Decoupled capacity parameter (`GeneralCombineParams`):**
   - `hChunkLeCap : chunk ≤ cap` suffices for `SoundLaunch`, `NoFault`, `DRF`, `Safe`,
     `ImplementsAll`, and `complete_post` across ALL S4 schedules/interleavings.
   - `hCap : chunk + (numRedWarps - 1) ≤ cap` is required ONLY as a theorem hypothesis on liveness
     (`CanCompleteFromEveryPrefix` / `Completes`).
4. **Tightness of `hCap` (`neg_genK28_cap_below_chunk_plus_warps_deadlocks`):**
   When `chunk ≤ cap` holds but `hCap` fails by 1 (e.g., `chunk = 1, numRedWarps = 2, cap = 1` with
   two tokens routed to the same peer), `Safe ∧ DRF ∧ ImplementsAll` hold while `¬ Completes` holds —
   showing `hCap` is a sharp liveness condition of the `combine.py` `DC:233–345` algorithm itself.
5. **Single-change negative controls:**
   - `headStoreRelaxed := true` (G2(a)) → `¬ DRF` on any ring-reusing channel.
   - `ctaSharedPlain := true` (G3) → `¬ DRF` on any ring-reusing channel.
   - `warpRetiredPlain := true` (isolated `warp_retired` G3 control) → `¬ DRF` on any `0 < n`.
   - `symmOn := false` → 1-step `Fault` (`¬ Safe`) on any cross-rank routed channel.

### Remaining Idealized Aspects (Disclosed Honestly)
- Repaired G2(a) + G3 (`#636`) variant (not pinned `combine.py` as written).
- Side condition `hSentinel : T ≤ k27Sentinel` (`2^25`), and `hCap` for liveness.
- Omitted auxiliary `src_idx` and `topk_weights` transfers (`DC:198–210`, `DC:327–339`).
- One sender warp-group agent per `(channel, s, d)` triple, blocking `.wait` events on sender room
  and reduction-warp shared-tail waits (coordinator loop itself is fully non-blocking), `Nat`
  counters rather than `int32`, exact reals (`ℝ`), and hand-written S4 transcription
  (`#1606` / `#2597` / `#2804` / `#1557`). -/

namespace VeriTile.Bench.TileScaleDeepEPV1Combine.ParametricS4General

open scoped BigOperators
open VeriTile.Dist
open VeriTile.Triton (MemCell)
open VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric
open VeriTile.Bench.TileScaleDeepEPV1Combine.ParametricS4
  (readNatCell readIntCell readNatCellOpt readIntCellOpt readRealCellOpt)
open VeriTile.Bench.TileScaleDeepEPV1Combine.ParametricS4Extended
  (ExtendedCombineParams extSendCta extRecvCta extSenderAgent extCoordAgent extRedAgent
   extXAddr extSendHeadAddr extChannelSlot extChannelTail extChannelHead extSharedTail
   extWarpHead extRecvOut extChannelSlot_inj extRecvOut_inj extChannelTail_inj
   extChannelHead_inj extSharedTail_inj extWarpHead_inj)

/-! ## Section 1: Decoupled General Parameters and Channel/Chunk/Warp Arithmetic -/

/-- Symbolic parameter bundle for general non-blocking K28 (`combine_main`, `DC:119–352`).
Requires ONLY `hChunkLeCap : chunk ≤ cap`; `hCap : chunk + (numRedWarps - 1) ≤ cap` is decoupled
and required ONLY for liveness (`CanCompleteFromEveryPrefix` / `Completes`). -/
structure GeneralCombineParams where
  n : Nat
  T : Nat
  cap : Nat
  numChannels : Nat
  hidden : Nat
  chunk : Nat
  numRedWarps : Nat
  hChannels : 0 < numChannels
  hHidden : 0 < hidden
  hChunk : 0 < chunk
  hRedWarps : 0 < numRedWarps
  hChunkLeCap : chunk ≤ cap
  hSentinel : T ≤ k27Sentinel
  R : MoERouting n T
  off : Fin numChannels → Fin n → Fin n → Nat

namespace GeneralCombineParams

variable (G : GeneralCombineParams)

/-- Forget `hCap` from `ExtendedCombineParams` to obtain `GeneralCombineParams`. -/
def ofExtended (E : ExtendedCombineParams) : GeneralCombineParams where
  n := E.n
  T := E.T
  cap := E.cap
  numChannels := E.numChannels
  hidden := E.hidden
  chunk := E.chunk
  numRedWarps := E.numRedWarps
  hChannels := E.hChannels
  hHidden := E.hHidden
  hChunk := E.hChunk
  hRedWarps := E.hRedWarps
  hChunkLeCap := E.chunk_le_cap
  hSentinel := E.hSentinel
  R := E.R
  off := E.off

/-- Upgrade `GeneralCombineParams` to `ExtendedCombineParams` when `hCap` holds. -/
def toExtended (hCap : G.chunk + (G.numRedWarps - 1) ≤ G.cap) : ExtendedCombineParams where
  n := G.n
  T := G.T
  cap := G.cap
  numChannels := G.numChannels
  hidden := G.hidden
  chunk := G.chunk
  numRedWarps := G.numRedWarps
  hChannels := G.hChannels
  hHidden := G.hHidden
  hChunk := G.hChunk
  hRedWarps := G.hRedWarps
  hCap := hCap
  hSentinel := G.hSentinel
  R := G.R
  off := G.off

theorem cap_pos : 0 < G.cap := Nat.lt_of_lt_of_le G.hChunk G.hChunkLeCap

/-- Ceiling token stride per channel (`DC:270`). -/
def tokensPerChannel : Nat := (G.T + G.numChannels - 1) / G.numChannels

/-- Start token index of channel `c` (`DC:272`). -/
def chTokenStart (c : Fin G.numChannels) : Nat :=
  min (G.tokensPerChannel * c.val) G.T

/-- End token index (exclusive) of channel `c` (`DC:273`). -/
def chTokenEnd (c : Fin G.numChannels) : Nat :=
  min (G.chTokenStart c + G.tokensPerChannel) G.T

theorem tokensPerChannel_mul_ge : G.T ≤ G.tokensPerChannel * G.numChannels := by
  unfold tokensPerChannel
  have hC := G.hChannels
  by_cases hT : G.T = 0
  · simp [hT]
  · have hdiv := Nat.div_add_mod (G.T + G.numChannels - 1) G.numChannels
    have hmod := Nat.mod_lt (G.T + G.numChannels - 1) hC
    rw [Nat.mul_comm]
    omega

theorem tokensPerChannel_pos (hT : 0 < G.T) : 0 < G.tokensPerChannel := by
  have h := G.tokensPerChannel_mul_ge
  by_contra h0
  have hz : G.tokensPerChannel = 0 := by omega
  rw [hz, Nat.zero_mul] at h
  omega

theorem chTokenStart_le_end (c : Fin G.numChannels) : G.chTokenStart c ≤ G.chTokenEnd c := by
  unfold chTokenEnd
  exact le_min (Nat.le_add_right _ _) (Nat.min_le_right _ _)

theorem chTokenEnd_le_T (c : Fin G.numChannels) : G.chTokenEnd c ≤ G.T :=
  Nat.min_le_right _ _

/-- Unique channel owning token `t : Fin G.T`. -/
def tokenChannel (t : Fin G.T) : Fin G.numChannels :=
  ⟨t.val / G.tokensPerChannel, by
    have hT : 0 < G.T := Nat.lt_of_le_of_lt (Nat.zero_le _) t.isLt
    have hP := G.tokensPerChannel_pos hT
    exact (Nat.div_lt_iff_lt_mul hP).2
      (Nat.lt_of_lt_of_le t.isLt (by rw [Nat.mul_comm]; exact G.tokensPerChannel_mul_ge))⟩

theorem token_mem_own_channel (t : Fin G.T) :
    G.chTokenStart (G.tokenChannel t) ≤ t.val ∧ t.val < G.chTokenEnd (G.tokenChannel t) := by
  have hT : 0 < G.T := Nat.lt_of_le_of_lt (Nat.zero_le _) t.isLt
  have hP := G.tokensPerChannel_pos hT
  have hDM := Nat.div_add_mod t.val G.tokensPerChannel
  have hMod := Nat.mod_lt t.val hP
  have hMul : G.tokensPerChannel * (G.tokenChannel t).val ≤ t.val := by
    dsimp [tokenChannel]; omega
  have hLt : t.val < G.tokensPerChannel * (G.tokenChannel t).val + G.tokensPerChannel := by
    dsimp [tokenChannel]; omega
  have hMinEq : G.chTokenStart (G.tokenChannel t) = G.tokensPerChannel * (G.tokenChannel t).val :=
    Nat.min_eq_left (Nat.le_of_lt (Nat.lt_of_le_of_lt hMul t.isLt))
  constructor
  · rw [hMinEq]; exact hMul
  · unfold chTokenEnd; rw [hMinEq]; exact lt_min hLt t.isLt

theorem token_channel_unique (t : Fin G.T) (c : Fin G.numChannels)
    (hLo : G.chTokenStart c ≤ t.val) (hHi : t.val < G.chTokenEnd c) :
    c = G.tokenChannel t := by
  have hT : 0 < G.T := Nat.lt_of_le_of_lt (Nat.zero_le _) t.isLt
  have hP := G.tokensPerChannel_pos hT
  have hStLt : G.chTokenStart c < G.T := Nat.lt_of_le_of_lt hLo t.isLt
  have hStEq : G.chTokenStart c = G.tokensPerChannel * c.val := by
    unfold chTokenStart at hStLt ⊢; omega
  rw [hStEq] at hLo
  have hEnLe : G.chTokenEnd c ≤ G.tokensPerChannel * c.val + G.tokensPerChannel := by
    unfold chTokenEnd; rw [hStEq]; exact Nat.min_le_left _ _
  have hLt : t.val < G.tokensPerChannel * c.val + G.tokensPerChannel := Nat.lt_of_lt_of_le hHi hEnLe
  apply Fin.ext
  dsimp [tokenChannel]
  have h1 : c.val ≤ t.val / G.tokensPerChannel :=
    (Nat.le_div_iff_mul_le hP).2 (by rw [Nat.mul_comm]; exact hLo)
  have h2 : t.val / G.tokensPerChannel < c.val + 1 :=
    (Nat.div_lt_iff_lt_mul hP).2 (by rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm]; exact hLt)
  omega

/-- Reduction warp owning token `t` within channel `c` (`DC:276`). -/
def tokenWarp (c : Fin G.numChannels) (t : Nat) : Fin G.numRedWarps :=
  ⟨(t - G.chTokenStart c) % G.numRedWarps, Nat.mod_lt _ G.hRedWarps⟩

/-- Channel-local routed token count in `[chTokenStart c, min t (chTokenEnd c))`. -/
def chPos (c : Fin G.numChannels) (s d : Fin G.n) (t : Nat) : Nat :=
  pos G.R s d (min t (G.chTokenEnd c)) - pos G.R s d (G.chTokenStart c)

/-- Total routed tokens from `d` to `s` in channel `c`. -/
def chCount (c : Fin G.numChannels) (s d : Fin G.n) : Nat :=
  G.chPos c s d (G.chTokenEnd c)

theorem chPos_mono (c : Fin G.numChannels) (s d : Fin G.n) {t₁ t₂ : Nat} (h : t₁ ≤ t₂) :
    G.chPos c s d t₁ ≤ G.chPos c s d t₂ := by
  unfold chPos
  exact Nat.sub_le_sub_right
    (pos_mono G.R s d (by omega : min t₁ (G.chTokenEnd c) ≤ min t₂ (G.chTokenEnd c))) _

theorem chPos_le_chCount (c : Fin G.numChannels) (s d : Fin G.n) (t : Nat) :
    G.chPos c s d t ≤ G.chCount c s d := by
  unfold chCount chPos
  rw [Nat.min_self]
  exact Nat.sub_le_sub_right (pos_mono G.R s d (Nat.min_le_right _ _)) _

theorem chPos_start (c : Fin G.numChannels) (s d : Fin G.n) :
    G.chPos c s d (G.chTokenStart c) = 0 := by
  unfold chPos
  rw [Nat.min_eq_left (G.chTokenStart_le_end c)]
  exact Nat.sub_self _

theorem chPos_succ (c : Fin G.numChannels) (s d : Fin G.n) (t : Fin G.T)
    (hLo : G.chTokenStart c ≤ t.val) (hHi : t.val < G.chTokenEnd c) :
    G.chPos c s d (t.val + 1) = G.chPos c s d t.val + (if d ∈ G.R.dest s t then 1 else 0) := by
  unfold chPos
  have h1 : min (t.val + 1) (G.chTokenEnd c) = t.val + 1 := Nat.min_eq_left hHi
  have h2 : min t.val (G.chTokenEnd c) = t.val := Nat.min_eq_left (Nat.le_of_lt hHi)
  rw [h1, h2, pos_succ]
  have hGe : pos G.R s d (G.chTokenStart c) ≤ pos G.R s d t.val := pos_mono G.R s d hLo
  omega

theorem chPos_sub_le (c : Fin G.numChannels) (s d : Fin G.n) {t₁ t₂ : Nat} (h : t₁ ≤ t₂) :
    G.chPos c s d t₂ - G.chPos c s d t₁ ≤ t₂ - t₁ := by
  have hBase : ∀ a b : Nat, a ≤ b → pos G.R s d b - pos G.R s d a ≤ b - a := by
    intro a b hab
    induction hab with
    | refl => simp
    | @step m hle ih =>
      by_cases hm : m < G.T
      · have hs : pos G.R s d (m + 1) = pos G.R s d m + if d ∈ G.R.dest s ⟨m, hm⟩ then 1 else 0 :=
          pos_succ G.R s d ⟨m, hm⟩
        have hpm := pos_mono G.R s d hle
        have hih : pos G.R s d m - pos G.R s d a ≤ m - a := ih
        change pos G.R s d (m + 1) - pos G.R s d a ≤ m + 1 - a
        rw [hs]
        have hstep1 : (if d ∈ G.R.dest s ⟨m, hm⟩ then 1 else 0) ≤ 1 := by split <;> omega
        have hle' : a ≤ m := hle
        omega
      · have hs := pos_succ_of_ge G.R s d (Nat.le_of_not_lt hm)
        change pos G.R s d (m + 1) - pos G.R s d a ≤ m + 1 - a
        rw [hs]
        have : pos G.R s d m - pos G.R s d a ≤ m - a := ih
        omega
  unfold chPos
  have hm1 : min t₁ (G.chTokenEnd c) ≤ min t₂ (G.chTokenEnd c) := by omega
  have hStep := hBase _ _ hm1
  have hMon1 := pos_mono G.R s d hm1
  have hDiff : min t₂ (G.chTokenEnd c) - min t₁ (G.chTokenEnd c) ≤ t₂ - t₁ := by omega
  omega

theorem chCount_le_T (c : Fin G.numChannels) (s d : Fin G.n) : G.chCount c s d ≤ G.T := by
  unfold chCount chPos
  have h1 := pos_le_self G.R s d (min (G.chTokenEnd c) (G.chTokenEnd c))
  have h2 := G.chTokenEnd_le_T c
  omega

/-- Chunk end index for round `b` (`DC:173`). -/
def chChunkEnd (c : Fin G.numChannels) (s d : Fin G.n) (b : Nat) : Nat :=
  min ((b + 1) * G.chunk) (G.chCount c s d)

theorem chChunkEnd_le_count (c : Fin G.numChannels) (s d : Fin G.n) (b : Nat) :
    G.chChunkEnd c s d b ≤ G.chCount c s d :=
  Nat.min_le_right _ _

/-- Per-channel post-K27 `send_head[t, d]` on rank `s` (`DC:51–69`). -/
def chSendHead (c : Fin G.numChannels) (s : Fin G.n) (t : Fin G.T) (d : Fin G.n) : Int :=
  if d ∈ G.R.dest s t then (G.chPos c s d t.val : Int)
  else if G.chPos c s d (t.val + 1) < G.chCount c s d then -(G.chPos c s d (t.val + 1) : Int) - 1
  else -(k27Sentinel : Int) - 1

theorem chSendHead_nonneg (c : Fin G.numChannels) (s : Fin G.n) (t : Fin G.T) (d : Fin G.n) :
    0 ≤ G.chSendHead c s t d ↔ d ∈ G.R.dest s t := by
  unfold chSendHead
  by_cases h : d ∈ G.R.dest s t
  · simp [h]
  · simp only [h, if_false, iff_false, not_le]; split <;> omega

theorem chSendHead_toNat (c : Fin G.numChannels) (s : Fin G.n) (t : Fin G.T) (d : Fin G.n)
    (h : d ∈ G.R.dest s t) : (G.chSendHead c s t d).toNat = G.chPos c s d t.val := by
  simp [chSendHead, h]

theorem nextHead_chSendHead (c : Fin G.numChannels) (s : Fin G.n) (t : Fin G.T) (d : Fin G.n)
    (hLo : G.chTokenStart c ≤ t.val) (hHi : t.val < G.chTokenEnd c) :
    nextHead (G.chSendHead c s t d) = G.chPos c s d (t.val + 1) ∨
      (nextHead (G.chSendHead c s t d) = k27Sentinel ∧ G.chPos c s d (t.val + 1) = G.chCount c s d) := by
  have hLe := G.chPos_le_chCount c s d (t.val + 1)
  have hSucc := G.chPos_succ c s d t hLo hHi
  unfold nextHead chSendHead
  by_cases h : d ∈ G.R.dest s t
  · left; simp only [h, ↓reduceIte] at hSucc ⊢; omega
  · simp only [h, ↓reduceIte, Nat.add_zero] at hSucc ⊢
    by_cases hlt : G.chPos c s d (t.val + 1) < G.chCount c s d
    · left; simp only [hlt, ↓reduceIte]; split <;> omega
    · right; simp only [hlt, ↓reduceIte]; refine ⟨?_, by omega⟩; split <;> omega

theorem nextHead_chSendHead_mono (c : Fin G.numChannels) (s d : Fin G.n)
    {t₁ t₂ : Fin G.T} (hLo₁ : G.chTokenStart c ≤ t₁.val) (hHi₁ : t₁.val < G.chTokenEnd c)
    (hLo₂ : G.chTokenStart c ≤ t₂.val) (hHi₂ : t₂.val < G.chTokenEnd c)
    (hle : t₁.val < t₂.val) :
    nextHead (G.chSendHead c s t₁ d) ≤ nextHead (G.chSendHead c s t₂ d) := by
  have hSent : G.chCount c s d ≤ k27Sentinel := Nat.le_trans (G.chCount_le_T c s d) G.hSentinel
  rcases G.nextHead_chSendHead c s t₁ d hLo₁ hHi₁ with h1 | ⟨h1, hFull1⟩
  · rcases G.nextHead_chSendHead c s t₂ d hLo₂ hHi₂ with h2 | ⟨h2, _⟩
    · rw [h1, h2]; exact G.chPos_mono c s d (by omega)
    · rw [h1, h2]; exact Nat.le_trans (G.chPos_le_chCount c s d _) hSent
  · have hPos2 : G.chPos c s d t₂.val = G.chCount c s d := by
      have hm := G.chPos_mono c s d (by omega : t₁.val + 1 ≤ t₂.val)
      have hl := G.chPos_le_chCount c s d t₂.val
      omega
    have hNotRt2 : d ∉ G.R.dest s t₂ := by
      intro hRt
      have hs := G.chPos_succ c s d t₂ hLo₂ hHi₂
      simp only [hRt, ↓reduceIte] at hs
      have hl := G.chPos_le_chCount c s d (t₂.val + 1)
      omega
    have hPos2' : G.chPos c s d (t₂.val + 1) = G.chCount c s d := by
      have hs := G.chPos_succ c s d t₂ hLo₂ hHi₂
      simp only [hNotRt2, ↓reduceIte, Nat.add_zero] at hs
      omega
    have h2 : nextHead (G.chSendHead c s t₂ d) = k27Sentinel := by
      unfold nextHead chSendHead
      simp only [hNotRt2, ↓reduceIte, hPos2', lt_self_iff_false]
      split <;> omega
    omega

theorem chPos_injective (c : Fin G.numChannels) (s d : Fin G.n)
    {t₁ t₂ : Fin G.T}
    (hLo₁ : G.chTokenStart c ≤ t₁.val) (hHi₁ : t₁.val < G.chTokenEnd c) (hr₁ : d ∈ G.R.dest s t₁)
    (hLo₂ : G.chTokenStart c ≤ t₂.val) (hHi₂ : t₂.val < G.chTokenEnd c) (hr₂ : d ∈ G.R.dest s t₂)
    (hEq : G.chPos c s d t₁.val = G.chPos c s d t₂.val) : t₁ = t₂ := by
  by_contra hne
  have hval : t₁.val ≠ t₂.val := fun h => hne (Fin.ext h)
  rcases Nat.lt_or_gt_of_ne hval with hlt | hgt
  · have h1 := G.chPos_succ c s d t₁ hLo₁ hHi₁
    simp only [hr₁, ↓reduceIte] at h1
    have h2 := G.chPos_mono c s d (by omega : t₁.val + 1 ≤ t₂.val)
    omega
  · have h1 := G.chPos_succ c s d t₂ hLo₂ hHi₂
    simp only [hr₂, ↓reduceIte] at h1
    have h2 := G.chPos_mono c s d (by omega : t₂.val + 1 ≤ t₁.val)
    omega

/-- Discrete intermediate value theorem: every slot index `k < G.chCount c s d` is attained by a
routed token `t` in channel `c`. -/
theorem chPos_exists_routed (c : Fin G.numChannels) (s d : Fin G.n) {k : Nat}
    (hk : k < G.chCount c s d) :
    ∃ t : Fin G.T, G.chTokenStart c ≤ t.val ∧ t.val < G.chTokenEnd c ∧
      d ∈ G.R.dest s t ∧ G.chPos c s d t.val = k := by
  have hgo : ∀ m, G.chTokenStart c ≤ m → m ≤ G.chTokenEnd c → k < G.chPos c s d m →
      ∃ t : Fin G.T, G.chTokenStart c ≤ t.val ∧ t.val < m ∧
        d ∈ G.R.dest s t ∧ G.chPos c s d t.val = k := by
    intro m
    induction m with
    | zero =>
      intro hlo _ hlt
      have h0 : G.chTokenStart c = 0 := by omega
      rw [← h0, G.chPos_start] at hlt; omega
    | succ m ih =>
      intro hlo hhi hlt
      by_cases hEq : G.chTokenStart c = m + 1
      · rw [← hEq, G.chPos_start] at hlt; omega
      · have hlo' : G.chTokenStart c ≤ m := by omega
        have hmLt : m < G.chTokenEnd c := by omega
        have hmT : m < G.T := Nat.lt_of_lt_of_le hmLt (G.chTokenEnd_le_T c)
        have hSucc := G.chPos_succ c s d ⟨m, hmT⟩ hlo' hmLt
        by_cases hklt : k < G.chPos c s d m
        · obtain ⟨t, h1, h2, h3, h4⟩ := ih hlo' (Nat.le_of_lt hmLt) hklt
          exact ⟨t, h1, Nat.lt_succ_of_lt h2, h3, h4⟩
        · by_cases hRt : d ∈ G.R.dest s ⟨m, hmT⟩
          · simp only [hRt, ↓reduceIte] at hSucc
            exact ⟨⟨m, hmT⟩, hlo', Nat.lt_succ_self m, hRt, by show G.chPos c s d m = k; omega⟩
          · simp only [hRt, ↓reduceIte, Nat.add_zero] at hSucc
            omega
  exact hgo (G.chTokenEnd c) (G.chTokenStart_le_end c) (le_refl _) hk

end GeneralCombineParams

/-! ## Section 2: `extWarpRetired` Address and General Non-Blocking S4 Program / Launch -/

/-- CTA-shared warp retirement flag `warp_retired[w]` in receiver CTA `(c, s)` (`DC:230–232, 350`). -/
def extWarpRetired (c s w : Nat) : Addr :=
  ⟨.shared (extRecvCta c s), "warp_retired", w⟩

theorem extWarpRetired_inj {c₁ s₁ w₁ c₂ s₂ w₂ : Nat}
    (hEq : extWarpRetired c₁ s₁ w₁ = extWarpRetired c₂ s₂ w₂) :
    c₁ = c₂ ∧ s₁ = s₂ ∧ w₁ = w₂ := by
  simp only [extWarpRetired, extRecvCta, Addr.mk.injEq, Space.shared.injEq, Cta.mk.injEq,
    List.cons.injEq, and_true, true_and] at hEq
  exact ⟨by omega, hEq.1.1, hEq.2⟩

/-- Sender phases for chunked multi-hidden transfers. -/
inductive GenSenderPhase where
  | waitRoom (b : Nat)
  | loadSrc (b k h : Nat)
  | storeSlot (b k h : Nat) (val : ℝ)
  | pubTail (b : Nat)

/-- Exact non-blocking coordinator phases (`DC:239–265` + `combine-cta.patch`). -/
inductive GenCoordPhase where
  | checkRet (lastHead : Nat) (w : Nat) (allRet : Bool)
  | ldTail (lastHead : Nat)
  | stSharedTail (lastHead newTail : Nat)
  | scanRet (lastHead : Nat) (w : Nat) (minH : Option Nat)
  | scanHead (lastHead : Nat) (w : Nat) (minH : Option Nat)
  | stHead (newHead : Nat)
  | done

/-- Reduction-warp phases with real `warp_retired` exit store (`DC:276–350`). -/
inductive GenRedPhase where
  | loadSH (t d : Nat) (acc : Nat → ℝ) (sh : Nat → Int)
  | waitST (t d : Nat) (acc : Nat → ℝ) (sh : Nat → Int) (e : Int)
  | loadSlot (t d h : Nat) (acc : Nat → ℝ) (sh : Nat → Int) (e : Int)
  | storeOut (t h : Nat) (acc : Nat → ℝ) (sh : Nat → Int)
  | storeWH (t d : Nat) (sh : Nat → Int)
  | retire
  | done

/-- Unified general K28 S4 program counter. -/
inductive GenCombinePC where
  | sender (ph : GenSenderPhase)
  | coord (ph : GenCoordPhase)
  | red (ph : GenRedPhase)

/-- Next step of `extSenderAgent c s d`: chunked room wait (`DC:175`), multi-hidden source load
and ring slot store (`DC:189`), and chunk tail release (`DC:218`). -/
noncomputable def genSenderNext (G : GeneralCombineParams)
    (c : Fin G.numChannels) (s d : Fin G.n) (ph : GenSenderPhase) : Next GenCombinePC :=
  let a := extSenderAgent c.val s.val d.val
  let cnt := G.chCount c s d
  match ph with
  | .waitRoom b =>
    if b * G.chunk < cnt then
      let cEnd := G.chChunkEnd c s d b
      .emitGroup ⟨a, .wait (.word (extChannelHead c.val s.val d.val)) .ge (cEnd - G.cap)
        (.atomic .sys .acquire), .noValue⟩ []
        (fun _ => .sender (.loadSrc b (b * G.chunk) 0))
    else .finish
  | .loadSrc b k h =>
    .emitGroup ⟨a, .access .load (extXAddr G.hidden d.val (G.off c s d + k) h) .plain, .noValue⟩ []
      (fun vs => .sender (.storeSlot b k h (readRealCellOpt vs.head?.join)))
  | .storeSlot b k h val =>
    .emitGroup ⟨a, .access .store (extChannelSlot G.cap G.hidden c.val s.val d.val (k % G.cap) h)
      .plain, .store (MemCell.real val)⟩ []
      (fun _ =>
        if h + 1 < G.hidden then .sender (.loadSrc b k (h + 1))
        else if k + 1 < G.chChunkEnd c s d b then .sender (.loadSrc b (k + 1) 0)
        else .sender (.pubTail b))
  | .pubTail b =>
    .emitGroup ⟨a, .access .store (extChannelTail c.val s.val d.val) (.atomic .sys .release),
      .store (.of .nat (G.chChunkEnd c s d b))⟩ []
      (fun _ => .sender (.waitRoom (b + 1)))

/-- Advance coordinator's `for w in 0..numRedWarps` min-head scan (`DC:260–265`). -/
def genCoordAdvanceScan (lastHead numRedWarps w : Nat) (minH : Option Nat) : GenCombinePC :=
  if w + 1 < numRedWarps then .coord (.scanRet lastHead (w + 1) minH)
  else match minH with
    | some mh => if lastHead < mh then .coord (.stHead mh) else .coord (.checkRet lastHead 0 true)
    | none => .coord (.checkRet lastHead 0 true)

/-- Exact non-blocking coordinator step (`DC:239–265` + `combine-cta.patch` +
`dispatch-release.patch`). ZERO schedule restriction: polls `warp_retired`, relays `channel_tail_idx`
to `shared_channel_tail_idx`, scans non-retired warps' `warp_channel_head_idx` for their running
minimum, publishes `channel_head_idx` whenever the minimum grows above `lastHead`, and exits once
all reduction warps have retired. -/
def genCoordNext (G : GeneralCombineParams)
    (headStoreRelaxed ctaSharedPlain warpRetiredPlain : Bool)
    (c : Fin G.numChannels) (s d : Fin G.n) (ph : GenCoordPhase) : Next GenCombinePC :=
  let a := extCoordAgent c.val s.val d.val
  let headMode : Mode := if headStoreRelaxed then .atomic .sys .relaxed else .atomic .sys .release
  let shStMode : Mode := if ctaSharedPlain then .plain else .atomic .cta .release
  let whAcqMode : Mode := if ctaSharedPlain then .plain else .atomic .cta .acquire
  let retAcqMode : Mode :=
    if ctaSharedPlain || warpRetiredPlain then .plain else .atomic .cta .acquire
  match ph with
  | .checkRet lastHead w allRet =>
    .emitGroup ⟨a, .access .load (extWarpRetired c.val s.val w) retAcqMode, .noValue⟩ []
      (fun vs =>
        let r := readNatCellOpt vs.head?.join
        let allRet' := allRet && decide (r ≠ 0)
        if w + 1 < G.numRedWarps then .coord (.checkRet lastHead (w + 1) allRet')
        else if allRet' then .coord .done
        else .coord (.ldTail lastHead))
  | .ldTail lastHead =>
    .emitGroup ⟨a, .access .load (extChannelTail c.val s.val d.val) (.atomic .sys .acquire),
      .noValue⟩ []
      (fun vs => .coord (.stSharedTail lastHead (readNatCellOpt vs.head?.join)))
  | .stSharedTail lastHead newTail =>
    .emitGroup ⟨a, .access .store (extSharedTail c.val s.val d.val) shStMode,
      .store (.of .nat newTail)⟩ []
      (fun _ => .coord (.scanRet lastHead 0 none))
  | .scanRet lastHead w minH =>
    .emitGroup ⟨a, .access .load (extWarpRetired c.val s.val w) retAcqMode, .noValue⟩ []
      (fun vs =>
        let r := readNatCellOpt vs.head?.join
        if r = 0 then .coord (.scanHead lastHead w minH)
        else genCoordAdvanceScan lastHead G.numRedWarps w minH)
  | .scanHead lastHead w minH =>
    .emitGroup ⟨a, .access .load (extWarpHead c.val s.val w d.val) whAcqMode, .noValue⟩ []
      (fun vs =>
        let hw := readNatCellOpt vs.head?.join
        let minH' := match minH with | none => some hw | some m => some (min m hw)
        genCoordAdvanceScan lastHead G.numRedWarps w minH')
  | .stHead newHead =>
    .emitGroup ⟨a, .access .store (extChannelHead c.val s.val d.val) headMode,
      .store (.of .nat newHead)⟩ []
      (fun _ => .coord (.checkRet newHead 0 true))
  | .done => .finish

/-- Advance peer loop inside `extRedAgent c s w` for token `t`. -/
def genRedAdvancePeer (n t d : Nat) (acc : Nat → ℝ) (sh : Nat → Int) : GenRedPhase :=
  if d + 1 < n then .loadSH t (d + 1) acc sh else .storeOut t 0 acc sh

/-- Next step of reduction warp `extRedAgent c s w`: iterates round-robin over channel `c`'s
tokens (`t = chTokenStart c + w, + numRedWarps, ... < chTokenEnd c`), reduces all `hidden`
coordinates (`DC:281–325`), releases `warp_channel_head_idx[w, d]` (`DC:343–345`), and on exit
releases `extWarpRetired c s w := 1` (`DC:350`, `combine-cta.patch`). -/
noncomputable def genRedNext (G : GeneralCombineParams)
    (ctaSharedPlain warpRetiredPlain : Bool)
    (c : Fin G.numChannels) (s : Fin G.n) (w : Fin G.numRedWarps) (ph : GenRedPhase) :
    Next GenCombinePC :=
  let a := extRedAgent c.val s.val w.val
  let shAcqMode : Mode := if ctaSharedPlain then .plain else .atomic .cta .acquire
  let whRelMode : Mode := if ctaSharedPlain then .plain else .atomic .cta .release
  let retRelMode : Mode :=
    if ctaSharedPlain || warpRetiredPlain then .plain else .atomic .cta .release
  match ph with
  | .loadSH t d acc sh =>
    if t < G.chTokenEnd c ∧ d < G.n then
      .emitGroup ⟨a, .access .load (extSendHeadAddr G.n s.val t d) .plain, .noValue⟩ []
        (fun vs =>
          let e := readIntCellOpt vs.head?.join
          let sh' := Function.update sh d e
          if 0 ≤ e then .red (.waitST t d acc sh' e)
          else .red (genRedAdvancePeer G.n t d acc sh'))
    else .finish
  | .waitST t d acc sh e =>
    .emitGroup ⟨a, .wait (.word (extSharedTail c.val s.val d)) .ge (e.toNat + 1)
      shAcqMode, .noValue⟩ []
      (fun _ => .red (.loadSlot t d 0 acc sh e))
  | .loadSlot t d h acc sh e =>
    .emitGroup ⟨a, .access .load (extChannelSlot G.cap G.hidden c.val s.val d (e.toNat % G.cap) h)
      .plain, .noValue⟩ []
      (fun vs =>
        let acc' := Function.update acc h (acc h + readRealCellOpt vs.head?.join)
        if h + 1 < G.hidden then .red (.loadSlot t d (h + 1) acc' sh e)
        else .red (genRedAdvancePeer G.n t d acc' sh))
  | .storeOut t h acc sh =>
    .emitGroup ⟨a, .access .store (extRecvOut G.hidden s.val t h) .plain,
      .store (MemCell.real (acc h))⟩ []
      (fun _ =>
        if h + 1 < G.hidden then .red (.storeOut t (h + 1) acc sh)
        else .red (.storeWH t 0 sh))
  | .storeWH t d sh =>
    .emitGroup ⟨a, .access .store (extWarpHead c.val s.val w.val d) whRelMode,
      .store (.of .nat (nextHead (sh d)))⟩ []
      (fun _ =>
        if d + 1 < G.n then .red (.storeWH t (d + 1) sh)
        else if t + G.numRedWarps < G.chTokenEnd c then
          .red (.loadSH (t + G.numRedWarps) 0 (fun _ => 0) (fun _ => 0))
        else .red .retire)
  | .retire =>
    .emitGroup ⟨a, .access .store (extWarpRetired c.val s.val w.val) retRelMode,
      .store (.of .nat 1)⟩ []
      (fun _ => .red .done)
  | .done => .finish

/-- General K28 agent program for all channels, peers, and reduction warps. -/
noncomputable def generalCombineProgram (G : GeneralCombineParams)
    (headStoreRelaxed ctaSharedPlain warpRetiredPlain : Bool) (a : Agent) :
    AgentProgram GenCombinePC where
  segment _ := Protocol.idleSegment a
  next pc _ :=
    match a, pc with
    | .group ⟨d, [bx]⟩ s, .sender ph =>
      if _hEven : bx % 2 = 0 then
        if hc : bx / 2 < G.numChannels then
          if hs : s < G.n then
            if hd : d < G.n then
              genSenderNext G ⟨bx / 2, hc⟩ ⟨s, hs⟩ ⟨d, hd⟩ ph
            else .finish
          else .finish
        else .finish
      else .finish
    | .thread ⟨s, [bx]⟩ 0 d, .coord ph =>
      if _hOdd : bx % 2 = 1 then
        if hc : bx / 2 < G.numChannels then
          if hs : s < G.n then
            if hd : d < G.n then
              genCoordNext G headStoreRelaxed ctaSharedPlain warpRetiredPlain
                ⟨bx / 2, hc⟩ ⟨s, hs⟩ ⟨d, hd⟩ ph
            else .finish
          else .finish
        else .finish
      else .finish
    | .group ⟨s, [bx]⟩ (w + 1), .red ph =>
      if _hOdd : bx % 2 = 1 then
        if hc : bx / 2 < G.numChannels then
          if hs : s < G.n then
            if hw : w < G.numRedWarps then
              genRedNext G ctaSharedPlain warpRetiredPlain ⟨bx / 2, hc⟩ ⟨s, hs⟩ ⟨w, hw⟩ ph
            else .finish
          else .finish
        else .finish
      else .finish
    | _, _ => .finish

/-- Starting cursor map for all `numChannels * (2 * n^2 + n * numRedWarps)` agents. -/
def generalCombineStart (G : GeneralCombineParams) : Agent → Option GenCombinePC
  | .group ⟨d, [bx]⟩ s =>
    if bx % 2 = 0 then
      if bx / 2 < G.numChannels ∧ s < G.n ∧ d < G.n then some (.sender (.waitRoom 0)) else none
    else
      if hc : bx / 2 < G.numChannels then
        match s with
        | 0 => none
        | w + 1 =>
          if d < G.n ∧ w < G.numRedWarps then
            let t0 := G.chTokenStart ⟨bx / 2, hc⟩ + w
            if t0 < G.chTokenEnd ⟨bx / 2, hc⟩ then
              some (.red (.loadSH t0 0 (fun _ => 0) (fun _ => 0)))
            else some (.red .retire)
          else none
      else none
  | .thread ⟨s, [bx]⟩ 0 d =>
    if bx % 2 = 1 ∧ bx / 2 < G.numChannels ∧ s < G.n ∧ d < G.n then
      some (.coord (.checkRet 0 0 true))
    else none
  | _ => none

/-- General non-blocking K28 S4 launch with control knobs (`headStoreRelaxed`, `ctaSharedPlain`,
`warpRetiredPlain`, `symmOn`). -/
noncomputable def generalCombineS4LaunchWith (G : GeneralCombineParams)
    (headStoreRelaxed : Bool := false) (ctaSharedPlain : Bool := false)
    (warpRetiredPlain : Bool := false) (symmOn : Bool := true) : Launch GenCombinePC where
  program := generalCombineProgram G headStoreRelaxed ctaSharedPlain warpRetiredPlain
  start := generalCombineStart G
  symm _ := symmOn
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := Protocol.Examples.writes

/-- Default repaired general non-blocking K28 S4 launch (`DC:239–265` + `warp_retired` `DC:350`). -/
noncomputable def generalCombineS4Launch (G : GeneralCombineParams) : Launch GenCombinePC :=
  generalCombineS4LaunchWith G false false false true

/-! ## Section 3: Unconditional `SoundLaunch` -/

private theorem gen_agent_within_refl : ∀ a : Agent, a.within a
  | .rank _ => rfl
  | .cta _ => rfl
  | .group _ _ => ⟨rfl, rfl⟩
  | .thread _ _ _ => rfl

private theorem gen_setView_view_self (s : DistState) (a : Agent) :
    s.setView a (s.view a) = s := by
  cases a with
  | rank _ => rfl
  | cta c => exact s.setBlock_block c.rank c.pid
  | group _ _ => dsimp [DistState.setView, DistState.view]; exact s.setSubView_subView _
  | thread _ _ _ => dsimp [DistState.setView, DistState.view]; exact s.setSubView_subView _

private theorem gen_start_isSome_cases (G : GeneralCombineParams) {a : Agent}
    (h : (generalCombineStart G a).isSome = true) :
    (∃ (c : Fin G.numChannels) (s d : Fin G.n), a = extSenderAgent c.val s.val d.val) ∨
    (∃ (c : Fin G.numChannels) (s d : Fin G.n), a = extCoordAgent c.val s.val d.val) ∨
    (∃ (c : Fin G.numChannels) (s : Fin G.n) (w : Fin G.numRedWarps), a = extRedAgent c.val s.val w.val) := by
  unfold generalCombineStart at h
  cases a with
  | rank _ | cta _ => simp at h
  | thread ct g l =>
    rcases ct with ⟨s, pid⟩
    cases pid with
    | nil => simp at h
    | cons bx xs =>
      cases xs with
      | cons _ _ => simp at h
      | nil =>
        cases g with
        | succ _ => simp at h
        | zero =>
          dsimp only at h
          split_ifs at h with hcond
          · rcases hcond with ⟨hOdd, hc, hs, hl⟩
            have hBx : 2 * (bx / 2) + 1 = bx := by omega
            right; left
            exact ⟨⟨bx / 2, hc⟩, ⟨s, hs⟩, ⟨l, hl⟩, by simp [extCoordAgent, extRecvCta, hBx]⟩
          · simp at h
  | group ct s =>
    rcases ct with ⟨d, pid⟩
    cases pid with
    | nil => simp at h
    | cons bx xs =>
      cases xs with
      | cons _ _ => simp at h
      | nil =>
        dsimp only at h
        by_cases hEven : bx % 2 = 0
        · simp only [hEven, ↓reduceIte] at h
          split_ifs at h with hcond
          · rcases hcond with ⟨hc, hs, hd⟩
            have hBx : 2 * (bx / 2) = bx := by omega
            left
            exact ⟨⟨bx / 2, hc⟩, ⟨s, hs⟩, ⟨d, hd⟩, by simp [extSenderAgent, extSendCta, hBx]⟩
          · simp at h
        · simp only [hEven, ↓reduceIte] at h
          by_cases hc : bx / 2 < G.numChannels
          · simp only [hc, ↓reduceDIte] at h
            cases s with
            | zero => simp at h
            | succ w =>
              dsimp only at h
              by_cases hcond : d < G.n ∧ w < G.numRedWarps
              · rcases hcond with ⟨hd, hw⟩
                have hBx : 2 * (bx / 2) + 1 = bx := by omega
                right; right
                exact ⟨⟨bx / 2, hc⟩, ⟨d, hd⟩, ⟨w, hw⟩, by simp [extRedAgent, extRecvCta, hBx]⟩
              · simp [hcond] at h
          · simp [hc] at h

private theorem genCombineProgram_emit_props (G : GeneralCombineParams)
    {hr cp wrp : Bool} {a : Agent} {pc : GenCombinePC} {σ : DistState} {h : Emission}
    {t : List Emission} {k : List (Option MemCell) → GenCombinePC}
    (hnext : (generalCombineProgram G hr cp wrp a).next pc σ = .emitGroup h t k) :
    t = [] ∧ h.actor = a ∧ h.event.bump? = none ∧ ∀ tr, h.event ≠ .initiate tr := by
  unfold generalCombineProgram at hnext
  dsimp only at hnext
  split at hnext
  · rename_i d bx s ph
    by_cases hEven : bx % 2 = 0
    · by_cases hc : bx / 2 < G.numChannels
      · by_cases hs : s < G.n
        · by_cases hd : d < G.n
          · simp only [hEven, hc, hs, hd, ↓reduceDIte, genSenderNext] at hnext
            have hBx : 2 * (bx / 2) = bx := by omega
            cases ph with
            | waitRoom b =>
              by_cases hlt : b * G.chunk < G.chCount ⟨bx / 2, hc⟩ ⟨s, hs⟩ ⟨d, hd⟩
              · simp only [hlt, ↓reduceIte, Next.emitGroup.injEq] at hnext
                obtain ⟨rfl, rfl, _⟩ := hnext
                exact ⟨rfl, by simp [extSenderAgent, extSendCta, hBx], rfl, fun _ c => by cases c⟩
              · simp [hlt] at hnext
            | loadSrc _ _ _ | storeSlot _ _ _ _ | pubTail _ =>
              simp only [Next.emitGroup.injEq] at hnext
              obtain ⟨rfl, rfl, _⟩ := hnext
              exact ⟨rfl, by simp [extSenderAgent, extSendCta, hBx], rfl, fun _ c => by cases c⟩
          · simp [hEven, hc, hs, hd] at hnext
        · simp [hEven, hc, hs] at hnext
      · simp [hEven, hc] at hnext
    · simp [hEven] at hnext
  · rename_i s bx d ph
    by_cases hOdd : bx % 2 = 1
    · by_cases hc : bx / 2 < G.numChannels
      · by_cases hs : s < G.n
        · by_cases hd : d < G.n
          · simp only [hOdd, hc, hs, hd, ↓reduceDIte, genCoordNext] at hnext
            have hBx : 2 * (bx / 2) + 1 = bx := by omega
            cases ph with
            | done => simp at hnext
            | checkRet _ _ _ | ldTail _ | stSharedTail _ _ | scanRet _ _ _ | scanHead _ _ _ | stHead _ =>
              simp only [Next.emitGroup.injEq] at hnext
              obtain ⟨rfl, rfl, _⟩ := hnext
              exact ⟨rfl, by simp [extCoordAgent, extRecvCta, hBx], rfl, fun _ c => by cases c⟩
          · simp [hOdd, hc, hs, hd] at hnext
        · simp [hOdd, hc, hs] at hnext
      · simp [hOdd, hc] at hnext
    · simp [hOdd] at hnext
  · rename_i s bx w ph
    by_cases hOdd : bx % 2 = 1
    · by_cases hc : bx / 2 < G.numChannels
      · by_cases hs : s < G.n
        · by_cases hw : w < G.numRedWarps
          · simp only [hOdd, hc, hs, hw, ↓reduceDIte, genRedNext] at hnext
            have hBx : 2 * (bx / 2) + 1 = bx := by omega
            cases ph with
            | loadSH t0 d0 _ _ =>
              by_cases hcond : t0 < G.chTokenEnd ⟨bx / 2, hc⟩ ∧ d0 < G.n
              · simp only [hcond] at hnext
                obtain ⟨rfl, rfl, _⟩ := hnext
                exact ⟨rfl, by simp [extRedAgent, extRecvCta, hBx], rfl, fun _ c => by cases c⟩
              · simp [hcond] at hnext
            | done => simp at hnext
            | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ _ | storeOut _ _ _ _ | storeWH _ _ _ | retire =>
              simp only [Next.emitGroup.injEq] at hnext
              obtain ⟨rfl, rfl, _⟩ := hnext
              exact ⟨rfl, by simp [extRedAgent, extRecvCta, hBx], rfl, fun _ c => by cases c⟩
          · simp [hOdd, hc, hs, hw] at hnext
        · simp [hOdd, hc, hs] at hnext
      · simp [hOdd, hc] at hnext
    · simp [hOdd] at hnext
  · cases hnext

private def GenSoundInv (_ : GeneralCombineParams) (c : Config GenCombinePC) : Prop :=
  (∀ a h t k, c.pc a = some (.waiting h t k) →
    t = [] ∧ h.actor = a ∧ h.event.bump? = none ∧ ∀ tr, h.event ≠ .initiate tr) ∧
  c.pending = [] ∧
  (∀ occ ∈ c.history,
    (∀ a, occ.program? = some a → occ.owner = a) ∧
    (∀ a e, occ.event? = some (a, e) → e.bump? = none ∧ ∀ tr, e ≠ .initiate tr))

private theorem genSoundInv_run (G : GeneralCombineParams) (hr cp wrp symmOn : Bool) (σ₀ : DistState)
    {sched : Schedule} {f : Config GenCombinePC}
    (hrun : Run (generalCombineS4LaunchWith G hr cp wrp symmOn)
      ((generalCombineS4LaunchWith G hr cp wrp symmOn).initial σ₀) sched f) :
    GenSoundInv G f := by
  let L := generalCombineS4LaunchWith G hr cp wrp symmOn
  suffices ∀ {u w : Config GenCombinePC} {sc : Schedule},
      GenSoundInv G u → Run L u sc w → GenSoundInv G w from
    this ⟨fun a h t k hpc => by
        simp only [Launch.initial] at hpc
        cases generalCombineStart G a <;> simp at hpc,
      rfl,
      fun _ hmem => by simp [Launch.initial] at hmem⟩ hrun
  intro u w sc hinv hrn
  induction hrn with
  | nil => exact hinv
  | @cons u v _ _ _ hst _ ih =>
    apply ih
    rcases hinv with ⟨hwait, hp, hhist⟩
    cases hst with
    | @segment a pc seg mem atPC =>
      refine ⟨fun b h t k hpc => ?_, hp, fun occ hmem => ?_⟩
      · by_cases hba : b = a
        · subst hba
          simp only [Function.update_self] at hpc
          cases hnx : (L.program b).next pc u.mem with
          | finish => simp [hnx, Next.cursor] at hpc
          | emitGroup h0 t0 k0 =>
            simp only [hnx, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            obtain ⟨rfl, rfl, rfl⟩ := hpc
            exact genCombineProgram_emit_props G hnx
        · simp only [Function.update_of_ne hba] at hpc
          exact hwait b h t k hpc
      · simp only [List.mem_append, List.mem_singleton] at hmem
        rcases hmem with hmem | rfl
        · exact hhist occ hmem
        · refine ⟨fun a' ha' => ?_, fun _ _ he => by cases he⟩
          simp only [Occurrence.program?, Option.some.injEq] at ha'
          subst ha'; rfl
    | @fire a h t k final vals atPC _ hevs =>
      obtain ⟨rfl, hact, hnb, hni⟩ := hwait a h t k atPC
      cases hevs with
      | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
        cases hrest
        have hpend : pend = [] := by
          cases hfire with
          | initiate _ tr _ => exact absurd rfl (hni tr)
          | _ => exact hp
        refine ⟨fun b h0 t0 k0 hpc => ?_, hpend, fun occ hmem => ?_⟩
        · by_cases hba : b = a
          · subst hba; simp at hpc
          · simp only [Function.update_of_ne hba] at hpc
            exact hwait b h0 t0 k0 hpc
        · simp only [List.mem_append, List.mem_singleton] at hmem
          rcases hmem with hmem | rfl
          · exact hhist occ hmem
          · refine ⟨fun a' ha' => ?_, fun _ _ he => ?_⟩
            · simp only [Occurrence.program?, Option.some.injEq] at ha'
              subst ha'; exact hact
            · simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at he
              obtain ⟨_, rfl⟩ := he; exact ⟨hnb, hni⟩
    | @deliver pre post o _ _ hEq =>
      rw [hp] at hEq; cases pre <;> cases hEq

/-- Unconditional `SoundLaunch` for `generalCombineS4LaunchWith` under ANY flag combination. -/
theorem generalCombineS4_soundLaunchWith (G : GeneralCombineParams)
    (headStoreRelaxed ctaSharedPlain warpRetiredPlain symmOn : Bool) :
    SoundLaunch (generalCombineS4LaunchWith G headStoreRelaxed ctaSharedPlain warpRetiredPlain symmOn) where
  localNext _ _ _ _ _ _ := rfl
  footprints a _ := by
    change Segment.FootprintSound (Protocol.idleSegment a)
    constructor
    · intro s t run; cases run; intro _ _; rfl
    · intro s t run; cases run
      exact ⟨⟨s.view a, (gen_setView_view_self s a).symm⟩, fun _ _ _ => rfl⟩
    · intro s t _ same
      refine ⟨rfl, rfl, ?_⟩; intro z run; cases run
      exact ⟨t, rfl, fun _ h => h.elim, same⟩
  pidLength a c hstart hcta := by
    rcases gen_start_isSome_cases G hstart with ⟨ch, s, d, rfl⟩ | ⟨ch, s, d, rfl⟩ | ⟨ch, s, w, rfl⟩ <;>
      simp [extSenderAgent, extCoordAgent, extRedAgent, extSendCta, extRecvCta, Agent.cta?] at hcta <;>
      subst hcta <;> rfl
  groups a pc σ h t k hnext := by
    obtain ⟨rfl, hact, -, -⟩ := genCombineProgram_emit_props G hnext
    refine ⟨Or.inl rfl, fun x hx => ?_⟩
    simp only [List.mem_singleton] at hx; subst hx
    rw [hact]; exact gen_agent_within_refl a
  nestedPath σ sched f hrun x hx y hy a hxa hya := by
    have hhist := (genSoundInv_run G headStoreRelaxed ctaSharedPlain warpRetiredPlain symmOn σ hrun).2.2
    rw [(hhist x hx).1 a hxa, (hhist y hy).1 a hya]
    exact Or.inl (gen_agent_within_refl a)
  uniqueThreadPath σ sched f hrun x hx y hy c g t hox hoy a b hxa hyb := by
    have hhist := (genSoundInv_run G headStoreRelaxed ctaSharedPlain warpRetiredPlain symmOn σ hrun).2.2
    have e1 := (hhist x hx).1 a hxa
    have e2 := (hhist y hy).1 b hyb
    rw [hox] at e1; rw [hoy] at e2
    exact e1.symm.trans e2
  rosters σ sched f hrun pre x post htr c _ := by
    have hhist := (genSoundInv_run G headStoreRelaxed ctaSharedPlain warpRetiredPlain symmOn σ hrun).2.2
    refine ⟨fun b hbump _ => ?_, fun _ _ _ _ _ hros => by simp [generalCombineS4LaunchWith] at hros⟩
    have hxtr : x ∈ f.trace := by rw [htr]; simp
    obtain ⟨occ, hocc, hev⟩ := List.mem_filterMap.mp hxtr
    have hnone := ((hhist occ hocc).2 x.1 x.2 hev).1
    simp [hnone] at hbump

/-- Unconditional `SoundLaunch` for `generalCombineS4Launch`. -/
theorem generalCombineS4_soundLaunch (G : GeneralCombineParams) :
    SoundLaunch (generalCombineS4Launch G) :=
  generalCombineS4_soundLaunchWith G false false false true

/-! ## Section 4: S4 Premises (`GenAfterNotifyS4`, `GenRowLayoutS4`, `GenStartS4`) & Output -/

/-- Post-K27 initial-state precondition for general K28 across all channels `c : Fin G.numChannels`. -/
structure GenAfterNotifyS4 (G : GeneralCombineParams) (σ₀ : DistState) : Prop where
  head : ∀ (c : Fin G.numChannels) (s d : Fin G.n),
    σ₀.cell (extChannelHead c.val s.val d.val) = .of .nat 0
  tail : ∀ (c : Fin G.numChannels) (s d : Fin G.n),
    σ₀.cell (extChannelTail c.val s.val d.val) = .of .nat 0
  sendHead : ∀ (c : Fin G.numChannels) (s : Fin G.n) (t : Fin G.T) (d : Fin G.n),
    G.chTokenStart c ≤ t.val → t.val < G.chTokenEnd c →
    σ₀.cell (extSendHeadAddr G.n s.val t.val d.val) = .of .int (G.chSendHead c s t d)

/-- Dispatch-plus-expert row layout precondition across all channels `c` and hidden coordinates `h`. -/
def GenRowLayoutS4 (G : GeneralCombineParams)
    (back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)) (σ₀ : DistState) : Prop :=
  ∀ (c : Fin G.numChannels) (s d : Fin G.n) (t : Fin G.T) (h : Fin G.hidden),
    G.chTokenStart c ≤ t.val → t.val < G.chTokenEnd c → d ∈ G.R.dest s t →
    σ₀.cell (extXAddr G.hidden d.val (G.off c s d + G.chPos c s d t.val) h.val) =
      MemCell.real (back s d (t, h))

/-- K28's own CTA-shared start precondition across all channels `c` and reduction warps `w`
(`DC:230–237`), including real `warp_retired[w] = 0` (`DC:230–232`). -/
structure GenStartS4 (G : GeneralCombineParams) (σ₀ : DistState) : Prop where
  sharedTail : ∀ (c : Fin G.numChannels) (s d : Fin G.n),
    σ₀.cell (extSharedTail c.val s.val d.val) = .of .nat 0
  warpHead : ∀ (c : Fin G.numChannels) (s d : Fin G.n) (w : Fin G.numRedWarps),
    σ₀.cell (extWarpHead c.val s.val w.val d.val) = .of .nat 0
  warpRetired : ∀ (c : Fin G.numChannels) (s : Fin G.n) (w : Fin G.numRedWarps),
    σ₀.cell (extWarpRetired c.val s.val w.val) = .of .nat 0

/-- Output tensor extraction from a general K28 S4 `DistState`. -/
noncomputable def combineOfGenS4State (G : GeneralCombineParams) (σ : DistState) :
    RankTensor G.n (Fin G.T × Fin G.hidden) :=
  fun s idx => readRealCellOpt (some (σ.cell (extRecvOut G.hidden s.val idx.1.val idx.2.val)))

/-- Postcondition of `generalCombineS4Launch G`: exact `moeCombine` output across every
`(s, t, h)` for every covering `ReduceOrder`, and every channel `(c, s, d)` fully drained. -/
def GenCombineS4Post (G : GeneralCombineParams)
    (back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)) (f : Config GenCombinePC) : Prop :=
  (∀ order : Fin G.n → Fin G.T → ReduceOrder (Fin G.n),
    (∀ s t, (order s t).CoversOn (G.R.dest s t)) →
    ∀ (s : Fin G.n) (t : Fin G.T) (h : Fin G.hidden),
      combineOfGenS4State G f.mem s (t, h) = moeCombine order back s (t, h)) ∧
  ∀ (c : Fin G.numChannels) (s d : Fin G.n),
    readNatCell (f.mem.cell (extChannelTail c.val s.val d.val)) = G.chCount c s d

/-! ## Section 5: Unified Execution Invariant (`GenExecInv`), `¬ Fault`, and Postcondition -/

private noncomputable abbrev GenLW (G : GeneralCombineParams) (hr cp wrp : Bool) : Launch GenCombinePC :=
  generalCombineS4LaunchWith G hr cp wrp true

private theorem putCell_ne_region (mem : DistState) {p q : Addr} (v : MemCell)
    (hne : q.region ≠ p.region) : (mem.putCell p v).cell q = mem.cell q :=
  DistState.cell_putCell_ne mem (fun h => hne (congrArg Addr.region h)) v

private theorem no_inFlight_of_no_init {h : History}
    (hni : ∀ x ∈ h, ∀ a tr, x.event? ≠ some (a, .initiate tr)) (p : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) p := by
  intro hinf
  unfold InFlight at hinf
  obtain ⟨t, ht, _⟩ := hinf
  unfold Transfer.pending at ht
  have hpos : 0 < List.countP (fun x => decide (x.2 = Event.initiate t)) (h.filterMap Occurrence.event?) := by omega
  obtain ⟨ev, hev, heq⟩ := List.countP_pos_iff.mp hpos
  simp only [decide_eq_true_eq] at heq
  obtain ⟨x, hx, hfx⟩ := List.mem_filterMap.mp hev
  exact hni x hx ev.1 t (by rw [hfx, ← heq])

private theorem accessible_global_symm (a : Agent) (r : Nat) (reg : VeriTile.Triton.RegionName)
    (off : Nat) : AccessibleAt (fun _ => true) a ⟨.global r, reg, off⟩ :=
  ⟨accessible_global a r, Or.inr rfl⟩

private theorem accessible_shared_same_cta {a : Agent} {c : Cta} (hcta : a.cta? = some c)
    (reg : VeriTile.Triton.RegionName) (off : Nat) :
    AccessibleAt (fun _ => true) a ⟨.shared c, reg, off⟩ :=
  ⟨accessible_shared_iff.mpr hcta, trivial⟩

private theorem two_mul_div_two (c : Nat) : (2 * c) / 2 = c := by omega
private theorem two_mul_add_one_div_two (c : Nat) : (2 * c + 1) / 2 = c := by omega

private theorem fin_two_mul_div_two {N : Nat} (c : Fin N) :
    (⟨(2 * c.val) / 2, by have := c.isLt; omega⟩ : Fin N) = c :=
  Fin.ext (two_mul_div_two c.val)

private theorem fin_two_mul_add_one_div_two {N : Nat} (c : Fin N) :
    (⟨(2 * c.val + 1) / 2, by have := c.isLt; omega⟩ : Fin N) = c :=
  Fin.ext (two_mul_add_one_div_two c.val)

private theorem extSenderAgent_inj {c₁ s₁ d₁ c₂ s₂ d₂ : Nat}
    (h : extSenderAgent c₁ s₁ d₁ = extSenderAgent c₂ s₂ d₂) :
    c₁ = c₂ ∧ s₁ = s₂ ∧ d₁ = d₂ := by
  simp only [extSenderAgent, extSendCta, Agent.group.injEq, Cta.mk.injEq,
    List.cons.injEq, and_true] at h
  exact ⟨by omega, h.2, h.1.1⟩

private theorem extCoordAgent_inj {c₁ s₁ d₁ c₂ s₂ d₂ : Nat}
    (h : extCoordAgent c₁ s₁ d₁ = extCoordAgent c₂ s₂ d₂) :
    c₁ = c₂ ∧ s₁ = s₂ ∧ d₁ = d₂ := by
  simp only [extCoordAgent, extRecvCta, Agent.thread.injEq, Cta.mk.injEq,
    List.cons.injEq, and_true, true_and] at h
  exact ⟨by omega, h.1.1, h.2⟩

private theorem extRedAgent_inj {c₁ s₁ w₁ c₂ s₂ w₂ : Nat}
    (h : extRedAgent c₁ s₁ w₁ = extRedAgent c₂ s₂ w₂) :
    c₁ = c₂ ∧ s₁ = s₂ ∧ w₁ = w₂ := by
  simp only [extRedAgent, extRecvCta, Agent.group.injEq, Cta.mk.injEq,
    List.cons.injEq, and_true] at h
  exact ⟨by omega, h.1.1, by omega⟩

private theorem extSenderAgent_ne_coord (c₁ s₁ d₁ c₂ s₂ d₂ : Nat) :
    extSenderAgent c₁ s₁ d₁ ≠ extCoordAgent c₂ s₂ d₂ := by
  intro h; cases h

private theorem extSenderAgent_ne_red (c₁ s₁ d₁ c₂ s₂ w₂ : Nat) :
    extSenderAgent c₁ s₁ d₁ ≠ extRedAgent c₂ s₂ w₂ := by
  intro h
  simp only [extSenderAgent, extRedAgent, extSendCta, extRecvCta, Agent.group.injEq,
    Cta.mk.injEq, List.cons.injEq, and_true] at h
  omega

private theorem extCoordAgent_ne_red (c₁ s₁ d₁ c₂ s₂ w₂ : Nat) :
    extCoordAgent c₁ s₁ d₁ ≠ extRedAgent c₂ s₂ w₂ := by
  intro h; cases h

private theorem genSlot_ne_mod {cap a b : Nat} (hcap : 0 < cap) (hab : a < b) (hba : b < a + cap) :
    a % cap ≠ b % cap :=
  fun h => slot_ne cap hcap hab hba (Fin.ext h)

private theorem readNatCell_of_nat (v : Nat) : readNatCell (.of .nat v) = v := by
  simp [readNatCell, MemCell.readAs_of_same]

private theorem readNatCellOpt_some_nat (v : Nat) : readNatCellOpt (some (.of .nat v)) = v := by
  simp [readNatCellOpt]

private theorem readIntCellOpt_some_int (v : Int) : readIntCellOpt (some (.of .int v)) = v := by
  simp [readIntCellOpt]

private theorem readRealCellOpt_some_real (v : ℝ) : readRealCellOpt (some (MemCell.real v)) = v := by
  simp [readRealCellOpt]

private theorem finset_filter_lt_zero {n : Nat} (P : Fin n → Prop) [DecidablePred P] :
    (Finset.univ.filter (fun d' : Fin n => d'.val < 0 ∧ P d')) = ∅ := by
  ext d'; simp

private theorem finset_filter_lt_succ {n : Nat} {d : Nat} (hd : d < n)
    (P : Fin n → Prop) [DecidablePred P] (f : Fin n → ℝ) :
    (∑ d' ∈ Finset.univ.filter (fun d' : Fin n => d'.val < d + 1 ∧ P d'), f d') =
    (∑ d' ∈ Finset.univ.filter (fun d' : Fin n => d'.val < d ∧ P d'), f d') +
      if P ⟨d, hd⟩ then f ⟨d, hd⟩ else 0 := by
  by_cases hP : P ⟨d, hd⟩
  · simp only [hP, ↓reduceIte]
    have hEq : Finset.univ.filter (fun d' : Fin n => d'.val < d + 1 ∧ P d') =
        insert ⟨d, hd⟩ (Finset.univ.filter (fun d' : Fin n => d'.val < d ∧ P d')) := by
      ext x; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert]
      constructor
      · intro ⟨hlt, hx⟩
        by_cases hxe : x.val = d
        · left; exact Fin.ext hxe
        · right; exact ⟨by omega, hx⟩
      · rintro (rfl | ⟨hlt, hx⟩)
        · exact ⟨Nat.lt_succ_self d, hP⟩
        · exact ⟨Nat.lt_succ_of_lt hlt, hx⟩
    rw [hEq, Finset.sum_insert (by simp), add_comm]
  · simp only [hP, ↓reduceIte, add_zero]
    congr 1; ext x; simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    constructor
    · intro ⟨hlt, hx⟩
      have hne : x.val ≠ d := fun he => hP (by have hfe : x = ⟨d, hd⟩ := Fin.ext he; rwa [← hfe])
      exact ⟨by omega, hx⟩
    · intro ⟨hlt, hx⟩; exact ⟨Nat.lt_succ_of_lt hlt, hx⟩

private theorem finset_filter_lt_n {n : Nat} (S : Finset (Fin n)) :
    Finset.univ.filter (fun d' : Fin n => d'.val < n ∧ d' ∈ S) = S := by
  ext x; simp

/-- Sender's written-count for hidden coordinate `h` as a function of sender phase. -/
private def genSenderPhaseWritten (G : GeneralCombineParams) (c : Fin G.numChannels)
    (s d : Fin G.n) (h : Nat) : Option GenSenderPhase → Nat
  | none => G.chCount c s d
  | some (.waitRoom b) => min (b * G.chunk) (G.chCount c s d)
  | some (.loadSrc _ k h0) => if h < h0 then k + 1 else k
  | some (.storeSlot _ k h0 _) => if h < h0 then k + 1 else k
  | some (.pubTail b) => G.chChunkEnd c s d b

/-- Sender guard for being in a waiting cursor. -/
private def genSenderWaitingGuard (G : GeneralCombineParams) (c : Fin G.numChannels)
    (s d : Fin G.n) : GenSenderPhase → Prop
  | .waitRoom b => b * G.chunk < G.chCount c s d
  | _ => True

/-- Coordinator guard for being in a waiting cursor. -/
private def genCoordWaitingGuard : GenCoordPhase → Prop
  | .done => False
  | _ => True

/-- Reduction-warp guard for being in a waiting cursor. -/
private def genRedWaitingGuard (G : GeneralCombineParams) (c : Fin G.numChannels) :
    GenRedPhase → Prop
  | .loadSH t d _ _ => t < G.chTokenEnd c ∧ d < G.n
  | .done => False
  | _ => True

/-- Expected `warp_channel_head_idx` value for warp `w` at current token cursor `t`. -/
private def genWarpHeadAtTok (G : GeneralCombineParams) (c : Fin G.numChannels)
    (s d' : Fin G.n) (t : Nat) (v : Nat) : Prop :=
  if _ : t < G.chTokenStart c + G.numRedWarps then
    v = 0
  else
    ∃ htP : t - G.numRedWarps < G.T,
      v = nextHead (G.chSendHead c s ⟨t - G.numRedWarps, htP⟩ d')

private theorem genWarpHeadAtTok_le_chPos (G : GeneralCombineParams) (c : Fin G.numChannels)
    (s d' : Fin G.n) {t v : Nat} (ht : t < G.chTokenEnd c)
    (hRt : d' ∈ G.R.dest s ⟨t, Nat.lt_of_lt_of_le ht (G.chTokenEnd_le_T c)⟩)
    (hLo : G.chTokenStart c ≤ t)
    (hwh : genWarpHeadAtTok G c s d' t v) :
    v ≤ G.chPos c s d' t := by
  unfold genWarpHeadAtTok at hwh
  split_ifs at hwh with hF
  · omega
  · rcases hwh with ⟨htP, rfl⟩
    have hLoP : G.chTokenStart c ≤ t - G.numRedWarps := by omega
    have hHiP : t - G.numRedWarps < G.chTokenEnd c := by omega
    have hSucc : G.chPos c s d' (t + 1) = G.chPos c s d' t + 1 := by
      have h1 := G.chPos_succ c s d' ⟨t, Nat.lt_of_lt_of_le ht (G.chTokenEnd_le_T c)⟩ hLo ht
      simp only [hRt, ↓reduceIte] at h1; exact h1
    have hPosLt : G.chPos c s d' t < G.chCount c s d' := by
      have h2 := G.chPos_le_chCount c s d' (t + 1); omega
    have hMono : G.chPos c s d' (t - G.numRedWarps + 1) ≤ G.chPos c s d' t :=
      G.chPos_mono c s d' (by have := G.hRedWarps; omega)
    rcases G.nextHead_chSendHead c s ⟨t - G.numRedWarps, htP⟩ d' hLoP hHiP with hEq | ⟨_, hFull⟩
    · dsimp only at hEq; omega
    · dsimp only at hFull; omega

private theorem genWarpHeadAtTok_step_mono (G : GeneralCombineParams) (c : Fin G.numChannels)
    (s d' : Fin G.n) {t v : Nat} (hLo : G.chTokenStart c ≤ t) (hHi : t < G.chTokenEnd c)
    (hwh : genWarpHeadAtTok G c s d' t v) :
    v ≤ nextHead (G.chSendHead c s ⟨t, Nat.lt_of_lt_of_le hHi (G.chTokenEnd_le_T c)⟩ d') := by
  unfold genWarpHeadAtTok at hwh
  split_ifs at hwh with hF
  · omega
  · rcases hwh with ⟨htP, rfl⟩
    exact G.nextHead_chSendHead_mono c s d' (t₁ := ⟨t - G.numRedWarps, htP⟩)
      (t₂ := ⟨t, Nat.lt_of_lt_of_le hHi (G.chTokenEnd_le_T c)⟩)
      (by dsimp only; omega) (by dsimp only; have := G.hRedWarps; omega) hLo hHi
      (by dsimp only; have := G.hRedWarps; omega)

private theorem genWarpHeadAtTok_ge_sub (G : GeneralCombineParams) (c : Fin G.numChannels)
    (s d' : Fin G.n) {t t_min v : Nat}
    (_hLo : G.chTokenStart c ≤ t) (hLe : t_min ≤ t)
    (hEnd : t < G.chTokenEnd c + G.numRedWarps)
    (hwh : genWarpHeadAtTok G c s d' t v) :
    G.chPos c s d' t_min - (G.numRedWarps - 1) ≤ v := by
  unfold genWarpHeadAtTok at hwh
  split_ifs at hwh with hF
  · subst hwh
    by_cases hM : t_min ≤ G.chTokenStart c
    · have h0 : G.chPos c s d' t_min ≤ G.chPos c s d' (G.chTokenStart c) := G.chPos_mono c s d' hM
      rw [G.chPos_start] at h0; omega
    · have hSub := G.chPos_sub_le c s d' (by omega : G.chTokenStart c ≤ t_min)
      rw [G.chPos_start] at hSub; omega
  · rcases hwh with ⟨htP, rfl⟩
    have hLoP : G.chTokenStart c ≤ t - G.numRedWarps := by omega
    have hHiP : t - G.numRedWarps < G.chTokenEnd c := by omega
    have hCnt := Nat.le_trans (G.chCount_le_T c s d') G.hSentinel
    have hP := G.chPos_le_chCount c s d' t_min
    by_cases hBefore : t_min ≤ t - G.numRedWarps + 1
    · have hMono : G.chPos c s d' t_min ≤ G.chPos c s d' (t - G.numRedWarps + 1) :=
        G.chPos_mono c s d' hBefore
      rcases G.nextHead_chSendHead c s ⟨t - G.numRedWarps, htP⟩ d' hLoP hHiP with hEq | ⟨hEq, _⟩
      · dsimp only at hEq; omega
      · omega
    · have hSub := G.chPos_sub_le c s d' (by omega : t - G.numRedWarps + 1 ≤ t_min)
      rcases G.nextHead_chSendHead c s ⟨t - G.numRedWarps, htP⟩ d' hLoP hHiP with hEq | ⟨hEq, _⟩
      · dsimp only at hEq; omega
      · omega

/-- Current token threshold of reduction warp `(c, s, w)`: tokens strictly below this threshold
belonging to `(c, w)` have completed `storeOut`. -/
private def genRedCurTok (G : GeneralCombineParams) (c : Fin G.numChannels) :
    Option GenRedPhase → Nat
  | none => G.chTokenEnd c
  | some (.loadSH t _ _ _) => t
  | some (.waitST t _ _ _ _) => t
  | some (.loadSlot t _ _ _ _ _) => t
  | some (.storeOut t _ _ _) => t
  | some (.storeWH t _ _) => t + 1
  | some .retire => G.chTokenEnd c
  | some .done => G.chTokenEnd c

/-- Predicate stating that token `t` of warp `(c, w)` has already passed `waitST` for peer `d`. -/
private def genRedPassedWaitST (G : GeneralCombineParams) (c : Fin G.numChannels) (d : Nat) :
    Option GenRedPhase → Nat → Prop
  | none, t => t < G.chTokenEnd c
  | some .done, t => t < G.chTokenEnd c
  | some .retire, t => t < G.chTokenEnd c
  | some (.storeWH t0 _ _), t => t ≤ t0
  | some (.storeOut t0 _ _ _), t => t ≤ t0
  | some (.loadSlot t0 d0 _ _ _ _), t => t < t0 ∨ (t = t0 ∧ d ≤ d0)
  | some (.waitST t0 d0 _ _ _), t => t < t0 ∨ (t = t0 ∧ d < d0)
  | some (.loadSH t0 d0 _ _), t => t < t0 ∨ (t = t0 ∧ d < d0)

/-- Predicate stating that token `t` of warp `(c, w)` has NOT yet completed `storeWH` for peer `d`. -/
private def genRedNotReleasedTok (d : Nat) :
    Option GenRedPhase → Nat → Prop
  | none, _ => False
  | some .done, _ => False
  | some .retire, _ => False
  | some (.loadSH t _ _ _), t' => t ≤ t'
  | some (.waitST t _ _ _ _), t' => t ≤ t'
  | some (.loadSlot t _ _ _ _ _), t' => t ≤ t'
  | some (.storeOut t _ _ _), t' => t ≤ t'
  | some (.storeWH t d0 _), t' => if d < d0 then t < t' else t ≤ t'

/-- Sender per-channel PC invariant. -/
private def GenSenderPCInv (G : GeneralCombineParams)
    (back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)) (σ₀ : DistState)
    (c : Fin G.numChannels) (s d : Fin G.n) (cfg : Config GenCombinePC) : Prop :=
  let cnt := G.chCount c s d
  let mTail := readNatCell (cfg.mem.cell (extChannelTail c.val s.val d.val))
  let mHead := readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val))
  ∃ oPhase : Option GenSenderPhase,
    (match oPhase with
    | none => cfg.pc (extSenderAgent c.val s.val d.val) = none
    | some ph =>
      cfg.pc (extSenderAgent c.val s.val d.val) = some (.ready (.sender ph)) ∨
      (cfg.pc (extSenderAgent c.val s.val d.val) = (genSenderNext G c s d ph).cursor ∧
        genSenderWaitingGuard G c s d ph)) ∧
    (∀ (t : Fin G.T) (h : Fin G.hidden),
      G.chTokenStart c ≤ t.val → t.val < G.chTokenEnd c → d ∈ G.R.dest s t →
      mHead ≤ G.chPos c s d t.val →
      G.chPos c s d t.val < genSenderPhaseWritten G c s d h.val oPhase →
      cfg.mem.cell (extChannelSlot G.cap G.hidden c.val s.val d.val (G.chPos c s d t.val % G.cap) h.val) =
        MemCell.real (back s d (t, h))) ∧
    (match oPhase with
    | none => mTail = cnt
    | some (.waitRoom b) => mTail = min (b * G.chunk) cnt
    | some (.loadSrc b k h0) =>
      b * G.chunk ≤ k ∧ k < G.chChunkEnd c s d b ∧ h0 < G.hidden ∧
      mTail = min (b * G.chunk) cnt ∧ G.chChunkEnd c s d b ≤ mHead + G.cap
    | some (.storeSlot b k h0 val) =>
      b * G.chunk ≤ k ∧ k < G.chChunkEnd c s d b ∧ h0 < G.hidden ∧
      mTail = min (b * G.chunk) cnt ∧ G.chChunkEnd c s d b ≤ mHead + G.cap ∧
      val = readRealCellOpt (some (σ₀.cell (extXAddr G.hidden d.val (G.off c s d + k) h0)))
    | some (.pubTail b) =>
      b * G.chunk < cnt ∧ mTail = min (b * G.chunk) cnt ∧
      G.chChunkEnd c s d b ≤ mHead + G.cap)

/-- Non-blocking coordinator per-channel PC invariant (`DC:239–265`). -/
private def GenCoordPCInv (G : GeneralCombineParams) (hr cp wrp : Bool)
    (c : Fin G.numChannels) (s d : Fin G.n) (cfg : Config GenCombinePC) : Prop :=
  let mTail := readNatCell (cfg.mem.cell (extChannelTail c.val s.val d.val))
  let mST := readNatCell (cfg.mem.cell (extSharedTail c.val s.val d.val))
  let mHead := readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val))
  ∃ oPhase : Option GenCoordPhase,
    (match oPhase with
    | none => cfg.pc (extCoordAgent c.val s.val d.val) = none
    | some ph =>
      cfg.pc (extCoordAgent c.val s.val d.val) = some (.ready (.coord ph)) ∨
      (cfg.pc (extCoordAgent c.val s.val d.val) = (genCoordNext G hr cp wrp c s d ph).cursor ∧
        genCoordWaitingGuard ph)) ∧
    (match oPhase with
    | none =>
      ∀ w : Fin G.numRedWarps, readNatCell (cfg.mem.cell (extWarpRetired c.val s.val w.val)) = 1
    | some (.checkRet lh w allRet) =>
      lh = mHead ∧ w < G.numRedWarps ∧
      (allRet = true → ∀ w' : Fin G.numRedWarps, w'.val < w →
        readNatCell (cfg.mem.cell (extWarpRetired c.val s.val w'.val)) = 1)
    | some (.ldTail lh) => lh = mHead
    | some (.stSharedTail lh nt) => lh = mHead ∧ mST ≤ nt ∧ nt ≤ mTail
    | some (.scanRet lh w minH) =>
      lh = mHead ∧ w < G.numRedWarps ∧
      (match minH with
      | none => ∀ w' : Fin G.numRedWarps, w'.val < w →
          readNatCell (cfg.mem.cell (extWarpRetired c.val s.val w'.val)) = 1
      | some mh => ∀ w' : Fin G.numRedWarps, w'.val < w →
          readNatCell (cfg.mem.cell (extWarpRetired c.val s.val w'.val)) = 0 →
          mh ≤ readNatCell (cfg.mem.cell (extWarpHead c.val s.val w'.val d.val)))
    | some (.scanHead lh w minH) =>
      lh = mHead ∧ w < G.numRedWarps ∧
      (match minH with
      | none => ∀ w' : Fin G.numRedWarps, w'.val < w →
          readNatCell (cfg.mem.cell (extWarpRetired c.val s.val w'.val)) = 1
      | some mh => ∀ w' : Fin G.numRedWarps, w'.val < w →
          readNatCell (cfg.mem.cell (extWarpRetired c.val s.val w'.val)) = 0 →
          mh ≤ readNatCell (cfg.mem.cell (extWarpHead c.val s.val w'.val d.val)))
    | some (.stHead nh) =>
      mHead < nh ∧
      ∀ w' : Fin G.numRedWarps,
        readNatCell (cfg.mem.cell (extWarpRetired c.val s.val w'.val)) = 0 →
        nh ≤ readNatCell (cfg.mem.cell (extWarpHead c.val s.val w'.val d.val))
    | some .done =>
      ∀ w : Fin G.numRedWarps, readNatCell (cfg.mem.cell (extWarpRetired c.val s.val w.val)) = 1)

/-- Reduction-warp per-`(c, s, w)` PC invariant with real `warp_retired[w]`. -/
private def GenRedPCInv (G : GeneralCombineParams)
    (back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)) (cp wrp : Bool)
    (c : Fin G.numChannels) (s : Fin G.n) (w : Fin G.numRedWarps) (cfg : Config GenCombinePC) : Prop :=
  ∃ oPhase : Option GenRedPhase,
    (match oPhase with
    | none => cfg.pc (extRedAgent c.val s.val w.val) = none
    | some ph =>
      cfg.pc (extRedAgent c.val s.val w.val) = some (.ready (.red ph)) ∨
      (cfg.pc (extRedAgent c.val s.val w.val) = (genRedNext G cp wrp c s w ph).cursor ∧
        genRedWaitingGuard G c ph)) ∧
    -- Exact retirement flag value
    (readNatCell (cfg.mem.cell (extWarpRetired c.val s.val w.val)) =
      match oPhase with | none | some .done => 1 | _ => 0) ∧
    -- Every completed token of warp `(c, w)` has exact `recv_x` outputs
    (∀ (t' : Fin G.T) (h : Fin G.hidden),
      G.chTokenStart c ≤ t'.val → t'.val < G.chTokenEnd c →
      (t'.val - G.chTokenStart c) % G.numRedWarps = w.val →
      t'.val < genRedCurTok G c oPhase →
      cfg.mem.cell (extRecvOut G.hidden s.val t'.val h.val) =
        MemCell.real (∑ d' ∈ G.R.dest s t', back s d' (t', h))) ∧
    -- Every routed token that passed `waitST` has `chPos + 1 ≤ mST`
    (∀ (d' : Fin G.n) (t' : Fin G.T),
      G.chTokenStart c ≤ t'.val → t'.val < G.chTokenEnd c →
      (t'.val - G.chTokenStart c) % G.numRedWarps = w.val →
      d' ∈ G.R.dest s t' →
      genRedPassedWaitST G c d'.val oPhase t'.val →
      G.chPos c s d' t'.val + 1 ≤ readNatCell (cfg.mem.cell (extSharedTail c.val s.val d'.val))) ∧
    (match oPhase with
    | none => True
    | some .done => True
    | some .retire =>
      ∃ tLast, G.chTokenStart c ≤ tLast ∧ G.chTokenEnd c ≤ tLast ∧
        tLast < G.chTokenEnd c + G.numRedWarps ∧
        (tLast - G.chTokenStart c) % G.numRedWarps = w.val ∧
        ∀ d' : Fin G.n,
          genWarpHeadAtTok G c s d' tLast (readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d'.val)))
    | some (.loadSH t d acc sh) =>
      G.chTokenStart c ≤ t ∧ (t - G.chTokenStart c) % G.numRedWarps = w.val ∧ d < G.n ∧
      ∃ hHi : t < G.chTokenEnd c,
        let ht : t < G.T := Nat.lt_of_lt_of_le hHi (G.chTokenEnd_le_T c)
        (∀ d' : Fin G.n, genWarpHeadAtTok G c s d' t (readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d'.val)))) ∧
        (∀ d' : Fin G.n, d'.val < d → sh d'.val = G.chSendHead c s ⟨t, ht⟩ d') ∧
        (∀ h : Fin G.hidden, acc h.val =
          ∑ d' ∈ Finset.univ.filter (fun d' : Fin G.n => d'.val < d ∧ d' ∈ G.R.dest s ⟨t, ht⟩),
            back s d' (⟨t, ht⟩, h))
    | some (.waitST t d acc sh e) =>
      G.chTokenStart c ≤ t ∧ (t - G.chTokenStart c) % G.numRedWarps = w.val ∧
      ∃ hHi : t < G.chTokenEnd c, ∃ hd : d < G.n,
        let ht : t < G.T := Nat.lt_of_lt_of_le hHi (G.chTokenEnd_le_T c)
        e = G.chSendHead c s ⟨t, ht⟩ ⟨d, hd⟩ ∧ 0 ≤ e ∧
        (∀ d' : Fin G.n, genWarpHeadAtTok G c s d' t (readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d'.val)))) ∧
        (∀ d' : Fin G.n, d'.val ≤ d → sh d'.val = G.chSendHead c s ⟨t, ht⟩ d') ∧
        (∀ h : Fin G.hidden, acc h.val =
          ∑ d' ∈ Finset.univ.filter (fun d' : Fin G.n => d'.val < d ∧ d' ∈ G.R.dest s ⟨t, ht⟩),
            back s d' (⟨t, ht⟩, h))
    | some (.loadSlot t d h0 acc sh e) =>
      G.chTokenStart c ≤ t ∧ (t - G.chTokenStart c) % G.numRedWarps = w.val ∧ h0 < G.hidden ∧
      ∃ hHi : t < G.chTokenEnd c, ∃ hd : d < G.n,
        let ht : t < G.T := Nat.lt_of_lt_of_le hHi (G.chTokenEnd_le_T c)
        e = G.chSendHead c s ⟨t, ht⟩ ⟨d, hd⟩ ∧ 0 ≤ e ∧
        G.chPos c s ⟨d, hd⟩ t < readNatCell (cfg.mem.cell (extSharedTail c.val s.val d)) ∧
        (∀ d' : Fin G.n, genWarpHeadAtTok G c s d' t (readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d'.val)))) ∧
        (∀ d' : Fin G.n, d'.val ≤ d → sh d'.val = G.chSendHead c s ⟨t, ht⟩ d') ∧
        (∀ h : Fin G.hidden,
          acc h.val =
            (∑ d' ∈ Finset.univ.filter (fun d' : Fin G.n => d'.val < d ∧ d' ∈ G.R.dest s ⟨t, ht⟩),
              back s d' (⟨t, ht⟩, h)) +
            if h.val < h0 then back s ⟨d, hd⟩ (⟨t, ht⟩, h) else 0)
    | some (.storeOut t h0 acc sh) =>
      G.chTokenStart c ≤ t ∧ (t - G.chTokenStart c) % G.numRedWarps = w.val ∧ h0 < G.hidden ∧
      ∃ hHi : t < G.chTokenEnd c,
        let ht : t < G.T := Nat.lt_of_lt_of_le hHi (G.chTokenEnd_le_T c)
        (∀ d' : Fin G.n, genWarpHeadAtTok G c s d' t (readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d'.val)))) ∧
        (∀ d' : Fin G.n, sh d'.val = G.chSendHead c s ⟨t, ht⟩ d') ∧
        (∀ h : Fin G.hidden, acc h.val = ∑ d' ∈ G.R.dest s ⟨t, ht⟩, back s d' (⟨t, ht⟩, h)) ∧
        (∀ h : Fin G.hidden, h.val < h0 →
          cfg.mem.cell (extRecvOut G.hidden s.val t h.val) = MemCell.real (acc h.val))
    | some (.storeWH t d0 sh) =>
      G.chTokenStart c ≤ t ∧ (t - G.chTokenStart c) % G.numRedWarps = w.val ∧ d0 < G.n ∧
      ∃ hHi : t < G.chTokenEnd c,
        let ht : t < G.T := Nat.lt_of_lt_of_le hHi (G.chTokenEnd_le_T c)
        (∀ d' : Fin G.n, sh d'.val = G.chSendHead c s ⟨t, ht⟩ d') ∧
        (∀ d' : Fin G.n, d'.val < d0 →
          genWarpHeadAtTok G c s d' (t + G.numRedWarps) (readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d'.val)))) ∧
        (∀ d' : Fin G.n, d0 ≤ d'.val →
          genWarpHeadAtTok G c s d' t (readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d'.val)))))

/-- Unified execution invariant for `GenLW G hr cp wrp` (valid under `hChunkLeCap : chunk ≤ cap`
ONLY — does NOT require `hCap : chunk + (numRedWarps - 1) ≤ cap`!). -/
private structure GenExecInv (G : GeneralCombineParams)
    (back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)) (hr cp wrp : Bool)
    (σ₀ : DistState) (cfg : Config GenCombinePC) : Prop where
  pending_nil : cfg.pending = []
  other_none : ∀ a, generalCombineStart G a = none → cfg.pc a = none
  no_init : ∀ x ∈ cfg.history, ∀ a tr, x.event? ≠ some (a, .initiate tr)
  mem_x : ∀ d i h, cfg.mem.cell (extXAddr G.hidden d i h) = σ₀.cell (extXAddr G.hidden d i h)
  mem_sh : ∀ (c : Fin G.numChannels) (s : Fin G.n) (t : Fin G.T) (d : Fin G.n),
    G.chTokenStart c ≤ t.val → t.val < G.chTokenEnd c →
    cfg.mem.cell (extSendHeadAddr G.n s.val t.val d.val) = .of .int (G.chSendHead c s t d)
  mem_tail : ∀ (c : Fin G.numChannels) (s d : Fin G.n),
    ∃ v : Nat, cfg.mem.cell (extChannelTail c.val s.val d.val) = .of .nat v
  mem_head : ∀ (c : Fin G.numChannels) (s d : Fin G.n),
    ∃ v : Nat, cfg.mem.cell (extChannelHead c.val s.val d.val) = .of .nat v
  mem_st : ∀ (c : Fin G.numChannels) (s d : Fin G.n),
    ∃ v : Nat, cfg.mem.cell (extSharedTail c.val s.val d.val) = .of .nat v
  mem_wh : ∀ (c : Fin G.numChannels) (s : Fin G.n) (w : Fin G.numRedWarps) (d : Fin G.n),
    ∃ v : Nat, cfg.mem.cell (extWarpHead c.val s.val w.val d.val) = .of .nat v
  mem_wr : ∀ (c : Fin G.numChannels) (s : Fin G.n) (w : Fin G.numRedWarps),
    ∃ v : Nat, cfg.mem.cell (extWarpRetired c.val s.val w.val) = .of .nat v
  st_le_tail : ∀ (c : Fin G.numChannels) (s d : Fin G.n),
    readNatCell (cfg.mem.cell (extSharedTail c.val s.val d.val)) ≤
      readNatCell (cfg.mem.cell (extChannelTail c.val s.val d.val))
  tail_le_cnt : ∀ (c : Fin G.numChannels) (s d : Fin G.n),
    readNatCell (cfg.mem.cell (extChannelTail c.val s.val d.val)) ≤ G.chCount c s d
  head_le_wh : ∀ (c : Fin G.numChannels) (s d : Fin G.n) (w : Fin G.numRedWarps),
    readNatCell (cfg.mem.cell (extWarpRetired c.val s.val w.val)) = 0 →
    readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val)) ≤
      readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d.val))
  sender : ∀ (c : Fin G.numChannels) (s d : Fin G.n), GenSenderPCInv G back σ₀ c s d cfg
  coord : ∀ (c : Fin G.numChannels) (s d : Fin G.n), GenCoordPCInv G hr cp wrp c s d cfg
  red : ∀ (c : Fin G.numChannels) (s : Fin G.n) (w : Fin G.numRedWarps), GenRedPCInv G back cp wrp c s w cfg

/-! ### Key Derived Lemmas from `GenExecInv` -/

/-- Key head bound: given `head_le_wh` and the body of `GenRedPCInv` at `oR`, every un-released
routed token `t` of warp `w` satisfies `mHead ≤ chPos c s d t.val`. -/
private theorem genRed_head_le_chPos_of_not_released {G : GeneralCombineParams}
    {back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)}
    {cfg : Config GenCombinePC} (c : Fin G.numChannels) (s d : Fin G.n) (w : Fin G.numRedWarps)
    (hHW : readNatCell (cfg.mem.cell (extWarpRetired c.val s.val w.val)) = 0 →
      readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val)) ≤
        readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d.val)))
    {oR : Option GenRedPhase}
    (hRet : readNatCell (cfg.mem.cell (extWarpRetired c.val s.val w.val)) =
      match oR with | none | some .done => 1 | _ => 0)
    (hBody : match oR with
      | none => True
      | some .done => True
      | some .retire =>
        ∃ tLast, G.chTokenStart c ≤ tLast ∧ G.chTokenEnd c ≤ tLast ∧
          tLast < G.chTokenEnd c + G.numRedWarps ∧
          (tLast - G.chTokenStart c) % G.numRedWarps = w.val ∧
          ∀ d' : Fin G.n,
            genWarpHeadAtTok G c s d' tLast (readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d'.val)))
      | some (.loadSH t d0 acc sh) =>
        G.chTokenStart c ≤ t ∧ (t - G.chTokenStart c) % G.numRedWarps = w.val ∧ d0 < G.n ∧
        ∃ hHi : t < G.chTokenEnd c,
          let ht : t < G.T := Nat.lt_of_lt_of_le hHi (G.chTokenEnd_le_T c)
          (∀ d' : Fin G.n, genWarpHeadAtTok G c s d' t (readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d'.val)))) ∧
          (∀ d' : Fin G.n, d'.val < d0 → sh d'.val = G.chSendHead c s ⟨t, ht⟩ d') ∧
          (∀ h : Fin G.hidden, acc h.val =
            ∑ d' ∈ Finset.univ.filter (fun d' : Fin G.n => d'.val < d0 ∧ d' ∈ G.R.dest s ⟨t, ht⟩),
              back s d' (⟨t, ht⟩, h))
      | some (.waitST t d0 acc sh e) =>
        G.chTokenStart c ≤ t ∧ (t - G.chTokenStart c) % G.numRedWarps = w.val ∧
        ∃ hHi : t < G.chTokenEnd c, ∃ hd : d0 < G.n,
          let ht : t < G.T := Nat.lt_of_lt_of_le hHi (G.chTokenEnd_le_T c)
          e = G.chSendHead c s ⟨t, ht⟩ ⟨d0, hd⟩ ∧ 0 ≤ e ∧
          (∀ d' : Fin G.n, genWarpHeadAtTok G c s d' t (readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d'.val)))) ∧
          (∀ d' : Fin G.n, d'.val ≤ d0 → sh d'.val = G.chSendHead c s ⟨t, ht⟩ d') ∧
          (∀ h : Fin G.hidden, acc h.val =
            ∑ d' ∈ Finset.univ.filter (fun d' : Fin G.n => d'.val < d0 ∧ d' ∈ G.R.dest s ⟨t, ht⟩),
              back s d' (⟨t, ht⟩, h))
      | some (.loadSlot t d0 h0 acc sh e) =>
        G.chTokenStart c ≤ t ∧ (t - G.chTokenStart c) % G.numRedWarps = w.val ∧ h0 < G.hidden ∧
        ∃ hHi : t < G.chTokenEnd c, ∃ hd : d0 < G.n,
          let ht : t < G.T := Nat.lt_of_lt_of_le hHi (G.chTokenEnd_le_T c)
          e = G.chSendHead c s ⟨t, ht⟩ ⟨d0, hd⟩ ∧ 0 ≤ e ∧
          G.chPos c s ⟨d0, hd⟩ t < readNatCell (cfg.mem.cell (extSharedTail c.val s.val d0)) ∧
          (∀ d' : Fin G.n, genWarpHeadAtTok G c s d' t (readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d'.val)))) ∧
          (∀ d' : Fin G.n, d'.val ≤ d0 → sh d'.val = G.chSendHead c s ⟨t, ht⟩ d') ∧
          (∀ h : Fin G.hidden,
            acc h.val =
              (∑ d' ∈ Finset.univ.filter (fun d' : Fin G.n => d'.val < d0 ∧ d' ∈ G.R.dest s ⟨t, ht⟩),
                back s d' (⟨t, ht⟩, h)) +
              if h.val < h0 then back s ⟨d0, hd⟩ (⟨t, ht⟩, h) else 0)
      | some (.storeOut t h0 acc sh) =>
        G.chTokenStart c ≤ t ∧ (t - G.chTokenStart c) % G.numRedWarps = w.val ∧ h0 < G.hidden ∧
        ∃ hHi : t < G.chTokenEnd c,
          let ht : t < G.T := Nat.lt_of_lt_of_le hHi (G.chTokenEnd_le_T c)
          (∀ d' : Fin G.n, genWarpHeadAtTok G c s d' t (readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d'.val)))) ∧
          (∀ d' : Fin G.n, sh d'.val = G.chSendHead c s ⟨t, ht⟩ d') ∧
          (∀ h : Fin G.hidden, acc h.val = ∑ d' ∈ G.R.dest s ⟨t, ht⟩, back s d' (⟨t, ht⟩, h)) ∧
          (∀ h : Fin G.hidden, h.val < h0 →
            cfg.mem.cell (extRecvOut G.hidden s.val t h.val) = MemCell.real (acc h.val))
      | some (.storeWH t d0 sh) =>
        G.chTokenStart c ≤ t ∧ (t - G.chTokenStart c) % G.numRedWarps = w.val ∧ d0 < G.n ∧
        ∃ hHi : t < G.chTokenEnd c,
          let ht : t < G.T := Nat.lt_of_lt_of_le hHi (G.chTokenEnd_le_T c)
          (∀ d' : Fin G.n, sh d'.val = G.chSendHead c s ⟨t, ht⟩ d') ∧
          (∀ d' : Fin G.n, d'.val < d0 →
            genWarpHeadAtTok G c s d' (t + G.numRedWarps) (readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d'.val)))) ∧
          (∀ d' : Fin G.n, d0 ≤ d'.val →
            genWarpHeadAtTok G c s d' t (readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d'.val)))))
    {t : Fin G.T} (hLo : G.chTokenStart c ≤ t.val) (hHi : t.val < G.chTokenEnd c)
    (hW : (t.val - G.chTokenStart c) % G.numRedWarps = w.val) (hRt : d ∈ G.R.dest s t)
    (hNR : genRedNotReleasedTok d.val oR t.val) :
    readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val)) ≤ G.chPos c s d t.val := by
  have hStep : ∀ {t0 : Nat}, G.chTokenStart c ≤ t0 → t0 ≤ t.val →
      genWarpHeadAtTok G c s d t0 (readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d.val))) →
      readNatCell (cfg.mem.cell (extWarpRetired c.val s.val w.val)) = 0 →
      readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val)) ≤ G.chPos c s d t.val := by
    intro t0 hLo0 hLe hwh h0
    have h1 := hHW h0
    have h2 : readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d.val)) ≤ G.chPos c s d t.val := by
      unfold genWarpHeadAtTok at hwh
      split_ifs at hwh with hF
      · omega
      · rcases hwh with ⟨htP, hEq⟩
        have hLoP : G.chTokenStart c ≤ t0 - G.numRedWarps := by omega
        have hHiP : t0 - G.numRedWarps < G.chTokenEnd c := by omega
        have hSucc : G.chPos c s d (t.val + 1) = G.chPos c s d t.val + 1 := by
          have hs := G.chPos_succ c s d t hLo hHi
          simp only [hRt, ↓reduceIte] at hs; exact hs
        have hPosLt : G.chPos c s d t.val < G.chCount c s d := by
          have hl := G.chPos_le_chCount c s d (t.val + 1); omega
        have hMono : G.chPos c s d (t0 - G.numRedWarps + 1) ≤ G.chPos c s d t.val :=
          G.chPos_mono c s d (by have := G.hRedWarps; omega)
        rcases G.nextHead_chSendHead c s ⟨t0 - G.numRedWarps, htP⟩ d hLoP hHiP with hN | ⟨_, hFull⟩
        · rw [hEq]; dsimp only at hN; omega
        · dsimp only at hFull; omega
    exact le_trans h1 h2
  cases oR with
  | none => cases hNR
  | some ph =>
    cases ph with
    | done | retire => cases hNR
    | loadSH t0 _ _ _ =>
      rcases hBody with ⟨hLo0, _, _, _, hwh, _, _⟩
      exact hStep hLo0 hNR (hwh d) hRet
    | waitST t0 _ _ _ _ =>
      rcases hBody with ⟨hLo0, _, _, _, _, _, hwh, _, _⟩
      exact hStep hLo0 hNR (hwh d) hRet
    | loadSlot t0 _ _ _ _ _ =>
      rcases hBody with ⟨hLo0, _, _, _, _, _, _, _, hwh, _, _⟩
      exact hStep hLo0 hNR (hwh d) hRet
    | storeOut t0 _ _ _ =>
      rcases hBody with ⟨hLo0, _, _, _, hwh, _, _, _⟩
      exact hStep hLo0 hNR (hwh d) hRet
    | storeWH t0 d0 _ =>
      rcases hBody with ⟨hLo0, hW0, _, _, _, hwhLt, hwhGe⟩
      dsimp [genRedNotReleasedTok] at hNR
      by_cases hlt : d.val < d0
      · simp only [hlt, ↓reduceIte] at hNR
        have hGeStep : t0 + G.numRedWarps ≤ t.val := by
          have hModEq : (t.val - G.chTokenStart c) % G.numRedWarps = (t0 - G.chTokenStart c) % G.numRedWarps := by omega
          have hDiv1 := Nat.div_add_mod (t.val - G.chTokenStart c) G.numRedWarps
          have hDiv0 := Nat.div_add_mod (t0 - G.chTokenStart c) G.numRedWarps
          have hQ : (t0 - G.chTokenStart c) / G.numRedWarps < (t.val - G.chTokenStart c) / G.numRedWarps := by
            by_contra hle; have : (t.val - G.chTokenStart c) / G.numRedWarps ≤ (t0 - G.chTokenStart c) / G.numRedWarps := by omega
            have hM := Nat.mul_le_mul_left G.numRedWarps this; omega
          have hM : G.numRedWarps * ((t0 - G.chTokenStart c) / G.numRedWarps + 1) ≤
              G.numRedWarps * ((t.val - G.chTokenStart c) / G.numRedWarps) := Nat.mul_le_mul_left _ hQ
          rw [Nat.mul_add, Nat.mul_one] at hM; omega
        exact hStep (by omega) hGeStep (hwhLt d hlt) hRet
      · simp only [hlt, ↓reduceIte] at hNR
        exact hStep hLo0 hNR (hwhGe d (by omega)) hRet

/-- Derived bound: `min mHead (chCount c s d) ≤ mST` holds in every reachable configuration. -/
private theorem genExecInv_min_head_cnt_le_st {G : GeneralCombineParams}
    {back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)} {hr cp wrp : Bool}
    {σ₀ : DistState} {cfg : Config GenCombinePC}
    (hInv : GenExecInv G back hr cp wrp σ₀ cfg)
    (c : Fin G.numChannels) (s d : Fin G.n) :
    min (readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val))) (G.chCount c s d) ≤
      readNatCell (cfg.mem.cell (extSharedTail c.val s.val d.val)) := by
  by_cases h0 : min (readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val))) (G.chCount c s d) = 0
  · omega
  · set k := min (readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val))) (G.chCount c s d) - 1
    have hkCnt : k < G.chCount c s d := by omega
    have hkHead : k < readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val)) := by omega
    obtain ⟨t, hLo, hHi, hRt, hPos⟩ := G.chPos_exists_routed c s d hkCnt
    let w : Fin G.numRedWarps := G.tokenWarp c t.val
    obtain ⟨oR, -, hRet, -, hPassed, hBody⟩ := hInv.red c s w
    have hNotNR : ¬ genRedNotReleasedTok d.val oR t.val := fun hNR => by
      have hLe := genRed_head_le_chPos_of_not_released (back := back) c s d w (hInv.head_le_wh c s d w) hRet
        (by cases oR with | none => exact hBody | some ph => cases ph <;> exact hBody) hLo hHi rfl hRt hNR
      omega
    have hPass : genRedPassedWaitST G c d.val oR t.val := by
      cases oR with
      | none => exact hHi
      | some ph =>
        cases ph with
        | done | retire => exact hHi
        | loadSH t0 d0 _ _ =>
          dsimp [genRedNotReleasedTok] at hNotNR; exact Or.inl (by omega)
        | waitST t0 d0 _ _ _ =>
          dsimp [genRedNotReleasedTok] at hNotNR; exact Or.inl (by omega)
        | loadSlot t0 d0 _ _ _ _ =>
          dsimp [genRedNotReleasedTok] at hNotNR; exact Or.inl (by omega)
        | storeOut t0 _ _ _ =>
          dsimp [genRedNotReleasedTok] at hNotNR; dsimp [genRedPassedWaitST]; omega
        | storeWH t0 d0 _ =>
          dsimp [genRedNotReleasedTok] at hNotNR
          by_cases hlt : d.val < d0
          · simp only [hlt, ↓reduceIte] at hNotNR; dsimp [genRedPassedWaitST]; omega
          · simp only [hlt, ↓reduceIte] at hNotNR; dsimp [genRedPassedWaitST]; omega
    have hLe := hPassed d t hLo hHi rfl hRt hPass
    omega

/-! ### Frame / Monotonicity Helpers for `GenExecInv` -/

private theorem genSenderPCInv_frame {G : GeneralCombineParams}
    {back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)} {σ₀ : DistState}
    {c : Fin G.numChannels} {s d : Fin G.n} {cfg cfg' : Config GenCombinePC}
    (hS : GenSenderPCInv G back σ₀ c s d cfg)
    (hpc : cfg'.pc (extSenderAgent c.val s.val d.val) = cfg.pc (extSenderAgent c.val s.val d.val))
    (hTail : cfg'.mem.cell (extChannelTail c.val s.val d.val) = cfg.mem.cell (extChannelTail c.val s.val d.val))
    (hHead : readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val)) ≤
      readNatCell (cfg'.mem.cell (extChannelHead c.val s.val d.val)))
    (hSlot : ∀ sl h, h < G.hidden →
      cfg'.mem.cell (extChannelSlot G.cap G.hidden c.val s.val d.val sl h) =
        cfg.mem.cell (extChannelSlot G.cap G.hidden c.val s.val d.val sl h)) :
    GenSenderPCInv G back σ₀ c s d cfg' := by
  rcases hS with ⟨oS, hpcS, hValS, hBodyS⟩
  refine ⟨oS, ?_, ?_, ?_⟩
  · cases oS <;> simpa [hpc] using hpcS
  · intro t h hLo hHi hRt hM hW
    rw [hSlot _ h.val h.isLt]
    exact hValS t h hLo hHi hRt (le_trans hHead hM) hW
  · cases oS with
    | none => simpa [hTail] using hBodyS
    | some ph =>
      cases ph with
      | waitRoom b => simpa [hTail] using hBodyS
      | loadSrc b k h0 =>
        rcases hBodyS with ⟨h1, h2, h3, h4, h5⟩
        exact ⟨h1, h2, h3, by rwa [hTail], by omega⟩
      | storeSlot b k h0 val =>
        rcases hBodyS with ⟨h1, h2, h3, h4, h5, h6⟩
        exact ⟨h1, h2, h3, by rwa [hTail], by omega, h6⟩
      | pubTail b =>
        rcases hBodyS with ⟨h1, h2, h3⟩
        exact ⟨h1, by rwa [hTail], by omega⟩

private theorem genCoordPCInv_frame {G : GeneralCombineParams} {hr cp wrp : Bool}
    {c : Fin G.numChannels} {s d : Fin G.n} {cfg cfg' : Config GenCombinePC}
    (hC : GenCoordPCInv G hr cp wrp c s d cfg)
    (hpc : cfg'.pc (extCoordAgent c.val s.val d.val) = cfg.pc (extCoordAgent c.val s.val d.val))
    (hHead : cfg'.mem.cell (extChannelHead c.val s.val d.val) = cfg.mem.cell (extChannelHead c.val s.val d.val))
    (hST : cfg'.mem.cell (extSharedTail c.val s.val d.val) = cfg.mem.cell (extSharedTail c.val s.val d.val))
    (hTail : readNatCell (cfg.mem.cell (extChannelTail c.val s.val d.val)) ≤
      readNatCell (cfg'.mem.cell (extChannelTail c.val s.val d.val)))
    (hWR_one : ∀ w : Fin G.numRedWarps,
      readNatCell (cfg.mem.cell (extWarpRetired c.val s.val w.val)) = 1 →
      readNatCell (cfg'.mem.cell (extWarpRetired c.val s.val w.val)) = 1)
    (hWR_zero : ∀ w : Fin G.numRedWarps,
      readNatCell (cfg'.mem.cell (extWarpRetired c.val s.val w.val)) = 0 →
      readNatCell (cfg.mem.cell (extWarpRetired c.val s.val w.val)) = 0 ∧
      readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d.val)) ≤
        readNatCell (cfg'.mem.cell (extWarpHead c.val s.val w.val d.val))) :
    GenCoordPCInv G hr cp wrp c s d cfg' := by
  rcases hC with ⟨oC, hpcC, hBodyC⟩
  refine ⟨oC, ?_, ?_⟩
  · cases oC <;> simpa [hpc] using hpcC
  · cases oC with
    | none => exact fun w => hWR_one w (hBodyC w)
    | some ph =>
      cases ph with
      | done => exact fun w => hWR_one w (hBodyC w)
      | checkRet lh w allRet =>
        rcases hBodyC with ⟨h1, h2, h3⟩
        exact ⟨by rwa [hHead], h2, fun ha w' hlt => hWR_one w' (h3 ha w' hlt)⟩
      | ldTail lh => simpa [hHead] using hBodyC
      | stSharedTail lh nt =>
        rcases hBodyC with ⟨h1, h2, h3⟩
        exact ⟨by rwa [hHead], by rwa [hST], le_trans h3 hTail⟩
      | scanRet lh w minH =>
        rcases hBodyC with ⟨h1, h2, h3⟩
        refine ⟨by rwa [hHead], h2, ?_⟩
        cases minH with
        | none => exact fun w' hlt => hWR_one w' (h3 w' hlt)
        | some mh =>
          intro w' hlt h0
          obtain ⟨h0old, hwhLe⟩ := hWR_zero w' h0
          exact le_trans (h3 w' hlt h0old) hwhLe
      | scanHead lh w minH =>
        rcases hBodyC with ⟨h1, h2, h3⟩
        refine ⟨by rwa [hHead], h2, ?_⟩
        cases minH with
        | none => exact fun w' hlt => hWR_one w' (h3 w' hlt)
        | some mh =>
          intro w' hlt h0
          obtain ⟨h0old, hwhLe⟩ := hWR_zero w' h0
          exact le_trans (h3 w' hlt h0old) hwhLe
      | stHead nh =>
        rcases hBodyC with ⟨h1, h2⟩
        refine ⟨by rwa [hHead], fun w' h0 => ?_⟩
        obtain ⟨h0old, hwhLe⟩ := hWR_zero w' h0
        exact le_trans (h2 w' h0old) hwhLe

private theorem genRedPCInv_frame {G : GeneralCombineParams}
    {back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)} {cp wrp : Bool}
    {c : Fin G.numChannels} {s : Fin G.n} {w : Fin G.numRedWarps} {cfg cfg' : Config GenCombinePC}
    (hR : GenRedPCInv G back cp wrp c s w cfg)
    (hpc : cfg'.pc (extRedAgent c.val s.val w.val) = cfg.pc (extRedAgent c.val s.val w.val))
    (hWR : cfg'.mem.cell (extWarpRetired c.val s.val w.val) = cfg.mem.cell (extWarpRetired c.val s.val w.val))
    (hWH : ∀ d' : Fin G.n, cfg'.mem.cell (extWarpHead c.val s.val w.val d'.val) =
      cfg.mem.cell (extWarpHead c.val s.val w.val d'.val))
    (hOut : ∀ (t' : Fin G.T) (h : Fin G.hidden),
      G.chTokenStart c ≤ t'.val → t'.val < G.chTokenEnd c →
      (t'.val - G.chTokenStart c) % G.numRedWarps = w.val →
      cfg'.mem.cell (extRecvOut G.hidden s.val t'.val h.val) =
        cfg.mem.cell (extRecvOut G.hidden s.val t'.val h.val))
    (hST : ∀ d' : Fin G.n,
      readNatCell (cfg.mem.cell (extSharedTail c.val s.val d'.val)) ≤
        readNatCell (cfg'.mem.cell (extSharedTail c.val s.val d'.val))) :
    GenRedPCInv G back cp wrp c s w cfg' := by
  rcases hR with ⟨oR, hpcR, hRet, hOutR, hPass, hBody⟩
  refine ⟨oR, ?_, ?_, ?_, ?_, ?_⟩
  · cases oR <;> simpa [hpc] using hpcR
  · rwa [hWR]
  · intro t' h hLo hHi hW hCur
    rw [hOut t' h hLo hHi hW]; exact hOutR t' h hLo hHi hW hCur
  · intro d' t' hLo hHi hW hRt hP
    exact le_trans (hPass d' t' hLo hHi hW hRt hP) (hST d')
  · cases oR with
    | none => trivial
    | some ph =>
      cases ph with
      | done => trivial
      | retire =>
        rcases hBody with ⟨tL, h1, h2, h3, h4, h5⟩
        exact ⟨tL, h1, h2, h3, h4, fun d' => by rw [hWH d']; exact h5 d'⟩
      | loadSH t d acc sh =>
        rcases hBody with ⟨h1, h2, h3, hHi, hwh, hsh, hacc⟩
        exact ⟨h1, h2, h3, hHi, fun d' => by rw [hWH d']; exact hwh d', hsh, hacc⟩
      | waitST t d acc sh e =>
        rcases hBody with ⟨h1, h2, hHi, hd, he, h0, hwh, hsh, hacc⟩
        exact ⟨h1, h2, hHi, hd, he, h0, fun d' => by rw [hWH d']; exact hwh d', hsh, hacc⟩
      | loadSlot t d h0 acc sh e =>
        rcases hBody with ⟨h1, h2, h3, hHi, hd, he, h0e, hst, hwh, hsh, hacc⟩
        exact ⟨h1, h2, h3, hHi, hd, he, h0e, lt_of_lt_of_le hst (hST ⟨d, hd⟩),
          fun d' => by rw [hWH d']; exact hwh d', hsh, hacc⟩
      | storeOut t h0 acc sh =>
        rcases hBody with ⟨h1, h2, h3, hHi, hwh, hsh, hacc, hout⟩
        refine ⟨h1, h2, h3, hHi, fun d' => by rw [hWH d']; exact hwh d', hsh, hacc, fun h hlt => ?_⟩
        rw [hOut ⟨t, Nat.lt_of_lt_of_le hHi (G.chTokenEnd_le_T c)⟩ h h1 hHi h2]
        exact hout h hlt
      | storeWH t d0 sh =>
        rcases hBody with ⟨h1, h2, h3, hHi, hsh, hwhLt, hwhGe⟩
        exact ⟨h1, h2, h3, hHi, hsh,
          fun d' hlt => by rw [hWH d']; exact hwhLt d' hlt,
          fun d' hge => by rw [hWH d']; exact hwhGe d' hge⟩

/-! ### Initial State & Step Preservation for `GenExecInv` -/

private theorem genExecInv_initial (G : GeneralCombineParams)
    (back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)) (hr cp wrp : Bool)
    (σ₀ : DistState) (hAN : GenAfterNotifyS4 G σ₀) (hST : GenStartS4 G σ₀) :
    GenExecInv G back hr cp wrp σ₀ ((GenLW G hr cp wrp).initial σ₀) where
  pending_nil := rfl
  other_none a h := by simp [Launch.initial, GenLW, generalCombineS4LaunchWith, h]
  no_init x hx := by simp [Launch.initial] at hx
  mem_x _ _ _ := rfl
  mem_sh c s t d hLo hHi := hAN.sendHead c s t d hLo hHi
  mem_tail c s d := ⟨0, hAN.tail c s d⟩
  mem_head c s d := ⟨0, hAN.head c s d⟩
  mem_st c s d := ⟨0, hST.sharedTail c s d⟩
  mem_wh c s w d := ⟨0, hST.warpHead c s d w⟩
  mem_wr c s w := ⟨0, hST.warpRetired c s w⟩
  st_le_tail c s d := by simp [Launch.initial, hST.sharedTail, hAN.tail]
  tail_le_cnt c s d := by simp [Launch.initial, hAN.tail]
  head_le_wh c s d w _ := by simp [Launch.initial, hAN.head, hST.warpHead]
  sender c s d := by
    refine ⟨some (.waitRoom 0), Or.inl ?_, ?_, ?_⟩
    · simp [Launch.initial, GenLW, generalCombineS4LaunchWith, generalCombineStart,
        extSenderAgent, extSendCta, c.isLt, s.isLt, d.isLt]
    · intro _ _ _ _ _ _ hlt; simp [genSenderPhaseWritten] at hlt
    · simp [Launch.initial, hAN.tail]
  coord c s d := by
    refine ⟨some (.checkRet 0 0 true), Or.inl ?_, ?_⟩
    · simp [Launch.initial, GenLW, generalCombineS4LaunchWith, generalCombineStart,
        extCoordAgent, extRecvCta, Nat.mul_add_mod_self_left, two_mul_add_one_div_two,
        c.isLt, s.isLt, d.isLt]
    · exact ⟨by simp [Launch.initial, hAN.head], G.hRedWarps,
        fun _ _ hlt => by omega⟩
  red c s w := by
    have hDiv : (2 * c.val + 1) / 2 < G.numChannels := by rw [two_mul_add_one_div_two]; exact c.isLt
    have hFin : (⟨(2 * c.val + 1) / 2, hDiv⟩ : Fin G.numChannels) = c := fin_two_mul_add_one_div_two c
    by_cases ht0 : G.chTokenStart c + w.val < G.chTokenEnd c
    · refine ⟨some (.loadSH (G.chTokenStart c + w.val) 0 (fun _ => 0) (fun _ => 0)), Or.inl ?_, ?_, ?_, ?_, ?_⟩
      · simp only [Launch.initial, GenLW, generalCombineS4LaunchWith, generalCombineStart,
          extRedAgent, extRecvCta, Nat.mul_add_mod_self_left,
          show (1 : Nat) % 2 = 0 ↔ False from by decide, ↓reduceIte, hDiv, ↓reduceDIte,
          s.isLt, w.isLt, and_self, hFin, ht0, ↓reduceIte, Option.map_some]
      · simp [Launch.initial, hST.warpRetired]
      · intro t' _ hLo _ hW hCur
        dsimp [genRedCurTok] at hCur
        have hSub : t'.val - G.chTokenStart c < w.val := by omega
        rw [Nat.mod_eq_of_lt (Nat.lt_trans hSub w.isLt)] at hW; omega
      · intro d' t' hLo _ hW _ hP
        rcases hP with hlt | ⟨_, hlt⟩
        · have hSub : t'.val - G.chTokenStart c < w.val := by omega
          rw [Nat.mod_eq_of_lt (Nat.lt_trans hSub w.isLt)] at hW; omega
        · omega
      · refine ⟨Nat.le_add_right _ _, by rw [Nat.add_sub_cancel_left, Nat.mod_eq_of_lt w.isLt],
          Nat.lt_of_le_of_lt (Nat.zero_le _) s.isLt, ht0, ?_, fun _ hlt => by omega, fun h => by simp⟩
        intro d'; unfold genWarpHeadAtTok
        rw [dif_pos (by have := w.isLt; omega)]
        simp [Launch.initial, hST.warpHead]
    · refine ⟨some .retire, Or.inl ?_, ?_, ?_, ?_, ?_⟩
      · simp only [Launch.initial, GenLW, generalCombineS4LaunchWith, generalCombineStart,
          extRedAgent, extRecvCta, Nat.mul_add_mod_self_left,
          show (1 : Nat) % 2 = 0 ↔ False from by decide, ↓reduceIte, hDiv, ↓reduceDIte,
          s.isLt, w.isLt, and_self, hFin, ht0, ↓reduceIte, Option.map_some]
      · simp [Launch.initial, hST.warpRetired]
      · intro t' _ hLo hHi hW _
        have hGe : w.val ≤ t'.val - G.chTokenStart c := by
          have := Nat.mod_le (t'.val - G.chTokenStart c) G.numRedWarps; omega
        omega
      · intro _ t' hLo hHi hW _ _
        have hGe : w.val ≤ t'.val - G.chTokenStart c := by
          have := Nat.mod_le (t'.val - G.chTokenStart c) G.numRedWarps; omega
        omega
      · refine ⟨G.chTokenStart c + w.val, Nat.le_add_right _ _, by omega,
          by have := G.chTokenStart_le_end c; have := w.isLt; omega,
          by rw [Nat.add_sub_cancel_left, Nat.mod_eq_of_lt w.isLt], fun d' => ?_⟩
        unfold genWarpHeadAtTok
        rw [dif_pos (by have := w.isLt; omega)]
        simp [Launch.initial, hST.warpHead]

private theorem genExecInv_step_segment {G : GeneralCombineParams}
    {back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)} {hr cp wrp : Bool}
    {σ₀ : DistState} {u : Config GenCombinePC} {a : Agent} {pc : GenCombinePC}
    {seg : Segment} {mem : DistState}
    (hInv : GenExecInv G back hr cp wrp σ₀ u)
    (atPC : u.pc a = some (.ready pc))
    (hseg : seg = ((GenLW G hr cp wrp).program a).segment pc)
    (hrun : seg.run u.mem = some mem) :
    GenExecInv G back hr cp wrp σ₀
      { mem := mem
        history := u.history ++ [.segment a (seg.reads u.mem) (seg.writes u.mem)]
        pending := u.pending
        pc := Function.update u.pc a (((GenLW G hr cp wrp).program a).next pc mem).cursor } := by
  have hmem : mem = u.mem := by
    have : seg = Protocol.idleSegment a := hseg
    subst this; simp [Protocol.idleSegment] at hrun; exact hrun.symm
  subst hmem
  have hStartSome : (generalCombineStart G a).isSome = true := by
    cases hs : generalCombineStart G a with
    | none => have := hInv.other_none a hs; rw [this] at atPC; cases atPC
    | some _ => rfl
  let cfg' : Config GenCombinePC :=
    { mem := u.mem
      history := u.history ++ [.segment a (seg.reads u.mem) (seg.writes u.mem)]
      pending := u.pending
      pc := Function.update u.pc a (((GenLW G hr cp wrp).program a).next pc u.mem).cursor }
  refine
    { pending_nil := hInv.pending_nil
      other_none := fun b hb => by
        have hne : b ≠ a := fun heq => by subst heq; simp [hb] at hStartSome
        simp only [Function.update_of_ne hne]; exact hInv.other_none b hb
      no_init := fun x hx => by
        simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hInv.no_init x hx
        · intro _ _ he; cases he
      mem_x := hInv.mem_x
      mem_sh := hInv.mem_sh
      mem_tail := hInv.mem_tail
      mem_head := hInv.mem_head
      mem_st := hInv.mem_st
      mem_wh := hInv.mem_wh
      mem_wr := hInv.mem_wr
      st_le_tail := hInv.st_le_tail
      tail_le_cnt := hInv.tail_le_cnt
      head_le_wh := hInv.head_le_wh
      sender := ?_
      coord := ?_
      red := ?_ }
  · intro c s d
    by_cases heq : extSenderAgent c.val s.val d.val = a
    · subst heq
      rcases hInv.sender c s d with ⟨oS, hpcS, hValS, hBodyS⟩
      cases oS with
      | none => rw [hpcS] at atPC; cases atPC
      | some phS =>
        rcases hpcS with hRd | ⟨hW, hG⟩
        · rw [atPC] at hRd; injection hRd with h1; injection h1 with h2; subst h2
          have hNextEq : ((GenLW G hr cp wrp).program (extSenderAgent c.val s.val d.val)).next (.sender phS) u.mem =
              genSenderNext G c s d phS := by
            simp [GenLW, generalCombineS4LaunchWith, generalCombineProgram, extSenderAgent, extSendCta,
              c.isLt, s.isLt, d.isLt]
          cases phS with
          | waitRoom b =>
            by_cases hlt : b * G.chunk < G.chCount c s d
            · refine ⟨some (.waitRoom b), Or.inr ⟨?_, hlt⟩, hValS, hBodyS⟩
              simp [hNextEq]
            · refine ⟨none, ?_, ?_, ?_⟩
              · simp [hNextEq, genSenderNext, hlt, Next.cursor]
              · intro t h hLo hHi hRt hM hW
                dsimp [genSenderPhaseWritten] at hW
                exact hValS t h hLo hHi hRt hM (by dsimp [genSenderPhaseWritten]; omega)
              · dsimp only [cfg']; dsimp at hBodyS; omega
          | loadSrc b k h0 =>
            exact ⟨some (.loadSrc b k h0), Or.inr ⟨by simp [hNextEq], trivial⟩, hValS, hBodyS⟩
          | storeSlot b k h0 val =>
            exact ⟨some (.storeSlot b k h0 val), Or.inr ⟨by simp [hNextEq], trivial⟩, hValS, hBodyS⟩
          | pubTail b =>
            exact ⟨some (.pubTail b), Or.inr ⟨by simp [hNextEq], trivial⟩, hValS, hBodyS⟩
        · rw [atPC] at hW
          cases phS with
          | waitRoom b => simp [genSenderWaitingGuard] at hG; simp [genSenderNext, hG, Next.cursor] at hW
          | loadSrc _ _ _ | storeSlot _ _ _ _ | pubTail _ => simp [genSenderNext, Next.cursor] at hW
    · exact genSenderPCInv_frame (hInv.sender c s d) (Function.update_of_ne heq _ _) rfl (le_refl _) (fun _ _ _ => rfl)
  · intro c s d
    by_cases heq : extCoordAgent c.val s.val d.val = a
    · subst heq
      rcases hInv.coord c s d with ⟨oC, hpcC, hBodyC⟩
      cases oC with
      | none => rw [hpcC] at atPC; cases atPC
      | some phC =>
        rcases hpcC with hRd | ⟨hW, hG⟩
        · rw [atPC] at hRd; injection hRd with h1; injection h1 with h2; subst h2
          have hNextEq : ((GenLW G hr cp wrp).program (extCoordAgent c.val s.val d.val)).next (.coord phC) u.mem =
              genCoordNext G hr cp wrp c s d phC := by
            simp [GenLW, generalCombineS4LaunchWith, generalCombineProgram, extCoordAgent, extRecvCta,
              Nat.mul_add_mod_self_left, two_mul_add_one_div_two, c.isLt, s.isLt, d.isLt]
          cases phC with
          | done =>
            refine ⟨none, ?_, hBodyC⟩
            simp [hNextEq, genCoordNext, Next.cursor]
          | checkRet a1 a2 a3 =>
            exact ⟨some (.checkRet a1 a2 a3), Or.inr ⟨by simp [hNextEq], trivial⟩, hBodyC⟩
          | ldTail a1 =>
            exact ⟨some (.ldTail a1), Or.inr ⟨by simp [hNextEq], trivial⟩, hBodyC⟩
          | stSharedTail a1 a2 =>
            exact ⟨some (.stSharedTail a1 a2), Or.inr ⟨by simp [hNextEq], trivial⟩, hBodyC⟩
          | scanRet a1 a2 a3 =>
            exact ⟨some (.scanRet a1 a2 a3), Or.inr ⟨by simp [hNextEq], trivial⟩, hBodyC⟩
          | scanHead a1 a2 a3 =>
            exact ⟨some (.scanHead a1 a2 a3), Or.inr ⟨by simp [hNextEq], trivial⟩, hBodyC⟩
          | stHead a1 =>
            exact ⟨some (.stHead a1), Or.inr ⟨by simp [hNextEq], trivial⟩, hBodyC⟩
        · rw [atPC] at hW
          cases phC with
          | done => cases hG
          | checkRet _ _ _ | ldTail _ | stSharedTail _ _ | scanRet _ _ _ | scanHead _ _ _ | stHead _ =>
            simp [genCoordNext, Next.cursor] at hW
    · exact genCoordPCInv_frame (hInv.coord c s d) (Function.update_of_ne heq _ _) rfl rfl (le_refl _)
        (fun _ h => h) (fun _ h => ⟨h, le_refl _⟩)
  · intro c s w
    by_cases heq : extRedAgent c.val s.val w.val = a
    · subst heq
      rcases hInv.red c s w with ⟨oR, hpcR, hRet, hOutR, hPass, hBodyR⟩
      cases oR with
      | none => rw [hpcR] at atPC; cases atPC
      | some phR =>
        rcases hpcR with hRd | ⟨hW, hG⟩
        · rw [atPC] at hRd; injection hRd with h1; injection h1 with h2; subst h2
          have hNextEq : ((GenLW G hr cp wrp).program (extRedAgent c.val s.val w.val)).next (.red phR) u.mem =
              genRedNext G cp wrp c s w phR := by
            simp [GenLW, generalCombineS4LaunchWith, generalCombineProgram, extRedAgent, extRecvCta,
              Nat.mul_add_mod_self_left, two_mul_add_one_div_two, c.isLt, s.isLt, w.isLt]
          cases phR with
          | loadSH t0 d0 acc sh =>
            rcases hBodyR with ⟨hLo0, hW0, hd0, hHi0, hrest⟩
            exact ⟨some (.loadSH t0 d0 acc sh), Or.inr ⟨by simp [hNextEq], ⟨hHi0, hd0⟩⟩,
              hRet, hOutR, hPass, ⟨hLo0, hW0, hd0, hHi0, hrest⟩⟩
          | done =>
            refine ⟨none, ?_, hRet, hOutR, hPass, trivial⟩
            simp [hNextEq, genRedNext, Next.cursor]
          | waitST a1 a2 a3 a4 a5 =>
            exact ⟨some (.waitST a1 a2 a3 a4 a5), Or.inr ⟨by simp [hNextEq], trivial⟩, hRet, hOutR, hPass, hBodyR⟩
          | loadSlot a1 a2 a3 a4 a5 a6 =>
            exact ⟨some (.loadSlot a1 a2 a3 a4 a5 a6), Or.inr ⟨by simp [hNextEq], trivial⟩, hRet, hOutR, hPass, hBodyR⟩
          | storeOut a1 a2 a3 a4 =>
            exact ⟨some (.storeOut a1 a2 a3 a4), Or.inr ⟨by simp [hNextEq], trivial⟩, hRet, hOutR, hPass, hBodyR⟩
          | storeWH a1 a2 a3 =>
            exact ⟨some (.storeWH a1 a2 a3), Or.inr ⟨by simp [hNextEq], trivial⟩, hRet, hOutR, hPass, hBodyR⟩
          | retire =>
            exact ⟨some .retire, Or.inr ⟨by simp [hNextEq], trivial⟩, hRet, hOutR, hPass, hBodyR⟩
        · rw [atPC] at hW
          cases phR with
          | loadSH _ _ _ _ => simp [genRedWaitingGuard] at hG; simp [genRedNext, hG, Next.cursor] at hW
          | done => cases hG
          | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ _ | storeOut _ _ _ _ | storeWH _ _ _ | retire =>
            simp [genRedNext, Next.cursor] at hW
    · exact genRedPCInv_frame (hInv.red c s w) (Function.update_of_ne heq _ _) rfl (fun _ => rfl)
        (fun _ _ _ _ _ => rfl) (fun _ => le_refl _)

/-- Helper for coordinator scan-step preservation (`scanRet` when retired, or `scanHead`). -/
private theorem genCoordAdvanceScan_inv {G : GeneralCombineParams} {hr cp wrp : Bool}
    {c : Fin G.numChannels} {s d : Fin G.n} {cfg : Config GenCombinePC}
    {lh w : Nat} {minH : Option Nat}
    (hLH : lh = readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val)))
    (hInvScan : match minH with
      | none => ∀ w' : Fin G.numRedWarps, w'.val < w + 1 →
          readNatCell (cfg.mem.cell (extWarpRetired c.val s.val w'.val)) = 1
      | some mh => ∀ w' : Fin G.numRedWarps, w'.val < w + 1 →
          readNatCell (cfg.mem.cell (extWarpRetired c.val s.val w'.val)) = 0 →
          mh ≤ readNatCell (cfg.mem.cell (extWarpHead c.val s.val w'.val d.val)))
    (hW : w < G.numRedWarps)
    (hpc : cfg.pc (extCoordAgent c.val s.val d.val) =
      some (.ready (genCoordAdvanceScan lh G.numRedWarps w minH))) :
    GenCoordPCInv G hr cp wrp c s d cfg := by
  unfold genCoordAdvanceScan at hpc
  by_cases hlt : w + 1 < G.numRedWarps
  · simp only [hlt, ↓reduceIte] at hpc
    exact ⟨some (.scanRet lh (w + 1) minH), Or.inl hpc, hLH, hlt, hInvScan⟩
  · simp only [hlt, ↓reduceIte] at hpc
    have hEqW : w + 1 = G.numRedWarps := by omega
    cases minH with
    | none =>
      exact ⟨some (.checkRet lh 0 true), Or.inl hpc, hLH, G.hRedWarps, fun _ _ h0 => by omega⟩
    | some mh =>
      by_cases hgt : lh < mh
      · simp only [hgt, ↓reduceIte] at hpc
        refine ⟨some (.stHead mh), Or.inl hpc, by omega, fun w' h0 => ?_⟩
        exact hInvScan w' (by omega) h0
      · simp only [hgt, ↓reduceIte] at hpc
        exact ⟨some (.checkRet lh 0 true), Or.inl hpc, hLH, G.hRedWarps, fun _ _ h0 => by omega⟩

/-- Helper for reduction warp peer-advance preservation (`loadSH` unrouted, or `loadSlot` last `h`). -/
private theorem genRedAdvancePeer_inv {G : GeneralCombineParams}
    {back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)} {cp wrp : Bool}
    {c : Fin G.numChannels} {s : Fin G.n} {w : Fin G.numRedWarps} {cfg : Config GenCombinePC}
    {t d : Nat} {acc : Nat → ℝ} {sh : Nat → Int}
    (hLo : G.chTokenStart c ≤ t) (hW : (t - G.chTokenStart c) % G.numRedWarps = w.val)
    (hHi : t < G.chTokenEnd c) (hd : d < G.n)
    (hRet : readNatCell (cfg.mem.cell (extWarpRetired c.val s.val w.val)) = 0)
    (hOutR : ∀ (t' : Fin G.T) (h : Fin G.hidden),
      G.chTokenStart c ≤ t'.val → t'.val < G.chTokenEnd c →
      (t'.val - G.chTokenStart c) % G.numRedWarps = w.val → t'.val < t →
      cfg.mem.cell (extRecvOut G.hidden s.val t'.val h.val) =
        MemCell.real (∑ d' ∈ G.R.dest s t', back s d' (t', h)))
    (hPass : ∀ (d' : Fin G.n) (t' : Fin G.T),
      G.chTokenStart c ≤ t'.val → t'.val < G.chTokenEnd c →
      (t'.val - G.chTokenStart c) % G.numRedWarps = w.val → d' ∈ G.R.dest s t' →
      (t'.val < t ∨ (t'.val = t ∧ d'.val ≤ d)) →
      G.chPos c s d' t'.val + 1 ≤ readNatCell (cfg.mem.cell (extSharedTail c.val s.val d'.val)))
    (hwh : ∀ d' : Fin G.n, genWarpHeadAtTok G c s d' t (readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d'.val))))
    (hsh : ∀ d' : Fin G.n, d'.val ≤ d → sh d'.val = G.chSendHead c s ⟨t, Nat.lt_of_lt_of_le hHi (G.chTokenEnd_le_T c)⟩ d')
    (hacc : ∀ h : Fin G.hidden, acc h.val =
      ∑ d' ∈ Finset.univ.filter (fun d' : Fin G.n => d'.val < d + 1 ∧ d' ∈ G.R.dest s ⟨t, Nat.lt_of_lt_of_le hHi (G.chTokenEnd_le_T c)⟩),
        back s d' (⟨t, Nat.lt_of_lt_of_le hHi (G.chTokenEnd_le_T c)⟩, h))
    (hpc : cfg.pc (extRedAgent c.val s.val w.val) = some (.ready (.red (genRedAdvancePeer G.n t d acc sh)))) :
    GenRedPCInv G back cp wrp c s w cfg := by
  unfold genRedAdvancePeer at hpc
  by_cases hd1 : d + 1 < G.n
  · simp only [hd1, ↓reduceIte] at hpc
    refine ⟨some (.loadSH t (d + 1) acc sh), Or.inl hpc, hRet, hOutR, ?_, hLo, hW, hd1, hHi, hwh, ?_, hacc⟩
    · intro d' t' hLo' hHi' hW' hRt' hP
      dsimp [genRedPassedWaitST] at hP
      exact hPass d' t' hLo' hHi' hW' hRt' (hP.elim Or.inl (fun ⟨heq, h⟩ => Or.inr ⟨heq, by omega⟩))
    · intro d' hlt; exact hsh d' (by omega)
  · simp only [hd1, ↓reduceIte] at hpc
    have hEqN : d + 1 = G.n := by omega
    refine ⟨some (.storeOut t 0 acc sh), Or.inl hpc, hRet, hOutR, ?_, hLo, hW, G.hHidden, hHi, hwh, ?_, ?_, fun _ hlt => by omega⟩
    · intro d' t' hLo' hHi' hW' hRt' hle
      dsimp [genRedPassedWaitST] at hle
      exact hPass d' t' hLo' hHi' hW' hRt' (if hlt : t'.val < t then Or.inl hlt else Or.inr ⟨by omega, by have := d'.isLt; omega⟩)
    · intro d'; exact hsh d' (by have := d'.isLt; omega)
    · intro h; rw [hacc h, hEqN, finset_filter_lt_n]

private theorem genExecInv_step_fire {G : GeneralCombineParams}
    {back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)} {hr cp wrp : Bool}
    {σ₀ : DistState} {u : Config GenCombinePC} {a : Agent}
    {em : Emission} {t : List Emission} {k : List (Option MemCell) → GenCombinePC}
    {final : Machine} {vals : List (Option MemCell)}
    (hRL : GenRowLayoutS4 G back σ₀)
    (hInv : GenExecInv G back hr cp wrp σ₀ u)
    (atPC : u.pc a = some (.waiting em t k))
    (hevs : FireGroup (GenLW G hr cp wrp) a u.toMachine (em :: t) final vals) :
    GenExecInv G back hr cp wrp σ₀
      { mem := final.mem
        history := final.history
        pending := final.pending
        pc := Function.update u.pc a (some (.ready (k vals))) } := by
  have hStartSome : (generalCombineStart G a).isSome = true := by
    cases hs : generalCombineStart G a with
    | none => have := hInv.other_none a hs; rw [this] at atPC; cases atPC
    | some _ => rfl
  -- Helper for read-only / non-mem-modifying fires: `final.mem = u.mem ∧ final.pending = []`
  have hOtherNone_upd : ∀ (pc' : GenCombinePC) (b : Agent),
      generalCombineStart G b = none → Function.update u.pc a (some (.ready pc')) b = none := by
    intro pc' b hb
    have hne : b ≠ a := fun heq => by subst heq; simp [hb] at hStartSome
    rw [Function.update_of_ne hne]; exact hInv.other_none b hb
  have hNoInit_snoc : ∀ (a0 : Agent) (em0 : Emission), (∀ tr, em0.event ≠ .initiate tr) →
      ∀ x ∈ u.history ++ [Occurrence.issued a0 em0], ∀ a' tr, x.event? ≠ some (a', .initiate tr) := by
    intro a0 em0 hni x hx a' tr he
    simp only [List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact hInv.no_init x hx a' tr he
    · simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at he
      exact hni tr he.2
  rcases gen_start_isSome_cases G hStartSome with ⟨c0, s0, d0, rfl⟩ | ⟨c0, s0, d0, rfl⟩ | ⟨c0, s0, w0, rfl⟩
  · -- Case 1: Sender `extSenderAgent c0 s0 d0` fires
    rcases hInv.sender c0 s0 d0 with ⟨oS, hpcS, hValS, hBodyS⟩
    cases oS with
    | none => rw [hpcS] at atPC; cases atPC
    | some phS =>
      rcases hpcS with hRd | ⟨hW, hGS⟩
      · rw [hRd] at atPC; cases atPC
      · rw [atPC] at hW
        cases phS with
        | waitRoom b =>
          simp only [genSenderWaitingGuard] at hGS
          simp only [genSenderNext, hGS, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
          obtain ⟨rfl, rfl, rfl⟩ := hW
          cases hevs with
          | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
            cases hrest; cases hfire with
            | wait _ _ _ _ _ old hRead hCmp =>
              obtain ⟨mHead, hmHead⟩ := hInv.mem_head c0 s0 d0
              have hOld : mHead = old := by
                simp only [Machine.count?, hmHead, MemCell.readAs_of_same, Option.some.injEq] at hRead
                exact hRead
              subst hOld
              have hHeadEq : readNatCell (u.mem.cell (extChannelHead c0.val s0.val d0.val)) = mHead := by
                rw [hmHead, readNatCell_of_nat]
              have hBound : G.chChunkEnd c0 s0 d0 b ≤ mHead + G.cap := by
                dsimp [Cmp.holds] at hCmp; omega
              refine
                { pending_nil := hInv.pending_nil
                  other_none := hOtherNone_upd _
                  no_init := hNoInit_snoc _ _ (fun _ hc => by cases hc)
                  mem_x := hInv.mem_x
                  mem_sh := hInv.mem_sh
                  mem_tail := hInv.mem_tail
                  mem_head := hInv.mem_head
                  mem_st := hInv.mem_st
                  mem_wh := hInv.mem_wh
                  mem_wr := hInv.mem_wr
                  st_le_tail := hInv.st_le_tail
                  tail_le_cnt := hInv.tail_le_cnt
                  head_le_wh := hInv.head_le_wh
                  sender := fun c s d => by
                    by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
                    · rcases hEq with ⟨rfl, rfl, rfl⟩
                      refine ⟨some (.loadSrc b (b * G.chunk) 0), Or.inl (by simp), ?_, ?_⟩
                      · intro t h hLo hHi hRt hM hW'
                        exact hValS t h hLo hHi hRt hM (by dsimp [genSenderPhaseWritten] at hW' ⊢; omega)
                      · refine ⟨le_refl _, ?_, G.hHidden, hBodyS, by rwa [hHeadEq]⟩
                        unfold GeneralCombineParams.chChunkEnd
                        have : b * G.chunk < (b + 1) * G.chunk := by
                          rw [Nat.add_mul, Nat.one_mul]; have := G.hChunk; omega
                        exact lt_min this hGS
                    · have hne : extSenderAgent c.val s.val d.val ≠ extSenderAgent c0.val s0.val d0.val := fun h =>
                        hEq (by obtain ⟨h1, h2, h3⟩ := extSenderAgent_inj h; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                      exact genSenderPCInv_frame (hInv.sender c s d) (Function.update_of_ne hne _ _) rfl (le_refl _) (fun _ _ _ => rfl)
                  coord := fun c s d =>
                    genCoordPCInv_frame (hInv.coord c s d)
                      (by dsimp only; rw [Function.update_of_ne (extSenderAgent_ne_coord c0.val s0.val d0.val c.val s.val d.val).symm])
                      rfl rfl (le_refl _) (fun _ h => h) (fun _ h => ⟨h, le_refl _⟩)
                  red := fun c s w =>
                    genRedPCInv_frame (hInv.red c s w)
                      (Function.update_of_ne (extSenderAgent_ne_red _ _ _ _ _ _).symm _ _)
                      rfl (fun _ => rfl) (fun _ _ _ _ _ => rfl) (fun _ => le_refl _) }
        | loadSrc b k0 h0 =>
          simp only [genSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
          obtain ⟨rfl, rfl, rfl⟩ := hW
          cases hevs with
          | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
            cases hrest; cases hfire with
            | load =>
              rcases hBodyS with ⟨hk1, hk2, hh0, hTail, hBd⟩
              refine
                { pending_nil := hInv.pending_nil
                  other_none := hOtherNone_upd _
                  no_init := hNoInit_snoc _ _ (fun _ hc => by cases hc)
                  mem_x := hInv.mem_x
                  mem_sh := hInv.mem_sh
                  mem_tail := hInv.mem_tail
                  mem_head := hInv.mem_head
                  mem_st := hInv.mem_st
                  mem_wh := hInv.mem_wh
                  mem_wr := hInv.mem_wr
                  st_le_tail := hInv.st_le_tail
                  tail_le_cnt := hInv.tail_le_cnt
                  head_le_wh := hInv.head_le_wh
                  sender := fun c s d => by
                    by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
                    · rcases hEq with ⟨rfl, rfl, rfl⟩
                      refine ⟨some (.storeSlot b k0 h0 (readRealCellOpt (some (u.mem.cell (extXAddr G.hidden d.val (G.off c s d + k0) h0))))),
                        Or.inl (by simp), hValS, hk1, hk2, hh0, hTail, hBd, ?_⟩
                      rw [hInv.mem_x]
                    · have hne : extSenderAgent c.val s.val d.val ≠ extSenderAgent c0.val s0.val d0.val := fun h =>
                        hEq (by obtain ⟨h1, h2, h3⟩ := extSenderAgent_inj h; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                      exact genSenderPCInv_frame (hInv.sender c s d) (Function.update_of_ne hne _ _) rfl (le_refl _) (fun _ _ _ => rfl)
                  coord := fun c s d =>
                    genCoordPCInv_frame (hInv.coord c s d)
                      (by dsimp only; rw [Function.update_of_ne (extSenderAgent_ne_coord c0.val s0.val d0.val c.val s.val d.val).symm])
                      rfl rfl (le_refl _) (fun _ h => h) (fun _ h => ⟨h, le_refl _⟩)
                  red := fun c s w =>
                    genRedPCInv_frame (hInv.red c s w)
                      (Function.update_of_ne (extSenderAgent_ne_red _ _ _ _ _ _).symm _ _)
                      rfl (fun _ => rfl) (fun _ _ _ _ _ => rfl) (fun _ => le_refl _) }
        | storeSlot b k0 h0 val =>
          simp only [genSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
          obtain ⟨rfl, rfl, rfl⟩ := hW
          cases hevs with
          | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
            cases hrest; cases hfire with
            | store =>
              rcases hBodyS with ⟨hk1, hk2, hh0, hTail, hBd, hValEq⟩
              let pSlot := extChannelSlot G.cap G.hidden c0.val s0.val d0.val (k0 % G.cap) h0
              have hPut : (GenLW G hr cp wrp).cells.put u.mem pSlot (MemCell.real val) =
                  u.mem.putCell pSlot (MemCell.real val) := rfl
              have hNeReg : ∀ q : Addr, q.region ≠ "channel_x_buffers" →
                  (u.mem.putCell pSlot (MemCell.real val)).cell q = u.mem.cell q :=
                fun q hne => putCell_ne_region u.mem _ hne
              refine
                { pending_nil := hInv.pending_nil
                  other_none := hOtherNone_upd _
                  no_init := hNoInit_snoc _ _ (fun _ hc => by cases hc)
                  mem_x := fun d i h => by rw [hPut, hNeReg _ (by simp [extXAddr])]; exact hInv.mem_x d i h
                  mem_sh := fun c s t d hLo hHi => by rw [hPut, hNeReg _ (by simp [extSendHeadAddr])]; exact hInv.mem_sh c s t d hLo hHi
                  mem_tail := fun c s d => by rw [hPut, hNeReg _ (by simp [extChannelTail])]; exact hInv.mem_tail c s d
                  mem_head := fun c s d => by rw [hPut, hNeReg _ (by simp [extChannelHead])]; exact hInv.mem_head c s d
                  mem_st := fun c s d => by rw [hPut, hNeReg _ (by simp [extSharedTail])]; exact hInv.mem_st c s d
                  mem_wh := fun c s w d => by rw [hPut, hNeReg _ (by simp [extWarpHead])]; exact hInv.mem_wh c s w d
                  mem_wr := fun c s w => by rw [hPut, hNeReg _ (by simp [extWarpRetired])]; exact hInv.mem_wr c s w
                  st_le_tail := fun c s d => by rw [hPut, hNeReg _ (by simp [extSharedTail]), hNeReg _ (by simp [extChannelTail])]; exact hInv.st_le_tail c s d
                  tail_le_cnt := fun c s d => by rw [hPut, hNeReg _ (by simp [extChannelTail])]; exact hInv.tail_le_cnt c s d
                  head_le_wh := fun c s d w => by
                    rw [hPut, hNeReg _ (by simp [extWarpRetired]), hNeReg _ (by simp [extChannelHead]), hNeReg _ (by simp [extWarpHead])]
                    exact hInv.head_le_wh c s d w
                  sender := fun c s d => by
                    by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
                    · rcases hEq with ⟨rfl, rfl, rfl⟩
                      have hSlotValNew : ∀ (t : Fin G.T) (h : Fin G.hidden),
                          G.chTokenStart c ≤ t.val → t.val < G.chTokenEnd c → d ∈ G.R.dest s t →
                          readNatCell (u.mem.cell (extChannelHead c.val s.val d.val)) ≤ G.chPos c s d t.val →
                          G.chPos c s d t.val < (if h.val ≤ h0 then k0 + 1 else k0) →
                          (u.mem.putCell pSlot (MemCell.real val)).cell
                            (extChannelSlot G.cap G.hidden c.val s.val d.val (G.chPos c s d t.val % G.cap) h.val) =
                            MemCell.real (back s d (t, h)) := by
                        intro t h hLo hHi hRt hM hW'
                        by_cases hSame : G.chPos c s d t.val = k0 ∧ h.val = h0
                        · rcases hSame with ⟨hpk, hhh⟩
                          have hAddrEq : extChannelSlot G.cap G.hidden c.val s.val d.val (G.chPos c s d t.val % G.cap) h.val = pSlot := by
                            simp [pSlot, hpk, hhh]
                          rw [hAddrEq, DistState.cell_putCell, hValEq]
                          have hRLt := hRL c s d t h hLo hHi hRt
                          rw [hpk, hhh] at hRLt
                          rw [hRLt, readRealCellOpt_some_real]
                        · have hAddrNe : extChannelSlot G.cap G.hidden c.val s.val d.val (G.chPos c s d t.val % G.cap) h.val ≠ pSlot := by
                            intro hEqA
                            obtain ⟨-, -, -, hMod, hHeq⟩ := extChannelSlot_inj h.isLt hh0 hEqA
                            have hPosLt : G.chPos c s d t.val < k0 := by
                              by_cases hle : h.val ≤ h0
                              · simp only [hle, ↓reduceIte] at hW'
                                have : G.chPos c s d t.val ≠ k0 := fun hEqP => hSame ⟨hEqP, hHeq⟩
                                omega
                              · simp only [hle, ↓reduceIte] at hW'; exact hW'
                            exact genSlot_ne_mod G.cap_pos hPosLt (by omega) hMod
                          rw [DistState.cell_putCell_ne _ hAddrNe]
                          have hOldW : G.chPos c s d t.val < genSenderPhaseWritten G c s d h.val (some (.storeSlot b k0 h0 val)) := by
                            dsimp [genSenderPhaseWritten]
                            by_cases hlt : h.val < h0
                            · simp only [hlt, ↓reduceIte]; simp only [show h.val ≤ h0 by omega, ↓reduceIte] at hW'; exact hW'
                            · simp only [hlt, ↓reduceIte]
                              by_cases hEqh : h.val = h0
                              · simp only [show h.val ≤ h0 by omega, ↓reduceIte] at hW'
                                have : G.chPos c s d t.val ≠ k0 := fun hEqP => hSame ⟨hEqP, hEqh⟩
                                omega
                              · simp only [show ¬ (h.val ≤ h0) by omega, ↓reduceIte] at hW'; exact hW'
                          exact hValS t h hLo hHi hRt hM hOldW
                      have hTailU : (u.mem.putCell pSlot (MemCell.real val)).cell (extChannelTail c.val s.val d.val) =
                          u.mem.cell (extChannelTail c.val s.val d.val) := hNeReg _ (by simp [extChannelTail])
                      have hHeadU : (u.mem.putCell pSlot (MemCell.real val)).cell (extChannelHead c.val s.val d.val) =
                          u.mem.cell (extChannelHead c.val s.val d.val) := hNeReg _ (by simp [extChannelHead])
                      by_cases hh1 : h0 + 1 < G.hidden
                      · refine ⟨some (.loadSrc b k0 (h0 + 1)), Or.inl (by simp [hh1]), ?_, hk1, hk2, hh1, by rwa [hPut, hTailU], by rwa [hPut, hHeadU]⟩
                        intro t h hLo hHi hRt hM hW'
                        rw [hPut, hHeadU] at hM; rw [hPut]
                        exact hSlotValNew t h hLo hHi hRt hM (by dsimp [genSenderPhaseWritten] at hW'; split_ifs at hW' ⊢ <;> omega)
                      · by_cases hk' : k0 + 1 < G.chChunkEnd c s d b
                        · refine ⟨some (.loadSrc b (k0 + 1) 0), Or.inl (by simp [hh1, hk']), ?_, by omega, hk', G.hHidden, by rwa [hPut, hTailU], by rwa [hPut, hHeadU]⟩
                          intro t h hLo hHi hRt hM hW'
                          rw [hPut, hHeadU] at hM; rw [hPut]
                          exact hSlotValNew t h hLo hHi hRt hM (by dsimp [genSenderPhaseWritten] at hW'; have := h.isLt; split_ifs at hW' ⊢ <;> omega)
                        · refine ⟨some (.pubTail b), Or.inl (by simp [hh1, hk']), ?_, ?_, by rwa [hPut, hTailU], by rwa [hPut, hHeadU]⟩
                          · intro t h hLo hHi hRt hM hW'
                            rw [hPut, hHeadU] at hM; rw [hPut]
                            exact hSlotValNew t h hLo hHi hRt hM (by dsimp [genSenderPhaseWritten] at hW'; have := h.isLt; split_ifs <;> omega)
                          · have := G.chChunkEnd_le_count c s d b; omega
                    · have hne : extSenderAgent c.val s.val d.val ≠ extSenderAgent c0.val s0.val d0.val := fun h =>
                        hEq (by obtain ⟨h1, h2, h3⟩ := extSenderAgent_inj h; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                      refine genSenderPCInv_frame (hInv.sender c s d) (Function.update_of_ne hne _ _)
                        (by rw [hPut]; exact hNeReg _ (by simp [extChannelTail]))
                        (by rw [hPut, hNeReg _ (by simp [extChannelHead])]) (fun sl h hh => ?_)
                      rw [hPut]
                      refine DistState.cell_putCell_ne _ (fun hA => ?_) _
                      obtain ⟨h1, h2, h3, -, -⟩ := extChannelSlot_inj hh hh0 hA
                      exact hEq ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩
                  coord := fun c s d =>
                    genCoordPCInv_frame (hInv.coord c s d)
                      (by dsimp only; rw [Function.update_of_ne (extSenderAgent_ne_coord c0.val s0.val d0.val c.val s.val d.val).symm])
                      (by rw [hPut]; exact hNeReg _ (by simp [extChannelHead]))
                      (by rw [hPut]; exact hNeReg _ (by simp [extSharedTail]))
                      (by rw [hPut, hNeReg _ (by simp [extChannelTail])])
                      (fun w h => by rwa [hPut, hNeReg _ (by simp [extWarpRetired])])
                      (fun w h => by
                        rw [hPut, hNeReg _ (by simp [extWarpRetired])] at h
                        rw [hPut, hNeReg _ (by simp [extWarpHead])]; exact ⟨h, le_refl _⟩)
                  red := fun c s w =>
                    genRedPCInv_frame (hInv.red c s w)
                      (Function.update_of_ne (extSenderAgent_ne_red _ _ _ _ _ _).symm _ _)
                      (by rw [hPut]; exact hNeReg _ (by simp [extWarpRetired]))
                      (fun d' => by rw [hPut]; exact hNeReg _ (by simp [extWarpHead]))
                      (fun _ _ _ _ _ => by rw [hPut]; exact hNeReg _ (by simp [extRecvOut]))
                      (fun d' => by rw [hPut, hNeReg _ (by simp [extSharedTail])]) }
        | pubTail b =>
          simp only [genSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
          obtain ⟨rfl, rfl, rfl⟩ := hW
          cases hevs with
          | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
            cases hrest; cases hfire with
            | store =>
              rcases hBodyS with ⟨hBlt, hTailOld, hBd⟩
              let pTail := extChannelTail c0.val s0.val d0.val
              let newTail := G.chChunkEnd c0 s0 d0 b
              have hPut : (GenLW G hr cp wrp).cells.put u.mem pTail (.of .nat newTail) =
                  u.mem.putCell pTail (.of .nat newTail) := rfl
              have hNeReg : ∀ q : Addr, q.region ≠ "channel_tail_idx" →
                  (u.mem.putCell pTail (.of .nat newTail)).cell q = u.mem.cell q :=
                fun q hne => putCell_ne_region u.mem _ hne
              have hTailMono : readNatCell (u.mem.cell pTail) ≤ newTail := by
                have hLe1 : b * G.chunk ≤ (b + 1) * G.chunk := by rw [Nat.add_mul, Nat.one_mul]; omega
                dsimp only [pTail, newTail, GeneralCombineParams.chChunkEnd]; omega
              refine
                { pending_nil := hInv.pending_nil
                  other_none := hOtherNone_upd _
                  no_init := hNoInit_snoc _ _ (fun _ hc => by cases hc)
                  mem_x := fun d i h => by rw [hPut, hNeReg _ (by simp [extXAddr])]; exact hInv.mem_x d i h
                  mem_sh := fun c s t d hLo hHi => by rw [hPut, hNeReg _ (by simp [extSendHeadAddr])]; exact hInv.mem_sh c s t d hLo hHi
                  mem_tail := fun c s d => by
                    rw [hPut]
                    by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
                    · rcases hEq with ⟨rfl, rfl, rfl⟩; exact ⟨newTail, DistState.cell_putCell _ _ _⟩
                    · have hne : extChannelTail c.val s.val d.val ≠ pTail := fun hA =>
                        hEq (by obtain ⟨h1, h2, h3⟩ := extChannelTail_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                      rw [DistState.cell_putCell_ne _ hne]; exact hInv.mem_tail c s d
                  mem_head := fun c s d => by rw [hPut, hNeReg _ (by simp [extChannelHead])]; exact hInv.mem_head c s d
                  mem_st := fun c s d => by rw [hPut, hNeReg _ (by simp [extSharedTail])]; exact hInv.mem_st c s d
                  mem_wh := fun c s w d => by rw [hPut, hNeReg _ (by simp [extWarpHead])]; exact hInv.mem_wh c s w d
                  mem_wr := fun c s w => by rw [hPut, hNeReg _ (by simp [extWarpRetired])]; exact hInv.mem_wr c s w
                  st_le_tail := fun c s d => by
                    rw [hPut, hNeReg _ (by simp [extSharedTail])]
                    by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
                    · rcases hEq with ⟨rfl, rfl, rfl⟩
                      rw [DistState.cell_putCell, readNatCell_of_nat]
                      exact le_trans (hInv.st_le_tail c s d) hTailMono
                    · have hne : extChannelTail c.val s.val d.val ≠ pTail := fun hA =>
                        hEq (by obtain ⟨h1, h2, h3⟩ := extChannelTail_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                      rw [DistState.cell_putCell_ne _ hne]; exact hInv.st_le_tail c s d
                  tail_le_cnt := fun c s d => by
                    rw [hPut]
                    by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
                    · rcases hEq with ⟨rfl, rfl, rfl⟩
                      rw [DistState.cell_putCell, readNatCell_of_nat]; exact G.chChunkEnd_le_count c s d b
                    · have hne : extChannelTail c.val s.val d.val ≠ pTail := fun hA =>
                        hEq (by obtain ⟨h1, h2, h3⟩ := extChannelTail_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                      rw [DistState.cell_putCell_ne _ hne]; exact hInv.tail_le_cnt c s d
                  head_le_wh := fun c s d w => by
                    rw [hPut, hNeReg _ (by simp [extWarpRetired]), hNeReg _ (by simp [extChannelHead]), hNeReg _ (by simp [extWarpHead])]
                    exact hInv.head_le_wh c s d w
                  sender := fun c s d => by
                    by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
                    · rcases hEq with ⟨rfl, rfl, rfl⟩
                      refine ⟨some (.waitRoom (b + 1)), Or.inl (by simp), ?_, ?_⟩
                      · intro t h hLo hHi hRt hM hW'
                        rw [hPut, hNeReg _ (by simp [extChannelHead])] at hM
                        rw [hPut, hNeReg _ (by simp [extChannelSlot])]
                        exact hValS t h hLo hHi hRt hM hW'
                      · rw [hPut, DistState.cell_putCell, readNatCell_of_nat]; rfl
                    · have hne : extSenderAgent c.val s.val d.val ≠ extSenderAgent c0.val s0.val d0.val := fun h =>
                        hEq (by obtain ⟨h1, h2, h3⟩ := extSenderAgent_inj h; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                      have hneT : extChannelTail c.val s.val d.val ≠ pTail := fun hA =>
                        hEq (by obtain ⟨h1, h2, h3⟩ := extChannelTail_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                      exact genSenderPCInv_frame (hInv.sender c s d) (Function.update_of_ne hne _ _)
                        (by rw [hPut]; exact DistState.cell_putCell_ne _ hneT _)
                        (by rw [hPut, hNeReg _ (by simp [extChannelHead])])
                        (fun _ _ _ => by rw [hPut]; exact hNeReg _ (by simp [extChannelSlot]))
                  coord := fun c s d =>
                    genCoordPCInv_frame (hInv.coord c s d)
                      (by dsimp only; rw [Function.update_of_ne (extSenderAgent_ne_coord c0.val s0.val d0.val c.val s.val d.val).symm])
                      (by rw [hPut]; exact hNeReg _ (by simp [extChannelHead]))
                      (by rw [hPut]; exact hNeReg _ (by simp [extSharedTail]))
                      (by
                        rw [hPut]
                        by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
                        · rcases hEq with ⟨rfl, rfl, rfl⟩; rw [DistState.cell_putCell, readNatCell_of_nat]; exact hTailMono
                        · have hneT : extChannelTail c.val s.val d.val ≠ pTail := fun hA =>
                            hEq (by obtain ⟨h1, h2, h3⟩ := extChannelTail_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                          rw [DistState.cell_putCell_ne _ hneT])
                      (fun w h => by rwa [hPut, hNeReg _ (by simp [extWarpRetired])])
                      (fun w h => by
                        rw [hPut, hNeReg _ (by simp [extWarpRetired])] at h
                        rw [hPut, hNeReg _ (by simp [extWarpHead])]; exact ⟨h, le_refl _⟩)
                  red := fun c s w =>
                    genRedPCInv_frame (hInv.red c s w)
                      (Function.update_of_ne (extSenderAgent_ne_red _ _ _ _ _ _).symm _ _)
                      (by rw [hPut]; exact hNeReg _ (by simp [extWarpRetired]))
                      (fun d' => by rw [hPut]; exact hNeReg _ (by simp [extWarpHead]))
                      (fun _ _ _ _ _ => by rw [hPut]; exact hNeReg _ (by simp [extRecvOut]))
                      (fun d' => by rw [hPut, hNeReg _ (by simp [extSharedTail])]) }
  · -- Case 2: Coordinator `extCoordAgent c0 s0 d0` fires
    rcases hInv.coord c0 s0 d0 with ⟨oC, hpcC, hBodyC⟩
    cases oC with
    | none => rw [hpcC] at atPC; cases atPC
    | some phC =>
      rcases hpcC with hRd | ⟨hW, hGC⟩
      · rw [hRd] at atPC; cases atPC
      · rw [atPC] at hW
        cases phC with
        | done => cases hGC
        | checkRet lh w allRet =>
          simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
          obtain ⟨rfl, rfl, rfl⟩ := hW
          cases hevs with
          | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
            cases hrest; cases hfire with
            | load =>
              rcases hBodyC with ⟨hLH, hwLt, hAll⟩
              obtain ⟨rVal, hRCell⟩ := hInv.mem_wr c0 s0 ⟨w, hwLt⟩
              have hReadEq : readNatCellOpt (some (u.mem.cell (extWarpRetired c0.val s0.val w))) = rVal := by
                rw [hRCell, readNatCellOpt_some_nat]
              have hRetBin : rVal = 0 ∨ rVal = 1 := by
                obtain ⟨oRw, -, hRetw, -, -, -⟩ := hInv.red c0 s0 ⟨w, hwLt⟩
                rw [hRCell, readNatCell_of_nat] at hRetw
                cases oRw with
                | none => exact Or.inr hRetw
                | some ph => cases ph <;> [exact Or.inl hRetw; exact Or.inl hRetw; exact Or.inl hRetw; exact Or.inl hRetw; exact Or.inl hRetw; exact Or.inl hRetw; exact Or.inr hRetw]
              let allRet' := allRet && decide (rVal ≠ 0)
              have hAll' : allRet' = true → ∀ w' : Fin G.numRedWarps, w'.val < w + 1 →
                  readNatCell (u.mem.cell (extWarpRetired c0.val s0.val w'.val)) = 1 := by
                intro ha' w' hlt'
                have ha : allRet = true ∧ rVal ≠ 0 := by
                  simpa [allRet', Bool.and_eq_true, decide_eq_true_eq] using ha'
                by_cases hEqw : w'.val = w
                · rw [hEqw, hRCell, readNatCell_of_nat]; omega
                · exact hAll ha.1 w' (by omega)
              refine
                { pending_nil := hInv.pending_nil
                  other_none := hOtherNone_upd _
                  no_init := hNoInit_snoc _ _ (fun _ hc => by cases hc)
                  mem_x := hInv.mem_x
                  mem_sh := hInv.mem_sh
                  mem_tail := hInv.mem_tail
                  mem_head := hInv.mem_head
                  mem_st := hInv.mem_st
                  mem_wh := hInv.mem_wh
                  mem_wr := hInv.mem_wr
                  st_le_tail := hInv.st_le_tail
                  tail_le_cnt := hInv.tail_le_cnt
                  head_le_wh := hInv.head_le_wh
                  sender := fun c s d =>
                    genSenderPCInv_frame (hInv.sender c s d)
                      (by dsimp only; rw [Function.update_of_ne (extSenderAgent_ne_coord c.val s.val d.val c0.val s0.val d0.val)])
                      rfl (le_refl _) (fun _ _ _ => rfl)
                  coord := fun c s d => by
                    by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
                    · rcases hEq with ⟨rfl, rfl, rfl⟩
                      by_cases hw1 : w + 1 < G.numRedWarps
                      · exact ⟨some (.checkRet lh (w + 1) allRet'),
                          Or.inl (by simp [hReadEq, allRet', hw1]), hLH, hw1, hAll'⟩
                      · by_cases ha' : allRet' = true
                        · have ha'' : (allRet && decide (rVal ≠ 0)) = true := ha'
                          exact ⟨some .done, Or.inl (by dsimp only; rw [Function.update_self]; simp only [List.head?_cons, Option.join_some, hReadEq, hw1, ha'', ↓reduceIte]),
                            fun w' => hAll' ha' w' (by have := w'.isLt; omega)⟩
                        · have ha'' : (allRet && decide (rVal ≠ 0)) = false := by
                            cases h : (allRet && decide (rVal ≠ 0))
                            · rfl
                            · exfalso; exact ha' h
                          exact ⟨some (.ldTail lh), Or.inl (by dsimp only; rw [Function.update_self]; simp only [List.head?_cons, Option.join_some, hReadEq, hw1, ha'', Bool.false_eq_true, ↓reduceIte]), hLH⟩
                    · have hne : extCoordAgent c.val s.val d.val ≠ extCoordAgent c0.val s0.val d0.val := fun h =>
                        hEq (by obtain ⟨h1, h2, h3⟩ := extCoordAgent_inj h; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                      exact genCoordPCInv_frame (hInv.coord c s d) (Function.update_of_ne hne _ _)
                        rfl rfl (le_refl _) (fun _ h => h) (fun _ h => ⟨h, le_refl _⟩)
                  red := fun c s w' =>
                    genRedPCInv_frame (hInv.red c s w')
                      (by dsimp only; rw [Function.update_of_ne (extCoordAgent_ne_red c0.val s0.val d0.val c.val s.val w'.val).symm])
                      rfl (fun _ => rfl) (fun _ _ _ _ _ => rfl) (fun _ => le_refl _) }
        | ldTail lh =>
          simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
          obtain ⟨rfl, rfl, rfl⟩ := hW
          cases hevs with
          | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
            cases hrest; cases hfire with
            | load =>
              obtain ⟨tVal, hTCell⟩ := hInv.mem_tail c0 s0 d0
              have hReadEq : readNatCellOpt (some (u.mem.cell (extChannelTail c0.val s0.val d0.val))) = tVal := by
                rw [hTCell, readNatCellOpt_some_nat]
              have hTailEq : readNatCell (u.mem.cell (extChannelTail c0.val s0.val d0.val)) = tVal := by
                rw [hTCell, readNatCell_of_nat]
              refine
                { pending_nil := hInv.pending_nil
                  other_none := hOtherNone_upd _
                  no_init := hNoInit_snoc _ _ (fun _ hc => by cases hc)
                  mem_x := hInv.mem_x
                  mem_sh := hInv.mem_sh
                  mem_tail := hInv.mem_tail
                  mem_head := hInv.mem_head
                  mem_st := hInv.mem_st
                  mem_wh := hInv.mem_wh
                  mem_wr := hInv.mem_wr
                  st_le_tail := hInv.st_le_tail
                  tail_le_cnt := hInv.tail_le_cnt
                  head_le_wh := hInv.head_le_wh
                  sender := fun c s d =>
                    genSenderPCInv_frame (hInv.sender c s d)
                      (by dsimp only; rw [Function.update_of_ne (extSenderAgent_ne_coord c.val s.val d.val c0.val s0.val d0.val)])
                      rfl (le_refl _) (fun _ _ _ => rfl)
                  coord := fun c s d => by
                    by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
                    · rcases hEq with ⟨rfl, rfl, rfl⟩
                      exact ⟨some (.stSharedTail lh tVal), Or.inl (by simp [hReadEq]),
                        hBodyC, by rw [← hTailEq]; exact hInv.st_le_tail c s d, by rw [hTailEq]⟩
                    · have hne : extCoordAgent c.val s.val d.val ≠ extCoordAgent c0.val s0.val d0.val := fun h =>
                        hEq (by obtain ⟨h1, h2, h3⟩ := extCoordAgent_inj h; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                      exact genCoordPCInv_frame (hInv.coord c s d) (Function.update_of_ne hne _ _)
                        rfl rfl (le_refl _) (fun _ h => h) (fun _ h => ⟨h, le_refl _⟩)
                  red := fun c s w' =>
                    genRedPCInv_frame (hInv.red c s w')
                      (by dsimp only; rw [Function.update_of_ne (extCoordAgent_ne_red c0.val s0.val d0.val c.val s.val w'.val).symm])
                      rfl (fun _ => rfl) (fun _ _ _ _ _ => rfl) (fun _ => le_refl _) }
        | stSharedTail lh nt =>
          simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
          obtain ⟨rfl, rfl, rfl⟩ := hW
          cases hevs with
          | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
            cases hrest; cases hfire with
            | store =>
              rcases hBodyC with ⟨hLH, hSTLe, hNtLe⟩
              let pST := extSharedTail c0.val s0.val d0.val
              have hPut : (GenLW G hr cp wrp).cells.put u.mem pST (.of .nat nt) =
                  u.mem.putCell pST (.of .nat nt) := rfl
              have hNeReg : ∀ q : Addr, q.region ≠ "shared_channel_tail_idx" →
                  (u.mem.putCell pST (.of .nat nt)).cell q = u.mem.cell q :=
                fun q hne => putCell_ne_region u.mem _ hne
              refine
                { pending_nil := hInv.pending_nil
                  other_none := hOtherNone_upd _
                  no_init := hNoInit_snoc _ _ (fun _ hc => by cases hc)
                  mem_x := fun d i h => by rw [hPut, hNeReg _ (by simp [extXAddr])]; exact hInv.mem_x d i h
                  mem_sh := fun c s t d hLo hHi => by rw [hPut, hNeReg _ (by simp [extSendHeadAddr])]; exact hInv.mem_sh c s t d hLo hHi
                  mem_tail := fun c s d => by rw [hPut, hNeReg _ (by simp [extChannelTail])]; exact hInv.mem_tail c s d
                  mem_head := fun c s d => by rw [hPut, hNeReg _ (by simp [extChannelHead])]; exact hInv.mem_head c s d
                  mem_st := fun c s d => by
                    rw [hPut]
                    by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
                    · rcases hEq with ⟨rfl, rfl, rfl⟩; exact ⟨nt, DistState.cell_putCell _ _ _⟩
                    · have hne : extSharedTail c.val s.val d.val ≠ pST := fun hA =>
                        hEq (by obtain ⟨h1, h2, h3⟩ := extSharedTail_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                      rw [DistState.cell_putCell_ne _ hne]; exact hInv.mem_st c s d
                  mem_wh := fun c s w d => by rw [hPut, hNeReg _ (by simp [extWarpHead])]; exact hInv.mem_wh c s w d
                  mem_wr := fun c s w => by rw [hPut, hNeReg _ (by simp [extWarpRetired])]; exact hInv.mem_wr c s w
                  st_le_tail := fun c s d => by
                    dsimp only
                    rw [hPut, hNeReg (extChannelTail c.val s.val d.val) (by simp [extChannelTail])]
                    by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
                    · rcases hEq with ⟨rfl, rfl, rfl⟩
                      dsimp only [pST]; rw [DistState.cell_putCell, readNatCell_of_nat]; exact hNtLe
                    · have hne : extSharedTail c.val s.val d.val ≠ pST := fun hA =>
                        hEq (by obtain ⟨h1, h2, h3⟩ := extSharedTail_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                      rw [DistState.cell_putCell_ne _ hne]; exact hInv.st_le_tail c s d
                  tail_le_cnt := fun c s d => by rw [hPut, hNeReg _ (by simp [extChannelTail])]; exact hInv.tail_le_cnt c s d
                  head_le_wh := fun c s d w => by
                    rw [hPut, hNeReg _ (by simp [extWarpRetired]), hNeReg _ (by simp [extChannelHead]), hNeReg _ (by simp [extWarpHead])]
                    exact hInv.head_le_wh c s d w
                  sender := fun c s d =>
                    genSenderPCInv_frame (hInv.sender c s d)
                      (by dsimp only; rw [Function.update_of_ne (extSenderAgent_ne_coord c.val s.val d.val c0.val s0.val d0.val)])
                      (by rw [hPut]; exact hNeReg _ (by simp [extChannelTail]))
                      (by rw [hPut, hNeReg _ (by simp [extChannelHead])])
                      (fun _ _ _ => by rw [hPut]; exact hNeReg _ (by simp [extChannelSlot]))
                  coord := fun c s d => by
                    by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
                    · rcases hEq with ⟨rfl, rfl, rfl⟩
                      exact ⟨some (.scanRet lh 0 none), Or.inl (by simp),
                        by rw [hPut, hNeReg _ (by simp [extChannelHead])]; exact hLH,
                        G.hRedWarps, fun _ hlt => by omega⟩
                    · have hne : extCoordAgent c.val s.val d.val ≠ extCoordAgent c0.val s0.val d0.val := fun h =>
                        hEq (by obtain ⟨h1, h2, h3⟩ := extCoordAgent_inj h; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                      have hneST : extSharedTail c.val s.val d.val ≠ pST := fun hA =>
                        hEq (by obtain ⟨h1, h2, h3⟩ := extSharedTail_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                      exact genCoordPCInv_frame (hInv.coord c s d) (Function.update_of_ne hne _ _)
                        (by rw [hPut]; exact hNeReg _ (by simp [extChannelHead]))
                        (by rw [hPut]; exact DistState.cell_putCell_ne _ hneST _)
                        (by rw [hPut, hNeReg _ (by simp [extChannelTail])])
                        (fun w h => by rwa [hPut, hNeReg _ (by simp [extWarpRetired])])
                        (fun w h => by
                          rw [hPut, hNeReg _ (by simp [extWarpRetired])] at h
                          rw [hPut, hNeReg _ (by simp [extWarpHead])]; exact ⟨h, le_refl _⟩)
                  red := fun c s w' =>
                    genRedPCInv_frame (hInv.red c s w')
                      (by dsimp only; rw [Function.update_of_ne (extCoordAgent_ne_red c0.val s0.val d0.val c.val s.val w'.val).symm])
                      (by rw [hPut]; exact hNeReg _ (by simp [extWarpRetired]))
                      (fun d' => by rw [hPut]; exact hNeReg _ (by simp [extWarpHead]))
                      (fun _ _ _ _ _ => by rw [hPut]; exact hNeReg _ (by simp [extRecvOut]))
                      (fun d' => by
                        rw [hPut]
                        by_cases hEq : c = c0 ∧ s = s0 ∧ d' = d0
                        · rcases hEq with ⟨rfl, rfl, rfl⟩; rw [DistState.cell_putCell, readNatCell_of_nat]; exact hSTLe
                        · have hneST : extSharedTail c.val s.val d'.val ≠ pST := fun hA =>
                            hEq (by obtain ⟨h1, h2, h3⟩ := extSharedTail_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                          rw [DistState.cell_putCell_ne _ hneST]) }
        | scanRet lh w minH =>
          simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
          obtain ⟨rfl, rfl, rfl⟩ := hW
          cases hevs with
          | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
            cases hrest; cases hfire with
            | load =>
              rcases hBodyC with ⟨hLH, hwLt, hScan⟩
              obtain ⟨rVal, hRCell⟩ := hInv.mem_wr c0 s0 ⟨w, hwLt⟩
              have hReadEq : readNatCellOpt (some (u.mem.cell (extWarpRetired c0.val s0.val w))) = rVal := by
                rw [hRCell, readNatCellOpt_some_nat]
              have hRetBin : rVal = 0 ∨ rVal = 1 := by
                obtain ⟨oRw, -, hRetw, -, -, -⟩ := hInv.red c0 s0 ⟨w, hwLt⟩
                rw [hRCell, readNatCell_of_nat] at hRetw
                cases oRw with
                | none => exact Or.inr hRetw
                | some ph => cases ph <;> [exact Or.inl hRetw; exact Or.inl hRetw; exact Or.inl hRetw; exact Or.inl hRetw; exact Or.inl hRetw; exact Or.inl hRetw; exact Or.inr hRetw]
              refine
                { pending_nil := hInv.pending_nil
                  other_none := hOtherNone_upd _
                  no_init := hNoInit_snoc _ _ (fun _ hc => by cases hc)
                  mem_x := hInv.mem_x
                  mem_sh := hInv.mem_sh
                  mem_tail := hInv.mem_tail
                  mem_head := hInv.mem_head
                  mem_st := hInv.mem_st
                  mem_wh := hInv.mem_wh
                  mem_wr := hInv.mem_wr
                  st_le_tail := hInv.st_le_tail
                  tail_le_cnt := hInv.tail_le_cnt
                  head_le_wh := hInv.head_le_wh
                  sender := fun c s d =>
                    genSenderPCInv_frame (hInv.sender c s d)
                      (by dsimp only; rw [Function.update_of_ne (extSenderAgent_ne_coord c.val s.val d.val c0.val s0.val d0.val)])
                      rfl (le_refl _) (fun _ _ _ => rfl)
                  coord := fun c s d => by
                    by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
                    · rcases hEq with ⟨rfl, rfl, rfl⟩
                      by_cases hr0 : rVal = 0
                      · exact ⟨some (.scanHead lh w minH), Or.inl (by simp [hReadEq, hr0]), hLH, hwLt, hScan⟩
                      · have hr1 : rVal = 1 := by omega
                        refine genCoordAdvanceScan_inv (minH := minH) hLH ?_ hwLt
                          (by dsimp only; rw [Function.update_self]; simp only [List.head?_cons, Option.join_some, hReadEq, hr0, ↓reduceIte])
                        cases minH with
                        | none =>
                          intro w' hlt'
                          by_cases hEqw : w'.val = w
                          · rw [hEqw, hRCell, readNatCell_of_nat, hr1]
                          · exact hScan w' (by omega)
                        | some mh =>
                          intro w' hlt' h0
                          by_cases hEqw : w'.val = w
                          · rw [hEqw, hRCell, readNatCell_of_nat, hr1] at h0; omega
                          · exact hScan w' (by omega) h0
                    · have hne : extCoordAgent c.val s.val d.val ≠ extCoordAgent c0.val s0.val d0.val := fun h =>
                        hEq (by obtain ⟨h1, h2, h3⟩ := extCoordAgent_inj h; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                      exact genCoordPCInv_frame (hInv.coord c s d) (Function.update_of_ne hne _ _)
                        rfl rfl (le_refl _) (fun _ h => h) (fun _ h => ⟨h, le_refl _⟩)
                  red := fun c s w' =>
                    genRedPCInv_frame (hInv.red c s w')
                      (by dsimp only; rw [Function.update_of_ne (extCoordAgent_ne_red c0.val s0.val d0.val c.val s.val w'.val).symm])
                      rfl (fun _ => rfl) (fun _ _ _ _ _ => rfl) (fun _ => le_refl _) }
        | scanHead lh w minH =>
          simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
          obtain ⟨rfl, rfl, rfl⟩ := hW
          cases hevs with
          | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
            cases hrest; cases hfire with
            | load =>
              rcases hBodyC with ⟨hLH, hwLt, hScan⟩
              obtain ⟨hwVal, hWHCell⟩ := hInv.mem_wh c0 s0 ⟨w, hwLt⟩ d0
              have hReadEq : readNatCellOpt (some (u.mem.cell (extWarpHead c0.val s0.val w d0.val))) = hwVal := by
                rw [hWHCell, readNatCellOpt_some_nat]
              let minH' : Option Nat := match minH with | none => some hwVal | some m => some (min m hwVal)
              refine
                { pending_nil := hInv.pending_nil
                  other_none := hOtherNone_upd _
                  no_init := hNoInit_snoc _ _ (fun _ hc => by cases hc)
                  mem_x := hInv.mem_x
                  mem_sh := hInv.mem_sh
                  mem_tail := hInv.mem_tail
                  mem_head := hInv.mem_head
                  mem_st := hInv.mem_st
                  mem_wh := hInv.mem_wh
                  mem_wr := hInv.mem_wr
                  st_le_tail := hInv.st_le_tail
                  tail_le_cnt := hInv.tail_le_cnt
                  head_le_wh := hInv.head_le_wh
                  sender := fun c s d =>
                    genSenderPCInv_frame (hInv.sender c s d)
                      (by dsimp only; rw [Function.update_of_ne (extSenderAgent_ne_coord c.val s.val d.val c0.val s0.val d0.val)])
                      rfl (le_refl _) (fun _ _ _ => rfl)
                  coord := fun c s d => by
                    by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
                    · rcases hEq with ⟨rfl, rfl, rfl⟩
                      cases minH with
                      | none =>
                        refine genCoordAdvanceScan_inv (minH := some hwVal) hLH ?_ hwLt
                          (by dsimp only; rw [Function.update_self]; simp only [List.head?_cons, Option.join_some, hReadEq])
                        intro w' hlt' h0
                        by_cases hEqw : w'.val = w
                        · rw [hEqw, hWHCell, readNatCell_of_nat]
                        · have h1 := hScan w' (by omega)
                          rw [h0] at h1; omega
                      | some m =>
                        refine genCoordAdvanceScan_inv (minH := some (min m hwVal)) hLH ?_ hwLt
                          (by dsimp only; rw [Function.update_self]; simp only [List.head?_cons, Option.join_some, hReadEq])
                        intro w' hlt' h0
                        by_cases hEqw : w'.val = w
                        · rw [hEqw, hWHCell, readNatCell_of_nat]; exact Nat.min_le_right m hwVal
                        · exact le_trans (Nat.min_le_left m hwVal) (hScan w' (by omega) h0)
                    · have hne : extCoordAgent c.val s.val d.val ≠ extCoordAgent c0.val s0.val d0.val := fun h =>
                        hEq (by obtain ⟨h1, h2, h3⟩ := extCoordAgent_inj h; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                      exact genCoordPCInv_frame (hInv.coord c s d) (Function.update_of_ne hne _ _)
                        rfl rfl (le_refl _) (fun _ h => h) (fun _ h => ⟨h, le_refl _⟩)
                  red := fun c s w' =>
                    genRedPCInv_frame (hInv.red c s w')
                      (by dsimp only; rw [Function.update_of_ne (extCoordAgent_ne_red c0.val s0.val d0.val c.val s.val w'.val).symm])
                      rfl (fun _ => rfl) (fun _ _ _ _ _ => rfl) (fun _ => le_refl _) }
        | stHead nh =>
          simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
          obtain ⟨rfl, rfl, rfl⟩ := hW
          cases hevs with
          | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
            cases hrest; cases hfire with
            | store =>
              rcases hBodyC with ⟨hHeadLt, hNhLe⟩
              let pHead := extChannelHead c0.val s0.val d0.val
              have hPut : (GenLW G hr cp wrp).cells.put u.mem pHead (.of .nat nh) =
                  u.mem.putCell pHead (.of .nat nh) := rfl
              have hNeReg : ∀ q : Addr, q.region ≠ "channel_head_idx" →
                  (u.mem.putCell pHead (.of .nat nh)).cell q = u.mem.cell q :=
                fun q hne => putCell_ne_region u.mem _ hne
              refine
                { pending_nil := hInv.pending_nil
                  other_none := hOtherNone_upd _
                  no_init := hNoInit_snoc _ _ (fun _ hc => by cases hc)
                  mem_x := fun d i h => by rw [hPut, hNeReg _ (by simp [extXAddr])]; exact hInv.mem_x d i h
                  mem_sh := fun c s t d hLo hHi => by rw [hPut, hNeReg _ (by simp [extSendHeadAddr])]; exact hInv.mem_sh c s t d hLo hHi
                  mem_tail := fun c s d => by rw [hPut, hNeReg _ (by simp [extChannelTail])]; exact hInv.mem_tail c s d
                  mem_head := fun c s d => by
                    rw [hPut]
                    by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
                    · rcases hEq with ⟨rfl, rfl, rfl⟩; exact ⟨nh, DistState.cell_putCell _ _ _⟩
                    · have hne : extChannelHead c.val s.val d.val ≠ pHead := fun hA =>
                        hEq (by obtain ⟨h1, h2, h3⟩ := extChannelHead_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                      rw [DistState.cell_putCell_ne _ hne]; exact hInv.mem_head c s d
                  mem_st := fun c s d => by rw [hPut, hNeReg _ (by simp [extSharedTail])]; exact hInv.mem_st c s d
                  mem_wh := fun c s w d => by rw [hPut, hNeReg _ (by simp [extWarpHead])]; exact hInv.mem_wh c s w d
                  mem_wr := fun c s w => by rw [hPut, hNeReg _ (by simp [extWarpRetired])]; exact hInv.mem_wr c s w
                  st_le_tail := fun c s d => by rw [hPut, hNeReg _ (by simp [extSharedTail]), hNeReg _ (by simp [extChannelTail])]; exact hInv.st_le_tail c s d
                  tail_le_cnt := fun c s d => by rw [hPut, hNeReg _ (by simp [extChannelTail])]; exact hInv.tail_le_cnt c s d
                  head_le_wh := fun c s d w h0 => by
                    dsimp only at h0 ⊢
                    rw [hPut, hNeReg (extWarpRetired c.val s.val w.val) (by simp [extWarpRetired])] at h0
                    rw [hPut, hNeReg (extWarpHead c.val s.val w.val d.val) (by simp [extWarpHead])]
                    by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
                    · rcases hEq with ⟨rfl, rfl, rfl⟩
                      dsimp only [pHead]; rw [DistState.cell_putCell, readNatCell_of_nat]; exact hNhLe w h0
                    · have hne : extChannelHead c.val s.val d.val ≠ pHead := fun hA =>
                        hEq (by obtain ⟨h1, h2, h3⟩ := extChannelHead_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                      rw [DistState.cell_putCell_ne _ hne]; exact hInv.head_le_wh c s d w h0
                  sender := fun c s d =>
                    genSenderPCInv_frame (hInv.sender c s d)
                      (by dsimp only; rw [Function.update_of_ne (extSenderAgent_ne_coord c.val s.val d.val c0.val s0.val d0.val)])
                      (by rw [hPut]; exact hNeReg _ (by simp [extChannelTail]))
                      (by
                        rw [hPut]
                        by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
                        · rcases hEq with ⟨rfl, rfl, rfl⟩
                          rw [DistState.cell_putCell, readNatCell_of_nat]; exact Nat.le_of_lt hHeadLt
                        · have hne : extChannelHead c.val s.val d.val ≠ pHead := fun hA =>
                            hEq (by obtain ⟨h1, h2, h3⟩ := extChannelHead_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                          rw [DistState.cell_putCell_ne _ hne])
                      (fun _ _ _ => by rw [hPut]; exact hNeReg _ (by simp [extChannelSlot]))
                  coord := fun c s d => by
                    by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
                    · rcases hEq with ⟨rfl, rfl, rfl⟩
                      exact ⟨some (.checkRet nh 0 true), Or.inl (by simp),
                        by rw [hPut, DistState.cell_putCell, readNatCell_of_nat],
                        G.hRedWarps, fun _ _ hlt => by omega⟩
                    · have hne : extCoordAgent c.val s.val d.val ≠ extCoordAgent c0.val s0.val d0.val := fun h =>
                        hEq (by obtain ⟨h1, h2, h3⟩ := extCoordAgent_inj h; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                      have hneH : extChannelHead c.val s.val d.val ≠ pHead := fun hA =>
                        hEq (by obtain ⟨h1, h2, h3⟩ := extChannelHead_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                      exact genCoordPCInv_frame (hInv.coord c s d) (Function.update_of_ne hne _ _)
                        (by rw [hPut]; exact DistState.cell_putCell_ne _ hneH _)
                        (by rw [hPut]; exact hNeReg _ (by simp [extSharedTail]))
                        (by rw [hPut, hNeReg _ (by simp [extChannelTail])])
                        (fun w h => by rwa [hPut, hNeReg _ (by simp [extWarpRetired])])
                        (fun w h => by
                          rw [hPut, hNeReg _ (by simp [extWarpRetired])] at h
                          rw [hPut, hNeReg _ (by simp [extWarpHead])]; exact ⟨h, le_refl _⟩)
                  red := fun c s w' =>
                    genRedPCInv_frame (hInv.red c s w')
                      (by dsimp only; rw [Function.update_of_ne (extCoordAgent_ne_red c0.val s0.val d0.val c.val s.val w'.val).symm])
                      (by rw [hPut]; exact hNeReg _ (by simp [extWarpRetired]))
                      (fun d' => by rw [hPut]; exact hNeReg _ (by simp [extWarpHead]))
                      (fun _ _ _ _ _ => by rw [hPut]; exact hNeReg _ (by simp [extRecvOut]))
                      (fun d' => by rw [hPut, hNeReg _ (by simp [extSharedTail])]) }
  · -- Case 3: Reduction warp `extRedAgent c0 s0 w0` fires
    rcases hInv.red c0 s0 w0 with ⟨oR, hpcR, hRet, hOutR, hPass, hBodyR⟩
    cases oR with
    | none => rw [hpcR] at atPC; cases atPC
    | some phR =>
      rcases hpcR with hRd | ⟨hW, hGR⟩
      · rw [hRd] at atPC; cases atPC
      · rw [atPC] at hW
        cases phR with
        | done => cases hGR
        | loadSH t0 d0 acc sh =>
          simp only [genRedWaitingGuard] at hGR
          simp only [genRedNext, hGR, Next.cursor] at hW
          obtain ⟨rfl, rfl, rfl⟩ := hW
          cases hevs with
          | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
            cases hrest; cases hfire with
            | load =>
              rcases hBodyR with ⟨hLo0, hW0, hd0, hHi0, hwh, hsh, hacc⟩
              let ht0 : t0 < G.T := Nat.lt_of_lt_of_le hHi0 (G.chTokenEnd_le_T c0)
              have hSHCell := hInv.mem_sh c0 s0 ⟨t0, ht0⟩ ⟨d0, hd0⟩ hLo0 hHi0
              have hReadE : readIntCellOpt (some (u.mem.cell (extSendHeadAddr G.n s0.val t0 d0))) =
                  G.chSendHead c0 s0 ⟨t0, ht0⟩ ⟨d0, hd0⟩ := by
                rw [hSHCell, readIntCellOpt_some_int]
              let eVal := G.chSendHead c0 s0 ⟨t0, ht0⟩ ⟨d0, hd0⟩
              let sh' := Function.update sh d0 eVal
              have hsh' : ∀ d' : Fin G.n, d'.val ≤ d0 → sh' d'.val = G.chSendHead c0 s0 ⟨t0, ht0⟩ d' := by
                intro d' hle
                by_cases hEqd : d'.val = d0
                · simp only [sh', hEqd, Function.update_self, eVal]; congr 1; exact Fin.ext hEqd.symm
                · dsimp only [sh']; rw [Function.update_of_ne hEqd]; exact hsh d' (by omega)
              refine
                { pending_nil := hInv.pending_nil
                  other_none := hOtherNone_upd _
                  no_init := hNoInit_snoc _ _ (fun _ hc => by cases hc)
                  mem_x := hInv.mem_x
                  mem_sh := hInv.mem_sh
                  mem_tail := hInv.mem_tail
                  mem_head := hInv.mem_head
                  mem_st := hInv.mem_st
                  mem_wh := hInv.mem_wh
                  mem_wr := hInv.mem_wr
                  st_le_tail := hInv.st_le_tail
                  tail_le_cnt := hInv.tail_le_cnt
                  head_le_wh := hInv.head_le_wh
                  sender := fun c s d =>
                    genSenderPCInv_frame (hInv.sender c s d)
                      (Function.update_of_ne (extSenderAgent_ne_red _ _ _ _ _ _) _ _) rfl (le_refl _) (fun _ _ _ => rfl)
                  coord := fun c s d =>
                    genCoordPCInv_frame (hInv.coord c s d)
                      (by dsimp only; rw [Function.update_of_ne (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val)])
                      rfl rfl (le_refl _) (fun _ h => h) (fun _ h => ⟨h, le_refl _⟩)
                  red := fun c s w => by
                    by_cases hEq : c = c0 ∧ s = s0 ∧ w = w0
                    · rcases hEq with ⟨rfl, rfl, rfl⟩
                      by_cases he0 : 0 ≤ eVal
                      · exact ⟨some (.waitST t0 d0 acc sh' eVal), Or.inl (by simp [hReadE, eVal, sh', he0]),
                          hRet, hOutR, hPass, hLo0, hW0, hHi0, hd0, rfl, he0, hwh, hsh', hacc⟩
                      · have hNotRt : ⟨d0, hd0⟩ ∉ G.R.dest s ⟨t0, ht0⟩ := fun hRt =>
                          he0 ((G.chSendHead_nonneg c s ⟨t0, ht0⟩ ⟨d0, hd0⟩).mpr hRt)
                        refine genRedAdvancePeer_inv (acc := acc) hLo0 hW0 hHi0 hd0 hRet hOutR ?_ hwh hsh' ?_
                          (by dsimp only; rw [Function.update_self]; simp only [List.head?_cons, Option.join_some, hReadE, eVal, sh', he0, ↓reduceIte])
                        · intro d' t' hLo' hHi' hW' hRt' hP
                          rcases hP with hlt | ⟨hEqt, hLed⟩
                          · exact hPass d' t' hLo' hHi' hW' hRt' (Or.inl hlt)
                          · by_cases hEqd : d'.val = d0
                            · exfalso; apply hNotRt
                              have h1 : d' = ⟨d0, hd0⟩ := Fin.ext hEqd
                              have h2 : t' = ⟨t0, ht0⟩ := Fin.ext hEqt
                              rwa [← h1, ← h2]
                            · exact hPass d' t' hLo' hHi' hW' hRt' (Or.inr ⟨hEqt, by omega⟩)
                        · intro h
                          rw [finset_filter_lt_succ hd0 (fun d' => d' ∈ G.R.dest s ⟨t0, ht0⟩)]
                          simp only [hNotRt, ↓reduceIte, add_zero]
                          exact hacc h
                    · have hne : extRedAgent c.val s.val w.val ≠ extRedAgent c0.val s0.val w0.val := fun h =>
                        hEq (by obtain ⟨h1, h2, h3⟩ := extRedAgent_inj h; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                      exact genRedPCInv_frame (hInv.red c s w) (Function.update_of_ne hne _ _)
                        rfl (fun _ => rfl) (fun _ _ _ _ _ => rfl) (fun _ => le_refl _) }
        | waitST t0 d0 acc sh e =>
          simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
          obtain ⟨rfl, rfl, rfl⟩ := hW
          cases hevs with
          | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
            cases hrest; cases hfire with
            | wait _ _ _ _ _ old hRead hCmp =>
              rcases hBodyR with ⟨hLo0, hW0, hHi0, hd0, heEq, he0, hwh, hsh, hacc⟩
              let ht0 : t0 < G.T := Nat.lt_of_lt_of_le hHi0 (G.chTokenEnd_le_T c0)
              have hRt0 : ⟨d0, hd0⟩ ∈ G.R.dest s0 ⟨t0, ht0⟩ :=
                (G.chSendHead_nonneg c0 s0 ⟨t0, ht0⟩ ⟨d0, hd0⟩).mp (heEq ▸ he0)
              have hEToNat : e.toNat = G.chPos c0 s0 ⟨d0, hd0⟩ t0 := by
                rw [heEq]; exact G.chSendHead_toNat c0 s0 ⟨t0, ht0⟩ ⟨d0, hd0⟩ hRt0
              obtain ⟨stVal, hSTCell⟩ := hInv.mem_st c0 s0 ⟨d0, hd0⟩
              have hOld : old = stVal := by
                simp only [Machine.count?, hSTCell, MemCell.readAs_of_same, Option.some.injEq] at hRead
                exact hRead.symm
              subst hOld
              have hSTLt : G.chPos c0 s0 ⟨d0, hd0⟩ t0 < readNatCell (u.mem.cell (extSharedTail c0.val s0.val d0)) := by
                rw [hSTCell, readNatCell_of_nat]; dsimp [Cmp.holds] at hCmp; omega
              refine
                { pending_nil := hInv.pending_nil
                  other_none := hOtherNone_upd _
                  no_init := hNoInit_snoc _ _ (fun _ hc => by cases hc)
                  mem_x := hInv.mem_x
                  mem_sh := hInv.mem_sh
                  mem_tail := hInv.mem_tail
                  mem_head := hInv.mem_head
                  mem_st := hInv.mem_st
                  mem_wh := hInv.mem_wh
                  mem_wr := hInv.mem_wr
                  st_le_tail := hInv.st_le_tail
                  tail_le_cnt := hInv.tail_le_cnt
                  head_le_wh := hInv.head_le_wh
                  sender := fun c s d =>
                    genSenderPCInv_frame (hInv.sender c s d)
                      (Function.update_of_ne (extSenderAgent_ne_red _ _ _ _ _ _) _ _) rfl (le_refl _) (fun _ _ _ => rfl)
                  coord := fun c s d =>
                    genCoordPCInv_frame (hInv.coord c s d)
                      (by dsimp only; rw [Function.update_of_ne (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val)])
                      rfl rfl (le_refl _) (fun _ h => h) (fun _ h => ⟨h, le_refl _⟩)
                  red := fun c s w => by
                    by_cases hEq : c = c0 ∧ s = s0 ∧ w = w0
                    · rcases hEq with ⟨rfl, rfl, rfl⟩
                      refine ⟨some (.loadSlot t0 d0 0 acc sh e), Or.inl (by simp), hRet, hOutR, ?_,
                        hLo0, hW0, G.hHidden, hHi0, hd0, heEq, he0, hSTLt, hwh, hsh, fun h => by simp [hacc h]⟩
                      intro d' t' hLo' hHi' hW' hRt' hP
                      rcases hP with hlt | ⟨hEqt, hLed⟩
                      · exact hPass d' t' hLo' hHi' hW' hRt' (Or.inl hlt)
                      · by_cases hEqd : d'.val = d0
                        · have h1 : d' = ⟨d0, hd0⟩ := Fin.ext hEqd
                          subst h1; rw [hEqt]; exact hSTLt
                        · exact hPass d' t' hLo' hHi' hW' hRt' (Or.inr ⟨hEqt, by omega⟩)
                    · have hne : extRedAgent c.val s.val w.val ≠ extRedAgent c0.val s0.val w0.val := fun h =>
                        hEq (by obtain ⟨h1, h2, h3⟩ := extRedAgent_inj h; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                      exact genRedPCInv_frame (hInv.red c s w) (Function.update_of_ne hne _ _)
                        rfl (fun _ => rfl) (fun _ _ _ _ _ => rfl) (fun _ => le_refl _) }
        | loadSlot t0 d0 h0 acc sh e =>
          simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
          obtain ⟨rfl, rfl, rfl⟩ := hW
          cases hevs with
          | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
            cases hrest; cases hfire with
            | load =>
              rcases hBodyR with ⟨hLo0, hW0, hh0, hHi0, hd0, heEq, he0, hSTLt, hwh, hsh, hacc⟩
              let ht0 : t0 < G.T := Nat.lt_of_lt_of_le hHi0 (G.chTokenEnd_le_T c0)
              have hRt0 : ⟨d0, hd0⟩ ∈ G.R.dest s0 ⟨t0, ht0⟩ :=
                (G.chSendHead_nonneg c0 s0 ⟨t0, ht0⟩ ⟨d0, hd0⟩).mp (heEq ▸ he0)
              have hEToNat : e.toNat = G.chPos c0 s0 ⟨d0, hd0⟩ t0 := by
                rw [heEq]; exact G.chSendHead_toNat c0 s0 ⟨t0, ht0⟩ ⟨d0, hd0⟩ hRt0
              -- Derive exact slot value from `hInv.sender c0 s0 ⟨d0, hd0⟩`!
              have hHeadLePos : readNatCell (u.mem.cell (extChannelHead c0.val s0.val d0)) ≤ G.chPos c0 s0 ⟨d0, hd0⟩ t0 :=
                genRed_head_le_chPos_of_not_released (back := back) (oR := some (.loadSlot t0 d0 h0 acc sh e))
                  c0 s0 ⟨d0, hd0⟩ w0 (hInv.head_le_wh c0 s0 ⟨d0, hd0⟩ w0) hRet
                  ⟨hLo0, hW0, hh0, hHi0, hd0, heEq, he0, hSTLt, hwh, hsh, hacc⟩ hLo0 hHi0 hW0 hRt0 (le_refl t0)
              have hSlotRead : readRealCellOpt (some (u.mem.cell
                  (extChannelSlot G.cap G.hidden c0.val s0.val d0 (e.toNat % G.cap) h0))) =
                  back s0 ⟨d0, hd0⟩ (⟨t0, ht0⟩, ⟨h0, hh0⟩) := by
                rw [hEToNat]
                obtain ⟨oS, -, hValS, hBodyS⟩ := hInv.sender c0 s0 ⟨d0, hd0⟩
                have hTailLeW : readNatCell (u.mem.cell (extChannelTail c0.val s0.val d0)) ≤
                    genSenderPhaseWritten G c0 s0 ⟨d0, hd0⟩ h0 oS := by
                  cases oS with
                  | none => dsimp [genSenderPhaseWritten]; rw [hBodyS]
                  | some ph => cases ph with
                    | waitRoom b => dsimp [genSenderPhaseWritten]; rw [hBodyS]
                    | loadSrc b k1 h1 =>
                      rcases hBodyS with ⟨hk1, -, -, hT, -⟩
                      dsimp [genSenderPhaseWritten]; rw [hT]; split_ifs <;> omega
                    | storeSlot b k1 h1 _ =>
                      rcases hBodyS with ⟨hk1, -, -, hT, -⟩
                      dsimp [genSenderPhaseWritten]; rw [hT]; split_ifs <;> omega
                    | pubTail b =>
                      rcases hBodyS with ⟨-, hT, -⟩
                      dsimp [genSenderPhaseWritten, GeneralCombineParams.chChunkEnd]; rw [hT]
                      have : b * G.chunk ≤ (b + 1) * G.chunk := by rw [Nat.add_mul, Nat.one_mul]; omega
                      omega
                have hPosLtW : G.chPos c0 s0 ⟨d0, hd0⟩ t0 < genSenderPhaseWritten G c0 s0 ⟨d0, hd0⟩ h0 oS :=
                  lt_of_lt_of_le (lt_of_lt_of_le hSTLt (hInv.st_le_tail c0 s0 ⟨d0, hd0⟩)) hTailLeW
                have hCell := hValS ⟨t0, ht0⟩ ⟨h0, hh0⟩ hLo0 hHi0 hRt0 hHeadLePos hPosLtW
                rw [hCell, readRealCellOpt_some_real]
              let acc' := Function.update acc h0 (acc h0 + readRealCellOpt (some (u.mem.cell
                (extChannelSlot G.cap G.hidden c0.val s0.val d0 (e.toNat % G.cap) h0))))
              have hacc' : ∀ h : Fin G.hidden, acc' h.val =
                  (∑ d' ∈ Finset.univ.filter (fun d' : Fin G.n => d'.val < d0 ∧ d' ∈ G.R.dest s0 ⟨t0, ht0⟩),
                    back s0 d' (⟨t0, ht0⟩, h)) +
                  if h.val < h0 + 1 then back s0 ⟨d0, hd0⟩ (⟨t0, ht0⟩, h) else 0 := by
                intro h
                by_cases hEqh : h.val = h0
                · have hFinH : h = ⟨h0, hh0⟩ := Fin.ext hEqh
                  subst hFinH
                  simp only [acc', Function.update_self, hSlotRead, Nat.lt_succ_self, ↓reduceIte]
                  have := hacc ⟨h0, hh0⟩; simp only [lt_self_iff_false, ↓reduceIte, add_zero] at this
                  rw [this]
                · simp only [acc', Function.update_of_ne hEqh]
                  have := hacc h
                  have hIff : (h.val < h0 + 1) ↔ (h.val < h0) := by omega
                  simpa [hIff] using this
              refine
                { pending_nil := hInv.pending_nil
                  other_none := hOtherNone_upd _
                  no_init := hNoInit_snoc _ _ (fun _ hc => by cases hc)
                  mem_x := hInv.mem_x
                  mem_sh := hInv.mem_sh
                  mem_tail := hInv.mem_tail
                  mem_head := hInv.mem_head
                  mem_st := hInv.mem_st
                  mem_wh := hInv.mem_wh
                  mem_wr := hInv.mem_wr
                  st_le_tail := hInv.st_le_tail
                  tail_le_cnt := hInv.tail_le_cnt
                  head_le_wh := hInv.head_le_wh
                  sender := fun c s d =>
                    genSenderPCInv_frame (hInv.sender c s d)
                      (Function.update_of_ne (extSenderAgent_ne_red _ _ _ _ _ _) _ _) rfl (le_refl _) (fun _ _ _ => rfl)
                  coord := fun c s d =>
                    genCoordPCInv_frame (hInv.coord c s d)
                      (by dsimp only; rw [Function.update_of_ne (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val)])
                      rfl rfl (le_refl _) (fun _ h => h) (fun _ h => ⟨h, le_refl _⟩)
                  red := fun c s w => by
                    by_cases hEq : c = c0 ∧ s = s0 ∧ w = w0
                    · rcases hEq with ⟨rfl, rfl, rfl⟩
                      by_cases hh1 : h0 + 1 < G.hidden
                      · exact ⟨some (.loadSlot t0 d0 (h0 + 1) acc' sh e),
                          Or.inl (by simp [acc', hh1]), hRet, hOutR, hPass,
                          hLo0, hW0, hh1, hHi0, hd0, heEq, he0, hSTLt, hwh, hsh, hacc'⟩
                      · refine genRedAdvancePeer_inv (acc := acc') hLo0 hW0 hHi0 hd0 hRet hOutR hPass hwh hsh ?_
                          (by dsimp only; rw [Function.update_self]; simp only [List.head?_cons, Option.join_some, acc', hh1, ↓reduceIte])
                        intro h
                        rw [finset_filter_lt_succ hd0 (fun d' => d' ∈ G.R.dest s ⟨t0, ht0⟩)]
                        simp only [hRt0, ↓reduceIte]
                        have hlt : h.val < h0 + 1 := by have := h.isLt; omega
                        simpa [hlt] using hacc' h
                    · have hne : extRedAgent c.val s.val w.val ≠ extRedAgent c0.val s0.val w0.val := fun h =>
                        hEq (by obtain ⟨h1, h2, h3⟩ := extRedAgent_inj h; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                      exact genRedPCInv_frame (hInv.red c s w) (Function.update_of_ne hne _ _)
                        rfl (fun _ => rfl) (fun _ _ _ _ _ => rfl) (fun _ => le_refl _) }
        | storeOut t0 h0 acc sh =>
          simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
          obtain ⟨rfl, rfl, rfl⟩ := hW
          cases hevs with
          | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
            cases hrest; cases hfire with
            | store =>
              rcases hBodyR with ⟨hLo0, hW0, hh0, hHi0, hwh, hsh, hacc, hout0⟩
              let ht0 : t0 < G.T := Nat.lt_of_lt_of_le hHi0 (G.chTokenEnd_le_T c0)
              let pOut := extRecvOut G.hidden s0.val t0 h0
              have hPut : (GenLW G hr cp wrp).cells.put u.mem pOut (MemCell.real (acc h0)) =
                  u.mem.putCell pOut (MemCell.real (acc h0)) := rfl
              have hNeReg : ∀ q : Addr, q.region ≠ "recv_x" →
                  (u.mem.putCell pOut (MemCell.real (acc h0))).cell q = u.mem.cell q :=
                fun q hne => putCell_ne_region u.mem _ hne
              refine
                { pending_nil := hInv.pending_nil
                  other_none := hOtherNone_upd _
                  no_init := hNoInit_snoc _ _ (fun _ hc => by cases hc)
                  mem_x := fun d i h => by rw [hPut, hNeReg _ (by simp [extXAddr])]; exact hInv.mem_x d i h
                  mem_sh := fun c s t d hLo hHi => by rw [hPut, hNeReg _ (by simp [extSendHeadAddr])]; exact hInv.mem_sh c s t d hLo hHi
                  mem_tail := fun c s d => by rw [hPut, hNeReg _ (by simp [extChannelTail])]; exact hInv.mem_tail c s d
                  mem_head := fun c s d => by rw [hPut, hNeReg _ (by simp [extChannelHead])]; exact hInv.mem_head c s d
                  mem_st := fun c s d => by rw [hPut, hNeReg _ (by simp [extSharedTail])]; exact hInv.mem_st c s d
                  mem_wh := fun c s w d => by rw [hPut, hNeReg _ (by simp [extWarpHead])]; exact hInv.mem_wh c s w d
                  mem_wr := fun c s w => by rw [hPut, hNeReg _ (by simp [extWarpRetired])]; exact hInv.mem_wr c s w
                  st_le_tail := fun c s d => by rw [hPut, hNeReg _ (by simp [extSharedTail]), hNeReg _ (by simp [extChannelTail])]; exact hInv.st_le_tail c s d
                  tail_le_cnt := fun c s d => by rw [hPut, hNeReg _ (by simp [extChannelTail])]; exact hInv.tail_le_cnt c s d
                  head_le_wh := fun c s d w => by
                    rw [hPut, hNeReg _ (by simp [extWarpRetired]), hNeReg _ (by simp [extChannelHead]), hNeReg _ (by simp [extWarpHead])]
                    exact hInv.head_le_wh c s d w
                  sender := fun c s d =>
                    genSenderPCInv_frame (hInv.sender c s d)
                      (by dsimp only; rw [Function.update_of_ne (extSenderAgent_ne_red c.val s.val d.val c0.val s0.val w0.val)])
                      (by rw [hPut]; exact hNeReg _ (by simp [extChannelTail]))
                      (by rw [hPut, hNeReg _ (by simp [extChannelHead])])
                      (fun _ _ _ => by rw [hPut]; exact hNeReg _ (by simp [extChannelSlot]))
                  coord := fun c s d =>
                    genCoordPCInv_frame (hInv.coord c s d)
                      (by dsimp only; rw [Function.update_of_ne (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val)])
                      (by rw [hPut]; exact hNeReg _ (by simp [extChannelHead]))
                      (by rw [hPut]; exact hNeReg _ (by simp [extSharedTail]))
                      (by rw [hPut, hNeReg _ (by simp [extChannelTail])])
                      (fun w h => by rwa [hPut, hNeReg _ (by simp [extWarpRetired])])
                      (fun w h => by
                        rw [hPut, hNeReg _ (by simp [extWarpRetired])] at h
                        rw [hPut, hNeReg _ (by simp [extWarpHead])]; exact ⟨h, le_refl _⟩)
                  red := fun c s w => by
                    by_cases hEq : c = c0 ∧ s = s0 ∧ w = w0
                    · rcases hEq with ⟨rfl, rfl, rfl⟩
                      have hOutPrev : ∀ (t' : Fin G.T) (h : Fin G.hidden),
                          G.chTokenStart c ≤ t'.val → t'.val < G.chTokenEnd c →
                          (t'.val - G.chTokenStart c) % G.numRedWarps = w.val → t'.val < t0 →
                          (u.mem.putCell pOut (MemCell.real (acc h0))).cell (extRecvOut G.hidden s.val t'.val h.val) =
                            MemCell.real (∑ d' ∈ G.R.dest s t', back s d' (t', h)) := by
                        intro t' h hLo' hHi' hW' hlt'
                        have hne : extRecvOut G.hidden s.val t'.val h.val ≠ pOut := fun hA => by
                          obtain ⟨-, hEqt, -⟩ := extRecvOut_inj h.isLt hh0 hA; omega
                        rw [DistState.cell_putCell_ne _ hne]; exact hOutR t' h hLo' hHi' hW' hlt'
                      have hOutCur : ∀ h : Fin G.hidden, h.val < h0 + 1 →
                          (u.mem.putCell pOut (MemCell.real (acc h0))).cell (extRecvOut G.hidden s.val t0 h.val) =
                            MemCell.real (acc h.val) := by
                        intro h hlt
                        by_cases hEqh : h.val = h0
                        · rw [hEqh, DistState.cell_putCell]
                        · have hne : extRecvOut G.hidden s.val t0 h.val ≠ pOut := fun hA => by
                            obtain ⟨-, -, hEqh'⟩ := extRecvOut_inj h.isLt hh0 hA; exact hEqh hEqh'
                          rw [DistState.cell_putCell_ne _ hne]; exact hout0 h (by omega)
                      by_cases hh1 : h0 + 1 < G.hidden
                      · refine ⟨some (.storeOut t0 (h0 + 1) acc sh), Or.inl (by simp [hh1]),
                          by rw [hPut, hNeReg _ (by simp [extWarpRetired])]; exact hRet,
                          fun t' h hLo' hHi' hW' hCur => by rw [hPut]; exact hOutPrev t' h hLo' hHi' hW' hCur,
                          fun d' t' hLo' hHi' hW' hRt' hP => by rw [hPut, hNeReg _ (by simp [extSharedTail])]; exact hPass d' t' hLo' hHi' hW' hRt' hP,
                          hLo0, hW0, hh1, hHi0,
                          fun d' => by rw [hPut, hNeReg _ (by simp [extWarpHead])]; exact hwh d',
                          hsh, hacc, fun h hlt => by rw [hPut]; exact hOutCur h hlt⟩
                      · refine ⟨some (.storeWH t0 0 sh), Or.inl (by simp [hh1]),
                          by rw [hPut, hNeReg _ (by simp [extWarpRetired])]; exact hRet,
                          fun t' h hLo' hHi' hW' hCur => ?_,
                          fun d' t' hLo' hHi' hW' hRt' hP => by rw [hPut, hNeReg _ (by simp [extSharedTail])]; exact hPass d' t' hLo' hHi' hW' hRt' hP,
                          hLo0, hW0, Nat.lt_of_le_of_lt (Nat.zero_le _) s.isLt, hHi0, hsh,
                          fun _ hlt => by omega,
                          fun d' _ => by rw [hPut, hNeReg _ (by simp [extWarpHead])]; exact hwh d'⟩
                        rw [hPut]
                        by_cases hlt' : t'.val < t0
                        · exact hOutPrev t' h hLo' hHi' hW' hlt'
                        · dsimp [genRedCurTok] at hCur
                          have hEqt : t' = ⟨t0, ht0⟩ := Fin.ext (by dsimp only; omega)
                          subst hEqt
                          rw [hOutCur h (by have := h.isLt; omega), hacc h]
                    · have hne : extRedAgent c.val s.val w.val ≠ extRedAgent c0.val s0.val w0.val := fun h =>
                        hEq (by obtain ⟨h1, h2, h3⟩ := extRedAgent_inj h; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                      refine genRedPCInv_frame (hInv.red c s w) (Function.update_of_ne hne _ _)
                        (by rw [hPut]; exact hNeReg _ (by simp [extWarpRetired]))
                        (fun d' => by rw [hPut]; exact hNeReg _ (by simp [extWarpHead]))
                        (fun t' h hLo' hHi' hW' => ?_)
                        (fun d' => by rw [hPut, hNeReg _ (by simp [extSharedTail])])
                      rw [hPut]
                      refine DistState.cell_putCell_ne _ (fun hA => ?_) _
                      obtain ⟨hEqs, hEqt, -⟩ := extRecvOut_inj h.isLt hh0 hA
                      have hChEq : c = c0 := by
                        have h1 := G.token_channel_unique t' c hLo' hHi'
                        have h2 := G.token_channel_unique ⟨t0, ht0⟩ c0 hLo0 hHi0
                        have hFinT : t' = ⟨t0, ht0⟩ := Fin.ext hEqt
                        rw [h1, hFinT, ← h2]
                      subst hChEq
                      have hWeq : w = w0 := Fin.ext (by rw [← hW', hEqt, hW0])
                      exact hEq ⟨rfl, Fin.ext hEqs, hWeq⟩ }
        | storeWH t0 d0 sh =>
          simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
          obtain ⟨rfl, rfl, rfl⟩ := hW
          cases hevs with
          | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
            cases hrest; cases hfire with
            | store =>
              rcases hBodyR with ⟨hLo0, hW0, hd0, hHi0, hsh, hwhLt, hwhGe⟩
              let ht0 : t0 < G.T := Nat.lt_of_lt_of_le hHi0 (G.chTokenEnd_le_T c0)
              let pWH := extWarpHead c0.val s0.val w0.val d0
              let newWH := nextHead (sh d0)
              have hNewWHEq : newWH = nextHead (G.chSendHead c0 s0 ⟨t0, ht0⟩ ⟨d0, hd0⟩) := by
                dsimp [newWH]; rw [hsh ⟨d0, hd0⟩]
              have hWHMono : readNatCell (u.mem.cell pWH) ≤ newWH := by
                rw [hNewWHEq]
                exact genWarpHeadAtTok_step_mono G c0 s0 ⟨d0, hd0⟩ hLo0 hHi0 (hwhGe ⟨d0, hd0⟩ (le_refl d0))
              have hPut : (GenLW G hr cp wrp).cells.put u.mem pWH (.of .nat newWH) =
                  u.mem.putCell pWH (.of .nat newWH) := rfl
              have hNeReg : ∀ q : Addr, q.region ≠ "warp_channel_head_idx" →
                  (u.mem.putCell pWH (.of .nat newWH)).cell q = u.mem.cell q :=
                fun q hne => putCell_ne_region u.mem _ hne
              have hNewWHAt : genWarpHeadAtTok G c0 s0 ⟨d0, hd0⟩ (t0 + G.numRedWarps) newWH := by
                unfold genWarpHeadAtTok
                have hNotF : ¬ (t0 + G.numRedWarps < G.chTokenStart c0 + G.numRedWarps) := by omega
                simp only [hNotF, ↓reduceDIte, Nat.add_sub_cancel]
                exact ⟨ht0, hNewWHEq⟩
              refine
                { pending_nil := hInv.pending_nil
                  other_none := hOtherNone_upd _
                  no_init := hNoInit_snoc _ _ (fun _ hc => by cases hc)
                  mem_x := fun d i h => by rw [hPut, hNeReg _ (by simp [extXAddr])]; exact hInv.mem_x d i h
                  mem_sh := fun c s t d hLo hHi => by rw [hPut, hNeReg _ (by simp [extSendHeadAddr])]; exact hInv.mem_sh c s t d hLo hHi
                  mem_tail := fun c s d => by rw [hPut, hNeReg _ (by simp [extChannelTail])]; exact hInv.mem_tail c s d
                  mem_head := fun c s d => by rw [hPut, hNeReg _ (by simp [extChannelHead])]; exact hInv.mem_head c s d
                  mem_st := fun c s d => by rw [hPut, hNeReg _ (by simp [extSharedTail])]; exact hInv.mem_st c s d
                  mem_wh := fun c s w d => by
                    rw [hPut]
                    by_cases hEq : c = c0 ∧ s = s0 ∧ w = w0 ∧ d = ⟨d0, hd0⟩
                    · rcases hEq with ⟨rfl, rfl, rfl, rfl⟩; exact ⟨newWH, DistState.cell_putCell _ _ _⟩
                    · have hne : extWarpHead c.val s.val w.val d.val ≠ pWH := fun hA =>
                        hEq (by obtain ⟨h1, h2, h3, h4⟩ := extWarpHead_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3, Fin.ext h4⟩)
                      rw [DistState.cell_putCell_ne _ hne]; exact hInv.mem_wh c s w d
                  mem_wr := fun c s w => by rw [hPut, hNeReg _ (by simp [extWarpRetired])]; exact hInv.mem_wr c s w
                  st_le_tail := fun c s d => by rw [hPut, hNeReg _ (by simp [extSharedTail]), hNeReg _ (by simp [extChannelTail])]; exact hInv.st_le_tail c s d
                  tail_le_cnt := fun c s d => by rw [hPut, hNeReg _ (by simp [extChannelTail])]; exact hInv.tail_le_cnt c s d
                  head_le_wh := fun c s d w h0 => by
                    rw [hPut, hNeReg _ (by simp [extWarpRetired])] at h0
                    rw [hPut, hNeReg _ (by simp [extChannelHead])]
                    by_cases hEq : c = c0 ∧ s = s0 ∧ w = w0 ∧ d = ⟨d0, hd0⟩
                    · rcases hEq with ⟨rfl, rfl, rfl, rfl⟩
                      rw [DistState.cell_putCell, readNatCell_of_nat]
                      exact le_trans (hInv.head_le_wh c s ⟨d0, hd0⟩ w h0) hWHMono
                    · have hne : extWarpHead c.val s.val w.val d.val ≠ pWH := fun hA =>
                        hEq (by obtain ⟨h1, h2, h3, h4⟩ := extWarpHead_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3, Fin.ext h4⟩)
                      rw [DistState.cell_putCell_ne _ hne]; exact hInv.head_le_wh c s d w h0
                  sender := fun c s d =>
                    genSenderPCInv_frame (hInv.sender c s d)
                      (by dsimp only; rw [Function.update_of_ne (extSenderAgent_ne_red c.val s.val d.val c0.val s0.val w0.val)])
                      (by rw [hPut]; exact hNeReg _ (by simp [extChannelTail]))
                      (by rw [hPut, hNeReg _ (by simp [extChannelHead])])
                      (fun _ _ _ => by rw [hPut]; exact hNeReg _ (by simp [extChannelSlot]))
                  coord := fun c s d =>
                    genCoordPCInv_frame (hInv.coord c s d)
                      (by dsimp only; rw [Function.update_of_ne (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val)])
                      (by rw [hPut]; exact hNeReg _ (by simp [extChannelHead]))
                      (by rw [hPut]; exact hNeReg _ (by simp [extSharedTail]))
                      (by rw [hPut, hNeReg _ (by simp [extChannelTail])])
                      (fun w h => by rwa [hPut, hNeReg _ (by simp [extWarpRetired])])
                      (fun w h => by
                        rw [hPut, hNeReg _ (by simp [extWarpRetired])] at h
                        refine ⟨h, ?_⟩
                        rw [hPut]
                        by_cases hEq : c = c0 ∧ s = s0 ∧ w = w0 ∧ d = ⟨d0, hd0⟩
                        · rcases hEq with ⟨rfl, rfl, rfl, rfl⟩
                          rw [DistState.cell_putCell, readNatCell_of_nat]; exact hWHMono
                        · have hne : extWarpHead c.val s.val w.val d.val ≠ pWH := fun hA =>
                            hEq (by obtain ⟨h1, h2, h3, h4⟩ := extWarpHead_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3, Fin.ext h4⟩)
                          rw [DistState.cell_putCell_ne _ hne])
                  red := fun c s w => by
                    by_cases hEq : c = c0 ∧ s = s0 ∧ w = w0
                    · rcases hEq with ⟨rfl, rfl, rfl⟩
                      have hWHLtNew : ∀ d' : Fin G.n, d'.val < d0 + 1 →
                          genWarpHeadAtTok G c s d' (t0 + G.numRedWarps)
                            (readNatCell ((u.mem.putCell pWH (.of .nat newWH)).cell (extWarpHead c.val s.val w.val d'.val))) := by
                        intro d' hlt'
                        by_cases hEqd : d'.val = d0
                        · have hFinD : d' = ⟨d0, hd0⟩ := Fin.ext hEqd; subst hFinD
                          rw [DistState.cell_putCell, readNatCell_of_nat]; exact hNewWHAt
                        · have hne : extWarpHead c.val s.val w.val d'.val ≠ pWH := fun hA =>
                            hEqd (extWarpHead_inj hA).2.2.2
                          rw [DistState.cell_putCell_ne _ hne]; exact hwhLt d' (by omega)
                      have hWHGeNew : ∀ d' : Fin G.n, d0 + 1 ≤ d'.val →
                          genWarpHeadAtTok G c s d' t0
                            (readNatCell ((u.mem.putCell pWH (.of .nat newWH)).cell (extWarpHead c.val s.val w.val d'.val))) := by
                        intro d' hge'
                        have hne : extWarpHead c.val s.val w.val d'.val ≠ pWH := fun hA => by
                          have := (extWarpHead_inj hA).2.2.2; omega
                        rw [DistState.cell_putCell_ne _ hne]; exact hwhGe d' (by omega)
                      have hModNext : (t0 + G.numRedWarps - G.chTokenStart c) % G.numRedWarps = w.val := by
                        have : t0 + G.numRedWarps - G.chTokenStart c = (t0 - G.chTokenStart c) + G.numRedWarps := by omega
                        rw [this, Nat.add_mod_right, hW0]
                      by_cases hd1 : d0 + 1 < G.n
                      · exact ⟨some (.storeWH t0 (d0 + 1) sh), Or.inl (by simp [hd1]),
                          by rw [hPut, hNeReg _ (by simp [extWarpRetired])]; exact hRet,
                          fun t' h hLo' hHi' hW' hCur => by rw [hPut, hNeReg _ (by simp [extRecvOut])]; exact hOutR t' h hLo' hHi' hW' hCur,
                          fun d' t' hLo' hHi' hW' hRt' hP => by rw [hPut, hNeReg _ (by simp [extSharedTail])]; exact hPass d' t' hLo' hHi' hW' hRt' hP,
                          hLo0, hW0, hd1, hHi0, hsh,
                          fun d' hlt' => by rw [hPut]; exact hWHLtNew d' hlt',
                          fun d' hge' => by rw [hPut]; exact hWHGeNew d' hge'⟩
                      · have hEqN : d0 + 1 = G.n := by omega
                        have hSameWarpLe : ∀ t' : Nat, G.chTokenStart c ≤ t' →
                            (t' - G.chTokenStart c) % G.numRedWarps = w.val → t' < t0 + G.numRedWarps → t' ≤ t0 := by
                          intro t' hLo' hW' hlt'
                          by_contra hgt
                          have h1 := Nat.div_add_mod (t' - G.chTokenStart c) G.numRedWarps
                          have h2 := Nat.div_add_mod (t0 - G.chTokenStart c) G.numRedWarps
                          have hQ : (t0 - G.chTokenStart c) / G.numRedWarps < (t' - G.chTokenStart c) / G.numRedWarps := by
                            by_contra hle; have := Nat.mul_le_mul_left G.numRedWarps (by omega : (t' - G.chTokenStart c) / G.numRedWarps ≤ (t0 - G.chTokenStart c) / G.numRedWarps); omega
                          have hM := Nat.mul_le_mul_left G.numRedWarps hQ
                          rw [Nat.mul_succ] at hM; omega
                        by_cases ht1 : t0 + G.numRedWarps < G.chTokenEnd c
                        · refine ⟨some (.loadSH (t0 + G.numRedWarps) 0 (fun _ => 0) (fun _ => 0)),
                            Or.inl (by simp [hd1, ht1]),
                            by rw [hPut, hNeReg _ (by simp [extWarpRetired])]; exact hRet,
                            fun t' h hLo' hHi' hW' hCur => ?_,
                            fun d' t' hLo' hHi' hW' hRt' hP => ?_,
                            by omega, hModNext, Nat.lt_of_le_of_lt (Nat.zero_le _) s.isLt, ht1,
                            fun d' => by rw [hPut]; exact hWHLtNew d' (by have := d'.isLt; omega),
                            fun _ hlt => by omega, fun h => by simp⟩
                          · rw [hPut, hNeReg _ (by simp [extRecvOut])]
                            have hle := hSameWarpLe t'.val hLo' hW' hCur
                            exact hOutR t' h hLo' hHi' hW' (by dsimp [genRedCurTok]; omega)
                          · rw [hPut, hNeReg _ (by simp [extSharedTail])]
                            rcases hP with hlt | ⟨_, hlt⟩
                            · exact hPass d' t' hLo' hHi' hW' hRt' (hSameWarpLe t'.val hLo' hW' hlt)
                            · omega
                        · refine ⟨some .retire, Or.inl (by simp [hd1, ht1]),
                            by rw [hPut, hNeReg _ (by simp [extWarpRetired])]; exact hRet,
                            fun t' h hLo' hHi' hW' _ => ?_,
                            fun d' t' hLo' hHi' hW' hRt' _ => ?_,
                            t0 + G.numRedWarps, by omega, by omega, by omega, hModNext,
                            fun d' => by rw [hPut]; exact hWHLtNew d' (by have := d'.isLt; omega)⟩
                          · rw [hPut, hNeReg _ (by simp [extRecvOut])]
                            have hle := hSameWarpLe t'.val hLo' hW' (by omega)
                            exact hOutR t' h hLo' hHi' hW' (by dsimp [genRedCurTok]; omega)
                          · rw [hPut, hNeReg _ (by simp [extSharedTail])]
                            exact hPass d' t' hLo' hHi' hW' hRt' (hSameWarpLe t'.val hLo' hW' (by omega))
                    · have hne : extRedAgent c.val s.val w.val ≠ extRedAgent c0.val s0.val w0.val := fun h =>
                        hEq (by obtain ⟨h1, h2, h3⟩ := extRedAgent_inj h; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                      refine genRedPCInv_frame (hInv.red c s w) (Function.update_of_ne hne _ _)
                        (by rw [hPut]; exact hNeReg _ (by simp [extWarpRetired]))
                        (fun d' => by
                          rw [hPut]
                          refine DistState.cell_putCell_ne _ (fun hA => ?_) _
                          obtain ⟨h1, h2, h3, -⟩ := extWarpHead_inj hA
                          exact hEq ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                        (fun _ _ _ _ _ => by rw [hPut]; exact hNeReg _ (by simp [extRecvOut]))
                        (fun d' => by rw [hPut, hNeReg _ (by simp [extSharedTail])]) }
        | retire =>
          simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
          obtain ⟨rfl, rfl, rfl⟩ := hW
          cases hevs with
          | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
            cases hrest; cases hfire with
            | store =>
              let pWR := extWarpRetired c0.val s0.val w0.val
              have hPut : (GenLW G hr cp wrp).cells.put u.mem pWR (.of .nat 1) =
                  u.mem.putCell pWR (.of .nat 1) := rfl
              have hNeReg : ∀ q : Addr, q.region ≠ "warp_retired" →
                  (u.mem.putCell pWR (.of .nat 1)).cell q = u.mem.cell q :=
                fun q hne => putCell_ne_region u.mem _ hne
              refine
                { pending_nil := hInv.pending_nil
                  other_none := hOtherNone_upd _
                  no_init := hNoInit_snoc _ _ (fun _ hc => by cases hc)
                  mem_x := fun d i h => by rw [hPut, hNeReg _ (by simp [extXAddr])]; exact hInv.mem_x d i h
                  mem_sh := fun c s t d hLo hHi => by rw [hPut, hNeReg _ (by simp [extSendHeadAddr])]; exact hInv.mem_sh c s t d hLo hHi
                  mem_tail := fun c s d => by rw [hPut, hNeReg _ (by simp [extChannelTail])]; exact hInv.mem_tail c s d
                  mem_head := fun c s d => by rw [hPut, hNeReg _ (by simp [extChannelHead])]; exact hInv.mem_head c s d
                  mem_st := fun c s d => by rw [hPut, hNeReg _ (by simp [extSharedTail])]; exact hInv.mem_st c s d
                  mem_wh := fun c s w d => by rw [hPut, hNeReg _ (by simp [extWarpHead])]; exact hInv.mem_wh c s w d
                  mem_wr := fun c s w => by
                    rw [hPut]
                    by_cases hEq : c = c0 ∧ s = s0 ∧ w = w0
                    · rcases hEq with ⟨rfl, rfl, rfl⟩; exact ⟨1, DistState.cell_putCell _ _ _⟩
                    · have hne : extWarpRetired c.val s.val w.val ≠ pWR := fun hA =>
                        hEq (by obtain ⟨h1, h2, h3⟩ := extWarpRetired_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                      rw [DistState.cell_putCell_ne _ hne]; exact hInv.mem_wr c s w
                  st_le_tail := fun c s d => by rw [hPut, hNeReg _ (by simp [extSharedTail]), hNeReg _ (by simp [extChannelTail])]; exact hInv.st_le_tail c s d
                  tail_le_cnt := fun c s d => by rw [hPut, hNeReg _ (by simp [extChannelTail])]; exact hInv.tail_le_cnt c s d
                  head_le_wh := fun c s d w h0 => by
                    rw [hPut, hNeReg _ (by simp [extChannelHead]), hNeReg _ (by simp [extWarpHead])]
                    rw [hPut] at h0
                    by_cases hEq : c = c0 ∧ s = s0 ∧ w = w0
                    · rcases hEq with ⟨rfl, rfl, rfl⟩
                      rw [DistState.cell_putCell, readNatCell_of_nat] at h0; omega
                    · have hne : extWarpRetired c.val s.val w.val ≠ pWR := fun hA =>
                        hEq (by obtain ⟨h1, h2, h3⟩ := extWarpRetired_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                      rw [DistState.cell_putCell_ne _ hne] at h0
                      exact hInv.head_le_wh c s d w h0
                  sender := fun c s d =>
                    genSenderPCInv_frame (hInv.sender c s d)
                      (by dsimp only; rw [Function.update_of_ne (extSenderAgent_ne_red c.val s.val d.val c0.val s0.val w0.val)])
                      (by rw [hPut]; exact hNeReg _ (by simp [extChannelTail]))
                      (by rw [hPut, hNeReg _ (by simp [extChannelHead])])
                      (fun _ _ _ => by rw [hPut]; exact hNeReg _ (by simp [extChannelSlot]))
                  coord := fun c s d =>
                    genCoordPCInv_frame (hInv.coord c s d)
                      (by dsimp only; rw [Function.update_of_ne (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val)])
                      (by rw [hPut]; exact hNeReg _ (by simp [extChannelHead]))
                      (by rw [hPut]; exact hNeReg _ (by simp [extSharedTail]))
                      (by rw [hPut, hNeReg _ (by simp [extChannelTail])])
                      (fun w h => by
                        rw [hPut]
                        by_cases hEq : c = c0 ∧ s = s0 ∧ w = w0
                        · rcases hEq with ⟨rfl, rfl, rfl⟩; rw [DistState.cell_putCell, readNatCell_of_nat]
                        · have hne : extWarpRetired c.val s.val w.val ≠ pWR := fun hA =>
                            hEq (by obtain ⟨h1, h2, h3⟩ := extWarpRetired_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                          rw [DistState.cell_putCell_ne _ hne]; exact h)
                      (fun w h => by
                        rw [hPut] at h
                        by_cases hEq : c = c0 ∧ s = s0 ∧ w = w0
                        · rcases hEq with ⟨rfl, rfl, rfl⟩
                          rw [DistState.cell_putCell, readNatCell_of_nat] at h; omega
                        · have hne : extWarpRetired c.val s.val w.val ≠ pWR := fun hA =>
                            hEq (by obtain ⟨h1, h2, h3⟩ := extWarpRetired_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                          rw [DistState.cell_putCell_ne _ hne] at h
                          rw [hPut, hNeReg _ (by simp [extWarpHead])]; exact ⟨h, le_refl _⟩)
                  red := fun c s w => by
                    by_cases hEq : c = c0 ∧ s = s0 ∧ w = w0
                    · rcases hEq with ⟨rfl, rfl, rfl⟩
                      exact ⟨some .done, Or.inl (by simp),
                        by rw [hPut, DistState.cell_putCell, readNatCell_of_nat],
                        fun t' h hLo' hHi' hW' hCur => by rw [hPut, hNeReg _ (by simp [extRecvOut])]; exact hOutR t' h hLo' hHi' hW' hCur,
                        fun d' t' hLo' hHi' hW' hRt' hP => by rw [hPut, hNeReg _ (by simp [extSharedTail])]; exact hPass d' t' hLo' hHi' hW' hRt' hP,
                        trivial⟩
                    · have hne : extRedAgent c.val s.val w.val ≠ extRedAgent c0.val s0.val w0.val := fun h =>
                        hEq (by obtain ⟨h1, h2, h3⟩ := extRedAgent_inj h; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                      have hneWR : extWarpRetired c.val s.val w.val ≠ pWR := fun hA =>
                        hEq (by obtain ⟨h1, h2, h3⟩ := extWarpRetired_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                      exact genRedPCInv_frame (hInv.red c s w) (Function.update_of_ne hne _ _)
                        (by rw [hPut]; exact DistState.cell_putCell_ne _ hneWR _)
                        (fun d' => by rw [hPut]; exact hNeReg _ (by simp [extWarpHead]))
                        (fun _ _ _ _ _ => by rw [hPut]; exact hNeReg _ (by simp [extRecvOut]))
                        (fun d' => by rw [hPut, hNeReg _ (by simp [extSharedTail])]) }

private theorem genExecInv_step {G : GeneralCombineParams}
    {back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)} {hr cp wrp : Bool}
    {σ₀ : DistState} {u v : Config GenCombinePC} {ch : Choice}
    (hRL : GenRowLayoutS4 G back σ₀)
    (hInv : GenExecInv G back hr cp wrp σ₀ u)
    (hst : step (GenLW G hr cp wrp) u ch v) :
    GenExecInv G back hr cp wrp σ₀ v := by
  cases hst with
  | @segment a pc seg mem atPC hseg _ _ hrun =>
    exact genExecInv_step_segment hInv atPC hseg hrun
  | @fire a em t k final vals atPC _ hevs =>
    exact genExecInv_step_fire hRL hInv atPC hevs
  | @deliver pre post o _ _ hEq =>
    rw [hInv.pending_nil] at hEq; cases pre <;> cases hEq

private theorem genExecInv_run {G : GeneralCombineParams}
    {back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)} {hr cp wrp : Bool}
    {σ₀ : DistState} (hAN : GenAfterNotifyS4 G σ₀) (hRL : GenRowLayoutS4 G back σ₀)
    (hST : GenStartS4 G σ₀) {sched : Schedule} {f : Config GenCombinePC}
    (hRun : Run (GenLW G hr cp wrp) ((GenLW G hr cp wrp).initial σ₀) sched f) :
    GenExecInv G back hr cp wrp σ₀ f := by
  suffices ∀ {u w : Config GenCombinePC} {sc : Schedule},
      GenExecInv G back hr cp wrp σ₀ u → Run (GenLW G hr cp wrp) u sc w →
      GenExecInv G back hr cp wrp σ₀ w from
    this (genExecInv_initial G back hr cp wrp σ₀ hAN hST) hRun
  intro u w sc hI hR
  induction hR with
  | nil => exact hI
  | cons hst _ ih => exact ih (genExecInv_step hRL hI hst)

/-! ### `NoFault` and `complete_post` (under `hChunkLeCap : chunk ≤ cap` ONLY!) -/

private theorem genExecInv_noFault {G : GeneralCombineParams}
    {back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)} {hr cp wrp : Bool}
    {σ₀ : DistState} {cfg : Config GenCombinePC}
    (hInv : GenExecInv G back hr cp wrp σ₀ cfg) :
    ¬ Fault (GenLW G hr cp wrp) cfg := by
  let L := GenLW G hr cp wrp
  rintro (⟨a, cur, hpc, hNoStep, hNoBlk⟩ | ⟨o, ho, _⟩)
  · have hStartSome : (generalCombineStart G a).isSome = true := by
      cases hs : generalCombineStart G a with
      | none => have := hInv.other_none a hs; rw [this] at hpc; cases hpc
      | some _ => rfl
    cases cur with
    | ready pc =>
      apply hNoStep
      refine ⟨_, step.segment hpc rfl rfl (fun _ hp => by
        simp [GenLW, generalCombineS4LaunchWith, generalCombineProgram, Protocol.idleSegment] at hp) rfl⟩
    | waiting em t k =>
      have hNotInf : ∀ p, ¬ InFlight cfg.trace p := fun p => no_inFlight_of_no_init hInv.no_init p
      have hPend := hInv.pending_nil
      have hFireStep : ∀ (mem' : DistState) (v : Option MemCell),
          em.actor = a → t = [] →
          em.event.AccessibleBy L.symm a →
          Fire L cfg.toMachine em mem' cfg.pending v →
          False := by
        intro mem' v hact ht hacc hfire
        subst ht
        apply hNoStep
        exact ⟨_, step.fire hpc (fun _ hx => by simp at hx; subst hx; rw [hact]; exact gen_agent_within_refl a)
          (FireGroup.cons (by rw [hact]; exact hacc)
            (fun _ p _ _ => hNotInf p) (by simp [PendingFence, hPend]) hfire (.nil _))⟩
      have hWaitOrBlk : ∀ (p : Addr) (bound : Nat) (m : Mode) (v : Nat),
          em = ⟨a, .wait (.word p) .ge bound m, .noValue⟩ → t = [] →
          AccessibleAt L.symm a p →
          cfg.mem.cell p = .of .nat v →
          False := by
        intro p bound m v hem ht hacc hcell
        subst hem; subst ht
        have hAccEv : (Event.wait (.word p) .ge bound m).AccessibleBy L.symm a := by
          intro _ q _ hq; simp [Event.accesses] at hq; rw [hq.2.1]; exact hacc
        have hRead : cfg.toMachine.count? L.initialCount (.word p) = some v := by
          simp [Machine.count?, hcell, MemCell.readAs_of_same]
        by_cases hge : bound ≤ v
        · exact hFireStep cfg.mem (some (.of .nat v)) rfl rfl hAccEv
            (Fire.wait a (.word p) .ge bound m v hRead hge)
        · apply hNoBlk
          refine ⟨fun x hx => by simp at hx; subst hx; exact gen_agent_within_refl a,
            [], _, [], cfg.toMachine, [], rfl, .nil _, hAccEv, fun _ q _ _ => hNotInf q,
            Or.inr ⟨.word p, .ge, bound, m, v, rfl, rfl, hRead, hge⟩⟩
      rcases gen_start_isSome_cases G hStartSome with ⟨c, s, d, rfl⟩ | ⟨c, s, d, rfl⟩ | ⟨c, s, w, rfl⟩
      · rcases hInv.sender c s d with ⟨oS, hpcS, -, -⟩
        cases oS with
        | none => rw [hpcS] at hpc; cases hpc
        | some phS =>
          rcases hpcS with hRd | ⟨hW, hG⟩
          · rw [hRd] at hpc; cases hpc
          · rw [hpc] at hW
            cases phS with
            | waitRoom b =>
              simp only [genSenderWaitingGuard] at hG
              simp only [genSenderNext, hG, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              obtain ⟨rfl, rfl, _⟩ := hW
              obtain ⟨v, hv⟩ := hInv.mem_head c s d
              exact hWaitOrBlk _ _ _ v rfl rfl (accessible_global_symm _ _ _ _) hv
            | loadSrc b k0 h0 =>
              simp only [genSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              obtain ⟨rfl, rfl, _⟩ := hW
              exact hFireStep cfg.mem (some (cfg.mem.cell _)) rfl rfl
                (fun _ q _ hq => by simp [Event.accesses] at hq; rw [hq.2.1]; exact accessible_global_symm _ _ _ _)
                (Fire.load _ _ _)
            | storeSlot b k0 h0 val =>
              simp only [genSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              obtain ⟨rfl, rfl, _⟩ := hW
              exact hFireStep _ none rfl rfl
                (fun _ q _ hq => by simp [Event.accesses] at hq; rw [hq.2.1]; exact accessible_global_symm _ _ _ _)
                (Fire.store _ _ _ _)
            | pubTail b =>
              simp only [genSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              obtain ⟨rfl, rfl, _⟩ := hW
              exact hFireStep _ none rfl rfl
                (fun _ q _ hq => by simp [Event.accesses] at hq; rw [hq.2.1]; exact accessible_global_symm _ _ _ _)
                (Fire.store _ _ _ _)
      · rcases hInv.coord c s d with ⟨oC, hpcC, -⟩
        cases oC with
        | none => rw [hpcC] at hpc; cases hpc
        | some phC =>
          rcases hpcC with hRd | ⟨hW, hG⟩
          · rw [hRd] at hpc; cases hpc
          · rw [hpc] at hW
            cases phC with
            | done => cases hG
            | checkRet _ _ _ | scanRet _ _ _ | scanHead _ _ _ =>
              simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              obtain ⟨rfl, rfl, _⟩ := hW
              exact hFireStep cfg.mem (some (cfg.mem.cell _)) rfl rfl
                (fun _ q _ hq => by simp [Event.accesses] at hq; rw [hq.2.1]; exact accessible_shared_same_cta rfl _ _)
                (Fire.load _ _ _)
            | ldTail _ =>
              simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              obtain ⟨rfl, rfl, _⟩ := hW
              exact hFireStep cfg.mem (some (cfg.mem.cell _)) rfl rfl
                (fun _ q _ hq => by simp [Event.accesses] at hq; rw [hq.2.1]; exact accessible_global_symm _ _ _ _)
                (Fire.load _ _ _)
            | stSharedTail _ _ =>
              simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              obtain ⟨rfl, rfl, _⟩ := hW
              exact hFireStep _ none rfl rfl
                (fun _ q _ hq => by simp [Event.accesses] at hq; rw [hq.2.1]; exact accessible_shared_same_cta rfl _ _)
                (Fire.store _ _ _ _)
            | stHead _ =>
              simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              obtain ⟨rfl, rfl, _⟩ := hW
              exact hFireStep _ none rfl rfl
                (fun _ q _ hq => by simp [Event.accesses] at hq; rw [hq.2.1]; exact accessible_global_symm _ _ _ _)
                (Fire.store _ _ _ _)
      · rcases hInv.red c s w with ⟨oR, hpcR, -, -, -, -⟩
        cases oR with
        | none => rw [hpcR] at hpc; cases hpc
        | some phR =>
          rcases hpcR with hRd | ⟨hW, hG⟩
          · rw [hRd] at hpc; cases hpc
          · rw [hpc] at hW
            cases phR with
            | done => cases hG
            | loadSH _ _ _ _ =>
              simp only [genRedWaitingGuard] at hG
              simp only [genRedNext, hG, Next.cursor] at hW
              obtain ⟨rfl, rfl, _⟩ := hW
              exact hFireStep cfg.mem (some (cfg.mem.cell _)) rfl rfl
                (fun _ q _ hq => by simp [Event.accesses] at hq; rw [hq.2.1]; exact accessible_global_symm _ _ _ _)
                (Fire.load _ _ _)
            | waitST _ d0 _ _ _ =>
              simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              obtain ⟨rfl, rfl, _⟩ := hW
              -- `d0 < G.n` from `hInv.red`!
              rcases hInv.red c s w with ⟨oR', hpcR', -, -, -, hBody'⟩
              have hd0 : d0 < G.n := by
                cases oR' with
                | none => rw [hpcR'] at hpc; cases hpc
                | some ph' =>
                  rcases hpcR' with hRd' | ⟨hW', hG'⟩
                  · rw [hRd'] at hpc; cases hpc
                  · rw [hpc] at hW'
                    cases ph' with
                    | loadSH _ _ _ _ => simp [genRedWaitingGuard] at hG'; simp [genRedNext, hG', Next.cursor] at hW'
                    | done => cases hG'
                    | waitST _ d1 _ _ _ =>
                      simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq,
                        Emission.mk.injEq, Event.wait.injEq, Counter.word.injEq] at hW'
                      have hdEq := (extSharedTail_inj hW'.1.2.1.1).2.2
                      rcases hBody' with ⟨_, _, _, hd1, _⟩; omega
                    | loadSlot _ _ _ _ _ _ | storeOut _ _ _ _ | storeWH _ _ _ | retire =>
                      simp [genRedNext, Next.cursor] at hW'
              obtain ⟨v, hv⟩ := hInv.mem_st c s ⟨d0, hd0⟩
              exact hWaitOrBlk _ _ _ v rfl rfl (accessible_shared_same_cta rfl _ _) hv
            | loadSlot _ _ _ _ _ _ =>
              simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              obtain ⟨rfl, rfl, _⟩ := hW
              exact hFireStep cfg.mem (some (cfg.mem.cell _)) rfl rfl
                (fun _ q _ hq => by simp [Event.accesses] at hq; rw [hq.2.1]; exact accessible_global_symm _ _ _ _)
                (Fire.load _ _ _)
            | storeOut _ _ _ _ =>
              simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              obtain ⟨rfl, rfl, _⟩ := hW
              exact hFireStep _ none rfl rfl
                (fun _ q _ hq => by simp [Event.accesses] at hq; rw [hq.2.1]; exact accessible_global_symm _ _ _ _)
                (Fire.store _ _ _ _)
            | storeWH _ _ _ | retire =>
              simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              obtain ⟨rfl, rfl, _⟩ := hW
              exact hFireStep _ none rfl rfl
                (fun _ q _ hq => by simp [Event.accesses] at hq; rw [hq.2.1]; exact accessible_shared_same_cta rfl _ _)
                (Fire.store _ _ _ _)
  · rw [hInv.pending_nil] at ho; cases ho

/-- **`NoFault` for `generalCombineS4LaunchWith` under `hChunkLeCap : chunk ≤ cap` ONLY** (holds
for ALL non-blocking coordinator schedules and ALL memory-mode combinations when `symmOn = true`). -/
theorem generalCombineS4_noFault (G : GeneralCombineParams)
    (back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)) (hr cp wrp : Bool) (σ₀ : DistState)
    (hAN : GenAfterNotifyS4 G σ₀) (hRL : GenRowLayoutS4 G back σ₀) (hST : GenStartS4 G σ₀)
    (sched : Schedule) (f : Config GenCombinePC)
    (hRun : Run (generalCombineS4LaunchWith G hr cp wrp true)
      ((generalCombineS4LaunchWith G hr cp wrp true).initial σ₀) sched f) :
    ¬ Fault (generalCombineS4LaunchWith G hr cp wrp true) f :=
  genExecInv_noFault (genExecInv_run hAN hRL hST hRun)

/-- **Exact functional postcondition on EVERY complete run of `generalCombineS4LaunchWith`** (under
`hChunkLeCap : chunk ≤ cap` ONLY — no `hCap` needed!). -/
theorem generalCombineS4_complete_post (G : GeneralCombineParams)
    (back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)) (hr cp wrp : Bool) (σ₀ : DistState)
    (hAN : GenAfterNotifyS4 G σ₀) (hRL : GenRowLayoutS4 G back σ₀) (hST : GenStartS4 G σ₀)
    {sched : Schedule} {f : Config GenCombinePC}
    (hRun : Run (generalCombineS4LaunchWith G hr cp wrp true)
      ((generalCombineS4LaunchWith G hr cp wrp true).initial σ₀) sched f)
    (hComp : Complete f) :
    GenCombineS4Post G back f := by
  have hInv := genExecInv_run hAN hRL hST hRun
  constructor
  · intro order hCov s t h
    let c := G.tokenChannel t
    let w := G.tokenWarp c t.val
    obtain ⟨hLo, hHi⟩ := G.token_mem_own_channel t
    obtain ⟨oR, hpcR, -, hOutR, -, -⟩ := hInv.red c s w
    have hoR : oR = none := by
      cases oR with
      | none => rfl
      | some ph =>
        exfalso
        rcases hpcR with h1 | ⟨h2, hG⟩
        · rw [hComp.1 _] at h1; cases h1
        · rw [hComp.1 _] at h2
          cases ph with
          | loadSH _ _ _ _ => simp [genRedWaitingGuard] at hG; simp [genRedNext, hG, Next.cursor] at h2
          | done => cases hG
          | _ => simp [genRedNext, Next.cursor] at h2
    subst hoR
    have hCell := hOutR t h hLo hHi rfl hHi
    have hVal : combineOfGenS4State G f.mem s (t, h) = ∑ d' ∈ G.R.dest s t, back s d' (t, h) := by
      unfold combineOfGenS4State; rw [hCell, readRealCellOpt_some_real]
    rw [hVal, moeCombine, ReduceOrder.eval_eq_sum_of_coversOn (fun d' => back s d' (t, h)) (hCov s t)]
  · intro c s d
    obtain ⟨oS, hpcS, -, hBodyS⟩ := hInv.sender c s d
    cases oS with
    | none => exact hBodyS
    | some ph =>
      exfalso
      rcases hpcS with h1 | ⟨h2, hG⟩
      · rw [hComp.1 _] at h1; cases h1
      · rw [hComp.1 _] at h2
        cases ph with
        | waitRoom _ => simp [genSenderWaitingGuard] at hG; simp [genSenderNext, hG, Next.cursor] at h2
        | _ => simp [genSenderNext, Next.cursor] at h2

/-! ## Section 6: N-Agent Happens-Before Invariant (`DRF`, `Safe`, `ImplementsAll` under `chunk ≤ cap`) -/

private def GenSimpleDirectHB (l : Launch GenCombinePC) (h : History) (p : Addr) (i j : Nat) : Prop :=
  ∃ x y, h[i]? = some x ∧ h[j]? = some y ∧ i < j ∧
    ((∃ a, x.program? = some a ∧ y.program? = some a) ∨
     (∃ a b c m, x.event? = some a ∧ y.event? = some b ∧ a.2.releaseOf? = some (c, m) ∧
       ReadsFrom h i j c ∧ SyncEdge l.reach p a b))

private abbrev GenSimpleHB (l : Launch GenCombinePC) (h : History) (p : Addr) :=
  Relation.TransGen (GenSimpleDirectHB l h p)

private theorem genSimpleDirectHB_to_hb {l : Launch GenCombinePC} {h : History} {p : Addr} {i j : Nat}
    (e : GenSimpleDirectHB l h p i j) : HB l h p i j := by
  obtain ⟨x, y, hx, hy, lt, hpo | ⟨a, b, c, m, hax, hby, hrel, hrf, hedge⟩⟩ := e
  · exact .single ⟨x, y, hx, hy, lt, Or.inl hpo⟩
  · exact SyncEdge.hb_of_readsFrom hedge (by simp [hx, hax]) (by simp [hy, hby]) hrel hrf

private theorem genSimpleHB_to_hb {l : Launch GenCombinePC} {h : History} {p : Addr} {i j : Nat}
    (e : GenSimpleHB l h p i j) : HB l h p i j := by
  induction e with
  | single d => exact genSimpleDirectHB_to_hb d
  | tail _ d ih => exact HB.trans ih (genSimpleDirectHB_to_hb d)

private theorem genSimpleDirectHB_append {l : Launch GenCombinePC} {h : History} {p : Addr} {i j : Nat}
    (e : GenSimpleDirectHB l h p i j) (occ : Occurrence) : GenSimpleDirectHB l (h ++ [occ]) p i j := by
  obtain ⟨x, y, hx, hy, lt, body⟩ := e
  have hix : i < h.length := (List.getElem?_eq_some_iff.mp hx).1
  have hjy : j < h.length := (List.getElem?_eq_some_iff.mp hy).1
  refine ⟨x, y, by rw [List.getElem?_append_left hix]; exact hx,
    by rw [List.getElem?_append_left hjy]; exact hy, lt, ?_⟩
  rcases body with hpo | ⟨a, b, c, m, hax, hby, hrel, ⟨hlt, hext, hnb⟩, hedge⟩
  · exact Or.inl hpo
  · refine Or.inr ⟨a, b, c, m, hax, hby, hrel, ⟨hlt, fun k z hik hkj hkz => ?_, hnb⟩, hedge⟩
    rw [List.getElem?_append_left (Nat.lt_trans hkj hjy)] at hkz
    exact hext k z hik hkj hkz

private theorem genSimpleHB_append {l : Launch GenCombinePC} {h : History} {p : Addr} {i j : Nat}
    (e : GenSimpleHB l h p i j) (occ : Occurrence) : GenSimpleHB l (h ++ [occ]) p i j :=
  Relation.TransGen.mono (fun _ _ d => genSimpleDirectHB_append d occ) e

private theorem genGetElem?_snoc_cases {h : History} {occ z : Occurrence} {k : Nat}
    (hkz : (h ++ [occ])[k]? = some z) :
    (k < h.length ∧ h[k]? = some z) ∨ (k = h.length ∧ z = occ) := by
  by_cases hlt : k < h.length
  · exact Or.inl ⟨hlt, by rwa [List.getElem?_append_left hlt] at hkz⟩
  · have hbound := (List.getElem?_eq_some_iff.mp hkz).1
    simp at hbound
    have heq : k = h.length := by omega
    subst heq; simp at hkz
    exact Or.inr ⟨rfl, hkz.symm⟩

private def GenNoWriteAfter (h : History) (i : Nat) (q : Addr) : Prop :=
  ∀ k z, i < k → k < h.length → h[k]? = some z → ∀ kd m, z.access q kd m → kd.writes = false

private theorem genNoWriteAfter_append {h : History} {i : Nat} {q : Addr} {occ : Occurrence}
    (hnw : GenNoWriteAfter h i q) (hocc : ∀ kd m, occ.access q kd m → kd.writes = false) :
    GenNoWriteAfter (h ++ [occ]) i q := by
  intro k z hik hk hkz kd m hacc
  rcases genGetElem?_snoc_cases hkz with ⟨hlt, hkz'⟩ | ⟨_, rfl⟩
  · exact hnw k z hik hlt hkz' kd m hacc
  · exact hocc kd m hacc

private theorem genNoWriteAfter_self (h : History) (occ : Occurrence) (q : Addr) :
    GenNoWriteAfter (h ++ [occ]) h.length q := by
  intro k _ hik hk; simp at hk; omega

private theorem genSimpleHB_po {l : Launch GenCombinePC} {h : History} {p : Addr} {i : Nat} {a : Agent}
    {x y : Occurrence} (hi : i < h.length) (hx : h[i]? = some x)
    (hxa : x.program? = some a) (hya : y.program? = some a) :
    GenSimpleHB l (h ++ [y]) p i h.length :=
  .single ⟨x, y, by rw [List.getElem?_append_left hi]; exact hx, by simp, hi, Or.inl ⟨a, hxa, hya⟩⟩

private theorem genSimpleHB_sync {l : Launch GenCombinePC} {h : History} {p q : Addr} {i : Nat}
    {a b : Agent} {mRel : Mode} {evRel evAcq : Event} {x y : Occurrence}
    (hi : i < h.length) (hx : h[i]? = some x)
    (hxe : x.event? = some (a, evRel)) (hye : y.event? = some (b, evAcq))
    (hrel : evRel.releaseOf? = some (.word q, mRel))
    (hnw : GenNoWriteAfter h i q)
    (hedge : SyncEdge l.reach p (a, evRel) (b, evAcq)) :
    GenSimpleHB l (h ++ [y]) p i h.length := by
  refine .single ⟨x, y, by rw [List.getElem?_append_left hi]; exact hx, by simp, hi,
    Or.inr ⟨(a, evRel), (b, evAcq), .word q, mRel, hxe, hye, hrel, ?_, hedge⟩⟩
  refine ⟨hi, fun k z hik hkj hkz => ?_, by simp [Counter.IsBarrier]⟩
  rw [List.getElem?_append_left hkj] at hkz
  intro kd m hacc hw
  have hf := hnw k z hik hkj hkz kd m hacc
  rw [hf] at hw; cases hw

private theorem genSyncEdge_sys_wait {p q : Addr} {a b : Agent} {bound : Nat} :
    SyncEdge .global p
      (a, .access .store q (.atomic .sys .release))
      (b, .wait (.word q) .ge bound (.atomic .sys .acquire)) :=
  ⟨.word q, .atomic .sys .release, .atomic .sys .acquire, rfl, rfl,
    ⟨rfl, rfl, trivial, trivial⟩⟩

private theorem genSyncEdge_sys_load {p q : Addr} {a b : Agent} :
    SyncEdge .global p
      (a, .access .store q (.atomic .sys .release))
      (b, .access .load q (.atomic .sys .acquire)) :=
  ⟨.word q, .atomic .sys .release, .atomic .sys .acquire, rfl, rfl,
    ⟨rfl, rfl, trivial, trivial⟩⟩

private theorem genSyncEdge_cta_wait {p q : Addr} {a b : Agent} {c : Cta} {bound : Nat}
    (ha : a.cta? = some c) (hb : b.cta? = some c) :
    SyncEdge .global p
      (a, .access .store q (.atomic .cta .release))
      (b, .wait (.word q) .ge bound (.atomic .cta .acquire)) :=
  ⟨.word q, .atomic .cta .release, .atomic .cta .acquire, rfl, rfl,
    ⟨rfl, rfl, ⟨by simp [ha], ha.trans hb.symm⟩, ⟨by simp [ha], ha.trans hb.symm⟩⟩⟩

private theorem genSyncEdge_cta_load {p q : Addr} {a b : Agent} {c : Cta}
    (ha : a.cta? = some c) (hb : b.cta? = some c) :
    SyncEdge .global p
      (a, .access .store q (.atomic .cta .release))
      (b, .access .load q (.atomic .cta .acquire)) :=
  ⟨.word q, .atomic .cta .release, .atomic .cta .acquire, rfl, rfl,
    ⟨rfl, rfl, ⟨by simp [ha], ha.trans hb.symm⟩, ⟨by simp [ha], ha.trans hb.symm⟩⟩⟩

/-- Five-way classification of every memory access in the repaired general launch
(`headStoreRelaxed = false`, `ctaSharedPlain = false`, `warpRetiredPlain = false`). -/
private inductive GenAccessClass (G : GeneralCombineParams) (occ : Occurrence)
    (p : Addr) (kd : AccessKind) (m : Mode) : Prop where
  | readOnly (hreg : p.region = "x" ∨ p.region = "send_head") (hnw : kd.writes = false)
  | sysSync (hreg : p.region = "channel_tail_idx" ∨ p.region = "channel_head_idx")
      (o : MemOrder) (hm : m = .atomic .sys o)
  | ctaSync (c : Fin G.numChannels) (s : Fin G.n)
      (hreg : p.region = "shared_channel_tail_idx" ∨ p.region = "warp_channel_head_idx" ∨ p.region = "warp_retired")
      (hsp : p.space = .shared (extRecvCta c.val s.val))
      (hcta : occ.owner.cta? = some (extRecvCta c.val s.val))
      (o : MemOrder) (hm : m = .atomic .cta o)
  | recvOut (s : Fin G.n) (t : Fin G.T) (h : Fin G.hidden)
      (hp : p = extRecvOut G.hidden s.val t.val h.val)
      (hprog : occ.program? = some (extRedAgent (G.tokenChannel t).val s.val
        (G.tokenWarp (G.tokenChannel t) t.val).val))
  | slot (c : Fin G.numChannels) (s d : Fin G.n) (sl : Fin G.cap) (h : Fin G.hidden)
      (hp : p = extChannelSlot G.cap G.hidden c.val s.val d.val sl.val h.val)
      (hm : m = .plain)
      (hprog : (occ.program? = some (extSenderAgent c.val s.val d.val) ∧ kd = .store) ∨
        (∃ w : Fin G.numRedWarps, occ.program? = some (extRedAgent c.val s.val w.val) ∧ kd = .load))

private def GenAccessWellTyped (G : GeneralCombineParams) (occ : Occurrence) : Prop :=
  ∀ p kd m, occ.access p kd m → GenAccessClass G occ p kd m

private def genSenderAt (G : GeneralCombineParams) (c : Fin G.numChannels) (s d : Fin G.n)
    (cfg : Config GenCombinePC) (ph : GenSenderPhase) : Prop :=
  cfg.pc (extSenderAgent c.val s.val d.val) = some (.ready (.sender ph)) ∨
  (cfg.pc (extSenderAgent c.val s.val d.val) = (genSenderNext G c s d ph).cursor ∧
    genSenderWaitingGuard G c s d ph)

private def genCoordAt (G : GeneralCombineParams) (c : Fin G.numChannels) (s d : Fin G.n)
    (cfg : Config GenCombinePC) (ph : GenCoordPhase) : Prop :=
  cfg.pc (extCoordAgent c.val s.val d.val) = some (.ready (.coord ph)) ∨
  (cfg.pc (extCoordAgent c.val s.val d.val) = (genCoordNext G false false false c s d ph).cursor ∧
    genCoordWaitingGuard ph)

private def genRedAt (G : GeneralCombineParams) (c : Fin G.numChannels) (s : Fin G.n)
    (w : Fin G.numRedWarps) (cfg : Config GenCombinePC) (ph : GenRedPhase) : Prop :=
  cfg.pc (extRedAgent c.val s.val w.val) = some (.ready (.red ph)) ∨
  (cfg.pc (extRedAgent c.val s.val w.val) = (genRedNext G false false c s w ph).cursor ∧
    genRedWaitingGuard G c ph)

/-- Compact N-agent happens-before invariant for the repaired general non-blocking launch
(`generalCombineS4Launch G`), valid under `hChunkLeCap : chunk ≤ cap` ONLY! -/
private structure GenHBInv (G : GeneralCombineParams) (cfg : Config GenCombinePC) : Prop where
  wellTyped : ∀ (k : Nat) (occ : Occurrence), cfg.history[k]? = some occ → GenAccessWellTyped G occ
  slotOrd : ∀ (c : Fin G.numChannels) (s d : Fin G.n) (sl : Fin G.cap) (h : Fin G.hidden)
      (i j : Nat) (x y : Occurrence) kd1 kd2 m1 m2,
      i < j → cfg.history[i]? = some x → cfg.history[j]? = some y →
      x.access (extChannelSlot G.cap G.hidden c.val s.val d.val sl.val h.val) kd1 m1 →
      y.access (extChannelSlot G.cap G.hidden c.val s.val d.val sl.val h.val) kd2 m2 →
      (kd1.writes = true ∨ kd2.writes = true) →
      GenSimpleHB (generalCombineS4Launch G) cfg.history
        (extChannelSlot G.cap G.hidden c.val s.val d.val sl.val h.val) i j
  noReadBefore : ∀ (c : Fin G.numChannels) (s d : Fin G.n) (w : Fin G.numRedWarps)
      (k : Nat) (h : Fin G.hidden),
      readNatCell (cfg.mem.cell (extSharedTail c.val s.val d.val)) ≤ k →
      k < G.cap →
      ∀ (j : Nat) (y : Occurrence) kd mo, cfg.history[j]? = some y →
        y.program? = some (extRedAgent c.val s.val w.val) →
        ¬ y.access (extChannelSlot G.cap G.hidden c.val s.val d.val (k % G.cap) h.val) kd mo
  tailHB : ∀ (c : Fin G.numChannels) (s d : Fin G.n),
      0 < readNatCell (cfg.mem.cell (extChannelTail c.val s.val d.val)) →
      ∃ i < cfg.history.length, ∃ x : Occurrence, cfg.history[i]? = some x ∧
        x.event? = some (extSenderAgent c.val s.val d.val,
          .access .store (extChannelTail c.val s.val d.val) (.atomic .sys .release)) ∧
        GenNoWriteAfter cfg.history i (extChannelTail c.val s.val d.val) ∧
        ∀ (r : Nat) (h : Fin G.hidden),
          readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val)) ≤ r →
          r < readNatCell (cfg.mem.cell (extChannelTail c.val s.val d.val)) →
          ∀ (j : Nat) (y : Occurrence) kd mo, cfg.history[j]? = some y →
            y.program? = some (extSenderAgent c.val s.val d.val) →
            y.access (extChannelSlot G.cap G.hidden c.val s.val d.val (r % G.cap) h.val) kd mo →
            GenSimpleHB (generalCombineS4Launch G) cfg.history
              (extChannelSlot G.cap G.hidden c.val s.val d.val (r % G.cap) h.val) j i
  coordTailHB : ∀ (c : Fin G.numChannels) (s d : Fin G.n) (lh nt : Nat),
      0 < nt → genCoordAt G c s d cfg (.stSharedTail lh nt) →
      ∃ i < cfg.history.length, ∃ x : Occurrence, cfg.history[i]? = some x ∧
        x.program? = some (extCoordAgent c.val s.val d.val) ∧
        ∀ (r : Nat) (h : Fin G.hidden),
          readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val)) ≤ r →
          r < nt →
          ∀ (j : Nat) (y : Occurrence) kd mo, cfg.history[j]? = some y →
            y.program? = some (extSenderAgent c.val s.val d.val) →
            y.access (extChannelSlot G.cap G.hidden c.val s.val d.val (r % G.cap) h.val) kd mo →
            GenSimpleHB (generalCombineS4Launch G) cfg.history
              (extChannelSlot G.cap G.hidden c.val s.val d.val (r % G.cap) h.val) j i
  sharedTailHB : ∀ (c : Fin G.numChannels) (s d : Fin G.n),
      0 < readNatCell (cfg.mem.cell (extSharedTail c.val s.val d.val)) →
      ∃ i < cfg.history.length, ∃ x : Occurrence, cfg.history[i]? = some x ∧
        x.event? = some (extCoordAgent c.val s.val d.val,
          .access .store (extSharedTail c.val s.val d.val) (.atomic .cta .release)) ∧
        GenNoWriteAfter cfg.history i (extSharedTail c.val s.val d.val) ∧
        ∀ (r : Nat) (h : Fin G.hidden),
          readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val)) ≤ r →
          r < readNatCell (cfg.mem.cell (extSharedTail c.val s.val d.val)) →
          ∀ (j : Nat) (y : Occurrence) kd mo, cfg.history[j]? = some y →
            y.program? = some (extSenderAgent c.val s.val d.val) →
            y.access (extChannelSlot G.cap G.hidden c.val s.val d.val (r % G.cap) h.val) kd mo →
            GenSimpleHB (generalCombineS4Launch G) cfg.history
              (extChannelSlot G.cap G.hidden c.val s.val d.val (r % G.cap) h.val) j i
  redWaitHB : ∀ (c : Fin G.numChannels) (s d : Fin G.n) (w : Fin G.numRedWarps) (sl : Fin G.cap),
      (∃ t h0 acc sh e, h0 < G.hidden ∧ e.toNat % G.cap = sl.val ∧ genRedAt G c s w cfg (.loadSlot t d.val h0 acc sh e)) →
      ∃ i < cfg.history.length, ∃ x : Occurrence, cfg.history[i]? = some x ∧
        x.program? = some (extRedAgent c.val s.val w.val) ∧
        ∀ (h : Fin G.hidden) (j : Nat) (y : Occurrence) kd mo, cfg.history[j]? = some y →
          y.program? = some (extSenderAgent c.val s.val d.val) →
          y.access (extChannelSlot G.cap G.hidden c.val s.val d.val sl.val h.val) kd mo →
          GenSimpleHB (generalCombineS4Launch G) cfg.history
            (extChannelSlot G.cap G.hidden c.val s.val d.val sl.val h.val) j i
  warpHeadHB : ∀ (c : Fin G.numChannels) (s d : Fin G.n) (w : Fin G.numRedWarps),
      0 < readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d.val)) →
      ∃ i < cfg.history.length, ∃ x : Occurrence, cfg.history[i]? = some x ∧
        x.event? = some (extRedAgent c.val s.val w.val,
          .access .store (extWarpHead c.val s.val w.val d.val) (.atomic .cta .release)) ∧
        GenNoWriteAfter cfg.history i (extWarpHead c.val s.val w.val d.val) ∧
        ∀ (k : Nat) (h : Fin G.hidden),
          readNatCell (cfg.mem.cell (extSharedTail c.val s.val d.val)) ≤ k →
          k < readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d.val)) + G.cap →
          ∀ (j : Nat) (y : Occurrence) kd mo, cfg.history[j]? = some y →
            y.program? = some (extRedAgent c.val s.val w.val) →
            y.access (extChannelSlot G.cap G.hidden c.val s.val d.val (k % G.cap) h.val) kd mo →
            GenSimpleHB (generalCombineS4Launch G) cfg.history
              (extChannelSlot G.cap G.hidden c.val s.val d.val (k % G.cap) h.val) j i
  warpRetiredHB : ∀ (c : Fin G.numChannels) (s : Fin G.n) (w : Fin G.numRedWarps),
      readNatCell (cfg.mem.cell (extWarpRetired c.val s.val w.val)) = 1 →
      ∃ i < cfg.history.length, ∃ x : Occurrence, cfg.history[i]? = some x ∧
        x.event? = some (extRedAgent c.val s.val w.val,
          .access .store (extWarpRetired c.val s.val w.val) (.atomic .cta .release)) ∧
        GenNoWriteAfter cfg.history i (extWarpRetired c.val s.val w.val) ∧
        ∀ (d : Fin G.n) (sl : Fin G.cap) (h : Fin G.hidden) (j : Nat) (y : Occurrence) kd mo,
          cfg.history[j]? = some y →
          y.program? = some (extRedAgent c.val s.val w.val) →
          y.access (extChannelSlot G.cap G.hidden c.val s.val d.val sl.val h.val) kd mo →
          GenSimpleHB (generalCombineS4Launch G) cfg.history
            (extChannelSlot G.cap G.hidden c.val s.val d.val sl.val h.val) j i
  coordScanRetHB : ∀ (c : Fin G.numChannels) (s d : Fin G.n) (w : Fin G.numRedWarps),
      (∃ lh w0, w.val < w0 ∧ (genCoordAt G c s d cfg (.scanRet lh w0 none) ∨
        genCoordAt G c s d cfg (.scanHead lh w0 none))) →
      ∃ i < cfg.history.length, ∃ x : Occurrence, cfg.history[i]? = some x ∧
        x.program? = some (extCoordAgent c.val s.val d.val) ∧
        ∀ (sl : Fin G.cap) (h : Fin G.hidden) (j : Nat) (y : Occurrence) kd mo,
          cfg.history[j]? = some y →
          y.program? = some (extRedAgent c.val s.val w.val) →
          y.access (extChannelSlot G.cap G.hidden c.val s.val d.val sl.val h.val) kd mo →
          GenSimpleHB (generalCombineS4Launch G) cfg.history
            (extChannelSlot G.cap G.hidden c.val s.val d.val sl.val h.val) j i
  coordScanMinHB : ∀ (c : Fin G.numChannels) (s d : Fin G.n) (w : Fin G.numRedWarps) (mh : Nat),
      0 < mh →
      ((∃ lh w0, w.val < w0 ∧ (genCoordAt G c s d cfg (.scanRet lh w0 (some mh)) ∨
        ((w0 + 1 < G.numRedWarps ∨ lh < mh) ∧ genCoordAt G c s d cfg (.scanHead lh w0 (some mh))))) ∨
       genCoordAt G c s d cfg (.stHead mh)) →
      ∃ i < cfg.history.length, ∃ x : Occurrence, cfg.history[i]? = some x ∧
        x.program? = some (extCoordAgent c.val s.val d.val) ∧
        ∀ (k : Nat) (h : Fin G.hidden),
          readNatCell (cfg.mem.cell (extSharedTail c.val s.val d.val)) ≤ k →
          k < mh + G.cap →
          ∀ (j : Nat) (y : Occurrence) kd mo, cfg.history[j]? = some y →
            y.program? = some (extRedAgent c.val s.val w.val) →
            y.access (extChannelSlot G.cap G.hidden c.val s.val d.val (k % G.cap) h.val) kd mo →
            GenSimpleHB (generalCombineS4Launch G) cfg.history
              (extChannelSlot G.cap G.hidden c.val s.val d.val (k % G.cap) h.val) j i
  headHB : ∀ (c : Fin G.numChannels) (s d : Fin G.n),
      0 < readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val)) →
      ∃ i < cfg.history.length, ∃ x : Occurrence, cfg.history[i]? = some x ∧
        x.event? = some (extCoordAgent c.val s.val d.val,
          .access .store (extChannelHead c.val s.val d.val) (.atomic .sys .release)) ∧
        GenNoWriteAfter cfg.history i (extChannelHead c.val s.val d.val) ∧
        ∀ (w : Fin G.numRedWarps) (k : Nat) (h : Fin G.hidden),
          readNatCell (cfg.mem.cell (extSharedTail c.val s.val d.val)) ≤ k →
          k < readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val)) + G.cap →
          ∀ (j : Nat) (y : Occurrence) kd mo, cfg.history[j]? = some y →
            y.program? = some (extRedAgent c.val s.val w.val) →
            y.access (extChannelSlot G.cap G.hidden c.val s.val d.val (k % G.cap) h.val) kd mo →
            GenSimpleHB (generalCombineS4Launch G) cfg.history
              (extChannelSlot G.cap G.hidden c.val s.val d.val (k % G.cap) h.val) j i
  senderWaitHB : ∀ (c : Fin G.numChannels) (s d : Fin G.n) (b : Nat),
      G.cap < G.chChunkEnd c s d b →
      ((∃ k h0, genSenderAt G c s d cfg (.loadSrc b k h0)) ∨
       (∃ k h0 val, genSenderAt G c s d cfg (.storeSlot b k h0 val)) ∨
       genSenderAt G c s d cfg (.pubTail b)) →
      ∃ i < cfg.history.length, ∃ x : Occurrence, cfg.history[i]? = some x ∧
        x.program? = some (extSenderAgent c.val s.val d.val) ∧
        ∀ (w : Fin G.numRedWarps) (k : Nat) (h : Fin G.hidden),
          b * G.chunk ≤ k → k < G.chChunkEnd c s d b →
          ∀ (j : Nat) (y : Occurrence) kd mo, cfg.history[j]? = some y →
            y.program? = some (extRedAgent c.val s.val w.val) →
            y.access (extChannelSlot G.cap G.hidden c.val s.val d.val (k % G.cap) h.val) kd mo →
            GenSimpleHB (generalCombineS4Launch G) cfg.history
              (extChannelSlot G.cap G.hidden c.val s.val d.val (k % G.cap) h.val) j i

private theorem genHBInv_initial (G : GeneralCombineParams) (σ₀ : DistState)
    (hAN : GenAfterNotifyS4 G σ₀) (hST : GenStartS4 G σ₀) :
    GenHBInv G ((generalCombineS4Launch G).initial σ₀) where
  wellTyped _ _ h := by simp [Launch.initial] at h
  slotOrd _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ h := by simp [Launch.initial] at h
  noReadBefore _ _ _ _ _ _ _ _ _ _ _ _ h := by simp [Launch.initial] at h
  tailHB c s d h := by simp [Launch.initial, hAN.tail] at h
  coordTailHB c s d lh nt _ h := by
    rcases h with hR | ⟨hW, _⟩
    · simp [Launch.initial, generalCombineS4Launch, generalCombineS4LaunchWith, generalCombineStart,
        extCoordAgent, extRecvCta, Nat.mul_add_mod_self_left, two_mul_add_one_div_two, c.isLt, s.isLt, d.isLt] at hR
    · simp [Launch.initial, generalCombineS4Launch, generalCombineS4LaunchWith, generalCombineStart,
        extCoordAgent, extRecvCta, Nat.mul_add_mod_self_left, two_mul_add_one_div_two, c.isLt, s.isLt, d.isLt,
        genCoordNext, Next.cursor] at hW
  sharedTailHB c s d h := by simp [Launch.initial, hST.sharedTail] at h
  redWaitHB c s d w sl h := by
    rcases h with ⟨t, h0, acc, sh, e, _, _, hR | ⟨hW, _⟩⟩
    · have hDiv : (2 * c.val + 1) / 2 < G.numChannels := by rw [two_mul_add_one_div_two]; exact c.isLt
      have hFin : (⟨(2 * c.val + 1) / 2, hDiv⟩ : Fin G.numChannels) = c := fin_two_mul_add_one_div_two c
      simp only [Launch.initial, generalCombineS4Launch, generalCombineS4LaunchWith, generalCombineStart,
        extRedAgent, extRecvCta, Nat.mul_add_mod_self_left, show (1 : Nat) % 2 = 0 ↔ False from by decide,
        ↓reduceIte, hDiv, ↓reduceDIte, s.isLt, w.isLt, and_self, hFin] at hR
      split_ifs at hR <;> simp at hR
    · have hDiv : (2 * c.val + 1) / 2 < G.numChannels := by rw [two_mul_add_one_div_two]; exact c.isLt
      have hFin : (⟨(2 * c.val + 1) / 2, hDiv⟩ : Fin G.numChannels) = c := fin_two_mul_add_one_div_two c
      simp only [Launch.initial, generalCombineS4Launch, generalCombineS4LaunchWith, generalCombineStart,
        extRedAgent, extRecvCta, Nat.mul_add_mod_self_left, show (1 : Nat) % 2 = 0 ↔ False from by decide,
        ↓reduceIte, hDiv, ↓reduceDIte, s.isLt, w.isLt, and_self, hFin, genRedNext, Next.cursor] at hW
      split_ifs at hW <;> simp at hW
  warpHeadHB c s d w h := by simp [Launch.initial, hST.warpHead] at h
  warpRetiredHB c s w h := by simp [Launch.initial, hST.warpRetired] at h
  coordScanRetHB c s d w h := by
    rcases h with ⟨lh, w0, _, (hR | ⟨hW, _⟩) | (hR | ⟨hW, _⟩)⟩ <;>
      simp [Launch.initial, generalCombineS4Launch, generalCombineS4LaunchWith, generalCombineStart,
        extCoordAgent, extRecvCta, Nat.mul_add_mod_self_left, two_mul_add_one_div_two, c.isLt, s.isLt, d.isLt,
        genCoordNext, Next.cursor] at *
  coordScanMinHB c s d w mh _ h := by
    rcases h with ⟨lh, w0, _, (hR | ⟨hW, _⟩) | ⟨_, hR | ⟨hW, _⟩⟩⟩ | (hR | ⟨hW, _⟩) <;>
      simp [Launch.initial, generalCombineS4Launch, generalCombineS4LaunchWith, generalCombineStart,
        extCoordAgent, extRecvCta, Nat.mul_add_mod_self_left, two_mul_add_one_div_two, c.isLt, s.isLt, d.isLt,
        genCoordNext, Next.cursor] at *
  headHB c s d h := by simp [Launch.initial, hAN.head] at h
  senderWaitHB c s d b _ h := by
    rcases h with ⟨k, h0, hR | ⟨hW, _⟩⟩ | ⟨k, h0, val, hR | ⟨hW, _⟩⟩ | (hR | ⟨hW, _⟩) <;>
      simp [Launch.initial, generalCombineS4Launch, generalCombineS4LaunchWith, generalCombineStart,
        extSenderAgent, extSendCta, c.isLt, s.isLt, d.isLt, genSenderNext, Next.cursor] at *

/-! ### Helper: `GenHBInv` snoc preservation for non-slot occurrences & specialized slot occurrences -/

/-- Disjointness of `genSenderAt`, `genCoordAt`, `genRedAt` across distinct phases. -/
private theorem genSenderAt_waitRoom_ne {G : GeneralCombineParams} {c : Fin G.numChannels} {s d : Fin G.n}
    {cfg : Config GenCombinePC} {b : Nat} (h : cfg.pc (extSenderAgent c.val s.val d.val) = some (.ready (.sender (.waitRoom b)))) :
    (∀ b' k h0, ¬ genSenderAt G c s d cfg (.loadSrc b' k h0)) ∧
    (∀ b' k h0 val, ¬ genSenderAt G c s d cfg (.storeSlot b' k h0 val)) ∧
    (∀ b', ¬ genSenderAt G c s d cfg (.pubTail b')) := by
  refine ⟨fun b' k h0 hm => ?_, fun b' k h0 val hm => ?_, fun b' hm => ?_⟩ <;>
    (rcases hm with h1 | ⟨h2, _⟩ <;> simp [h, genSenderNext, Next.cursor] at *)

private theorem genCoordAt_ready_inj {G : GeneralCombineParams} {c : Fin G.numChannels} {s d : Fin G.n}
    {cfg : Config GenCombinePC} {ph1 ph2 : GenCoordPhase}
    (h1 : cfg.pc (extCoordAgent c.val s.val d.val) = some (.ready (.coord ph1)))
    (h2 : genCoordAt G c s d cfg ph2) : ph1 = ph2 := by
  rcases h2 with hR | ⟨hW, hG⟩
  · rw [h1] at hR; injection hR with e1; injection e1 with e2; injection e2
  · rw [h1] at hW; cases ph2 with
    | done => cases hG
    | _ => simp [genCoordNext, Next.cursor] at hW

private theorem genRedAt_ready_inj {G : GeneralCombineParams} {c : Fin G.numChannels} {s : Fin G.n}
    {w : Fin G.numRedWarps} {cfg : Config GenCombinePC} {ph1 ph2 : GenRedPhase}
    (h1 : cfg.pc (extRedAgent c.val s.val w.val) = some (.ready (.red ph1)))
    (h2 : genRedAt G c s w cfg ph2) : ph1 = ph2 := by
  rcases h2 with hR | ⟨hW, hG⟩
  · rw [h1] at hR; injection hR with e1; injection e1 with e2; injection e2
  · rw [h1] at hW; cases ph2 with
    | loadSH _ _ _ _ => simp [genRedWaitingGuard] at hG; simp [genRedNext, hG, Next.cursor] at hW
    | done => cases hG
    | _ => simp [genRedNext, Next.cursor] at hW

private theorem genSenderAt_ready_inj {G : GeneralCombineParams} {c : Fin G.numChannels} {s d : Fin G.n}
    {cfg : Config GenCombinePC} {ph1 ph2 : GenSenderPhase}
    (h1 : cfg.pc (extSenderAgent c.val s.val d.val) = some (.ready (.sender ph1)))
    (h2 : genSenderAt G c s d cfg ph2) : ph1 = ph2 := by
  rcases h2 with hR | ⟨hW, hG⟩
  · rw [h1] at hR; injection hR with e1; injection e1 with e2; injection e2
  · rw [h1] at hW; cases ph2 with
    | waitRoom _ => simp [genSenderWaitingGuard] at hG; simp [genSenderNext, hG, Next.cursor] at hW
    | _ => simp [genSenderNext, Next.cursor] at hW

/-- Generic snoc-preservation helper for `GenHBInv`: lifts every unchanged field across appending
one well-typed `occ` to `u.history` when `occ` does not access any `channel_x_buffers` slot! -/
private theorem genHBInv_snoc_nonSlot {G : GeneralCombineParams}
    {u v : Config GenCombinePC} {occ : Occurrence}
    (hH : GenHBInv G u)
    (hHist : v.history = u.history ++ [occ])
    (hWT : GenAccessWellTyped G occ)
    (hNoSlot : ∀ c s d sl h kd m, ¬ occ.access (extChannelSlot G.cap G.hidden c s d sl h) kd m)
    (hHeadMono : ∀ c s d, readNatCell (u.mem.cell (extChannelHead c s d)) ≤
      readNatCell (v.mem.cell (extChannelHead c s d)))
    (hSTMono : ∀ c s d, readNatCell (u.mem.cell (extSharedTail c s d)) ≤
      readNatCell (v.mem.cell (extSharedTail c s d)))
    (hTail : ∀ (c : Fin G.numChannels) (s d : Fin G.n),
      0 < readNatCell (v.mem.cell (extChannelTail c.val s.val d.val)) →
      (v.mem.cell (extChannelTail c.val s.val d.val) = u.mem.cell (extChannelTail c.val s.val d.val) ∧
       ∀ kd m, occ.access (extChannelTail c.val s.val d.val) kd m → kd.writes = false) ∨
      (∃ i < v.history.length, ∃ x, v.history[i]? = some x ∧
        x.event? = some (extSenderAgent c.val s.val d.val,
          .access .store (extChannelTail c.val s.val d.val) (.atomic .sys .release)) ∧
        GenNoWriteAfter v.history i (extChannelTail c.val s.val d.val) ∧
        ∀ (r : Nat) (h : Fin G.hidden),
          readNatCell (v.mem.cell (extChannelHead c.val s.val d.val)) ≤ r →
          r < readNatCell (v.mem.cell (extChannelTail c.val s.val d.val)) →
          ∀ (j : Nat) (y : Occurrence) kd mo, v.history[j]? = some y →
            y.program? = some (extSenderAgent c.val s.val d.val) →
            y.access (extChannelSlot G.cap G.hidden c.val s.val d.val (r % G.cap) h.val) kd mo →
            GenSimpleHB (generalCombineS4Launch G) v.history
              (extChannelSlot G.cap G.hidden c.val s.val d.val (r % G.cap) h.val) j i))
    (hCoordTail : ∀ (c : Fin G.numChannels) (s d : Fin G.n) (lh nt : Nat),
      0 < nt → genCoordAt G c s d v (.stSharedTail lh nt) →
      genCoordAt G c s d u (.stSharedTail lh nt) ∨
      (∃ i < v.history.length, ∃ x, v.history[i]? = some x ∧
        x.program? = some (extCoordAgent c.val s.val d.val) ∧
        ∀ (r : Nat) (h : Fin G.hidden),
          readNatCell (v.mem.cell (extChannelHead c.val s.val d.val)) ≤ r → r < nt →
          ∀ (j : Nat) (y : Occurrence) kd mo, v.history[j]? = some y →
            y.program? = some (extSenderAgent c.val s.val d.val) →
            y.access (extChannelSlot G.cap G.hidden c.val s.val d.val (r % G.cap) h.val) kd mo →
            GenSimpleHB (generalCombineS4Launch G) v.history
              (extChannelSlot G.cap G.hidden c.val s.val d.val (r % G.cap) h.val) j i))
    (hST : ∀ (c : Fin G.numChannels) (s d : Fin G.n),
      0 < readNatCell (v.mem.cell (extSharedTail c.val s.val d.val)) →
      (v.mem.cell (extSharedTail c.val s.val d.val) = u.mem.cell (extSharedTail c.val s.val d.val) ∧
       ∀ kd m, occ.access (extSharedTail c.val s.val d.val) kd m → kd.writes = false) ∨
      (∃ i < v.history.length, ∃ x, v.history[i]? = some x ∧
        x.event? = some (extCoordAgent c.val s.val d.val,
          .access .store (extSharedTail c.val s.val d.val) (.atomic .cta .release)) ∧
        GenNoWriteAfter v.history i (extSharedTail c.val s.val d.val) ∧
        ∀ (r : Nat) (h : Fin G.hidden),
          readNatCell (v.mem.cell (extChannelHead c.val s.val d.val)) ≤ r →
          r < readNatCell (v.mem.cell (extSharedTail c.val s.val d.val)) →
          ∀ (j : Nat) (y : Occurrence) kd mo, v.history[j]? = some y →
            y.program? = some (extSenderAgent c.val s.val d.val) →
            y.access (extChannelSlot G.cap G.hidden c.val s.val d.val (r % G.cap) h.val) kd mo →
            GenSimpleHB (generalCombineS4Launch G) v.history
              (extChannelSlot G.cap G.hidden c.val s.val d.val (r % G.cap) h.val) j i))
    (hRedWait : ∀ (c : Fin G.numChannels) (s d : Fin G.n) (w : Fin G.numRedWarps) (sl : Fin G.cap),
      (∃ t h0 acc sh e, h0 < G.hidden ∧ e.toNat % G.cap = sl.val ∧ genRedAt G c s w v (.loadSlot t d.val h0 acc sh e)) →
      (∃ t h0 acc sh e, h0 < G.hidden ∧ e.toNat % G.cap = sl.val ∧ genRedAt G c s w u (.loadSlot t d.val h0 acc sh e)) ∨
      (∃ i < v.history.length, ∃ x, v.history[i]? = some x ∧
        x.program? = some (extRedAgent c.val s.val w.val) ∧
        ∀ (h : Fin G.hidden) (j : Nat) (y : Occurrence) kd mo, v.history[j]? = some y →
          y.program? = some (extSenderAgent c.val s.val d.val) →
          y.access (extChannelSlot G.cap G.hidden c.val s.val d.val sl.val h.val) kd mo →
          GenSimpleHB (generalCombineS4Launch G) v.history
            (extChannelSlot G.cap G.hidden c.val s.val d.val sl.val h.val) j i))
    (hWH : ∀ (c : Fin G.numChannels) (s d : Fin G.n) (w : Fin G.numRedWarps),
      0 < readNatCell (v.mem.cell (extWarpHead c.val s.val w.val d.val)) →
      (v.mem.cell (extWarpHead c.val s.val w.val d.val) = u.mem.cell (extWarpHead c.val s.val w.val d.val) ∧
       ∀ kd m, occ.access (extWarpHead c.val s.val w.val d.val) kd m → kd.writes = false) ∨
      (∃ i < v.history.length, ∃ x, v.history[i]? = some x ∧
        x.event? = some (extRedAgent c.val s.val w.val,
          .access .store (extWarpHead c.val s.val w.val d.val) (.atomic .cta .release)) ∧
        GenNoWriteAfter v.history i (extWarpHead c.val s.val w.val d.val) ∧
        ∀ (k : Nat) (h : Fin G.hidden),
          readNatCell (v.mem.cell (extSharedTail c.val s.val d.val)) ≤ k →
          k < readNatCell (v.mem.cell (extWarpHead c.val s.val w.val d.val)) + G.cap →
          ∀ (j : Nat) (y : Occurrence) kd mo, v.history[j]? = some y →
            y.program? = some (extRedAgent c.val s.val w.val) →
            y.access (extChannelSlot G.cap G.hidden c.val s.val d.val (k % G.cap) h.val) kd mo →
            GenSimpleHB (generalCombineS4Launch G) v.history
              (extChannelSlot G.cap G.hidden c.val s.val d.val (k % G.cap) h.val) j i))
    (hWR : ∀ (c : Fin G.numChannels) (s : Fin G.n) (w : Fin G.numRedWarps),
      readNatCell (v.mem.cell (extWarpRetired c.val s.val w.val)) = 1 →
      (v.mem.cell (extWarpRetired c.val s.val w.val) = u.mem.cell (extWarpRetired c.val s.val w.val) ∧
       ∀ kd m, occ.access (extWarpRetired c.val s.val w.val) kd m → kd.writes = false) ∨
      (∃ i < v.history.length, ∃ x, v.history[i]? = some x ∧
        x.event? = some (extRedAgent c.val s.val w.val,
          .access .store (extWarpRetired c.val s.val w.val) (.atomic .cta .release)) ∧
        GenNoWriteAfter v.history i (extWarpRetired c.val s.val w.val) ∧
        ∀ (d : Fin G.n) (sl : Fin G.cap) (h : Fin G.hidden) (j : Nat) (y : Occurrence) kd mo,
          v.history[j]? = some y →
          y.program? = some (extRedAgent c.val s.val w.val) →
          y.access (extChannelSlot G.cap G.hidden c.val s.val d.val sl.val h.val) kd mo →
          GenSimpleHB (generalCombineS4Launch G) v.history
            (extChannelSlot G.cap G.hidden c.val s.val d.val sl.val h.val) j i))
    (hScanRet : ∀ (c : Fin G.numChannels) (s d : Fin G.n) (w : Fin G.numRedWarps),
      (∃ lh w0, w.val < w0 ∧ (genCoordAt G c s d v (.scanRet lh w0 none) ∨
        genCoordAt G c s d v (.scanHead lh w0 none))) →
      (∃ lh w0, w.val < w0 ∧ (genCoordAt G c s d u (.scanRet lh w0 none) ∨
        genCoordAt G c s d u (.scanHead lh w0 none))) ∨
      (∃ i < v.history.length, ∃ x, v.history[i]? = some x ∧
        x.program? = some (extCoordAgent c.val s.val d.val) ∧
        ∀ (sl : Fin G.cap) (h : Fin G.hidden) (j : Nat) (y : Occurrence) kd mo,
          v.history[j]? = some y →
          y.program? = some (extRedAgent c.val s.val w.val) →
          y.access (extChannelSlot G.cap G.hidden c.val s.val d.val sl.val h.val) kd mo →
          GenSimpleHB (generalCombineS4Launch G) v.history
            (extChannelSlot G.cap G.hidden c.val s.val d.val sl.val h.val) j i))
    (hScanMin : ∀ (c : Fin G.numChannels) (s d : Fin G.n) (w : Fin G.numRedWarps) (mh : Nat),
      0 < mh →
      ((∃ lh w0, w.val < w0 ∧ (genCoordAt G c s d v (.scanRet lh w0 (some mh)) ∨
        ((w0 + 1 < G.numRedWarps ∨ lh < mh) ∧ genCoordAt G c s d v (.scanHead lh w0 (some mh))))) ∨
       genCoordAt G c s d v (.stHead mh)) →
      ((∃ lh w0, w.val < w0 ∧ (genCoordAt G c s d u (.scanRet lh w0 (some mh)) ∨
        ((w0 + 1 < G.numRedWarps ∨ lh < mh) ∧ genCoordAt G c s d u (.scanHead lh w0 (some mh))))) ∨
       genCoordAt G c s d u (.stHead mh)) ∨
      (∃ i < v.history.length, ∃ x, v.history[i]? = some x ∧
        x.program? = some (extCoordAgent c.val s.val d.val) ∧
        ∀ (k : Nat) (h : Fin G.hidden),
          readNatCell (v.mem.cell (extSharedTail c.val s.val d.val)) ≤ k →
          k < mh + G.cap →
          ∀ (j : Nat) (y : Occurrence) kd mo, v.history[j]? = some y →
            y.program? = some (extRedAgent c.val s.val w.val) →
            y.access (extChannelSlot G.cap G.hidden c.val s.val d.val (k % G.cap) h.val) kd mo →
            GenSimpleHB (generalCombineS4Launch G) v.history
              (extChannelSlot G.cap G.hidden c.val s.val d.val (k % G.cap) h.val) j i))
    (hHead : ∀ (c : Fin G.numChannels) (s d : Fin G.n),
      0 < readNatCell (v.mem.cell (extChannelHead c.val s.val d.val)) →
      (v.mem.cell (extChannelHead c.val s.val d.val) = u.mem.cell (extChannelHead c.val s.val d.val) ∧
       ∀ kd m, occ.access (extChannelHead c.val s.val d.val) kd m → kd.writes = false) ∨
      (∃ i < v.history.length, ∃ x, v.history[i]? = some x ∧
        x.event? = some (extCoordAgent c.val s.val d.val,
          .access .store (extChannelHead c.val s.val d.val) (.atomic .sys .release)) ∧
        GenNoWriteAfter v.history i (extChannelHead c.val s.val d.val) ∧
        ∀ (w : Fin G.numRedWarps) (k : Nat) (h : Fin G.hidden),
          readNatCell (v.mem.cell (extSharedTail c.val s.val d.val)) ≤ k →
          k < readNatCell (v.mem.cell (extChannelHead c.val s.val d.val)) + G.cap →
          ∀ (j : Nat) (y : Occurrence) kd mo, v.history[j]? = some y →
            y.program? = some (extRedAgent c.val s.val w.val) →
            y.access (extChannelSlot G.cap G.hidden c.val s.val d.val (k % G.cap) h.val) kd mo →
            GenSimpleHB (generalCombineS4Launch G) v.history
              (extChannelSlot G.cap G.hidden c.val s.val d.val (k % G.cap) h.val) j i))
    (hSW : ∀ (c : Fin G.numChannels) (s d : Fin G.n) (b : Nat),
      G.cap < G.chChunkEnd c s d b →
      ((∃ k h0, genSenderAt G c s d v (.loadSrc b k h0)) ∨
       (∃ k h0 val, genSenderAt G c s d v (.storeSlot b k h0 val)) ∨
       genSenderAt G c s d v (.pubTail b)) →
      ((∃ k h0, genSenderAt G c s d u (.loadSrc b k h0)) ∨
       (∃ k h0 val, genSenderAt G c s d u (.storeSlot b k h0 val)) ∨
       genSenderAt G c s d u (.pubTail b)) ∨
      (∃ i < v.history.length, ∃ x, v.history[i]? = some x ∧
        x.program? = some (extSenderAgent c.val s.val d.val) ∧
        ∀ (w : Fin G.numRedWarps) (k : Nat) (h : Fin G.hidden),
          b * G.chunk ≤ k → k < G.chChunkEnd c s d b →
          ∀ (j : Nat) (y : Occurrence) kd mo, v.history[j]? = some y →
            y.program? = some (extRedAgent c.val s.val w.val) →
            y.access (extChannelSlot G.cap G.hidden c.val s.val d.val (k % G.cap) h.val) kd mo →
            GenSimpleHB (generalCombineS4Launch G) v.history
              (extChannelSlot G.cap G.hidden c.val s.val d.val (k % G.cap) h.val) j i)) :
    GenHBInv G v where
  wellTyped k z hkz := by
    rw [hHist] at hkz
    rcases genGetElem?_snoc_cases hkz with ⟨_, hkz'⟩ | ⟨_, rfl⟩
    · exact hH.wellTyped k z hkz'
    · exact hWT
  slotOrd c s d sl h i j x y kd1 kd2 m1 m2 hij hix hjy hax hay hw := by
    rw [hHist] at hix hjy ⊢
    rcases genGetElem?_snoc_cases hix with ⟨_, hix'⟩ | ⟨_, rfl⟩
    · rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
      · exact genSimpleHB_append (hH.slotOrd c s d sl h i j x y kd1 kd2 m1 m2 hij hix' hjy' hax hay hw) occ
      · exact absurd hay (hNoSlot _ _ _ _ _ _ _)
    · exact absurd hax (hNoSlot _ _ _ _ _ _ _)
  noReadBefore c s d w k h hst hk j y kd mo hjy hpy hay := by
    rw [hHist] at hjy
    rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
    · exact hH.noReadBefore c s d w k h (le_trans (hSTMono _ _ _) hst) hk j y kd mo hjy' hpy hay
    · exact hNoSlot _ _ _ _ _ _ _ hay
  tailHB c s d hpos := by
    rcases hTail c s d hpos with ⟨hEq, hnwOcc⟩ | hNew
    · obtain ⟨i, hi, x, hix, hev, hnw, hord⟩ := hH.tailHB c s d (by rwa [← hEq])
      rw [hHist]
      refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hev,
        genNoWriteAfter_append hnw hnwOcc, fun r h hHead hr j y kd mo hjy hpy hay => ?_⟩
      rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
      · exact genSimpleHB_append
          (hord r h (le_trans (hHeadMono _ _ _) hHead) (by rwa [← hEq]) j y kd mo hjy' hpy hay) occ
      · exact absurd hay (hNoSlot _ _ _ _ _ _ _)
    · exact hNew
  coordTailHB c s d lh nt hpos hat := by
    rcases hCoordTail c s d lh nt hpos hat with hOld | hNew
    · obtain ⟨i, hi, x, hix, hpx, hord⟩ := hH.coordTailHB c s d lh nt hpos hOld
      rw [hHist]
      refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hpx,
        fun r h hHead hr j y kd mo hjy hpy hay => ?_⟩
      rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
      · exact genSimpleHB_append
          (hord r h (le_trans (hHeadMono _ _ _) hHead) hr j y kd mo hjy' hpy hay) occ
      · exact absurd hay (hNoSlot _ _ _ _ _ _ _)
    · exact hNew
  sharedTailHB c s d hpos := by
    rcases hST c s d hpos with ⟨hEq, hnwOcc⟩ | hNew
    · obtain ⟨i, hi, x, hix, hev, hnw, hord⟩ := hH.sharedTailHB c s d (by rwa [← hEq])
      rw [hHist]
      refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hev,
        genNoWriteAfter_append hnw hnwOcc, fun r h hHead hr j y kd mo hjy hpy hay => ?_⟩
      rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
      · exact genSimpleHB_append
          (hord r h (le_trans (hHeadMono _ _ _) hHead) (by rwa [← hEq]) j y kd mo hjy' hpy hay) occ
      · exact absurd hay (hNoSlot _ _ _ _ _ _ _)
    · exact hNew
  redWaitHB c s d w sl hat := by
    rcases hRedWait c s d w sl hat with hOld | hNew
    · obtain ⟨i, hi, x, hix, hpx, hord⟩ := hH.redWaitHB c s d w sl hOld
      rw [hHist]
      refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hpx,
        fun h j y kd mo hjy hpy hay => ?_⟩
      rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
      · exact genSimpleHB_append (hord h j y kd mo hjy' hpy hay) occ
      · exact absurd hay (hNoSlot _ _ _ _ _ _ _)
    · exact hNew
  warpHeadHB c s d w hpos := by
    rcases hWH c s d w hpos with ⟨hEq, hnwOcc⟩ | hNew
    · obtain ⟨i, hi, x, hix, hev, hnw, hord⟩ := hH.warpHeadHB c s d w (by rwa [← hEq])
      rw [hHist]
      refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hev,
        genNoWriteAfter_append hnw hnwOcc, fun k h hst hk j y kd mo hjy hpy hay => ?_⟩
      rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
      · exact genSimpleHB_append
          (hord k h (le_trans (hSTMono _ _ _) hst) (by rwa [← hEq]) j y kd mo hjy' hpy hay) occ
      · exact absurd hay (hNoSlot _ _ _ _ _ _ _)
    · exact hNew
  warpRetiredHB c s w h1 := by
    rcases hWR c s w h1 with ⟨hEq, hnwOcc⟩ | hNew
    · obtain ⟨i, hi, x, hix, hev, hnw, hord⟩ := hH.warpRetiredHB c s w (by rwa [← hEq])
      rw [hHist]
      refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hev,
        genNoWriteAfter_append hnw hnwOcc, fun d sl h j y kd mo hjy hpy hay => ?_⟩
      rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
      · exact genSimpleHB_append (hord d sl h j y kd mo hjy' hpy hay) occ
      · exact absurd hay (hNoSlot _ _ _ _ _ _ _)
    · exact hNew
  coordScanRetHB c s d w hat := by
    rcases hScanRet c s d w hat with hOld | hNew
    · obtain ⟨i, hi, x, hix, hpx, hord⟩ := hH.coordScanRetHB c s d w hOld
      rw [hHist]
      refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hpx,
        fun sl h j y kd mo hjy hpy hay => ?_⟩
      rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
      · exact genSimpleHB_append (hord sl h j y kd mo hjy' hpy hay) occ
      · exact absurd hay (hNoSlot _ _ _ _ _ _ _)
    · exact hNew
  coordScanMinHB c s d w mh hpos hat := by
    rcases hScanMin c s d w mh hpos hat with hOld | hNew
    · obtain ⟨i, hi, x, hix, hpx, hord⟩ := hH.coordScanMinHB c s d w mh hpos hOld
      rw [hHist]
      refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hpx,
        fun k h hst hk j y kd mo hjy hpy hay => ?_⟩
      rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
      · exact genSimpleHB_append (hord k h (le_trans (hSTMono _ _ _) hst) hk j y kd mo hjy' hpy hay) occ
      · exact absurd hay (hNoSlot _ _ _ _ _ _ _)
    · exact hNew
  headHB c s d hpos := by
    rcases hHead c s d hpos with ⟨hEq, hnwOcc⟩ | hNew
    · obtain ⟨i, hi, x, hix, hev, hnw, hord⟩ := hH.headHB c s d (by rwa [← hEq])
      rw [hHist]
      refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hev,
        genNoWriteAfter_append hnw hnwOcc, fun w k h hst hk j y kd mo hjy hpy hay => ?_⟩
      rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
      · exact genSimpleHB_append
          (hord w k h (le_trans (hSTMono _ _ _) hst) (by rwa [← hEq]) j y kd mo hjy' hpy hay) occ
      · exact absurd hay (hNoSlot _ _ _ _ _ _ _)
    · exact hNew
  senderWaitHB c s d b hcap hat := by
    rcases hSW c s d b hcap hat with hOld | hNew
    · obtain ⟨i, hi, x, hix, hpx, hord⟩ := hH.senderWaitHB c s d b hcap hOld
      rw [hHist]
      refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hpx,
        fun w k h hk1 hk2 j y kd mo hjy hpy hay => ?_⟩
      rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
      · exact genSimpleHB_append (hord w k h hk1 hk2 j y kd mo hjy' hpy hay) occ
      · exact absurd hay (hNoSlot _ _ _ _ _ _ _)
    · exact hNew

private def genSenderPhaseB : GenSenderPhase → Nat
  | .waitRoom b => b
  | .loadSrc b _ _ => b
  | .storeSlot b _ _ _ => b
  | .pubTail b => b

private theorem genSenderAt_upd_self {G : GeneralCombineParams} {c : Fin G.numChannels} {s d : Fin G.n}
    {m : DistState} {h : History} {p : List Outstanding} {pc : Agent → Option (Cursor GenCombinePC)}
    {pc1 : GenCombinePC} {ph2 : GenSenderPhase}
    (hat : genSenderAt G c s d ⟨⟨m, h, p⟩, Function.update pc (extSenderAgent c.val s.val d.val) (some (.ready pc1))⟩ ph2) :
    pc1 = .sender ph2 := by
  rcases hat with hR | ⟨hW, hG⟩
  · simp only [Function.update_self, Option.some.injEq, Cursor.ready.injEq] at hR; exact hR
  · simp only [Function.update_self] at hW
    cases ph2 with
    | waitRoom _ => simp [genSenderWaitingGuard] at hG; simp [genSenderNext, hG, Next.cursor] at hW
    | _ => simp [genSenderNext, Next.cursor] at hW

private theorem genCoordAt_upd_self {G : GeneralCombineParams} {c : Fin G.numChannels} {s d : Fin G.n}
    {m : DistState} {h : History} {p : List Outstanding} {pc : Agent → Option (Cursor GenCombinePC)}
    {pc1 : GenCombinePC} {ph2 : GenCoordPhase}
    (hat : genCoordAt G c s d ⟨⟨m, h, p⟩, Function.update pc (extCoordAgent c.val s.val d.val) (some (.ready pc1))⟩ ph2) :
    pc1 = .coord ph2 := by
  rcases hat with hR | ⟨hW, hG⟩
  · simp only [Function.update_self, Option.some.injEq, Cursor.ready.injEq] at hR; exact hR
  · simp only [Function.update_self] at hW
    cases ph2 with
    | done => cases hG
    | _ => simp [genCoordNext, Next.cursor] at hW

private theorem genRedAt_upd_self {G : GeneralCombineParams} {c : Fin G.numChannels} {s : Fin G.n}
    {w : Fin G.numRedWarps} {m : DistState} {h : History} {p : List Outstanding}
    {pc : Agent → Option (Cursor GenCombinePC)} {pc1 : GenCombinePC} {ph2 : GenRedPhase}
    (hat : genRedAt G c s w ⟨⟨m, h, p⟩, Function.update pc (extRedAgent c.val s.val w.val) (some (.ready pc1))⟩ ph2) :
    pc1 = .red ph2 := by
  rcases hat with hR | ⟨hW, hG⟩
  · simp only [Function.update_self, Option.some.injEq, Cursor.ready.injEq] at hR; exact hR
  · simp only [Function.update_self] at hW
    cases ph2 with
    | loadSH _ _ _ _ => simp [genRedWaitingGuard] at hG; simp [genRedNext, hG, Next.cursor] at hW
    | done => cases hG
    | _ => simp [genRedNext, Next.cursor] at hW

private theorem genHBInv_step_segment {G : GeneralCombineParams}
    {back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)} {σ₀ : DistState}
    {u : Config GenCombinePC} {a : Agent} {pc : GenCombinePC}
    (hInv : GenExecInv G back false false false σ₀ u)
    (hH : GenHBInv G u)
    (atPC : u.pc a = some (.ready pc)) :
    GenHBInv G
      { mem := u.mem
        history := u.history ++ [.segment a ∅ ∅]
        pending := u.pending
        pc := Function.update u.pc a (((generalCombineS4Launch G).program a).next pc u.mem).cursor } := by
  let v : Config GenCombinePC :=
    { mem := u.mem
      history := u.history ++ [.segment a ∅ ∅]
      pending := u.pending
      pc := Function.update u.pc a (((generalCombineS4Launch G).program a).next pc u.mem).cursor }
  have hSegNoAcc : ∀ (p : Addr) (kd : AccessKind) (m : Mode), ¬ (Occurrence.segment a ∅ ∅).access p kd m := by
    intro p kd m h; cases kd <;> cases m <;> simp [Occurrence.access] at h
  have hCoordNextEq : ∀ (c : Fin G.numChannels) (s d : Fin G.n) (phC : GenCoordPhase),
      ((generalCombineS4Launch G).program (extCoordAgent c.val s.val d.val)).next (.coord phC) u.mem =
        genCoordNext G false false false c s d phC := fun c s d phC => by
    simp [generalCombineS4Launch, generalCombineS4LaunchWith, generalCombineProgram,
      extCoordAgent, extRecvCta, Nat.mul_add_mod_self_left, two_mul_add_one_div_two, c.isLt, s.isLt, d.isLt]
  have hSenderNextEq : ∀ (c : Fin G.numChannels) (s d : Fin G.n) (phS : GenSenderPhase),
      ((generalCombineS4Launch G).program (extSenderAgent c.val s.val d.val)).next (.sender phS) u.mem =
        genSenderNext G c s d phS := fun c s d phS => by
    simp [generalCombineS4Launch, generalCombineS4LaunchWith, generalCombineProgram,
      extSenderAgent, extSendCta, c.isLt, s.isLt, d.isLt]
  have hRedNextEq : ∀ (c : Fin G.numChannels) (s : Fin G.n) (w : Fin G.numRedWarps) (phR : GenRedPhase),
      ((generalCombineS4Launch G).program (extRedAgent c.val s.val w.val)).next (.red phR) u.mem =
        genRedNext G false false c s w phR := fun c s w phR => by
    have hDiv : (2 * c.val + 1) / 2 < G.numChannels := by rw [two_mul_add_one_div_two]; exact c.isLt
    have hFin : (⟨(2 * c.val + 1) / 2, hDiv⟩ : Fin G.numChannels) = c := fin_two_mul_add_one_div_two c
    simp [generalCombineS4Launch, generalCombineS4LaunchWith, generalCombineProgram,
      extRedAgent, extRecvCta, Nat.mul_add_mod_self_left, hDiv, hFin, s.isLt, w.isLt]
  have hCoordNonReady : ∀ (c : Fin G.numChannels) (s d : Fin G.n) (phC : GenCoordPhase) (pc' : GenCombinePC),
      (genCoordNext G false false false c s d phC).cursor ≠ some (.ready pc') := by
    intro c s d phC pc'; cases phC <;> simp [genCoordNext, Next.cursor]
  have hSenderNonReady : ∀ (c : Fin G.numChannels) (s d : Fin G.n) (phS : GenSenderPhase) (pc' : GenCombinePC),
      (genSenderNext G c s d phS).cursor ≠ some (.ready pc') := by
    intro c s d phS pc'; cases phS with
    | waitRoom b => by_cases hlt : b * G.chunk < G.chCount c s d <;> simp [genSenderNext, hlt, Next.cursor]
    | _ => simp [genSenderNext, Next.cursor]
  have hRedNonReady : ∀ (c : Fin G.numChannels) (s : Fin G.n) (w : Fin G.numRedWarps) (phR : GenRedPhase) (pc' : GenCombinePC),
      (genRedNext G false false c s w phR).cursor ≠ some (.ready pc') := by
    intro c s w phR pc'; cases phR with
    | loadSH t d _ _ => by_cases hlt : t < G.chTokenEnd c ∧ d < G.n <;> simp [genRedNext, hlt, Next.cursor]
    | _ => simp [genRedNext, Next.cursor]
  have hCoordInvPC : ∀ (c : Fin G.numChannels) (s d : Fin G.n),
      extCoordAgent c.val s.val d.val = a → ∃ phC : GenCoordPhase, pc = .coord phC := by
    intro c s d heq; subst heq
    rcases hInv.coord c s d with ⟨oC, hpcC, -⟩
    cases oC with
    | none => rw [hpcC] at atPC; cases atPC
    | some phC =>
      rcases hpcC with hRd | ⟨hW, hG⟩
      · rw [atPC] at hRd; injection hRd with e1; injection e1 with e2; exact ⟨phC, e2⟩
      · rw [atPC] at hW; exact absurd hW.symm (hCoordNonReady c s d phC pc)
  have hSenderInvPC : ∀ (c : Fin G.numChannels) (s d : Fin G.n),
      extSenderAgent c.val s.val d.val = a → ∃ phS : GenSenderPhase, pc = .sender phS := by
    intro c s d heq; subst heq
    rcases hInv.sender c s d with ⟨oS, hpcS, -, -⟩
    cases oS with
    | none => rw [hpcS] at atPC; cases atPC
    | some phS =>
      rcases hpcS with hRd | ⟨hW, hG⟩
      · rw [atPC] at hRd; injection hRd with e1; injection e1 with e2; exact ⟨phS, e2⟩
      · rw [atPC] at hW; exact absurd hW.symm (hSenderNonReady c s d phS pc)
  have hRedInvPC : ∀ (c : Fin G.numChannels) (s : Fin G.n) (w : Fin G.numRedWarps),
      extRedAgent c.val s.val w.val = a → ∃ phR : GenRedPhase, pc = .red phR := by
    intro c s w heq; subst heq
    rcases hInv.red c s w with ⟨oR, hpcR, -, -, -, -⟩
    cases oR with
    | none => rw [hpcR] at atPC; cases atPC
    | some phR =>
      rcases hpcR with hRd | ⟨hW, hG⟩
      · rw [atPC] at hRd; injection hRd with e1; injection e1 with e2; exact ⟨phR, e2⟩
      · rw [atPC] at hW; exact absurd hW.symm (hRedNonReady c s w phR pc)
  refine genHBInv_snoc_nonSlot hH rfl (fun _ _ _ h => absurd h (hSegNoAcc _ _ _))
    (fun _ _ _ _ _ _ _ h => hSegNoAcc _ _ _ h) (fun _ _ _ => le_refl _) (fun _ _ _ => le_refl _)
    (fun _ _ _ _ => Or.inl ⟨rfl, fun _ _ h => absurd h (hSegNoAcc _ _ _)⟩)
    ?_ (fun _ _ _ _ => Or.inl ⟨rfl, fun _ _ h => absurd h (hSegNoAcc _ _ _)⟩) ?_
    (fun _ _ _ _ _ => Or.inl ⟨rfl, fun _ _ h => absurd h (hSegNoAcc _ _ _)⟩)
    (fun _ _ _ _ => Or.inl ⟨rfl, fun _ _ h => absurd h (hSegNoAcc _ _ _)⟩)
    ?_ ?_ (fun _ _ _ _ => Or.inl ⟨rfl, fun _ _ h => absurd h (hSegNoAcc _ _ _)⟩) ?_
  · -- hCoordTail: `stSharedTail lh nt`
    intro c s d lh nt _ hat
    left
    by_cases heq : extCoordAgent c.val s.val d.val = a
    · obtain ⟨phC, rfl⟩ := hCoordInvPC c s d heq
      subst heq
      rcases hat with h1 | ⟨h2, -⟩
      · simp only [Function.update_self, hCoordNextEq] at h1
        exact absurd h1 (hCoordNonReady c s d phC _)
      · simp only [Function.update_self, hCoordNextEq] at h2
        cases phC with
        | stSharedTail lh0 nt0 =>
          simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at h2
          have hnt : nt0 = nt := by
            have h1 := congrArg Emission.data h2.1
            simp only [AccessValue.store.injEq] at h1
            have h2' := congrArg readNatCell h1; simp only [readNatCell_of_nat] at h2'; exact h2'
          have hlh : lh0 = lh := by
            have := congrFun h2.2.2 []; simp at this; exact this
          subst hnt; subst hlh; exact Or.inl atPC
        | done | checkRet _ _ _ | ldTail _ | scanRet _ _ _ | scanHead _ _ _ | stHead _ =>
          simp [genCoordNext, Next.cursor, extSharedTail, extWarpRetired, extChannelTail, extWarpHead, extChannelHead] at h2
    · rcases hat with h1 | ⟨h2, hG⟩
      · exact Or.inl (by simpa [v, Function.update_of_ne heq] using h1)
      · exact Or.inr ⟨by simpa [v, Function.update_of_ne heq] using h2, hG⟩
  · -- hRedWait: `loadSlot`
    intro c s d w sl ⟨t, h0, acc, sh, e, hh0, hmod, hat⟩
    left
    by_cases heq : extRedAgent c.val s.val w.val = a
    · obtain ⟨phR, rfl⟩ := hRedInvPC c s w heq
      subst heq
      rcases hat with h1 | ⟨h2, -⟩
      · simp only [Function.update_self, hRedNextEq] at h1
        exact absurd h1 (hRedNonReady c s w phR _)
      · simp only [Function.update_self, hRedNextEq] at h2
        cases phR with
        | loadSlot t' d' h0' acc' sh' e' =>
          simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at h2
          rcases hInv.red c s w with ⟨oR, hpcR, -, -, -, hBodyR⟩
          have hoEq : oR = some (.loadSlot t' d' h0' acc' sh' e') := by
            cases oR with
            | none => rw [hpcR] at atPC; cases atPC
            | some ph =>
              rcases hpcR with hRd | ⟨hW, -⟩
              · rw [atPC] at hRd; injection hRd with e1; injection e1 with e2; injection e2 with e3; rw [e3]
              · rw [atPC] at hW; exact absurd hW.symm (hRedNonReady c s w ph _)
          subst hoEq
          rcases hBodyR with ⟨-, -, hh0', -⟩
          have hAddr : extChannelSlot G.cap G.hidden c.val s.val d' (e'.toNat % G.cap) h0' =
              extChannelSlot G.cap G.hidden c.val s.val d.val (e.toNat % G.cap) h0 := by
            have := congrArg Emission.event h2.1
            simp only [Event.access.injEq] at this
            exact this.2.1
          obtain ⟨-, -, hEqd, hEqsl, -⟩ := extChannelSlot_inj hh0' hh0 hAddr
          subst hEqd
          exact ⟨t', h0', acc', sh', e', hh0', hEqsl.trans hmod, Or.inl atPC⟩
        | loadSH t' d' _ _ =>
          by_cases hc' : t' < G.chTokenEnd c ∧ d' < G.n
          · simp [genRedNext, hc', Next.cursor, extSendHeadAddr, extChannelSlot] at h2
          · simp [genRedNext, hc', Next.cursor] at h2
        | done | waitST _ _ _ _ _ | storeOut _ _ _ _ | storeWH _ _ _ | retire =>
          simp [genRedNext, Next.cursor, extChannelSlot, extSharedTail, extRecvOut, extWarpHead, extWarpRetired] at h2
    · rcases hat with h1 | ⟨h2, hG⟩
      · exact ⟨t, h0, acc, sh, e, hh0, hmod, Or.inl (by simpa [v, Function.update_of_ne heq] using h1)⟩
      · exact ⟨t, h0, acc, sh, e, hh0, hmod, Or.inr ⟨by simpa [v, Function.update_of_ne heq] using h2, hG⟩⟩
  · -- hScanRet: `scanRet lh w0 none ∨ scanHead lh w0 none`
    intro c s d w ⟨lh, w0, hwLt, hat⟩
    left
    by_cases heq : extCoordAgent c.val s.val d.val = a
    · obtain ⟨phC, rfl⟩ := hCoordInvPC c s d heq
      subst heq
      rcases hat with (h1 | ⟨h2, -⟩) | (h1 | ⟨h2, -⟩)
      · simp only [Function.update_self, hCoordNextEq] at h1
        exact absurd h1 (hCoordNonReady c s d phC _)
      · simp only [Function.update_self, hCoordNextEq] at h2
        cases phC with
        | scanRet lh' w0' minH' =>
          simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at h2
          have hk := congrFun h2.2.2 [some (.of .nat 0)]
          simp at hk
          obtain ⟨rfl, rfl, rfl⟩ := hk
          exact ⟨lh', w0', hwLt, Or.inl (Or.inl atPC)⟩
        | checkRet lh' w0' ar' =>
          simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at h2
          have hk := congrFun h2.2.2 [some (.of .nat 0)]
          simp at hk
          split_ifs at hk <;> cases hk
        | done | ldTail _ | stSharedTail _ _ | scanHead _ _ _ | stHead _ =>
          simp [genCoordNext, Next.cursor, extWarpRetired, extChannelTail, extSharedTail, extWarpHead, extChannelHead] at h2
      · simp only [Function.update_self, hCoordNextEq] at h1
        exact absurd h1 (hCoordNonReady c s d phC _)
      · simp only [Function.update_self, hCoordNextEq] at h2
        cases phC with
        | scanHead lh' w0' minH' =>
          simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at h2
          have hAddr : extWarpHead c.val s.val w0' d.val = extWarpHead c.val s.val w0 d.val := by
            have := congrArg Emission.event h2.1
            simp only [Event.access.injEq] at this
            exact this.2.1
          have hwEq : w0' = w0 := (extWarpHead_inj hAddr).2.2.1
          subst hwEq
          have hminNone : minH' = none := by
            cases minH' with
            | none => rfl
            | some m =>
              exfalso
              have hk := congrFun h2.2.2 [some (.of .nat (max lh lh' + m + 1))]
              simp only [List.head?_cons, Option.join_some, readNatCellOpt_some_nat, genCoordAdvanceScan] at hk
              by_cases hltW : w0' + 1 < G.numRedWarps
              · simp only [hltW, ↓reduceIte, GenCombinePC.coord.injEq, GenCoordPhase.scanRet.injEq, Option.some.injEq] at hk
                omega
              · simp only [hltW, ↓reduceIte] at hk
                have hgt2 : lh < max lh lh' + m + 1 := by omega
                simp only [hgt2, ↓reduceIte] at hk
                split_ifs at hk <;> simp at hk
          subst hminNone
          exact ⟨lh', w0', hwLt, Or.inr (Or.inl atPC)⟩
        | done | checkRet _ _ _ | ldTail _ | stSharedTail _ _ | scanRet _ _ _ | stHead _ =>
          simp [genCoordNext, Next.cursor, extWarpHead, extWarpRetired, extChannelTail, extSharedTail, extChannelHead] at h2
    · rcases hat with (h1 | ⟨h2, hG⟩) | (h1 | ⟨h2, hG⟩)
      · exact ⟨lh, w0, hwLt, Or.inl (Or.inl (by simpa [v, Function.update_of_ne heq] using h1))⟩
      · exact ⟨lh, w0, hwLt, Or.inl (Or.inr ⟨by simpa [v, Function.update_of_ne heq] using h2, hG⟩)⟩
      · exact ⟨lh, w0, hwLt, Or.inr (Or.inl (by simpa [v, Function.update_of_ne heq] using h1))⟩
      · exact ⟨lh, w0, hwLt, Or.inr (Or.inr ⟨by simpa [v, Function.update_of_ne heq] using h2, hG⟩)⟩
  · -- hScanMin: `scanRet (some mh) ∨ scanHead (some mh) ∨ stHead mh`
    intro c s d w mh _ hat
    left
    by_cases heq : extCoordAgent c.val s.val d.val = a
    · obtain ⟨phC, rfl⟩ := hCoordInvPC c s d heq
      subst heq
      rcases hat with ⟨lh, w0, hwLt, (h1 | ⟨h2, -⟩) | ⟨hCond, h1 | ⟨h2, -⟩⟩⟩ | (h1 | ⟨h2, -⟩)
      · simp only [Function.update_self, hCoordNextEq] at h1
        exact absurd h1 (hCoordNonReady c s d phC _)
      · simp only [Function.update_self, hCoordNextEq] at h2
        cases phC with
        | scanRet lh' w0' minH' =>
          simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at h2
          have hk := congrFun h2.2.2 [some (.of .nat 0)]
          simp at hk
          obtain ⟨rfl, rfl, rfl⟩ := hk
          exact Or.inl ⟨lh', w0', hwLt, Or.inl (Or.inl atPC)⟩
        | checkRet _ _ _ =>
          simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at h2
          have hk := congrFun h2.2.2 [some (.of .nat 0)]
          simp at hk
          split_ifs at hk <;> cases hk
        | done | ldTail _ | stSharedTail _ _ | scanHead _ _ _ | stHead _ =>
          simp [genCoordNext, Next.cursor, extWarpRetired, extChannelTail, extSharedTail, extWarpHead, extChannelHead] at h2
      · simp only [Function.update_self, hCoordNextEq] at h1
        exact absurd h1 (hCoordNonReady c s d phC _)
      · simp only [Function.update_self, hCoordNextEq] at h2
        cases phC with
        | scanHead lh' w0' minH' =>
          simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at h2
          have hAddr : extWarpHead c.val s.val w0' d.val = extWarpHead c.val s.val w0 d.val := by
            have := congrArg Emission.event h2.1
            simp only [Event.access.injEq] at this
            exact this.2.1
          have hwEq : w0' = w0 := (extWarpHead_inj hAddr).2.2.1
          subst hwEq
          have hk := congrFun h2.2.2 [some (.of .nat (mh + 1))]
          simp only [List.head?_cons, Option.join_some, readNatCellOpt_some_nat, genCoordAdvanceScan] at hk
          by_cases hltW : w0' + 1 < G.numRedWarps
          · simp only [hltW, ↓reduceIte] at hk
            cases minH' with
            | none => simp only [GenCombinePC.coord.injEq, GenCoordPhase.scanRet.injEq, Option.some.injEq] at hk; omega
            | some m =>
              simp only [GenCombinePC.coord.injEq, GenCoordPhase.scanRet.injEq, Option.some.injEq] at hk
              have hmEq : m = mh := by omega
              subst hmEq
              exact Or.inl ⟨lh', w0', hwLt, Or.inr ⟨Or.inl hltW, Or.inl atPC⟩⟩
          · have hlh : lh < mh := hCond.resolve_left hltW
            simp only [hltW, ↓reduceIte, show min mh (mh + 1) = mh by omega, hlh] at hk
            cases minH' with
            | none =>
              dsimp only at hk
              by_cases hlt' : lh' < mh + 1
              · simp only [hlt', ↓reduceIte, GenCombinePC.coord.injEq, GenCoordPhase.stHead.injEq] at hk; omega
              · simp [hlt'] at hk
            | some m =>
              dsimp only at hk
              by_cases hlt' : lh' < min m (mh + 1)
              · simp only [hlt', ↓reduceIte, GenCombinePC.coord.injEq, GenCoordPhase.stHead.injEq] at hk
                have hmEq : m = mh := by omega
                subst hmEq
                exact Or.inl ⟨lh', w0', hwLt, Or.inr ⟨Or.inr (by omega), Or.inl atPC⟩⟩
              · simp [hlt'] at hk
        | done | checkRet _ _ _ | ldTail _ | stSharedTail _ _ | scanRet _ _ _ | stHead _ =>
          simp [genCoordNext, Next.cursor, extWarpHead, extWarpRetired, extChannelTail, extSharedTail, extChannelHead] at h2
      · simp only [Function.update_self, hCoordNextEq] at h1
        exact absurd h1 (hCoordNonReady c s d phC _)
      · simp only [Function.update_self, hCoordNextEq] at h2
        cases phC with
        | stHead mh' =>
          simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at h2
          have hmh : mh' = mh := by
            have h1 := congrArg Emission.data h2.1
            simp only [AccessValue.store.injEq] at h1
            have h2' := congrArg readNatCell h1; simp only [readNatCell_of_nat] at h2'; exact h2'
          subst hmh; exact Or.inr (Or.inl atPC)
        | done | checkRet _ _ _ | ldTail _ | stSharedTail _ _ | scanRet _ _ _ | scanHead _ _ _ =>
          simp [genCoordNext, Next.cursor, extChannelHead, extWarpRetired, extChannelTail, extSharedTail, extWarpHead] at h2
    · rcases hat with ⟨lh, w0, hwLt, (h1 | ⟨h2, hG⟩) | ⟨hCond, h1 | ⟨h2, hG⟩⟩⟩ | (h1 | ⟨h2, hG⟩)
      · exact Or.inl ⟨lh, w0, hwLt, Or.inl (Or.inl (by simpa [v, Function.update_of_ne heq] using h1))⟩
      · exact Or.inl ⟨lh, w0, hwLt, Or.inl (Or.inr ⟨by simpa [v, Function.update_of_ne heq] using h2, hG⟩)⟩
      · exact Or.inl ⟨lh, w0, hwLt, Or.inr ⟨hCond, Or.inl (by simpa [v, Function.update_of_ne heq] using h1)⟩⟩
      · exact Or.inl ⟨lh, w0, hwLt, Or.inr ⟨hCond, Or.inr ⟨by simpa [v, Function.update_of_ne heq] using h2, hG⟩⟩⟩
      · exact Or.inr (Or.inl (by simpa [v, Function.update_of_ne heq] using h1))
      · exact Or.inr (Or.inr ⟨by simpa [v, Function.update_of_ne heq] using h2, hG⟩)
  · -- hSW: sender active phases `loadSrc b ∨ storeSlot b ∨ pubTail b`
    intro c s d b _ hat
    left
    by_cases heq : extSenderAgent c.val s.val d.val = a
    · obtain ⟨phS, rfl⟩ := hSenderInvPC c s d heq
      subst heq
      rcases hat with ⟨k, h0, h1 | ⟨h2, -⟩⟩ | ⟨k, h0, val, h1 | ⟨h2, -⟩⟩ | (h1 | ⟨h2, -⟩)
      · simp only [Function.update_self, hSenderNextEq] at h1; exact absurd h1 (hSenderNonReady c s d phS _)
      · simp only [Function.update_self, hSenderNextEq] at h2
        cases phS with
        | loadSrc b' k' h0' =>
          simp only [genSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at h2
          have hk := congrFun h2.2.2 []; simp at hk; obtain ⟨rfl, rfl, rfl⟩ := hk
          exact Or.inl ⟨k', h0', Or.inl atPC⟩
        | waitRoom b' =>
          by_cases hlt : b' * G.chunk < G.chCount c s d <;> simp [genSenderNext, hlt, Next.cursor] at h2
        | storeSlot _ _ _ _ | pubTail _ =>
          simp [genSenderNext, Next.cursor, extXAddr, extChannelSlot, extChannelTail] at h2
      · simp only [Function.update_self, hSenderNextEq] at h1; exact absurd h1 (hSenderNonReady c s d phS _)
      · simp only [Function.update_self, hSenderNextEq] at h2
        cases phS with
        | storeSlot b' k' h0' val' =>
          simp only [genSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at h2
          have hbEq : b' = b := by
            have hk := congrArg (fun pc => match pc with | .sender ph => genSenderPhaseB ph | _ => 0) (congrFun h2.2.2 [])
            simp only at hk
            split_ifs at hk <;> simp [genSenderPhaseB] at hk <;> exact hk
          subst hbEq
          exact Or.inr (Or.inl ⟨k', h0', val', Or.inl atPC⟩)
        | waitRoom b' =>
          by_cases hlt : b' * G.chunk < G.chCount c s d <;> simp [genSenderNext, hlt, Next.cursor] at h2
        | loadSrc _ _ _ | pubTail _ =>
          simp [genSenderNext, Next.cursor, extXAddr, extChannelSlot, extChannelTail] at h2
      · simp only [Function.update_self, hSenderNextEq] at h1; exact absurd h1 (hSenderNonReady c s d phS _)
      · simp only [Function.update_self, hSenderNextEq] at h2
        cases phS with
        | pubTail b' =>
          simp only [genSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at h2
          have hk := congrFun h2.2.2 []; simp at hk; subst hk
          exact Or.inr (Or.inr (Or.inl atPC))
        | waitRoom b' =>
          by_cases hlt : b' * G.chunk < G.chCount c s d <;> simp [genSenderNext, hlt, Next.cursor] at h2
        | loadSrc _ _ _ | storeSlot _ _ _ _ =>
          simp [genSenderNext, Next.cursor, extXAddr, extChannelSlot, extChannelTail] at h2
    · rcases hat with ⟨k, h0, h1 | ⟨h2, hG⟩⟩ | ⟨k, h0, val, h1 | ⟨h2, hG⟩⟩ | (h1 | ⟨h2, hG⟩)
      · exact Or.inl ⟨k, h0, Or.inl (by simpa [v, Function.update_of_ne heq] using h1)⟩
      · exact Or.inl ⟨k, h0, Or.inr ⟨by simpa [v, Function.update_of_ne heq] using h2, hG⟩⟩
      · exact Or.inr (Or.inl ⟨k, h0, val, Or.inl (by simpa [v, Function.update_of_ne heq] using h1)⟩)
      · exact Or.inr (Or.inl ⟨k, h0, val, Or.inr ⟨by simpa [v, Function.update_of_ne heq] using h2, hG⟩⟩)
      · exact Or.inr (Or.inr (Or.inl (by simpa [v, Function.update_of_ne heq] using h1)))
      · exact Or.inr (Or.inr (Or.inr ⟨by simpa [v, Function.update_of_ne heq] using h2, hG⟩))

private theorem gen_at_upd_ne_sender {G : GeneralCombineParams} {a : Agent} {c : Fin G.numChannels} {s d : Fin G.n}
    {m : DistState} {h : History} {p : List Outstanding} {pc : Agent → Option (Cursor GenCombinePC)}
    {pc' : GenCombinePC} {ph : GenSenderPhase}
    (hne : extSenderAgent c.val s.val d.val ≠ a) :
    genSenderAt G c s d { mem := m, history := h, pending := p, pc := Function.update pc a (some (.ready pc')) } ph →
    genSenderAt G c s d { mem := m, history := h, pending := p, pc := pc } ph := by
  rintro (h1 | ⟨h2, hG⟩)
  · exact Or.inl (by simpa [Function.update_of_ne hne] using h1)
  · exact Or.inr ⟨by simpa [Function.update_of_ne hne] using h2, hG⟩

private theorem gen_at_upd_ne_coord {G : GeneralCombineParams} {a : Agent} {c : Fin G.numChannels} {s d : Fin G.n}
    {m : DistState} {h : History} {p : List Outstanding} {pc : Agent → Option (Cursor GenCombinePC)}
    {pc' : GenCombinePC} {ph : GenCoordPhase}
    (hne : extCoordAgent c.val s.val d.val ≠ a) :
    genCoordAt G c s d { mem := m, history := h, pending := p, pc := Function.update pc a (some (.ready pc')) } ph →
    genCoordAt G c s d { mem := m, history := h, pending := p, pc := pc } ph := by
  rintro (h1 | ⟨h2, hG⟩)
  · exact Or.inl (by simpa [Function.update_of_ne hne] using h1)
  · exact Or.inr ⟨by simpa [Function.update_of_ne hne] using h2, hG⟩

private theorem gen_at_upd_ne_red {G : GeneralCombineParams} {a : Agent} {c : Fin G.numChannels} {s : Fin G.n}
    {w : Fin G.numRedWarps} {m : DistState} {h : History} {p : List Outstanding}
    {pc : Agent → Option (Cursor GenCombinePC)} {pc' : GenCombinePC} {ph : GenRedPhase}
    (hne : extRedAgent c.val s.val w.val ≠ a) :
    genRedAt G c s w { mem := m, history := h, pending := p, pc := Function.update pc a (some (.ready pc')) } ph →
    genRedAt G c s w { mem := m, history := h, pending := p, pc := pc } ph := by
  rintro (h1 | ⟨h2, hG⟩)
  · exact Or.inl (by simpa [Function.update_of_ne hne] using h1)
  · exact Or.inr ⟨by simpa [Function.update_of_ne hne] using h2, hG⟩

private theorem gen_occ_access_mem {a : Agent} {em : Emission} {p : Addr} {kd : AccessKind} {m : Mode} :
    (Occurrence.issued a em).access p kd m ↔ (kd, p, m) ∈ em.event.accesses := Iff.rfl

private theorem genHBInv_step_fire_sender {G : GeneralCombineParams}
    {back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)} {σ₀ : DistState}
    {u : Config GenCombinePC} {c0 : Fin G.numChannels} {s0 d0 : Fin G.n}
    {em : Emission} {t : List Emission} {k : List (Option MemCell) → GenCombinePC}
    {final : Machine} {vals : List (Option MemCell)}
    (hInv : GenExecInv G back false false false σ₀ u)
    (hH : GenHBInv G u)
    (atPC : u.pc (extSenderAgent c0.val s0.val d0.val) = some (.waiting em t k))
    (hevs : FireGroup (generalCombineS4Launch G) (extSenderAgent c0.val s0.val d0.val)
      u.toMachine (em :: t) final vals) :
    GenHBInv G
      { mem := final.mem
        history := final.history
        pending := final.pending
        pc := Function.update u.pc (extSenderAgent c0.val s0.val d0.val) (some (.ready (k vals))) } := by
  rcases hInv.sender c0 s0 d0 with ⟨oS, hpcS, -, hBodyS⟩
  cases oS with
  | none => rw [hpcS] at atPC; cases atPC
  | some phS =>
    rcases hpcS with hRd | ⟨hW, hGS⟩
    · rw [hRd] at atPC; cases atPC
    · rw [atPC] at hW
      cases phS with
      | waitRoom b =>
        simp only [genSenderWaitingGuard] at hGS
        simp only [genSenderNext, hGS, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
        obtain ⟨rfl, rfl, rfl⟩ := hW
        cases hevs with
        | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
          cases hrest; cases hfire with
          | wait _ _ _ _ _ old hRead hCmp =>
            obtain ⟨mHead, hmHead⟩ := hInv.mem_head c0 s0 d0
            have hOld : mHead = old := by
              simp only [Machine.count?, hmHead, MemCell.readAs_of_same, Option.some.injEq] at hRead
              exact hRead
            subst hOld
            have hHeadEq : readNatCell (u.mem.cell (extChannelHead c0.val s0.val d0.val)) = mHead := by
              rw [hmHead, readNatCell_of_nat]
            have hBound : G.chChunkEnd c0 s0 d0 b ≤ mHead + G.cap := by
              dsimp [Cmp.holds] at hCmp; omega
            have hWT : GenAccessWellTyped G (.issued (extSenderAgent c0.val s0.val d0.val)
                ⟨extSenderAgent c0.val s0.val d0.val,
                  .wait (.word (extChannelHead c0.val s0.val d0.val)) .ge (G.chChunkEnd c0 s0 d0 b - G.cap) (.atomic .sys .acquire),
                  .noValue⟩) := by
              intro p kd m ha
              simp [gen_occ_access_mem, Event.accesses] at ha
              obtain ⟨rfl, rfl, rfl⟩ := ha
              exact .sysSync (Or.inr (by simp [extChannelHead])) .acquire rfl
            have hNoSlot : ∀ c s d sl h kd m, ¬ (Occurrence.issued (extSenderAgent c0.val s0.val d0.val)
                ⟨extSenderAgent c0.val s0.val d0.val,
                  .wait (.word (extChannelHead c0.val s0.val d0.val)) .ge (G.chChunkEnd c0 s0 d0 b - G.cap) (.atomic .sys .acquire),
                  .noValue⟩).access (extChannelSlot G.cap G.hidden c s d sl h) kd m := by
              intro c s d sl h kd m ha; simp [gen_occ_access_mem, Event.accesses] at ha
              have := congrArg Addr.region ha.2.1; simp [extChannelSlot, extChannelHead] at this
            have hNoWrite : ∀ q kd m, (Occurrence.issued (extSenderAgent c0.val s0.val d0.val)
                ⟨extSenderAgent c0.val s0.val d0.val,
                  .wait (.word (extChannelHead c0.val s0.val d0.val)) .ge (G.chChunkEnd c0 s0 d0 b - G.cap) (.atomic .sys .acquire),
                  .noValue⟩).access q kd m → kd.writes = false := by
              intro q kd m ha; simp [gen_occ_access_mem, Event.accesses] at ha; rw [ha.1]; rfl
            refine genHBInv_snoc_nonSlot hH rfl hWT hNoSlot (fun _ _ _ => le_refl _) (fun _ _ _ => le_refl _)
              (fun _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩)
              (fun c s d _ _ _ hat => Or.inl (gen_at_upd_ne_coord (extSenderAgent_ne_coord c0.val s0.val d0.val c.val s.val d.val).symm hat))
              (fun _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩)
              (fun c s d w sl ⟨t', h0', acc', sh', e', hh0', hm', hat⟩ =>
                Or.inl ⟨t', h0', acc', sh', e', hh0', hm',
                  gen_at_upd_ne_red (extSenderAgent_ne_red c0.val s0.val d0.val c.val s.val w.val).symm hat⟩)
              (fun _ _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩)
              (fun _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩)
              (fun c s d w ⟨lh, w0, hwLt, hat⟩ =>
                Or.inl ⟨lh, w0, hwLt, hat.elim
                  (fun h => Or.inl (gen_at_upd_ne_coord (extSenderAgent_ne_coord c0.val s0.val d0.val c.val s.val d.val).symm h))
                  (fun h => Or.inr (gen_at_upd_ne_coord (extSenderAgent_ne_coord c0.val s0.val d0.val c.val s.val d.val).symm h))⟩)
              (fun c s d w mh _ hat =>
                Or.inl (hat.elim
                  (fun ⟨lh, w0, hwLt, h⟩ => Or.inl ⟨lh, w0, hwLt, h.elim
                    (fun h1 => Or.inl (gen_at_upd_ne_coord (extSenderAgent_ne_coord c0.val s0.val d0.val c.val s.val d.val).symm h1))
                    (fun ⟨hc, h2⟩ => Or.inr ⟨hc, gen_at_upd_ne_coord (extSenderAgent_ne_coord c0.val s0.val d0.val c.val s.val d.val).symm h2⟩)⟩)
                  (fun h => Or.inr (gen_at_upd_ne_coord (extSenderAgent_ne_coord c0.val s0.val d0.val c.val s.val d.val).symm h))))
              (fun _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩) ?_
            intro c s d b' hcap hat
            by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
            · rcases hEq with ⟨rfl, rfl, rfl⟩
              have hbEq : b' = b := by
                rcases hat with ⟨k1, h1, hat1⟩ | ⟨k1, h1, val1, hat1⟩ | hat1
                · have hE := genSenderAt_upd_self hat1; injection hE with h1; injection h1 with hb; exact hb.symm
                · have hE := genSenderAt_upd_self hat1; injection hE with h1; cases h1
                · have hE := genSenderAt_upd_self hat1; injection hE with h1; cases h1
              subst hbEq
              right
              have hHeadPos : 0 < readNatCell (u.mem.cell (extChannelHead c.val s.val d.val)) := by omega
              obtain ⟨i, hi, x, hix, hxe, hnw, hord⟩ := hH.headHB c s d hHeadPos
              refine ⟨u.history.length, by simp, .issued (extSenderAgent c.val s.val d.val)
                ⟨extSenderAgent c.val s.val d.val,
                  .wait (.word (extChannelHead c.val s.val d.val)) .ge (G.chChunkEnd c s d b' - G.cap) (.atomic .sys .acquire),
                  .noValue⟩, by simp, rfl, fun w k1 h hk1 hk2 j y kd mo hjy hpy hay => ?_⟩
              rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
              · have hSTLe : readNatCell (u.mem.cell (extSharedTail c.val s.val d.val)) ≤ k1 := by
                  have h1 := hInv.st_le_tail c s d
                  dsimp at hBodyS; omega
                have hPrev := genSimpleHB_append
                  (hord w k1 h hSTLe (by omega) j y kd mo hjy' hpy hay)
                  (.issued (extSenderAgent c.val s.val d.val)
                    ⟨extSenderAgent c.val s.val d.val,
                      .wait (.word (extChannelHead c.val s.val d.val)) .ge (G.chChunkEnd c s d b' - G.cap) (.atomic .sys .acquire),
                      .noValue⟩)
                have hSync : GenSimpleHB (generalCombineS4Launch G)
                    (u.history ++ [.issued (extSenderAgent c.val s.val d.val)
                      ⟨extSenderAgent c.val s.val d.val,
                        .wait (.word (extChannelHead c.val s.val d.val)) .ge (G.chChunkEnd c s d b' - G.cap) (.atomic .sys .acquire),
                        .noValue⟩])
                    (extChannelSlot G.cap G.hidden c.val s.val d.val (k1 % G.cap) h.val) i u.history.length :=
                  genSimpleHB_sync hi hix hxe rfl rfl hnw genSyncEdge_sys_wait
                exact Relation.TransGen.trans hPrev hSync
              · exact absurd hay (hNoSlot _ _ _ _ _ _ _)
            · have hne : extSenderAgent c.val s.val d.val ≠ extSenderAgent c0.val s0.val d0.val := fun hA =>
                hEq (by obtain ⟨h1, h2, h3⟩ := extSenderAgent_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
              exact Or.inl (hat.elim
                (fun ⟨k1, h1, h⟩ => Or.inl ⟨k1, h1, gen_at_upd_ne_sender hne h⟩)
                (fun h => h.elim
                  (fun ⟨k1, h1, val1, h2⟩ => Or.inr (Or.inl ⟨k1, h1, val1, gen_at_upd_ne_sender hne h2⟩))
                  (fun h2 => Or.inr (Or.inr (gen_at_upd_ne_sender hne h2)))))
      | loadSrc b k0 h0 =>
        simp only [genSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
        obtain ⟨rfl, rfl, rfl⟩ := hW
        cases hevs with
        | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
          cases hrest; cases hfire with
          | load =>
            have hWT : GenAccessWellTyped G (.issued (extSenderAgent c0.val s0.val d0.val)
                ⟨extSenderAgent c0.val s0.val d0.val,
                  .access .load (extXAddr G.hidden d0.val (G.off c0 s0 d0 + k0) h0) .plain, .noValue⟩) := by
              intro p kd m ha; simp [gen_occ_access_mem, Event.accesses] at ha
              obtain ⟨rfl, rfl, rfl⟩ := ha
              exact .readOnly (Or.inl (by simp [extXAddr])) rfl
            have hNoSlot : ∀ c s d sl h kd m, ¬ (Occurrence.issued (extSenderAgent c0.val s0.val d0.val)
                ⟨extSenderAgent c0.val s0.val d0.val,
                  .access .load (extXAddr G.hidden d0.val (G.off c0 s0 d0 + k0) h0) .plain, .noValue⟩).access
                (extChannelSlot G.cap G.hidden c s d sl h) kd m := by
              intro c s d sl h kd m ha; simp [gen_occ_access_mem, Event.accesses] at ha
              have := congrArg Addr.region ha.2.1; simp [extChannelSlot, extXAddr] at this
            have hNoWrite : ∀ q kd m, (Occurrence.issued (extSenderAgent c0.val s0.val d0.val)
                ⟨extSenderAgent c0.val s0.val d0.val,
                  .access .load (extXAddr G.hidden d0.val (G.off c0 s0 d0 + k0) h0) .plain, .noValue⟩).access q kd m →
                kd.writes = false := by
              intro q kd m ha; simp [gen_occ_access_mem, Event.accesses] at ha; rw [ha.1]; rfl
            refine genHBInv_snoc_nonSlot hH rfl hWT hNoSlot (fun _ _ _ => le_refl _) (fun _ _ _ => le_refl _)
              (fun _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩)
              (fun c s d _ _ _ hat => Or.inl (gen_at_upd_ne_coord (extSenderAgent_ne_coord c0.val s0.val d0.val c.val s.val d.val).symm hat))
              (fun _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩)
              (fun c s d w sl ⟨t', h0', acc', sh', e', hh0', hm', hat⟩ =>
                Or.inl ⟨t', h0', acc', sh', e', hh0', hm',
                  gen_at_upd_ne_red (extSenderAgent_ne_red c0.val s0.val d0.val c.val s.val w.val).symm hat⟩)
              (fun _ _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩)
              (fun _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩)
              (fun c s d w ⟨lh, w0, hwLt, hat⟩ =>
                Or.inl ⟨lh, w0, hwLt, hat.elim
                  (fun h => Or.inl (gen_at_upd_ne_coord (extSenderAgent_ne_coord c0.val s0.val d0.val c.val s.val d.val).symm h))
                  (fun h => Or.inr (gen_at_upd_ne_coord (extSenderAgent_ne_coord c0.val s0.val d0.val c.val s.val d.val).symm h))⟩)
              (fun c s d w mh _ hat =>
                Or.inl (hat.elim
                  (fun ⟨lh, w0, hwLt, h⟩ => Or.inl ⟨lh, w0, hwLt, h.elim
                    (fun h1 => Or.inl (gen_at_upd_ne_coord (extSenderAgent_ne_coord c0.val s0.val d0.val c.val s.val d.val).symm h1))
                    (fun ⟨hc, h2⟩ => Or.inr ⟨hc, gen_at_upd_ne_coord (extSenderAgent_ne_coord c0.val s0.val d0.val c.val s.val d.val).symm h2⟩)⟩)
                  (fun h => Or.inr (gen_at_upd_ne_coord (extSenderAgent_ne_coord c0.val s0.val d0.val c.val s.val d.val).symm h))))
              (fun _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩) ?_
            intro c s d b' _ hat
            left
            by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
            · rcases hEq with ⟨rfl, rfl, rfl⟩
              have hbEq : b' = b := by
                rcases hat with ⟨k1, h1, hat1⟩ | ⟨k1, h1, val1, hat1⟩ | hat1
                · have hE := genSenderAt_upd_self hat1; injection hE with h1; cases h1
                · have hE := genSenderAt_upd_self hat1; injection hE with h1; injection h1 with hb; exact hb.symm
                · have hE := genSenderAt_upd_self hat1; injection hE with h1; cases h1
              subst hbEq
              exact Or.inl ⟨k0, h0, Or.inr ⟨atPC, trivial⟩⟩
            · have hne : extSenderAgent c.val s.val d.val ≠ extSenderAgent c0.val s0.val d0.val := fun hA =>
                hEq (by obtain ⟨h1, h2, h3⟩ := extSenderAgent_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
              exact hat.elim
                (fun ⟨k1, h1, h⟩ => Or.inl ⟨k1, h1, gen_at_upd_ne_sender hne h⟩)
                (fun h => h.elim
                  (fun ⟨k1, h1, val1, h2⟩ => Or.inr (Or.inl ⟨k1, h1, val1, gen_at_upd_ne_sender hne h2⟩))
                  (fun h2 => Or.inr (Or.inr (gen_at_upd_ne_sender hne h2))))
      | storeSlot b k0 h0 val =>
        -- SLOT WRITE: proves `slotOrd` via `noReadBefore` (k0 < cap) or `senderWaitHB` (cap ≤ k0),
        -- and preserves all other fields via modulo disjointness (`r < k0 < r + cap → r % cap ≠ k0 % cap`).
        simp only [genSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
        obtain ⟨rfl, rfl, rfl⟩ := hW
        cases hevs with
        | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
          cases hrest; cases hfire with
          | store =>
            rcases hBodyS with ⟨hk0Lo, hk0Hi, hh0, hTailEq, hChunkBd, -⟩
            let pSlot := extChannelSlot G.cap G.hidden c0.val s0.val d0.val (k0 % G.cap) h0
            let occ : Occurrence := .issued (extSenderAgent c0.val s0.val d0.val)
              ⟨extSenderAgent c0.val s0.val d0.val, .access .store pSlot .plain, .store (MemCell.real val)⟩
            have hPut : (generalCombineS4Launch G).cells.put u.mem pSlot (MemCell.real val) =
                u.mem.putCell pSlot (MemCell.real val) := rfl
            have hNeReg : ∀ q : Addr, q.region ≠ "channel_x_buffers" →
                (u.mem.putCell pSlot (MemCell.real val)).cell q = u.mem.cell q :=
              fun q hne => putCell_ne_region u.mem _ hne
            have hNoWriteCtrl : ∀ q : Addr, q.region ≠ "channel_x_buffers" →
                ∀ kd m, occ.access q kd m → kd.writes = false := by
              intro q hne kd m ha
              simp [occ, gen_occ_access_mem, Event.accesses] at ha
              exact absurd (by rw [ha.2.1]; simp [pSlot, extChannelSlot]) hne
            have hOccNotRed : ∀ c s w, occ.program? ≠ some (extRedAgent c s w) := by
              intro c s w hEq; simp only [occ, Occurrence.program?, Option.some.injEq] at hEq
              exact extSenderAgent_ne_red _ _ _ _ _ _ hEq
            have hWT : GenAccessWellTyped G occ := by
              intro p kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha
              obtain ⟨rfl, rfl, rfl⟩ := ha
              exact .slot c0 s0 d0 ⟨k0 % G.cap, Nat.mod_lt _ G.cap_pos⟩ ⟨h0, hh0⟩ rfl rfl (Or.inl ⟨rfl, rfl⟩)
            have hNoSlotCollision : ∀ (c : Fin G.numChannels) (s d : Fin G.n) (r : Nat) (h : Fin G.hidden),
                readNatCell (u.mem.cell (extChannelHead c.val s.val d.val)) ≤ r →
                r < readNatCell (u.mem.cell (extChannelTail c.val s.val d.val)) →
                ∀ kd mo, ¬ occ.access (extChannelSlot G.cap G.hidden c.val s.val d.val (r % G.cap) h.val) kd mo := by
              intro c s d r h hHeadLe hrLt kd mo ha
              simp [occ, gen_occ_access_mem, Event.accesses] at ha
              obtain ⟨hEqc, hEqs, hEqd, hEqsl, -⟩ := extChannelSlot_inj h.isLt hh0 ha.2.1
              have hc : c = c0 := Fin.ext hEqc; have hs : s = s0 := Fin.ext hEqs; have hd : d = d0 := Fin.ext hEqd
              subst hc; subst hs; subst hd
              have hk0LtCnt : k0 < G.chCount c s d := lt_of_lt_of_le hk0Hi (G.chChunkEnd_le_count c s d b)
              have hrLtK0 : r < k0 := by omega
              have hk0LtRCap : k0 < r + G.cap := by omega
              exact genSlot_ne_mod G.cap_pos hrLtK0 hk0LtRCap hEqsl
            refine
              { wellTyped := fun k' z hkz => by
                  rcases genGetElem?_snoc_cases hkz with ⟨_, hkz'⟩ | ⟨_, rfl⟩
                  · exact hH.wellTyped k' z hkz'
                  · exact hWT
                slotOrd := fun c s d sl h i j x y kd1 kd2 m1 m2 hij hix hjy hax hay hw => by
                  rcases genGetElem?_snoc_cases hix with ⟨hiLt, hix'⟩ | ⟨rfl, rfl⟩
                  · rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨rfl, rfl⟩
                    · exact genSimpleHB_append (hH.slotOrd c s d sl h i j x y kd1 kd2 m1 m2 hij hix' hjy' hax hay hw) occ
                    · simp [gen_occ_access_mem, Event.accesses] at hay
                      obtain ⟨hEqc, hEqs, hEqd, hEqsl, -⟩ := extChannelSlot_inj h.isLt hh0 hay.2.1
                      have hc : c = c0 := Fin.ext hEqc; have hs : s = s0 := Fin.ext hEqs; have hd : d = d0 := Fin.ext hEqd
                      subst hc; subst hs; subst hd
                      cases hH.wellTyped i x hix' _ kd1 m1 hax with
                      | readOnly hreg _ => rcases hreg with h1 | h1 <;> simp [extChannelSlot] at h1
                      | sysSync hreg _ _ => rcases hreg with h1 | h1 <;> simp [extChannelSlot] at h1
                      | ctaSync _ _ hreg _ _ _ _ => rcases hreg with h1 | h1 | h1 <;> simp [extChannelSlot] at h1
                      | recvOut _ _ _ hp _ => have := congrArg Addr.region hp; simp [extChannelSlot, extRecvOut] at this
                      | slot c1 s1 d1 sl1 h1 hp1 _ hprog1 =>
                        obtain ⟨hc1, hs1, hd1, -, -⟩ := extChannelSlot_inj h.isLt h1.isLt hp1
                        have hc1' : c1 = c := Fin.ext hc1.symm; have hs1' : s1 = s := Fin.ext hs1.symm; have hd1' : d1 = d := Fin.ext hd1.symm
                        cases hc1'; cases hs1'; cases hd1'
                        rcases hprog1 with ⟨hpx, _⟩ | ⟨w, hpx, _⟩
                        · exact genSimpleHB_po hiLt hix' hpx rfl
                        · by_cases hk0Cap : k0 < G.cap
                          · exfalso
                            have hSTLe : readNatCell (u.mem.cell (extSharedTail c.val s.val d.val)) ≤ k0 := by
                              have h1 := hInv.st_le_tail c s d
                              have h2 := lt_of_lt_of_le hk0Hi (G.chChunkEnd_le_count c s d b)
                              omega
                            exact hH.noReadBefore c s d w k0 h hSTLe hk0Cap i x kd1 m1 hix' hpx
                              (by rwa [← hEqsl])
                          · have hCapLt : G.cap < G.chChunkEnd c s d b := by omega
                            obtain ⟨iS, hiS, xS, hixS, hpxS, hordS⟩ :=
                              hH.senderWaitHB c s d b hCapLt (Or.inr (Or.inl ⟨k0, h0, val, Or.inr ⟨atPC, trivial⟩⟩))
                            have h1 := genSimpleHB_append (hordS w k0 h hk0Lo hk0Hi i x kd1 m1 hix' hpx (by rwa [← hEqsl])) occ
                            have h2 := genSimpleHB_po (l := generalCombineS4Launch G)
                              (p := extChannelSlot G.cap G.hidden c.val s.val d.val sl.val h.val) (y := occ) hiS hixS hpxS rfl
                            exact Relation.TransGen.trans h1 h2
                  · exfalso
                    have hjLt := (List.getElem?_eq_some_iff.mp hjy).1
                    simp at hjLt; omega
                noReadBefore := fun c s d w k' h hst hk' j y kd mo hjy hpy hay => by
                  dsimp only at hst
                  rw [hPut, hNeReg _ (by simp [extSharedTail])] at hst
                  rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                  · exact hH.noReadBefore c s d w k' h hst hk' j y kd mo hjy' hpy hay
                  · exact hOccNotRed _ _ _ hpy
                tailHB := fun c s d hpos => by
                  dsimp only at hpos ⊢
                  rw [hPut, hNeReg _ (by simp [extChannelTail])] at hpos
                  obtain ⟨i, hi, x, hix, hxe, hnw, hord⟩ := hH.tailHB c s d hpos
                  refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hxe,
                    genNoWriteAfter_append hnw (hNoWriteCtrl _ (by simp [extChannelTail])),
                    fun r h hHead hr j y kd mo hjy hpy hay => ?_⟩
                  rw [hPut, hNeReg _ (by simp [extChannelHead])] at hHead
                  rw [hPut, hNeReg _ (by simp [extChannelTail])] at hr
                  rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                  · exact genSimpleHB_append (hord r h hHead hr j y kd mo hjy' hpy hay) occ
                  · exact absurd hay (hNoSlotCollision c s d r h hHead hr kd mo)
                coordTailHB := fun c s d lh nt hpos hat => by
                  have hat' := gen_at_upd_ne_coord (extSenderAgent_ne_coord c0.val s0.val d0.val c.val s.val d.val).symm hat
                  obtain ⟨i, hi, x, hix, hpx, hord⟩ := hH.coordTailHB c s d lh nt hpos hat'
                  refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hpx,
                    fun r h hHead hr j y kd mo hjy hpy hay => ?_⟩
                  dsimp only at hHead
                  rw [hPut, hNeReg _ (by simp [extChannelHead])] at hHead
                  rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                  · exact genSimpleHB_append (hord r h hHead hr j y kd mo hjy' hpy hay) occ
                  · -- From `hInv.coord c s d`, `nt ≤ mTail`, so `r < nt ≤ mTail` → no slot collision!
                    have hNtLeTail : nt ≤ readNatCell (u.mem.cell (extChannelTail c.val s.val d.val)) := by
                      rcases hInv.coord c s d with ⟨oC, hpcC, hBodyC⟩
                      cases oC with
                      | none =>
                        rcases hat' with h1 | ⟨h2, -⟩
                        · rw [hpcC] at h1; cases h1
                        · rw [hpcC] at h2; cases h2
                      | some phC =>
                        have hEqPh : phC = .stSharedTail lh nt := by
                          rcases hpcC with hRd | ⟨hW1, hG1⟩
                          · exact genCoordAt_ready_inj hRd hat'
                          · rcases hat' with hRd2 | ⟨hW2, -⟩
                            · rw [hRd2] at hW1; cases phC with
                              | done => cases hG1
                              | _ => simp [genCoordNext, Next.cursor] at hW1
                            · rw [hW1] at hW2; cases phC with
                              | stSharedTail lh1 nt1 =>
                                simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW2
                                have hnt : nt1 = nt := by
                                  have h1 := congrArg Emission.data hW2.1
                                  simp only [AccessValue.store.injEq] at h1
                                  have h2' := congrArg readNatCell h1; simp only [readNatCell_of_nat] at h2'; exact h2'
                                have hlh : lh1 = lh := by
                                  have := congrFun hW2.2.2 []; simp at this; exact this
                                rw [hlh, hnt]
                              | done => cases hG1
                              | _ => simp [genCoordNext, Next.cursor, extSharedTail, extWarpRetired, extChannelTail, extWarpHead, extChannelHead] at hW2
                        subst hEqPh; exact hBodyC.2.2
                    exact absurd hay (hNoSlotCollision c s d r h hHead (lt_of_lt_of_le hr hNtLeTail) kd mo)
                sharedTailHB := fun c s d hpos => by
                  dsimp only at hpos ⊢
                  rw [hPut, hNeReg _ (by simp [extSharedTail])] at hpos
                  obtain ⟨i, hi, x, hix, hxe, hnw, hord⟩ := hH.sharedTailHB c s d hpos
                  refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hxe,
                    genNoWriteAfter_append hnw (hNoWriteCtrl _ (by simp [extSharedTail])),
                    fun r h hHead hr j y kd mo hjy hpy hay => ?_⟩
                  rw [hPut, hNeReg _ (by simp [extChannelHead])] at hHead
                  rw [hPut, hNeReg _ (by simp [extSharedTail])] at hr
                  rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                  · exact genSimpleHB_append (hord r h hHead hr j y kd mo hjy' hpy hay) occ
                  · exact absurd hay (hNoSlotCollision c s d r h hHead (lt_of_lt_of_le hr (hInv.st_le_tail c s d)) kd mo)
                redWaitHB := fun c s d w sl ⟨t', h0', acc', sh', e', hh0', hm', hat⟩ => by
                  have hat' := gen_at_upd_ne_red (extSenderAgent_ne_red c0.val s0.val d0.val c.val s.val w.val).symm hat
                  obtain ⟨i, hi, x, hix, hpx, hord⟩ := hH.redWaitHB c s d w sl ⟨t', h0', acc', sh', e', hh0', hm', hat'⟩
                  refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hpx,
                    fun h j y kd mo hjy hpy hay => ?_⟩
                  rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                  · exact genSimpleHB_append (hord h j y kd mo hjy' hpy hay) occ
                  · -- From `hInv.red c s w`, `e'.toNat = chPos c s d t'` lies in `[mHead, mST) ⊆ [mHead, mTail)`, no collision!
                    have hBounds : readNatCell (u.mem.cell (extChannelHead c.val s.val d.val)) ≤ e'.toNat ∧
                        e'.toNat < readNatCell (u.mem.cell (extChannelTail c.val s.val d.val)) := by
                      rcases hInv.red c s w with ⟨oR, hpcR, hRet, -, -, hBodyR⟩
                      cases oR with
                      | none =>
                        rcases hat' with h1 | ⟨h2, -⟩
                        · rw [hpcR] at h1; cases h1
                        · rw [hpcR] at h2; cases h2
                      | some phR =>
                        cases phR with
                        | loadSlot t1 d1 h1 acc1 sh1 e1 =>
                          rcases hBodyR with ⟨hLo1, hW1, hh1, hHi1, hd1, he1Eq, he10, hST1, hwh1, hsh1, hacc1⟩
                          have hEqSl : e1.toNat % G.cap = e'.toNat % G.cap ∧ d1 = d.val := by
                            rcases hpcR with hRd | ⟨hW', -⟩
                            · have hE := genRedAt_ready_inj hRd hat'; injection hE with _ hdE _ _ _ heE; exact ⟨by rw [heE], hdE⟩
                            · rcases hat' with hRd' | ⟨hW'', -⟩
                              · rw [hRd'] at hW'; simp [genRedNext, Next.cursor] at hW'
                              · rw [hW'] at hW''; simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW''
                                have hA := congrArg Emission.event hW''.1; simp only [Event.access.injEq] at hA
                                obtain ⟨-, -, hdE, hslE, -⟩ := extChannelSlot_inj hh1 hh0' hA.2.1
                                exact ⟨hslE, hdE⟩
                          -- Wait: even if `e1` and `e'` only agree mod `cap`, `e1.toNat` ALREADY gives the exact slot `sl`!
                          have hHt1 : t1 < G.T := Nat.lt_of_lt_of_le hHi1 (G.chTokenEnd_le_T c)
                          have hRt1 : ⟨d1, hd1⟩ ∈ G.R.dest s ⟨t1, hHt1⟩ :=
                            (G.chSendHead_nonneg c s ⟨t1, hHt1⟩ ⟨d1, hd1⟩).mp (he1Eq ▸ he10)
                          have hPosEq : e1.toNat = G.chPos c s ⟨d1, hd1⟩ t1 := by
                            rw [he1Eq]; exact G.chSendHead_toNat c s ⟨t1, hHt1⟩ ⟨d1, hd1⟩ hRt1
                          have hHeadLe1 : readNatCell (u.mem.cell (extChannelHead c.val s.val d1)) ≤ G.chPos c s ⟨d1, hd1⟩ t1 :=
                            genRed_head_le_chPos_of_not_released (back := back) (oR := some (.loadSlot t1 d1 h1 acc1 sh1 e1))
                              c s ⟨d1, hd1⟩ w (hInv.head_le_wh c s ⟨d1, hd1⟩ w) hRet
                              ⟨hLo1, hW1, hh1, hHi1, hd1, he1Eq, he10, hST1, hwh1, hsh1, hacc1⟩ hLo1 hHi1 hW1 hRt1 (le_refl t1)
                          have hdFin : (⟨d1, hd1⟩ : Fin G.n) = d := Fin.ext hEqSl.2
                          subst hdFin
                          exfalso
                          have hNoCol := hNoSlotCollision c s ⟨d1, hd1⟩ e1.toNat h
                            (by rw [hPosEq]; exact hHeadLe1)
                            (lt_of_lt_of_le (by rw [hPosEq]; exact hST1) (hInv.st_le_tail c s ⟨d1, hd1⟩))
                            kd mo
                          apply hNoCol
                          simpa [hEqSl.1, hm'] using hay
                        | loadSH t1 d1 _ _ =>
                          exfalso
                          rcases hpcR with hRd | ⟨hW', hG'⟩
                          · have := genRedAt_ready_inj hRd hat'; cases this
                          · rcases hat' with hRd' | ⟨hW'', -⟩
                            · rw [hRd'] at hW'; simp [genRedWaitingGuard] at hG'; simp [genRedNext, hG', Next.cursor] at hW'
                            · rw [hW'] at hW''; simp [genRedWaitingGuard] at hG'
                              simp [genRedNext, hG', Next.cursor, extSendHeadAddr, extChannelSlot] at hW''
                        | done =>
                          exfalso
                          rcases hpcR with hRd | ⟨-, hG'⟩
                          · have := genRedAt_ready_inj hRd hat'; cases this
                          · cases hG'
                        | waitST _ _ _ _ _ | storeOut _ _ _ _ | storeWH _ _ _ | retire =>
                          exfalso
                          rcases hpcR with hRd | ⟨hW', -⟩
                          · have := genRedAt_ready_inj hRd hat'; cases this
                          · rcases hat' with hRd' | ⟨hW'', -⟩
                            · rw [hRd'] at hW'; simp [genRedNext, Next.cursor] at hW'
                            · rw [hW'] at hW''
                              simp [genRedNext, Next.cursor, extChannelSlot, extSharedTail, extRecvOut, extWarpHead, extWarpRetired] at hW''
                    exact absurd hay (by rw [← hm']; exact hNoSlotCollision c s d e'.toNat h hBounds.1 hBounds.2 kd mo)
                warpHeadHB := fun c s d w hpos => by
                  dsimp only at hpos ⊢
                  rw [hPut, hNeReg _ (by simp [extWarpHead])] at hpos
                  obtain ⟨i, hi, x, hix, hxe, hnw, hord⟩ := hH.warpHeadHB c s d w hpos
                  refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hxe,
                    genNoWriteAfter_append hnw (hNoWriteCtrl _ (by simp [extWarpHead])),
                    fun k' h hst hk' j y kd mo hjy hpy hay => ?_⟩
                  rw [hPut, hNeReg _ (by simp [extSharedTail])] at hst
                  rw [hPut, hNeReg _ (by simp [extWarpHead])] at hk'
                  rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                  · exact genSimpleHB_append (hord k' h hst hk' j y kd mo hjy' hpy hay) occ
                  · exact absurd hpy (hOccNotRed _ _ _)
                warpRetiredHB := fun c s w h1 => by
                  dsimp only at h1 ⊢
                  rw [hPut, hNeReg _ (by simp [extWarpRetired])] at h1
                  obtain ⟨i, hi, x, hix, hxe, hnw, hord⟩ := hH.warpRetiredHB c s w h1
                  refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hxe,
                    genNoWriteAfter_append hnw (hNoWriteCtrl _ (by simp [extWarpRetired])),
                    fun d sl h j y kd mo hjy hpy hay => ?_⟩
                  rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                  · exact genSimpleHB_append (hord d sl h j y kd mo hjy' hpy hay) occ
                  · exact absurd hpy (hOccNotRed _ _ _)
                coordScanRetHB := fun c s d w ⟨lh, w0, hwLt, hat⟩ => by
                  have hat' := hat.elim
                    (fun h => Or.inl (gen_at_upd_ne_coord (extSenderAgent_ne_coord c0.val s0.val d0.val c.val s.val d.val).symm h))
                    (fun h => Or.inr (gen_at_upd_ne_coord (extSenderAgent_ne_coord c0.val s0.val d0.val c.val s.val d.val).symm h))
                  obtain ⟨i, hi, x, hix, hpx, hord⟩ := hH.coordScanRetHB c s d w ⟨lh, w0, hwLt, hat'⟩
                  refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hpx,
                    fun sl h j y kd mo hjy hpy hay => ?_⟩
                  rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                  · exact genSimpleHB_append (hord sl h j y kd mo hjy' hpy hay) occ
                  · exact absurd hpy (hOccNotRed _ _ _)
                coordScanMinHB := fun c s d w mh hpos hat => by
                  have hat' : ((∃ lh w0, w.val < w0 ∧ (genCoordAt G c s d u (.scanRet lh w0 (some mh)) ∨
                      ((w0 + 1 < G.numRedWarps ∨ lh < mh) ∧ genCoordAt G c s d u (.scanHead lh w0 (some mh))))) ∨
                      genCoordAt G c s d u (.stHead mh)) := by
                    rcases hat with ⟨lh, w0, hwLt, h1 | ⟨hc, h2⟩⟩ | h
                    · exact Or.inl ⟨lh, w0, hwLt, Or.inl (gen_at_upd_ne_coord (extSenderAgent_ne_coord c0.val s0.val d0.val c.val s.val d.val).symm h1)⟩
                    · exact Or.inl ⟨lh, w0, hwLt, Or.inr ⟨hc, gen_at_upd_ne_coord (extSenderAgent_ne_coord c0.val s0.val d0.val c.val s.val d.val).symm h2⟩⟩
                    · exact Or.inr (gen_at_upd_ne_coord (extSenderAgent_ne_coord c0.val s0.val d0.val c.val s.val d.val).symm h)
                  obtain ⟨i, hi, x, hix, hpx, hord⟩ := hH.coordScanMinHB c s d w mh hpos hat'
                  refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hpx,
                    fun k' h hst hk' j y kd mo hjy hpy hay => ?_⟩
                  dsimp only at hst
                  rw [hPut, hNeReg _ (by simp [extSharedTail])] at hst
                  rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                  · exact genSimpleHB_append (hord k' h hst hk' j y kd mo hjy' hpy hay) occ
                  · exact absurd hpy (hOccNotRed _ _ _)
                headHB := fun c s d hpos => by
                  dsimp only at hpos ⊢
                  rw [hPut, hNeReg _ (by simp [extChannelHead])] at hpos
                  obtain ⟨i, hi, x, hix, hxe, hnw, hord⟩ := hH.headHB c s d hpos
                  refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hxe,
                    genNoWriteAfter_append hnw (hNoWriteCtrl _ (by simp [extChannelHead])),
                    fun w k' h hst hk' j y kd mo hjy hpy hay => ?_⟩
                  rw [hPut, hNeReg _ (by simp [extSharedTail])] at hst
                  rw [hPut, hNeReg _ (by simp [extChannelHead])] at hk'
                  rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                  · exact genSimpleHB_append (hord w k' h hst hk' j y kd mo hjy' hpy hay) occ
                  · exact absurd hpy (hOccNotRed _ _ _)
                senderWaitHB := fun c s d b' hcap hat => by
                  have hat' : (∃ k1 h1, genSenderAt G c s d u (.loadSrc b' k1 h1)) ∨
                      (∃ k1 h1 val1, genSenderAt G c s d u (.storeSlot b' k1 h1 val1)) ∨
                      genSenderAt G c s d u (.pubTail b') := by
                    by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
                    · rcases hEq with ⟨rfl, rfl, rfl⟩
                      have hbEq : b' = b := by
                        rcases hat with ⟨k1, h1, hat1⟩ | ⟨k1, h1, val1, hat1⟩ | hat1
                        · have hE := genSenderAt_upd_self hat1
                          split_ifs at hE
                          · injection hE with h1; injection h1 with hb; exact hb.symm
                          · injection hE with h1; injection h1 with hb; exact hb.symm
                          · injection hE with h1; cases h1
                        · have hE := genSenderAt_upd_self hat1
                          split_ifs at hE <;> (injection hE with h1; cases h1)
                        · have hE := genSenderAt_upd_self hat1
                          split_ifs at hE
                          · injection hE with h1; cases h1
                          · injection hE with h1; cases h1
                          · injection hE with h1; injection h1 with hb; exact hb.symm
                      subst hbEq
                      exact Or.inr (Or.inl ⟨k0, h0, val, Or.inr ⟨atPC, trivial⟩⟩)
                    · have hne : extSenderAgent c.val s.val d.val ≠ extSenderAgent c0.val s0.val d0.val := fun hA =>
                        hEq (by obtain ⟨h1, h2, h3⟩ := extSenderAgent_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                      exact hat.elim
                        (fun ⟨k1, h1, h⟩ => Or.inl ⟨k1, h1, gen_at_upd_ne_sender hne h⟩)
                        (fun h => h.elim
                          (fun ⟨k1, h1, val1, h2⟩ => Or.inr (Or.inl ⟨k1, h1, val1, gen_at_upd_ne_sender hne h2⟩))
                          (fun h2 => Or.inr (Or.inr (gen_at_upd_ne_sender hne h2))))
                  obtain ⟨i, hi, x, hix, hpx, hord⟩ := hH.senderWaitHB c s d b' hcap hat'
                  refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hpx,
                    fun w k' h hk1 hk2 j y kd mo hjy hpy hay => ?_⟩
                  rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                  · exact genSimpleHB_append (hord w k' h hk1 hk2 j y kd mo hjy' hpy hay) occ
                  · exact absurd hpy (hOccNotRed _ _ _) }
      | pubTail b =>
        simp only [genSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
        obtain ⟨rfl, rfl, rfl⟩ := hW
        cases hevs with
        | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
          cases hrest; cases hfire with
          | store =>
            let pTail := extChannelTail c0.val s0.val d0.val
            let newTail := G.chChunkEnd c0 s0 d0 b
            let occ : Occurrence := .issued (extSenderAgent c0.val s0.val d0.val)
              ⟨extSenderAgent c0.val s0.val d0.val, .access .store pTail (.atomic .sys .release),
                .store (.of .nat newTail)⟩
            have hPut : (generalCombineS4Launch G).cells.put u.mem pTail (.of .nat newTail) =
                u.mem.putCell pTail (.of .nat newTail) := rfl
            have hNeReg : ∀ q : Addr, q.region ≠ "channel_tail_idx" →
                (u.mem.putCell pTail (.of .nat newTail)).cell q = u.mem.cell q :=
              fun q hne => putCell_ne_region u.mem _ hne
            have hWT : GenAccessWellTyped G occ := by
              intro p kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha
              obtain ⟨rfl, rfl, rfl⟩ := ha
              exact .sysSync (Or.inl (by simp [pTail, extChannelTail])) .release rfl
            have hNoSlot : ∀ c s d sl h kd m, ¬ occ.access (extChannelSlot G.cap G.hidden c s d sl h) kd m := by
              intro c s d sl h kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha
              have := congrArg Addr.region ha.2.1; simp [pTail, extChannelSlot, extChannelTail] at this
            have hNoWriteOfNe : ∀ q : Addr, q ≠ pTail → ∀ kd m, occ.access q kd m → kd.writes = false := by
              intro q hne kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha; exact absurd ha.2.1 hne
            refine genHBInv_snoc_nonSlot hH rfl hWT hNoSlot
              (fun c s d => by dsimp only; rw [hPut, hNeReg _ (by simp [extChannelHead])])
              (fun c s d => by dsimp only; rw [hPut, hNeReg _ (by simp [extSharedTail])])
              ?_
              (fun c s d _ _ _ hat => Or.inl (gen_at_upd_ne_coord (extSenderAgent_ne_coord c0.val s0.val d0.val c.val s.val d.val).symm hat))
              (fun c s d _ => Or.inl ⟨by dsimp only; rw [hPut, hNeReg _ (by simp [extSharedTail])],
                hNoWriteOfNe _ (fun hA => by have := congrArg Addr.region hA; simp [pTail, extSharedTail, extChannelTail] at this)⟩)
              (fun c s d w sl ⟨t', h0', acc', sh', e', hh0', hm', hat⟩ =>
                Or.inl ⟨t', h0', acc', sh', e', hh0', hm',
                  gen_at_upd_ne_red (extSenderAgent_ne_red c0.val s0.val d0.val c.val s.val w.val).symm hat⟩)
              (fun c s d w _ => Or.inl ⟨by dsimp only; rw [hPut, hNeReg _ (by simp [extWarpHead])],
                hNoWriteOfNe _ (fun hA => by have := congrArg Addr.region hA; simp [pTail, extWarpHead, extChannelTail] at this)⟩)
              (fun c s w _ => Or.inl ⟨by dsimp only; rw [hPut, hNeReg _ (by simp [extWarpRetired])],
                hNoWriteOfNe _ (fun hA => by have := congrArg Addr.region hA; simp [pTail, extWarpRetired, extChannelTail] at this)⟩)
              (fun c s d w ⟨lh, w0, hwLt, hat⟩ =>
                Or.inl ⟨lh, w0, hwLt, hat.elim
                  (fun h => Or.inl (gen_at_upd_ne_coord (extSenderAgent_ne_coord c0.val s0.val d0.val c.val s.val d.val).symm h))
                  (fun h => Or.inr (gen_at_upd_ne_coord (extSenderAgent_ne_coord c0.val s0.val d0.val c.val s.val d.val).symm h))⟩)
              (fun c s d w mh _ hat =>
                Or.inl (hat.elim
                  (fun ⟨lh, w0, hwLt, h⟩ => Or.inl ⟨lh, w0, hwLt, h.elim
                    (fun h1 => Or.inl (gen_at_upd_ne_coord (extSenderAgent_ne_coord c0.val s0.val d0.val c.val s.val d.val).symm h1))
                    (fun ⟨hc, h2⟩ => Or.inr ⟨hc, gen_at_upd_ne_coord (extSenderAgent_ne_coord c0.val s0.val d0.val c.val s.val d.val).symm h2⟩)⟩)
                  (fun h => Or.inr (gen_at_upd_ne_coord (extSenderAgent_ne_coord c0.val s0.val d0.val c.val s.val d.val).symm h))))
              (fun c s d _ => Or.inl ⟨by dsimp only; rw [hPut, hNeReg _ (by simp [extChannelHead])],
                hNoWriteOfNe _ (fun hA => by have := congrArg Addr.region hA; simp [pTail, extChannelHead, extChannelTail] at this)⟩)
              ?_
            · intro c s d _
              by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
              · rcases hEq with ⟨rfl, rfl, rfl⟩
                right
                refine ⟨u.history.length, by simp, occ, by simp [occ, pTail, newTail], rfl,
                  genNoWriteAfter_self u.history occ pTail, fun r h _ _ j y kd mo hjy hpy hay => ?_⟩
                rcases genGetElem?_snoc_cases hjy with ⟨hjLt, hjy'⟩ | ⟨_, rfl⟩
                · exact genSimpleHB_po hjLt hjy' hpy rfl
                · exact absurd hay (hNoSlot _ _ _ _ _ _ _)
              · have hne : extChannelTail c.val s.val d.val ≠ pTail := fun hA =>
                  hEq (by obtain ⟨h1, h2, h3⟩ := extChannelTail_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                exact Or.inl ⟨by dsimp only; rw [hPut, DistState.cell_putCell_ne _ hne], hNoWriteOfNe _ hne⟩
            · intro c s d b' _ hat
              left
              by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
              · rcases hEq with ⟨rfl, rfl, rfl⟩
                have hpc' : Config.pc ⟨⟨u.mem.putCell pTail (.of .nat newTail), u.history ++ [occ], u.pending⟩,
                    Function.update u.pc (extSenderAgent c.val s.val d.val) (some (.ready (.sender (.waitRoom (b + 1)))))⟩
                    (extSenderAgent c.val s.val d.val) = some (.ready (.sender (.waitRoom (b + 1)))) :=
                  Function.update_self _ _ _
                have hNeg := genSenderAt_waitRoom_ne hpc'
                rcases hat with ⟨k1, h1, hat1⟩ | ⟨k1, h1, val1, hat1⟩ | hat1
                · exact absurd hat1 (hNeg.1 b' k1 h1)
                · exact absurd hat1 (hNeg.2.1 b' k1 h1 val1)
                · exact absurd hat1 (hNeg.2.2 b')
              · have hne : extSenderAgent c.val s.val d.val ≠ extSenderAgent c0.val s0.val d0.val := fun hA =>
                  hEq (by obtain ⟨h1, h2, h3⟩ := extSenderAgent_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                exact hat.elim
                  (fun ⟨k1, h1, h⟩ => Or.inl ⟨k1, h1, gen_at_upd_ne_sender hne h⟩)
                  (fun h => h.elim
                    (fun ⟨k1, h1, val1, h2⟩ => Or.inr (Or.inl ⟨k1, h1, val1, gen_at_upd_ne_sender hne h2⟩))
                    (fun h2 => Or.inr (Or.inr (gen_at_upd_ne_sender hne h2))))

private theorem genHBInv_step_fire_coord {G : GeneralCombineParams}
    {back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)} {σ₀ : DistState}
    {u : Config GenCombinePC} {c0 : Fin G.numChannels} {s0 d0 : Fin G.n}
    {em : Emission} {t : List Emission} {k : List (Option MemCell) → GenCombinePC}
    {final : Machine} {vals : List (Option MemCell)}
    (hInv : GenExecInv G back false false false σ₀ u)
    (hH : GenHBInv G u)
    (atPC : u.pc (extCoordAgent c0.val s0.val d0.val) = some (.waiting em t k))
    (hevs : FireGroup (generalCombineS4Launch G) (extCoordAgent c0.val s0.val d0.val)
      u.toMachine (em :: t) final vals) :
    GenHBInv G
      { mem := final.mem
        history := final.history
        pending := final.pending
        pc := Function.update u.pc (extCoordAgent c0.val s0.val d0.val) (some (.ready (k vals))) } := by
  have hSenderPres : ∀ {m : DistState} {h : History} {p : List Outstanding} {pc' : GenCombinePC}
      (c : Fin G.numChannels) (s d : Fin G.n) (b : Nat),
      let cfg' : Config GenCombinePC := ⟨⟨m, h, p⟩, Function.update u.pc (extCoordAgent c0.val s0.val d0.val) (some (.ready pc'))⟩
      ((∃ k1 h1, genSenderAt G c s d cfg' (.loadSrc b k1 h1)) ∨
       (∃ k1 h1 val1, genSenderAt G c s d cfg' (.storeSlot b k1 h1 val1)) ∨
       genSenderAt G c s d cfg' (.pubTail b)) →
      (∃ k1 h1, genSenderAt G c s d u (.loadSrc b k1 h1)) ∨
      (∃ k1 h1 val1, genSenderAt G c s d u (.storeSlot b k1 h1 val1)) ∨
      genSenderAt G c s d u (.pubTail b) := by
    intro m h p pc' c s d b cfg' hat
    have hne := extSenderAgent_ne_coord c.val s.val d.val c0.val s0.val d0.val
    exact hat.elim (fun ⟨k1, h1, h1'⟩ => Or.inl ⟨k1, h1, gen_at_upd_ne_sender hne h1'⟩)
      (fun h' => h'.elim (fun ⟨k1, h1, v1, h2'⟩ => Or.inr (Or.inl ⟨k1, h1, v1, gen_at_upd_ne_sender hne h2'⟩))
        (fun h2' => Or.inr (Or.inr (gen_at_upd_ne_sender hne h2'))))
  rcases hInv.coord c0 s0 d0 with ⟨oC, hpcC, hBodyC⟩
  cases oC with
  | none => rw [hpcC] at atPC; cases atPC
  | some phC =>
    rcases hpcC with hRd | ⟨hW, hGC⟩
    · rw [hRd] at atPC; cases atPC
    · rw [atPC] at hW
      cases phC with
      | done => cases hGC
      | checkRet lh w allRet =>
        simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
        obtain ⟨rfl, rfl, rfl⟩ := hW
        cases hevs with
        | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
          cases hrest; cases hfire with
          | load =>
            let occ : Occurrence := .issued (extCoordAgent c0.val s0.val d0.val)
              ⟨extCoordAgent c0.val s0.val d0.val,
                .access .load (extWarpRetired c0.val s0.val w) (.atomic .cta .acquire), .noValue⟩
            have hWT : GenAccessWellTyped G occ := by
              intro p kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha
              obtain ⟨rfl, rfl, rfl⟩ := ha
              exact .ctaSync c0 s0 (Or.inr (Or.inr (by simp [extWarpRetired]))) (by simp [extWarpRetired])
                (by simp [occ, Occurrence.owner, extCoordAgent, Agent.cta?]) .acquire rfl
            have hNoSlot : ∀ c s d sl h kd m, ¬ occ.access (extChannelSlot G.cap G.hidden c s d sl h) kd m := by
              intro c s d sl h kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha
              have := congrArg Addr.region ha.2.1; simp [extChannelSlot, extWarpRetired] at this
            have hNoWrite : ∀ q kd m, occ.access q kd m → kd.writes = false := by
              intro q kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha; rw [ha.1]; rfl
            refine genHBInv_snoc_nonSlot hH rfl hWT hNoSlot (fun _ _ _ => le_refl _) (fun _ _ _ => le_refl _)
              (fun _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩)
              ?_ (fun _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩)
              (fun c s d w' sl ⟨t', h0', acc', sh', e', hh0', hm', hat⟩ =>
                Or.inl ⟨t', h0', acc', sh', e', hh0', hm',
                  gen_at_upd_ne_red (extCoordAgent_ne_red c0.val s0.val d0.val c.val s.val w'.val).symm hat⟩)
              (fun _ _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩) (fun _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩)
              ?_ ?_ (fun _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩) (fun c s d b _ hat => Or.inl (hSenderPres c s d b hat))
            · intro c s d lh1 nt1 _ hat
              left
              by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
              · rcases hEq with ⟨rfl, rfl, rfl⟩
                have hE := genCoordAt_upd_self hat; dsimp only at hE; split_ifs at hE <;> (injection hE with hE'; cases hE')
              · have hne : extCoordAgent c.val s.val d.val ≠ extCoordAgent c0.val s0.val d0.val := fun hA =>
                  hEq (by obtain ⟨h1, h2, h3⟩ := extCoordAgent_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                exact gen_at_upd_ne_coord hne hat
            · intro c s d w' ⟨lh1, w1, hwLt1, hat⟩
              left
              by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
              · rcases hEq with ⟨rfl, rfl, rfl⟩
                rcases hat with hat1 | hat1 <;> (have hE := genCoordAt_upd_self hat1; dsimp only at hE; split_ifs at hE <;> (injection hE with hE'; cases hE'))
              · have hne : extCoordAgent c.val s.val d.val ≠ extCoordAgent c0.val s0.val d0.val := fun hA =>
                  hEq (by obtain ⟨h1, h2, h3⟩ := extCoordAgent_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                exact ⟨lh1, w1, hwLt1, hat.elim (fun h => Or.inl (gen_at_upd_ne_coord hne h)) (fun h => Or.inr (gen_at_upd_ne_coord hne h))⟩
            · intro c s d w' mh _ hat
              left
              by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
              · rcases hEq with ⟨rfl, rfl, rfl⟩
                rcases hat with ⟨lh1, w1, _, hat1 | ⟨_, hat1⟩⟩ | hat1 <;>
                  (have hE := genCoordAt_upd_self hat1; dsimp only at hE; split_ifs at hE <;> (injection hE with hE'; cases hE'))
              · have hne : extCoordAgent c.val s.val d.val ≠ extCoordAgent c0.val s0.val d0.val := fun hA =>
                  hEq (by obtain ⟨h1, h2, h3⟩ := extCoordAgent_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                exact hat.elim
                  (fun ⟨lh1, w1, hwLt1, h⟩ => Or.inl ⟨lh1, w1, hwLt1, h.elim
                    (fun h1 => Or.inl (gen_at_upd_ne_coord hne h1)) (fun ⟨hc, h2⟩ => Or.inr ⟨hc, gen_at_upd_ne_coord hne h2⟩)⟩)
                  (fun h => Or.inr (gen_at_upd_ne_coord hne h))
      | ldTail lh =>
        simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
        obtain ⟨rfl, rfl, rfl⟩ := hW
        cases hevs with
        | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
          cases hrest; cases hfire with
          | load =>
            obtain ⟨tVal, hTCell⟩ := hInv.mem_tail c0 s0 d0
            have hReadEq : readNatCellOpt (some (u.mem.cell (extChannelTail c0.val s0.val d0.val))) = tVal := by
              rw [hTCell, readNatCellOpt_some_nat]
            have hTailEq : readNatCell (u.mem.cell (extChannelTail c0.val s0.val d0.val)) = tVal := by
              rw [hTCell, readNatCell_of_nat]
            let occ : Occurrence := .issued (extCoordAgent c0.val s0.val d0.val)
              ⟨extCoordAgent c0.val s0.val d0.val,
                .access .load (extChannelTail c0.val s0.val d0.val) (.atomic .sys .acquire), .noValue⟩
            have hWT : GenAccessWellTyped G occ := by
              intro p kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha
              obtain ⟨rfl, rfl, rfl⟩ := ha
              exact .sysSync (Or.inl (by simp [extChannelTail])) .acquire rfl
            have hNoSlot : ∀ c s d sl h kd m, ¬ occ.access (extChannelSlot G.cap G.hidden c s d sl h) kd m := by
              intro c s d sl h kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha
              have := congrArg Addr.region ha.2.1; simp [extChannelSlot, extChannelTail] at this
            have hNoWrite : ∀ q kd m, occ.access q kd m → kd.writes = false := by
              intro q kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha; rw [ha.1]; rfl
            refine genHBInv_snoc_nonSlot hH rfl hWT hNoSlot (fun _ _ _ => le_refl _) (fun _ _ _ => le_refl _)
              (fun _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩) ?_
              (fun _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩)
              (fun c s d w' sl ⟨t', h0', acc', sh', e', hh0', hm', hat⟩ =>
                Or.inl ⟨t', h0', acc', sh', e', hh0', hm',
                  gen_at_upd_ne_red (extCoordAgent_ne_red c0.val s0.val d0.val c.val s.val w'.val).symm hat⟩)
              (fun _ _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩) (fun _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩)
              ?_ ?_ (fun _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩) (fun c s d b _ hat => Or.inl (hSenderPres c s d b hat))
            · intro c s d lh1 nt1 hntPos hat
              by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
              · rcases hEq with ⟨rfl, rfl, rfl⟩
                have hE := genCoordAt_upd_self hat
                simp only [List.head?_cons, Option.join_some, hReadEq, GenCombinePC.coord.injEq, GenCoordPhase.stSharedTail.injEq] at hE
                obtain ⟨rfl, rfl⟩ := hE
                right
                obtain ⟨i, hi, x, hix, hxe, hnw, hord⟩ := hH.tailHB c s d (by omega)
                refine ⟨u.history.length, by simp, occ, by simp [occ], rfl, fun r h hHead hr j y kd mo hjy hpy hay => ?_⟩
                rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                · have h1 := genSimpleHB_append (hord r h hHead (by omega) j y kd mo hjy' hpy hay) occ
                  have h2 : GenSimpleHB (generalCombineS4Launch G) (u.history ++ [occ])
                      (extChannelSlot G.cap G.hidden c.val s.val d.val (r % G.cap) h.val) i u.history.length :=
                    genSimpleHB_sync hi hix hxe rfl rfl hnw genSyncEdge_sys_load
                  exact Relation.TransGen.trans h1 h2
                · exact absurd hay (hNoSlot _ _ _ _ _ _ _)
              · have hne : extCoordAgent c.val s.val d.val ≠ extCoordAgent c0.val s0.val d0.val := fun hA =>
                  hEq (by obtain ⟨h1, h2, h3⟩ := extCoordAgent_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                exact Or.inl (gen_at_upd_ne_coord hne hat)
            · intro c s d w' ⟨lh1, w1, hwLt1, hat⟩
              left
              by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
              · rcases hEq with ⟨rfl, rfl, rfl⟩
                rcases hat with hat1 | hat1 <;> (have hE := genCoordAt_upd_self hat1; injection hE with hE'; cases hE')
              · have hne : extCoordAgent c.val s.val d.val ≠ extCoordAgent c0.val s0.val d0.val := fun hA =>
                  hEq (by obtain ⟨h1, h2, h3⟩ := extCoordAgent_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                exact ⟨lh1, w1, hwLt1, hat.elim (fun h => Or.inl (gen_at_upd_ne_coord hne h)) (fun h => Or.inr (gen_at_upd_ne_coord hne h))⟩
            · intro c s d w' mh _ hat
              left
              by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
              · rcases hEq with ⟨rfl, rfl, rfl⟩
                rcases hat with ⟨lh1, w1, _, hat1 | ⟨_, hat1⟩⟩ | hat1 <;>
                  (have hE := genCoordAt_upd_self hat1; injection hE with hE'; cases hE')
              · have hne : extCoordAgent c.val s.val d.val ≠ extCoordAgent c0.val s0.val d0.val := fun hA =>
                  hEq (by obtain ⟨h1, h2, h3⟩ := extCoordAgent_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                exact hat.elim
                  (fun ⟨lh1, w1, hwLt1, h⟩ => Or.inl ⟨lh1, w1, hwLt1, h.elim
                    (fun h1 => Or.inl (gen_at_upd_ne_coord hne h1)) (fun ⟨hc, h2⟩ => Or.inr ⟨hc, gen_at_upd_ne_coord hne h2⟩)⟩)
                  (fun h => Or.inr (gen_at_upd_ne_coord hne h))
      | stSharedTail lh nt =>
        simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
        obtain ⟨rfl, rfl, rfl⟩ := hW
        cases hevs with
        | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
          cases hrest; cases hfire with
          | store =>
            rcases hBodyC with ⟨-, hSTLe, -⟩
            let pST := extSharedTail c0.val s0.val d0.val
            let occ : Occurrence := .issued (extCoordAgent c0.val s0.val d0.val)
              ⟨extCoordAgent c0.val s0.val d0.val, .access .store pST (.atomic .cta .release), .store (.of .nat nt)⟩
            have hPut : (generalCombineS4Launch G).cells.put u.mem pST (.of .nat nt) =
                u.mem.putCell pST (.of .nat nt) := rfl
            have hNeReg : ∀ q : Addr, q.region ≠ "shared_channel_tail_idx" →
                (u.mem.putCell pST (.of .nat nt)).cell q = u.mem.cell q :=
              fun q hne => putCell_ne_region u.mem _ hne
            have hWT : GenAccessWellTyped G occ := by
              intro p kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha
              obtain ⟨rfl, rfl, rfl⟩ := ha
              exact .ctaSync c0 s0 (Or.inl (by simp [pST, extSharedTail])) (by simp [pST, extSharedTail])
                (by simp [occ, Occurrence.owner, extCoordAgent, Agent.cta?]) .release rfl
            have hNoSlot : ∀ c s d sl h kd m, ¬ occ.access (extChannelSlot G.cap G.hidden c s d sl h) kd m := by
              intro c s d sl h kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha
              have := congrArg Addr.region ha.2.1; simp [pST, extChannelSlot, extSharedTail] at this
            have hNoWriteOfNe : ∀ q : Addr, q ≠ pST → ∀ kd m, occ.access q kd m → kd.writes = false := by
              intro q hne kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha; exact absurd ha.2.1 hne
            refine genHBInv_snoc_nonSlot hH rfl hWT hNoSlot
              (fun c s d => by dsimp only; rw [hPut, hNeReg _ (by simp [extChannelHead])])
              (fun c s d => by
                dsimp only; rw [hPut]
                by_cases hEq : c = c0.val ∧ s = s0.val ∧ d = d0.val
                · rcases hEq with ⟨rfl, rfl, rfl⟩
                  dsimp only [pST]; rw [DistState.cell_putCell, readNatCell_of_nat]; exact hSTLe
                · have hne : extSharedTail c s d ≠ pST := fun hA =>
                    hEq (by obtain ⟨h1, h2, h3⟩ := extSharedTail_inj hA; exact ⟨h1, h2, h3⟩)
                  rw [DistState.cell_putCell_ne _ hne])
              (fun c s d _ => Or.inl ⟨by dsimp only; rw [hPut, hNeReg _ (by simp [extChannelTail])],
                hNoWriteOfNe _ (fun hA => by have := congrArg Addr.region hA; simp [pST, extChannelTail, extSharedTail] at this)⟩)
              ?_ ?_
              (fun c s d w' sl ⟨t', h0', acc', sh', e', hh0', hm', hat⟩ =>
                Or.inl ⟨t', h0', acc', sh', e', hh0', hm',
                  gen_at_upd_ne_red (extCoordAgent_ne_red c0.val s0.val d0.val c.val s.val w'.val).symm hat⟩)
              (fun c s d w _ => Or.inl ⟨by dsimp only; rw [hPut, hNeReg _ (by simp [extWarpHead])],
                hNoWriteOfNe _ (fun hA => by have := congrArg Addr.region hA; simp [pST, extWarpHead, extSharedTail] at this)⟩)
              (fun c s w _ => Or.inl ⟨by dsimp only; rw [hPut, hNeReg _ (by simp [extWarpRetired])],
                hNoWriteOfNe _ (fun hA => by have := congrArg Addr.region hA; simp [pST, extWarpRetired, extSharedTail] at this)⟩)
              ?_ ?_
              (fun c s d _ => Or.inl ⟨by dsimp only; rw [hPut, hNeReg _ (by simp [extChannelHead])],
                hNoWriteOfNe _ (fun hA => by have := congrArg Addr.region hA; simp [pST, extChannelHead, extSharedTail] at this)⟩)
              (fun c s d b _ hat => Or.inl (hSenderPres c s d b hat))
            · intro c s d lh1 nt1 _ hat
              left
              by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
              · rcases hEq with ⟨rfl, rfl, rfl⟩
                have hE := genCoordAt_upd_self hat; injection hE with hE'; cases hE'
              · have hne : extCoordAgent c.val s.val d.val ≠ extCoordAgent c0.val s0.val d0.val := fun hA =>
                  hEq (by obtain ⟨h1, h2, h3⟩ := extCoordAgent_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                exact gen_at_upd_ne_coord hne hat
            · intro c s d hpos
              by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
              · rcases hEq with ⟨rfl, rfl, rfl⟩
                dsimp only at hpos
                rw [hPut] at hpos; dsimp only [pST] at hpos; rw [DistState.cell_putCell, readNatCell_of_nat] at hpos
                right
                obtain ⟨i, hi, x, hix, hpx, hord⟩ := hH.coordTailHB c s d lh nt hpos (Or.inr ⟨atPC, trivial⟩)
                refine ⟨u.history.length, by simp, occ, by simp [occ, pST], rfl,
                  genNoWriteAfter_self u.history occ pST, fun r h hHead hr j y kd mo hjy hpy hay => ?_⟩
                dsimp only at hHead hr
                rw [hPut, hNeReg _ (by simp [extChannelHead])] at hHead
                rw [hPut] at hr; dsimp only [pST] at hr; rw [DistState.cell_putCell, readNatCell_of_nat] at hr
                rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                · have h1 := genSimpleHB_append (hord r h hHead hr j y kd mo hjy' hpy hay) occ
                  have h2 := genSimpleHB_po (l := generalCombineS4Launch G)
                    (p := extChannelSlot G.cap G.hidden c.val s.val d.val (r % G.cap) h.val) (y := occ) hi hix hpx rfl
                  exact Relation.TransGen.trans h1 h2
                · exact absurd hay (hNoSlot _ _ _ _ _ _ _)
              · have hne : extSharedTail c.val s.val d.val ≠ pST := fun hA =>
                  hEq (by obtain ⟨h1, h2, h3⟩ := extSharedTail_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                exact Or.inl ⟨by dsimp only; rw [hPut, DistState.cell_putCell_ne _ hne], hNoWriteOfNe _ hne⟩
            · intro c s d w' ⟨lh1, w1, hwLt1, hat⟩
              left
              by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
              · rcases hEq with ⟨rfl, rfl, rfl⟩
                rcases hat with hat1 | hat1
                · have hE := genCoordAt_upd_self hat1; injection hE with hE'; injection hE' with _ hw0 _; omega
                · have hE := genCoordAt_upd_self hat1; injection hE with hE'; cases hE'
              · have hne : extCoordAgent c.val s.val d.val ≠ extCoordAgent c0.val s0.val d0.val := fun hA =>
                  hEq (by obtain ⟨h1, h2, h3⟩ := extCoordAgent_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                exact ⟨lh1, w1, hwLt1, hat.elim (fun h => Or.inl (gen_at_upd_ne_coord hne h)) (fun h => Or.inr (gen_at_upd_ne_coord hne h))⟩
            · intro c s d w' mh _ hat
              left
              by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
              · rcases hEq with ⟨rfl, rfl, rfl⟩
                rcases hat with ⟨lh1, w1, _, hat1 | ⟨_, hat1⟩⟩ | hat1 <;>
                  (have hE := genCoordAt_upd_self hat1; injection hE with hE'; cases hE')
              · have hne : extCoordAgent c.val s.val d.val ≠ extCoordAgent c0.val s0.val d0.val := fun hA =>
                  hEq (by obtain ⟨h1, h2, h3⟩ := extCoordAgent_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                exact hat.elim
                  (fun ⟨lh1, w1, hwLt1, h⟩ => Or.inl ⟨lh1, w1, hwLt1, h.elim
                    (fun h1 => Or.inl (gen_at_upd_ne_coord hne h1)) (fun ⟨hc, h2⟩ => Or.inr ⟨hc, gen_at_upd_ne_coord hne h2⟩)⟩)
                  (fun h => Or.inr (gen_at_upd_ne_coord hne h))
      | scanRet lh w minH =>
        simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
        obtain ⟨rfl, rfl, rfl⟩ := hW
        cases hevs with
        | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
          cases hrest; cases hfire with
          | load =>
            rcases hBodyC with ⟨-, hwLt, -⟩
            obtain ⟨rVal, hRCell⟩ := hInv.mem_wr c0 s0 ⟨w, hwLt⟩
            have hReadEq : readNatCellOpt (some (u.mem.cell (extWarpRetired c0.val s0.val w))) = rVal := by
              rw [hRCell, readNatCellOpt_some_nat]
            have hRetBin : rVal = 0 ∨ rVal = 1 := by
              obtain ⟨oR, -, hRet, -, -, -⟩ := hInv.red c0 s0 ⟨w, hwLt⟩
              rw [hRCell, readNatCell_of_nat] at hRet
              cases oR with
              | none => exact Or.inr hRet
              | some ph => cases ph <;> [exact Or.inl hRet; exact Or.inl hRet; exact Or.inl hRet; exact Or.inl hRet; exact Or.inl hRet; exact Or.inl hRet; exact Or.inr hRet]
            let occ : Occurrence := .issued (extCoordAgent c0.val s0.val d0.val)
              ⟨extCoordAgent c0.val s0.val d0.val,
                .access .load (extWarpRetired c0.val s0.val w) (.atomic .cta .acquire), .noValue⟩
            have hWT : GenAccessWellTyped G occ := by
              intro p kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha
              obtain ⟨rfl, rfl, rfl⟩ := ha
              exact .ctaSync c0 s0 (Or.inr (Or.inr (by simp [extWarpRetired]))) (by simp [extWarpRetired])
                (by simp [occ, Occurrence.owner, extCoordAgent, Agent.cta?]) .acquire rfl
            have hNoSlot : ∀ c s d sl h kd m, ¬ occ.access (extChannelSlot G.cap G.hidden c s d sl h) kd m := by
              intro c s d sl h kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha
              have := congrArg Addr.region ha.2.1; simp [extChannelSlot, extWarpRetired] at this
            have hNoWrite : ∀ q kd m, occ.access q kd m → kd.writes = false := by
              intro q kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha; rw [ha.1]; rfl
            refine genHBInv_snoc_nonSlot hH rfl hWT hNoSlot (fun _ _ _ => le_refl _) (fun _ _ _ => le_refl _)
              (fun _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩) ?_ (fun _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩)
              (fun c s d w' sl ⟨t', h0', acc', sh', e', hh0', hm', hat⟩ =>
                Or.inl ⟨t', h0', acc', sh', e', hh0', hm',
                  gen_at_upd_ne_red (extCoordAgent_ne_red c0.val s0.val d0.val c.val s.val w'.val).symm hat⟩)
              (fun _ _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩) (fun _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩)
              ?_ ?_ (fun _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩) (fun c s d b _ hat => Or.inl (hSenderPres c s d b hat))
            · intro c s d lh1 nt1 _ hat
              left
              by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
              · rcases hEq with ⟨rfl, rfl, rfl⟩
                have hE := genCoordAt_upd_self hat
                simp only [List.head?_cons, Option.join_some, hReadEq] at hE
                by_cases hr0 : rVal = 0
                · simp [hr0] at hE
                · simp only [hr0, ↓reduceIte, genCoordAdvanceScan] at hE
                  by_cases hltW : w + 1 < G.numRedWarps
                  · simp [hltW] at hE
                  · simp only [hltW, ↓reduceIte] at hE; cases minH with
                    | none => simp at hE
                    | some _ => dsimp only at hE; split_ifs at hE <;> simp at hE
              · have hne : extCoordAgent c.val s.val d.val ≠ extCoordAgent c0.val s0.val d0.val := fun hA =>
                  hEq (by obtain ⟨h1, h2, h3⟩ := extCoordAgent_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                exact gen_at_upd_ne_coord hne hat
            · intro c s d w' ⟨lh1, w1, hwLt1, hat⟩
              by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
              · rcases hEq with ⟨rfl, rfl, rfl⟩
                by_cases hr0 : rVal = 0
                · left
                  rcases hat with hat1 | hat1
                  · have hE := genCoordAt_upd_self hat1; simp [hReadEq, hr0] at hE
                  · have hE := genCoordAt_upd_self hat1
                    simp only [List.head?_cons, Option.join_some, hReadEq, hr0, ↓reduceIte, GenCombinePC.coord.injEq, GenCoordPhase.scanHead.injEq] at hE
                    obtain ⟨rfl, rfl, rfl⟩ := hE
                    exact ⟨lh, w, hwLt1, Or.inl (Or.inr ⟨atPC, trivial⟩)⟩
                · have hr1 : rVal = 1 := by omega
                  have hPC : w1 = w + 1 ∧ minH = none := by
                    rcases hat with hat1 | hat1
                    · have hE := genCoordAt_upd_self hat1
                      simp only [List.head?_cons, Option.join_some, hReadEq, hr0, ↓reduceIte, genCoordAdvanceScan] at hE
                      by_cases hltW : w + 1 < G.numRedWarps
                      · simp only [hltW, ↓reduceIte, GenCombinePC.coord.injEq, GenCoordPhase.scanRet.injEq] at hE
                        exact ⟨hE.2.1.symm, hE.2.2⟩
                      · simp only [hltW, ↓reduceIte] at hE
                        cases minH with
                        | none => simp at hE
                        | some _ => dsimp only at hE; split_ifs at hE <;> simp at hE
                    · have hE := genCoordAt_upd_self hat1
                      simp only [List.head?_cons, Option.join_some, hReadEq, hr0, ↓reduceIte, genCoordAdvanceScan] at hE
                      by_cases hltW : w + 1 < G.numRedWarps
                      · simp [hltW] at hE
                      · simp only [hltW, ↓reduceIte] at hE
                        cases minH with
                        | none => simp at hE
                        | some _ => dsimp only at hE; split_ifs at hE <;> simp at hE
                  rcases hPC with ⟨rfl, rfl⟩
                  by_cases hEqw : w'.val = w
                  · right
                    have hwFin : w' = ⟨w, hwLt⟩ := Fin.ext hEqw
                    subst hwFin
                    obtain ⟨i, hi, x, hix, hxe, hnw, hord⟩ := hH.warpRetiredHB c s ⟨w, hwLt⟩ (by rw [hRCell, readNatCell_of_nat, hr1])
                    refine ⟨u.history.length, by simp, occ, by simp [occ], rfl, fun sl h j y kd mo hjy hpy hay => ?_⟩
                    rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                    · have h1 := genSimpleHB_append (hord d sl h j y kd mo hjy' hpy hay) occ
                      have h2 : GenSimpleHB (generalCombineS4Launch G) (u.history ++ [occ])
                          (extChannelSlot G.cap G.hidden c.val s.val d.val sl.val h.val) i u.history.length :=
                        genSimpleHB_sync hi hix hxe rfl rfl hnw (genSyncEdge_cta_load (c := extRecvCta c.val s.val) (by simp [extRedAgent, Agent.cta?]) (by simp [extCoordAgent, Agent.cta?]))
                      exact Relation.TransGen.trans h1 h2
                    · exact absurd hay (hNoSlot _ _ _ _ _ _ _)
                  · exact Or.inl ⟨lh, w, by omega, Or.inl (Or.inr ⟨atPC, trivial⟩)⟩
              · have hne : extCoordAgent c.val s.val d.val ≠ extCoordAgent c0.val s0.val d0.val := fun hA =>
                  hEq (by obtain ⟨h1, h2, h3⟩ := extCoordAgent_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                exact Or.inl ⟨lh1, w1, hwLt1, hat.elim (fun h => Or.inl (gen_at_upd_ne_coord hne h)) (fun h => Or.inr (gen_at_upd_ne_coord hne h))⟩
            · intro c s d w' mh hmhPos hat
              by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
              · rcases hEq with ⟨rfl, rfl, rfl⟩
                by_cases hr0 : rVal = 0
                · left
                  rcases hat with ⟨lh1, w1, hwLt1, hat1 | ⟨_, hat1⟩⟩ | hat1
                  · have hE := genCoordAt_upd_self hat1; simp [hReadEq, hr0] at hE
                  · have hE := genCoordAt_upd_self hat1
                    simp only [List.head?_cons, Option.join_some, hReadEq, hr0, ↓reduceIte, GenCombinePC.coord.injEq, GenCoordPhase.scanHead.injEq] at hE
                    obtain ⟨rfl, rfl, rfl⟩ := hE
                    exact Or.inl ⟨lh, w, hwLt1, Or.inl (Or.inr ⟨atPC, trivial⟩)⟩
                  · have hE := genCoordAt_upd_self hat1; simp [hReadEq, hr0] at hE
                · have hr1 : rVal = 1 := by omega
                  have hCases : (w'.val ≤ w ∧ minH = some mh) := by
                    rcases hat with ⟨lh1, w1, hwLt1, hat1 | ⟨_, hat1⟩⟩ | hat1
                    · have hE := genCoordAt_upd_self hat1
                      simp only [List.head?_cons, Option.join_some, hReadEq, hr0, ↓reduceIte, genCoordAdvanceScan] at hE
                      by_cases hltW : w + 1 < G.numRedWarps
                      · simp only [hltW, ↓reduceIte, GenCombinePC.coord.injEq, GenCoordPhase.scanRet.injEq] at hE
                        exact ⟨by omega, hE.2.2⟩
                      · simp only [hltW, ↓reduceIte] at hE
                        cases minH with
                        | none => simp at hE
                        | some _ => dsimp only at hE; split_ifs at hE <;> simp at hE
                    · have hE := genCoordAt_upd_self hat1
                      simp only [List.head?_cons, Option.join_some, hReadEq, hr0, ↓reduceIte, genCoordAdvanceScan] at hE
                      by_cases hltW : w + 1 < G.numRedWarps
                      · simp [hltW] at hE
                      · simp only [hltW, ↓reduceIte] at hE
                        cases minH with
                        | none => simp at hE
                        | some _ => dsimp only at hE; split_ifs at hE <;> simp at hE
                    · have hE := genCoordAt_upd_self hat1
                      simp only [List.head?_cons, Option.join_some, hReadEq, hr0, ↓reduceIte, genCoordAdvanceScan] at hE
                      by_cases hltW : w + 1 < G.numRedWarps
                      · simp [hltW] at hE
                      · simp only [hltW, ↓reduceIte] at hE
                        cases minH with
                        | none => simp at hE
                        | some m =>
                          dsimp only at hE
                          split_ifs at hE with hltM
                          · simp only [GenCombinePC.coord.injEq, GenCoordPhase.stHead.injEq] at hE
                            subst hE; exact ⟨by have := w'.isLt; omega, rfl⟩
                          · simp at hE
                  rcases hCases with ⟨hwLe, rfl⟩
                  by_cases hEqw : w'.val = w
                  · right
                    have hwFin : w' = ⟨w, hwLt⟩ := Fin.ext hEqw
                    subst hwFin
                    obtain ⟨i, hi, x, hix, hxe, hnw, hord⟩ := hH.warpRetiredHB c s ⟨w, hwLt⟩ (by rw [hRCell, readNatCell_of_nat, hr1])
                    refine ⟨u.history.length, by simp, occ, by simp [occ], rfl, fun k' h _ _ j y kd mo hjy hpy hay => ?_⟩
                    rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                    · have h1 := genSimpleHB_append (hord d ⟨k' % G.cap, Nat.mod_lt _ G.cap_pos⟩ h j y kd mo hjy' hpy hay) occ
                      have h2 : GenSimpleHB (generalCombineS4Launch G) (u.history ++ [occ])
                          (extChannelSlot G.cap G.hidden c.val s.val d.val (k' % G.cap) h.val) i u.history.length :=
                        genSimpleHB_sync hi hix hxe rfl rfl hnw (genSyncEdge_cta_load (c := extRecvCta c.val s.val) (by simp [extRedAgent, Agent.cta?]) (by simp [extCoordAgent, Agent.cta?]))
                      exact Relation.TransGen.trans h1 h2
                    · exact absurd hay (hNoSlot _ _ _ _ _ _ _)
                  · exact Or.inl (Or.inl ⟨lh, w, by omega, Or.inl (Or.inr ⟨atPC, trivial⟩)⟩)
              · have hne : extCoordAgent c.val s.val d.val ≠ extCoordAgent c0.val s0.val d0.val := fun hA =>
                  hEq (by obtain ⟨h1, h2, h3⟩ := extCoordAgent_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                exact Or.inl (hat.elim
                  (fun ⟨lh1, w1, hwLt1, h⟩ => Or.inl ⟨lh1, w1, hwLt1, h.elim
                    (fun h1 => Or.inl (gen_at_upd_ne_coord hne h1)) (fun ⟨hc, h2⟩ => Or.inr ⟨hc, gen_at_upd_ne_coord hne h2⟩)⟩)
                  (fun h => Or.inr (gen_at_upd_ne_coord hne h)))
      | scanHead lh w minH =>
        simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
        obtain ⟨rfl, rfl, rfl⟩ := hW
        cases hevs with
        | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
          cases hrest; cases hfire with
          | load =>
            rcases hBodyC with ⟨-, hwLt, -⟩
            obtain ⟨hwVal, hWHCell⟩ := hInv.mem_wh c0 s0 ⟨w, hwLt⟩ d0
            have hReadEq : readNatCellOpt (some (u.mem.cell (extWarpHead c0.val s0.val w d0.val))) = hwVal := by
              rw [hWHCell, readNatCellOpt_some_nat]
            let mh' : Nat := match minH with | none => hwVal | some m => min m hwVal
            let occ : Occurrence := .issued (extCoordAgent c0.val s0.val d0.val)
              ⟨extCoordAgent c0.val s0.val d0.val,
                .access .load (extWarpHead c0.val s0.val w d0.val) (.atomic .cta .acquire), .noValue⟩
            have hWT : GenAccessWellTyped G occ := by
              intro p kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha
              obtain ⟨rfl, rfl, rfl⟩ := ha
              exact .ctaSync c0 s0 (Or.inr (Or.inl (by simp [extWarpHead]))) (by simp [extWarpHead])
                (by simp [occ, Occurrence.owner, extCoordAgent, Agent.cta?]) .acquire rfl
            have hNoSlot : ∀ c s d sl h kd m, ¬ occ.access (extChannelSlot G.cap G.hidden c s d sl h) kd m := by
              intro c s d sl h kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha
              have := congrArg Addr.region ha.2.1; simp [extChannelSlot, extWarpHead] at this
            have hNoWrite : ∀ q kd m, occ.access q kd m → kd.writes = false := by
              intro q kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha; rw [ha.1]; rfl
            have hMinH : (match minH with | none => some hwVal | some m => some (min m hwVal)) = some mh' := by
              cases minH <;> rfl
            refine genHBInv_snoc_nonSlot hH rfl hWT hNoSlot (fun _ _ _ => le_refl _) (fun _ _ _ => le_refl _)
              (fun _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩) ?_ (fun _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩)
              (fun c s d w' sl ⟨t', h0', acc', sh', e', hh0', hm', hat⟩ =>
                Or.inl ⟨t', h0', acc', sh', e', hh0', hm',
                  gen_at_upd_ne_red (extCoordAgent_ne_red c0.val s0.val d0.val c.val s.val w'.val).symm hat⟩)
              (fun _ _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩) (fun _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩)
              ?_ ?_ (fun _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩) (fun c s d b _ hat => Or.inl (hSenderPres c s d b hat))
            · intro c s d lh1 nt1 _ hat
              left
              by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
              · rcases hEq with ⟨rfl, rfl, rfl⟩
                have hE := genCoordAt_upd_self hat
                simp only [List.head?_cons, Option.join_some, hReadEq] at hE
                cases minH <;> (unfold genCoordAdvanceScan at hE; by_cases hltW : w + 1 < G.numRedWarps <;> simp only [hltW, ↓reduceIte] at hE <;> (try split_ifs at hE) <;> simp at hE)
              · have hne : extCoordAgent c.val s.val d.val ≠ extCoordAgent c0.val s0.val d0.val := fun hA =>
                  hEq (by obtain ⟨h1, h2, h3⟩ := extCoordAgent_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                exact gen_at_upd_ne_coord hne hat
            · intro c s d w' ⟨lh1, w1, hwLt1, hat⟩
              left
              by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
              · rcases hEq with ⟨rfl, rfl, rfl⟩
                rcases hat with hat1 | hat1 <;>
                  (have hE := genCoordAt_upd_self hat1
                   simp only [List.head?_cons, Option.join_some, hReadEq] at hE
                   cases minH <;> (unfold genCoordAdvanceScan at hE; by_cases hltW : w + 1 < G.numRedWarps <;> simp only [hltW, ↓reduceIte] at hE <;> (try split_ifs at hE) <;> simp at hE))
              · have hne : extCoordAgent c.val s.val d.val ≠ extCoordAgent c0.val s0.val d0.val := fun hA =>
                  hEq (by obtain ⟨h1, h2, h3⟩ := extCoordAgent_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                exact ⟨lh1, w1, hwLt1, hat.elim (fun h => Or.inl (gen_at_upd_ne_coord hne h)) (fun h => Or.inr (gen_at_upd_ne_coord hne h))⟩
            · intro c s d w' mh hmhPos hat
              by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
              · rcases hEq with ⟨rfl, rfl, rfl⟩
                have hCases : w'.val ≤ w ∧ mh = mh' ∧ (w + 1 < G.numRedWarps ∨ lh < mh') := by
                  rcases hat with ⟨lh1, w1, hwLt1, hat1 | ⟨_, hat1⟩⟩ | hat1
                  · have hE := genCoordAt_upd_self hat1
                    simp only [List.head?_cons, Option.join_some, hReadEq] at hE
                    cases minH with
                    | none =>
                      unfold genCoordAdvanceScan at hE
                      by_cases hltW : w + 1 < G.numRedWarps
                      · simp only [hltW, ↓reduceIte, GenCombinePC.coord.injEq, GenCoordPhase.scanRet.injEq, Option.some.injEq] at hE
                        exact ⟨by omega, hE.2.2.symm, Or.inl hltW⟩
                      · simp only [hltW, ↓reduceIte] at hE; split_ifs at hE <;> simp at hE
                    | some m =>
                      unfold genCoordAdvanceScan at hE
                      by_cases hltW : w + 1 < G.numRedWarps
                      · simp only [hltW, ↓reduceIte, GenCombinePC.coord.injEq, GenCoordPhase.scanRet.injEq, Option.some.injEq] at hE
                        exact ⟨by omega, hE.2.2.symm, Or.inl hltW⟩
                      · simp only [hltW, ↓reduceIte] at hE; split_ifs at hE <;> simp at hE
                  · have hE := genCoordAt_upd_self hat1
                    simp only [List.head?_cons, Option.join_some, hReadEq] at hE
                    cases minH <;> (unfold genCoordAdvanceScan at hE; by_cases hltW : w + 1 < G.numRedWarps <;> simp only [hltW, ↓reduceIte] at hE <;> (try split_ifs at hE) <;> simp at hE)
                  · have hE := genCoordAt_upd_self hat1
                    simp only [List.head?_cons, Option.join_some, hReadEq] at hE
                    cases minH with
                    | none =>
                      unfold genCoordAdvanceScan at hE
                      by_cases hltW : w + 1 < G.numRedWarps
                      · simp [hltW] at hE
                      · simp only [hltW, ↓reduceIte] at hE
                        split_ifs at hE with hltM
                        · simp only [GenCombinePC.coord.injEq, GenCoordPhase.stHead.injEq] at hE
                          exact ⟨by have := w'.isLt; omega, hE.symm, Or.inr hltM⟩
                        · simp at hE
                    | some m =>
                      unfold genCoordAdvanceScan at hE
                      by_cases hltW : w + 1 < G.numRedWarps
                      · simp [hltW] at hE
                      · simp only [hltW, ↓reduceIte] at hE
                        split_ifs at hE with hltM
                        · simp only [GenCombinePC.coord.injEq, GenCoordPhase.stHead.injEq] at hE
                          exact ⟨by have := w'.isLt; omega, hE.symm, Or.inr hltM⟩
                        · simp at hE
                rcases hCases with ⟨hwLe, rfl, hCond⟩
                right
                by_cases hEqw : w'.val = w
                · have hwFin : w' = ⟨w, hwLt⟩ := Fin.ext hEqw
                  subst hwFin
                  have hMhLeHW : mh' ≤ hwVal := by dsimp [mh']; cases minH with | none => exact le_refl _ | some m => exact Nat.min_le_right m hwVal
                  obtain ⟨i, hi, x, hix, hxe, hnw, hord⟩ :=
                    hH.warpHeadHB c s d ⟨w, hwLt⟩ (by rw [hWHCell, readNatCell_of_nat]; omega)
                  refine ⟨u.history.length, by simp, occ, by simp [occ], rfl, fun k' h hst hk' j y kd mo hjy hpy hay => ?_⟩
                  rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                  · have h1 := genSimpleHB_append (hord k' h hst (by rw [hWHCell, readNatCell_of_nat]; omega) j y kd mo hjy' hpy hay) occ
                    have h2 : GenSimpleHB (generalCombineS4Launch G) (u.history ++ [occ])
                        (extChannelSlot G.cap G.hidden c.val s.val d.val (k' % G.cap) h.val) i u.history.length :=
                      genSimpleHB_sync hi hix hxe rfl rfl hnw (genSyncEdge_cta_load (c := extRecvCta c.val s.val) (by simp [extRedAgent, Agent.cta?]) (by simp [extCoordAgent, Agent.cta?]))
                    exact Relation.TransGen.trans h1 h2
                  · exact absurd hay (hNoSlot _ _ _ _ _ _ _)
                · cases minH with
                  | none =>
                    obtain ⟨i, hi, x, hix, hpx, hord⟩ :=
                      hH.coordScanRetHB c s d w' ⟨lh, w, by omega, Or.inr (Or.inr ⟨atPC, trivial⟩)⟩
                    refine ⟨u.history.length, by simp, occ, by simp [occ], rfl, fun k' h _ _ j y kd mo hjy hpy hay => ?_⟩
                    rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                    · have h1 := genSimpleHB_append (hord ⟨k' % G.cap, Nat.mod_lt _ G.cap_pos⟩ h j y kd mo hjy' hpy hay) occ
                      have h2 := genSimpleHB_po (l := generalCombineS4Launch G)
                        (p := extChannelSlot G.cap G.hidden c.val s.val d.val (k' % G.cap) h.val) (y := occ) hi hix hpx rfl
                      exact Relation.TransGen.trans h1 h2
                    · exact absurd hay (hNoSlot _ _ _ _ _ _ _)
                  | some m =>
                    have hMhLeM : mh' ≤ m := Nat.min_le_left m hwVal
                    have hCondM : w + 1 < G.numRedWarps ∨ lh < m := hCond.elim Or.inl (fun hlt => Or.inr (lt_of_lt_of_le hlt hMhLeM))
                    have hLtW : w'.val < w := Nat.lt_of_le_of_ne hwLe hEqw
                    obtain ⟨i, hi, x, hix, hpx, hord⟩ :=
                      hH.coordScanMinHB c s d w' m (lt_of_lt_of_le hmhPos hMhLeM) (Or.inl ⟨lh, w, hLtW, Or.inr ⟨hCondM, Or.inr ⟨atPC, trivial⟩⟩⟩)
                    refine ⟨u.history.length, by simp, occ, by simp [occ], rfl, fun k' h hst hk' j y kd mo hjy hpy hay => ?_⟩
                    rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                    · have h1 := genSimpleHB_append (hord k' h hst (by omega) j y kd mo hjy' hpy hay) occ
                      have h2 := genSimpleHB_po (l := generalCombineS4Launch G)
                        (p := extChannelSlot G.cap G.hidden c.val s.val d.val (k' % G.cap) h.val) (y := occ) hi hix hpx rfl
                      exact Relation.TransGen.trans h1 h2
                    · exact absurd hay (hNoSlot _ _ _ _ _ _ _)
              · have hne : extCoordAgent c.val s.val d.val ≠ extCoordAgent c0.val s0.val d0.val := fun hA =>
                  hEq (by obtain ⟨h1, h2, h3⟩ := extCoordAgent_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                exact Or.inl (hat.elim
                  (fun ⟨lh1, w1, hwLt1, h⟩ => Or.inl ⟨lh1, w1, hwLt1, h.elim
                    (fun h1 => Or.inl (gen_at_upd_ne_coord hne h1)) (fun ⟨hc, h2⟩ => Or.inr ⟨hc, gen_at_upd_ne_coord hne h2⟩)⟩)
                  (fun h => Or.inr (gen_at_upd_ne_coord hne h)))
      | stHead nh =>
        simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
        obtain ⟨rfl, rfl, rfl⟩ := hW
        cases hevs with
        | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
          cases hrest; cases hfire with
          | store =>
            rcases hBodyC with ⟨hHeadLt, -⟩
            let pHead := extChannelHead c0.val s0.val d0.val
            let occ : Occurrence := .issued (extCoordAgent c0.val s0.val d0.val)
              ⟨extCoordAgent c0.val s0.val d0.val, .access .store pHead (.atomic .sys .release), .store (.of .nat nh)⟩
            have hPut : (generalCombineS4Launch G).cells.put u.mem pHead (.of .nat nh) =
                u.mem.putCell pHead (.of .nat nh) := rfl
            have hNeReg : ∀ q : Addr, q.region ≠ "channel_head_idx" →
                (u.mem.putCell pHead (.of .nat nh)).cell q = u.mem.cell q :=
              fun q hne => putCell_ne_region u.mem _ hne
            have hWT : GenAccessWellTyped G occ := by
              intro p kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha
              obtain ⟨rfl, rfl, rfl⟩ := ha
              exact .sysSync (Or.inr (by simp [pHead, extChannelHead])) .release rfl
            have hNoSlot : ∀ c s d sl h kd m, ¬ occ.access (extChannelSlot G.cap G.hidden c s d sl h) kd m := by
              intro c s d sl h kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha
              have := congrArg Addr.region ha.2.1; simp [pHead, extChannelSlot, extChannelHead] at this
            have hNoWriteOfNe : ∀ q : Addr, q ≠ pHead → ∀ kd m, occ.access q kd m → kd.writes = false := by
              intro q hne kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha; exact absurd ha.2.1 hne
            refine genHBInv_snoc_nonSlot hH rfl hWT hNoSlot
              (fun c s d => by
                dsimp only; rw [hPut]
                by_cases hEq : c = c0.val ∧ s = s0.val ∧ d = d0.val
                · rcases hEq with ⟨rfl, rfl, rfl⟩
                  dsimp only [pHead]; rw [DistState.cell_putCell, readNatCell_of_nat]; exact Nat.le_of_lt hHeadLt
                · have hne : extChannelHead c s d ≠ pHead := fun hA =>
                    hEq (by obtain ⟨h1, h2, h3⟩ := extChannelHead_inj hA; exact ⟨h1, h2, h3⟩)
                  rw [DistState.cell_putCell_ne _ hne])
              (fun c s d => by dsimp only; rw [hPut, hNeReg _ (by simp [extSharedTail])])
              (fun c s d _ => Or.inl ⟨by dsimp only; rw [hPut, hNeReg _ (by simp [extChannelTail])],
                hNoWriteOfNe _ (fun hA => by have := congrArg Addr.region hA; simp [pHead, extChannelTail, extChannelHead] at this)⟩)
              ?_
              (fun c s d _ => Or.inl ⟨by dsimp only; rw [hPut, hNeReg _ (by simp [extSharedTail])],
                hNoWriteOfNe _ (fun hA => by have := congrArg Addr.region hA; simp [pHead, extSharedTail, extChannelHead] at this)⟩)
              (fun c s d w' sl ⟨t', h0', acc', sh', e', hh0', hm', hat⟩ =>
                Or.inl ⟨t', h0', acc', sh', e', hh0', hm',
                  gen_at_upd_ne_red (extCoordAgent_ne_red c0.val s0.val d0.val c.val s.val w'.val).symm hat⟩)
              (fun c s d w _ => Or.inl ⟨by dsimp only; rw [hPut, hNeReg _ (by simp [extWarpHead])],
                hNoWriteOfNe _ (fun hA => by have := congrArg Addr.region hA; simp [pHead, extWarpHead, extChannelHead] at this)⟩)
              (fun c s w _ => Or.inl ⟨by dsimp only; rw [hPut, hNeReg _ (by simp [extWarpRetired])],
                hNoWriteOfNe _ (fun hA => by have := congrArg Addr.region hA; simp [pHead, extWarpRetired, extChannelHead] at this)⟩)
              ?_ ?_ ?_ (fun c s d b _ hat => Or.inl (hSenderPres c s d b hat))
            · intro c s d lh1 nt1 _ hat
              left
              by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
              · rcases hEq with ⟨rfl, rfl, rfl⟩; have hE := genCoordAt_upd_self hat; injection hE with hE'; cases hE'
              · have hne : extCoordAgent c.val s.val d.val ≠ extCoordAgent c0.val s0.val d0.val := fun hA =>
                  hEq (by obtain ⟨h1, h2, h3⟩ := extCoordAgent_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                exact gen_at_upd_ne_coord hne hat
            · intro c s d w' ⟨lh1, w1, hwLt1, hat⟩
              left
              by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
              · rcases hEq with ⟨rfl, rfl, rfl⟩
                rcases hat with hat1 | hat1 <;> (have hE := genCoordAt_upd_self hat1; injection hE with hE'; cases hE')
              · have hne : extCoordAgent c.val s.val d.val ≠ extCoordAgent c0.val s0.val d0.val := fun hA =>
                  hEq (by obtain ⟨h1, h2, h3⟩ := extCoordAgent_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                exact ⟨lh1, w1, hwLt1, hat.elim (fun h => Or.inl (gen_at_upd_ne_coord hne h)) (fun h => Or.inr (gen_at_upd_ne_coord hne h))⟩
            · intro c s d w' mh _ hat
              left
              by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
              · rcases hEq with ⟨rfl, rfl, rfl⟩
                rcases hat with ⟨lh1, w1, _, hat1 | ⟨_, hat1⟩⟩ | hat1 <;>
                  (have hE := genCoordAt_upd_self hat1; injection hE with hE'; cases hE')
              · have hne : extCoordAgent c.val s.val d.val ≠ extCoordAgent c0.val s0.val d0.val := fun hA =>
                  hEq (by obtain ⟨h1, h2, h3⟩ := extCoordAgent_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                exact hat.elim
                  (fun ⟨lh1, w1, hwLt1, h⟩ => Or.inl ⟨lh1, w1, hwLt1, h.elim
                    (fun h1 => Or.inl (gen_at_upd_ne_coord hne h1)) (fun ⟨hc, h2⟩ => Or.inr ⟨hc, gen_at_upd_ne_coord hne h2⟩)⟩)
                  (fun h => Or.inr (gen_at_upd_ne_coord hne h))
            · intro c s d _
              by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
              · rcases hEq with ⟨rfl, rfl, rfl⟩
                right
                refine ⟨u.history.length, by simp, occ, by simp [occ, pHead], rfl,
                  genNoWriteAfter_self u.history occ pHead, fun w' k' h hst hk' j y kd mo hjy hpy hay => ?_⟩
                dsimp only at hst hk'
                rw [hPut, hNeReg _ (by simp [extSharedTail])] at hst
                rw [hPut] at hk'; dsimp only [pHead] at hk'; rw [DistState.cell_putCell, readNatCell_of_nat] at hk'
                obtain ⟨i, hi, x, hix, hpx, hord⟩ :=
                  hH.coordScanMinHB c s d w' nh (by omega) (Or.inr (Or.inr ⟨atPC, trivial⟩))
                rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                · have h1 := genSimpleHB_append (hord k' h hst hk' j y kd mo hjy' hpy hay) occ
                  have h2 := genSimpleHB_po (l := generalCombineS4Launch G)
                    (p := extChannelSlot G.cap G.hidden c.val s.val d.val (k' % G.cap) h.val) (y := occ) hi hix hpx rfl
                  exact Relation.TransGen.trans h1 h2
                · exact absurd hay (hNoSlot _ _ _ _ _ _ _)
              · have hne : extChannelHead c.val s.val d.val ≠ pHead := fun hA =>
                  hEq (by obtain ⟨h1, h2, h3⟩ := extChannelHead_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                exact Or.inl ⟨by dsimp only; rw [hPut, DistState.cell_putCell_ne _ hne], hNoWriteOfNe _ hne⟩

private theorem genHBInv_step_fire_red {G : GeneralCombineParams}
    {back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)} {σ₀ : DistState}
    {u : Config GenCombinePC} {c0 : Fin G.numChannels} {s0 : Fin G.n} {w0 : Fin G.numRedWarps}
    {em : Emission} {t : List Emission} {k : List (Option MemCell) → GenCombinePC}
    {final : Machine} {vals : List (Option MemCell)}
    (hInv : GenExecInv G back false false false σ₀ u)
    (hH : GenHBInv G u)
    (atPC : u.pc (extRedAgent c0.val s0.val w0.val) = some (.waiting em t k))
    (hevs : FireGroup (generalCombineS4Launch G) (extRedAgent c0.val s0.val w0.val)
      u.toMachine (em :: t) final vals) :
    GenHBInv G
      { mem := final.mem
        history := final.history
        pending := final.pending
        pc := Function.update u.pc (extRedAgent c0.val s0.val w0.val) (some (.ready (k vals))) } := by
  have hSenderPres : ∀ {m : DistState} {h : History} {p : List Outstanding} {pc' : GenCombinePC}
      (c : Fin G.numChannels) (s d : Fin G.n) (b : Nat),
      let cfg' : Config GenCombinePC := ⟨⟨m, h, p⟩, Function.update u.pc (extRedAgent c0.val s0.val w0.val) (some (.ready pc'))⟩
      ((∃ k1 h1, genSenderAt G c s d cfg' (.loadSrc b k1 h1)) ∨
       (∃ k1 h1 val1, genSenderAt G c s d cfg' (.storeSlot b k1 h1 val1)) ∨
       genSenderAt G c s d cfg' (.pubTail b)) →
      (∃ k1 h1, genSenderAt G c s d u (.loadSrc b k1 h1)) ∨
      (∃ k1 h1 val1, genSenderAt G c s d u (.storeSlot b k1 h1 val1)) ∨
      genSenderAt G c s d u (.pubTail b) := by
    intro m h p pc' c s d b cfg' hat
    have hne := extSenderAgent_ne_red c.val s.val d.val c0.val s0.val w0.val
    exact hat.elim (fun ⟨k1, h1, h1'⟩ => Or.inl ⟨k1, h1, gen_at_upd_ne_sender hne h1'⟩)
      (fun h' => h'.elim (fun ⟨k1, h1, v1, h2'⟩ => Or.inr (Or.inl ⟨k1, h1, v1, gen_at_upd_ne_sender hne h2'⟩))
        (fun h2' => Or.inr (Or.inr (gen_at_upd_ne_sender hne h2'))))
  rcases hInv.red c0 s0 w0 with ⟨oR, hpcR, hRet, -, -, hBodyR⟩
  cases oR with
  | none => rw [hpcR] at atPC; cases atPC
  | some phR =>
    rcases hpcR with hRd | ⟨hW, hGR⟩
    · rw [hRd] at atPC; cases atPC
    · rw [atPC] at hW
      cases phR with
      | done => cases hGR
      | loadSH t0 d0 acc sh =>
        simp only [genRedWaitingGuard] at hGR
        simp only [genRedNext, hGR, Next.cursor] at hW
        obtain ⟨rfl, rfl, rfl⟩ := hW
        cases hevs with
        | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
          cases hrest; cases hfire with
          | load =>
            let occ : Occurrence := .issued (extRedAgent c0.val s0.val w0.val)
              ⟨extRedAgent c0.val s0.val w0.val,
                .access .load (extSendHeadAddr G.n s0.val t0 d0) .plain, .noValue⟩
            have hWT : GenAccessWellTyped G occ := by
              intro p kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha
              obtain ⟨rfl, rfl, rfl⟩ := ha; exact .readOnly (Or.inr (by simp [extSendHeadAddr])) rfl
            have hNoSlot : ∀ c s d sl h kd m, ¬ occ.access (extChannelSlot G.cap G.hidden c s d sl h) kd m := by
              intro c s d sl h kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha
              have := congrArg Addr.region ha.2.1; simp [extChannelSlot, extSendHeadAddr] at this
            have hNoWrite : ∀ q kd m, occ.access q kd m → kd.writes = false := by
              intro q kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha; rw [ha.1]; rfl
            refine genHBInv_snoc_nonSlot hH rfl hWT hNoSlot (fun _ _ _ => le_refl _) (fun _ _ _ => le_refl _)
              (fun _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩)
              (fun c s d _ _ _ hat => Or.inl (gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) hat))
              (fun _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩) ?_
              (fun _ _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩) (fun _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩)
              (fun c s d w ⟨lh, w1, hwLt, hat⟩ => Or.inl ⟨lh, w1, hwLt,
                hat.elim (fun h => Or.inl (gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) h))
                  (fun h => Or.inr (gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) h))⟩)
              (fun c s d w mh _ hat => Or.inl (hat.elim
                (fun ⟨lh, w1, hwLt, h⟩ => Or.inl ⟨lh, w1, hwLt, h.elim
                  (fun h1 => Or.inl (gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) h1))
                  (fun ⟨hc, h2⟩ => Or.inr ⟨hc, gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) h2⟩)⟩)
                (fun h => Or.inr (gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) h))))
              (fun _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩) (fun c s d b _ hat => Or.inl (hSenderPres c s d b hat))
            intro c s d w sl ⟨t', h0', acc', sh', e', hh0', hm', hat⟩
            left
            by_cases hEq : c = c0 ∧ s = s0 ∧ w = w0
            · rcases hEq with ⟨rfl, rfl, rfl⟩
              have hE := genRedAt_upd_self hat; dsimp only at hE
              split_ifs at hE
              · injection hE with hE'; cases hE'
              · unfold genRedAdvancePeer at hE; split_ifs at hE <;> (injection hE with hE'; cases hE')
            · have hne : extRedAgent c.val s.val w.val ≠ extRedAgent c0.val s0.val w0.val := fun hA =>
                hEq (by obtain ⟨h1, h2, h3⟩ := extRedAgent_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
              exact ⟨t', h0', acc', sh', e', hh0', hm', gen_at_upd_ne_red hne hat⟩
      | waitST t0 d0 acc sh e =>
        simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
        obtain ⟨rfl, rfl, rfl⟩ := hW
        cases hevs with
        | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
          cases hrest; cases hfire with
          | wait _ _ _ _ _ old hRead hCmp =>
            rcases hBodyR with ⟨hLo0, hW0, hHi0, hd0, heEq, he0, hwh0, hsh0, hacc0⟩
            let ht0 : t0 < G.T := Nat.lt_of_lt_of_le hHi0 (G.chTokenEnd_le_T c0)
            have hRt0 : ⟨d0, hd0⟩ ∈ G.R.dest s0 ⟨t0, ht0⟩ :=
              (G.chSendHead_nonneg c0 s0 ⟨t0, ht0⟩ ⟨d0, hd0⟩).mp (heEq ▸ he0)
            have hEToNat : e.toNat = G.chPos c0 s0 ⟨d0, hd0⟩ t0 := by
              rw [heEq]; exact G.chSendHead_toNat c0 s0 ⟨t0, ht0⟩ ⟨d0, hd0⟩ hRt0
            obtain ⟨stVal, hSTCell⟩ := hInv.mem_st c0 s0 ⟨d0, hd0⟩
            have hOld : stVal = old := by
              simp only [Machine.count?, hSTCell, MemCell.readAs_of_same, Option.some.injEq] at hRead; exact hRead
            subst hOld
            have hSTLt : e.toNat < readNatCell (u.mem.cell (extSharedTail c0.val s0.val d0)) := by
              rw [hSTCell, readNatCell_of_nat]; dsimp [Cmp.holds] at hCmp; omega
            have hHeadLe : readNatCell (u.mem.cell (extChannelHead c0.val s0.val d0)) ≤ e.toNat := by
              rw [hEToNat]
              exact genRed_head_le_chPos_of_not_released (back := back) (oR := some (.waitST t0 d0 acc sh e))
                c0 s0 ⟨d0, hd0⟩ w0 (hInv.head_le_wh c0 s0 ⟨d0, hd0⟩ w0) hRet
                ⟨hLo0, hW0, hHi0, hd0, heEq, he0, hwh0, hsh0, hacc0⟩ hLo0 hHi0 hW0 hRt0 (le_refl t0)
            let occ : Occurrence := .issued (extRedAgent c0.val s0.val w0.val)
              ⟨extRedAgent c0.val s0.val w0.val,
                .wait (.word (extSharedTail c0.val s0.val d0)) .ge (e.toNat + 1) (.atomic .cta .acquire), .noValue⟩
            have hWT : GenAccessWellTyped G occ := by
              intro p kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha
              obtain ⟨rfl, rfl, rfl⟩ := ha
              exact .ctaSync c0 s0 (Or.inl (by simp [extSharedTail])) (by simp [extSharedTail])
                (by simp [occ, Occurrence.owner, extRedAgent, Agent.cta?]) .acquire rfl
            have hNoSlot : ∀ c s d sl h kd m, ¬ occ.access (extChannelSlot G.cap G.hidden c s d sl h) kd m := by
              intro c s d sl h kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha
              have := congrArg Addr.region ha.2.1; simp [extChannelSlot, extSharedTail] at this
            have hNoWrite : ∀ q kd m, occ.access q kd m → kd.writes = false := by
              intro q kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha; rw [ha.1]; rfl
            refine genHBInv_snoc_nonSlot hH rfl hWT hNoSlot (fun _ _ _ => le_refl _) (fun _ _ _ => le_refl _)
              (fun _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩)
              (fun c s d _ _ _ hat => Or.inl (gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) hat))
              (fun _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩) ?_
              (fun _ _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩) (fun _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩)
              (fun c s d w ⟨lh, w1, hwLt, hat⟩ => Or.inl ⟨lh, w1, hwLt,
                hat.elim (fun h => Or.inl (gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) h))
                  (fun h => Or.inr (gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) h))⟩)
              (fun c s d w mh _ hat => Or.inl (hat.elim
                (fun ⟨lh, w1, hwLt, h⟩ => Or.inl ⟨lh, w1, hwLt, h.elim
                  (fun h1 => Or.inl (gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) h1))
                  (fun ⟨hc, h2⟩ => Or.inr ⟨hc, gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) h2⟩)⟩)
                (fun h => Or.inr (gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) h))))
              (fun _ _ _ _ => Or.inl ⟨rfl, hNoWrite _⟩) (fun c s d b _ hat => Or.inl (hSenderPres c s d b hat))
            intro c s d w sl ⟨t', h0', acc', sh', e', hh0', hm', hat⟩
            by_cases hEq : c = c0 ∧ s = s0 ∧ w = w0
            · rcases hEq with ⟨rfl, rfl, rfl⟩
              have hE := genRedAt_upd_self hat
              injection hE with hE'; injection hE' with _ hdE _ _ _ heE
              have hdFin : d = ⟨d0, hd0⟩ := Fin.ext hdE.symm
              subst hdFin; subst heE
              right
              obtain ⟨i, hi, x, hix, hxe, hnw, hord⟩ := hH.sharedTailHB c s ⟨d0, hd0⟩ (by dsimp only; omega)
              refine ⟨u.history.length, by simp, occ, by simp [occ], rfl, fun h j y kd mo hjy hpy hay => ?_⟩
              rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
              · have h1 := genSimpleHB_append (hord e.toNat h hHeadLe hSTLt j y kd mo hjy' hpy (by rwa [hm'])) occ
                have h2 : GenSimpleHB (generalCombineS4Launch G) (u.history ++ [occ])
                    (extChannelSlot G.cap G.hidden c.val s.val d0 sl.val h.val) i u.history.length :=
                  genSimpleHB_sync hi hix hxe rfl rfl hnw (genSyncEdge_cta_wait (c := extRecvCta c.val s.val) (by simp [extCoordAgent, Agent.cta?]) (by simp [extRedAgent, Agent.cta?]))
                exact Relation.TransGen.trans (by rwa [hm'] at h1) h2
              · exact absurd hay (hNoSlot _ _ _ _ _ _ _)
            · have hne : extRedAgent c.val s.val w.val ≠ extRedAgent c0.val s0.val w0.val := fun hA =>
                hEq (by obtain ⟨h1, h2, h3⟩ := extRedAgent_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
              exact Or.inl ⟨t', h0', acc', sh', e', hh0', hm', gen_at_upd_ne_red hne hat⟩
      | loadSlot t0 d0 h0 acc sh e =>
        -- SLOT READ: proves `slotOrd` via `redWaitHB`, and preserves all reverse-HB invariants via
        -- `mHead ≤ mWH ≤ e.toNat < mST ≤ k < mHead + cap → e.toNat % cap ≠ k % cap`!
        simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
        obtain ⟨rfl, rfl, rfl⟩ := hW
        cases hevs with
        | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
          cases hrest; cases hfire with
          | load =>
            rcases hBodyR with ⟨hLo0, hW0, hh0, hHi0, hd0, heEq, he0, hSTLt, hwh0, hsh0, hacc0⟩
            let ht0 : t0 < G.T := Nat.lt_of_lt_of_le hHi0 (G.chTokenEnd_le_T c0)
            have hRt0 : ⟨d0, hd0⟩ ∈ G.R.dest s0 ⟨t0, ht0⟩ :=
              (G.chSendHead_nonneg c0 s0 ⟨t0, ht0⟩ ⟨d0, hd0⟩).mp (heEq ▸ he0)
            have hEToNat : e.toNat = G.chPos c0 s0 ⟨d0, hd0⟩ t0 := by
              rw [heEq]; exact G.chSendHead_toNat c0 s0 ⟨t0, ht0⟩ ⟨d0, hd0⟩ hRt0
            have hWHLeE : readNatCell (u.mem.cell (extWarpHead c0.val s0.val w0.val d0)) ≤ e.toNat := by
              rw [hEToNat]; exact genWarpHeadAtTok_le_chPos G c0 s0 ⟨d0, hd0⟩ hHi0 hRt0 hLo0 (hwh0 ⟨d0, hd0⟩)
            have hHeadLeE : readNatCell (u.mem.cell (extChannelHead c0.val s0.val d0)) ≤ e.toNat :=
              le_trans (hInv.head_le_wh c0 s0 ⟨d0, hd0⟩ w0 hRet) hWHLeE
            let pSlot := extChannelSlot G.cap G.hidden c0.val s0.val d0 (e.toNat % G.cap) h0
            let occ : Occurrence := .issued (extRedAgent c0.val s0.val w0.val)
              ⟨extRedAgent c0.val s0.val w0.val, .access .load pSlot .plain, .noValue⟩
            have hOccNotSender : ∀ c s d, occ.program? ≠ some (extSenderAgent c s d) := by
              intro c s d hEq; simp only [occ, Occurrence.program?, Option.some.injEq] at hEq
              exact extSenderAgent_ne_red _ _ _ _ _ _ hEq.symm
            have hNoWrite : ∀ q kd m, occ.access q kd m → kd.writes = false := by
              intro q kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha; rw [ha.1]; rfl
            have hWT : GenAccessWellTyped G occ := by
              intro p kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha
              obtain ⟨rfl, rfl, rfl⟩ := ha
              exact .slot c0 s0 ⟨d0, hd0⟩ ⟨e.toNat % G.cap, Nat.mod_lt _ G.cap_pos⟩ ⟨h0, hh0⟩ rfl rfl (Or.inr ⟨w0, rfl, rfl⟩)
            have hNoColBound : ∀ (c : Fin G.numChannels) (s d : Fin G.n) (w : Fin G.numRedWarps) (k' : Nat) (h : Fin G.hidden) (B : Nat),
                (c = c0 ∧ s = s0 ∧ d.val = d0 ∧ w = w0 → B ≤ e.toNat) →
                readNatCell (u.mem.cell (extSharedTail c.val s.val d.val)) ≤ k' →
                k' < B + G.cap →
                occ.program? = some (extRedAgent c.val s.val w.val) →
                ∀ kd mo, ¬ occ.access (extChannelSlot G.cap G.hidden c.val s.val d.val (k' % G.cap) h.val) kd mo := by
              intro c s d w k' h B hB hst hk' hpy kd mo ha
              simp [occ, gen_occ_access_mem, Event.accesses] at ha
              obtain ⟨hEqc, hEqs, hEqd, hEqsl, -⟩ := extChannelSlot_inj h.isLt hh0 ha.2.1
              simp only [occ, Occurrence.program?, Option.some.injEq] at hpy
              have hwEq : w = w0 := Fin.ext (extRedAgent_inj hpy).2.2.symm
              have hc : c = c0 := Fin.ext hEqc; have hs : s = s0 := Fin.ext hEqs
              have hBLt := hB ⟨hc, hs, hEqd, hwEq⟩
              subst hc; subst hs; subst hwEq
              have hdFin : d = ⟨d0, hd0⟩ := Fin.ext hEqd; subst hdFin
              have heLtK : e.toNat < k' := by rw [hEToNat]; dsimp only at hst; exact lt_of_lt_of_le hSTLt hst
              have hkLtE : k' < e.toNat + G.cap := by omega
              exact genSlot_ne_mod G.cap_pos heLtK hkLtE hEqsl.symm
            refine
              { wellTyped := fun k' z hkz => by
                  rcases genGetElem?_snoc_cases hkz with ⟨_, hkz'⟩ | ⟨_, rfl⟩
                  · exact hH.wellTyped k' z hkz'
                  · exact hWT
                slotOrd := fun c s d sl h i j x y kd1 kd2 m1 m2 hij hix hjy hax hay hw => by
                  rcases genGetElem?_snoc_cases hix with ⟨hiLt, hix'⟩ | ⟨rfl, rfl⟩
                  · rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨rfl, rfl⟩
                    · exact genSimpleHB_append (hH.slotOrd c s d sl h i j x y kd1 kd2 m1 m2 hij hix' hjy' hax hay hw) occ
                    · simp [gen_occ_access_mem, Event.accesses] at hay
                      have hkd2 : kd2 = .load := hay.1
                      have hkd1w : kd1.writes = true := hw.resolve_right (by rw [hkd2]; decide)
                      obtain ⟨hEqc, hEqs, hEqd, hEqsl, -⟩ := extChannelSlot_inj h.isLt hh0 hay.2.1
                      have hc : c = c0 := Fin.ext hEqc; have hs : s = s0 := Fin.ext hEqs
                      have hdFin : d = ⟨d0, hd0⟩ := Fin.ext hEqd
                      subst hc; subst hs; subst hdFin
                      cases hH.wellTyped i x hix' _ kd1 m1 hax with
                      | readOnly hreg _ => rcases hreg with h1 | h1 <;> simp [extChannelSlot] at h1
                      | sysSync hreg _ _ => rcases hreg with h1 | h1 <;> simp [extChannelSlot] at h1
                      | ctaSync _ _ hreg _ _ _ _ => rcases hreg with h1 | h1 | h1 <;> simp [extChannelSlot] at h1
                      | recvOut _ _ _ hp _ => have := congrArg Addr.region hp; simp [extChannelSlot, extRecvOut] at this
                      | slot c1 s1 d1 sl1 h1 hp1 _ hprog1 =>
                        obtain ⟨hc1, hs1, hd1, -, -⟩ := extChannelSlot_inj h.isLt h1.isLt hp1
                        have hc1' : c1 = c := Fin.ext hc1.symm; have hs1' : s1 = s := Fin.ext hs1.symm
                        have hd1' : d1 = ⟨d0, hd0⟩ := Fin.ext hd1.symm
                        cases hc1'; cases hs1'; cases hd1'
                        rcases hprog1 with ⟨hpx, _⟩ | ⟨_, _, hkd1l⟩
                        · obtain ⟨iR, hiR, xR, hixR, hpxR, hordR⟩ :=
                            hH.redWaitHB c s ⟨d0, hd0⟩ w0 sl ⟨t0, h0, acc, sh, e, hh0, hEqsl.symm, Or.inr ⟨atPC, trivial⟩⟩
                          have h1 := genSimpleHB_append (hordR h i x kd1 m1 hix' hpx hax) occ
                          have h2 := genSimpleHB_po (l := generalCombineS4Launch G)
                            (p := extChannelSlot G.cap G.hidden c.val s.val d0 sl.val h.val) (y := occ) hiR hixR hpxR rfl
                          exact Relation.TransGen.trans h1 h2
                        · rw [hkd1l] at hkd1w; cases hkd1w
                  · exfalso
                    have hjLt := (List.getElem?_eq_some_iff.mp hjy).1; simp at hjLt; omega
                noReadBefore := fun c s d w k' h hst hk' j y kd mo hjy hpy hay => by
                  rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                  · exact hH.noReadBefore c s d w k' h hst hk' j y kd mo hjy' hpy hay
                  · exact hNoColBound c s d w k' h 0 (fun _ => Nat.zero_le _) hst (by omega) hpy kd mo hay
                tailHB := fun c s d hpos => by
                  obtain ⟨i, hi, x, hix, hxe, hnw, hord⟩ := hH.tailHB c s d hpos
                  refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hxe,
                    genNoWriteAfter_append hnw (hNoWrite _), fun r h hHead hr j y kd mo hjy hpy hay => ?_⟩
                  rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                  · exact genSimpleHB_append (hord r h hHead hr j y kd mo hjy' hpy hay) occ
                  · exact absurd hpy (hOccNotSender _ _ _)
                coordTailHB := fun c s d lh nt hpos hat => by
                  have hat' := gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) hat
                  obtain ⟨i, hi, x, hix, hpx, hord⟩ := hH.coordTailHB c s d lh nt hpos hat'
                  refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hpx,
                    fun r h hHead hr j y kd mo hjy hpy hay => ?_⟩
                  rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                  · exact genSimpleHB_append (hord r h hHead hr j y kd mo hjy' hpy hay) occ
                  · exact absurd hpy (hOccNotSender _ _ _)
                sharedTailHB := fun c s d hpos => by
                  obtain ⟨i, hi, x, hix, hxe, hnw, hord⟩ := hH.sharedTailHB c s d hpos
                  refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hxe,
                    genNoWriteAfter_append hnw (hNoWrite _), fun r h hHead hr j y kd mo hjy hpy hay => ?_⟩
                  rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                  · exact genSimpleHB_append (hord r h hHead hr j y kd mo hjy' hpy hay) occ
                  · exact absurd hpy (hOccNotSender _ _ _)
                redWaitHB := fun c s d w sl ⟨t', h0', acc', sh', e', hh0', hm', hat⟩ => by
                  have hat' : ∃ t1 h1 acc1 sh1 e1, h1 < G.hidden ∧ e1.toNat % G.cap = sl.val ∧
                      genRedAt G c s w u (.loadSlot t1 d.val h1 acc1 sh1 e1) := by
                    by_cases hEq : c = c0 ∧ s = s0 ∧ w = w0
                    · rcases hEq with ⟨rfl, rfl, rfl⟩
                      have hE := genRedAt_upd_self hat; dsimp only at hE
                      split_ifs at hE
                      · injection hE with hE'; injection hE' with _ hdE _ _ _ heE
                        exact ⟨t0, h0, acc, sh, e, hh0, by rw [heE]; exact hm', by rw [← hdE]; exact Or.inr ⟨atPC, trivial⟩⟩
                      · unfold genRedAdvancePeer at hE; split_ifs at hE <;> (injection hE with hE'; cases hE')
                    · have hne : extRedAgent c.val s.val w.val ≠ extRedAgent c0.val s0.val w0.val := fun hA =>
                        hEq (by obtain ⟨h1, h2, h3⟩ := extRedAgent_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                      exact ⟨t', h0', acc', sh', e', hh0', hm', gen_at_upd_ne_red hne hat⟩
                  obtain ⟨i, hi, x, hix, hpx, hord⟩ := hH.redWaitHB c s d w sl hat'
                  refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hpx,
                    fun h j y kd mo hjy hpy hay => ?_⟩
                  rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                  · exact genSimpleHB_append (hord h j y kd mo hjy' hpy hay) occ
                  · exact absurd hpy (hOccNotSender _ _ _)
                warpHeadHB := fun c s d w hpos => by
                  obtain ⟨i, hi, x, hix, hxe, hnw, hord⟩ := hH.warpHeadHB c s d w hpos
                  refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hxe,
                    genNoWriteAfter_append hnw (hNoWrite _), fun k' h hst hk' j y kd mo hjy hpy hay => ?_⟩
                  rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                  · exact genSimpleHB_append (hord k' h hst hk' j y kd mo hjy' hpy hay) occ
                  · exact absurd hay (hNoColBound c s d w k' h (readNatCell (u.mem.cell (extWarpHead c.val s.val w.val d.val)))
                      (fun ⟨hc, hs, hd, hw⟩ => by subst hc; subst hs; subst hw; rw [hd]; exact hWHLeE) hst hk' hpy kd mo)
                warpRetiredHB := fun c s w h1 => by
                  obtain ⟨i, hi, x, hix, hxe, hnw, hord⟩ := hH.warpRetiredHB c s w h1
                  refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hxe,
                    genNoWriteAfter_append hnw (hNoWrite _), fun d sl h j y kd mo hjy hpy hay => ?_⟩
                  rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                  · exact genSimpleHB_append (hord d sl h j y kd mo hjy' hpy hay) occ
                  · exfalso
                    simp only [Occurrence.program?, Option.some.injEq] at hpy
                    obtain ⟨hc, hs, hw⟩ := extRedAgent_inj hpy
                    have hc' : c = c0 := Fin.ext hc.symm; have hs' : s = s0 := Fin.ext hs.symm; have hw' : w = w0 := Fin.ext hw.symm
                    subst hc'; subst hs'; subst hw'; rw [hRet] at h1; cases h1
                coordScanRetHB := fun c s d w ⟨lh, w1, hwLt, hat⟩ => by
                  have hat' := hat.elim
                    (fun h => Or.inl (gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) h))
                    (fun h => Or.inr (gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) h))
                  obtain ⟨i, hi, x, hix, hpx, hord⟩ := hH.coordScanRetHB c s d w ⟨lh, w1, hwLt, hat'⟩
                  refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hpx,
                    fun sl h j y kd mo hjy hpy hay => ?_⟩
                  rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                  · exact genSimpleHB_append (hord sl h j y kd mo hjy' hpy hay) occ
                  · exfalso
                    simp only [Occurrence.program?, Option.some.injEq] at hpy
                    obtain ⟨hc, hs, hw⟩ := extRedAgent_inj hpy
                    have hc' : c = c0 := Fin.ext hc.symm; have hs' : s = s0 := Fin.ext hs.symm; have hw' : w = w0 := Fin.ext hw.symm
                    subst hc'; subst hs'; subst hw'
                    -- `hInv.coord c s d` says `warp_retired w = 1`, contradicting `hRet = 0`!
                    rcases hInv.coord c s d with ⟨oC, hpcC, hBodyC⟩
                    have hRet1 : readNatCell (u.mem.cell (extWarpRetired c.val s.val w.val)) = 1 := by
                      cases oC with
                      | none => rcases hat' with (h1 | ⟨h2, -⟩) | (h1 | ⟨h2, -⟩) <;> rw [hpcC] at * <;> (try cases h1) <;> (try cases h2)
                      | some phC =>
                        cases phC with
                        | scanRet lh' w' minH' =>
                          rcases hat' with hat1 | hat1
                          · have ⟨hwE, hmE⟩ : w' = w1 ∧ minH' = none := by
                              rcases hpcC with hRd | ⟨hW', -⟩
                              · have hE := genCoordAt_ready_inj hRd hat1; injection hE with _ hwE hmE; exact ⟨hwE, hmE⟩
                              · rcases hat1 with hRd' | ⟨hW'', -⟩
                                · rw [hRd'] at hW'; simp [genCoordNext, Next.cursor] at hW'
                                · rw [hW'] at hW''; simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW''
                                  have hk := congrFun hW''.2.2 [some (.of .nat 0)]; simp at hk
                                  exact ⟨hk.2.1, hk.2.2⟩
                            subst hwE; subst hmE; exact hBodyC.2.2 w hwLt
                          · exfalso; rcases hpcC with hRd | ⟨hW', -⟩
                            · cases genCoordAt_ready_inj hRd hat1
                            · rcases hat1 with hRd' | ⟨hW'', -⟩
                              · rw [hRd'] at hW'; simp [genCoordNext, Next.cursor] at hW'
                              · rw [hW'] at hW''; simp [genCoordNext, Next.cursor, extWarpRetired, extWarpHead] at hW''
                        | scanHead lh' w' minH' =>
                          rcases hat' with hat1 | hat1
                          · exfalso; rcases hpcC with hRd | ⟨hW', -⟩
                            · cases genCoordAt_ready_inj hRd hat1
                            · rcases hat1 with hRd' | ⟨hW'', -⟩
                              · rw [hRd'] at hW'; simp [genCoordNext, Next.cursor] at hW'
                              · rw [hW'] at hW''; simp [genCoordNext, Next.cursor, extWarpRetired, extWarpHead] at hW''
                          · have ⟨hwE, hmE⟩ : w' = w1 ∧ minH' = none := by
                              rcases hpcC with hRd | ⟨hW', -⟩
                              · have hE := genCoordAt_ready_inj hRd hat1; injection hE with _ hwE hmE; exact ⟨hwE, hmE⟩
                              · rcases hat1 with hRd' | ⟨hW'', -⟩
                                · rw [hRd'] at hW'; simp [genCoordNext, Next.cursor] at hW'
                                · rw [hW'] at hW''; simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW''
                                  have hA := congrArg Emission.event hW''.1; simp only [Event.access.injEq] at hA
                                  have hwE : w' = w1 := (extWarpHead_inj hA.2.1).2.2.1
                                  subst hwE
                                  refine ⟨rfl, ?_⟩
                                  cases minH' with
                                  | none => rfl
                                  | some m =>
                                    exfalso
                                    have hk := congrFun hW''.2.2 [some (.of .nat (max lh lh' + m + 1))]
                                    simp only [List.head?_cons, Option.join_some, readNatCellOpt_some_nat, genCoordAdvanceScan] at hk
                                    by_cases hltW : w' + 1 < G.numRedWarps
                                    · simp only [hltW, ↓reduceIte, GenCombinePC.coord.injEq, GenCoordPhase.scanRet.injEq, Option.some.injEq] at hk; omega
                                    · simp only [hltW, ↓reduceIte, show lh < max lh lh' + m + 1 by omega] at hk
                                      split_ifs at hk <;> simp at hk
                            subst hwE; subst hmE; exact hBodyC.2.2 w hwLt
                        | done =>
                          exfalso; rcases hpcC with hRd | ⟨-, hG'⟩
                          · rcases hat' with hat1 | hat1 <;> (have := genCoordAt_ready_inj hRd hat1; cases this)
                          · cases hG'
                        | checkRet _ _ _ =>
                          exfalso; rcases hpcC with hRd | ⟨hW', -⟩
                          · rcases hat' with hat1 | hat1 <;> (have := genCoordAt_ready_inj hRd hat1; cases this)
                          · rcases hat' with (hRd' | ⟨hW'', -⟩) | (hRd' | ⟨hW'', -⟩)
                            · rw [hRd'] at hW'; simp [genCoordNext, Next.cursor] at hW'
                            · rw [hW'] at hW''; simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW''
                              have hk := congrFun hW''.2.2 [some (.of .nat 0)]; simp at hk; split_ifs at hk <;> cases hk
                            · rw [hRd'] at hW'; simp [genCoordNext, Next.cursor] at hW'
                            · rw [hW'] at hW''; simp [genCoordNext, Next.cursor, extWarpRetired, extWarpHead] at hW''
                        | ldTail _ | stSharedTail _ _ | stHead _ =>
                          exfalso; rcases hpcC with hRd | ⟨hW', -⟩
                          · rcases hat' with hat1 | hat1 <;> (have := genCoordAt_ready_inj hRd hat1; cases this)
                          · rcases hat' with (hRd' | ⟨hW'', -⟩) | (hRd' | ⟨hW'', -⟩)
                            · rw [hRd'] at hW'; simp [genCoordNext, Next.cursor] at hW'
                            · rw [hW'] at hW''; simp [genCoordNext, Next.cursor, extWarpRetired, extChannelTail, extSharedTail, extChannelHead] at hW''
                            · rw [hRd'] at hW'; simp [genCoordNext, Next.cursor] at hW'
                            · rw [hW'] at hW''; simp [genCoordNext, Next.cursor, extWarpHead, extChannelTail, extSharedTail, extChannelHead] at hW''
                    rw [hRet] at hRet1; cases hRet1
                coordScanMinHB := fun c s d w mh hpos hat => by
                  have hat' : ((∃ lh w1, w.val < w1 ∧ (genCoordAt G c s d u (.scanRet lh w1 (some mh)) ∨
                      ((w1 + 1 < G.numRedWarps ∨ lh < mh) ∧ genCoordAt G c s d u (.scanHead lh w1 (some mh))))) ∨
                      genCoordAt G c s d u (.stHead mh)) := by
                    rcases hat with ⟨lh, w1, hwLt, h1 | ⟨hc, h2⟩⟩ | h
                    · exact Or.inl ⟨lh, w1, hwLt, Or.inl (gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) h1)⟩
                    · exact Or.inl ⟨lh, w1, hwLt, Or.inr ⟨hc, gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) h2⟩⟩
                    · exact Or.inr (gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) h)
                  obtain ⟨i, hi, x, hix, hpx, hord⟩ := hH.coordScanMinHB c s d w mh hpos hat'
                  refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hpx,
                    fun k' h hst hk' j y kd mo hjy hpy hay => ?_⟩
                  rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                  · exact genSimpleHB_append (hord k' h hst hk' j y kd mo hjy' hpy hay) occ
                  · exfalso
                    refine hNoColBound c s d w k' h mh ?_ hst hk' hpy kd mo hay
                    rintro ⟨rfl, rfl, hdEq, rfl⟩
                    have hdFin : d = ⟨d0, hd0⟩ := Fin.ext hdEq; subst hdFin
                    -- `hInv.coord c s d` gives `mh ≤ mWH ≤ e.toNat`!
                    have hMhLeWH : mh ≤ readNatCell (u.mem.cell (extWarpHead c.val s.val w.val d0)) := by
                      rcases hInv.coord c s ⟨d0, hd0⟩ with ⟨oC, hpcC, hBodyC⟩
                      cases oC with
                      | none => rcases hat' with ⟨_, _, _, (h1 | ⟨h2, -⟩) | ⟨_, h1 | ⟨h2, -⟩⟩⟩ | (h1 | ⟨h2, -⟩) <;> rw [hpcC] at * <;> (try cases h1) <;> (try cases h2)
                      | some phC =>
                        cases phC with
                        | scanRet lh' w' minH' =>
                          rcases hat' with ⟨lh, w1, hwLt, hat1 | ⟨_, hat1⟩⟩ | hat1
                          · have ⟨hwE, hmE⟩ : w' = w1 ∧ minH' = some mh := by
                              rcases hpcC with hRd | ⟨hW', -⟩
                              · have hE := genCoordAt_ready_inj hRd hat1; injection hE with _ hwE hmE; exact ⟨hwE, hmE⟩
                              · rcases hat1 with hRd' | ⟨hW'', -⟩
                                · rw [hRd'] at hW'; simp [genCoordNext, Next.cursor] at hW'
                                · rw [hW'] at hW''; simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW''
                                  have hk := congrFun hW''.2.2 [some (.of .nat 0)]; simp at hk
                                  exact ⟨hk.2.1, hk.2.2⟩
                            subst hwE; subst hmE; exact hBodyC.2.2 w hwLt hRet
                          · exfalso; rcases hpcC with hRd | ⟨hW', -⟩
                            · cases genCoordAt_ready_inj hRd hat1
                            · rcases hat1 with hRd' | ⟨hW'', -⟩
                              · rw [hRd'] at hW'; simp [genCoordNext, Next.cursor] at hW'
                              · rw [hW'] at hW''; simp [genCoordNext, Next.cursor, extWarpRetired, extWarpHead] at hW''
                          · exfalso; rcases hpcC with hRd | ⟨hW', -⟩
                            · cases genCoordAt_ready_inj hRd hat1
                            · rcases hat1 with hRd' | ⟨hW'', -⟩
                              · rw [hRd'] at hW'; simp [genCoordNext, Next.cursor] at hW'
                              · rw [hW'] at hW''; simp [genCoordNext, Next.cursor, extWarpRetired, extChannelHead] at hW''
                        | scanHead lh' w' minH' =>
                          rcases hat' with ⟨lh, w1, hwLt, hat1 | ⟨hCond, hat1⟩⟩ | hat1
                          · exfalso; rcases hpcC with hRd | ⟨hW', -⟩
                            · cases genCoordAt_ready_inj hRd hat1
                            · rcases hat1 with hRd' | ⟨hW'', -⟩
                              · rw [hRd'] at hW'; simp [genCoordNext, Next.cursor] at hW'
                              · rw [hW'] at hW''; simp [genCoordNext, Next.cursor, extWarpRetired, extWarpHead] at hW''
                          · have ⟨hwE, hmE⟩ : w' = w1 ∧ minH' = some mh := by
                              rcases hpcC with hRd | ⟨hW', -⟩
                              · have hE := genCoordAt_ready_inj hRd hat1; injection hE with _ hwE hmE; exact ⟨hwE, hmE⟩
                              · rcases hat1 with hRd' | ⟨hW'', -⟩
                                · rw [hRd'] at hW'; simp [genCoordNext, Next.cursor] at hW'
                                · rw [hW'] at hW''; simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW''
                                  have hA := congrArg Emission.event hW''.1; simp only [Event.access.injEq] at hA
                                  have hwE : w' = w1 := (extWarpHead_inj hA.2.1).2.2.1; subst hwE
                                  refine ⟨rfl, ?_⟩
                                  have hk := congrFun hW''.2.2 [some (.of .nat (mh + 1))]
                                  simp only [List.head?_cons, Option.join_some, readNatCellOpt_some_nat, genCoordAdvanceScan] at hk
                                  by_cases hltW : w' + 1 < G.numRedWarps
                                  · simp only [hltW, ↓reduceIte] at hk
                                    cases minH' with
                                    | none => simp only [GenCombinePC.coord.injEq, GenCoordPhase.scanRet.injEq, Option.some.injEq] at hk; omega
                                    | some m => simp only [GenCombinePC.coord.injEq, GenCoordPhase.scanRet.injEq, Option.some.injEq] at hk; congr; omega
                                  · have hlh : lh < mh := hCond.resolve_left hltW
                                    simp only [hltW, ↓reduceIte, show min mh (mh + 1) = mh by omega, hlh] at hk
                                    cases minH' with
                                    | none =>
                                      dsimp only at hk
                                      by_cases hlt' : lh' < mh + 1
                                      · simp only [hlt', ↓reduceIte, GenCombinePC.coord.injEq, GenCoordPhase.stHead.injEq] at hk; omega
                                      · simp [hlt'] at hk
                                    | some m =>
                                      dsimp only at hk
                                      by_cases hlt' : lh' < min m (mh + 1)
                                      · simp only [hlt', ↓reduceIte, GenCombinePC.coord.injEq, GenCoordPhase.stHead.injEq] at hk; congr; omega
                                      · simp [hlt'] at hk
                            subst hwE; subst hmE; exact hBodyC.2.2 w hwLt hRet
                          · exfalso; rcases hpcC with hRd | ⟨hW', -⟩
                            · cases genCoordAt_ready_inj hRd hat1
                            · rcases hat1 with hRd' | ⟨hW'', -⟩
                              · rw [hRd'] at hW'; simp [genCoordNext, Next.cursor] at hW'
                              · rw [hW'] at hW''; simp [genCoordNext, Next.cursor, extWarpHead, extChannelHead] at hW''
                        | stHead mh' =>
                          rcases hat' with ⟨_, _, _, hat1 | ⟨_, hat1⟩⟩ | hat1
                          · exfalso; rcases hpcC with hRd | ⟨hW', -⟩
                            · cases genCoordAt_ready_inj hRd hat1
                            · rcases hat1 with hRd' | ⟨hW'', -⟩
                              · rw [hRd'] at hW'; simp [genCoordNext, Next.cursor] at hW'
                              · rw [hW'] at hW''; simp [genCoordNext, Next.cursor, extWarpRetired, extChannelHead] at hW''
                          · exfalso; rcases hpcC with hRd | ⟨hW', -⟩
                            · cases genCoordAt_ready_inj hRd hat1
                            · rcases hat1 with hRd' | ⟨hW'', -⟩
                              · rw [hRd'] at hW'; simp [genCoordNext, Next.cursor] at hW'
                              · rw [hW'] at hW''; simp [genCoordNext, Next.cursor, extWarpHead, extChannelHead] at hW''
                          · have hmE : mh' = mh := by
                              rcases hpcC with hRd | ⟨hW', -⟩
                              · have hE := genCoordAt_ready_inj hRd hat1; injection hE
                              · rcases hat1 with hRd' | ⟨hW'', -⟩
                                · rw [hRd'] at hW'; simp [genCoordNext, Next.cursor] at hW'
                                · rw [hW'] at hW''; simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW''
                                  have hv : mh' = mh := by
                                    have h1 := congrArg Emission.data hW''.1
                                    simp only [AccessValue.store.injEq] at h1
                                    have h2' := congrArg readNatCell h1; simp only [readNatCell_of_nat] at h2'; exact h2'
                                  exact hv
                            subst hmE; exact hBodyC.2 w hRet
                        | done =>
                          exfalso; rcases hpcC with hRd | ⟨-, hG'⟩
                          · rcases hat' with ⟨_, _, _, hat1 | ⟨_, hat1⟩⟩ | hat1 <;> cases genCoordAt_ready_inj hRd hat1
                          · cases hG'
                        | checkRet _ _ _ =>
                          exfalso; rcases hpcC with hRd | ⟨hW', -⟩
                          · rcases hat' with ⟨_, _, _, hat1 | ⟨_, hat1⟩⟩ | hat1 <;> cases genCoordAt_ready_inj hRd hat1
                          · rcases hat' with ⟨_, _, _, (hRd' | ⟨hW'', -⟩) | ⟨_, hRd' | ⟨hW'', -⟩⟩⟩ | (hRd' | ⟨hW'', -⟩)
                            · rw [hRd'] at hW'; simp [genCoordNext, Next.cursor] at hW'
                            · rw [hW'] at hW''; simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW''
                              have hk := congrFun hW''.2.2 [some (.of .nat 0)]; simp at hk; split_ifs at hk <;> cases hk
                            · rw [hRd'] at hW'; simp [genCoordNext, Next.cursor] at hW'
                            · rw [hW'] at hW''; simp [genCoordNext, Next.cursor, extWarpRetired, extWarpHead] at hW''
                            · rw [hRd'] at hW'; simp [genCoordNext, Next.cursor] at hW'
                            · rw [hW'] at hW''; simp [genCoordNext, Next.cursor, extWarpRetired, extChannelHead] at hW''
                        | ldTail _ | stSharedTail _ _ =>
                          exfalso; rcases hpcC with hRd | ⟨hW', -⟩
                          · rcases hat' with ⟨_, _, _, hat1 | ⟨_, hat1⟩⟩ | hat1 <;> cases genCoordAt_ready_inj hRd hat1
                          · rcases hat' with ⟨_, _, _, (hRd' | ⟨hW'', -⟩) | ⟨_, hRd' | ⟨hW'', -⟩⟩⟩ | (hRd' | ⟨hW'', -⟩) <;>
                              (try (rw [hRd'] at hW'; simp [genCoordNext, Next.cursor] at hW')) <;>
                              (try (rw [hW'] at hW''; simp [genCoordNext, Next.cursor, extChannelTail, extSharedTail, extWarpRetired, extWarpHead, extChannelHead] at hW''))
                    exact le_trans hMhLeWH hWHLeE
                headHB := fun c s d hpos => by
                  obtain ⟨i, hi, x, hix, hxe, hnw, hord⟩ := hH.headHB c s d hpos
                  refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hxe,
                    genNoWriteAfter_append hnw (hNoWrite _), fun w k' h hst hk' j y kd mo hjy hpy hay => ?_⟩
                  rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                  · exact genSimpleHB_append (hord w k' h hst hk' j y kd mo hjy' hpy hay) occ
                  · exact absurd hay (hNoColBound c s d w k' h (readNatCell (u.mem.cell (extChannelHead c.val s.val d.val)))
                      (fun ⟨hc, hs, hd, hw⟩ => by subst hc; subst hs; subst hw; rw [hd]; exact hHeadLeE) hst hk' hpy kd mo)
                senderWaitHB := fun c s d b hcap hat => by
                  have hat' := hSenderPres c s d b hat
                  obtain ⟨i, hi, x, hix, hpx, hord⟩ := hH.senderWaitHB c s d b hcap hat'
                  refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hpx,
                    fun w k' h hk1 hk2 j y kd mo hjy hpy hay => ?_⟩
                  rcases genGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                  · exact genSimpleHB_append (hord w k' h hk1 hk2 j y kd mo hjy' hpy hay) occ
                  · -- From `hInv.sender c s d`: `mST ≤ mTail ≤ b * chunk ≤ k' < chChunkEnd ≤ mHead + cap`!
                    have hSBounds : readNatCell (u.mem.cell (extSharedTail c.val s.val d.val)) ≤ k' ∧
                        k' < readNatCell (u.mem.cell (extChannelHead c.val s.val d.val)) + G.cap := by
                      rcases hInv.sender c s d with ⟨oS, hpcS, -, hBodyS⟩
                      have hSTLe := hInv.st_le_tail c s d
                      have hkLtCnt := lt_of_lt_of_le hk2 (G.chChunkEnd_le_count c s d b)
                      cases oS with
                      | none =>
                        exfalso
                        rcases hat' with ⟨_, _, h1 | ⟨h2, -⟩⟩ | ⟨_, _, _, h1 | ⟨h2, -⟩⟩ | (h1 | ⟨h2, -⟩) <;>
                          rw [hpcS] at * <;> (try cases h1) <;> (try cases h2)
                      | some phS =>
                        cases phS with
                        | waitRoom b1 =>
                          exfalso; rcases hpcS with hRd | ⟨hW', hG'⟩
                          · rcases hat' with ⟨_, _, hat1⟩ | ⟨_, _, _, hat1⟩ | hat1 <;> cases genSenderAt_ready_inj hRd hat1
                          · simp only [genSenderWaitingGuard] at hG'
                            rcases hat' with ⟨_, _, hRd' | ⟨hW'', -⟩⟩ | ⟨_, _, _, hRd' | ⟨hW'', -⟩⟩ | (hRd' | ⟨hW'', -⟩) <;>
                              (try (rw [hRd'] at hW'; simp [genSenderNext, hG', Next.cursor] at hW')) <;>
                              (try (rw [hW'] at hW''; simp [genSenderNext, hG', Next.cursor] at hW''))
                        | loadSrc b1 _ _ =>
                          have hbE : b1 = b := by
                            rcases hat' with ⟨_, _, hat1⟩ | ⟨_, _, _, hat1⟩ | hat1
                            · rcases hpcS with hRd | ⟨hW', -⟩
                              · have := genSenderAt_ready_inj hRd hat1; injection this
                              · rcases hat1 with hRd' | ⟨hW'', -⟩
                                · rw [hRd'] at hW'; simp [genSenderNext, Next.cursor] at hW'
                                · rw [hW'] at hW''; simp only [genSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW''
                                  have hk := congrFun hW''.2.2 []; simp at hk; exact hk.1
                            · exfalso; rcases hpcS with hRd | ⟨hW', -⟩
                              · cases genSenderAt_ready_inj hRd hat1
                              · rcases hat1 with hRd' | ⟨hW'', -⟩
                                · rw [hRd'] at hW'; simp [genSenderNext, Next.cursor] at hW'
                                · rw [hW'] at hW''; simp [genSenderNext, Next.cursor, extXAddr, extChannelSlot] at hW''
                            · exfalso; rcases hpcS with hRd | ⟨hW', -⟩
                              · cases genSenderAt_ready_inj hRd hat1
                              · rcases hat1 with hRd' | ⟨hW'', -⟩
                                · rw [hRd'] at hW'; simp [genSenderNext, Next.cursor] at hW'
                                · rw [hW'] at hW''; simp [genSenderNext, Next.cursor, extXAddr, extChannelTail] at hW''
                          subst hbE; rcases hBodyS with ⟨-, -, -, hT, hBd⟩; omega
                        | storeSlot b1 _ _ _ =>
                          have hbE : b1 = b := by
                            rcases hat' with ⟨_, _, hat1⟩ | ⟨_, _, _, hat1⟩ | hat1
                            · exfalso; rcases hpcS with hRd | ⟨hW', -⟩
                              · cases genSenderAt_ready_inj hRd hat1
                              · rcases hat1 with hRd' | ⟨hW'', -⟩
                                · rw [hRd'] at hW'; simp [genSenderNext, Next.cursor] at hW'
                                · rw [hW'] at hW''; simp [genSenderNext, Next.cursor, extXAddr, extChannelSlot] at hW''
                            · rcases hpcS with hRd | ⟨hW', -⟩
                              · have := genSenderAt_ready_inj hRd hat1; injection this
                              · rcases hat1 with hRd' | ⟨hW'', -⟩
                                · rw [hRd'] at hW'; simp [genSenderNext, Next.cursor] at hW'
                                · rw [hW'] at hW''; simp only [genSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW''
                                  have hk := congrArg (fun pc => match pc with | .sender ph => genSenderPhaseB ph | _ => 0) (congrFun hW''.2.2 [])
                                  simp only at hk; split_ifs at hk <;> simp [genSenderPhaseB] at hk <;> exact hk
                            · exfalso; rcases hpcS with hRd | ⟨hW', -⟩
                              · cases genSenderAt_ready_inj hRd hat1
                              · rcases hat1 with hRd' | ⟨hW'', -⟩
                                · rw [hRd'] at hW'; simp [genSenderNext, Next.cursor] at hW'
                                · rw [hW'] at hW''; simp [genSenderNext, Next.cursor, extChannelSlot, extChannelTail] at hW''
                          subst hbE; rcases hBodyS with ⟨-, -, -, hT, hBd, -⟩; omega
                        | pubTail b1 =>
                          have hbE : b1 = b := by
                            rcases hat' with ⟨_, _, hat1⟩ | ⟨_, _, _, hat1⟩ | hat1
                            · exfalso; rcases hpcS with hRd | ⟨hW', -⟩
                              · cases genSenderAt_ready_inj hRd hat1
                              · rcases hat1 with hRd' | ⟨hW'', -⟩
                                · rw [hRd'] at hW'; simp [genSenderNext, Next.cursor] at hW'
                                · rw [hW'] at hW''; simp [genSenderNext, Next.cursor, extXAddr, extChannelTail] at hW''
                            · exfalso; rcases hpcS with hRd | ⟨hW', -⟩
                              · cases genSenderAt_ready_inj hRd hat1
                              · rcases hat1 with hRd' | ⟨hW'', -⟩
                                · rw [hRd'] at hW'; simp [genSenderNext, Next.cursor] at hW'
                                · rw [hW'] at hW''; simp [genSenderNext, Next.cursor, extChannelSlot, extChannelTail] at hW''
                            · rcases hpcS with hRd | ⟨hW', -⟩
                              · have := genSenderAt_ready_inj hRd hat1; injection this
                              · rcases hat1 with hRd' | ⟨hW'', -⟩
                                · rw [hRd'] at hW'; simp [genSenderNext, Next.cursor] at hW'
                                · rw [hW'] at hW''; simp only [genSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW''
                                  have hk := congrFun hW''.2.2 []; simp at hk; exact hk
                          subst hbE; rcases hBodyS with ⟨-, hT, hBd⟩; omega
                    exact absurd hay (hNoColBound c s d w k' h (readNatCell (u.mem.cell (extChannelHead c.val s.val d.val)))
                      (fun ⟨hc, hs, hd, hw⟩ => by subst hc; subst hs; subst hw; rw [hd]; exact hHeadLeE)
                      hSBounds.1 hSBounds.2 hpy kd mo) }
      | storeOut t0 h0 acc sh =>
        simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
        obtain ⟨rfl, rfl, rfl⟩ := hW
        cases hevs with
        | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
          cases hrest; cases hfire with
          | store =>
            rcases hBodyR with ⟨hLo0, hW0, hh0, hHi0, -⟩
            let ht0 : t0 < G.T := Nat.lt_of_lt_of_le hHi0 (G.chTokenEnd_le_T c0)
            let pOut := extRecvOut G.hidden s0.val t0 h0
            let occ : Occurrence := .issued (extRedAgent c0.val s0.val w0.val)
              ⟨extRedAgent c0.val s0.val w0.val, .access .store pOut .plain, .store (MemCell.real (acc h0))⟩
            have hPut : (generalCombineS4Launch G).cells.put u.mem pOut (MemCell.real (acc h0)) =
                u.mem.putCell pOut (MemCell.real (acc h0)) := rfl
            have hNeReg : ∀ q : Addr, q.region ≠ "recv_x" →
                (u.mem.putCell pOut (MemCell.real (acc h0))).cell q = u.mem.cell q :=
              fun q hne => putCell_ne_region u.mem _ hne
            have hChEq : G.tokenChannel ⟨t0, ht0⟩ = c0 := (G.token_channel_unique ⟨t0, ht0⟩ c0 hLo0 hHi0).symm
            have hWEq : G.tokenWarp (G.tokenChannel ⟨t0, ht0⟩) t0 = w0 := by
              rw [hChEq]; exact Fin.ext hW0
            have hWT : GenAccessWellTyped G occ := by
              intro p kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha
              obtain ⟨rfl, rfl, rfl⟩ := ha
              refine .recvOut s0 ⟨t0, ht0⟩ ⟨h0, hh0⟩ rfl ?_
              rw [hChEq, show G.tokenWarp c0 t0 = w0 from Fin.ext hW0]; rfl
            have hNoSlot : ∀ c s d sl h kd m, ¬ occ.access (extChannelSlot G.cap G.hidden c s d sl h) kd m := by
              intro c s d sl h kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha
              have := congrArg Addr.region ha.2.1; simp [pOut, extChannelSlot, extRecvOut] at this
            have hNoWriteOfNe : ∀ q : Addr, q.region ≠ "recv_x" → ∀ kd m, occ.access q kd m → kd.writes = false := by
              intro q hne kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha
              exact absurd (by rw [ha.2.1]; simp [pOut, extRecvOut]) hne
            refine genHBInv_snoc_nonSlot hH rfl hWT hNoSlot
              (fun c s d => by dsimp only; rw [hPut, hNeReg _ (by simp [extChannelHead])])
              (fun c s d => by dsimp only; rw [hPut, hNeReg _ (by simp [extSharedTail])])
              (fun c s d _ => Or.inl ⟨by dsimp only; rw [hPut, hNeReg _ (by simp [extChannelTail])], hNoWriteOfNe _ (by simp [extChannelTail])⟩)
              (fun c s d _ _ _ hat => Or.inl (gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) hat))
              (fun c s d _ => Or.inl ⟨by dsimp only; rw [hPut, hNeReg _ (by simp [extSharedTail])], hNoWriteOfNe _ (by simp [extSharedTail])⟩)
              ?_
              (fun c s d w _ => Or.inl ⟨by dsimp only; rw [hPut, hNeReg _ (by simp [extWarpHead])], hNoWriteOfNe _ (by simp [extWarpHead])⟩)
              (fun c s w _ => Or.inl ⟨by dsimp only; rw [hPut, hNeReg _ (by simp [extWarpRetired])], hNoWriteOfNe _ (by simp [extWarpRetired])⟩)
              (fun c s d w ⟨lh, w1, hwLt, hat⟩ => Or.inl ⟨lh, w1, hwLt,
                hat.elim (fun h => Or.inl (gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) h))
                  (fun h => Or.inr (gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) h))⟩)
              (fun c s d w mh _ hat => Or.inl (hat.elim
                (fun ⟨lh, w1, hwLt, h⟩ => Or.inl ⟨lh, w1, hwLt, h.elim
                  (fun h1 => Or.inl (gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) h1))
                  (fun ⟨hc, h2⟩ => Or.inr ⟨hc, gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) h2⟩)⟩)
                (fun h => Or.inr (gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) h))))
              (fun c s d _ => Or.inl ⟨by dsimp only; rw [hPut, hNeReg _ (by simp [extChannelHead])], hNoWriteOfNe _ (by simp [extChannelHead])⟩)
              (fun c s d b _ hat => Or.inl (hSenderPres c s d b hat))
            intro c s d w sl ⟨t', h0', acc', sh', e', hh0', hm', hat⟩
            left
            by_cases hEq : c = c0 ∧ s = s0 ∧ w = w0
            · rcases hEq with ⟨rfl, rfl, rfl⟩
              have hE := genRedAt_upd_self hat; dsimp only at hE; split_ifs at hE <;> (injection hE with hE'; cases hE')
            · have hne : extRedAgent c.val s.val w.val ≠ extRedAgent c0.val s0.val w0.val := fun hA =>
                hEq (by obtain ⟨h1, h2, h3⟩ := extRedAgent_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
              exact ⟨t', h0', acc', sh', e', hh0', hm', gen_at_upd_ne_red hne hat⟩
      | storeWH t0 d0 sh =>
        simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
        obtain ⟨rfl, rfl, rfl⟩ := hW
        cases hevs with
        | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
          cases hrest; cases hfire with
          | store =>
            rcases hBodyR with ⟨-, -, hd0, -⟩
            let pWH := extWarpHead c0.val s0.val w0.val d0
            let nv := nextHead (sh d0)
            let occ : Occurrence := .issued (extRedAgent c0.val s0.val w0.val)
              ⟨extRedAgent c0.val s0.val w0.val, .access .store pWH (.atomic .cta .release), .store (.of .nat nv)⟩
            have hPut : (generalCombineS4Launch G).cells.put u.mem pWH (.of .nat nv) =
                u.mem.putCell pWH (.of .nat nv) := rfl
            have hNeReg : ∀ q : Addr, q.region ≠ "warp_channel_head_idx" →
                (u.mem.putCell pWH (.of .nat nv)).cell q = u.mem.cell q :=
              fun q hne => putCell_ne_region u.mem _ hne
            have hWT : GenAccessWellTyped G occ := by
              intro p kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha
              obtain ⟨rfl, rfl, rfl⟩ := ha
              exact .ctaSync c0 s0 (Or.inr (Or.inl (by simp [pWH, extWarpHead]))) (by simp [pWH, extWarpHead])
                (by simp [occ, Occurrence.owner, extRedAgent, Agent.cta?]) .release rfl
            have hNoSlot : ∀ c s d sl h kd m, ¬ occ.access (extChannelSlot G.cap G.hidden c s d sl h) kd m := by
              intro c s d sl h kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha
              have := congrArg Addr.region ha.2.1; simp [pWH, extChannelSlot, extWarpHead] at this
            have hNoWriteOfNe : ∀ q : Addr, q ≠ pWH → ∀ kd m, occ.access q kd m → kd.writes = false := by
              intro q hne kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha; exact absurd ha.2.1 hne
            refine genHBInv_snoc_nonSlot hH rfl hWT hNoSlot
              (fun c s d => by dsimp only; rw [hPut, hNeReg _ (by simp [extChannelHead])])
              (fun c s d => by dsimp only; rw [hPut, hNeReg _ (by simp [extSharedTail])])
              (fun c s d _ => Or.inl ⟨by dsimp only; rw [hPut, hNeReg _ (by simp [extChannelTail])],
                hNoWriteOfNe _ (fun hA => by have := congrArg Addr.region hA; simp [pWH, extChannelTail, extWarpHead] at this)⟩)
              (fun c s d _ _ _ hat => Or.inl (gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) hat))
              (fun c s d _ => Or.inl ⟨by dsimp only; rw [hPut, hNeReg _ (by simp [extSharedTail])],
                hNoWriteOfNe _ (fun hA => by have := congrArg Addr.region hA; simp [pWH, extSharedTail, extWarpHead] at this)⟩)
              ?_ ?_
              (fun c s w _ => Or.inl ⟨by dsimp only; rw [hPut, hNeReg _ (by simp [extWarpRetired])],
                hNoWriteOfNe _ (fun hA => by have := congrArg Addr.region hA; simp [pWH, extWarpRetired, extWarpHead] at this)⟩)
              (fun c s d w ⟨lh, w1, hwLt, hat⟩ => Or.inl ⟨lh, w1, hwLt,
                hat.elim (fun h => Or.inl (gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) h))
                  (fun h => Or.inr (gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) h))⟩)
              (fun c s d w mh _ hat => Or.inl (hat.elim
                (fun ⟨lh, w1, hwLt, h⟩ => Or.inl ⟨lh, w1, hwLt, h.elim
                  (fun h1 => Or.inl (gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) h1))
                  (fun ⟨hc, h2⟩ => Or.inr ⟨hc, gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) h2⟩)⟩)
                (fun h => Or.inr (gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) h))))
              (fun c s d _ => Or.inl ⟨by dsimp only; rw [hPut, hNeReg _ (by simp [extChannelHead])],
                hNoWriteOfNe _ (fun hA => by have := congrArg Addr.region hA; simp [pWH, extChannelHead, extWarpHead] at this)⟩)
              (fun c s d b _ hat => Or.inl (hSenderPres c s d b hat))
            · intro c s d w sl ⟨t', h0', acc', sh', e', hh0', hm', hat⟩
              left
              by_cases hEq : c = c0 ∧ s = s0 ∧ w = w0
              · rcases hEq with ⟨rfl, rfl, rfl⟩
                have hE := genRedAt_upd_self hat; dsimp only at hE; split_ifs at hE <;> (injection hE with hE'; cases hE')
              · have hne : extRedAgent c.val s.val w.val ≠ extRedAgent c0.val s0.val w0.val := fun hA =>
                  hEq (by obtain ⟨h1, h2, h3⟩ := extRedAgent_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                exact ⟨t', h0', acc', sh', e', hh0', hm', gen_at_upd_ne_red hne hat⟩
            · intro c s d w _
              by_cases hEq : c = c0 ∧ s = s0 ∧ w = w0 ∧ d.val = d0
              · rcases hEq with ⟨rfl, rfl, rfl, hdEq⟩
                have hdFin : d = ⟨d0, hd0⟩ := Fin.ext hdEq; subst hdFin
                right
                refine ⟨u.history.length, by simp, occ, by simp [occ, pWH, nv], rfl,
                  genNoWriteAfter_self u.history occ pWH, fun k' h _ _ j y kd mo hjy hpy hay => ?_⟩
                rcases genGetElem?_snoc_cases hjy with ⟨hjLt, hjy'⟩ | ⟨_, rfl⟩
                · exact genSimpleHB_po hjLt hjy' hpy rfl
                · exact absurd hay (hNoSlot _ _ _ _ _ _ _)
              · have hne : extWarpHead c.val s.val w.val d.val ≠ pWH := fun hA =>
                  hEq (by obtain ⟨h1, h2, h3, h4⟩ := extWarpHead_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3, h4⟩)
                exact Or.inl ⟨by dsimp only; rw [hPut, DistState.cell_putCell_ne _ hne], hNoWriteOfNe _ hne⟩
      | retire =>
        simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
        obtain ⟨rfl, rfl, rfl⟩ := hW
        cases hevs with
        | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
          cases hrest; cases hfire with
          | store =>
            let pWR := extWarpRetired c0.val s0.val w0.val
            let occ : Occurrence := .issued (extRedAgent c0.val s0.val w0.val)
              ⟨extRedAgent c0.val s0.val w0.val, .access .store pWR (.atomic .cta .release), .store (.of .nat 1)⟩
            have hPut : (generalCombineS4Launch G).cells.put u.mem pWR (.of .nat 1) =
                u.mem.putCell pWR (.of .nat 1) := rfl
            have hNeReg : ∀ q : Addr, q.region ≠ "warp_retired" →
                (u.mem.putCell pWR (.of .nat 1)).cell q = u.mem.cell q :=
              fun q hne => putCell_ne_region u.mem _ hne
            have hWT : GenAccessWellTyped G occ := by
              intro p kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha
              obtain ⟨rfl, rfl, rfl⟩ := ha
              exact .ctaSync c0 s0 (Or.inr (Or.inr (by simp [pWR, extWarpRetired]))) (by simp [pWR, extWarpRetired])
                (by simp [occ, Occurrence.owner, extRedAgent, Agent.cta?]) .release rfl
            have hNoSlot : ∀ c s d sl h kd m, ¬ occ.access (extChannelSlot G.cap G.hidden c s d sl h) kd m := by
              intro c s d sl h kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha
              have := congrArg Addr.region ha.2.1; simp [pWR, extChannelSlot, extWarpRetired] at this
            have hNoWriteOfNe : ∀ q : Addr, q ≠ pWR → ∀ kd m, occ.access q kd m → kd.writes = false := by
              intro q hne kd m ha; simp [occ, gen_occ_access_mem, Event.accesses] at ha; exact absurd ha.2.1 hne
            refine genHBInv_snoc_nonSlot hH rfl hWT hNoSlot
              (fun c s d => by dsimp only; rw [hPut, hNeReg _ (by simp [extChannelHead])])
              (fun c s d => by dsimp only; rw [hPut, hNeReg _ (by simp [extSharedTail])])
              (fun c s d _ => Or.inl ⟨by dsimp only; rw [hPut, hNeReg _ (by simp [extChannelTail])],
                hNoWriteOfNe _ (fun hA => by have := congrArg Addr.region hA; simp [pWR, extChannelTail, extWarpRetired] at this)⟩)
              (fun c s d _ _ _ hat => Or.inl (gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) hat))
              (fun c s d _ => Or.inl ⟨by dsimp only; rw [hPut, hNeReg _ (by simp [extSharedTail])],
                hNoWriteOfNe _ (fun hA => by have := congrArg Addr.region hA; simp [pWR, extSharedTail, extWarpRetired] at this)⟩)
              ?_
              (fun c s d w _ => Or.inl ⟨by dsimp only; rw [hPut, hNeReg _ (by simp [extWarpHead])],
                hNoWriteOfNe _ (fun hA => by have := congrArg Addr.region hA; simp [pWR, extWarpHead, extWarpRetired] at this)⟩)
              ?_
              (fun c s d w ⟨lh, w1, hwLt, hat⟩ => Or.inl ⟨lh, w1, hwLt,
                hat.elim (fun h => Or.inl (gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) h))
                  (fun h => Or.inr (gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) h))⟩)
              (fun c s d w mh _ hat => Or.inl (hat.elim
                (fun ⟨lh, w1, hwLt, h⟩ => Or.inl ⟨lh, w1, hwLt, h.elim
                  (fun h1 => Or.inl (gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) h1))
                  (fun ⟨hc, h2⟩ => Or.inr ⟨hc, gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) h2⟩)⟩)
                (fun h => Or.inr (gen_at_upd_ne_coord (extCoordAgent_ne_red c.val s.val d.val c0.val s0.val w0.val) h))))
              (fun c s d _ => Or.inl ⟨by dsimp only; rw [hPut, hNeReg _ (by simp [extChannelHead])],
                hNoWriteOfNe _ (fun hA => by have := congrArg Addr.region hA; simp [pWR, extChannelHead, extWarpRetired] at this)⟩)
              (fun c s d b _ hat => Or.inl (hSenderPres c s d b hat))
            · intro c s d w sl ⟨t', h0', acc', sh', e', hh0', hm', hat⟩
              left
              by_cases hEq : c = c0 ∧ s = s0 ∧ w = w0
              · rcases hEq with ⟨rfl, rfl, rfl⟩; have hE := genRedAt_upd_self hat; injection hE with hE'; cases hE'
              · have hne : extRedAgent c.val s.val w.val ≠ extRedAgent c0.val s0.val w0.val := fun hA =>
                  hEq (by obtain ⟨h1, h2, h3⟩ := extRedAgent_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                exact ⟨t', h0', acc', sh', e', hh0', hm', gen_at_upd_ne_red hne hat⟩
            · intro c s w _
              by_cases hEq : c = c0 ∧ s = s0 ∧ w = w0
              · rcases hEq with ⟨rfl, rfl, rfl⟩
                right
                refine ⟨u.history.length, by simp, occ, by simp [occ, pWR], rfl,
                  genNoWriteAfter_self u.history occ pWR, fun d sl h j y kd mo hjy hpy hay => ?_⟩
                rcases genGetElem?_snoc_cases hjy with ⟨hjLt, hjy'⟩ | ⟨_, rfl⟩
                · exact genSimpleHB_po hjLt hjy' hpy rfl
                · exact absurd hay (hNoSlot _ _ _ _ _ _ _)
              · have hne : extWarpRetired c.val s.val w.val ≠ pWR := fun hA =>
                  hEq (by obtain ⟨h1, h2, h3⟩ := extWarpRetired_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                exact Or.inl ⟨by dsimp only; rw [hPut, DistState.cell_putCell_ne _ hne], hNoWriteOfNe _ hne⟩

/-- Step preservation of `GenHBInv` on `generalCombineS4Launch G` (under `hChunkLeCap` ONLY!). -/
private theorem genHBInv_step {G : GeneralCombineParams}
    {back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)} {σ₀ : DistState}
    {u v : Config GenCombinePC} {ch : Choice}
    (hInv : GenExecInv G back false false false σ₀ u)
    (hH : GenHBInv G u)
    (hst : step (generalCombineS4Launch G) u ch v) :
    GenHBInv G v := by
  cases hst with
  | @segment a pc seg mem atPC hseg _ _ hrun =>
    have hsegEq : seg = Protocol.idleSegment a := hseg
    subst hsegEq; simp [Protocol.idleSegment] at hrun; subst hrun
    exact genHBInv_step_segment hInv hH atPC
  | @fire a em t k final vals atPC _ hevs =>
    have hStartSome : (generalCombineStart G a).isSome = true := by
      cases hs : generalCombineStart G a with
      | none => have := hInv.other_none a hs; rw [this] at atPC; cases atPC
      | some _ => rfl
    rcases gen_start_isSome_cases G hStartSome with ⟨c0, s0, d0, rfl⟩ | ⟨c0, s0, d0, rfl⟩ | ⟨c0, s0, w0, rfl⟩
    · exact genHBInv_step_fire_sender hInv hH atPC hevs
    · exact genHBInv_step_fire_coord hInv hH atPC hevs
    · exact genHBInv_step_fire_red hInv hH atPC hevs
  | @deliver pre post o _ _ hEq =>
    rw [hInv.pending_nil] at hEq; cases pre <;> cases hEq

private theorem genHBInv_run {G : GeneralCombineParams}
    {back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)} {σ₀ : DistState}
    (hAN : GenAfterNotifyS4 G σ₀) (hRL : GenRowLayoutS4 G back σ₀) (hST : GenStartS4 G σ₀)
    {sched : Schedule} {f : Config GenCombinePC}
    (hRun : Run (generalCombineS4Launch G) ((generalCombineS4Launch G).initial σ₀) sched f) :
    GenHBInv G f := by
  suffices ∀ {u w : Config GenCombinePC} {sc : Schedule},
      GenExecInv G back false false false σ₀ u → GenHBInv G u →
      Run (generalCombineS4Launch G) u sc w → GenHBInv G w from
    this (genExecInv_initial G back false false false σ₀ hAN hST) (genHBInv_initial G σ₀ hAN hST) hRun
  intro u w sc hI hH hR
  induction hR with
  | nil => exact hH
  | cons hst _ ih => exact ih (genExecInv_step hRL hI hst) (genHBInv_step hI hH hst)

/-- **N-agent Data-Race Freedom (`DRF`)** for the general non-blocking coordinator + real
`warp_retired` K28 S4 launch (`generalCombineS4Launch G`), proved under `hChunkLeCap : chunk ≤ cap`
ONLY (no `chunk + (numRedWarps - 1) ≤ cap` assumption required for safety!). -/
theorem generalCombineS4_drf (G : GeneralCombineParams)
    (back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)) (σ₀ : DistState)
    (hAN : GenAfterNotifyS4 G σ₀) (hRL : GenRowLayoutS4 G back σ₀) (hST : GenStartS4 G σ₀) :
    DRF (generalCombineS4Launch G) σ₀ := by
  intro sched f hRun
  have H := genHBInv_run hAN hRL hST hRun
  rintro ⟨i, j, x, y, p, kd1, kd2, m1, m2, hij, hix, hjy, hax, hay, hwrite, hna, hnohb⟩
  apply hnohb
  cases H.wellTyped i x hix p kd1 m1 hax with
  | readOnly hreg1 hnw1 =>
    cases H.wellTyped j y hjy p kd2 m2 hay with
    | readOnly _ hnw2 => rcases hwrite with hw | hw <;> simp [hnw1, hnw2] at hw
    | sysSync hreg2 _ _ => rcases hreg1 with h1 | h1 <;> rcases hreg2 with h2 | h2 <;> simp [h1] at h2
    | ctaSync _ _ hreg2 _ _ _ _ => rcases hreg1 with h1 | h1 <;> rcases hreg2 with h2 | h2 | h2 <;> simp [h1] at h2
    | recvOut _ _ _ hp2 _ => rcases hreg1 with h1 | h1 <;> simp [hp2, extRecvOut] at h1
    | slot _ _ _ _ _ hp2 _ _ => rcases hreg1 with h1 | h1 <;> simp [hp2, extChannelSlot] at h1
  | sysSync hreg1 o1 hm1 =>
    cases H.wellTyped j y hjy p kd2 m2 hay with
    | readOnly hreg2 _ => rcases hreg1 with h1 | h1 <;> rcases hreg2 with h2 | h2 <;> simp [h1] at h2
    | sysSync _ o2 hm2 =>
      exfalso; apply hna; rw [hm1, hm2]; simp [Mode.AtomicFor, Scope.covers]
    | ctaSync _ _ hreg2 _ _ _ _ => rcases hreg1 with h1 | h1 <;> rcases hreg2 with h2 | h2 | h2 <;> simp [h1] at h2
    | recvOut _ _ _ hp2 _ => rcases hreg1 with h1 | h1 <;> simp [hp2, extRecvOut] at h1
    | slot _ _ _ _ _ hp2 _ _ => rcases hreg1 with h1 | h1 <;> simp [hp2, extChannelSlot] at h1
  | ctaSync c1 s1 hreg1 hsp1 hcta1 o1 hm1 =>
    cases H.wellTyped j y hjy p kd2 m2 hay with
    | readOnly hreg2 _ => rcases hreg1 with h1 | h1 | h1 <;> rcases hreg2 with h2 | h2 <;> simp [h1] at h2
    | sysSync hreg2 _ _ => rcases hreg1 with h1 | h1 | h1 <;> rcases hreg2 with h2 | h2 <;> simp [h1] at h2
    | ctaSync c2 s2 _ hsp2 hcta2 o2 hm2 =>
      have hCtaEq : extRecvCta c1.val s1.val = extRecvCta c2.val s2.val := by
        have := hsp1.symm.trans hsp2; injection this
      exfalso; apply hna; rw [hm1, hm2]
      refine ⟨?_, ?_⟩ <;> simp [Scope.covers, hcta1, hcta2, hCtaEq]
    | recvOut _ _ _ hp2 _ => rcases hreg1 with h1 | h1 | h1 <;> simp [hp2, extRecvOut] at h1
    | slot _ _ _ _ _ hp2 _ _ => rcases hreg1 with h1 | h1 | h1 <;> simp [hp2, extChannelSlot] at h1
  | recvOut s1 t1 h1 hp1 hprog1 =>
    cases H.wellTyped j y hjy p kd2 m2 hay with
    | readOnly hreg2 _ => rcases hreg2 with h2 | h2 <;> simp [hp1, extRecvOut] at h2
    | sysSync hreg2 _ _ => rcases hreg2 with h2 | h2 <;> simp [hp1, extRecvOut] at h2
    | ctaSync _ _ hreg2 _ _ _ _ => rcases hreg2 with h2 | h2 | h2 <;> simp [hp1, extRecvOut] at h2
    | recvOut s2 t2 h2 hp2 hprog2 =>
      have hInj := extRecvOut_inj h1.isLt h2.isLt (hp1.symm.trans hp2)
      have hsEq : s1 = s2 := Fin.ext hInj.1
      have htEq : t1 = t2 := Fin.ext hInj.2.1
      subst hsEq; subst htEq
      exact .single ⟨x, y, hix, hjy, hij, Or.inl ⟨_, hprog1, hprog2⟩⟩
    | slot _ _ _ _ _ hp2 _ _ => have := congrArg Addr.region (hp1.symm.trans hp2); simp [extRecvOut, extChannelSlot] at this
  | slot c1 s1 d1 sl1 h1 hp1 _ _ =>
    subst hp1
    exact genSimpleHB_to_hb (H.slotOrd c1 s1 d1 sl1 h1 i j x y kd1 kd2 m1 m2 hij hix hjy hax hay hwrite)

/-- **Full `Safe` (`SoundLaunch ∧ DRF ∧ NoFault`)** for `generalCombineS4Launch G` under
`hChunkLeCap : chunk ≤ cap` ONLY! -/
theorem generalCombineS4_safe (G : GeneralCombineParams)
    (back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)) (σ₀ : DistState)
    (hAN : GenAfterNotifyS4 G σ₀) (hRL : GenRowLayoutS4 G back σ₀) (hST : GenStartS4 G σ₀) :
    Safe (generalCombineS4Launch G) σ₀ :=
  ⟨generalCombineS4_soundLaunch G,
   generalCombineS4_drf G back σ₀ hAN hRL hST,
   fun sched f hRun => generalCombineS4_noFault G back false false false σ₀ hAN hRL hST sched f hRun⟩

/-- **Full `ImplementsAll` (`Safe` + exact `MoECombine` output across every hidden coordinate
`h : Fin G.hidden` on every complete S4 schedule)** for `generalCombineS4Launch G` under
`hChunkLeCap : chunk ≤ cap` ONLY! -/
theorem generalCombineS4_implementsAll (G : GeneralCombineParams)
    (back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)) (σ₀ : DistState)
    (hAN : GenAfterNotifyS4 G σ₀) (hRL : GenRowLayoutS4 G back σ₀) (hST : GenStartS4 G σ₀) :
    ImplementsAll (generalCombineS4Launch G) σ₀ (GenCombineS4Post G back) :=
  ⟨generalCombineS4_safe G back σ₀ hAN hRL hST,
   fun _ _ hRun hComp => generalCombineS4_complete_post G back false false false σ₀ hAN hRL hST hRun hComp⟩

/-! ## Section 7: `CanCompleteFromEveryPrefix` & `Completes` under `hCap : chunk + (numRedWarps - 1) ≤ cap` -/

private theorem genRun_trans {L : Launch GenCombinePC} {u v w : Config GenCombinePC}
    {s1 s2 : Schedule} (h1 : Run L u s1 v) (h2 : Run L v s2 w) : Run L u (s1 ++ s2) w := by
  induction h1 with
  | nil => exact h2
  | cons hst _ ih => exact Run.cons hst (ih h2)

private theorem genStep_segment {G : GeneralCombineParams}
    {back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)} {hr cp wrp : Bool}
    {σ₀ : DistState} {u : Config GenCombinePC} {a : Agent} {pc : GenCombinePC}
    (hRL : GenRowLayoutS4 G back σ₀) (hInv : GenExecInv G back hr cp wrp σ₀ u)
    (atPC : u.pc a = some (.ready pc)) :
    let v : Config GenCombinePC :=
      { mem := u.mem
        history := u.history ++ [.segment a ∅ ∅]
        pending := u.pending
        pc := Function.update u.pc a (((GenLW G hr cp wrp).program a).next pc u.mem).cursor }
    Run (GenLW G hr cp wrp) u [.agent a] v ∧ GenExecInv G back hr cp wrp σ₀ v := by
  have hst : step (GenLW G hr cp wrp) u (.agent a)
      { mem := u.mem
        history := u.history ++ [.segment a ∅ ∅]
        pending := u.pending
        pc := Function.update u.pc a (((GenLW G hr cp wrp).program a).next pc u.mem).cursor } :=
    step.segment atPC rfl rfl (fun _ hp => by
      simp [GenLW, generalCombineS4LaunchWith, generalCombineProgram, Protocol.idleSegment] at hp) rfl
  exact ⟨Run.cons hst (.nil _), genExecInv_step hRL hInv hst⟩

private theorem genStep_fire_load {G : GeneralCombineParams}
    {back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)} {hr cp wrp : Bool}
    {σ₀ : DistState} {u : Config GenCombinePC} {a : Agent}
    {p : Addr} {m : Mode} {k : List (Option MemCell) → GenCombinePC}
    (hRL : GenRowLayoutS4 G back σ₀) (hInv : GenExecInv G back hr cp wrp σ₀ u)
    (atPC : u.pc a = some (.waiting ⟨a, .access .load p m, .noValue⟩ [] k))
    (hAcc : AccessibleAt (GenLW G hr cp wrp).symm a p) :
    let v : Config GenCombinePC :=
      { mem := u.mem
        history := u.history ++ [.issued a ⟨a, .access .load p m, .noValue⟩]
        pending := u.pending
        pc := Function.update u.pc a (some (.ready (k [some (u.mem.cell p)]))) }
    Run (GenLW G hr cp wrp) u [.agent a] v ∧ GenExecInv G back hr cp wrp σ₀ v := by
  have hAccEv : (Event.access .load p m).AccessibleBy (GenLW G hr cp wrp).symm a := by
    intro _ q _ hq; simp [Event.accesses] at hq; rw [hq.2.1]; exact hAcc
  have hst : step (GenLW G hr cp wrp) u (.agent a)
      { mem := u.mem
        history := u.history ++ [.issued a ⟨a, .access .load p m, .noValue⟩]
        pending := u.pending
        pc := Function.update u.pc a (some (.ready (k [some (u.mem.cell p)]))) } :=
    step.fire atPC (fun _ hx => by simp at hx; subst hx; exact gen_agent_within_refl a)
      (.cons hAccEv (fun _ q _ _ => no_inFlight_of_no_init hInv.no_init q)
        (by simp [PendingFence, hInv.pending_nil]) (Fire.load a p m) (.nil _))
  exact ⟨Run.cons hst (.nil _), genExecInv_step hRL hInv hst⟩

private theorem genStep_fire_store {G : GeneralCombineParams}
    {back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)} {hr cp wrp : Bool}
    {σ₀ : DistState} {u : Config GenCombinePC} {a : Agent}
    {p : Addr} {m : Mode} {val : MemCell} {k : List (Option MemCell) → GenCombinePC}
    (hRL : GenRowLayoutS4 G back σ₀) (hInv : GenExecInv G back hr cp wrp σ₀ u)
    (atPC : u.pc a = some (.waiting ⟨a, .access .store p m, .store val⟩ [] k))
    (hAcc : AccessibleAt (GenLW G hr cp wrp).symm a p) :
    let v : Config GenCombinePC :=
      { mem := u.mem.putCell p val
        history := u.history ++ [.issued a ⟨a, .access .store p m, .store val⟩]
        pending := u.pending
        pc := Function.update u.pc a (some (.ready (k [none]))) }
    Run (GenLW G hr cp wrp) u [.agent a] v ∧ GenExecInv G back hr cp wrp σ₀ v := by
  have hAccEv : (Event.access .store p m).AccessibleBy (GenLW G hr cp wrp).symm a := by
    intro _ q _ hq; simp [Event.accesses] at hq; rw [hq.2.1]; exact hAcc
  have hst : step (GenLW G hr cp wrp) u (.agent a)
      { mem := u.mem.putCell p val
        history := u.history ++ [.issued a ⟨a, .access .store p m, .store val⟩]
        pending := u.pending
        pc := Function.update u.pc a (some (.ready (k [none]))) } :=
    step.fire atPC (fun _ hx => by simp at hx; subst hx; exact gen_agent_within_refl a)
      (.cons hAccEv (fun _ q _ _ => no_inFlight_of_no_init hInv.no_init q)
        (by simp [PendingFence, hInv.pending_nil]) (Fire.store a p m val) (.nil _))
  exact ⟨Run.cons hst (.nil _), genExecInv_step hRL hInv hst⟩

private theorem genStep_fire_wait {G : GeneralCombineParams}
    {back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)} {hr cp wrp : Bool}
    {σ₀ : DistState} {u : Config GenCombinePC} {a : Agent}
    {p : Addr} {bound : Nat} {m : Mode} {val : Nat} {k : List (Option MemCell) → GenCombinePC}
    (hRL : GenRowLayoutS4 G back σ₀) (hInv : GenExecInv G back hr cp wrp σ₀ u)
    (atPC : u.pc a = some (.waiting ⟨a, .wait (.word p) .ge bound m, .noValue⟩ [] k))
    (hAcc : AccessibleAt (GenLW G hr cp wrp).symm a p)
    (hCell : u.mem.cell p = .of .nat val) (hGe : bound ≤ val) :
    let v : Config GenCombinePC :=
      { mem := u.mem
        history := u.history ++ [.issued a ⟨a, .wait (.word p) .ge bound m, .noValue⟩]
        pending := u.pending
        pc := Function.update u.pc a (some (.ready (k [some (.of .nat val)]))) }
    Run (GenLW G hr cp wrp) u [.agent a] v ∧ GenExecInv G back hr cp wrp σ₀ v := by
  have hAccEv : (Event.wait (.word p) .ge bound m).AccessibleBy (GenLW G hr cp wrp).symm a := by
    intro _ q _ hq; simp [Event.accesses] at hq; rw [hq.2.1]; exact hAcc
  have hRead : u.toMachine.count? (GenLW G hr cp wrp).initialCount (.word p) = some val := by
    simp [Machine.count?, hCell, MemCell.readAs_of_same]
  have hst : step (GenLW G hr cp wrp) u (.agent a)
      { mem := u.mem
        history := u.history ++ [.issued a ⟨a, .wait (.word p) .ge bound m, .noValue⟩]
        pending := u.pending
        pc := Function.update u.pc a (some (.ready (k [some (.of .nat val)]))) } :=
    step.fire atPC (fun _ hx => by simp at hx; subst hx; exact gen_agent_within_refl a)
      (.cons hAccEv (fun _ q _ _ => no_inFlight_of_no_init hInv.no_init q)
        (by simp [PendingFence, hInv.pending_nil]) (Fire.wait a (.word p) .ge bound m val hRead hGe) (.nil _))
  exact ⟨Run.cons hst (.nil _), genExecInv_step hRL hInv hst⟩

/-- A single coordinator-only step preserves every other agent's PC, `channel_tail_idx`,
`warp_channel_head_idx`, and `warp_retired`, and never decreases `shared_channel_tail_idx` or
`channel_head_idx`. -/
private def GenCoordFrame (G : GeneralCombineParams) (c0 : Fin G.numChannels) (s0 d0 : Fin G.n)
    (u v : Config GenCombinePC) : Prop :=
  (∀ b, b ≠ extCoordAgent c0.val s0.val d0.val → v.pc b = u.pc b) ∧
  (∀ c s d, v.mem.cell (extChannelTail c s d) = u.mem.cell (extChannelTail c s d)) ∧
  (∀ c s w d, v.mem.cell (extWarpHead c s w d) = u.mem.cell (extWarpHead c s w d)) ∧
  (∀ c s w, v.mem.cell (extWarpRetired c s w) = u.mem.cell (extWarpRetired c s w)) ∧
  (∀ c s d, readNatCell (u.mem.cell (extSharedTail c s d)) ≤ readNatCell (v.mem.cell (extSharedTail c s d))) ∧
  (∀ c s d, readNatCell (u.mem.cell (extChannelHead c s d)) ≤ readNatCell (v.mem.cell (extChannelHead c s d)))

private theorem genCoordFrame_refl (G : GeneralCombineParams) (c0 : Fin G.numChannels) (s0 d0 : Fin G.n)
    (u : Config GenCombinePC) : GenCoordFrame G c0 s0 d0 u u :=
  ⟨fun _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => le_refl _, fun _ _ _ => le_refl _⟩

private theorem genCoordFrame_trans {G : GeneralCombineParams} {c0 : Fin G.numChannels} {s0 d0 : Fin G.n}
    {u v w : Config GenCombinePC} (h1 : GenCoordFrame G c0 s0 d0 u v) (h2 : GenCoordFrame G c0 s0 d0 v w) :
    GenCoordFrame G c0 s0 d0 u w :=
  ⟨fun b hb => (h2.1 b hb).trans (h1.1 b hb),
   fun c s d => (h2.2.1 c s d).trans (h1.2.1 c s d),
   fun c s wr d => (h2.2.2.1 c s wr d).trans (h1.2.2.1 c s wr d),
   fun c s wr => (h2.2.2.2.1 c s wr).trans (h1.2.2.2.1 c s wr),
   fun c s d => le_trans (h1.2.2.2.2.1 c s d) (h2.2.2.2.2.1 c s d),
   fun c s d => le_trans (h1.2.2.2.2.2 c s d) (h2.2.2.2.2.2 c s d)⟩

private theorem genCoordNext_eq (G : GeneralCombineParams) (hr cp wrp : Bool)
    (c : Fin G.numChannels) (s d : Fin G.n) (ph : GenCoordPhase) (m : DistState) :
    ((GenLW G hr cp wrp).program (extCoordAgent c.val s.val d.val)).next (.coord ph) m =
      genCoordNext G hr cp wrp c s d ph := by
  simp [GenLW, generalCombineS4LaunchWith, generalCombineProgram, extCoordAgent, extRecvCta,
    Nat.mul_add_mod_self_left, two_mul_add_one_div_two, c.isLt, s.isLt, d.isLt]

/-- Execute one `scanHead lh w minH` phase (`segment` + `fire_load`) cleanly without deep
nested config terms. -/
private theorem genCoord_step_scanHead {G : GeneralCombineParams}
    {back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)} {hr cp wrp : Bool}
    {σ₀ : DistState} (hRL : GenRowLayoutS4 G back σ₀)
    (c0 : Fin G.numChannels) (s0 d0 : Fin G.n)
    (u : Config GenCombinePC) (lh w : Nat) (minH : Option Nat) (hwVal mh1 : Nat)
    (hMh : mh1 = match minH with | none => hwVal | some m => min m hwVal)
    (hInv : GenExecInv G back hr cp wrp σ₀ u)
    (hpc : u.pc (extCoordAgent c0.val s0.val d0.val) = some (.ready (.coord (.scanHead lh w minH))))
    (hRead : readNatCellOpt (some (u.mem.cell (extWarpHead c0.val s0.val w d0.val))) = hwVal) :
    ∃ sc v, Run (GenLW G hr cp wrp) u sc v ∧ GenExecInv G back hr cp wrp σ₀ v ∧
      GenCoordFrame G c0 s0 d0 u v ∧ v.mem = u.mem ∧
      v.pc (extCoordAgent c0.val s0.val d0.val) =
        some (.ready (genCoordAdvanceScan lh G.numRedWarps w (some mh1))) := by
  obtain ⟨hR1, hI1⟩ := genStep_segment hRL hInv hpc
  have hpc1 : (Function.update u.pc (extCoordAgent c0.val s0.val d0.val)
      (((GenLW G hr cp wrp).program (extCoordAgent c0.val s0.val d0.val)).next (.coord (.scanHead lh w minH)) u.mem).cursor)
      (extCoordAgent c0.val s0.val d0.val) =
      (genCoordNext G hr cp wrp c0 s0 d0 (.scanHead lh w minH)).cursor := by
    rw [Function.update_self, genCoordNext_eq]
  simp only [genCoordNext, Next.cursor] at hpc1
  obtain ⟨hR2, hI2⟩ := genStep_fire_load hRL hI1 hpc1 (accessible_shared_same_cta rfl _ _)
  refine ⟨_, _, genRun_trans hR1 hR2, hI2,
    ⟨fun b hb => by dsimp only; rw [Function.update_of_ne hb, Function.update_of_ne hb],
     fun _ _ _ => rfl, fun _ _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => le_refl _, fun _ _ _ => le_refl _⟩,
    rfl, ?_⟩
  dsimp only; rw [Function.update_self]; simp only [List.head?_cons, Option.join_some, hRead]
  subst hMh; cases minH <;> rfl

/-- Run coordinator `(c0, s0, d0)` through the remainder of `scanRet`/`scanHead` from index `w`
to `numRedWarps`, ending either at `ready (.stHead mh)` or `ready (.checkRet lh 0 true)`. -/
private theorem genCoord_finish_scan {G : GeneralCombineParams}
    {back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)} {hr cp wrp : Bool}
    {σ₀ : DistState} (hRL : GenRowLayoutS4 G back σ₀)
    (c0 : Fin G.numChannels) (s0 d0 : Fin G.n) :
    ∀ (rem : Nat) (u : Config GenCombinePC) (lh w : Nat) (minH : Option Nat),
      G.numRedWarps - w = rem → w < G.numRedWarps →
      GenExecInv G back hr cp wrp σ₀ u →
      u.pc (extCoordAgent c0.val s0.val d0.val) = some (.ready (.coord (.scanRet lh w minH))) →
      ∃ sc v, Run (GenLW G hr cp wrp) u sc v ∧ GenExecInv G back hr cp wrp σ₀ v ∧
        GenCoordFrame G c0 s0 d0 u v ∧
        v.mem = u.mem ∧
        ∃ mhOpt : Option Nat,
          (match mhOpt with
           | none => v.pc (extCoordAgent c0.val s0.val d0.val) = some (.ready (.coord (.checkRet lh 0 true))) ∧
             (match minH with | none => ∀ w' : Fin G.numRedWarps, w ≤ w'.val → readNatCell (u.mem.cell (extWarpRetired c0.val s0.val w'.val)) = 1 | some _ => False)
           | some mh =>
             (v.pc (extCoordAgent c0.val s0.val d0.val) =
               some (.ready (.coord (if lh < mh then .stHead mh else .checkRet lh 0 true)))) ∧
             (∀ B, (match minH with | none => True | some m => B ≤ m) →
               (∀ w' : Fin G.numRedWarps, w ≤ w'.val → readNatCell (u.mem.cell (extWarpRetired c0.val s0.val w'.val)) = 0 →
                 B ≤ readNatCell (u.mem.cell (extWarpHead c0.val s0.val w'.val d0.val))) →
               B ≤ mh)) := by
  intro rem
  induction rem with
  | zero => intro _ _ _ _ hrem hw; omega
  | succ rem' ih =>
    intro u lh w minH hrem hw hInv hpc
    -- Step 1-2: segment + fire `scanRet lh w minH`
    obtain ⟨hRun1, hInv1⟩ := genStep_segment hRL hInv hpc
    have hpc1 : (Function.update u.pc (extCoordAgent c0.val s0.val d0.val)
        (((GenLW G hr cp wrp).program (extCoordAgent c0.val s0.val d0.val)).next (.coord (.scanRet lh w minH)) u.mem).cursor)
        (extCoordAgent c0.val s0.val d0.val) =
        (genCoordNext G hr cp wrp c0 s0 d0 (.scanRet lh w minH)).cursor := by
      rw [Function.update_self, genCoordNext_eq]
    obtain ⟨rVal, hRCell⟩ := hInv.mem_wr c0 s0 ⟨w, hw⟩
    have hReadR : readNatCellOpt (some (u.mem.cell (extWarpRetired c0.val s0.val w))) = rVal := by
      rw [hRCell, readNatCellOpt_some_nat]
    have hRetBin : rVal = 0 ∨ rVal = 1 := by
      obtain ⟨oR, -, hRet, -, -, -⟩ := hInv.red c0 s0 ⟨w, hw⟩
      rw [hRCell, readNatCell_of_nat] at hRet
      cases oR with
      | none => exact Or.inr hRet
      | some ph => cases ph <;> [exact Or.inl hRet; exact Or.inl hRet; exact Or.inl hRet; exact Or.inl hRet; exact Or.inl hRet; exact Or.inl hRet; exact Or.inr hRet]
    obtain ⟨hRun2, hInv2⟩ := genStep_fire_load hRL hInv1 hpc1
      (accessible_shared_same_cta rfl _ _)
    have hRun12 := genRun_trans hRun1 hRun2
    by_cases hr0 : rVal = 0
    · -- Non-retired warp `w`: execute `scanHead lh w minH` via `genCoord_step_scanHead`
      obtain ⟨hwVal, hWHCell⟩ := hInv.mem_wh c0 s0 ⟨w, hw⟩ d0
      have hReadWH : readNatCellOpt (some (u.mem.cell (extWarpHead c0.val s0.val w d0.val))) = hwVal := by
        rw [hWHCell, readNatCellOpt_some_nat]
      let mh1 : Nat := match minH with | none => hwVal | some m => min m hwVal
      obtain ⟨sc34, v4, hRun34, hInv4, hFr34, hMem34, hpc4⟩ :=
        genCoord_step_scanHead hRL c0 s0 d0 _ lh w minH hwVal mh1 (by cases minH <;> rfl) hInv2
          (by dsimp only; rw [Function.update_self]; simp [hReadR, hr0]) hReadWH
      have hRun14 := genRun_trans hRun12 hRun34
      have hFr14 : GenCoordFrame G c0 s0 d0 u v4 := by
        refine genCoordFrame_trans ?_ hFr34
        exact ⟨fun b hb => by dsimp only; rw [Function.update_of_ne hb, Function.update_of_ne hb],
          fun _ _ _ => rfl, fun _ _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => le_refl _, fun _ _ _ => le_refl _⟩
      by_cases hltW : w + 1 < G.numRedWarps
      · simp only [genCoordAdvanceScan, hltW, ↓reduceIte] at hpc4
        obtain ⟨sc5, v, hRun5, hInv5, hFr5, hMem5, mhOpt, hPost⟩ :=
          ih v4 lh (w + 1) (some mh1) (by omega) hltW hInv4 hpc4
        refine ⟨_, v, genRun_trans hRun14 hRun5, hInv5, genCoordFrame_trans hFr14 hFr5,
          hMem5.trans hMem34, mhOpt, ?_⟩
        cases mhOpt with
        | none => exact False.elim hPost.2
        | some mh =>
          refine ⟨hPost.1, fun B hBmin hBall => hPost.2 B ?_ (fun w' hge h0 => ?_)⟩
          · have hBhw : B ≤ hwVal := by
              have := hBall ⟨w, hw⟩ (le_refl w) (by rw [hRCell, readNatCell_of_nat, hr0])
              rwa [hWHCell, readNatCell_of_nat] at this
            dsimp only [mh1]; cases minH with
            | none => exact hBhw
            | some m => exact Nat.le_min.mpr ⟨hBmin, hBhw⟩
          · rw [hMem34] at h0 ⊢; exact hBall w' (by omega) h0
      · simp only [genCoordAdvanceScan, hltW, ↓reduceIte] at hpc4
        refine ⟨_, v4, hRun14, hInv4, hFr14, hMem34, some mh1,
          (by split_ifs at hpc4 ⊢ <;> exact hpc4), fun B hBmin hBall => ?_⟩
        have hBhw : B ≤ hwVal := by
          have := hBall ⟨w, hw⟩ (le_refl w) (by rw [hRCell, readNatCell_of_nat, hr0])
          rwa [hWHCell, readNatCell_of_nat] at this
        dsimp only [mh1]; cases minH with
        | none => exact hBhw
        | some m => exact Nat.le_min.mpr ⟨hBmin, hBhw⟩
    · -- Retired warp `w` (`rVal = 1`): advance directly via `genCoordAdvanceScan`
      have hr1 : rVal = 1 := by omega
      have hpc2 : ∀ (f : Agent → Option (Cursor GenCombinePC)),
          (Function.update f (extCoordAgent c0.val s0.val d0.val)
            (some (.ready (if readNatCellOpt ([some (u.mem.cell (extWarpRetired c0.val s0.val w))]).head?.join = 0 then
              .coord (.scanHead lh w minH) else genCoordAdvanceScan lh G.numRedWarps w minH))))
            (extCoordAgent c0.val s0.val d0.val) =
          some (Cursor.ready (genCoordAdvanceScan lh G.numRedWarps w minH)) := by
        intro f; rw [Function.update_self]; simp only [List.head?_cons, Option.join_some, hReadR, hr0, ↓reduceIte]
      by_cases hltW : w + 1 < G.numRedWarps
      · obtain ⟨sc3, v, hRun3, hInv3, hFr3, hMem3, mhOpt, hPost⟩ :=
          ih _ lh (w + 1) minH (by omega) hltW hInv2
            (by simpa only [genCoordAdvanceScan, hltW, ↓reduceIte] using hpc2 _)
        refine ⟨_, v, genRun_trans hRun12 hRun3, hInv3, genCoordFrame_trans ?_ hFr3, hMem3, mhOpt, ?_⟩
        · exact ⟨fun b hb => by dsimp only; rw [Function.update_of_ne hb, Function.update_of_ne hb],
            fun _ _ _ => rfl, fun _ _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => le_refl _, fun _ _ _ => le_refl _⟩
        cases mhOpt with
        | none =>
          refine ⟨hPost.1, ?_⟩
          cases minH with
          | none =>
            intro w' hge
            by_cases hEqw : w'.val = w
            · rw [hEqw, hRCell, readNatCell_of_nat, hr1]
            · exact hPost.2 w' (by omega)
          | some _ => exact hPost.2
        | some mh =>
          exact ⟨hPost.1, fun B hBmin hBall => hPost.2 B hBmin (fun w' hge h0 => hBall w' (by omega) h0)⟩
      · cases minH with
        | none =>
          refine ⟨_, _, hRun12, hInv2,
            ⟨fun b hb => by dsimp only; rw [Function.update_of_ne hb, Function.update_of_ne hb],
             fun _ _ _ => rfl, fun _ _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => le_refl _, fun _ _ _ => le_refl _⟩,
            rfl, none, (by simpa only [genCoordAdvanceScan, hltW, ↓reduceIte] using hpc2 _), fun w' hge => ?_⟩
          have hEqw : w'.val = w := by have := w'.isLt; omega
          rw [hEqw, hRCell, readNatCell_of_nat, hr1]
        | some m =>
          refine ⟨_, _, hRun12, hInv2,
            ⟨fun b hb => by dsimp only; rw [Function.update_of_ne hb, Function.update_of_ne hb],
             fun _ _ _ => rfl, fun _ _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => le_refl _, fun _ _ _ => le_refl _⟩,
            rfl, some m,
            (by
              dsimp only
              rw [Function.update_self]
              simp only [List.head?_cons, Option.join_some, hReadR, hr0, ↓reduceIte, genCoordAdvanceScan, hltW]
              split_ifs <;> rfl),
            fun B hBmin _ => hBmin⟩

/-- Run coordinator `(c0, s0, d0)` through the remainder of `checkRet` from index `w` to
`numRedWarps`, ending at `ready .done` or `ready (.ldTail lh)`. -/
private theorem genCoord_finish_checkRet {G : GeneralCombineParams}
    {back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)} {hr cp wrp : Bool}
    {σ₀ : DistState} (hRL : GenRowLayoutS4 G back σ₀)
    (c0 : Fin G.numChannels) (s0 d0 : Fin G.n) :
    ∀ (rem : Nat) (u : Config GenCombinePC) (lh w : Nat) (allRet : Bool),
      G.numRedWarps - w = rem → w < G.numRedWarps →
      GenExecInv G back hr cp wrp σ₀ u →
      u.pc (extCoordAgent c0.val s0.val d0.val) = some (.ready (.coord (.checkRet lh w allRet))) →
      ∃ sc v, Run (GenLW G hr cp wrp) u sc v ∧ GenExecInv G back hr cp wrp σ₀ v ∧
        GenCoordFrame G c0 s0 d0 u v ∧
        v.mem = u.mem ∧
        ∃ res : Bool,
          v.pc (extCoordAgent c0.val s0.val d0.val) = some (.ready (.coord (if res then .done else .ldTail lh))) ∧
          (res = true ↔ (allRet = true ∧ ∀ w' : Fin G.numRedWarps, w ≤ w'.val →
            readNatCell (u.mem.cell (extWarpRetired c0.val s0.val w'.val)) = 1)) := by
  intro rem
  induction rem with
  | zero => intro _ _ _ _ hrem hw; omega
  | succ rem' ih =>
    intro u lh w allRet hrem hw hInv hpc
    obtain ⟨hRun1, hInv1⟩ := genStep_segment hRL hInv hpc
    have hpc1 : (Function.update u.pc (extCoordAgent c0.val s0.val d0.val)
        (((GenLW G hr cp wrp).program (extCoordAgent c0.val s0.val d0.val)).next (.coord (.checkRet lh w allRet)) u.mem).cursor)
        (extCoordAgent c0.val s0.val d0.val) =
        (genCoordNext G hr cp wrp c0 s0 d0 (.checkRet lh w allRet)).cursor := by
      rw [Function.update_self, genCoordNext_eq]
    obtain ⟨rVal, hRCell⟩ := hInv.mem_wr c0 s0 ⟨w, hw⟩
    have hReadR : readNatCellOpt (some (u.mem.cell (extWarpRetired c0.val s0.val w))) = rVal := by
      rw [hRCell, readNatCellOpt_some_nat]
    have hRetBin : rVal = 0 ∨ rVal = 1 := by
      obtain ⟨oR, -, hRet, -, -, -⟩ := hInv.red c0 s0 ⟨w, hw⟩
      rw [hRCell, readNatCell_of_nat] at hRet
      cases oR with
      | none => exact Or.inr hRet
      | some ph => cases ph <;> [exact Or.inl hRet; exact Or.inl hRet; exact Or.inl hRet; exact Or.inl hRet; exact Or.inl hRet; exact Or.inl hRet; exact Or.inr hRet]
    obtain ⟨hRun2, hInv2⟩ := genStep_fire_load hRL hInv1
      (by simpa only [genCoordNext, Next.cursor] using hpc1)
      (accessible_shared_same_cta rfl _ _)
    have hRun12 := genRun_trans hRun1 hRun2
    let allRet' : Bool := allRet && decide (rVal ≠ 0)
    have hAllIff : allRet' = true ↔ (allRet = true ∧ readNatCell (u.mem.cell (extWarpRetired c0.val s0.val w)) = 1) := by
      rw [hRCell, readNatCell_of_nat]
      dsimp only [allRet']; simp only [Bool.and_eq_true, decide_eq_true_eq]
      constructor <;> rintro ⟨h1, h2⟩ <;> exact ⟨h1, by omega⟩
    have hpc2 : ∀ (f : Agent → Option (Cursor GenCombinePC)),
        (Function.update f (extCoordAgent c0.val s0.val d0.val)
          (some (.ready
            (let r := readNatCellOpt ([some (u.mem.cell (extWarpRetired c0.val s0.val w))]).head?.join
             let allRet1 := allRet && decide (r ≠ 0)
             if w + 1 < G.numRedWarps then .coord (.checkRet lh (w + 1) allRet1)
             else if allRet1 then .coord .done
             else .coord (.ldTail lh)))))
          (extCoordAgent c0.val s0.val d0.val) =
        some (.ready
          (if w + 1 < G.numRedWarps then .coord (.checkRet lh (w + 1) allRet')
           else .coord (if allRet' then .done else .ldTail lh))) := by
      intro f; rw [Function.update_self]
      simp only [List.head?_cons, Option.join_some, hReadR, allRet']
      split_ifs <;> rfl
    by_cases hltW : w + 1 < G.numRedWarps
    · obtain ⟨sc3, v, hRun3, hInv3, hFr3, hMem3, res, hpc3, hIff3⟩ :=
        ih _ lh (w + 1) allRet' (by omega) hltW hInv2
          (by simpa only [hltW, ↓reduceIte] using hpc2 _)
      refine ⟨_, v, genRun_trans hRun12 hRun3, hInv3,
        genCoordFrame_trans ?_ hFr3, hMem3, res, hpc3, ?_⟩
      · exact ⟨fun b hb => by dsimp only; rw [Function.update_of_ne hb, Function.update_of_ne hb],
          fun _ _ _ => rfl, fun _ _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => le_refl _, fun _ _ _ => le_refl _⟩
      rw [hIff3, hAllIff]
      constructor
      · rintro ⟨⟨ha, hw1⟩, hall⟩
        refine ⟨ha, fun w' hge => ?_⟩
        by_cases hEqw : w'.val = w
        · rwa [hEqw]
        · exact hall w' (by omega)
      · rintro ⟨ha, hall⟩
        exact ⟨⟨ha, hall ⟨w, hw⟩ (le_refl w)⟩, fun w' hge => hall w' (by omega)⟩
    · refine ⟨_, _, hRun12, hInv2,
        ⟨fun b hb => by simp [Function.update_of_ne hb],
         fun _ _ _ => rfl, fun _ _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => le_refl _, fun _ _ _ => le_refl _⟩,
        rfl, allRet', (by simpa only [hltW, ↓reduceIte] using hpc2 _), ?_⟩
      rw [hAllIff]
      constructor
      · rintro ⟨ha, hw1⟩
        refine ⟨ha, fun w' hge => ?_⟩
        have hEqw : w'.val = w := by have := w'.isLt; omega
        rwa [hEqw]
      · rintro ⟨ha, hall⟩
        exact ⟨ha, hall ⟨w, hw⟩ (le_refl w)⟩

/-- Advance coordinator `(c0, s0, d0)` from ANY state to either `none` (done) or
`ready (.checkRet lh 0 true)`. -/
private theorem genCoord_to_checkRet0 {G : GeneralCombineParams}
    {back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)} {hr cp wrp : Bool}
    {σ₀ : DistState} (hRL : GenRowLayoutS4 G back σ₀)
    (c0 : Fin G.numChannels) (s0 d0 : Fin G.n) {u : Config GenCombinePC}
    (hInv : GenExecInv G back hr cp wrp σ₀ u) :
    ∃ sc v, Run (GenLW G hr cp wrp) u sc v ∧ GenExecInv G back hr cp wrp σ₀ v ∧
      GenCoordFrame G c0 s0 d0 u v ∧
      (v.pc (extCoordAgent c0.val s0.val d0.val) = none ∨
       ∃ lh, v.pc (extCoordAgent c0.val s0.val d0.val) = some (.ready (.coord (.checkRet lh 0 true)))) := by
  -- First, if `u` is waiting on a coordinator emission, fire it so it is `ready` (or already `none`)!
  have hToReady : ∃ sc0 u0, Run (GenLW G hr cp wrp) u sc0 u0 ∧ GenExecInv G back hr cp wrp σ₀ u0 ∧
      GenCoordFrame G c0 s0 d0 u u0 ∧
      (u0.pc (extCoordAgent c0.val s0.val d0.val) = none ∨
       ∃ phC, u0.pc (extCoordAgent c0.val s0.val d0.val) = some (.ready (.coord phC))) := by
    rcases hInv.coord c0 s0 d0 with ⟨oC, hpcC, hBodyC⟩
    cases oC with
    | none => exact ⟨[], u, .nil _, hInv, genCoordFrame_refl G c0 s0 d0 u, Or.inl hpcC⟩
    | some phC =>
      rcases hpcC with hRd | ⟨hW, hG⟩
      · exact ⟨[], u, .nil _, hInv, genCoordFrame_refl G c0 s0 d0 u, Or.inr ⟨phC, hRd⟩⟩
      · cases phC with
        | done => cases hG
        | checkRet lh w allRet =>
          obtain ⟨hRun1, hInv1⟩ := genStep_fire_load hRL hInv hW
            (accessible_shared_same_cta rfl _ _)
          refine ⟨_, _, hRun1, hInv1,
            ⟨fun b hb => by dsimp only; rw [Function.update_of_ne hb],
             fun _ _ _ => rfl, fun _ _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => le_refl _, fun _ _ _ => le_refl _⟩,
            Or.inr ?_⟩
          have hIsCoord : ∃ ph', (if w + 1 < G.numRedWarps then
              GenCombinePC.coord (.checkRet lh (w + 1) (allRet && decide (readNatCellOpt ([some (u.mem.cell (extWarpRetired c0.val s0.val w))]).head?.join ≠ 0)))
            else if allRet && decide (readNatCellOpt ([some (u.mem.cell (extWarpRetired c0.val s0.val w))]).head?.join ≠ 0) then
              .coord .done
            else .coord (.ldTail lh)) = .coord ph' := by
            split_ifs <;> exact ⟨_, rfl⟩
          obtain ⟨ph', hph'⟩ := hIsCoord
          exact ⟨ph', by dsimp only; rw [Function.update_self, hph']⟩
        | ldTail lh =>
          obtain ⟨hRun1, hInv1⟩ := genStep_fire_load hRL hInv hW (accessible_global_symm _ _ _ _)
          exact ⟨_, _, hRun1, hInv1,
            ⟨fun b hb => by dsimp only; rw [Function.update_of_ne hb],
             fun _ _ _ => rfl, fun _ _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => le_refl _, fun _ _ _ => le_refl _⟩,
            Or.inr ⟨_, by dsimp only; rw [Function.update_self]⟩⟩
        | stSharedTail lh nt =>
          rcases hBodyC with ⟨-, hSTLe, -⟩
          obtain ⟨hRun1, hInv1⟩ := genStep_fire_store hRL hInv hW
            (accessible_shared_same_cta rfl _ _)
          refine ⟨_, _, hRun1, hInv1, ?_, Or.inr ⟨_, by dsimp only; rw [Function.update_self]⟩⟩
          refine ⟨fun b hb => by dsimp only; rw [Function.update_of_ne hb],
            fun c s d => putCell_ne_region u.mem _ (by simp [extChannelTail, extSharedTail]),
            fun c s wr d => putCell_ne_region u.mem _ (by simp [extWarpHead, extSharedTail]),
            fun c s wr => putCell_ne_region u.mem _ (by simp [extWarpRetired, extSharedTail]),
            fun c s d => ?_,
            fun c s d => by dsimp only; rw [putCell_ne_region u.mem _ (by simp [extChannelHead, extSharedTail])]⟩
          dsimp only
          by_cases hEq : c = c0.val ∧ s = s0.val ∧ d = d0.val
          · rcases hEq with ⟨rfl, rfl, rfl⟩; rw [DistState.cell_putCell, readNatCell_of_nat]; exact hSTLe
          · have hne : extSharedTail c s d ≠ extSharedTail c0.val s0.val d0.val := fun hA =>
              hEq (by obtain ⟨h1, h2, h3⟩ := extSharedTail_inj hA; exact ⟨h1, h2, h3⟩)
            rw [DistState.cell_putCell_ne _ hne]
        | scanRet lh w minH =>
          obtain ⟨hRun1, hInv1⟩ := genStep_fire_load hRL hInv hW
            (accessible_shared_same_cta rfl _ _)
          refine ⟨_, _, hRun1, hInv1,
            ⟨fun b hb => by dsimp only; rw [Function.update_of_ne hb],
             fun _ _ _ => rfl, fun _ _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => le_refl _, fun _ _ _ => le_refl _⟩,
            Or.inr ?_⟩
          have hIsCoord : ∃ ph', (if readNatCellOpt ([some (u.mem.cell (extWarpRetired c0.val s0.val w))]).head?.join = 0 then
              GenCombinePC.coord (.scanHead lh w minH) else genCoordAdvanceScan lh G.numRedWarps w minH) = .coord ph' := by
            split_ifs
            · exact ⟨_, rfl⟩
            · unfold genCoordAdvanceScan
              split_ifs
              · exact ⟨_, rfl⟩
              · cases minH with
                | none => exact ⟨_, rfl⟩
                | some mh => by_cases hlt : lh < mh <;> simp [hlt]
          obtain ⟨ph', hph'⟩ := hIsCoord
          exact ⟨ph', by dsimp only; rw [Function.update_self, hph']⟩
        | scanHead lh w minH =>
          obtain ⟨hRun1, hInv1⟩ := genStep_fire_load hRL hInv hW
            (accessible_shared_same_cta rfl _ _)
          refine ⟨_, _, hRun1, hInv1,
            ⟨fun b hb => by dsimp only; rw [Function.update_of_ne hb],
             fun _ _ _ => rfl, fun _ _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => le_refl _, fun _ _ _ => le_refl _⟩,
            Or.inr ?_⟩
          have hIsCoord : ∃ ph', genCoordAdvanceScan lh G.numRedWarps w
              (match minH with
               | none => some (readNatCellOpt ([some (u.mem.cell (extWarpHead c0.val s0.val w d0.val))]).head?.join)
               | some m => some (min m (readNatCellOpt ([some (u.mem.cell (extWarpHead c0.val s0.val w d0.val))]).head?.join))) =
              .coord ph' := by
            cases minH with
            | none =>
              unfold genCoordAdvanceScan
              by_cases hltW : w + 1 < G.numRedWarps
              · simp [hltW]
              · simp only [hltW, ↓reduceIte]; split_ifs <;> exact ⟨_, rfl⟩
            | some m =>
              unfold genCoordAdvanceScan
              by_cases hltW : w + 1 < G.numRedWarps
              · simp [hltW]
              · simp only [hltW, ↓reduceIte]; split_ifs <;> exact ⟨_, rfl⟩
          obtain ⟨ph', hph'⟩ := hIsCoord
          exact ⟨ph', by dsimp only; rw [Function.update_self, hph']⟩
        | stHead nh =>
          rcases hBodyC with ⟨hHeadLt, -⟩
          obtain ⟨hRun1, hInv1⟩ := genStep_fire_store hRL hInv hW (accessible_global_symm _ _ _ _)
          refine ⟨_, _, hRun1, hInv1, ?_, Or.inr ⟨_, by dsimp only; rw [Function.update_self]⟩⟩
          refine ⟨fun b hb => by dsimp only; rw [Function.update_of_ne hb],
            fun c s d => putCell_ne_region u.mem _ (by simp [extChannelTail, extChannelHead]),
            fun c s wr d => putCell_ne_region u.mem _ (by simp [extWarpHead, extChannelHead]),
            fun c s wr => putCell_ne_region u.mem _ (by simp [extWarpRetired, extChannelHead]),
            fun c s d => by dsimp only; rw [putCell_ne_region u.mem _ (by simp [extSharedTail, extChannelHead])],
            fun c s d => ?_⟩
          dsimp only
          by_cases hEq : c = c0.val ∧ s = s0.val ∧ d = d0.val
          · rcases hEq with ⟨rfl, rfl, rfl⟩; rw [DistState.cell_putCell, readNatCell_of_nat]; exact Nat.le_of_lt hHeadLt
          · have hne : extChannelHead c s d ≠ extChannelHead c0.val s0.val d0.val := fun hA =>
              hEq (by obtain ⟨h1, h2, h3⟩ := extChannelHead_inj hA; exact ⟨h1, h2, h3⟩)
            rw [DistState.cell_putCell_ne _ hne]
  obtain ⟨sc0, u0, hRun0, hInv0, hFr0, hDone0 | ⟨phC, hRd0⟩⟩ := hToReady
  · exact ⟨sc0, u0, hRun0, hInv0, hFr0, Or.inl hDone0⟩
  -- Helper: from `ready (.stHead nh)` → `ready (.checkRet nh 0 true)`
  have hFromStHead : ∀ (v0 : Config GenCombinePC) (nh : Nat),
      GenExecInv G back hr cp wrp σ₀ v0 →
      v0.pc (extCoordAgent c0.val s0.val d0.val) = some (.ready (.coord (.stHead nh))) →
      ∃ sc v, Run (GenLW G hr cp wrp) v0 sc v ∧ GenExecInv G back hr cp wrp σ₀ v ∧
        GenCoordFrame G c0 s0 d0 v0 v ∧
        v.pc (extCoordAgent c0.val s0.val d0.val) = some (.ready (.coord (.checkRet nh 0 true))) := by
    intro v0 nh hIv hpc
    have hHeadLt : readNatCell (v0.mem.cell (extChannelHead c0.val s0.val d0.val)) < nh := by
      rcases hIv.coord c0 s0 d0 with ⟨oC, hpcC, hBodyC⟩
      cases oC with
      | none => rw [hpc] at hpcC; cases hpcC
      | some ph =>
        rcases hpcC with hR | ⟨hW, hG⟩
        · rw [hpc] at hR; injection hR with e1; injection e1 with e2; injection e2 with e3; subst e3; exact hBodyC.1
        · rw [hpc] at hW; cases ph with | done => cases hG | _ => simp [genCoordNext, Next.cursor] at hW
    obtain ⟨hR1, hI1⟩ := genStep_segment hRL hIv hpc
    have hpc1 : (Function.update v0.pc (extCoordAgent c0.val s0.val d0.val)
        (((GenLW G hr cp wrp).program (extCoordAgent c0.val s0.val d0.val)).next (.coord (.stHead nh)) v0.mem).cursor)
        (extCoordAgent c0.val s0.val d0.val) =
        (genCoordNext G hr cp wrp c0 s0 d0 (.stHead nh)).cursor := by rw [Function.update_self, genCoordNext_eq]
    obtain ⟨hR2, hI2⟩ := genStep_fire_store hRL hI1 hpc1 (accessible_global_symm _ _ _ _)
    refine ⟨_, _, genRun_trans hR1 hR2, hI2, ?_, by dsimp only; rw [Function.update_self]⟩
    refine ⟨fun b hb => by dsimp only; rw [Function.update_of_ne hb, Function.update_of_ne hb],
      fun c s d => putCell_ne_region v0.mem _ (by simp [extChannelTail, extChannelHead]),
      fun c s wr d => putCell_ne_region v0.mem _ (by simp [extWarpHead, extChannelHead]),
      fun c s wr => putCell_ne_region v0.mem _ (by simp [extWarpRetired, extChannelHead]),
      fun c s d => by dsimp only; rw [putCell_ne_region v0.mem _ (by simp [extSharedTail, extChannelHead])],
      fun c s d => ?_⟩
    dsimp only
    by_cases hEq : c = c0.val ∧ s = s0.val ∧ d = d0.val
    · rcases hEq with ⟨rfl, rfl, rfl⟩; rw [DistState.cell_putCell, readNatCell_of_nat]; exact Nat.le_of_lt hHeadLt
    · have hne : extChannelHead c s d ≠ extChannelHead c0.val s0.val d0.val := fun hA =>
        hEq (by obtain ⟨h1, h2, h3⟩ := extChannelHead_inj hA; exact ⟨h1, h2, h3⟩)
      rw [DistState.cell_putCell_ne _ hne]
  -- Helper: from `ready (.scanRet lh w minH)` (with `w < numRedWarps`) → `ready (.checkRet _ 0 true)`
  have hFromScanRet : ∀ (v0 : Config GenCombinePC) (lh w : Nat) (minH : Option Nat),
      w < G.numRedWarps → GenExecInv G back hr cp wrp σ₀ v0 →
      v0.pc (extCoordAgent c0.val s0.val d0.val) = some (.ready (.coord (.scanRet lh w minH))) →
      ∃ sc v, Run (GenLW G hr cp wrp) v0 sc v ∧ GenExecInv G back hr cp wrp σ₀ v ∧
        GenCoordFrame G c0 s0 d0 v0 v ∧
        ∃ lh', v.pc (extCoordAgent c0.val s0.val d0.val) = some (.ready (.coord (.checkRet lh' 0 true))) := by
    intro v0 lh w minH hw hIv hpc
    obtain ⟨sc1, v1, hR1, hI1, hF1, _, mhOpt, hPost⟩ :=
      genCoord_finish_scan hRL c0 s0 d0 (G.numRedWarps - w) v0 lh w minH rfl hw hIv hpc
    cases mhOpt with
    | none => exact ⟨sc1, v1, hR1, hI1, hF1, lh, hPost.1⟩
    | some mh =>
      by_cases hlt : lh < mh
      · simp only [hlt, ↓reduceIte] at hPost
        obtain ⟨sc2, v2, hR2, hI2, hF2, hpc2⟩ := hFromStHead v1 mh hI1 hPost.1
        exact ⟨_, v2, genRun_trans hR1 hR2, hI2, genCoordFrame_trans hF1 hF2, mh, hpc2⟩
      · simp only [hlt, ↓reduceIte] at hPost
        exact ⟨sc1, v1, hR1, hI1, hF1, lh, hPost.1⟩
  -- Helper: from `ready (.stSharedTail lh nt)` → `ready (.checkRet _ 0 true)`
  have hFromStST : ∀ (v0 : Config GenCombinePC) (lh nt : Nat),
      GenExecInv G back hr cp wrp σ₀ v0 →
      v0.pc (extCoordAgent c0.val s0.val d0.val) = some (.ready (.coord (.stSharedTail lh nt))) →
      ∃ sc v, Run (GenLW G hr cp wrp) v0 sc v ∧ GenExecInv G back hr cp wrp σ₀ v ∧
        GenCoordFrame G c0 s0 d0 v0 v ∧
        ∃ lh', v.pc (extCoordAgent c0.val s0.val d0.val) = some (.ready (.coord (.checkRet lh' 0 true))) := by
    intro v0 lh nt hIv hpc
    have hSTLe : readNatCell (v0.mem.cell (extSharedTail c0.val s0.val d0.val)) ≤ nt := by
      rcases hIv.coord c0 s0 d0 with ⟨oC, hpcC, hBodyC⟩
      cases oC with
      | none => rw [hpc] at hpcC; cases hpcC
      | some ph =>
        rcases hpcC with hR | ⟨hW, hG⟩
        · rw [hpc] at hR; injection hR with e1; injection e1 with e2; injection e2 with e3; subst e3; exact hBodyC.2.1
        · rw [hpc] at hW; cases ph with | done => cases hG | _ => simp [genCoordNext, Next.cursor] at hW
    obtain ⟨hR1, hI1⟩ := genStep_segment hRL hIv hpc
    have hpc1 : (Function.update v0.pc (extCoordAgent c0.val s0.val d0.val)
        (((GenLW G hr cp wrp).program (extCoordAgent c0.val s0.val d0.val)).next (.coord (.stSharedTail lh nt)) v0.mem).cursor)
        (extCoordAgent c0.val s0.val d0.val) =
        (genCoordNext G hr cp wrp c0 s0 d0 (.stSharedTail lh nt)).cursor := by rw [Function.update_self, genCoordNext_eq]
    obtain ⟨hR2, hI2⟩ := genStep_fire_store hRL hI1 hpc1
      (accessible_shared_same_cta rfl _ _)
    obtain ⟨sc3, v3, hR3, hI3, hF3, lh', hpc3⟩ :=
      hFromScanRet _ lh 0 none G.hRedWarps hI2 (by dsimp only; rw [Function.update_self])
    refine ⟨_, v3, genRun_trans (genRun_trans hR1 hR2) hR3, hI3, genCoordFrame_trans ?_ hF3, lh', hpc3⟩
    refine ⟨fun b hb => by simp [Function.update_of_ne hb],
      fun c s d => putCell_ne_region v0.mem _ (by simp [extChannelTail, extSharedTail]),
      fun c s wr d => putCell_ne_region v0.mem _ (by simp [extWarpHead, extSharedTail]),
      fun c s wr => putCell_ne_region v0.mem _ (by simp [extWarpRetired, extSharedTail]),
      fun c s d => ?_,
      fun c s d => by dsimp only; rw [putCell_ne_region v0.mem _ (by simp [extChannelHead, extSharedTail])]⟩
    dsimp only
    by_cases hEq : c = c0.val ∧ s = s0.val ∧ d = d0.val
    · rcases hEq with ⟨rfl, rfl, rfl⟩; rw [DistState.cell_putCell, readNatCell_of_nat]; exact hSTLe
    · have hne : extSharedTail c s d ≠ extSharedTail c0.val s0.val d0.val := fun hA =>
        hEq (by obtain ⟨h1, h2, h3⟩ := extSharedTail_inj hA; exact ⟨h1, h2, h3⟩)
      rw [DistState.cell_putCell_ne _ hne]
  -- Helper: from `ready (.ldTail lh)` → `ready (.checkRet _ 0 true)`
  have hFromLdTail : ∀ (v0 : Config GenCombinePC) (lh : Nat),
      GenExecInv G back hr cp wrp σ₀ v0 →
      v0.pc (extCoordAgent c0.val s0.val d0.val) = some (.ready (.coord (.ldTail lh))) →
      ∃ sc v, Run (GenLW G hr cp wrp) v0 sc v ∧ GenExecInv G back hr cp wrp σ₀ v ∧
        GenCoordFrame G c0 s0 d0 v0 v ∧
        ∃ lh', v.pc (extCoordAgent c0.val s0.val d0.val) = some (.ready (.coord (.checkRet lh' 0 true))) := by
    intro v0 lh hIv hpc
    obtain ⟨hR1, hI1⟩ := genStep_segment hRL hIv hpc
    have hpc1 : (Function.update v0.pc (extCoordAgent c0.val s0.val d0.val)
        (((GenLW G hr cp wrp).program (extCoordAgent c0.val s0.val d0.val)).next (.coord (.ldTail lh)) v0.mem).cursor)
        (extCoordAgent c0.val s0.val d0.val) =
        (genCoordNext G hr cp wrp c0 s0 d0 (.ldTail lh)).cursor := by rw [Function.update_self, genCoordNext_eq]
    obtain ⟨hR2, hI2⟩ := genStep_fire_load hRL hI1 hpc1 (accessible_global_symm _ _ _ _)
    obtain ⟨sc3, v3, hR3, hI3, hF3, lh', hpc3⟩ :=
      hFromStST _ lh _ hI2 (by dsimp only; rw [Function.update_self])
    refine ⟨_, v3, genRun_trans (genRun_trans hR1 hR2) hR3, hI3, genCoordFrame_trans ?_ hF3, lh', hpc3⟩
    exact ⟨fun b hb => by simp [Function.update_of_ne hb],
      fun _ _ _ => rfl, fun _ _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => le_refl _, fun _ _ _ => le_refl _⟩
  -- Now dispatch on `phC`!
  have hWBound : ∀ (ph : GenCoordPhase), u0.pc (extCoordAgent c0.val s0.val d0.val) = some (.ready (.coord ph)) →
      match ph with
      | .checkRet _ w _ => w < G.numRedWarps
      | .scanRet _ w _ => w < G.numRedWarps
      | .scanHead _ w _ => w < G.numRedWarps
      | _ => True := by
    intro ph hpc
    rcases hInv0.coord c0 s0 d0 with ⟨oC, hpcC, hBodyC⟩
    cases oC with
    | none => rw [hpc] at hpcC; cases hpcC
    | some ph' =>
      rcases hpcC with hR | ⟨hW, hG⟩
      · rw [hpc] at hR; injection hR with e1; injection e1 with e2; injection e2 with e3; subst e3
        cases ph <;> [exact hBodyC.2.1; trivial; trivial; exact hBodyC.2.1; exact hBodyC.2.1; trivial; trivial]
      · rw [hpc] at hW; cases ph' with | done => cases hG | _ => simp [genCoordNext, Next.cursor] at hW
  cases phC with
  | done =>
    obtain ⟨hR1, hI1⟩ := genStep_segment hRL hInv0 hRd0
    refine ⟨_, _, genRun_trans hRun0 hR1, hI1,
      genCoordFrame_trans hFr0
        ⟨fun b hb => by dsimp only; rw [Function.update_of_ne hb],
         fun _ _ _ => rfl, fun _ _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => le_refl _, fun _ _ _ => le_refl _⟩,
      Or.inl (by dsimp only; rw [Function.update_self, genCoordNext_eq]; rfl)⟩
  | stHead nh =>
    obtain ⟨sc1, v1, hR1, hI1, hF1, hpc1⟩ := hFromStHead u0 nh hInv0 hRd0
    exact ⟨_, v1, genRun_trans hRun0 hR1, hI1, genCoordFrame_trans hFr0 hF1, Or.inr ⟨nh, hpc1⟩⟩
  | scanRet lh w minH =>
    obtain ⟨sc1, v1, hR1, hI1, hF1, lh', hpc1⟩ := hFromScanRet u0 lh w minH (hWBound _ hRd0) hInv0 hRd0
    exact ⟨_, v1, genRun_trans hRun0 hR1, hI1, genCoordFrame_trans hFr0 hF1, Or.inr ⟨lh', hpc1⟩⟩
  | scanHead lh w minH =>
    let hwVal := readNatCellOpt (some (u0.mem.cell (extWarpHead c0.val s0.val w d0.val)))
    let mh1 : Nat := match minH with | none => hwVal | some m => min m hwVal
    obtain ⟨sc12, v2, hR12, hI2, hF12, -, hpc2⟩ :=
      genCoord_step_scanHead hRL c0 s0 d0 u0 lh w minH hwVal mh1 (by cases minH <;> rfl) hInv0 hRd0 rfl
    by_cases hltW : w + 1 < G.numRedWarps
    · simp only [genCoordAdvanceScan, hltW, ↓reduceIte] at hpc2
      obtain ⟨sc3, v3, hR3, hI3, hF3, lh', hpc3⟩ := hFromScanRet v2 lh (w + 1) (some mh1) hltW hI2 hpc2
      exact ⟨_, v3, genRun_trans hRun0 (genRun_trans hR12 hR3), hI3,
        genCoordFrame_trans hFr0 (genCoordFrame_trans hF12 hF3), Or.inr ⟨lh', hpc3⟩⟩
    · simp only [genCoordAdvanceScan, hltW, ↓reduceIte] at hpc2
      by_cases hltM : lh < mh1
      · simp only [hltM, ↓reduceIte] at hpc2
        obtain ⟨sc3, v3, hR3, hI3, hF3, hpc3⟩ := hFromStHead v2 mh1 hI2 hpc2
        exact ⟨_, v3, genRun_trans hRun0 (genRun_trans hR12 hR3), hI3,
          genCoordFrame_trans hFr0 (genCoordFrame_trans hF12 hF3), Or.inr ⟨mh1, hpc3⟩⟩
      · simp only [hltM, ↓reduceIte] at hpc2
        exact ⟨_, v2, genRun_trans hRun0 hR12, hI2, genCoordFrame_trans hFr0 hF12, Or.inr ⟨lh, hpc2⟩⟩
  | stSharedTail lh nt =>
    obtain ⟨sc1, v1, hR1, hI1, hF1, lh', hpc1⟩ := hFromStST u0 lh nt hInv0 hRd0
    exact ⟨_, v1, genRun_trans hRun0 hR1, hI1, genCoordFrame_trans hFr0 hF1, Or.inr ⟨lh', hpc1⟩⟩
  | ldTail lh =>
    obtain ⟨sc1, v1, hR1, hI1, hF1, lh', hpc1⟩ := hFromLdTail u0 lh hInv0 hRd0
    exact ⟨_, v1, genRun_trans hRun0 hR1, hI1, genCoordFrame_trans hFr0 hF1, Or.inr ⟨lh', hpc1⟩⟩
  | checkRet lh w allRet =>
    obtain ⟨sc1, v1, hR1, hI1, hF1, _, res, hpc1, _⟩ :=
      genCoord_finish_checkRet hRL c0 s0 d0 (G.numRedWarps - w) u0 lh w allRet rfl (hWBound _ hRd0) hInv0 hRd0
    cases res with
    | true =>
      simp only [↓reduceIte] at hpc1
      obtain ⟨hR2, hI2⟩ := genStep_segment hRL hI1 hpc1
      refine ⟨_, _, genRun_trans hRun0 (genRun_trans hR1 hR2), hI2,
        genCoordFrame_trans hFr0 (genCoordFrame_trans hF1
          ⟨fun b hb => by dsimp only; rw [Function.update_of_ne hb],
           fun _ _ _ => rfl, fun _ _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => le_refl _, fun _ _ _ => le_refl _⟩),
        Or.inl (by dsimp only; rw [Function.update_self, genCoordNext_eq]; rfl)⟩
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte] at hpc1
      obtain ⟨sc2, v2, hR2, hI2, hF2, lh', hpc2⟩ := hFromLdTail v1 lh hI1 hpc1
      exact ⟨_, v2, genRun_trans hRun0 (genRun_trans hR1 hR2), hI2,
        genCoordFrame_trans hFr0 (genCoordFrame_trans hF1 hF2), Or.inr ⟨lh', hpc2⟩⟩

/-- When all reduction warps on `(c0, s0)` are retired, run coordinator `(c0, s0, d0)` to `none`. -/
private theorem genCoord_finish_when_allRetired {G : GeneralCombineParams}
    {back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)} {hr cp wrp : Bool}
    {σ₀ : DistState} (hRL : GenRowLayoutS4 G back σ₀)
    (c0 : Fin G.numChannels) (s0 d0 : Fin G.n) {u : Config GenCombinePC}
    (hInv : GenExecInv G back hr cp wrp σ₀ u)
    (hAllRet : ∀ w : Fin G.numRedWarps, readNatCell (u.mem.cell (extWarpRetired c0.val s0.val w.val)) = 1) :
    ∃ sc v, Run (GenLW G hr cp wrp) u sc v ∧ GenExecInv G back hr cp wrp σ₀ v ∧
      GenCoordFrame G c0 s0 d0 u v ∧ v.pc (extCoordAgent c0.val s0.val d0.val) = none := by
  obtain ⟨sc0, u0, hR0, hI0, hF0, hNone | ⟨lh, hCR⟩⟩ := genCoord_to_checkRet0 hRL c0 s0 d0 hInv
  · exact ⟨sc0, u0, hR0, hI0, hF0, hNone⟩
  · obtain ⟨sc1, v1, hR1, hI1, hF1, _, res, hpc1, hIff⟩ :=
      genCoord_finish_checkRet hRL c0 s0 d0 G.numRedWarps u0 lh 0 true (Nat.sub_zero _) G.hRedWarps hI0 hCR
    have hResTrue : res = true := hIff.mpr ⟨rfl, fun w' _ => by rw [hF0.2.2.2.1 c0.val s0.val w'.val]; exact hAllRet w'⟩
    subst hResTrue; simp only [↓reduceIte] at hpc1
    obtain ⟨hR2, hI2⟩ := genStep_segment hRL hI1 hpc1
    refine ⟨_, _, genRun_trans hR0 (genRun_trans hR1 hR2), hI2,
      genCoordFrame_trans hF0 (genCoordFrame_trans hF1
        ⟨fun b hb => by dsimp only; rw [Function.update_of_ne hb],
         fun _ _ _ => rfl, fun _ _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => le_refl _, fun _ _ _ => le_refl _⟩),
      by dsimp only; rw [Function.update_self, genCoordNext_eq]; rfl⟩

/-- When at least one reduction warp `w0` on `(c0, s0)` is not yet retired, run coordinator
`(c0, s0, d0)` through one full poll cycle, updating `shared_channel_tail_idx := channel_tail_idx`
and lifting `channel_head_idx` to at least any lower bound `B` on all non-retired warps'
`warp_channel_head_idx`. -/
private theorem genCoord_cycle_update {G : GeneralCombineParams}
    {back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)} {hr cp wrp : Bool}
    {σ₀ : DistState} (hRL : GenRowLayoutS4 G back σ₀)
    (c0 : Fin G.numChannels) (s0 d0 : Fin G.n) {u : Config GenCombinePC}
    (hInv : GenExecInv G back hr cp wrp σ₀ u)
    (w0 : Fin G.numRedWarps) (hNotRet : readNatCell (u.mem.cell (extWarpRetired c0.val s0.val w0.val)) = 0) :
    ∃ sc v, Run (GenLW G hr cp wrp) u sc v ∧ GenExecInv G back hr cp wrp σ₀ v ∧
      GenCoordFrame G c0 s0 d0 u v ∧
      readNatCell (v.mem.cell (extSharedTail c0.val s0.val d0.val)) =
        readNatCell (u.mem.cell (extChannelTail c0.val s0.val d0.val)) ∧
      ∀ B : Nat,
        (∀ w : Fin G.numRedWarps, readNatCell (u.mem.cell (extWarpRetired c0.val s0.val w.val)) = 0 →
          B ≤ readNatCell (u.mem.cell (extWarpHead c0.val s0.val w.val d0.val))) →
        B ≤ readNatCell (v.mem.cell (extChannelHead c0.val s0.val d0.val)) := by
  obtain ⟨sc0, u0, hR0, hI0, hF0, hNone | ⟨lh, hCR⟩⟩ := genCoord_to_checkRet0 hRL c0 s0 d0 hInv
  · -- Impossible: coordinator cannot be `none` when `w0` is not retired!
    exfalso
    rcases hI0.coord c0 s0 d0 with ⟨oC, hpcC, hBodyC⟩
    cases oC with
    | none => have h1 := hBodyC w0; rw [hF0.2.2.2.1, hNotRet] at h1; cases h1
    | some ph =>
      rcases hpcC with hRd | ⟨hW, hG⟩
      · rw [hNone] at hRd; cases hRd
      · rw [hNone] at hW; cases ph with | done => cases hG | _ => simp [genCoordNext, Next.cursor] at hW
  · have hLH0 : lh = readNatCell (u0.mem.cell (extChannelHead c0.val s0.val d0.val)) := by
      rcases hI0.coord c0 s0 d0 with ⟨oC, hpcC, hBodyC⟩
      cases oC with
      | none => rw [hCR] at hpcC; cases hpcC
      | some ph =>
        rcases hpcC with hRd | ⟨hW, hG⟩
        · rw [hCR] at hRd; injection hRd with e1; injection e1 with e2; injection e2 with e3; subst e3; exact hBodyC.1
        · rw [hCR] at hW; cases ph with | done => cases hG | _ => simp [genCoordNext, Next.cursor] at hW
    -- Step 1: `checkRet` returns `false` because `w0` has `warp_retired = 0` → `ldTail lh`
    obtain ⟨sc1, v1, hR1, hI1, hF1, hMem1, res, hpc1, hIff⟩ :=
      genCoord_finish_checkRet hRL c0 s0 d0 G.numRedWarps u0 lh 0 true (Nat.sub_zero _) G.hRedWarps hI0 hCR
    have hResFalse : res = false := by
      cases res with
      | false => rfl
      | true =>
        exfalso
        have h1 := (hIff.mp rfl).2 w0 (Nat.zero_le _)
        rw [hF0.2.2.2.1, hNotRet] at h1; cases h1
    subst hResFalse; simp only [Bool.false_eq_true, ↓reduceIte] at hpc1
    -- Step 2: `ldTail lh` → `stSharedTail lh tVal`
    obtain ⟨tVal, hTCell⟩ := hI1.mem_tail c0 s0 d0
    have hReadT : readNatCellOpt (some (v1.mem.cell (extChannelTail c0.val s0.val d0.val))) = tVal := by
      rw [hTCell, readNatCellOpt_some_nat]
    have hTailEq : readNatCell (u.mem.cell (extChannelTail c0.val s0.val d0.val)) = tVal := by
      rw [← hF0.2.1, ← hF1.2.1, hTCell, readNatCell_of_nat]
    obtain ⟨hR2, hI2⟩ := genStep_segment hRL hI1 hpc1
    have hpc2 : (Function.update v1.pc (extCoordAgent c0.val s0.val d0.val)
        (((GenLW G hr cp wrp).program (extCoordAgent c0.val s0.val d0.val)).next (.coord (.ldTail lh)) v1.mem).cursor)
        (extCoordAgent c0.val s0.val d0.val) =
        (genCoordNext G hr cp wrp c0 s0 d0 (.ldTail lh)).cursor := by rw [Function.update_self, genCoordNext_eq]
    obtain ⟨hR3, hI3⟩ := genStep_fire_load hRL hI2 hpc2 (accessible_global_symm _ _ _ _)
    -- Step 3: `stSharedTail lh tVal` sets `extSharedTail := tVal` → `scanRet lh 0 none`
    have hSTLe : readNatCell (v1.mem.cell (extSharedTail c0.val s0.val d0.val)) ≤ tVal := by
      have := hI1.st_le_tail c0 s0 d0; rwa [hTCell, readNatCell_of_nat] at this
    obtain ⟨hR4, hI4⟩ := genStep_segment (pc := .coord (.stSharedTail lh tVal)) hRL hI3
      (by dsimp only; rw [Function.update_self]; simp [hReadT])
    have hpc4 : (Function.update (Function.update (Function.update v1.pc (extCoordAgent c0.val s0.val d0.val)
          (((GenLW G hr cp wrp).program (extCoordAgent c0.val s0.val d0.val)).next (.coord (.ldTail lh)) v1.mem).cursor)
          (extCoordAgent c0.val s0.val d0.val)
          (some (.ready (.coord (.stSharedTail lh (readNatCellOpt ([some (v1.mem.cell (extChannelTail c0.val s0.val d0.val))]).head?.join))))))
        (extCoordAgent c0.val s0.val d0.val)
        (((GenLW G hr cp wrp).program (extCoordAgent c0.val s0.val d0.val)).next (.coord (.stSharedTail lh tVal)) v1.mem).cursor)
        (extCoordAgent c0.val s0.val d0.val) =
        (genCoordNext G hr cp wrp c0 s0 d0 (.stSharedTail lh tVal)).cursor := by
      rw [Function.update_self, genCoordNext_eq]
    simp only [genCoordNext, Next.cursor] at hpc4
    obtain ⟨hR5, hI5⟩ := genStep_fire_store hRL hI4 hpc4
      (accessible_shared_same_cta rfl _ _)
    -- Step 4: `scanRet lh 0 none` computes `some mh` (since `w0` is not retired!)
    obtain ⟨sc6, v6, hR6, hI6, hF6, hMem6, mhOpt, hPost6⟩ :=
      genCoord_finish_scan hRL c0 s0 d0 G.numRedWarps _ lh 0 none (Nat.sub_zero _) G.hRedWarps hI5
        (by dsimp only; rw [Function.update_self])
    have hRun06 := genRun_trans hR0 (genRun_trans hR1 (genRun_trans (genRun_trans hR2 hR3) (genRun_trans (genRun_trans hR4 hR5) hR6)))
    have hFr06 : GenCoordFrame G c0 s0 d0 u v6 := by
      refine genCoordFrame_trans hF0 (genCoordFrame_trans hF1 (genCoordFrame_trans ?_ hF6))
      refine ⟨fun b hb => by simp [Function.update_of_ne hb],
        fun c s d => putCell_ne_region v1.mem _ (by simp [extChannelTail, extSharedTail]),
        fun c s wr d => putCell_ne_region v1.mem _ (by simp [extWarpHead, extSharedTail]),
        fun c s wr => putCell_ne_region v1.mem _ (by simp [extWarpRetired, extSharedTail]),
        fun c s d => ?_,
        fun c s d => by dsimp only; rw [putCell_ne_region v1.mem _ (by simp [extChannelHead, extSharedTail])]⟩
      dsimp only
      by_cases hEq : c = c0.val ∧ s = s0.val ∧ d = d0.val
      · rcases hEq with ⟨rfl, rfl, rfl⟩; rw [DistState.cell_putCell, readNatCell_of_nat]; exact hSTLe
      · have hne : extSharedTail c s d ≠ extSharedTail c0.val s0.val d0.val := fun hA =>
          hEq (by obtain ⟨h1, h2, h3⟩ := extSharedTail_inj hA; exact ⟨h1, h2, h3⟩)
        rw [DistState.cell_putCell_ne _ hne]
    have hST6 : readNatCell (v6.mem.cell (extSharedTail c0.val s0.val d0.val)) = tVal := by
      rw [hMem6]; dsimp only; rw [DistState.cell_putCell, readNatCell_of_nat]
    have hHead6 : readNatCell (v6.mem.cell (extChannelHead c0.val s0.val d0.val)) = lh := by
      rw [hMem6]; dsimp only; rw [putCell_ne_region v1.mem _ (by simp [extChannelHead, extSharedTail]), hMem1, hLH0]
    cases mhOpt with
    | none =>
      exfalso
      have h1 := hPost6.2 w0 (Nat.zero_le _)
      dsimp only at h1; rw [putCell_ne_region v1.mem _ (by simp [extWarpRetired, extSharedTail]), hMem1, hF0.2.2.2.1, hNotRet] at h1
      cases h1
    | some mh =>
      have hMhBound : ∀ B, (∀ w : Fin G.numRedWarps, readNatCell (u.mem.cell (extWarpRetired c0.val s0.val w.val)) = 0 →
          B ≤ readNatCell (u.mem.cell (extWarpHead c0.val s0.val w.val d0.val))) → B ≤ mh := by
        intro B hB
        refine hPost6.2 B trivial (fun w' _ h0 => ?_)
        dsimp only at h0 ⊢
        rw [putCell_ne_region v1.mem _ (by simp [extWarpRetired, extSharedTail]), hMem1, hF0.2.2.2.1] at h0
        rw [putCell_ne_region v1.mem _ (by simp [extWarpHead, extSharedTail]), hMem1, hF0.2.2.1]
        exact hB w' h0
      by_cases hlt : lh < mh
      · simp only [hlt, ↓reduceIte] at hPost6
        -- Step 5: execute `stHead mh`!
        obtain ⟨hR7, hI7⟩ := genStep_segment hRL hI6 hPost6.1
        have hpc7 : (Function.update v6.pc (extCoordAgent c0.val s0.val d0.val)
            (((GenLW G hr cp wrp).program (extCoordAgent c0.val s0.val d0.val)).next (.coord (.stHead mh)) v6.mem).cursor)
            (extCoordAgent c0.val s0.val d0.val) =
            (genCoordNext G hr cp wrp c0 s0 d0 (.stHead mh)).cursor := by rw [Function.update_self, genCoordNext_eq]
        obtain ⟨hR8, hI8⟩ := genStep_fire_store hRL hI7 hpc7 (accessible_global_symm _ _ _ _)
        refine ⟨_, _, genRun_trans hRun06 (genRun_trans hR7 hR8), hI8, genCoordFrame_trans hFr06 ?_, ?_, fun B hB => ?_⟩
        · refine ⟨fun b hb => by dsimp only; rw [Function.update_of_ne hb, Function.update_of_ne hb],
            fun c s d => putCell_ne_region v6.mem _ (by simp [extChannelTail, extChannelHead]),
            fun c s wr d => putCell_ne_region v6.mem _ (by simp [extWarpHead, extChannelHead]),
            fun c s wr => putCell_ne_region v6.mem _ (by simp [extWarpRetired, extChannelHead]),
            fun c s d => by dsimp only; rw [putCell_ne_region v6.mem _ (by simp [extSharedTail, extChannelHead])],
            fun c s d => ?_⟩
          dsimp only
          by_cases hEq : c = c0.val ∧ s = s0.val ∧ d = d0.val
          · rcases hEq with ⟨rfl, rfl, rfl⟩; rw [DistState.cell_putCell, readNatCell_of_nat]; omega
          · have hne : extChannelHead c s d ≠ extChannelHead c0.val s0.val d0.val := fun hA =>
              hEq (by obtain ⟨h1, h2, h3⟩ := extChannelHead_inj hA; exact ⟨h1, h2, h3⟩)
            rw [DistState.cell_putCell_ne _ hne]
        · dsimp only; rw [putCell_ne_region v6.mem _ (by simp [extSharedTail, extChannelHead]), hST6, hTailEq]
        · dsimp only; rw [DistState.cell_putCell, readNatCell_of_nat]; exact hMhBound B hB
      · simp only [hlt, ↓reduceIte] at hPost6
        refine ⟨_, v6, hRun06, hI6, hFr06, by rw [hST6, hTailEq], fun B hB => ?_⟩
        rw [hHead6]; exact le_trans (hMhBound B hB) (by omega)

/-- Strictly-decreasing work measure for sender `(c, s, d)`. -/
private def genSenderPhaseWork (G : GeneralCombineParams) (c : Fin G.numChannels) (s d : Fin G.n)
    (isReady : Nat) : Option GenSenderPhase → Nat
  | none => 0
  | some (.waitRoom b) =>
    let cnt := G.chCount c s d
    if b * G.chunk < cnt then (cnt - b * G.chunk) * (4 * G.hidden + 10) + 1 + isReady else 1
  | some (.loadSrc _ k h0) =>
    (G.chCount c s d - 1 - k) * (4 * G.hidden + 10) + (G.hidden - 1 - h0) * 4 + 7 + isReady
  | some (.storeSlot _ k h0 _) =>
    (G.chCount c s d - 1 - k) * (4 * G.hidden + 10) + (G.hidden - 1 - h0) * 4 + 5 + isReady
  | some (.pubTail b) =>
    (G.chCount c s d - G.chChunkEnd c s d b) * (4 * G.hidden + 10) + 3 + isReady

/-- Strictly-decreasing work measure for reduction warp `(c, s, w)`. -/
private def genRedPhaseWork (G : GeneralCombineParams) (c : Fin G.numChannels)
    (isReady : Nat) : Option GenRedPhase → Nat
  | none => 0
  | some .done => 1
  | some .retire => 2 + isReady
  | some (.storeWH t d0 _) =>
    let mPeer := 2 * G.hidden + 16
    let mTok := G.n * mPeer + 2 * G.hidden + 2 * G.n + 16
    (G.chTokenEnd c - 1 - t) * mTok + (G.n - 1 - d0) * 2 + 4 + isReady
  | some (.storeOut t h0 _ _) =>
    let mPeer := 2 * G.hidden + 16
    let mTok := G.n * mPeer + 2 * G.hidden + 2 * G.n + 16
    (G.chTokenEnd c - 1 - t) * mTok + 2 * G.n + (G.hidden - 1 - h0) * 2 + 6 + isReady
  | some (.loadSlot t d0 h0 _ _ _) =>
    let mPeer := 2 * G.hidden + 16
    let mTok := G.n * mPeer + 2 * G.hidden + 2 * G.n + 16
    (G.chTokenEnd c - 1 - t) * mTok + (G.n - 1 - d0) * mPeer + 2 * G.n + 2 * G.hidden + (G.hidden - 1 - h0) * 2 + 8 + isReady
  | some (.waitST t d0 _ _ _) =>
    let mPeer := 2 * G.hidden + 16
    let mTok := G.n * mPeer + 2 * G.hidden + 2 * G.n + 16
    (G.chTokenEnd c - 1 - t) * mTok + (G.n - 1 - d0) * mPeer + 2 * G.n + 4 * G.hidden + 10 + isReady
  | some (.loadSH t d0 _ _) =>
    let mPeer := 2 * G.hidden + 16
    let mTok := G.n * mPeer + 2 * G.hidden + 2 * G.n + 16
    (G.chTokenEnd c - 1 - t) * mTok + (G.n - 1 - d0) * mPeer + 2 * G.n + 4 * G.hidden + 12 + isReady

/-- Per-sender phase/readiness + bounds alignment witness for `u`. -/
private def GenSenderAligned (G : GeneralCombineParams) (c : Fin G.numChannels) (s d : Fin G.n)
    (u : Config GenCombinePC) (oS : Option GenSenderPhase) (rS : Nat) : Prop :=
  (match oS with
  | none => u.pc (extSenderAgent c.val s.val d.val) = none ∧ rS = 0
  | some ph =>
    (u.pc (extSenderAgent c.val s.val d.val) = some (.ready (.sender ph)) ∧ rS = 1) ∨
    (u.pc (extSenderAgent c.val s.val d.val) = (genSenderNext G c s d ph).cursor ∧
      genSenderWaitingGuard G c s d ph ∧ rS = 0)) ∧
  (match oS with
  | none => readNatCell (u.mem.cell (extChannelTail c.val s.val d.val)) = G.chCount c s d
  | some (.waitRoom b) => readNatCell (u.mem.cell (extChannelTail c.val s.val d.val)) = min (b * G.chunk) (G.chCount c s d)
  | some (.loadSrc b k h0) => k < G.chChunkEnd c s d b ∧ h0 < G.hidden
  | some (.storeSlot b k h0 _) => k < G.chChunkEnd c s d b ∧ h0 < G.hidden
  | some (.pubTail _) => True)

/-- Per-reduction-warp phase/readiness + bounds alignment witness for `u`. -/
private def GenRedAligned (G : GeneralCombineParams) (cp wrp : Bool) (c : Fin G.numChannels)
    (s : Fin G.n) (w : Fin G.numRedWarps) (u : Config GenCombinePC)
    (oR : Option GenRedPhase) (rR : Nat) : Prop :=
  (match oR with
  | none => u.pc (extRedAgent c.val s.val w.val) = none ∧ rR = 0
  | some ph =>
    (u.pc (extRedAgent c.val s.val w.val) = some (.ready (.red ph)) ∧ rR = 1) ∨
    (u.pc (extRedAgent c.val s.val w.val) = (genRedNext G cp wrp c s w ph).cursor ∧
      genRedWaitingGuard G c ph ∧ rR = 0)) ∧
  (readNatCell (u.mem.cell (extWarpRetired c.val s.val w.val)) =
    match oR with | none | some .done => 1 | _ => 0) ∧
  (∀ (d' : Fin G.n) (t' : Fin G.T),
    G.chTokenStart c ≤ t'.val → t'.val < G.chTokenEnd c →
    (t'.val - G.chTokenStart c) % G.numRedWarps = w.val → d' ∈ G.R.dest s t' →
    genRedPassedWaitST G c d'.val oR t'.val →
    G.chPos c s d' t'.val + 1 ≤ readNatCell (u.mem.cell (extSharedTail c.val s.val d'.val))) ∧
  (match oR with
  | none => True
  | some .done => True
  | some .retire => True
  | some (.loadSH t d0 _ _) => t < G.chTokenEnd c ∧ d0 < G.n
  | some (.waitST t d0 _ _ e) =>
    G.chTokenStart c ≤ t ∧ ∃ hHi : t < G.chTokenEnd c, ∃ hd : d0 < G.n,
      let ht : t < G.T := Nat.lt_of_lt_of_le hHi (G.chTokenEnd_le_T c)
      e = G.chSendHead c s ⟨t, ht⟩ ⟨d0, hd⟩ ∧ 0 ≤ e ∧
      ∀ d' : Fin G.n, genWarpHeadAtTok G c s d' t (readNatCell (u.mem.cell (extWarpHead c.val s.val w.val d'.val)))
  | some (.loadSlot t d0 h0 _ _ _) => t < G.chTokenEnd c ∧ d0 < G.n ∧ h0 < G.hidden
  | some (.storeOut t h0 _ _) => t < G.chTokenEnd c ∧ h0 < G.hidden
  | some (.storeWH t d0 _) => t < G.chTokenEnd c ∧ d0 < G.n)

private def genTotalWorkOf (G : GeneralCombineParams)
    (oS : Fin G.numChannels → Fin G.n → Fin G.n → Option GenSenderPhase)
    (rS : Fin G.numChannels → Fin G.n → Fin G.n → Nat)
    (oR : Fin G.numChannels → Fin G.n → Fin G.numRedWarps → Option GenRedPhase)
    (rR : Fin G.numChannels → Fin G.n → Fin G.numRedWarps → Nat) : Nat :=
  (∑ c : Fin G.numChannels, ∑ s : Fin G.n, ∑ d : Fin G.n, genSenderPhaseWork G c s d (rS c s d) (oS c s d)) +
  (∑ c : Fin G.numChannels, ∑ s : Fin G.n, ∑ w : Fin G.numRedWarps, genRedPhaseWork G c (rR c s w) (oR c s w))

private def GenHasWork (G : GeneralCombineParams) (cp wrp : Bool) (u : Config GenCombinePC) (W : Nat) : Prop :=
  ∃ oS rS oR rR,
    (∀ c s d, GenSenderAligned G c s d u (oS c s d) (rS c s d)) ∧
    (∀ c s w, GenRedAligned G cp wrp c s w u (oR c s w) (rR c s w)) ∧
    genTotalWorkOf G oS rS oR rR ≤ W

private theorem genHasWork_of_execInv {G : GeneralCombineParams}
    {back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)} {hr cp wrp : Bool}
    {σ₀ : DistState} {u : Config GenCombinePC} (hInv : GenExecInv G back hr cp wrp σ₀ u) :
    ∃ W, GenHasWork G cp wrp u W := by
  have hS : ∀ c s d, ∃ oS rS, GenSenderAligned G c s d u oS rS := by
    intro c s d
    rcases hInv.sender c s d with ⟨oS, hpc, -, hBody⟩
    cases oS with
    | none => exact ⟨none, 0, ⟨hpc, rfl⟩, hBody⟩
    | some ph =>
      have hB : match some ph with
          | none => readNatCell (u.mem.cell (extChannelTail c.val s.val d.val)) = G.chCount c s d
          | some (.waitRoom b) => readNatCell (u.mem.cell (extChannelTail c.val s.val d.val)) = min (b * G.chunk) (G.chCount c s d)
          | some (.loadSrc b k h0) => k < G.chChunkEnd c s d b ∧ h0 < G.hidden
          | some (.storeSlot b k h0 _) => k < G.chChunkEnd c s d b ∧ h0 < G.hidden
          | some (.pubTail _) => True := by
        cases ph with
        | waitRoom _ => exact hBody
        | loadSrc _ _ _ => exact ⟨hBody.2.1, hBody.2.2.1⟩
        | storeSlot _ _ _ _ => exact ⟨hBody.2.1, hBody.2.2.1⟩
        | pubTail _ => trivial
      rcases hpc with hR | ⟨hW, hG⟩
      · exact ⟨some ph, 1, Or.inl ⟨hR, rfl⟩, hB⟩
      · exact ⟨some ph, 0, Or.inr ⟨hW, hG, rfl⟩, hB⟩
  have hR : ∀ c s w, ∃ oR rR, GenRedAligned G cp wrp c s w u oR rR := by
    intro c s w
    rcases hInv.red c s w with ⟨oR, hpc, hRet, -, hPass, hBody⟩
    cases oR with
    | none => exact ⟨none, 0, ⟨hpc, rfl⟩, hRet, hPass, trivial⟩
    | some ph =>
      have hB : match some ph with
          | none => True | some .done => True | some .retire => True
          | some (.loadSH t d0 _ _) => t < G.chTokenEnd c ∧ d0 < G.n
          | some (.waitST t d0 _ _ e) =>
            G.chTokenStart c ≤ t ∧ ∃ hHi : t < G.chTokenEnd c, ∃ hd : d0 < G.n,
              let ht : t < G.T := Nat.lt_of_lt_of_le hHi (G.chTokenEnd_le_T c)
              e = G.chSendHead c s ⟨t, ht⟩ ⟨d0, hd⟩ ∧ 0 ≤ e ∧
              ∀ d' : Fin G.n, genWarpHeadAtTok G c s d' t (readNatCell (u.mem.cell (extWarpHead c.val s.val w.val d'.val)))
          | some (.loadSlot t d0 h0 _ _ _) => t < G.chTokenEnd c ∧ d0 < G.n ∧ h0 < G.hidden
          | some (.storeOut t h0 _ _) => t < G.chTokenEnd c ∧ h0 < G.hidden
          | some (.storeWH t d0 _) => t < G.chTokenEnd c ∧ d0 < G.n := by
        cases ph with
        | done | retire => trivial
        | loadSH _ _ _ _ => rcases hBody with ⟨-, -, hd, hHi, -⟩; exact ⟨hHi, hd⟩
        | waitST _ _ _ _ _ => rcases hBody with ⟨hLo, -, hHi, hd, heEq, he0, hwh, -⟩; exact ⟨hLo, hHi, hd, heEq, he0, hwh⟩
        | loadSlot _ _ _ _ _ _ => rcases hBody with ⟨-, -, hh0, hHi, hd, -⟩; exact ⟨hHi, hd, hh0⟩
        | storeOut _ _ _ _ => rcases hBody with ⟨-, -, hh0, hHi, -⟩; exact ⟨hHi, hh0⟩
        | storeWH _ _ _ => rcases hBody with ⟨-, -, hd0, hHi, -⟩; exact ⟨hHi, hd0⟩
      rcases hpc with hRd | ⟨hW, hG⟩
      · exact ⟨some ph, 1, Or.inl ⟨hRd, rfl⟩, hRet, hPass, hB⟩
      · exact ⟨some ph, 0, Or.inr ⟨hW, hG, rfl⟩, hRet, hPass, hB⟩
  choose oS rS hSA using hS
  choose oR rR hRA using hR
  exact ⟨genTotalWorkOf G oS rS oR rR, oS, rS, oR, rR, hSA, hRA, le_refl _⟩

private theorem genSenderAligned_frame {G : GeneralCombineParams} {c : Fin G.numChannels} {s d : Fin G.n}
    {u v : Config GenCombinePC} {oS : Option GenSenderPhase} {rS : Nat}
    (hA : GenSenderAligned G c s d u oS rS)
    (hpc : v.pc (extSenderAgent c.val s.val d.val) = u.pc (extSenderAgent c.val s.val d.val))
    (hTail : v.mem.cell (extChannelTail c.val s.val d.val) = u.mem.cell (extChannelTail c.val s.val d.val)) :
    GenSenderAligned G c s d v oS rS := by
  rcases hA with ⟨h1, h2⟩
  refine ⟨?_, ?_⟩
  · cases oS <;> simpa [hpc] using h1
  · cases oS with
    | none => dsimp only at h2 ⊢; rw [hTail]; exact h2
    | some ph => cases ph with | waitRoom _ => dsimp only at h2 ⊢; rw [hTail]; exact h2 | _ => exact h2

private theorem genRedAligned_frame {G : GeneralCombineParams} {cp wrp : Bool}
    {c : Fin G.numChannels} {s : Fin G.n} {w : Fin G.numRedWarps}
    {u v : Config GenCombinePC} {oR : Option GenRedPhase} {rR : Nat}
    (hA : GenRedAligned G cp wrp c s w u oR rR)
    (hpc : v.pc (extRedAgent c.val s.val w.val) = u.pc (extRedAgent c.val s.val w.val))
    (hWR : v.mem.cell (extWarpRetired c.val s.val w.val) = u.mem.cell (extWarpRetired c.val s.val w.val))
    (hWH : ∀ d' : Fin G.n, v.mem.cell (extWarpHead c.val s.val w.val d'.val) = u.mem.cell (extWarpHead c.val s.val w.val d'.val))
    (hST : ∀ d' : Fin G.n, readNatCell (u.mem.cell (extSharedTail c.val s.val d'.val)) ≤ readNatCell (v.mem.cell (extSharedTail c.val s.val d'.val))) :
    GenRedAligned G cp wrp c s w v oR rR := by
  rcases hA with ⟨h1, h2, h3, h4⟩
  refine ⟨?_, by rwa [hWR], fun d' t' hLo hHi hW hRt hP => le_trans (h3 d' t' hLo hHi hW hRt hP) (hST d'), ?_⟩
  · cases oR <;> simpa [hpc] using h1
  · cases oR with
    | none => trivial
    | some ph => cases ph with
      | waitST _ _ _ _ _ =>
        rcases h4 with ⟨hLo, hHi, hd, he1, he0, hwh⟩
        exact ⟨hLo, hHi, hd, he1, he0, fun d' => by rw [hWH d']; exact hwh d'⟩
      | _ => exact h4

private theorem genSum_update_lt_sender {G : GeneralCombineParams}
    {oS : Fin G.numChannels → Fin G.n → Fin G.n → Option GenSenderPhase}
    {rS : Fin G.numChannels → Fin G.n → Fin G.n → Nat}
    {oR : Fin G.numChannels → Fin G.n → Fin G.numRedWarps → Option GenRedPhase}
    {rR : Fin G.numChannels → Fin G.n → Fin G.numRedWarps → Nat}
    (c0 : Fin G.numChannels) (s0 d0 : Fin G.n) (oS' : Option GenSenderPhase) (rS' : Nat)
    (hlt : genSenderPhaseWork G c0 s0 d0 rS' oS' < genSenderPhaseWork G c0 s0 d0 (rS c0 s0 d0) (oS c0 s0 d0)) :
    genTotalWorkOf G
      (fun c s d => if c = c0 ∧ s = s0 ∧ d = d0 then oS' else oS c s d)
      (fun c s d => if c = c0 ∧ s = s0 ∧ d = d0 then rS' else rS c s d) oR rR <
    genTotalWorkOf G oS rS oR rR := by
  unfold genTotalWorkOf
  refine Nat.add_lt_add_right ?_ _
  refine Finset.sum_lt_sum (fun c _ => Finset.sum_le_sum fun s _ => Finset.sum_le_sum fun d _ => ?_)
    ⟨c0, Finset.mem_univ _, Finset.sum_lt_sum (fun s _ => Finset.sum_le_sum fun d _ => ?_)
      ⟨s0, Finset.mem_univ _, Finset.sum_lt_sum (fun d _ => ?_)
        ⟨d0, Finset.mem_univ _, by simpa using hlt⟩⟩⟩
  · by_cases h : c = c0 ∧ s = s0 ∧ d = d0
    · rcases h with ⟨rfl, rfl, rfl⟩; simp only [and_self, ↓reduceIte]; exact Nat.le_of_lt hlt
    · simp only [h, ↓reduceIte, le_refl]
  · by_cases h : s = s0 ∧ d = d0
    · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; exact Nat.le_of_lt hlt
    · simp [h]
  · by_cases h : d = d0
    · subst h; simp only [and_self, ↓reduceIte]; exact Nat.le_of_lt hlt
    · simp [h]

private theorem genSum_update_lt_red {G : GeneralCombineParams}
    {oS : Fin G.numChannels → Fin G.n → Fin G.n → Option GenSenderPhase}
    {rS : Fin G.numChannels → Fin G.n → Fin G.n → Nat}
    {oR : Fin G.numChannels → Fin G.n → Fin G.numRedWarps → Option GenRedPhase}
    {rR : Fin G.numChannels → Fin G.n → Fin G.numRedWarps → Nat}
    (c0 : Fin G.numChannels) (s0 : Fin G.n) (w0 : Fin G.numRedWarps) (oR' : Option GenRedPhase) (rR' : Nat)
    (hlt : genRedPhaseWork G c0 rR' oR' < genRedPhaseWork G c0 (rR c0 s0 w0) (oR c0 s0 w0)) :
    genTotalWorkOf G oS rS
      (fun c s w => if c = c0 ∧ s = s0 ∧ w = w0 then oR' else oR c s w)
      (fun c s w => if c = c0 ∧ s = s0 ∧ w = w0 then rR' else rR c s w) <
    genTotalWorkOf G oS rS oR rR := by
  unfold genTotalWorkOf
  refine Nat.add_lt_add_left ?_ _
  refine Finset.sum_lt_sum (fun c _ => Finset.sum_le_sum fun s _ => Finset.sum_le_sum fun w _ => ?_)
    ⟨c0, Finset.mem_univ _, Finset.sum_lt_sum (fun s _ => Finset.sum_le_sum fun w _ => ?_)
      ⟨s0, Finset.mem_univ _, Finset.sum_lt_sum (fun w _ => ?_)
        ⟨w0, Finset.mem_univ _, by simpa using hlt⟩⟩⟩
  · by_cases h : c = c0 ∧ s = s0 ∧ w = w0
    · rcases h with ⟨rfl, rfl, rfl⟩; simp only [and_self, ↓reduceIte]; exact Nat.le_of_lt hlt
    · simp only [h, ↓reduceIte, le_refl]
  · by_cases h : s = s0 ∧ w = w0
    · rcases h with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; exact Nat.le_of_lt hlt
    · simp [h]
  · by_cases h : w = w0
    · subst h; simp only [and_self, ↓reduceIte]; exact Nat.le_of_lt hlt
    · simp [h]

/-- Finish all remaining coordinators once all senders and reduction warps are `none`. -/
private theorem genFinishAllCoords {G : GeneralCombineParams}
    {back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)} {hr cp wrp : Bool}
    {σ₀ : DistState} (hRL : GenRowLayoutS4 G back σ₀) :
    ∀ (l : List (Fin G.numChannels × Fin G.n × Fin G.n)) (u : Config GenCombinePC),
      GenExecInv G back hr cp wrp σ₀ u →
      (∀ (c : Fin G.numChannels) (s : Fin G.n) (w : Fin G.numRedWarps),
        readNatCell (u.mem.cell (extWarpRetired c.val s.val w.val)) = 1) →
      (∀ (c : Fin G.numChannels) (s d : Fin G.n), u.pc (extSenderAgent c.val s.val d.val) = none) →
      (∀ (c : Fin G.numChannels) (s : Fin G.n) (w : Fin G.numRedWarps), u.pc (extRedAgent c.val s.val w.val) = none) →
      (∀ (c : Fin G.numChannels) (s d : Fin G.n), (c, s, d) ∉ l → u.pc (extCoordAgent c.val s.val d.val) = none) →
      ∃ sc f, Run (GenLW G hr cp wrp) u sc f ∧ Complete f := by
  intro l
  induction l with
  | nil =>
    intro u hInv _ hSNone hRNone hCNone
    refine ⟨[], u, .nil _, ⟨fun a => ?_, fun o ho => by rw [hInv.pending_nil] at ho; cases ho⟩⟩
    cases hs : generalCombineStart G a with
    | none => exact hInv.other_none a hs
    | some _ =>
      have hSome : (generalCombineStart G a).isSome = true := by rw [hs]; rfl
      rcases gen_start_isSome_cases G hSome with ⟨c, s, d, hEq⟩ | ⟨c, s, d, hEq⟩ | ⟨c, s, w, hEq⟩
      · rw [hEq]; exact hSNone c s d
      · rw [hEq]; exact hCNone c s d (by simp)
      · rw [hEq]; exact hRNone c s w
  | cons hd tl ih =>
    intro u hInv hAllRet hSNone hRNone hCNone
    rcases hd with ⟨c0, s0, d0⟩
    obtain ⟨sc1, v1, hR1, hI1, hF1, hNone1⟩ := genCoord_finish_when_allRetired hRL c0 s0 d0 hInv (hAllRet c0 s0)
    obtain ⟨sc2, f, hR2, hComp⟩ := ih v1 hI1
      (fun c s w => by rw [hF1.2.2.2.1]; exact hAllRet c s w)
      (fun c s d => (hF1.1 _ (extSenderAgent_ne_coord _ _ _ _ _ _)).trans (hSNone c s d))
      (fun c s w => (hF1.1 _ (extCoordAgent_ne_red _ _ _ _ _ _).symm).trans (hRNone c s w))
      (fun c s d hNot => by
        by_cases hEq : c = c0 ∧ s = s0 ∧ d = d0
        · rcases hEq with ⟨rfl, rfl, rfl⟩; exact hNone1
        · have hne : extCoordAgent c.val s.val d.val ≠ extCoordAgent c0.val s0.val d0.val := fun hA =>
            hEq (by obtain ⟨h1, h2, h3⟩ := extCoordAgent_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
          exact (hF1.1 _ hne).trans (hCNone c s d (fun hm => by
            simp only [List.mem_cons] at hm
            rcases hm with h1 | h2
            · exact hEq (by injection h1 with h1a h1b; injection h1b with h1c h1d; exact ⟨h1a, h1c, h1d⟩)
            · exact hNot h2)))
    exact ⟨sc1 ++ sc2, f, genRun_trans hR1 hR2, hComp⟩

private theorem genSenderNext_eq (G : GeneralCombineParams) (hr cp wrp : Bool)
    (c : Fin G.numChannels) (s d : Fin G.n) (ph : GenSenderPhase) (m : DistState) :
    ((GenLW G hr cp wrp).program (extSenderAgent c.val s.val d.val)).next (.sender ph) m =
      genSenderNext G c s d ph := by
  simp [GenLW, generalCombineS4LaunchWith, generalCombineProgram, extSenderAgent, extSendCta,
    c.isLt, s.isLt, d.isLt]

private theorem genRedNext_eq (G : GeneralCombineParams) (hr cp wrp : Bool)
    (c : Fin G.numChannels) (s : Fin G.n) (w : Fin G.numRedWarps) (ph : GenRedPhase) (m : DistState) :
    ((GenLW G hr cp wrp).program (extRedAgent c.val s.val w.val)).next (.red ph) m =
      genRedNext G cp wrp c s w ph := by
  have hDiv : (2 * c.val + 1) / 2 < G.numChannels := by rw [two_mul_add_one_div_two]; exact c.isLt
  have hFin : (⟨(2 * c.val + 1) / 2, hDiv⟩ : Fin G.numChannels) = c := fin_two_mul_add_one_div_two c
  simp [GenLW, generalCombineS4LaunchWith, generalCombineProgram, extRedAgent, extRecvCta,
    Nat.mul_add_mod_self_left, hDiv, hFin, s.isLt, w.isLt]

/-- One free step of sender `(c0, s0, d0)` strictly reduces `GenHasWork`. -/
private theorem genSender_step_dec {G : GeneralCombineParams}
    {back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)} {hr cp wrp : Bool}
    {σ₀ : DistState} (hRL : GenRowLayoutS4 G back σ₀)
    {u : Config GenCombinePC} {W : Nat}
    (hInv : GenExecInv G back hr cp wrp σ₀ u)
    {oS : Fin G.numChannels → Fin G.n → Fin G.n → Option GenSenderPhase}
    {rS : Fin G.numChannels → Fin G.n → Fin G.n → Nat}
    {oR : Fin G.numChannels → Fin G.n → Fin G.numRedWarps → Option GenRedPhase}
    {rR : Fin G.numChannels → Fin G.n → Fin G.numRedWarps → Nat}
    (hSA : ∀ c s d, GenSenderAligned G c s d u (oS c s d) (rS c s d))
    (hRA : ∀ c s w, GenRedAligned G cp wrp c s w u (oR c s w) (rR c s w))
    (hLe : genTotalWorkOf G oS rS oR rR ≤ W)
    (c0 : Fin G.numChannels) (s0 d0 : Fin G.n) (ph : GenSenderPhase)
    (hEqO : oS c0 s0 d0 = some ph)
    (hEnabled : rS c0 s0 d0 = 1 ∨
      match ph with
      | .waitRoom b => G.chChunkEnd c0 s0 d0 b - G.cap ≤ readNatCell (u.mem.cell (extChannelHead c0.val s0.val d0.val))
      | _ => True) :
    ∃ sc v, Run (GenLW G hr cp wrp) u sc v ∧ GenExecInv G back hr cp wrp σ₀ v ∧
      ∃ W' < W, GenHasWork G cp wrp v W' := by
  have hAlign := hSA c0 s0 d0
  rw [hEqO] at hAlign
  rcases hAlign with ⟨hPcAl, hBAl⟩
  have hFinish : ∀ (v : Config GenCombinePC) (oS' : Option GenSenderPhase) (rS' : Nat),
      Run (GenLW G hr cp wrp) u [.agent (extSenderAgent c0.val s0.val d0.val)] v →
      GenExecInv G back hr cp wrp σ₀ v →
      (∀ b, b ≠ extSenderAgent c0.val s0.val d0.val → v.pc b = u.pc b) →
      (∀ (c : Fin G.numChannels) (s d : Fin G.n), (c ≠ c0 ∨ s ≠ s0 ∨ d ≠ d0) → v.mem.cell (extChannelTail c.val s.val d.val) = u.mem.cell (extChannelTail c.val s.val d.val)) →
      (∀ (c : Fin G.numChannels) (s : Fin G.n) (w : Fin G.numRedWarps), v.mem.cell (extWarpRetired c.val s.val w.val) = u.mem.cell (extWarpRetired c.val s.val w.val)) →
      (∀ (c : Fin G.numChannels) (s : Fin G.n) (w : Fin G.numRedWarps) (d : Fin G.n), v.mem.cell (extWarpHead c.val s.val w.val d.val) = u.mem.cell (extWarpHead c.val s.val w.val d.val)) →
      (∀ (c : Fin G.numChannels) (s d : Fin G.n), v.mem.cell (extSharedTail c.val s.val d.val) = u.mem.cell (extSharedTail c.val s.val d.val)) →
      GenSenderAligned G c0 s0 d0 v oS' rS' →
      genSenderPhaseWork G c0 s0 d0 rS' oS' < genSenderPhaseWork G c0 s0 d0 (rS c0 s0 d0) (some ph) →
      ∃ sc v', Run (GenLW G hr cp wrp) u sc v' ∧ GenExecInv G back hr cp wrp σ₀ v' ∧
        ∃ W' < W, GenHasWork G cp wrp v' W' := by
    intro v oS' rS' hRun hI' hUpd hTailNe hWR hWH hST hAl' hLt
    have hTotLt := genSum_update_lt_sender (oS := oS) (rS := rS) (oR := oR) (rR := rR) c0 s0 d0 oS' rS'
      (by rwa [hEqO])
    refine ⟨_, v, hRun, hI', _, lt_of_lt_of_le hTotLt hLe,
      (fun c s d => if c = c0 ∧ s = s0 ∧ d = d0 then oS' else oS c s d),
      (fun c s d => if c = c0 ∧ s = s0 ∧ d = d0 then rS' else rS c s d), oR, rR, ?_, ?_, le_refl _⟩
    · intro c s d
      by_cases h : c = c0 ∧ s = s0 ∧ d = d0
      · rcases h with ⟨rfl, rfl, rfl⟩; simpa using hAl'
      · simp only [h, ↓reduceIte]
        have hne : extSenderAgent c.val s.val d.val ≠ extSenderAgent c0.val s0.val d0.val := fun hA =>
          h (by obtain ⟨h1, h2, h3⟩ := extSenderAgent_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
        have hOr : c ≠ c0 ∨ s ≠ s0 ∨ d ≠ d0 := by
          by_cases hc : c = c0
          · by_cases hs : s = s0
            · exact Or.inr (Or.inr fun hd => h ⟨hc, hs, hd⟩)
            · exact Or.inr (Or.inl hs)
          · exact Or.inl hc
        exact genSenderAligned_frame (hSA c s d) (hUpd _ hne) (hTailNe c s d hOr)
    · intro c s w
      exact genRedAligned_frame (hRA c s w) (hUpd _ (extSenderAgent_ne_red _ _ _ _ _ _).symm)
        (hWR c s w) (fun d' => hWH c s w d') (fun d' => by rw [hST c s d'])
  rcases hPcAl with ⟨hRd, hR1⟩ | ⟨hW, hG, hR0⟩
  · obtain ⟨hRun1, hI1⟩ := genStep_segment hRL hInv hRd
    cases ph with
    | waitRoom b =>
      by_cases hlt : b * G.chunk < G.chCount c0 s0 d0
      · exact hFinish _ (some (.waitRoom b)) 0 hRun1 hI1 (fun _ hb => Function.update_of_ne hb _ _)
          (fun _ _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ => rfl)
          ⟨Or.inr ⟨by dsimp only; rw [Function.update_self, genSenderNext_eq], hlt, rfl⟩, hBAl⟩
          (by simp [genSenderPhaseWork, hlt, hR1])
      · exact hFinish _ none 0 hRun1 hI1 (fun _ hb => Function.update_of_ne hb _ _)
          (fun _ _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ => rfl)
          ⟨⟨by dsimp only; rw [Function.update_self, genSenderNext_eq]; simp [genSenderNext, hlt, Next.cursor], rfl⟩,
            by dsimp at hBAl ⊢; omega⟩
          (by simp [genSenderPhaseWork, hlt])
    | loadSrc b k0 h0 =>
      exact hFinish _ (some (.loadSrc b k0 h0)) 0 hRun1 hI1 (fun _ hb => Function.update_of_ne hb _ _)
        (fun _ _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ => rfl)
        ⟨Or.inr ⟨by dsimp only; rw [Function.update_self, genSenderNext_eq], trivial, rfl⟩, hBAl⟩
        (by simp [genSenderPhaseWork, hR1])
    | storeSlot b k0 h0 val =>
      exact hFinish _ (some (.storeSlot b k0 h0 val)) 0 hRun1 hI1 (fun _ hb => Function.update_of_ne hb _ _)
        (fun _ _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ => rfl)
        ⟨Or.inr ⟨by dsimp only; rw [Function.update_self, genSenderNext_eq], trivial, rfl⟩, hBAl⟩
        (by simp [genSenderPhaseWork, hR1])
    | pubTail b =>
      exact hFinish _ (some (.pubTail b)) 0 hRun1 hI1 (fun _ hb => Function.update_of_ne hb _ _)
        (fun _ _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ => rfl)
        ⟨Or.inr ⟨by dsimp only; rw [Function.update_self, genSenderNext_eq], trivial, rfl⟩, trivial⟩
        (by simp [genSenderPhaseWork, hR1])
  · have hEn := hEnabled.resolve_left (by omega)
    cases ph with
    | waitRoom b =>
      simp only [genSenderWaitingGuard] at hG
      simp only [genSenderNext, hG, ↓reduceIte, Next.cursor] at hW
      obtain ⟨mHead, hmHead⟩ := hInv.mem_head c0 s0 d0
      rw [hmHead, readNatCell_of_nat] at hEn
      obtain ⟨hRun1, hI1⟩ := genStep_fire_wait hRL hInv hW (accessible_global_symm _ _ _ _) hmHead hEn
      have hk0Lt : b * G.chunk < G.chChunkEnd c0 s0 d0 b := by
        dsimp [GeneralCombineParams.chChunkEnd]
        have : b * G.chunk < (b + 1) * G.chunk := by rw [Nat.add_mul, Nat.one_mul]; have := G.hChunk; omega
        exact lt_min this hG
      refine hFinish _ (some (.loadSrc b (b * G.chunk) 0)) 1 hRun1 hI1 (fun _ hb => Function.update_of_ne hb _ _)
        (fun _ _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ => rfl)
        ⟨Or.inl ⟨by dsimp only; rw [Function.update_self], rfl⟩, hk0Lt, G.hHidden⟩ ?_
      simp only [genSenderPhaseWork, hG, ↓reduceIte, hR0]
      have h1 : G.chCount c0 s0 d0 - b * G.chunk = (G.chCount c0 s0 d0 - 1 - b * G.chunk) + 1 := by omega
      have h2 : (G.hidden - 1) * 4 ≤ 4 * G.hidden := by omega
      rw [h1, Nat.add_mul, Nat.one_mul]; omega
    | loadSrc b k0 h0 =>
      simp only [genSenderNext, Next.cursor] at hW
      obtain ⟨hRun1, hI1⟩ := genStep_fire_load hRL hInv hW (accessible_global_symm _ _ _ _)
      exact hFinish _ (some (.storeSlot b k0 h0 _)) 1 hRun1 hI1 (fun _ hb => Function.update_of_ne hb _ _)
        (fun _ _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ => rfl)
        ⟨Or.inl ⟨by dsimp only; rw [Function.update_self], rfl⟩, hBAl⟩
        (by simp [genSenderPhaseWork, hR0])
    | storeSlot b k0 h0 val =>
      rcases hBAl with ⟨hk0Hi, hh0⟩
      simp only [genSenderNext, Next.cursor] at hW
      obtain ⟨hRun1, hI1⟩ := genStep_fire_store hRL hInv hW (accessible_global_symm _ _ _ _)
      have hNeT : ∀ (c : Fin G.numChannels) (s d : Fin G.n), (c ≠ c0 ∨ s ≠ s0 ∨ d ≠ d0) →
          (u.mem.putCell (extChannelSlot G.cap G.hidden c0.val s0.val d0.val (k0 % G.cap) h0) (MemCell.real val)).cell
            (extChannelTail c.val s.val d.val) = u.mem.cell (extChannelTail c.val s.val d.val) :=
        fun _ _ _ _ => putCell_ne_region u.mem _ (by simp [extChannelTail, extChannelSlot])
      have hNeWR : ∀ (c : Fin G.numChannels) (s : Fin G.n) (w : Fin G.numRedWarps),
          (u.mem.putCell (extChannelSlot G.cap G.hidden c0.val s0.val d0.val (k0 % G.cap) h0) (MemCell.real val)).cell
            (extWarpRetired c.val s.val w.val) = u.mem.cell (extWarpRetired c.val s.val w.val) :=
        fun _ _ _ => putCell_ne_region u.mem _ (by simp [extWarpRetired, extChannelSlot])
      have hNeWH : ∀ (c : Fin G.numChannels) (s : Fin G.n) (w : Fin G.numRedWarps) (d : Fin G.n),
          (u.mem.putCell (extChannelSlot G.cap G.hidden c0.val s0.val d0.val (k0 % G.cap) h0) (MemCell.real val)).cell
            (extWarpHead c.val s.val w.val d.val) = u.mem.cell (extWarpHead c.val s.val w.val d.val) :=
        fun _ _ _ _ => putCell_ne_region u.mem _ (by simp [extWarpHead, extChannelSlot])
      have hNeST : ∀ (c : Fin G.numChannels) (s d : Fin G.n),
          (u.mem.putCell (extChannelSlot G.cap G.hidden c0.val s0.val d0.val (k0 % G.cap) h0) (MemCell.real val)).cell
            (extSharedTail c.val s.val d.val) = u.mem.cell (extSharedTail c.val s.val d.val) :=
        fun _ _ _ => putCell_ne_region u.mem _ (by simp [extSharedTail, extChannelSlot])
      by_cases hh1 : h0 + 1 < G.hidden
      · refine hFinish _ (some (.loadSrc b k0 (h0 + 1))) 1 hRun1 hI1 (fun _ hb => Function.update_of_ne hb _ _)
          hNeT hNeWR hNeWH hNeST
          ⟨Or.inl ⟨by dsimp only; rw [Function.update_self]; simp [hh1], rfl⟩, hk0Hi, hh1⟩ ?_
        simp only [genSenderPhaseWork, hR0]; omega
      · by_cases hk1 : k0 + 1 < G.chChunkEnd c0 s0 d0 b
        · refine hFinish _ (some (.loadSrc b (k0 + 1) 0)) 1 hRun1 hI1 (fun _ hb => Function.update_of_ne hb _ _)
            hNeT hNeWR hNeWH hNeST
            ⟨Or.inl ⟨by dsimp only; rw [Function.update_self]; simp [hh1, hk1], rfl⟩, hk1, G.hHidden⟩ ?_
          simp only [genSenderPhaseWork, hR0]
          have hCnt : k0 + 1 < G.chCount c0 s0 d0 := lt_of_lt_of_le hk1 (G.chChunkEnd_le_count c0 s0 d0 b)
          have h1 : G.chCount c0 s0 d0 - 1 - k0 = (G.chCount c0 s0 d0 - 1 - (k0 + 1)) + 1 := by omega
          rw [h1, Nat.add_mul, Nat.one_mul]; omega
        · refine hFinish _ (some (.pubTail b)) 1 hRun1 hI1 (fun _ hb => Function.update_of_ne hb _ _)
            hNeT hNeWR hNeWH hNeST
            ⟨Or.inl ⟨by dsimp only; rw [Function.update_self]; simp [hh1, hk1], rfl⟩, trivial⟩ ?_
          simp only [genSenderPhaseWork, hR0]
          have hEqK : k0 + 1 = G.chChunkEnd c0 s0 d0 b := by omega
          have hSub : G.chCount c0 s0 d0 - 1 - k0 = G.chCount c0 s0 d0 - G.chChunkEnd c0 s0 d0 b := by omega
          rw [hSub]; omega
    | pubTail b =>
      simp only [genSenderNext, Next.cursor] at hW
      obtain ⟨hRun1, hI1⟩ := genStep_fire_store hRL hInv hW (accessible_global_symm _ _ _ _)
      refine hFinish _ (some (.waitRoom (b + 1))) 1 hRun1 hI1 (fun _ hb => Function.update_of_ne hb _ _)
        (fun c s d hOr => by
          have hne : extChannelTail c.val s.val d.val ≠ extChannelTail c0.val s0.val d0.val := fun hA => by
            obtain ⟨h1, h2, h3⟩ := extChannelTail_inj hA
            rcases hOr with h | h | h
            · exact h (Fin.ext h1)
            · exact h (Fin.ext h2)
            · exact h (Fin.ext h3)
          exact DistState.cell_putCell_ne _ hne _)
        (fun _ _ _ => putCell_ne_region u.mem _ (by simp [extWarpRetired, extChannelTail]))
        (fun _ _ _ _ => putCell_ne_region u.mem _ (by simp [extWarpHead, extChannelTail]))
        (fun _ _ _ => putCell_ne_region u.mem _ (by simp [extSharedTail, extChannelTail]))
        ⟨Or.inl ⟨by dsimp only; rw [Function.update_self], rfl⟩,
          by dsimp only; rw [DistState.cell_putCell, readNatCell_of_nat]; rfl⟩ ?_
      simp only [genSenderPhaseWork, hR0]
      by_cases hlt : (b + 1) * G.chunk < G.chCount c0 s0 d0
      · simp only [hlt, ↓reduceIte]
        have hEq : G.chChunkEnd c0 s0 d0 b = (b + 1) * G.chunk := Nat.min_eq_left (Nat.le_of_lt hlt)
        rw [hEq]; omega
      · simp only [hlt, ↓reduceIte]; omega

/-- One free step of reduction warp `(c0, s0, w0)` strictly reduces `GenHasWork`. -/
private theorem genRed_step_dec {G : GeneralCombineParams}
    {back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)} {hr cp wrp : Bool}
    {σ₀ : DistState} (hRL : GenRowLayoutS4 G back σ₀)
    {u : Config GenCombinePC} {W : Nat}
    (hInv : GenExecInv G back hr cp wrp σ₀ u)
    {oS : Fin G.numChannels → Fin G.n → Fin G.n → Option GenSenderPhase}
    {rS : Fin G.numChannels → Fin G.n → Fin G.n → Nat}
    {oR : Fin G.numChannels → Fin G.n → Fin G.numRedWarps → Option GenRedPhase}
    {rR : Fin G.numChannels → Fin G.n → Fin G.numRedWarps → Nat}
    (hSA : ∀ c s d, GenSenderAligned G c s d u (oS c s d) (rS c s d))
    (hRA : ∀ c s w, GenRedAligned G cp wrp c s w u (oR c s w) (rR c s w))
    (hLe : genTotalWorkOf G oS rS oR rR ≤ W)
    (c0 : Fin G.numChannels) (s0 : Fin G.n) (w0 : Fin G.numRedWarps) (ph : GenRedPhase)
    (hEqO : oR c0 s0 w0 = some ph)
    (hEnabled : rR c0 s0 w0 = 1 ∨
      match ph with
      | .waitST _ d0 _ _ e => e.toNat + 1 ≤ readNatCell (u.mem.cell (extSharedTail c0.val s0.val d0))
      | _ => True) :
    ∃ sc v, Run (GenLW G hr cp wrp) u sc v ∧ GenExecInv G back hr cp wrp σ₀ v ∧
      ∃ W' < W, GenHasWork G cp wrp v W' := by
  have hAlign := hRA c0 s0 w0
  rw [hEqO] at hAlign
  rcases hAlign with ⟨hPcAl, hRetAl, hPassAl, hBAl⟩
  have hFinish : ∀ (v : Config GenCombinePC) (oR' : Option GenRedPhase) (rR' : Nat),
      Run (GenLW G hr cp wrp) u [.agent (extRedAgent c0.val s0.val w0.val)] v →
      GenExecInv G back hr cp wrp σ₀ v →
      (∀ b, b ≠ extRedAgent c0.val s0.val w0.val → v.pc b = u.pc b) →
      (∀ (c : Fin G.numChannels) (s d : Fin G.n), v.mem.cell (extChannelTail c.val s.val d.val) = u.mem.cell (extChannelTail c.val s.val d.val)) →
      (∀ (c : Fin G.numChannels) (s : Fin G.n) (w : Fin G.numRedWarps), (c ≠ c0 ∨ s ≠ s0 ∨ w ≠ w0) → v.mem.cell (extWarpRetired c.val s.val w.val) = u.mem.cell (extWarpRetired c.val s.val w.val)) →
      (∀ (c : Fin G.numChannels) (s : Fin G.n) (w : Fin G.numRedWarps) (d : Fin G.n), (c ≠ c0 ∨ s ≠ s0 ∨ w ≠ w0) → v.mem.cell (extWarpHead c.val s.val w.val d.val) = u.mem.cell (extWarpHead c.val s.val w.val d.val)) →
      (∀ (c : Fin G.numChannels) (s d : Fin G.n), v.mem.cell (extSharedTail c.val s.val d.val) = u.mem.cell (extSharedTail c.val s.val d.val)) →
      GenRedAligned G cp wrp c0 s0 w0 v oR' rR' →
      genRedPhaseWork G c0 rR' oR' < genRedPhaseWork G c0 (rR c0 s0 w0) (some ph) →
      ∃ sc v', Run (GenLW G hr cp wrp) u sc v' ∧ GenExecInv G back hr cp wrp σ₀ v' ∧
        ∃ W' < W, GenHasWork G cp wrp v' W' := by
    intro v oR' rR' hRun hI' hUpd hTail hWRNe hWHNe hST hAl' hLt
    have hTotLt := genSum_update_lt_red (oS := oS) (rS := rS) (oR := oR) (rR := rR) c0 s0 w0 oR' rR'
      (by rwa [hEqO])
    refine ⟨_, v, hRun, hI', _, lt_of_lt_of_le hTotLt hLe,
      oS, rS,
      (fun c s w => if c = c0 ∧ s = s0 ∧ w = w0 then oR' else oR c s w),
      (fun c s w => if c = c0 ∧ s = s0 ∧ w = w0 then rR' else rR c s w), ?_, ?_, le_refl _⟩
    · intro c s d
      exact genSenderAligned_frame (hSA c s d) (hUpd _ (extSenderAgent_ne_red _ _ _ _ _ _)) (hTail c s d)
    · intro c s w
      by_cases h : c = c0 ∧ s = s0 ∧ w = w0
      · rcases h with ⟨rfl, rfl, rfl⟩; simpa using hAl'
      · simp only [h, ↓reduceIte]
        have hne : extRedAgent c.val s.val w.val ≠ extRedAgent c0.val s0.val w0.val := fun hA =>
          h (by obtain ⟨h1, h2, h3⟩ := extRedAgent_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
        have hOr : c ≠ c0 ∨ s ≠ s0 ∨ w ≠ w0 := by
          by_cases hc : c = c0
          · by_cases hs : s = s0
            · exact Or.inr (Or.inr fun hw => h ⟨hc, hs, hw⟩)
            · exact Or.inr (Or.inl hs)
          · exact Or.inl hc
        exact genRedAligned_frame (hRA c s w) (hUpd _ hne) (hWRNe c s w hOr)
          (fun d' => hWHNe c s w d' hOr) (fun d' => by rw [hST c s d'])
  -- Helper: extract `GenRedAligned` for `(c0, s0, w0)` directly from `hI'.red c0 s0 w0` when `v.pc` is `ready (.red ph')`!
  have hAlFromReady : ∀ (v : Config GenCombinePC) (ph' : GenRedPhase),
      GenExecInv G back hr cp wrp σ₀ v →
      v.pc (extRedAgent c0.val s0.val w0.val) = some (.ready (.red ph')) →
      GenRedAligned G cp wrp c0 s0 w0 v (some ph') 1 := by
    intro v ph' hI' hpc'
    rcases hI'.red c0 s0 w0 with ⟨oR', hpcR', hRet', -, hPass', hBody'⟩
    have hoEq : oR' = some ph' := by
      cases oR' with
      | none => rw [hpc'] at hpcR'; cases hpcR'
      | some ph'' =>
        rcases hpcR' with hRd' | ⟨hW', hG'⟩
        · rw [hpc'] at hRd'; injection hRd' with e1; injection e1 with e2; injection e2 with e3; rw [e3]
        · rw [hpc'] at hW'; cases ph'' with
          | loadSH _ _ _ _ => simp [genRedWaitingGuard] at hG'; simp [genRedNext, hG', Next.cursor] at hW'
          | done => cases hG'
          | _ => simp [genRedNext, Next.cursor] at hW'
    subst hoEq
    refine ⟨Or.inl ⟨hpc', rfl⟩, hRet', hPass', ?_⟩
    cases ph' with
    | done | retire => trivial
    | loadSH _ _ _ _ => rcases hBody' with ⟨-, -, hd, hHi, -⟩; exact ⟨hHi, hd⟩
    | waitST _ _ _ _ _ => rcases hBody' with ⟨hLo, -, hHi, hd, heEq, he0, hwh, -⟩; exact ⟨hLo, hHi, hd, heEq, he0, hwh⟩
    | loadSlot _ _ _ _ _ _ => rcases hBody' with ⟨-, -, hh0, hHi, hd, -⟩; exact ⟨hHi, hd, hh0⟩
    | storeOut _ _ _ _ => rcases hBody' with ⟨-, -, hh0, hHi, -⟩; exact ⟨hHi, hh0⟩
    | storeWH _ _ _ => rcases hBody' with ⟨-, -, hd0, hHi, -⟩; exact ⟨hHi, hd0⟩
  rcases hPcAl with ⟨hRd, hR1⟩ | ⟨hW, hG, hR0⟩
  · obtain ⟨hRun1, hI1⟩ := genStep_segment hRL hInv hRd
    cases ph with
    | done =>
      exact hFinish _ none 0 hRun1 hI1 (fun _ hb => Function.update_of_ne hb _ _)
        (fun _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ _ => rfl) (fun _ _ _ => rfl)
        ⟨⟨by dsimp only; rw [Function.update_self, genRedNext_eq]; rfl, rfl⟩, hRetAl, hPassAl, trivial⟩
        (by simp [genRedPhaseWork])
    | retire =>
      exact hFinish _ (some .retire) 0 hRun1 hI1 (fun _ hb => Function.update_of_ne hb _ _)
        (fun _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ _ => rfl) (fun _ _ _ => rfl)
        ⟨Or.inr ⟨by dsimp only; rw [Function.update_self, genRedNext_eq], trivial, rfl⟩, hRetAl, hPassAl, trivial⟩
        (by simp [genRedPhaseWork, hR1])
    | loadSH t0 d0 acc sh =>
      exact hFinish _ (some (.loadSH t0 d0 acc sh)) 0 hRun1 hI1 (fun _ hb => Function.update_of_ne hb _ _)
        (fun _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ _ => rfl) (fun _ _ _ => rfl)
        ⟨Or.inr ⟨by dsimp only; rw [Function.update_self, genRedNext_eq], hBAl, rfl⟩, hRetAl, hPassAl, hBAl⟩
        (by simp [genRedPhaseWork, hR1])
    | waitST t0 d0 acc sh e =>
      exact hFinish _ (some (.waitST t0 d0 acc sh e)) 0 hRun1 hI1 (fun _ hb => Function.update_of_ne hb _ _)
        (fun _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ _ => rfl) (fun _ _ _ => rfl)
        ⟨Or.inr ⟨by dsimp only; rw [Function.update_self, genRedNext_eq], trivial, rfl⟩, hRetAl, hPassAl, hBAl⟩
        (by simp [genRedPhaseWork, hR1])
    | loadSlot t0 d0 h0 acc sh e =>
      exact hFinish _ (some (.loadSlot t0 d0 h0 acc sh e)) 0 hRun1 hI1 (fun _ hb => Function.update_of_ne hb _ _)
        (fun _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ _ => rfl) (fun _ _ _ => rfl)
        ⟨Or.inr ⟨by dsimp only; rw [Function.update_self, genRedNext_eq], trivial, rfl⟩, hRetAl, hPassAl, hBAl⟩
        (by simp [genRedPhaseWork, hR1])
    | storeOut t0 h0 acc sh =>
      exact hFinish _ (some (.storeOut t0 h0 acc sh)) 0 hRun1 hI1 (fun _ hb => Function.update_of_ne hb _ _)
        (fun _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ _ => rfl) (fun _ _ _ => rfl)
        ⟨Or.inr ⟨by dsimp only; rw [Function.update_self, genRedNext_eq], trivial, rfl⟩, hRetAl, hPassAl, hBAl⟩
        (by simp [genRedPhaseWork, hR1])
    | storeWH t0 d0 sh =>
      exact hFinish _ (some (.storeWH t0 d0 sh)) 0 hRun1 hI1 (fun _ hb => Function.update_of_ne hb _ _)
        (fun _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ _ => rfl) (fun _ _ _ => rfl)
        ⟨Or.inr ⟨by dsimp only; rw [Function.update_self, genRedNext_eq], trivial, rfl⟩, hRetAl, hPassAl, hBAl⟩
        (by simp [genRedPhaseWork, hR1])
  · have hEn := hEnabled.resolve_left (by omega)
    cases ph with
    | done => cases hG
    | retire =>
      simp only [genRedNext, Next.cursor] at hW
      obtain ⟨hRun1, hI1⟩ := genStep_fire_store hRL hInv hW
        (accessible_shared_same_cta rfl _ _)
      exact hFinish _ (some .done) 1 hRun1 hI1 (fun _ hb => Function.update_of_ne hb _ _)
        (fun _ _ _ => putCell_ne_region u.mem _ (by simp [extChannelTail, extWarpRetired]))
        (fun c s w hOr => by
          have hne : extWarpRetired c.val s.val w.val ≠ extWarpRetired c0.val s0.val w0.val := fun hA => by
            obtain ⟨h1, h2, h3⟩ := extWarpRetired_inj hA
            rcases hOr with h | h | h
            · exact h (Fin.ext h1)
            · exact h (Fin.ext h2)
            · exact h (Fin.ext h3)
          exact DistState.cell_putCell_ne _ hne _)
        (fun _ _ _ _ _ => putCell_ne_region u.mem _ (by simp [extWarpHead, extWarpRetired]))
        (fun _ _ _ => putCell_ne_region u.mem _ (by simp [extSharedTail, extWarpRetired]))
        (hAlFromReady _ .done hI1 (by dsimp only; rw [Function.update_self]))
        (by simp [genRedPhaseWork, hR0])
    | loadSH t0 d0 acc sh =>
      simp only [genRedWaitingGuard] at hG
      simp only [genRedNext, hG, Next.cursor] at hW
      obtain ⟨hRun1, hI1⟩ := genStep_fire_load hRL hInv hW (accessible_global_symm _ _ _ _)
      let eVal := readIntCellOpt (some (u.mem.cell (extSendHeadAddr G.n s0.val t0 d0)))
      let sh' := Function.update sh d0 eVal
      by_cases he0 : 0 ≤ eVal
      · exact hFinish _ (some (.waitST t0 d0 acc sh' eVal)) 1 hRun1 hI1 (fun _ hb => Function.update_of_ne hb _ _)
          (fun _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ _ => rfl) (fun _ _ _ => rfl)
          (hAlFromReady _ _ hI1 (by dsimp only; rw [Function.update_self]; simp [eVal, sh', he0]))
          (by simp [genRedPhaseWork, hR0])
      · by_cases hd1 : d0 + 1 < G.n
        · refine hFinish _ (some (.loadSH t0 (d0 + 1) acc sh')) 1 hRun1 hI1 (fun _ hb => Function.update_of_ne hb _ _)
            (fun _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ _ => rfl) (fun _ _ _ => rfl)
            (hAlFromReady _ _ hI1 (by dsimp only; rw [Function.update_self]; simp [eVal, sh', he0, genRedAdvancePeer, hd1])) ?_
          simp only [genRedPhaseWork, hR0]
          have h1 : G.n - 1 - d0 = (G.n - 1 - (d0 + 1)) + 1 := by omega
          rw [h1, Nat.add_mul, Nat.one_mul]; omega
        · refine hFinish _ (some (.storeOut t0 0 acc sh')) 1 hRun1 hI1 (fun _ hb => Function.update_of_ne hb _ _)
            (fun _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ _ => rfl) (fun _ _ _ => rfl)
            (hAlFromReady _ _ hI1 (by dsimp only; rw [Function.update_self]; simp [eVal, sh', he0, genRedAdvancePeer, hd1])) ?_
          simp only [genRedPhaseWork, hR0]; omega
    | waitST t0 d0 acc sh e =>
      rcases hBAl with ⟨-, hHi0, hd0, -⟩
      simp only [genRedNext, Next.cursor] at hW
      obtain ⟨stVal, hSTCell⟩ := hInv.mem_st c0 s0 ⟨d0, hd0⟩
      dsimp only at hEn
      rw [hSTCell, readNatCell_of_nat] at hEn
      obtain ⟨hRun1, hI1⟩ := genStep_fire_wait hRL hInv hW
        (accessible_shared_same_cta rfl _ _) hSTCell hEn
      refine hFinish _ (some (.loadSlot t0 d0 0 acc sh e)) 1 hRun1 hI1 (fun _ hb => Function.update_of_ne hb _ _)
        (fun _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ _ => rfl) (fun _ _ _ => rfl)
        (hAlFromReady _ _ hI1 (by dsimp only; rw [Function.update_self])) ?_
      simp only [genRedPhaseWork, hR0]; omega
    | loadSlot t0 d0 h0 acc sh e =>
      rcases hBAl with ⟨-, hd0, hh0⟩
      simp only [genRedNext, Next.cursor] at hW
      obtain ⟨hRun1, hI1⟩ := genStep_fire_load hRL hInv hW (accessible_global_symm _ _ _ _)
      let acc' := Function.update acc h0 (acc h0 + readRealCellOpt ([some (u.mem.cell (extChannelSlot G.cap G.hidden c0.val s0.val d0 (e.toNat % G.cap) h0))]).head?.join)
      by_cases hh1 : h0 + 1 < G.hidden
      · refine hFinish _ (some (.loadSlot t0 d0 (h0 + 1) acc' sh e)) 1 hRun1 hI1 (fun _ hb => Function.update_of_ne hb _ _)
          (fun _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ _ => rfl) (fun _ _ _ => rfl)
          (hAlFromReady _ _ hI1 (by dsimp only; rw [Function.update_self]; simp [acc', hh1])) ?_
        simp only [genRedPhaseWork, hR0]; omega
      · by_cases hd1 : d0 + 1 < G.n
        · refine hFinish _ (some (.loadSH t0 (d0 + 1) acc' sh)) 1 hRun1 hI1 (fun _ hb => Function.update_of_ne hb _ _)
            (fun _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ _ => rfl) (fun _ _ _ => rfl)
            (hAlFromReady _ _ hI1 (by dsimp only; rw [Function.update_self]; simp [acc', hh1, genRedAdvancePeer, hd1])) ?_
          simp only [genRedPhaseWork, hR0]
          have h1 : G.n - 1 - d0 = (G.n - 1 - (d0 + 1)) + 1 := by omega
          rw [h1, Nat.add_mul, Nat.one_mul]; omega
        · refine hFinish _ (some (.storeOut t0 0 acc' sh)) 1 hRun1 hI1 (fun _ hb => Function.update_of_ne hb _ _)
            (fun _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ _ => rfl) (fun _ _ _ => rfl)
            (hAlFromReady _ _ hI1 (by dsimp only; rw [Function.update_self]; simp [acc', hh1, genRedAdvancePeer, hd1])) ?_
          simp only [genRedPhaseWork, hR0]; omega
    | storeOut t0 h0 acc sh =>
      rcases hBAl with ⟨-, hh0⟩
      simp only [genRedNext, Next.cursor] at hW
      obtain ⟨hRun1, hI1⟩ := genStep_fire_store hRL hInv hW (accessible_global_symm _ _ _ _)
      have hNeT : ∀ (c : Fin G.numChannels) (s d : Fin G.n), (u.mem.putCell (extRecvOut G.hidden s0.val t0 h0) (MemCell.real (acc h0))).cell (extChannelTail c.val s.val d.val) = u.mem.cell (extChannelTail c.val s.val d.val) :=
        fun _ _ _ => putCell_ne_region u.mem _ (by simp [extChannelTail, extRecvOut])
      have hNeWR : ∀ (c : Fin G.numChannels) (s : Fin G.n) (w : Fin G.numRedWarps), (c ≠ c0 ∨ s ≠ s0 ∨ w ≠ w0) → (u.mem.putCell (extRecvOut G.hidden s0.val t0 h0) (MemCell.real (acc h0))).cell (extWarpRetired c.val s.val w.val) = u.mem.cell (extWarpRetired c.val s.val w.val) :=
        fun _ _ _ _ => putCell_ne_region u.mem _ (by simp [extWarpRetired, extRecvOut])
      have hNeWH : ∀ (c : Fin G.numChannels) (s : Fin G.n) (w : Fin G.numRedWarps) (d : Fin G.n), (c ≠ c0 ∨ s ≠ s0 ∨ w ≠ w0) → (u.mem.putCell (extRecvOut G.hidden s0.val t0 h0) (MemCell.real (acc h0))).cell (extWarpHead c.val s.val w.val d.val) = u.mem.cell (extWarpHead c.val s.val w.val d.val) :=
        fun _ _ _ _ _ => putCell_ne_region u.mem _ (by simp [extWarpHead, extRecvOut])
      have hNeST : ∀ (c : Fin G.numChannels) (s d : Fin G.n), (u.mem.putCell (extRecvOut G.hidden s0.val t0 h0) (MemCell.real (acc h0))).cell (extSharedTail c.val s.val d.val) = u.mem.cell (extSharedTail c.val s.val d.val) :=
        fun _ _ _ => putCell_ne_region u.mem _ (by simp [extSharedTail, extRecvOut])
      by_cases hh1 : h0 + 1 < G.hidden
      · refine hFinish _ (some (.storeOut t0 (h0 + 1) acc sh)) 1 hRun1 hI1 (fun _ hb => Function.update_of_ne hb _ _)
          hNeT hNeWR hNeWH hNeST
          (hAlFromReady _ _ hI1 (by dsimp only; rw [Function.update_self]; simp [hh1])) ?_
        simp only [genRedPhaseWork, hR0]; omega
      · refine hFinish _ (some (.storeWH t0 0 sh)) 1 hRun1 hI1 (fun _ hb => Function.update_of_ne hb _ _)
          hNeT hNeWR hNeWH hNeST
          (hAlFromReady _ _ hI1 (by dsimp only; rw [Function.update_self]; simp [hh1])) ?_
        simp only [genRedPhaseWork, hR0]; omega
    | storeWH t0 d0 sh =>
      rcases hBAl with ⟨hHi0, hd0⟩
      simp only [genRedNext, Next.cursor] at hW
      obtain ⟨hRun1, hI1⟩ := genStep_fire_store hRL hInv hW
        (accessible_shared_same_cta rfl _ _)
      have hNeT : ∀ (c : Fin G.numChannels) (s d : Fin G.n), (u.mem.putCell (extWarpHead c0.val s0.val w0.val d0) (.of .nat (nextHead (sh d0)))).cell (extChannelTail c.val s.val d.val) = u.mem.cell (extChannelTail c.val s.val d.val) :=
        fun _ _ _ => putCell_ne_region u.mem _ (by simp [extChannelTail, extWarpHead])
      have hNeWR : ∀ (c : Fin G.numChannels) (s : Fin G.n) (w : Fin G.numRedWarps), (c ≠ c0 ∨ s ≠ s0 ∨ w ≠ w0) → (u.mem.putCell (extWarpHead c0.val s0.val w0.val d0) (.of .nat (nextHead (sh d0)))).cell (extWarpRetired c.val s.val w.val) = u.mem.cell (extWarpRetired c.val s.val w.val) :=
        fun _ _ _ _ => putCell_ne_region u.mem _ (by simp [extWarpRetired, extWarpHead])
      have hNeWH : ∀ (c : Fin G.numChannels) (s : Fin G.n) (w : Fin G.numRedWarps) (d : Fin G.n), (c ≠ c0 ∨ s ≠ s0 ∨ w ≠ w0) → (u.mem.putCell (extWarpHead c0.val s0.val w0.val d0) (.of .nat (nextHead (sh d0)))).cell (extWarpHead c.val s.val w.val d.val) = u.mem.cell (extWarpHead c.val s.val w.val d.val) :=
        fun c s w d hOr => by
          have hne : extWarpHead c.val s.val w.val d.val ≠ extWarpHead c0.val s0.val w0.val d0 := fun hA => by
            obtain ⟨h1, h2, h3, -⟩ := extWarpHead_inj hA
            rcases hOr with h | h | h
            · exact h (Fin.ext h1)
            · exact h (Fin.ext h2)
            · exact h (Fin.ext h3)
          exact DistState.cell_putCell_ne _ hne _
      have hNeST : ∀ (c : Fin G.numChannels) (s d : Fin G.n), (u.mem.putCell (extWarpHead c0.val s0.val w0.val d0) (.of .nat (nextHead (sh d0)))).cell (extSharedTail c.val s.val d.val) = u.mem.cell (extSharedTail c.val s.val d.val) :=
        fun _ _ _ => putCell_ne_region u.mem _ (by simp [extSharedTail, extWarpHead])
      by_cases hd1 : d0 + 1 < G.n
      · refine hFinish _ (some (.storeWH t0 (d0 + 1) sh)) 1 hRun1 hI1 (fun _ hb => Function.update_of_ne hb _ _)
          hNeT hNeWR hNeWH hNeST
          (hAlFromReady _ _ hI1 (by dsimp only; rw [Function.update_self]; simp [hd1])) ?_
        simp only [genRedPhaseWork, hR0]; omega
      · by_cases ht1 : t0 + G.numRedWarps < G.chTokenEnd c0
        · refine hFinish _ (some (.loadSH (t0 + G.numRedWarps) 0 (fun _ => 0) (fun _ => 0))) 1 hRun1 hI1
            (fun _ hb => Function.update_of_ne hb _ _) hNeT hNeWR hNeWH hNeST
            (hAlFromReady _ _ hI1 (by dsimp only; rw [Function.update_self]; simp [hd1, ht1])) ?_
          simp only [genRedPhaseWork, hR0, Nat.sub_zero]
          have h1 : G.chTokenEnd c0 - 1 - (t0 + G.numRedWarps) + 1 ≤ G.chTokenEnd c0 - 1 - t0 := by
            have := G.hRedWarps; omega
          have h2 : (G.chTokenEnd c0 - 1 - (t0 + G.numRedWarps) + 1) *
              (G.n * (2 * G.hidden + 16) + 2 * G.hidden + 2 * G.n + 16) ≤
              (G.chTokenEnd c0 - 1 - t0) *
              (G.n * (2 * G.hidden + 16) + 2 * G.hidden + 2 * G.n + 16) :=
            Nat.mul_le_mul_right _ h1
          rw [Nat.add_mul, Nat.one_mul] at h2
          have h3 : (G.n - 1) * (2 * G.hidden + 16) + (2 * G.hidden + 16) = G.n * (2 * G.hidden + 16) := by
            cases hn : G.n with | zero => omega | succ m => simp [Nat.succ_mul]
          omega
        · refine hFinish _ (some .retire) 1 hRun1 hI1 (fun _ hb => Function.update_of_ne hb _ _)
            hNeT hNeWR hNeWH hNeST
            (hAlFromReady _ _ hI1 (by dsimp only; rw [Function.update_self]; simp [hd1, ht1])) ?_
          simp only [genRedPhaseWork, hR0]; omega

/-- **Every reachable configuration of `GenLW G hr cp wrp` can complete under
`hCap : G.chunk + (G.numRedWarps - 1) ≤ G.cap`!** (Polymorphic in `hr cp wrp : Bool`.) -/
theorem generalCombineS4_canCompleteFromEveryPrefix (G : GeneralCombineParams)
    (back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)) (hr cp wrp : Bool) (σ₀ : DistState)
    (hCap : G.chunk + (G.numRedWarps - 1) ≤ G.cap)
    (hAN : GenAfterNotifyS4 G σ₀) (hRL : GenRowLayoutS4 G back σ₀) (hST : GenStartS4 G σ₀) :
    ∀ sched u, Run (GenLW G hr cp wrp) ((GenLW G hr cp wrp).initial σ₀) sched u →
      ∃ sched' f, Run (GenLW G hr cp wrp) u sched' f ∧ Complete f := by
  have hInd : ∀ W u, GenExecInv G back hr cp wrp σ₀ u → GenHasWork G cp wrp u W →
      ∃ sc f, Run (GenLW G hr cp wrp) u sc f ∧ Complete f := by
    intro W
    induction W using Nat.strong_induction_on with
    | h W ih =>
      intro u hInv hWork
      rcases hWork with ⟨oS, rS, oR, rR, hSA, hRA, hLe⟩
      by_cases hAllNone : (∀ c s d, oS c s d = none) ∧ (∀ c s w, oR c s w = none)
      · have hAllRet : ∀ (c : Fin G.numChannels) (s : Fin G.n) (w : Fin G.numRedWarps), readNatCell (u.mem.cell (extWarpRetired c.val s.val w.val)) = 1 := fun c s w => by
          have h := (hRA c s w).2.1; rw [hAllNone.2 c s w] at h; exact h
        have hSNone : ∀ (c : Fin G.numChannels) (s d : Fin G.n), u.pc (extSenderAgent c.val s.val d.val) = none := fun c s d => by
          have h := (hSA c s d).1; rw [hAllNone.1 c s d] at h; exact h.1
        have hRNone : ∀ (c : Fin G.numChannels) (s : Fin G.n) (w : Fin G.numRedWarps), u.pc (extRedAgent c.val s.val w.val) = none := fun c s w => by
          have h := (hRA c s w).1; rw [hAllNone.2 c s w] at h; exact h.1
        let allCoords : List (Fin G.numChannels × Fin G.n × Fin G.n) :=
          (Finset.univ : Finset (Fin G.numChannels × Fin G.n × Fin G.n)).toList
        exact genFinishAllCoords hRL allCoords u hInv hAllRet hSNone hRNone
          (fun c s d hNot => absurd (Finset.mem_toList.mpr (Finset.mem_univ (c, s, d))) hNot)
      · -- Check if ANY sender can take a free step
        by_cases hFreeS : ∃ c s d ph, oS c s d = some ph ∧
            (rS c s d = 1 ∨ match ph with
              | .waitRoom b => G.chChunkEnd c s d b - G.cap ≤ readNatCell (u.mem.cell (extChannelHead c.val s.val d.val))
              | _ => True)
        · obtain ⟨c0, s0, d0, ph, hEqO, hEn⟩ := hFreeS
          obtain ⟨sc1, v1, hR1, hI1, W', hW'Lt, hWork'⟩ := genSender_step_dec hRL hInv hSA hRA hLe c0 s0 d0 ph hEqO (by cases ph <;> exact hEn)
          obtain ⟨sc2, f, hR2, hComp⟩ := ih W' hW'Lt v1 hI1 hWork'
          exact ⟨sc1 ++ sc2, f, genRun_trans hR1 hR2, hComp⟩
        · -- Check if ANY reduction warp can take a free step
          by_cases hFreeR : ∃ c s w ph, oR c s w = some ph ∧
              (rR c s w = 1 ∨ match ph with
                | .waitST _ d0 _ _ e => e.toNat + 1 ≤ readNatCell (u.mem.cell (extSharedTail c.val s.val d0))
                | _ => True)
          · obtain ⟨c0, s0, w0, ph, hEqO, hEn⟩ := hFreeR
            obtain ⟨sc1, v1, hR1, hI1, W', hW'Lt, hWork'⟩ := genRed_step_dec hRL hInv hSA hRA hLe c0 s0 w0 ph hEqO (by cases ph <;> exact hEn)
            obtain ⟨sc2, f, hR2, hComp⟩ := ih W' hW'Lt v1 hI1 hWork'
            exact ⟨sc1 ++ sc2, f, genRun_trans hR1 hR2, hComp⟩
          · -- All unfinished senders are blocked at `waitRoom` (rS = 0) and all unfinished red warps are blocked at `waitST` (rR = 0)!
            have hRedBlocked : ∀ c s w ph, oR c s w = some ph →
                rR c s w = 0 ∧ ∃ t d0 acc sh e, ph = .waitST t d0 acc sh e ∧
                  readNatCell (u.mem.cell (extSharedTail c.val s.val d0)) ≤ e.toNat := by
              intro c s w ph hEq
              have hNot := fun h => hFreeR ⟨c, s, w, ph, hEq, h⟩
              have hr0 : rR c s w = 0 := by
                have hA := (hRA c s w).1; rw [hEq] at hA
                rcases hA with ⟨-, h1⟩ | ⟨-, -, h0⟩
                · exact absurd (Or.inl h1) hNot
                · exact h0
              cases ph with
              | waitST t d0 acc sh e =>
                refine ⟨hr0, t, d0, acc, sh, e, rfl, ?_⟩
                by_contra hlt; exact hNot (Or.inr (by omega))
              | _ => exact absurd (Or.inr trivial) hNot
            have hSenderBlocked : ∀ c s d ph, oS c s d = some ph →
                rS c s d = 0 ∧ ∃ b, ph = .waitRoom b ∧ b * G.chunk < G.chCount c s d ∧
                  readNatCell (u.mem.cell (extChannelHead c.val s.val d.val)) + G.cap < G.chChunkEnd c s d b := by
              intro c s d ph hEq
              have hNot := fun h => hFreeS ⟨c, s, d, ph, hEq, h⟩
              have hr0 : rS c s d = 0 := by
                have hA := (hSA c s d).1; rw [hEq] at hA
                rcases hA with ⟨-, h1⟩ | ⟨-, -, h0⟩
                · exact absurd (Or.inl h1) hNot
                · exact h0
              cases ph with
              | waitRoom b =>
                have hA := (hSA c s d).1; rw [hEq] at hA
                have hG : b * G.chunk < G.chCount c s d := by
                  rcases hA with ⟨-, h1⟩ | ⟨-, hG, -⟩
                  · omega
                  · exact hG
                refine ⟨hr0, b, rfl, hG, ?_⟩
                by_contra hle; exact hNot (Or.inr (by omega))
              | _ => exact absurd (Or.inr trivial) hNot
            -- Must have at least one non-`none` reduction warp!
            have hExRed : ∃ c s w ph, oR c s w = some ph := by
              by_contra hNoR
              have hRAll : ∀ c s w, oR c s w = none := fun c s w => by
                cases h : oR c s w with | none => rfl | some ph => exact absurd ⟨c, s, w, ph, h⟩ hNoR
              have hExS : ∃ c s d ph, oS c s d = some ph := by
                by_contra hNoS
                apply hAllNone; refine ⟨fun c s d => ?_, hRAll⟩
                cases h : oS c s d with | none => rfl | some ph => exact absurd ⟨c, s, d, ph, h⟩ hNoS
              obtain ⟨c, s, d, ph, hEqS⟩ := hExS
              obtain ⟨-, b, rfl, hBlt, -⟩ := hSenderBlocked c s d ph hEqS
              have hTailB : readNatCell (u.mem.cell (extChannelTail c.val s.val d.val)) = b * G.chunk := by
                have hB := (hSA c s d).2; rw [hEqS] at hB; rw [hB]; exact Nat.min_eq_left (Nat.le_of_lt hBlt)
              obtain ⟨t, hLo, hHi, hRt, hPos⟩ := G.chPos_exists_routed c s d (by omega : G.chCount c s d - 1 < G.chCount c s d)
              let w := G.tokenWarp c t.val
              have hPass := (hRA c s w).2.2.1 d t hLo hHi rfl hRt (by rw [hRAll c s w]; exact hHi)
              have hSTLe := hInv.st_le_tail c s d
              omega
            obtain ⟨c0, s0, w1, ph1, hEq1⟩ := hExRed
            -- Choose a non-`none` warp `w_min` on `(c0, s0)` minimizing its blocked token `t_min`!
            let activeSet : Finset (Fin G.numRedWarps) := Finset.univ.filter (fun w => (oR c0 s0 w).isSome)
            have hActNE : activeSet.Nonempty := ⟨w1, Finset.mem_filter.mpr ⟨Finset.mem_univ _, by rw [hEq1]; rfl⟩⟩
            let tokOf : Fin G.numRedWarps → Nat := fun w =>
              match oR c0 s0 w with | some (.waitST t _ _ _ _) => t | _ => G.T
            obtain ⟨wMin, hwMinMem, hwMinLe⟩ := Finset.exists_min_image activeSet tokOf hActNE
            have hEqMin : ∃ phMin, oR c0 s0 wMin = some phMin := by
              have hS := (Finset.mem_filter.mp hwMinMem).2
              cases h : oR c0 s0 wMin with | none => simp [h] at hS | some ph => exact ⟨ph, rfl⟩
            obtain ⟨phMin, hORMin⟩ := hEqMin
            obtain ⟨hRR0, tMin, dMin, accMin, shMin, eMin, rfl, hSTLeE⟩ := hRedBlocked c0 s0 wMin phMin hORMin
            have hBMin := (hRA c0 s0 wMin).2.2.2; rw [hORMin] at hBMin
            rcases hBMin with ⟨hLoMin, hHiMin, hdMin, heEqMin, he0Min, hwhMin⟩
            let htMin : tMin < G.T := Nat.lt_of_lt_of_le hHiMin (G.chTokenEnd_le_T c0)
            have hRtMin : ⟨dMin, hdMin⟩ ∈ G.R.dest s0 ⟨tMin, htMin⟩ :=
              (G.chSendHead_nonneg c0 s0 ⟨tMin, htMin⟩ ⟨dMin, hdMin⟩).mp (heEqMin ▸ he0Min)
            have hEToNat : eMin.toNat = G.chPos c0 s0 ⟨dMin, hdMin⟩ tMin := by
              rw [heEqMin]; exact G.chSendHead_toNat c0 s0 ⟨tMin, htMin⟩ ⟨dMin, hdMin⟩ hRtMin
            have hNotRetMin : readNatCell (u.mem.cell (extWarpRetired c0.val s0.val wMin.val)) = 0 := by
              have h := (hRA c0 s0 wMin).2.1; rw [hORMin] at h; exact h
            -- Run coordinator `(c0, s0, ⟨dMin, hdMin⟩)` through ONE full update cycle!
            obtain ⟨scC, v1, hRC, hI1, hFC, hST1, hHead1⟩ :=
              genCoord_cycle_update hRL c0 s0 ⟨dMin, hdMin⟩ hInv wMin hNotRetMin
            have hSA1 : ∀ c s d, GenSenderAligned G c s d v1 (oS c s d) (rS c s d) := fun c s d =>
              genSenderAligned_frame (hSA c s d) (hFC.1 _ (extSenderAgent_ne_coord _ _ _ _ _ _)) (hFC.2.1 _ _ _)
            have hRA1 : ∀ c s w, GenRedAligned G cp wrp c s w v1 (oR c s w) (rR c s w) := fun c s w =>
              genRedAligned_frame (hRA c s w) (hFC.1 _ (extCoordAgent_ne_red _ _ _ _ _ _).symm)
                (hFC.2.2.2.1 _ _ _) (fun d' => hFC.2.2.1 _ _ _ _) (fun d' => hFC.2.2.2.2.1 _ _ _)
            -- Case 1: `eMin.toNat < u.mTail` → `v1.mST = u.mTail ≥ eMin.toNat + 1` → `wMin` is NOW ENABLED!
            by_cases hTailGt : eMin.toNat < readNatCell (u.mem.cell (extChannelTail c0.val s0.val dMin))
            · have hEn1 : eMin.toNat + 1 ≤ readNatCell (v1.mem.cell (extSharedTail c0.val s0.val dMin)) := by
                have h := hST1; dsimp only at h; omega
              obtain ⟨sc2, v2, hR2, hI2, W', hW'Lt, hWork'⟩ :=
                genRed_step_dec hRL hI1 hSA1 hRA1 hLe c0 s0 wMin _ hORMin (Or.inr hEn1)
              obtain ⟨sc3, f, hR3, hComp⟩ := ih W' hW'Lt v2 hI2 hWork'
              exact ⟨scC ++ (sc2 ++ sc3), f, genRun_trans hRC (genRun_trans hR2 hR3), hComp⟩
            · -- Case 2: `u.mTail ≤ eMin.toNat < chCount` → sender `(c0, s0, dMin)` is blocked at `waitRoom b`,
              -- AND every non-retired warp on `(c0, s0)` has `t_w ≥ tMin`, so `v1.mHead ≥ chPos tMin - (numRedWarps - 1)`,
              -- which by `hCap` IMMEDIATELY UNBLOCKS sender `(c0, s0, dMin)`!
              have hPosLtCnt : G.chPos c0 s0 ⟨dMin, hdMin⟩ tMin < G.chCount c0 s0 ⟨dMin, hdMin⟩ := by
                have h1 := G.chPos_succ c0 s0 ⟨dMin, hdMin⟩ ⟨tMin, htMin⟩ hLoMin hHiMin
                simp only [hRtMin, ↓reduceIte] at h1
                have h2 := G.chPos_le_chCount c0 s0 ⟨dMin, hdMin⟩ (tMin + 1)
                omega
              have hOSNotNone : ∃ phS, oS c0 s0 ⟨dMin, hdMin⟩ = some phS := by
                cases h : oS c0 s0 ⟨dMin, hdMin⟩ with
                | some ph => exact ⟨ph, rfl⟩
                | none =>
                  exfalso; have hB := (hSA c0 s0 ⟨dMin, hdMin⟩).2; rw [h] at hB; dsimp only at hB; omega
              obtain ⟨phS, hOSMin⟩ := hOSNotNone
              obtain ⟨_, bMin, rfl, hBltMin, -⟩ := hSenderBlocked c0 s0 ⟨dMin, hdMin⟩ phS hOSMin
              have hTailEqB : readNatCell (u.mem.cell (extChannelTail c0.val s0.val dMin)) = bMin * G.chunk := by
                have hB := (hSA c0 s0 ⟨dMin, hdMin⟩).2; rw [hOSMin] at hB; dsimp only at hB
                rw [hB]; exact Nat.min_eq_left (Nat.le_of_lt hBltMin)
              have hHeadGe : G.chPos c0 s0 ⟨dMin, hdMin⟩ tMin - (G.numRedWarps - 1) ≤
                  readNatCell (v1.mem.cell (extChannelHead c0.val s0.val dMin)) := by
                refine hHead1 (G.chPos c0 s0 ⟨dMin, hdMin⟩ tMin - (G.numRedWarps - 1)) (fun w' h0 => ?_)
                cases hORw : oR c0 s0 w' with
                | none => have h1 := (hRA c0 s0 w').2.1; rw [hORw] at h1; dsimp only at h1; omega
                | some ph' =>
                  obtain ⟨-, t', d', acc', sh', e', rfl, -⟩ := hRedBlocked c0 s0 w' ph' hORw
                  have hBw := (hRA c0 s0 w').2.2.2; rw [hORw] at hBw
                  rcases hBw with ⟨hLo', hHi', -, -, -, hwh'⟩
                  have hMinLe : tMin ≤ t' := by
                    have hmem' : w' ∈ activeSet := Finset.mem_filter.mpr ⟨Finset.mem_univ _, by rw [hORw]; rfl⟩
                    have h := hwMinLe w' hmem'
                    simpa [tokOf, hORMin, hORw] using h
                  exact genWarpHeadAtTok_ge_sub G c0 s0 ⟨dMin, hdMin⟩ hLo' hMinLe (by omega) (hwh' ⟨dMin, hdMin⟩)
              have hEnS : G.chChunkEnd c0 s0 ⟨dMin, hdMin⟩ bMin - G.cap ≤
                  readNatCell (v1.mem.cell (extChannelHead c0.val s0.val dMin)) := by
                have hEndLe : G.chChunkEnd c0 s0 ⟨dMin, hdMin⟩ bMin ≤ bMin * G.chunk + G.chunk := by
                  have h1 : G.chChunkEnd c0 s0 ⟨dMin, hdMin⟩ bMin ≤ (bMin + 1) * G.chunk := Nat.min_le_left _ _
                  rw [Nat.add_mul, Nat.one_mul] at h1; exact h1
                omega
              obtain ⟨sc2, v2, hR2, hI2, W', hW'Lt, hWork'⟩ :=
                genSender_step_dec hRL hI1 hSA1 hRA1 hLe c0 s0 ⟨dMin, hdMin⟩ _ hOSMin (Or.inr hEnS)
              obtain ⟨sc3, f, hR3, hComp⟩ := ih W' hW'Lt v2 hI2 hWork'
              exact ⟨scC ++ (sc2 ++ sc3), f, genRun_trans hRC (genRun_trans hR2 hR3), hComp⟩
  intro sched u hRun
  have hInv := genExecInv_run hAN hRL hST hRun
  obtain ⟨W, hWork⟩ := genHasWork_of_execInv hInv
  exact hInd W u hInv hWork

/-- **Full `Completes`** for `generalCombineS4Launch G` under `hCap : G.chunk + (G.numRedWarps - 1) ≤ G.cap`! -/
theorem generalCombineS4_completes (G : GeneralCombineParams)
    (back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)) (σ₀ : DistState)
    (hCap : G.chunk + (G.numRedWarps - 1) ≤ G.cap)
    (hAN : GenAfterNotifyS4 G σ₀) (hRL : GenRowLayoutS4 G back σ₀) (hST : GenStartS4 G σ₀) :
    Completes (generalCombineS4Launch G) σ₀ := by
  obtain ⟨sched, f, hRun, hComp⟩ :=
    generalCombineS4_canCompleteFromEveryPrefix G back false false false σ₀ hCap hAN hRL hST [] _ (.nil _)
  exact ⟨sched, f, hRun, hComp, generalCombineS4_drf G back σ₀ hAN hRL hST sched f hRun⟩

/-! ## Section 8: Parametric & Concrete Sharpness Negative Control (`¬ Completes` when `cap < chunk + (numRedWarps - 1)`) -/

/-- Canonical 1-rank, 1-channel, 1-hidden sharpness instance with `T = ((cap / chunk) + 1) * chunk`
and all tokens routed to rank `0`. Satisfies `hChunkLeCap : chunk ≤ cap` (hence `Safe` and
`ImplementsAll`), while deadlocking whenever `cap < chunk + (numRedWarps - 1)`! -/
def sharpCombineParams (chunk numRedWarps cap : Nat)
    (hChunk : 0 < chunk) (hRedWarps : 0 < numRedWarps) (hLe : chunk ≤ cap)
    (hSent : ((cap / chunk) + 1) * chunk ≤ k27Sentinel) : GeneralCombineParams where
  n := 1
  numChannels := 1
  T := ((cap / chunk) + 1) * chunk
  hidden := 1
  cap := cap
  chunk := chunk
  numRedWarps := numRedWarps
  hChannels := by omega
  hHidden := by omega
  hChunk := hChunk
  hRedWarps := hRedWarps
  hChunkLeCap := hLe
  hSentinel := hSent
  R := { dest := fun _ _ => {⟨0, by omega⟩}, weight := fun _ _ _ => 1 }
  off := fun _ _ _ => 0

/-- **Parametric sharpness of `hCap : chunk + (numRedWarps - 1) ≤ cap`:**
For EVERY `(chunk, numRedWarps, cap)` satisfying `0 < chunk`, `chunk ≤ cap`, AND
`cap < chunk + (numRedWarps - 1)` (with `((cap / chunk) + 1) * chunk ≤ k27Sentinel`),
`generalCombineS4Launch (sharpCombineParams ...)` is STILL `Safe` and `ImplementsAll`, YET
`¬ Completes` (deadlocks on EVERY schedule because `channel_tail_idx ≤ (cap / chunk) * chunk < T`
is an inductive invariant of pinned `combine.py`'s update-after-reduce algorithm!). -/
theorem generalCombineS4_hCap_sharp_safe_and_not_completes
    (chunk numRedWarps cap : Nat)
    (hChunk : 0 < chunk) (hRedWarps : 0 < numRedWarps) (hLe : chunk ≤ cap)
    (hSharp : cap < chunk + (numRedWarps - 1))
    (hSent : ((cap / chunk) + 1) * chunk ≤ k27Sentinel)
    (back : Fin 1 → RankTensor 1 (Fin (((cap / chunk) + 1) * chunk) × Fin 1))
    (σ₀ : DistState)
    (hAN : GenAfterNotifyS4 (sharpCombineParams chunk numRedWarps cap hChunk hRedWarps hLe hSent) σ₀)
    (hRL : GenRowLayoutS4 (sharpCombineParams chunk numRedWarps cap hChunk hRedWarps hLe hSent) back σ₀)
    (hST : GenStartS4 (sharpCombineParams chunk numRedWarps cap hChunk hRedWarps hLe hSent) σ₀) :
    let G := sharpCombineParams chunk numRedWarps cap hChunk hRedWarps hLe hSent
    Safe (generalCombineS4Launch G) σ₀ ∧
    ImplementsAll (generalCombineS4Launch G) σ₀ (GenCombineS4Post G back) ∧
    ¬ Completes (generalCombineS4Launch G) σ₀ := by
  let G := sharpCombineParams chunk numRedWarps cap hChunk hRedWarps hLe hSent
  refine ⟨generalCombineS4_safe G back σ₀ hAN hRL hST,
    generalCombineS4_implementsAll G back σ₀ hAN hRL hST, ?_⟩
  let c0 : Fin G.numChannels := ⟨0, Nat.zero_lt_one⟩
  let r0 : Fin G.n := ⟨0, Nat.zero_lt_one⟩
  let B : Nat := cap / chunk
  have hCapLtT : cap < (B + 1) * chunk := by
    have hdiv := Nat.div_add_mod cap chunk
    have hmod := Nat.mod_lt cap hChunk
    have hmul : (B + 1) * chunk = chunk * B + chunk := by rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm]
    dsimp only [B] at hmul ⊢; omega
  have hStart0 : G.chTokenStart c0 = 0 := by simp [G, sharpCombineParams, GeneralCombineParams.chTokenStart, c0]
  have hEnd0 : G.chTokenEnd c0 = G.T := by
    simp [G, sharpCombineParams, GeneralCombineParams.chTokenEnd, GeneralCombineParams.tokensPerChannel, c0]
  have hPosEq : ∀ k, k ≤ G.T → G.chPos c0 r0 r0 k = k := by
    intro k hk
    induction k with
    | zero => rw [← hStart0]; exact G.chPos_start c0 r0 r0
    | succ m ih =>
      have hmT : m < G.T := by omega
      have h1 := G.chPos_succ c0 r0 r0 ⟨m, hmT⟩ (by rw [hStart0]; exact Nat.zero_le _) (by rw [hEnd0]; exact hmT)
      have hRt : r0 ∈ G.R.dest r0 ⟨m, hmT⟩ := Finset.mem_singleton.mpr (Fin.ext rfl)
      simp only [hRt, ↓reduceIte] at h1
      rw [h1, ih (by omega)]
  have hCntEq : G.chCount c0 r0 r0 = G.T := by
    dsimp [GeneralCombineParams.chCount]; rw [hEnd0]; exact hPosEq G.T (le_refl _)
  -- Inductive invariant: `channel_tail_idx[0, 0, 0] ≤ B * chunk` on EVERY reachable configuration!
  have hDeadlockInv : ∀ {u w : Config GenCombinePC} {sc : Schedule},
      GenExecInv G back false false false σ₀ u →
      readNatCell (u.mem.cell (extChannelTail 0 0 0)) ≤ B * chunk →
      Run (generalCombineS4Launch G) u sc w →
      readNatCell (w.mem.cell (extChannelTail 0 0 0)) ≤ B * chunk := by
    intro u w sc hI hTailLe hRun
    induction hRun with
    | nil => exact hTailLe
    | @cons u1 v1 _ _ _ hst _ ih =>
      apply ih (genExecInv_step hRL hI hst)
      cases hst with
      | @segment a pc seg mem atPC hseg _ _ hrun =>
        have : seg = Protocol.idleSegment a := hseg; subst this; simp [Protocol.idleSegment] at hrun; subst hrun
        exact hTailLe
      | @deliver pre post o _ _ hEq => rw [hI.pending_nil] at hEq; cases pre <;> cases hEq
      | @fire a em t k final vals atPC _ hevs =>
        have hStartSome : (generalCombineStart G a).isSome = true := by
          cases hs : generalCombineStart G a with
          | none => have := hI.other_none a hs; rw [this] at atPC; cases atPC
          | some _ => rfl
        rcases gen_start_isSome_cases G hStartSome with ⟨c1, s1, d1, rfl⟩ | ⟨c1, s1, d1, rfl⟩ | ⟨c1, s1, w1, rfl⟩
        · rcases hI.sender c1 s1 d1 with ⟨oS, hpcS, -, hBodyS⟩
          cases oS with
          | none => rw [hpcS] at atPC; cases atPC
          | some phS =>
            rcases hpcS with hRd | ⟨hW, hGS⟩
            · rw [hRd] at atPC; cases atPC
            · rw [atPC] at hW
              cases phS with
              | waitRoom b =>
                simp only [genSenderWaitingGuard] at hGS
                simp only [genSenderNext, hGS, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                obtain ⟨rfl, rfl, rfl⟩ := hW
                cases hevs with | cons _ _ _ hfire hrest => cases hrest; cases hfire; exact hTailLe
              | loadSrc b k0 h0 =>
                simp only [genSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                obtain ⟨rfl, rfl, rfl⟩ := hW
                cases hevs with | cons _ _ _ hfire hrest => cases hrest; cases hfire; exact hTailLe
              | storeSlot b k0 h0 val =>
                simp only [genSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                obtain ⟨rfl, rfl, rfl⟩ := hW
                cases hevs with | cons _ _ _ hfire hrest =>
                  cases hrest; cases hfire
                  dsimp only [generalCombineS4Launch, generalCombineS4LaunchWith, Protocol.Examples.writes]
                  rw [putCell_ne_region u1.mem _ (by simp [extChannelTail, extChannelSlot])]; exact hTailLe
              | pubTail b =>
                simp only [genSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                obtain ⟨rfl, rfl, rfl⟩ := hW
                cases hevs with | cons _ _ _ hfire hrest =>
                  cases hrest; cases hfire
                  rcases hBodyS with ⟨-, -, hChunkBd⟩
                  have hc1 : c1 = c0 := Fin.ext (by have := c1.isLt; dsimp [G, sharpCombineParams] at this; dsimp [c0]; omega)
                  have hs1 : s1 = r0 := Fin.ext (by have := s1.isLt; dsimp [G, sharpCombineParams] at this; dsimp [r0]; omega)
                  have hd1 : d1 = r0 := Fin.ext (by have := d1.isLt; dsimp [G, sharpCombineParams] at this; dsimp [r0]; omega)
                  subst hc1; subst hs1; subst hd1
                  dsimp only [generalCombineS4Launch, generalCombineS4LaunchWith, Protocol.Examples.writes]
                  rw [DistState.cell_putCell, readNatCell_of_nat]
                  -- Show `u1.head + cap < (B + 1) * chunk`, so `b < B`, hence `chChunkEnd b ≤ B * chunk`!
                  have hHeadBound : readNatCell (u1.mem.cell (extChannelHead 0 0 0)) + cap < (B + 1) * chunk := by
                    let tStar : Nat := B * chunk
                    have htStarLt : tStar < G.T := by
                      dsimp only [tStar, B, G, sharpCombineParams]; rw [Nat.add_mul, Nat.one_mul]; omega
                    let wStar : Fin G.numRedWarps := ⟨tStar % G.numRedWarps, Nat.mod_lt _ hRedWarps⟩
                    have hSTLe : readNatCell (u1.mem.cell (extSharedTail 0 0 0)) ≤ B * chunk :=
                      le_trans (hI.st_le_tail c0 r0 r0) hTailLe
                    obtain ⟨oR, -, hRet, -, hPass, hBodyR⟩ := hI.red c0 r0 wStar
                    have hNotPassed : ¬ genRedPassedWaitST G c0 0 oR tStar := fun hP => by
                      have h1 := hPass r0 ⟨tStar, htStarLt⟩ (by rw [hStart0]; exact Nat.zero_le _)
                        (by rw [hEnd0]; exact htStarLt) (by dsimp [wStar]; rw [hStart0, Nat.sub_zero])
                        (Finset.mem_singleton.mpr (Fin.ext rfl)) hP
                      have h2 := hPosEq tStar (Nat.le_of_lt htStarLt)
                      dsimp only [c0, r0, tStar] at h1 h2; omega
                    -- Extract `t0 ≤ tStar`, `wr = 0`, and `genWarpHeadAtTok ... t0 mWH`!
                    have hWHBound : readNatCell (u1.mem.cell (extChannelHead 0 0 0)) ≤
                        if tStar < numRedWarps then 0 else tStar - (numRedWarps - 1) := by
                      have hFromTok : ∀ t0, t0 ≤ tStar →
                          genWarpHeadAtTok G c0 r0 r0 t0 (readNatCell (u1.mem.cell (extWarpHead 0 0 wStar.val 0))) →
                          readNatCell (u1.mem.cell (extWarpRetired 0 0 wStar.val)) = 0 →
                          readNatCell (u1.mem.cell (extChannelHead 0 0 0)) ≤
                            if tStar < numRedWarps then 0 else tStar - (numRedWarps - 1) := by
                        intro t0 ht0Le hwh0 hwr0
                        have hHeadLeWH := hI.head_le_wh c0 r0 r0 wStar hwr0
                        dsimp only [c0, r0] at hHeadLeWH
                        unfold genWarpHeadAtTok at hwh0
                        rw [hStart0, Nat.zero_add] at hwh0
                        split_ifs at hwh0 with hltW
                        · omega
                        · rcases hwh0 with ⟨htP, hwhEq⟩
                          have hRtP : r0 ∈ G.R.dest r0 ⟨t0 - numRedWarps, htP⟩ := Finset.mem_singleton.mpr (Fin.ext rfl)
                          have hS := G.chSendHead_toNat c0 r0 ⟨t0 - numRedWarps, htP⟩ r0 hRtP
                          have hNN := (G.chSendHead_nonneg c0 r0 ⟨t0 - numRedWarps, htP⟩ r0).mpr hRtP
                          have hPosP := hPosEq (t0 - numRedWarps) (Nat.le_of_lt htP)
                          have hNH : nextHead (G.chSendHead c0 r0 ⟨t0 - numRedWarps, htP⟩ r0) = (t0 - numRedWarps) + 1 := by
                            unfold nextHead; split_ifs with h0
                            · omega
                            · have hEq : (G.chSendHead c0 r0 ⟨t0 - numRedWarps, htP⟩ r0 + 1).toNat =
                                  (G.chSendHead c0 r0 ⟨t0 - numRedWarps, htP⟩ r0).toNat + 1 := by omega
                              rw [hEq, hS, hPosP]
                          dsimp only [G, sharpCombineParams] at hwhEq hNH
                          rw [hNH] at hwhEq
                          dsimp only [G, sharpCombineParams] at hltW
                          split_ifs <;> omega
                      have htStarEnd : tStar < G.chTokenEnd c0 := by rw [hEnd0]; exact htStarLt
                      cases oR with
                      | none => exact absurd htStarEnd hNotPassed
                      | some phR =>
                        cases phR with
                        | done | retire => exact absurd htStarEnd hNotPassed
                        | loadSH t0 _ _ _ =>
                          dsimp [genRedPassedWaitST] at hNotPassed
                          exact hFromTok t0 (by omega) (hBodyR.2.2.2.2.1 r0) hRet
                        | waitST t0 _ _ _ _ =>
                          dsimp [genRedPassedWaitST] at hNotPassed
                          exact hFromTok t0 (by omega) (hBodyR.2.2.2.2.2.2.1 r0) hRet
                        | loadSlot t0 _ _ _ _ _ =>
                          dsimp [genRedPassedWaitST] at hNotPassed
                          exact hFromTok t0 (by omega) (hBodyR.2.2.2.2.2.2.2.2.1 r0) hRet
                        | storeOut t0 _ _ _ =>
                          dsimp [genRedPassedWaitST] at hNotPassed
                          exact hFromTok t0 (by omega) (hBodyR.2.2.2.2.1 r0) hRet
                        | storeWH t0 d0 _ =>
                          dsimp [genRedPassedWaitST] at hNotPassed
                          have hd0 : d0 = 0 := by have := hBodyR.2.2.1; dsimp [G, sharpCombineParams] at this; omega
                          subst hd0
                          exact hFromTok t0 (by omega) (hBodyR.2.2.2.2.2.2 r0 (le_refl 0)) hRet
                    split_ifs at hWHBound with hltW
                    · omega
                    · have hMul : (B + 1) * chunk = B * chunk + chunk := by rw [Nat.add_mul, Nat.one_mul]
                      dsimp only [tStar] at hWHBound hltW; omega
                  have hbLtB : b < B := by
                    by_contra hge
                    have hEndGe : (B + 1) * chunk ≤ G.chChunkEnd c0 r0 r0 b := by
                      dsimp [GeneralCombineParams.chChunkEnd]; rw [hCntEq]
                      refine le_min ?_ (le_refl _)
                      exact Nat.mul_le_mul_right chunk (by omega)
                    have hCB : G.chChunkEnd c0 r0 r0 b ≤ readNatCell (u1.mem.cell (extChannelHead 0 0 0)) + cap := by
                      simpa [c0, r0, G, sharpCombineParams] using hChunkBd
                    omega
                  have hEndLe : G.chChunkEnd c0 r0 r0 b ≤ B * chunk :=
                    le_trans (Nat.min_le_left _ _) (Nat.mul_le_mul_right chunk (by omega))
                  exact hEndLe
        · -- Coordinator fires: never modifies `channel_tail_idx`!
          rcases hI.coord c1 s1 d1 with ⟨oC, hpcC, -⟩
          cases oC with
          | none => rw [hpcC] at atPC; cases atPC
          | some phC =>
            rcases hpcC with hRd | ⟨hW, hGC⟩
            · rw [hRd] at atPC; cases atPC
            · rw [atPC] at hW
              cases phC with
              | done => cases hGC
              | checkRet _ _ _ | ldTail _ | scanRet _ _ _ | scanHead _ _ _ =>
                simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                obtain ⟨rfl, rfl, rfl⟩ := hW
                cases hevs with | cons _ _ _ hfire hrest => cases hrest; cases hfire; exact hTailLe
              | stSharedTail _ _ | stHead _ =>
                simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                obtain ⟨rfl, rfl, rfl⟩ := hW
                cases hevs with | cons _ _ _ hfire hrest =>
                  cases hrest; cases hfire
                  dsimp only [generalCombineS4Launch, generalCombineS4LaunchWith, Protocol.Examples.writes]
                  rw [putCell_ne_region u1.mem _ (by simp [extChannelTail, extSharedTail, extChannelHead])]; exact hTailLe
        · -- Reduction warp fires: never modifies `channel_tail_idx`!
          rcases hI.red c1 s1 w1 with ⟨oR, hpcR, -, -, -, -⟩
          cases oR with
          | none => rw [hpcR] at atPC; cases atPC
          | some phR =>
            rcases hpcR with hRd | ⟨hW, hGR⟩
            · rw [hRd] at atPC; cases atPC
            · rw [atPC] at hW
              cases phR with
              | done => cases hGR
              | loadSH _ _ _ _ =>
                simp only [genRedWaitingGuard] at hGR
                simp only [genRedNext, hGR, Next.cursor] at hW
                obtain ⟨rfl, rfl, rfl⟩ := hW
                cases hevs with | cons _ _ _ hfire hrest => cases hrest; cases hfire; exact hTailLe
              | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ _ =>
                simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                obtain ⟨rfl, rfl, rfl⟩ := hW
                cases hevs with | cons _ _ _ hfire hrest => cases hrest; cases hfire; exact hTailLe
              | storeOut _ _ _ _ | storeWH _ _ _ | retire =>
                simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                obtain ⟨rfl, rfl, rfl⟩ := hW
                cases hevs with | cons _ _ _ hfire hrest =>
                  cases hrest; cases hfire
                  dsimp only [generalCombineS4Launch, generalCombineS4LaunchWith, Protocol.Examples.writes]
                  rw [putCell_ne_region u1.mem _ (by simp [extChannelTail, extRecvOut, extWarpHead, extWarpRetired])]; exact hTailLe
  rintro ⟨sched, f, hRun, hComp, -⟩
  have hLe := hDeadlockInv (genExecInv_initial G back false false false σ₀ hAN hST)
    (by
      have ht0 := hAN.tail c0 r0 r0
      dsimp only [c0, r0] at ht0
      simp [generalCombineS4LaunchWith, Launch.initial, ht0]) hRun
  have hDrain := (generalCombineS4_complete_post G back false false false σ₀ hAN hRL hST hRun hComp).2 c0 r0 r0
  rw [hCntEq] at hDrain
  dsimp only [G, sharpCombineParams, c0, r0] at hDrain
  rw [Nat.add_mul, Nat.one_mul] at hDrain
  dsimp only [B] at hLe
  omega

/-- Concrete `hCap` sharpness witness (`chunk = 1, numRedWarps = 2, cap = 1, T = 2`):
`Safe` and `ImplementsAll` hold, while `¬ Completes`! -/
theorem generalCombineS4_hCap_sharp_concrete_not_completes
    (back : Fin 1 → RankTensor 1 (Fin 2 × Fin 1)) (σ₀ : DistState)
    (hAN : GenAfterNotifyS4 (sharpCombineParams 1 2 1 (by omega) (by omega) (by omega) (by decide)) σ₀)
    (hRL : GenRowLayoutS4 (sharpCombineParams 1 2 1 (by omega) (by omega) (by omega) (by decide)) back σ₀)
    (hST : GenStartS4 (sharpCombineParams 1 2 1 (by omega) (by omega) (by omega) (by decide)) σ₀) :
    let G := sharpCombineParams 1 2 1 (by omega) (by omega) (by omega) (by decide)
    Safe (generalCombineS4Launch G) σ₀ ∧
    ImplementsAll (generalCombineS4Launch G) σ₀ (GenCombineS4Post G back) ∧
    ¬ Completes (generalCombineS4Launch G) σ₀ :=
  generalCombineS4_hCap_sharp_safe_and_not_completes 1 2 1 (by omega) (by omega) (by omega) (by omega) (by decide)
    back σ₀ hAN hRL hST

/-! ## Section 9: Single-Change Negative Controls (`symmOn`, G2(a) `headStoreRelaxed`, G3 `ctaSharedPlain`, isolated `warpRetiredPlain`) -/

/-- **Single-change negative control (`symmOn := false`):** toggling symmetric-heap admission off
causes a 1-step S4 `Fault` (`¬ Safe`) on any cross-rank routed channel (`s ≠ d ∧ 0 < chCount c s d`). -/
theorem generalCombineS4_nonSymm_fault (G : GeneralCombineParams) (σ₀ : DistState)
    (c₀ : Fin G.numChannels) (s₀ d₀ : Fin G.n) (hNe : s₀ ≠ d₀) (hPos : 0 < G.chCount c₀ s₀ d₀) :
    ¬ Safe (generalCombineS4LaunchWith G false false false false) σ₀ := by
  let L := generalCombineS4LaunchWith G false false false false
  intro hSafe
  let a := extSenderAgent c₀.val s₀.val d₀.val
  have hInit : (L.initial σ₀).pc a = some (.ready (.sender (.waitRoom 0))) := by
    simp [L, Launch.initial, generalCombineS4LaunchWith, generalCombineStart, a, extSenderAgent, extSendCta,
      c₀.isLt, s₀.isLt, d₀.isLt]
  have hNext : (L.program a).next (.sender (.waitRoom 0)) σ₀ = genSenderNext G c₀ s₀ d₀ (.waitRoom 0) := by
    simp [L, generalCombineS4LaunchWith, generalCombineProgram, a, extSenderAgent, extSendCta,
      c₀.isLt, s₀.isLt, d₀.isLt]
  let cfg1 : Config GenCombinePC :=
    { mem := σ₀
      history := [.segment a ∅ ∅]
      pending := []
      pc := Function.update (L.initial σ₀).pc a ((L.program a).next (.sender (.waitRoom 0)) σ₀).cursor }
  have hStep : step L (L.initial σ₀) (.agent a) cfg1 :=
    step.segment hInit rfl rfl (fun _ hp => by simp [L, generalCombineS4LaunchWith, generalCombineProgram, Protocol.idleSegment] at hp) rfl
  have hFault : Fault L cfg1 := by
    left
    have hpc1 : cfg1.pc a = some (.waiting ⟨a, .wait (.word (extChannelHead c₀.val s₀.val d₀.val)) .ge
        (G.chChunkEnd c₀ s₀ d₀ 0 - G.cap) (.atomic .sys .acquire), .noValue⟩ []
        (fun _ => .sender (.loadSrc 0 (0 * G.chunk) 0))) := by
      simp [cfg1, hNext, genSenderNext, hPos, Next.cursor, a]
    have hNotAcc : ¬ (Event.wait (.word (extChannelHead c₀.val s₀.val d₀.val)) .ge
        (G.chChunkEnd c₀ s₀ d₀ 0 - G.cap) (.atomic .sys .acquire)).AccessibleBy L.symm a := by
      intro hAcc
      have h1 := hAcc .load (extChannelHead c₀.val s₀.val d₀.val) (.atomic .sys .acquire) (by simp [Event.accesses])
      simp [AccessibleAt, Accessible, L, generalCombineS4LaunchWith, a, extSenderAgent, extSendCta, extChannelHead,
        Agent.rankOf] at h1
      exact hNe (Fin.ext h1)
    refine ⟨a, _, hpc1, ?_, ?_⟩
    · rintro ⟨_, hst⟩
      cases hst with
      | @segment _ _ _ _ atPC _ _ _ _ => rw [hpc1] at atPC; cases atPC
      | @fire _ _ _ _ _ _ atPC _ fg =>
        rw [hpc1] at atPC; injection atPC with e1; injection e1 with e2 _ _
        subst e2
        cases fg with | cons hAcc _ _ _ _ => exact hNotAcc hAcc
    · rintro ⟨_, pre, em, post, _, _, hEq, _, hAcc, _, _⟩
      cases pre with
      | nil => cases hEq; exact hNotAcc hAcc
      | cons _ _ => simp at hEq
  exact hSafe.2.2 [.agent a] cfg1 (Run.cons hStep (.nil _)) hFault

/-- Generic closed-set HB non-escapement lemma: if `P` is closed under `po` and `SyncEdge` and
holds only on non-`initiate`/non-`bump`/non-`delivered` occurrences, then `HB` can NEVER leave `P`. -/
private theorem gen_no_hb_out_of_pred {L : Launch GenCombinePC} {h : History} {p : Addr}
    (P : Nat → Occurrence → Prop)
    (hNoSpecial : ∀ k x, h[k]? = some x → P k x →
      (∀ ea, x.event? = some ea → ea.2.bump? = none ∧ ∀ tr, ea.2 ≠ .initiate tr) ∧
      (∀ b tr st, x ≠ .delivered b tr st))
    (hpo : ∀ i j x y, i < j → h[i]? = some x → h[j]? = some y → P i x →
      (∃ a, x.program? = some a ∧ y.program? = some a) → P j y)
    (hsync : ∀ i j x y a b c m, i < j → h[i]? = some x → h[j]? = some y → P i x →
      x.event? = some a → y.event? = some b → a.2.releaseOf? = some (c, m) →
      SyncEdge L.reach p a b → P j y)
    {i j : Nat} (hHB : HB L h p i j) :
    ∀ x y, h[i]? = some x → h[j]? = some y → P i x → P j y := by
  have step_closed : ∀ {u v : Nat} {xu xv : Occurrence},
      h[u]? = some xu → h[v]? = some xv → P u xu → DirectHB L h p u v → P v xv := by
    intro u v xu xv hu hv hPu d
    rcases d with ⟨x, y, hx, hy, huv, hEdge⟩
    rw [hu] at hx; injection hx with hEx; subst hEx
    rw [hv] at hy; injection hy with hEy; subst hEy
    have hSpec := hNoSpecial u xu hu hPu
    rcases hEdge with hPO | hRound | ⟨c, tr, hInit, _⟩ |
      ⟨a, b, c, m, hax, hby, hrel, _, hedge⟩ | hCount | hBar | hQuiet
    · exact hpo u v xu xv huv hu hv hPu hPO
    · rcases hRound with ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hAt, _⟩
      rw [hu] at hAt; have hB := (hSpec.1 _ hAt).1; simp [Event.bump?] at hB
    · exact absurd rfl ((hSpec.1 _ hInit).2 tr)
    · exact hsync u v xu xv a b c m huv hu hv hPu hax hby hrel hedge
    · rcases hCount with ⟨_, _, _, _, _, _, _, _, _, _, hAt, hBump, _⟩
      rw [hu] at hAt; have hB := (hSpec.1 _ hAt).1; rw [hBump] at hB; cases hB
    · rcases hBar with ⟨ca, tr, st, _, _, _, hDel, _⟩
      rw [hu] at hDel; cases hDel; exact absurd rfl (hSpec.2 ca tr st)
    · rcases hQuiet with ⟨ca, tr, st, _, _, _, _, _, hDel, _⟩
      rw [hu] at hDel; cases hDel; exact absurd rfl (hSpec.2 ca tr st)
  induction hHB with
  | single d => exact fun x y hx hy hPx => step_closed hx hy hPx d
  | @tail u v _ d ih =>
    intro x z hx hz hPx
    have ⟨xu, hxu⟩ : ∃ xu, h[u]? = some xu := by rcases d with ⟨xu, _, hxu, _⟩; exact ⟨xu, hxu⟩
    exact step_closed hxu hz (ih x xu hx hxu hPx) d

/-- **Single-change negative control (`ctaSharedPlain := true` OR `warpRetiredPlain := true`):**
When EITHER `ctaSharedPlain = true` (G3) OR `warpRetiredPlain = true` (isolated `warp_retired`),
`warp_retired` is stored `.plain` at the final event of `extRedAgent 0 0 0` and loaded `.plain` by
`extCoordAgent 0 0 0` on EVERY complete run, breaking `DRF` (`¬ DRF`) for EVERY `G` satisfying `hCap`! -/
theorem generalCombineS4_ctaOrWarpRetiredPlain_not_drf
    (hr cp wrp : Bool) (hFlag : cp = true ∨ wrp = true)
    (G : GeneralCombineParams) (hN : 0 < G.n)
    (back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)) (σ₀ : DistState)
    (hCap : G.chunk + (G.numRedWarps - 1) ≤ G.cap)
    (hAN : GenAfterNotifyS4 G σ₀) (hRL : GenRowLayoutS4 G back σ₀) (hST : GenStartS4 G σ₀) :
    ¬ DRF (generalCombineS4LaunchWith G hr cp wrp true) σ₀ := by
  have hFlagOr : (cp || wrp) = true := by rcases hFlag with rfl | rfl <;> simp
  let L := GenLW G hr cp wrp
  let c0 : Fin G.numChannels := ⟨0, G.hChannels⟩
  let r0 : Fin G.n := ⟨0, hN⟩
  let w0 : Fin G.numRedWarps := ⟨0, G.hRedWarps⟩
  let aRed := extRedAgent 0 0 0
  let aCoord := extCoordAgent 0 0 0
  let pWR := extWarpRetired 0 0 0
  let retOcc : Occurrence := .issued aRed ⟨aRed, .access .store pWR .plain, .store (.of .nat 1)⟩
  let ldOcc : Occurrence := .issued aCoord ⟨aCoord, .access .load pWR .plain, .noValue⟩
  -- Compact history invariant tracking `retOcc` (sink for `aRed`) and `ldOcc` after `retOcc`!
  let HasPair (h : List Occurrence) : Prop :=
    ∃ (i j : Nat), i < j ∧ h[i]? = some retOcc ∧ h[j]? = some ldOcc ∧
      ∀ k (z : Occurrence), i < k → h[k]? = some z → z.program? = some aRed → z.event? = none
  let RetHistInv (cfg : Config GenCombinePC) : Prop :=
    (readNatCell (cfg.mem.cell pWR) = 1 →
      ∃ i < cfg.history.length, cfg.history[i]? = some retOcc ∧
        ∀ k (z : Occurrence), i < k → cfg.history[k]? = some z → z.program? = some aRed → z.event? = none) ∧
    ((∀ w : Fin G.numRedWarps, readNatCell (cfg.mem.cell (extWarpRetired 0 0 w.val)) = 1) ∧
      (∃ oC : Option GenCoordPhase, (match oC with | none => cfg.pc aCoord = none | some .done => cfg.pc aCoord = some (.ready (.coord .done)) | _ => False)) →
      HasPair cfg.history) ∧
    (∀ lh w ar, (cfg.pc aCoord = some (.ready (.coord (.checkRet lh w ar))) ∨
        cfg.pc aCoord = (genCoordNext G hr cp wrp c0 r0 r0 (.checkRet lh w ar)).cursor) →
      ar = true → 0 < w → HasPair cfg.history)
  have hStepInv : ∀ {u v : Config GenCombinePC} {ch : Choice},
      GenExecInv G back hr cp wrp σ₀ u → RetHistInv u → step L u ch v → RetHistInv v := by
    intro u v ch hI hRH hst
    rcases hRH with ⟨hRet1, hDonePair, hCRPair⟩
    have hLiftPairSeg : ∀ {h : List Occurrence} {occ : Occurrence},
        HasPair h → occ.event? = none → HasPair (h ++ [occ]) := by
      rintro h occ ⟨i, j, hij, hi, hj, hAfter⟩ hNone
      have hjLt := (List.getElem?_eq_some_iff.mp hj).1
      refine ⟨i, j, hij, by rw [List.getElem?_append_left (Nat.lt_trans hij hjLt)]; exact hi,
        by rw [List.getElem?_append_left hjLt]; exact hj, fun k z hik hkz hpz => ?_⟩
      rcases genGetElem?_snoc_cases hkz with ⟨_, hkz'⟩ | ⟨_, rfl⟩
      · exact hAfter k z hik hkz' hpz
      · exact hNone
    have hLiftPairNeRed : ∀ {h : List Occurrence} {occ : Occurrence},
        HasPair h → occ.program? ≠ some aRed → HasPair (h ++ [occ]) := by
      rintro h occ ⟨i, j, hij, hi, hj, hAfter⟩ hNe
      have hjLt := (List.getElem?_eq_some_iff.mp hj).1
      refine ⟨i, j, hij, by rw [List.getElem?_append_left (Nat.lt_trans hij hjLt)]; exact hi,
        by rw [List.getElem?_append_left hjLt]; exact hj, fun k z hik hkz hpz => ?_⟩
      rcases genGetElem?_snoc_cases hkz with ⟨_, hkz'⟩ | ⟨_, rfl⟩
      · exact hAfter k z hik hkz' hpz
      · exact absurd hpz hNe
    have hCR_implies_wr1 : ∀ {lh w ar},
        (u.pc aCoord = some (.ready (.coord (.checkRet lh w ar))) ∨
          u.pc aCoord = (genCoordNext G hr cp wrp c0 r0 r0 (.checkRet lh w ar)).cursor) →
        ar = true → 0 < w → readNatCell (u.mem.cell pWR) = 1 := by
      intro lh w ar hpc har hw
      rcases hI.coord c0 r0 r0 with ⟨oC', hpcC', hBodyC'⟩
      cases oC' with
      | none =>
        rcases hpc with h1 | h2
        · rw [hpcC'] at h1; cases h1
        · rw [hpcC'] at h2; simp [genCoordNext, Next.cursor] at h2
      | some phC =>
        rcases hpcC' with hRdC | ⟨hWC, hGC⟩
        · rcases hpc with h1 | h2
          · rw [hRdC] at h1; injection h1 with e1; injection e1 with e2; injection e2 with e3; subst e3
            exact hBodyC'.2.2 har w0 hw
          · rw [hRdC] at h2; simp [genCoordNext, Next.cursor] at h2
        · rcases hpc with h1 | h2
          · rw [h1] at hWC; cases phC with | done => cases hGC | _ => simp [genCoordNext, Next.cursor] at hWC
          · rw [h2] at hWC
            cases phC with
            | checkRet lh' w' ar' =>
              simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hWC
              have hwEq : w' = w := (extWarpRetired_inj (by
                have := congrArg Emission.event hWC.1; simp only [Event.access.injEq] at this; exact this.2.1.symm)).2.2
              subst hwEq
              have hArEq : ar' = ar := by
                have hk := congrFun hWC.2.2 [some (.of .nat 1)]
                simp only [List.head?_cons, Option.join_some, readNatCellOpt_some_nat] at hk
                by_cases hltW : w' + 1 < G.numRedWarps
                · simp only [hltW, ↓reduceIte, GenCombinePC.coord.injEq, GenCoordPhase.checkRet.injEq] at hk
                  have := hk.2.2; simp at this; exact this.symm
                · simp only [hltW, ↓reduceIte, har] at hk
                  cases ar' <;> simp [har] at hk ⊢
              subst hArEq
              exact hBodyC'.2.2 har w0 hw
            | scanRet _ _ _ =>
              simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hWC
              have hk := congrFun hWC.2.2 [some (.of .nat 0)]
              simp at hk; split_ifs at hk <;> cases hk
            | done => cases hGC
            | ldTail _ | stSharedTail _ _ | scanHead _ _ _ | stHead _ =>
              simp [genCoordNext, Next.cursor, extWarpRetired, extChannelTail, extSharedTail, extWarpHead, extChannelHead] at hWC
    cases hst with
    | @deliver pre post o _ _ hEq => rw [hI.pending_nil] at hEq; cases pre <;> cases hEq
    | @segment a pc seg mem atPC hseg _ _ hrun =>
      have : seg = Protocol.idleSegment a := hseg; subst this; simp [Protocol.idleSegment] at hrun; subst hrun
      refine ⟨fun h1 => ?_, fun ⟨hAll, oC, hoC⟩ => ?_, fun lh w ar hpc har hw => ?_⟩
      · obtain ⟨i, hi, hix, hAfter⟩ := hRet1 h1
        refine ⟨i, by simp; omega, by rw [List.getElem?_append_left hi]; exact hix, fun k z hik hkz hpz => ?_⟩
        rcases genGetElem?_snoc_cases hkz with ⟨_, hkz'⟩ | ⟨_, rfl⟩
        · exact hAfter k z hik hkz' hpz
        · rfl
      · have hOld : HasPair u.history := by
          by_cases heq : aCoord = a
          · subst heq
            rcases hI.coord c0 r0 r0 with ⟨oC', hpcC', -⟩
            cases oC' with
            | none => rw [hpcC'] at atPC; cases atPC
            | some phC =>
              rcases hpcC' with hRd | ⟨hW, hG⟩
              · rw [atPC] at hRd; injection hRd with e1; injection e1 with e2; subst e2
                have hCoordNx : (L.program aCoord).next (.coord phC) u.mem = genCoordNext G hr cp wrp c0 r0 r0 phC :=
                  genCoordNext_eq G hr cp wrp c0 r0 r0 phC u.mem
                cases oC with
                | none =>
                  dsimp only at hoC; rw [Function.update_self, hCoordNx] at hoC
                  cases phC with
                  | done => exact hDonePair ⟨hAll, some .done, atPC⟩
                  | _ => simp [genCoordNext, Next.cursor] at hoC
                | some ph0 =>
                  cases ph0 with
                  | done =>
                    dsimp only at hoC; rw [Function.update_self, hCoordNx] at hoC
                    cases phC <;> simp [genCoordNext, Next.cursor] at hoC
                  | _ => cases hoC
              · rw [atPC] at hW; cases phC with | done => cases hG | _ => simp [genCoordNext, Next.cursor] at hW
          · refine hDonePair ⟨hAll, oC, ?_⟩
            cases oC with
            | none => simpa [Function.update_of_ne heq] using hoC
            | some ph0 => cases ph0 with | done => simpa [Function.update_of_ne heq] using hoC | _ => cases hoC
        exact hLiftPairSeg hOld rfl
      · have hOld : HasPair u.history := by
          by_cases heq : aCoord = a
          · subst heq
            rcases hI.coord c0 r0 r0 with ⟨oC', hpcC', -⟩
            cases oC' with
            | none => rw [hpcC'] at atPC; cases atPC
            | some phC =>
              rcases hpcC' with hRd | ⟨hW, hG⟩
              · rw [atPC] at hRd; injection hRd with e1; injection e1 with e2; subst e2
                have hCoordNx : (L.program aCoord).next (.coord phC) u.mem = genCoordNext G hr cp wrp c0 r0 r0 phC :=
                  genCoordNext_eq G hr cp wrp c0 r0 r0 phC u.mem
                rcases hpc with h1 | h2
                · dsimp only at h1; rw [Function.update_self, hCoordNx] at h1
                  cases phC <;> simp [genCoordNext, Next.cursor] at h1
                · dsimp only at h2; rw [Function.update_self, hCoordNx] at h2
                  cases phC with
                  | checkRet lh' w' ar' =>
                    simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at h2
                    have hwEq : w' = w := (extWarpRetired_inj (by
                      have := congrArg Emission.event h2.1; simp only [Event.access.injEq] at this; exact this.2.1)).2.2
                    subst hwEq
                    have hArEq : ar' = ar := by
                      have hk := congrFun h2.2.2 [some (.of .nat 1)]
                      simp only [List.head?_cons, Option.join_some, readNatCellOpt_some_nat] at hk
                      by_cases hltW : w' + 1 < G.numRedWarps
                      · simp only [hltW, ↓reduceIte, GenCombinePC.coord.injEq, GenCoordPhase.checkRet.injEq] at hk
                        have := hk.2.2; simp at this; exact this
                      · simp only [hltW, ↓reduceIte, har] at hk
                        cases ar' <;> simp [har] at hk ⊢
                    subst hArEq
                    exact hCRPair lh' w' ar' (Or.inl atPC) har hw
                  | scanRet _ _ _ =>
                    simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at h2
                    have hk := congrFun h2.2.2 [some (.of .nat 0)]
                    simp at hk; split_ifs at hk <;> cases hk
                  | done | ldTail _ | stSharedTail _ _ | scanHead _ _ _ | stHead _ =>
                    simp [genCoordNext, Next.cursor, extWarpRetired, extChannelTail, extSharedTail, extWarpHead, extChannelHead] at h2
              · rw [atPC] at hW; cases phC with | done => cases hG | _ => simp [genCoordNext, Next.cursor] at hW
          · exact hCRPair lh w ar (hpc.elim (fun h => Or.inl (by simpa [Function.update_of_ne heq] using h))
              (fun h => Or.inr (by simpa [Function.update_of_ne heq] using h))) har hw
        exact hLiftPairSeg hOld rfl
    | @fire a em t k final vals atPC _ hevs =>
      have hStartSome : (generalCombineStart G a).isSome = true := by
        cases hs : generalCombineStart G a with
        | none => have := hI.other_none a hs; rw [this] at atPC; cases atPC
        | some _ => rfl
      have htNil : t = [] := by
        rcases gen_start_isSome_cases G hStartSome with ⟨c1, s1, d1, rfl⟩ | ⟨c1, s1, d1, rfl⟩ | ⟨c1, s1, w1, rfl⟩
        · rcases hI.sender c1 s1 d1 with ⟨oS, hpcS, -, -⟩
          cases oS with
          | none => rw [hpcS] at atPC; cases atPC
          | some phS =>
            rcases hpcS with hRd | ⟨hW, hGS⟩
            · rw [hRd] at atPC; cases atPC
            · rw [atPC] at hW
              cases phS with
              | waitRoom _ => simp only [genSenderWaitingGuard] at hGS; simp only [genSenderNext, hGS, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW; exact hW.2.1
              | loadSrc _ _ _ | storeSlot _ _ _ _ | pubTail _ => simp only [genSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW; exact hW.2.1
        · rcases hI.coord c1 s1 d1 with ⟨oC, hpcC, -⟩
          cases oC with
          | none => rw [hpcC] at atPC; cases atPC
          | some phC =>
            rcases hpcC with hRd | ⟨hW, hGC⟩
            · rw [hRd] at atPC; cases atPC
            · rw [atPC] at hW
              cases phC with
              | done => cases hGC
              | checkRet _ _ _ | ldTail _ | stSharedTail _ _ | scanRet _ _ _ | scanHead _ _ _ | stHead _ =>
                simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW; exact hW.2.1
        · rcases hI.red c1 s1 w1 with ⟨oR, hpcR, -, -, -, -⟩
          cases oR with
          | none => rw [hpcR] at atPC; cases atPC
          | some phR =>
            rcases hpcR with hRd | ⟨hW, hGR⟩
            · rw [hRd] at atPC; cases atPC
            · rw [atPC] at hW
              cases phR with
              | done => cases hGR
              | loadSH _ _ _ _ => simp only [genRedWaitingGuard] at hGR; simp only [genRedNext, hGR, and_self, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW; exact hW.2.1
              | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ _ | storeOut _ _ _ _ | storeWH _ _ _ | retire =>
                simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW; exact hW.2.1
      subst htNil
      have hPut : ∀ m p v, L.cells.put m p v = m.putCell p v := fun _ _ _ => rfl
      -- Helper: if `final.mem.cell pWR = u.mem.cell pWR` and `a ≠ aRed`, `hRet1` lifts immediately!
      have hLiftRet : ∀ (hMem : final.mem.cell pWR = u.mem.cell pWR) (hNeRed : a ≠ aRed),
          (readNatCell (final.mem.cell pWR) = 1 →
            ∃ i < final.history.length, final.history[i]? = some retOcc ∧
              ∀ k z, i < k → final.history[k]? = some z → z.program? = some aRed → z.event? = none) := by
        intro hMem hNeRed h1
        rw [hMem] at h1
        obtain ⟨i, hi, hix, hAfter⟩ := hRet1 h1
        cases hevs with | @cons _ _ _ _ _ _ _ _ _ _ _ hfire hrest =>
          cases hrest
          refine ⟨i, by simp; omega, by rw [List.getElem?_append_left hi]; exact hix, fun k z hik hkz hpz => ?_⟩
          rcases genGetElem?_snoc_cases hkz with ⟨_, hkz'⟩ | ⟨_, rfl⟩
          · exact hAfter k z hik hkz' hpz
          · simp only [Occurrence.program?, Option.some.injEq] at hpz; exact absurd hpz hNeRed
      -- Helper: if `a ≠ aCoord` and `a ≠ aRed`, `hDonePair` and `hCRPair` lift immediately!
      have hLiftCoord : ∀ (hMemWR : ∀ w : Fin G.numRedWarps, final.mem.cell (extWarpRetired 0 0 w.val) = u.mem.cell (extWarpRetired 0 0 w.val))
          (hNeCoord : a ≠ aCoord) (hNeRed : a ≠ aRed),
          ((∀ w : Fin G.numRedWarps, readNatCell (final.mem.cell (extWarpRetired 0 0 w.val)) = 1) ∧
            (∃ oC : Option GenCoordPhase, match oC with | none => Function.update u.pc a (some (.ready (k vals))) aCoord = none | some .done => Function.update u.pc a (some (.ready (k vals))) aCoord = some (.ready (.coord .done)) | _ => False) →
            HasPair final.history) ∧
          (∀ lh w ar, (Function.update u.pc a (some (.ready (k vals))) aCoord = some (.ready (.coord (.checkRet lh w ar))) ∨
              Function.update u.pc a (some (.ready (k vals))) aCoord = (genCoordNext G hr cp wrp c0 r0 r0 (.checkRet lh w ar)).cursor) →
            ar = true → 0 < w → HasPair final.history) := by
        intro hMemWR hNeCoord hNeRed
        cases hevs with | @cons _ _ _ _ _ _ _ _ _ _ _ _ hrest =>
          cases hrest
          refine ⟨fun ⟨hAll, oC, hoC⟩ => ?_, fun lh w ar hpc har hw => ?_⟩
          · exact hLiftPairNeRed (hDonePair ⟨fun w' => by rw [← hMemWR w']; exact hAll w', oC, by
              cases oC with
              | none => simpa [Function.update_of_ne hNeCoord.symm] using hoC
              | some ph0 => cases ph0 with | done => simpa [Function.update_of_ne hNeCoord.symm] using hoC | _ => cases hoC⟩)
              (by simp [Occurrence.program?, hNeRed])
          · exact hLiftPairNeRed (hCRPair lh w ar
              (hpc.elim (fun h => Or.inl (by simpa [Function.update_of_ne hNeCoord.symm] using h))
                (fun h => Or.inr (by simpa [Function.update_of_ne hNeCoord.symm] using h))) har hw)
              (by simp [Occurrence.program?, hNeRed])
      rcases gen_start_isSome_cases G hStartSome with ⟨c1, s1, d1, rfl⟩ | ⟨c1, s1, d1, rfl⟩ | ⟨c1, s1, w1, rfl⟩
      · -- Sender fires: never touches `warp_retired`, `a ≠ aRed`, `a ≠ aCoord`
        have hMemWR : ∀ w : Fin G.numRedWarps, final.mem.cell (extWarpRetired 0 0 w.val) = u.mem.cell (extWarpRetired 0 0 w.val) := by
          intro w
          rcases hI.sender c1 s1 d1 with ⟨oS, hpcS, -, -⟩
          cases oS with
          | none => rw [hpcS] at atPC; cases atPC
          | some phS =>
            rcases hpcS with hRd | ⟨hW, hGS⟩
            · rw [hRd] at atPC; cases atPC
            · rw [atPC] at hW
              cases phS with
              | waitRoom b => simp only [genSenderWaitingGuard] at hGS; simp only [genSenderNext, hGS, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW; obtain ⟨rfl, -, rfl⟩ := hW; cases hevs with | cons _ _ _ hf hr => cases hr; cases hf; rfl
              | loadSrc _ _ _ => simp only [genSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW; obtain ⟨rfl, -, rfl⟩ := hW; cases hevs with | cons _ _ _ hf hr => cases hr; cases hf; rfl
              | storeSlot _ _ _ _ | pubTail _ => simp only [genSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW; obtain ⟨rfl, -, rfl⟩ := hW; cases hevs with | cons _ _ _ hf hr => cases hr; cases hf; rw [hPut]; exact putCell_ne_region u.mem _ (by simp [extWarpRetired, extChannelSlot, extChannelTail])
        have hLC := hLiftCoord hMemWR (extSenderAgent_ne_coord _ _ _ _ _ _) (extSenderAgent_ne_red _ _ _ _ _ _)
        exact ⟨hLiftRet (hMemWR w0) (extSenderAgent_ne_red _ _ _ _ _ _), hLC.1, hLC.2⟩
      · -- Coordinator fires: never modifies `warp_retired`, `a ≠ aRed`!
        have hMemWR : ∀ w : Fin G.numRedWarps, final.mem.cell (extWarpRetired 0 0 w.val) = u.mem.cell (extWarpRetired 0 0 w.val) := by
          intro w
          rcases hI.coord c1 s1 d1 with ⟨oC, hpcC, -⟩
          cases oC with
          | none => rw [hpcC] at atPC; cases atPC
          | some phC =>
            rcases hpcC with hRd | ⟨hW, hGC⟩
            · rw [hRd] at atPC; cases atPC
            · rw [atPC] at hW
              cases phC with
              | done => cases hGC
              | checkRet _ _ _ | ldTail _ | scanRet _ _ _ | scanHead _ _ _ =>
                simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW; obtain ⟨rfl, -, rfl⟩ := hW; cases hevs with | cons _ _ _ hf hr => cases hr; cases hf; rfl
              | stSharedTail _ _ | stHead _ =>
                simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW; obtain ⟨rfl, -, rfl⟩ := hW; cases hevs with | cons _ _ _ hf hr => cases hr; cases hf; rw [hPut]; exact putCell_ne_region u.mem _ (by simp [extWarpRetired, extSharedTail, extChannelHead])
        by_cases hEqC : c1 = c0 ∧ s1 = r0 ∧ d1 = r0
        · rcases hEqC with ⟨rfl, rfl, rfl⟩
          refine ⟨hLiftRet (hMemWR w0) (extCoordAgent_ne_red _ _ _ _ _ _), ?_, ?_⟩
          · -- Only `checkRet lh w ar` can transition `aCoord` to `.done`!
            rintro ⟨_, oC, hoC⟩
            rcases hI.coord c0 r0 r0 with ⟨oC', hpcC', hBodyC'⟩
            cases oC' with
            | none => rw [hpcC'] at atPC; cases atPC
            | some phC =>
              rcases hpcC' with hRd | ⟨hW, hGC⟩
              · rw [hRd] at atPC; cases atPC
              · rw [atPC] at hW
                cases phC with
                | done => cases hGC
                | checkRet lh w ar =>
                  simp only [genCoordNext, hFlagOr, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                  obtain ⟨rfl, -, rfl⟩ := hW
                  cases hevs with | cons _ _ _ hf hr =>
                    cases hr; cases hf
                    have hIsDone : ¬ (w + 1 < G.numRedWarps) ∧ (ar && decide (readNatCellOpt (some (u.mem.cell (extWarpRetired 0 0 w))) ≠ 0)) = true := by
                      cases oC with
                      | none => dsimp only [aCoord, c0, r0] at hoC; simp [Function.update_self] at hoC
                      | some ph0 =>
                        cases ph0 with
                        | done =>
                          dsimp only [aCoord, c0, r0] at hoC
                          simp only [Function.update_self, Option.some.injEq, Cursor.ready.injEq, List.head?_cons, Option.join_some] at hoC
                          by_cases hltW : w + 1 < G.numRedWarps
                          · simp [hltW] at hoC
                          · simp only [hltW, ↓reduceIte] at hoC
                            split_ifs at hoC with hTrue
                            · exact ⟨hltW, hTrue⟩
                            · cases hoC
                        | _ => cases hoC
                    have hArT : ar = true := (Bool.and_eq_true _ _ |>.mp hIsDone.2).1
                    by_cases hw0 : w = 0
                    · subst hw0
                      obtain ⟨rVal, hRC⟩ := hI.mem_wr c0 r0 w0
                      dsimp only [c0, r0, w0] at hRC
                      have hNZ : rVal ≠ 0 := by
                        have h2 := (Bool.and_eq_true _ _ |>.mp hIsDone.2).2
                        simp [hRC] at h2; exact h2
                      have hWR1 : readNatCell (u.mem.cell pWR) = 1 := by
                        obtain ⟨oR, -, hRet0, -, -, -⟩ := hI.red c0 r0 w0
                        dsimp only [c0, r0, w0] at hRet0
                        rw [hRC, readNatCell_of_nat] at hRet0
                        dsimp only [pWR]; rw [hRC, readNatCell_of_nat]
                        cases oR with | none => exact hRet0 | some ph => cases ph <;> (dsimp only at hRet0; omega)
                      obtain ⟨i, hi, hix, hAfter⟩ := hRet1 hWR1
                      refine ⟨i, u.history.length, hi, by rw [List.getElem?_append_left hi]; exact hix,
                        by simp [ldOcc, aCoord, pWR, c0, r0], fun k z hik hkz hpz => ?_⟩
                      rcases genGetElem?_snoc_cases hkz with ⟨_, hkz'⟩ | ⟨_, rfl⟩
                      · exact hAfter k z hik hkz' hpz
                      · simp only [Occurrence.program?, Option.some.injEq, aRed, c0, r0] at hpz
                        exact absurd hpz (extCoordAgent_ne_red 0 0 0 0 0 0)
                    · exact hLiftPairNeRed (hCRPair lh w ar (Or.inr (by simpa [aCoord, genCoordNext, hFlagOr, Next.cursor] using atPC)) hArT (by omega))
                        (by simp [Occurrence.program?, aRed, c0, r0, extCoordAgent_ne_red])
                | ldTail _ | stSharedTail _ _ | stHead _ =>
                  simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                  obtain ⟨rfl, -, rfl⟩ := hW
                  cases hevs with | cons _ _ _ hf hr =>
                    cases hr; cases hf
                    cases oC with
                    | none => dsimp only [aCoord, c0, r0] at hoC; simp [Function.update_self] at hoC
                    | some ph0 =>
                      cases ph0 with
                      | done => dsimp only [aCoord, c0, r0] at hoC; simp [Function.update_self] at hoC
                      | _ => cases hoC
                | scanRet _ _ minH =>
                  simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                  obtain ⟨rfl, -, rfl⟩ := hW
                  cases hevs with | cons _ _ _ hf hr =>
                    cases hr; cases hf
                    cases oC with
                    | none => dsimp only [aCoord, c0, r0] at hoC; simp [Function.update_self] at hoC
                    | some ph0 =>
                      cases ph0 with
                      | done =>
                        dsimp only [aCoord, c0, r0] at hoC
                        simp only [Function.update_self, Option.some.injEq, Cursor.ready.injEq] at hoC
                        split_ifs at hoC
                        · cases hoC
                        · unfold genCoordAdvanceScan at hoC
                          split_ifs at hoC
                          · cases hoC
                          · cases minH with
                            | none => cases hoC
                            | some _ => dsimp only at hoC; split_ifs at hoC <;> cases hoC
                      | _ => cases hoC
                | scanHead _ _ minH =>
                  simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                  obtain ⟨rfl, -, rfl⟩ := hW
                  cases hevs with | cons _ _ _ hf hr =>
                    cases hr; cases hf
                    cases oC with
                    | none => dsimp only [aCoord, c0, r0] at hoC; simp [Function.update_self] at hoC
                    | some ph0 =>
                      cases ph0 with
                      | done =>
                        dsimp only [aCoord, c0, r0] at hoC
                        simp only [Function.update_self, Option.some.injEq, Cursor.ready.injEq] at hoC
                        unfold genCoordAdvanceScan at hoC
                        split_ifs at hoC
                        · cases hoC
                        · cases minH <;> (dsimp only at hoC; split_ifs at hoC <;> cases hoC)
                      | _ => cases hoC
          · -- Only `checkRet lh w ar` can transition `aCoord` to `checkRet lh' w' true` with `0 < w'`!
            intro lh' w' ar' hpc' har' hw'
            rcases hI.coord c0 r0 r0 with ⟨oC', hpcC', -⟩
            cases oC' with
            | none => rw [hpcC'] at atPC; cases atPC
            | some phC =>
              rcases hpcC' with hRd | ⟨hW, hGC⟩
              · rw [hRd] at atPC; cases atPC
              · rw [atPC] at hW
                cases phC with
                | done => cases hGC
                | checkRet lh w ar =>
                  simp only [genCoordNext, hFlagOr, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                  obtain ⟨rfl, -, rfl⟩ := hW
                  cases hevs with | cons _ _ _ hf hr =>
                    cases hr; cases hf
                    have hPCeq : w' = w + 1 ∧ (ar && decide (readNatCellOpt (some (u.mem.cell (extWarpRetired 0 0 w))) ≠ 0)) = true := by
                      rcases hpc' with h1 | h2
                      · dsimp only [aCoord, c0, r0] at h1
                        simp only [Function.update_self, Option.some.injEq, Cursor.ready.injEq, List.head?_cons, Option.join_some] at h1
                        by_cases hltW : w + 1 < G.numRedWarps
                        · simp only [hltW, ↓reduceIte, GenCombinePC.coord.injEq, GenCoordPhase.checkRet.injEq] at h1
                          exact ⟨h1.2.1.symm, h1.2.2.trans har'⟩
                        · simp only [hltW, ↓reduceIte] at h1; split_ifs at h1 <;> cases h1
                      · dsimp only [aCoord, c0, r0] at h2
                        simp only [Function.update_self] at h2; simp [genCoordNext, Next.cursor] at h2
                    have hArT : ar = true := (Bool.and_eq_true _ _ |>.mp hPCeq.2).1
                    by_cases hw0 : w = 0
                    · subst hw0
                      obtain ⟨rVal, hRC⟩ := hI.mem_wr c0 r0 w0
                      dsimp only [c0, r0, w0] at hRC
                      have hNZ : rVal ≠ 0 := by
                        have h2 := (Bool.and_eq_true _ _ |>.mp hPCeq.2).2
                        simp [hRC] at h2; exact h2
                      have hWR1 : readNatCell (u.mem.cell pWR) = 1 := by
                        obtain ⟨oR, -, hRet0, -, -, -⟩ := hI.red c0 r0 w0
                        dsimp only [c0, r0, w0] at hRet0
                        rw [hRC, readNatCell_of_nat] at hRet0
                        dsimp only [pWR]; rw [hRC, readNatCell_of_nat]
                        cases oR with | none => exact hRet0 | some ph => cases ph <;> (dsimp only at hRet0; omega)
                      obtain ⟨i, hi, hix, hAfter⟩ := hRet1 hWR1
                      refine ⟨i, u.history.length, hi, by rw [List.getElem?_append_left hi]; exact hix,
                        by simp [ldOcc, aCoord, pWR, c0, r0], fun k z hik hkz hpz => ?_⟩
                      rcases genGetElem?_snoc_cases hkz with ⟨_, hkz'⟩ | ⟨_, rfl⟩
                      · exact hAfter k z hik hkz' hpz
                      · simp only [Occurrence.program?, Option.some.injEq, aRed, c0, r0] at hpz
                        exact absurd hpz (extCoordAgent_ne_red 0 0 0 0 0 0)
                    · exact hLiftPairNeRed (hCRPair lh w ar (Or.inr (by simpa [aCoord, genCoordNext, hFlagOr, Next.cursor] using atPC)) hArT (by omega))
                        (by simp [Occurrence.program?, aRed, c0, r0, extCoordAgent_ne_red])
                | ldTail _ | stSharedTail _ _ | stHead _ =>
                  simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                  obtain ⟨rfl, -, rfl⟩ := hW
                  cases hevs with | cons _ _ _ hf hr =>
                    cases hr; cases hf
                    rcases hpc' with h1 | h2
                    · dsimp only [aCoord, c0, r0] at h1; simp [Function.update_self] at h1; try omega
                    · dsimp only [aCoord, c0, r0] at h2; simp only [Function.update_self] at h2; simp [genCoordNext, Next.cursor] at h2
                | scanRet _ _ minH =>
                  simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                  obtain ⟨rfl, -, rfl⟩ := hW
                  cases hevs with | cons _ _ _ hf hr =>
                    cases hr; cases hf
                    rcases hpc' with h1 | h2
                    · dsimp only [aCoord, c0, r0] at h1
                      simp only [Function.update_self, Option.some.injEq, Cursor.ready.injEq] at h1
                      split_ifs at h1
                      · cases h1
                      · unfold genCoordAdvanceScan at h1
                        split_ifs at h1
                        · cases h1
                        · cases minH with
                          | none => simp at h1; omega
                          | some _ => dsimp only at h1; split_ifs at h1 <;> (simp at h1; try omega)
                    · dsimp only [aCoord, c0, r0] at h2; simp only [Function.update_self] at h2; simp [genCoordNext, Next.cursor] at h2
                | scanHead _ _ minH =>
                  simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                  obtain ⟨rfl, -, rfl⟩ := hW
                  cases hevs with | cons _ _ _ hf hr =>
                    cases hr; cases hf
                    rcases hpc' with h1 | h2
                    · dsimp only [aCoord, c0, r0] at h1
                      simp only [Function.update_self, Option.some.injEq, Cursor.ready.injEq] at h1
                      unfold genCoordAdvanceScan at h1
                      split_ifs at h1
                      · cases h1
                      · cases minH <;> (dsimp only at h1; split_ifs at h1 <;> (simp at h1; try omega))
                    · dsimp only [aCoord, c0, r0] at h2; simp only [Function.update_self] at h2; simp [genCoordNext, Next.cursor] at h2
        · have hne : extCoordAgent c1.val s1.val d1.val ≠ aCoord := fun hA =>
            hEqC (by obtain ⟨h1, h2, h3⟩ := extCoordAgent_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
          have hLC := hLiftCoord hMemWR hne (extCoordAgent_ne_red _ _ _ _ _ _)
          exact ⟨hLiftRet (hMemWR w0) (extCoordAgent_ne_red _ _ _ _ _ _), hLC.1, hLC.2⟩
      · -- Reduction warp `(c1, s1, w1)` fires!
        have hNeCoord := (extCoordAgent_ne_red 0 0 0 c1.val s1.val w1.val).symm
        rcases hI.red c1 s1 w1 with ⟨oR, hpcR, hRetR, -, -, -⟩
        cases oR with
        | none => rw [hpcR] at atPC; cases atPC
        | some phR =>
          rcases hpcR with hRd | ⟨hW, hGR⟩
          · rw [hRd] at atPC; cases atPC
          · rw [atPC] at hW
            have hNonRetire : (∀ w : Fin G.numRedWarps, final.mem.cell (extWarpRetired 0 0 w.val) = u.mem.cell (extWarpRetired 0 0 w.val)) →
                readNatCell (u.mem.cell (extWarpRetired c1.val s1.val w1.val)) = 0 →
                RetHistInv { mem := final.mem, history := final.history, pending := final.pending, pc := Function.update u.pc (extRedAgent c1.val s1.val w1.val) (some (.ready (k vals))) } := by
              intro hMemWR hZero
              by_cases hEqR : c1 = c0 ∧ s1 = r0 ∧ w1 = w0
              · rcases hEqR with ⟨rfl, rfl, rfl⟩
                refine ⟨fun h1 => (by dsimp only [pWR] at h1; rw [hMemWR w0] at h1; dsimp only [c0, r0, w0] at hZero h1; rw [hZero] at h1; cases h1),
                  fun ⟨hAll, _⟩ => (by have h1 := hAll w0; rw [hMemWR w0] at h1; dsimp only [c0, r0, w0] at hZero h1; rw [hZero] at h1; cases h1),
                  fun lh w ar hpc har hw => ?_⟩
                exfalso
                have h1 := hCR_implies_wr1
                  (hpc.elim (fun h => Or.inl (by simpa [Function.update_of_ne hNeCoord.symm] using h))
                    (fun h => Or.inr (by simpa [Function.update_of_ne hNeCoord.symm] using h))) har hw
                rw [hZero] at h1; cases h1
              · have hneA : extRedAgent c1.val s1.val w1.val ≠ aRed := fun hA =>
                  hEqR (by obtain ⟨h1, h2, h3⟩ := extRedAgent_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                have hLC := hLiftCoord hMemWR hNeCoord hneA
                exact ⟨hLiftRet (hMemWR w0) hneA, hLC.1, hLC.2⟩
            cases phR with
            | done => cases hGR
            | retire =>
              simp only [genRedNext, hFlagOr, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              obtain ⟨rfl, -, rfl⟩ := hW
              cases hevs with | cons _ _ _ hf hr =>
                cases hr; cases hf
                by_cases hEqR : c1 = c0 ∧ s1 = r0 ∧ w1 = w0
                · rcases hEqR with ⟨rfl, rfl, rfl⟩
                  refine ⟨fun _ => ⟨u.history.length, by simp, by simp [retOcc, aRed, pWR, c0, r0, w0],
                    fun k _ hik hk => by have hlt := (List.getElem?_eq_some_iff.mp hk).1; simp at hlt; omega⟩, ?_, ?_⟩
                  · rintro ⟨_, oC, hoC⟩
                    exfalso
                    rcases hI.coord c0 r0 r0 with ⟨oC', hpcC', hBodyC'⟩
                    dsimp only [c0, r0] at hpcC' hBodyC'
                    have hAllU : readNatCell (u.mem.cell pWR) = 1 := by
                      cases oC with
                      | none =>
                        dsimp only [aCoord] at hoC
                        rw [Function.update_of_ne hNeCoord.symm] at hoC
                        cases oC' with
                        | none => exact hBodyC' w0
                        | some phC =>
                          rcases hpcC' with h1 | ⟨h2, hG⟩
                          · rw [hoC] at h1; cases h1
                          · rw [hoC] at h2; cases phC with | done => cases hG | _ => simp [genCoordNext, Next.cursor] at h2
                      | some ph0 =>
                        cases ph0 with
                        | done =>
                          dsimp only [aCoord] at hoC
                          rw [Function.update_of_ne hNeCoord.symm] at hoC
                          cases oC' with
                          | none => rw [hoC] at hpcC'; cases hpcC'
                          | some phC =>
                            rcases hpcC' with h1 | ⟨h2, hG⟩
                            · rw [hoC] at h1; injection h1 with e1; injection e1 with e2; injection e2 with e3; subst e3; exact hBodyC' w0
                            · rw [hoC] at h2; cases phC with | done => cases hG | _ => simp [genCoordNext, Next.cursor] at h2
                        | _ => cases hoC
                    dsimp only [c0, r0, w0] at hRetR; dsimp only [pWR] at hAllU
                    rw [hRetR] at hAllU; cases hAllU
                  · intro lh w ar hpc har hw
                    exfalso
                    have h1 := hCR_implies_wr1
                      (hpc.elim (fun h => Or.inl (by simpa [Function.update_of_ne hNeCoord.symm] using h))
                        (fun h => Or.inr (by simpa [Function.update_of_ne hNeCoord.symm] using h))) har hw
                    rw [hRetR] at h1; cases h1
                · have hneP : pWR ≠ extWarpRetired c1.val s1.val w1.val := fun hA =>
                    hEqR (by obtain ⟨h1, h2, h3⟩ := extWarpRetired_inj hA; exact ⟨Fin.ext h1.symm, Fin.ext h2.symm, Fin.ext h3.symm⟩)
                  have hneA : extRedAgent c1.val s1.val w1.val ≠ aRed := fun hA =>
                    hEqR (by obtain ⟨h1, h2, h3⟩ := extRedAgent_inj hA; exact ⟨Fin.ext h1, Fin.ext h2, Fin.ext h3⟩)
                  refine ⟨?_, ?_, ?_⟩
                  · intro h1
                    dsimp only at h1; rw [hPut, DistState.cell_putCell_ne _ hneP] at h1
                    obtain ⟨i, hi, hix, hAfter⟩ := hRet1 h1
                    refine ⟨i, by simp; omega, by rw [List.getElem?_append_left hi]; exact hix, fun k z hik hkz hpz => ?_⟩
                    rcases genGetElem?_snoc_cases hkz with ⟨_, hkz'⟩ | ⟨_, rfl⟩
                    · exact hAfter k z hik hkz' hpz
                    · simp only [Occurrence.program?, Option.some.injEq] at hpz; exact absurd hpz hneA
                  · rintro ⟨_, oC, hoC⟩
                    have hAllU : ∀ w : Fin G.numRedWarps, readNatCell (u.mem.cell (extWarpRetired 0 0 w.val)) = 1 := by
                      rcases hI.coord c0 r0 r0 with ⟨oC', hpcC', hBodyC'⟩
                      dsimp only [c0, r0] at hpcC' hBodyC'
                      cases oC with
                      | none =>
                        dsimp only [aCoord] at hoC
                        rw [Function.update_of_ne hNeCoord.symm] at hoC
                        cases oC' with
                        | none => exact hBodyC'
                        | some phC =>
                          rcases hpcC' with h1 | ⟨h2, hG⟩
                          · rw [hoC] at h1; cases h1
                          · rw [hoC] at h2; cases phC with | done => cases hG | _ => simp [genCoordNext, Next.cursor] at h2
                      | some ph0 =>
                        cases ph0 with
                        | done =>
                          dsimp only [aCoord] at hoC
                          rw [Function.update_of_ne hNeCoord.symm] at hoC
                          cases oC' with
                          | none => rw [hoC] at hpcC'; cases hpcC'
                          | some phC =>
                            rcases hpcC' with h1 | ⟨h2, hG⟩
                            · rw [hoC] at h1; injection h1 with e1; injection e1 with e2; injection e2 with e3; subst e3; exact hBodyC'
                            · rw [hoC] at h2; cases phC with | done => cases hG | _ => simp [genCoordNext, Next.cursor] at h2
                        | _ => cases hoC
                    exact hLiftPairNeRed (hDonePair ⟨hAllU, oC, by
                      cases oC with
                      | none => simpa [Function.update_of_ne hNeCoord.symm] using hoC
                      | some ph0 => cases ph0 with | done => simpa [Function.update_of_ne hNeCoord.symm] using hoC | _ => cases hoC⟩)
                      (by simp [Occurrence.program?, hneA])
                  · intro lh w ar hpc har hw
                    exact hLiftPairNeRed (hCRPair lh w ar
                      (hpc.elim (fun h => Or.inl (by simpa [Function.update_of_ne hNeCoord.symm] using h))
                        (fun h => Or.inr (by simpa [Function.update_of_ne hNeCoord.symm] using h))) har hw)
                      (by simp [Occurrence.program?, hneA])
            | loadSH _ _ _ _ =>
              refine hNonRetire (fun _ => ?_) hRetR
              simp only [genRedWaitingGuard] at hGR
              simp only [genRedNext, hGR, and_self, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              obtain ⟨rfl, -, rfl⟩ := hW; cases hevs with | cons _ _ _ hf hr => cases hr; cases hf; rfl
            | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ _ =>
              refine hNonRetire (fun _ => ?_) hRetR
              simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              obtain ⟨rfl, -, rfl⟩ := hW; cases hevs with | cons _ _ _ hf hr => cases hr; cases hf; rfl
            | storeOut _ _ _ _ | storeWH _ _ _ =>
              refine hNonRetire (fun _ => ?_) hRetR
              simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              obtain ⟨rfl, -, rfl⟩ := hW; cases hevs with | cons _ _ _ hf hr => cases hr; cases hf; rw [hPut]; exact putCell_ne_region u.mem _ (by simp [extWarpRetired, extRecvOut, extWarpHead])
  -- Run `RetHistInv` along a complete run (which EXISTS under `hCap`!)
  have hRunInv : ∀ {u w : Config GenCombinePC} {sc : Schedule},
      GenExecInv G back hr cp wrp σ₀ u → RetHistInv u → Run L u sc w → RetHistInv w := by
    intro u w sc hI hRH hRun
    induction hRun with
    | nil => exact hRH
    | cons hst _ ih => exact ih (genExecInv_step hRL hI hst) (hStepInv hI hRH hst)
  have hInitRH : RetHistInv (L.initial σ₀) := by
    refine ⟨fun h1 => by have h0 := hST.warpRetired c0 r0 w0; dsimp only [c0, r0, w0] at h0; simp [L, Launch.initial, pWR, h0] at h1,
      fun ⟨hAll, _⟩ => by have h1 := hAll w0; have h0 := hST.warpRetired c0 r0 w0; dsimp only [c0, r0, w0] at h0 h1; simp [L, Launch.initial, h0] at h1,
      fun lh w ar hpc _ hw => by
        rcases hpc with h1 | h2
        · simp [L, Launch.initial, generalCombineS4LaunchWith, generalCombineStart, aCoord, extCoordAgent, extRecvCta] at h1; omega
        · simp [L, Launch.initial, generalCombineS4LaunchWith, generalCombineStart, aCoord, extCoordAgent, extRecvCta,
            genCoordNext, Next.cursor] at h2⟩
  intro hDRF
  obtain ⟨sched, f, hRun, hComp⟩ :=
    generalCombineS4_canCompleteFromEveryPrefix G back hr cp wrp σ₀ hCap hAN hRL hST [] _ (.nil _)
  have hExecF := genExecInv_run hAN hRL hST hRun
  have hSoundF := genSoundInv_run G hr cp wrp true σ₀ hRun
  have hRHF := hRunInv (genExecInv_initial G back hr cp wrp σ₀ hAN hST) hInitRH hRun
  have hAllRetF : ∀ w : Fin G.numRedWarps, readNatCell (f.mem.cell (extWarpRetired 0 0 w.val)) = 1 := fun w => by
    obtain ⟨oR, hpcR, hRet, -, -, -⟩ := hExecF.red c0 r0 w
    cases oR with
    | none => exact hRet
    | some ph =>
      exfalso; rcases hpcR with h1 | ⟨h2, hG⟩
      · rw [hComp.1 _] at h1; cases h1
      · rw [hComp.1 _] at h2; cases ph with
        | loadSH _ _ _ _ => simp [genRedWaitingGuard] at hG; simp [genRedNext, hG, Next.cursor] at h2
        | done => cases hG
        | _ => simp [genRedNext, Next.cursor] at h2
  obtain ⟨i, j, hij, hi, hj, hAfter⟩ := hRHF.2.1 ⟨hAllRetF, none, hComp.1 aCoord⟩
  -- Apply `gen_no_hb_out_of_pred` to `P k z := i ≤ k ∧ z.program? = some aRed`!
  have hNoHB : ¬ HB L f.history pWR i j := by
    intro hHB
    have hPj := gen_no_hb_out_of_pred (P := fun k z => i ≤ k ∧ z.program? = some aRed)
      (fun k x hk ⟨_, hpx⟩ =>
        ⟨fun ea he => (hSoundF.2.2 x (List.mem_of_getElem? hk)).2 ea.1 ea.2 he,
         fun _ _ _ hDel => by subst hDel; simp [Occurrence.program?] at hpx⟩)
      (fun k1 k2 x y hlt _ _ ⟨h1, hpx⟩ ⟨a', hpa, hpy⟩ => by
        rw [hpx] at hpa; injection hpa with hEq; subst hEq; exact ⟨by omega, hpy⟩)
      (fun k1 k2 x y a b c m hlt hk1 _ ⟨h1, hpx⟩ hax _ hrel hSync => by
        exfalso
        by_cases heq : k1 = i
        · subst heq; rw [hi] at hk1; injection hk1 with hEq; subst hEq
          have hax' : (aRed, Event.access .store pWR .plain) = a := by
            simpa only [retOcc, Occurrence.event?, Option.some.injEq] using hax
          have hEv : a.2 = Event.access .store pWR .plain := (congrArg Prod.snd hax').symm
          obtain ⟨_, m1, m2, hr1, _, hPairs⟩ := hSync
          rw [hEv, Event.releaseOf?] at hr1
          simp only [AccessKind.writes, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hr1
          rcases hr1 with ⟨-, rfl⟩
          cases m2 <;> simp [Mode.Pairs] at hPairs
        · have hNone := hAfter k1 x (by omega) hk1 hpx; rw [hNone] at hax; cases hax)
      hHB retOcc ldOcc hi hj ⟨le_refl i, rfl⟩
    simp [ldOcc, Occurrence.program?, aCoord, aRed] at hPj
    exact extCoordAgent_ne_red 0 0 0 0 0 0 hPj.2
  exact hDRF sched f hRun ⟨i, j, retOcc, ldOcc, pWR, .store, .load, .plain, .plain,
    hij, hi, hj, by simp [retOcc, Occurrence.access, Event.accesses],
    by simp [ldOcc, Occurrence.access, Event.accesses], Or.inl rfl,
    by simp [Mode.AtomicFor], hNoHB⟩

/-- **Single-change G3 negative control (`ctaSharedPlain := true`):** breaks `DRF` (`¬ DRF`). -/
theorem generalCombineS4_ctaSharedPlain_not_drf (G : GeneralCombineParams) (hN : 0 < G.n)
    (back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)) (σ₀ : DistState)
    (hCap : G.chunk + (G.numRedWarps - 1) ≤ G.cap)
    (hAN : GenAfterNotifyS4 G σ₀) (hRL : GenRowLayoutS4 G back σ₀) (hST : GenStartS4 G σ₀) :
    ¬ DRF (generalCombineS4LaunchWith G false true false true) σ₀ :=
  generalCombineS4_ctaOrWarpRetiredPlain_not_drf false true false (Or.inl rfl) G hN back σ₀ hCap hAN hRL hST

/-- **Single-change isolated `warp_retired` negative control (`warpRetiredPlain := true`):**
even with `headStoreRelaxed := false` and `ctaSharedPlain := false`, dropping ONLY `warp_retired`
accesses (`DC:245, 260, 350`) to `.plain` breaks `DRF` (`¬ DRF`). -/
theorem generalCombineS4_warpRetiredPlain_not_drf (G : GeneralCombineParams) (hN : 0 < G.n)
    (back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)) (σ₀ : DistState)
    (hCap : G.chunk + (G.numRedWarps - 1) ≤ G.cap)
    (hAN : GenAfterNotifyS4 G σ₀) (hRL : GenRowLayoutS4 G back σ₀) (hST : GenStartS4 G σ₀) :
    ¬ DRF (generalCombineS4LaunchWith G false false true true) σ₀ :=
  generalCombineS4_ctaOrWarpRetiredPlain_not_drf false false true (Or.inr rfl) G hN back σ₀ hCap hAN hRL hST

/-- **Two-flag negative control (`headStoreRelaxed := true, ctaSharedPlain := true`):** breaks `DRF`. -/
theorem generalCombineS4_twoFlag_not_drf (G : GeneralCombineParams) (hN : 0 < G.n)
    (back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)) (σ₀ : DistState)
    (hCap : G.chunk + (G.numRedWarps - 1) ≤ G.cap)
    (hAN : GenAfterNotifyS4 G σ₀) (hRL : GenRowLayoutS4 G back σ₀) (hST : GenStartS4 G σ₀) :
    ¬ DRF (generalCombineS4LaunchWith G true true false true) σ₀ :=
  generalCombineS4_ctaOrWarpRetiredPlain_not_drf true true false (Or.inl rfl) G hN back σ₀ hCap hAN hRL hST

/-- **Single-change G2(a) negative control (`headStoreRelaxed := true`):**
On any ring-reusing channel (`G.cap < G.chCount c₀ s₀ d₀`, under `hCap`), relaxing `DC:265`'s
`channel_head_idx` store from `release` to `relaxed` breaks `DRF` (`¬ DRF`) on slot `(0, 0)`! -/
theorem generalCombineS4_relaxedHead_not_drf (G : GeneralCombineParams)
    (back : Fin G.n → RankTensor G.n (Fin G.T × Fin G.hidden)) (σ₀ : DistState)
    (hCap : G.chunk + (G.numRedWarps - 1) ≤ G.cap)
    (hAN : GenAfterNotifyS4 G σ₀) (hRL : GenRowLayoutS4 G back σ₀) (hST : GenStartS4 G σ₀)
    (c₀ : Fin G.numChannels) (s₀ d₀ : Fin G.n) (hReuse : G.cap < G.chCount c₀ s₀ d₀) :
    ¬ DRF (generalCombineS4LaunchWith G true false false true) σ₀ := by
  let L := GenLW G true false false
  let p0 := extChannelSlot G.cap G.hidden c₀.val s₀.val d₀.val 0 0
  let aSend := extSenderAgent c₀.val s₀.val d₀.val
  let recvCta := extRecvCta c₀.val s₀.val
  -- Find the unique routed token `t0` with `chPos c₀ s₀ d₀ t0 = 0`, owned by warp `w0`!
  obtain ⟨t0, hLo0, hHi0, hRt0, hPos0⟩ := G.chPos_exists_routed c₀ s₀ d₀ (lt_trans G.cap_pos hReuse)
  let w0 : Fin G.numRedWarps := G.tokenWarp c₀ t0.val
  let aRed := extRedAgent c₀.val s₀.val w0.val
  let ldP0 : Occurrence := .issued aRed ⟨aRed, .access .load p0 .plain, .noValue⟩
  -- History characterization for `GenLW G true false false`:
  -- (1) Every event from CTA `recvCta` has `releaseOf? = none` OR `releaseOf?` on a `.shared recvCta` address!
  -- (2) Once `aRed` passes `loadSlot t0 d₀ 0` (i.e. `genRedCurTok > t0`, or `loadSlot t0 d₀ h0` with `0 < h0`, etc.),
  --     `ldP0` is in `history`.
  -- (3) Once sender writes `k = G.cap` (`h0 = 0`), a `store p0 .plain` by `aSend` appears AFTER `ldP0`!
  let RedLoaded0 (oR : Option GenRedPhase) : Prop :=
    match oR with
    | none | some .done | some .retire => True
    | some (.loadSH t d _ _) => t0.val < t ∨ (t = t0.val ∧ d₀.val < d)
    | some (.waitST t d _ _ _) => t0.val < t ∨ (t = t0.val ∧ d₀.val < d)
    | some (.loadSlot t d h0 _ _ _) => t0.val < t ∨ (t = t0.val ∧ (d₀.val < d ∨ (d = d₀.val ∧ 0 < h0)))
    | some (.storeOut t _ _ _) => t0.val ≤ t
    | some (.storeWH t _ _) => t0.val ≤ t
  let RedBounds (oR : Option GenRedPhase) : Prop :=
    match oR with
    | none | some .done | some .retire => True
    | some (.loadSH t d _ sh) =>
      G.chTokenStart c₀ ≤ t ∧ t < G.chTokenEnd c₀ ∧ (t - G.chTokenStart c₀) % G.numRedWarps = w0.val ∧
      d < G.n ∧ (t < t0.val → d₀.val < d → nextHead (sh d₀.val) = 0)
    | some (.waitST t d _ sh e) =>
      G.chTokenStart c₀ ≤ t ∧ t < G.chTokenEnd c₀ ∧ (t - G.chTokenStart c₀) % G.numRedWarps = w0.val ∧
      d < G.n ∧ (t < t0.val → d₀.val < d → nextHead (sh d₀.val) = 0) ∧ (t = t0.val → d = d₀.val → e = 0)
    | some (.loadSlot t d h0 _ sh e) =>
      G.chTokenStart c₀ ≤ t ∧ t < G.chTokenEnd c₀ ∧ (t - G.chTokenStart c₀) % G.numRedWarps = w0.val ∧
      d < G.n ∧ h0 < G.hidden ∧ (t < t0.val → d₀.val < d → nextHead (sh d₀.val) = 0) ∧ (t = t0.val → d = d₀.val → e = 0)
    | some (.storeOut t h0 _ sh) =>
      G.chTokenStart c₀ ≤ t ∧ t < G.chTokenEnd c₀ ∧ (t - G.chTokenStart c₀) % G.numRedWarps = w0.val ∧
      h0 < G.hidden ∧ (t < t0.val → nextHead (sh d₀.val) = 0)
    | some (.storeWH t d sh) =>
      G.chTokenStart c₀ ≤ t ∧ t < G.chTokenEnd c₀ ∧ (t - G.chTokenStart c₀) % G.numRedWarps = w0.val ∧
      d < G.n ∧ (t < t0.val → nextHead (sh d₀.val) = 0)
  let SenderWroteCap (oS : Option GenSenderPhase) : Prop :=
    match oS with
    | none => True
    | some (.waitRoom b) => G.cap < min (b * G.chunk) (G.chCount c₀ s₀ d₀)
    | some (.loadSrc _ k h0) => G.cap < k ∨ (k = G.cap ∧ 0 < h0)
    | some (.storeSlot _ k h0 _) => G.cap < k ∨ (k = G.cap ∧ 0 < h0)
    | some (.pubTail b) => G.cap < G.chChunkEnd c₀ s₀ d₀ b
  let SenderBounds (mem : DistState) (oS : Option GenSenderPhase) : Prop :=
    match oS with
    | none | some (.waitRoom _) => True
    | some (.loadSrc b k h0) =>
      k < G.chChunkEnd c₀ s₀ d₀ b ∧ h0 < G.hidden ∧
      G.chChunkEnd c₀ s₀ d₀ b ≤ readNatCell (mem.cell (extChannelHead c₀.val s₀.val d₀.val)) + G.cap
    | some (.storeSlot b k h0 _) =>
      k < G.chChunkEnd c₀ s₀ d₀ b ∧ h0 < G.hidden ∧
      G.chChunkEnd c₀ s₀ d₀ b ≤ readNatCell (mem.cell (extChannelHead c₀.val s₀.val d₀.val)) + G.cap
    | some (.pubTail b) =>
      G.chChunkEnd c₀ s₀ d₀ b ≤ readNatCell (mem.cell (extChannelHead c₀.val s₀.val d₀.val)) + G.cap
  let HasReusePair (h : List Occurrence) : Prop :=
    ∃ (i j : Nat) (v : ℝ), i < j ∧ h[i]? = some ldP0 ∧
      h[j]? = some (Occurrence.issued aSend ⟨aSend, .access .store p0 .plain, .store (MemCell.real v)⟩)
  let ReuseInv (cfg : Config GenCombinePC) : Prop :=
    (∀ x ∈ cfg.history, ∀ a ev c m, x.event? = some (a, ev) → a.cta? = some recvCta →
      ev.releaseOf? = some (c, m) → m = .plain ∨ m = .atomic .sys .relaxed ∨ m = .atomic .cta .release) ∧
    (∀ x ∈ cfg.history, (∀ a, x.program? = some a → x.owner = a) ∧ (∀ b tr st, x ≠ .delivered b tr st)) ∧
    ((0 < readNatCell (cfg.mem.cell (extWarpHead c₀.val s₀.val w0.val d₀.val)) ∨
        readNatCell (cfg.mem.cell (extWarpRetired c₀.val s₀.val w0.val)) = 1) →
      ∃ i < cfg.history.length, cfg.history[i]? = some ldP0) ∧
    (∃ oR, (match oR with
        | none => cfg.pc aRed = none
        | some ph => cfg.pc aRed = some (.ready (.red ph)) ∨
          (cfg.pc aRed = (genRedNext G false false c₀ s₀ w0 ph).cursor ∧ genRedWaitingGuard G c₀ ph)) ∧
      RedBounds oR ∧ (RedLoaded0 oR → ∃ i < cfg.history.length, cfg.history[i]? = some ldP0)) ∧
    (∃ oS, (match oS with
        | none => cfg.pc aSend = none
        | some ph => cfg.pc aSend = some (.ready (.sender ph)) ∨
          (cfg.pc aSend = (genSenderNext G c₀ s₀ d₀ ph).cursor ∧ genSenderWaitingGuard G c₀ s₀ d₀ ph)) ∧
      SenderBounds cfg.mem oS ∧ (SenderWroteCap oS → HasReusePair cfg.history))
  have hStepTok : ∀ t, G.chTokenStart c₀ ≤ t → t < t0.val →
      (t - G.chTokenStart c₀) % G.numRedWarps = w0.val → t + G.numRedWarps ≤ t0.val := by
    intro t hLo hLt hMod
    have hMod0 : (t0.val - G.chTokenStart c₀) % G.numRedWarps = w0.val := rfl
    have hDiv1 := Nat.div_add_mod (t0.val - G.chTokenStart c₀) G.numRedWarps
    have hDiv0 := Nat.div_add_mod (t - G.chTokenStart c₀) G.numRedWarps
    have hQ : (t - G.chTokenStart c₀) / G.numRedWarps < (t0.val - G.chTokenStart c₀) / G.numRedWarps := by
      by_contra hle
      have hM := Nat.mul_le_mul_left G.numRedWarps (show (t0.val - G.chTokenStart c₀) / G.numRedWarps ≤ (t - G.chTokenStart c₀) / G.numRedWarps by omega)
      omega
    have hM := Nat.mul_le_mul_left G.numRedWarps (show (t - G.chTokenStart c₀) / G.numRedWarps + 1 ≤ (t0.val - G.chTokenStart c₀) / G.numRedWarps by omega)
    rw [Nat.mul_add, Nat.mul_one] at hM; omega
  have hLiftLd : ∀ {h : List Occurrence} {occ : Occurrence},
      (∃ i < h.length, h[i]? = some ldP0) → ∃ i < (h ++ [occ]).length, (h ++ [occ])[i]? = some ldP0 := by
    rintro h occ ⟨i, hi, hix⟩
    exact ⟨i, by simp; omega, by rw [List.getElem?_append_left hi]; exact hix⟩
  have hLiftPair : ∀ {h : List Occurrence} {occ : Occurrence},
      HasReusePair h → HasReusePair (h ++ [occ]) := by
    rintro h occ ⟨i, j, v, hij, hi, hj⟩
    have hjLt := (List.getElem?_eq_some_iff.mp hj).1
    exact ⟨i, j, v, hij, by rw [List.getElem?_append_left (Nat.lt_trans hij hjLt)]; exact hi,
      by rw [List.getElem?_append_left hjLt]; exact hj⟩
  have hInvStep : ∀ {u v : Config GenCombinePC} {ch : Choice},
      GenExecInv G back true false false σ₀ u → ReuseInv u → step L u ch v → ReuseInv v := by
    intro u v ch hI hRI hst
    rcases hRI with ⟨hNoSysRel, hOwn, hWHLd0, ⟨oR, hpcR, hBR, hLd0⟩, ⟨oS, hpcS, hBS, hPair⟩⟩
    cases hst with
    | @deliver pre post o _ _ hEq => rw [hI.pending_nil] at hEq; cases pre <;> cases hEq
    | @segment a pc seg mem atPC hseg _ _ hrun =>
      have : seg = Protocol.idleSegment a := hseg; subst this; simp [Protocol.idleSegment] at hrun; subst hrun
      refine ⟨?_, ?_, fun h => hLiftLd (hWHLd0 h), ?_, ?_⟩
      · intro x hx a' ev c m hxe hcta hrel
        simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hNoSysRel x hx a' ev c m hxe hcta hrel
        · cases hxe
      · intro x hx
        simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hOwn x hx
        · exact ⟨fun a' hp => by simp [Occurrence.program?] at hp; subst hp; rfl, fun _ _ _ h => by cases h⟩
      · by_cases heq : a = aRed
        · subst heq
          cases oR with
          | none => rw [hpcR] at atPC; cases atPC
          | some phR =>
            rcases hpcR with hRd | ⟨hW, hG⟩
            · rw [atPC] at hRd; injection hRd with e1; injection e1 with e2; subst e2
              cases phR with
              | done =>
                exact ⟨none, by simp [L, aRed, Function.update_self, genRedNext_eq, genRedNext, Next.cursor],
                  trivial, fun _ => hLiftLd (hLd0 trivial)⟩
              | loadSH t d acc sh =>
                have hGR : genRedWaitingGuard G c₀ (.loadSH t d acc sh) := ⟨hBR.2.1, hBR.2.2.2.1⟩
                exact ⟨some (.loadSH t d acc sh), Or.inr ⟨by simp [L, aRed, Function.update_self, genRedNext_eq], hGR⟩,
                  hBR, fun h => hLiftLd (hLd0 h)⟩
              | waitST t d acc sh e =>
                exact ⟨some (.waitST t d acc sh e), Or.inr ⟨by simp [L, aRed, Function.update_self, genRedNext_eq], trivial⟩,
                  hBR, fun h => hLiftLd (hLd0 h)⟩
              | loadSlot t d h0 acc sh e =>
                exact ⟨some (.loadSlot t d h0 acc sh e), Or.inr ⟨by simp [L, aRed, Function.update_self, genRedNext_eq], trivial⟩,
                  hBR, fun h => hLiftLd (hLd0 h)⟩
              | storeOut t h0 acc sh =>
                exact ⟨some (.storeOut t h0 acc sh), Or.inr ⟨by simp [L, aRed, Function.update_self, genRedNext_eq], trivial⟩,
                  hBR, fun h => hLiftLd (hLd0 h)⟩
              | storeWH t d sh =>
                exact ⟨some (.storeWH t d sh), Or.inr ⟨by simp [L, aRed, Function.update_self, genRedNext_eq], trivial⟩,
                  hBR, fun h => hLiftLd (hLd0 h)⟩
              | retire =>
                exact ⟨some .retire, Or.inr ⟨by simp [L, aRed, Function.update_self, genRedNext_eq], trivial⟩,
                  hBR, fun h => hLiftLd (hLd0 h)⟩
            · rw [atPC] at hW; cases phR with
              | loadSH _ _ _ _ => simp [genRedWaitingGuard] at hG; simp [genRedNext, hG, Next.cursor] at hW
              | done => cases hG
              | _ => simp [genRedNext, Next.cursor] at hW
        · refine ⟨oR, ?_, hBR, fun h => hLiftLd (hLd0 h)⟩
          cases oR with
          | none => simp [Function.update_of_ne (Ne.symm heq), hpcR]
          | some phR =>
            rcases hpcR with h1 | ⟨h2, hG⟩
            · exact Or.inl (by simp [Function.update_of_ne (Ne.symm heq), h1])
            · exact Or.inr ⟨by simp [Function.update_of_ne (Ne.symm heq), h2], hG⟩
      · by_cases heq : a = aSend
        · subst heq
          cases oS with
          | none => rw [hpcS] at atPC; cases atPC
          | some phS =>
            rcases hpcS with hRd | ⟨hW, hG⟩
            · rw [atPC] at hRd; injection hRd with e1; injection e1 with e2; subst e2
              cases phS with
              | waitRoom b =>
                by_cases hlt : b * G.chunk < G.chCount c₀ s₀ d₀
                · exact ⟨some (.waitRoom b), Or.inr ⟨by simp [L, aSend, Function.update_self, genSenderNext_eq], hlt⟩,
                    trivial, fun h => hLiftPair (hPair h)⟩
                · refine ⟨none, by simp [L, aSend, Function.update_self, genSenderNext_eq, genSenderNext, hlt, Next.cursor],
                    trivial, fun _ => hLiftPair (hPair ?_)⟩
                  dsimp only [SenderWroteCap]; omega
              | loadSrc b k h0 =>
                exact ⟨some (.loadSrc b k h0), Or.inr ⟨by simp [L, aSend, Function.update_self, genSenderNext_eq], trivial⟩,
                  hBS, fun h => hLiftPair (hPair h)⟩
              | storeSlot b k h0 v =>
                exact ⟨some (.storeSlot b k h0 v), Or.inr ⟨by simp [L, aSend, Function.update_self, genSenderNext_eq], trivial⟩,
                  hBS, fun h => hLiftPair (hPair h)⟩
              | pubTail b =>
                exact ⟨some (.pubTail b), Or.inr ⟨by simp [L, aSend, Function.update_self, genSenderNext_eq], trivial⟩,
                  hBS, fun h => hLiftPair (hPair h)⟩
            · rw [atPC] at hW; cases phS with
              | waitRoom _ => simp [genSenderWaitingGuard] at hG; simp [genSenderNext, hG, Next.cursor] at hW
              | _ => simp [genSenderNext, Next.cursor] at hW
        · refine ⟨oS, ?_, hBS, fun h => hLiftPair (hPair h)⟩
          cases oS with
          | none => simp [Function.update_of_ne (Ne.symm heq), hpcS]
          | some phS =>
            rcases hpcS with h1 | ⟨h2, hG⟩
            · exact Or.inl (by simp [Function.update_of_ne (Ne.symm heq), h1])
            · exact Or.inr ⟨by simp [Function.update_of_ne (Ne.symm heq), h2], hG⟩
    | @fire a em t k final vals atPC _ hevs =>
      have hStartSome : (generalCombineStart G a).isSome = true := by
        cases hs : generalCombineStart G a with
        | none => have := hI.other_none a hs; rw [this] at atPC; cases atPC
        | some _ => rfl
      have hSingle : t = [] ∧ em.actor = a ∧
          (a.cta? = some recvCta → ∀ c m, em.event.releaseOf? = some (c, m) →
            m = .plain ∨ m = .atomic .sys .relaxed ∨ m = .atomic .cta .release) := by
        rcases gen_start_isSome_cases G hStartSome with ⟨c1, s1, d1, rfl⟩ | ⟨c1, s1, d1, rfl⟩ | ⟨c1, s1, w1, rfl⟩
        · rcases hI.sender c1 s1 d1 with ⟨oS', hpcS', -, -⟩
          cases oS' with
          | none => rw [hpcS'] at atPC; cases atPC
          | some phS' =>
            rcases hpcS' with hRd | ⟨hW, hGS⟩
            · rw [hRd] at atPC; cases atPC
            · rw [atPC] at hW
              have hNotRecv : (extSenderAgent c1.val s1.val d1.val).cta? ≠ some recvCta := by
                intro hEq; simp [extSenderAgent, extSendCta, recvCta, extRecvCta, Agent.cta?] at hEq
                omega
              cases phS' with
              | waitRoom _ => simp only [genSenderWaitingGuard] at hGS; simp only [genSenderNext, hGS, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW; obtain ⟨rfl, rfl, -⟩ := hW; exact ⟨rfl, rfl, fun h => absurd h hNotRecv⟩
              | loadSrc _ _ _ | storeSlot _ _ _ _ | pubTail _ => simp only [genSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW; obtain ⟨rfl, rfl, -⟩ := hW; exact ⟨rfl, rfl, fun h => absurd h hNotRecv⟩
        · rcases hI.coord c1 s1 d1 with ⟨oC', hpcC', -⟩
          cases oC' with
          | none => rw [hpcC'] at atPC; cases atPC
          | some phC' =>
            rcases hpcC' with hRd | ⟨hW, hGC⟩
            · rw [hRd] at atPC; cases atPC
            · rw [atPC] at hW
              cases phC' with
              | done => cases hGC
              | checkRet _ _ _ | ldTail _ | scanRet _ _ _ | scanHead _ _ _ =>
                simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                obtain ⟨rfl, rfl, -⟩ := hW
                exact ⟨rfl, rfl, fun _ _ _ hrel => by simp [Event.releaseOf?, AccessKind.writes] at hrel⟩
              | stHead _ =>
                simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                obtain ⟨rfl, rfl, -⟩ := hW
                exact ⟨rfl, rfl, fun _ _ _ hrel => by simp [Event.releaseOf?, AccessKind.writes] at hrel; exact Or.inr (Or.inl hrel.2.symm)⟩
              | stSharedTail _ _ =>
                simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                obtain ⟨rfl, rfl, -⟩ := hW
                exact ⟨rfl, rfl, fun _ _ _ hrel => by simp [Event.releaseOf?, AccessKind.writes] at hrel; exact Or.inr (Or.inr hrel.2.symm)⟩
        · rcases hI.red c1 s1 w1 with ⟨oR', hpcR', -, -, -, -⟩
          cases oR' with
          | none => rw [hpcR'] at atPC; cases atPC
          | some phR' =>
            rcases hpcR' with hRd | ⟨hW, hGR⟩
            · rw [hRd] at atPC; cases atPC
            · rw [atPC] at hW
              cases phR' with
              | done => cases hGR
              | loadSH _ _ _ _ =>
                simp only [genRedWaitingGuard] at hGR
                simp only [genRedNext, hGR, and_self, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                obtain ⟨rfl, rfl, -⟩ := hW
                exact ⟨rfl, rfl, fun _ _ _ hrel => by simp [Event.releaseOf?, AccessKind.writes] at hrel⟩
              | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ _ =>
                simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                obtain ⟨rfl, rfl, -⟩ := hW
                exact ⟨rfl, rfl, fun _ _ _ hrel => by simp [Event.releaseOf?, AccessKind.writes] at hrel⟩
              | storeOut _ _ _ _ =>
                simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                obtain ⟨rfl, rfl, -⟩ := hW
                exact ⟨rfl, rfl, fun _ _ _ hrel => by simp [Event.releaseOf?, AccessKind.writes] at hrel; exact Or.inl hrel.2.symm⟩
              | storeWH _ _ _ | retire =>
                simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                obtain ⟨rfl, rfl, -⟩ := hW
                exact ⟨rfl, rfl, fun _ _ _ hrel => by simp [Event.releaseOf?, AccessKind.writes] at hrel; exact Or.inr (Or.inr hrel.2.symm)⟩
      rcases hSingle with ⟨rfl, hAct, hNoSysNew⟩
      have hPut : ∀ m p v, L.cells.put m p v = m.putCell p v := fun _ _ _ => rfl
      cases hevs with | @cons _ _ mem pend val _ _ _ _ _ _ hfire hrest =>
      cases hrest
      have hNoSys' : ∀ x ∈ u.history ++ [Occurrence.issued a em], ∀ a' ev c m,
          x.event? = some (a', ev) → a'.cta? = some recvCta → ev.releaseOf? = some (c, m) →
          m = .plain ∨ m = .atomic .sys .relaxed ∨ m = .atomic .cta .release := by
        intro x hx a' ev c m hxe hcta hrel
        simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hNoSysRel x hx a' ev c m hxe hcta hrel
        · simp [Occurrence.event?, hAct] at hxe; rcases hxe with ⟨rfl, rfl⟩
          exact hNoSysNew hcta c m hrel
      have hOwn' : ∀ x ∈ u.history ++ [Occurrence.issued a em],
          (∀ a', x.program? = some a' → x.owner = a') ∧ (∀ b tr st, x ≠ .delivered b tr st) := by
        intro x hx
        simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hOwn x hx
        · exact ⟨fun a' hp => by simp [Occurrence.program?] at hp; subst hp; exact hAct, fun _ _ _ h => by cases h⟩
      -- Helper: monotonicity of `extChannelHead c₀ s₀ d₀` across ANY fire step!
      have hHeadMono : readNatCell (u.mem.cell (extChannelHead c₀.val s₀.val d₀.val)) ≤
          readNatCell (mem.cell (extChannelHead c₀.val s₀.val d₀.val)) := by
        rcases gen_start_isSome_cases G hStartSome with ⟨c1, s1, d1, rfl⟩ | ⟨c1, s1, d1, rfl⟩ | ⟨c1, s1, w1, rfl⟩
        · rcases hI.sender c1 s1 d1 with ⟨oS', hpcS', -, -⟩
          cases oS' with
          | none => rw [hpcS'] at atPC; cases atPC
          | some phS' =>
            rcases hpcS' with hRd | ⟨hW, hGS⟩
            · rw [hRd] at atPC; cases atPC
            · rw [atPC] at hW
              cases phS' with
              | waitRoom _ => simp only [genSenderWaitingGuard] at hGS; simp only [genSenderNext, hGS, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW; obtain ⟨rfl, -, -⟩ := hW; cases hfire; exact le_rfl
              | loadSrc _ _ _ => simp only [genSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW; obtain ⟨rfl, -, -⟩ := hW; cases hfire; exact le_rfl
              | storeSlot _ _ _ _ | pubTail _ => simp only [genSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW; obtain ⟨rfl, -, -⟩ := hW; cases hfire; rw [hPut, putCell_ne_region u.mem _ (by simp [extChannelHead, extChannelSlot, extChannelTail])]
        · rcases hI.coord c1 s1 d1 with ⟨oC', hpcC', hBodyC'⟩
          cases oC' with
          | none => rw [hpcC'] at atPC; cases atPC
          | some phC' =>
            rcases hpcC' with hRd | ⟨hW, hGC⟩
            · rw [hRd] at atPC; cases atPC
            · rw [atPC] at hW
              cases phC' with
              | done => cases hGC
              | checkRet _ _ _ | ldTail _ | scanRet _ _ _ | scanHead _ _ _ =>
                simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW; obtain ⟨rfl, -, -⟩ := hW; cases hfire; exact le_rfl
              | stSharedTail _ _ =>
                simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW; obtain ⟨rfl, -, -⟩ := hW; cases hfire; rw [hPut, putCell_ne_region u.mem _ (by simp [extChannelHead, extSharedTail])]
              | stHead nh =>
                simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW; obtain ⟨rfl, -, -⟩ := hW; cases hfire
                by_cases hEqC : c1 = c₀ ∧ s1 = s₀ ∧ d1 = d₀
                · rcases hEqC with ⟨rfl, rfl, rfl⟩
                  rw [hPut, DistState.cell_putCell, readNatCell_of_nat]; exact le_of_lt hBodyC'.1
                · have hne : extChannelHead c₀.val s₀.val d₀.val ≠ extChannelHead c1.val s1.val d1.val := fun h =>
                    hEqC (by obtain ⟨h1, h2, h3⟩ := extChannelHead_inj h; exact ⟨Fin.ext h1.symm, Fin.ext h2.symm, Fin.ext h3.symm⟩)
                  rw [hPut, DistState.cell_putCell_ne _ hne]
        · rcases hI.red c1 s1 w1 with ⟨oR', hpcR', -, -, -, -⟩
          cases oR' with
          | none => rw [hpcR'] at atPC; cases atPC
          | some phR' =>
            rcases hpcR' with hRd | ⟨hW, hGR⟩
            · rw [hRd] at atPC; cases atPC
            · rw [atPC] at hW
              cases phR' with
              | done => cases hGR
              | loadSH _ _ _ _ => simp only [genRedWaitingGuard] at hGR; simp only [genRedNext, hGR, Next.cursor] at hW; obtain ⟨rfl, -, -⟩ := hW; cases hfire; exact le_rfl
              | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ _ => simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW; obtain ⟨rfl, -, -⟩ := hW; cases hfire; exact le_rfl
              | storeOut _ _ _ _ | storeWH _ _ _ | retire => simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW; obtain ⟨rfl, -, -⟩ := hW; cases hfire; rw [hPut, putCell_ne_region u.mem _ (by simp [extChannelHead, extRecvOut, extWarpHead, extWarpRetired])]
      have hLiftBS : ∀ oS', SenderBounds u.mem oS' → SenderBounds mem oS' := by
        intro oS' hB
        cases oS' with
        | none => trivial
        | some phS' =>
          cases phS' with
          | waitRoom _ => trivial
          | loadSrc _ _ _ | storeSlot _ _ _ _ => exact ⟨hB.1, hB.2.1, Nat.le_trans hB.2.2 (Nat.add_le_add_right hHeadMono _)⟩
          | pubTail _ => exact Nat.le_trans hB (Nat.add_le_add_right hHeadMono _)
      -- Helper: if `a ≠ aRed`, neither `extWarpHead c₀ s₀ w0 d₀` nor `extWarpRetired c₀ s₀ w0` changes!
      have hPresWHWR : a ≠ aRed →
          mem.cell (extWarpHead c₀.val s₀.val w0.val d₀.val) = u.mem.cell (extWarpHead c₀.val s₀.val w0.val d₀.val) ∧
          mem.cell (extWarpRetired c₀.val s₀.val w0.val) = u.mem.cell (extWarpRetired c₀.val s₀.val w0.val) := by
        intro hNeR
        rcases gen_start_isSome_cases G hStartSome with ⟨c1, s1, d1, rfl⟩ | ⟨c1, s1, d1, rfl⟩ | ⟨c1, s1, w1, rfl⟩
        · rcases hI.sender c1 s1 d1 with ⟨oS', hpcS', -, -⟩
          cases oS' with
          | none => rw [hpcS'] at atPC; cases atPC
          | some phS' =>
            rcases hpcS' with hRd | ⟨hW, hGS⟩
            · rw [hRd] at atPC; cases atPC
            · rw [atPC] at hW
              cases phS' with
              | waitRoom _ => simp only [genSenderWaitingGuard] at hGS; simp only [genSenderNext, hGS, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW; obtain ⟨rfl, -, -⟩ := hW; cases hfire; exact ⟨rfl, rfl⟩
              | loadSrc _ _ _ => simp only [genSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW; obtain ⟨rfl, -, -⟩ := hW; cases hfire; exact ⟨rfl, rfl⟩
              | storeSlot _ _ _ _ | pubTail _ => simp only [genSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW; obtain ⟨rfl, -, -⟩ := hW; cases hfire; rw [hPut]; exact ⟨putCell_ne_region u.mem _ (by simp [extWarpHead, extChannelSlot, extChannelTail]), putCell_ne_region u.mem _ (by simp [extWarpRetired, extChannelSlot, extChannelTail])⟩
        · rcases hI.coord c1 s1 d1 with ⟨oC', hpcC', -⟩
          cases oC' with
          | none => rw [hpcC'] at atPC; cases atPC
          | some phC' =>
            rcases hpcC' with hRd | ⟨hW, hGC⟩
            · rw [hRd] at atPC; cases atPC
            · rw [atPC] at hW
              cases phC' with
              | done => cases hGC
              | checkRet _ _ _ | ldTail _ | scanRet _ _ _ | scanHead _ _ _ => simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW; obtain ⟨rfl, -, -⟩ := hW; cases hfire; exact ⟨rfl, rfl⟩
              | stSharedTail _ _ | stHead _ => simp only [genCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW; obtain ⟨rfl, -, -⟩ := hW; cases hfire; rw [hPut]; exact ⟨putCell_ne_region u.mem _ (by simp [extWarpHead, extSharedTail, extChannelHead]), putCell_ne_region u.mem _ (by simp [extWarpRetired, extSharedTail, extChannelHead])⟩
        · rcases hI.red c1 s1 w1 with ⟨oR', hpcR', -, -, -, -⟩
          cases oR' with
          | none => rw [hpcR'] at atPC; cases atPC
          | some phR' =>
            rcases hpcR' with hRd | ⟨hW, hGR⟩
            · rw [hRd] at atPC; cases atPC
            · rw [atPC] at hW
              cases phR' with
              | done => cases hGR
              | loadSH _ _ _ _ => simp only [genRedWaitingGuard] at hGR; simp only [genRedNext, hGR, Next.cursor] at hW; obtain ⟨rfl, -, -⟩ := hW; cases hfire; exact ⟨rfl, rfl⟩
              | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ _ => simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW; obtain ⟨rfl, -, -⟩ := hW; cases hfire; exact ⟨rfl, rfl⟩
              | storeOut _ _ _ _ => simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW; obtain ⟨rfl, -, -⟩ := hW; cases hfire; rw [hPut]; exact ⟨putCell_ne_region u.mem _ (by simp [extWarpHead, extRecvOut]), putCell_ne_region u.mem _ (by simp [extWarpRetired, extRecvOut])⟩
              | storeWH _ d' _ =>
                simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW; obtain ⟨rfl, -, -⟩ := hW; cases hfire; rw [hPut]
                have hneWH : extWarpHead c₀.val s₀.val w0.val d₀.val ≠ extWarpHead c1.val s1.val w1.val d' := fun h => by
                  obtain ⟨h1, h2, h3, -⟩ := extWarpHead_inj h
                  exact hNeR (by simp [aRed, extRedAgent, extRecvCta, h1, h2, h3])
                exact ⟨DistState.cell_putCell_ne _ hneWH _,
                  putCell_ne_region u.mem _ (by simp [extWarpRetired, extWarpHead])⟩
              | retire =>
                simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW; obtain ⟨rfl, -, -⟩ := hW; cases hfire; rw [hPut]
                have hneWR : extWarpRetired c₀.val s₀.val w0.val ≠ extWarpRetired c1.val s1.val w1.val := fun h => by
                  obtain ⟨h1, h2, h3⟩ := extWarpRetired_inj h
                  exact hNeR (by simp [aRed, extRedAgent, extRecvCta, h1, h2, h3])
                exact ⟨putCell_ne_region u.mem _ (by simp [extWarpHead, extWarpRetired]),
                  DistState.cell_putCell_ne _ hneWR _⟩
      -- Now split on `a = aRed`, `a = aSend`, or other!
      by_cases haR : a = aRed
      · subst haR
        have hNeS : aRed ≠ aSend := (extSenderAgent_ne_red _ _ _ _ _ _).symm
        cases oR with
        | none => rw [hpcR] at atPC; cases atPC
        | some phR =>
          rcases hpcR with hRd | ⟨hW, hGR⟩
          · rw [hRd] at atPC; cases atPC
          · rw [atPC] at hW
            have hSendKeep : ∃ oS', (match oS' with
                | none => Function.update u.pc aRed (some (.ready (k [val]))) aSend = none
                | some ph => Function.update u.pc aRed (some (.ready (k [val]))) aSend = some (.ready (.sender ph)) ∨
                  (Function.update u.pc aRed (some (.ready (k [val]))) aSend = (genSenderNext G c₀ s₀ d₀ ph).cursor ∧ genSenderWaitingGuard G c₀ s₀ d₀ ph)) ∧
              SenderBounds mem oS' ∧ (SenderWroteCap oS' → HasReusePair (u.history ++ [Occurrence.issued aRed em])) := by
              refine ⟨oS, ?_, hLiftBS oS hBS, fun h => hLiftPair (hPair h)⟩
              cases oS with
              | none => simp [Function.update_of_ne hNeS.symm, hpcS]
              | some phS =>
                rcases hpcS with h1 | ⟨h2, hG⟩
                · exact Or.inl (by simp [Function.update_of_ne hNeS.symm, h1])
                · exact Or.inr ⟨by simp [Function.update_of_ne hNeS.symm, h2], hG⟩
            cases phR with
            | done => cases hGR
            | loadSH t d acc sh =>
              simp only [genRedWaitingGuard] at hGR
              simp only [genRedNext, hGR, Next.cursor] at hW
              obtain ⟨rfl, -, rfl⟩ := hW; cases hfire
              have htLt : t < G.T := Nat.lt_of_lt_of_le hBR.2.1 (G.chTokenEnd_le_T c₀)
              have hCellSH := hI.mem_sh c₀ s₀ ⟨t, htLt⟩ ⟨d, hBR.2.2.2.1⟩ hBR.1 hBR.2.1
              have hReadE : readIntCellOpt (some (u.mem.cell (extSendHeadAddr G.n s₀.val t d))) =
                  G.chSendHead c₀ s₀ ⟨t, htLt⟩ ⟨d, hBR.2.2.2.1⟩ := by
                rw [hCellSH]; rfl
              have hSh0 : t < t0.val → d₀.val < d + 1 →
                  nextHead (Function.update sh d (readIntCellOpt (some (u.mem.cell (extSendHeadAddr G.n s₀.val t d)))) d₀.val) = 0 := by
                intro htl hdl
                by_cases hdEq : d₀.val = d
                · rw [hdEq, Function.update_self, hReadE]
                  have hPos0' : G.chPos c₀ s₀ d₀ (t + 1) = 0 := by
                    have h1 := G.chPos_mono c₀ s₀ d₀ (show t + 1 ≤ t0.val by omega); omega
                  have hFinEq : (⟨d, hBR.2.2.2.1⟩ : Fin G.n) = d₀ := Fin.ext hdEq.symm
                  rw [hFinEq]
                  rcases G.nextHead_chSendHead c₀ s₀ ⟨t, htLt⟩ d₀ hBR.1 hBR.2.1 with h1 | ⟨_, h2⟩
                  · rw [h1]; exact hPos0'
                  · dsimp only at h2; have := G.cap_pos; omega
                · rw [Function.update_of_ne hdEq]; exact hBR.2.2.2.2 htl (by omega)
              refine ⟨hNoSys', hOwn', fun h => hLiftLd (hWHLd0 h), ?_, hSendKeep⟩
              let eVal := readIntCellOpt (some (u.mem.cell (extSendHeadAddr G.n s₀.val t d)))
              let sh' := Function.update sh d eVal
              by_cases hNonneg : 0 ≤ eVal
              · refine ⟨some (.waitST t d acc sh' eVal),
                  Or.inl (by simp [Function.update_self, hNonneg, eVal, sh']),
                  ⟨hBR.1, hBR.2.1, hBR.2.2.1, hBR.2.2.2.1,
                    fun htl hdl => hSh0 htl (by omega),
                    fun hte hde => by
                      dsimp only [eVal]; rw [hReadE]
                      have hFinT : (⟨t, htLt⟩ : Fin G.T) = t0 := Fin.ext hte
                      have hFinD : (⟨d, hBR.2.2.2.1⟩ : Fin G.n) = d₀ := Fin.ext hde
                      rw [hFinT, hFinD]; simp [GeneralCombineParams.chSendHead, hRt0, hPos0]⟩,
                  fun hRL => hLiftLd (hLd0 hRL)⟩
              · by_cases hdNext : d + 1 < G.n
                · refine ⟨some (.loadSH t (d + 1) acc sh'),
                    Or.inl (by simp [Function.update_self, hNonneg, genRedAdvancePeer, hdNext, eVal, sh']),
                    ⟨hBR.1, hBR.2.1, hBR.2.2.1, hdNext, hSh0⟩, fun hRL => hLiftLd (hLd0 ?_)⟩
                  rcases hRL with hgt | ⟨rfl, hdl⟩
                  · exact Or.inl hgt
                  · right; refine ⟨rfl, ?_⟩
                    by_contra hle
                    have hdEq : d = d₀.val := by omega
                    have hFinT : (⟨t0.val, htLt⟩ : Fin G.T) = t0 := Fin.ext rfl
                    have hFinD : (⟨d, hBR.2.2.2.1⟩ : Fin G.n) = d₀ := Fin.ext hdEq
                    dsimp only [eVal] at hNonneg
                    rw [hReadE, hFinT, hFinD, G.chSendHead_nonneg] at hNonneg
                    exact hNonneg hRt0
                · refine ⟨some (.storeOut t 0 acc sh'),
                    Or.inl (by simp [Function.update_self, hNonneg, genRedAdvancePeer, hdNext, eVal, sh']),
                    ⟨hBR.1, hBR.2.1, hBR.2.2.1, G.hHidden, fun htl => hSh0 htl (by omega)⟩,
                    fun hRL => hLiftLd (hLd0 ?_)⟩
                  rcases Nat.lt_or_eq_of_le hRL with hgt | hEq
                  · exact Or.inl hgt
                  · right; refine ⟨hEq.symm, ?_⟩
                    by_contra hle
                    have hdEq : d = d₀.val := by omega
                    have hFinT : (⟨t, htLt⟩ : Fin G.T) = t0 := Fin.ext hEq.symm
                    have hFinD : (⟨d, hBR.2.2.2.1⟩ : Fin G.n) = d₀ := Fin.ext hdEq
                    dsimp only [eVal] at hNonneg
                    rw [hReadE, hFinT, hFinD, G.chSendHead_nonneg] at hNonneg
                    exact hNonneg hRt0
            | waitST t d acc sh e =>
              simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              obtain ⟨rfl, -, rfl⟩ := hW; cases hfire
              exact ⟨hNoSys', hOwn', fun h => hLiftLd (hWHLd0 h),
                ⟨some (.loadSlot t d 0 acc sh e), Or.inl (by simp [Function.update_self]),
                  ⟨hBR.1, hBR.2.1, hBR.2.2.1, hBR.2.2.2.1, G.hHidden, hBR.2.2.2.2.1, hBR.2.2.2.2.2⟩,
                  fun hRL => hLiftLd (hLd0 (by
                    rcases hRL with hgt | ⟨rfl, hdl | ⟨rfl, h0⟩⟩
                    · exact Or.inl hgt
                    · exact Or.inr ⟨rfl, hdl⟩
                    · omega))⟩, hSendKeep⟩
            | loadSlot t d h0 acc sh e =>
              simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              obtain ⟨rfl, -, rfl⟩ := hW; cases hfire
              let acc' := Function.update acc h0 (acc h0 + readRealCellOpt (some (u.mem.cell (extChannelSlot G.cap G.hidden c₀.val s₀.val d (e.toNat % G.cap) h0))))
              have hIfEmit : t = t0.val → d = d₀.val → h0 = 0 →
                  ∃ i < (u.history ++ [Occurrence.issued aRed ⟨aRed, .access .load (extChannelSlot G.cap G.hidden c₀.val s₀.val d (e.toNat % G.cap) h0) .plain, .noValue⟩]).length,
                    (u.history ++ [Occurrence.issued aRed ⟨aRed, .access .load (extChannelSlot G.cap G.hidden c₀.val s₀.val d (e.toNat % G.cap) h0) .plain, .noValue⟩])[i]? = some ldP0 := by
                intro hte hde hh0
                have he0 := hBR.2.2.2.2.2.2 hte hde
                subst hte; subst hde; subst hh0; subst he0
                exact ⟨u.history.length, by simp, by simp [ldP0, p0]⟩
              refine ⟨hNoSys', hOwn', fun h => hLiftLd (hWHLd0 h), ?_, hSendKeep⟩
              by_cases hhNext : h0 + 1 < G.hidden
              · refine ⟨some (.loadSlot t d (h0 + 1) acc' sh e),
                  Or.inl (by simp [Function.update_self, hhNext, acc']),
                  ⟨hBR.1, hBR.2.1, hBR.2.2.1, hBR.2.2.2.1, hhNext, hBR.2.2.2.2.2.1, hBR.2.2.2.2.2.2⟩,
                  fun hRL => ?_⟩
                by_cases hHit : t = t0.val ∧ d = d₀.val ∧ h0 = 0
                · exact hIfEmit hHit.1 hHit.2.1 hHit.2.2
                · exact hLiftLd (hLd0 (by
                    rcases hRL with hgt | ⟨rfl, hdl | ⟨rfl, h0p⟩⟩
                    · exact Or.inl hgt
                    · exact Or.inr ⟨rfl, Or.inl hdl⟩
                    · exact Or.inr ⟨rfl, Or.inr ⟨rfl, by omega⟩⟩))
              · by_cases hdNext : d + 1 < G.n
                · refine ⟨some (.loadSH t (d + 1) acc' sh),
                    Or.inl (by simp [Function.update_self, hhNext, genRedAdvancePeer, hdNext, acc']),
                    ⟨hBR.1, hBR.2.1, hBR.2.2.1, hdNext, fun htl hdl => by
                      by_cases hdEq : d₀.val = d
                      · exfalso
                        have hFinD : (⟨d, hBR.2.2.2.1⟩ : Fin G.n) = d₀ := Fin.ext hdEq.symm
                        rcases hI.red c₀ s₀ w0 with ⟨oR', hpcR', -, -, -, hBodyR'⟩
                        cases oR' with
                        | none => rw [hpcR'] at atPC; cases atPC
                        | some ph' =>
                          rcases hpcR' with h1 | ⟨h2, hG'⟩
                          · rw [h1] at atPC; cases atPC
                          · rw [atPC] at h2
                            cases ph' with
                            | loadSlot t' d' h0' _ _ _ =>
                              simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at h2
                              have hT' : t' = t := by
                                have hk := congrArg (fun pc => match pc with | .red (.loadSlot tt _ _ _ _ _) => tt | .red (.loadSH tt _ _ _) => tt | .red (.storeOut tt _ _ _) => tt | _ => 0) (congrFun h2.2.2 [])
                                simp only [genRedAdvancePeer] at hk; split_ifs at hk <;> exact hk.symm
                              have hD' : d' = d := by
                                have hA := congrArg Emission.event h2.1; simp only [Event.access.injEq] at hA
                                exact (extChannelSlot_inj hBR.2.2.2.2.1 hBodyR'.2.2.1 hA.2.1).2.2.1.symm
                              rcases hT' with rfl; rcases hD' with rfl
                              obtain ⟨_, _, _, hHi', hd', he', hNN', _, _, _, _⟩ := hBodyR'
                              rw [he'] at hNN'
                              have hRt' : d₀ ∈ G.R.dest s₀ ⟨t', Nat.lt_of_lt_of_le hHi' (G.chTokenEnd_le_T c₀)⟩ := by
                                rw [← hFinD]; exact (G.chSendHead_nonneg c₀ s₀ _ _).mp hNN'
                              have hS := G.chPos_succ c₀ s₀ d₀ ⟨t', Nat.lt_of_lt_of_le hHi' (G.chTokenEnd_le_T c₀)⟩ hBR.1 hHi'
                              have hM := G.chPos_mono c₀ s₀ d₀ (show t' + 1 ≤ t0.val by omega)
                              simp [hRt'] at hS; omega
                            | loadSH _ _ _ _ => simp [genRedWaitingGuard] at hG'; simp [genRedNext, hG', Next.cursor, extChannelSlot, extSendHeadAddr] at h2
                            | done => cases hG'
                            | _ => simp [genRedNext, Next.cursor, extChannelSlot, extSharedTail, extRecvOut, extWarpHead, extWarpRetired] at h2
                      · exact hBR.2.2.2.2.2.1 htl (by omega)⟩, fun hRL => ?_⟩
                  by_cases hHit : t = t0.val ∧ d = d₀.val ∧ h0 = 0
                  · exact hIfEmit hHit.1 hHit.2.1 hHit.2.2
                  · exact hLiftLd (hLd0 (by
                      rcases hRL with hgt | ⟨rfl, hdl⟩
                      · exact Or.inl hgt
                      · by_cases hdEq : d = d₀.val
                        · exact Or.inr ⟨rfl, Or.inr ⟨hdEq, by omega⟩⟩
                        · exact Or.inr ⟨rfl, Or.inl (by omega)⟩))
                · refine ⟨some (.storeOut t 0 acc' sh),
                    Or.inl (by simp [Function.update_self, hhNext, genRedAdvancePeer, hdNext, acc']),
                    ⟨hBR.1, hBR.2.1, hBR.2.2.1, G.hHidden, fun htl => by
                      by_cases hdEq : d₀.val = d
                      · exfalso
                        have hFinD : (⟨d, hBR.2.2.2.1⟩ : Fin G.n) = d₀ := Fin.ext hdEq.symm
                        rcases hI.red c₀ s₀ w0 with ⟨oR', hpcR', -, -, -, hBodyR'⟩
                        cases oR' with
                        | none => rw [hpcR'] at atPC; cases atPC
                        | some ph' =>
                          rcases hpcR' with h1 | ⟨h2, hG'⟩
                          · rw [h1] at atPC; cases atPC
                          · rw [atPC] at h2
                            cases ph' with
                            | loadSlot t' d' h0' _ _ _ =>
                              simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at h2
                              have hT' : t' = t := by
                                have hk := congrArg (fun pc => match pc with | .red (.loadSlot tt _ _ _ _ _) => tt | .red (.loadSH tt _ _ _) => tt | .red (.storeOut tt _ _ _) => tt | _ => 0) (congrFun h2.2.2 [])
                                simp only [genRedAdvancePeer] at hk; split_ifs at hk <;> exact hk.symm
                              have hD' : d' = d := by
                                have hA := congrArg Emission.event h2.1; simp only [Event.access.injEq] at hA
                                exact (extChannelSlot_inj hBR.2.2.2.2.1 hBodyR'.2.2.1 hA.2.1).2.2.1.symm
                              rcases hT' with rfl; rcases hD' with rfl
                              obtain ⟨_, _, _, hHi', hd', he', hNN', _, _, _, _⟩ := hBodyR'
                              rw [he'] at hNN'
                              have hRt' : d₀ ∈ G.R.dest s₀ ⟨t', Nat.lt_of_lt_of_le hHi' (G.chTokenEnd_le_T c₀)⟩ := by
                                rw [← hFinD]; exact (G.chSendHead_nonneg c₀ s₀ _ _).mp hNN'
                              have hS := G.chPos_succ c₀ s₀ d₀ ⟨t', Nat.lt_of_lt_of_le hHi' (G.chTokenEnd_le_T c₀)⟩ hBR.1 hHi'
                              have hM := G.chPos_mono c₀ s₀ d₀ (show t' + 1 ≤ t0.val by omega)
                              simp [hRt'] at hS; omega
                            | loadSH _ _ _ _ => simp [genRedWaitingGuard] at hG'; simp [genRedNext, hG', Next.cursor, extChannelSlot, extSendHeadAddr] at h2
                            | done => cases hG'
                            | _ => simp [genRedNext, Next.cursor, extChannelSlot, extSharedTail, extRecvOut, extWarpHead, extWarpRetired] at h2
                      · exact hBR.2.2.2.2.2.1 htl (by omega)⟩, fun hRL => ?_⟩
                  by_cases hHit : t = t0.val ∧ d = d₀.val ∧ h0 = 0
                  · exact hIfEmit hHit.1 hHit.2.1 hHit.2.2
                  · exact hLiftLd (hLd0 (by
                      rcases Nat.lt_or_eq_of_le hRL with hgt | hEq
                      · exact Or.inl hgt
                      · subst hEq
                        by_cases hdEq : d = d₀.val
                        · exact Or.inr ⟨rfl, Or.inr ⟨hdEq, by omega⟩⟩
                        · exact Or.inr ⟨rfl, Or.inl (by omega)⟩))
            | storeOut t h0 acc sh =>
              simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              obtain ⟨rfl, -, rfl⟩ := hW; cases hfire
              have hMemEq : (L.cells.put u.mem (extRecvOut G.hidden s₀.val t h0) (MemCell.real (acc h0))).cell (extWarpHead c₀.val s₀.val w0.val d₀.val) = u.mem.cell (extWarpHead c₀.val s₀.val w0.val d₀.val) ∧
                  (L.cells.put u.mem (extRecvOut G.hidden s₀.val t h0) (MemCell.real (acc h0))).cell (extWarpRetired c₀.val s₀.val w0.val) = u.mem.cell (extWarpRetired c₀.val s₀.val w0.val) :=
                ⟨by rw [hPut]; exact putCell_ne_region u.mem _ (by simp [extWarpHead, extRecvOut]),
                 by rw [hPut]; exact putCell_ne_region u.mem _ (by simp [extWarpRetired, extRecvOut])⟩
              refine ⟨hNoSys', hOwn', fun h => by rw [hMemEq.1, hMemEq.2] at h; exact hLiftLd (hWHLd0 h), ?_, hSendKeep⟩
              by_cases hhNext : h0 + 1 < G.hidden
              · exact ⟨some (.storeOut t (h0 + 1) acc sh), Or.inl (by simp [Function.update_self, hhNext]),
                  ⟨hBR.1, hBR.2.1, hBR.2.2.1, hhNext, hBR.2.2.2.2⟩, fun hRL => hLiftLd (hLd0 hRL)⟩
              · exact ⟨some (.storeWH t 0 sh), Or.inl (by simp [Function.update_self, hhNext]),
                  ⟨hBR.1, hBR.2.1, hBR.2.2.1, Nat.lt_of_le_of_lt (Nat.zero_le _) s₀.isLt, hBR.2.2.2.2⟩, fun hRL => hLiftLd (hLd0 hRL)⟩
            | storeWH t d sh =>
              simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              obtain ⟨rfl, -, rfl⟩ := hW; cases hfire
              have hWHLd' : (0 < readNatCell ((L.cells.put u.mem (extWarpHead c₀.val s₀.val w0.val d) (.of .nat (nextHead (sh d)))).cell (extWarpHead c₀.val s₀.val w0.val d₀.val)) ∨
                  readNatCell ((L.cells.put u.mem (extWarpHead c₀.val s₀.val w0.val d) (.of .nat (nextHead (sh d)))).cell (extWarpRetired c₀.val s₀.val w0.val)) = 1) →
                  ∃ i < (u.history ++ [Occurrence.issued aRed ⟨aRed, .access .store (extWarpHead c₀.val s₀.val w0.val d) (.atomic .cta .release), .store (.of .nat (nextHead (sh d)))⟩]).length,
                    (u.history ++ [Occurrence.issued aRed ⟨aRed, .access .store (extWarpHead c₀.val s₀.val w0.val d) (.atomic .cta .release), .store (.of .nat (nextHead (sh d)))⟩])[i]? = some ldP0 := by
                intro hOr
                rw [hPut, putCell_ne_region u.mem (q := extWarpRetired c₀.val s₀.val w0.val) _ (by simp [extWarpRetired, extWarpHead])] at hOr
                by_cases hdEq : d = d₀.val
                · subst hdEq
                  rcases hOr with hPosWH | hRet1
                  · rw [DistState.cell_putCell, readNatCell_of_nat] at hPosWH
                    have hGe : t0.val ≤ t := by
                      by_contra hlt; have hZ := hBR.2.2.2.2 (by omega); omega
                    exact hLiftLd (hLd0 hGe)
                  · exact hLiftLd (hWHLd0 (Or.inr hRet1))
                · have hne : extWarpHead c₀.val s₀.val w0.val d₀.val ≠ extWarpHead c₀.val s₀.val w0.val d := fun h =>
                    hdEq (extWarpHead_inj h).2.2.2.symm
                  rw [DistState.cell_putCell_ne _ hne] at hOr
                  exact hLiftLd (hWHLd0 hOr)
              refine ⟨hNoSys', hOwn', hWHLd', ?_, hSendKeep⟩
              by_cases hdNext : d + 1 < G.n
              · exact ⟨some (.storeWH t (d + 1) sh), Or.inl (by simp [Function.update_self, hdNext]),
                  ⟨hBR.1, hBR.2.1, hBR.2.2.1, hdNext, hBR.2.2.2.2⟩, fun hRL => hLiftLd (hLd0 hRL)⟩
              · by_cases htNext : t + G.numRedWarps < G.chTokenEnd c₀
                · refine ⟨some (.loadSH (t + G.numRedWarps) 0 (fun _ => 0) (fun _ => 0)),
                    Or.inl (by simp [Function.update_self, hdNext, htNext]),
                    ⟨by omega, htNext, by rw [show t + G.numRedWarps - G.chTokenStart c₀ = (t - G.chTokenStart c₀) + G.numRedWarps by omega, Nat.add_mod_right]; exact hBR.2.2.1,
                      Nat.lt_of_le_of_lt (Nat.zero_le _) s₀.isLt, fun _ h0 => by omega⟩, fun hRL => hLiftLd (hLd0 ?_)⟩
                  have hGe : t0.val ≤ t := by
                    by_contra hlt
                    have hLe := hStepTok t hBR.1 (by omega) hBR.2.2.1
                    rcases hRL with h1 | ⟨_, h2⟩ <;> omega
                  exact hGe
                · refine ⟨some .retire, Or.inl (by simp [Function.update_self, hdNext, htNext]),
                    trivial, fun _ => hLiftLd (hLd0 ?_)⟩
                  by_contra hlt
                  have hLe := hStepTok t hBR.1 (by omega) hBR.2.2.1; omega
            | retire =>
              simp only [genRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              obtain ⟨rfl, -, rfl⟩ := hW; cases hfire
              exact ⟨hNoSys', hOwn', fun _ => hLiftLd (hLd0 trivial),
                ⟨some .done, Or.inl (by simp [Function.update_self]), trivial, fun _ => hLiftLd (hLd0 trivial)⟩,
                hSendKeep⟩
      · have hMemEq := hPresWHWR haR
        have hRedKeep : ∃ oR', (match oR' with
            | none => Function.update u.pc a (some (.ready (k [val]))) aRed = none
            | some ph => Function.update u.pc a (some (.ready (k [val]))) aRed = some (.ready (.red ph)) ∨
              (Function.update u.pc a (some (.ready (k [val]))) aRed = (genRedNext G false false c₀ s₀ w0 ph).cursor ∧ genRedWaitingGuard G c₀ ph)) ∧
          RedBounds oR' ∧ (RedLoaded0 oR' → ∃ i < (u.history ++ [Occurrence.issued a em]).length, (u.history ++ [Occurrence.issued a em])[i]? = some ldP0) := by
          refine ⟨oR, ?_, hBR, fun h => hLiftLd (hLd0 h)⟩
          cases oR with
          | none => simp [Function.update_of_ne (Ne.symm haR), hpcR]
          | some phR =>
            rcases hpcR with h1 | ⟨h2, hG⟩
            · exact Or.inl (by simp [Function.update_of_ne (Ne.symm haR), h1])
            · exact Or.inr ⟨by simp [Function.update_of_ne (Ne.symm haR), h2], hG⟩
        have hWHLd' : (0 < readNatCell (mem.cell (extWarpHead c₀.val s₀.val w0.val d₀.val)) ∨
            readNatCell (mem.cell (extWarpRetired c₀.val s₀.val w0.val)) = 1) →
            ∃ i < (u.history ++ [Occurrence.issued a em]).length, (u.history ++ [Occurrence.issued a em])[i]? = some ldP0 := fun h => by
          rw [hMemEq.1, hMemEq.2] at h; exact hLiftLd (hWHLd0 h)
        by_cases haS : a = aSend
        · subst haS
          cases oS with
          | none => rw [hpcS] at atPC; cases atPC
          | some phS =>
            rcases hpcS with hRd | ⟨hW, hGS⟩
            · rw [hRd] at atPC; cases atPC
            · rw [atPC] at hW
              cases phS with
              | waitRoom b =>
                simp only [genSenderWaitingGuard] at hGS
                simp only [genSenderNext, hGS, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                obtain ⟨rfl, -, rfl⟩ := hW; cases hfire with
                | wait _ _ _ _ _ valW hRead hGeW =>
                  obtain ⟨mHead, hHCell⟩ := hI.mem_head c₀ s₀ d₀
                  have hEqW : mHead = valW := by
                    simp only [Machine.count?, hHCell, MemCell.readAs_of_same, Option.some.injEq] at hRead
                    exact hRead
                  have hGe : G.chChunkEnd c₀ s₀ d₀ b - G.cap ≤ readNatCell (u.mem.cell (extChannelHead c₀.val s₀.val d₀.val)) := by
                    rw [hHCell, readNatCell_of_nat, hEqW]; exact hGeW
                  refine ⟨hNoSys', hOwn', hWHLd', hRedKeep,
                    some (.loadSrc b (b * G.chunk) 0), Or.inl (by simp [Function.update_self]),
                    ⟨by unfold GeneralCombineParams.chChunkEnd; rw [Nat.add_mul, Nat.one_mul]; have := G.hChunk; omega,
                     G.hHidden, Nat.sub_le_iff_le_add.mp hGe⟩,
                    fun hWC => hLiftPair (hPair ?_)⟩
                  dsimp only [SenderWroteCap] at hWC ⊢
                  rw [min_eq_left (le_of_lt hGS)]
                  rcases hWC with h1 | ⟨_, h2⟩ <;> omega
              | loadSrc b k0 h0 =>
                simp only [genSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                obtain ⟨rfl, -, rfl⟩ := hW; cases hfire
                exact ⟨hNoSys', hOwn', hWHLd', hRedKeep,
                  some (.storeSlot b k0 h0 (readRealCellOpt (some (u.mem.cell (extXAddr G.hidden d₀.val (G.off c₀ s₀ d₀ + k0) h0))))),
                  Or.inl (by simp [Function.update_self]), hBS,
                  fun hWC => hLiftPair (hPair hWC)⟩
              | storeSlot b k0 h0 val =>
                simp only [genSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                obtain ⟨rfl, -, rfl⟩ := hW; cases hfire
                have hHitPair : k0 = G.cap → h0 = 0 →
                    HasReusePair (u.history ++ [Occurrence.issued aSend ⟨aSend, .access .store (extChannelSlot G.cap G.hidden c₀.val s₀.val d₀.val (k0 % G.cap) h0) .plain, .store (MemCell.real val)⟩]) := by
                  intro hkEq hhEq
                  subst hkEq; subst hhEq
                  have hHeadPos : 0 < readNatCell (u.mem.cell (extChannelHead c₀.val s₀.val d₀.val)) := by omega
                  have hWHOr : 0 < readNatCell (u.mem.cell (extWarpHead c₀.val s₀.val w0.val d₀.val)) ∨
                      readNatCell (u.mem.cell (extWarpRetired c₀.val s₀.val w0.val)) = 1 := by
                    by_cases hWR0 : readNatCell (u.mem.cell (extWarpRetired c₀.val s₀.val w0.val)) = 0
                    · left; have := hI.head_le_wh c₀ s₀ d₀ w0 hWR0; omega
                    · right
                      obtain ⟨oR', -, hRet', -, -, -⟩ := hI.red c₀ s₀ w0
                      cases oR' with | none => exact hRet' | some ph => cases ph <;> (dsimp only at hRet'; omega)
                  obtain ⟨i, hi, hix⟩ := hWHLd0 hWHOr
                  exact ⟨i, u.history.length, val, hi, by rw [List.getElem?_append_left hi]; exact hix,
                    by simp [p0, Nat.mod_self]⟩
                refine ⟨hNoSys', hOwn', hWHLd', hRedKeep, ?_⟩
                by_cases hhNext : h0 + 1 < G.hidden
                · refine ⟨some (.loadSrc b k0 (h0 + 1)), Or.inl (by simp [Function.update_self, hhNext]),
                    ⟨hBS.1, hhNext, by rw [hPut, putCell_ne_region u.mem _ (by simp [extChannelHead, extChannelSlot])]; exact hBS.2.2⟩,
                    fun hWC => ?_⟩
                  by_cases hHit : k0 = G.cap ∧ h0 = 0
                  · exact hHitPair hHit.1 hHit.2
                  · exact hLiftPair (hPair (by
                      rcases hWC with h1 | ⟨rfl, h2⟩
                      · exact Or.inl h1
                      · exact Or.inr ⟨rfl, by omega⟩))
                · by_cases hkNext : k0 + 1 < G.chChunkEnd c₀ s₀ d₀ b
                  · refine ⟨some (.loadSrc b (k0 + 1) 0), Or.inl (by simp [Function.update_self, hhNext, hkNext]),
                      ⟨hkNext, G.hHidden, by rw [hPut, putCell_ne_region u.mem _ (by simp [extChannelHead, extChannelSlot])]; exact hBS.2.2⟩,
                      fun hWC => ?_⟩
                    by_cases hHit : k0 = G.cap ∧ h0 = 0
                    · exact hHitPair hHit.1 hHit.2
                    · exact hLiftPair (hPair (by
                        rcases hWC with h1 | ⟨hEq, h2⟩
                        · by_cases hkEq : k0 = G.cap
                          · exact Or.inr ⟨hkEq, by omega⟩
                          · exact Or.inl (by omega)
                        · omega))
                  · refine ⟨some (.pubTail b), Or.inl (by simp [Function.update_self, hhNext, hkNext]),
                      by dsimp only [SenderBounds]; rw [hPut, putCell_ne_region u.mem _ (by simp [extChannelHead, extChannelSlot])]; exact hBS.2.2,
                      fun hWC => ?_⟩
                    by_cases hHit : k0 = G.cap ∧ h0 = 0
                    · exact hHitPair hHit.1 hHit.2
                    · exact hLiftPair (hPair (by
                        by_cases hkEq : k0 = G.cap
                        · exact Or.inr ⟨hkEq, by omega⟩
                        · exact Or.inl (by omega)))
              | pubTail b =>
                simp only [genSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                obtain ⟨rfl, -, rfl⟩ := hW; cases hfire
                exact ⟨hNoSys', hOwn', hWHLd', hRedKeep,
                  some (.waitRoom (b + 1)), Or.inl (by simp [Function.update_self]), trivial,
                  fun hWC => hLiftPair (hPair hWC)⟩
        · refine ⟨hNoSys', hOwn', hWHLd', hRedKeep, oS, ?_, hLiftBS oS hBS, fun h => hLiftPair (hPair h)⟩
          cases oS with
          | none => simp [Function.update_of_ne (Ne.symm haS), hpcS]
          | some phS =>
            rcases hpcS with h1 | ⟨h2, hG⟩
            · exact Or.inl (by simp [Function.update_of_ne (Ne.symm haS), h1])
            · exact Or.inr ⟨by simp [Function.update_of_ne (Ne.symm haS), h2], hG⟩
  have hRunInv : ∀ {u w : Config GenCombinePC} {sc : Schedule},
      GenExecInv G back true false false σ₀ u → ReuseInv u → Run L u sc w → ReuseInv w := by
    intro u w sc hI hRI hRun
    induction hRun with
    | nil => exact hRI
    | cons hst _ ih => exact ih (genExecInv_step hRL hI hst) (hInvStep hI hRI hst)
  have hInitRI : ReuseInv (L.initial σ₀) := by
    have htStartLe : G.chTokenStart c₀ + w0.val ≤ t0.val := by
      have hDiv := Nat.div_add_mod (t0.val - G.chTokenStart c₀) G.numRedWarps
      have hMod : (t0.val - G.chTokenStart c₀) % G.numRedWarps = w0.val := rfl
      omega
    have htStartLt : G.chTokenStart c₀ + w0.val < G.chTokenEnd c₀ := by omega
    refine ⟨fun _ hx => by simp [L, Launch.initial] at hx,
      fun _ hx => by simp [L, Launch.initial] at hx,
      fun hOr => by
        simp [L, Launch.initial, hST.warpHead, hST.warpRetired] at hOr,
      ⟨some (.loadSH (G.chTokenStart c₀ + w0.val) 0 (fun _ => 0) (fun _ => 0)),
        Or.inl (by
          simp [L, Launch.initial, generalCombineS4LaunchWith, generalCombineStart, aRed, extRedAgent, extRecvCta,
            Nat.mul_add_mod_self_left, two_mul_add_one_div_two, c₀.isLt, s₀.isLt, w0.isLt, htStartLt]),
        ⟨by omega, htStartLt, by simp [Nat.mod_eq_of_lt w0.isLt], Nat.lt_of_le_of_lt (Nat.zero_le _) s₀.isLt, fun _ h0 => by omega⟩,
        fun hRL => by rcases hRL with h1 | ⟨_, h2⟩ <;> omega⟩,
      ⟨some (.waitRoom 0),
        Or.inl (by
          simp [L, Launch.initial, generalCombineS4LaunchWith, generalCombineStart, aSend, extSenderAgent, extSendCta,
            Nat.mul_mod_right, Nat.mul_div_right _ (by decide : 0 < 2), c₀.isLt, s₀.isLt, d₀.isLt]),
        trivial, fun hWC => by dsimp only [SenderWroteCap] at hWC; omega⟩⟩
  intro hDRF
  obtain ⟨sched, f, hRun, hComp⟩ :=
    generalCombineS4_canCompleteFromEveryPrefix G back true false false σ₀ hCap hAN hRL hST [] _ (.nil _)
  have hRI := hRunInv (genExecInv_initial G back true false false σ₀ hAN hST) hInitRI hRun
  have hSoundF := genSoundInv_run G true false false true σ₀ hRun
  rcases hRI with ⟨hNoSysRel, hOwn, -, -, ⟨oS, hpcS, -, hPair⟩⟩
  have hOSNone : oS = none := by
    cases oS with
    | none => rfl
    | some phS =>
      exfalso; rcases hpcS with h1 | ⟨h2, hG⟩
      · rw [hComp.1 _] at h1; cases h1
      · rw [hComp.1 _] at h2; cases phS with
        | waitRoom _ => simp [genSenderWaitingGuard] at hG; simp [genSenderNext, hG, Next.cursor] at h2
        | _ => simp [genSenderNext, Next.cursor] at h2
  subst hOSNone
  obtain ⟨i, j, v, hij, hi, hj⟩ := hPair trivial
  let stP0 : Occurrence := .issued aSend ⟨aSend, .access .store p0 .plain, .store (MemCell.real v)⟩
  have hNoHB : ¬ HB L f.history p0 i j := by
    intro hHB
    have hPj := gen_no_hb_out_of_pred (P := fun _ z => z.owner.cta? = some recvCta)
      (fun _ x hx _ =>
        ⟨fun ea he => (hSoundF.2.2 x (List.mem_of_getElem? hx)).2 ea.1 ea.2 he,
         (hOwn x (List.mem_of_getElem? hx)).2⟩)
      (fun _ _ x y _ hx hy hP ⟨a', hpx, hpy⟩ => by
        have hx' := (hOwn x (List.mem_of_getElem? hx)).1 a' hpx
        have hy' := (hOwn y (List.mem_of_getElem? hy)).1 a' hpy
        dsimp only at hP ⊢; rw [hy', ← hx']; exact hP)
      (fun _ _ x y a b c m _ hx hy hP hax hby hrel hSync => by
        have hxMem := List.mem_of_getElem? hx
        have hyMem := List.mem_of_getElem? hy
        have hxa : a.1 = x.owner := by
          cases x with
          | segment _ _ _ => cases hax
          | issued _ _ => simp only [Occurrence.event?, Option.some.injEq] at hax; exact (congrArg Prod.fst hax).symm
          | delivered _ _ _ => exact False.elim ((hOwn _ hxMem).2 _ _ _ rfl)
        have hyb : b.1 = y.owner := by
          cases y with
          | segment _ _ _ => cases hby
          | issued _ _ => simp only [Occurrence.event?, Option.some.injEq] at hby; exact (congrArg Prod.fst hby).symm
          | delivered _ _ _ => exact False.elim ((hOwn _ hyMem).2 _ _ _ rfl)
        obtain ⟨_, m1, m2, hr1, _, hPairs⟩ := hSync
        rcases hNoSysRel x hxMem a.1 a.2 _ m1 hax (hxa ▸ hP) hr1 with rfl | rfl | rfl
        · cases m2 <;> simp [Mode.Pairs] at hPairs
        · cases m2 <;> simp [Mode.Pairs, MemOrder.releases] at hPairs
        · cases m2 with
          | plain => simp [Mode.Pairs] at hPairs
          | shmem _ => simp [Mode.Pairs] at hPairs
          | atomic sc' o' =>
            simp only [Mode.Pairs, Scope.covers] at hPairs
            have hEqCta := hPairs.2.2.1.2
            rw [hxa, hyb] at hEqCta
            dsimp only at hP ⊢; rw [← hEqCta]; exact hP)
      hHB ldP0 stP0 hi hj (by simp [ldP0, Occurrence.owner, aRed, extRedAgent, Agent.cta?, recvCta])
    simp [stP0, Occurrence.owner, aSend, extSenderAgent, extSendCta, recvCta, extRecvCta, Agent.cta?] at hPj
  exact hDRF sched f hRun ⟨i, j, ldP0, stP0, p0, .load, .store, .plain, .plain,
    hij, hi, hj, by simp [ldP0, Occurrence.access, Event.accesses],
    by simp [stP0, Occurrence.access, Event.accesses], Or.inr rfl,
    by simp [Mode.AtomicFor], hNoHB⟩

/-! ## Section 10: Frame Preservation & Complete Axiom / Trust Audits -/

/-- Frame preservation for `generalCombineS4LaunchWith`: preserves `numRanks` and every global
memory cell outside `{"channel_x_buffers", "channel_tail_idx", "channel_head_idx", "recv_x"}`.
(In particular, all cached K25/K26 metadata — `rank_prefix_matrix`, `recv_topk_idx`,
`recv_topk_weights`, `"x"`, `"send_head"` — survive K28 untouched!) -/
theorem generalCombineS4_preserves_numRanks_and_frame (G : GeneralCombineParams)
    (hr cp wrp symmOn : Bool) (σ₀ : DistState) {sched : Schedule} {f : Config GenCombinePC}
    (hRun : Run (generalCombineS4LaunchWith G hr cp wrp symmOn)
      ((generalCombineS4LaunchWith G hr cp wrp symmOn).initial σ₀) sched f) :
    f.mem.numRanks = σ₀.numRanks ∧
    ∀ (r : Rank) (reg : VeriTile.Triton.RegionName) (off : Nat),
      reg ≠ "channel_x_buffers" → reg ≠ "channel_tail_idx" →
      reg ≠ "channel_head_idx" → reg ≠ "recv_x" →
      f.mem.cell ⟨.global r, reg, off⟩ = σ₀.cell ⟨.global r, reg, off⟩ := by
  let L := generalCombineS4LaunchWith G hr cp wrp symmOn
  have hInv : ∀ {u w : Config GenCombinePC} {sc : Schedule},
      (u.mem.numRanks = σ₀.numRanks ∧
        ∀ (r : Rank) (reg : VeriTile.Triton.RegionName) (off : Nat),
          reg ≠ "channel_x_buffers" → reg ≠ "channel_tail_idx" →
          reg ≠ "channel_head_idx" → reg ≠ "recv_x" →
          u.mem.cell ⟨.global r, reg, off⟩ = σ₀.cell ⟨.global r, reg, off⟩) →
      (∀ a h t k, u.pc a = some (.waiting h t k) →
        t = [] ∧ (∀ tr, h.event ≠ .initiate tr) ∧ (∀ p m, h.event ≠ .access .update p m) ∧
        (∀ b, h.event ≠ .bump b) ∧
        ∀ p m, (.store, p, m) ∈ h.event.accesses →
          (∃ cta, p.space = .shared cta) ∨
          p.region ∈ (["channel_x_buffers", "channel_tail_idx", "channel_head_idx", "recv_x"] : List VeriTile.Triton.RegionName)) →
      u.pending = [] →
      Run L u sc w →
      w.mem.numRanks = σ₀.numRanks ∧
      ∀ (r : Rank) (reg : VeriTile.Triton.RegionName) (off : Nat),
        reg ≠ "channel_x_buffers" → reg ≠ "channel_tail_idx" →
        reg ≠ "channel_head_idx" → reg ≠ "recv_x" →
        w.mem.cell ⟨.global r, reg, off⟩ = σ₀.cell ⟨.global r, reg, off⟩ := by
    intro u w sc hF hW hP hrn
    induction hrn with
    | nil => exact hF
    | @cons u1 v1 _ _ _ hst _ ih =>
      cases hst with
      | @segment a pc seg mem atPC hseg _ _ hrun =>
        have : seg = Protocol.idleSegment a := hseg; subst this; simp [Protocol.idleSegment] at hrun; subst hrun
        refine ih hF (fun b h t k hpc => ?_) hP
        by_cases hba : b = a
        · subst hba; simp only [Function.update_self] at hpc
          cases hnx : (L.program b).next pc u1.mem with
          | finish => simp [hnx, Next.cursor] at hpc
          | emitGroup h0 t0 k0 =>
            simp only [hnx, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            obtain ⟨rfl, rfl, rfl⟩ := hpc
            have hProps := genCombineProgram_emit_props G hnx
            refine ⟨hProps.1, hProps.2.2.2, ?_, ?_, ?_⟩
            · simp only [L, generalCombineS4LaunchWith, generalCombineProgram] at hnx
              cases b with
              | group cta s =>
                cases cta with | mk d pid =>
                cases pid with
                | nil => cases pc <;> simp at hnx
                | cons bx tl =>
                  cases tl with
                  | cons _ _ => cases pc <;> simp at hnx
                  | nil =>
                    cases pc with
                    | sender ph =>
                      dsimp only at hnx; split_ifs at hnx
                      · cases ph with
                        | waitRoom _ =>
                          simp only [genSenderNext] at hnx; split_ifs at hnx
                          obtain ⟨rfl, -, -⟩ := hnx; intro _ _ hc; cases hc
                        | loadSrc _ _ _ | storeSlot _ _ _ _ | pubTail _ => simp only [genSenderNext, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx; intro _ _ hc; cases hc
                    | coord _ => simp at hnx
                    | red ph =>
                      cases s with
                      | zero => simp at hnx
                      | succ w =>
                        dsimp only at hnx; split_ifs at hnx
                        · cases ph with
                          | done => simp [genRedNext] at hnx
                          | loadSH _ _ _ _ =>
                            simp only [genRedNext] at hnx; split_ifs at hnx
                            obtain ⟨rfl, -, -⟩ := hnx; intro _ _ hc; cases hc
                          | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ _ | storeOut _ _ _ _ | storeWH _ _ _ | retire => simp only [genRedNext, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx; intro _ _ hc; cases hc
              | thread cta warp lane =>
                cases cta with | mk s pid =>
                cases pid with
                | nil => cases pc <;> simp at hnx
                | cons bx tl =>
                  cases tl with
                  | cons _ _ => cases pc <;> simp at hnx
                  | nil =>
                    cases warp with
                    | succ _ => cases pc <;> simp at hnx
                    | zero =>
                      cases pc with
                      | coord ph =>
                        dsimp only at hnx; split_ifs at hnx
                        · cases ph with
                          | done => simp [genCoordNext] at hnx
                          | checkRet _ _ _ | ldTail _ | stSharedTail _ _ | scanRet _ _ _ | scanHead _ _ _ | stHead _ =>
                            simp only [genCoordNext, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx; intro _ _ hc; cases hc
                      | _ => simp at hnx
              | _ => cases pc <;> simp at hnx
            · simp only [L, generalCombineS4LaunchWith, generalCombineProgram] at hnx
              cases b with
              | group cta s =>
                cases cta with | mk d pid =>
                cases pid with
                | nil => cases pc <;> simp at hnx
                | cons bx tl =>
                  cases tl with
                  | cons _ _ => cases pc <;> simp at hnx
                  | nil =>
                    cases pc with
                    | sender ph =>
                      dsimp only at hnx; split_ifs at hnx
                      · cases ph with
                        | waitRoom _ =>
                          simp only [genSenderNext] at hnx; split_ifs at hnx
                          obtain ⟨rfl, -, -⟩ := hnx; intro _ hc; cases hc
                        | loadSrc _ _ _ | storeSlot _ _ _ _ | pubTail _ => simp only [genSenderNext, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx; intro _ hc; cases hc
                    | coord _ => simp at hnx
                    | red ph =>
                      cases s with
                      | zero => simp at hnx
                      | succ w =>
                        dsimp only at hnx; split_ifs at hnx
                        · cases ph with
                          | done => simp [genRedNext] at hnx
                          | loadSH _ _ _ _ =>
                            simp only [genRedNext] at hnx; split_ifs at hnx
                            obtain ⟨rfl, -, -⟩ := hnx; intro _ hc; cases hc
                          | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ _ | storeOut _ _ _ _ | storeWH _ _ _ | retire => simp only [genRedNext, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx; intro _ hc; cases hc
              | thread cta warp lane =>
                cases cta with | mk s pid =>
                cases pid with
                | nil => cases pc <;> simp at hnx
                | cons bx tl =>
                  cases tl with
                  | cons _ _ => cases pc <;> simp at hnx
                  | nil =>
                    cases warp with
                    | succ _ => cases pc <;> simp at hnx
                    | zero =>
                      cases pc with
                      | coord ph =>
                        dsimp only at hnx; split_ifs at hnx
                        · cases ph with
                          | done => simp [genCoordNext] at hnx
                          | checkRet _ _ _ | ldTail _ | stSharedTail _ _ | scanRet _ _ _ | scanHead _ _ _ | stHead _ =>
                            simp only [genCoordNext, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx; intro _ hc; cases hc
                      | _ => simp at hnx
              | _ => cases pc <;> simp at hnx
            · intro p m hm
              simp only [L, generalCombineS4LaunchWith, generalCombineProgram] at hnx
              cases b with
              | group cta s =>
                cases cta with | mk d pid =>
                cases pid with
                | nil => cases pc <;> simp at hnx
                | cons bx tl =>
                  cases tl with
                  | cons _ _ => cases pc <;> simp at hnx
                  | nil =>
                    cases pc with
                    | sender ph =>
                      dsimp only at hnx; split_ifs at hnx
                      · cases ph with
                        | waitRoom _ =>
                          simp only [genSenderNext] at hnx; split_ifs at hnx
                          obtain ⟨rfl, -, -⟩ := hnx; simp [Event.accesses] at hm
                        | loadSrc _ _ _ => simp only [genSenderNext, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx; simp [Event.accesses] at hm
                        | storeSlot _ _ _ _ => simp only [genSenderNext, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx; simp [Event.accesses] at hm; rw [hm.1]; exact Or.inr (by simp [extChannelSlot])
                        | pubTail _ => simp only [genSenderNext, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx; simp [Event.accesses] at hm; rw [hm.1]; exact Or.inr (by simp [extChannelTail])
                    | coord _ => simp at hnx
                    | red ph =>
                      cases s with
                      | zero => simp at hnx
                      | succ w =>
                        dsimp only at hnx; split_ifs at hnx
                        · cases ph with
                          | done => simp [genRedNext] at hnx
                          | loadSH _ _ _ _ =>
                            simp only [genRedNext] at hnx; split_ifs at hnx
                            obtain ⟨rfl, -, -⟩ := hnx; simp [Event.accesses] at hm
                          | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ _ => simp only [genRedNext, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx; simp [Event.accesses] at hm
                          | storeOut _ _ _ _ => simp only [genRedNext, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx; simp [Event.accesses] at hm; rw [hm.1]; exact Or.inr (by simp [extRecvOut])
                          | storeWH _ _ _ => simp only [genRedNext, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx; simp [Event.accesses] at hm; rw [hm.1]; exact Or.inl ⟨_, rfl⟩
                          | retire => simp only [genRedNext, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx; simp [Event.accesses] at hm; rw [hm.1]; exact Or.inl ⟨_, rfl⟩
              | thread cta warp lane =>
                cases cta with | mk s pid =>
                cases pid with
                | nil => cases pc <;> simp at hnx
                | cons bx tl =>
                  cases tl with
                  | cons _ _ => cases pc <;> simp at hnx
                  | nil =>
                    cases warp with
                    | succ _ => cases pc <;> simp at hnx
                    | zero =>
                      cases pc with
                      | coord ph =>
                        dsimp only at hnx; split_ifs at hnx
                        · cases ph with
                          | done => simp [genCoordNext] at hnx
                          | checkRet _ _ _ | ldTail _ | scanRet _ _ _ | scanHead _ _ _ =>
                            simp only [genCoordNext, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx; simp [Event.accesses] at hm
                          | stSharedTail _ _ =>
                            simp only [genCoordNext, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx; simp [Event.accesses] at hm; rw [hm.1]; exact Or.inl ⟨_, rfl⟩
                          | stHead _ =>
                            simp only [genCoordNext, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx; simp [Event.accesses] at hm; rw [hm.1]; exact Or.inr (by simp [extChannelHead])
                      | _ => simp at hnx
              | _ => cases pc <;> simp at hnx
        · simp only [Function.update_of_ne hba] at hpc; exact hW b h t k hpc
      | @fire a h t k final vals atPC _ hevs =>
        obtain ⟨rfl, hNoInit, hNoUpd, hNoBump, hSt⟩ := hW a h t k atPC
        have hPut : ∀ m p v, L.cells.put m p v = m.putCell p v := fun _ _ _ => rfl
        cases hevs with | @cons _ _ mem pend _ _ _ _ _ _ _ hfire hrest =>
          cases hrest
          have hPend' : pend = [] := by
            cases hfire with
            | initiate _ tr _ => exact absurd rfl (hNoInit tr)
            | _ => exact hP
          have hF' : mem.numRanks = σ₀.numRanks ∧
              ∀ (r : Rank) (reg : VeriTile.Triton.RegionName) (off : Nat),
                reg ≠ "channel_x_buffers" → reg ≠ "channel_tail_idx" →
                reg ≠ "channel_head_idx" → reg ≠ "recv_x" →
                mem.cell ⟨.global r, reg, off⟩ = σ₀.cell ⟨.global r, reg, off⟩ := by
            cases hfire with
            | store _ p m val =>
              refine ⟨hF.1, fun r reg off h1 h2 h3 h4 => ?_⟩
              have hP := hSt p m (by simp [Event.accesses])
              have hne : (⟨.global r, reg, off⟩ : Addr) ≠ p := fun hEq => by
                subst hEq; rcases hP with ⟨_, hs⟩ | hmem
                · cases hs
                · simp [h1, h2, h3, h4] at hmem
              rw [hPut, DistState.cell_putCell_ne _ hne]; exact hF.2 r reg off h1 h2 h3 h4
            | load _ _ _ => exact hF
            | wait _ _ _ _ _ _ => exact hF
            | update _ p m _ => exact absurd rfl (hNoUpd p m)
            | fence _ _ => exact hF
            | bump _ b _ _ => exact absurd rfl (hNoBump b)
            | discardAdd _ _ _ _ => exact absurd rfl (hNoBump _)
            | initiate _ tr _ => exact absurd rfl (hNoInit tr)
          refine ih hF' (fun b h0 t0 k0 hpc => ?_) hPend'
          by_cases hba : b = a
          · subst hba; simp at hpc
          · simp only [Function.update_of_ne hba] at hpc; exact hW b h0 t0 k0 hpc
      | @deliver pre post o _ _ hEq => rw [hP] at hEq; cases pre <;> cases hEq
  exact hInv ⟨rfl, fun _ _ _ _ _ _ _ => rfl⟩
    (fun a h t k hpc => by
      simp only [Launch.initial] at hpc
      cases hS : generalCombineStart G a <;> simp at hpc)
    rfl hRun

/-! ### Axiom and Trust Audits -/

#axiomsClean GeneralCombineParams.cap_pos
#axiomsClean GeneralCombineParams.tokensPerChannel_mul_ge
#axiomsClean GeneralCombineParams.tokensPerChannel_pos
#axiomsClean GeneralCombineParams.chTokenStart_le_end
#axiomsClean GeneralCombineParams.chTokenEnd_le_T
#axiomsClean GeneralCombineParams.token_mem_own_channel
#axiomsClean GeneralCombineParams.token_channel_unique
#axiomsClean GeneralCombineParams.chPos_mono
#axiomsClean GeneralCombineParams.chPos_le_chCount
#axiomsClean GeneralCombineParams.chPos_start
#axiomsClean GeneralCombineParams.chPos_succ
#axiomsClean GeneralCombineParams.chPos_sub_le
#axiomsClean GeneralCombineParams.chCount_le_T
#axiomsClean GeneralCombineParams.chChunkEnd_le_count
#axiomsClean GeneralCombineParams.chSendHead_nonneg
#axiomsClean GeneralCombineParams.chSendHead_toNat
#axiomsClean GeneralCombineParams.nextHead_chSendHead
#axiomsClean GeneralCombineParams.nextHead_chSendHead_mono
#axiomsClean GeneralCombineParams.chPos_injective
#axiomsClean GeneralCombineParams.chPos_exists_routed
#axiomsClean extWarpRetired_inj
#axiomsClean generalCombineS4_soundLaunchWith
#axiomsClean generalCombineS4_soundLaunch
#axiomsClean generalCombineS4_noFault
#axiomsClean generalCombineS4_complete_post
#axiomsClean generalCombineS4_drf
#axiomsClean generalCombineS4_safe
#axiomsClean generalCombineS4_implementsAll
#axiomsClean generalCombineS4_canCompleteFromEveryPrefix
#axiomsClean generalCombineS4_completes
#axiomsClean generalCombineS4_hCap_sharp_safe_and_not_completes
#axiomsClean generalCombineS4_hCap_sharp_concrete_not_completes
#axiomsClean generalCombineS4_nonSymm_fault
#axiomsClean generalCombineS4_ctaOrWarpRetiredPlain_not_drf
#axiomsClean generalCombineS4_ctaSharedPlain_not_drf
#axiomsClean generalCombineS4_warpRetiredPlain_not_drf
#axiomsClean generalCombineS4_twoFlag_not_drf
#axiomsClean generalCombineS4_relaxedHead_not_drf
#axiomsClean generalCombineS4_preserves_numRanks_and_frame

/--
info: Trust assumptions used by generalCombineS4_soundLaunch:
  none
-/
#guard_msgs in #print_trust_assumptions generalCombineS4_soundLaunch

/--
info: Trust assumptions used by generalCombineS4_noFault:
  none
-/
#guard_msgs in #print_trust_assumptions generalCombineS4_noFault

/--
info: Trust assumptions used by generalCombineS4_complete_post:
  none
-/
#guard_msgs in #print_trust_assumptions generalCombineS4_complete_post

/--
info: Trust assumptions used by generalCombineS4_drf:
  none
-/
#guard_msgs in #print_trust_assumptions generalCombineS4_drf

/--
info: Trust assumptions used by generalCombineS4_safe:
  none
-/
#guard_msgs in #print_trust_assumptions generalCombineS4_safe

/--
info: Trust assumptions used by generalCombineS4_implementsAll:
  none
-/
#guard_msgs in #print_trust_assumptions generalCombineS4_implementsAll

/--
info: Trust assumptions used by generalCombineS4_canCompleteFromEveryPrefix:
  none
-/
#guard_msgs in #print_trust_assumptions generalCombineS4_canCompleteFromEveryPrefix

/--
info: Trust assumptions used by generalCombineS4_completes:
  none
-/
#guard_msgs in #print_trust_assumptions generalCombineS4_completes

/--
info: Trust assumptions used by generalCombineS4_hCap_sharp_safe_and_not_completes:
  none
-/
#guard_msgs in #print_trust_assumptions generalCombineS4_hCap_sharp_safe_and_not_completes

/--
info: Trust assumptions used by generalCombineS4_hCap_sharp_concrete_not_completes:
  none
-/
#guard_msgs in #print_trust_assumptions generalCombineS4_hCap_sharp_concrete_not_completes

/--
info: Trust assumptions used by generalCombineS4_nonSymm_fault:
  none
-/
#guard_msgs in #print_trust_assumptions generalCombineS4_nonSymm_fault

/--
info: Trust assumptions used by generalCombineS4_ctaOrWarpRetiredPlain_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions generalCombineS4_ctaOrWarpRetiredPlain_not_drf

/--
info: Trust assumptions used by generalCombineS4_ctaSharedPlain_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions generalCombineS4_ctaSharedPlain_not_drf

/--
info: Trust assumptions used by generalCombineS4_warpRetiredPlain_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions generalCombineS4_warpRetiredPlain_not_drf

/--
info: Trust assumptions used by generalCombineS4_twoFlag_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions generalCombineS4_twoFlag_not_drf

/--
info: Trust assumptions used by generalCombineS4_relaxedHead_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions generalCombineS4_relaxedHead_not_drf

/--
info: Trust assumptions used by generalCombineS4_preserves_numRanks_and_frame:
  none
-/
#guard_msgs in #print_trust_assumptions generalCombineS4_preserves_numRanks_and_frame

end VeriTile.Bench.TileScaleDeepEPV1Combine.ParametricS4General
