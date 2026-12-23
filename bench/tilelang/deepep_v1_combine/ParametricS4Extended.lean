import bench.tilelang.deepep_v1_combine.ParametricS4
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # DeepEP v1 K28 Extended Parametric S4 (`#2610`): Multi-Channel, Multi-Hidden, Chunked, Multi-Reduction-Warp

UNSIGNED. Extension outside the signed claim; this module does NOT replace any row of the K28
sign package (rows 467–480, currently unsigned). New statements only; no existing signed or
proposed statement changes.

`ParametricS4.lean` (`#2670`) proved the N-agent S4 memory-model judgments for the repaired
G2(a) + G3 (`#636`) variant of K28 (`combine_main`, `DC:119–352`) with four source parameters
fixed: one channel (`num_sms = 2`), scalar hidden dimension (`hidden = 1`), single-token chunks
(`num_max_send_tokens = 1`), and one reduction warp per receiver CTA (`numRedWarps = 1`).

This standalone module relaxes all four parameters simultaneously in an extended S4 launch
`extendedCombineS4Launch` for the **repaired G2(a) + G3 (`#636`) variant** (not the pinned
`combine.py` source as written, where `DC:265` is `sem="relaxed"` and `DC:343`, `DC:350` are
plain stores):
1. **`numChannels ≥ 1`** (`num_sms = 2 * numChannels`, `DC:135, 145, 147, 270–273`): partitions
   each rank's `T` tokens into contiguous disjoint channel slices `[chTokenStart c, chTokenEnd c)`
   with independent per-channel CTAs `extSendCta c d` / `extRecvCta c s`, ring buffers, and
   head/tail counters.
2. **`hidden ≥ 1`** (`ι = Fin hidden`, `DC:189, 308–325`): full vector rows transferred and
   reduced coordinate-by-coordinate into `recv_x[t, h]`.
3. **`chunk ≥ 1`** (`num_max_send_tokens`, `DC:173–218`): each sender writes up to `chunk` tokens
   per round after a single room wait on `channel_head_idx` and publishes one `sys`-release
   `channel_tail_idx` per chunk.
4. **`numRedWarps ≥ 1`** (`warps - 1` reduction warps, `DC:258–265, 276, 343–350`): reduction
   warps `w : Fin numRedWarps` iterate round-robin (`tokenStart + w, tokenStart + w + numRedWarps, ...`);
   under the repaired G2(a) + G3 (`#636`) memory orderings, each warp CTA-releases its own
   `warp_channel_head_idx[w, d]` (and stores `chCount` on retirement in place of the source's
   `warp_retired` flag; see below), while the coordinator lane `d` CTA-acquires all
   `w : Fin numRedWarps` before publishing `channel_head_idx[c, d] := chTargetHead c s d b` with
   `sys`-release ordering.

### Model Side Conditions (`hCap`, `hSentinel`)
- **Capacity (`hCap : chunk + (numRedWarps - 1) ≤ cap`):** sufficient for liveness (for this
  model's coordinator). Once `shared_channel_tail_idx ≥ chChunkEnd c s d b`, every reduction warp
  reaches `warp_channel_head_idx[w, d] ≥ chChunkEnd c s d b - (numRedWarps - 1)`, which suffices
  to unblock the next chunk `chChunkEnd c s d (b + 1) ≤ chChunkEnd c s d b + chunk` whenever
  `chunk + (numRedWarps - 1) ≤ cap`. Safety and DRF (`drf`, `safe`, `noFault`, `implementsAll`,
  `complete_post`) hold without the `numRedWarps - 1` term (under `chunk ≤ cap`). At
  `(chunk = 1, numRedWarps = 1)` this reduces to `0 < cap`.
- **Sentinel (`hSentinel : T ≤ k27Sentinel`):** records the `DC:51` `last_head = 2^25` sentinel
  bound so trailing unrouted tokens never cap `warp_channel_head_idx` below `chCount`.
- Neither `hCap` nor `hSentinel` is a host assert of the pinned source (`combine.py` asserts only
  `hidden % 8 == 0` and fixes `threads = 768`, giving `numRedWarps = 23`).

### Remaining Idealized Aspects (Disclosed Honestly)
- **Narrower coordinator schedule than `DC:239–265`:** `extCoordNext` waits per chunk for
  `channel_tail_idx ≥ chChunkEnd`, then waits until every reduction warp reaches the fixed lagging
  target `chChunkEnd - (numRedWarps - 1)` before publishing that target, and publishes no final
  head; the pinned source (`DC:239–265`) is a non-blocking poll that publishes the running minimum
  over non-retired warps whenever that minimum grows. DRF, no-Fault, and completion therefore
  cover a subset of the source schedules.
- **Retirement substitution (`retireWH` vs `warp_retired`):** the pinned source sets the plain
  flag `warp_retired` (`DC:230–232`, `DC:350`) and the coordinator excludes retired warps
  (`DC:246–249`, `DC:261`) and exits when all warps are retired; this model substitutes storing
  `chCount` into `warp_channel_head_idx` (`retireWH`) and does not model the all-warps-retired
  coordinator exit.
- **Repaired variant, not pinned source as written:** the positive theorems prove the G2(a) + G3
  (`#636`) repair (`sys`-release on `channel_head_idx` and `cta`-release/acquire on
  `shared_channel_tail_idx` / `warp_channel_head_idx`), while the negative controls show `¬ DRF`
  under `headStoreRelaxed := true` (G2(a)) and/or `ctaSharedPlain := true` (G3).
- **Undischarged premises & routing consistency:** for relaxed parameters (`numChannels > 1`, etc.),
  `ExtAfterNotifyS4` and `ExtRowLayoutS4` are not discharged from K27 or K25/K26 (the bridge on
  `main` covers only the fixed slice). `ExtAfterNotifyS4` also assumes routing consistency: the
  `rank_prefix_matrix` and `channel_prefix_matrix` counts agree with `R` (`DC:152–164`).
- **Omitted auxiliary transfers:** the `src_idx` and `topk_weights` transfers (`DC:198–210`,
  `DC:327–339`) are not modeled.
- **Sender granularity and representation:** one sender warp-group agent per `(channel, s, d)`
  triple (the source splits a chunk across `warps_per_rank` sender warps with intra-CTA
  `T.sync_threads` before releasing `channel_tail_idx`); blocking S4 `.wait` events rather than
  spin loops, `Nat` counters rather than `int32`, exact real (`ℝ`) payloads rather than BF16/FP32
  rounding, and hand-written transcription (`#1606` / `#2582` / `#2622`). -/

namespace VeriTile.Bench.TileScaleDeepEPV1Combine.ParametricS4Extended

open scoped BigOperators
open VeriTile.Dist
open VeriTile.Triton (MemCell)
open VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric
open VeriTile.Bench.TileScaleDeepEPV1Combine.ParametricS4
  (readNatCell readIntCell readNatCellOpt readIntCellOpt readRealCellOpt)

/-! ## Section 1: Extended Parameters and Channel/Chunk/Warp Arithmetic -/

/-- Symbolic parameter bundle for extended K28 (`combine_main`). -/
structure ExtendedCombineParams where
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
  hCap : chunk + (numRedWarps - 1) ≤ cap
  hSentinel : T ≤ k27Sentinel
  R : MoERouting n T
  off : Fin numChannels → Fin n → Fin n → Nat

namespace ExtendedCombineParams

variable (E : ExtendedCombineParams)

theorem cap_pos : 0 < E.cap := by
  have := E.hChunk; have := E.hCap; omega

theorem chunk_le_cap : E.chunk ≤ E.cap := by
  have := E.hCap; omega

/-- Ceiling token stride per channel (`DC:270`). -/
def tokensPerChannel : Nat := (E.T + E.numChannels - 1) / E.numChannels

/-- Start token index of channel `c` (`DC:272`). -/
def chTokenStart (c : Fin E.numChannels) : Nat :=
  min (E.tokensPerChannel * c.val) E.T

/-- End token index (exclusive) of channel `c` (`DC:273`). -/
def chTokenEnd (c : Fin E.numChannels) : Nat :=
  min (E.chTokenStart c + E.tokensPerChannel) E.T

theorem tokensPerChannel_mul_ge : E.T ≤ E.tokensPerChannel * E.numChannels := by
  unfold tokensPerChannel
  have hC := E.hChannels
  by_cases hT : E.T = 0
  · simp [hT]
  · have h1 : E.T + E.numChannels - 1 = (E.T - 1) + E.numChannels := by omega
    have hdiv := Nat.div_add_mod (E.T + E.numChannels - 1) E.numChannels
    have hmod := Nat.mod_lt (E.T + E.numChannels - 1) hC
    rw [Nat.mul_comm]
    omega

theorem tokensPerChannel_pos (hT : 0 < E.T) : 0 < E.tokensPerChannel := by
  have h := E.tokensPerChannel_mul_ge
  by_contra h0
  have hz : E.tokensPerChannel = 0 := by omega
  rw [hz, Nat.zero_mul] at h
  omega

theorem chTokenStart_le_end (c : Fin E.numChannels) : E.chTokenStart c ≤ E.chTokenEnd c := by
  unfold chTokenEnd
  exact le_min (Nat.le_add_right _ _) (Nat.min_le_right _ _)

theorem chTokenEnd_le_T (c : Fin E.numChannels) : E.chTokenEnd c ≤ E.T :=
  Nat.min_le_right _ _

/-- Unique channel owning token `t : Fin E.T`. -/
def tokenChannel (t : Fin E.T) : Fin E.numChannels :=
  ⟨t.val / E.tokensPerChannel, by
    have hT : 0 < E.T := Nat.lt_of_le_of_lt (Nat.zero_le _) t.isLt
    have hP := E.tokensPerChannel_pos hT
    exact (Nat.div_lt_iff_lt_mul hP).2 (Nat.lt_of_lt_of_le t.isLt (by rw [Nat.mul_comm]; exact E.tokensPerChannel_mul_ge))⟩

theorem token_mem_own_channel (t : Fin E.T) :
    E.chTokenStart (E.tokenChannel t) ≤ t.val ∧ t.val < E.chTokenEnd (E.tokenChannel t) := by
  have hT : 0 < E.T := Nat.lt_of_le_of_lt (Nat.zero_le _) t.isLt
  have hP := E.tokensPerChannel_pos hT
  have hDM := Nat.div_add_mod t.val E.tokensPerChannel
  have hMod := Nat.mod_lt t.val hP
  have hMul : E.tokensPerChannel * (E.tokenChannel t).val ≤ t.val := by
    dsimp [tokenChannel]; omega
  have hLt : t.val < E.tokensPerChannel * (E.tokenChannel t).val + E.tokensPerChannel := by
    dsimp [tokenChannel]; omega
  have hMinEq : E.chTokenStart (E.tokenChannel t) = E.tokensPerChannel * (E.tokenChannel t).val :=
    Nat.min_eq_left (Nat.le_of_lt (Nat.lt_of_le_of_lt hMul t.isLt))
  constructor
  · rw [hMinEq]; exact hMul
  · unfold chTokenEnd; rw [hMinEq]; exact lt_min hLt t.isLt

theorem token_channel_unique (t : Fin E.T) (c : Fin E.numChannels)
    (hLo : E.chTokenStart c ≤ t.val) (hHi : t.val < E.chTokenEnd c) :
    c = E.tokenChannel t := by
  have hT : 0 < E.T := Nat.lt_of_le_of_lt (Nat.zero_le _) t.isLt
  have hP := E.tokensPerChannel_pos hT
  have hStLt : E.chTokenStart c < E.T := Nat.lt_of_le_of_lt hLo t.isLt
  have hStEq : E.chTokenStart c = E.tokensPerChannel * c.val := by
    unfold chTokenStart at hStLt ⊢
    omega
  rw [hStEq] at hLo
  have hEnLe : E.chTokenEnd c ≤ E.tokensPerChannel * c.val + E.tokensPerChannel := by
    unfold chTokenEnd; rw [hStEq]; exact Nat.min_le_left _ _
  have hLt : t.val < E.tokensPerChannel * c.val + E.tokensPerChannel := Nat.lt_of_lt_of_le hHi hEnLe
  apply Fin.ext
  dsimp [tokenChannel]
  have h1 : c.val ≤ t.val / E.tokensPerChannel := (Nat.le_div_iff_mul_le hP).2 (by rw [Nat.mul_comm]; exact hLo)
  have h2 : t.val / E.tokensPerChannel < c.val + 1 := (Nat.div_lt_iff_lt_mul hP).2 (by rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm]; exact hLt)
  omega

/-- Reduction warp owning token `t` within channel `c` (`DC:276`). -/
def tokenWarp (c : Fin E.numChannels) (t : Nat) : Fin E.numRedWarps :=
  ⟨(t - E.chTokenStart c) % E.numRedWarps, Nat.mod_lt _ E.hRedWarps⟩

/-- Channel-local routed token count in `[chTokenStart c, min t (chTokenEnd c))`. -/
def chPos (c : Fin E.numChannels) (s d : Fin E.n) (t : Nat) : Nat :=
  pos E.R s d (min t (E.chTokenEnd c)) - pos E.R s d (E.chTokenStart c)

/-- Total routed tokens from `d` to `s` in channel `c`. -/
def chCount (c : Fin E.numChannels) (s d : Fin E.n) : Nat :=
  E.chPos c s d (E.chTokenEnd c)

theorem chPos_mono (c : Fin E.numChannels) (s d : Fin E.n) {t₁ t₂ : Nat} (h : t₁ ≤ t₂) :
    E.chPos c s d t₁ ≤ E.chPos c s d t₂ := by
  unfold chPos
  exact Nat.sub_le_sub_right (pos_mono E.R s d (by omega : min t₁ (E.chTokenEnd c) ≤ min t₂ (E.chTokenEnd c))) _

theorem chPos_le_chCount (c : Fin E.numChannels) (s d : Fin E.n) (t : Nat) :
    E.chPos c s d t ≤ E.chCount c s d := by
  unfold chCount chPos
  rw [Nat.min_self]
  exact Nat.sub_le_sub_right (pos_mono E.R s d (Nat.min_le_right _ _)) _

theorem chPos_start (c : Fin E.numChannels) (s d : Fin E.n) :
    E.chPos c s d (E.chTokenStart c) = 0 := by
  unfold chPos
  rw [Nat.min_eq_left (E.chTokenStart_le_end c)]
  exact Nat.sub_self _

theorem chPos_succ (c : Fin E.numChannels) (s d : Fin E.n) (t : Fin E.T)
    (hLo : E.chTokenStart c ≤ t.val) (hHi : t.val < E.chTokenEnd c) :
    E.chPos c s d (t.val + 1) = E.chPos c s d t.val + (if d ∈ E.R.dest s t then 1 else 0) := by
  unfold chPos
  have h1 : min (t.val + 1) (E.chTokenEnd c) = t.val + 1 := Nat.min_eq_left hHi
  have h2 : min t.val (E.chTokenEnd c) = t.val := Nat.min_eq_left (Nat.le_of_lt hHi)
  rw [h1, h2, pos_succ]
  have hGe : pos E.R s d (E.chTokenStart c) ≤ pos E.R s d t.val := pos_mono E.R s d hLo
  omega

theorem chPos_sub_le (c : Fin E.numChannels) (s d : Fin E.n) {t₁ t₂ : Nat} (h : t₁ ≤ t₂) :
    E.chPos c s d t₂ - E.chPos c s d t₁ ≤ t₂ - t₁ := by
  have hBase : ∀ a b : Nat, a ≤ b → pos E.R s d b - pos E.R s d a ≤ b - a := by
    intro a b hab
    induction hab with
    | refl => simp
    | @step m hle ih =>
      by_cases hm : m < E.T
      · have hs : pos E.R s d (m + 1) = pos E.R s d m + if d ∈ E.R.dest s ⟨m, hm⟩ then 1 else 0 :=
          pos_succ E.R s d ⟨m, hm⟩
        have hpm := pos_mono E.R s d hle
        have hih : pos E.R s d m - pos E.R s d a ≤ m - a := ih
        change pos E.R s d (m + 1) - pos E.R s d a ≤ m + 1 - a
        rw [hs]
        have hstep1 : (if d ∈ E.R.dest s ⟨m, hm⟩ then 1 else 0) ≤ 1 := by split <;> omega
        have hle' : a ≤ m := hle
        omega
      · have hs := pos_succ_of_ge E.R s d (Nat.le_of_not_lt hm)
        change pos E.R s d (m + 1) - pos E.R s d a ≤ m + 1 - a
        rw [hs]
        have : pos E.R s d m - pos E.R s d a ≤ m - a := ih
        omega
  unfold chPos
  have hm1 : min t₁ (E.chTokenEnd c) ≤ min t₂ (E.chTokenEnd c) := by omega
  have hStep := hBase _ _ hm1
  have hMon1 := pos_mono E.R s d hm1
  have hDiff : min t₂ (E.chTokenEnd c) - min t₁ (E.chTokenEnd c) ≤ t₂ - t₁ := by omega
  omega

theorem chCount_le_T (c : Fin E.numChannels) (s d : Fin E.n) : E.chCount c s d ≤ E.T := by
  unfold chCount chPos
  have h1 := pos_le_self E.R s d (min (E.chTokenEnd c) (E.chTokenEnd c))
  have h2 := E.chTokenEnd_le_T c
  omega

/-- Chunk end index for round `b` (`DC:173`). -/
def chChunkEnd (c : Fin E.numChannels) (s d : Fin E.n) (b : Nat) : Nat :=
  min ((b + 1) * E.chunk) (E.chCount c s d)

/-- Target head published by coordinator at the end of chunk `b` (`DC:262–265`). -/
def chTargetHead (c : Fin E.numChannels) (s d : Fin E.n) (b : Nat) : Nat :=
  E.chChunkEnd c s d b - (E.numRedWarps - 1)

theorem chChunkEnd_le_count (c : Fin E.numChannels) (s d : Fin E.n) (b : Nat) :
    E.chChunkEnd c s d b ≤ E.chCount c s d :=
  Nat.min_le_right _ _

theorem chTargetHead_le_chunkEnd (c : Fin E.numChannels) (s d : Fin E.n) (b : Nat) :
    E.chTargetHead c s d b ≤ E.chChunkEnd c s d b :=
  Nat.sub_le _ _

theorem chTargetHead_unblocks_next_chunk (c : Fin E.numChannels) (s d : Fin E.n) (b : Nat) :
    E.chChunkEnd c s d (b + 1) - E.cap ≤ E.chTargetHead c s d b := by
  unfold chTargetHead chChunkEnd
  have hCap := E.hCap
  have hStep : (b + 1 + 1) * E.chunk = (b + 1) * E.chunk + E.chunk := by
    rw [Nat.add_mul, Nat.one_mul]
  rw [hStep]
  omega

/-- Per-channel post-K27 `send_head[t, d]` on rank `s` (`DC:51–69`). -/
def chSendHead (c : Fin E.numChannels) (s : Fin E.n) (t : Fin E.T) (d : Fin E.n) : Int :=
  if d ∈ E.R.dest s t then (E.chPos c s d t.val : Int)
  else if E.chPos c s d (t.val + 1) < E.chCount c s d then -(E.chPos c s d (t.val + 1) : Int) - 1
  else -(k27Sentinel : Int) - 1

theorem chSendHead_nonneg (c : Fin E.numChannels) (s : Fin E.n) (t : Fin E.T) (d : Fin E.n) :
    0 ≤ E.chSendHead c s t d ↔ d ∈ E.R.dest s t := by
  unfold chSendHead
  by_cases h : d ∈ E.R.dest s t
  · simp [h]
  · simp only [h, if_false, iff_false, not_le]; split <;> omega

theorem chSendHead_toNat (c : Fin E.numChannels) (s : Fin E.n) (t : Fin E.T) (d : Fin E.n)
    (h : d ∈ E.R.dest s t) : (E.chSendHead c s t d).toNat = E.chPos c s d t.val := by
  simp [chSendHead, h]

theorem nextHead_chSendHead (c : Fin E.numChannels) (s : Fin E.n) (t : Fin E.T) (d : Fin E.n)
    (hLo : E.chTokenStart c ≤ t.val) (hHi : t.val < E.chTokenEnd c) :
    nextHead (E.chSendHead c s t d) = E.chPos c s d (t.val + 1) ∨
      (nextHead (E.chSendHead c s t d) = k27Sentinel ∧ E.chPos c s d (t.val + 1) = E.chCount c s d) := by
  have hLe := E.chPos_le_chCount c s d (t.val + 1)
  have hSucc := E.chPos_succ c s d t hLo hHi
  unfold nextHead chSendHead
  by_cases h : d ∈ E.R.dest s t
  · left; simp only [h, ↓reduceIte] at hSucc ⊢; omega
  · simp only [h, ↓reduceIte, Nat.add_zero] at hSucc ⊢
    by_cases hlt : E.chPos c s d (t.val + 1) < E.chCount c s d
    · left; simp only [hlt, ↓reduceIte]; split <;> omega
    · right; simp only [hlt, ↓reduceIte]; refine ⟨?_, by omega⟩; split <;> omega

theorem nextHead_chSendHead_ge_pos (c : Fin E.numChannels) (s : Fin E.n) (t : Fin E.T) (d : Fin E.n)
    (hLo : E.chTokenStart c ≤ t.val) (hHi : t.val < E.chTokenEnd c)
    (hBound : E.chCount c s d ≤ k27Sentinel ∨ E.chPos c s d (t.val + 1) < E.chCount c s d) :
    E.chPos c s d (t.val + 1) ≤ nextHead (E.chSendHead c s t d) := by
  rcases E.nextHead_chSendHead c s t d hLo hHi with hEq | ⟨hEq, hFull⟩
  · omega
  · rcases hBound with hSent | hLt
    · omega
    · omega

/-- Unique token `t` in channel `c` mapped to channel-local slot position `k < chCount c s d`. -/
theorem chPos_injective (c : Fin E.numChannels) (s d : Fin E.n)
    {t₁ t₂ : Fin E.T}
    (hLo₁ : E.chTokenStart c ≤ t₁.val) (hHi₁ : t₁.val < E.chTokenEnd c) (hr₁ : d ∈ E.R.dest s t₁)
    (hLo₂ : E.chTokenStart c ≤ t₂.val) (hHi₂ : t₂.val < E.chTokenEnd c) (hr₂ : d ∈ E.R.dest s t₂)
    (hEq : E.chPos c s d t₁.val = E.chPos c s d t₂.val) : t₁ = t₂ := by
  by_contra hne
  have hval : t₁.val ≠ t₂.val := fun h => hne (Fin.ext h)
  rcases Nat.lt_or_gt_of_ne hval with hlt | hgt
  · have h1 := E.chPos_succ c s d t₁ hLo₁ hHi₁
    simp only [hr₁, ↓reduceIte] at h1
    have h2 := E.chPos_mono c s d (by omega : t₁.val + 1 ≤ t₂.val)
    omega
  · have h1 := E.chPos_succ c s d t₂ hLo₂ hHi₂
    simp only [hr₂, ↓reduceIte] at h1
    have h2 := E.chPos_mono c s d (by omega : t₂.val + 1 ≤ t₁.val)
    omega

end ExtendedCombineParams

/-! ## Section 2: Agents, Addresses, and Extended S4 Program / Launch -/

/-- Sender CTA for channel `c` on peer rank `d` (`bx = 2 * c`). -/
def extSendCta (c d : Nat) : Cta := ⟨d, [2 * c]⟩

/-- Receiver CTA for channel `c` on receiver rank `s` (`bx = 2 * c + 1`). -/
def extRecvCta (c s : Nat) : Cta := ⟨s, [2 * c + 1]⟩

/-- Sender warp group `d → s` in channel `c`. -/
def extSenderAgent (c s d : Nat) : Agent := .group (extSendCta c d) s

/-- Coordinator lane `d` of warp 0 in receiver CTA `(c, s)`. -/
def extCoordAgent (c s d : Nat) : Agent := .thread (extRecvCta c s) 0 d

/-- Reduction warp `w` (`warp_id = w + 1`) in receiver CTA `(c, s)`. -/
def extRedAgent (c s w : Nat) : Agent := .group (extRecvCta c s) (w + 1)

/-- Sender input cell `x[idx, h]` on rank `d`. -/
def extXAddr (hidden d idx h : Nat) : Addr := ⟨.global d, "x", idx * hidden + h⟩

/-- Post-K27 `send_head[t, d]` cell on rank `s`. -/
def extSendHeadAddr (n s t d : Nat) : Addr := ⟨.global s, "send_head", t * n + d⟩

/-- Symmetric ring buffer cell `channel_x_buffers[c, d, m, h]` on rank `s`. -/
def extChannelSlot (_cap hidden c s d m h : Nat) : Addr :=
  ⟨.global s, "channel_x_buffers", Nat.pair c (Nat.pair d (m * hidden + h))⟩

/-- Cross-rank tail index `channel_tail_idx[c, d]` on rank `s`. -/
def extChannelTail (c s d : Nat) : Addr := ⟨.global s, "channel_tail_idx", Nat.pair c d⟩

/-- Cross-rank head index `channel_head_idx[c, d]` on rank `s`. -/
def extChannelHead (c s d : Nat) : Addr := ⟨.global s, "channel_head_idx", Nat.pair c d⟩

/-- CTA-shared tail relay `shared_channel_tail_idx[d]` in receiver CTA `(c, s)`. -/
def extSharedTail (c s d : Nat) : Addr := ⟨.shared (extRecvCta c s), "shared_channel_tail_idx", d⟩

/-- CTA-shared per-warp head `warp_channel_head_idx[w, d]` in receiver CTA `(c, s)`. -/
def extWarpHead (c s w d : Nat) : Addr :=
  ⟨.shared (extRecvCta c s), "warp_channel_head_idx", Nat.pair w d⟩

/-- Receiver combined output cell `recv_x[t, h]` on rank `s`. -/
def extRecvOut (hidden s t h : Nat) : Addr := ⟨.global s, "recv_x", t * hidden + h⟩

theorem extChannelSlot_inj {cap hidden c₁ s₁ d₁ m₁ h₁ c₂ s₂ d₂ m₂ h₂ : Nat}
    (hh₁ : h₁ < hidden) (hh₂ : h₂ < hidden)
    (hEq : extChannelSlot cap hidden c₁ s₁ d₁ m₁ h₁ = extChannelSlot cap hidden c₂ s₂ d₂ m₂ h₂) :
    c₁ = c₂ ∧ s₁ = s₂ ∧ d₁ = d₂ ∧ m₁ = m₂ ∧ h₁ = h₂ := by
  simp only [extChannelSlot, Addr.mk.injEq, Space.global.injEq, true_and, Nat.pair_eq_pair] at hEq
  rcases hEq with ⟨rfl, rfl, rfl, hmh⟩
  have hm : m₁ = m₂ := by
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have : (m₁ + 1) * hidden ≤ m₂ * hidden := Nat.mul_le_mul_right hidden hlt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    · have : (m₂ + 1) * hidden ≤ m₁ * hidden := Nat.mul_le_mul_right hidden hgt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
  subst hm
  exact ⟨rfl, rfl, rfl, rfl, by omega⟩

theorem extRecvOut_inj {hidden s₁ t₁ h₁ s₂ t₂ h₂ : Nat}
    (hh₁ : h₁ < hidden) (hh₂ : h₂ < hidden)
    (hEq : extRecvOut hidden s₁ t₁ h₁ = extRecvOut hidden s₂ t₂ h₂) :
    s₁ = s₂ ∧ t₁ = t₂ ∧ h₁ = h₂ := by
  simp only [extRecvOut, Addr.mk.injEq, Space.global.injEq, true_and] at hEq
  rcases hEq with ⟨rfl, hth⟩
  have ht : t₁ = t₂ := by
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have : (t₁ + 1) * hidden ≤ t₂ * hidden := Nat.mul_le_mul_right hidden hlt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    · have : (t₂ + 1) * hidden ≤ t₁ * hidden := Nat.mul_le_mul_right hidden hgt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
  subst ht
  exact ⟨rfl, rfl, by omega⟩

theorem extChannelTail_inj {c₁ s₁ d₁ c₂ s₂ d₂ : Nat}
    (hEq : extChannelTail c₁ s₁ d₁ = extChannelTail c₂ s₂ d₂) :
    c₁ = c₂ ∧ s₁ = s₂ ∧ d₁ = d₂ := by
  simp only [extChannelTail, Addr.mk.injEq, Space.global.injEq, true_and, Nat.pair_eq_pair] at hEq
  exact ⟨hEq.2.1, hEq.1, hEq.2.2⟩

theorem extChannelHead_inj {c₁ s₁ d₁ c₂ s₂ d₂ : Nat}
    (hEq : extChannelHead c₁ s₁ d₁ = extChannelHead c₂ s₂ d₂) :
    c₁ = c₂ ∧ s₁ = s₂ ∧ d₁ = d₂ := by
  simp only [extChannelHead, Addr.mk.injEq, Space.global.injEq, true_and, Nat.pair_eq_pair] at hEq
  exact ⟨hEq.2.1, hEq.1, hEq.2.2⟩

theorem extSharedTail_inj {c₁ s₁ d₁ c₂ s₂ d₂ : Nat}
    (hEq : extSharedTail c₁ s₁ d₁ = extSharedTail c₂ s₂ d₂) :
    c₁ = c₂ ∧ s₁ = s₂ ∧ d₁ = d₂ := by
  simp only [extSharedTail, extRecvCta, Addr.mk.injEq, Space.shared.injEq, Cta.mk.injEq,
    List.cons.injEq, and_true, true_and] at hEq
  exact ⟨by omega, hEq.1.1, hEq.2⟩

theorem extWarpHead_inj {c₁ s₁ w₁ d₁ c₂ s₂ w₂ d₂ : Nat}
    (hEq : extWarpHead c₁ s₁ w₁ d₁ = extWarpHead c₂ s₂ w₂ d₂) :
    c₁ = c₂ ∧ s₁ = s₂ ∧ w₁ = w₂ ∧ d₁ = d₂ := by
  simp only [extWarpHead, extRecvCta, Addr.mk.injEq, Space.shared.injEq, Cta.mk.injEq,
    List.cons.injEq, and_true, true_and, Nat.pair_eq_pair] at hEq
  exact ⟨by omega, hEq.1.1, hEq.2.1, hEq.2.2⟩

/-- Sender phases for chunked multi-hidden transfers. -/
inductive ExtSenderPhase where
  | waitRoom (b : Nat)
  | loadSrc (b k h : Nat)
  | storeSlot (b k h : Nat) (val : ℝ)
  | pubTail (b : Nat)

/-- Coordinator phases for chunked multi-reduction-warp relay. -/
inductive ExtCoordPhase where
  | waitTail (b : Nat)
  | pubShared (b : Nat)
  | waitWarpHead (b w : Nat)
  | pubHead (b : Nat)

/-- Reduction-warp phases for round-robin multi-hidden combine and warp retirement. -/
inductive ExtRedPhase where
  | loadSH (t d : Nat) (acc : Nat → ℝ) (sh : Nat → Int)
  | waitST (t d : Nat) (acc : Nat → ℝ) (sh : Nat → Int) (e : Int)
  | loadSlot (t d h : Nat) (acc : Nat → ℝ) (sh : Nat → Int) (e : Int)
  | storeOut (t h : Nat) (acc : Nat → ℝ) (sh : Nat → Int)
  | storeWH (t d : Nat) (sh : Nat → Int)
  | retireWH (d : Nat)

/-- Unified extended S4 program counter. -/
inductive ExtCombinePC where
  | sender (ph : ExtSenderPhase)
  | coord (ph : ExtCoordPhase)
  | red (ph : ExtRedPhase)

/-- Next step of `extSenderAgent c s d`: chunked room wait (`DC:175`), multi-hidden source load
and ring slot store (`DC:189`), and chunk tail release (`DC:218`). -/
noncomputable def extSenderNext (E : ExtendedCombineParams)
    (c : Fin E.numChannels) (s d : Fin E.n) (ph : ExtSenderPhase) : Next ExtCombinePC :=
  let a := extSenderAgent c.val s.val d.val
  let cnt := E.chCount c s d
  match ph with
  | .waitRoom b =>
    if b * E.chunk < cnt then
      let cEnd := E.chChunkEnd c s d b
      .emitGroup ⟨a, .wait (.word (extChannelHead c.val s.val d.val)) .ge (cEnd - E.cap)
        (.atomic .sys .acquire), .noValue⟩ []
        (fun _ => .sender (.loadSrc b (b * E.chunk) 0))
    else .finish
  | .loadSrc b k h =>
    .emitGroup ⟨a, .access .load (extXAddr E.hidden d.val (E.off c s d + k) h) .plain, .noValue⟩ []
      (fun vs => .sender (.storeSlot b k h (readRealCellOpt vs.head?.join)))
  | .storeSlot b k h val =>
    .emitGroup ⟨a, .access .store (extChannelSlot E.cap E.hidden c.val s.val d.val (k % E.cap) h)
      .plain, .store (MemCell.real val)⟩ []
      (fun _ =>
        if h + 1 < E.hidden then .sender (.loadSrc b k (h + 1))
        else if k + 1 < E.chChunkEnd c s d b then .sender (.loadSrc b (k + 1) 0)
        else .sender (.pubTail b))
  | .pubTail b =>
    .emitGroup ⟨a, .access .store (extChannelTail c.val s.val d.val) (.atomic .sys .release),
      .store (.of .nat (E.chChunkEnd c s d b))⟩ []
      (fun _ => .sender (.waitRoom (b + 1)))

/-- Next step of `extCoordAgent c s d`: models a narrower per-chunk coordinator schedule than
`DC:239–265` (acquires chunk tail `DC:253`, publishes `sharedTail` `DC:255`, waits on all
`numRedWarps` warps to reach the fixed lagging target `chTargetHead c s d b`, and publishes
`channel_head_idx` with repaired `sys`-release or unrepaired `sys`-relaxed ordering; publishes no
final head and does not model the `warp_retired` non-blocking min poll). -/
def extCoordNext (E : ExtendedCombineParams) (headStoreRelaxed ctaSharedPlain : Bool)
    (c : Fin E.numChannels) (s d : Fin E.n) (ph : ExtCoordPhase) : Next ExtCombinePC :=
  let a := extCoordAgent c.val s.val d.val
  let cnt := E.chCount c s d
  let headMode : Mode := if headStoreRelaxed then .atomic .sys .relaxed else .atomic .sys .release
  let shStMode : Mode := if ctaSharedPlain then .plain else .atomic .cta .release
  let whAcqMode : Mode := if ctaSharedPlain then .plain else .atomic .cta .acquire
  match ph with
  | .waitTail b =>
    if b * E.chunk < cnt then
      let cEnd := E.chChunkEnd c s d b
      .emitGroup ⟨a, .wait (.word (extChannelTail c.val s.val d.val)) .ge cEnd
        (.atomic .sys .acquire), .noValue⟩ []
        (fun _ => .coord (.pubShared b))
    else .finish
  | .pubShared b =>
    let cEnd := E.chChunkEnd c s d b
    .emitGroup ⟨a, .access .store (extSharedTail c.val s.val d.val) shStMode,
      .store (.of .nat cEnd)⟩ []
      (fun _ => if cEnd < cnt then .coord (.waitWarpHead b 0) else .coord (.waitTail (b + 1)))
  | .waitWarpHead b w =>
    let tgt := E.chTargetHead c s d b
    .emitGroup ⟨a, .wait (.word (extWarpHead c.val s.val w d.val)) .ge tgt whAcqMode, .noValue⟩ []
      (fun _ => if w + 1 < E.numRedWarps then .coord (.waitWarpHead b (w + 1))
                else .coord (.pubHead b))
  | .pubHead b =>
    let tgt := E.chTargetHead c s d b
    .emitGroup ⟨a, .access .store (extChannelHead c.val s.val d.val) headMode,
      .store (.of .nat tgt)⟩ []
      (fun _ => .coord (.waitTail (b + 1)))

/-- Advance peer loop inside `extRedAgent c s w` for token `t`. -/
def extRedAdvancePeer (n t d : Nat) (acc : Nat → ℝ) (sh : Nat → Int) : ExtRedPhase :=
  if d + 1 < n then .loadSH t (d + 1) acc sh else .storeOut t 0 acc sh

/-- Next step of reduction warp `extRedAgent c s w`: iterates round-robin over channel `c`'s
tokens (`t = chTokenStart c + w, + numRedWarps, ... < chTokenEnd c`), reduces all `hidden`
coordinates (`DC:281–325`), updates `warpHead` (`DC:343–345`, CTA-release in the G3 repair or
plain in the unrepaired variant), and on exit models retirement by storing `warpHead := chCount c s d`
(`retireWH`) in place of setting the source's `warp_retired` flag (`DC:230–232`, `DC:350`). -/
noncomputable def extRedNext (E : ExtendedCombineParams) (ctaSharedPlain : Bool)
    (c : Fin E.numChannels) (s : Fin E.n) (w : Fin E.numRedWarps) (ph : ExtRedPhase) :
    Next ExtCombinePC :=
  let a := extRedAgent c.val s.val w.val
  let shAcqMode : Mode := if ctaSharedPlain then .plain else .atomic .cta .acquire
  let whRelMode : Mode := if ctaSharedPlain then .plain else .atomic .cta .release
  match ph with
  | .loadSH t d acc sh =>
    if t < E.chTokenEnd c ∧ d < E.n then
      .emitGroup ⟨a, .access .load (extSendHeadAddr E.n s.val t d) .plain, .noValue⟩ []
        (fun vs =>
          let e := readIntCellOpt vs.head?.join
          let sh' := Function.update sh d e
          if 0 ≤ e then .red (.waitST t d acc sh' e)
          else .red (extRedAdvancePeer E.n t d acc sh'))
    else .finish
  | .waitST t d acc sh e =>
    .emitGroup ⟨a, .wait (.word (extSharedTail c.val s.val d)) .ge (e.toNat + 1)
      shAcqMode, .noValue⟩ []
      (fun _ => .red (.loadSlot t d 0 acc sh e))
  | .loadSlot t d h acc sh e =>
    .emitGroup ⟨a, .access .load (extChannelSlot E.cap E.hidden c.val s.val d (e.toNat % E.cap) h)
      .plain, .noValue⟩ []
      (fun vs =>
        let acc' := Function.update acc h (acc h + readRealCellOpt vs.head?.join)
        if h + 1 < E.hidden then .red (.loadSlot t d (h + 1) acc' sh e)
        else .red (extRedAdvancePeer E.n t d acc' sh))
  | .storeOut t h acc sh =>
    .emitGroup ⟨a, .access .store (extRecvOut E.hidden s.val t h) .plain,
      .store (MemCell.real (acc h))⟩ []
      (fun _ =>
        if h + 1 < E.hidden then .red (.storeOut t (h + 1) acc sh)
        else .red (.storeWH t 0 sh))
  | .storeWH t d sh =>
    .emitGroup ⟨a, .access .store (extWarpHead c.val s.val w.val d) whRelMode,
      .store (.of .nat (nextHead (sh d)))⟩ []
      (fun _ =>
        if d + 1 < E.n then .red (.storeWH t (d + 1) sh)
        else if t + E.numRedWarps < E.chTokenEnd c then
          .red (.loadSH (t + E.numRedWarps) 0 (fun _ => 0) (fun _ => 0))
        else .red (.retireWH 0))
  | .retireWH d =>
    if hd : d < E.n then
      .emitGroup ⟨a, .access .store (extWarpHead c.val s.val w.val d) whRelMode,
        .store (.of .nat (E.chCount c s ⟨d, hd⟩))⟩ []
        (fun _ => .red (.retireWH (d + 1)))
    else .finish

/-- Extended K28 agent program for all channels, peers, and reduction warps. -/
noncomputable def extendedCombineProgram (E : ExtendedCombineParams)
    (headStoreRelaxed ctaSharedPlain : Bool) (a : Agent) : AgentProgram ExtCombinePC where
  segment _ := Protocol.idleSegment a
  next pc _ :=
    match a, pc with
    | .group ⟨d, [bx]⟩ s, .sender ph =>
      if _hEven : bx % 2 = 0 then
        if hc : bx / 2 < E.numChannels then
          if hs : s < E.n then
            if hd : d < E.n then
              extSenderNext E ⟨bx / 2, hc⟩ ⟨s, hs⟩ ⟨d, hd⟩ ph
            else .finish
          else .finish
        else .finish
      else .finish
    | .thread ⟨s, [bx]⟩ 0 d, .coord ph =>
      if _hOdd : bx % 2 = 1 then
        if hc : bx / 2 < E.numChannels then
          if hs : s < E.n then
            if hd : d < E.n then
              extCoordNext E headStoreRelaxed ctaSharedPlain ⟨bx / 2, hc⟩ ⟨s, hs⟩ ⟨d, hd⟩ ph
            else .finish
          else .finish
        else .finish
      else .finish
    | .group ⟨s, [bx]⟩ (w + 1), .red ph =>
      if _hOdd : bx % 2 = 1 then
        if hc : bx / 2 < E.numChannels then
          if hs : s < E.n then
            if hw : w < E.numRedWarps then
              extRedNext E ctaSharedPlain ⟨bx / 2, hc⟩ ⟨s, hs⟩ ⟨w, hw⟩ ph
            else .finish
          else .finish
        else .finish
      else .finish
    | _, _ => .finish

/-- Starting cursor map for all `numChannels * (2 * n^2 + n * numRedWarps)` agents. -/
def extendedCombineStart (E : ExtendedCombineParams) : Agent → Option ExtCombinePC
  | .group ⟨d, [bx]⟩ s =>
    if bx % 2 = 0 then
      if bx / 2 < E.numChannels ∧ s < E.n ∧ d < E.n then some (.sender (.waitRoom 0)) else none
    else
      if hc : bx / 2 < E.numChannels then
        match s with
        | 0 => none
        | w + 1 =>
          if d < E.n ∧ w < E.numRedWarps then
            let t0 := E.chTokenStart ⟨bx / 2, hc⟩ + w
            if t0 < E.chTokenEnd ⟨bx / 2, hc⟩ then
              some (.red (.loadSH t0 0 (fun _ => 0) (fun _ => 0)))
            else some (.red (.retireWH 0))
          else none
      else none
  | .thread ⟨s, [bx]⟩ 0 d =>
    if bx % 2 = 1 ∧ bx / 2 < E.numChannels ∧ s < E.n ∧ d < E.n then
      some (.coord (.waitTail 0))
    else none
  | _ => none

/-- Extended parametric K28 S4 launch with control knobs (`headStoreRelaxed`, `ctaSharedPlain`,
`symmOn`). -/
noncomputable def extendedCombineS4LaunchWith (E : ExtendedCombineParams)
    (headStoreRelaxed : Bool := false) (ctaSharedPlain : Bool := false)
    (symmOn : Bool := true) : Launch ExtCombinePC where
  program := extendedCombineProgram E headStoreRelaxed ctaSharedPlain
  start := extendedCombineStart E
  symm _ := symmOn
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := Protocol.Examples.writes

/-- Default repaired extended parametric K28 S4 launch. -/
noncomputable def extendedCombineS4Launch (E : ExtendedCombineParams) : Launch ExtCombinePC :=
  extendedCombineS4LaunchWith E false false true

/-! ## Section 3: Unconditional `SoundLaunch` -/

private theorem ext_agent_within_refl : ∀ a : Agent, a.within a
  | .rank _ => rfl
  | .cta _ => rfl
  | .group _ _ => ⟨rfl, rfl⟩
  | .thread _ _ _ => rfl

private theorem ext_setView_view_self (s : DistState) (a : Agent) :
    s.setView a (s.view a) = s := by
  cases a with
  | rank _ => rfl
  | cta c => exact s.setBlock_block c.rank c.pid
  | group _ _ => dsimp [DistState.setView, DistState.view]; exact s.setSubView_subView _
  | thread _ _ _ => dsimp [DistState.setView, DistState.view]; exact s.setSubView_subView _

private theorem ext_start_isSome_cases (E : ExtendedCombineParams) {a : Agent}
    (h : (extendedCombineStart E a).isSome = true) :
    (∃ (c : Fin E.numChannels) (s d : Fin E.n), a = extSenderAgent c.val s.val d.val) ∨
    (∃ (c : Fin E.numChannels) (s d : Fin E.n), a = extCoordAgent c.val s.val d.val) ∨
    (∃ (c : Fin E.numChannels) (s : Fin E.n) (w : Fin E.numRedWarps), a = extRedAgent c.val s.val w.val) := by
  unfold extendedCombineStart at h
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
          by_cases hc : bx / 2 < E.numChannels
          · simp only [hc, ↓reduceDIte] at h
            cases s with
            | zero => simp at h
            | succ w =>
              dsimp only at h
              by_cases hcond : d < E.n ∧ w < E.numRedWarps
              · rcases hcond with ⟨hd, hw⟩
                have hBx : 2 * (bx / 2) + 1 = bx := by omega
                right; right
                exact ⟨⟨bx / 2, hc⟩, ⟨d, hd⟩, ⟨w, hw⟩, by simp [extRedAgent, extRecvCta, hBx]⟩
              · simp [hcond] at h
          · simp [hc] at h

private theorem extCombineProgram_emit_props (E : ExtendedCombineParams)
    {hr cp : Bool} {a : Agent} {pc : ExtCombinePC} {σ : DistState} {h : Emission}
    {t : List Emission} {k : List (Option MemCell) → ExtCombinePC}
    (hnext : (extendedCombineProgram E hr cp a).next pc σ = .emitGroup h t k) :
    t = [] ∧ h.actor = a ∧ h.event.bump? = none ∧ ∀ tr, h.event ≠ .initiate tr := by
  unfold extendedCombineProgram at hnext
  dsimp only at hnext
  split at hnext
  · rename_i d bx s ph
    by_cases hEven : bx % 2 = 0
    · by_cases hc : bx / 2 < E.numChannels
      · by_cases hs : s < E.n
        · by_cases hd : d < E.n
          · simp only [hEven, hc, hs, hd, ↓reduceDIte, extSenderNext] at hnext
            have hBx : 2 * (bx / 2) = bx := by omega
            cases ph with
            | waitRoom b =>
              by_cases hlt : b * E.chunk < E.chCount ⟨bx / 2, hc⟩ ⟨s, hs⟩ ⟨d, hd⟩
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
    · by_cases hc : bx / 2 < E.numChannels
      · by_cases hs : s < E.n
        · by_cases hd : d < E.n
          · simp only [hOdd, hc, hs, hd, ↓reduceDIte, extCoordNext] at hnext
            have hBx : 2 * (bx / 2) + 1 = bx := by omega
            cases ph with
            | waitTail b =>
              by_cases hlt : b * E.chunk < E.chCount ⟨bx / 2, hc⟩ ⟨s, hs⟩ ⟨d, hd⟩
              · simp only [hlt, ↓reduceIte, Next.emitGroup.injEq] at hnext
                obtain ⟨rfl, rfl, _⟩ := hnext
                exact ⟨rfl, by simp [extCoordAgent, extRecvCta, hBx], rfl, fun _ c => by cases c⟩
              · simp [hlt] at hnext
            | pubShared _ | waitWarpHead _ _ | pubHead _ =>
              simp only [Next.emitGroup.injEq] at hnext
              obtain ⟨rfl, rfl, _⟩ := hnext
              exact ⟨rfl, by simp [extCoordAgent, extRecvCta, hBx], rfl, fun _ c => by cases c⟩
          · simp [hOdd, hc, hs, hd] at hnext
        · simp [hOdd, hc, hs] at hnext
      · simp [hOdd, hc] at hnext
    · simp [hOdd] at hnext
  · rename_i s bx w ph
    by_cases hOdd : bx % 2 = 1
    · by_cases hc : bx / 2 < E.numChannels
      · by_cases hs : s < E.n
        · by_cases hw : w < E.numRedWarps
          · simp only [hOdd, hc, hs, hw, ↓reduceDIte, extRedNext] at hnext
            have hBx : 2 * (bx / 2) + 1 = bx := by omega
            cases ph with
            | loadSH t' d' acc' sh' =>
              by_cases hlt : t' < E.chTokenEnd ⟨bx / 2, hc⟩ ∧ d' < E.n
              · simp only [hlt, and_self, ↓reduceIte, Next.emitGroup.injEq] at hnext
                obtain ⟨rfl, rfl, _⟩ := hnext
                exact ⟨rfl, by simp [extRedAgent, extRecvCta, hBx], rfl, fun _ c => by cases c⟩
              · simp [hlt] at hnext
            | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ _ | storeOut _ _ _ _ | storeWH _ _ _ =>
              simp only [Next.emitGroup.injEq] at hnext
              obtain ⟨rfl, rfl, _⟩ := hnext
              exact ⟨rfl, by simp [extRedAgent, extRecvCta, hBx], rfl, fun _ c => by cases c⟩
            | retireWH d' =>
              by_cases hd : d' < E.n
              · simp only [hd, ↓reduceDIte, Next.emitGroup.injEq] at hnext
                obtain ⟨rfl, rfl, _⟩ := hnext
                exact ⟨rfl, by simp [extRedAgent, extRecvCta, hBx], rfl, fun _ c => by cases c⟩
              · simp [hd] at hnext
          · simp [hOdd, hc, hs, hw] at hnext
        · simp [hOdd, hc, hs] at hnext
      · simp [hOdd, hc] at hnext
    · simp [hOdd] at hnext
  · cases hnext

private def ExtSoundInv (s : Config ExtCombinePC) : Prop :=
  (∀ a h t k, s.pc a = some (.waiting h t k) →
    t = [] ∧ h.actor = a ∧ h.event.bump? = none ∧ ∀ tr, h.event ≠ .initiate tr) ∧
  s.pending = [] ∧
  (∀ x ∈ s.history,
    (∀ a, x.program? = some a → x.owner = a) ∧
    (∀ actor ev, x.event? = some (actor, ev) → ev.bump? = none ∧ ∀ tr, ev ≠ .initiate tr))

private theorem extSoundInv_initial (E : ExtendedCombineParams) {hr cp sym : Bool} (σ : DistState) :
    ExtSoundInv ((extendedCombineS4LaunchWith E hr cp sym).initial σ) := by
  refine ⟨fun a h t k hpc => ?_, rfl, fun x hx => by simp [Launch.initial] at hx⟩
  simp only [Launch.initial, extendedCombineS4LaunchWith] at hpc
  cases hs : extendedCombineStart E a <;> simp [hs] at hpc

private theorem extSoundInv_step (E : ExtendedCombineParams) {hr cp sym : Bool}
    {s s' : Config ExtCombinePC} {c : Choice}
    (hinv : ExtSoundInv s)
    (hstep : step (extendedCombineS4LaunchWith E hr cp sym) s c s') :
    ExtSoundInv s' := by
  rcases hinv with ⟨hwait, hpend, hhist⟩
  cases hstep with
  | @segment a pc seg mem atPC =>
    refine ⟨fun b h t k hpc => ?_, hpend, fun x hx => ?_⟩
    · by_cases hba : b = a
      · subst hba
        simp only [Function.update_self] at hpc
        cases hn : ((extendedCombineS4LaunchWith E hr cp sym).program b).next pc s.mem with
        | finish => simp [hn, Next.cursor] at hpc
        | emitGroup h' t' k' =>
          simp only [hn, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
          rcases hpc with ⟨rfl, rfl, _⟩
          exact extCombineProgram_emit_props E hn
      · simp only [Function.update_of_ne hba] at hpc
        exact hwait b h t k hpc
    · simp only [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact hhist x hx
      · refine ⟨fun a' ha' => ?_, fun _ _ he => by cases he⟩
        simp only [Occurrence.program?, Option.some.injEq] at ha'
        subst ha'; rfl
  | @fire a h t k final values atPC owned events =>
    obtain ⟨rfl, hact, hnb, hni⟩ := hwait a h t k atPC
    cases events with
    | @cons _ _ mem pend _ _ _ _ _ _ _ f1 frest =>
      cases frest
      have hpend' : pend = [] := by
        cases f1 with
        | initiate _ _ _ => exact absurd rfl (hni _)
        | _ => exact hpend
      refine ⟨fun b h' t' k' hpc => ?_, hpend', fun x hx => ?_⟩
      · by_cases hba : b = a
        · subst hba; simp at hpc
        · simp only [Function.update_of_ne hba] at hpc
          exact hwait b h' t' k' hpc
      · simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hhist x hx
        · refine ⟨fun a' ha' => ?_, fun _ _ he => ?_⟩
          · simp only [Occurrence.program?, Option.some.injEq] at ha'
            subst ha'; exact hact
          · simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at he
            rcases he with ⟨_, rfl⟩
            exact ⟨hnb, hni⟩
  | @deliver pre post o _ _ hEq =>
    rw [hpend] at hEq; cases pre <;> cases hEq

private theorem extSoundInv_run (E : ExtendedCombineParams) {hr cp sym : Bool}
    {σ : DistState} {sched : Schedule} {f : Config ExtCombinePC}
    (hrun : Run (extendedCombineS4LaunchWith E hr cp sym)
      ((extendedCombineS4LaunchWith E hr cp sym).initial σ) sched f) :
    ExtSoundInv f := by
  have hGo : ∀ {u w : Config ExtCombinePC} {sc : Schedule},
      ExtSoundInv u → Run (extendedCombineS4LaunchWith E hr cp sym) u sc w → ExtSoundInv w := by
    intro u w sc hu h
    induction h with
    | nil => exact hu
    | cons hst _ ih => exact ih (extSoundInv_step E hu hst)
  exact hGo (extSoundInv_initial E σ) hrun

/-- Unconditional `SoundLaunch` for `extendedCombineS4LaunchWith` (every choice of `E`,
`headStoreRelaxed`, `ctaSharedPlain`, and `symmOn`). -/
theorem extendedCombineS4_soundLaunchWith (E : ExtendedCombineParams)
    (headStoreRelaxed ctaSharedPlain symmOn : Bool) :
    SoundLaunch (extendedCombineS4LaunchWith E headStoreRelaxed ctaSharedPlain symmOn) where
  localNext _ _ _ _ _ _ := rfl
  footprints a _ := by
    change Segment.FootprintSound (Protocol.idleSegment a)
    constructor
    · intro s t run; cases run; intro _ _; rfl
    · intro s t run; cases run
      exact ⟨⟨s.view a, (ext_setView_view_self s a).symm⟩, fun _ _ _ => rfl⟩
    · intro s t _ same
      refine ⟨rfl, rfl, ?_⟩; intro z run; cases run
      exact ⟨t, rfl, fun _ h => h.elim, same⟩
  pidLength a c hstart hcta := by
    rcases ext_start_isSome_cases E hstart with ⟨ch, s, d, rfl⟩ | ⟨ch, s, d, rfl⟩ | ⟨ch, s, w, rfl⟩ <;>
      simp [extSenderAgent, extCoordAgent, extRedAgent, extSendCta, extRecvCta, Agent.cta?] at hcta <;>
      subst hcta <;> rfl
  groups a pc σ h t k hnext := by
    obtain ⟨rfl, hact, -, -⟩ := extCombineProgram_emit_props E hnext
    refine ⟨Or.inl rfl, fun x hx => ?_⟩
    simp only [List.mem_singleton] at hx; subst hx
    rw [hact]; exact ext_agent_within_refl a
  nestedPath σ sched f hrun x hx y hy a hxa hya := by
    have hhist := (extSoundInv_run E hrun).2.2
    rw [(hhist x hx).1 a hxa, (hhist y hy).1 a hya]
    exact Or.inl (ext_agent_within_refl a)
  uniqueThreadPath σ sched f hrun x hx y hy c g t hox hoy a b hxa hyb := by
    have hhist := (extSoundInv_run E hrun).2.2
    have e1 := (hhist x hx).1 a hxa
    have e2 := (hhist y hy).1 b hyb
    rw [hox] at e1; rw [hoy] at e2
    exact e1.symm.trans e2
  rosters σ sched f hrun pre x post htr c _ := by
    have hhist := (extSoundInv_run E hrun).2.2
    refine ⟨fun b hbump _ => ?_, fun _ _ _ _ _ hros => by simp [extendedCombineS4LaunchWith] at hros⟩
    have hxtr : x ∈ f.trace := by rw [htr]; simp
    obtain ⟨occ, hocc, hev⟩ := List.mem_filterMap.mp hxtr
    have hnone := ((hhist occ hocc).2 x.1 x.2 hev).1
    simp [hnone] at hbump

/-- Unconditional `SoundLaunch` for `extendedCombineS4Launch`. -/
theorem extendedCombineS4_soundLaunch (E : ExtendedCombineParams) :
    SoundLaunch (extendedCombineS4Launch E) :=
  extendedCombineS4_soundLaunchWith E false false true

/-! ## Section 4: S4 Premises (`ExtAfterNotifyS4`, `ExtRowLayoutS4`, `ExtStartS4`) -/

/-- Post-K27 initial-state precondition for extended K28 across all channels `c : Fin E.numChannels`. -/
structure ExtAfterNotifyS4 (E : ExtendedCombineParams) (σ₀ : DistState) : Prop where
  head : ∀ (c : Fin E.numChannels) (s d : Fin E.n),
    σ₀.cell (extChannelHead c.val s.val d.val) = .of .nat 0
  tail : ∀ (c : Fin E.numChannels) (s d : Fin E.n),
    σ₀.cell (extChannelTail c.val s.val d.val) = .of .nat 0
  sendHead : ∀ (c : Fin E.numChannels) (s : Fin E.n) (t : Fin E.T) (d : Fin E.n),
    E.chTokenStart c ≤ t.val → t.val < E.chTokenEnd c →
    σ₀.cell (extSendHeadAddr E.n s.val t.val d.val) = .of .int (E.chSendHead c s t d)

/-- Dispatch-plus-expert row layout precondition across all channels `c` and hidden coordinates `h`. -/
def ExtRowLayoutS4 (E : ExtendedCombineParams)
    (back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)) (σ₀ : DistState) : Prop :=
  ∀ (c : Fin E.numChannels) (s d : Fin E.n) (t : Fin E.T) (h : Fin E.hidden),
    E.chTokenStart c ≤ t.val → t.val < E.chTokenEnd c → d ∈ E.R.dest s t →
    σ₀.cell (extXAddr E.hidden d.val (E.off c s d + E.chPos c s d t.val) h.val) =
      MemCell.real (back s d (t, h))

/-- K28's own CTA-shared start precondition across all channels `c` and reduction warps `w`. -/
structure ExtStartS4 (E : ExtendedCombineParams) (σ₀ : DistState) : Prop where
  sharedTail : ∀ (c : Fin E.numChannels) (s d : Fin E.n),
    σ₀.cell (extSharedTail c.val s.val d.val) = .of .nat 0
  warpHead : ∀ (c : Fin E.numChannels) (s d : Fin E.n) (w : Fin E.numRedWarps),
    σ₀.cell (extWarpHead c.val s.val w.val d.val) = .of .nat 0

/-- Output tensor extraction from an extended S4 `DistState`. -/
noncomputable def combineOfExtS4State (E : ExtendedCombineParams) (σ : DistState) :
    RankTensor E.n (Fin E.T × Fin E.hidden) :=
  fun s idx => readRealCellOpt (some (σ.cell (extRecvOut E.hidden s.val idx.1.val idx.2.val)))



/-! ## Section 5: Unified Execution Invariant, `¬ Fault`, and Postcondition -/

private noncomputable abbrev ExtLW (E : ExtendedCombineParams) (hr cp : Bool) : Launch ExtCombinePC :=
  extendedCombineS4LaunchWith E hr cp true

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

/-- Sender's written-count for hidden coordinate `h` as a function of sender phase. -/
private def senderPhaseWritten (E : ExtendedCombineParams) (c : Fin E.numChannels)
    (s d : Fin E.n) (h : Nat) : Option ExtSenderPhase → Nat
  | none => E.chCount c s d
  | some (.waitRoom b) => min (b * E.chunk) (E.chCount c s d)
  | some (.loadSrc _ k h0) => if h < h0 then k + 1 else k
  | some (.storeSlot _ k h0 _) => if h < h0 then k + 1 else k
  | some (.pubTail b) => E.chChunkEnd c s d b

/-- Sender guard for being in a waiting cursor. -/
private def senderWaitingGuard (E : ExtendedCombineParams) (c : Fin E.numChannels)
    (s d : Fin E.n) : ExtSenderPhase → Prop
  | .waitRoom b => b * E.chunk < E.chCount c s d
  | _ => True

/-- Coordinator guard for being in a waiting cursor. -/
private def coordWaitingGuard (E : ExtendedCombineParams) (c : Fin E.numChannels)
    (s d : Fin E.n) : ExtCoordPhase → Prop
  | .waitTail b => b * E.chunk < E.chCount c s d
  | _ => True

/-- Reduction-warp guard for being in a waiting cursor. -/
private def redWaitingGuard (E : ExtendedCombineParams) (c : Fin E.numChannels) :
    ExtRedPhase → Prop
  | .loadSH t d _ _ => t < E.chTokenEnd c ∧ d < E.n
  | .retireWH d => d < E.n
  | _ => True

/-- Expected `warp_channel_head_idx` value for warp `w` at current token cursor `t`. -/
private def warpHeadAtTok (E : ExtendedCombineParams) (c : Fin E.numChannels)
    (s d' : Fin E.n) (t : Nat) (v : Nat) : Prop :=
  if _ : t < E.chTokenStart c + E.numRedWarps then
    v = 0
  else
    ∃ htP : t - E.numRedWarps < E.T,
      v = nextHead (E.chSendHead c s ⟨t - E.numRedWarps, htP⟩ d')

private theorem warpHeadAtTok_le_chPos (E : ExtendedCombineParams) (c : Fin E.numChannels)
    (s d' : Fin E.n) {t v : Nat} (ht : t < E.chTokenEnd c)
    (hRt : d' ∈ E.R.dest s ⟨t, Nat.lt_of_lt_of_le ht (E.chTokenEnd_le_T c)⟩)
    (hLo : E.chTokenStart c ≤ t)
    (hwh : warpHeadAtTok E c s d' t v) :
    v ≤ E.chPos c s d' t := by
  unfold warpHeadAtTok at hwh
  split_ifs at hwh with hF
  · omega
  · rcases hwh with ⟨htP, rfl⟩
    have hLoP : E.chTokenStart c ≤ t - E.numRedWarps := by omega
    have hHiP : t - E.numRedWarps < E.chTokenEnd c := by omega
    have hSucc : E.chPos c s d' (t + 1) = E.chPos c s d' t + 1 := by
      have h1 := E.chPos_succ c s d' ⟨t, Nat.lt_of_lt_of_le ht (E.chTokenEnd_le_T c)⟩ hLo ht
      simp only [hRt, ↓reduceIte] at h1; exact h1
    have hPosLt : E.chPos c s d' t < E.chCount c s d' := by
      have h2 := E.chPos_le_chCount c s d' (t + 1); omega
    have hMono : E.chPos c s d' (t - E.numRedWarps + 1) ≤ E.chPos c s d' t :=
      E.chPos_mono c s d' (by have := E.hRedWarps; omega)
    rcases E.nextHead_chSendHead c s ⟨t - E.numRedWarps, htP⟩ d' hLoP hHiP with hEq | ⟨_, hFull⟩
    · dsimp only at hEq; omega
    · dsimp only at hFull; omega

private theorem warpHeadAtTok_ge_sub (E : ExtendedCombineParams) (c : Fin E.numChannels)
    (s d' : Fin E.n) {t t_min v : Nat}
    (_hLo : E.chTokenStart c ≤ t) (hLe : t_min ≤ t)
    (hEnd : t < E.chTokenEnd c + E.numRedWarps)
    (hMinLt : E.chPos c s d' t_min < E.chCount c s d')
    (hwh : warpHeadAtTok E c s d' t v) :
    E.chPos c s d' t_min - (E.numRedWarps - 1) ≤ v := by
  unfold warpHeadAtTok at hwh
  split_ifs at hwh with hF
  · subst hwh
    by_cases hM : t_min ≤ E.chTokenStart c
    · have h0 : E.chPos c s d' t_min ≤ E.chPos c s d' (E.chTokenStart c) := E.chPos_mono c s d' hM
      rw [E.chPos_start] at h0; omega
    · have hSub := E.chPos_sub_le c s d' (by omega : E.chTokenStart c ≤ t_min)
      rw [E.chPos_start] at hSub; omega
  · rcases hwh with ⟨htP, rfl⟩
    have hLoP : E.chTokenStart c ≤ t - E.numRedWarps := by omega
    have hHiP : t - E.numRedWarps < E.chTokenEnd c := by omega
    by_cases hBefore : t_min ≤ t - E.numRedWarps + 1
    · have hMono : E.chPos c s d' t_min ≤ E.chPos c s d' (t - E.numRedWarps + 1) :=
        E.chPos_mono c s d' hBefore
      rcases E.nextHead_chSendHead c s ⟨t - E.numRedWarps, htP⟩ d' hLoP hHiP with hEq | ⟨hEq, hFull⟩
      · dsimp only at hEq; omega
      · dsimp only at hEq hFull
        have hCnt := Nat.le_trans (E.chCount_le_T c s d') E.hSentinel
        have hP := E.chPos_le_chCount c s d' t_min
        omega
    · have hSub := E.chPos_sub_le c s d' (by omega : t - E.numRedWarps + 1 ≤ t_min)
      rcases E.nextHead_chSendHead c s ⟨t - E.numRedWarps, htP⟩ d' hLoP hHiP with hEq | ⟨hEq, hFull⟩
      · dsimp only at hEq; omega
      · dsimp only at hEq hFull
        have hP := E.chPos_le_chCount c s d' t_min
        have hCnt := Nat.le_trans (E.chCount_le_T c s d') E.hSentinel
        omega

/-- Current token threshold of reduction warp `(c, s, w)`: tokens strictly below this threshold
belonging to `(c, w)` have completed `storeOut`. -/
private def redCurTok (E : ExtendedCombineParams) (c : Fin E.numChannels) :
    Option ExtRedPhase → Nat
  | none => E.chTokenEnd c
  | some (.loadSH t _ _ _) => t
  | some (.waitST t _ _ _ _) => t
  | some (.loadSlot t _ _ _ _ _) => t
  | some (.storeOut t _ _ _) => t
  | some (.storeWH t _ _) => t + 1
  | some (.retireWH _) => E.chTokenEnd c

/-- Predicate stating that token `t` of warp `(c, w)` has NOT yet had its `storeWH` completed for
peer `d` (so warp `w` still needs to read or has not yet released its slot for `t`). -/
private def redNotReleasedTok (d : Nat) :
    Option ExtRedPhase → Nat → Prop
  | none, _ => False
  | some (.retireWH _), _ => False
  | some (.loadSH t _ _ _), t' => t ≤ t'
  | some (.waitST t _ _ _ _), t' => t ≤ t'
  | some (.loadSlot t _ _ _ _ _), t' => t ≤ t'
  | some (.storeOut t _ _ _), t' => t ≤ t'
  | some (.storeWH t d0 _), t' => if d < d0 then t < t' else t ≤ t'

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

/-- Sender per-channel PC invariant. -/
private def ExtSenderPCInv (E : ExtendedCombineParams)
    (back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)) (σ₀ : DistState)
    (c : Fin E.numChannels) (s d : Fin E.n) (cfg : Config ExtCombinePC) : Prop :=
  let cnt := E.chCount c s d
  let mTail := readNatCell (cfg.mem.cell (extChannelTail c.val s.val d.val))
  let mHead := readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val))
  ∃ oPhase : Option ExtSenderPhase,
    (match oPhase with
    | none => cfg.pc (extSenderAgent c.val s.val d.val) = none
    | some ph =>
      cfg.pc (extSenderAgent c.val s.val d.val) = some (.ready (.sender ph)) ∨
      (cfg.pc (extSenderAgent c.val s.val d.val) = (extSenderNext E c s d ph).cursor ∧
        senderWaitingGuard E c s d ph)) ∧
    (∀ (t : Fin E.T) (h : Fin E.hidden),
      E.chTokenStart c ≤ t.val → t.val < E.chTokenEnd c → d ∈ E.R.dest s t →
      mHead ≤ E.chPos c s d t.val →
      E.chPos c s d t.val < senderPhaseWritten E c s d h.val oPhase →
      cfg.mem.cell (extChannelSlot E.cap E.hidden c.val s.val d.val (E.chPos c s d t.val % E.cap) h.val) =
        MemCell.real (back s d (t, h))) ∧
    (match oPhase with
    | none => mTail = cnt
    | some (.waitRoom b) => mTail = min (b * E.chunk) cnt
    | some (.loadSrc b k h0) =>
      b * E.chunk ≤ k ∧ k < E.chChunkEnd c s d b ∧ h0 < E.hidden ∧
      mTail = min (b * E.chunk) cnt ∧ E.chChunkEnd c s d b ≤ mHead + E.cap
    | some (.storeSlot b k h0 val) =>
      b * E.chunk ≤ k ∧ k < E.chChunkEnd c s d b ∧ h0 < E.hidden ∧
      mTail = min (b * E.chunk) cnt ∧ E.chChunkEnd c s d b ≤ mHead + E.cap ∧
      val = readRealCellOpt (some (σ₀.cell (extXAddr E.hidden d.val (E.off c s d + k) h0)))
    | some (.pubTail b) =>
      b * E.chunk < cnt ∧ mTail = min (b * E.chunk) cnt ∧
      E.chChunkEnd c s d b ≤ mHead + E.cap)

/-- Coordinator per-channel PC invariant. -/
private def ExtCoordPCInv (E : ExtendedCombineParams) (hr cp : Bool)
    (c : Fin E.numChannels) (s d : Fin E.n) (cfg : Config ExtCombinePC) : Prop :=
  let cnt := E.chCount c s d
  let mTail := readNatCell (cfg.mem.cell (extChannelTail c.val s.val d.val))
  let mST := readNatCell (cfg.mem.cell (extSharedTail c.val s.val d.val))
  let mHead := readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val))
  ∃ oPhase : Option ExtCoordPhase,
    (match oPhase with
    | none => cfg.pc (extCoordAgent c.val s.val d.val) = none
    | some ph =>
      cfg.pc (extCoordAgent c.val s.val d.val) = some (.ready (.coord ph)) ∨
      (cfg.pc (extCoordAgent c.val s.val d.val) = (extCoordNext E hr cp c s d ph).cursor ∧
        coordWaitingGuard E c s d ph)) ∧
    (match oPhase with
    | none => mST = cnt ∧ mHead ≤ cnt
    | some (.waitTail b) =>
      mST = min (b * E.chunk) cnt ∧ mHead ≤ mST ∧
      (b * E.chunk < cnt → (b = 0 → mHead = 0) ∧ (∀ b', b = b' + 1 → mHead = E.chTargetHead c s d b'))
    | some (.pubShared b) =>
      b * E.chunk < cnt ∧ mST = min (b * E.chunk) cnt ∧
      E.chChunkEnd c s d b ≤ mTail ∧ mHead ≤ mST ∧
      ((b = 0 → mHead = 0) ∧ (∀ b', b = b' + 1 → mHead = E.chTargetHead c s d b'))
    | some (.waitWarpHead b w0) =>
      b * E.chunk < cnt ∧ E.chChunkEnd c s d b < cnt ∧ w0 < E.numRedWarps ∧
      mST = E.chChunkEnd c s d b ∧ mHead ≤ E.chTargetHead c s d b ∧
      ∀ w' : Fin E.numRedWarps, w'.val < w0 →
        E.chTargetHead c s d b ≤ readNatCell (cfg.mem.cell (extWarpHead c.val s.val w'.val d.val))
    | some (.pubHead b) =>
      b * E.chunk < cnt ∧ E.chChunkEnd c s d b < cnt ∧
      mST = E.chChunkEnd c s d b ∧ mHead ≤ E.chTargetHead c s d b ∧
      ∀ w' : Fin E.numRedWarps,
        E.chTargetHead c s d b ≤ readNatCell (cfg.mem.cell (extWarpHead c.val s.val w'.val d.val)))

/-- Reduction-warp per-`(c, s, w)` PC invariant. -/
private def ExtRedPCInv (E : ExtendedCombineParams)
    (back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)) (cp : Bool)
    (c : Fin E.numChannels) (s : Fin E.n) (w : Fin E.numRedWarps) (cfg : Config ExtCombinePC) : Prop :=
  ∃ oPhase : Option ExtRedPhase,
    (match oPhase with
    | none => cfg.pc (extRedAgent c.val s.val w.val) = none
    | some ph =>
      cfg.pc (extRedAgent c.val s.val w.val) = some (.ready (.red ph)) ∨
      (cfg.pc (extRedAgent c.val s.val w.val) = (extRedNext E cp c s w ph).cursor ∧
        redWaitingGuard E c ph)) ∧
    -- Every completed token of warp `(c, w)` has exact `recv_x` outputs
    (∀ (t' : Fin E.T) (h : Fin E.hidden),
      E.chTokenStart c ≤ t'.val → t'.val < E.chTokenEnd c →
      (t'.val - E.chTokenStart c) % E.numRedWarps = w.val →
      t'.val < redCurTok E c oPhase →
      cfg.mem.cell (extRecvOut E.hidden s.val t'.val h.val) =
        MemCell.real (∑ d' ∈ E.R.dest s t', back s d' (t', h))) ∧
    -- Every un-released routed token of warp `(c, w)` has `mHead ≤ chPos`
    (∀ (d' : Fin E.n) (t' : Fin E.T),
      E.chTokenStart c ≤ t'.val → t'.val < E.chTokenEnd c →
      (t'.val - E.chTokenStart c) % E.numRedWarps = w.val →
      d' ∈ E.R.dest s t' →
      redNotReleasedTok d'.val oPhase t'.val →
      readNatCell (cfg.mem.cell (extChannelHead c.val s.val d'.val)) ≤ E.chPos c s d' t'.val) ∧
    (match oPhase with
    | none =>
      ∀ d' : Fin E.n, readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d'.val)) = E.chCount c s d'
    | some (.loadSH t d acc sh) =>
      E.chTokenStart c ≤ t ∧ (t - E.chTokenStart c) % E.numRedWarps = w.val ∧ d < E.n ∧
      ∃ hHi : t < E.chTokenEnd c,
        let ht : t < E.T := Nat.lt_of_lt_of_le hHi (E.chTokenEnd_le_T c)
        (∀ d' : Fin E.n, warpHeadAtTok E c s d' t (readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d'.val)))) ∧
        (∀ d' : Fin E.n, d'.val < d → sh d'.val = E.chSendHead c s ⟨t, ht⟩ d') ∧
        (∀ h : Fin E.hidden, acc h.val =
          ∑ d' ∈ Finset.univ.filter (fun d' : Fin E.n => d'.val < d ∧ d' ∈ E.R.dest s ⟨t, ht⟩),
            back s d' (⟨t, ht⟩, h))
    | some (.waitST t d acc sh e) =>
      E.chTokenStart c ≤ t ∧ (t - E.chTokenStart c) % E.numRedWarps = w.val ∧
      ∃ hHi : t < E.chTokenEnd c, ∃ hd : d < E.n,
        let ht : t < E.T := Nat.lt_of_lt_of_le hHi (E.chTokenEnd_le_T c)
        e = E.chSendHead c s ⟨t, ht⟩ ⟨d, hd⟩ ∧ 0 ≤ e ∧
        (∀ d' : Fin E.n, warpHeadAtTok E c s d' t (readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d'.val)))) ∧
        (∀ d' : Fin E.n, d'.val ≤ d → sh d'.val = E.chSendHead c s ⟨t, ht⟩ d') ∧
        (∀ h : Fin E.hidden, acc h.val =
          ∑ d' ∈ Finset.univ.filter (fun d' : Fin E.n => d'.val < d ∧ d' ∈ E.R.dest s ⟨t, ht⟩),
            back s d' (⟨t, ht⟩, h))
    | some (.loadSlot t d h0 acc sh e) =>
      E.chTokenStart c ≤ t ∧ (t - E.chTokenStart c) % E.numRedWarps = w.val ∧ h0 < E.hidden ∧
      ∃ hHi : t < E.chTokenEnd c, ∃ hd : d < E.n,
        let ht : t < E.T := Nat.lt_of_lt_of_le hHi (E.chTokenEnd_le_T c)
        e = E.chSendHead c s ⟨t, ht⟩ ⟨d, hd⟩ ∧ 0 ≤ e ∧
        E.chPos c s ⟨d, hd⟩ t < readNatCell (cfg.mem.cell (extSharedTail c.val s.val d)) ∧
        (∀ d' : Fin E.n, warpHeadAtTok E c s d' t (readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d'.val)))) ∧
        (∀ d' : Fin E.n, d'.val ≤ d → sh d'.val = E.chSendHead c s ⟨t, ht⟩ d') ∧
        (∀ h : Fin E.hidden,
          acc h.val =
            (∑ d' ∈ Finset.univ.filter (fun d' : Fin E.n => d'.val < d ∧ d' ∈ E.R.dest s ⟨t, ht⟩),
              back s d' (⟨t, ht⟩, h)) +
            if h.val < h0 then back s ⟨d, hd⟩ (⟨t, ht⟩, h) else 0)
    | some (.storeOut t h0 acc sh) =>
      E.chTokenStart c ≤ t ∧ (t - E.chTokenStart c) % E.numRedWarps = w.val ∧ h0 < E.hidden ∧
      ∃ hHi : t < E.chTokenEnd c,
        let ht : t < E.T := Nat.lt_of_lt_of_le hHi (E.chTokenEnd_le_T c)
        (∀ d' : Fin E.n, warpHeadAtTok E c s d' t (readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d'.val)))) ∧
        (∀ d' : Fin E.n, sh d'.val = E.chSendHead c s ⟨t, ht⟩ d') ∧
        (∀ h : Fin E.hidden, acc h.val = ∑ d' ∈ E.R.dest s ⟨t, ht⟩, back s d' (⟨t, ht⟩, h)) ∧
        (∀ h : Fin E.hidden, h.val < h0 →
          cfg.mem.cell (extRecvOut E.hidden s.val t h.val) = MemCell.real (acc h.val))
    | some (.storeWH t d0 sh) =>
      E.chTokenStart c ≤ t ∧ (t - E.chTokenStart c) % E.numRedWarps = w.val ∧ d0 < E.n ∧
      ∃ hHi : t < E.chTokenEnd c,
        let ht : t < E.T := Nat.lt_of_lt_of_le hHi (E.chTokenEnd_le_T c)
        (∀ d' : Fin E.n, sh d'.val = E.chSendHead c s ⟨t, ht⟩ d') ∧
        (∀ d' : Fin E.n, d'.val < d0 →
          warpHeadAtTok E c s d' (t + E.numRedWarps) (readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d'.val)))) ∧
        (∀ d' : Fin E.n, d0 ≤ d'.val →
          warpHeadAtTok E c s d' t (readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d'.val))))
    | some (.retireWH d0) =>
      d0 ≤ E.n ∧
      (∀ d' : Fin E.n, d'.val < d0 →
        readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d'.val)) = E.chCount c s d') ∧
      (∃ tLast, E.chTokenStart c ≤ tLast ∧ E.chTokenEnd c ≤ tLast ∧
        tLast < E.chTokenEnd c + E.numRedWarps ∧
        (tLast - E.chTokenStart c) % E.numRedWarps = w.val ∧
        ∀ d' : Fin E.n, d0 ≤ d'.val →
          warpHeadAtTok E c s d' tLast (readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d'.val)))))

/-- Unified execution invariant for `ExtLW E hr cp`. -/
private structure ExtExecInv (E : ExtendedCombineParams)
    (back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)) (hr cp : Bool)
    (σ₀ : DistState) (cfg : Config ExtCombinePC) : Prop where
  pending_nil : cfg.pending = []
  other_none : ∀ a, extendedCombineStart E a = none → cfg.pc a = none
  no_init : ∀ x ∈ cfg.history, ∀ a tr, x.event? ≠ some (a, .initiate tr)
  mem_x : ∀ d i h, cfg.mem.cell (extXAddr E.hidden d i h) = σ₀.cell (extXAddr E.hidden d i h)
  mem_sh : ∀ (c : Fin E.numChannels) (s : Fin E.n) (t : Fin E.T) (d : Fin E.n),
    E.chTokenStart c ≤ t.val → t.val < E.chTokenEnd c →
    cfg.mem.cell (extSendHeadAddr E.n s.val t.val d.val) = .of .int (E.chSendHead c s t d)
  mem_tail : ∀ (c : Fin E.numChannels) (s d : Fin E.n),
    ∃ v : Nat, cfg.mem.cell (extChannelTail c.val s.val d.val) = .of .nat v
  mem_head : ∀ (c : Fin E.numChannels) (s d : Fin E.n),
    ∃ v : Nat, cfg.mem.cell (extChannelHead c.val s.val d.val) = .of .nat v
  mem_st : ∀ (c : Fin E.numChannels) (s d : Fin E.n),
    ∃ v : Nat, cfg.mem.cell (extSharedTail c.val s.val d.val) = .of .nat v
  mem_wh : ∀ (c : Fin E.numChannels) (s : Fin E.n) (w : Fin E.numRedWarps) (d : Fin E.n),
    ∃ v : Nat, cfg.mem.cell (extWarpHead c.val s.val w.val d.val) = .of .nat v
  head_le_st : ∀ (c : Fin E.numChannels) (s d : Fin E.n),
    readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val)) ≤
      readNatCell (cfg.mem.cell (extSharedTail c.val s.val d.val))
  st_le_tail : ∀ (c : Fin E.numChannels) (s d : Fin E.n),
    readNatCell (cfg.mem.cell (extSharedTail c.val s.val d.val)) ≤
      readNatCell (cfg.mem.cell (extChannelTail c.val s.val d.val))
  tail_le_cnt : ∀ (c : Fin E.numChannels) (s d : Fin E.n),
    readNatCell (cfg.mem.cell (extChannelTail c.val s.val d.val)) ≤ E.chCount c s d
  sender : ∀ (c : Fin E.numChannels) (s d : Fin E.n), ExtSenderPCInv E back σ₀ c s d cfg
  coord : ∀ (c : Fin E.numChannels) (s d : Fin E.n), ExtCoordPCInv E hr cp c s d cfg
  red : ∀ (c : Fin E.numChannels) (s : Fin E.n) (w : Fin E.numRedWarps), ExtRedPCInv E back cp c s w cfg


private theorem two_mul_add_one_div_two (c : Nat) : (2 * c + 1) / 2 = c := by omega

private theorem fin_two_mul_add_one_div_two {N : Nat} (c : Fin N) :
    (⟨(2 * c.val + 1) / 2, by have := c.isLt; omega⟩ : Fin N) = c :=
  Fin.ext (two_mul_add_one_div_two c.val)

private theorem extExecInv_initial (E : ExtendedCombineParams)
    (back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)) (hr cp : Bool)
    (σ₀ : DistState) (hAN : ExtAfterNotifyS4 E σ₀) (hST : ExtStartS4 E σ₀) :
    ExtExecInv E back hr cp σ₀ ((ExtLW E hr cp).initial σ₀) where
  pending_nil := rfl
  other_none a h := by simp [Launch.initial, ExtLW, extendedCombineS4LaunchWith, h]
  no_init x hx := by simp [Launch.initial] at hx
  mem_x _ _ _ := rfl
  mem_sh c s t d hLo hHi := hAN.sendHead c s t d hLo hHi
  mem_tail c s d := ⟨0, hAN.tail c s d⟩
  mem_head c s d := ⟨0, hAN.head c s d⟩
  mem_st c s d := ⟨0, hST.sharedTail c s d⟩
  mem_wh c s w d := ⟨0, hST.warpHead c s d w⟩
  head_le_st c s d := by simp [Launch.initial, hAN.head, hST.sharedTail]
  st_le_tail c s d := by simp [Launch.initial, hST.sharedTail, hAN.tail]
  tail_le_cnt c s d := by simp [Launch.initial, hAN.tail]
  sender c s d := by
    refine ⟨some (.waitRoom 0), Or.inl ?_, ?_, ?_⟩
    · simp [Launch.initial, ExtLW, extendedCombineS4LaunchWith, extendedCombineStart,
        extSenderAgent, extSendCta, c.isLt, s.isLt, d.isLt]
    · intro t h _ _ _ _ hlt; simp [senderPhaseWritten] at hlt
    · simp [Launch.initial, hAN.tail]
  coord c s d := by
    refine ⟨some (.waitTail 0), Or.inl ?_, ?_⟩
    · simp [Launch.initial, ExtLW, extendedCombineS4LaunchWith, extendedCombineStart,
        extCoordAgent, extRecvCta, two_mul_add_one_div_two, c.isLt, s.isLt, d.isLt]
    · simp [Launch.initial, hST.sharedTail, hAN.head]
  red c s w := by
    have hDiv : (2 * c.val + 1) / 2 < E.numChannels := by rw [two_mul_add_one_div_two]; exact c.isLt
    have hFin : (⟨(2 * c.val + 1) / 2, hDiv⟩ : Fin E.numChannels) = c := fin_two_mul_add_one_div_two c
    by_cases ht0 : E.chTokenStart c + w.val < E.chTokenEnd c
    · refine ⟨some (.loadSH (E.chTokenStart c + w.val) 0 (fun _ => 0) (fun _ => 0)), Or.inl ?_, ?_, ?_, ?_⟩
      · simp only [Launch.initial, ExtLW, extendedCombineS4LaunchWith, extendedCombineStart,
          extRedAgent, extRecvCta, Nat.mul_add_mod_self_left,
          show (1 : Nat) % 2 = 0 ↔ False from by decide, ↓reduceIte, hDiv, ↓reduceDIte,
          s.isLt, w.isLt, and_self, hFin, ht0, Option.map_some]
      · intro t' h hLo _ hMod hLt
        dsimp [redCurTok] at hLt
        have hGe : E.chTokenStart c + w.val ≤ t'.val := by
          have : (t'.val - E.chTokenStart c) % E.numRedWarps ≤ t'.val - E.chTokenStart c := Nat.mod_le _ _
          omega
        omega
      · intro d' t' _ _ _ _ _; simp [Launch.initial, hAN.head]
      · refine ⟨by omega, by rw [Nat.add_sub_cancel_left]; exact Nat.mod_eq_of_lt w.isLt,
          Nat.lt_of_le_of_lt (Nat.zero_le _) s.isLt, ht0, ?_, ?_, ?_⟩
        · intro d'; simp [Launch.initial, hST.warpHead, warpHeadAtTok, w.isLt]
        · intro d' hlt; omega
        · intro h; simp
    · refine ⟨some (.retireWH 0), Or.inl ?_, ?_, ?_, ?_⟩
      · simp only [Launch.initial, ExtLW, extendedCombineS4LaunchWith, extendedCombineStart,
          extRedAgent, extRecvCta, Nat.mul_add_mod_self_left,
          show (1 : Nat) % 2 = 0 ↔ False from by decide, ↓reduceIte, hDiv, ↓reduceDIte,
          s.isLt, w.isLt, and_self, hFin, ht0, Option.map_some]
      · intro t' h hLo hHi hMod _
        have hGe : E.chTokenStart c + w.val ≤ t'.val := by
          have : (t'.val - E.chTokenStart c) % E.numRedWarps ≤ t'.val - E.chTokenStart c := Nat.mod_le _ _
          omega
        omega
      · intro d' t' _ _ _ _ hNR; simp [redNotReleasedTok] at hNR
      · refine ⟨Nat.zero_le _, fun d' hlt => by omega,
          E.chTokenStart c + w.val, by omega, by omega, by have := E.chTokenStart_le_end c; omega,
          by rw [Nat.add_sub_cancel_left]; exact Nat.mod_eq_of_lt w.isLt,
          fun d' _ => by simp [Launch.initial, hST.warpHead, warpHeadAtTok, w.isLt]⟩

private theorem extSenderAgent_inj {c₁ s₁ d₁ c₂ s₂ d₂ : Nat}
    (h : extSenderAgent c₁ s₁ d₁ = extSenderAgent c₂ s₂ d₂) : c₁ = c₂ ∧ s₁ = s₂ ∧ d₁ = d₂ := by
  simp only [extSenderAgent, extSendCta, Agent.group.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at h
  exact ⟨by omega, h.2, h.1.1⟩

private theorem extCoordAgent_inj {c₁ s₁ d₁ c₂ s₂ d₂ : Nat}
    (h : extCoordAgent c₁ s₁ d₁ = extCoordAgent c₂ s₂ d₂) : c₁ = c₂ ∧ s₁ = s₂ ∧ d₁ = d₂ := by
  simp only [extCoordAgent, extRecvCta, Agent.thread.injEq, Cta.mk.injEq, List.cons.injEq, and_true, true_and] at h
  exact ⟨by omega, h.1.1, h.2⟩

private theorem extRedAgent_inj {c₁ s₁ w₁ c₂ s₂ w₂ : Nat}
    (h : extRedAgent c₁ s₁ w₁ = extRedAgent c₂ s₂ w₂) : c₁ = c₂ ∧ s₁ = s₂ ∧ w₁ = w₂ := by
  simp only [extRedAgent, extRecvCta, Agent.group.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at h
  exact ⟨by omega, h.1.1, by omega⟩

private theorem extSenderAgent_ne_coord (c₁ s₁ d₁ c₂ s₂ d₂ : Nat) :
    extSenderAgent c₁ s₁ d₁ ≠ extCoordAgent c₂ s₂ d₂ := by
  simp [extSenderAgent, extCoordAgent]

private theorem extSenderAgent_ne_red (c₁ s₁ d₁ c₂ s₂ w₂ : Nat) :
    extSenderAgent c₁ s₁ d₁ ≠ extRedAgent c₂ s₂ w₂ := by
  intro h
  simp only [extSenderAgent, extSendCta, extRedAgent, extRecvCta, Agent.group.injEq,
    Cta.mk.injEq, List.cons.injEq, and_true] at h
  omega

private theorem extCoordAgent_ne_red (c₁ s₁ d₁ c₂ s₂ w₂ : Nat) :
    extCoordAgent c₁ s₁ d₁ ≠ extRedAgent c₂ s₂ w₂ := by
  simp [extCoordAgent, extRedAgent]

/-- Generic frame transport for `ExtSenderPCInv` when `cfg.pc (extSenderAgent c s d)` is preserved
and memory agrees on `channelTail`, `channelHead`, and `channelSlot` for `(c, s, d)` (or
`channelHead` only increases). -/
private theorem extSenderPCInv_frame {E : ExtendedCombineParams}
    {back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)} {σ₀ : DistState}
    {c : Fin E.numChannels} {s d : Fin E.n} {cfg cfg' : Config ExtCombinePC}
    (hS : ExtSenderPCInv E back σ₀ c s d cfg)
    (hpc : cfg'.pc (extSenderAgent c.val s.val d.val) = cfg.pc (extSenderAgent c.val s.val d.val))
    (htail : cfg'.mem.cell (extChannelTail c.val s.val d.val) = cfg.mem.cell (extChannelTail c.val s.val d.val))
    (hhead : readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val)) ≤
      readNatCell (cfg'.mem.cell (extChannelHead c.val s.val d.val)))
    (hslot : ∀ m (h : Fin E.hidden),
      cfg'.mem.cell (extChannelSlot E.cap E.hidden c.val s.val d.val m h.val) =
      cfg.mem.cell (extChannelSlot E.cap E.hidden c.val s.val d.val m h.val)) :
    ExtSenderPCInv E back σ₀ c s d cfg' := by
  rcases hS with ⟨oPhase, hpcInv, hSlots, hBody⟩
  refine ⟨oPhase, ?_, ?_, ?_⟩
  · rw [hpc]; exact hpcInv
  · intro t h hLo hHi hRt hGe hLt
    rw [hslot (E.chPos c s d t.val % E.cap) h]
    exact hSlots t h hLo hHi hRt (Nat.le_trans hhead hGe) hLt
  · cases oPhase with
    | none => simpa [htail] using hBody
    | some ph =>
      cases ph with
      | waitRoom b => simpa [htail] using hBody
      | loadSrc b k h0 =>
        rcases hBody with ⟨h1, h2, h3, h4, h5⟩
        exact ⟨h1, h2, h3, by rw [htail]; exact h4, by omega⟩
      | storeSlot b k h0 val =>
        rcases hBody with ⟨h1, h2, h3, h4, h5, h6⟩
        exact ⟨h1, h2, h3, by rw [htail]; exact h4, by omega, h6⟩
      | pubTail b =>
        rcases hBody with ⟨h1, h2, h3⟩
        exact ⟨h1, by rw [htail]; exact h2, by omega⟩

/-- Generic frame transport for `ExtCoordPCInv` when `cfg.pc (extCoordAgent c s d)` is preserved,
`sharedTail` and `channelHead` are unchanged, `channelTail` only increases, and `warpHead` only
increases (or stays ≥ any active target). -/
private theorem extCoordPCInv_frame {E : ExtendedCombineParams} {hr cp : Bool}
    {c : Fin E.numChannels} {s d : Fin E.n} {cfg cfg' : Config ExtCombinePC}
    (hC : ExtCoordPCInv E hr cp c s d cfg)
    (hpc : cfg'.pc (extCoordAgent c.val s.val d.val) = cfg.pc (extCoordAgent c.val s.val d.val))
    (hst : cfg'.mem.cell (extSharedTail c.val s.val d.val) = cfg.mem.cell (extSharedTail c.val s.val d.val))
    (hhead : cfg'.mem.cell (extChannelHead c.val s.val d.val) = cfg.mem.cell (extChannelHead c.val s.val d.val))
    (htail : readNatCell (cfg.mem.cell (extChannelTail c.val s.val d.val)) ≤
      readNatCell (cfg'.mem.cell (extChannelTail c.val s.val d.val)))
    (hwh : ∀ (w' : Fin E.numRedWarps) (tgt : Nat), tgt < E.chCount c s d →
      tgt ≤ readNatCell (cfg.mem.cell (extWarpHead c.val s.val w'.val d.val)) →
      tgt ≤ readNatCell (cfg'.mem.cell (extWarpHead c.val s.val w'.val d.val))) :
    ExtCoordPCInv E hr cp c s d cfg' := by
  rcases hC with ⟨oPhase, hpcInv, hBody⟩
  refine ⟨oPhase, by rw [hpc]; exact hpcInv, ?_⟩
  cases oPhase with
  | none => simpa [hst, hhead] using hBody
  | some ph =>
    cases ph with
    | waitTail b => simpa [hst, hhead] using hBody
    | pubShared b =>
      rcases hBody with ⟨h1, h2, h3, h4, h5⟩
      exact ⟨h1, by rw [hst]; exact h2, Nat.le_trans h3 htail, by rw [hst, hhead]; exact h4, by rw [hhead]; exact h5⟩
    | waitWarpHead b w0 =>
      rcases hBody with ⟨h1, h2, h3, h4, h5, h6⟩
      refine ⟨h1, h2, h3, by rw [hst]; exact h4, by rw [hhead]; exact h5, fun w' hw => ?_⟩
      exact hwh w' _ (Nat.lt_of_le_of_lt (E.chTargetHead_le_chunkEnd c s d b) h2) (h6 w' hw)
    | pubHead b =>
      rcases hBody with ⟨h1, h2, h3, h4, h5⟩
      refine ⟨h1, h2, by rw [hst]; exact h3, by rw [hhead]; exact h4, fun w' => ?_⟩
      exact hwh w' _ (Nat.lt_of_le_of_lt (E.chTargetHead_le_chunkEnd c s d b) h2) (h5 w')

/-- Generic frame transport for `ExtRedPCInv` when `cfg.pc (extRedAgent c s w)` is preserved,
`warpHead` and `recvOut` for `(c, s, w)` are unchanged, `sharedTail` only increases, and
`channelHead` either stays unchanged or stays `≤ chPos` on every un-released routed token. -/
private theorem extRedPCInv_frame {E : ExtendedCombineParams}
    {back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)} {cp : Bool}
    {c : Fin E.numChannels} {s : Fin E.n} {w : Fin E.numRedWarps} {cfg cfg' : Config ExtCombinePC}
    (hR : ExtRedPCInv E back cp c s w cfg)
    (hpc : cfg'.pc (extRedAgent c.val s.val w.val) = cfg.pc (extRedAgent c.val s.val w.val))
    (hout : ∀ (t' : Fin E.T) (h : Fin E.hidden),
      E.chTokenStart c ≤ t'.val → t'.val < E.chTokenEnd c →
      (t'.val - E.chTokenStart c) % E.numRedWarps = w.val →
      cfg'.mem.cell (extRecvOut E.hidden s.val t'.val h.val) =
      cfg.mem.cell (extRecvOut E.hidden s.val t'.val h.val))
    (hwh : ∀ d' : Fin E.n,
      cfg'.mem.cell (extWarpHead c.val s.val w.val d'.val) =
      cfg.mem.cell (extWarpHead c.val s.val w.val d'.val))
    (hst : ∀ d' : Fin E.n,
      readNatCell (cfg.mem.cell (extSharedTail c.val s.val d'.val)) ≤
      readNatCell (cfg'.mem.cell (extSharedTail c.val s.val d'.val)))
    (hhead : ∀ (d' : Fin E.n) (t' : Fin E.T),
      E.chTokenStart c ≤ t'.val → t'.val < E.chTokenEnd c →
      (t'.val - E.chTokenStart c) % E.numRedWarps = w.val →
      d' ∈ E.R.dest s t' →
      (∀ v, warpHeadAtTok E c s d' t'.val v → v ≤ E.chPos c s d' t'.val) →
      readNatCell (cfg.mem.cell (extChannelHead c.val s.val d'.val)) ≤ E.chPos c s d' t'.val →
      (∀ (tgt : Nat), (∀ w' : Fin E.numRedWarps, tgt ≤ readNatCell (cfg.mem.cell (extWarpHead c.val s.val w'.val d'.val))) →
        readNatCell (cfg'.mem.cell (extChannelHead c.val s.val d'.val)) = tgt →
        readNatCell (cfg'.mem.cell (extChannelHead c.val s.val d'.val)) ≤ E.chPos c s d' t'.val) →
      readNatCell (cfg'.mem.cell (extChannelHead c.val s.val d'.val)) ≤ E.chPos c s d' t'.val) :
    ExtRedPCInv E back cp c s w cfg' := by
  rcases hR with ⟨oPhase, hpcInv, hOutDone, hUnrel, hBody⟩
  refine ⟨oPhase, by rw [hpc]; exact hpcInv, ?_, ?_, ?_⟩
  · intro t' h hLo hHi hMod hLt
    rw [hout t' h hLo hHi hMod]
    exact hOutDone t' h hLo hHi hMod hLt
  · intro d' t' hLo hHi hMod hRt hNR
    refine hhead d' t' hLo hHi hMod hRt
      (fun v hv => warpHeadAtTok_le_chPos E c s d' hHi hRt hLo hv)
      (hUnrel d' t' hLo hHi hMod hRt hNR) (fun tgt hall heq => ?_)
    rw [heq]
    have hW := hall w
    -- Derive `readNatCell (cfg.mem.cell (extWarpHead c s w d')) ≤ E.chPos c s d' t'` from `hBody` + `hNR`
    cases oPhase with
    | none => simp [redNotReleasedTok] at hNR
    | some ph =>
      cases ph with
      | retireWH _ => simp [redNotReleasedTok] at hNR
      | loadSH t _ _ _ =>
        rcases hBody with ⟨hLoT, hModT, _, hHiT, hWAt, _, _⟩
        dsimp [redNotReleasedTok] at hNR
        have hLe : readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d'.val)) ≤ E.chPos c s d' t'.val := by
          by_cases hEq : t = t'.val
          · subst hEq; exact warpHeadAtTok_le_chPos E c s d' hHi hRt hLo (hWAt d')
          · have hLt : t < t'.val := by omega
            have hGe : t + E.numRedWarps ≤ t'.val := by
              have h1 : (t - E.chTokenStart c) % E.numRedWarps = (t'.val - E.chTokenStart c) % E.numRedWarps := by omega
              have h2 := Nat.div_add_mod (t - E.chTokenStart c) E.numRedWarps
              have h3 := Nat.div_add_mod (t'.val - E.chTokenStart c) E.numRedWarps
              have h4 : (t - E.chTokenStart c) / E.numRedWarps < (t'.val - E.chTokenStart c) / E.numRedWarps := by
                by_contra hn; have : (t'.val - E.chTokenStart c) / E.numRedWarps ≤ (t - E.chTokenStart c) / E.numRedWarps := by omega
                have hMul := Nat.mul_le_mul_left E.numRedWarps this; omega
              have hMul := Nat.mul_le_mul_left E.numRedWarps h4
              rw [Nat.mul_succ] at hMul; omega
            have hWA := hWAt d'
            unfold warpHeadAtTok at hWA
            split_ifs at hWA with hF
            · omega
            · rcases hWA with ⟨htP, hEqV⟩
              have hLoP : E.chTokenStart c ≤ t - E.numRedWarps := by omega
              have hHiP : t - E.numRedWarps < E.chTokenEnd c := by omega
              have hPosLt : E.chPos c s d' t'.val < E.chCount c s d' := by
                have hS := E.chPos_succ c s d' t' hLo hHi; simp only [hRt, ↓reduceIte] at hS
                have hC := E.chPos_le_chCount c s d' (t'.val + 1); omega
              have hMono := E.chPos_mono c s d' (by omega : t - E.numRedWarps + 1 ≤ t'.val)
              rcases E.nextHead_chSendHead c s ⟨t - E.numRedWarps, htP⟩ d' hLoP hHiP with hN | ⟨_, hFull⟩
              · dsimp only at hN; omega
              · dsimp only at hFull; omega
        exact Nat.le_trans hW hLe
      | waitST t _ _ _ _ =>
        rcases hBody with ⟨hLoT, hModT, hHiT, _, _, _, hWAt, _, _⟩
        dsimp [redNotReleasedTok] at hNR
        have hWA := hWAt d'
        have hLe : readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d'.val)) ≤ E.chPos c s d' t'.val := by
          unfold warpHeadAtTok at hWA
          split_ifs at hWA with hF
          · omega
          · rcases hWA with ⟨htP, hEqV⟩
            have hLoP : E.chTokenStart c ≤ t - E.numRedWarps := by omega
            have hHiP : t - E.numRedWarps < E.chTokenEnd c := by omega
            have hPosLt : E.chPos c s d' t'.val < E.chCount c s d' := by
              have hS := E.chPos_succ c s d' t' hLo hHi; simp only [hRt, ↓reduceIte] at hS
              have hC := E.chPos_le_chCount c s d' (t'.val + 1); omega
            have hMono := E.chPos_mono c s d' (by have := E.hRedWarps; omega : t - E.numRedWarps + 1 ≤ t'.val)
            rcases E.nextHead_chSendHead c s ⟨t - E.numRedWarps, htP⟩ d' hLoP hHiP with hN | ⟨_, hFull⟩
            · dsimp only at hN; omega
            · dsimp only at hFull; omega
        exact Nat.le_trans hW hLe
      | loadSlot t _ _ _ _ _ =>
        rcases hBody with ⟨hLoT, hModT, _, hHiT, _, _, _, _, hWAt, _, _⟩
        dsimp [redNotReleasedTok] at hNR
        have hWA := hWAt d'
        have hLe : readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d'.val)) ≤ E.chPos c s d' t'.val := by
          unfold warpHeadAtTok at hWA
          split_ifs at hWA with hF
          · omega
          · rcases hWA with ⟨htP, hEqV⟩
            have hLoP : E.chTokenStart c ≤ t - E.numRedWarps := by omega
            have hHiP : t - E.numRedWarps < E.chTokenEnd c := by omega
            have hPosLt : E.chPos c s d' t'.val < E.chCount c s d' := by
              have hS := E.chPos_succ c s d' t' hLo hHi; simp only [hRt, ↓reduceIte] at hS
              have hC := E.chPos_le_chCount c s d' (t'.val + 1); omega
            have hMono := E.chPos_mono c s d' (by have := E.hRedWarps; omega : t - E.numRedWarps + 1 ≤ t'.val)
            rcases E.nextHead_chSendHead c s ⟨t - E.numRedWarps, htP⟩ d' hLoP hHiP with hN | ⟨_, hFull⟩
            · dsimp only at hN; omega
            · dsimp only at hFull; omega
        exact Nat.le_trans hW hLe
      | storeOut t _ _ _ =>
        rcases hBody with ⟨hLoT, hModT, _, hHiT, hWAt, _, _, _⟩
        dsimp [redNotReleasedTok] at hNR
        have hWA := hWAt d'
        have hLe : readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d'.val)) ≤ E.chPos c s d' t'.val := by
          unfold warpHeadAtTok at hWA
          split_ifs at hWA with hF
          · omega
          · rcases hWA with ⟨htP, hEqV⟩
            have hLoP : E.chTokenStart c ≤ t - E.numRedWarps := by omega
            have hHiP : t - E.numRedWarps < E.chTokenEnd c := by omega
            have hPosLt : E.chPos c s d' t'.val < E.chCount c s d' := by
              have hS := E.chPos_succ c s d' t' hLo hHi; simp only [hRt, ↓reduceIte] at hS
              have hC := E.chPos_le_chCount c s d' (t'.val + 1); omega
            have hMono := E.chPos_mono c s d' (by have := E.hRedWarps; omega : t - E.numRedWarps + 1 ≤ t'.val)
            rcases E.nextHead_chSendHead c s ⟨t - E.numRedWarps, htP⟩ d' hLoP hHiP with hN | ⟨_, hFull⟩
            · dsimp only at hN; omega
            · dsimp only at hFull; omega
        exact Nat.le_trans hW hLe
      | storeWH t d0 _ =>
        rcases hBody with ⟨hLoT, hModT, _, hHiT, _, hLtD, hGeD⟩
        dsimp [redNotReleasedTok] at hNR
        by_cases hD : d'.val < d0
        · simp only [hD, ↓reduceIte] at hNR
          have hWA := hLtD d' hD
          unfold warpHeadAtTok at hWA
          have hNotF : ¬ (t + E.numRedWarps < E.chTokenStart c + E.numRedWarps) := by omega
          simp only [hNotF, ↓reduceDIte, Nat.add_sub_cancel] at hWA
          rcases hWA with ⟨htP, hEqV⟩
          have hPosLt : E.chPos c s d' t'.val < E.chCount c s d' := by
            have hS := E.chPos_succ c s d' t' hLo hHi; simp only [hRt, ↓reduceIte] at hS
            have hC := E.chPos_le_chCount c s d' (t'.val + 1); omega
          have hMono := E.chPos_mono c s d' (by omega : t + 1 ≤ t'.val)
          rcases E.nextHead_chSendHead c s ⟨t, htP⟩ d' hLoT hHiT with hN | ⟨_, hFull⟩
          · dsimp only at hN; omega
          · dsimp only at hFull; omega
        · simp only [hD, ↓reduceIte] at hNR
          have hWA := hGeD d' (by omega)
          unfold warpHeadAtTok at hWA
          split_ifs at hWA with hF
          · omega
          · rcases hWA with ⟨htP, hEqV⟩
            have hLoP : E.chTokenStart c ≤ t - E.numRedWarps := by omega
            have hHiP : t - E.numRedWarps < E.chTokenEnd c := by omega
            have hPosLt : E.chPos c s d' t'.val < E.chCount c s d' := by
              have hS := E.chPos_succ c s d' t' hLo hHi; simp only [hRt, ↓reduceIte] at hS
              have hC := E.chPos_le_chCount c s d' (t'.val + 1); omega
            have hMono := E.chPos_mono c s d' (by have := E.hRedWarps; omega : t - E.numRedWarps + 1 ≤ t'.val)
            rcases E.nextHead_chSendHead c s ⟨t - E.numRedWarps, htP⟩ d' hLoP hHiP with hN | ⟨_, hFull⟩
            · dsimp only at hN; omega
            · dsimp only at hFull; omega
  · cases oPhase with
    | none => intro d'; rw [hwh d']; exact hBody d'
    | some ph =>
      cases ph with
      | loadSH t d acc sh =>
        rcases hBody with ⟨h1, h2, h3, h4, h5, h6, h7⟩
        exact ⟨h1, h2, h3, h4, fun d' => by rw [hwh d']; exact h5 d', h6, h7⟩
      | waitST t d acc sh e =>
        rcases hBody with ⟨h1, h2, h3, hd, h4, h5, h6, h7, h8⟩
        exact ⟨h1, h2, h3, hd, h4, h5, fun d' => by rw [hwh d']; exact h6 d', h7, h8⟩
      | loadSlot t d h0 acc sh e =>
        rcases hBody with ⟨h1, h2, h3, h4, hd, h5, h6, h7, h8, h9, h10⟩
        exact ⟨h1, h2, h3, h4, hd, h5, h6, Nat.lt_of_lt_of_le h7 (hst ⟨d, hd⟩),
          fun d' => by rw [hwh d']; exact h8 d', h9, h10⟩
      | storeOut t h0 acc sh =>
        rcases hBody with ⟨h1, h2, h3, h4, h5, h6, h7, h8⟩
        refine ⟨h1, h2, h3, h4, fun d' => by rw [hwh d']; exact h5 d', h6, h7, fun h hh => ?_⟩
        rw [hout ⟨t, Nat.lt_of_lt_of_le h4 (E.chTokenEnd_le_T c)⟩ h h1 h4 h2]
        exact h8 h hh
      | storeWH t d0 sh =>
        rcases hBody with ⟨h1, h2, h3, h4, h5, h6, h7⟩
        exact ⟨h1, h2, h3, h4, h5, fun d' hd' => by rw [hwh d']; exact h6 d' hd',
          fun d' hd' => by rw [hwh d']; exact h7 d' hd'⟩
      | retireWH d0 =>
        rcases hBody with ⟨h1, h2, tL, hL1, hL2, hL3, hL4, hL5⟩
        exact ⟨h1, fun d' hd' => by rw [hwh d']; exact h2 d' hd',
          tL, hL1, hL2, hL3, hL4, fun d' hd' => by rw [hwh d']; exact hL5 d' hd'⟩

private theorem extExecInv_step_segment {E : ExtendedCombineParams}
    {back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)} {hr cp : Bool}
    {σ₀ : DistState} {s s' : Config ExtCombinePC} {a : Agent} {pc : ExtCombinePC}
    {seg : Segment} {mem : DistState}
    (inv : ExtExecInv E back hr cp σ₀ s)
    (atPC : s.pc a = some (.ready pc))
    (hseg : seg = ((ExtLW E hr cp).program a).segment pc)
    (hmem : mem = s.mem)
    (hs' : s' = { s with
      mem := mem
      history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]
      pc := Function.update s.pc a (((ExtLW E hr cp).program a).next pc s.mem).cursor }) :
    ExtExecInv E back hr cp σ₀ s' := by
  subst hseg; subst hmem; subst hs'
  have hstartSome : (extendedCombineStart E a).isSome := by
    by_contra hn
    have hnone : extendedCombineStart E a = none := by cases hs : extendedCombineStart E a <;> simp_all
    rw [inv.other_none a hnone] at atPC; cases atPC
  refine
    { pending_nil := inv.pending_nil
      other_none := fun b hb => by
        have hne : b ≠ a := fun he => by subst he; simp [hb] at hstartSome
        simp only [Function.update_of_ne hne]; exact inv.other_none b hb
      no_init := fun x hx b tr => by
        simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact inv.no_init x hx b tr
        · simp [Occurrence.event?]
      mem_x := inv.mem_x
      mem_sh := inv.mem_sh
      mem_tail := inv.mem_tail
      mem_head := inv.mem_head
      mem_st := inv.mem_st
      mem_wh := inv.mem_wh
      head_le_st := inv.head_le_st
      st_le_tail := inv.st_le_tail
      tail_le_cnt := inv.tail_le_cnt
      sender := fun c r d => ?_
      coord := fun c r d => ?_
      red := fun c r w => ?_ }
  · by_cases hEq : extSenderAgent c.val r.val d.val = a
    · subst hEq
      rcases inv.sender c r d with ⟨oPhase, hpcInv, hSlots, hBody⟩
      cases oPhase with
      | none => rw [atPC] at hpcInv; cases hpcInv
      | some ph =>
        rcases hpcInv with hpcR | ⟨hpcW, hG⟩
        · rw [atPC] at hpcR
          simp only [Option.some.injEq, Cursor.ready.injEq] at hpcR
          subst hpcR
          have hNextEq : ((ExtLW E hr cp).program (extSenderAgent c.val r.val d.val)).next
              (.sender ph) s.mem = extSenderNext E c r d ph := by
            simp [ExtLW, extendedCombineS4LaunchWith, extendedCombineProgram, extSenderAgent,
              extSendCta, c.isLt, r.isLt, d.isLt]
          cases ph with
          | waitRoom b =>
            by_cases hlt : b * E.chunk < E.chCount c r d
            · refine ⟨some (.waitRoom b), Or.inr ⟨?_, hlt⟩, hSlots, hBody⟩
              simp only [Function.update_self, hNextEq]
            · refine ⟨none, ?_, ?_, ?_⟩
              · simp only [Function.update_self, hNextEq, extSenderNext, hlt, ↓reduceIte, Next.cursor]
              · intro t h hLo hHi hRt hGe hLt
                exact hSlots t h hLo hHi hRt hGe
                  (by simp [senderPhaseWritten, Nat.min_eq_right (Nat.le_of_not_lt hlt)]; exact hLt)
              · simpa [Nat.min_eq_right (Nat.le_of_not_lt hlt)] using hBody
          | loadSrc b k h0 =>
            refine ⟨some (.loadSrc b k h0), Or.inr ⟨by simp only [Function.update_self, hNextEq], trivial⟩, hSlots, hBody⟩
          | storeSlot b k h0 val =>
            refine ⟨some (.storeSlot b k h0 val), Or.inr ⟨by simp only [Function.update_self, hNextEq], trivial⟩, hSlots, hBody⟩
          | pubTail b =>
            refine ⟨some (.pubTail b), Or.inr ⟨by simp only [Function.update_self, hNextEq], trivial⟩, hSlots, hBody⟩
        · rw [atPC] at hpcW; unfold extSenderNext at hpcW
          cases ph with
          | waitRoom b => simp [senderWaitingGuard] at hG; simp [hG, Next.cursor] at hpcW
          | loadSrc _ _ _ | storeSlot _ _ _ _ | pubTail _ => simp [Next.cursor] at hpcW
    · exact extSenderPCInv_frame (inv.sender c r d) (Function.update_of_ne hEq _ _) rfl le_rfl (fun _ _ => rfl)
  · by_cases hEq : extCoordAgent c.val r.val d.val = a
    · subst hEq
      rcases inv.coord c r d with ⟨oPhase, hpcInv, hBody⟩
      cases oPhase with
      | none => rw [atPC] at hpcInv; cases hpcInv
      | some ph =>
        rcases hpcInv with hpcR | ⟨hpcW, hG⟩
        · rw [atPC] at hpcR
          simp only [Option.some.injEq, Cursor.ready.injEq] at hpcR
          subst hpcR
          have hDiv : (2 * c.val + 1) / 2 < E.numChannels := by rw [two_mul_add_one_div_two]; exact c.isLt
          have hFin : (⟨(2 * c.val + 1) / 2, hDiv⟩ : Fin E.numChannels) = c := fin_two_mul_add_one_div_two c
          have hNextEq : ((ExtLW E hr cp).program (extCoordAgent c.val r.val d.val)).next
              (.coord ph) s.mem = extCoordNext E hr cp c r d ph := by
            simp only [ExtLW, extendedCombineS4LaunchWith, extendedCombineProgram, extCoordAgent,
              extRecvCta, Nat.mul_add_mod_self_left, ↓reduceDIte, hDiv, hFin,
              r.isLt, d.isLt]
          cases ph with
          | waitTail b =>
            by_cases hlt : b * E.chunk < E.chCount c r d
            · refine ⟨some (.waitTail b), Or.inr ⟨by simp only [Function.update_self, hNextEq], hlt⟩, hBody⟩
            · refine ⟨none, ?_, ?_⟩
              · simp only [Function.update_self, hNextEq, extCoordNext, hlt, ↓reduceIte, Next.cursor]
              · rcases hBody with ⟨hST, hH, _⟩
                rw [Nat.min_eq_right (Nat.le_of_not_lt hlt)] at hST
                exact ⟨hST, by dsimp only; omega⟩
          | pubShared b =>
            refine ⟨some (.pubShared b), Or.inr ⟨by simp only [Function.update_self, hNextEq], trivial⟩, hBody⟩
          | waitWarpHead b w0 =>
            refine ⟨some (.waitWarpHead b w0), Or.inr ⟨by simp only [Function.update_self, hNextEq], trivial⟩, hBody⟩
          | pubHead b =>
            refine ⟨some (.pubHead b), Or.inr ⟨by simp only [Function.update_self, hNextEq], trivial⟩, hBody⟩
        · rw [atPC] at hpcW; unfold extCoordNext at hpcW
          cases ph with
          | waitTail b => simp [coordWaitingGuard] at hG; simp [hG, Next.cursor] at hpcW
          | pubShared _ | waitWarpHead _ _ | pubHead _ => simp [Next.cursor] at hpcW
    · exact extCoordPCInv_frame (inv.coord c r d) (Function.update_of_ne hEq _ _) rfl rfl le_rfl (fun _ _ _ h => h)
  · by_cases hEq : extRedAgent c.val r.val w.val = a
    · subst hEq
      rcases inv.red c r w with ⟨oPhase, hpcInv, hOutDone, hUnrel, hBody⟩
      cases oPhase with
      | none => rw [atPC] at hpcInv; cases hpcInv
      | some ph =>
        rcases hpcInv with hpcR | ⟨hpcW, hG⟩
        · rw [atPC] at hpcR
          simp only [Option.some.injEq, Cursor.ready.injEq] at hpcR
          subst hpcR
          have hDiv : (2 * c.val + 1) / 2 < E.numChannels := by rw [two_mul_add_one_div_two]; exact c.isLt
          have hFin : (⟨(2 * c.val + 1) / 2, hDiv⟩ : Fin E.numChannels) = c := fin_two_mul_add_one_div_two c
          have hNextEq : ((ExtLW E hr cp).program (extRedAgent c.val r.val w.val)).next
              (.red ph) s.mem = extRedNext E cp c r w ph := by
            simp only [ExtLW, extendedCombineS4LaunchWith, extendedCombineProgram, extRedAgent,
              extRecvCta, Nat.mul_add_mod_self_left, ↓reduceDIte, hDiv, hFin,
              r.isLt, w.isLt]
          cases ph with
          | loadSH t d acc sh =>
            rcases hBody with ⟨hLoT, hModT, hd, hHiT, hWAt, hSH, hAcc⟩
            refine ⟨some (.loadSH t d acc sh), Or.inr ⟨by simp only [Function.update_self, hNextEq], ⟨hHiT, hd⟩⟩,
              hOutDone, hUnrel, ⟨hLoT, hModT, hd, hHiT, hWAt, hSH, hAcc⟩⟩
          | waitST t d acc sh e =>
            refine ⟨some (.waitST t d acc sh e), Or.inr ⟨by simp only [Function.update_self, hNextEq], trivial⟩,
              hOutDone, hUnrel, hBody⟩
          | loadSlot t d h0 acc sh e =>
            refine ⟨some (.loadSlot t d h0 acc sh e), Or.inr ⟨by simp only [Function.update_self, hNextEq], trivial⟩,
              hOutDone, hUnrel, hBody⟩
          | storeOut t h0 acc sh =>
            refine ⟨some (.storeOut t h0 acc sh), Or.inr ⟨by simp only [Function.update_self, hNextEq], trivial⟩,
              hOutDone, hUnrel, hBody⟩
          | storeWH t d0 sh =>
            refine ⟨some (.storeWH t d0 sh), Or.inr ⟨by simp only [Function.update_self, hNextEq], trivial⟩,
              hOutDone, hUnrel, hBody⟩
          | retireWH d0 =>
            by_cases hd0 : d0 < E.n
            · refine ⟨some (.retireWH d0), Or.inr ⟨by simp only [Function.update_self, hNextEq], hd0⟩,
                hOutDone, hUnrel, hBody⟩
            · refine ⟨none, ?_, hOutDone, fun _ _ _ _ _ _ hNR => by simp [redNotReleasedTok] at hNR, ?_⟩
              · simp only [Function.update_self, hNextEq, extRedNext, hd0, ↓reduceDIte, Next.cursor]
              · intro d'; exact hBody.2.1 d' (by omega)
        · rw [atPC] at hpcW; unfold extRedNext at hpcW
          cases ph with
          | loadSH t d _ _ =>
            simp [redWaitingGuard] at hG
            simp [hG.1, hG.2, Next.cursor] at hpcW
          | retireWH d0 =>
            simp [redWaitingGuard] at hG
            simp [hG, Next.cursor] at hpcW
          | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ _ | storeOut _ _ _ _ | storeWH _ _ _ =>
            simp [Next.cursor] at hpcW
    · exact extRedPCInv_frame (inv.red c r w) (Function.update_of_ne hEq _ _)
        (fun _ _ _ _ _ => rfl) (fun _ => rfl) (fun _ => le_rfl) (fun _ _ _ _ _ _ _ h _ => h)

private theorem fireGroup_singleton_inv {P} {l : Launch P} {a : Agent} {m : Machine}
    {em : Emission} {final : Machine} {vals : List (Option MemCell)}
    (fg : FireGroup l a m [em] final vals) :
    ∃ mem' pend' v, Fire l m em mem' pend' v ∧
      final = { mem := mem', history := m.history ++ [.issued a em], pending := pend' } ∧
      vals = [v] := by
  cases fg with
  | @cons _ _ mem pend v _ _ _ _ _ _ f1 frest =>
    cases frest
    exact ⟨mem, pend, v, f1, rfl, rfl⟩

/-- Preservation of `ExtExecInv` across a `step.fire` of `extSenderAgent c0 s0 d0`. -/
private theorem extExecInv_fire_sender {E : ExtendedCombineParams}
    {back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)} {hr cp : Bool}
    {σ₀ : DistState} {s : Config ExtCombinePC}
    (hRL : ExtRowLayoutS4 E back σ₀)
    {c0 : Fin E.numChannels} {s0 d0 : Fin E.n}
    {em : Emission} {kcont : List (Option MemCell) → ExtCombinePC}
    {final : Machine} {vals : List (Option MemCell)}
    (inv : ExtExecInv E back hr cp σ₀ s)
    (atPC : s.pc (extSenderAgent c0.val s0.val d0.val) = some (.waiting em [] kcont))
    (fg : FireGroup (ExtLW E hr cp) (extSenderAgent c0.val s0.val d0.val) s.toMachine [em] final vals) :
    ExtExecInv E back hr cp σ₀
      { final with pc := Function.update s.pc (extSenderAgent c0.val s0.val d0.val) (some (.ready (kcont vals))) } := by
  obtain ⟨mem', pend', v, f1, rfl, rfl⟩ := fireGroup_singleton_inv fg
  rcases inv.sender c0 s0 d0 with ⟨oPhase, hpcInv, hSlots, hBody⟩
  have hOther : ∀ a, extendedCombineStart E a = none →
      Function.update s.pc (extSenderAgent c0.val s0.val d0.val) (some (.ready (kcont [v]))) a = none := fun a ha => by
    have hne : a ≠ extSenderAgent c0.val s0.val d0.val := fun he => by
      subst he; simp [extendedCombineStart, extSenderAgent, extSendCta, c0.isLt, s0.isLt, d0.isLt] at ha
    simp only [Function.update_of_ne hne]; exact inv.other_none a ha
  cases oPhase with
  | none => rw [atPC] at hpcInv; cases hpcInv
  | some ph =>
    rcases hpcInv with hpcR | ⟨hpcW, hG⟩
    · rw [atPC] at hpcR; cases hpcR
    · rw [atPC] at hpcW; unfold extSenderNext at hpcW
      cases ph with
      | waitRoom b =>
        simp only [senderWaitingGuard] at hG
        simp only [hG, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpcW
        rcases hpcW with ⟨rfl, _, rfl⟩
        cases f1 with
        | @wait _ _ _ _ _ old hcnt hge =>
          obtain ⟨vH, hvH⟩ := inv.mem_head c0 s0 d0
          simp [Machine.count?, hvH] at hcnt
          subst hcnt
          have hBound : E.chChunkEnd c0 s0 d0 b ≤ vH + E.cap := by simp only [Cmp.holds] at hge; omega
          refine
            { pending_nil := inv.pending_nil, other_none := hOther
              no_init := fun x hx a' tr => by
                dsimp only at hx; rw [List.mem_append, List.mem_singleton] at hx
                rcases hx with hx | rfl
                · exact inv.no_init x hx a' tr
                · simp [Occurrence.event?]
              mem_x := inv.mem_x, mem_sh := inv.mem_sh, mem_tail := inv.mem_tail,
              mem_head := inv.mem_head, mem_st := inv.mem_st, mem_wh := inv.mem_wh,
              head_le_st := inv.head_le_st, st_le_tail := inv.st_le_tail, tail_le_cnt := inv.tail_le_cnt
              sender := fun c r d => ?_
              coord := fun c r d =>
                extCoordPCInv_frame (inv.coord c r d)
                  (by simp [Function.update_of_ne (extSenderAgent_ne_coord c0.val s0.val d0.val c.val r.val d.val).symm]) rfl rfl le_rfl (fun _ _ _ h => h)
              red := fun c r w =>
                extRedPCInv_frame (inv.red c r w)
                  (by simp [Function.update_of_ne (extSenderAgent_ne_red c0.val s0.val d0.val c.val r.val w.val).symm])
                  (fun _ _ _ _ _ => rfl) (fun _ => rfl) (fun _ => le_rfl) (fun _ _ _ _ _ _ _ h _ => h) }
          by_cases hEq : c = c0 ∧ r = s0 ∧ d = d0
          · rcases hEq with ⟨rfl, rfl, rfl⟩
            refine ⟨some (.loadSrc b (b * E.chunk) 0), Or.inl (by simp), ?_, ?_⟩
            · intro t h hLo hHi hRt hGe hLt
              apply hSlots t h hLo hHi hRt hGe
              simp only [senderPhaseWritten, Nat.not_lt_zero, ↓reduceIte] at hLt ⊢; omega
            · refine ⟨le_rfl, ?_, E.hHidden, hBody, by simp [hvH, hBound]⟩
              unfold ExtendedCombineParams.chChunkEnd
              have : b * E.chunk < (b + 1) * E.chunk := by rw [Nat.add_mul, Nat.one_mul]; have := E.hChunk; omega
              exact lt_min this hG
          · have hne : extSenderAgent c.val r.val d.val ≠ extSenderAgent c0.val s0.val d0.val := fun he => by
              obtain ⟨hc, hr', hd'⟩ := extSenderAgent_inj he; exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hd'⟩
            exact extSenderPCInv_frame (inv.sender c r d) (Function.update_of_ne hne _ _) rfl le_rfl (fun _ _ => rfl)
      | loadSrc b k h0 =>
        simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpcW
        rcases hpcW with ⟨rfl, _, rfl⟩
        cases f1 with
        | load _ _ _ =>
          rcases hBody with ⟨hkLo, hkHi, hh0, hmTail, hCapB⟩
          refine
            { pending_nil := inv.pending_nil, other_none := hOther
              no_init := fun x hx a' tr => by
                dsimp only at hx; rw [List.mem_append, List.mem_singleton] at hx
                rcases hx with hx | rfl
                · exact inv.no_init x hx a' tr
                · simp [Occurrence.event?]
              mem_x := inv.mem_x, mem_sh := inv.mem_sh, mem_tail := inv.mem_tail,
              mem_head := inv.mem_head, mem_st := inv.mem_st, mem_wh := inv.mem_wh,
              head_le_st := inv.head_le_st, st_le_tail := inv.st_le_tail, tail_le_cnt := inv.tail_le_cnt
              sender := fun c r d => ?_
              coord := fun c r d =>
                extCoordPCInv_frame (inv.coord c r d)
                  (by simp [Function.update_of_ne (extSenderAgent_ne_coord c0.val s0.val d0.val c.val r.val d.val).symm]) rfl rfl le_rfl (fun _ _ _ h => h)
              red := fun c r w =>
                extRedPCInv_frame (inv.red c r w)
                  (by simp [Function.update_of_ne (extSenderAgent_ne_red c0.val s0.val d0.val c.val r.val w.val).symm])
                  (fun _ _ _ _ _ => rfl) (fun _ => rfl) (fun _ => le_rfl) (fun _ _ _ _ _ _ _ h _ => h) }
          by_cases hEq : c = c0 ∧ r = s0 ∧ d = d0
          · obtain ⟨hcEq, hrEq, hdEq⟩ := hEq; subst c; subst r; subst d
            refine ⟨some (.storeSlot b k h0 (readRealCellOpt (some (s.mem.cell (extXAddr E.hidden d0.val (E.off c0 s0 d0 + k) h0))))),
              Or.inl (by simp), hSlots, hkLo, hkHi, hh0, hmTail, hCapB, by rw [inv.mem_x]⟩
          · have hne : extSenderAgent c.val r.val d.val ≠ extSenderAgent c0.val s0.val d0.val := fun he => by
              obtain ⟨hc, hr', hd'⟩ := extSenderAgent_inj he; exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hd'⟩
            exact extSenderPCInv_frame (inv.sender c r d) (Function.update_of_ne hne _ _) rfl le_rfl (fun _ _ => rfl)
      | storeSlot b k h0 val =>
        simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpcW
        rcases hpcW with ⟨rfl, _, rfl⟩
        cases f1 with
        | store _ _ _ _ =>
          rcases hBody with ⟨hkLo, hkHi, hh0, hmTail, hCapB, hVal⟩
          let pSlot := extChannelSlot E.cap E.hidden c0.val s0.val d0.val (k % E.cap) h0
          have hPutEq : (ExtLW E hr cp).cells.put s.mem pSlot (MemCell.real val) =
              s.mem.putCell pSlot (MemCell.real val) := rfl
          have hNeReg : ∀ {q : Addr}, q.region ≠ "channel_x_buffers" →
              (s.mem.putCell pSlot (MemCell.real val)).cell q = s.mem.cell q := fun {q} hne =>
              putCell_ne_region s.mem _ (by simpa [pSlot, extChannelSlot] using hne)
          refine
            { pending_nil := inv.pending_nil, other_none := hOther
              no_init := fun x hx a' tr => by
                dsimp only at hx; rw [List.mem_append, List.mem_singleton] at hx
                rcases hx with hx | rfl
                · exact inv.no_init x hx a' tr
                · simp [Occurrence.event?]
              mem_x := fun d i h => by rw [hPutEq, hNeReg (by simp [extXAddr])]; exact inv.mem_x d i h
              mem_sh := fun c r t d hLo hHi => by rw [hPutEq, hNeReg (by simp [extSendHeadAddr])]; exact inv.mem_sh c r t d hLo hHi
              mem_tail := fun c r d => by rw [hPutEq, hNeReg (by simp [extChannelTail])]; exact inv.mem_tail c r d
              mem_head := fun c r d => by rw [hPutEq, hNeReg (by simp [extChannelHead])]; exact inv.mem_head c r d
              mem_st := fun c r d => by rw [hPutEq, hNeReg (by simp [extSharedTail])]; exact inv.mem_st c r d
              mem_wh := fun c r w d => by rw [hPutEq, hNeReg (by simp [extWarpHead])]; exact inv.mem_wh c r w d
              head_le_st := fun c r d => by
                rw [hPutEq, hNeReg (by simp [extChannelHead]), hNeReg (by simp [extSharedTail])]
                exact inv.head_le_st c r d
              st_le_tail := fun c r d => by
                rw [hPutEq, hNeReg (by simp [extSharedTail]), hNeReg (by simp [extChannelTail])]
                exact inv.st_le_tail c r d
              tail_le_cnt := fun c r d => by
                rw [hPutEq, hNeReg (by simp [extChannelTail])]; exact inv.tail_le_cnt c r d
              sender := fun c r d => ?_
              coord := fun c r d =>
                extCoordPCInv_frame (inv.coord c r d)
                  (by simp [Function.update_of_ne (extSenderAgent_ne_coord c0.val s0.val d0.val c.val r.val d.val).symm])
                  (by rw [hPutEq, hNeReg (by simp [extSharedTail])])
                  (by rw [hPutEq, hNeReg (by simp [extChannelHead])])
                  (by rw [hPutEq, hNeReg (by simp [extChannelTail])])
                  (fun w' _ _ h => by rw [hPutEq, hNeReg (by simp [extWarpHead])]; exact h)
              red := fun c r w =>
                extRedPCInv_frame (inv.red c r w)
                  (by simp [Function.update_of_ne (extSenderAgent_ne_red c0.val s0.val d0.val c.val r.val w.val).symm])
                  (fun _ _ _ _ _ => by rw [hPutEq, hNeReg (by simp [extRecvOut])])
                  (fun _ => by rw [hPutEq, hNeReg (by simp [extWarpHead])])
                  (fun _ => by rw [hPutEq, hNeReg (by simp [extSharedTail])])
                  (fun _ _ _ _ _ _ _ h _ => by rw [hPutEq, hNeReg (by simp [extChannelHead])]; exact h) }
          by_cases hEq : c = c0 ∧ r = s0 ∧ d = d0
          · obtain ⟨hcEq, hrEq, hdEq⟩ := hEq; subst c; subst r; subst d
            have hSlotPres : ∀ (t : Fin E.T) (h : Fin E.hidden),
                E.chTokenStart c0 ≤ t.val → t.val < E.chTokenEnd c0 → d0 ∈ E.R.dest s0 t →
                readNatCell (s.mem.cell (extChannelHead c0.val s0.val d0.val)) ≤ E.chPos c0 s0 d0 t.val →
                E.chPos c0 s0 d0 t.val < (if h.val < h0 + 1 then k + 1 else k) →
                (s.mem.putCell pSlot (MemCell.real val)).cell
                  (extChannelSlot E.cap E.hidden c0.val s0.val d0.val (E.chPos c0 s0 d0 t.val % E.cap) h.val) =
                  MemCell.real (back s0 d0 (t, h)) := by
              intro t h hLo hHi hRt hGe hLt
              by_cases hHit : E.chPos c0 s0 d0 t.val = k ∧ h.val = h0
              · rcases hHit with ⟨hPosEq, hHEq⟩
                have hCellEq : extChannelSlot E.cap E.hidden c0.val s0.val d0.val (E.chPos c0 s0 d0 t.val % E.cap) h.val = pSlot := by
                  simp [pSlot, hPosEq, hHEq]
                rw [hCellEq, DistState.cell_putCell, hVal, ← hPosEq, ← hHEq, hRL c0 s0 d0 t h hLo hHi hRt]
                rfl
              · have hNeSlot : extChannelSlot E.cap E.hidden c0.val s0.val d0.val (E.chPos c0 s0 d0 t.val % E.cap) h.val ≠ pSlot := by
                  intro hEqS
                  obtain ⟨_, _, _, hModEq, hHEq⟩ := extChannelSlot_inj h.isLt hh0 hEqS
                  have hPosNe : E.chPos c0 s0 d0 t.val ≠ k := fun hp => hHit ⟨hp, hHEq⟩
                  have hPosLtK : E.chPos c0 s0 d0 t.val < k := by
                    by_cases hhh : h.val < h0 + 1
                    · simp only [hhh, ↓reduceIte] at hLt; omega
                    · simp only [hhh, ↓reduceIte] at hLt; omega
                  have hKLt : k < E.chPos c0 s0 d0 t.val + E.cap := by omega
                  exact slot_ne E.cap E.cap_pos hPosLtK hKLt (Fin.ext hModEq)
                rw [DistState.cell_putCell_ne s.mem hNeSlot]
                apply hSlots t h hLo hHi hRt hGe
                dsimp only [senderPhaseWritten]
                by_cases hhh : h.val < h0
                · simp only [hhh, ↓reduceIte]
                  have : h.val < h0 + 1 := by omega
                  simp only [this, ↓reduceIte] at hLt; exact hLt
                · simp only [hhh, ↓reduceIte]
                  by_cases hhh1 : h.val = h0
                  · have : E.chPos c0 s0 d0 t.val ≠ k := fun hp => hHit ⟨hp, hhh1⟩
                    have : h.val < h0 + 1 := by omega
                    simp only [this, ↓reduceIte] at hLt; omega
                  · have : ¬ (h.val < h0 + 1) := by omega
                    simp only [this, ↓reduceIte] at hLt; exact hLt
            by_cases hh1 : h0 + 1 < E.hidden
            · refine ⟨some (.loadSrc b k (h0 + 1)), Or.inl (by simp [hh1]), ?_, ?_⟩
              · intro t h hLo hHi hRt hGe hLt
                rw [hPutEq]
                rw [hPutEq, hNeReg (by simp [extChannelHead])] at hGe
                exact hSlotPres t h hLo hHi hRt hGe (by simpa [senderPhaseWritten] using hLt)
              · refine ⟨hkLo, hkHi, hh1, ?_, ?_⟩
                · rw [hPutEq, hNeReg (by simp [extChannelTail])]; exact hmTail
                · rw [hPutEq, hNeReg (by simp [extChannelHead])]; exact hCapB
            · by_cases hk1 : k + 1 < E.chChunkEnd c0 s0 d0 b
              · refine ⟨some (.loadSrc b (k + 1) 0), Or.inl (by simp [hh1, hk1]), ?_, ?_⟩
                · intro t h hLo hHi hRt hGe hLt
                  rw [hPutEq]
                  rw [hPutEq, hNeReg (by simp [extChannelHead])] at hGe
                  apply hSlotPres t h hLo hHi hRt hGe
                  have : h.val < h0 + 1 := by have := h.isLt; omega
                  simp only [this, ↓reduceIte]
                  simpa [senderPhaseWritten, Nat.not_lt_zero] using hLt
                · refine ⟨by omega, hk1, E.hHidden, ?_, ?_⟩
                  · rw [hPutEq, hNeReg (by simp [extChannelTail])]; exact hmTail
                  · rw [hPutEq, hNeReg (by simp [extChannelHead])]; exact hCapB
              · refine ⟨some (.pubTail b), Or.inl (by simp [hh1, hk1]), ?_, ?_⟩
                · intro t h hLo hHi hRt hGe hLt
                  rw [hPutEq]
                  rw [hPutEq, hNeReg (by simp [extChannelHead])] at hGe
                  apply hSlotPres t h hLo hHi hRt hGe
                  have : h.val < h0 + 1 := by have := h.isLt; omega
                  simp only [this, ↓reduceIte]
                  simp only [senderPhaseWritten] at hLt; omega
                · refine ⟨by have := E.chChunkEnd_le_count c0 s0 d0 b; omega, ?_, ?_⟩
                  · rw [hPutEq, hNeReg (by simp [extChannelTail])]; exact hmTail
                  · rw [hPutEq, hNeReg (by simp [extChannelHead])]; exact hCapB
          · have hne : extSenderAgent c.val r.val d.val ≠ extSenderAgent c0.val s0.val d0.val := fun he => by
              obtain ⟨hc, hr', hd'⟩ := extSenderAgent_inj he; exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hd'⟩
            refine extSenderPCInv_frame (inv.sender c r d) (Function.update_of_ne hne _ _)
              (by rw [hPutEq, hNeReg (by simp [extChannelTail])])
              (by rw [hPutEq, hNeReg (by simp [extChannelHead])])
              (fun m h => by
                rw [hPutEq]
                apply DistState.cell_putCell_ne s.mem
                intro hEqS
                obtain ⟨hc, hs', hd', _, _⟩ := extChannelSlot_inj h.isLt hh0 hEqS
                exact hEq ⟨Fin.ext hc, Fin.ext hs', Fin.ext hd'⟩)
      | pubTail b =>
        simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpcW
        rcases hpcW with ⟨rfl, _, rfl⟩
        cases f1 with
        | store _ _ _ _ =>
          rcases hBody with ⟨hbLt, hmTail, hCapB⟩
          let pTail := extChannelTail c0.val s0.val d0.val
          let newT := E.chChunkEnd c0 s0 d0 b
          have hPutEq : (ExtLW E hr cp).cells.put s.mem pTail (.of .nat newT) =
              s.mem.putCell pTail (.of .nat newT) := rfl
          have hNeReg : ∀ {q : Addr}, q.region ≠ "channel_tail_idx" →
              (s.mem.putCell pTail (.of .nat newT)).cell q = s.mem.cell q := fun {q} hne =>
              putCell_ne_region s.mem _ (by simpa [pTail, extChannelTail] using hne)
          have hTailGrow : readNatCell (s.mem.cell pTail) ≤ newT := by
            rw [hmTail]; unfold newT ExtendedCombineParams.chChunkEnd
            have : b * E.chunk ≤ (b + 1) * E.chunk := by rw [Nat.add_mul, Nat.one_mul]; omega
            omega
          refine
            { pending_nil := inv.pending_nil, other_none := hOther
              no_init := fun x hx a' tr => by
                dsimp only at hx; rw [List.mem_append, List.mem_singleton] at hx
                rcases hx with hx | rfl
                · exact inv.no_init x hx a' tr
                · simp [Occurrence.event?]
              mem_x := fun d i h => by rw [hPutEq, hNeReg (by simp [extXAddr])]; exact inv.mem_x d i h
              mem_sh := fun c r t d hLo hHi => by rw [hPutEq, hNeReg (by simp [extSendHeadAddr])]; exact inv.mem_sh c r t d hLo hHi
              mem_tail := fun c r d => by
                rw [hPutEq]
                by_cases hEq : c = c0 ∧ r = s0 ∧ d = d0
                · rcases hEq with ⟨rfl, rfl, rfl⟩; exact ⟨newT, by simp [pTail]⟩
                · have hne : extChannelTail c.val r.val d.val ≠ pTail := fun h => by
                    obtain ⟨hc, hr', hd'⟩ := extChannelTail_inj h; exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hd'⟩
                  rw [DistState.cell_putCell_ne s.mem hne]; exact inv.mem_tail c r d
              mem_head := fun c r d => by rw [hPutEq, hNeReg (by simp [extChannelHead])]; exact inv.mem_head c r d
              mem_st := fun c r d => by rw [hPutEq, hNeReg (by simp [extSharedTail])]; exact inv.mem_st c r d
              mem_wh := fun c r w d => by rw [hPutEq, hNeReg (by simp [extWarpHead])]; exact inv.mem_wh c r w d
              head_le_st := fun c r d => by
                rw [hPutEq, hNeReg (by simp [extChannelHead]), hNeReg (by simp [extSharedTail])]
                exact inv.head_le_st c r d
              st_le_tail := fun c r d => by
                rw [hPutEq, hNeReg (by simp [extSharedTail])]
                by_cases hEq : c = c0 ∧ r = s0 ∧ d = d0
                · rcases hEq with ⟨rfl, rfl, rfl⟩
                  simp only [pTail, DistState.cell_putCell, ParametricS4.readNatCell_nat]
                  exact Nat.le_trans (inv.st_le_tail c r d) hTailGrow
                · have hne : extChannelTail c.val r.val d.val ≠ pTail := fun h => by
                    obtain ⟨hc, hr', hd'⟩ := extChannelTail_inj h; exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hd'⟩
                  rw [DistState.cell_putCell_ne s.mem hne]; exact inv.st_le_tail c r d
              tail_le_cnt := fun c r d => by
                rw [hPutEq]
                by_cases hEq : c = c0 ∧ r = s0 ∧ d = d0
                · rcases hEq with ⟨rfl, rfl, rfl⟩
                  simp only [pTail, DistState.cell_putCell, ParametricS4.readNatCell_nat]
                  exact E.chChunkEnd_le_count c r d b
                · have hne : extChannelTail c.val r.val d.val ≠ pTail := fun h => by
                    obtain ⟨hc, hr', hd'⟩ := extChannelTail_inj h; exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hd'⟩
                  rw [DistState.cell_putCell_ne s.mem hne]; exact inv.tail_le_cnt c r d
              sender := fun c r d => ?_
              coord := fun c r d =>
                extCoordPCInv_frame (inv.coord c r d)
                  (by simp [Function.update_of_ne (extSenderAgent_ne_coord c0.val s0.val d0.val c.val r.val d.val).symm])
                  (by rw [hPutEq, hNeReg (by simp [extSharedTail])])
                  (by rw [hPutEq, hNeReg (by simp [extChannelHead])])
                  (by
                    rw [hPutEq]
                    by_cases hEq : c = c0 ∧ r = s0 ∧ d = d0
                    · rcases hEq with ⟨rfl, rfl, rfl⟩
                      simp only [pTail, DistState.cell_putCell, ParametricS4.readNatCell_nat]; exact hTailGrow
                    · have hne : extChannelTail c.val r.val d.val ≠ pTail := fun h => by
                        obtain ⟨hc, hr', hd'⟩ := extChannelTail_inj h; exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hd'⟩
                      rw [DistState.cell_putCell_ne s.mem hne])
                  (fun w' _ _ h => by rw [hPutEq, hNeReg (by simp [extWarpHead])]; exact h)
              red := fun c r w =>
                extRedPCInv_frame (inv.red c r w)
                  (by simp [Function.update_of_ne (extSenderAgent_ne_red c0.val s0.val d0.val c.val r.val w.val).symm])
                  (fun _ _ _ _ _ => by rw [hPutEq, hNeReg (by simp [extRecvOut])])
                  (fun _ => by rw [hPutEq, hNeReg (by simp [extWarpHead])])
                  (fun _ => by rw [hPutEq, hNeReg (by simp [extSharedTail])])
                  (fun _ _ _ _ _ _ _ h _ => by rw [hPutEq, hNeReg (by simp [extChannelHead])]; exact h) }
          by_cases hEq : c = c0 ∧ r = s0 ∧ d = d0
          · rcases hEq with ⟨rfl, rfl, rfl⟩
            refine ⟨some (.waitRoom (b + 1)), Or.inl (by simp), ?_, ?_⟩
            · intro t h hLo hHi hRt hGe hLt
              rw [hPutEq, hNeReg (by simp [extChannelSlot])]
              rw [hPutEq, hNeReg (by simp [extChannelHead])] at hGe
              exact hSlots t h hLo hHi hRt hGe (by simpa [senderPhaseWritten, ExtendedCombineParams.chChunkEnd] using hLt)
            · rw [hPutEq]; simp [pTail, newT, ExtendedCombineParams.chChunkEnd]
          · have hne : extSenderAgent c.val r.val d.val ≠ extSenderAgent c0.val s0.val d0.val := fun he => by
              obtain ⟨hc, hr', hd'⟩ := extSenderAgent_inj he; exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hd'⟩
            have hneT : extChannelTail c.val r.val d.val ≠ pTail := fun h => by
              obtain ⟨hc, hr', hd'⟩ := extChannelTail_inj h; exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hd'⟩
            exact extSenderPCInv_frame (inv.sender c r d) (Function.update_of_ne hne _ _)
              (by rw [hPutEq, DistState.cell_putCell_ne s.mem hneT])
              (by rw [hPutEq, hNeReg (by simp [extChannelHead])])
              (fun _ _ => by rw [hPutEq, hNeReg (by simp [extChannelSlot])])

/-- Preservation of `ExtExecInv` across a `step.fire` of `extCoordAgent c0 s0 d0`. -/
private theorem extExecInv_fire_coord {E : ExtendedCombineParams}
    {back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)} {hr cp : Bool}
    {σ₀ : DistState} {s : Config ExtCombinePC}
    {c0 : Fin E.numChannels} {s0 d0 : Fin E.n}
    {em : Emission} {kcont : List (Option MemCell) → ExtCombinePC}
    {final : Machine} {vals : List (Option MemCell)}
    (inv : ExtExecInv E back hr cp σ₀ s)
    (atPC : s.pc (extCoordAgent c0.val s0.val d0.val) = some (.waiting em [] kcont))
    (fg : FireGroup (ExtLW E hr cp) (extCoordAgent c0.val s0.val d0.val) s.toMachine [em] final vals) :
    ExtExecInv E back hr cp σ₀
      { final with pc := Function.update s.pc (extCoordAgent c0.val s0.val d0.val) (some (.ready (kcont vals))) } := by
  obtain ⟨mem', pend', v, f1, rfl, rfl⟩ := fireGroup_singleton_inv fg
  rcases inv.coord c0 s0 d0 with ⟨oPhase, hpcInv, hBody⟩
  have hOther : ∀ a, extendedCombineStart E a = none →
      Function.update s.pc (extCoordAgent c0.val s0.val d0.val) (some (.ready (kcont [v]))) a = none := fun a ha => by
    have hne : a ≠ extCoordAgent c0.val s0.val d0.val := fun he => by
      subst he; simp [extendedCombineStart, extCoordAgent, extRecvCta, two_mul_add_one_div_two,
        c0.isLt, s0.isLt, d0.isLt] at ha
    simp only [Function.update_of_ne hne]; exact inv.other_none a ha
  cases oPhase with
  | none => rw [atPC] at hpcInv; cases hpcInv
  | some ph =>
    rcases hpcInv with hpcR | ⟨hpcW, hG⟩
    · rw [atPC] at hpcR; cases hpcR
    · rw [atPC] at hpcW; unfold extCoordNext at hpcW
      cases ph with
      | waitTail b =>
        simp only [coordWaitingGuard] at hG
        simp only [hG, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpcW
        rcases hpcW with ⟨rfl, _, rfl⟩
        cases f1 with
        | @wait _ _ _ _ _ old hcnt hge =>
          obtain ⟨vT, hvT⟩ := inv.mem_tail c0 s0 d0
          simp [Machine.count?, hvT] at hcnt
          subst hcnt
          rcases hBody with ⟨hmST, hmH, hHeadEq⟩
          refine
            { pending_nil := inv.pending_nil, other_none := hOther
              no_init := fun x hx a' tr => by
                dsimp only at hx; rw [List.mem_append, List.mem_singleton] at hx
                rcases hx with hx | rfl
                · exact inv.no_init x hx a' tr
                · simp [Occurrence.event?]
              mem_x := inv.mem_x, mem_sh := inv.mem_sh, mem_tail := inv.mem_tail,
              mem_head := inv.mem_head, mem_st := inv.mem_st, mem_wh := inv.mem_wh,
              head_le_st := inv.head_le_st, st_le_tail := inv.st_le_tail, tail_le_cnt := inv.tail_le_cnt
              sender := fun c r d =>
                extSenderPCInv_frame (inv.sender c r d)
                  (by simp [Function.update_of_ne (extSenderAgent_ne_coord c.val r.val d.val c0.val s0.val d0.val)])
                  rfl le_rfl (fun _ _ => rfl)
              coord := fun c r d => ?_
              red := fun c r w =>
                extRedPCInv_frame (inv.red c r w)
                  (by simp [Function.update_of_ne (extCoordAgent_ne_red c0.val s0.val d0.val c.val r.val w.val).symm])
                  (fun _ _ _ _ _ => rfl) (fun _ => rfl) (fun _ => le_rfl) (fun _ _ _ _ _ _ _ h _ => h) }
          by_cases hEq : c = c0 ∧ r = s0 ∧ d = d0
          · rcases hEq with ⟨rfl, rfl, rfl⟩
            exact ⟨some (.pubShared b), Or.inl (by simp), hG, hmST, by simp only [Cmp.holds] at hge; simp [hvT, hge], hmH, hHeadEq hG⟩
          · have hne : extCoordAgent c.val r.val d.val ≠ extCoordAgent c0.val s0.val d0.val := fun he => by
              obtain ⟨hc, hr', hd'⟩ := extCoordAgent_inj he; exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hd'⟩
            exact extCoordPCInv_frame (inv.coord c r d) (Function.update_of_ne hne _ _) rfl rfl le_rfl (fun _ _ _ h => h)
      | pubShared b =>
        simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpcW
        rcases hpcW with ⟨rfl, _, rfl⟩
        cases f1 with
        | store _ _ _ _ =>
          rcases hBody with ⟨hbLt, hmST, hLeTail, hmH, hHead0, hHeadSucc⟩
          let pST := extSharedTail c0.val s0.val d0.val
          let newST := E.chChunkEnd c0 s0 d0 b
          have hPutEq : (ExtLW E hr cp).cells.put s.mem pST (.of .nat newST) =
              s.mem.putCell pST (.of .nat newST) := rfl
          have hNeReg : ∀ {q : Addr}, q.region ≠ "shared_channel_tail_idx" →
              (s.mem.putCell pST (.of .nat newST)).cell q = s.mem.cell q := fun {q} hne =>
              putCell_ne_region s.mem _ (by simpa [pST, extSharedTail] using hne)
          have hSTGrow : readNatCell (s.mem.cell pST) ≤ newST := by
            rw [hmST]; unfold newST ExtendedCombineParams.chChunkEnd
            have : b * E.chunk ≤ (b + 1) * E.chunk := by rw [Nat.add_mul, Nat.one_mul]; omega
            omega
          refine
            { pending_nil := inv.pending_nil, other_none := hOther
              no_init := fun x hx a' tr => by
                dsimp only at hx; rw [List.mem_append, List.mem_singleton] at hx
                rcases hx with hx | rfl
                · exact inv.no_init x hx a' tr
                · simp [Occurrence.event?]
              mem_x := fun d i h => by rw [hPutEq, hNeReg (by simp [extXAddr])]; exact inv.mem_x d i h
              mem_sh := fun c r t d hLo hHi => by rw [hPutEq, hNeReg (by simp [extSendHeadAddr])]; exact inv.mem_sh c r t d hLo hHi
              mem_tail := fun c r d => by rw [hPutEq, hNeReg (by simp [extChannelTail])]; exact inv.mem_tail c r d
              mem_head := fun c r d => by rw [hPutEq, hNeReg (by simp [extChannelHead])]; exact inv.mem_head c r d
              mem_st := fun c r d => by
                rw [hPutEq]
                by_cases hEq : c = c0 ∧ r = s0 ∧ d = d0
                · rcases hEq with ⟨rfl, rfl, rfl⟩; exact ⟨newST, by simp [pST]⟩
                · have hne : extSharedTail c.val r.val d.val ≠ pST := fun h => by
                    obtain ⟨hc, hr', hd'⟩ := extSharedTail_inj h; exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hd'⟩
                  rw [DistState.cell_putCell_ne s.mem hne]; exact inv.mem_st c r d
              mem_wh := fun c r w d => by rw [hPutEq, hNeReg (by simp [extWarpHead])]; exact inv.mem_wh c r w d
              head_le_st := fun c r d => by
                rw [hPutEq, hNeReg (by simp [extChannelHead])]
                by_cases hEq : c = c0 ∧ r = s0 ∧ d = d0
                · rcases hEq with ⟨rfl, rfl, rfl⟩
                  simp only [pST, DistState.cell_putCell, ParametricS4.readNatCell_nat]
                  exact Nat.le_trans hmH hSTGrow
                · have hne : extSharedTail c.val r.val d.val ≠ pST := fun h => by
                    obtain ⟨hc, hr', hd'⟩ := extSharedTail_inj h; exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hd'⟩
                  rw [DistState.cell_putCell_ne s.mem hne]; exact inv.head_le_st c r d
              st_le_tail := fun c r d => by
                rw [hPutEq, hNeReg (q := extChannelTail c.val r.val d.val) (by simp [extChannelTail])]
                by_cases hEq : c = c0 ∧ r = s0 ∧ d = d0
                · rcases hEq with ⟨rfl, rfl, rfl⟩
                  simp only [pST, DistState.cell_putCell, ParametricS4.readNatCell_nat]; exact hLeTail
                · have hne : extSharedTail c.val r.val d.val ≠ pST := fun h => by
                    obtain ⟨hc, hr', hd'⟩ := extSharedTail_inj h; exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hd'⟩
                  rw [DistState.cell_putCell_ne s.mem hne]; exact inv.st_le_tail c r d
              tail_le_cnt := fun c r d => by rw [hPutEq, hNeReg (by simp [extChannelTail])]; exact inv.tail_le_cnt c r d
              sender := fun c r d =>
                extSenderPCInv_frame (inv.sender c r d)
                  (by simp [Function.update_of_ne (extSenderAgent_ne_coord c.val r.val d.val c0.val s0.val d0.val)])
                  (by rw [hPutEq, hNeReg (by simp [extChannelTail])])
                  (by rw [hPutEq, hNeReg (by simp [extChannelHead])])
                  (fun _ _ => by rw [hPutEq, hNeReg (by simp [extChannelSlot])])
              coord := fun c r d => ?_
              red := fun c r w =>
                extRedPCInv_frame (inv.red c r w)
                  (by simp [Function.update_of_ne (extCoordAgent_ne_red c0.val s0.val d0.val c.val r.val w.val).symm])
                  (fun _ _ _ _ _ => by rw [hPutEq, hNeReg (by simp [extRecvOut])])
                  (fun _ => by rw [hPutEq, hNeReg (by simp [extWarpHead])])
                  (fun d' => by
                    rw [hPutEq]
                    by_cases hEq : c = c0 ∧ r = s0 ∧ d' = d0
                    · rcases hEq with ⟨rfl, rfl, rfl⟩
                      simp only [pST, DistState.cell_putCell, ParametricS4.readNatCell_nat]; exact hSTGrow
                    · have hne : extSharedTail c.val r.val d'.val ≠ pST := fun h => by
                        obtain ⟨hc, hr', hd'⟩ := extSharedTail_inj h; exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hd'⟩
                      rw [DistState.cell_putCell_ne s.mem hne])
                  (fun _ _ _ _ _ _ _ h _ => by rw [hPutEq, hNeReg (by simp [extChannelHead])]; exact h) }
          by_cases hEq : c = c0 ∧ r = s0 ∧ d = d0
          · obtain ⟨hcEq, hrEq, hdEq⟩ := hEq; subst c; subst r; subst d
            by_cases hMore : newST < E.chCount c0 s0 d0
            · refine ⟨some (.waitWarpHead b 0), Or.inl (by simp [newST, hMore]), ?_⟩
              have hHeadLeTgt : readNatCell (s.mem.cell (extChannelHead c0.val s0.val d0.val)) ≤
                  E.chTargetHead c0 s0 d0 b := by
                cases b with
                | zero => rw [hHead0 rfl]; exact Nat.zero_le _
                | succ b' =>
                  rw [hHeadSucc b' rfl]
                  unfold ExtendedCombineParams.chTargetHead ExtendedCombineParams.chChunkEnd
                  have : (b' + 1) * E.chunk ≤ (b' + 1 + 1) * E.chunk := Nat.mul_le_mul_right E.chunk (Nat.le_succ _)
                  omega
              exact ⟨hbLt, hMore, E.hRedWarps, by rw [hPutEq]; simp [pST, newST],
                by rw [hPutEq, hNeReg (by simp [extChannelHead])]; exact hHeadLeTgt, fun w' hw => by omega⟩
            · refine ⟨some (.waitTail (b + 1)), Or.inl (by simp [newST, hMore]), ?_⟩
              have hFull : newST = E.chCount c0 s0 d0 := Nat.le_antisymm (E.chChunkEnd_le_count c0 s0 d0 b) (Nat.le_of_not_lt hMore)
              have hGeCnt : E.chCount c0 s0 d0 ≤ (b + 1) * E.chunk := by
                unfold newST ExtendedCombineParams.chChunkEnd at hFull; omega
              refine ⟨by rw [hPutEq]; simp [pST, newST, hFull, Nat.min_eq_right hGeCnt],
                by rw [hPutEq, hNeReg (by simp [extChannelHead])]; simp only [pST, DistState.cell_putCell, ParametricS4.readNatCell_nat]; exact Nat.le_trans hmH hSTGrow,
                fun hlt => by omega⟩
          · have hne : extCoordAgent c.val r.val d.val ≠ extCoordAgent c0.val s0.val d0.val := fun he => by
              obtain ⟨hc, hr', hd'⟩ := extCoordAgent_inj he; exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hd'⟩
            have hneST : extSharedTail c.val r.val d.val ≠ pST := fun h => by
              obtain ⟨hc, hr', hd'⟩ := extSharedTail_inj h; exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hd'⟩
            exact extCoordPCInv_frame (inv.coord c r d) (Function.update_of_ne hne _ _)
              (by rw [hPutEq, DistState.cell_putCell_ne s.mem hneST])
              (by rw [hPutEq, hNeReg (by simp [extChannelHead])])
              (by rw [hPutEq, hNeReg (by simp [extChannelTail])])
              (fun _ _ _ h => by rw [hPutEq, hNeReg (by simp [extWarpHead])]; exact h)
      | waitWarpHead b w0 =>
        simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpcW
        rcases hpcW with ⟨rfl, _, rfl⟩
        cases f1 with
        | @wait _ _ _ _ _ old hcnt hge =>
          rcases hBody with ⟨hbLt, hMore, hw0, hmST, hmH, hPrevW⟩
          obtain ⟨vW, hvW⟩ := inv.mem_wh c0 s0 ⟨w0, hw0⟩ d0
          simp [Machine.count?, hvW] at hcnt
          subst hcnt
          refine
            { pending_nil := inv.pending_nil, other_none := hOther
              no_init := fun x hx a' tr => by
                dsimp only at hx; rw [List.mem_append, List.mem_singleton] at hx
                rcases hx with hx | rfl
                · exact inv.no_init x hx a' tr
                · simp [Occurrence.event?]
              mem_x := inv.mem_x, mem_sh := inv.mem_sh, mem_tail := inv.mem_tail,
              mem_head := inv.mem_head, mem_st := inv.mem_st, mem_wh := inv.mem_wh,
              head_le_st := inv.head_le_st, st_le_tail := inv.st_le_tail, tail_le_cnt := inv.tail_le_cnt
              sender := fun c r d =>
                extSenderPCInv_frame (inv.sender c r d)
                  (by simp [Function.update_of_ne (extSenderAgent_ne_coord c.val r.val d.val c0.val s0.val d0.val)]) rfl le_rfl (fun _ _ => rfl)
              coord := fun c r d => ?_
              red := fun c r w =>
                extRedPCInv_frame (inv.red c r w)
                  (by simp [Function.update_of_ne (extCoordAgent_ne_red c0.val s0.val d0.val c.val r.val w.val).symm])
                  (fun _ _ _ _ _ => rfl) (fun _ => rfl) (fun _ => le_rfl) (fun _ _ _ _ _ _ _ h _ => h) }
          by_cases hEq : c = c0 ∧ r = s0 ∧ d = d0
          · obtain ⟨hcEq, hrEq, hdEq⟩ := hEq; subst c; subst r; subst d
            have hAllLt : ∀ w' : Fin E.numRedWarps, w'.val < w0 + 1 →
                E.chTargetHead c0 s0 d0 b ≤ readNatCell (s.mem.cell (extWarpHead c0.val s0.val w'.val d0.val)) := by
              intro w' hw'
              by_cases hwe : w'.val = w0
              · rw [hwe, hvW]; exact hge
              · exact hPrevW w' (by omega)
            by_cases hw1 : w0 + 1 < E.numRedWarps
            · exact ⟨some (.waitWarpHead b (w0 + 1)), Or.inl (by simp [hw1]), hbLt, hMore, hw1, hmST, hmH, hAllLt⟩
            · exact ⟨some (.pubHead b), Or.inl (by simp [hw1]), hbLt, hMore, hmST, hmH,
                fun w' => hAllLt w' (by have := w'.isLt; omega)⟩
          · have hne : extCoordAgent c.val r.val d.val ≠ extCoordAgent c0.val s0.val d0.val := fun he => by
              obtain ⟨hc, hr', hd'⟩ := extCoordAgent_inj he; exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hd'⟩
            exact extCoordPCInv_frame (inv.coord c r d) (Function.update_of_ne hne _ _) rfl rfl le_rfl (fun _ _ _ h => h)
      | pubHead b =>
        simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpcW
        rcases hpcW with ⟨rfl, _, rfl⟩
        cases f1 with
        | store _ _ _ _ =>
          rcases hBody with ⟨hbLt, hMore, hmST, hmH, hAllW⟩
          let pH := extChannelHead c0.val s0.val d0.val
          let tgt := E.chTargetHead c0 s0 d0 b
          have hPutEq : (ExtLW E hr cp).cells.put s.mem pH (.of .nat tgt) =
              s.mem.putCell pH (.of .nat tgt) := rfl
          have hNeReg : ∀ {q : Addr}, q.region ≠ "channel_head_idx" →
              (s.mem.putCell pH (.of .nat tgt)).cell q = s.mem.cell q := fun {q} hne =>
              putCell_ne_region s.mem _ (by simpa [pH, extChannelHead] using hne)
          refine
            { pending_nil := inv.pending_nil, other_none := hOther
              no_init := fun x hx a' tr => by
                dsimp only at hx; rw [List.mem_append, List.mem_singleton] at hx
                rcases hx with hx | rfl
                · exact inv.no_init x hx a' tr
                · simp [Occurrence.event?]
              mem_x := fun d i h => by rw [hPutEq, hNeReg (by simp [extXAddr])]; exact inv.mem_x d i h
              mem_sh := fun c r t d hLo hHi => by rw [hPutEq, hNeReg (by simp [extSendHeadAddr])]; exact inv.mem_sh c r t d hLo hHi
              mem_tail := fun c r d => by rw [hPutEq, hNeReg (by simp [extChannelTail])]; exact inv.mem_tail c r d
              mem_head := fun c r d => by
                rw [hPutEq]
                by_cases hEq : c = c0 ∧ r = s0 ∧ d = d0
                · rcases hEq with ⟨rfl, rfl, rfl⟩; exact ⟨tgt, by simp [pH]⟩
                · have hne : extChannelHead c.val r.val d.val ≠ pH := fun h => by
                    obtain ⟨hc, hr', hd'⟩ := extChannelHead_inj h; exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hd'⟩
                  rw [DistState.cell_putCell_ne s.mem hne]; exact inv.mem_head c r d
              mem_st := fun c r d => by rw [hPutEq, hNeReg (by simp [extSharedTail])]; exact inv.mem_st c r d
              mem_wh := fun c r w d => by rw [hPutEq, hNeReg (by simp [extWarpHead])]; exact inv.mem_wh c r w d
              head_le_st := fun c r d => by
                rw [hPutEq, hNeReg (q := extSharedTail c.val r.val d.val) (by simp [extSharedTail])]
                by_cases hEq : c = c0 ∧ r = s0 ∧ d = d0
                · rcases hEq with ⟨rfl, rfl, rfl⟩
                  simp only [pH, DistState.cell_putCell, ParametricS4.readNatCell_nat]
                  rw [hmST]; exact E.chTargetHead_le_chunkEnd c r d b
                · have hne : extChannelHead c.val r.val d.val ≠ pH := fun h => by
                    obtain ⟨hc, hr', hd'⟩ := extChannelHead_inj h; exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hd'⟩
                  rw [DistState.cell_putCell_ne s.mem hne]; exact inv.head_le_st c r d
              st_le_tail := fun c r d => by
                rw [hPutEq, hNeReg (by simp [extSharedTail]), hNeReg (by simp [extChannelTail])]
                exact inv.st_le_tail c r d
              tail_le_cnt := fun c r d => by rw [hPutEq, hNeReg (by simp [extChannelTail])]; exact inv.tail_le_cnt c r d
              sender := fun c r d =>
                extSenderPCInv_frame (inv.sender c r d)
                  (by simp [Function.update_of_ne (extSenderAgent_ne_coord c.val r.val d.val c0.val s0.val d0.val)])
                  (by rw [hPutEq, hNeReg (by simp [extChannelTail])])
                  (by
                    rw [hPutEq]
                    by_cases hEq : c = c0 ∧ r = s0 ∧ d = d0
                    · rcases hEq with ⟨rfl, rfl, rfl⟩
                      simp only [pH, DistState.cell_putCell, ParametricS4.readNatCell_nat]; exact hmH
                    · have hne : extChannelHead c.val r.val d.val ≠ pH := fun h => by
                        obtain ⟨hc, hr', hd'⟩ := extChannelHead_inj h; exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hd'⟩
                      rw [DistState.cell_putCell_ne s.mem hne])
                  (fun _ _ => by rw [hPutEq, hNeReg (by simp [extChannelSlot])])
              coord := fun c r d => ?_
              red := fun c r w =>
                extRedPCInv_frame (inv.red c r w)
                  (by simp [Function.update_of_ne (extCoordAgent_ne_red c0.val s0.val d0.val c.val r.val w.val).symm])
                  (fun _ _ _ _ _ => by rw [hPutEq, hNeReg (by simp [extRecvOut])])
                  (fun _ => by rw [hPutEq, hNeReg (by simp [extWarpHead])])
                  (fun _ => by rw [hPutEq, hNeReg (by simp [extSharedTail])])
                  (fun d' t' _ _ _ _ _ hOld hNew => by
                    by_cases hEq : c = c0 ∧ r = s0 ∧ d' = d0
                    · rcases hEq with ⟨rfl, rfl, rfl⟩
                      exact hNew tgt hAllW (by rw [hPutEq]; simp [pH])
                    · have hne : extChannelHead c.val r.val d'.val ≠ pH := fun h => by
                        obtain ⟨hc, hr', hd'⟩ := extChannelHead_inj h; exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hd'⟩
                      rw [hPutEq, DistState.cell_putCell_ne s.mem hne]; exact hOld) }
          by_cases hEq : c = c0 ∧ r = s0 ∧ d = d0
          · obtain ⟨hcEq, hrEq, hdEq⟩ := hEq; subst c; subst r; subst d
            refine ⟨some (.waitTail (b + 1)), Or.inl (by simp), ?_, ?_, ?_⟩
            · rw [hPutEq, hNeReg (by simp [extSharedTail]), hmST]; rfl
            · dsimp only
              rw [hPutEq, hNeReg (q := extSharedTail c0.val s0.val d0.val) (by simp [extSharedTail]), hmST]
              simp only [pH, DistState.cell_putCell, ParametricS4.readNatCell_nat]
              exact E.chTargetHead_le_chunkEnd c0 s0 d0 b
            · intro _; refine ⟨fun h0 => by omega, fun b' hb' => ?_⟩
              have hbEq : b' = b := by omega
              subst hbEq
              rw [hPutEq]; simp [pH, tgt]
          · have hne : extCoordAgent c.val r.val d.val ≠ extCoordAgent c0.val s0.val d0.val := fun he => by
              obtain ⟨hc, hr', hd'⟩ := extCoordAgent_inj he; exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hd'⟩
            have hneH : extChannelHead c.val r.val d.val ≠ pH := fun h => by
              obtain ⟨hc, hr', hd'⟩ := extChannelHead_inj h; exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hd'⟩
            exact extCoordPCInv_frame (inv.coord c r d) (Function.update_of_ne hne _ _)
              (by rw [hPutEq, hNeReg (by simp [extSharedTail])])
              (by rw [hPutEq, DistState.cell_putCell_ne s.mem hneH])
              (by rw [hPutEq, hNeReg (by simp [extChannelTail])])
              (fun _ _ _ h => by rw [hPutEq, hNeReg (by simp [extWarpHead])]; exact h)

/-- Preservation of `ExtExecInv` across a `step.fire` of `extRedAgent c0 s0 w0`. -/
private theorem extExecInv_fire_red {E : ExtendedCombineParams}
    {back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)} {hr cp : Bool}
    {σ₀ : DistState} {s : Config ExtCombinePC}
    {c0 : Fin E.numChannels} {s0 : Fin E.n} {w0 : Fin E.numRedWarps}
    {em : Emission} {kcont : List (Option MemCell) → ExtCombinePC}
    {final : Machine} {vals : List (Option MemCell)}
    (inv : ExtExecInv E back hr cp σ₀ s)
    (atPC : s.pc (extRedAgent c0.val s0.val w0.val) = some (.waiting em [] kcont))
    (fg : FireGroup (ExtLW E hr cp) (extRedAgent c0.val s0.val w0.val) s.toMachine [em] final vals) :
    ExtExecInv E back hr cp σ₀
      { final with pc := Function.update s.pc (extRedAgent c0.val s0.val w0.val) (some (.ready (kcont vals))) } := by
  obtain ⟨mem', pend', v, f1, rfl, rfl⟩ := fireGroup_singleton_inv fg
  rcases inv.red c0 s0 w0 with ⟨oPhase, hpcInv, hOutDone, hUnrel, hBody⟩
  have hOther : ∀ a, extendedCombineStart E a = none →
      Function.update s.pc (extRedAgent c0.val s0.val w0.val) (some (.ready (kcont [v]))) a = none := fun a ha => by
    have hne : a ≠ extRedAgent c0.val s0.val w0.val := fun he => by
      subst he
      have hDiv : (2 * c0.val + 1) / 2 < E.numChannels := by rw [two_mul_add_one_div_two]; exact c0.isLt
      simp only [extendedCombineStart, extRedAgent, extRecvCta, Nat.mul_add_mod_self_left, show (1 : Nat) % 2 = 0 ↔ False from by decide, ↓reduceIte, hDiv,
        ↓reduceDIte, s0.isLt, w0.isLt, and_self] at ha
      split_ifs at ha
    simp only [Function.update_of_ne hne]; exact inv.other_none a ha
  cases oPhase with
  | none => rw [atPC] at hpcInv; cases hpcInv
  | some ph =>
    rcases hpcInv with hpcR | ⟨hpcW, hG⟩
    · rw [atPC] at hpcR; cases hpcR
    · rw [atPC] at hpcW; unfold extRedNext at hpcW
      cases ph with
      | loadSH t d acc sh =>
        simp only [redWaitingGuard] at hG
        simp only [hG.1, hG.2, and_self, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpcW
        rcases hpcW with ⟨rfl, _, rfl⟩
        cases f1 with
        | load _ _ _ =>
          rcases hBody with ⟨hLoT, hModT, hd, hHiT, hWAt, hSH, hAcc⟩
          let ht : t < E.T := Nat.lt_of_lt_of_le hHiT (E.chTokenEnd_le_T c0)
          have hCellSH : s.mem.cell (extSendHeadAddr E.n s0.val t d) = .of .int (E.chSendHead c0 s0 ⟨t, ht⟩ ⟨d, hd⟩) :=
            inv.mem_sh c0 s0 ⟨t, ht⟩ ⟨d, hd⟩ hLoT hHiT
          have hValE : readIntCellOpt (some (s.mem.cell (extSendHeadAddr E.n s0.val t d))) = E.chSendHead c0 s0 ⟨t, ht⟩ ⟨d, hd⟩ := by
            rw [hCellSH]; rfl
          refine
            { pending_nil := inv.pending_nil, other_none := hOther
              no_init := fun x hx a' tr => by
                dsimp only at hx; rw [List.mem_append, List.mem_singleton] at hx
                rcases hx with hx | rfl
                · exact inv.no_init x hx a' tr
                · simp [Occurrence.event?]
              mem_x := inv.mem_x, mem_sh := inv.mem_sh, mem_tail := inv.mem_tail,
              mem_head := inv.mem_head, mem_st := inv.mem_st, mem_wh := inv.mem_wh,
              head_le_st := inv.head_le_st, st_le_tail := inv.st_le_tail, tail_le_cnt := inv.tail_le_cnt
              sender := fun c r d' =>
                extSenderPCInv_frame (inv.sender c r d')
                  (by simp [Function.update_of_ne (extSenderAgent_ne_red c.val r.val d'.val c0.val s0.val w0.val)]) rfl le_rfl (fun _ _ => rfl)
              coord := fun c r d' =>
                extCoordPCInv_frame (inv.coord c r d')
                  (by simp [Function.update_of_ne (extCoordAgent_ne_red c.val r.val d'.val c0.val s0.val w0.val)]) rfl rfl le_rfl (fun _ _ _ h => h)
              red := fun c r w => ?_ }
          by_cases hEq : c = c0 ∧ r = s0 ∧ w = w0
          · rcases hEq with ⟨rfl, rfl, rfl⟩
            have hSH' : ∀ d' : Fin E.n, d'.val ≤ d →
                Function.update sh d (E.chSendHead c r ⟨t, ht⟩ ⟨d, hd⟩) d'.val = E.chSendHead c r ⟨t, ht⟩ d' := by
              intro d' hle
              by_cases hde : d'.val = d
              · rw [hde, Function.update_self, show d' = ⟨d, hd⟩ from Fin.ext hde]
              · rw [Function.update_of_ne hde]; exact hSH d' (by omega)
            by_cases hNN : 0 ≤ E.chSendHead c r ⟨t, ht⟩ ⟨d, hd⟩
            · refine ⟨some (.waitST t d acc (Function.update sh d (E.chSendHead c r ⟨t, ht⟩ ⟨d, hd⟩)) (E.chSendHead c r ⟨t, ht⟩ ⟨d, hd⟩)),
                Or.inl (by simp [hValE, hNN]), hOutDone, hUnrel, hLoT, hModT, hHiT, hd, rfl, hNN, hWAt, hSH', hAcc⟩
            · have hNotRt : ⟨d, hd⟩ ∉ E.R.dest r ⟨t, ht⟩ := by
                intro hIn; exact hNN ((E.chSendHead_nonneg c r ⟨t, ht⟩ ⟨d, hd⟩).mpr hIn)
              have hAccSucc : ∀ h : Fin E.hidden, acc h.val =
                  ∑ d' ∈ Finset.univ.filter (fun d' : Fin E.n => d'.val < d + 1 ∧ d' ∈ E.R.dest r ⟨t, ht⟩),
                    back r d' (⟨t, ht⟩, h) := fun h => by
                rw [finset_filter_lt_succ hd (fun d' => d' ∈ E.R.dest r ⟨t, ht⟩)]
                simp [hNotRt, hAcc h]
              by_cases hd1 : d + 1 < E.n
              · refine ⟨some (.loadSH t (d + 1) acc (Function.update sh d (E.chSendHead c r ⟨t, ht⟩ ⟨d, hd⟩))),
                  Or.inl (by simp [hValE, hNN, extRedAdvancePeer, hd1]), hOutDone, hUnrel,
                  hLoT, hModT, hd1, hHiT, hWAt, fun d' hlt => hSH' d' (by omega), hAccSucc⟩
              · refine ⟨some (.storeOut t 0 acc (Function.update sh d (E.chSendHead c r ⟨t, ht⟩ ⟨d, hd⟩))),
                  Or.inl (by simp [hValE, hNN, extRedAdvancePeer, hd1]), hOutDone, hUnrel,
                  hLoT, hModT, E.hHidden, hHiT, hWAt,
                  fun d' => hSH' d' (by have := d'.isLt; omega),
                  fun h => by
                    have hEqN : d + 1 = E.n := by omega
                    have hS := hAccSucc h; rw [hEqN, finset_filter_lt_n] at hS; exact hS,
                  fun h hh => by omega⟩
          · have hne : extRedAgent c.val r.val w.val ≠ extRedAgent c0.val s0.val w0.val := fun he => by
              obtain ⟨hc, hr', hw'⟩ := extRedAgent_inj he; exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hw'⟩
            exact extRedPCInv_frame (inv.red c r w) (Function.update_of_ne hne _ _)
              (fun _ _ _ _ _ => rfl) (fun _ => rfl) (fun _ => le_rfl) (fun _ _ _ _ _ _ _ h _ => h)
      | waitST t d acc sh e =>
        simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpcW
        rcases hpcW with ⟨rfl, _, rfl⟩
        cases f1 with
        | @wait _ _ _ _ _ old hcnt hge =>
          rcases hBody with ⟨hLoT, hModT, hHiT, hd, heEq, hNN, hWAt, hSH, hAcc⟩
          let ht : t < E.T := Nat.lt_of_lt_of_le hHiT (E.chTokenEnd_le_T c0)
          obtain ⟨vST, hvST⟩ := inv.mem_st c0 s0 ⟨d, hd⟩
          simp [Machine.count?, hvST] at hcnt
          subst hcnt
          have hRt : ⟨d, hd⟩ ∈ E.R.dest s0 ⟨t, ht⟩ := (E.chSendHead_nonneg c0 s0 ⟨t, ht⟩ ⟨d, hd⟩).mp (heEq ▸ hNN)
          have hToNat : e.toNat = E.chPos c0 s0 ⟨d, hd⟩ t := by rw [heEq]; exact E.chSendHead_toNat c0 s0 ⟨t, ht⟩ ⟨d, hd⟩ hRt
          refine
            { pending_nil := inv.pending_nil, other_none := hOther
              no_init := fun x hx a' tr => by
                dsimp only at hx; rw [List.mem_append, List.mem_singleton] at hx
                rcases hx with hx | rfl
                · exact inv.no_init x hx a' tr
                · simp [Occurrence.event?]
              mem_x := inv.mem_x, mem_sh := inv.mem_sh, mem_tail := inv.mem_tail,
              mem_head := inv.mem_head, mem_st := inv.mem_st, mem_wh := inv.mem_wh,
              head_le_st := inv.head_le_st, st_le_tail := inv.st_le_tail, tail_le_cnt := inv.tail_le_cnt
              sender := fun c r d' =>
                extSenderPCInv_frame (inv.sender c r d')
                  (by simp [Function.update_of_ne (extSenderAgent_ne_red c.val r.val d'.val c0.val s0.val w0.val)]) rfl le_rfl (fun _ _ => rfl)
              coord := fun c r d' =>
                extCoordPCInv_frame (inv.coord c r d')
                  (by simp [Function.update_of_ne (extCoordAgent_ne_red c.val r.val d'.val c0.val s0.val w0.val)]) rfl rfl le_rfl (fun _ _ _ h => h)
              red := fun c r w => ?_ }
          by_cases hEq : c = c0 ∧ r = s0 ∧ w = w0
          · rcases hEq with ⟨rfl, rfl, rfl⟩
            refine ⟨some (.loadSlot t d 0 acc sh e), Or.inl (by simp), hOutDone, hUnrel,
              hLoT, hModT, E.hHidden, hHiT, hd, heEq, hNN, ?_, hWAt, hSH,
              fun h => by simp [hAcc h]⟩
            · have hRt : ⟨d, hd⟩ ∈ E.R.dest r ⟨t, Nat.lt_of_lt_of_le hHiT (E.chTokenEnd_le_T c)⟩ :=
                (E.chSendHead_nonneg c r _ _).mp (heEq ▸ hNN)
              have heNat : e.toNat = E.chPos c r ⟨d, hd⟩ t := by
                rw [heEq]; exact E.chSendHead_toNat c r _ _ hRt
              simp only [Cmp.holds] at hge; simp [hvST]; omega
          · have hne : extRedAgent c.val r.val w.val ≠ extRedAgent c0.val s0.val w0.val := fun he => by
              obtain ⟨hc, hr', hw'⟩ := extRedAgent_inj he; exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hw'⟩
            exact extRedPCInv_frame (inv.red c r w) (Function.update_of_ne hne _ _)
              (fun _ _ _ _ _ => rfl) (fun _ => rfl) (fun _ => le_rfl) (fun _ _ _ _ _ _ _ h _ => h)
      | loadSlot t d h0 acc sh e =>
        simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpcW
        rcases hpcW with ⟨rfl, _, rfl⟩
        cases f1 with
        | load _ _ _ =>
          rcases hBody with ⟨hLoT, hModT, hh0, hHiT, hd, heEq, hNN, hPosLtST, hWAt, hSH, hAcc⟩
          let ht : t < E.T := Nat.lt_of_lt_of_le hHiT (E.chTokenEnd_le_T c0)
          have hRt : ⟨d, hd⟩ ∈ E.R.dest s0 ⟨t, ht⟩ := (E.chSendHead_nonneg c0 s0 ⟨t, ht⟩ ⟨d, hd⟩).mp (heEq ▸ hNN)
          have hToNat : e.toNat = E.chPos c0 s0 ⟨d, hd⟩ t := by rw [heEq]; exact E.chSendHead_toNat c0 s0 ⟨t, ht⟩ ⟨d, hd⟩ hRt
          -- Derive the exact slot cell value from `inv.sender c0 s0 ⟨d, hd⟩`!
          have hSlotVal : s.mem.cell (extChannelSlot E.cap E.hidden c0.val s0.val d (e.toNat % E.cap) h0) =
              MemCell.real (back s0 ⟨d, hd⟩ (⟨t, ht⟩, ⟨h0, hh0⟩)) := by
            rw [hToNat]
            have hGeH : readNatCell (s.mem.cell (extChannelHead c0.val s0.val d)) ≤ E.chPos c0 s0 ⟨d, hd⟩ t :=
              hUnrel ⟨d, hd⟩ ⟨t, ht⟩ hLoT hHiT hModT hRt (le_refl t)
            have hLtTail : E.chPos c0 s0 ⟨d, hd⟩ t < readNatCell (s.mem.cell (extChannelTail c0.val s0.val d)) :=
              Nat.lt_of_lt_of_le hPosLtST (inv.st_le_tail c0 s0 ⟨d, hd⟩)
            rcases inv.sender c0 s0 ⟨d, hd⟩ with ⟨oS, _, hSlotsS, hBodyS⟩
            apply hSlotsS ⟨t, ht⟩ ⟨h0, hh0⟩ hLoT hHiT hRt hGeH
            cases oS with
            | none =>
              dsimp only [senderPhaseWritten]; rw [hBodyS] at hLtTail; exact hLtTail
            | some sph =>
              cases sph with
              | waitRoom b =>
                dsimp only [senderPhaseWritten]; rw [hBodyS] at hLtTail; exact hLtTail
              | loadSrc b k' h' =>
                rcases hBodyS with ⟨hkLo', _, _, hmT', _⟩
                dsimp only [senderPhaseWritten]; rw [hmT'] at hLtTail
                split_ifs <;> omega
              | storeSlot b k' h' _ =>
                rcases hBodyS with ⟨hkLo', _, _, hmT', _, _⟩
                dsimp only [senderPhaseWritten]; rw [hmT'] at hLtTail
                split_ifs <;> omega
              | pubTail b =>
                rcases hBodyS with ⟨_, hmT', _⟩
                dsimp only [senderPhaseWritten]; rw [hmT'] at hLtTail
                unfold ExtendedCombineParams.chChunkEnd
                have : b * E.chunk ≤ (b + 1) * E.chunk := by rw [Nat.add_mul, Nat.one_mul]; omega
                omega
          have hReadVal : readRealCellOpt (some (s.mem.cell (extChannelSlot E.cap E.hidden c0.val s0.val d (e.toNat % E.cap) h0))) =
              back s0 ⟨d, hd⟩ (⟨t, ht⟩, ⟨h0, hh0⟩) := by rw [hSlotVal]; rfl
          let acc' := Function.update acc h0 (acc h0 + back s0 ⟨d, hd⟩ (⟨t, ht⟩, ⟨h0, hh0⟩))
          have hAcc' : ∀ h : Fin E.hidden, acc' h.val =
              (∑ d' ∈ Finset.univ.filter (fun d' : Fin E.n => d'.val < d ∧ d' ∈ E.R.dest s0 ⟨t, ht⟩),
                back s0 d' (⟨t, ht⟩, h)) +
              if h.val < h0 + 1 then back s0 ⟨d, hd⟩ (⟨t, ht⟩, h) else 0 := by
            intro h
            by_cases hhe : h.val = h0
            · have hFinH : h = ⟨h0, hh0⟩ := Fin.ext hhe
              subst hFinH
              simp only [acc', Function.update_self, Nat.lt_succ_self, ↓reduceIte]
              have hOld := hAcc ⟨h0, hh0⟩
              simp only [Nat.lt_irrefl, ↓reduceIte, add_zero] at hOld
              rw [hOld]
            · simp only [acc', Function.update_of_ne hhe]
              have hOld := hAcc h
              have hIff : (h.val < h0 + 1) ↔ (h.val < h0) := by omega
              simp only [hIff]; exact hOld
          refine
            { pending_nil := inv.pending_nil, other_none := hOther
              no_init := fun x hx a' tr => by
                dsimp only at hx; rw [List.mem_append, List.mem_singleton] at hx
                rcases hx with hx | rfl
                · exact inv.no_init x hx a' tr
                · simp [Occurrence.event?]
              mem_x := inv.mem_x, mem_sh := inv.mem_sh, mem_tail := inv.mem_tail,
              mem_head := inv.mem_head, mem_st := inv.mem_st, mem_wh := inv.mem_wh,
              head_le_st := inv.head_le_st, st_le_tail := inv.st_le_tail, tail_le_cnt := inv.tail_le_cnt
              sender := fun c r d' =>
                extSenderPCInv_frame (inv.sender c r d')
                  (by simp [Function.update_of_ne (extSenderAgent_ne_red c.val r.val d'.val c0.val s0.val w0.val)]) rfl le_rfl (fun _ _ => rfl)
              coord := fun c r d' =>
                extCoordPCInv_frame (inv.coord c r d')
                  (by simp [Function.update_of_ne (extCoordAgent_ne_red c.val r.val d'.val c0.val s0.val w0.val)]) rfl rfl le_rfl (fun _ _ _ h => h)
              red := fun c r w => ?_ }
          by_cases hEq : c = c0 ∧ r = s0 ∧ w = w0
          · obtain ⟨hcEq, hrEq, hwEq⟩ := hEq; subst c; subst r; subst w
            by_cases hh1 : h0 + 1 < E.hidden
            · refine ⟨some (.loadSlot t d (h0 + 1) acc' sh e), Or.inl (by simp [hReadVal, acc', hh1]),
                hOutDone, hUnrel, hLoT, hModT, hh1, hHiT, hd, heEq, hNN, hPosLtST, hWAt, hSH, hAcc'⟩
            · have hAccNext : ∀ h : Fin E.hidden, acc' h.val =
                  ∑ d' ∈ Finset.univ.filter (fun d' : Fin E.n => d'.val < d + 1 ∧ d' ∈ E.R.dest s0 ⟨t, ht⟩),
                    back s0 d' (⟨t, ht⟩, h) := fun h => by
                rw [finset_filter_lt_succ hd (fun d' => d' ∈ E.R.dest s0 ⟨t, ht⟩)]
                simp only [hRt, ↓reduceIte]
                have h1 := hAcc' h
                have hlt : h.val < h0 + 1 := by have := h.isLt; omega
                simp only [hlt, ↓reduceIte] at h1; exact h1
              by_cases hd1 : d + 1 < E.n
              · refine ⟨some (.loadSH t (d + 1) acc' sh), Or.inl (by simp [hReadVal, acc', hh1, extRedAdvancePeer, hd1]),
                  hOutDone, hUnrel, hLoT, hModT, hd1, hHiT, hWAt, fun d' hlt => hSH d' (by omega), hAccNext⟩
              · refine ⟨some (.storeOut t 0 acc' sh), Or.inl (by simp [hReadVal, acc', hh1, extRedAdvancePeer, hd1]),
                  hOutDone, hUnrel, hLoT, hModT, E.hHidden, hHiT, hWAt,
                  fun d' => hSH d' (by have := d'.isLt; omega),
                  fun h => by
                    have hEqN : d + 1 = E.n := by omega
                    have hS := hAccNext h; rw [hEqN, finset_filter_lt_n] at hS; exact hS,
                  fun h hh => by omega⟩
          · have hne : extRedAgent c.val r.val w.val ≠ extRedAgent c0.val s0.val w0.val := fun he => by
              obtain ⟨hc, hr', hw'⟩ := extRedAgent_inj he; exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hw'⟩
            exact extRedPCInv_frame (inv.red c r w) (Function.update_of_ne hne _ _)
              (fun _ _ _ _ _ => rfl) (fun _ => rfl) (fun _ => le_rfl) (fun _ _ _ _ _ _ _ h _ => h)
      | storeOut t h0 acc sh =>
        simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpcW
        rcases hpcW with ⟨rfl, _, rfl⟩
        cases f1 with
        | store _ _ _ _ =>
          rcases hBody with ⟨hLoT, hModT, hh0, hHiT, hWAt, hSH, hAcc, hOutPrev⟩
          let ht : t < E.T := Nat.lt_of_lt_of_le hHiT (E.chTokenEnd_le_T c0)
          let pOut := extRecvOut E.hidden s0.val t h0
          have hPutEq : (ExtLW E hr cp).cells.put s.mem pOut (MemCell.real (acc h0)) =
              s.mem.putCell pOut (MemCell.real (acc h0)) := rfl
          have hNeReg : ∀ {q : Addr}, q.region ≠ "recv_x" →
              (s.mem.putCell pOut (MemCell.real (acc h0))).cell q = s.mem.cell q := fun {q} hne =>
              putCell_ne_region s.mem _ (by simpa [pOut, extRecvOut] using hne)
          refine
            { pending_nil := inv.pending_nil, other_none := hOther
              no_init := fun x hx a' tr => by
                dsimp only at hx; rw [List.mem_append, List.mem_singleton] at hx
                rcases hx with hx | rfl
                · exact inv.no_init x hx a' tr
                · simp [Occurrence.event?]
              mem_x := fun d i h => by rw [hPutEq, hNeReg (by simp [extXAddr])]; exact inv.mem_x d i h
              mem_sh := fun c r t' d hLo hHi => by rw [hPutEq, hNeReg (by simp [extSendHeadAddr])]; exact inv.mem_sh c r t' d hLo hHi
              mem_tail := fun c r d => by rw [hPutEq, hNeReg (by simp [extChannelTail])]; exact inv.mem_tail c r d
              mem_head := fun c r d => by rw [hPutEq, hNeReg (by simp [extChannelHead])]; exact inv.mem_head c r d
              mem_st := fun c r d => by rw [hPutEq, hNeReg (by simp [extSharedTail])]; exact inv.mem_st c r d
              mem_wh := fun c r w d => by rw [hPutEq, hNeReg (by simp [extWarpHead])]; exact inv.mem_wh c r w d
              head_le_st := fun c r d => by
                rw [hPutEq, hNeReg (by simp [extChannelHead]), hNeReg (by simp [extSharedTail])]
                exact inv.head_le_st c r d
              st_le_tail := fun c r d => by
                rw [hPutEq, hNeReg (by simp [extSharedTail]), hNeReg (by simp [extChannelTail])]
                exact inv.st_le_tail c r d
              tail_le_cnt := fun c r d => by rw [hPutEq, hNeReg (by simp [extChannelTail])]; exact inv.tail_le_cnt c r d
              sender := fun c r d =>
                extSenderPCInv_frame (inv.sender c r d)
                  (by simp [Function.update_of_ne (extSenderAgent_ne_red c.val r.val d.val c0.val s0.val w0.val)])
                  (by rw [hPutEq, hNeReg (by simp [extChannelTail])])
                  (by rw [hPutEq, hNeReg (by simp [extChannelHead])])
                  (fun _ _ => by rw [hPutEq, hNeReg (by simp [extChannelSlot])])
              coord := fun c r d =>
                extCoordPCInv_frame (inv.coord c r d)
                  (by simp [Function.update_of_ne (extCoordAgent_ne_red c.val r.val d.val c0.val s0.val w0.val)])
                  (by rw [hPutEq, hNeReg (by simp [extSharedTail])])
                  (by rw [hPutEq, hNeReg (by simp [extChannelHead])])
                  (by rw [hPutEq, hNeReg (by simp [extChannelTail])])
                  (fun _ _ _ h => by rw [hPutEq, hNeReg (by simp [extWarpHead])]; exact h)
              red := fun c r w => ?_ }
          by_cases hEq : c = c0 ∧ r = s0 ∧ w = w0
          · obtain ⟨hcEq, hrEq, hwEq⟩ := hEq; subst c; subst r; subst w
            have hOutNow : ∀ h : Fin E.hidden, h.val < h0 + 1 →
                (s.mem.putCell pOut (MemCell.real (acc h0))).cell (extRecvOut E.hidden s0.val t h.val) =
                MemCell.real (acc h.val) := by
              intro h hh
              by_cases hhe : h.val = h0
              · simp [pOut, hhe]
              · have hne : extRecvOut E.hidden s0.val t h.val ≠ pOut := fun he => by
                  obtain ⟨_, _, hhe'⟩ := extRecvOut_inj h.isLt hh0 he; exact hhe hhe'
                rw [DistState.cell_putCell_ne s.mem hne]; exact hOutPrev h (by omega)
            have hOutOldPres : ∀ (t' : Fin E.T) (h : Fin E.hidden),
                E.chTokenStart c0 ≤ t'.val → t'.val < E.chTokenEnd c0 →
                (t'.val - E.chTokenStart c0) % E.numRedWarps = w0.val → t'.val < t →
                (s.mem.putCell pOut (MemCell.real (acc h0))).cell (extRecvOut E.hidden s0.val t'.val h.val) =
                MemCell.real (∑ d' ∈ E.R.dest s0 t', back s0 d' (t', h)) := by
              intro t' h hLo hHi hMod hLt
              have hne : extRecvOut E.hidden s0.val t'.val h.val ≠ pOut := fun he => by
                obtain ⟨_, hte, _⟩ := extRecvOut_inj h.isLt hh0 he; omega
              rw [DistState.cell_putCell_ne s.mem hne]
              exact hOutDone t' h hLo hHi hMod hLt
            by_cases hh1 : h0 + 1 < E.hidden
            · refine ⟨some (.storeOut t (h0 + 1) acc sh), Or.inl (by simp [hh1]),
                fun t' h hLo hHi hMod hLt => by rw [hPutEq]; exact hOutOldPres t' h hLo hHi hMod hLt,
                fun d' t' hLo hHi hMod hRt hNR => by rw [hPutEq, hNeReg (by simp [extChannelHead])]; exact hUnrel d' t' hLo hHi hMod hRt hNR,
                hLoT, hModT, hh1, hHiT,
                fun d' => by rw [hPutEq, hNeReg (by simp [extWarpHead])]; exact hWAt d',
                hSH, hAcc, fun h hh => by rw [hPutEq]; exact hOutNow h hh⟩
            · refine ⟨some (.storeWH t 0 sh), Or.inl (by simp [hh1]), ?_,
                fun d' t' hLo hHi hMod hRt hNR => by
                  rw [hPutEq, hNeReg (by simp [extChannelHead])]
                  exact hUnrel d' t' hLo hHi hMod hRt (by simpa [redNotReleasedTok] using hNR),
                hLoT, hModT, Nat.lt_of_le_of_lt (Nat.zero_le _) s0.isLt, hHiT, hSH,
                fun d' hlt => by omega,
                fun d' _ => by rw [hPutEq, hNeReg (by simp [extWarpHead])]; exact hWAt d'⟩
              intro t' h hLo hHi hMod hLt
              rw [hPutEq]; dsimp [redCurTok] at hLt
              by_cases hte : t'.val = t
              · have hFinT : t' = ⟨t, ht⟩ := Fin.ext hte
                subst hFinT
                have hlt : h.val < h0 + 1 := by have := h.isLt; omega
                rw [hOutNow h hlt, hAcc h]
              · exact hOutOldPres t' h hLo hHi hMod (by omega)
          · have hne : extRedAgent c.val r.val w.val ≠ extRedAgent c0.val s0.val w0.val := fun he => by
              obtain ⟨hc, hr', hw'⟩ := extRedAgent_inj he; exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hw'⟩
            refine extRedPCInv_frame (inv.red c r w) (Function.update_of_ne hne _ _)
              (fun t' h hLo hHi hMod => by
                rw [hPutEq]
                apply DistState.cell_putCell_ne s.mem
                intro he
                obtain ⟨hs', hte, _⟩ := extRecvOut_inj h.isLt hh0 he
                have hFinS : r = s0 := Fin.ext hs'
                have hFinC : c = c0 := by
                  have h1 := E.token_channel_unique t' c hLo hHi
                  have h2 := E.token_channel_unique ⟨t, ht⟩ c0 hLoT hHiT
                  have h3 : t' = ⟨t, ht⟩ := Fin.ext hte
                  rw [h3] at h1; exact h1.trans h2.symm
                have hFinW : w = w0 := by rw [← hFinC, ← hte] at hModT; exact Fin.ext (hMod.symm.trans hModT)
                exact hEq ⟨hFinC, hFinS, hFinW⟩)
              (fun _ => by rw [hPutEq, hNeReg (by simp [extWarpHead])])
              (fun _ => by rw [hPutEq, hNeReg (by simp [extSharedTail])])
              (fun _ _ _ _ _ _ _ h _ => by rw [hPutEq, hNeReg (by simp [extChannelHead])]; exact h)
      | storeWH t d0 sh =>
        simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpcW
        rcases hpcW with ⟨rfl, _, rfl⟩
        cases f1 with
        | store _ _ _ _ =>
          rcases hBody with ⟨hLoT, hModT, hd0, hHiT, hSH, hLtD, hGeD⟩
          let ht : t < E.T := Nat.lt_of_lt_of_le hHiT (E.chTokenEnd_le_T c0)
          let pWH := extWarpHead c0.val s0.val w0.val d0
          let newWH := nextHead (sh d0)
          have hPutEq : (ExtLW E hr cp).cells.put s.mem pWH (.of .nat newWH) =
              s.mem.putCell pWH (.of .nat newWH) := rfl
          have hNeReg : ∀ {q : Addr}, q.region ≠ "warp_channel_head_idx" →
              (s.mem.putCell pWH (.of .nat newWH)).cell q = s.mem.cell q := fun {q} hne =>
              putCell_ne_region s.mem _ (by simpa [pWH, extWarpHead] using hne)
          have hWHTgtPres : ∀ tgt : Nat, tgt < E.chCount c0 s0 ⟨d0, hd0⟩ →
              tgt ≤ readNatCell (s.mem.cell pWH) → tgt ≤ newWH := by
            intro tgt hTgtLt hLeOld
            have hOld := hGeD ⟨d0, hd0⟩ (le_refl d0)
            dsimp only [pWH] at hLeOld
            have hNewEq : newWH = nextHead (E.chSendHead c0 s0 ⟨t, ht⟩ ⟨d0, hd0⟩) := by
              unfold newWH; rw [hSH ⟨d0, hd0⟩]
            rw [hNewEq]
            rcases E.nextHead_chSendHead c0 s0 ⟨t, ht⟩ ⟨d0, hd0⟩ hLoT hHiT with hN | ⟨hN, hFull⟩
            · dsimp only at hN; rw [hN]
              unfold warpHeadAtTok at hOld
              split_ifs at hOld with hF
              · dsimp only at hOld; omega
              · rcases hOld with ⟨htP, hOldEq⟩
                dsimp only at hOldEq
                have hLoP : E.chTokenStart c0 ≤ t - E.numRedWarps := by omega
                have hHiP : t - E.numRedWarps < E.chTokenEnd c0 := by omega
                have hMono := E.chPos_mono c0 s0 ⟨d0, hd0⟩ (by have := E.hRedWarps; omega : t - E.numRedWarps + 1 ≤ t + 1)
                rcases E.nextHead_chSendHead c0 s0 ⟨t - E.numRedWarps, htP⟩ ⟨d0, hd0⟩ hLoP hHiP with hP | ⟨_, hPFull⟩
                · dsimp only at hP; omega
                · dsimp only at hPFull
                  have hLeC := E.chPos_le_chCount c0 s0 ⟨d0, hd0⟩ (t + 1); omega
            · rw [hN]
              have := Nat.le_trans (E.chCount_le_T c0 s0 ⟨d0, hd0⟩) E.hSentinel; omega
          refine
            { pending_nil := inv.pending_nil, other_none := hOther
              no_init := fun x hx a' tr => by
                dsimp only at hx; rw [List.mem_append, List.mem_singleton] at hx
                rcases hx with hx | rfl
                · exact inv.no_init x hx a' tr
                · simp [Occurrence.event?]
              mem_x := fun d i h => by rw [hPutEq, hNeReg (by simp [extXAddr])]; exact inv.mem_x d i h
              mem_sh := fun c r t' d hLo hHi => by rw [hPutEq, hNeReg (by simp [extSendHeadAddr])]; exact inv.mem_sh c r t' d hLo hHi
              mem_tail := fun c r d => by rw [hPutEq, hNeReg (by simp [extChannelTail])]; exact inv.mem_tail c r d
              mem_head := fun c r d => by rw [hPutEq, hNeReg (by simp [extChannelHead])]; exact inv.mem_head c r d
              mem_st := fun c r d => by rw [hPutEq, hNeReg (by simp [extSharedTail])]; exact inv.mem_st c r d
              mem_wh := fun c r w d => by
                rw [hPutEq]
                by_cases hEq : c = c0 ∧ r = s0 ∧ w = w0 ∧ d.val = d0
                · rcases hEq with ⟨rfl, rfl, rfl, hde⟩; exact ⟨newWH, by simp [pWH, hde]⟩
                · have hne : extWarpHead c.val r.val w.val d.val ≠ pWH := fun h => by
                    obtain ⟨hc, hr', hw', hd'⟩ := extWarpHead_inj h; exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hw', hd'⟩
                  rw [DistState.cell_putCell_ne s.mem hne]; exact inv.mem_wh c r w d
              head_le_st := fun c r d => by
                rw [hPutEq, hNeReg (by simp [extChannelHead]), hNeReg (by simp [extSharedTail])]
                exact inv.head_le_st c r d
              st_le_tail := fun c r d => by
                rw [hPutEq, hNeReg (by simp [extSharedTail]), hNeReg (by simp [extChannelTail])]
                exact inv.st_le_tail c r d
              tail_le_cnt := fun c r d => by rw [hPutEq, hNeReg (by simp [extChannelTail])]; exact inv.tail_le_cnt c r d
              sender := fun c r d =>
                extSenderPCInv_frame (inv.sender c r d)
                  (by simp [Function.update_of_ne (extSenderAgent_ne_red c.val r.val d.val c0.val s0.val w0.val)])
                  (by rw [hPutEq, hNeReg (by simp [extChannelTail])])
                  (by rw [hPutEq, hNeReg (by simp [extChannelHead])])
                  (fun _ _ => by rw [hPutEq, hNeReg (by simp [extChannelSlot])])
              coord := fun c r d =>
                extCoordPCInv_frame (inv.coord c r d)
                  (by simp [Function.update_of_ne (extCoordAgent_ne_red c.val r.val d.val c0.val s0.val w0.val)])
                  (by rw [hPutEq, hNeReg (by simp [extSharedTail])])
                  (by rw [hPutEq, hNeReg (by simp [extChannelHead])])
                  (by rw [hPutEq, hNeReg (by simp [extChannelTail])])
                  (fun w' tgt hTgtLt hLe => by
                    rw [hPutEq]
                    by_cases hEq : c = c0 ∧ r = s0 ∧ w' = w0 ∧ d.val = d0
                    · rcases hEq with ⟨rfl, rfl, rfl, hde⟩
                      have hFinD : d = ⟨d0, hd0⟩ := Fin.ext hde
                      subst hFinD
                      simp only [pWH, DistState.cell_putCell, ParametricS4.readNatCell_nat]
                      exact hWHTgtPres tgt hTgtLt hLe
                    · have hne : extWarpHead c.val r.val w'.val d.val ≠ pWH := fun h => by
                        obtain ⟨hc, hr', hw', hd'⟩ := extWarpHead_inj h; exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hw', hd'⟩
                      rw [DistState.cell_putCell_ne s.mem hne]; exact hLe)
              red := fun c r w => ?_ }
          by_cases hEq : c = c0 ∧ r = s0 ∧ w = w0
          · obtain ⟨hcEq, hrEq, hwEq⟩ := hEq; subst c; subst r; subst w
            have hWHNowLt : ∀ d' : Fin E.n, d'.val < d0 + 1 →
                warpHeadAtTok E c0 s0 d' (t + E.numRedWarps)
                  (readNatCell ((s.mem.putCell pWH (.of .nat newWH)).cell (extWarpHead c0.val s0.val w0.val d'.val))) := by
              intro d' hlt
              by_cases hde : d'.val = d0
              · have hFinD : d' = ⟨d0, hd0⟩ := Fin.ext hde
                subst hFinD
                simp only [pWH, DistState.cell_putCell, ParametricS4.readNatCell_nat, warpHeadAtTok]
                have hNotF : ¬ (t + E.numRedWarps < E.chTokenStart c0 + E.numRedWarps) := by omega
                simp only [hNotF, ↓reduceDIte, Nat.add_sub_cancel]
                exact ⟨ht, by unfold newWH; rw [hSH ⟨d0, hd0⟩]⟩
              · have hne : extWarpHead c0.val s0.val w0.val d'.val ≠ pWH := fun h => by
                  obtain ⟨_, _, _, hd'⟩ := extWarpHead_inj h; exact hde hd'
                rw [DistState.cell_putCell_ne s.mem hne]
                exact hLtD d' (by omega)
            have hWHNowGe : ∀ d' : Fin E.n, d0 + 1 ≤ d'.val →
                warpHeadAtTok E c0 s0 d' t
                  (readNatCell ((s.mem.putCell pWH (.of .nat newWH)).cell (extWarpHead c0.val s0.val w0.val d'.val))) := by
              intro d' hge
              have hne : extWarpHead c0.val s0.val w0.val d'.val ≠ pWH := fun h => by
                obtain ⟨_, _, _, hd'⟩ := extWarpHead_inj h; omega
              rw [DistState.cell_putCell_ne s.mem hne]
              exact hGeD d' (by omega)
            by_cases hd1 : d0 + 1 < E.n
            · refine ⟨some (.storeWH t (d0 + 1) sh), Or.inl (by simp [hd1]),
                fun t' h hLo hHi hMod hLt => by rw [hPutEq, hNeReg (by simp [extRecvOut])]; exact hOutDone t' h hLo hHi hMod hLt,
                fun d' t' hLo hHi hMod hRt hNR => by
                  rw [hPutEq, hNeReg (by simp [extChannelHead])]
                  apply hUnrel d' t' hLo hHi hMod hRt
                  dsimp [redNotReleasedTok] at hNR ⊢
                  split_ifs at hNR ⊢ <;> omega,
                hLoT, hModT, hd1, hHiT, hSH,
                fun d' hlt => by rw [hPutEq]; exact hWHNowLt d' hlt,
                fun d' hge => by rw [hPutEq]; exact hWHNowGe d' hge⟩
            · by_cases htNext : t + E.numRedWarps < E.chTokenEnd c0
              · refine ⟨some (.loadSH (t + E.numRedWarps) 0 (fun _ => 0) (fun _ => 0)),
                  Or.inl (by simp [hd1, htNext]), ?_, ?_, ?_⟩
                · intro t' h hLo hHi hMod hLt
                  rw [hPutEq, hNeReg (by simp [extRecvOut])]
                  apply hOutDone t' h hLo hHi hMod
                  dsimp [redCurTok] at hLt ⊢
                  by_contra hGe
                  have h1 : (t - E.chTokenStart c0) % E.numRedWarps = (t'.val - E.chTokenStart c0) % E.numRedWarps := by omega
                  have h2 := Nat.div_add_mod (t - E.chTokenStart c0) E.numRedWarps
                  have h3 := Nat.div_add_mod (t'.val - E.chTokenStart c0) E.numRedWarps
                  have h4 : (t - E.chTokenStart c0) / E.numRedWarps < (t'.val - E.chTokenStart c0) / E.numRedWarps := by
                    by_contra hn; have : (t'.val - E.chTokenStart c0) / E.numRedWarps ≤ (t - E.chTokenStart c0) / E.numRedWarps := by omega
                    have hMul := Nat.mul_le_mul_left E.numRedWarps this; omega
                  have hMul := Nat.mul_le_mul_left E.numRedWarps h4
                  rw [Nat.mul_succ] at hMul; omega
                · intro d' t' hLo hHi hMod hRt hNR
                  rw [hPutEq, hNeReg (by simp [extChannelHead])]
                  apply hUnrel d' t' hLo hHi hMod hRt
                  dsimp [redNotReleasedTok] at hNR ⊢
                  have := E.hRedWarps
                  split_ifs <;> omega
                · refine ⟨by omega, by
                    have hSub : t + E.numRedWarps - E.chTokenStart c0 = (t - E.chTokenStart c0) + E.numRedWarps := by omega
                    rw [hSub, Nat.add_mod_right]; exact hModT,
                    Nat.lt_of_le_of_lt (Nat.zero_le _) s0.isLt, htNext,
                    fun d' => by rw [hPutEq]; exact hWHNowLt d' (by have := d'.isLt; omega),
                    fun d' hlt => by omega, fun h => by simp⟩
              · refine ⟨some (.retireWH 0), Or.inl (by simp [hd1, htNext]), ?_,
                  fun _ _ _ _ _ _ hNR => by simp [redNotReleasedTok] at hNR, ?_⟩
                · intro t' h hLo hHi hMod _
                  rw [hPutEq, hNeReg (by simp [extRecvOut])]
                  apply hOutDone t' h hLo hHi hMod
                  dsimp [redCurTok]
                  by_contra hGe
                  have h1 : (t - E.chTokenStart c0) % E.numRedWarps = (t'.val - E.chTokenStart c0) % E.numRedWarps := by omega
                  have h2 := Nat.div_add_mod (t - E.chTokenStart c0) E.numRedWarps
                  have h3 := Nat.div_add_mod (t'.val - E.chTokenStart c0) E.numRedWarps
                  have h4 : (t - E.chTokenStart c0) / E.numRedWarps < (t'.val - E.chTokenStart c0) / E.numRedWarps := by
                    by_contra hn; have : (t'.val - E.chTokenStart c0) / E.numRedWarps ≤ (t - E.chTokenStart c0) / E.numRedWarps := by omega
                    have hMul := Nat.mul_le_mul_left E.numRedWarps this; omega
                  have hMul := Nat.mul_le_mul_left E.numRedWarps h4
                  rw [Nat.mul_succ] at hMul; omega
                · refine ⟨Nat.zero_le _, fun d' hlt => by omega, t + E.numRedWarps,
                    by omega, by omega, by omega,
                    by
                      have hSub : t + E.numRedWarps - E.chTokenStart c0 = (t - E.chTokenStart c0) + E.numRedWarps := by omega
                      rw [hSub, Nat.add_mod_right]; exact hModT,
                    fun d' _ => by rw [hPutEq]; exact hWHNowLt d' (by have := d'.isLt; omega)⟩
          · have hne : extRedAgent c.val r.val w.val ≠ extRedAgent c0.val s0.val w0.val := fun he => by
              obtain ⟨hc, hr', hw'⟩ := extRedAgent_inj he; exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hw'⟩
            refine extRedPCInv_frame (inv.red c r w) (Function.update_of_ne hne _ _)
              (fun _ _ _ _ _ => by rw [hPutEq, hNeReg (by simp [extRecvOut])])
              (fun d' => by
                rw [hPutEq]
                apply DistState.cell_putCell_ne s.mem
                intro h; obtain ⟨hc, hr', hw', _⟩ := extWarpHead_inj h
                exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hw'⟩)
              (fun _ => by rw [hPutEq, hNeReg (by simp [extSharedTail])])
              (fun _ _ _ _ _ _ _ h _ => by rw [hPutEq, hNeReg (by simp [extChannelHead])]; exact h)
      | retireWH d0 =>
        simp only [redWaitingGuard] at hG
        simp only [hG, ↓reduceDIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpcW
        rcases hpcW with ⟨rfl, _, rfl⟩
        cases f1 with
        | store _ _ _ _ =>
          rcases hBody with ⟨hd0Le, hPrevD, tL, hL1, hL2, hL3, hL4, hL5⟩
          let pWH := extWarpHead c0.val s0.val w0.val d0
          let cntD := E.chCount c0 s0 ⟨d0, hG⟩
          have hPutEq : (ExtLW E hr cp).cells.put s.mem pWH (.of .nat cntD) =
              s.mem.putCell pWH (.of .nat cntD) := rfl
          have hNeReg : ∀ {q : Addr}, q.region ≠ "warp_channel_head_idx" →
              (s.mem.putCell pWH (.of .nat cntD)).cell q = s.mem.cell q := fun {q} hne =>
              putCell_ne_region s.mem _ (by simpa [pWH, extWarpHead] using hne)
          refine
            { pending_nil := inv.pending_nil, other_none := hOther
              no_init := fun x hx a' tr => by
                dsimp only at hx; rw [List.mem_append, List.mem_singleton] at hx
                rcases hx with hx | rfl
                · exact inv.no_init x hx a' tr
                · simp [Occurrence.event?]
              mem_x := fun d i h => by rw [hPutEq, hNeReg (by simp [extXAddr])]; exact inv.mem_x d i h
              mem_sh := fun c r t' d hLo hHi => by rw [hPutEq, hNeReg (by simp [extSendHeadAddr])]; exact inv.mem_sh c r t' d hLo hHi
              mem_tail := fun c r d => by rw [hPutEq, hNeReg (by simp [extChannelTail])]; exact inv.mem_tail c r d
              mem_head := fun c r d => by rw [hPutEq, hNeReg (by simp [extChannelHead])]; exact inv.mem_head c r d
              mem_st := fun c r d => by rw [hPutEq, hNeReg (by simp [extSharedTail])]; exact inv.mem_st c r d
              mem_wh := fun c r w d => by
                rw [hPutEq]
                by_cases hEq : c = c0 ∧ r = s0 ∧ w = w0 ∧ d.val = d0
                · rcases hEq with ⟨rfl, rfl, rfl, hde⟩; exact ⟨cntD, by simp [pWH, hde]⟩
                · have hne : extWarpHead c.val r.val w.val d.val ≠ pWH := fun h => by
                    obtain ⟨hc, hr', hw', hd'⟩ := extWarpHead_inj h; exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hw', hd'⟩
                  rw [DistState.cell_putCell_ne s.mem hne]; exact inv.mem_wh c r w d
              head_le_st := fun c r d => by
                rw [hPutEq, hNeReg (by simp [extChannelHead]), hNeReg (by simp [extSharedTail])]
                exact inv.head_le_st c r d
              st_le_tail := fun c r d => by
                rw [hPutEq, hNeReg (by simp [extSharedTail]), hNeReg (by simp [extChannelTail])]
                exact inv.st_le_tail c r d
              tail_le_cnt := fun c r d => by rw [hPutEq, hNeReg (by simp [extChannelTail])]; exact inv.tail_le_cnt c r d
              sender := fun c r d =>
                extSenderPCInv_frame (inv.sender c r d)
                  (by simp [Function.update_of_ne (extSenderAgent_ne_red c.val r.val d.val c0.val s0.val w0.val)])
                  (by rw [hPutEq, hNeReg (by simp [extChannelTail])])
                  (by rw [hPutEq, hNeReg (by simp [extChannelHead])])
                  (fun _ _ => by rw [hPutEq, hNeReg (by simp [extChannelSlot])])
              coord := fun c r d =>
                extCoordPCInv_frame (inv.coord c r d)
                  (by simp [Function.update_of_ne (extCoordAgent_ne_red c.val r.val d.val c0.val s0.val w0.val)])
                  (by rw [hPutEq, hNeReg (by simp [extSharedTail])])
                  (by rw [hPutEq, hNeReg (by simp [extChannelHead])])
                  (by rw [hPutEq, hNeReg (by simp [extChannelTail])])
                  (fun w' tgt hTgtLt hLe => by
                    rw [hPutEq]
                    by_cases hEq : c = c0 ∧ r = s0 ∧ w' = w0 ∧ d.val = d0
                    · rcases hEq with ⟨rfl, rfl, rfl, hde⟩
                      have hFinD : d = ⟨d0, hG⟩ := Fin.ext hde
                      subst hFinD
                      simp only [pWH, DistState.cell_putCell, ParametricS4.readNatCell_nat]
                      exact Nat.le_of_lt hTgtLt
                    · have hne : extWarpHead c.val r.val w'.val d.val ≠ pWH := fun h => by
                        obtain ⟨hc, hr', hw', hd'⟩ := extWarpHead_inj h; exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hw', hd'⟩
                      rw [DistState.cell_putCell_ne s.mem hne]; exact hLe)
              red := fun c r w => ?_ }
          by_cases hEq : c = c0 ∧ r = s0 ∧ w = w0
          · obtain ⟨hcEq, hrEq, hwEq⟩ := hEq; subst c; subst r; subst w
            refine ⟨some (.retireWH (d0 + 1)), Or.inl (by simp),
              fun t' h hLo hHi hMod hLt => by rw [hPutEq, hNeReg (by simp [extRecvOut])]; exact hOutDone t' h hLo hHi hMod hLt,
              fun _ _ _ _ _ _ hNR => by simp [redNotReleasedTok] at hNR,
              hG, ?_, tL, hL1, hL2, hL3, hL4, ?_⟩
            · intro d' hlt
              rw [hPutEq]
              by_cases hde : d'.val = d0
              · have hFinD : d' = ⟨d0, hG⟩ := Fin.ext hde
                subst hFinD; simp [pWH, cntD]
              · have hne : extWarpHead c0.val s0.val w0.val d'.val ≠ pWH := fun h => by
                  obtain ⟨_, _, _, hd'⟩ := extWarpHead_inj h; exact hde hd'
                rw [DistState.cell_putCell_ne s.mem hne]; exact hPrevD d' (by omega)
            · intro d' hge
              rw [hPutEq]
              have hne : extWarpHead c0.val s0.val w0.val d'.val ≠ pWH := fun h => by
                obtain ⟨_, _, _, hd'⟩ := extWarpHead_inj h; omega
              rw [DistState.cell_putCell_ne s.mem hne]; exact hL5 d' (by omega)
          · have hne : extRedAgent c.val r.val w.val ≠ extRedAgent c0.val s0.val w0.val := fun he => by
              obtain ⟨hc, hr', hw'⟩ := extRedAgent_inj he; exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hw'⟩
            refine extRedPCInv_frame (inv.red c r w) (Function.update_of_ne hne _ _)
              (fun _ _ _ _ _ => by rw [hPutEq, hNeReg (by simp [extRecvOut])])
              (fun d' => by
                rw [hPutEq]
                apply DistState.cell_putCell_ne s.mem
                intro h; obtain ⟨hc, hr', hw', _⟩ := extWarpHead_inj h
                exact hEq ⟨Fin.ext hc, Fin.ext hr', Fin.ext hw'⟩)
              (fun _ => by rw [hPutEq, hNeReg (by simp [extSharedTail])])
              (fun _ _ _ _ _ _ _ h _ => by rw [hPutEq, hNeReg (by simp [extChannelHead])]; exact h)

/-- Step preservation of `ExtExecInv`. -/
private theorem extExecInv_step {E : ExtendedCombineParams}
    {back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)} {hr cp : Bool}
    {σ₀ : DistState} {s s' : Config ExtCombinePC} {ch : Choice}
    (hRL : ExtRowLayoutS4 E back σ₀)
    (inv : ExtExecInv E back hr cp σ₀ s)
    (hst : step (ExtLW E hr cp) s ch s') :
    ExtExecInv E back hr cp σ₀ s' := by
  cases hst with
  | @segment a pc seg mem atPC hseg _ _ hmem =>
    have hmemEq : mem = s.mem := by
      rw [hseg] at hmem
      simp only [ExtLW, extendedCombineS4LaunchWith, extendedCombineProgram, Protocol.idleSegment] at hmem
      cases hmem; rfl
    exact extExecInv_step_segment inv atPC hseg hmemEq rfl
  | @fire a em t k final vals atPC owned fg =>
    have hstartSome : (extendedCombineStart E a).isSome := by
      by_contra hn
      have hnone : extendedCombineStart E a = none := by cases hs : extendedCombineStart E a <;> simp_all
      rw [inv.other_none a hnone] at atPC; cases atPC
    have htNil : t = [] := by
      -- Every waiting cursor in `ExtExecInv` has `t = []`
      rcases ext_start_isSome_cases E hstartSome with ⟨c0, s0, d0, rfl⟩ | ⟨c0, s0, d0, rfl⟩ | ⟨c0, s0, w0, rfl⟩
      · rcases inv.sender c0 s0 d0 with ⟨oP, hpc, _, _⟩
        cases oP with
        | none => rw [atPC] at hpc; cases hpc
        | some ph =>
          rcases hpc with hR | ⟨hW, hG⟩
          · rw [atPC] at hR; cases hR
          · rw [atPC] at hW; unfold extSenderNext at hW
            cases ph with
            | waitRoom b => simp [senderWaitingGuard] at hG; simp [hG, Next.cursor] at hW; exact hW.2.1
            | loadSrc _ _ _ | storeSlot _ _ _ _ | pubTail _ => simp [Next.cursor] at hW; exact hW.2.1
      · rcases inv.coord c0 s0 d0 with ⟨oP, hpc, _⟩
        cases oP with
        | none => rw [atPC] at hpc; cases hpc
        | some ph =>
          rcases hpc with hR | ⟨hW, hG⟩
          · rw [atPC] at hR; cases hR
          · rw [atPC] at hW; unfold extCoordNext at hW
            cases ph with
            | waitTail b => simp [coordWaitingGuard] at hG; simp [hG, Next.cursor] at hW; exact hW.2.1
            | pubShared _ | waitWarpHead _ _ | pubHead _ => simp [Next.cursor] at hW; exact hW.2.1
      · rcases inv.red c0 s0 w0 with ⟨oP, hpc, _, _, _⟩
        cases oP with
        | none => rw [atPC] at hpc; cases hpc
        | some ph =>
          rcases hpc with hR | ⟨hW, hG⟩
          · rw [atPC] at hR; cases hR
          · rw [atPC] at hW; unfold extRedNext at hW
            cases ph with
            | loadSH t' d' _ _ => simp [redWaitingGuard] at hG; simp [hG.1, hG.2, Next.cursor] at hW; exact hW.2.1
            | retireWH d' => simp [redWaitingGuard] at hG; simp [hG, Next.cursor] at hW; exact hW.2.1
            | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ _ | storeOut _ _ _ _ | storeWH _ _ _ =>
              simp [Next.cursor] at hW; exact hW.2.1
    subst htNil
    rcases ext_start_isSome_cases E hstartSome with ⟨c0, s0, d0, rfl⟩ | ⟨c0, s0, d0, rfl⟩ | ⟨c0, s0, w0, rfl⟩
    · exact extExecInv_fire_sender hRL inv atPC fg
    · exact extExecInv_fire_coord inv atPC fg
    · exact extExecInv_fire_red inv atPC fg
  | @deliver pre post o _ _ hEq =>
    rw [inv.pending_nil] at hEq; cases pre <;> cases hEq

private theorem extExecInv_run {E : ExtendedCombineParams}
    {back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)} {hr cp : Bool}
    {σ₀ : DistState} {sched : Schedule} {f : Config ExtCombinePC}
    (hAN : ExtAfterNotifyS4 E σ₀) (hRL : ExtRowLayoutS4 E back σ₀) (hST : ExtStartS4 E σ₀)
    (hrun : Run (ExtLW E hr cp) ((ExtLW E hr cp).initial σ₀) sched f) :
    ExtExecInv E back hr cp σ₀ f := by
  have hGo : ∀ {u w : Config ExtCombinePC} {sc : Schedule},
      ExtExecInv E back hr cp σ₀ u → Run (ExtLW E hr cp) u sc w → ExtExecInv E back hr cp σ₀ w := by
    intro u w sc hu hr'
    induction hr' with
    | nil => exact hu
    | cons hst _ ih => exact ih (extExecInv_step hRL hu hst)
  exact hGo (extExecInv_initial E back hr cp σ₀ hAN hST) hrun

/-- Every reachable configuration of `ExtLW E hr cp` is fault-free (`¬ Fault`). -/
private theorem extExecInv_noFault {E : ExtendedCombineParams}
    {back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)} {hr cp : Bool}
    {σ₀ : DistState} {cfg : Config ExtCombinePC}
    (inv : ExtExecInv E back hr cp σ₀ cfg) :
    ¬ Fault (ExtLW E hr cp) cfg := by
  have hnf := no_inFlight_of_no_init inv.no_init
  have hpend := inv.pending_nil
  rintro (⟨a, cur, atPC, hno, hbad⟩ | ⟨o, ho, _⟩)
  · cases cur with
    | ready pc =>
      apply hno
      refine ⟨_, step.segment atPC rfl rfl (fun p hp => by
        simp [ExtLW, extendedCombineS4LaunchWith, extendedCombineProgram, Protocol.idleSegment] at hp) rfl⟩
    | waiting h t kcont =>
      have hstartSome : (extendedCombineStart E a).isSome := by
        by_contra hn
        have hnone : extendedCombineStart E a = none := by cases hs : extendedCombineStart E a <;> simp_all
        rw [inv.other_none a hnone] at atPC; cases atPC
      have fireOrBlockWait : ∀ (p : Addr) (target : Nat) (m : Mode) (v0 : Nat),
          h = ⟨a, .wait (.word p) .ge target m, .noValue⟩ → t = [] →
          AccessibleAt (fun _ => true) a p → cfg.mem.cell p = .of .nat v0 → False := by
        intro p target m v0 hh ht hacc hcell
        subst hh; subst ht
        have hevAcc : (Event.wait (.word p) .ge target m).AccessibleBy (fun _ => true) a := by
          intro kd q mo hm; simp [Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact hacc
        by_cases hge : target ≤ v0
        · apply hno
          refine ⟨_, step.fire atPC (fun x hx => by simp at hx; subst hx; exact ext_agent_within_refl a)
            (.cons hevAcc (fun _ q _ _ => hnf q) (by simp [PendingFence, hpend])
              (Fire.wait a (.word p) .ge target m v0 (by simp [Machine.count?, hcell]) hge) (.nil _))⟩
        · apply hbad
          refine ⟨fun x hx => by simp at hx; subst hx; exact ext_agent_within_refl a,
            [], _, [], cfg.toMachine, [], rfl, .nil _, hevAcc, fun _ q _ _ => hnf q,
            Or.inr ⟨.word p, .ge, target, m, v0, rfl, rfl, by simp [Machine.count?, hcell], hge⟩⟩
      have fireLoad : ∀ (p : Addr) (m : Mode),
          h = ⟨a, .access .load p m, .noValue⟩ → t = [] →
          AccessibleAt (fun _ => true) a p → False := by
        intro p m hh ht hacc
        subst hh; subst ht
        have hevAcc : (Event.access .load p m).AccessibleBy (fun _ => true) a := by
          intro kd q mo hm; simp [Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact hacc
        apply hno
        exact ⟨_, step.fire atPC (fun x hx => by simp at hx; subst hx; exact ext_agent_within_refl a)
          (.cons hevAcc (fun _ q _ _ => hnf q) (by simp [PendingFence, hpend])
            (Fire.load a p m) (.nil _))⟩
      have fireStore : ∀ (p : Addr) (m : Mode) (v : MemCell),
          h = ⟨a, .access .store p m, .store v⟩ → t = [] →
          AccessibleAt (fun _ => true) a p → False := by
        intro p m v hh ht hacc
        subst hh; subst ht
        have hevAcc : (Event.access .store p m).AccessibleBy (fun _ => true) a := by
          intro kd q mo hm; simp [Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact hacc
        apply hno
        exact ⟨_, step.fire atPC (fun x hx => by simp at hx; subst hx; exact ext_agent_within_refl a)
          (.cons hevAcc (fun _ q _ _ => hnf q) (by simp [PendingFence, hpend])
            (Fire.store a p m v) (.nil _))⟩
      rcases ext_start_isSome_cases E hstartSome with ⟨c0, s0, d0, rfl⟩ | ⟨c0, s0, d0, rfl⟩ | ⟨c0, s0, w0, rfl⟩
      · rcases inv.sender c0 s0 d0 with ⟨oP, hpc, _, _⟩
        cases oP with
        | none => rw [atPC] at hpc; cases hpc
        | some ph =>
          rcases hpc with hR | ⟨hW, hG⟩
          · rw [atPC] at hR; cases hR
          · rw [atPC] at hW; unfold extSenderNext at hW
            cases ph with
            | waitRoom b =>
              simp only [senderWaitingGuard] at hG
              simp only [hG, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              obtain ⟨rfl, rfl, _⟩ := hW
              obtain ⟨v0, hv0⟩ := inv.mem_head c0 s0 d0
              exact fireOrBlockWait _ _ _ v0 rfl rfl (accessible_global_symm _ _ _ _) hv0
            | loadSrc _ _ _ =>
              simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              obtain ⟨rfl, rfl, _⟩ := hW
              exact fireLoad _ _ rfl rfl (accessible_global_symm _ _ _ _)
            | storeSlot _ _ _ _ | pubTail _ =>
              simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              obtain ⟨rfl, rfl, _⟩ := hW
              exact fireStore _ _ _ rfl rfl (accessible_global_symm _ _ _ _)
      · rcases inv.coord c0 s0 d0 with ⟨oP, hpc, hBody⟩
        cases oP with
        | none => rw [atPC] at hpc; cases hpc
        | some ph =>
          rcases hpc with hR | ⟨hW, hG⟩
          · rw [atPC] at hR; cases hR
          · rw [atPC] at hW; unfold extCoordNext at hW
            cases ph with
            | waitTail b =>
              simp only [coordWaitingGuard] at hG
              simp only [hG, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              obtain ⟨rfl, rfl, _⟩ := hW
              obtain ⟨v0, hv0⟩ := inv.mem_tail c0 s0 d0
              exact fireOrBlockWait _ _ _ v0 rfl rfl (accessible_global_symm _ _ _ _) hv0
            | pubShared _ =>
              simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              obtain ⟨rfl, rfl, _⟩ := hW
              exact fireStore _ _ _ rfl rfl (accessible_shared_same_cta rfl _ _)
            | waitWarpHead _ w1 =>
              simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              obtain ⟨rfl, rfl, _⟩ := hW
              obtain ⟨_, _, hw1, _⟩ := hBody
              obtain ⟨v0, hv0⟩ := inv.mem_wh c0 s0 ⟨w1, hw1⟩ d0
              exact fireOrBlockWait _ _ _ v0 rfl rfl (accessible_shared_same_cta rfl _ _) hv0
            | pubHead _ =>
              simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              obtain ⟨rfl, rfl, _⟩ := hW
              exact fireStore _ _ _ rfl rfl (accessible_global_symm _ _ _ _)
      · rcases inv.red c0 s0 w0 with ⟨oP, hpc, _, _, hBody⟩
        cases oP with
        | none => rw [atPC] at hpc; cases hpc
        | some ph =>
          rcases hpc with hR | ⟨hW, hG⟩
          · rw [atPC] at hR; cases hR
          · rw [atPC] at hW; unfold extRedNext at hW
            cases ph with
            | loadSH _ _ _ _ =>
              simp only [redWaitingGuard] at hG
              simp only [hG.1, hG.2, and_self, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              obtain ⟨rfl, rfl, _⟩ := hW
              exact fireLoad _ _ rfl rfl (accessible_global_symm _ _ _ _)
            | waitST _ d1 _ _ _ =>
              simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              obtain ⟨rfl, rfl, _⟩ := hW
              obtain ⟨_, _, _, hd1, _⟩ := hBody
              obtain ⟨v0, hv0⟩ := inv.mem_st c0 s0 ⟨d1, hd1⟩
              exact fireOrBlockWait _ _ _ v0 rfl rfl (accessible_shared_same_cta rfl _ _) hv0
            | loadSlot _ _ _ _ _ _ =>
              simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              obtain ⟨rfl, rfl, _⟩ := hW
              exact fireLoad _ _ rfl rfl (accessible_global_symm _ _ _ _)
            | storeOut _ _ _ _ =>
              simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              obtain ⟨rfl, rfl, _⟩ := hW
              exact fireStore _ _ _ rfl rfl (accessible_global_symm _ _ _ _)
            | storeWH _ _ _ =>
              simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              obtain ⟨rfl, rfl, _⟩ := hW
              exact fireStore _ _ _ rfl rfl (accessible_shared_same_cta rfl _ _)
            | retireWH _ =>
              simp only [redWaitingGuard] at hG
              simp only [hG, ↓reduceDIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              obtain ⟨rfl, rfl, _⟩ := hW
              exact fireStore _ _ _ rfl rfl (accessible_shared_same_cta rfl _ _)
  · rw [hpend] at ho; cases ho

/-- Fault-freedom (`¬ Fault`) for `extendedCombineS4Launch`. -/
theorem extendedCombineS4_noFault (E : ExtendedCombineParams)
    (back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)) (σ₀ : DistState)
    (hAN : ExtAfterNotifyS4 E σ₀) (hRL : ExtRowLayoutS4 E back σ₀) (hST : ExtStartS4 E σ₀) :
    ∀ sched f, Run (extendedCombineS4Launch E) ((extendedCombineS4Launch E).initial σ₀) sched f →
      ¬ Fault (extendedCombineS4Launch E) f :=
  fun _ _ hrun => extExecInv_noFault (extExecInv_run hAN hRL hST hrun)

/-- Complete-state functional postcondition: every completed run of `extendedCombineS4Launch E`
holds the exact `moeCombine` sum across every `(s, t, h)` and drains every channel `(c, s, d)`. -/
theorem extendedCombineS4_complete_post (E : ExtendedCombineParams)
    (back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)) (σ₀ : DistState)
    (hAN : ExtAfterNotifyS4 E σ₀) (hRL : ExtRowLayoutS4 E back σ₀) (hST : ExtStartS4 E σ₀)
    {sched : Schedule} {f : Config ExtCombinePC}
    (hrun : Run (extendedCombineS4Launch E) ((extendedCombineS4Launch E).initial σ₀) sched f)
    (hfin : Complete f) :
    (∀ order : Fin E.n → Fin E.T → ReduceOrder (Fin E.n),
      (∀ s t, (order s t).CoversOn (E.R.dest s t)) →
      ∀ (s : Fin E.n) (t : Fin E.T) (h : Fin E.hidden),
        combineOfExtS4State E f.mem s (t, h) = moeCombine order back s (t, h)) ∧
    ∀ (c : Fin E.numChannels) (s d : Fin E.n),
      readNatCell (f.mem.cell (extChannelTail c.val s.val d.val)) = E.chCount c s d := by
  have inv := extExecInv_run hAN hRL hST hrun
  constructor
  · intro order hcov s t h
    let c := E.tokenChannel t
    obtain ⟨hLo, hHi⟩ := E.token_mem_own_channel t
    let w := E.tokenWarp c t.val
    rcases inv.red c s w with ⟨oP, hpc, hOutDone, _, _⟩
    have hNone : f.pc (extRedAgent c.val s.val w.val) = none := hfin.1 _
    have hoNone : oP = none := by
      cases oP with
      | none => rfl
      | some ph =>
        rcases hpc with hR | ⟨hW, hG⟩
        · rw [hNone] at hR; cases hR
        · rw [hNone] at hW; unfold extRedNext at hW
          cases ph with
          | loadSH _ _ _ _ => simp [redWaitingGuard] at hG; simp [hG.1, hG.2, Next.cursor] at hW
          | retireWH _ => simp [redWaitingGuard] at hG; simp [hG, Next.cursor] at hW
          | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ _ | storeOut _ _ _ _ | storeWH _ _ _ => simp [Next.cursor] at hW
    subst hoNone
    have hCell := hOutDone t h hLo hHi rfl hHi
    unfold combineOfExtS4State
    rw [hCell]
    dsimp [readRealCellOpt]
    exact (ReduceOrder.eval_eq_sum_of_coversOn (fun d' => back s d' (t, h)) (hcov s t)).symm
  · intro c s d
    rcases inv.sender c s d with ⟨oP, hpc, _, hBody⟩
    have hNone : f.pc (extSenderAgent c.val s.val d.val) = none := hfin.1 _
    have hoNone : oP = none := by
      cases oP with
      | none => rfl
      | some ph =>
        rcases hpc with hR | ⟨hW, hG⟩
        · rw [hNone] at hR; cases hR
        · rw [hNone] at hW; unfold extSenderNext at hW
          cases ph with
          | waitRoom _ => simp [senderWaitingGuard] at hG; simp [hG, Next.cursor] at hW
          | loadSrc _ _ _ | storeSlot _ _ _ _ | pubTail _ => simp [Next.cursor] at hW
    subst hoNone
    exact hBody



/-! ## Section 6: Parametric Satisfiability and Liveness (`CanCompleteFromEveryPrefix`) -/

/-- Parametric non-vacuity: for EVERY symbolic tuple `(n, T, cap, numChannels, hidden, chunk,
numRedWarps)` satisfying the capacity bound `chunk + (numRedWarps - 1) ≤ cap` and sentinel bound
`T ≤ k27Sentinel`, every routing `R : MoERouting n T`, and every payload `back`, there exist
per-channel row offsets `off` and an initial S4 state `σ₀ : DistState` satisfying
`ExtAfterNotifyS4`, `ExtRowLayoutS4`, and `ExtStartS4`. -/
theorem extPremises_satisfiable (n T cap numChannels hidden chunk numRedWarps : Nat)
    (hChannels : 0 < numChannels) (hHidden : 0 < hidden) (hChunk : 0 < chunk)
    (hRedWarps : 0 < numRedWarps) (hCap : chunk + (numRedWarps - 1) ≤ cap)
    (hSentinel : T ≤ k27Sentinel) (R : MoERouting n T)
    (back : Fin n → RankTensor n (Fin T × Fin hidden)) :
    ∃ (off : Fin numChannels → Fin n → Fin n → Nat) (σ₀ : DistState),
      let E : ExtendedCombineParams :=
        { n, T, cap, numChannels, hidden, chunk, numRedWarps,
          hChannels, hHidden, hChunk, hRedWarps, hCap, hSentinel, R, off }
      ExtAfterNotifyS4 E σ₀ ∧ ExtRowLayoutS4 E back σ₀ ∧ ExtStartS4 E σ₀ := by
  let off : Fin numChannels → Fin n → Fin n → Nat := fun c s _ => (c.val * n + s.val) * T
  let E : ExtendedCombineParams :=
    { n, T, cap, numChannels, hidden, chunk, numRedWarps,
      hChannels, hHidden, hChunk, hRedWarps, hCap, hSentinel, R, off }
  let ctx0 : AgentContext := {
    regs := (default : VeriTile.Triton.BlockState).regs
    undef := fun _ _ => 0
    numPids := fun _ => 1 }
  let σ₀ : DistState := {
    numRanks := n
    cell := fun p =>
      if p.region = "x" then
        match p.space with
        | .global d =>
          if hd : d < n then
            let row := p.offset / hidden
            let h0 := p.offset % hidden
            if hh : h0 < hidden then
              if hT : 0 < T then
                let cs := row / T
                let k := row % T
                let c0 := cs / n
                let s0 := cs % n
                if hc : c0 < numChannels then
                  if hs : s0 < n then
                    if hex : ∃ t : Fin T, E.chTokenStart ⟨c0, hc⟩ ≤ t.val ∧
                        t.val < E.chTokenEnd ⟨c0, hc⟩ ∧ ⟨d, hd⟩ ∈ R.dest ⟨s0, hs⟩ t ∧
                        E.chPos ⟨c0, hc⟩ ⟨s0, hs⟩ ⟨d, hd⟩ t.val = k then
                      MemCell.real (back ⟨s0, hs⟩ ⟨d, hd⟩ (Classical.choose hex, ⟨h0, hh⟩))
                    else .of .nat 0
                  else .of .nat 0
                else .of .nat 0
              else .of .nat 0
            else .of .nat 0
          else .of .nat 0
        | _ => .of .nat 0
      else if p.region = "send_head" then
        match p.space with
        | .global s =>
          if hs : s < n then
            if hn : 0 < n then
              let t0 := p.offset / n
              let d0 := p.offset % n
              if ht : t0 < T then
                if hd : d0 < n then
                  .of .int (E.chSendHead (E.tokenChannel ⟨t0, ht⟩) ⟨s, hs⟩ ⟨t0, ht⟩ ⟨d0, hd⟩)
                else .of .nat 0
              else .of .nat 0
            else .of .nat 0
          else .of .nat 0
        | _ => .of .nat 0
      else .of .nat 0
    context := fun _ => ctx0 }
  refine ⟨off, σ₀, ?_, ?_, ?_⟩
  · refine ⟨fun c s d => by simp [σ₀, extChannelHead],
            fun c s d => by simp [σ₀, extChannelTail],
            fun c s t d hLo hHi => ?_⟩
    have hn : 0 < n := Nat.lt_of_le_of_lt (Nat.zero_le _) s.isLt
    have hdiv : (t.val * n + d.val) / n = t.val := by
      rw [Nat.mul_comm, Nat.mul_add_div hn, Nat.div_eq_of_lt d.isLt, Nat.add_zero]
    have hmod : (t.val * n + d.val) % n = d.val := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt d.isLt]
    have hChEq : E.tokenChannel t = c := (E.token_channel_unique t c hLo hHi).symm
    have hNeX : (extSendHeadAddr n s.val t.val d.val).region ≠ "x" := by simp [extSendHeadAddr]
    have hEqSH : (extSendHeadAddr n s.val t.val d.val).region = "send_head" := rfl
    change σ₀.cell (extSendHeadAddr n s.val t.val d.val) = .of .int (E.chSendHead c s t d)
    dsimp only [σ₀]
    rw [if_neg hNeX, if_pos hEqSH]
    simp only [extSendHeadAddr, s.isLt, hn, ↓reduceDIte, hdiv, hmod, t.isLt, d.isLt]
    simp only [Fin.eta, hChEq]
  · intro c s d t h hLo hHi hd
    have hT : 0 < T := Nat.lt_of_le_of_lt (Nat.zero_le _) t.isLt
    have hn : 0 < n := Nat.lt_of_le_of_lt (Nat.zero_le _) s.isLt
    have hPosLt : E.chPos c s d t.val < T := by
      have h1 : E.chPos c s d (t.val + 1) = E.chPos c s d t.val + 1 := by
        have hSucc := E.chPos_succ c s d t hLo hHi
        have hd' : d ∈ E.R.dest s t := hd
        simp only [hd', ↓reduceIte] at hSucc
        exact hSucc
      have h2 := E.chPos_le_chCount c s d (t.val + 1)
      have h3 : E.chCount c s d ≤ T := E.chCount_le_T c s d
      omega
    have hRowDiv : ((E.off c s d + E.chPos c s d t.val) * hidden + h.val) / hidden =
        E.off c s d + E.chPos c s d t.val := by
      rw [Nat.mul_comm, Nat.mul_add_div hHidden, Nat.div_eq_of_lt h.isLt, Nat.add_zero]
    have hRowMod : ((E.off c s d + E.chPos c s d t.val) * hidden + h.val) % hidden = h.val := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt h.isLt]
    have hCsDiv : (E.off c s d + E.chPos c s d t.val) / T = c.val * n + s.val := by
      dsimp only [E, off]
      rw [Nat.mul_comm, Nat.mul_add_div hT, Nat.div_eq_of_lt hPosLt, Nat.add_zero]
    have hCsMod : (E.off c s d + E.chPos c s d t.val) % T = E.chPos c s d t.val := by
      dsimp only [E, off]
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hPosLt]
    have hCDiv : (c.val * n + s.val) / n = c.val := by
      rw [Nat.mul_comm, Nat.mul_add_div hn, Nat.div_eq_of_lt s.isLt, Nat.add_zero]
    have hCMod : (c.val * n + s.val) % n = s.val := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt s.isLt]
    have hex : ∃ t' : Fin T, E.chTokenStart c ≤ t'.val ∧ t'.val < E.chTokenEnd c ∧
        d ∈ R.dest s t' ∧ E.chPos c s d t'.val = E.chPos c s d t.val :=
      ⟨t, hLo, hHi, hd, rfl⟩
    have hRegX : (extXAddr hidden d.val (E.off c s d + E.chPos c s d t.val) h.val).region = "x" := rfl
    change σ₀.cell (extXAddr hidden d.val (E.off c s d + E.chPos c s d t.val) h.val) = MemCell.real (back s d (t, h))
    dsimp only [σ₀]
    rw [if_pos hRegX]
    simp only [extXAddr, d.isLt, ↓reduceDIte, hRowDiv, hRowMod, h.isLt,
      hT, hCsDiv, hCsMod, hCDiv, hCMod, c.isLt, s.isLt]
    rw [dif_pos hex]
    have hspec := Classical.choose_spec hex
    have htEq : Classical.choose hex = t :=
      E.chPos_injective c s d hspec.1 hspec.2.1 hspec.2.2.1 hLo hHi hd hspec.2.2.2
    rw [htEq]
  · exact ⟨fun c s d => by simp [σ₀, extSharedTail], fun c s d w => by simp [σ₀, extWarpHead]⟩

/-! ### Phase-Table Termination Measure and Deadlock-Free Progress -/

private def senderPhaseValid (E : ExtendedCombineParams) (c : Fin E.numChannels)
    (s d : Fin E.n) : Option ExtSenderPhase → Prop
  | none => True
  | some (.waitRoom _) => True
  | some (.loadSrc b k h0) => b * E.chunk ≤ k ∧ k < E.chChunkEnd c s d b ∧ h0 < E.hidden
  | some (.storeSlot b k h0 _) => b * E.chunk ≤ k ∧ k < E.chChunkEnd c s d b ∧ h0 < E.hidden
  | some (.pubTail b) => b * E.chunk < E.chCount c s d

private def coordPhaseValid (E : ExtendedCombineParams) (c : Fin E.numChannels)
    (s d : Fin E.n) : Option ExtCoordPhase → Prop
  | none => True
  | some (.waitTail _) => True
  | some (.pubShared b) => b * E.chunk < E.chCount c s d
  | some (.waitWarpHead b w0) => b * E.chunk < E.chCount c s d ∧ E.chChunkEnd c s d b < E.chCount c s d ∧ w0 < E.numRedWarps
  | some (.pubHead b) => b * E.chunk < E.chCount c s d ∧ E.chChunkEnd c s d b < E.chCount c s d

private def redPhaseValid (E : ExtendedCombineParams) (c : Fin E.numChannels) :
    Option ExtRedPhase → Prop
  | none => True
  | some (.loadSH t d _ _) => t < E.chTokenEnd c ∧ d < E.n
  | some (.waitST t d _ _ _) => t < E.chTokenEnd c ∧ d < E.n
  | some (.loadSlot t d h0 _ _ _) => t < E.chTokenEnd c ∧ d < E.n ∧ h0 < E.hidden
  | some (.storeOut t h0 _ _) => t < E.chTokenEnd c ∧ h0 < E.hidden
  | some (.storeWH t d0 _) => t < E.chTokenEnd c ∧ d0 < E.n
  | some (.retireWH d0) => d0 ≤ E.n

private def senderPhaseRem (E : ExtendedCombineParams) (c : Fin E.numChannels)
    (s d : Fin E.n) : Option ExtSenderPhase → Nat
  | none => 0
  | some (.waitRoom b) => (E.chCount c s d - b * E.chunk) * (2 * E.hidden + 3)
  | some (.loadSrc b k h0) =>
      (E.chCount c s d - E.chChunkEnd c s d b) * (2 * E.hidden + 3) + 1 +
        (E.chChunkEnd c s d b - k - 1) * (2 * E.hidden) + 2 * (E.hidden - h0)
  | some (.storeSlot b k h0 _) =>
      (E.chCount c s d - E.chChunkEnd c s d b) * (2 * E.hidden + 3) + 1 +
        (E.chChunkEnd c s d b - k - 1) * (2 * E.hidden) + (2 * (E.hidden - h0) - 1)
  | some (.pubTail b) =>
      (E.chCount c s d - E.chChunkEnd c s d b) * (2 * E.hidden + 3) + 1

private def coordPhaseRem (E : ExtendedCombineParams) (c : Fin E.numChannels)
    (s d : Fin E.n) : Option ExtCoordPhase → Nat
  | none => 0
  | some (.waitTail b) => (E.chCount c s d - b * E.chunk) * (E.numRedWarps + 3)
  | some (.pubShared b) => (E.chCount c s d - E.chChunkEnd c s d b) * (E.numRedWarps + 3) + E.numRedWarps + 2
  | some (.waitWarpHead b w0) =>
      (E.chCount c s d - E.chChunkEnd c s d b) * (E.numRedWarps + 3) + 1 + (E.numRedWarps - w0)
  | some (.pubHead b) => (E.chCount c s d - E.chChunkEnd c s d b) * (E.numRedWarps + 3) + 1

private def redTokenStride (E : ExtendedCombineParams) : Nat :=
  E.n * (E.hidden + 2) + E.hidden + E.n + 1

private def redPhaseRem (E : ExtendedCombineParams) (c : Fin E.numChannels) :
    Option ExtRedPhase → Nat
  | none => 0
  | some (.retireWH d0) => E.n - d0
  | some (.loadSH t d _ _) =>
      E.n + (E.chTokenEnd c - t - 1) * redTokenStride E +
        (E.n - d) * (E.hidden + 2) + E.hidden + E.n
  | some (.waitST t d _ _ _) =>
      E.n + (E.chTokenEnd c - t - 1) * redTokenStride E +
        ((E.n - d) * (E.hidden + 2) - 1) + E.hidden + E.n
  | some (.loadSlot t d h0 _ _ _) =>
      E.n + (E.chTokenEnd c - t - 1) * redTokenStride E +
        (E.n - d - 1) * (E.hidden + 2) + (E.hidden - h0) + E.hidden + E.n
  | some (.storeOut t h0 _ _) =>
      E.n + (E.chTokenEnd c - t - 1) * redTokenStride E + (E.hidden - h0) + E.n
  | some (.storeWH t d0 _) =>
      E.n + (E.chTokenEnd c - t - 1) * redTokenStride E + (E.n - d0)

private def cursorRem (rem : Nat) (isReady : Bool) : Nat :=
  2 * rem + if isReady then 1 else 0

private structure ExtPhaseTable (E : ExtendedCombineParams) where
  sPh : Fin E.numChannels × Fin E.n × Fin E.n → Option ExtSenderPhase × Bool
  cPh : Fin E.numChannels × Fin E.n × Fin E.n → Option ExtCoordPhase × Bool
  rPh : Fin E.numChannels × Fin E.n × Fin E.numRedWarps → Option ExtRedPhase × Bool

private def extPhaseMeasure (E : ExtendedCombineParams) (pt : ExtPhaseTable E) : Nat :=
  (∑ x : Fin E.numChannels × Fin E.n × Fin E.n,
    cursorRem (senderPhaseRem E x.1 x.2.1 x.2.2 (pt.sPh x).1) (pt.sPh x).2) +
  (∑ x : Fin E.numChannels × Fin E.n × Fin E.n,
    cursorRem (coordPhaseRem E x.1 x.2.1 x.2.2 (pt.cPh x).1) (pt.cPh x).2) +
  (∑ x : Fin E.numChannels × Fin E.n × Fin E.numRedWarps,
    cursorRem (redPhaseRem E x.1 (pt.rPh x).1) (pt.rPh x).2)

private def ExtMatchesPT {E : ExtendedCombineParams} {hr cp : Bool}
    (cfg : Config ExtCombinePC) (pt : ExtPhaseTable E) : Prop :=
  (∀ c s d, senderPhaseValid E c s d (pt.sPh (c, s, d)).1 ∧
    match pt.sPh (c, s, d) with
    | (none, b) => cfg.pc (extSenderAgent c.val s.val d.val) = none ∧ b = false
    | (some ph, true) => cfg.pc (extSenderAgent c.val s.val d.val) = some (.ready (.sender ph))
    | (some ph, false) =>
        cfg.pc (extSenderAgent c.val s.val d.val) = (extSenderNext E c s d ph).cursor ∧
        senderWaitingGuard E c s d ph) ∧
  (∀ c s d, coordPhaseValid E c s d (pt.cPh (c, s, d)).1 ∧
    match pt.cPh (c, s, d) with
    | (none, b) => cfg.pc (extCoordAgent c.val s.val d.val) = none ∧ b = false
    | (some ph, true) => cfg.pc (extCoordAgent c.val s.val d.val) = some (.ready (.coord ph))
    | (some ph, false) =>
        cfg.pc (extCoordAgent c.val s.val d.val) = (extCoordNext E hr cp c s d ph).cursor ∧
        coordWaitingGuard E c s d ph) ∧
  (∀ c s w, redPhaseValid E c (pt.rPh (c, s, w)).1 ∧
    match pt.rPh (c, s, w) with
    | (none, b) => cfg.pc (extRedAgent c.val s.val w.val) = none ∧ b = false
    | (some ph, true) => cfg.pc (extRedAgent c.val s.val w.val) = some (.ready (.red ph))
    | (some ph, false) =>
        cfg.pc (extRedAgent c.val s.val w.val) = (extRedNext E cp c s w ph).cursor ∧
        redWaitingGuard E c ph)

private theorem extMatchesPT_of_inv {E : ExtendedCombineParams}
    {back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)} {hr cp : Bool}
    {σ₀ : DistState} {cfg : Config ExtCombinePC}
    (inv : ExtExecInv E back hr cp σ₀ cfg) :
    ∃ pt : ExtPhaseTable E, ExtMatchesPT (hr := hr) (cp := cp) cfg pt := by
  classical
  have hS : ∀ x : Fin E.numChannels × Fin E.n × Fin E.n,
      ∃ p : Option ExtSenderPhase × Bool, senderPhaseValid E x.1 x.2.1 x.2.2 p.1 ∧
      match p with
      | (none, b) => cfg.pc (extSenderAgent x.1.val x.2.1.val x.2.2.val) = none ∧ b = false
      | (some ph, true) => cfg.pc (extSenderAgent x.1.val x.2.1.val x.2.2.val) = some (.ready (.sender ph))
      | (some ph, false) =>
          cfg.pc (extSenderAgent x.1.val x.2.1.val x.2.2.val) = (extSenderNext E x.1 x.2.1 x.2.2 ph).cursor ∧
          senderWaitingGuard E x.1 x.2.1 x.2.2 ph := by
    rintro ⟨c, s, d⟩
    rcases inv.sender c s d with ⟨oP, hpc, _, hBody⟩
    have hv : senderPhaseValid E c s d oP := by
      cases oP with
      | none => trivial
      | some ph => cases ph with
        | waitRoom _ => trivial
        | loadSrc _ _ _ => exact ⟨hBody.1, hBody.2.1, hBody.2.2.1⟩
        | storeSlot _ _ _ _ => exact ⟨hBody.1, hBody.2.1, hBody.2.2.1⟩
        | pubTail _ => exact hBody.1
    cases oP with
    | none => exact ⟨(none, false), hv, hpc, rfl⟩
    | some ph =>
      rcases hpc with hR | hW
      · exact ⟨(some ph, true), hv, hR⟩
      · exact ⟨(some ph, false), hv, hW⟩
  have hC : ∀ x : Fin E.numChannels × Fin E.n × Fin E.n,
      ∃ p : Option ExtCoordPhase × Bool, coordPhaseValid E x.1 x.2.1 x.2.2 p.1 ∧
      match p with
      | (none, b) => cfg.pc (extCoordAgent x.1.val x.2.1.val x.2.2.val) = none ∧ b = false
      | (some ph, true) => cfg.pc (extCoordAgent x.1.val x.2.1.val x.2.2.val) = some (.ready (.coord ph))
      | (some ph, false) =>
          cfg.pc (extCoordAgent x.1.val x.2.1.val x.2.2.val) = (extCoordNext E hr cp x.1 x.2.1 x.2.2 ph).cursor ∧
          coordWaitingGuard E x.1 x.2.1 x.2.2 ph := by
    rintro ⟨c, s, d⟩
    rcases inv.coord c s d with ⟨oP, hpc, hBody⟩
    have hv : coordPhaseValid E c s d oP := by
      cases oP with
      | none => trivial
      | some ph => cases ph with
        | waitTail _ => trivial
        | pubShared _ => exact hBody.1
        | waitWarpHead _ _ => exact ⟨hBody.1, hBody.2.1, hBody.2.2.1⟩
        | pubHead _ => exact ⟨hBody.1, hBody.2.1⟩
    cases oP with
    | none => exact ⟨(none, false), hv, hpc, rfl⟩
    | some ph =>
      rcases hpc with hR | hW
      · exact ⟨(some ph, true), hv, hR⟩
      · exact ⟨(some ph, false), hv, hW⟩
  have hR : ∀ x : Fin E.numChannels × Fin E.n × Fin E.numRedWarps,
      ∃ p : Option ExtRedPhase × Bool, redPhaseValid E x.1 p.1 ∧
      match p with
      | (none, b) => cfg.pc (extRedAgent x.1.val x.2.1.val x.2.2.val) = none ∧ b = false
      | (some ph, true) => cfg.pc (extRedAgent x.1.val x.2.1.val x.2.2.val) = some (.ready (.red ph))
      | (some ph, false) =>
          cfg.pc (extRedAgent x.1.val x.2.1.val x.2.2.val) = (extRedNext E cp x.1 x.2.1 x.2.2 ph).cursor ∧
          redWaitingGuard E x.1 ph := by
    rintro ⟨c, s, w⟩
    rcases inv.red c s w with ⟨oP, hpc, _, _, hBody⟩
    have hv : redPhaseValid E c oP := by
      cases oP with
      | none => trivial
      | some ph => cases ph with
        | loadSH _ _ _ _ => exact ⟨hBody.2.2.2.1, hBody.2.2.1⟩
        | waitST _ _ _ _ _ => exact ⟨hBody.2.2.1, hBody.2.2.2.1⟩
        | loadSlot _ _ _ _ _ _ => exact ⟨hBody.2.2.2.1, hBody.2.2.2.2.1, hBody.2.2.1⟩
        | storeOut _ _ _ _ => exact ⟨hBody.2.2.2.1, hBody.2.2.1⟩
        | storeWH _ _ _ => exact ⟨hBody.2.2.2.1, hBody.2.2.1⟩
        | retireWH _ => exact hBody.1
    cases oP with
    | none => exact ⟨(none, false), hv, hpc, rfl⟩
    | some ph =>
      rcases hpc with hR | hW
      · exact ⟨(some ph, true), hv, hR⟩
      · exact ⟨(some ph, false), hv, hW⟩
  exact ⟨{ sPh := fun x => Classical.choose (hS x)
           cPh := fun x => Classical.choose (hC x)
           rPh := fun x => Classical.choose (hR x) },
         fun c s d => Classical.choose_spec (hS (c, s, d)),
         fun c s d => Classical.choose_spec (hC (c, s, d)),
         fun c s w => Classical.choose_spec (hR (c, s, w))⟩

private theorem finset_sum_update_lt {α : Type} [Fintype α] [DecidableEq α]
    (f : α → Nat) (x₀ : α) (v : Nat) (hlt : v < f x₀) :
    (∑ x : α, Function.update f x₀ v x) < ∑ x : α, f x := by
  have hle : ∀ x ∈ (Finset.univ : Finset α), Function.update f x₀ v x ≤ f x := by
    intro x _
    by_cases hx : x = x₀
    · subst hx; simp only [Function.update_self]; exact Nat.le_of_lt hlt
    · simp only [Function.update_of_ne hx]; exact le_rfl
  exact Finset.sum_lt_sum hle ⟨x₀, Finset.mem_univ x₀, by simpa using hlt⟩

private theorem mk_segment_step {E : ExtendedCombineParams} {hr cp : Bool}
    {cfg : Config ExtCombinePC} {a : Agent} {pc : ExtCombinePC}
    (atPC : cfg.pc a = some (.ready pc)) :
    step (ExtLW E hr cp) cfg (.agent a)
      { mem := cfg.mem
        history := cfg.history ++ [.segment a ∅ ∅]
        pending := cfg.pending
        pc := Function.update cfg.pc a (((ExtLW E hr cp).program a).next pc cfg.mem).cursor } := by
  have hs := step.segment (l := ExtLW E hr cp) (s := cfg) (a := a) (pc := pc)
    (seg := Protocol.idleSegment a) (mem := cfg.mem) atPC rfl rfl
    (fun p hp => by simp [Protocol.idleSegment] at hp) rfl
  simpa [Protocol.idleSegment] using hs

private theorem mk_fire_load {E : ExtendedCombineParams} {hr cp : Bool}
    {back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)} {σ₀ : DistState}
    {cfg : Config ExtCombinePC} (inv : ExtExecInv E back hr cp σ₀ cfg)
    {a : Agent} {p : Addr} {m : Mode} {k : List (Option MemCell) → ExtCombinePC}
    (atPC : cfg.pc a = some (.waiting ⟨a, .access .load p m, .noValue⟩ [] k))
    (hacc : AccessibleAt (fun _ => true) a p) :
    step (ExtLW E hr cp) cfg (.agent a)
      { mem := cfg.mem
        history := cfg.history ++ [.issued a ⟨a, .access .load p m, .noValue⟩]
        pending := cfg.pending
        pc := Function.update cfg.pc a (some (.ready (k [some (cfg.mem.cell p)]))) } := by
  have hnf := no_inFlight_of_no_init inv.no_init
  have hev : (Event.access .load p m).AccessibleBy (fun _ => true) a := by
    intro kd q mo hm; simp [Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact hacc
  exact step.fire atPC (fun x hx => by simp at hx; subst hx; exact ext_agent_within_refl a)
    (.cons hev (fun _ q _ _ => hnf q) (by simp [PendingFence, inv.pending_nil])
      (Fire.load a p m) (.nil _))

private theorem mk_fire_store {E : ExtendedCombineParams} {hr cp : Bool}
    {back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)} {σ₀ : DistState}
    {cfg : Config ExtCombinePC} (inv : ExtExecInv E back hr cp σ₀ cfg)
    {a : Agent} {p : Addr} {m : Mode} {v : MemCell} {k : List (Option MemCell) → ExtCombinePC}
    (atPC : cfg.pc a = some (.waiting ⟨a, .access .store p m, .store v⟩ [] k))
    (hacc : AccessibleAt (fun _ => true) a p) :
    step (ExtLW E hr cp) cfg (.agent a)
      { mem := cfg.mem.putCell p v
        history := cfg.history ++ [.issued a ⟨a, .access .store p m, .store v⟩]
        pending := cfg.pending
        pc := Function.update cfg.pc a (some (.ready (k [none]))) } := by
  have hnf := no_inFlight_of_no_init inv.no_init
  have hev : (Event.access .store p m).AccessibleBy (fun _ => true) a := by
    intro kd q mo hm; simp [Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact hacc
  exact step.fire atPC (fun x hx => by simp at hx; subst hx; exact ext_agent_within_refl a)
    (.cons hev (fun _ q _ _ => hnf q) (by simp [PendingFence, inv.pending_nil])
      (Fire.store a p m v) (.nil _))

private theorem mk_fire_wait {E : ExtendedCombineParams} {hr cp : Bool}
    {back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)} {σ₀ : DistState}
    {cfg : Config ExtCombinePC} (inv : ExtExecInv E back hr cp σ₀ cfg)
    {a : Agent} {p : Addr} {target : Nat} {m : Mode} {v0 : Nat}
    {k : List (Option MemCell) → ExtCombinePC}
    (atPC : cfg.pc a = some (.waiting ⟨a, .wait (.word p) .ge target m, .noValue⟩ [] k))
    (hacc : AccessibleAt (fun _ => true) a p)
    (hcell : cfg.mem.cell p = .of .nat v0) (hge : target ≤ v0) :
    step (ExtLW E hr cp) cfg (.agent a)
      { mem := cfg.mem
        history := cfg.history ++ [.issued a ⟨a, .wait (.word p) .ge target m, .noValue⟩]
        pending := cfg.pending
        pc := Function.update cfg.pc a (some (.ready (k [some (.of .nat v0)]))) } := by
  have hnf := no_inFlight_of_no_init inv.no_init
  have hev : (Event.wait (.word p) .ge target m).AccessibleBy (fun _ => true) a := by
    intro kd q mo hm; simp [Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact hacc
  have hFw : Fire (ExtLW E hr cp) cfg.toMachine ⟨a, .wait (.word p) .ge target m, .noValue⟩
      cfg.mem cfg.pending (some (.of .nat v0)) := by
    refine Fire.wait a (.word p) .ge target m v0 ?_ hge
    simp [Machine.count?, hcell]
  exact step.fire atPC (fun x hx => by simp at hx; subst hx; exact ext_agent_within_refl a)
    (.cons hev (fun _ q _ _ => hnf q) (by simp [PendingFence, inv.pending_nil]) hFw (.nil _))

/-- Deadlock-freedom core: if every active agent in `cfg` is waiting on a `.wait` whose guard is
currently unsatisfied, then `cfg` must already be `Complete`. Uses `warpHeadAtTok_ge_sub` at the
minimum active reduction token and `chTargetHead_unblocks_next_chunk` via `E.hCap`. -/
private theorem extExecInv_no_deadlock {E : ExtendedCombineParams}
    {back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)} {hr cp : Bool}
    {σ₀ : DistState} {cfg : Config ExtCombinePC}
    (inv : ExtExecInv E back hr cp σ₀ cfg)
    (hAllWaitS : ∀ (c : Fin E.numChannels) (s d : Fin E.n),
      cfg.pc (extSenderAgent c.val s.val d.val) = none ∨
      ∃ b, cfg.pc (extSenderAgent c.val s.val d.val) = (extSenderNext E c s d (.waitRoom b)).cursor ∧
        b * E.chunk < E.chCount c s d ∧
        readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val)) < E.chChunkEnd c s d b - E.cap)
    (hAllWaitC : ∀ (c : Fin E.numChannels) (s d : Fin E.n),
      cfg.pc (extCoordAgent c.val s.val d.val) = none ∨
      (∃ b, cfg.pc (extCoordAgent c.val s.val d.val) = (extCoordNext E hr cp c s d (.waitTail b)).cursor ∧
        b * E.chunk < E.chCount c s d ∧
        readNatCell (cfg.mem.cell (extChannelTail c.val s.val d.val)) < E.chChunkEnd c s d b) ∨
      (∃ b w0, cfg.pc (extCoordAgent c.val s.val d.val) = (extCoordNext E hr cp c s d (.waitWarpHead b w0)).cursor ∧
        w0 < E.numRedWarps ∧
        readNatCell (cfg.mem.cell (extWarpHead c.val s.val w0 d.val)) < E.chTargetHead c s d b))
    (hAllWaitR : ∀ (c : Fin E.numChannels) (s : Fin E.n) (w : Fin E.numRedWarps),
      cfg.pc (extRedAgent c.val s.val w.val) = none ∨
      ∃ t d acc sh e, cfg.pc (extRedAgent c.val s.val w.val) = (extRedNext E cp c s w (.waitST t d acc sh e)).cursor ∧
        d < E.n ∧ readNatCell (cfg.mem.cell (extSharedTail c.val s.val d)) < e.toNat + 1) :
    Complete cfg := by
  classical
  -- Helper: if coordinator `(c, s, d)` is blocked on `waitTail b`, sender `(c, s, d)` cannot be blocked on `waitRoom`.
  have hNotWaitTail : ∀ (c : Fin E.numChannels) (s d : Fin E.n) (b : Nat),
      cfg.pc (extCoordAgent c.val s.val d.val) = (extCoordNext E hr cp c s d (.waitTail b)).cursor →
      b * E.chunk < E.chCount c s d →
      readNatCell (cfg.mem.cell (extChannelTail c.val s.val d.val)) < E.chChunkEnd c s d b → False := by
    intro c s d b hpcC hltC hTailLt
    -- Extract coordinator invariant body for `waitTail b`
    rcases inv.coord c s d with ⟨oC, hpcCI, hBodyC⟩
    have hoC : oC = some (.waitTail b) := by
      cases oC with
      | none => rw [hpcCI] at hpcC; simp [extCoordNext, hltC, Next.cursor] at hpcC
      | some phC =>
        rcases hpcCI with hR | ⟨hW, hGC⟩
        · rw [hR] at hpcC; simp [extCoordNext, hltC, Next.cursor] at hpcC
        · rw [hpcC] at hW
          cases phC with
          | waitTail b' =>
            simp only [coordWaitingGuard] at hGC
            simp only [extCoordNext, hltC, hGC, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
            have hk := congrFun hW.2.2 []
            simp only [ExtCombinePC.coord.injEq, ExtCoordPhase.pubShared.injEq] at hk
            rw [hk]
          | pubShared _ | waitWarpHead _ _ | pubHead _ =>
            simp [extCoordNext, hltC, Next.cursor, extChannelTail, extWarpHead] at hW
    subst hoC
    rcases hBodyC with ⟨hmST, _, hHeadEq⟩
    have hmST_eq : readNatCell (cfg.mem.cell (extSharedTail c.val s.val d.val)) = b * E.chunk := by
      rw [hmST, Nat.min_eq_left (Nat.le_of_lt hltC)]
    have hTailLtCnt : readNatCell (cfg.mem.cell (extChannelTail c.val s.val d.val)) < E.chCount c s d :=
      Nat.lt_of_lt_of_le hTailLt (E.chChunkEnd_le_count c s d b)
    -- Sender cannot be `none` since `mTail < chCount`
    rcases inv.sender c s d with ⟨oS, hpcSI, _, hBodyS⟩
    rcases hAllWaitS c s d with hSNone | ⟨bS, hpcS, hltS, hHeadLtS⟩
    · have hoS : oS = none := by
        cases oS with
        | none => rfl
        | some phS =>
          rcases hpcSI with hR | ⟨hW, hGS⟩
          · rw [hSNone] at hR; cases hR
          · rw [hSNone] at hW; cases phS with
            | waitRoom _ => simp [senderWaitingGuard] at hGS; simp [extSenderNext, hGS, Next.cursor] at hW
            | loadSrc _ _ _ | storeSlot _ _ _ _ | pubTail _ => simp [extSenderNext, Next.cursor] at hW
      subst hoS; omega
    · have hoS : oS = some (.waitRoom bS) := by
        cases oS with
        | none => rw [hpcSI] at hpcS; simp [extSenderNext, hltS, Next.cursor] at hpcS
        | some phS =>
          rcases hpcSI with hR | ⟨hW, hGS⟩
          · rw [hR] at hpcS; simp [extSenderNext, hltS, Next.cursor] at hpcS
          · rw [hpcS] at hW; cases phS with
            | waitRoom bS' =>
              simp only [senderWaitingGuard] at hGS
              simp only [extSenderNext, hltS, hGS, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              have hk := congrFun hW.2.2 []
              simp only [ExtCombinePC.sender.injEq, ExtSenderPhase.loadSrc.injEq] at hk
              rw [hk.1]
            | loadSrc _ _ _ | storeSlot _ _ _ _ | pubTail _ =>
              simp [extSenderNext, hltS, Next.cursor] at hW
      subst hoS
      have hmTailS : readNatCell (cfg.mem.cell (extChannelTail c.val s.val d.val)) = bS * E.chunk := by
        rw [hBodyS, Nat.min_eq_left (Nat.le_of_lt hltS)]
      have hStLeTail := inv.st_le_tail c s d
      have hEndLe : E.chChunkEnd c s d b ≤ (b + 1) * E.chunk := Nat.min_le_left _ _
      have hbEq : bS = b := by
        have h1 : b * E.chunk ≤ bS * E.chunk := by omega
        have h2 : bS * E.chunk < (b + 1) * E.chunk := by omega
        have hChunk := E.hChunk
        have hb1 : b ≤ bS := by
          by_contra hlt; have : bS + 1 ≤ b := by omega
          have := Nat.mul_le_mul_right E.chunk this
          rw [Nat.add_mul, Nat.one_mul] at this; omega
        have hb2 : bS ≤ b := by
          by_contra hlt; have : b + 1 ≤ bS := by omega
          have := Nat.mul_le_mul_right E.chunk this; omega
        omega
      subst bS
      rcases hHeadEq hltC with ⟨hH0, hHS⟩
      cases b with
      | zero =>
        have h0 := hH0 rfl
        have hEnd0 : E.chChunkEnd c s d 0 ≤ E.cap :=
          Nat.le_trans (Nat.min_le_left _ _) (by simp [E.chunk_le_cap])
        omega
      | succ b' =>
        have hS' := hHS b' rfl
        have hUnb := E.chTargetHead_unblocks_next_chunk c s d b'
        omega
  -- Helper: no reduction warp can be blocked on `waitST`.
  have hAllRedNone : ∀ (c : Fin E.numChannels) (s : Fin E.n) (w : Fin E.numRedWarps),
      cfg.pc (extRedAgent c.val s.val w.val) = none := by
    intro c s w0
    by_contra hAct0
    -- For fixed `(c, s)`, pick the active reduction warp with minimum current token `t_min`
    let actSet : Finset (Fin E.numRedWarps) :=
      Finset.univ.filter (fun w => cfg.pc (extRedAgent c.val s.val w.val) ≠ none)
    have hNe : actSet.Nonempty := ⟨w0, by simp [actSet, hAct0]⟩
    -- Extract the token `t` for each active warp from `inv.red`
    have hTokOf : ∀ w : Fin E.numRedWarps, w ∈ actSet →
        ∃ t d acc sh e, ∃ hHi : t < E.chTokenEnd c, ∃ hd : d < E.n,
          cfg.pc (extRedAgent c.val s.val w.val) = (extRedNext E cp c s w (.waitST t d acc sh e)).cursor ∧
          E.chTokenStart c ≤ t ∧
          e = E.chSendHead c s ⟨t, Nat.lt_of_lt_of_le hHi (E.chTokenEnd_le_T c)⟩ ⟨d, hd⟩ ∧
          0 ≤ e ∧
          (∀ d' : Fin E.n, warpHeadAtTok E c s d' t (readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d'.val)))) ∧
          readNatCell (cfg.mem.cell (extSharedTail c.val s.val d)) < e.toNat + 1 := by
      intro w hw
      have hNeW : cfg.pc (extRedAgent c.val s.val w.val) ≠ none := (Finset.mem_filter.mp hw).2
      rcases hAllWaitR c s w with hNone | ⟨t, d, acc, sh, e, hpcR, hd, hSTLt⟩
      · exact absurd hNone hNeW
      · rcases inv.red c s w with ⟨oR, hpcRI, _, _, hBodyR⟩
        have hoR : ∃ acc' sh', oR = some (.waitST t d acc' sh' e) := by
          cases oR with
          | none => rw [hpcRI] at hpcR; simp [extRedNext, Next.cursor] at hpcR
          | some phR =>
            rcases hpcRI with hRd | ⟨hW, hGR⟩
            · rw [hRd] at hpcR; simp [extRedNext, Next.cursor] at hpcR
            · rw [hpcR] at hW; cases phR with
              | waitST t' d' acc' sh' e' =>
                simp only [extRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                have hk := congrFun hW.2.2 []
                simp only [ExtCombinePC.red.injEq, ExtRedPhase.loadSlot.injEq] at hk
                exact ⟨acc', sh', by rw [hk.1, hk.2.1, hk.2.2.2.2.2]⟩
              | loadSH _ _ _ _ => simp [redWaitingGuard] at hGR; simp [extRedNext, hGR.1, hGR.2, Next.cursor] at hW
              | retireWH _ => simp [redWaitingGuard] at hGR; simp [extRedNext, hGR, Next.cursor] at hW
              | loadSlot _ _ _ _ _ _ | storeOut _ _ _ _ | storeWH _ _ _ => simp [extRedNext, Next.cursor] at hW
        rcases hoR with ⟨acc', sh', rfl⟩
        rcases hBodyR with ⟨hLoT, _, hHiT, hd', heEq, hNN, hWAt, _, _⟩
        exact ⟨t, d, acc, sh, e, hHiT, hd', hpcR, hLoT, heEq, hNN, hWAt, hSTLt⟩
    let tokFn : Fin E.numRedWarps → Nat := fun w =>
      if hw : w ∈ actSet then Classical.choose (hTokOf w hw) else E.T
    obtain ⟨wMin, hwMinMem, hwMinLe⟩ := Finset.exists_min_image actSet tokFn hNe
    have hSpecMin := Classical.choose_spec (hTokOf wMin hwMinMem)
    let tMin := Classical.choose (hTokOf wMin hwMinMem)
    rcases hSpecMin with ⟨dMin, accMin, shMin, eMin, hHiMin, hdMin, _, hLoMin, heMin, hNNMin, _, hSTLtMin⟩
    have htMin : tMin < E.T := Nat.lt_of_lt_of_le hHiMin (E.chTokenEnd_le_T c)
    let dFin : Fin E.n := ⟨dMin, hdMin⟩
    have hdRt : dFin ∈ E.R.dest s ⟨tMin, htMin⟩ :=
      (E.chSendHead_nonneg c s ⟨tMin, htMin⟩ dFin).mp (heMin ▸ hNNMin)
    have heNat : eMin.toNat = E.chPos c s dFin tMin := by
      rw [heMin]; exact E.chSendHead_toNat c s ⟨tMin, htMin⟩ dFin hdRt
    have hPosLtCnt : E.chPos c s dFin tMin < E.chCount c s dFin := by
      have h1 := E.chPos_succ c s dFin ⟨tMin, htMin⟩ hLoMin hHiMin
      simp only [hdRt, ↓reduceIte] at h1
      have h2 := E.chPos_le_chCount c s dFin (tMin + 1); omega
    have hSTLePos : readNatCell (cfg.mem.cell (extSharedTail c.val s.val dFin.val)) ≤ E.chPos c s dFin tMin := by
      dsimp only [dFin, tMin] at heNat ⊢
      rw [heNat] at hSTLtMin; omega
    -- Coordinator `(c, s, dFin)` cannot be `none` since `mST ≤ chPos < chCount`
    rcases hAllWaitC c s dFin with hCNone | ⟨b, hpcC, hltC, hTailLt⟩ | ⟨b, w1, hpcC, hw1, hWHLt⟩
    · rcases inv.coord c s dFin with ⟨oC, hpcCI, hBodyC⟩
      have hoC : oC = none := by
        cases oC with
        | none => rfl
        | some phC =>
          rcases hpcCI with hRd | ⟨hW, hGC⟩
          · rw [hCNone] at hRd; cases hRd
          · rw [hCNone] at hW; cases phC with
            | waitTail _ => simp [coordWaitingGuard] at hGC; simp [extCoordNext, hGC, Next.cursor] at hW
            | pubShared _ | waitWarpHead _ _ | pubHead _ => simp [extCoordNext, Next.cursor] at hW
      subst hoC; omega
    · exact hNotWaitTail c s dFin b hpcC hltC hTailLt
    · -- Coordinator blocked on `waitWarpHead b w1`: extract `mST = chChunkEnd c s dFin b`
      rcases inv.coord c s dFin with ⟨oC, hpcCI, hBodyC⟩
      have hoC : oC = some (.waitWarpHead b w1) := by
        cases oC with
        | none => rw [hpcCI] at hpcC; simp [extCoordNext, Next.cursor] at hpcC
        | some phC =>
          rcases hpcCI with hRd | ⟨hW, hGC⟩
          · rw [hRd] at hpcC; simp [extCoordNext, Next.cursor] at hpcC
          · rw [hpcC] at hW; cases phC with
            | waitWarpHead b' w1' =>
              simp only [extCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              have hEqWH := extWarpHead_inj (by
                have hEv : Event.wait (.word (extWarpHead c.val s.val w1 dFin.val)) .ge (E.chTargetHead c s dFin b)
                    (if cp = true then .plain else .atomic .cta .acquire) =
                    Event.wait (.word (extWarpHead c.val s.val w1' dFin.val)) .ge (E.chTargetHead c s dFin b')
                    (if cp = true then .plain else .atomic .cta .acquire) := congrArg Emission.event hW.1
                simp only [Event.wait.injEq, Counter.word.injEq] at hEv
                exact hEv.1)
              have hk := congrFun hW.2.2 []
              -- `b = b'` from `kcont []` (`waitWarpHead b (w1+1)` vs `pubHead b`)
              have hbEq : b = b' := by
                by_cases h1 : w1 + 1 < E.numRedWarps <;> by_cases h2 : w1' + 1 < E.numRedWarps
                · simp only [h1, h2, ↓reduceIte, ExtCombinePC.coord.injEq, ExtCoordPhase.waitWarpHead.injEq] at hk; exact hk.1
                · simp [h1, h2] at hk
                · simp [h1, h2] at hk
                · simp only [h1, h2, ↓reduceIte, ExtCombinePC.coord.injEq, ExtCoordPhase.pubHead.injEq] at hk; exact hk
              rw [hbEq, hEqWH.2.2.1]
            | waitTail _ =>
              simp [coordWaitingGuard] at hGC; simp [extCoordNext, hGC, Next.cursor] at hW
              have hReg := congrArg Addr.region hW.1.1; simp [extWarpHead, extChannelTail] at hReg
            | pubShared _ | pubHead _ => simp [extCoordNext, Next.cursor] at hW
      subst hoC
      rcases hBodyC with ⟨_, _, _, hmST_eq, _, _⟩
      -- Now inspect warp `w1Fin := ⟨w1, hw1⟩`
      let w1Fin : Fin E.numRedWarps := ⟨w1, hw1⟩
      by_cases hw1Act : w1Fin ∈ actSet
      · have hMinLe1 : tMin ≤ Classical.choose (hTokOf w1Fin hw1Act) := by
          have := hwMinLe w1Fin hw1Act
          simpa [tokFn, hwMinMem, hw1Act, tMin] using this
        have hSpec1 := Classical.choose_spec (hTokOf w1Fin hw1Act)
        rcases hSpec1 with ⟨_, _, _, _, hHi1, _, _, hLo1, _, _, hWAt1, _⟩
        have hGeSub := warpHeadAtTok_ge_sub E c s dFin hLo1 hMinLe1
          (by have := E.hRedWarps; omega) hPosLtCnt (hWAt1 dFin)
        have hTgtLe : E.chTargetHead c s dFin b ≤ E.chPos c s dFin tMin - (E.numRedWarps - 1) := by
          unfold ExtendedCombineParams.chTargetHead; omega
        dsimp only [w1Fin] at hGeSub
        omega
      · have hw1None : cfg.pc (extRedAgent c.val s.val w1) = none := by
          by_contra hne; exact hw1Act (by simp [actSet, w1Fin, hne])
        rcases inv.red c s w1Fin with ⟨oR1, hpcR1, _, _, hBodyR1⟩
        have hoR1 : oR1 = none := by
          cases oR1 with
          | none => rfl
          | some ph1 =>
            rcases hpcR1 with hRd | ⟨hW, hGR⟩
            · rw [hw1None] at hRd; cases hRd
            · rw [hw1None] at hW; cases ph1 with
              | loadSH _ _ _ _ => simp [redWaitingGuard] at hGR; simp [extRedNext, hGR.1, hGR.2, Next.cursor] at hW
              | retireWH _ => simp [redWaitingGuard] at hGR; simp [extRedNext, hGR, Next.cursor] at hW
              | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ _ | storeOut _ _ _ _ | storeWH _ _ _ => simp [extRedNext, Next.cursor] at hW
        subst hoR1
        have hWHFull := hBodyR1 dFin
        have hTgtLeCnt : E.chTargetHead c s dFin b ≤ E.chCount c s dFin :=
          Nat.le_trans (E.chTargetHead_le_chunkEnd c s dFin b) (E.chChunkEnd_le_count c s dFin b)
        dsimp only [w1Fin] at hWHFull
        omega
  -- Since all reduction warps are `none`, every `mWH = chCount`, so no coordinator can be blocked on `waitWarpHead` either!
  have hAllCoordNone : ∀ (c : Fin E.numChannels) (s d : Fin E.n),
      cfg.pc (extCoordAgent c.val s.val d.val) = none := by
    intro c s d
    rcases hAllWaitC c s d with hNone | ⟨b, hpcC, hltC, hTailLt⟩ | ⟨b, w1, _, hw1, hWHLt⟩
    · exact hNone
    · exact absurd (hNotWaitTail c s d b hpcC hltC hTailLt) id
    · let w1Fin : Fin E.numRedWarps := ⟨w1, hw1⟩
      have hw1None := hAllRedNone c s w1Fin
      rcases inv.red c s w1Fin with ⟨oR1, hpcR1, _, _, hBodyR1⟩
      have hoR1 : oR1 = none := by
        cases oR1 with
        | none => rfl
        | some ph1 =>
          rcases hpcR1 with hRd | ⟨hW, hGR⟩
          · rw [hw1None] at hRd; cases hRd
          · rw [hw1None] at hW; cases ph1 with
            | loadSH _ _ _ _ => simp [redWaitingGuard] at hGR; simp [extRedNext, hGR.1, hGR.2, Next.cursor] at hW
            | retireWH _ => simp [redWaitingGuard] at hGR; simp [extRedNext, hGR, Next.cursor] at hW
            | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ _ | storeOut _ _ _ _ | storeWH _ _ _ => simp [extRedNext, Next.cursor] at hW
      subst hoR1
      have hWHFull := hBodyR1 d
      have hTgtLeCnt : E.chTargetHead c s d b ≤ E.chCount c s d :=
        Nat.le_trans (E.chTargetHead_le_chunkEnd c s d b) (E.chChunkEnd_le_count c s d b)
      dsimp only [w1Fin] at hWHFull
      omega
  -- Since all coordinators are `none`, `mST = chCount ≤ mTail`, so `mTail = chCount`, so no sender can be blocked on `waitRoom`!
  have hAllSenderNone : ∀ (c : Fin E.numChannels) (s d : Fin E.n),
      cfg.pc (extSenderAgent c.val s.val d.val) = none := by
    intro c s d
    rcases hAllWaitS c s d with hNone | ⟨bS, hpcS, hltS, _⟩
    · exact hNone
    · have hCNone := hAllCoordNone c s d
      rcases inv.coord c s d with ⟨oC, hpcCI, hBodyC⟩
      have hoC : oC = none := by
        cases oC with
        | none => rfl
        | some phC =>
          rcases hpcCI with hRd | ⟨hW, hGC⟩
          · rw [hCNone] at hRd; cases hRd
          · rw [hCNone] at hW; cases phC with
            | waitTail _ => simp [coordWaitingGuard] at hGC; simp [extCoordNext, hGC, Next.cursor] at hW
            | pubShared _ | waitWarpHead _ _ | pubHead _ => simp [extCoordNext, Next.cursor] at hW
      subst hoC
      rcases inv.sender c s d with ⟨oS, hpcSI, _, hBodyS⟩
      have hoS : oS = some (.waitRoom bS) := by
        cases oS with
        | none => rw [hpcSI] at hpcS; simp [extSenderNext, hltS, Next.cursor] at hpcS
        | some phS =>
          rcases hpcSI with hRd | ⟨hW, hGS⟩
          · rw [hRd] at hpcS; simp [extSenderNext, hltS, Next.cursor] at hpcS
          · rw [hpcS] at hW; cases phS with
            | waitRoom bS' =>
              simp only [senderWaitingGuard] at hGS
              simp only [extSenderNext, hltS, hGS, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
              have hk := congrFun hW.2.2 []
              simp only [ExtCombinePC.sender.injEq, ExtSenderPhase.loadSrc.injEq] at hk
              rw [hk.1]
            | loadSrc _ _ _ | storeSlot _ _ _ _ | pubTail _ => simp [extSenderNext, hltS, Next.cursor] at hW
      subst hoS
      have hStLeTail := inv.st_le_tail c s d
      rw [hBodyC.1, hBodyS, Nat.min_eq_left (Nat.le_of_lt hltS)] at hStLeTail
      omega
  refine ⟨fun a => ?_, by simp [inv.pending_nil]⟩
  by_cases hs : (extendedCombineStart E a).isSome
  · rcases ext_start_isSome_cases E hs with ⟨c, s, d, rfl⟩ | ⟨c, s, d, rfl⟩ | ⟨c, s, w, rfl⟩
    · exact hAllSenderNone c s d
    · exact hAllCoordNone c s d
    · exact hAllRedNone c s w
  · have hnone : extendedCombineStart E a = none := by cases h : extendedCombineStart E a <;> simp_all
    exact inv.other_none a hnone

set_option maxHeartbeats 800000 in
/-- Progress + strict measure decrease: from any reachable non-complete configuration matching
phase table `pt`, there exists a single step to `(cfg', pt')` with strictly smaller
`extPhaseMeasure E pt' < extPhaseMeasure E pt`. -/
private theorem extExecInv_progress_measure {E : ExtendedCombineParams}
    {back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)} {hr cp : Bool}
    {σ₀ : DistState} {cfg : Config ExtCombinePC} {pt : ExtPhaseTable E}
    (inv : ExtExecInv E back hr cp σ₀ cfg)
    (hm : ExtMatchesPT (hr := hr) (cp := cp) cfg pt)
    (hnc : ¬ Complete cfg) :
    ∃ ch cfg' pt',
      step (ExtLW E hr cp) cfg ch cfg' ∧
      ExtMatchesPT (hr := hr) (cp := cp) cfg' pt' ∧
      extPhaseMeasure E pt' < extPhaseMeasure E pt := by
  classical
  have updS : ∀ (x0 : Fin E.numChannels × Fin E.n × Fin E.n) (v : Option ExtSenderPhase × Bool)
      {ch : Choice} {cfg' : Config ExtCombinePC}
      (hst : step (ExtLW E hr cp) cfg ch cfg'),
      (∀ (c : Fin E.numChannels) (s d : Fin E.n), (c, s, d) ≠ x0 → cfg'.pc (extSenderAgent c.val s.val d.val) = cfg.pc (extSenderAgent c.val s.val d.val)) →
      (∀ (c : Fin E.numChannels) (s d : Fin E.n), cfg'.pc (extCoordAgent c.val s.val d.val) = cfg.pc (extCoordAgent c.val s.val d.val)) →
      (∀ (c : Fin E.numChannels) (s : Fin E.n) (w : Fin E.numRedWarps), cfg'.pc (extRedAgent c.val s.val w.val) = cfg.pc (extRedAgent c.val s.val w.val)) →
      senderPhaseValid E x0.1 x0.2.1 x0.2.2 v.1 →
      (match v with
        | (none, b) => cfg'.pc (extSenderAgent x0.1.val x0.2.1.val x0.2.2.val) = none ∧ b = false
        | (some ph, true) => cfg'.pc (extSenderAgent x0.1.val x0.2.1.val x0.2.2.val) = some (.ready (.sender ph))
        | (some ph, false) =>
            cfg'.pc (extSenderAgent x0.1.val x0.2.1.val x0.2.2.val) = (extSenderNext E x0.1 x0.2.1 x0.2.2 ph).cursor ∧
            senderWaitingGuard E x0.1 x0.2.1 x0.2.2 ph) →
      cursorRem (senderPhaseRem E x0.1 x0.2.1 x0.2.2 v.1) v.2 <
        cursorRem (senderPhaseRem E x0.1 x0.2.1 x0.2.2 (pt.sPh x0).1) (pt.sPh x0).2 →
      ∃ ch cfg' pt', step (ExtLW E hr cp) cfg ch cfg' ∧ ExtMatchesPT (hr := hr) (cp := cp) cfg' pt' ∧ extPhaseMeasure E pt' < extPhaseMeasure E pt := by
    intro x0 v ch cfg' hst hS hC hR hVal hV hlt
    let pt' : ExtPhaseTable E := { pt with sPh := Function.update pt.sPh x0 v }
    refine ⟨ch, cfg', pt', hst, ⟨?_, ?_, ?_⟩, ?_⟩
    · intro c s d
      by_cases hEq : (c, s, d) = x0
      · subst hEq; simp only [pt', Function.update_self]; exact ⟨hVal, hV⟩
      · simp only [pt', Function.update_of_ne hEq]; rw [hS c s d hEq]; exact hm.1 c s d
    · intro c s d; rw [hC c s d]; exact hm.2.1 c s d
    · intro c s w; rw [hR c s w]; exact hm.2.2 c s w
    · unfold extPhaseMeasure
      have hSum : (∑ x : Fin E.numChannels × Fin E.n × Fin E.n,
          cursorRem (senderPhaseRem E x.1 x.2.1 x.2.2 (pt'.sPh x).1) (pt'.sPh x).2) <
          (∑ x : Fin E.numChannels × Fin E.n × Fin E.n,
          cursorRem (senderPhaseRem E x.1 x.2.1 x.2.2 (pt.sPh x).1) (pt.sPh x).2) := by
        have hEqF : (fun x : Fin E.numChannels × Fin E.n × Fin E.n =>
            cursorRem (senderPhaseRem E x.1 x.2.1 x.2.2 (pt'.sPh x).1) (pt'.sPh x).2) =
            Function.update (fun x => cursorRem (senderPhaseRem E x.1 x.2.1 x.2.2 (pt.sPh x).1) (pt.sPh x).2)
              x0 (cursorRem (senderPhaseRem E x0.1 x0.2.1 x0.2.2 v.1) v.2) := by
          funext x; by_cases hx : x = x0 <;> simp [pt', Function.update_apply, hx]
        rw [hEqF]; exact finset_sum_update_lt _ x0 _ hlt
      dsimp only [pt'] at hSum ⊢; omega
  have updC : ∀ (x0 : Fin E.numChannels × Fin E.n × Fin E.n) (v : Option ExtCoordPhase × Bool)
      {ch : Choice} {cfg' : Config ExtCombinePC}
      (hst : step (ExtLW E hr cp) cfg ch cfg'),
      (∀ (c : Fin E.numChannels) (s d : Fin E.n), cfg'.pc (extSenderAgent c.val s.val d.val) = cfg.pc (extSenderAgent c.val s.val d.val)) →
      (∀ (c : Fin E.numChannels) (s d : Fin E.n), (c, s, d) ≠ x0 → cfg'.pc (extCoordAgent c.val s.val d.val) = cfg.pc (extCoordAgent c.val s.val d.val)) →
      (∀ (c : Fin E.numChannels) (s : Fin E.n) (w : Fin E.numRedWarps), cfg'.pc (extRedAgent c.val s.val w.val) = cfg.pc (extRedAgent c.val s.val w.val)) →
      coordPhaseValid E x0.1 x0.2.1 x0.2.2 v.1 →
      (match v with
        | (none, b) => cfg'.pc (extCoordAgent x0.1.val x0.2.1.val x0.2.2.val) = none ∧ b = false
        | (some ph, true) => cfg'.pc (extCoordAgent x0.1.val x0.2.1.val x0.2.2.val) = some (.ready (.coord ph))
        | (some ph, false) =>
            cfg'.pc (extCoordAgent x0.1.val x0.2.1.val x0.2.2.val) = (extCoordNext E hr cp x0.1 x0.2.1 x0.2.2 ph).cursor ∧
            coordWaitingGuard E x0.1 x0.2.1 x0.2.2 ph) →
      cursorRem (coordPhaseRem E x0.1 x0.2.1 x0.2.2 v.1) v.2 <
        cursorRem (coordPhaseRem E x0.1 x0.2.1 x0.2.2 (pt.cPh x0).1) (pt.cPh x0).2 →
      ∃ ch cfg' pt', step (ExtLW E hr cp) cfg ch cfg' ∧ ExtMatchesPT (hr := hr) (cp := cp) cfg' pt' ∧ extPhaseMeasure E pt' < extPhaseMeasure E pt := by
    intro x0 v ch cfg' hst hS hC hR hVal hV hlt
    let pt' : ExtPhaseTable E := { pt with cPh := Function.update pt.cPh x0 v }
    refine ⟨ch, cfg', pt', hst, ⟨?_, ?_, ?_⟩, ?_⟩
    · intro c s d; rw [hS c s d]; exact hm.1 c s d
    · intro c s d
      by_cases hEq : (c, s, d) = x0
      · subst hEq; simp only [pt', Function.update_self]; exact ⟨hVal, hV⟩
      · simp only [pt', Function.update_of_ne hEq]; rw [hC c s d hEq]; exact hm.2.1 c s d
    · intro c s w; rw [hR c s w]; exact hm.2.2 c s w
    · unfold extPhaseMeasure
      have hSum : (∑ x : Fin E.numChannels × Fin E.n × Fin E.n,
          cursorRem (coordPhaseRem E x.1 x.2.1 x.2.2 (pt'.cPh x).1) (pt'.cPh x).2) <
          (∑ x : Fin E.numChannels × Fin E.n × Fin E.n,
          cursorRem (coordPhaseRem E x.1 x.2.1 x.2.2 (pt.cPh x).1) (pt.cPh x).2) := by
        have hEqF : (fun x : Fin E.numChannels × Fin E.n × Fin E.n =>
            cursorRem (coordPhaseRem E x.1 x.2.1 x.2.2 (pt'.cPh x).1) (pt'.cPh x).2) =
            Function.update (fun x => cursorRem (coordPhaseRem E x.1 x.2.1 x.2.2 (pt.cPh x).1) (pt.cPh x).2)
              x0 (cursorRem (coordPhaseRem E x0.1 x0.2.1 x0.2.2 v.1) v.2) := by
          funext x; by_cases hx : x = x0 <;> simp [pt', Function.update_apply, hx]
        rw [hEqF]; exact finset_sum_update_lt _ x0 _ hlt
      dsimp only [pt'] at hSum ⊢; omega
  have updR : ∀ (x0 : Fin E.numChannels × Fin E.n × Fin E.numRedWarps) (v : Option ExtRedPhase × Bool)
      {ch : Choice} {cfg' : Config ExtCombinePC}
      (hst : step (ExtLW E hr cp) cfg ch cfg'),
      (∀ (c : Fin E.numChannels) (s d : Fin E.n), cfg'.pc (extSenderAgent c.val s.val d.val) = cfg.pc (extSenderAgent c.val s.val d.val)) →
      (∀ (c : Fin E.numChannels) (s d : Fin E.n), cfg'.pc (extCoordAgent c.val s.val d.val) = cfg.pc (extCoordAgent c.val s.val d.val)) →
      (∀ (c : Fin E.numChannels) (s : Fin E.n) (w : Fin E.numRedWarps), (c, s, w) ≠ x0 → cfg'.pc (extRedAgent c.val s.val w.val) = cfg.pc (extRedAgent c.val s.val w.val)) →
      redPhaseValid E x0.1 v.1 →
      (match v with
        | (none, b) => cfg'.pc (extRedAgent x0.1.val x0.2.1.val x0.2.2.val) = none ∧ b = false
        | (some ph, true) => cfg'.pc (extRedAgent x0.1.val x0.2.1.val x0.2.2.val) = some (.ready (.red ph))
        | (some ph, false) =>
            cfg'.pc (extRedAgent x0.1.val x0.2.1.val x0.2.2.val) = (extRedNext E cp x0.1 x0.2.1 x0.2.2 ph).cursor ∧
            redWaitingGuard E x0.1 ph) →
      cursorRem (redPhaseRem E x0.1 v.1) v.2 <
        cursorRem (redPhaseRem E x0.1 (pt.rPh x0).1) (pt.rPh x0).2 →
      ∃ ch cfg' pt', step (ExtLW E hr cp) cfg ch cfg' ∧ ExtMatchesPT (hr := hr) (cp := cp) cfg' pt' ∧ extPhaseMeasure E pt' < extPhaseMeasure E pt := by
    intro x0 v ch cfg' hst hS hC hR hVal hV hlt
    let pt' : ExtPhaseTable E := { pt with rPh := Function.update pt.rPh x0 v }
    refine ⟨ch, cfg', pt', hst, ⟨?_, ?_, ?_⟩, ?_⟩
    · intro c s d; rw [hS c s d]; exact hm.1 c s d
    · intro c s d; rw [hC c s d]; exact hm.2.1 c s d
    · intro c s w
      by_cases hEq : (c, s, w) = x0
      · subst hEq; simp only [pt', Function.update_self]; exact ⟨hVal, hV⟩
      · simp only [pt', Function.update_of_ne hEq]; rw [hR c s w hEq]; exact hm.2.2 c s w
    · unfold extPhaseMeasure
      have hSum : (∑ x : Fin E.numChannels × Fin E.n × Fin E.numRedWarps,
          cursorRem (redPhaseRem E x.1 (pt'.rPh x).1) (pt'.rPh x).2) <
          (∑ x : Fin E.numChannels × Fin E.n × Fin E.numRedWarps,
          cursorRem (redPhaseRem E x.1 (pt.rPh x).1) (pt.rPh x).2) := by
        have hEqF : (fun x : Fin E.numChannels × Fin E.n × Fin E.numRedWarps =>
            cursorRem (redPhaseRem E x.1 (pt'.rPh x).1) (pt'.rPh x).2) =
            Function.update (fun x => cursorRem (redPhaseRem E x.1 (pt.rPh x).1) (pt.rPh x).2)
              x0 (cursorRem (redPhaseRem E x0.1 v.1) v.2) := by
          funext x; by_cases hx : x = x0 <;> simp [pt', Function.update_apply, hx]
        rw [hEqF]; exact finset_sum_update_lt _ x0 _ hlt
      dsimp only [pt'] at hSum ⊢; omega
  -- 1. Any ready sender
  by_cases hSReady : ∃ x : Fin E.numChannels × Fin E.n × Fin E.n, ∃ ph, pt.sPh x = (some ph, true)
  · rcases hSReady with ⟨⟨c, s, d⟩, ph, hEq⟩
    have hM := hm.1 c s d; rw [hEq] at hM; rcases hM with ⟨hVal, atPC⟩
    have hNextEq : ((ExtLW E hr cp).program (extSenderAgent c.val s.val d.val)).next (.sender ph) cfg.mem =
        extSenderNext E c s d ph := by
      simp [ExtLW, extendedCombineS4LaunchWith, extendedCombineProgram, extSenderAgent, extSendCta,
        c.isLt, s.isLt, d.isLt]
    have hst := mk_segment_step (E := E) (hr := hr) (cp := cp) atPC
    let nextV := (((ExtLW E hr cp).program (extSenderAgent c.val s.val d.val)).next (.sender ph) cfg.mem).cursor
    have hOtherS : ∀ (c' : Fin E.numChannels) (s' d' : Fin E.n), (c', s', d') ≠ (c, s, d) →
        Function.update cfg.pc (extSenderAgent c.val s.val d.val) nextV (extSenderAgent c'.val s'.val d'.val) =
        cfg.pc (extSenderAgent c'.val s'.val d'.val) := fun c' s' d' hne =>
      Function.update_of_ne (fun he => hne (by
        obtain ⟨h1, h2, h3⟩ := extSenderAgent_inj he
        exact Prod.ext (Fin.ext h1) (Prod.ext (Fin.ext h2) (Fin.ext h3)))) _ _
    have hOtherC : ∀ (c' : Fin E.numChannels) (s' d' : Fin E.n),
        Function.update cfg.pc (extSenderAgent c.val s.val d.val) nextV (extCoordAgent c'.val s'.val d'.val) =
        cfg.pc (extCoordAgent c'.val s'.val d'.val) :=
      fun _ _ _ => Function.update_of_ne (extSenderAgent_ne_coord _ _ _ _ _ _).symm _ _
    have hOtherR : ∀ (c' : Fin E.numChannels) (s' : Fin E.n) (w' : Fin E.numRedWarps),
        Function.update cfg.pc (extSenderAgent c.val s.val d.val) nextV (extRedAgent c'.val s'.val w'.val) =
        cfg.pc (extRedAgent c'.val s'.val w'.val) :=
      fun _ _ _ => Function.update_of_ne (extSenderAgent_ne_red _ _ _ _ _ _).symm _ _
    cases ph with
    | waitRoom b =>
      by_cases hlt : b * E.chunk < E.chCount c s d
      · exact updS (c, s, d) (some (.waitRoom b), false) hst hOtherS hOtherC hOtherR
          trivial ⟨by simp [Function.update_self, hNextEq], hlt⟩ (by rw [hEq]; simp [cursorRem])

      · exact updS (c, s, d) (none, false) hst hOtherS hOtherC hOtherR
          trivial ⟨by simp [Function.update_self, hNextEq, extSenderNext, hlt, Next.cursor], rfl⟩
          (by rw [hEq]; simp [cursorRem, senderPhaseRem, show E.chCount c s d - b * E.chunk = 0 by omega])

    | loadSrc b k h0 =>
      exact updS (c, s, d) (some (.loadSrc b k h0), false) hst hOtherS hOtherC hOtherR
        hVal ⟨by simp [Function.update_self, hNextEq], trivial⟩ (by rw [hEq]; simp [cursorRem])

    | storeSlot b k h0 val =>
      exact updS (c, s, d) (some (.storeSlot b k h0 val), false) hst hOtherS hOtherC hOtherR
        hVal ⟨by simp [Function.update_self, hNextEq], trivial⟩ (by rw [hEq]; simp [cursorRem])

    | pubTail b =>
      exact updS (c, s, d) (some (.pubTail b), false) hst hOtherS hOtherC hOtherR
        hVal ⟨by simp [Function.update_self, hNextEq], trivial⟩ (by rw [hEq]; simp [cursorRem])

  -- 2. Any ready coordinator
  by_cases hCReady : ∃ x : Fin E.numChannels × Fin E.n × Fin E.n, ∃ ph, pt.cPh x = (some ph, true)
  · rcases hCReady with ⟨⟨c, s, d⟩, ph, hEq⟩
    have hM := hm.2.1 c s d; rw [hEq] at hM; rcases hM with ⟨hVal, atPC⟩
    have hDiv : (2 * c.val + 1) / 2 < E.numChannels := by rw [two_mul_add_one_div_two]; exact c.isLt
    have hFin : (⟨(2 * c.val + 1) / 2, hDiv⟩ : Fin E.numChannels) = c := fin_two_mul_add_one_div_two c
    have hNextEq : ((ExtLW E hr cp).program (extCoordAgent c.val s.val d.val)).next (.coord ph) cfg.mem =
        extCoordNext E hr cp c s d ph := by
      simp only [ExtLW, extendedCombineS4LaunchWith, extendedCombineProgram, extCoordAgent,
        extRecvCta, Nat.mul_add_mod_self_left, ↓reduceDIte, hDiv, hFin, s.isLt, d.isLt]
    have hst := mk_segment_step (E := E) (hr := hr) (cp := cp) atPC
    let nextV := (((ExtLW E hr cp).program (extCoordAgent c.val s.val d.val)).next (.coord ph) cfg.mem).cursor
    have hOtherS : ∀ (c' : Fin E.numChannels) (s' d' : Fin E.n),
        Function.update cfg.pc (extCoordAgent c.val s.val d.val) nextV (extSenderAgent c'.val s'.val d'.val) =
        cfg.pc (extSenderAgent c'.val s'.val d'.val) :=
      fun _ _ _ => Function.update_of_ne (extSenderAgent_ne_coord _ _ _ _ _ _) _ _
    have hOtherC : ∀ (c' : Fin E.numChannels) (s' d' : Fin E.n), (c', s', d') ≠ (c, s, d) →
        Function.update cfg.pc (extCoordAgent c.val s.val d.val) nextV (extCoordAgent c'.val s'.val d'.val) =
        cfg.pc (extCoordAgent c'.val s'.val d'.val) := fun c' s' d' hne =>
      Function.update_of_ne (fun he => hne (by
        obtain ⟨h1, h2, h3⟩ := extCoordAgent_inj he
        exact Prod.ext (Fin.ext h1) (Prod.ext (Fin.ext h2) (Fin.ext h3)))) _ _
    have hOtherR : ∀ (c' : Fin E.numChannels) (s' : Fin E.n) (w' : Fin E.numRedWarps),
        Function.update cfg.pc (extCoordAgent c.val s.val d.val) nextV (extRedAgent c'.val s'.val w'.val) =
        cfg.pc (extRedAgent c'.val s'.val w'.val) :=
      fun _ _ _ => Function.update_of_ne (extCoordAgent_ne_red _ _ _ _ _ _).symm _ _
    cases ph with
    | waitTail b =>
      by_cases hlt : b * E.chunk < E.chCount c s d
      · exact updC (c, s, d) (some (.waitTail b), false) hst hOtherS hOtherC hOtherR
          trivial ⟨by simp [Function.update_self, hNextEq], hlt⟩ (by rw [hEq]; simp [cursorRem])

      · exact updC (c, s, d) (none, false) hst hOtherS hOtherC hOtherR
          trivial ⟨by simp [Function.update_self, hNextEq, extCoordNext, hlt, Next.cursor], rfl⟩
          (by rw [hEq]; simp [cursorRem, coordPhaseRem, show E.chCount c s d - b * E.chunk = 0 by omega])

    | pubShared b =>
      exact updC (c, s, d) (some (.pubShared b), false) hst hOtherS hOtherC hOtherR
        hVal ⟨by simp [Function.update_self, hNextEq], trivial⟩ (by rw [hEq]; simp [cursorRem])

    | waitWarpHead b w0 =>
      exact updC (c, s, d) (some (.waitWarpHead b w0), false) hst hOtherS hOtherC hOtherR
        hVal ⟨by simp [Function.update_self, hNextEq], trivial⟩ (by rw [hEq]; simp [cursorRem])

    | pubHead b =>
      exact updC (c, s, d) (some (.pubHead b), false) hst hOtherS hOtherC hOtherR
        hVal ⟨by simp [Function.update_self, hNextEq], trivial⟩ (by rw [hEq]; simp [cursorRem])

  -- 3. Any ready reduction warp
  by_cases hRReady : ∃ x : Fin E.numChannels × Fin E.n × Fin E.numRedWarps, ∃ ph, pt.rPh x = (some ph, true)
  · rcases hRReady with ⟨⟨c, s, w⟩, ph, hEq⟩
    have hM := hm.2.2 c s w; rw [hEq] at hM; rcases hM with ⟨hVal, atPC⟩
    have hDiv : (2 * c.val + 1) / 2 < E.numChannels := by rw [two_mul_add_one_div_two]; exact c.isLt
    have hFin : (⟨(2 * c.val + 1) / 2, hDiv⟩ : Fin E.numChannels) = c := fin_two_mul_add_one_div_two c
    have hNextEq : ((ExtLW E hr cp).program (extRedAgent c.val s.val w.val)).next (.red ph) cfg.mem =
        extRedNext E cp c s w ph := by
      simp only [ExtLW, extendedCombineS4LaunchWith, extendedCombineProgram, extRedAgent,
        extRecvCta, Nat.mul_add_mod_self_left, ↓reduceDIte, hDiv, hFin, s.isLt, w.isLt]
    have hst := mk_segment_step (E := E) (hr := hr) (cp := cp) atPC
    let nextV := (((ExtLW E hr cp).program (extRedAgent c.val s.val w.val)).next (.red ph) cfg.mem).cursor
    have hOtherS : ∀ (c' : Fin E.numChannels) (s' d' : Fin E.n),
        Function.update cfg.pc (extRedAgent c.val s.val w.val) nextV (extSenderAgent c'.val s'.val d'.val) =
        cfg.pc (extSenderAgent c'.val s'.val d'.val) :=
      fun _ _ _ => Function.update_of_ne (extSenderAgent_ne_red _ _ _ _ _ _) _ _
    have hOtherC : ∀ (c' : Fin E.numChannels) (s' d' : Fin E.n),
        Function.update cfg.pc (extRedAgent c.val s.val w.val) nextV (extCoordAgent c'.val s'.val d'.val) =
        cfg.pc (extCoordAgent c'.val s'.val d'.val) :=
      fun _ _ _ => Function.update_of_ne (extCoordAgent_ne_red _ _ _ _ _ _) _ _
    have hOtherR : ∀ (c' : Fin E.numChannels) (s' : Fin E.n) (w' : Fin E.numRedWarps), (c', s', w') ≠ (c, s, w) →
        Function.update cfg.pc (extRedAgent c.val s.val w.val) nextV (extRedAgent c'.val s'.val w'.val) =
        cfg.pc (extRedAgent c'.val s'.val w'.val) := fun c' s' w' hne =>
      Function.update_of_ne (fun he => hne (by
        obtain ⟨h1, h2, h3⟩ := extRedAgent_inj he
        exact Prod.ext (Fin.ext h1) (Prod.ext (Fin.ext h2) (Fin.ext h3)))) _ _
    cases ph with
    | loadSH t d acc sh =>
      exact updR (c, s, w) (some (.loadSH t d acc sh), false) hst hOtherS hOtherC hOtherR
        hVal ⟨by simp [Function.update_self, hNextEq], hVal⟩ (by rw [hEq]; simp [cursorRem])

    | waitST t d acc sh e =>
      exact updR (c, s, w) (some (.waitST t d acc sh e), false) hst hOtherS hOtherC hOtherR
        hVal ⟨by simp [Function.update_self, hNextEq], trivial⟩ (by rw [hEq]; simp [cursorRem])

    | loadSlot t d h0 acc sh e =>
      exact updR (c, s, w) (some (.loadSlot t d h0 acc sh e), false) hst hOtherS hOtherC hOtherR
        hVal ⟨by simp [Function.update_self, hNextEq], trivial⟩ (by rw [hEq]; simp [cursorRem])

    | storeOut t h0 acc sh =>
      exact updR (c, s, w) (some (.storeOut t h0 acc sh), false) hst hOtherS hOtherC hOtherR
        hVal ⟨by simp [Function.update_self, hNextEq], trivial⟩ (by rw [hEq]; simp [cursorRem])

    | storeWH t d0 sh =>
      exact updR (c, s, w) (some (.storeWH t d0 sh), false) hst hOtherS hOtherC hOtherR
        hVal ⟨by simp [Function.update_self, hNextEq], trivial⟩ (by rw [hEq]; simp [cursorRem])

    | retireWH d0 =>
      by_cases hd0 : d0 < E.n
      · exact updR (c, s, w) (some (.retireWH d0), false) hst hOtherS hOtherC hOtherR
          hVal ⟨by simp [Function.update_self, hNextEq], hd0⟩ (by rw [hEq]; simp [cursorRem])

      · exact updR (c, s, w) (none, false) hst hOtherS hOtherC hOtherR
          trivial ⟨by simp [Function.update_self, hNextEq, extRedNext, hd0, Next.cursor], rfl⟩
          (by rw [hEq]; simp [cursorRem, redPhaseRem, show E.n - d0 = 0 by omega])

  -- 4. Any enabled waiting sender
  by_cases hSFire : ∃ x : Fin E.numChannels × Fin E.n × Fin E.n, ∃ ph,
      pt.sPh x = (some ph, false) ∧
      match ph with
      | .waitRoom b => E.chChunkEnd x.1 x.2.1 x.2.2 b - E.cap ≤
          readNatCell (cfg.mem.cell (extChannelHead x.1.val x.2.1.val x.2.2.val))
      | _ => True
  · rcases hSFire with ⟨⟨c, s, d⟩, ph, hEq, hCond⟩
    have hM := hm.1 c s d; rw [hEq] at hM; rcases hM with ⟨hVal, atPC, hG⟩
    have hOtherS : ∀ {v : Option (Cursor ExtCombinePC)} (c' : Fin E.numChannels) (s' d' : Fin E.n), (c', s', d') ≠ (c, s, d) →
        Function.update cfg.pc (extSenderAgent c.val s.val d.val) v (extSenderAgent c'.val s'.val d'.val) =
        cfg.pc (extSenderAgent c'.val s'.val d'.val) := fun {_} c' s' d' hne =>
      Function.update_of_ne (fun he => hne (by
        obtain ⟨h1, h2, h3⟩ := extSenderAgent_inj he
        exact Prod.ext (Fin.ext h1) (Prod.ext (Fin.ext h2) (Fin.ext h3)))) _ _
    have hOtherC : ∀ {v : Option (Cursor ExtCombinePC)} (c' : Fin E.numChannels) (s' d' : Fin E.n),
        Function.update cfg.pc (extSenderAgent c.val s.val d.val) v (extCoordAgent c'.val s'.val d'.val) =
        cfg.pc (extCoordAgent c'.val s'.val d'.val) :=
      fun {_} _ _ _ => Function.update_of_ne (extSenderAgent_ne_coord _ _ _ _ _ _).symm _ _
    have hOtherR : ∀ {v : Option (Cursor ExtCombinePC)} (c' : Fin E.numChannels) (s' : Fin E.n) (w' : Fin E.numRedWarps),
        Function.update cfg.pc (extSenderAgent c.val s.val d.val) v (extRedAgent c'.val s'.val w'.val) =
        cfg.pc (extRedAgent c'.val s'.val w'.val) :=
      fun {_} _ _ _ => Function.update_of_ne (extSenderAgent_ne_red _ _ _ _ _ _).symm _ _
    cases ph with
    | waitRoom b =>
      simp only [senderWaitingGuard] at hG
      simp only [extSenderNext, hG, ↓reduceIte, Next.cursor] at atPC
      obtain ⟨v0, hv0⟩ := inv.mem_head c s d
      have hge : E.chChunkEnd c s d b - E.cap ≤ v0 := by simpa [hv0] using hCond
      have hst := mk_fire_wait inv atPC (accessible_global_symm _ _ _ _) hv0 hge
      have hEnd : b * E.chunk < E.chChunkEnd c s d b := by
        unfold ExtendedCombineParams.chChunkEnd
        have := E.hChunk; rw [Nat.add_mul, Nat.one_mul]; omega
      have hRem : cursorRem (senderPhaseRem E c s d (some (.loadSrc b (b * E.chunk) 0))) true <
          cursorRem (senderPhaseRem E c s d (some (.waitRoom b))) false := by
        simp only [cursorRem, senderPhaseRem, ↓reduceIte, Bool.false_eq_true]
        have hEndLe := E.chChunkEnd_le_count c s d b
        have hSplit : E.chCount c s d - b * E.chunk =
            (E.chCount c s d - E.chChunkEnd c s d b) + (E.chChunkEnd c s d b - b * E.chunk) := by omega
        rw [hSplit, Nat.add_mul]
        have h1 : (E.chChunkEnd c s d b - b * E.chunk - 1) * (2 * E.hidden) + 2 * (E.hidden - 0) =
            (E.chChunkEnd c s d b - b * E.chunk) * (2 * E.hidden) := by
          have : E.chChunkEnd c s d b - b * E.chunk = (E.chChunkEnd c s d b - b * E.chunk - 1) + 1 := by omega
          conv_rhs => rw [this, Nat.add_mul, Nat.one_mul]
          omega
        have h2 : (E.chChunkEnd c s d b - b * E.chunk) * (2 * E.hidden + 3) =
            (E.chChunkEnd c s d b - b * E.chunk) * (2 * E.hidden) + (E.chChunkEnd c s d b - b * E.chunk) * 3 :=
          Nat.mul_add _ _ _
        omega
      exact updS (c, s, d) (some (.loadSrc b (b * E.chunk) 0), true) hst
        (by dsimp only; exact hOtherS) (by dsimp only; exact hOtherC) (by dsimp only; exact hOtherR) ⟨le_rfl, hEnd, E.hHidden⟩ (by simp [Function.update_self])
        (by rw [hEq]; exact hRem)

    | loadSrc b k h0 =>
      simp only [extSenderNext, Next.cursor] at atPC
      have hst := mk_fire_load inv atPC (accessible_global_symm _ _ _ _)
      obtain ⟨hb, hk, hh0⟩ := hVal
      have hRem : cursorRem (senderPhaseRem E c s d (some (.storeSlot b k h0
            (readRealCellOpt (some (cfg.mem.cell (extXAddr E.hidden d.val (E.off c s d + k) h0))))))) true <
          cursorRem (senderPhaseRem E c s d (some (.loadSrc b k h0))) false := by
        simp only [cursorRem, senderPhaseRem, ↓reduceIte, Bool.false_eq_true]; omega
      exact updS (c, s, d)
        (some (.storeSlot b k h0 (readRealCellOpt (some (cfg.mem.cell (extXAddr E.hidden d.val (E.off c s d + k) h0))))), true) hst
        (by dsimp only; exact hOtherS) (by dsimp only; exact hOtherC) (by dsimp only; exact hOtherR) ⟨hb, hk, hh0⟩ (by simp) (by rw [hEq]; exact hRem)
    | storeSlot b k h0 val =>
      simp only [extSenderNext, Next.cursor] at atPC
      have hst := mk_fire_store inv atPC (accessible_global_symm _ _ _ _)
      obtain ⟨hb, hk, hh0⟩ := hVal
      by_cases hhNext : h0 + 1 < E.hidden
      · have hRem : cursorRem (senderPhaseRem E c s d (some (.loadSrc b k (h0 + 1)))) true <
            cursorRem (senderPhaseRem E c s d (some (.storeSlot b k h0 val))) false := by
          simp only [cursorRem, senderPhaseRem, ↓reduceIte, Bool.false_eq_true]; omega
        exact updS (c, s, d) (some (.loadSrc b k (h0 + 1)), true) hst
          (by dsimp only; exact hOtherS) (by dsimp only; exact hOtherC) (by dsimp only; exact hOtherR) ⟨hb, hk, hhNext⟩ (by simp [Function.update_self, hhNext])
          (by rw [hEq]; exact hRem)

      · by_cases hkNext : k + 1 < E.chChunkEnd c s d b
        · have hRem : cursorRem (senderPhaseRem E c s d (some (.loadSrc b (k + 1) 0))) true <
              cursorRem (senderPhaseRem E c s d (some (.storeSlot b k h0 val))) false := by
            simp only [cursorRem, senderPhaseRem, ↓reduceIte, Bool.false_eq_true]
            have h1 : E.chChunkEnd c s d b - k - 1 = (E.chChunkEnd c s d b - (k + 1) - 1) + 1 := by omega
            rw [h1, Nat.add_mul, Nat.one_mul]; omega
          exact updS (c, s, d) (some (.loadSrc b (k + 1) 0), true) hst
            (by dsimp only; exact hOtherS) (by dsimp only; exact hOtherC) (by dsimp only; exact hOtherR) ⟨by omega, hkNext, E.hHidden⟩
            (by simp [Function.update_self, hhNext, hkNext]) (by rw [hEq]; exact hRem)

        · have hRem : cursorRem (senderPhaseRem E c s d (some (.pubTail b))) true <
              cursorRem (senderPhaseRem E c s d (some (.storeSlot b k h0 val))) false := by
            simp only [cursorRem, senderPhaseRem, ↓reduceIte, Bool.false_eq_true]; omega
          have hEndLe := E.chChunkEnd_le_count c s d b
          exact updS (c, s, d) (some (.pubTail b), true) hst
            (by dsimp only; exact hOtherS) (by dsimp only; exact hOtherC) (by dsimp only; exact hOtherR) (show b * E.chunk < E.chCount c s d by omega)
            (by simp [Function.update_self, hhNext, hkNext]) (by rw [hEq]; exact hRem)

    | pubTail b =>
      simp only [extSenderNext, Next.cursor] at atPC
      have hst := mk_fire_store inv atPC (accessible_global_symm _ _ _ _)
      have hRem : cursorRem (senderPhaseRem E c s d (some (.waitRoom (b + 1)))) true <
          cursorRem (senderPhaseRem E c s d (some (.pubTail b))) false := by
        simp only [cursorRem, senderPhaseRem, ↓reduceIte, Bool.false_eq_true]
        have hLe : E.chChunkEnd c s d b ≤ (b + 1) * E.chunk := Nat.min_le_left _ _
        have hSub : E.chCount c s d - (b + 1) * E.chunk ≤ E.chCount c s d - E.chChunkEnd c s d b := by omega
        have := Nat.mul_le_mul_right (2 * E.hidden + 3) hSub
        omega
      exact updS (c, s, d) (some (.waitRoom (b + 1)), true) hst
        (by dsimp only; exact hOtherS) (by dsimp only; exact hOtherC) (by dsimp only; exact hOtherR) trivial (by simp [Function.update_self]) (by rw [hEq]; exact hRem)

  -- 5. Any enabled waiting coordinator
  by_cases hCFire : ∃ x : Fin E.numChannels × Fin E.n × Fin E.n, ∃ ph,
      pt.cPh x = (some ph, false) ∧
      match ph with
      | .waitTail b => E.chChunkEnd x.1 x.2.1 x.2.2 b ≤
          readNatCell (cfg.mem.cell (extChannelTail x.1.val x.2.1.val x.2.2.val))
      | .waitWarpHead b w0 => E.chTargetHead x.1 x.2.1 x.2.2 b ≤
          readNatCell (cfg.mem.cell (extWarpHead x.1.val x.2.1.val w0 x.2.2.val))
      | _ => True
  · rcases hCFire with ⟨⟨c, s, d⟩, ph, hEq, hCond⟩
    have hM := hm.2.1 c s d; rw [hEq] at hM; rcases hM with ⟨hVal, atPC, hG⟩
    have hOtherS : ∀ {v : Option (Cursor ExtCombinePC)} (c' : Fin E.numChannels) (s' d' : Fin E.n),
        Function.update cfg.pc (extCoordAgent c.val s.val d.val) v (extSenderAgent c'.val s'.val d'.val) =
        cfg.pc (extSenderAgent c'.val s'.val d'.val) :=
      fun {_} _ _ _ => Function.update_of_ne (extSenderAgent_ne_coord _ _ _ _ _ _) _ _
    have hOtherC : ∀ {v : Option (Cursor ExtCombinePC)} (c' : Fin E.numChannels) (s' d' : Fin E.n), (c', s', d') ≠ (c, s, d) →
        Function.update cfg.pc (extCoordAgent c.val s.val d.val) v (extCoordAgent c'.val s'.val d'.val) =
        cfg.pc (extCoordAgent c'.val s'.val d'.val) := fun {_} c' s' d' hne =>
      Function.update_of_ne (fun he => hne (by
        obtain ⟨h1, h2, h3⟩ := extCoordAgent_inj he
        exact Prod.ext (Fin.ext h1) (Prod.ext (Fin.ext h2) (Fin.ext h3)))) _ _
    have hOtherR : ∀ {v : Option (Cursor ExtCombinePC)} (c' : Fin E.numChannels) (s' : Fin E.n) (w' : Fin E.numRedWarps),
        Function.update cfg.pc (extCoordAgent c.val s.val d.val) v (extRedAgent c'.val s'.val w'.val) =
        cfg.pc (extRedAgent c'.val s'.val w'.val) :=
      fun {_} _ _ _ => Function.update_of_ne (extCoordAgent_ne_red _ _ _ _ _ _).symm _ _
    cases ph with
    | waitTail b =>
      simp only [coordWaitingGuard] at hG
      simp only [extCoordNext, hG, ↓reduceIte, Next.cursor] at atPC
      obtain ⟨v0, hv0⟩ := inv.mem_tail c s d
      have hge : E.chChunkEnd c s d b ≤ v0 := by simpa [hv0] using hCond
      have hst := mk_fire_wait inv atPC (accessible_global_symm _ _ _ _) hv0 hge
      have hRem : cursorRem (coordPhaseRem E c s d (some (.pubShared b))) true <
          cursorRem (coordPhaseRem E c s d (some (.waitTail b))) false := by
        simp only [cursorRem, coordPhaseRem, ↓reduceIte, Bool.false_eq_true]
        have hEndLe := E.chChunkEnd_le_count c s d b
        have hEndGt : b * E.chunk < E.chChunkEnd c s d b := by
          unfold ExtendedCombineParams.chChunkEnd
          have := E.hChunk; rw [Nat.add_mul, Nat.one_mul]; omega
        have hSplit : E.chCount c s d - b * E.chunk =
            (E.chCount c s d - E.chChunkEnd c s d b) + (E.chChunkEnd c s d b - b * E.chunk) := by omega
        rw [hSplit, Nat.add_mul]
        have h1 : E.numRedWarps + 3 ≤ (E.chChunkEnd c s d b - b * E.chunk) * (E.numRedWarps + 3) := by
          have : 1 ≤ E.chChunkEnd c s d b - b * E.chunk := by omega
          simpa using Nat.mul_le_mul_right (E.numRedWarps + 3) this
        omega
      exact updC (c, s, d) (some (.pubShared b), true) hst
        (by dsimp only; exact hOtherS) (by dsimp only; exact hOtherC) (by dsimp only; exact hOtherR) hG (by simp [Function.update_self]) (by rw [hEq]; exact hRem)

    | pubShared b =>
      simp only [extCoordNext, Next.cursor] at atPC
      have hst := mk_fire_store inv atPC (accessible_shared_same_cta rfl _ _)
      by_cases hMore : E.chChunkEnd c s d b < E.chCount c s d
      · have hRem : cursorRem (coordPhaseRem E c s d (some (.waitWarpHead b 0))) true <
            cursorRem (coordPhaseRem E c s d (some (.pubShared b))) false := by
          simp only [cursorRem, coordPhaseRem, ↓reduceIte, Bool.false_eq_true]; omega
        exact updC (c, s, d) (some (.waitWarpHead b 0), true) hst
          (by dsimp only; exact hOtherS) (by dsimp only; exact hOtherC) (by dsimp only; exact hOtherR) ⟨hVal, hMore, E.hRedWarps⟩
          (by simp [Function.update_self, hMore]) (by rw [hEq]; exact hRem)

      · have hRem : cursorRem (coordPhaseRem E c s d (some (.waitTail (b + 1)))) true <
            cursorRem (coordPhaseRem E c s d (some (.pubShared b))) false := by
          simp only [cursorRem, coordPhaseRem, ↓reduceIte, Bool.false_eq_true]
          have hLe : E.chChunkEnd c s d b ≤ (b + 1) * E.chunk := Nat.min_le_left _ _
          have hSub : E.chCount c s d - (b + 1) * E.chunk ≤ E.chCount c s d - E.chChunkEnd c s d b := by omega
          have := Nat.mul_le_mul_right (E.numRedWarps + 3) hSub
          omega
        exact updC (c, s, d) (some (.waitTail (b + 1)), true) hst
          (by dsimp only; exact hOtherS) (by dsimp only; exact hOtherC) (by dsimp only; exact hOtherR) trivial
          (by simp [Function.update_self, hMore]) (by rw [hEq]; exact hRem)

    | waitWarpHead b w0 =>
      simp only [extCoordNext, Next.cursor] at atPC
      obtain ⟨hb, hMore, hw0⟩ := hVal
      obtain ⟨v0, hv0⟩ := inv.mem_wh c s ⟨w0, hw0⟩ d
      have hge : E.chTargetHead c s d b ≤ v0 := by simpa [hv0] using hCond
      have hst := mk_fire_wait inv atPC (accessible_shared_same_cta rfl _ _) hv0 hge
      by_cases hwNext : w0 + 1 < E.numRedWarps
      · have hRem : cursorRem (coordPhaseRem E c s d (some (.waitWarpHead b (w0 + 1)))) true <
            cursorRem (coordPhaseRem E c s d (some (.waitWarpHead b w0))) false := by
          simp only [cursorRem, coordPhaseRem, ↓reduceIte, Bool.false_eq_true]; omega
        exact updC (c, s, d) (some (.waitWarpHead b (w0 + 1)), true) hst
          (by dsimp only; exact hOtherS) (by dsimp only; exact hOtherC) (by dsimp only; exact hOtherR) ⟨hb, hMore, hwNext⟩
          (by simp [Function.update_self, hwNext]) (by rw [hEq]; exact hRem)

      · have hRem : cursorRem (coordPhaseRem E c s d (some (.pubHead b))) true <
            cursorRem (coordPhaseRem E c s d (some (.waitWarpHead b w0))) false := by
          simp only [cursorRem, coordPhaseRem, ↓reduceIte, Bool.false_eq_true]; omega
        exact updC (c, s, d) (some (.pubHead b), true) hst
          (by dsimp only; exact hOtherS) (by dsimp only; exact hOtherC) (by dsimp only; exact hOtherR) ⟨hb, hMore⟩
          (by simp [Function.update_self, hwNext]) (by rw [hEq]; exact hRem)

    | pubHead b =>
      simp only [extCoordNext, Next.cursor] at atPC
      have hst := mk_fire_store inv atPC (accessible_global_symm _ _ _ _)
      have hRem : cursorRem (coordPhaseRem E c s d (some (.waitTail (b + 1)))) true <
          cursorRem (coordPhaseRem E c s d (some (.pubHead b))) false := by
        simp only [cursorRem, coordPhaseRem, ↓reduceIte, Bool.false_eq_true]
        have hLe : E.chChunkEnd c s d b ≤ (b + 1) * E.chunk := Nat.min_le_left _ _
        have hSub : E.chCount c s d - (b + 1) * E.chunk ≤ E.chCount c s d - E.chChunkEnd c s d b := by omega
        have := Nat.mul_le_mul_right (E.numRedWarps + 3) hSub
        omega
      exact updC (c, s, d) (some (.waitTail (b + 1)), true) hst
        (by dsimp only; exact hOtherS) (by dsimp only; exact hOtherC) (by dsimp only; exact hOtherR) trivial (by simp [Function.update_self]) (by rw [hEq]; exact hRem)

  -- 6. Any enabled waiting reduction warp
  by_cases hRFire : ∃ x : Fin E.numChannels × Fin E.n × Fin E.numRedWarps, ∃ ph,
      pt.rPh x = (some ph, false) ∧
      match ph with
      | .waitST _ d _ _ e => e.toNat + 1 ≤
          readNatCell (cfg.mem.cell (extSharedTail x.1.val x.2.1.val d))
      | _ => True
  · rcases hRFire with ⟨⟨c, s, w⟩, ph, hEq, hCond⟩
    have hM := hm.2.2 c s w; rw [hEq] at hM; rcases hM with ⟨hVal, atPC, hG⟩
    have hOtherS : ∀ {v : Option (Cursor ExtCombinePC)} (c' : Fin E.numChannels) (s' d' : Fin E.n),
        Function.update cfg.pc (extRedAgent c.val s.val w.val) v (extSenderAgent c'.val s'.val d'.val) =
        cfg.pc (extSenderAgent c'.val s'.val d'.val) :=
      fun {_} _ _ _ => Function.update_of_ne (extSenderAgent_ne_red _ _ _ _ _ _) _ _
    have hOtherC : ∀ {v : Option (Cursor ExtCombinePC)} (c' : Fin E.numChannels) (s' d' : Fin E.n),
        Function.update cfg.pc (extRedAgent c.val s.val w.val) v (extCoordAgent c'.val s'.val d'.val) =
        cfg.pc (extCoordAgent c'.val s'.val d'.val) :=
      fun {_} _ _ _ => Function.update_of_ne (extCoordAgent_ne_red _ _ _ _ _ _) _ _
    have hOtherR : ∀ {v : Option (Cursor ExtCombinePC)} (c' : Fin E.numChannels) (s' : Fin E.n) (w' : Fin E.numRedWarps), (c', s', w') ≠ (c, s, w) →
        Function.update cfg.pc (extRedAgent c.val s.val w.val) v (extRedAgent c'.val s'.val w'.val) =
        cfg.pc (extRedAgent c'.val s'.val w'.val) := fun {_} c' s' w' hne =>
      Function.update_of_ne (fun he => hne (by
        obtain ⟨h1, h2, h3⟩ := extRedAgent_inj he
        exact Prod.ext (Fin.ext h1) (Prod.ext (Fin.ext h2) (Fin.ext h3)))) _ _
    cases ph with
    | loadSH t d acc sh =>
      simp only [redWaitingGuard] at hG
      simp only [extRedNext, hG.1, hG.2, and_self, ↓reduceIte, Next.cursor] at atPC
      have hst := mk_fire_load inv atPC (accessible_global_symm _ _ _ _)
      let eVal := readIntCellOpt (some (cfg.mem.cell (extSendHeadAddr E.n s.val t d)))
      let sh' := Function.update sh d eVal
      by_cases hNN : 0 ≤ eVal
      · have hRem : cursorRem (redPhaseRem E c (some (.waitST t d acc sh' eVal))) true <
            cursorRem (redPhaseRem E c (some (.loadSH t d acc sh))) false := by
          simp only [cursorRem, redPhaseRem, ↓reduceIte, Bool.false_eq_true]
          have h1 : 1 ≤ (E.n - d) * (E.hidden + 2) := by
            have : 1 ≤ E.n - d := by omega
            have : 1 ≤ E.hidden + 2 := by omega
            exact Nat.mul_le_mul ‹1 ≤ E.n - d› ‹1 ≤ E.hidden + 2›
          omega
        exact updR (c, s, w) (some (.waitST t d acc sh' eVal), true) hst
          (by dsimp only; exact hOtherS) (by dsimp only; exact hOtherC) (by dsimp only; exact hOtherR) hVal
          (by simp [Function.update_self, eVal, sh', hNN]) (by rw [hEq]; exact hRem)

      · by_cases hd1 : d + 1 < E.n
        · have hRem : cursorRem (redPhaseRem E c (some (.loadSH t (d + 1) acc sh'))) true <
              cursorRem (redPhaseRem E c (some (.loadSH t d acc sh))) false := by
            simp only [cursorRem, redPhaseRem, ↓reduceIte, Bool.false_eq_true]
            have h1 : E.n - d = (E.n - (d + 1)) + 1 := by omega
            rw [h1, Nat.add_mul, Nat.one_mul]; omega
          exact updR (c, s, w) (some (.loadSH t (d + 1) acc sh'), true) hst
            (by dsimp only; exact hOtherS) (by dsimp only; exact hOtherC) (by dsimp only; exact hOtherR) ⟨hVal.1, hd1⟩
            (by simp [Function.update_self, eVal, sh', hNN, extRedAdvancePeer, hd1]) (by rw [hEq]; exact hRem)

        · have hRem : cursorRem (redPhaseRem E c (some (.storeOut t 0 acc sh'))) true <
              cursorRem (redPhaseRem E c (some (.loadSH t d acc sh))) false := by
            simp only [cursorRem, redPhaseRem, ↓reduceIte, Bool.false_eq_true]
            have h1 : E.hidden + 2 ≤ (E.n - d) * (E.hidden + 2) := by
              have : 1 ≤ E.n - d := by omega
              simpa using Nat.mul_le_mul_right (E.hidden + 2) this
            omega
          exact updR (c, s, w) (some (.storeOut t 0 acc sh'), true) hst
            (by dsimp only; exact hOtherS) (by dsimp only; exact hOtherC) (by dsimp only; exact hOtherR) ⟨hVal.1, E.hHidden⟩
            (by simp [Function.update_self, eVal, sh', hNN, extRedAdvancePeer, hd1]) (by rw [hEq]; exact hRem)

    | waitST t d acc sh e =>
      simp only [extRedNext, Next.cursor] at atPC
      obtain ⟨ht, hd⟩ := hVal
      obtain ⟨v0, hv0⟩ := inv.mem_st c s ⟨d, hd⟩
      have hge : e.toNat + 1 ≤ v0 := by simpa [hv0] using hCond
      have hst := mk_fire_wait inv atPC (accessible_shared_same_cta rfl _ _) hv0 hge
      have hRem : cursorRem (redPhaseRem E c (some (.loadSlot t d 0 acc sh e))) true <
          cursorRem (redPhaseRem E c (some (.waitST t d acc sh e))) false := by
        simp only [cursorRem, redPhaseRem, ↓reduceIte, Bool.false_eq_true]
        have h1 : E.n - d = (E.n - d - 1) + 1 := by omega
        have h2 : (E.n - d) * (E.hidden + 2) = (E.n - d - 1) * (E.hidden + 2) + (E.hidden + 2) := by
          conv_lhs => rw [h1, Nat.add_mul, Nat.one_mul]
        omega
      exact updR (c, s, w) (some (.loadSlot t d 0 acc sh e), true) hst
        (by dsimp only; exact hOtherS) (by dsimp only; exact hOtherC) (by dsimp only; exact hOtherR) ⟨ht, hd, E.hHidden⟩
        (by simp [Function.update_self]) (by rw [hEq]; exact hRem)

    | loadSlot t d h0 acc sh e =>
      simp only [extRedNext, Next.cursor] at atPC
      obtain ⟨ht, hd, hh0⟩ := hVal
      have hst := mk_fire_load inv atPC (accessible_global_symm _ _ _ _)
      let acc' := Function.update acc h0
        (acc h0 + readRealCellOpt (some (cfg.mem.cell (extChannelSlot E.cap E.hidden c.val s.val d (e.toNat % E.cap) h0))))
      by_cases hh1 : h0 + 1 < E.hidden
      · have hRem : cursorRem (redPhaseRem E c (some (.loadSlot t d (h0 + 1) acc' sh e))) true <
            cursorRem (redPhaseRem E c (some (.loadSlot t d h0 acc sh e))) false := by
          simp only [cursorRem, redPhaseRem, ↓reduceIte, Bool.false_eq_true]; omega
        exact updR (c, s, w) (some (.loadSlot t d (h0 + 1) acc' sh e), true) hst
          (by dsimp only; exact hOtherS) (by dsimp only; exact hOtherC) (by dsimp only; exact hOtherR) ⟨ht, hd, hh1⟩
          (by simp [Function.update_self, acc', hh1]) (by rw [hEq]; exact hRem)

      · by_cases hd1 : d + 1 < E.n
        · have hRem : cursorRem (redPhaseRem E c (some (.loadSH t (d + 1) acc' sh))) true <
              cursorRem (redPhaseRem E c (some (.loadSlot t d h0 acc sh e))) false := by
            simp only [cursorRem, redPhaseRem, ↓reduceIte, Bool.false_eq_true]
            have : E.n - d - 1 = E.n - (d + 1) := by omega
            rw [this]; omega
          exact updR (c, s, w) (some (.loadSH t (d + 1) acc' sh), true) hst
            (by dsimp only; exact hOtherS) (by dsimp only; exact hOtherC) (by dsimp only; exact hOtherR) ⟨ht, hd1⟩
            (by simp [Function.update_self, acc', hh1, extRedAdvancePeer, hd1]) (by rw [hEq]; exact hRem)

        · have hRem : cursorRem (redPhaseRem E c (some (.storeOut t 0 acc' sh))) true <
              cursorRem (redPhaseRem E c (some (.loadSlot t d h0 acc sh e))) false := by
            simp only [cursorRem, redPhaseRem, ↓reduceIte, Bool.false_eq_true]; omega
          exact updR (c, s, w) (some (.storeOut t 0 acc' sh), true) hst
            (by dsimp only; exact hOtherS) (by dsimp only; exact hOtherC) (by dsimp only; exact hOtherR) ⟨ht, E.hHidden⟩
            (by simp [Function.update_self, acc', hh1, extRedAdvancePeer, hd1]) (by rw [hEq]; exact hRem)

    | storeOut t h0 acc sh =>
      simp only [extRedNext, Next.cursor] at atPC
      obtain ⟨ht, hh0⟩ := hVal
      have hst := mk_fire_store inv atPC (accessible_global_symm _ _ _ _)
      by_cases hh1 : h0 + 1 < E.hidden
      · have hRem : cursorRem (redPhaseRem E c (some (.storeOut t (h0 + 1) acc sh))) true <
            cursorRem (redPhaseRem E c (some (.storeOut t h0 acc sh))) false := by
          simp only [cursorRem, redPhaseRem, ↓reduceIte, Bool.false_eq_true]; omega
        exact updR (c, s, w) (some (.storeOut t (h0 + 1) acc sh), true) hst
          (by dsimp only; exact hOtherS) (by dsimp only; exact hOtherC) (by dsimp only; exact hOtherR) ⟨ht, hh1⟩
          (by simp [Function.update_self, hh1]) (by rw [hEq]; exact hRem)

      · have hRem : cursorRem (redPhaseRem E c (some (.storeWH t 0 sh))) true <
            cursorRem (redPhaseRem E c (some (.storeOut t h0 acc sh))) false := by
          simp only [cursorRem, redPhaseRem, ↓reduceIte, Bool.false_eq_true]; omega
        have hn : 0 < E.n := Nat.lt_of_le_of_lt (Nat.zero_le _) s.isLt
        exact updR (c, s, w) (some (.storeWH t 0 sh), true) hst
          (by dsimp only; exact hOtherS) (by dsimp only; exact hOtherC) (by dsimp only; exact hOtherR) ⟨ht, hn⟩
          (by simp [Function.update_self, hh1]) (by rw [hEq]; exact hRem)

    | storeWH t d0 sh =>
      simp only [extRedNext, Next.cursor] at atPC
      obtain ⟨ht, hd0⟩ := hVal
      have hst := mk_fire_store inv atPC (accessible_shared_same_cta rfl _ _)
      by_cases hd1 : d0 + 1 < E.n
      · have hRem : cursorRem (redPhaseRem E c (some (.storeWH t (d0 + 1) sh))) true <
            cursorRem (redPhaseRem E c (some (.storeWH t d0 sh))) false := by
          simp only [cursorRem, redPhaseRem, ↓reduceIte, Bool.false_eq_true]; omega
        exact updR (c, s, w) (some (.storeWH t (d0 + 1) sh), true) hst
          (by dsimp only; exact hOtherS) (by dsimp only; exact hOtherC) (by dsimp only; exact hOtherR) ⟨ht, hd1⟩
          (by simp [Function.update_self, hd1]) (by rw [hEq]; exact hRem)

      · by_cases htNext : t + E.numRedWarps < E.chTokenEnd c
        · have hRem : cursorRem (redPhaseRem E c (some (.loadSH (t + E.numRedWarps) 0 (fun _ => 0) (fun _ => 0)))) true <
              cursorRem (redPhaseRem E c (some (.storeWH t d0 sh))) false := by
            simp only [cursorRem, redPhaseRem, ↓reduceIte, Bool.false_eq_true]
            have hW := E.hRedWarps
            have hDrop : E.chTokenEnd c - (t + E.numRedWarps) - 1 + 1 ≤ E.chTokenEnd c - t - 1 := by omega
            have hMul := Nat.mul_le_mul_right (redTokenStride E) hDrop
            rw [Nat.add_mul, Nat.one_mul] at hMul
            unfold redTokenStride at hMul ⊢
            rw [Nat.sub_zero]
            omega
          have hn : 0 < E.n := Nat.lt_of_le_of_lt (Nat.zero_le _) s.isLt
          exact updR (c, s, w)
            (some (.loadSH (t + E.numRedWarps) 0 (fun _ => 0) (fun _ => 0)), true) hst
            (by dsimp only; exact hOtherS) (by dsimp only; exact hOtherC) (by dsimp only; exact hOtherR) ⟨htNext, hn⟩
            (by simp [hd1, htNext]) (by rw [hEq]; exact hRem)
        · have hRem : cursorRem (redPhaseRem E c (some (.retireWH 0))) true <
              cursorRem (redPhaseRem E c (some (.storeWH t d0 sh))) false := by
            simp only [cursorRem, redPhaseRem, ↓reduceIte, Bool.false_eq_true]; omega
          exact updR (c, s, w) (some (.retireWH 0), true) hst
            (by dsimp only; exact hOtherS) (by dsimp only; exact hOtherC) (by dsimp only; exact hOtherR) (Nat.zero_le _)
            (by simp [Function.update_self, hd1, htNext]) (by rw [hEq]; exact hRem)

    | retireWH d0 =>
      simp only [redWaitingGuard] at hG
      simp only [extRedNext, hG, ↓reduceDIte, Next.cursor] at atPC
      have hst := mk_fire_store inv atPC (accessible_shared_same_cta rfl _ _)
      have hRem : cursorRem (redPhaseRem E c (some (.retireWH (d0 + 1)))) true <
          cursorRem (redPhaseRem E c (some (.retireWH d0))) false := by
        simp only [cursorRem, redPhaseRem, ↓reduceIte, Bool.false_eq_true]; omega
      exact updR (c, s, w) (some (.retireWH (d0 + 1)), true) hst
        (by dsimp only; exact hOtherS) (by dsimp only; exact hOtherC) (by dsimp only; exact hOtherR) (show d0 + 1 ≤ E.n by omega)
        (by simp [Function.update_self]) (by rw [hEq]; exact hRem)

  -- 7. Otherwise, every active agent is blocked on an unsatisfied `.wait` — contradicting `¬ Complete cfg`!
  exfalso
  apply hnc
  apply extExecInv_no_deadlock inv
  · intro c s d
    rcases hEq : pt.sPh (c, s, d) with ⟨oP, isR⟩
    have hM := hm.1 c s d; rw [hEq] at hM
    cases oP with
    | none => exact Or.inl hM.2.1
    | some ph =>
      cases isR with
      | true => exact absurd ⟨(c, s, d), ph, hEq⟩ hSReady
      | false =>
        cases ph with
        | waitRoom b =>
          refine Or.inr ⟨b, hM.2.1, hM.2.2, ?_⟩
          by_contra hge; exact hSFire ⟨(c, s, d), .waitRoom b, hEq, Nat.le_of_not_lt hge⟩
        | loadSrc _ _ _ | storeSlot _ _ _ _ | pubTail _ =>
          exact absurd ⟨(c, s, d), _, hEq, trivial⟩ hSFire
  · intro c s d
    rcases hEq : pt.cPh (c, s, d) with ⟨oP, isR⟩
    have hM := hm.2.1 c s d; rw [hEq] at hM
    cases oP with
    | none => exact Or.inl hM.2.1
    | some ph =>
      cases isR with
      | true => exact absurd ⟨(c, s, d), ph, hEq⟩ hCReady
      | false =>
        cases ph with
        | waitTail b =>
          refine Or.inr (Or.inl ⟨b, hM.2.1, hM.2.2, ?_⟩)
          by_contra hge; exact hCFire ⟨(c, s, d), .waitTail b, hEq, Nat.le_of_not_lt hge⟩
        | waitWarpHead b w0 =>
          refine Or.inr (Or.inr ⟨b, w0, hM.2.1, hM.1.2.2, ?_⟩)
          by_contra hge; exact hCFire ⟨(c, s, d), .waitWarpHead b w0, hEq, Nat.le_of_not_lt hge⟩
        | pubShared _ | pubHead _ =>
          exact absurd ⟨(c, s, d), _, hEq, trivial⟩ hCFire
  · intro c s w
    rcases hEq : pt.rPh (c, s, w) with ⟨oP, isR⟩
    have hM := hm.2.2 c s w; rw [hEq] at hM
    cases oP with
    | none => exact Or.inl hM.2.1
    | some ph =>
      cases isR with
      | true => exact absurd ⟨(c, s, w), ph, hEq⟩ hRReady
      | false =>
        cases ph with
        | waitST t d acc sh e =>
          refine Or.inr ⟨t, d, acc, sh, e, hM.2.1, hM.1.2, ?_⟩
          by_contra hge; exact hRFire ⟨(c, s, w), .waitST t d acc sh e, hEq, Nat.le_of_not_lt hge⟩
        | loadSH _ _ _ _ | loadSlot _ _ _ _ _ _ | storeOut _ _ _ _ | storeWH _ _ _ | retireWH _ =>
          exact absurd ⟨(c, s, w), _, hEq, trivial⟩ hRFire

/-- Every reachable prefix of `ExtLW E hr cp` extends to a `Complete` final configuration. -/
private theorem extExecInv_canCompleteFromEveryPrefix {E : ExtendedCombineParams}
    {back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)} {hr cp : Bool}
    {σ₀ : DistState}
    (hAN : ExtAfterNotifyS4 E σ₀) (hRL : ExtRowLayoutS4 E back σ₀) (hST : ExtStartS4 E σ₀) :
    CanCompleteFromEveryPrefix (ExtLW E hr cp) σ₀ := by
  intro pre mid hpre
  have invMid := extExecInv_run hAN hRL hST hpre
  obtain ⟨ptMid, hmMid⟩ := extMatchesPT_of_inv invMid
  have hGo : ∀ m (cfg : Config ExtCombinePC) (pt : ExtPhaseTable E),
      extPhaseMeasure E pt = m →
      ExtExecInv E back hr cp σ₀ cfg →
      ExtMatchesPT (hr := hr) (cp := cp) cfg pt →
      ∃ suf final, Run (ExtLW E hr cp) cfg suf final ∧ Complete final := by
    intro m
    induction m using Nat.strongRecOn with
    | ind m ih =>
      intro cfg pt hmEq inv hm
      by_cases hC : Complete cfg
      · exact ⟨[], cfg, .nil cfg, hC⟩
      · obtain ⟨ch, cfg', pt', hst, hm', hlt⟩ := extExecInv_progress_measure inv hm hC
        have inv' := extExecInv_step hRL inv hst
        obtain ⟨suf, final, hrun, hfin⟩ := ih (extPhaseMeasure E pt') (hmEq ▸ hlt) cfg' pt' rfl inv' hm'
        exact ⟨ch :: suf, final, .cons hst hrun, hfin⟩
  exact hGo (extPhaseMeasure E ptMid) mid ptMid rfl invMid hmMid

/-- Liveness (`CanCompleteFromEveryPrefix`) for `extendedCombineS4Launch`. -/
theorem extendedCombineS4_canCompleteFromEveryPrefix (E : ExtendedCombineParams)
    (back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)) (σ₀ : DistState)
    (hAN : ExtAfterNotifyS4 E σ₀) (hRL : ExtRowLayoutS4 E back σ₀) (hST : ExtStartS4 E σ₀) :
    CanCompleteFromEveryPrefix (extendedCombineS4Launch E) σ₀ :=
  extExecInv_canCompleteFromEveryPrefix hAN hRL hST

/-! ## Section 7: N-Agent Happens-Before Invariant (`DRF`, `Safe`, `Completes`, `ImplementsAll`) -/

private def ExtSimpleDirectHB (l : Launch ExtCombinePC) (h : History) (p : Addr) (i j : Nat) : Prop :=
  ∃ x y, h[i]? = some x ∧ h[j]? = some y ∧ i < j ∧
    ((∃ a, x.program? = some a ∧ y.program? = some a) ∨
     (∃ a b c m, x.event? = some a ∧ y.event? = some b ∧ a.2.releaseOf? = some (c, m) ∧
       ReadsFrom h i j c ∧ SyncEdge l.reach p a b))

private abbrev ExtSimpleHB (l : Launch ExtCombinePC) (h : History) (p : Addr) :=
  Relation.TransGen (ExtSimpleDirectHB l h p)

private theorem extSimpleDirectHB_to_hb {l : Launch ExtCombinePC} {h : History} {p : Addr} {i j : Nat}
    (e : ExtSimpleDirectHB l h p i j) : HB l h p i j := by
  obtain ⟨x, y, hx, hy, lt, hpo | ⟨a, b, c, m, hax, hby, hrel, hrf, hedge⟩⟩ := e
  · exact .single ⟨x, y, hx, hy, lt, Or.inl hpo⟩
  · exact SyncEdge.hb_of_readsFrom hedge (by simp [hx, hax]) (by simp [hy, hby]) hrel hrf

private theorem extSimpleHB_to_hb {l : Launch ExtCombinePC} {h : History} {p : Addr} {i j : Nat}
    (e : ExtSimpleHB l h p i j) : HB l h p i j := by
  induction e with
  | single d => exact extSimpleDirectHB_to_hb d
  | tail _ d ih => exact HB.trans ih (extSimpleDirectHB_to_hb d)

private theorem extSimpleDirectHB_append {l : Launch ExtCombinePC} {h : History} {p : Addr} {i j : Nat}
    (e : ExtSimpleDirectHB l h p i j) (occ : Occurrence) : ExtSimpleDirectHB l (h ++ [occ]) p i j := by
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

private theorem extSimpleHB_append {l : Launch ExtCombinePC} {h : History} {p : Addr} {i j : Nat}
    (e : ExtSimpleHB l h p i j) (occ : Occurrence) : ExtSimpleHB l (h ++ [occ]) p i j :=
  Relation.TransGen.mono (fun _ _ d => extSimpleDirectHB_append d occ) e

private theorem extGetElem?_snoc_cases {h : History} {occ z : Occurrence} {k : Nat}
    (hkz : (h ++ [occ])[k]? = some z) :
    (k < h.length ∧ h[k]? = some z) ∨ (k = h.length ∧ z = occ) := by
  by_cases hlt : k < h.length
  · exact Or.inl ⟨hlt, by rwa [List.getElem?_append_left hlt] at hkz⟩
  · have hbound := (List.getElem?_eq_some_iff.mp hkz).1
    simp at hbound
    have heq : k = h.length := by omega
    subst heq; simp at hkz
    exact Or.inr ⟨rfl, hkz.symm⟩

private def ExtNoWriteAfter (h : History) (i : Nat) (q : Addr) : Prop :=
  ∀ k z, i < k → k < h.length → h[k]? = some z → ∀ kd m, z.access q kd m → kd.writes = false

private theorem extNoWriteAfter_append {h : History} {i : Nat} {q : Addr} {occ : Occurrence}
    (hnw : ExtNoWriteAfter h i q) (hocc : ∀ kd m, occ.access q kd m → kd.writes = false) :
    ExtNoWriteAfter (h ++ [occ]) i q := by
  intro k z hik hk hkz kd m hacc
  rcases extGetElem?_snoc_cases hkz with ⟨hlt, hkz'⟩ | ⟨_, rfl⟩
  · exact hnw k z hik hlt hkz' kd m hacc
  · exact hocc kd m hacc

private theorem extNoWriteAfter_self (h : History) (occ : Occurrence) (q : Addr) :
    ExtNoWriteAfter (h ++ [occ]) h.length q := by
  intro k _ hik hk; simp at hk; omega

private theorem extSimpleHB_po {l : Launch ExtCombinePC} {h : History} {p : Addr} {i : Nat} {a : Agent}
    {x y : Occurrence} (hi : i < h.length) (hx : h[i]? = some x)
    (hxa : x.program? = some a) (hya : y.program? = some a) :
    ExtSimpleHB l (h ++ [y]) p i h.length :=
  .single ⟨x, y, by rw [List.getElem?_append_left hi]; exact hx, by simp, hi, Or.inl ⟨a, hxa, hya⟩⟩

private theorem extSimpleHB_sync {l : Launch ExtCombinePC} {h : History} {p q : Addr} {i : Nat}
    {a b : Agent} {mRel : Mode} {evRel evAcq : Event} {x y : Occurrence}
    (hi : i < h.length) (hx : h[i]? = some x)
    (hxe : x.event? = some (a, evRel)) (hye : y.event? = some (b, evAcq))
    (hrel : evRel.releaseOf? = some (.word q, mRel))
    (hnw : ExtNoWriteAfter h i q)
    (hedge : SyncEdge l.reach p (a, evRel) (b, evAcq)) :
    ExtSimpleHB l (h ++ [y]) p i h.length := by
  refine .single ⟨x, y, by rw [List.getElem?_append_left hi]; exact hx, by simp, hi,
    Or.inr ⟨(a, evRel), (b, evAcq), .word q, mRel, hxe, hye, hrel, ?_, hedge⟩⟩
  refine ⟨hi, fun k z hik hkj hkz => ?_, by simp [Counter.IsBarrier]⟩
  rw [List.getElem?_append_left hkj] at hkz
  intro kd m hacc hw
  have hf := hnw k z hik hkj hkz kd m hacc
  rw [hf] at hw; cases hw

private theorem extSyncEdge_sys {p q : Addr} {a b : Agent} {bound : Nat} :
    SyncEdge .global p
      (a, .access .store q (.atomic .sys .release))
      (b, .wait (.word q) .ge bound (.atomic .sys .acquire)) :=
  ⟨.word q, .atomic .sys .release, .atomic .sys .acquire, rfl, rfl,
    ⟨rfl, rfl, trivial, trivial⟩⟩

private theorem extSyncEdge_cta {p q : Addr} {a b : Agent} {c : Cta} {bound : Nat}
    (ha : a.cta? = some c) (hb : b.cta? = some c) :
    SyncEdge .global p
      (a, .access .store q (.atomic .cta .release))
      (b, .wait (.word q) .ge bound (.atomic .cta .acquire)) :=
  ⟨.word q, .atomic .cta .release, .atomic .cta .acquire, rfl, rfl,
    ⟨rfl, rfl, ⟨by simp [ha], ha.trans hb.symm⟩, ⟨by simp [ha], ha.trans hb.symm⟩⟩⟩

private theorem extSlot_ne_mod {cap a b : Nat} (hcap : 0 < cap) (hab : a < b) (hba : b < a + cap) :
    a % cap ≠ b % cap :=
  fun h => slot_ne cap hcap hab hba (Fin.ext h)

/-- Five-way classification of every memory access in the repaired extended S4 launch (`hr = false`, `cp = false`). -/
private inductive ExtAccessClass (E : ExtendedCombineParams) (occ : Occurrence)
    (p : Addr) (kd : AccessKind) (m : Mode) : Prop where
  | readOnly (hreg : p.region = "x" ∨ p.region = "send_head") (hnw : kd.writes = false)
  | sysSync (hreg : p.region = "channel_tail_idx" ∨ p.region = "channel_head_idx")
      (o : MemOrder) (hm : m = .atomic .sys o)
  | ctaSync (c : Fin E.numChannels) (s : Fin E.n)
      (hreg : p.region = "shared_channel_tail_idx" ∨ p.region = "warp_channel_head_idx")
      (hsp : p.space = .shared (extRecvCta c.val s.val))
      (hcta : occ.owner.cta? = some (extRecvCta c.val s.val))
      (o : MemOrder) (hm : m = .atomic .cta o)
  | recvOut (s : Fin E.n) (t : Fin E.T) (h : Fin E.hidden)
      (hp : p = extRecvOut E.hidden s.val t.val h.val)
      (hprog : occ.program? = some (extRedAgent (E.tokenChannel t).val s.val
        (E.tokenWarp (E.tokenChannel t) t.val).val))
  | slot (c : Fin E.numChannels) (s d : Fin E.n) (sl : Fin E.cap) (h : Fin E.hidden)
      (hp : p = extChannelSlot E.cap E.hidden c.val s.val d.val sl.val h.val)
      (hm : m = .plain)
      (hprog : (occ.program? = some (extSenderAgent c.val s.val d.val) ∧ kd = .store) ∨
        (∃ w : Fin E.numRedWarps, occ.program? = some (extRedAgent c.val s.val w.val) ∧ kd = .load))

private def ExtAccessWellTyped (E : ExtendedCombineParams) (occ : Occurrence) : Prop :=
  ∀ p kd m, occ.access p kd m → ExtAccessClass E occ p kd m

private def senderAt (E : ExtendedCombineParams) (c : Fin E.numChannels) (s d : Fin E.n)
    (cfg : Config ExtCombinePC) (ph : ExtSenderPhase) : Prop :=
  cfg.pc (extSenderAgent c.val s.val d.val) = some (.ready (.sender ph)) ∨
  (cfg.pc (extSenderAgent c.val s.val d.val) = (extSenderNext E c s d ph).cursor ∧
    senderWaitingGuard E c s d ph)

private def coordAt (E : ExtendedCombineParams) (c : Fin E.numChannels) (s d : Fin E.n)
    (cfg : Config ExtCombinePC) (ph : ExtCoordPhase) : Prop :=
  cfg.pc (extCoordAgent c.val s.val d.val) = some (.ready (.coord ph)) ∨
  (cfg.pc (extCoordAgent c.val s.val d.val) = (extCoordNext E false false c s d ph).cursor ∧
    coordWaitingGuard E c s d ph)

private def redAt (E : ExtendedCombineParams) (c : Fin E.numChannels) (s : Fin E.n)
    (w : Fin E.numRedWarps) (cfg : Config ExtCombinePC) (ph : ExtRedPhase) : Prop :=
  cfg.pc (extRedAgent c.val s.val w.val) = some (.ready (.red ph)) ∨
  (cfg.pc (extRedAgent c.val s.val w.val) = (extRedNext E false c s w ph).cursor ∧
    redWaitingGuard E c ph)

/-- Compact N-agent happens-before invariant for the repaired extended launch (`extendedCombineS4Launch E`).
Uses exact `mHead ≤ r < thr` (forward) and `mST ≤ k < thr + cap` (backward) range guards. -/
private structure ExtHBInv (E : ExtendedCombineParams) (cfg : Config ExtCombinePC) : Prop where
  wellTyped : ∀ (k : Nat) (occ : Occurrence), cfg.history[k]? = some occ → ExtAccessWellTyped E occ
  slotOrd : ∀ (c : Fin E.numChannels) (s d : Fin E.n) (sl : Fin E.cap) (h : Fin E.hidden)
      (i j : Nat) (x y : Occurrence) kd1 kd2 m1 m2,
      i < j → cfg.history[i]? = some x → cfg.history[j]? = some y →
      x.access (extChannelSlot E.cap E.hidden c.val s.val d.val sl.val h.val) kd1 m1 →
      y.access (extChannelSlot E.cap E.hidden c.val s.val d.val sl.val h.val) kd2 m2 →
      (kd1.writes = true ∨ kd2.writes = true) →
      ExtSimpleHB (extendedCombineS4Launch E) cfg.history
        (extChannelSlot E.cap E.hidden c.val s.val d.val sl.val h.val) i j
  noReadBefore : ∀ (c : Fin E.numChannels) (s d : Fin E.n) (w : Fin E.numRedWarps)
      (k : Nat) (h : Fin E.hidden),
      readNatCell (cfg.mem.cell (extSharedTail c.val s.val d.val)) ≤ k →
      k < E.cap →
      ∀ (j : Nat) (y : Occurrence) kd mo, cfg.history[j]? = some y →
        y.program? = some (extRedAgent c.val s.val w.val) →
        ¬ y.access (extChannelSlot E.cap E.hidden c.val s.val d.val (k % E.cap) h.val) kd mo
  tailHB : ∀ (c : Fin E.numChannels) (s d : Fin E.n),
      0 < readNatCell (cfg.mem.cell (extChannelTail c.val s.val d.val)) →
      ∃ i < cfg.history.length, ∃ x : Occurrence, cfg.history[i]? = some x ∧
        x.event? = some (extSenderAgent c.val s.val d.val,
          .access .store (extChannelTail c.val s.val d.val) (.atomic .sys .release)) ∧
        ExtNoWriteAfter cfg.history i (extChannelTail c.val s.val d.val) ∧
        ∀ (r : Nat) (h : Fin E.hidden),
          readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val)) ≤ r →
          r < readNatCell (cfg.mem.cell (extChannelTail c.val s.val d.val)) →
          ∀ (j : Nat) (y : Occurrence) kd mo, cfg.history[j]? = some y →
            y.program? = some (extSenderAgent c.val s.val d.val) →
            y.access (extChannelSlot E.cap E.hidden c.val s.val d.val (r % E.cap) h.val) kd mo →
            ExtSimpleHB (extendedCombineS4Launch E) cfg.history
              (extChannelSlot E.cap E.hidden c.val s.val d.val (r % E.cap) h.val) j i
  coordTailHB : ∀ (c : Fin E.numChannels) (s d : Fin E.n) (b : Nat),
      coordAt E c s d cfg (.pubShared b) →
      ∃ i < cfg.history.length, ∃ x : Occurrence, cfg.history[i]? = some x ∧
        x.program? = some (extCoordAgent c.val s.val d.val) ∧
        ∀ (r : Nat) (h : Fin E.hidden),
          readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val)) ≤ r →
          r < E.chChunkEnd c s d b →
          ∀ (j : Nat) (y : Occurrence) kd mo, cfg.history[j]? = some y →
            y.program? = some (extSenderAgent c.val s.val d.val) →
            y.access (extChannelSlot E.cap E.hidden c.val s.val d.val (r % E.cap) h.val) kd mo →
            ExtSimpleHB (extendedCombineS4Launch E) cfg.history
              (extChannelSlot E.cap E.hidden c.val s.val d.val (r % E.cap) h.val) j i
  sharedTailHB : ∀ (c : Fin E.numChannels) (s d : Fin E.n),
      0 < readNatCell (cfg.mem.cell (extSharedTail c.val s.val d.val)) →
      ∃ i < cfg.history.length, ∃ x : Occurrence, cfg.history[i]? = some x ∧
        x.event? = some (extCoordAgent c.val s.val d.val,
          .access .store (extSharedTail c.val s.val d.val) (.atomic .cta .release)) ∧
        ExtNoWriteAfter cfg.history i (extSharedTail c.val s.val d.val) ∧
        ∀ (r : Nat) (h : Fin E.hidden),
          readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val)) ≤ r →
          r < readNatCell (cfg.mem.cell (extSharedTail c.val s.val d.val)) →
          ∀ (j : Nat) (y : Occurrence) kd mo, cfg.history[j]? = some y →
            y.program? = some (extSenderAgent c.val s.val d.val) →
            y.access (extChannelSlot E.cap E.hidden c.val s.val d.val (r % E.cap) h.val) kd mo →
            ExtSimpleHB (extendedCombineS4Launch E) cfg.history
              (extChannelSlot E.cap E.hidden c.val s.val d.val (r % E.cap) h.val) j i
  redWaitHB : ∀ (c : Fin E.numChannels) (s d : Fin E.n) (w : Fin E.numRedWarps) (sl : Fin E.cap),
      (∃ t h0 acc sh e, h0 < E.hidden ∧ e.toNat % E.cap = sl.val ∧ redAt E c s w cfg (.loadSlot t d.val h0 acc sh e)) →
      ∃ i < cfg.history.length, ∃ x : Occurrence, cfg.history[i]? = some x ∧
        x.program? = some (extRedAgent c.val s.val w.val) ∧
        ∀ (h : Fin E.hidden) (j : Nat) (y : Occurrence) kd mo, cfg.history[j]? = some y →
          y.program? = some (extSenderAgent c.val s.val d.val) →
          y.access (extChannelSlot E.cap E.hidden c.val s.val d.val sl.val h.val) kd mo →
          ExtSimpleHB (extendedCombineS4Launch E) cfg.history
            (extChannelSlot E.cap E.hidden c.val s.val d.val sl.val h.val) j i
  warpHeadHB : ∀ (c : Fin E.numChannels) (s d : Fin E.n) (w : Fin E.numRedWarps),
      0 < readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d.val)) →
      ∃ i < cfg.history.length, ∃ x : Occurrence, cfg.history[i]? = some x ∧
        x.event? = some (extRedAgent c.val s.val w.val,
          .access .store (extWarpHead c.val s.val w.val d.val) (.atomic .cta .release)) ∧
        ExtNoWriteAfter cfg.history i (extWarpHead c.val s.val w.val d.val) ∧
        ∀ (k : Nat) (h : Fin E.hidden),
          readNatCell (cfg.mem.cell (extSharedTail c.val s.val d.val)) ≤ k →
          k < readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d.val)) + E.cap →
          ∀ (j : Nat) (y : Occurrence) kd mo, cfg.history[j]? = some y →
            y.program? = some (extRedAgent c.val s.val w.val) →
            y.access (extChannelSlot E.cap E.hidden c.val s.val d.val (k % E.cap) h.val) kd mo →
            ExtSimpleHB (extendedCombineS4Launch E) cfg.history
              (extChannelSlot E.cap E.hidden c.val s.val d.val (k % E.cap) h.val) j i
  coordHeadHB : ∀ (c : Fin E.numChannels) (s d : Fin E.n) (b : Nat) (w : Fin E.numRedWarps),
      ((∃ w0, w.val < w0 ∧ coordAt E c s d cfg (.waitWarpHead b w0)) ∨
       coordAt E c s d cfg (.pubHead b)) →
      ∃ i < cfg.history.length, ∃ x : Occurrence, cfg.history[i]? = some x ∧
        x.program? = some (extCoordAgent c.val s.val d.val) ∧
        ∀ (k : Nat) (h : Fin E.hidden),
          readNatCell (cfg.mem.cell (extSharedTail c.val s.val d.val)) ≤ k →
          k < E.chTargetHead c s d b + E.cap →
          ∀ (j : Nat) (y : Occurrence) kd mo, cfg.history[j]? = some y →
            y.program? = some (extRedAgent c.val s.val w.val) →
            y.access (extChannelSlot E.cap E.hidden c.val s.val d.val (k % E.cap) h.val) kd mo →
            ExtSimpleHB (extendedCombineS4Launch E) cfg.history
              (extChannelSlot E.cap E.hidden c.val s.val d.val (k % E.cap) h.val) j i
  headHB : ∀ (c : Fin E.numChannels) (s d : Fin E.n),
      0 < readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val)) →
      ∃ i < cfg.history.length, ∃ x : Occurrence, cfg.history[i]? = some x ∧
        x.event? = some (extCoordAgent c.val s.val d.val,
          .access .store (extChannelHead c.val s.val d.val) (.atomic .sys .release)) ∧
        ExtNoWriteAfter cfg.history i (extChannelHead c.val s.val d.val) ∧
        ∀ (w : Fin E.numRedWarps) (k : Nat) (h : Fin E.hidden),
          readNatCell (cfg.mem.cell (extSharedTail c.val s.val d.val)) ≤ k →
          k < readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val)) + E.cap →
          ∀ (j : Nat) (y : Occurrence) kd mo, cfg.history[j]? = some y →
            y.program? = some (extRedAgent c.val s.val w.val) →
            y.access (extChannelSlot E.cap E.hidden c.val s.val d.val (k % E.cap) h.val) kd mo →
            ExtSimpleHB (extendedCombineS4Launch E) cfg.history
              (extChannelSlot E.cap E.hidden c.val s.val d.val (k % E.cap) h.val) j i
  senderWaitHB : ∀ (c : Fin E.numChannels) (s d : Fin E.n) (b : Nat),
      E.cap < E.chChunkEnd c s d b →
      ((∃ k h0, senderAt E c s d cfg (.loadSrc b k h0)) ∨
       (∃ k h0 val, senderAt E c s d cfg (.storeSlot b k h0 val)) ∨
       senderAt E c s d cfg (.pubTail b)) →
      ∃ i < cfg.history.length, ∃ x : Occurrence, cfg.history[i]? = some x ∧
        x.program? = some (extSenderAgent c.val s.val d.val) ∧
        ∀ (w : Fin E.numRedWarps) (k : Nat) (h : Fin E.hidden),
          b * E.chunk ≤ k → k < E.chChunkEnd c s d b →
          ∀ (j : Nat) (y : Occurrence) kd mo, cfg.history[j]? = some y →
            y.program? = some (extRedAgent c.val s.val w.val) →
            y.access (extChannelSlot E.cap E.hidden c.val s.val d.val (k % E.cap) h.val) kd mo →
            ExtSimpleHB (extendedCombineS4Launch E) cfg.history
              (extChannelSlot E.cap E.hidden c.val s.val d.val (k % E.cap) h.val) j i

private theorem extHBInv_initial (E : ExtendedCombineParams) (σ₀ : DistState)
    (hAN : ExtAfterNotifyS4 E σ₀) (hST : ExtStartS4 E σ₀) :
    ExtHBInv E ((extendedCombineS4Launch E).initial σ₀) where
  wellTyped _ _ h := by simp [Launch.initial] at h
  slotOrd _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ h := by simp [Launch.initial] at h
  noReadBefore _ _ _ _ _ _ _ _ _ _ _ _ h := by simp [Launch.initial] at h
  tailHB c s d h := by simp [Launch.initial, hAN.tail] at h
  coordTailHB c s d b h := by
    have hDiv : (2 * c.val + 1) / 2 < E.numChannels := by rw [two_mul_add_one_div_two]; exact c.isLt
    have hFin : (⟨(2 * c.val + 1) / 2, hDiv⟩ : Fin E.numChannels) = c := fin_two_mul_add_one_div_two c
    rcases h with hR | ⟨hW, _⟩
    · simp [Launch.initial, extendedCombineS4Launch, extendedCombineS4LaunchWith, extendedCombineStart,
        extCoordAgent, extRecvCta, Nat.mul_add_mod_self_left, hDiv, hFin, s.isLt, d.isLt] at hR
    · simp [Launch.initial, extendedCombineS4Launch, extendedCombineS4LaunchWith, extendedCombineStart,
        extCoordAgent, extRecvCta, Nat.mul_add_mod_self_left, hDiv, hFin, s.isLt, d.isLt,
        extCoordNext, Next.cursor] at hW
  sharedTailHB c s d h := by simp [Launch.initial, hST.sharedTail] at h
  redWaitHB c s d w sl h := by
    rcases h with ⟨t, h0, acc, sh, e, _, _, hR | ⟨hW, _⟩⟩
    · have hDiv : (2 * c.val + 1) / 2 < E.numChannels := by rw [two_mul_add_one_div_two]; exact c.isLt
      have hFin : (⟨(2 * c.val + 1) / 2, hDiv⟩ : Fin E.numChannels) = c := fin_two_mul_add_one_div_two c
      simp only [Launch.initial, extendedCombineS4Launch, extendedCombineS4LaunchWith, extendedCombineStart,
        extRedAgent, extRecvCta, Nat.mul_add_mod_self_left, show (1 : Nat) % 2 = 0 ↔ False from by decide,
        ↓reduceIte, hDiv, ↓reduceDIte, s.isLt, w.isLt, and_self, hFin] at hR
      split_ifs at hR <;> simp at hR
    · have hDiv : (2 * c.val + 1) / 2 < E.numChannels := by rw [two_mul_add_one_div_two]; exact c.isLt
      have hFin : (⟨(2 * c.val + 1) / 2, hDiv⟩ : Fin E.numChannels) = c := fin_two_mul_add_one_div_two c
      simp only [Launch.initial, extendedCombineS4Launch, extendedCombineS4LaunchWith, extendedCombineStart,
        extRedAgent, extRecvCta, Nat.mul_add_mod_self_left, show (1 : Nat) % 2 = 0 ↔ False from by decide,
        ↓reduceIte, hDiv, ↓reduceDIte, s.isLt, w.isLt, and_self, hFin, extRedNext, Next.cursor] at hW
      split_ifs at hW <;> simp at hW
  warpHeadHB c s d w h := by simp [Launch.initial, hST.warpHead] at h
  coordHeadHB c s d b w h := by
    have hDiv : (2 * c.val + 1) / 2 < E.numChannels := by rw [two_mul_add_one_div_two]; exact c.isLt
    have hFin : (⟨(2 * c.val + 1) / 2, hDiv⟩ : Fin E.numChannels) = c := fin_two_mul_add_one_div_two c
    rcases h with ⟨w0, _, hR | ⟨hW, _⟩⟩ | (hR | ⟨hW, _⟩)
    all_goals simp [Launch.initial, extendedCombineS4Launch, extendedCombineS4LaunchWith, extendedCombineStart,
      extCoordAgent, extRecvCta, Nat.mul_add_mod_self_left, hDiv, hFin, s.isLt, d.isLt,
      extCoordNext, Next.cursor] at *
  headHB c s d h := by simp [Launch.initial, hAN.head] at h
  senderWaitHB c s d b _ h := by
    rcases h with ⟨k, h0, hR | ⟨hW, _⟩⟩ | ⟨k, h0, val, hR | ⟨hW, _⟩⟩ | (hR | ⟨hW, _⟩)
    all_goals simp [Launch.initial, extendedCombineS4Launch, extendedCombineS4LaunchWith, extendedCombineStart,
      extSenderAgent, extSendCta, c.isLt, s.isLt, d.isLt, extSenderNext, Next.cursor] at *

private theorem extWellTyped_snoc {E : ExtendedCombineParams} {h : History} {occ : Occurrence}
    (H : ∀ (k : Nat) (x : Occurrence), h[k]? = some x → ExtAccessWellTyped E x) (hocc : ExtAccessWellTyped E occ) :
    ∀ (k : Nat) (x : Occurrence), (h ++ [occ])[k]? = some x → ExtAccessWellTyped E x := by
  intro k x hkx
  rcases extGetElem?_snoc_cases hkx with ⟨_, hkx'⟩ | ⟨_, rfl⟩
  · exact H k x hkx'
  · exact hocc

private theorem extSlotOrd_noAccess {l : Launch ExtCombinePC} {h : History} {p : Addr} {occ : Occurrence}
    (H : ∀ i j x y kd1 kd2 m1 m2, i < j → h[i]? = some x → h[j]? = some y →
      x.access p kd1 m1 → y.access p kd2 m2 → (kd1.writes = true ∨ kd2.writes = true) → ExtSimpleHB l h p i j)
    (hno : ∀ kd m, ¬ occ.access p kd m) :
    ∀ i j x y kd1 kd2 m1 m2, i < j → (h ++ [occ])[i]? = some x → (h ++ [occ])[j]? = some y →
      x.access p kd1 m1 → y.access p kd2 m2 → (kd1.writes = true ∨ kd2.writes = true) →
      ExtSimpleHB l (h ++ [occ]) p i j := by
  intro i j x y kd1 kd2 m1 m2 hlt hix hjy hx hy hw
  rcases extGetElem?_snoc_cases hix with ⟨_, hix'⟩ | ⟨_, rfl⟩
  · rcases extGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
    · exact extSimpleHB_append (H i j x y kd1 kd2 m1 m2 hlt hix' hjy' hx hy hw) occ
    · exact absurd hy (hno kd2 m2)
  · exact absurd hx (hno kd1 m1)

private theorem extSlotOrd_extend {l : Launch ExtCombinePC} {h : History} {p : Addr} {occ : Occurrence}
    (H : ∀ i j x y kd1 kd2 m1 m2, i < j → h[i]? = some x → h[j]? = some y →
      x.access p kd1 m1 → y.access p kd2 m2 → (kd1.writes = true ∨ kd2.writes = true) → ExtSimpleHB l h p i j)
    (hext : ∀ k x kd1 kd2 m1 m2, h[k]? = some x → x.access p kd1 m1 → occ.access p kd2 m2 →
      (kd1.writes = true ∨ kd2.writes = true) → ExtSimpleHB l (h ++ [occ]) p k h.length) :
    ∀ i j x y kd1 kd2 m1 m2, i < j → (h ++ [occ])[i]? = some x → (h ++ [occ])[j]? = some y →
      x.access p kd1 m1 → y.access p kd2 m2 → (kd1.writes = true ∨ kd2.writes = true) →
      ExtSimpleHB l (h ++ [occ]) p i j := by
  intro i j x y kd1 kd2 m1 m2 hlt hix hjy hx hy hw
  rcases extGetElem?_snoc_cases hix with ⟨_, hix'⟩ | ⟨rfl, _⟩
  · rcases extGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨rfl, rfl⟩
    · exact extSimpleHB_append (H i j x y kd1 kd2 m1 m2 hlt hix' hjy' hx hy hw) occ
    · exact hext i x kd1 kd2 m1 m2 hix' hx hy hw
  · rcases extGetElem?_snoc_cases hjy with ⟨hj, _⟩ | ⟨rfl, _⟩ <;> omega

/-! ### Helper: `ExtHBInv` frame for neutral steps and per-field preservation -/

private theorem extHBInv_frame_neutral {E : ExtendedCombineParams} {cfg cfg' : Config ExtCombinePC}
    {occ : Occurrence} (H : ExtHBInv E cfg)
    (hhist : cfg'.history = cfg.history ++ [occ])
    (hwt : ExtAccessWellTyped E occ)
    (hnoSlot : ∀ (c : Fin E.numChannels) (s d : Fin E.n) (sl : Fin E.cap) (h : Fin E.hidden) kd mo,
      ¬ occ.access (extChannelSlot E.cap E.hidden c.val s.val d.val sl.val h.val) kd mo)
    (hnoSync : ∀ (c : Fin E.numChannels) (s d : Fin E.n) (w : Fin E.numRedWarps) kd mo,
      (occ.access (extChannelTail c.val s.val d.val) kd mo → kd.writes = false) ∧
      (occ.access (extSharedTail c.val s.val d.val) kd mo → kd.writes = false) ∧
      (occ.access (extWarpHead c.val s.val w.val d.val) kd mo → kd.writes = false) ∧
      (occ.access (extChannelHead c.val s.val d.val) kd mo → kd.writes = false))
    (hmEq : ∀ (c : Fin E.numChannels) (s d : Fin E.n) (w : Fin E.numRedWarps),
      cfg'.mem.cell (extChannelTail c.val s.val d.val) = cfg.mem.cell (extChannelTail c.val s.val d.val) ∧
      cfg'.mem.cell (extSharedTail c.val s.val d.val) = cfg.mem.cell (extSharedTail c.val s.val d.val) ∧
      cfg'.mem.cell (extWarpHead c.val s.val w.val d.val) = cfg.mem.cell (extWarpHead c.val s.val w.val d.val) ∧
      cfg'.mem.cell (extChannelHead c.val s.val d.val) = cfg.mem.cell (extChannelHead c.val s.val d.val))
    (hCT : ∀ c s d b, coordAt E c s d cfg' (.pubShared b) → coordAt E c s d cfg (.pubShared b))
    (hRW : ∀ (c : Fin E.numChannels) (s d : Fin E.n) (w : Fin E.numRedWarps) (sl : Fin E.cap),
      (∃ t h0 acc sh e, h0 < E.hidden ∧ e.toNat % E.cap = sl.val ∧ redAt E c s w cfg' (.loadSlot t d.val h0 acc sh e)) →
      (∃ t h0 acc sh e, h0 < E.hidden ∧ e.toNat % E.cap = sl.val ∧ redAt E c s w cfg (.loadSlot t d.val h0 acc sh e)))
    (hCH : ∀ (c : Fin E.numChannels) (s d : Fin E.n) (b : Nat) (w : Fin E.numRedWarps),
      ((∃ w0, w.val < w0 ∧ coordAt E c s d cfg' (.waitWarpHead b w0)) ∨ coordAt E c s d cfg' (.pubHead b)) →
      ((∃ w0, w.val < w0 ∧ coordAt E c s d cfg (.waitWarpHead b w0)) ∨ coordAt E c s d cfg (.pubHead b)))
    (hSW : ∀ c s d b,
      ((∃ k h0, senderAt E c s d cfg' (.loadSrc b k h0)) ∨ (∃ k h0 val, senderAt E c s d cfg' (.storeSlot b k h0 val)) ∨
       senderAt E c s d cfg' (.pubTail b)) →
      ((∃ k h0, senderAt E c s d cfg (.loadSrc b k h0)) ∨ (∃ k h0 val, senderAt E c s d cfg (.storeSlot b k h0 val)) ∨
       senderAt E c s d cfg (.pubTail b))) :
    ExtHBInv E cfg' := by
  have w0 : Fin E.numRedWarps := ⟨0, E.hRedWarps⟩
  refine {
    wellTyped := hhist ▸ extWellTyped_snoc H.wellTyped hwt
    slotOrd := fun c s d sl h => hhist ▸ extSlotOrd_noAccess (H.slotOrd c s d sl h) (hnoSlot c s d sl h)
    noReadBefore := fun c s d w k h hST hk j y kd mo hjy hp ha => by
      rw [hhist] at hjy; rw [(hmEq c s d w).2.1] at hST
      rcases extGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
      · exact H.noReadBefore c s d w k h hST hk j y kd mo hjy' hp ha
      · exact hnoSlot c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h kd mo ha
    tailHB := fun c s d hpos => by
      rw [(hmEq c s d w0).1] at hpos ⊢; rw [(hmEq c s d w0).2.2.2, hhist]
      obtain ⟨i, hi, x, hix, hev, hnw, hhb⟩ := H.tailHB c s d hpos
      refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hev,
        extNoWriteAfter_append hnw (fun kd mo ha => (hnoSync c s d w0 kd mo).1 ha),
        fun r h hH hT j y kd mo hjy hp ha => ?_⟩
      rcases extGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
      · exact extSimpleHB_append (hhb r h hH hT j y kd mo hjy' hp ha) occ
      · exact absurd ha (hnoSlot c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h kd mo)
    coordTailHB := fun c s d b hC => by
      rw [(hmEq c s d w0).2.2.2, hhist]
      obtain ⟨i, hi, x, hix, hp, hhb⟩ := H.coordTailHB c s d b (hCT c s d b hC)
      refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hp,
        fun r h hH hE j y kd mo hjy hp' ha => ?_⟩
      rcases extGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
      · exact extSimpleHB_append (hhb r h hH hE j y kd mo hjy' hp' ha) occ
      · exact absurd ha (hnoSlot c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h kd mo)
    sharedTailHB := fun c s d hpos => by
      rw [(hmEq c s d w0).2.1] at hpos ⊢; rw [(hmEq c s d w0).2.2.2, hhist]
      obtain ⟨i, hi, x, hix, hev, hnw, hhb⟩ := H.sharedTailHB c s d hpos
      refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hev,
        extNoWriteAfter_append hnw (fun kd mo ha => (hnoSync c s d w0 kd mo).2.1 ha),
        fun r h hH hST j y kd mo hjy hp ha => ?_⟩
      rcases extGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
      · exact extSimpleHB_append (hhb r h hH hST j y kd mo hjy' hp ha) occ
      · exact absurd ha (hnoSlot c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h kd mo)
    redWaitHB := fun c s d w sl hR => by
      rw [hhist]
      obtain ⟨i, hi, x, hix, hp, hhb⟩ := H.redWaitHB c s d w sl (hRW c s d w sl hR)
      refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hp,
        fun h j y kd mo hjy hp' ha => ?_⟩
      rcases extGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
      · exact extSimpleHB_append (hhb h j y kd mo hjy' hp' ha) occ
      · exact absurd ha (hnoSlot c s d sl h kd mo)
    warpHeadHB := fun c s d w hpos => by
      rw [(hmEq c s d w).2.2.1] at hpos ⊢; rw [(hmEq c s d w).2.1, hhist]
      obtain ⟨i, hi, x, hix, hev, hnw, hhb⟩ := H.warpHeadHB c s d w hpos
      refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hev,
        extNoWriteAfter_append hnw (fun kd mo ha => (hnoSync c s d w kd mo).2.2.1 ha),
        fun k h hST hWH j y kd mo hjy hp ha => ?_⟩
      rcases extGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
      · exact extSimpleHB_append (hhb k h hST hWH j y kd mo hjy' hp ha) occ
      · exact absurd ha (hnoSlot c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h kd mo)
    coordHeadHB := fun c s d b w hC => by
      rw [(hmEq c s d w).2.1, hhist]
      obtain ⟨i, hi, x, hix, hp, hhb⟩ := H.coordHeadHB c s d b w (hCH c s d b w hC)
      refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hp,
        fun k h hST hT j y kd mo hjy hp' ha => ?_⟩
      rcases extGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
      · exact extSimpleHB_append (hhb k h hST hT j y kd mo hjy' hp' ha) occ
      · exact absurd ha (hnoSlot c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h kd mo)
    headHB := fun c s d hpos => by
      rw [(hmEq c s d w0).2.2.2] at hpos ⊢; rw [(hmEq c s d w0).2.1, hhist]
      obtain ⟨i, hi, x, hix, hev, hnw, hhb⟩ := H.headHB c s d hpos
      refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hev,
        extNoWriteAfter_append hnw (fun kd mo ha => (hnoSync c s d w0 kd mo).2.2.2 ha),
        fun w k h hST hH j y kd mo hjy hp ha => ?_⟩
      rcases extGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
      · exact extSimpleHB_append (hhb w k h hST hH j y kd mo hjy' hp ha) occ
      · exact absurd ha (hnoSlot c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h kd mo)
    senderWaitHB := fun c s d b hcapB hS => by
      rw [hhist]
      obtain ⟨i, hi, x, hix, hp, hhb⟩ := H.senderWaitHB c s d b hcapB (hSW c s d b hS)
      refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hp,
        fun w k h hk1 hk2 j y kd mo hjy hp' ha => ?_⟩
      rcases extGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
      · exact extSimpleHB_append (hhb w k h hk1 hk2 j y kd mo hjy' hp' ha) occ
      · exact absurd ha (hnoSlot c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h kd mo)
  }

set_option maxHeartbeats 600000 in
/-- `step.segment` preserves `ExtHBInv`. -/
private theorem extHBInv_step_segment {E : ExtendedCombineParams}
    {back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)} {σ₀ : DistState}
    {cfg : Config ExtCombinePC} {a : Agent} {pc : ExtCombinePC} {seg : Segment} {mem : DistState}
    (inv : ExtExecInv E back false false σ₀ cfg) (H : ExtHBInv E cfg)
    (atPC : cfg.pc a = some (.ready pc))
    (hseg : seg = ((extendedCombineS4Launch E).program a).segment pc)
    (hmem : seg.run cfg.mem = some mem) :
    ExtHBInv E
      { mem := mem
        history := cfg.history ++ [.segment a (seg.reads cfg.mem) (seg.writes cfg.mem)]
        pending := cfg.pending
        pc := Function.update cfg.pc a (((extendedCombineS4Launch E).program a).next pc cfg.mem).cursor } := by
  have hIdle : seg = Protocol.idleSegment a := by rw [hseg]; rfl
  subst hIdle
  simp only [Protocol.idleSegment, Option.some.injEq] at hmem; subst hmem
  have hNoAcc : ∀ p kd mo, ¬ (Occurrence.segment a (Protocol.idleSegment a |>.reads cfg.mem)
      (Protocol.idleSegment a |>.writes cfg.mem)).access p kd mo := by
    intro p kd mo ha; cases kd <;> cases mo <;> simp [Occurrence.access, Protocol.idleSegment] at ha
  refine extHBInv_frame_neutral H rfl
    (fun p kd mo ha => absurd ha (hNoAcc p kd mo))
    (fun _ _ _ _ _ kd mo ha => hNoAcc _ kd mo ha)
    (fun _ _ _ _ kd mo => ⟨fun ha => absurd ha (hNoAcc _ kd mo), fun ha => absurd ha (hNoAcc _ kd mo),
      fun ha => absurd ha (hNoAcc _ kd mo), fun ha => absurd ha (hNoAcc _ kd mo)⟩)
    (fun _ _ _ _ => ⟨rfl, rfl, rfl, rfl⟩) ?_ ?_ ?_ ?_
  -- hCT
  · intro c s d b hC
    by_cases hEq : extCoordAgent c.val s.val d.val = a
    · subst hEq
      have hDiv : (2 * c.val + 1) / 2 < E.numChannels := by rw [two_mul_add_one_div_two]; exact c.isLt
      have hFin : (⟨(2 * c.val + 1) / 2, hDiv⟩ : Fin E.numChannels) = c := fin_two_mul_add_one_div_two c
      have hNextEq : ((extendedCombineS4Launch E).program (extCoordAgent c.val s.val d.val)).next pc cfg.mem =
          match pc with | .coord ph => extCoordNext E false false c s d ph | _ => .finish := by
        cases pc <;> simp [extendedCombineS4Launch, extendedCombineS4LaunchWith, extendedCombineProgram,
          extCoordAgent, extRecvCta, Nat.mul_add_mod_self_left, hDiv, hFin, s.isLt, d.isLt]
      rcases hC with hR | ⟨hW, _⟩
      · simp only [Function.update_self, hNextEq] at hR
        cases pc with
        | sender _ | red _ => simp [Next.cursor] at hR
        | coord ph => cases ph with
          | waitTail _ => simp only [extCoordNext] at hR; split_ifs at hR <;> simp [Next.cursor] at hR
          | pubShared _ | waitWarpHead _ _ | pubHead _ => simp [extCoordNext, Next.cursor] at hR
      · simp only [Function.update_self, hNextEq] at hW
        cases pc with
        | sender _ | red _ => simp [extCoordNext, Next.cursor] at hW
        | coord ph => cases ph with
          | waitTail _ => simp only [extCoordNext] at hW; split_ifs at hW <;> simp [Next.cursor] at hW
          | waitWarpHead _ _ | pubHead _ => simp [extCoordNext, Next.cursor, extSharedTail, extChannelHead] at hW
          | pubShared b' =>
            simp only [extCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
            have hk := congrFun hW.2.2 []
            have hbEq : b' = b := by
              by_cases h1 : E.chChunkEnd c s d b' < E.chCount c s d <;>
              by_cases h2 : E.chChunkEnd c s d b < E.chCount c s d
              · simp only [h1, h2, ↓reduceIte, ExtCombinePC.coord.injEq, ExtCoordPhase.waitWarpHead.injEq] at hk; exact hk.1
              · simp [h1, h2] at hk
              · simp [h1, h2] at hk
              · simp only [h1, h2, ↓reduceIte, ExtCombinePC.coord.injEq, ExtCoordPhase.waitTail.injEq] at hk; omega
            subst hbEq; exact Or.inl atPC
    · simpa [coordAt, Function.update_of_ne hEq] using hC
  -- hRW
  · intro c s d w sl hR
    by_cases hEq : extRedAgent c.val s.val w.val = a
    · subst hEq
      have hDiv : (2 * c.val + 1) / 2 < E.numChannels := by rw [two_mul_add_one_div_two]; exact c.isLt
      have hFin : (⟨(2 * c.val + 1) / 2, hDiv⟩ : Fin E.numChannels) = c := fin_two_mul_add_one_div_two c
      have hNextEq : ((extendedCombineS4Launch E).program (extRedAgent c.val s.val w.val)).next pc cfg.mem =
          match pc with | .red ph => extRedNext E false c s w ph | _ => .finish := by
        cases pc <;> simp [extendedCombineS4Launch, extendedCombineS4LaunchWith, extendedCombineProgram,
          extRedAgent, extRecvCta, Nat.mul_add_mod_self_left, hDiv, hFin, s.isLt, w.isLt]
      rcases hR with ⟨t, h0, acc, sh, e, hh0, hSl, hRd | ⟨hW, _⟩⟩
      · simp only [Function.update_self, hNextEq] at hRd
        cases pc with
        | sender _ | coord _ => simp [Next.cursor] at hRd
        | red ph => cases ph with
          | loadSH _ _ _ _ | retireWH _ => simp only [extRedNext] at hRd; split_ifs at hRd <;> simp [Next.cursor] at hRd
          | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ _ | storeOut _ _ _ _ | storeWH _ _ _ => simp [extRedNext, Next.cursor] at hRd
      · simp only [Function.update_self, hNextEq] at hW
        cases pc with
        | sender _ | coord _ => simp [extRedNext, Next.cursor] at hW
        | red ph => cases ph with
          | loadSH _ _ _ _ =>
            simp only [extRedNext] at hW; split_ifs at hW <;> simp [Next.cursor] at hW
            all_goals try (have hReg := congrArg Addr.region hW.1; simp [extSendHeadAddr, extChannelSlot] at hReg)
          | retireWH _ => simp only [extRedNext] at hW; split_ifs at hW <;> simp [Next.cursor] at hW
          | waitST _ _ _ _ _ | storeOut _ _ _ _ | storeWH _ _ _ => simp [extRedNext, Next.cursor] at hW
          | loadSlot t' d0' h0' acc' sh' e' =>
            simp only [extRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
            have hEv := congrArg Emission.event hW.1
            simp only [Event.access.injEq] at hEv
            -- Extract `h0' < E.hidden` from `inv.red`!
            rcases inv.red c s w with ⟨oP, hpcI, _, _, hBody⟩
            have hoP : oP = some (.loadSlot t' d0' h0' acc' sh' e') := by
              cases oP with
              | none => rw [atPC] at hpcI; cases hpcI
              | some ph' =>
                rcases hpcI with h1 | ⟨h2, hG⟩
                · rw [atPC] at h1; simp only [Option.some.injEq, Cursor.ready.injEq, ExtCombinePC.red.injEq] at h1; rw [h1]
                · rw [atPC] at h2; cases ph' with
                  | loadSH _ _ _ _ => simp [redWaitingGuard] at hG; simp [extRedNext, hG.1, hG.2, Next.cursor] at h2
                  | retireWH _ => simp [redWaitingGuard] at hG; simp [extRedNext, hG, Next.cursor] at h2
                  | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ _ | storeOut _ _ _ _ | storeWH _ _ _ => simp [extRedNext, Next.cursor] at h2
            subst hoP
            have hh0' : h0' < E.hidden := hBody.2.2.1
            -- Also `h0 < E.hidden`? Wait: if `h0' < E.hidden` and `extChannelSlot ... d0' (e'.toNat % cap) h0' = extChannelSlot ... d.val (e.toNat % cap) h0`:
            -- If `h0 < E.hidden` is not known directly, notice `hW.2.2` says `kcont` agrees on `[none]`:
            -- Wait: if `h0 < E.hidden` vs `¬ h0 < E.hidden` — check `hW.1`: `offset` equality gives `((d0' * cap + e'%cap) * hidden + h0') = ((d.val * cap + e%cap) * hidden + h0)`!
            -- Wait: in `redWaitHB`, we can add `h0 < E.hidden` to the existential `∃ t h0 acc sh e, h0 < E.hidden ∧ ...`?
            -- Let's check: EVERY `loadSlot` in `ExtRedPCInv` has `h0 < E.hidden`! Adding `h0 < E.hidden` makes `extChannelSlot_inj` apply in 1 LINE!!
            have hInj := extChannelSlot_inj hh0' hh0 hEv.2.1
            obtain ⟨_, _, hdEq, hSlEq, _⟩ := hInj
            rw [hdEq] at atPC
            exact ⟨t', h0', acc', sh', e', hh0', hSlEq.trans hSl, Or.inl atPC⟩
    · simpa [redAt, Function.update_of_ne hEq] using hR
  -- hCH
  · intro c s d b w hC
    by_cases hEq : extCoordAgent c.val s.val d.val = a
    · subst hEq
      have hDiv : (2 * c.val + 1) / 2 < E.numChannels := by rw [two_mul_add_one_div_two]; exact c.isLt
      have hFin : (⟨(2 * c.val + 1) / 2, hDiv⟩ : Fin E.numChannels) = c := fin_two_mul_add_one_div_two c
      have hNextEq : ((extendedCombineS4Launch E).program (extCoordAgent c.val s.val d.val)).next pc cfg.mem =
          match pc with | .coord ph => extCoordNext E false false c s d ph | _ => .finish := by
        cases pc <;> simp [extendedCombineS4Launch, extendedCombineS4LaunchWith, extendedCombineProgram,
          extCoordAgent, extRecvCta, Nat.mul_add_mod_self_left, hDiv, hFin, s.isLt, d.isLt]
      rcases hC with ⟨w0, hw0, hR | ⟨hW, _⟩⟩ | (hR | ⟨hW, _⟩)
      · simp only [Function.update_self, hNextEq] at hR
        cases pc with
        | sender _ | red _ => simp [Next.cursor] at hR
        | coord ph => cases ph with
          | waitTail _ => simp only [extCoordNext] at hR; split_ifs at hR <;> simp [Next.cursor] at hR
          | pubShared _ | waitWarpHead _ _ | pubHead _ => simp [extCoordNext, Next.cursor] at hR
      · simp only [Function.update_self, hNextEq] at hW
        cases pc with
        | sender _ | red _ => simp [extCoordNext, Next.cursor] at hW
        | coord ph => cases ph with
          | waitTail _ =>
            simp only [extCoordNext] at hW; split_ifs at hW <;> simp [Next.cursor] at hW
          | pubShared _ | pubHead _ => simp [extCoordNext, Next.cursor] at hW
          | waitWarpHead b' w0' =>
            simp only [extCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
            have hEv := congrArg Emission.event hW.1
            simp only [Event.wait.injEq, Counter.word.injEq] at hEv
            have hwEq := (extWarpHead_inj hEv.1).2.2.1
            have hk := congrFun hW.2.2 []
            have hbEq : b' = b := by
              by_cases h1 : w0' + 1 < E.numRedWarps <;> by_cases h2 : w0 + 1 < E.numRedWarps
              · simp only [h1, h2, ↓reduceIte, ExtCombinePC.coord.injEq, ExtCoordPhase.waitWarpHead.injEq] at hk; exact hk.1
              · simp [h1, h2] at hk
              · simp [h1, h2] at hk
              · simp only [h1, h2, ↓reduceIte, ExtCombinePC.coord.injEq, ExtCoordPhase.pubHead.injEq] at hk; exact hk
            subst hbEq; subst hwEq
            exact Or.inl ⟨w0', hw0, Or.inl atPC⟩
      · simp only [Function.update_self, hNextEq] at hR
        cases pc with
        | sender _ | red _ => simp [Next.cursor] at hR
        | coord ph => cases ph with
          | waitTail _ => simp only [extCoordNext] at hR; split_ifs at hR <;> simp [Next.cursor] at hR
          | pubShared _ | waitWarpHead _ _ | pubHead _ => simp [extCoordNext, Next.cursor] at hR
      · simp only [Function.update_self, hNextEq] at hW
        cases pc with
        | sender _ | red _ => simp [extCoordNext, Next.cursor] at hW
        | coord ph => cases ph with
          | waitTail _ => simp only [extCoordNext] at hW; split_ifs at hW <;> simp [Next.cursor] at hW
          | waitWarpHead _ _ => simp [extCoordNext, Next.cursor] at hW
          | pubShared _ => simp [extCoordNext, Next.cursor, extSharedTail, extChannelHead] at hW
          | pubHead b' =>
            simp only [extCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
            have hk := congrFun hW.2.2 []
            simp only [ExtCombinePC.coord.injEq, ExtCoordPhase.waitTail.injEq] at hk
            have hbEq : b' = b := by omega
            subst hbEq; exact Or.inr (Or.inl atPC)
    · simpa [coordAt, Function.update_of_ne hEq] using hC
  -- hSW
  · intro c s d b hS
    by_cases hEq : extSenderAgent c.val s.val d.val = a
    · subst hEq
      have hNextEq : ((extendedCombineS4Launch E).program (extSenderAgent c.val s.val d.val)).next pc cfg.mem =
          match pc with | .sender ph => extSenderNext E c s d ph | _ => .finish := by
        have hDiv : 2 * c.val / 2 < E.numChannels := by rw [Nat.mul_div_cancel_left _ (by decide : 0 < 2)]; exact c.isLt
        have hFin : (⟨2 * c.val / 2, hDiv⟩ : Fin E.numChannels) = c := Fin.ext (Nat.mul_div_cancel_left _ (by decide : 0 < 2))
        have hNotOdd : ¬ (2 * c.val % 2 = 1) := by omega
        cases pc with
        | sender _ | coord _ =>
          simp [extendedCombineS4Launch, extendedCombineS4LaunchWith, extendedCombineProgram,
            extSenderAgent, extSendCta, Nat.mul_mod_right, hDiv, hFin, s.isLt, d.isLt]
        | red _ =>
          rcases Nat.eq_zero_or_pos s.val with hs0 | hsPos
          · simp [extendedCombineS4Launch, extendedCombineS4LaunchWith, extendedCombineProgram,
              extSenderAgent, extSendCta, hs0]
          · obtain ⟨w', hw'⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt hsPos)
            simp [extendedCombineS4Launch, extendedCombineS4LaunchWith, extendedCombineProgram,
              extSenderAgent, extSendCta, hw', hNotOdd]
      have hNotReady : ∀ ph', ((((extendedCombineS4Launch E).program (extSenderAgent c.val s.val d.val)).next pc cfg.mem).cursor =
          some (.ready (.sender ph'))) → False := by
        intro ph' hR; rw [hNextEq] at hR
        cases pc with
        | coord _ | red _ => simp [Next.cursor] at hR
        | sender ph => cases ph with
          | waitRoom _ => simp only [extSenderNext] at hR; split_ifs at hR <;> simp [Next.cursor] at hR
          | loadSrc _ _ _ | storeSlot _ _ _ _ | pubTail _ => simp [extSenderNext, Next.cursor] at hR
      rcases hS with ⟨k, h0, hR | ⟨hW, _⟩⟩ | ⟨k, h0, val, hR | ⟨hW, _⟩⟩ | (hR | ⟨hW, _⟩)
      · exact absurd (by simpa [Function.update_self] using hR) (hNotReady _)
      · simp only [Function.update_self, hNextEq] at hW
        cases pc with
        | coord _ | red _ => simp [extSenderNext, Next.cursor] at hW
        | sender ph => cases ph with
          | waitRoom _ => simp only [extSenderNext] at hW; split_ifs at hW <;> simp [Next.cursor] at hW
          | storeSlot _ _ _ _ | pubTail _ => simp [extSenderNext, Next.cursor] at hW
          | loadSrc b' k' h0' =>
            simp only [extSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
            have hk := congrFun hW.2.2 [none]
            simp only [ExtCombinePC.sender.injEq, ExtSenderPhase.storeSlot.injEq] at hk
            rw [← hk.1]; exact Or.inl ⟨k', h0', Or.inl atPC⟩
      · exact absurd (by simpa [Function.update_self] using hR) (hNotReady _)
      · simp only [Function.update_self, hNextEq] at hW
        cases pc with
        | coord _ | red _ => simp [extSenderNext, Next.cursor] at hW
        | sender ph => cases ph with
          | waitRoom _ => simp only [extSenderNext] at hW; split_ifs at hW <;> simp [Next.cursor] at hW
          | loadSrc _ _ _ => simp [extSenderNext, Next.cursor] at hW
          | pubTail _ => simp [extSenderNext, Next.cursor, extChannelTail, extChannelSlot] at hW
          | storeSlot b' k' h0' val' =>
            simp only [extSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
            have hk := congrFun hW.2.2 [none]
            have hbEq : b' = b := by
              by_cases h1 : h0' + 1 < E.hidden <;> by_cases h2 : h0 + 1 < E.hidden
              · simp only [h1, h2, ↓reduceIte, ExtCombinePC.sender.injEq, ExtSenderPhase.loadSrc.injEq] at hk; exact hk.1
              · by_cases hk2 : k + 1 < E.chChunkEnd c s d b
                · simp only [h1, h2, hk2, ↓reduceIte, ExtCombinePC.sender.injEq, ExtSenderPhase.loadSrc.injEq] at hk; exact hk.1
                · simp [h1, h2, hk2] at hk
              · by_cases hk1 : k' + 1 < E.chChunkEnd c s d b'
                · simp only [h1, h2, hk1, ↓reduceIte, ExtCombinePC.sender.injEq, ExtSenderPhase.loadSrc.injEq] at hk; exact hk.1
                · simp [h1, h2, hk1] at hk
              · by_cases hk1 : k' + 1 < E.chChunkEnd c s d b' <;> by_cases hk2 : k + 1 < E.chChunkEnd c s d b
                · simp only [h1, h2, hk1, hk2, ↓reduceIte, ExtCombinePC.sender.injEq, ExtSenderPhase.loadSrc.injEq] at hk; exact hk.1
                · simp [h1, h2, hk1, hk2] at hk
                · simp [h1, h2, hk1, hk2] at hk
                · simp only [h1, h2, hk1, hk2, ↓reduceIte, ExtCombinePC.sender.injEq, ExtSenderPhase.pubTail.injEq] at hk; exact hk
            subst hbEq; exact Or.inr (Or.inl ⟨k', h0', val', Or.inl atPC⟩)
      · exact absurd (by simpa [Function.update_self] using hR) (hNotReady _)
      · simp only [Function.update_self, hNextEq] at hW
        cases pc with
        | coord _ | red _ => simp [extSenderNext, Next.cursor] at hW
        | sender ph => cases ph with
          | waitRoom _ => simp only [extSenderNext] at hW; split_ifs at hW <;> simp [Next.cursor] at hW
          | loadSrc _ _ _ => simp [extSenderNext, Next.cursor] at hW
          | storeSlot _ _ _ _ => simp [extSenderNext, Next.cursor, extChannelTail, extChannelSlot] at hW
          | pubTail b' =>
            simp only [extSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
            have hk := congrFun hW.2.2 [none]
            simp only [ExtCombinePC.sender.injEq, ExtSenderPhase.waitRoom.injEq] at hk
            have hbEq : b' = b := by omega
            subst hbEq; exact Or.inr (Or.inr (Or.inl atPC))
    · simpa [senderAt, Function.update_of_ne hEq] using hS


/-! ### Per-field `snoc` preservation helpers for `ExtHBInv` -/

private theorem ext_occ_issued_no_access_of_ne_reg {a b : Agent} {kd : AccessKind} {p q : Addr}
    {m : Mode} {d : AccessValue} (hne : p.region ≠ q.region) :
    ∀ kd' m', ¬ (Occurrence.issued a ⟨b, .access kd p m, d⟩).access q kd' m' := by
  intro kd' m' ha
  simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
  exact hne (congrArg Addr.region ha.2.1.symm)

private theorem ext_occ_wait_no_access_of_ne_reg {a b : Agent} {p q : Addr}
    {cmp : Cmp} {n : Nat} {m : Mode} (hne : p.region ≠ q.region) :
    ∀ kd' m', ¬ (Occurrence.issued a ⟨b, .wait (.word p) cmp n m, .noValue⟩).access q kd' m' := by
  intro kd' m' ha
  simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
  exact hne (congrArg Addr.region ha.2.1.symm)

private theorem ext_occ_wait_no_write {a b : Agent} {p q : Addr}
    {cmp : Cmp} {n : Nat} {m : Mode} :
    ∀ kd' m', (Occurrence.issued a ⟨b, .wait (.word p) cmp n m, .noValue⟩).access q kd' m' →
      kd'.writes = false := by
  intro kd' m' ha
  simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
  rcases ha with ⟨rfl, _, _⟩; rfl

private theorem ext_occ_load_no_write {a b : Agent} {p q : Addr} {m : Mode} :
    ∀ kd' m', (Occurrence.issued a ⟨b, .access .load p m, .noValue⟩).access q kd' m' →
      kd'.writes = false := by
  intro kd' m' ha
  simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
  rcases ha with ⟨rfl, _, _⟩; rfl

private theorem ext_occ_store_no_write_of_ne {a b : Agent} {p q : Addr} {m : Mode} {v : MemCell}
    (hne : p ≠ q) :
    ∀ kd' m', (Occurrence.issued a ⟨b, .access .store p m, .store v⟩).access q kd' m' →
      kd'.writes = false := by
  intro kd' m' ha
  simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
  exact absurd ha.2.1.symm hne

private theorem extNoReadBefore_snoc {E : ExtendedCombineParams} {cfg : Config ExtCombinePC}
    {mem' : DistState} {occ : Occurrence} (H : ExtHBInv E cfg)
    (c : Fin E.numChannels) (s d : Fin E.n) (w : Fin E.numRedWarps) (k : Nat) (h : Fin E.hidden)
    (hSTLe : readNatCell (cfg.mem.cell (extSharedTail c.val s.val d.val)) ≤
      readNatCell (mem'.cell (extSharedTail c.val s.val d.val)))
    (hST' : readNatCell (mem'.cell (extSharedTail c.val s.val d.val)) ≤ k) (hk : k < E.cap)
    (hNoNew : occ.program? = some (extRedAgent c.val s.val w.val) →
      ∀ kd mo, ¬ occ.access (extChannelSlot E.cap E.hidden c.val s.val d.val (k % E.cap) h.val) kd mo) :
    ∀ (j : Nat) (y : Occurrence) kd mo, (cfg.history ++ [occ])[j]? = some y →
      y.program? = some (extRedAgent c.val s.val w.val) →
      ¬ y.access (extChannelSlot E.cap E.hidden c.val s.val d.val (k % E.cap) h.val) kd mo := by
  intro j y kd mo hjy hp ha
  rcases extGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
  · exact H.noReadBefore c s d w k h (Nat.le_trans hSTLe hST') hk j y kd mo hjy' hp ha
  · exact hNoNew hp kd mo ha

private theorem extTailHB_snoc {E : ExtendedCombineParams} {cfg : Config ExtCombinePC}
    {mem' : DistState} {occ : Occurrence} (H : ExtHBInv E cfg)
    (c : Fin E.numChannels) (s d : Fin E.n)
    (hTailEq : readNatCell (mem'.cell (extChannelTail c.val s.val d.val)) =
      readNatCell (cfg.mem.cell (extChannelTail c.val s.val d.val)))
    (hHeadLe : readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val)) ≤
      readNatCell (mem'.cell (extChannelHead c.val s.val d.val)))
    (hNW : ∀ kd mo, occ.access (extChannelTail c.val s.val d.val) kd mo → kd.writes = false)
    (hNoNew : ∀ (r : Nat) (h : Fin E.hidden),
      readNatCell (mem'.cell (extChannelHead c.val s.val d.val)) ≤ r →
      r < readNatCell (mem'.cell (extChannelTail c.val s.val d.val)) →
      occ.program? = some (extSenderAgent c.val s.val d.val) →
      ∀ kd mo, ¬ occ.access (extChannelSlot E.cap E.hidden c.val s.val d.val (r % E.cap) h.val) kd mo)
    (hpos : 0 < readNatCell (mem'.cell (extChannelTail c.val s.val d.val))) :
    ∃ i < (cfg.history ++ [occ]).length, ∃ x : Occurrence, (cfg.history ++ [occ])[i]? = some x ∧
      x.event? = some (extSenderAgent c.val s.val d.val,
        .access .store (extChannelTail c.val s.val d.val) (.atomic .sys .release)) ∧
      ExtNoWriteAfter (cfg.history ++ [occ]) i (extChannelTail c.val s.val d.val) ∧
      ∀ (r : Nat) (h : Fin E.hidden),
        readNatCell (mem'.cell (extChannelHead c.val s.val d.val)) ≤ r →
        r < readNatCell (mem'.cell (extChannelTail c.val s.val d.val)) →
        ∀ (j : Nat) (y : Occurrence) kd mo, (cfg.history ++ [occ])[j]? = some y →
          y.program? = some (extSenderAgent c.val s.val d.val) →
          y.access (extChannelSlot E.cap E.hidden c.val s.val d.val (r % E.cap) h.val) kd mo →
          ExtSimpleHB (extendedCombineS4Launch E) (cfg.history ++ [occ])
            (extChannelSlot E.cap E.hidden c.val s.val d.val (r % E.cap) h.val) j i := by
  obtain ⟨i, hi, x, hix, hev, hnw, hhb⟩ := H.tailHB c s d (hTailEq ▸ hpos)
  refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hev,
    extNoWriteAfter_append hnw hNW, fun r h hH hT j y kd mo hjy hp ha => ?_⟩
  rcases extGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
  · exact extSimpleHB_append (hhb r h (Nat.le_trans hHeadLe hH) (hTailEq ▸ hT) j y kd mo hjy' hp ha) occ
  · exact absurd ha (hNoNew r h hH hT hp kd mo)

private theorem extCoordTailHB_snoc {E : ExtendedCombineParams} {cfg : Config ExtCombinePC}
    {mem' : DistState} {occ : Occurrence} (H : ExtHBInv E cfg)
    (c : Fin E.numChannels) (s d : Fin E.n) (b : Nat)
    (hPrev : coordAt E c s d cfg (.pubShared b))
    (hHeadLe : readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val)) ≤
      readNatCell (mem'.cell (extChannelHead c.val s.val d.val)))
    (hNoNew : ∀ (r : Nat) (h : Fin E.hidden),
      readNatCell (mem'.cell (extChannelHead c.val s.val d.val)) ≤ r →
      r < E.chChunkEnd c s d b →
      occ.program? = some (extSenderAgent c.val s.val d.val) →
      ∀ kd mo, ¬ occ.access (extChannelSlot E.cap E.hidden c.val s.val d.val (r % E.cap) h.val) kd mo) :
    ∃ i < (cfg.history ++ [occ]).length, ∃ x : Occurrence, (cfg.history ++ [occ])[i]? = some x ∧
      x.program? = some (extCoordAgent c.val s.val d.val) ∧
      ∀ (r : Nat) (h : Fin E.hidden),
        readNatCell (mem'.cell (extChannelHead c.val s.val d.val)) ≤ r →
        r < E.chChunkEnd c s d b →
        ∀ (j : Nat) (y : Occurrence) kd mo, (cfg.history ++ [occ])[j]? = some y →
          y.program? = some (extSenderAgent c.val s.val d.val) →
          y.access (extChannelSlot E.cap E.hidden c.val s.val d.val (r % E.cap) h.val) kd mo →
          ExtSimpleHB (extendedCombineS4Launch E) (cfg.history ++ [occ])
            (extChannelSlot E.cap E.hidden c.val s.val d.val (r % E.cap) h.val) j i := by
  obtain ⟨i, hi, x, hix, hp, hhb⟩ := H.coordTailHB c s d b hPrev
  refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hp,
    fun r h hH hE j y kd mo hjy hp' ha => ?_⟩
  rcases extGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
  · exact extSimpleHB_append (hhb r h (Nat.le_trans hHeadLe hH) hE j y kd mo hjy' hp' ha) occ
  · exact absurd ha (hNoNew r h hH hE hp' kd mo)

private theorem extSharedTailHB_snoc {E : ExtendedCombineParams} {cfg : Config ExtCombinePC}
    {mem' : DistState} {occ : Occurrence} (H : ExtHBInv E cfg)
    (c : Fin E.numChannels) (s d : Fin E.n)
    (hSTEq : readNatCell (mem'.cell (extSharedTail c.val s.val d.val)) =
      readNatCell (cfg.mem.cell (extSharedTail c.val s.val d.val)))
    (hHeadLe : readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val)) ≤
      readNatCell (mem'.cell (extChannelHead c.val s.val d.val)))
    (hNW : ∀ kd mo, occ.access (extSharedTail c.val s.val d.val) kd mo → kd.writes = false)
    (hNoNew : ∀ (r : Nat) (h : Fin E.hidden),
      readNatCell (mem'.cell (extChannelHead c.val s.val d.val)) ≤ r →
      r < readNatCell (mem'.cell (extSharedTail c.val s.val d.val)) →
      occ.program? = some (extSenderAgent c.val s.val d.val) →
      ∀ kd mo, ¬ occ.access (extChannelSlot E.cap E.hidden c.val s.val d.val (r % E.cap) h.val) kd mo)
    (hpos : 0 < readNatCell (mem'.cell (extSharedTail c.val s.val d.val))) :
    ∃ i < (cfg.history ++ [occ]).length, ∃ x : Occurrence, (cfg.history ++ [occ])[i]? = some x ∧
      x.event? = some (extCoordAgent c.val s.val d.val,
        .access .store (extSharedTail c.val s.val d.val) (.atomic .cta .release)) ∧
      ExtNoWriteAfter (cfg.history ++ [occ]) i (extSharedTail c.val s.val d.val) ∧
      ∀ (r : Nat) (h : Fin E.hidden),
        readNatCell (mem'.cell (extChannelHead c.val s.val d.val)) ≤ r →
        r < readNatCell (mem'.cell (extSharedTail c.val s.val d.val)) →
        ∀ (j : Nat) (y : Occurrence) kd mo, (cfg.history ++ [occ])[j]? = some y →
          y.program? = some (extSenderAgent c.val s.val d.val) →
          y.access (extChannelSlot E.cap E.hidden c.val s.val d.val (r % E.cap) h.val) kd mo →
          ExtSimpleHB (extendedCombineS4Launch E) (cfg.history ++ [occ])
            (extChannelSlot E.cap E.hidden c.val s.val d.val (r % E.cap) h.val) j i := by
  obtain ⟨i, hi, x, hix, hev, hnw, hhb⟩ := H.sharedTailHB c s d (hSTEq ▸ hpos)
  refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hev,
    extNoWriteAfter_append hnw hNW, fun r h hH hST j y kd mo hjy hp ha => ?_⟩
  rcases extGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
  · exact extSimpleHB_append (hhb r h (Nat.le_trans hHeadLe hH) (hSTEq ▸ hST) j y kd mo hjy' hp ha) occ
  · exact absurd ha (hNoNew r h hH hST hp kd mo)

private theorem extRedWaitHB_snoc {E : ExtendedCombineParams} {cfg : Config ExtCombinePC}
    {occ : Occurrence} (H : ExtHBInv E cfg)
    (c : Fin E.numChannels) (s d : Fin E.n) (w : Fin E.numRedWarps) (sl : Fin E.cap)
    (hPrev : ∃ t h0 acc sh e, h0 < E.hidden ∧ e.toNat % E.cap = sl.val ∧
      redAt E c s w cfg (.loadSlot t d.val h0 acc sh e))
    (hNoNew : ∀ (h : Fin E.hidden), occ.program? = some (extSenderAgent c.val s.val d.val) →
      ∀ kd mo, ¬ occ.access (extChannelSlot E.cap E.hidden c.val s.val d.val sl.val h.val) kd mo) :
    ∃ i < (cfg.history ++ [occ]).length, ∃ x : Occurrence, (cfg.history ++ [occ])[i]? = some x ∧
      x.program? = some (extRedAgent c.val s.val w.val) ∧
      ∀ (h : Fin E.hidden) j y kd mo, (cfg.history ++ [occ])[j]? = some y →
        y.program? = some (extSenderAgent c.val s.val d.val) →
        y.access (extChannelSlot E.cap E.hidden c.val s.val d.val sl.val h.val) kd mo →
        ExtSimpleHB (extendedCombineS4Launch E) (cfg.history ++ [occ])
          (extChannelSlot E.cap E.hidden c.val s.val d.val sl.val h.val) j i := by
  obtain ⟨i, hi, x, hix, hp, hhb⟩ := H.redWaitHB c s d w sl hPrev
  refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hp,
    fun h j y kd mo hjy hp' ha => ?_⟩
  rcases extGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
  · exact extSimpleHB_append (hhb h j y kd mo hjy' hp' ha) occ
  · exact absurd ha (hNoNew h hp' kd mo)

private theorem extWarpHeadHB_snoc {E : ExtendedCombineParams} {cfg : Config ExtCombinePC}
    {mem' : DistState} {occ : Occurrence} (H : ExtHBInv E cfg)
    (c : Fin E.numChannels) (s d : Fin E.n) (w : Fin E.numRedWarps)
    (hWHEq : readNatCell (mem'.cell (extWarpHead c.val s.val w.val d.val)) =
      readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d.val)))
    (hSTLe : readNatCell (cfg.mem.cell (extSharedTail c.val s.val d.val)) ≤
      readNatCell (mem'.cell (extSharedTail c.val s.val d.val)))
    (hNW : ∀ kd mo, occ.access (extWarpHead c.val s.val w.val d.val) kd mo → kd.writes = false)
    (hNoNew : ∀ (k : Nat) (h : Fin E.hidden),
      readNatCell (mem'.cell (extSharedTail c.val s.val d.val)) ≤ k →
      k < readNatCell (mem'.cell (extWarpHead c.val s.val w.val d.val)) + E.cap →
      occ.program? = some (extRedAgent c.val s.val w.val) →
      ∀ kd mo, ¬ occ.access (extChannelSlot E.cap E.hidden c.val s.val d.val (k % E.cap) h.val) kd mo)
    (hpos : 0 < readNatCell (mem'.cell (extWarpHead c.val s.val w.val d.val))) :
    ∃ i < (cfg.history ++ [occ]).length, ∃ x : Occurrence, (cfg.history ++ [occ])[i]? = some x ∧
      x.event? = some (extRedAgent c.val s.val w.val,
        .access .store (extWarpHead c.val s.val w.val d.val) (.atomic .cta .release)) ∧
      ExtNoWriteAfter (cfg.history ++ [occ]) i (extWarpHead c.val s.val w.val d.val) ∧
      ∀ (k : Nat) (h : Fin E.hidden),
        readNatCell (mem'.cell (extSharedTail c.val s.val d.val)) ≤ k →
        k < readNatCell (mem'.cell (extWarpHead c.val s.val w.val d.val)) + E.cap →
        ∀ (j : Nat) (y : Occurrence) kd mo, (cfg.history ++ [occ])[j]? = some y →
          y.program? = some (extRedAgent c.val s.val w.val) →
          y.access (extChannelSlot E.cap E.hidden c.val s.val d.val (k % E.cap) h.val) kd mo →
          ExtSimpleHB (extendedCombineS4Launch E) (cfg.history ++ [occ])
            (extChannelSlot E.cap E.hidden c.val s.val d.val (k % E.cap) h.val) j i := by
  obtain ⟨i, hi, x, hix, hev, hnw, hhb⟩ := H.warpHeadHB c s d w (hWHEq ▸ hpos)
  refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hev,
    extNoWriteAfter_append hnw hNW, fun k h hST hWH j y kd mo hjy hp ha => ?_⟩
  rcases extGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
  · exact extSimpleHB_append (hhb k h (Nat.le_trans hSTLe hST) (hWHEq ▸ hWH) j y kd mo hjy' hp ha) occ
  · exact absurd ha (hNoNew k h hST hWH hp kd mo)

private theorem extCoordHeadHB_snoc {E : ExtendedCombineParams} {cfg : Config ExtCombinePC}
    {mem' : DistState} {occ : Occurrence} (H : ExtHBInv E cfg)
    (c : Fin E.numChannels) (s d : Fin E.n) (b : Nat) (w : Fin E.numRedWarps)
    (hPrev : (∃ w0, w.val < w0 ∧ coordAt E c s d cfg (.waitWarpHead b w0)) ∨
      coordAt E c s d cfg (.pubHead b))
    (hSTLe : readNatCell (cfg.mem.cell (extSharedTail c.val s.val d.val)) ≤
      readNatCell (mem'.cell (extSharedTail c.val s.val d.val)))
    (hNoNew : ∀ (k : Nat) (h : Fin E.hidden),
      readNatCell (mem'.cell (extSharedTail c.val s.val d.val)) ≤ k →
      k < E.chTargetHead c s d b + E.cap →
      occ.program? = some (extRedAgent c.val s.val w.val) →
      ∀ kd mo, ¬ occ.access (extChannelSlot E.cap E.hidden c.val s.val d.val (k % E.cap) h.val) kd mo) :
    ∃ i < (cfg.history ++ [occ]).length, ∃ x : Occurrence, (cfg.history ++ [occ])[i]? = some x ∧
      x.program? = some (extCoordAgent c.val s.val d.val) ∧
      ∀ (k : Nat) (h : Fin E.hidden),
        readNatCell (mem'.cell (extSharedTail c.val s.val d.val)) ≤ k →
        k < E.chTargetHead c s d b + E.cap →
        ∀ (j : Nat) (y : Occurrence) kd mo, (cfg.history ++ [occ])[j]? = some y →
          y.program? = some (extRedAgent c.val s.val w.val) →
          y.access (extChannelSlot E.cap E.hidden c.val s.val d.val (k % E.cap) h.val) kd mo →
          ExtSimpleHB (extendedCombineS4Launch E) (cfg.history ++ [occ])
            (extChannelSlot E.cap E.hidden c.val s.val d.val (k % E.cap) h.val) j i := by
  obtain ⟨i, hi, x, hix, hp, hhb⟩ := H.coordHeadHB c s d b w hPrev
  refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hp,
    fun k h hST hT j y kd mo hjy hp' ha => ?_⟩
  rcases extGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
  · exact extSimpleHB_append (hhb k h (Nat.le_trans hSTLe hST) hT j y kd mo hjy' hp' ha) occ
  · exact absurd ha (hNoNew k h hST hT hp' kd mo)

private theorem extHeadHB_snoc {E : ExtendedCombineParams} {cfg : Config ExtCombinePC}
    {mem' : DistState} {occ : Occurrence} (H : ExtHBInv E cfg)
    (c : Fin E.numChannels) (s d : Fin E.n)
    (hHeadEq : readNatCell (mem'.cell (extChannelHead c.val s.val d.val)) =
      readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val)))
    (hSTLe : readNatCell (cfg.mem.cell (extSharedTail c.val s.val d.val)) ≤
      readNatCell (mem'.cell (extSharedTail c.val s.val d.val)))
    (hNW : ∀ kd mo, occ.access (extChannelHead c.val s.val d.val) kd mo → kd.writes = false)
    (hNoNew : ∀ (w : Fin E.numRedWarps) (k : Nat) (h : Fin E.hidden),
      readNatCell (mem'.cell (extSharedTail c.val s.val d.val)) ≤ k →
      k < readNatCell (mem'.cell (extChannelHead c.val s.val d.val)) + E.cap →
      occ.program? = some (extRedAgent c.val s.val w.val) →
      ∀ kd mo, ¬ occ.access (extChannelSlot E.cap E.hidden c.val s.val d.val (k % E.cap) h.val) kd mo)
    (hpos : 0 < readNatCell (mem'.cell (extChannelHead c.val s.val d.val))) :
    ∃ i < (cfg.history ++ [occ]).length, ∃ x : Occurrence, (cfg.history ++ [occ])[i]? = some x ∧
      x.event? = some (extCoordAgent c.val s.val d.val,
        .access .store (extChannelHead c.val s.val d.val) (.atomic .sys .release)) ∧
      ExtNoWriteAfter (cfg.history ++ [occ]) i (extChannelHead c.val s.val d.val) ∧
      ∀ (w : Fin E.numRedWarps) (k : Nat) (h : Fin E.hidden),
        readNatCell (mem'.cell (extSharedTail c.val s.val d.val)) ≤ k →
        k < readNatCell (mem'.cell (extChannelHead c.val s.val d.val)) + E.cap →
        ∀ (j : Nat) (y : Occurrence) kd mo, (cfg.history ++ [occ])[j]? = some y →
          y.program? = some (extRedAgent c.val s.val w.val) →
          y.access (extChannelSlot E.cap E.hidden c.val s.val d.val (k % E.cap) h.val) kd mo →
          ExtSimpleHB (extendedCombineS4Launch E) (cfg.history ++ [occ])
            (extChannelSlot E.cap E.hidden c.val s.val d.val (k % E.cap) h.val) j i := by
  obtain ⟨i, hi, x, hix, hev, hnw, hhb⟩ := H.headHB c s d (hHeadEq ▸ hpos)
  refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hev,
    extNoWriteAfter_append hnw hNW, fun w k h hST hH j y kd mo hjy hp ha => ?_⟩
  rcases extGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
  · exact extSimpleHB_append (hhb w k h (Nat.le_trans hSTLe hST) (hHeadEq ▸ hH) j y kd mo hjy' hp ha) occ
  · exact absurd ha (hNoNew w k h hST hH hp kd mo)

private theorem extSenderWaitHB_snoc {E : ExtendedCombineParams} {cfg : Config ExtCombinePC}
    {occ : Occurrence} (H : ExtHBInv E cfg)
    (c : Fin E.numChannels) (s d : Fin E.n) (b : Nat) (hcapB : E.cap < E.chChunkEnd c s d b)
    (hPrev : (∃ k h0, senderAt E c s d cfg (.loadSrc b k h0)) ∨
      (∃ k h0 val, senderAt E c s d cfg (.storeSlot b k h0 val)) ∨
      senderAt E c s d cfg (.pubTail b))
    (hNoNew : ∀ (w : Fin E.numRedWarps) (k : Nat) (h : Fin E.hidden),
      b * E.chunk ≤ k → k < E.chChunkEnd c s d b →
      occ.program? = some (extRedAgent c.val s.val w.val) →
      ∀ kd mo, ¬ occ.access (extChannelSlot E.cap E.hidden c.val s.val d.val (k % E.cap) h.val) kd mo) :
    ∃ i < (cfg.history ++ [occ]).length, ∃ x : Occurrence, (cfg.history ++ [occ])[i]? = some x ∧
      x.program? = some (extSenderAgent c.val s.val d.val) ∧
      ∀ (w : Fin E.numRedWarps) (k : Nat) (h : Fin E.hidden),
        b * E.chunk ≤ k → k < E.chChunkEnd c s d b →
        ∀ (j : Nat) (y : Occurrence) kd mo, (cfg.history ++ [occ])[j]? = some y →
          y.program? = some (extRedAgent c.val s.val w.val) →
          y.access (extChannelSlot E.cap E.hidden c.val s.val d.val (k % E.cap) h.val) kd mo →
          ExtSimpleHB (extendedCombineS4Launch E) (cfg.history ++ [occ])
            (extChannelSlot E.cap E.hidden c.val s.val d.val (k % E.cap) h.val) j i := by
  obtain ⟨i, hi, x, hix, hp, hhb⟩ := H.senderWaitHB c s d b hcapB hPrev
  refine ⟨i, by simp; omega, x, by rw [List.getElem?_append_left hi]; exact hix, hp,
    fun w k h hk1 hk2 j y kd mo hjy hp' ha => ?_⟩
  rcases extGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
  · exact extSimpleHB_append (hhb w k h hk1 hk2 j y kd mo hjy' hp' ha) occ
  · exact absurd ha (hNoNew w k h hk1 hk2 hp' kd mo)


/-! ### Bridge lemmas from `ExtExecInv` for `ExtHBInv` fire transitions -/

private theorem extRedAt_loadSlot_bounds {E : ExtendedCombineParams}
    {back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)} {σ₀ : DistState}
    {cfg : Config ExtCombinePC} (inv : ExtExecInv E back false false σ₀ cfg)
    {c : Fin E.numChannels} {s d : Fin E.n} {w : Fin E.numRedWarps} {sl : Fin E.cap}
    (hEx : ∃ t h0 acc sh e, h0 < E.hidden ∧ e.toNat % E.cap = sl.val ∧
      redAt E c s w cfg (.loadSlot t d.val h0 acc sh e)) :
    ∃ r, r % E.cap = sl.val ∧
      readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val)) ≤ r ∧
      readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d.val)) ≤ r ∧
      r < readNatCell (cfg.mem.cell (extSharedTail c.val s.val d.val)) := by
  rcases hEx with ⟨t, h0, acc, sh, e, hh0, hSl, hAt⟩
  rcases inv.red c s w with ⟨oR, hpcR, _, hHeadLe, hBodyR⟩
  have hMatch : ∃ t' h0' acc' sh' e', oR = some (.loadSlot t' d.val h0' acc' sh' e') ∧ e'.toNat % E.cap = sl.val := by
    cases oR with
    | none =>
      rcases hAt with hA | ⟨hA, _⟩ <;> rw [hpcR] at hA <;> simp [extRedNext, Next.cursor] at hA
    | some phR =>
      rcases hAt with hA | ⟨hA, _⟩
      · rcases hpcR with h1 | ⟨h2, hGR⟩
        · rw [hA] at h1; simp only [Option.some.injEq, Cursor.ready.injEq, ExtCombinePC.red.injEq] at h1
          exact ⟨t, h0, acc, sh, e, congrArg some h1.symm, hSl⟩
        · rw [hA] at h2; cases phR with
          | loadSH _ _ _ _ => simp [redWaitingGuard] at hGR; simp [extRedNext, hGR.1, hGR.2, Next.cursor] at h2
          | retireWH _ => simp [redWaitingGuard] at hGR; simp [extRedNext, hGR, Next.cursor] at h2
          | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ _ | storeOut _ _ _ _ | storeWH _ _ _ => simp [extRedNext, Next.cursor] at h2
      · rcases hpcR with h1 | ⟨h2, hGR⟩
        · rw [hA] at h1; simp [extRedNext, Next.cursor] at h1
        · rw [hA] at h2; cases phR with
          | loadSlot t' d' h0' acc' sh' e' =>
            simp only [extRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at h2
            have hEv := congrArg Emission.event h2.1
            simp only [Event.access.injEq] at hEv
            have hInj := extChannelSlot_inj hh0 hBodyR.2.2.1 hEv.2.1
            rw [← hInj.2.2.1]
            exact ⟨t', h0', acc', sh', e', rfl, hInj.2.2.2.1.symm.trans hSl⟩
          | loadSH _ _ _ _ =>
            simp [redWaitingGuard] at hGR; simp [extRedNext, hGR.1, hGR.2, Next.cursor] at h2
            have hReg := congrArg Addr.region h2.1; simp [extChannelSlot, extSendHeadAddr] at hReg
          | retireWH _ => simp [redWaitingGuard] at hGR; simp [extRedNext, hGR, Next.cursor] at h2
          | waitST _ _ _ _ _ | storeOut _ _ _ _ | storeWH _ _ _ => simp [extRedNext, Next.cursor] at h2
  rcases hMatch with ⟨t', h0', acc', sh', e', rfl, hSl'⟩
  rcases hBodyR with ⟨hLo, hMod, _, hHi, hd, heEq, hNN, hLtST, hWAt, _, _⟩
  let tFin : Fin E.T := ⟨t', Nat.lt_of_lt_of_le hHi (E.chTokenEnd_le_T c)⟩
  have hdRt : d ∈ E.R.dest s tFin := (E.chSendHead_nonneg c s tFin d).mp (heEq ▸ hNN)
  have heNat : e'.toNat = E.chPos c s d t' := by
    rw [heEq]; exact E.chSendHead_toNat c s tFin d hdRt
  refine ⟨E.chPos c s d t', heNat ▸ hSl',
    hHeadLe d tFin hLo hHi hMod hdRt (by simp [redNotReleasedTok, tFin]),
    warpHeadAtTok_le_chPos E c s d hHi hdRt hLo (hWAt d), hLtST⟩

private theorem extCoordAt_pubShared_bounds {E : ExtendedCombineParams}
    {back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)} {σ₀ : DistState}
    {cfg : Config ExtCombinePC} (inv : ExtExecInv E back false false σ₀ cfg)
    {c : Fin E.numChannels} {s d : Fin E.n} {b : Nat}
    (hAt : coordAt E c s d cfg (.pubShared b)) :
    E.chChunkEnd c s d b ≤ readNatCell (cfg.mem.cell (extChannelTail c.val s.val d.val)) := by
  rcases inv.coord c s d with ⟨oC, hpcC, hBodyC⟩
  have hoC : oC = some (.pubShared b) := by
    cases oC with
    | none => rcases hAt with hA | ⟨hA, _⟩ <;> rw [hpcC] at hA <;> simp [extCoordNext, Next.cursor] at hA
    | some phC =>
      rcases hAt with hA | ⟨hA, _⟩
      · rcases hpcC with h1 | ⟨h2, hGC⟩
        · rw [hA] at h1; simp only [Option.some.injEq, Cursor.ready.injEq, ExtCombinePC.coord.injEq] at h1; rw [h1]
        · rw [hA] at h2; cases phC with
          | waitTail _ => simp [coordWaitingGuard] at hGC; simp [extCoordNext, hGC, Next.cursor] at h2
          | pubShared _ | waitWarpHead _ _ | pubHead _ => simp [extCoordNext, Next.cursor] at h2
      · rcases hpcC with h1 | ⟨h2, hGC⟩
        · rw [hA] at h1; simp [extCoordNext, Next.cursor] at h1
        · rw [hA] at h2; cases phC with
          | pubShared b' =>
            simp only [extCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at h2
            have hk := congrFun h2.2.2 []
            have hbEq : b = b' := by
              by_cases h1 : E.chChunkEnd c s d b < E.chCount c s d <;>
              by_cases h2' : E.chChunkEnd c s d b' < E.chCount c s d
              · simp only [h1, h2', ↓reduceIte, ExtCombinePC.coord.injEq, ExtCoordPhase.waitWarpHead.injEq] at hk; exact hk.1
              · simp [h1, h2'] at hk
              · simp [h1, h2'] at hk
              · simp only [h1, h2', ↓reduceIte, ExtCombinePC.coord.injEq, ExtCoordPhase.waitTail.injEq] at hk; omega
            rw [hbEq]
          | waitTail _ => simp [coordWaitingGuard] at hGC; simp [extCoordNext, hGC, Next.cursor] at h2
          | waitWarpHead _ _ | pubHead _ => simp [extCoordNext, Next.cursor, extSharedTail, extChannelHead] at h2
  subst hoC; exact hBodyC.2.2.1

private theorem extCoordAt_head_bounds {E : ExtendedCombineParams}
    {back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)} {σ₀ : DistState}
    {cfg : Config ExtCombinePC} (inv : ExtExecInv E back false false σ₀ cfg)
    {c : Fin E.numChannels} {s d : Fin E.n} {b : Nat} {w : Fin E.numRedWarps}
    (hAt : (∃ w0, w.val < w0 ∧ coordAt E c s d cfg (.waitWarpHead b w0)) ∨
      coordAt E c s d cfg (.pubHead b)) :
    E.chTargetHead c s d b ≤ readNatCell (cfg.mem.cell (extWarpHead c.val s.val w.val d.val)) := by
  rcases inv.coord c s d with ⟨oC, hpcC, hBodyC⟩
  rcases hAt with ⟨w0, hw0, hA | ⟨hA, _⟩⟩ | (hA | ⟨hA, _⟩)
  · cases oC with
    | none => rw [hpcC] at hA; cases hA
    | some phC =>
      rcases hpcC with h1 | ⟨h2, hGC⟩
      · rw [hA] at h1; simp only [Option.some.injEq, Cursor.ready.injEq, ExtCombinePC.coord.injEq] at h1
        rw [← h1] at hBodyC; exact hBodyC.2.2.2.2.2 w hw0
      · rw [hA] at h2; cases phC with
        | waitTail _ => simp [coordWaitingGuard] at hGC; simp [extCoordNext, hGC, Next.cursor] at h2
        | pubShared _ | waitWarpHead _ _ | pubHead _ => simp [extCoordNext, Next.cursor] at h2
  · cases oC with
    | none => rw [hpcC] at hA; simp [extCoordNext, Next.cursor] at hA
    | some phC =>
      rcases hpcC with h1 | ⟨h2, hGC⟩
      · rw [hA] at h1; simp [extCoordNext, Next.cursor] at h1
      · rw [hA] at h2; cases phC with
        | waitWarpHead b' w0' =>
          simp only [extCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at h2
          have hEv := congrArg Emission.event h2.1; simp only [Event.wait.injEq, Counter.word.injEq] at hEv
          have hwEq := (extWarpHead_inj hEv.1).2.2.1
          have hk := congrFun h2.2.2 []
          have hbEq : b = b' := by
            by_cases h1 : w0 + 1 < E.numRedWarps <;> by_cases h2' : w0' + 1 < E.numRedWarps
            · simp only [h1, h2', ↓reduceIte, ExtCombinePC.coord.injEq, ExtCoordPhase.waitWarpHead.injEq] at hk; exact hk.1
            · simp [h1, h2'] at hk
            · simp [h1, h2'] at hk
            · simp only [h1, h2', ↓reduceIte, ExtCombinePC.coord.injEq, ExtCoordPhase.pubHead.injEq] at hk; exact hk
          subst hbEq; subst hwEq; exact hBodyC.2.2.2.2.2 w hw0
        | waitTail _ =>
          simp [coordWaitingGuard] at hGC; simp [extCoordNext, hGC, Next.cursor] at h2
        | pubShared _ | pubHead _ => simp [extCoordNext, Next.cursor] at h2
  · cases oC with
    | none => rw [hpcC] at hA; cases hA
    | some phC =>
      rcases hpcC with h1 | ⟨h2, hGC⟩
      · rw [hA] at h1; simp only [Option.some.injEq, Cursor.ready.injEq, ExtCombinePC.coord.injEq] at h1
        rw [← h1] at hBodyC; exact hBodyC.2.2.2.2 w
      · rw [hA] at h2; cases phC with
        | waitTail _ => simp [coordWaitingGuard] at hGC; simp [extCoordNext, hGC, Next.cursor] at h2
        | pubShared _ | waitWarpHead _ _ | pubHead _ => simp [extCoordNext, Next.cursor] at h2
  · cases oC with
    | none => rw [hpcC] at hA; simp [extCoordNext, Next.cursor] at hA
    | some phC =>
      rcases hpcC with h1 | ⟨h2, hGC⟩
      · rw [hA] at h1; simp [extCoordNext, Next.cursor] at h1
      · rw [hA] at h2; cases phC with
        | pubHead b' =>
          simp only [extCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at h2
          have hk := congrFun h2.2.2 []
          simp only [ExtCombinePC.coord.injEq, ExtCoordPhase.waitTail.injEq] at hk
          have hbEq : b = b' := by omega
          subst hbEq; exact hBodyC.2.2.2.2 w
        | waitTail _ => simp [coordWaitingGuard] at hGC; simp [extCoordNext, hGC, Next.cursor] at h2
        | pubShared _ => simp [extCoordNext, Next.cursor, extChannelHead, extSharedTail] at h2
        | waitWarpHead _ _ => simp [extCoordNext, Next.cursor] at h2

private theorem extSenderAt_active_bounds {E : ExtendedCombineParams}
    {back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)} {σ₀ : DistState}
    {cfg : Config ExtCombinePC} (inv : ExtExecInv E back false false σ₀ cfg)
    {c : Fin E.numChannels} {s d : Fin E.n} {b : Nat}
    (hAt : (∃ k h0, senderAt E c s d cfg (.loadSrc b k h0)) ∨
      (∃ k h0 val, senderAt E c s d cfg (.storeSlot b k h0 val)) ∨
      senderAt E c s d cfg (.pubTail b)) :
    readNatCell (cfg.mem.cell (extChannelTail c.val s.val d.val)) ≤ b * E.chunk ∧
    E.chChunkEnd c s d b ≤ readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val)) + E.cap := by
  rcases inv.sender c s d with ⟨oS, hpcS, _, hBodyS⟩
  have hMatch : (∃ k' h0', oS = some (.loadSrc b k' h0')) ∨
      (∃ k' h0' val', oS = some (.storeSlot b k' h0' val')) ∨
      oS = some (.pubTail b) := by
    cases oS with
    | none =>
      rcases hAt with ⟨_, _, hA | ⟨hA, _⟩⟩ | ⟨_, _, _, hA | ⟨hA, _⟩⟩ | (hA | ⟨hA, _⟩) <;>
        rw [hpcS] at hA <;> simp [extSenderNext, Next.cursor] at hA
    | some phS =>
      rcases hAt with ⟨k, h0, hA | ⟨hA, _⟩⟩ | ⟨k, h0, val, hA | ⟨hA, _⟩⟩ | (hA | ⟨hA, _⟩)
      · rcases hpcS with h1 | ⟨h2, hGS⟩
        · rw [hA] at h1; simp only [Option.some.injEq, Cursor.ready.injEq, ExtCombinePC.sender.injEq] at h1
          exact Or.inl ⟨k, h0, congrArg some h1.symm⟩
        · rw [hA] at h2; cases phS with
          | waitRoom _ => simp [senderWaitingGuard] at hGS; simp [extSenderNext, hGS, Next.cursor] at h2
          | loadSrc _ _ _ | storeSlot _ _ _ _ | pubTail _ => simp [extSenderNext, Next.cursor] at h2
      · rcases hpcS with h1 | ⟨h2, hGS⟩
        · rw [hA] at h1; simp [extSenderNext, Next.cursor] at h1
        · rw [hA] at h2; cases phS with
          | loadSrc b' k' h0' =>
            simp only [extSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at h2
            have hk := congrFun h2.2.2 [none]
            simp only [ExtCombinePC.sender.injEq, ExtSenderPhase.storeSlot.injEq] at hk
            exact Or.inl ⟨k', h0', by rw [hk.1]⟩
          | waitRoom _ => simp [senderWaitingGuard] at hGS; simp [extSenderNext, hGS, Next.cursor] at h2
          | storeSlot _ _ _ _ | pubTail _ => simp [extSenderNext, Next.cursor] at h2
      · rcases hpcS with h1 | ⟨h2, hGS⟩
        · rw [hA] at h1; simp only [Option.some.injEq, Cursor.ready.injEq, ExtCombinePC.sender.injEq] at h1
          exact Or.inr (Or.inl ⟨k, h0, val, congrArg some h1.symm⟩)
        · rw [hA] at h2; cases phS with
          | waitRoom _ => simp [senderWaitingGuard] at hGS; simp [extSenderNext, hGS, Next.cursor] at h2
          | loadSrc _ _ _ | storeSlot _ _ _ _ | pubTail _ => simp [extSenderNext, Next.cursor] at h2
      · rcases hpcS with h1 | ⟨h2, hGS⟩
        · rw [hA] at h1; simp [extSenderNext, Next.cursor] at h1
        · rw [hA] at h2; cases phS with
          | storeSlot b' k' h0' val' =>
            simp only [extSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at h2
            have hk := congrFun h2.2.2 [none]
            have hbEq : b = b' := by
              by_cases h1 : h0 + 1 < E.hidden <;> by_cases h2' : h0' + 1 < E.hidden
              · simp only [h1, h2', ↓reduceIte, ExtCombinePC.sender.injEq, ExtSenderPhase.loadSrc.injEq] at hk; exact hk.1
              · by_cases hk2 : k' + 1 < E.chChunkEnd c s d b'
                · simp only [h1, h2', hk2, ↓reduceIte, ExtCombinePC.sender.injEq, ExtSenderPhase.loadSrc.injEq] at hk; exact hk.1
                · simp [h1, h2', hk2] at hk
              · by_cases hk1 : k + 1 < E.chChunkEnd c s d b
                · simp only [h1, h2', hk1, ↓reduceIte, ExtCombinePC.sender.injEq, ExtSenderPhase.loadSrc.injEq] at hk; exact hk.1
                · simp [h1, h2', hk1] at hk
              · by_cases hk1 : k + 1 < E.chChunkEnd c s d b <;> by_cases hk2 : k' + 1 < E.chChunkEnd c s d b'
                · simp only [h1, h2', hk1, hk2, ↓reduceIte, ExtCombinePC.sender.injEq, ExtSenderPhase.loadSrc.injEq] at hk; exact hk.1
                · simp [h1, h2', hk1, hk2] at hk
                · simp [h1, h2', hk1, hk2] at hk
                · simp only [h1, h2', hk1, hk2, ↓reduceIte, ExtCombinePC.sender.injEq, ExtSenderPhase.pubTail.injEq] at hk; exact hk
            exact Or.inr (Or.inl ⟨k', h0', val', by rw [hbEq]⟩)
          | waitRoom _ => simp [senderWaitingGuard] at hGS; simp [extSenderNext, hGS, Next.cursor] at h2
          | loadSrc _ _ _ => simp [extSenderNext, Next.cursor] at h2
          | pubTail _ => simp [extSenderNext, Next.cursor, extChannelSlot, extChannelTail] at h2
      · rcases hpcS with h1 | ⟨h2, hGS⟩
        · rw [hA] at h1; simp only [Option.some.injEq, Cursor.ready.injEq, ExtCombinePC.sender.injEq] at h1
          exact Or.inr (Or.inr (congrArg some h1.symm))
        · rw [hA] at h2; cases phS with
          | waitRoom _ => simp [senderWaitingGuard] at hGS; simp [extSenderNext, hGS, Next.cursor] at h2
          | loadSrc _ _ _ | storeSlot _ _ _ _ | pubTail _ => simp [extSenderNext, Next.cursor] at h2
      · rcases hpcS with h1 | ⟨h2, hGS⟩
        · rw [hA] at h1; simp [extSenderNext, Next.cursor] at h1
        · rw [hA] at h2; cases phS with
          | pubTail b' =>
            simp only [extSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at h2
            have hk := congrFun h2.2.2 [none]
            simp only [ExtCombinePC.sender.injEq, ExtSenderPhase.waitRoom.injEq] at hk
            exact Or.inr (Or.inr (by rw [show b = b' by omega]))
          | waitRoom _ => simp [senderWaitingGuard] at hGS; simp [extSenderNext, hGS, Next.cursor] at h2
          | loadSrc _ _ _ => simp [extSenderNext, Next.cursor] at h2
          | storeSlot _ _ _ _ => simp [extSenderNext, Next.cursor, extChannelSlot, extChannelTail] at h2
  rcases hMatch with ⟨k', h0', rfl⟩ | ⟨k', h0', val', rfl⟩ | rfl
  · exact ⟨by rw [hBodyS.2.2.2.1]; exact Nat.min_le_left _ _, hBodyS.2.2.2.2⟩
  · exact ⟨by rw [hBodyS.2.2.2.1]; exact Nat.min_le_left _ _, hBodyS.2.2.2.2.1⟩
  · exact ⟨by rw [hBodyS.2.1]; exact Nat.min_le_left _ _, hBodyS.2.2⟩

private theorem ext_readNat_of_count {mem : DistState} {h : History} {pend : List Outstanding} {p : Addr} {old : Nat}
    (hread : Machine.count? { mem := mem, history := h, pending := pend } (fun _ => 0) (.word p) = some old) :
    readNatCell (mem.cell p) = old := by
  simp only [Machine.count?] at hread
  simp only [readNatCell, hread, Option.getD_some]

private theorem ext_writes_put {E : ExtendedCombineParams} (m : DistState) (p : Addr) (v : MemCell) :
    (extendedCombineS4Launch E).cells.put m p v = m.putCell p v := rfl

private theorem ext_cell_putCell_of_ne (m : DistState) (p q : Addr) (v : MemCell) (h : q ≠ p) :
    (m.putCell p v).cell q = m.cell q :=
  DistState.cell_putCell_ne m h v

private theorem ext_senderAt_upd_ne {E : ExtendedCombineParams} {m : DistState} {h : History} {p : List Outstanding} {pc : Agent → Option (Cursor ExtCombinePC)}
    {c0 c : Fin E.numChannels} {s0 s d0 d : Fin E.n} {v : Option (Cursor ExtCombinePC)}
    {ph : ExtSenderPhase} (hne : (c, s, d) ≠ (c0, s0, d0)) :
    senderAt E c s d
      { mem := m, history := h, pending := p, pc := Function.update pc (extSenderAgent c0.val s0.val d0.val) v } ph ↔
    senderAt E c s d { mem := m, history := h, pending := p, pc := pc } ph := by
  have ha : extSenderAgent c.val s.val d.val ≠ extSenderAgent c0.val s0.val d0.val := fun he => hne (by
    obtain ⟨h1, h2, h3⟩ := extSenderAgent_inj he
    exact Prod.ext (Fin.ext h1) (Prod.ext (Fin.ext h2) (Fin.ext h3)))
  simp [senderAt, Function.update_of_ne ha]

private theorem ext_coordAt_upd_ne {E : ExtendedCombineParams} {m : DistState} {h : History} {p : List Outstanding} {pc : Agent → Option (Cursor ExtCombinePC)}
    {c0 c : Fin E.numChannels} {s0 s d0 d : Fin E.n} {v : Option (Cursor ExtCombinePC)}
    {ph : ExtCoordPhase} (hne : (c, s, d) ≠ (c0, s0, d0)) :
    coordAt E c s d
      { mem := m, history := h, pending := p, pc := Function.update pc (extCoordAgent c0.val s0.val d0.val) v } ph ↔
    coordAt E c s d { mem := m, history := h, pending := p, pc := pc } ph := by
  have ha : extCoordAgent c.val s.val d.val ≠ extCoordAgent c0.val s0.val d0.val := fun he => hne (by
    obtain ⟨h1, h2, h3⟩ := extCoordAgent_inj he
    exact Prod.ext (Fin.ext h1) (Prod.ext (Fin.ext h2) (Fin.ext h3)))
  simp [coordAt, Function.update_of_ne ha]

private theorem ext_redAt_upd_ne {E : ExtendedCombineParams} {m : DistState} {h : History} {p : List Outstanding} {pc : Agent → Option (Cursor ExtCombinePC)}
    {c0 c : Fin E.numChannels} {s0 s : Fin E.n} {w0 w : Fin E.numRedWarps} {v : Option (Cursor ExtCombinePC)}
    {ph : ExtRedPhase} (hne : (c, s, w) ≠ (c0, s0, w0)) :
    redAt E c s w
      { mem := m, history := h, pending := p, pc := Function.update pc (extRedAgent c0.val s0.val w0.val) v } ph ↔
    redAt E c s w { mem := m, history := h, pending := p, pc := pc } ph := by
  have ha : extRedAgent c.val s.val w.val ≠ extRedAgent c0.val s0.val w0.val := fun he => hne (by
    obtain ⟨h1, h2, h3⟩ := extRedAgent_inj he
    exact Prod.ext (Fin.ext h1) (Prod.ext (Fin.ext h2) (Fin.ext h3)))
  simp [redAt, Function.update_of_ne ha]

private theorem ext_senderAt_ready_eq {E : ExtendedCombineParams} {m : DistState} {hi : History} {p : List Outstanding} {pc : Agent → Option (Cursor ExtCombinePC)}
    {c : Fin E.numChannels} {s d : Fin E.n} {ph1 ph2 : ExtSenderPhase}
    (h : senderAt E c s d
      { mem := m, history := hi, pending := p, pc := Function.update pc (extSenderAgent c.val s.val d.val) (some (.ready (.sender ph1))) } ph2) :
    ph2 = ph1 := by
  rcases h with hR | ⟨hW, hG⟩
  · simp only [Function.update_self, Option.some.injEq, Cursor.ready.injEq, ExtCombinePC.sender.injEq] at hR
    exact hR.symm
  · simp only [Function.update_self] at hW
    cases ph2 with
    | waitRoom _ => simp [senderWaitingGuard] at hG; simp [extSenderNext, hG, Next.cursor] at hW
    | loadSrc _ _ _ | storeSlot _ _ _ _ | pubTail _ => simp [extSenderNext, Next.cursor] at hW

private theorem ext_coordAt_ready_eq {E : ExtendedCombineParams} {m : DistState} {hi : History} {p : List Outstanding} {pc : Agent → Option (Cursor ExtCombinePC)}
    {c : Fin E.numChannels} {s d : Fin E.n} {ph1 ph2 : ExtCoordPhase}
    (h : coordAt E c s d
      { mem := m, history := hi, pending := p, pc := Function.update pc (extCoordAgent c.val s.val d.val) (some (.ready (.coord ph1))) } ph2) :
    ph2 = ph1 := by
  rcases h with hR | ⟨hW, hG⟩
  · simp only [Function.update_self, Option.some.injEq, Cursor.ready.injEq, ExtCombinePC.coord.injEq] at hR
    exact hR.symm
  · simp only [Function.update_self] at hW
    cases ph2 with
    | waitTail _ => simp [coordWaitingGuard] at hG; simp [extCoordNext, hG, Next.cursor] at hW
    | pubShared _ | waitWarpHead _ _ | pubHead _ => simp [extCoordNext, Next.cursor] at hW

private theorem ext_redAt_ready_eq {E : ExtendedCombineParams} {m : DistState} {hi : History} {p : List Outstanding} {pc : Agent → Option (Cursor ExtCombinePC)}
    {c : Fin E.numChannels} {s : Fin E.n} {w : Fin E.numRedWarps} {ph1 ph2 : ExtRedPhase}
    (h : redAt E c s w
      { mem := m, history := hi, pending := p, pc := Function.update pc (extRedAgent c.val s.val w.val) (some (.ready (.red ph1))) } ph2) :
    ph2 = ph1 := by
  rcases h with hR | ⟨hW, hG⟩
  · simp only [Function.update_self, Option.some.injEq, Cursor.ready.injEq, ExtCombinePC.red.injEq] at hR
    exact hR.symm
  · simp only [Function.update_self] at hW
    cases ph2 with
    | loadSH _ _ _ _ => simp [redWaitingGuard] at hG; simp [extRedNext, hG.1, hG.2, Next.cursor] at hW
    | retireWH _ => simp [redWaitingGuard] at hG; simp [extRedNext, hG, Next.cursor] at hW
    | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ _ | storeOut _ _ _ _ | storeWH _ _ _ => simp [extRedNext, Next.cursor] at hW

private theorem ext_senderAt_ready_pc {E : ExtendedCombineParams} {m : DistState} {hi : History} {p : List Outstanding} {pc : Agent → Option (Cursor ExtCombinePC)}
    {c : Fin E.numChannels} {s d : Fin E.n} {pc1 : ExtCombinePC} {ph2 : ExtSenderPhase}
    (h : senderAt E c s d
      { mem := m, history := hi, pending := p, pc := Function.update pc (extSenderAgent c.val s.val d.val) (some (.ready pc1)) } ph2) :
    ExtCombinePC.sender ph2 = pc1 := by
  rcases h with hR | ⟨hW, hG⟩
  · simp only [Function.update_self, Option.some.injEq, Cursor.ready.injEq] at hR
    exact hR.symm
  · simp only [Function.update_self] at hW
    cases ph2 with
    | waitRoom _ => simp [senderWaitingGuard] at hG; simp [extSenderNext, hG, Next.cursor] at hW
    | loadSrc _ _ _ | storeSlot _ _ _ _ | pubTail _ => simp [extSenderNext, Next.cursor] at hW

private theorem ext_coordAt_ready_pc {E : ExtendedCombineParams} {m : DistState} {hi : History} {p : List Outstanding} {pc : Agent → Option (Cursor ExtCombinePC)}
    {c : Fin E.numChannels} {s d : Fin E.n} {pc1 : ExtCombinePC} {ph2 : ExtCoordPhase}
    (h : coordAt E c s d
      { mem := m, history := hi, pending := p, pc := Function.update pc (extCoordAgent c.val s.val d.val) (some (.ready pc1)) } ph2) :
    ExtCombinePC.coord ph2 = pc1 := by
  rcases h with hR | ⟨hW, hG⟩
  · simp only [Function.update_self, Option.some.injEq, Cursor.ready.injEq] at hR
    exact hR.symm
  · simp only [Function.update_self] at hW
    cases ph2 with
    | waitTail _ => simp [coordWaitingGuard] at hG; simp [extCoordNext, hG, Next.cursor] at hW
    | pubShared _ | waitWarpHead _ _ | pubHead _ => simp [extCoordNext, Next.cursor] at hW

private theorem ext_redAt_ready_pc {E : ExtendedCombineParams} {m : DistState} {hi : History} {p : List Outstanding} {pc : Agent → Option (Cursor ExtCombinePC)}
    {c : Fin E.numChannels} {s : Fin E.n} {w : Fin E.numRedWarps} {pc1 : ExtCombinePC} {ph2 : ExtRedPhase}
    (h : redAt E c s w
      { mem := m, history := hi, pending := p, pc := Function.update pc (extRedAgent c.val s.val w.val) (some (.ready pc1)) } ph2) :
    ExtCombinePC.red ph2 = pc1 := by
  rcases h with hR | ⟨hW, hG⟩
  · simp only [Function.update_self, Option.some.injEq, Cursor.ready.injEq] at hR
    exact hR.symm
  · simp only [Function.update_self] at hW
    cases ph2 with
    | loadSH _ _ _ _ => simp [redWaitingGuard] at hG; simp [extRedNext, hG.1, hG.2, Next.cursor] at hW
    | retireWH _ => simp [redWaitingGuard] at hG; simp [extRedNext, hG, Next.cursor] at hW
    | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ _ | storeOut _ _ _ _ | storeWH _ _ _ => simp [extRedNext, Next.cursor] at hW


/-! ### `step.fire` preservation for sender, coordinator, and reduction warps -/

set_option maxHeartbeats 1200000 in
private theorem extHBInv_step_fire_sender {E : ExtendedCombineParams}
    {back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)} {σ₀ : DistState}
    {cfg : Config ExtCombinePC} {c0 : Fin E.numChannels} {s0 d0 : Fin E.n}
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → ExtCombinePC}
    {final : Machine} {values : List (Option MemCell)}
    (inv : ExtExecInv E back false false σ₀ cfg) (H : ExtHBInv E cfg)
    (atPC : cfg.pc (extSenderAgent c0.val s0.val d0.val) = some (.waiting h t k))
    (events : FireGroup (extendedCombineS4Launch E) (extSenderAgent c0.val s0.val d0.val)
      cfg.toMachine (h :: t) final values) :
    ExtHBInv E
      { mem := final.mem
        history := final.history
        pending := final.pending
        pc := Function.update cfg.pc (extSenderAgent c0.val s0.val d0.val) (some (.ready (k values))) } := by
  rcases inv.sender c0 s0 d0 with ⟨oS, hpcS, _, hBodyS⟩
  cases oS with
  | none => rw [hpcS] at atPC; cases atPC
  | some phS =>
    rcases hpcS with hRd | ⟨hW, hGS⟩
    · rw [hRd] at atPC; cases atPC
    · rw [atPC] at hW
      cases phS with
      | waitRoom b =>
        simp only [senderWaitingGuard] at hGS
        simp only [extSenderNext, hGS, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
        obtain ⟨rfl, rfl, rfl⟩ := hW
        obtain ⟨mem', pend', v, f1, rfl, rfl⟩ := fireGroup_singleton_inv events
        cases f1 with
        | wait _ _ _ _ _ old hread hge =>
          have hmHeadEq := ext_readNat_of_count hread
          change readNatCell (cfg.mem.cell _) = old at hmHeadEq
          simp only [Cmp.holds] at hge
          let occ : Occurrence := .issued (extSenderAgent c0.val s0.val d0.val)
            ⟨extSenderAgent c0.val s0.val d0.val,
              .wait (.word (extChannelHead c0.val s0.val d0.val)) .ge (E.chChunkEnd c0 s0 d0 b - E.cap) (.atomic .sys .acquire), .noValue⟩
          have hnoS : ∀ (c : Fin E.numChannels) (s d : Fin E.n) (sl : Fin E.cap) (h : Fin E.hidden) kd mo,
              ¬ occ.access (extChannelSlot E.cap E.hidden c.val s.val d.val sl.val h.val) kd mo :=
            fun _ _ _ _ _ => ext_occ_wait_no_access_of_ne_reg (by simp [extChannelHead, extChannelSlot])
          refine {
            wellTyped := extWellTyped_snoc H.wellTyped (fun p kd mo ha => by
              simp only [occ, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
              obtain ⟨_, rfl, rfl⟩ := ha; exact .sysSync (Or.inr rfl) .acquire rfl)
            slotOrd := fun c s d sl h => extSlotOrd_noAccess (H.slotOrd c s d sl h) (hnoS c s d sl h)
            noReadBefore := fun c s d w k h hST hk =>
              extNoReadBefore_snoc H c s d w k h le_rfl hST hk (fun _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
            tailHB := fun c s d hpos =>
              extTailHB_snoc H c s d rfl le_rfl (fun kd mo => ext_occ_wait_no_write kd mo)
                (fun r h _ _ _ => hnoS c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            coordTailHB := fun c s d b' hC =>
              extCoordTailHB_snoc H c s d b'
                (by simpa [coordAt, Function.update_of_ne (extSenderAgent_ne_coord _ _ _ _ _ _).symm] using hC)
                le_rfl (fun r h _ _ _ => hnoS c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
            sharedTailHB := fun c s d hpos =>
              extSharedTailHB_snoc H c s d rfl le_rfl (fun kd mo => ext_occ_wait_no_write kd mo)
                (fun r h _ _ _ => hnoS c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            redWaitHB := fun c s d w sl hR =>
              extRedWaitHB_snoc H c s d w sl
                (by simpa [redAt, Function.update_of_ne (extSenderAgent_ne_red _ _ _ _ _ _).symm] using hR)
                (fun h _ => hnoS c s d sl h)
            warpHeadHB := fun c s d w hpos =>
              extWarpHeadHB_snoc H c s d w rfl le_rfl (fun kd mo => ext_occ_wait_no_write kd mo)
                (fun k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            coordHeadHB := fun c s d b' w hC =>
              extCoordHeadHB_snoc H c s d b' w
                (by simpa [coordAt, Function.update_of_ne (extSenderAgent_ne_coord _ _ _ _ _ _).symm] using hC)
                le_rfl (fun k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
            headHB := fun c s d hpos =>
              extHeadHB_snoc H c s d rfl le_rfl (fun kd mo => ext_occ_wait_no_write kd mo)
                (fun w k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            senderWaitHB := fun c s d b' hcapB hS => by
              by_cases hEq : (c, s, d) = (c0, s0, d0)
              · simp only [Prod.mk.injEq] at hEq; obtain ⟨rfl, rfl, rfl⟩ := hEq
                have hbEq : b' = b := by
                  rcases hS with ⟨_, _, hA⟩ | ⟨_, _, _, hA⟩ | hA
                  · have := ext_senderAt_ready_eq hA; injection this
                  · have := ext_senderAt_ready_eq hA; cases this
                  · have := ext_senderAt_ready_eq hA; cases this
                subst b'
                have hHeadPos : 0 < readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val)) := by
                  rw [hmHeadEq]; omega
                obtain ⟨i, hi, x, hix, hev, hnw, hhb⟩ := H.headHB c s d hHeadPos
                have hmSTLe : readNatCell (cfg.mem.cell (extSharedTail c.val s.val d.val)) ≤ b * E.chunk := by
                  have h1 := inv.st_le_tail c s d; rw [hBodyS, Nat.min_eq_left (Nat.le_of_lt hGS)] at h1; exact h1
                refine ⟨cfg.history.length, by simp, occ, by simp [occ], rfl, fun w k h hk1 hk2 j y kd mo hjy hp ha => ?_⟩
                rcases extGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                · have h1 := hhb w k h (by omega) (by rw [hmHeadEq]; omega) j y kd mo hjy' hp ha
                  exact Relation.TransGen.trans (extSimpleHB_append h1 occ)
                    (extSimpleHB_sync hi hix hev rfl rfl hnw extSyncEdge_sys)
                · exact absurd ha (hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h kd mo)
              · have hPrev : (∃ k h0, senderAt E c s d cfg (.loadSrc b' k h0)) ∨
                    (∃ k h0 val, senderAt E c s d cfg (.storeSlot b' k h0 val)) ∨
                    senderAt E c s d cfg (.pubTail b') := by
                  rcases hS with ⟨k, h0, hA⟩ | ⟨k, h0, val, hA⟩ | hA
                  · exact Or.inl ⟨k, h0, (ext_senderAt_upd_ne hEq).mp hA⟩
                  · exact Or.inr (Or.inl ⟨k, h0, val, (ext_senderAt_upd_ne hEq).mp hA⟩)
                  · exact Or.inr (Or.inr ((ext_senderAt_upd_ne hEq).mp hA))
                exact extSenderWaitHB_snoc H c s d b' hcapB hPrev
                  (fun w k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
          }
      | loadSrc b k0 h0 =>
        simp only [extSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
        obtain ⟨rfl, rfl, rfl⟩ := hW
        obtain ⟨mem', pend', v, f1, rfl, rfl⟩ := fireGroup_singleton_inv events
        cases f1 with
        | load _ _ _ =>
          let occ : Occurrence := .issued (extSenderAgent c0.val s0.val d0.val)
            ⟨extSenderAgent c0.val s0.val d0.val,
              .access .load (extXAddr E.hidden d0.val (E.off c0 s0 d0 + k0) h0) .plain, .noValue⟩
          refine extHBInv_frame_neutral H rfl
            (fun p kd mo ha => by
              simp only [occ, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
              obtain ⟨rfl, rfl, _⟩ := ha; exact .readOnly (Or.inl rfl) rfl)
            (fun _ _ _ _ _ => ext_occ_issued_no_access_of_ne_reg (by simp [extXAddr, extChannelSlot]))
            (fun _ _ _ _ kd mo => ⟨ext_occ_load_no_write kd mo, ext_occ_load_no_write kd mo,
              ext_occ_load_no_write kd mo, ext_occ_load_no_write kd mo⟩)
            (fun _ _ _ _ => ⟨rfl, rfl, rfl, rfl⟩)
            (fun c s d b' hC => by simpa [coordAt, Function.update_of_ne (extSenderAgent_ne_coord _ _ _ _ _ _).symm] using hC)
            (fun c s d w sl hR => by simpa [redAt, Function.update_of_ne (extSenderAgent_ne_red _ _ _ _ _ _).symm] using hR)
            (fun c s d b' w hC => by simpa [coordAt, Function.update_of_ne (extSenderAgent_ne_coord _ _ _ _ _ _).symm] using hC) ?_
          intro c s d b' hS
          by_cases hEq : (c, s, d) = (c0, s0, d0)
          · simp only [Prod.mk.injEq] at hEq; obtain ⟨rfl, rfl, rfl⟩ := hEq
            have hbEq : b' = b := by
              rcases hS with ⟨_, _, hA⟩ | ⟨_, _, _, hA⟩ | hA
              · have := ext_senderAt_ready_eq hA; cases this
              · have := ext_senderAt_ready_eq hA; injection this
              · have := ext_senderAt_ready_eq hA; cases this
            subst hbEq; exact Or.inl ⟨k0, h0, Or.inr ⟨atPC, trivial⟩⟩
          · rcases hS with ⟨k, h1, hA⟩ | ⟨k, h1, val, hA⟩ | hA
            · exact Or.inl ⟨k, h1, (ext_senderAt_upd_ne hEq).mp hA⟩
            · exact Or.inr (Or.inl ⟨k, h1, val, (ext_senderAt_upd_ne hEq).mp hA⟩)
            · exact Or.inr (Or.inr ((ext_senderAt_upd_ne hEq).mp hA))
      | storeSlot b k0 h0 val =>
        simp only [extSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
        obtain ⟨rfl, rfl, rfl⟩ := hW
        obtain ⟨mem', pend', v, f1, rfl, rfl⟩ := fireGroup_singleton_inv events
        cases f1 with
        | store _ _ _ _ =>
          simp only [ext_writes_put, Bool.false_eq_true, ↓reduceIte]
          obtain ⟨hkLo, hkHi, hh0, hmTailEq, hHeadBound, _⟩ := hBodyS
          have hEndLeCnt := E.chChunkEnd_le_count c0 s0 d0 b
          have hmTail : readNatCell (cfg.mem.cell (extChannelTail c0.val s0.val d0.val)) = b * E.chunk := by
            rw [hmTailEq, Nat.min_eq_left (by omega)]
          let p0 : Addr := extChannelSlot E.cap E.hidden c0.val s0.val d0.val (k0 % E.cap) h0
          let occ : Occurrence := .issued (extSenderAgent c0.val s0.val d0.val)
            ⟨extSenderAgent c0.val s0.val d0.val, .access .store p0 .plain, .store (MemCell.real val)⟩
          have hSyncMem : ∀ (c : Fin E.numChannels) (s d : Fin E.n) (w : Fin E.numRedWarps),
              (cfg.mem.putCell p0 (MemCell.real val)).cell (extChannelTail c.val s.val d.val) = cfg.mem.cell (extChannelTail c.val s.val d.val) ∧
              (cfg.mem.putCell p0 (MemCell.real val)).cell (extSharedTail c.val s.val d.val) = cfg.mem.cell (extSharedTail c.val s.val d.val) ∧
              (cfg.mem.putCell p0 (MemCell.real val)).cell (extWarpHead c.val s.val w.val d.val) = cfg.mem.cell (extWarpHead c.val s.val w.val d.val) ∧
              (cfg.mem.putCell p0 (MemCell.real val)).cell (extChannelHead c.val s.val d.val) = cfg.mem.cell (extChannelHead c.val s.val d.val) :=
            fun c s d w =>
              ⟨ext_cell_putCell_of_ne _ _ _ _ (fun h => by have := congrArg Addr.region h; simp [p0, extChannelSlot, extChannelTail] at this),
               ext_cell_putCell_of_ne _ _ _ _ (fun h => by have := congrArg Addr.region h; simp [p0, extChannelSlot, extSharedTail] at this),
               ext_cell_putCell_of_ne _ _ _ _ (fun h => by have := congrArg Addr.region h; simp [p0, extChannelSlot, extWarpHead] at this),
               ext_cell_putCell_of_ne _ _ _ _ (fun h => by have := congrArg Addr.region h; simp [p0, extChannelSlot, extChannelHead] at this)⟩
          have hNotRed : ∀ (c : Fin E.numChannels) (s : Fin E.n) (w : Fin E.numRedWarps),
              occ.program? = some (extRedAgent c.val s.val w.val) → False := by
            intro c s w hp; simp only [occ, Occurrence.program?, Option.some.injEq] at hp
            exact extSenderAgent_ne_red _ _ _ _ _ _ hp
          have hNotSlotOfNe : ∀ (c : Fin E.numChannels) (s d : Fin E.n) (sl : Fin E.cap) (h : Fin E.hidden),
              ((c, s, d) ≠ (c0, s0, d0) ∨ sl.val ≠ k0 % E.cap ∨ h.val ≠ h0) →
              ∀ kd mo, ¬ occ.access (extChannelSlot E.cap E.hidden c.val s.val d.val sl.val h.val) kd mo := by
            intro c s d sl h hne kd mo ha
            simp only [occ, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
            have hInj := extChannelSlot_inj h.isLt hh0 ha.2.1
            rcases hne with hne | hne | hne
            · exact hne (Prod.ext (Fin.ext hInj.1) (Prod.ext (Fin.ext hInj.2.1) (Fin.ext hInj.2.2.1)))
            · exact hne hInj.2.2.2.1
            · exact hne hInj.2.2.2.2
          have hNoSyncW : ∀ (q : Addr), q.region ≠ "channel_x_buffers" →
              ∀ kd mo, occ.access q kd mo → kd.writes = false := by
            intro q hreg kd mo ha
            simp only [occ, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
            exact absurd (ha.2.1 ▸ rfl) hreg
          have wAny : Fin E.numRedWarps := ⟨0, E.hRedWarps⟩
          refine {
            wellTyped := extWellTyped_snoc H.wellTyped (fun p kd mo ha => by
              simp only [occ, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
              obtain ⟨rfl, rfl, rfl⟩ := ha
              exact .slot c0 s0 d0 ⟨k0 % E.cap, Nat.mod_lt _ E.cap_pos⟩ ⟨h0, hh0⟩ rfl rfl (Or.inl ⟨rfl, rfl⟩))
            slotOrd := fun c s d sl h => by
              by_cases hHit : (c, s, d) = (c0, s0, d0) ∧ sl.val = k0 % E.cap ∧ h.val = h0
              · obtain ⟨hcsd, hsl, hhEq⟩ := hHit
                simp only [Prod.mk.injEq] at hcsd; obtain ⟨hcEq, hsEq, hdEq⟩ := hcsd
                subst c0; subst s0; subst d0
                apply extSlotOrd_extend (H.slotOrd c s d sl h)
                intro j x kd1 kd2 m1 m2 hjx hx _ _
                have hjlt : j < cfg.history.length := (List.getElem?_eq_some_iff.mp hjx).1
                cases H.wellTyped j x hjx _ kd1 m1 hx with
                | readOnly hreg _ => rcases hreg with h1 | h1 <;> simp [extChannelSlot] at h1
                | sysSync hreg _ _ => rcases hreg with h1 | h1 <;> simp [extChannelSlot] at h1
                | ctaSync _ _ hreg _ _ _ _ => rcases hreg with h1 | h1 <;> simp [extChannelSlot] at h1
                | recvOut _ _ _ hp _ => have := congrArg Addr.region hp; simp [extChannelSlot, extRecvOut] at this
                | slot c' s' d' sl' h' hp _ hprog =>
                  have hInj := extChannelSlot_inj h.isLt h'.isLt hp
                  have hc' : c' = c := Fin.ext hInj.1.symm
                  have hs' : s' = s := Fin.ext hInj.2.1.symm
                  have hd' : d' = d := Fin.ext hInj.2.2.1.symm
                  subst c'; subst s'; subst d'
                  rcases hprog with ⟨hpS, _⟩ | ⟨w, hpR, _⟩
                  · exact extSimpleHB_po hjlt hjx hpS rfl
                  · by_cases hCapB : E.cap < E.chChunkEnd c s d b
                    · obtain ⟨i0, hi0, x0, hix0, hp0, hhb0⟩ := H.senderWaitHB c s d b hCapB
                        (Or.inr (Or.inl ⟨k0, h0, val, Or.inr ⟨atPC, trivial⟩⟩))
                      have h1 := hhb0 w k0 h hkLo hkHi j x kd1 m1 hjx hpR (by simpa [hsl] using hx)
                      exact Relation.TransGen.trans (extSimpleHB_append (by simpa [hsl] using h1) occ)
                        (extSimpleHB_po hi0 hix0 hp0 rfl)
                    · have hmSTLe : readNatCell (cfg.mem.cell (extSharedTail c.val s.val d.val)) ≤ k0 := by
                        have := inv.st_le_tail c s d; omega
                      exact absurd (by simpa [hsl] using hx)
                        (H.noReadBefore c s d w k0 h hmSTLe (by omega) j x kd1 m1 hjx hpR)
              · apply extSlotOrd_noAccess (H.slotOrd c s d sl h)
                exact hNotSlotOfNe c s d sl h (by by_contra hn; push Not at hn; exact hHit hn)
            noReadBefore := fun c s d w k h hST hk =>
              extNoReadBefore_snoc H c s d w k h (by rw [(hSyncMem c s d w).2.1]) hST hk
                (fun hp => False.elim (hNotRed c s w hp))
            tailHB := fun c s d hpos =>
              extTailHB_snoc H c s d (by rw [(hSyncMem c s d wAny).1]) (by rw [(hSyncMem c s d wAny).2.2.2])
                (hNoSyncW _ (by simp [extChannelTail]))
                (fun r h hH hT hp => by
                  have hcsd : (c, s, d) = (c0, s0, d0) := by
                    simp only [occ, Occurrence.program?, Option.some.injEq] at hp
                    obtain ⟨h1, h2, h3⟩ := extSenderAgent_inj hp
                    exact Prod.ext (Fin.ext h1.symm) (Prod.ext (Fin.ext h2.symm) (Fin.ext h3.symm))
                  simp only [Prod.mk.injEq] at hcsd; obtain ⟨rfl, rfl, rfl⟩ := hcsd
                  rw [(hSyncMem c s d wAny).2.2.2] at hH; rw [(hSyncMem c s d wAny).1] at hT
                  have hne := extSlot_ne_mod E.cap_pos (by omega : r < k0) (by omega : k0 < r + E.cap)
                  exact hNotSlotOfNe c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h (Or.inr (Or.inl hne)))
                hpos
            coordTailHB := fun c s d b' hC =>
              extCoordTailHB_snoc H c s d b'
                (by simpa [coordAt, Function.update_of_ne (extSenderAgent_ne_coord _ _ _ _ _ _).symm] using hC)
                (by rw [(hSyncMem c s d wAny).2.2.2])
                (fun r h hH hE hp => by
                  have hcsd : (c, s, d) = (c0, s0, d0) := by
                    simp only [occ, Occurrence.program?, Option.some.injEq] at hp
                    obtain ⟨h1, h2, h3⟩ := extSenderAgent_inj hp
                    exact Prod.ext (Fin.ext h1.symm) (Prod.ext (Fin.ext h2.symm) (Fin.ext h3.symm))
                  simp only [Prod.mk.injEq] at hcsd; obtain ⟨rfl, rfl, rfl⟩ := hcsd
                  rw [(hSyncMem c s d wAny).2.2.2] at hH
                  have hEndLeT := extCoordAt_pubShared_bounds inv
                    (by simpa [coordAt, Function.update_of_ne (extSenderAgent_ne_coord _ _ _ _ _ _).symm] using hC)
                  have hne := extSlot_ne_mod E.cap_pos (by omega : r < k0) (by omega : k0 < r + E.cap)
                  exact hNotSlotOfNe c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h (Or.inr (Or.inl hne)))
            sharedTailHB := fun c s d hpos =>
              extSharedTailHB_snoc H c s d (by rw [(hSyncMem c s d wAny).2.1]) (by rw [(hSyncMem c s d wAny).2.2.2])
                (hNoSyncW _ (by simp [extSharedTail]))
                (fun r h hH hST hp => by
                  have hcsd : (c, s, d) = (c0, s0, d0) := by
                    simp only [occ, Occurrence.program?, Option.some.injEq] at hp
                    obtain ⟨h1, h2, h3⟩ := extSenderAgent_inj hp
                    exact Prod.ext (Fin.ext h1.symm) (Prod.ext (Fin.ext h2.symm) (Fin.ext h3.symm))
                  simp only [Prod.mk.injEq] at hcsd; obtain ⟨rfl, rfl, rfl⟩ := hcsd
                  rw [(hSyncMem c s d wAny).2.2.2] at hH; rw [(hSyncMem c s d wAny).2.1] at hST
                  have hSTLeT := inv.st_le_tail c s d
                  have hne := extSlot_ne_mod E.cap_pos (by omega : r < k0) (by omega : k0 < r + E.cap)
                  exact hNotSlotOfNe c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h (Or.inr (Or.inl hne)))
                hpos
            redWaitHB := fun c s d w sl hR => by
              have hRPrev : ∃ t h1 acc sh e, h1 < E.hidden ∧ e.toNat % E.cap = sl.val ∧
                  redAt E c s w cfg (.loadSlot t d.val h1 acc sh e) := by
                simpa [redAt, Function.update_of_ne (extSenderAgent_ne_red _ _ _ _ _ _).symm] using hR
              apply extRedWaitHB_snoc H c s d w sl hRPrev
              intro h hp
              have hcsd : (c, s, d) = (c0, s0, d0) := by
                simp only [occ, Occurrence.program?, Option.some.injEq] at hp
                obtain ⟨h1, h2, h3⟩ := extSenderAgent_inj hp
                exact Prod.ext (Fin.ext h1.symm) (Prod.ext (Fin.ext h2.symm) (Fin.ext h3.symm))
              simp only [Prod.mk.injEq] at hcsd; obtain ⟨rfl, rfl, rfl⟩ := hcsd
              obtain ⟨r, hrSl, hHeadR, _, hRLtST⟩ := extRedAt_loadSlot_bounds inv hRPrev
              have hSTLeT := inv.st_le_tail c s d
              have hne : sl.val ≠ k0 % E.cap := hrSl ▸ extSlot_ne_mod E.cap_pos (by omega : r < k0) (by omega : k0 < r + E.cap)
              exact hNotSlotOfNe c s d sl h (Or.inr (Or.inl hne))
            warpHeadHB := fun c s d w hpos =>
              extWarpHeadHB_snoc H c s d w (by rw [(hSyncMem c s d w).2.2.1]) (by rw [(hSyncMem c s d w).2.1])
                (hNoSyncW _ (by simp [extWarpHead])) (fun _ _ _ _ hp => False.elim (hNotRed c s w hp)) hpos
            coordHeadHB := fun c s d b' w hC =>
              extCoordHeadHB_snoc H c s d b' w
                (by simpa [coordAt, Function.update_of_ne (extSenderAgent_ne_coord _ _ _ _ _ _).symm] using hC)
                (by rw [(hSyncMem c s d w).2.1]) (fun _ _ _ _ hp => False.elim (hNotRed c s w hp))
            headHB := fun c s d hpos =>
              extHeadHB_snoc H c s d (by rw [(hSyncMem c s d wAny).2.2.2]) (by rw [(hSyncMem c s d wAny).2.1])
                (hNoSyncW _ (by simp [extChannelHead])) (fun w _ _ _ _ hp => False.elim (hNotRed c s w hp)) hpos
            senderWaitHB := fun c s d b' hcapB hS => by
              have hPrev : (∃ k h1, senderAt E c s d cfg (.loadSrc b' k h1)) ∨
                  (∃ k h1 val', senderAt E c s d cfg (.storeSlot b' k h1 val')) ∨
                  senderAt E c s d cfg (.pubTail b') := by
                by_cases hEq : (c, s, d) = (c0, s0, d0)
                · simp only [Prod.mk.injEq] at hEq; obtain ⟨rfl, rfl, rfl⟩ := hEq
                  have hbEq : b' = b := by
                    rcases hS with ⟨_, _, hA⟩ | ⟨_, _, _, hA⟩ | hA
                    · have := ext_senderAt_ready_pc hA
                      split_ifs at this <;> simp at this
                      · exact this.1
                      · exact this.1
                    · have := ext_senderAt_ready_pc hA
                      split_ifs at this <;> simp at this
                    · have := ext_senderAt_ready_pc hA
                      split_ifs at this <;> simp at this
                      exact this
                  subst hbEq; exact Or.inr (Or.inl ⟨k0, h0, val, Or.inr ⟨atPC, trivial⟩⟩)
                · rcases hS with ⟨k, h1, hA⟩ | ⟨k, h1, val', hA⟩ | hA
                  · exact Or.inl ⟨k, h1, (ext_senderAt_upd_ne hEq).mp hA⟩
                  · exact Or.inr (Or.inl ⟨k, h1, val', (ext_senderAt_upd_ne hEq).mp hA⟩)
                  · exact Or.inr (Or.inr ((ext_senderAt_upd_ne hEq).mp hA))
              exact extSenderWaitHB_snoc H c s d b' hcapB hPrev
                (fun w _ _ _ _ hp => False.elim (hNotRed c s w hp))
          }
      | pubTail b =>
        simp only [extSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
        obtain ⟨rfl, rfl, rfl⟩ := hW
        obtain ⟨mem', pend', v, f1, rfl, rfl⟩ := fireGroup_singleton_inv events
        cases f1 with
        | store _ _ _ _ =>
          simp only [ext_writes_put, Bool.false_eq_true, ↓reduceIte]
          let p0 : Addr := extChannelTail c0.val s0.val d0.val
          let occ : Occurrence := .issued (extSenderAgent c0.val s0.val d0.val)
            ⟨extSenderAgent c0.val s0.val d0.val, .access .store p0 (.atomic .sys .release),
              .store (.of .nat (E.chChunkEnd c0 s0 d0 b))⟩
          have hnoS : ∀ (c : Fin E.numChannels) (s d : Fin E.n) (sl : Fin E.cap) (h : Fin E.hidden) kd mo,
              ¬ occ.access (extChannelSlot E.cap E.hidden c.val s.val d.val sl.val h.val) kd mo :=
            fun _ _ _ _ _ => ext_occ_issued_no_access_of_ne_reg (by simp [p0, extChannelTail, extChannelSlot])
          have hSyncMem : ∀ (c : Fin E.numChannels) (s d : Fin E.n) (w : Fin E.numRedWarps),
              (cfg.mem.putCell p0 (.of .nat (E.chChunkEnd c0 s0 d0 b))).cell (extSharedTail c.val s.val d.val) = cfg.mem.cell (extSharedTail c.val s.val d.val) ∧
              (cfg.mem.putCell p0 (.of .nat (E.chChunkEnd c0 s0 d0 b))).cell (extWarpHead c.val s.val w.val d.val) = cfg.mem.cell (extWarpHead c.val s.val w.val d.val) ∧
              (cfg.mem.putCell p0 (.of .nat (E.chChunkEnd c0 s0 d0 b))).cell (extChannelHead c.val s.val d.val) = cfg.mem.cell (extChannelHead c.val s.val d.val) :=
            fun c s d w =>
              ⟨ext_cell_putCell_of_ne _ _ _ _ (fun h => by have := congrArg Addr.region h; simp [p0, extChannelTail, extSharedTail] at this),
               ext_cell_putCell_of_ne _ _ _ _ (fun h => by have := congrArg Addr.region h; simp [p0, extChannelTail, extWarpHead] at this),
               ext_cell_putCell_of_ne _ _ _ _ (fun h => by have := congrArg Addr.region h; simp [p0, extChannelTail, extChannelHead] at this)⟩
          have hNoSyncW : ∀ (q : Addr), q.region ≠ "channel_tail_idx" →
              ∀ kd mo, occ.access q kd mo → kd.writes = false := by
            intro q hreg kd mo ha
            simp only [occ, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
            exact absurd (ha.2.1 ▸ rfl) hreg
          have wAny : Fin E.numRedWarps := ⟨0, E.hRedWarps⟩
          refine {
            wellTyped := extWellTyped_snoc H.wellTyped (fun p kd mo ha => by
              simp only [occ, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
              obtain ⟨_, rfl, rfl⟩ := ha; exact .sysSync (Or.inl rfl) .release rfl)
            slotOrd := fun c s d sl h => extSlotOrd_noAccess (H.slotOrd c s d sl h) (hnoS c s d sl h)
            noReadBefore := fun c s d w k h hST hk =>
              extNoReadBefore_snoc H c s d w k h (by rw [(hSyncMem c s d w).1]) hST hk
                (fun _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
            tailHB := fun c s d hpos => by
              by_cases hEq : (c, s, d) = (c0, s0, d0)
              · simp only [Prod.mk.injEq] at hEq; obtain ⟨rfl, rfl, rfl⟩ := hEq
                refine ⟨cfg.history.length, by simp, occ, by simp [occ, p0], rfl, extNoWriteAfter_self cfg.history occ p0,
                  fun r h _ _ j y kd mo hjy hp ha => ?_⟩
                rcases extGetElem?_snoc_cases hjy with ⟨hjlt, hjy'⟩ | ⟨_, rfl⟩
                · exact extSimpleHB_po hjlt hjy' hp rfl
                · exact absurd ha (hnoS c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h kd mo)
              · have hpNe : p0 ≠ extChannelTail c.val s.val d.val := fun he => hEq (by
                  obtain ⟨h1, h2, h3⟩ := extChannelTail_inj he
                  exact Prod.ext (Fin.ext h1.symm) (Prod.ext (Fin.ext h2.symm) (Fin.ext h3.symm)))
                exact extTailHB_snoc H c s d (by rw [ext_cell_putCell_of_ne _ _ _ _ hpNe.symm])
                  (by rw [(hSyncMem c s d wAny).2.2])
                  (ext_occ_store_no_write_of_ne hpNe)
                  (fun r h _ _ _ => hnoS c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            coordTailHB := fun c s d b' hC =>
              extCoordTailHB_snoc H c s d b'
                (by simpa [coordAt, Function.update_of_ne (extSenderAgent_ne_coord _ _ _ _ _ _).symm] using hC)
                (by rw [(hSyncMem c s d wAny).2.2])
                (fun r h _ _ _ => hnoS c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
            sharedTailHB := fun c s d hpos =>
              extSharedTailHB_snoc H c s d (by rw [(hSyncMem c s d wAny).1]) (by rw [(hSyncMem c s d wAny).2.2])
                (hNoSyncW _ (by simp [extSharedTail]))
                (fun r h _ _ _ => hnoS c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            redWaitHB := fun c s d w sl hR =>
              extRedWaitHB_snoc H c s d w sl
                (by simpa [redAt, Function.update_of_ne (extSenderAgent_ne_red _ _ _ _ _ _).symm] using hR)
                (fun h _ => hnoS c s d sl h)
            warpHeadHB := fun c s d w hpos =>
              extWarpHeadHB_snoc H c s d w (by rw [(hSyncMem c s d w).2.1]) (by rw [(hSyncMem c s d w).1])
                (hNoSyncW _ (by simp [extWarpHead]))
                (fun k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            coordHeadHB := fun c s d b' w hC =>
              extCoordHeadHB_snoc H c s d b' w
                (by simpa [coordAt, Function.update_of_ne (extSenderAgent_ne_coord _ _ _ _ _ _).symm] using hC)
                (by rw [(hSyncMem c s d w).1])
                (fun k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
            headHB := fun c s d hpos =>
              extHeadHB_snoc H c s d (by rw [(hSyncMem c s d wAny).2.2]) (by rw [(hSyncMem c s d wAny).1])
                (hNoSyncW _ (by simp [extChannelHead]))
                (fun w k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            senderWaitHB := fun c s d b' hcapB hS => by
              by_cases hEq : (c, s, d) = (c0, s0, d0)
              · simp only [Prod.mk.injEq] at hEq; obtain ⟨rfl, rfl, rfl⟩ := hEq
                rcases hS with ⟨_, _, hA⟩ | ⟨_, _, _, hA⟩ | hA <;>
                  have := ext_senderAt_ready_eq hA <;> cases this
              · have hPrev : (∃ k h1, senderAt E c s d cfg (.loadSrc b' k h1)) ∨
                    (∃ k h1 val', senderAt E c s d cfg (.storeSlot b' k h1 val')) ∨
                    senderAt E c s d cfg (.pubTail b') := by
                  rcases hS with ⟨k, h1, hA⟩ | ⟨k, h1, val', hA⟩ | hA
                  · exact Or.inl ⟨k, h1, (ext_senderAt_upd_ne hEq).mp hA⟩
                  · exact Or.inr (Or.inl ⟨k, h1, val', (ext_senderAt_upd_ne hEq).mp hA⟩)
                  · exact Or.inr (Or.inr ((ext_senderAt_upd_ne hEq).mp hA))
                exact extSenderWaitHB_snoc H c s d b' hcapB hPrev
                  (fun w k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
          }


set_option maxHeartbeats 1200000 in
private theorem extHBInv_step_fire_coord {E : ExtendedCombineParams}
    {back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)} {σ₀ : DistState}
    {cfg : Config ExtCombinePC} {c0 : Fin E.numChannels} {s0 d0 : Fin E.n}
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → ExtCombinePC}
    {final : Machine} {values : List (Option MemCell)}
    (inv : ExtExecInv E back false false σ₀ cfg) (H : ExtHBInv E cfg)
    (atPC : cfg.pc (extCoordAgent c0.val s0.val d0.val) = some (.waiting h t k))
    (events : FireGroup (extendedCombineS4Launch E) (extCoordAgent c0.val s0.val d0.val)
      cfg.toMachine (h :: t) final values) :
    ExtHBInv E
      { mem := final.mem
        history := final.history
        pending := final.pending
        pc := Function.update cfg.pc (extCoordAgent c0.val s0.val d0.val) (some (.ready (k values))) } := by
  have wAny : Fin E.numRedWarps := ⟨0, E.hRedWarps⟩
  rcases inv.coord c0 s0 d0 with ⟨oC, hpcC, hBodyC⟩
  cases oC with
  | none => rw [hpcC] at atPC; cases atPC
  | some phC =>
    rcases hpcC with hRd | ⟨hW, hGC⟩
    · rw [hRd] at atPC; cases atPC
    · rw [atPC] at hW
      cases phC with
      | waitTail b =>
        simp only [coordWaitingGuard] at hGC
        simp only [extCoordNext, hGC, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
        obtain ⟨rfl, rfl, rfl⟩ := hW
        obtain ⟨mem', pend', v, f1, rfl, rfl⟩ := fireGroup_singleton_inv events
        cases f1 with
        | wait _ _ _ _ _ old hread hge =>
          have hmTailEq := ext_readNat_of_count hread
          change readNatCell (cfg.mem.cell _) = old at hmTailEq
          simp only [Cmp.holds] at hge
          let occ : Occurrence := .issued (extCoordAgent c0.val s0.val d0.val)
            ⟨extCoordAgent c0.val s0.val d0.val,
              .wait (.word (extChannelTail c0.val s0.val d0.val)) .ge (E.chChunkEnd c0 s0 d0 b) (.atomic .sys .acquire), .noValue⟩
          have hnoS : ∀ (c : Fin E.numChannels) (s d : Fin E.n) (sl : Fin E.cap) (h : Fin E.hidden) kd mo,
              ¬ occ.access (extChannelSlot E.cap E.hidden c.val s.val d.val sl.val h.val) kd mo :=
            fun _ _ _ _ _ => ext_occ_wait_no_access_of_ne_reg (by simp [extChannelTail, extChannelSlot])
          refine {
            wellTyped := extWellTyped_snoc H.wellTyped (fun p kd mo ha => by
              simp only [occ, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
              obtain ⟨_, rfl, rfl⟩ := ha; exact .sysSync (Or.inl rfl) .acquire rfl)
            slotOrd := fun c s d sl h => extSlotOrd_noAccess (H.slotOrd c s d sl h) (hnoS c s d sl h)
            noReadBefore := fun c s d w k h hST hk =>
              extNoReadBefore_snoc H c s d w k h le_rfl hST hk (fun _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
            tailHB := fun c s d hpos =>
              extTailHB_snoc H c s d rfl le_rfl (fun kd mo => ext_occ_wait_no_write kd mo)
                (fun r h _ _ _ => hnoS c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            coordTailHB := fun c s d b' hC => by
              by_cases hEq : (c, s, d) = (c0, s0, d0)
              · simp only [Prod.mk.injEq] at hEq; obtain ⟨rfl, rfl, rfl⟩ := hEq
                have hbEq : b' = b := by
                  have := ext_coordAt_ready_eq hC; injection this
                subst b'
                have hEndPos : 0 < E.chChunkEnd c s d b := by
                  unfold ExtendedCombineParams.chChunkEnd
                  have := E.hChunk; rw [Nat.add_mul, Nat.one_mul]; omega
                have hTailPos : 0 < readNatCell (cfg.mem.cell (extChannelTail c.val s.val d.val)) := by
                  rw [hmTailEq]; omega
                obtain ⟨i, hi, x, hix, hev, hnw, hhb⟩ := H.tailHB c s d hTailPos
                refine ⟨cfg.history.length, by simp, occ, by simp [occ], rfl, fun r h hH hE j y kd mo hjy hp ha => ?_⟩
                rcases extGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                · have h1 := hhb r h hH (by rw [hmTailEq]; omega) j y kd mo hjy' hp ha
                  exact Relation.TransGen.trans (extSimpleHB_append h1 occ)
                    (extSimpleHB_sync hi hix hev rfl rfl hnw extSyncEdge_sys)
                · exact absurd ha (hnoS c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h kd mo)
              · exact extCoordTailHB_snoc H c s d b' ((ext_coordAt_upd_ne hEq).mp hC) le_rfl
                  (fun r h _ _ _ => hnoS c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
            sharedTailHB := fun c s d hpos =>
              extSharedTailHB_snoc H c s d rfl le_rfl (fun kd mo => ext_occ_wait_no_write kd mo)
                (fun r h _ _ _ => hnoS c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            redWaitHB := fun c s d w sl hR =>
              extRedWaitHB_snoc H c s d w sl
                (by simpa [redAt, Function.update_of_ne (extCoordAgent_ne_red _ _ _ _ _ _).symm] using hR)
                (fun h _ => hnoS c s d sl h)
            warpHeadHB := fun c s d w hpos =>
              extWarpHeadHB_snoc H c s d w rfl le_rfl (fun kd mo => ext_occ_wait_no_write kd mo)
                (fun k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            coordHeadHB := fun c s d b' w hC => by
              by_cases hEq : (c, s, d) = (c0, s0, d0)
              · simp only [Prod.mk.injEq] at hEq; obtain ⟨rfl, rfl, rfl⟩ := hEq
                rcases hC with ⟨_, _, hA⟩ | hA <;> have := ext_coordAt_ready_eq hA <;> cases this
              · have hPrev : (∃ w0, w.val < w0 ∧ coordAt E c s d cfg (.waitWarpHead b' w0)) ∨
                    coordAt E c s d cfg (.pubHead b') := by
                  rcases hC with ⟨w0, hw0, hA⟩ | hA
                  · exact Or.inl ⟨w0, hw0, (ext_coordAt_upd_ne hEq).mp hA⟩
                  · exact Or.inr ((ext_coordAt_upd_ne hEq).mp hA)
                exact extCoordHeadHB_snoc H c s d b' w hPrev le_rfl
                  (fun k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
            headHB := fun c s d hpos =>
              extHeadHB_snoc H c s d rfl le_rfl (fun kd mo => ext_occ_wait_no_write kd mo)
                (fun w k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            senderWaitHB := fun c s d b' hcapB hS =>
              extSenderWaitHB_snoc H c s d b' hcapB
                (by simpa [senderAt, Function.update_of_ne (extSenderAgent_ne_coord _ _ _ _ _ _)] using hS)
                (fun w k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
          }
      | pubShared b =>
        simp only [extCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
        obtain ⟨rfl, rfl, rfl⟩ := hW
        obtain ⟨mem', pend', v, f1, rfl, rfl⟩ := fireGroup_singleton_inv events
        cases f1 with
        | store _ _ _ _ =>
          simp only [ext_writes_put, Bool.false_eq_true, ↓reduceIte]
          let p0 : Addr := extSharedTail c0.val s0.val d0.val
          let occ : Occurrence := .issued (extCoordAgent c0.val s0.val d0.val)
            ⟨extCoordAgent c0.val s0.val d0.val, .access .store p0 (.atomic .cta .release),
              .store (.of .nat (E.chChunkEnd c0 s0 d0 b))⟩
          have hnoS : ∀ (c : Fin E.numChannels) (s d : Fin E.n) (sl : Fin E.cap) (h : Fin E.hidden) kd mo,
              ¬ occ.access (extChannelSlot E.cap E.hidden c.val s.val d.val sl.val h.val) kd mo :=
            fun _ _ _ _ _ => ext_occ_issued_no_access_of_ne_reg (by simp [p0, extSharedTail, extChannelSlot])
          have hSyncMem : ∀ (c : Fin E.numChannels) (s d : Fin E.n) (w : Fin E.numRedWarps),
              (cfg.mem.putCell p0 (.of .nat (E.chChunkEnd c0 s0 d0 b))).cell (extChannelTail c.val s.val d.val) = cfg.mem.cell (extChannelTail c.val s.val d.val) ∧
              (cfg.mem.putCell p0 (.of .nat (E.chChunkEnd c0 s0 d0 b))).cell (extWarpHead c.val s.val w.val d.val) = cfg.mem.cell (extWarpHead c.val s.val w.val d.val) ∧
              (cfg.mem.putCell p0 (.of .nat (E.chChunkEnd c0 s0 d0 b))).cell (extChannelHead c.val s.val d.val) = cfg.mem.cell (extChannelHead c.val s.val d.val) :=
            fun c s d w =>
              ⟨ext_cell_putCell_of_ne _ _ _ _ (fun h => by have := congrArg Addr.region h; simp [p0, extSharedTail, extChannelTail] at this),
               ext_cell_putCell_of_ne _ _ _ _ (fun h => by have := congrArg Addr.region h; simp [p0, extSharedTail, extWarpHead] at this),
               ext_cell_putCell_of_ne _ _ _ _ (fun h => by have := congrArg Addr.region h; simp [p0, extSharedTail, extChannelHead] at this)⟩
          have hSTLe : ∀ (c : Fin E.numChannels) (s d : Fin E.n),
              readNatCell (cfg.mem.cell (extSharedTail c.val s.val d.val)) ≤
              readNatCell ((cfg.mem.putCell p0 (.of .nat (E.chChunkEnd c0 s0 d0 b))).cell (extSharedTail c.val s.val d.val)) := by
            intro c s d
            by_cases hEq : (c, s, d) = (c0, s0, d0)
            · simp only [Prod.mk.injEq] at hEq; obtain ⟨rfl, rfl, rfl⟩ := hEq
              rw [DistState.cell_putCell, ParametricS4.readNatCell_nat]
              have hlt : b * E.chunk < E.chCount c s d := hBodyC.1
              have hEndGe : b * E.chunk ≤ E.chChunkEnd c s d b := by
                unfold ExtendedCombineParams.chChunkEnd
                have := E.hChunk; rw [Nat.add_mul, Nat.one_mul]; omega
              rw [hBodyC.2.1, Nat.min_eq_left (Nat.le_of_lt hlt)]; exact hEndGe
            · have hpNe : p0 ≠ extSharedTail c.val s.val d.val := fun he => hEq (by
                obtain ⟨h1, h2, h3⟩ := extSharedTail_inj he
                exact Prod.ext (Fin.ext h1.symm) (Prod.ext (Fin.ext h2.symm) (Fin.ext h3.symm)))
              rw [ext_cell_putCell_of_ne _ _ _ _ hpNe.symm]
          have hNoSyncW : ∀ (q : Addr), q.region ≠ "shared_channel_tail_idx" →
              ∀ kd mo, occ.access q kd mo → kd.writes = false := by
            intro q hreg kd mo ha
            simp only [occ, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
            exact absurd (ha.2.1 ▸ rfl) hreg
          refine {
            wellTyped := extWellTyped_snoc H.wellTyped (fun p kd mo ha => by
              simp only [occ, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
              obtain ⟨_, rfl, rfl⟩ := ha
              exact .ctaSync c0 s0 (Or.inl rfl) rfl rfl .release rfl)
            slotOrd := fun c s d sl h => extSlotOrd_noAccess (H.slotOrd c s d sl h) (hnoS c s d sl h)
            noReadBefore := fun c s d w k h hST hk =>
              extNoReadBefore_snoc H c s d w k h (hSTLe c s d) hST hk
                (fun _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
            tailHB := fun c s d hpos =>
              extTailHB_snoc H c s d (by rw [(hSyncMem c s d wAny).1]) (by rw [(hSyncMem c s d wAny).2.2])
                (hNoSyncW _ (by simp [extChannelTail]))
                (fun r h _ _ _ => hnoS c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            coordTailHB := fun c s d b' hC => by
              by_cases hEq : (c, s, d) = (c0, s0, d0)
              · simp only [Prod.mk.injEq] at hEq; obtain ⟨rfl, rfl, rfl⟩ := hEq
                have := ext_coordAt_ready_pc hC
                split_ifs at this <;> simp at this
              · exact extCoordTailHB_snoc H c s d b' ((ext_coordAt_upd_ne hEq).mp hC)
                  (by rw [(hSyncMem c s d wAny).2.2])
                  (fun r h _ _ _ => hnoS c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
            sharedTailHB := fun c s d hpos => by
              by_cases hEq : (c, s, d) = (c0, s0, d0)
              · simp only [Prod.mk.injEq] at hEq; obtain ⟨rfl, rfl, rfl⟩ := hEq
                obtain ⟨i0, hi0, x0, hix0, hp0, hhb0⟩ := H.coordTailHB c s d b (Or.inr ⟨atPC, trivial⟩)
                refine ⟨cfg.history.length, by simp, occ, by simp [occ, p0], rfl, extNoWriteAfter_self cfg.history occ p0,
                  fun r h hH hST j y kd mo hjy hp ha => ?_⟩
                rw [(hSyncMem c s d wAny).2.2] at hH
                rw [DistState.cell_putCell] at hST; simp only [readNatCell, MemCell.readAs, Option.getD_some] at hST
                rcases extGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                · exact Relation.TransGen.trans (extSimpleHB_append (hhb0 r h hH hST j y kd mo hjy' hp ha) occ)
                    (extSimpleHB_po hi0 hix0 hp0 rfl)
                · exact absurd ha (hnoS c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h kd mo)
              · have hpNe : p0 ≠ extSharedTail c.val s.val d.val := fun he => hEq (by
                  obtain ⟨h1, h2, h3⟩ := extSharedTail_inj he
                  exact Prod.ext (Fin.ext h1.symm) (Prod.ext (Fin.ext h2.symm) (Fin.ext h3.symm)))
                exact extSharedTailHB_snoc H c s d (by rw [ext_cell_putCell_of_ne _ _ _ _ hpNe.symm])
                  (by rw [(hSyncMem c s d wAny).2.2])
                  (ext_occ_store_no_write_of_ne hpNe)
                  (fun r h _ _ _ => hnoS c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            redWaitHB := fun c s d w sl hR =>
              extRedWaitHB_snoc H c s d w sl
                (by simpa [redAt, Function.update_of_ne (extCoordAgent_ne_red _ _ _ _ _ _).symm] using hR)
                (fun h _ => hnoS c s d sl h)
            warpHeadHB := fun c s d w hpos =>
              extWarpHeadHB_snoc H c s d w (by rw [(hSyncMem c s d w).2.1]) (hSTLe c s d)
                (hNoSyncW _ (by simp [extWarpHead]))
                (fun k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            coordHeadHB := fun c s d b' w hC => by
              by_cases hEq : (c, s, d) = (c0, s0, d0)
              · simp only [Prod.mk.injEq] at hEq; obtain ⟨rfl, rfl, rfl⟩ := hEq
                rcases hC with ⟨w0, hw0, hA⟩ | hA
                · have := ext_coordAt_ready_pc hA
                  split_ifs at this <;> simp at this
                  omega
                · have := ext_coordAt_ready_pc hA
                  split_ifs at this <;> simp at this
              · have hPrev : (∃ w0, w.val < w0 ∧ coordAt E c s d cfg (.waitWarpHead b' w0)) ∨
                    coordAt E c s d cfg (.pubHead b') := by
                  rcases hC with ⟨w0, hw0, hA⟩ | hA
                  · exact Or.inl ⟨w0, hw0, (ext_coordAt_upd_ne hEq).mp hA⟩
                  · exact Or.inr ((ext_coordAt_upd_ne hEq).mp hA)
                exact extCoordHeadHB_snoc H c s d b' w hPrev (hSTLe c s d)
                  (fun k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
            headHB := fun c s d hpos =>
              extHeadHB_snoc H c s d (by rw [(hSyncMem c s d wAny).2.2]) (hSTLe c s d)
                (hNoSyncW _ (by simp [extChannelHead]))
                (fun w k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            senderWaitHB := fun c s d b' hcapB hS =>
              extSenderWaitHB_snoc H c s d b' hcapB
                (by simpa [senderAt, Function.update_of_ne (extSenderAgent_ne_coord _ _ _ _ _ _)] using hS)
                (fun w k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
          }
      | waitWarpHead b w0 =>
        simp only [extCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
        obtain ⟨rfl, rfl, rfl⟩ := hW
        obtain ⟨mem', pend', v, f1, rfl, rfl⟩ := fireGroup_singleton_inv events
        cases f1 with
        | wait _ _ _ _ _ old hread hge =>
          have hmWHEq := ext_readNat_of_count hread
          change readNatCell (cfg.mem.cell _) = old at hmWHEq
          simp only [Cmp.holds] at hge
          have hw0Lt : w0 < E.numRedWarps := hBodyC.2.2.1
          let occ : Occurrence := .issued (extCoordAgent c0.val s0.val d0.val)
            ⟨extCoordAgent c0.val s0.val d0.val,
              .wait (.word (extWarpHead c0.val s0.val w0 d0.val)) .ge (E.chTargetHead c0 s0 d0 b) (.atomic .cta .acquire), .noValue⟩
          have hnoS : ∀ (c : Fin E.numChannels) (s d : Fin E.n) (sl : Fin E.cap) (h : Fin E.hidden) kd mo,
              ¬ occ.access (extChannelSlot E.cap E.hidden c.val s.val d.val sl.val h.val) kd mo :=
            fun _ _ _ _ _ => ext_occ_wait_no_access_of_ne_reg (by simp [extWarpHead, extChannelSlot])
          refine {
            wellTyped := extWellTyped_snoc H.wellTyped (fun p kd mo ha => by
              simp only [occ, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
              obtain ⟨_, rfl, rfl⟩ := ha
              exact .ctaSync c0 s0 (Or.inr rfl) rfl rfl .acquire rfl)
            slotOrd := fun c s d sl h => extSlotOrd_noAccess (H.slotOrd c s d sl h) (hnoS c s d sl h)
            noReadBefore := fun c s d w k h hST hk =>
              extNoReadBefore_snoc H c s d w k h le_rfl hST hk (fun _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
            tailHB := fun c s d hpos =>
              extTailHB_snoc H c s d rfl le_rfl (fun kd mo => ext_occ_wait_no_write kd mo)
                (fun r h _ _ _ => hnoS c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            coordTailHB := fun c s d b' hC => by
              by_cases hEq : (c, s, d) = (c0, s0, d0)
              · simp only [Prod.mk.injEq] at hEq; obtain ⟨rfl, rfl, rfl⟩ := hEq
                have := ext_coordAt_ready_pc hC; split_ifs at this <;> simp at this
              · exact extCoordTailHB_snoc H c s d b' ((ext_coordAt_upd_ne hEq).mp hC) le_rfl
                  (fun r h _ _ _ => hnoS c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
            sharedTailHB := fun c s d hpos =>
              extSharedTailHB_snoc H c s d rfl le_rfl (fun kd mo => ext_occ_wait_no_write kd mo)
                (fun r h _ _ _ => hnoS c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            redWaitHB := fun c s d w sl hR =>
              extRedWaitHB_snoc H c s d w sl
                (by simpa [redAt, Function.update_of_ne (extCoordAgent_ne_red _ _ _ _ _ _).symm] using hR)
                (fun h _ => hnoS c s d sl h)
            warpHeadHB := fun c s d w hpos =>
              extWarpHeadHB_snoc H c s d w rfl le_rfl (fun kd mo => ext_occ_wait_no_write kd mo)
                (fun k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            coordHeadHB := fun c s d b' w hC => by
              by_cases hEq : (c, s, d) = (c0, s0, d0)
              · simp only [Prod.mk.injEq] at hEq; obtain ⟨rfl, rfl, rfl⟩ := hEq
                have hbAndW : b' = b ∧ w.val ≤ w0 := by
                  rcases hC with ⟨w1, hw1, hA⟩ | hA
                  · have := ext_coordAt_ready_pc hA
                    split_ifs at this with hlt
                    · simp only [ExtCombinePC.coord.injEq, ExtCoordPhase.waitWarpHead.injEq] at this; obtain ⟨hb, hw1Eq⟩ := this; exact ⟨hb, by omega⟩
                    · simp at this
                  · have := ext_coordAt_ready_pc hA
                    split_ifs at this with hlt
                    · simp at this
                    · simp only [ExtCombinePC.coord.injEq, ExtCoordPhase.pubHead.injEq] at this; exact ⟨this, by have := w.isLt; omega⟩
                obtain ⟨hbEq, hwLe⟩ := hbAndW; subst b'
                by_cases hwLt : w.val < w0
                · exact extCoordHeadHB_snoc H c s d b w (Or.inl ⟨w0, hwLt, Or.inr ⟨atPC, trivial⟩⟩) le_rfl
                    (fun k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
                · have hwEq : w = ⟨w0, hw0Lt⟩ := Fin.ext (by dsimp only; omega)
                  subst hwEq
                  refine ⟨cfg.history.length, by simp, occ, by simp [occ], rfl, fun k h hST hTgt j y kd mo hjy hp ha => ?_⟩
                  rcases extGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                  · by_cases hTgtPos : 0 < E.chTargetHead c s d b
                    · have hWHPos : 0 < readNatCell (cfg.mem.cell (extWarpHead c.val s.val w0 d.val)) := by
                        rw [hmWHEq]; omega
                      obtain ⟨i, hi, x, hix, hev, hnw, hhb⟩ := H.warpHeadHB c s d ⟨w0, hw0Lt⟩ hWHPos
                      have h1 := hhb k h hST (by rw [hmWHEq]; omega) j y kd mo hjy' hp ha
                      exact Relation.TransGen.trans (extSimpleHB_append h1 occ)
                        (extSimpleHB_sync hi hix hev rfl rfl hnw
                          (extSyncEdge_cta (c := extRecvCta c.val s.val)
                            rfl rfl))
                    · exact absurd ha (H.noReadBefore c s d ⟨w0, hw0Lt⟩ k h hST (by omega) j y kd mo hjy' hp)
                  · exact absurd ha (hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h kd mo)
              · have hPrev : (∃ w1, w.val < w1 ∧ coordAt E c s d cfg (.waitWarpHead b' w1)) ∨
                    coordAt E c s d cfg (.pubHead b') := by
                  rcases hC with ⟨w1, hw1, hA⟩ | hA
                  · exact Or.inl ⟨w1, hw1, (ext_coordAt_upd_ne hEq).mp hA⟩
                  · exact Or.inr ((ext_coordAt_upd_ne hEq).mp hA)
                exact extCoordHeadHB_snoc H c s d b' w hPrev le_rfl
                  (fun k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
            headHB := fun c s d hpos =>
              extHeadHB_snoc H c s d rfl le_rfl (fun kd mo => ext_occ_wait_no_write kd mo)
                (fun w k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            senderWaitHB := fun c s d b' hcapB hS =>
              extSenderWaitHB_snoc H c s d b' hcapB
                (by simpa [senderAt, Function.update_of_ne (extSenderAgent_ne_coord _ _ _ _ _ _)] using hS)
                (fun w k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
          }
      | pubHead b =>
        simp only [extCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
        obtain ⟨rfl, rfl, rfl⟩ := hW
        obtain ⟨mem', pend', v, f1, rfl, rfl⟩ := fireGroup_singleton_inv events
        cases f1 with
        | store _ _ _ _ =>
          simp only [ext_writes_put, Bool.false_eq_true, ↓reduceIte]
          let p0 : Addr := extChannelHead c0.val s0.val d0.val
          let occ : Occurrence := .issued (extCoordAgent c0.val s0.val d0.val)
            ⟨extCoordAgent c0.val s0.val d0.val, .access .store p0 (.atomic .sys .release),
              .store (.of .nat (E.chTargetHead c0 s0 d0 b))⟩
          have hnoS : ∀ (c : Fin E.numChannels) (s d : Fin E.n) (sl : Fin E.cap) (h : Fin E.hidden) kd mo,
              ¬ occ.access (extChannelSlot E.cap E.hidden c.val s.val d.val sl.val h.val) kd mo :=
            fun _ _ _ _ _ => ext_occ_issued_no_access_of_ne_reg (by simp [p0, extChannelHead, extChannelSlot])
          have hSyncMem : ∀ (c : Fin E.numChannels) (s d : Fin E.n) (w : Fin E.numRedWarps),
              (cfg.mem.putCell p0 (.of .nat (E.chTargetHead c0 s0 d0 b))).cell (extChannelTail c.val s.val d.val) = cfg.mem.cell (extChannelTail c.val s.val d.val) ∧
              (cfg.mem.putCell p0 (.of .nat (E.chTargetHead c0 s0 d0 b))).cell (extSharedTail c.val s.val d.val) = cfg.mem.cell (extSharedTail c.val s.val d.val) ∧
              (cfg.mem.putCell p0 (.of .nat (E.chTargetHead c0 s0 d0 b))).cell (extWarpHead c.val s.val w.val d.val) = cfg.mem.cell (extWarpHead c.val s.val w.val d.val) :=
            fun c s d w =>
              ⟨ext_cell_putCell_of_ne _ _ _ _ (fun h => by have := congrArg Addr.region h; simp [p0, extChannelHead, extChannelTail] at this),
               ext_cell_putCell_of_ne _ _ _ _ (fun h => by have := congrArg Addr.region h; simp [p0, extChannelHead, extSharedTail] at this),
               ext_cell_putCell_of_ne _ _ _ _ (fun h => by have := congrArg Addr.region h; simp [p0, extChannelHead, extWarpHead] at this)⟩
          have hHeadLe : ∀ (c : Fin E.numChannels) (s d : Fin E.n),
              readNatCell (cfg.mem.cell (extChannelHead c.val s.val d.val)) ≤
              readNatCell ((cfg.mem.putCell p0 (.of .nat (E.chTargetHead c0 s0 d0 b))).cell (extChannelHead c.val s.val d.val)) := by
            intro c s d
            by_cases hEq : (c, s, d) = (c0, s0, d0)
            · simp only [Prod.mk.injEq] at hEq; obtain ⟨rfl, rfl, rfl⟩ := hEq
              rw [DistState.cell_putCell, ParametricS4.readNatCell_nat]
              exact hBodyC.2.2.2.1
            · have hpNe : p0 ≠ extChannelHead c.val s.val d.val := fun he => hEq (by
                obtain ⟨h1, h2, h3⟩ := extChannelHead_inj he
                exact Prod.ext (Fin.ext h1.symm) (Prod.ext (Fin.ext h2.symm) (Fin.ext h3.symm)))
              rw [ext_cell_putCell_of_ne _ _ _ _ hpNe.symm]
          have hNoSyncW : ∀ (q : Addr), q.region ≠ "channel_head_idx" →
              ∀ kd mo, occ.access q kd mo → kd.writes = false := by
            intro q hreg kd mo ha
            simp only [occ, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
            exact absurd (ha.2.1 ▸ rfl) hreg
          refine {
            wellTyped := extWellTyped_snoc H.wellTyped (fun p kd mo ha => by
              simp only [occ, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
              obtain ⟨_, rfl, rfl⟩ := ha; exact .sysSync (Or.inr rfl) .release rfl)
            slotOrd := fun c s d sl h => extSlotOrd_noAccess (H.slotOrd c s d sl h) (hnoS c s d sl h)
            noReadBefore := fun c s d w k h hST hk =>
              extNoReadBefore_snoc H c s d w k h (by rw [(hSyncMem c s d w).2.1]) hST hk
                (fun _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
            tailHB := fun c s d hpos =>
              extTailHB_snoc H c s d (by rw [(hSyncMem c s d wAny).1]) (hHeadLe c s d)
                (hNoSyncW _ (by simp [extChannelTail]))
                (fun r h _ _ _ => hnoS c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            coordTailHB := fun c s d b' hC => by
              by_cases hEq : (c, s, d) = (c0, s0, d0)
              · simp only [Prod.mk.injEq] at hEq; obtain ⟨rfl, rfl, rfl⟩ := hEq
                have := ext_coordAt_ready_eq hC; cases this
              · exact extCoordTailHB_snoc H c s d b' ((ext_coordAt_upd_ne hEq).mp hC) (hHeadLe c s d)
                  (fun r h _ _ _ => hnoS c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
            sharedTailHB := fun c s d hpos =>
              extSharedTailHB_snoc H c s d (by rw [(hSyncMem c s d wAny).2.1]) (hHeadLe c s d)
                (hNoSyncW _ (by simp [extSharedTail]))
                (fun r h _ _ _ => hnoS c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            redWaitHB := fun c s d w sl hR =>
              extRedWaitHB_snoc H c s d w sl
                (by simpa [redAt, Function.update_of_ne (extCoordAgent_ne_red _ _ _ _ _ _).symm] using hR)
                (fun h _ => hnoS c s d sl h)
            warpHeadHB := fun c s d w hpos =>
              extWarpHeadHB_snoc H c s d w (by rw [(hSyncMem c s d w).2.2]) (by rw [(hSyncMem c s d w).2.1])
                (hNoSyncW _ (by simp [extWarpHead]))
                (fun k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            coordHeadHB := fun c s d b' w hC => by
              by_cases hEq : (c, s, d) = (c0, s0, d0)
              · simp only [Prod.mk.injEq] at hEq; obtain ⟨rfl, rfl, rfl⟩ := hEq
                rcases hC with ⟨_, _, hA⟩ | hA <;> have := ext_coordAt_ready_eq hA <;> cases this
              · have hPrev : (∃ w0, w.val < w0 ∧ coordAt E c s d cfg (.waitWarpHead b' w0)) ∨
                    coordAt E c s d cfg (.pubHead b') := by
                  rcases hC with ⟨w0, hw0, hA⟩ | hA
                  · exact Or.inl ⟨w0, hw0, (ext_coordAt_upd_ne hEq).mp hA⟩
                  · exact Or.inr ((ext_coordAt_upd_ne hEq).mp hA)
                exact extCoordHeadHB_snoc H c s d b' w hPrev (by rw [(hSyncMem c s d w).2.1])
                  (fun k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
            headHB := fun c s d hpos => by
              by_cases hEq : (c, s, d) = (c0, s0, d0)
              · simp only [Prod.mk.injEq] at hEq; obtain ⟨rfl, rfl, rfl⟩ := hEq
                refine ⟨cfg.history.length, by simp, occ, by simp [occ, p0], rfl, extNoWriteAfter_self cfg.history occ p0,
                  fun w k h hST hH j y kd mo hjy hp ha => ?_⟩
                rw [(hSyncMem c s d w).2.1] at hST
                rw [DistState.cell_putCell] at hH; simp only [readNatCell, MemCell.readAs, Option.getD_some] at hH
                obtain ⟨i0, hi0, x0, hix0, hp0, hhb0⟩ := H.coordHeadHB c s d b w (Or.inr (Or.inr ⟨atPC, trivial⟩))
                rcases extGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                · exact Relation.TransGen.trans (extSimpleHB_append (hhb0 k h hST hH j y kd mo hjy' hp ha) occ)
                    (extSimpleHB_po hi0 hix0 hp0 rfl)
                · exact absurd ha (hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h kd mo)
              · have hpNe : p0 ≠ extChannelHead c.val s.val d.val := fun he => hEq (by
                  obtain ⟨h1, h2, h3⟩ := extChannelHead_inj he
                  exact Prod.ext (Fin.ext h1.symm) (Prod.ext (Fin.ext h2.symm) (Fin.ext h3.symm)))
                exact extHeadHB_snoc H c s d (by rw [ext_cell_putCell_of_ne _ _ _ _ hpNe.symm])
                  (by rw [(hSyncMem c s d wAny).2.1])
                  (ext_occ_store_no_write_of_ne hpNe)
                  (fun w k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            senderWaitHB := fun c s d b' hcapB hS =>
              extSenderWaitHB_snoc H c s d b' hcapB
                (by simpa [senderAt, Function.update_of_ne (extSenderAgent_ne_coord _ _ _ _ _ _)] using hS)
                (fun w k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
          }


set_option maxHeartbeats 1600000 in
private theorem extHBInv_step_fire_red {E : ExtendedCombineParams}
    {back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)} {σ₀ : DistState}
    {cfg : Config ExtCombinePC} {c0 : Fin E.numChannels} {s0 : Fin E.n} {w0 : Fin E.numRedWarps}
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → ExtCombinePC}
    {final : Machine} {values : List (Option MemCell)}
    (inv : ExtExecInv E back false false σ₀ cfg) (H : ExtHBInv E cfg)
    (atPC : cfg.pc (extRedAgent c0.val s0.val w0.val) = some (.waiting h t k))
    (events : FireGroup (extendedCombineS4Launch E) (extRedAgent c0.val s0.val w0.val)
      cfg.toMachine (h :: t) final values) :
    ExtHBInv E
      { mem := final.mem
        history := final.history
        pending := final.pending
        pc := Function.update cfg.pc (extRedAgent c0.val s0.val w0.val) (some (.ready (k values))) } := by
  have wAny : Fin E.numRedWarps := ⟨0, E.hRedWarps⟩
  rcases inv.red c0 s0 w0 with ⟨oR, hpcR, _, hHeadLeR, hBodyR⟩
  cases oR with
  | none => rw [hpcR] at atPC; cases atPC
  | some phR =>
    rcases hpcR with hRd | ⟨hW, hGR⟩
    · rw [hRd] at atPC; cases atPC
    · rw [atPC] at hW
      cases phR with
      | loadSH t0 d0 acc sh =>
        simp only [redWaitingGuard] at hGR
        simp only [extRedNext, hGR.1, hGR.2, and_self, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
        obtain ⟨rfl, rfl, rfl⟩ := hW
        obtain ⟨mem', pend', v, f1, rfl, rfl⟩ := fireGroup_singleton_inv events
        cases f1 with
        | load _ _ _ =>
          let occ : Occurrence := .issued (extRedAgent c0.val s0.val w0.val)
            ⟨extRedAgent c0.val s0.val w0.val, .access .load (extSendHeadAddr E.n s0.val t0 d0) .plain, .noValue⟩
          exact extHBInv_frame_neutral H rfl
            (fun p kd mo ha => by
              simp only [occ, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
              obtain ⟨rfl, rfl, _⟩ := ha; exact .readOnly (Or.inr rfl) rfl)
            (fun _ _ _ _ _ => ext_occ_issued_no_access_of_ne_reg (by simp [extSendHeadAddr, extChannelSlot]))
            (fun _ _ _ _ kd mo => ⟨ext_occ_load_no_write kd mo, ext_occ_load_no_write kd mo,
              ext_occ_load_no_write kd mo, ext_occ_load_no_write kd mo⟩)
            (fun _ _ _ _ => ⟨rfl, rfl, rfl, rfl⟩)
            (fun c s d b' hC => by simpa [coordAt, Function.update_of_ne (extCoordAgent_ne_red _ _ _ _ _ _)] using hC)
            (fun c s d w sl hR => by
              by_cases hEq : (c, s, w) = (c0, s0, w0)
              · simp only [Prod.mk.injEq] at hEq; obtain ⟨rfl, rfl, rfl⟩ := hEq
                rcases hR with ⟨_, _, _, _, _, _, _, hA⟩
                have := ext_redAt_ready_pc hA
                dsimp only at this
                split_ifs at this <;> simp [extRedAdvancePeer] at this
                all_goals try (split_ifs at this <;> simp at this)
              · rcases hR with ⟨t', h1, acc', sh', e', hh1, hSl, hA⟩
                exact ⟨t', h1, acc', sh', e', hh1, hSl, (ext_redAt_upd_ne hEq).mp hA⟩)
            (fun c s d b' w hC => by simpa [coordAt, Function.update_of_ne (extCoordAgent_ne_red _ _ _ _ _ _)] using hC)
            (fun c s d b' hS => by simpa [senderAt, Function.update_of_ne (extSenderAgent_ne_red _ _ _ _ _ _)] using hS)
      | waitST t0 d0 acc sh e0 =>
        simp only [extRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
        obtain ⟨rfl, rfl, rfl⟩ := hW
        obtain ⟨mem', pend', v, f1, rfl, rfl⟩ := fireGroup_singleton_inv events
        cases f1 with
        | wait _ _ _ _ _ old hread hge =>
          have hmSTEq := ext_readNat_of_count hread
          change readNatCell (cfg.mem.cell _) = old at hmSTEq
          simp only [Cmp.holds] at hge
          rcases hBodyR with ⟨hLoT, hModT, hHiT, hd0, heEq, hNN, hWAt, _, _⟩
          let dFin : Fin E.n := ⟨d0, hd0⟩
          let tFin : Fin E.T := ⟨t0, Nat.lt_of_lt_of_le hHiT (E.chTokenEnd_le_T c0)⟩
          have hdRt : dFin ∈ E.R.dest s0 tFin := (E.chSendHead_nonneg c0 s0 tFin dFin).mp (heEq ▸ hNN)
          have heNat : e0.toNat = E.chPos c0 s0 dFin t0 := by rw [heEq]; exact E.chSendHead_toNat c0 s0 tFin dFin hdRt
          have hHeadLeE : readNatCell (cfg.mem.cell (extChannelHead c0.val s0.val d0)) ≤ e0.toNat := by
            rw [heNat]; exact hHeadLeR dFin tFin hLoT hHiT hModT hdRt (by simp [redNotReleasedTok, tFin])
          let occ : Occurrence := .issued (extRedAgent c0.val s0.val w0.val)
            ⟨extRedAgent c0.val s0.val w0.val,
              .wait (.word (extSharedTail c0.val s0.val d0)) .ge (e0.toNat + 1) (.atomic .cta .acquire), .noValue⟩
          have hnoS : ∀ (c : Fin E.numChannels) (s d : Fin E.n) (sl : Fin E.cap) (h : Fin E.hidden) kd mo,
              ¬ occ.access (extChannelSlot E.cap E.hidden c.val s.val d.val sl.val h.val) kd mo :=
            fun _ _ _ _ _ => ext_occ_wait_no_access_of_ne_reg (by simp [extSharedTail, extChannelSlot])
          refine {
            wellTyped := extWellTyped_snoc H.wellTyped (fun p kd mo ha => by
              simp only [occ, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
              obtain ⟨_, rfl, rfl⟩ := ha
              exact .ctaSync c0 s0 (Or.inl rfl) rfl rfl .acquire rfl)
            slotOrd := fun c s d sl h => extSlotOrd_noAccess (H.slotOrd c s d sl h) (hnoS c s d sl h)
            noReadBefore := fun c s d w k h hST hk =>
              extNoReadBefore_snoc H c s d w k h le_rfl hST hk (fun _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
            tailHB := fun c s d hpos =>
              extTailHB_snoc H c s d rfl le_rfl (fun kd mo => ext_occ_wait_no_write kd mo)
                (fun r h _ _ _ => hnoS c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            coordTailHB := fun c s d b' hC =>
              extCoordTailHB_snoc H c s d b'
                (by simpa [coordAt, Function.update_of_ne (extCoordAgent_ne_red _ _ _ _ _ _)] using hC)
                le_rfl (fun r h _ _ _ => hnoS c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
            sharedTailHB := fun c s d hpos =>
              extSharedTailHB_snoc H c s d rfl le_rfl (fun kd mo => ext_occ_wait_no_write kd mo)
                (fun r h _ _ _ => hnoS c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            redWaitHB := fun c s d w sl hR => by
              by_cases hEq : (c, s, w) = (c0, s0, w0)
              · simp only [Prod.mk.injEq] at hEq; obtain ⟨rfl, rfl, rfl⟩ := hEq
                rcases hR with ⟨t', h1, acc', sh', e', _, hSl, hA⟩
                have hPh := ext_redAt_ready_eq hA
                injection hPh with _ hdEq _ _ _ heEq'
                have hdFin : d = dFin := Fin.ext hdEq
                subst hdFin; subst e'
                have hSTPos : 0 < readNatCell (cfg.mem.cell (extSharedTail c.val s.val dFin.val)) := by
                  dsimp only [dFin]; rw [hmSTEq]; omega
                obtain ⟨i, hi, x, hix, hev, hnw, hhb⟩ := H.sharedTailHB c s dFin hSTPos
                refine ⟨cfg.history.length, by simp, occ, by simp [occ], rfl, fun h j y kd mo hjy hp ha => ?_⟩
                rcases extGetElem?_snoc_cases hjy with ⟨_, hjy'⟩ | ⟨_, rfl⟩
                · have h1 := hhb e0.toNat h (by simpa [dFin] using hHeadLeE) (by dsimp only [dFin]; rw [hmSTEq]; omega)
                    j y kd mo hjy' hp (by simpa [hSl] using ha)
                  have hSync := extSimpleHB_sync (l := extendedCombineS4Launch E) (y := occ)
                    (p := extChannelSlot E.cap E.hidden c.val s.val dFin.val sl.val h.val)
                    hi hix hev rfl rfl hnw
                    (extSyncEdge_cta (c := extRecvCta c.val s.val) rfl rfl)
                  exact Relation.TransGen.trans (extSimpleHB_append (by simpa [hSl] using h1) occ) hSync
                · exact absurd ha (hnoS c s dFin sl h kd mo)
              · rcases hR with ⟨t', h1, acc', sh', e', hh1, hSl, hA⟩
                exact extRedWaitHB_snoc H c s d w sl ⟨t', h1, acc', sh', e', hh1, hSl, (ext_redAt_upd_ne hEq).mp hA⟩
                  (fun h _ => hnoS c s d sl h)
            warpHeadHB := fun c s d w hpos =>
              extWarpHeadHB_snoc H c s d w rfl le_rfl (fun kd mo => ext_occ_wait_no_write kd mo)
                (fun k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            coordHeadHB := fun c s d b' w hC =>
              extCoordHeadHB_snoc H c s d b' w
                (by simpa [coordAt, Function.update_of_ne (extCoordAgent_ne_red _ _ _ _ _ _)] using hC)
                le_rfl (fun k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
            headHB := fun c s d hpos =>
              extHeadHB_snoc H c s d rfl le_rfl (fun kd mo => ext_occ_wait_no_write kd mo)
                (fun w k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            senderWaitHB := fun c s d b' hcapB hS =>
              extSenderWaitHB_snoc H c s d b' hcapB
                (by simpa [senderAt, Function.update_of_ne (extSenderAgent_ne_red _ _ _ _ _ _)] using hS)
                (fun w k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
          }
      | loadSlot t0 d0 h0 acc sh e0 =>
        simp only [extRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
        obtain ⟨rfl, rfl, rfl⟩ := hW
        obtain ⟨mem', pend', v, f1, rfl, rfl⟩ := fireGroup_singleton_inv events
        cases f1 with
        | load _ _ _ =>
          rcases hBodyR with ⟨hLoT, hModT, hh0, hHiT, hd0, heEq, hNN, hLtST, hWAt, _, _⟩
          let dFin : Fin E.n := ⟨d0, hd0⟩
          let tFin : Fin E.T := ⟨t0, Nat.lt_of_lt_of_le hHiT (E.chTokenEnd_le_T c0)⟩
          have hdRt : dFin ∈ E.R.dest s0 tFin := (E.chSendHead_nonneg c0 s0 tFin dFin).mp (heEq ▸ hNN)
          have heNat : e0.toNat = E.chPos c0 s0 dFin t0 := by rw [heEq]; exact E.chSendHead_toNat c0 s0 tFin dFin hdRt
          have hHeadLeE : readNatCell (cfg.mem.cell (extChannelHead c0.val s0.val d0)) ≤ e0.toNat := by
            rw [heNat]; exact hHeadLeR dFin tFin hLoT hHiT hModT hdRt (by simp [redNotReleasedTok, tFin])
          have hWHLeE : readNatCell (cfg.mem.cell (extWarpHead c0.val s0.val w0.val d0)) ≤ e0.toNat := by
            rw [heNat]; exact warpHeadAtTok_le_chPos E c0 s0 dFin hHiT hdRt hLoT (hWAt dFin)
          have hELtST : e0.toNat < readNatCell (cfg.mem.cell (extSharedTail c0.val s0.val d0)) := heNat ▸ hLtST
          let p0 : Addr := extChannelSlot E.cap E.hidden c0.val s0.val d0 (e0.toNat % E.cap) h0
          let occ : Occurrence := .issued (extRedAgent c0.val s0.val w0.val)
            ⟨extRedAgent c0.val s0.val w0.val, .access .load p0 .plain, .noValue⟩
          have hNotSender : ∀ (c : Fin E.numChannels) (s d : Fin E.n),
              occ.program? = some (extSenderAgent c.val s.val d.val) → False := by
            intro c s d hp; simp only [occ, Occurrence.program?, Option.some.injEq] at hp
            exact extSenderAgent_ne_red _ _ _ _ _ _ hp.symm
          have hNotSlotOfNe : ∀ (c : Fin E.numChannels) (s d : Fin E.n) (sl : Fin E.cap) (h : Fin E.hidden),
              ((c, s, d) ≠ (c0, s0, dFin) ∨ sl.val ≠ e0.toNat % E.cap ∨ h.val ≠ h0) →
              ∀ kd mo, ¬ occ.access (extChannelSlot E.cap E.hidden c.val s.val d.val sl.val h.val) kd mo := by
            intro c s d sl h hne kd mo ha
            simp only [occ, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
            have hInj := extChannelSlot_inj h.isLt hh0 ha.2.1
            rcases hne with hne | hne | hne
            · exact hne (Prod.ext (Fin.ext hInj.1) (Prod.ext (Fin.ext hInj.2.1) (Fin.ext hInj.2.2.1)))
            · exact hne hInj.2.2.2.1
            · exact hne hInj.2.2.2.2
          refine {
            wellTyped := extWellTyped_snoc H.wellTyped (fun p kd mo ha => by
              simp only [occ, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
              obtain ⟨rfl, rfl, rfl⟩ := ha
              exact .slot c0 s0 dFin ⟨e0.toNat % E.cap, Nat.mod_lt _ E.cap_pos⟩ ⟨h0, hh0⟩ rfl rfl (Or.inr ⟨w0, rfl, rfl⟩))
            slotOrd := fun c s d sl h => by
              by_cases hHit : (c, s, d) = (c0, s0, dFin) ∧ sl.val = e0.toNat % E.cap ∧ h.val = h0
              · obtain ⟨hcsd, hsl, hhEq⟩ := hHit
                simp only [Prod.mk.injEq] at hcsd; obtain ⟨rfl, rfl, rfl⟩ := hcsd
                apply extSlotOrd_extend (H.slotOrd c s dFin sl h)
                intro j x kd1 kd2 m1 m2 hjx hx hy hw
                have hkd2 : kd2 = .load := by
                  simp only [occ, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hy
                  exact hy.1
                have hkd1W : kd1.writes = true := by
                  rcases hw with hw | hw
                  · exact hw
                  · rw [hkd2] at hw; cases hw
                cases H.wellTyped j x hjx _ kd1 m1 hx with
                | readOnly _ hnw => rw [hnw] at hkd1W; cases hkd1W
                | sysSync hreg _ _ => rcases hreg with h1 | h1 <;> simp [extChannelSlot] at h1
                | ctaSync _ _ hreg _ _ _ _ => rcases hreg with h1 | h1 <;> simp [extChannelSlot] at h1
                | recvOut _ _ _ hp _ => have := congrArg Addr.region hp; simp [extChannelSlot, extRecvOut] at this
                | slot c' s' d' sl' h' hp _ hprog =>
                  have hInj := extChannelSlot_inj h.isLt h'.isLt hp
                  have hc' : c' = c := Fin.ext hInj.1.symm
                  have hs' : s' = s := Fin.ext hInj.2.1.symm
                  have hd' : d' = dFin := Fin.ext hInj.2.2.1.symm
                  subst c'; subst s'; subst d'
                  rcases hprog with ⟨hpS, _⟩ | ⟨_, _, hL⟩
                  · obtain ⟨i0, hi0, x0, hix0, hp0, hhb0⟩ := H.redWaitHB c s dFin w0 sl
                      ⟨t0, h0, acc, sh, e0, hh0, hsl.symm, Or.inr ⟨atPC, trivial⟩⟩
                    exact Relation.TransGen.trans (extSimpleHB_append (hhb0 h j x kd1 m1 hjx hpS hx) occ)
                      (extSimpleHB_po hi0 hix0 hp0 rfl)
                  · rw [hL] at hkd1W; cases hkd1W
              · apply extSlotOrd_noAccess (H.slotOrd c s d sl h)
                exact hNotSlotOfNe c s d sl h (by by_contra hn; push Not at hn; exact hHit hn)
            noReadBefore := fun c s d w k h hST hk =>
              extNoReadBefore_snoc H c s d w k h le_rfl hST hk (fun hp => by
                by_cases hcsd : (c, s, d) = (c0, s0, dFin)
                · simp only [Prod.mk.injEq] at hcsd; obtain ⟨rfl, rfl, rfl⟩ := hcsd
                  dsimp only [dFin] at hST
                  have hne := extSlot_ne_mod E.cap_pos (by omega : e0.toNat < k) (by omega : k < e0.toNat + E.cap)
                  exact hNotSlotOfNe c s dFin ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h (Or.inr (Or.inl hne.symm))
                · exact hNotSlotOfNe c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h (Or.inl hcsd))
            tailHB := fun c s d hpos =>
              extTailHB_snoc H c s d rfl le_rfl (fun kd mo => ext_occ_load_no_write kd mo)
                (fun _ _ _ _ hp => False.elim (hNotSender c s d hp)) hpos
            coordTailHB := fun c s d b' hC =>
              extCoordTailHB_snoc H c s d b'
                (by simpa [coordAt, Function.update_of_ne (extCoordAgent_ne_red _ _ _ _ _ _)] using hC)
                le_rfl (fun _ _ _ _ hp => False.elim (hNotSender c s d hp))
            sharedTailHB := fun c s d hpos =>
              extSharedTailHB_snoc H c s d rfl le_rfl (fun kd mo => ext_occ_load_no_write kd mo)
                (fun _ _ _ _ hp => False.elim (hNotSender c s d hp)) hpos
            redWaitHB := fun c s d w sl hR => by
              have hRPrev : ∃ t' h1 acc' sh' e', h1 < E.hidden ∧ e'.toNat % E.cap = sl.val ∧
                  redAt E c s w cfg (.loadSlot t' d.val h1 acc' sh' e') := by
                by_cases hEq : (c, s, w) = (c0, s0, w0)
                · simp only [Prod.mk.injEq] at hEq; obtain ⟨rfl, rfl, rfl⟩ := hEq
                  rcases hR with ⟨t', h1, acc', sh', e', _, hSl, hA⟩
                  have hPh := ext_redAt_ready_pc hA
                  split_ifs at hPh with hhNext
                  · simp only [ExtCombinePC.red.injEq, ExtRedPhase.loadSlot.injEq] at hPh
                    obtain ⟨_, hdEq, _, _, _, heEq'⟩ := hPh
                    exact ⟨t0, h0, acc, sh, e0, hh0, by rw [← heEq', hSl], by rw [hdEq]; exact Or.inr ⟨atPC, trivial⟩⟩
                  · simp [extRedAdvancePeer] at hPh; split_ifs at hPh <;> simp at hPh
                · rcases hR with ⟨t', h1, acc', sh', e', hh1, hSl, hA⟩
                  exact ⟨t', h1, acc', sh', e', hh1, hSl, (ext_redAt_upd_ne hEq).mp hA⟩
              exact extRedWaitHB_snoc H c s d w sl hRPrev (fun _ hp => False.elim (hNotSender c s d hp))
            warpHeadHB := fun c s d w hpos =>
              extWarpHeadHB_snoc H c s d w rfl le_rfl (fun kd mo => ext_occ_load_no_write kd mo)
                (fun k h hST hWH hp => by
                  have hwEq : w = w0 := by
                    simp only [occ, Occurrence.program?, Option.some.injEq] at hp
                    exact Fin.ext (extRedAgent_inj hp).2.2.symm
                  subst hwEq
                  by_cases hcsd : (c, s, d) = (c0, s0, dFin)
                  · simp only [Prod.mk.injEq] at hcsd; obtain ⟨rfl, rfl, rfl⟩ := hcsd
                    dsimp only [dFin] at hST hWH
                    have hne := extSlot_ne_mod E.cap_pos (by omega : e0.toNat < k) (by omega : k < e0.toNat + E.cap)
                    exact hNotSlotOfNe c s dFin ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h (Or.inr (Or.inl hne.symm))
                  · exact hNotSlotOfNe c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h (Or.inl hcsd)) hpos
            coordHeadHB := fun c s d b' w hC => by
              have hCPrev : (∃ w1, w.val < w1 ∧ coordAt E c s d cfg (.waitWarpHead b' w1)) ∨
                  coordAt E c s d cfg (.pubHead b') := by
                simpa [coordAt, Function.update_of_ne (extCoordAgent_ne_red _ _ _ _ _ _)] using hC
              apply extCoordHeadHB_snoc H c s d b' w hCPrev le_rfl
              intro k h hST hTgt hp
              have hwEq : w = w0 := by
                simp only [occ, Occurrence.program?, Option.some.injEq] at hp
                exact Fin.ext (extRedAgent_inj hp).2.2.symm
              subst hwEq
              by_cases hcsd : (c, s, d) = (c0, s0, dFin)
              · simp only [Prod.mk.injEq] at hcsd; obtain ⟨rfl, rfl, rfl⟩ := hcsd
                have hTgtLeWH := extCoordAt_head_bounds inv hCPrev
                dsimp only [dFin] at hST hTgt hTgtLeWH
                have hne := extSlot_ne_mod E.cap_pos (by omega : e0.toNat < k) (by omega : k < e0.toNat + E.cap)
                exact hNotSlotOfNe c s dFin ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h (Or.inr (Or.inl hne.symm))
              · exact hNotSlotOfNe c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h (Or.inl hcsd)
            headHB := fun c s d hpos =>
              extHeadHB_snoc H c s d rfl le_rfl (fun kd mo => ext_occ_load_no_write kd mo)
                (fun w k h hST hH hp => by
                  by_cases hcsd : (c, s, d) = (c0, s0, dFin)
                  · simp only [Prod.mk.injEq] at hcsd; obtain ⟨rfl, rfl, rfl⟩ := hcsd
                    dsimp only [dFin] at hST hH
                    have hne := extSlot_ne_mod E.cap_pos (by omega : e0.toNat < k) (by omega : k < e0.toNat + E.cap)
                    exact hNotSlotOfNe c s dFin ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h (Or.inr (Or.inl hne.symm))
                  · exact hNotSlotOfNe c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h (Or.inl hcsd)) hpos
            senderWaitHB := fun c s d b' hcapB hS => by
              have hSPrev : (∃ k h1, senderAt E c s d cfg (.loadSrc b' k h1)) ∨
                  (∃ k h1 val', senderAt E c s d cfg (.storeSlot b' k h1 val')) ∨
                  senderAt E c s d cfg (.pubTail b') := by
                simpa [senderAt, Function.update_of_ne (extSenderAgent_ne_red _ _ _ _ _ _)] using hS
              apply extSenderWaitHB_snoc H c s d b' hcapB hSPrev
              intro w k h hk1 hk2 hp
              by_cases hcsd : (c, s, d) = (c0, s0, dFin)
              · simp only [Prod.mk.injEq] at hcsd; obtain ⟨rfl, rfl, rfl⟩ := hcsd
                obtain ⟨hTailLe, hEndLeHead⟩ := extSenderAt_active_bounds inv hSPrev
                have hSTLeT := inv.st_le_tail c s dFin
                dsimp only [dFin] at hTailLe hEndLeHead hSTLeT hk1 hk2
                have hne := extSlot_ne_mod E.cap_pos (by omega : e0.toNat < k) (by omega : k < e0.toNat + E.cap)
                exact hNotSlotOfNe c s dFin ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h (Or.inr (Or.inl hne.symm))
              · exact hNotSlotOfNe c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h (Or.inl hcsd)
          }
      | storeOut t0 h0 acc sh =>
        simp only [extRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
        obtain ⟨rfl, rfl, rfl⟩ := hW
        obtain ⟨mem', pend', v, f1, rfl, rfl⟩ := fireGroup_singleton_inv events
        cases f1 with
        | store _ _ _ _ =>
          simp only [ext_writes_put, Bool.false_eq_true, ↓reduceIte]
          rcases hBodyR with ⟨hLoT, hModT, hh0, hHiT, _, _, _, _⟩
          let tFin : Fin E.T := ⟨t0, Nat.lt_of_lt_of_le hHiT (E.chTokenEnd_le_T c0)⟩
          have hChEq : E.tokenChannel tFin = c0 := (E.token_channel_unique tFin c0 hLoT hHiT).symm
          have hWEq : E.tokenWarp (E.tokenChannel tFin) tFin.val = w0 := by
            rw [hChEq]; exact Fin.ext hModT
          let p0 : Addr := extRecvOut E.hidden s0.val t0 h0
          let occ : Occurrence := .issued (extRedAgent c0.val s0.val w0.val)
            ⟨extRedAgent c0.val s0.val w0.val, .access .store p0 .plain, .store (MemCell.real (acc h0))⟩
          have hNoSyncW : ∀ (q : Addr), q.region ≠ "recv_x" →
              ∀ kd mo, occ.access q kd mo → kd.writes = false := by
            intro q hreg kd mo ha
            simp only [occ, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
            exact absurd (ha.2.1 ▸ rfl) hreg
          exact extHBInv_frame_neutral H rfl
            (fun p kd mo ha => by
              simp only [occ, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
              obtain ⟨_, rfl, _⟩ := ha
              exact .recvOut s0 tFin ⟨h0, hh0⟩ rfl (by rw [hChEq] at hWEq; simp [occ, Occurrence.program?, hChEq, hWEq]))
            (fun _ _ _ _ _ => ext_occ_issued_no_access_of_ne_reg (by simp [p0, extRecvOut, extChannelSlot]))
            (fun _ _ _ _ kd mo => ⟨hNoSyncW _ (by simp [extChannelTail]) kd mo,
              hNoSyncW _ (by simp [extSharedTail]) kd mo, hNoSyncW _ (by simp [extWarpHead]) kd mo,
              hNoSyncW _ (by simp [extChannelHead]) kd mo⟩)
            (fun c s d w =>
              ⟨ext_cell_putCell_of_ne _ _ _ _ (fun h => by have := congrArg Addr.region h; simp [p0, extRecvOut, extChannelTail] at this),
               ext_cell_putCell_of_ne _ _ _ _ (fun h => by have := congrArg Addr.region h; simp [p0, extRecvOut, extSharedTail] at this),
               ext_cell_putCell_of_ne _ _ _ _ (fun h => by have := congrArg Addr.region h; simp [p0, extRecvOut, extWarpHead] at this),
               ext_cell_putCell_of_ne _ _ _ _ (fun h => by have := congrArg Addr.region h; simp [p0, extRecvOut, extChannelHead] at this)⟩)
            (fun c s d b' hC => by simpa [coordAt, Function.update_of_ne (extCoordAgent_ne_red _ _ _ _ _ _)] using hC)
            (fun c s d w sl hR => by
              by_cases hEq : (c, s, w) = (c0, s0, w0)
              · simp only [Prod.mk.injEq] at hEq; obtain ⟨rfl, rfl, rfl⟩ := hEq
                rcases hR with ⟨_, _, _, _, _, _, _, hA⟩
                have := ext_redAt_ready_pc hA; split_ifs at this <;> simp at this
              · rcases hR with ⟨t', h1, acc', sh', e', hh1, hSl, hA⟩
                exact ⟨t', h1, acc', sh', e', hh1, hSl, (ext_redAt_upd_ne hEq).mp hA⟩)
            (fun c s d b' w hC => by simpa [coordAt, Function.update_of_ne (extCoordAgent_ne_red _ _ _ _ _ _)] using hC)
            (fun c s d b' hS => by simpa [senderAt, Function.update_of_ne (extSenderAgent_ne_red _ _ _ _ _ _)] using hS)
      | storeWH t0 d0 sh =>
        simp only [extRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
        obtain ⟨rfl, rfl, rfl⟩ := hW
        obtain ⟨mem', pend', v, f1, rfl, rfl⟩ := fireGroup_singleton_inv events
        cases f1 with
        | store _ _ _ _ =>
          simp only [ext_writes_put, Bool.false_eq_true, ↓reduceIte]
          have hd0 : d0 < E.n := hBodyR.2.2.1
          let dFin : Fin E.n := ⟨d0, hd0⟩
          let valWH : Nat := nextHead (sh d0)
          let p0 : Addr := extWarpHead c0.val s0.val w0.val d0
          let occ : Occurrence := .issued (extRedAgent c0.val s0.val w0.val)
            ⟨extRedAgent c0.val s0.val w0.val, .access .store p0 (.atomic .cta .release), .store (.of .nat valWH)⟩
          have hnoS : ∀ (c : Fin E.numChannels) (s d : Fin E.n) (sl : Fin E.cap) (h : Fin E.hidden) kd mo,
              ¬ occ.access (extChannelSlot E.cap E.hidden c.val s.val d.val sl.val h.val) kd mo :=
            fun _ _ _ _ _ => ext_occ_issued_no_access_of_ne_reg (by simp [p0, extWarpHead, extChannelSlot])
          have hSyncMem : ∀ (c : Fin E.numChannels) (s d : Fin E.n),
              (cfg.mem.putCell p0 (.of .nat valWH)).cell (extChannelTail c.val s.val d.val) = cfg.mem.cell (extChannelTail c.val s.val d.val) ∧
              (cfg.mem.putCell p0 (.of .nat valWH)).cell (extSharedTail c.val s.val d.val) = cfg.mem.cell (extSharedTail c.val s.val d.val) ∧
              (cfg.mem.putCell p0 (.of .nat valWH)).cell (extChannelHead c.val s.val d.val) = cfg.mem.cell (extChannelHead c.val s.val d.val) :=
            fun c s d =>
              ⟨ext_cell_putCell_of_ne _ _ _ _ (fun h => by have := congrArg Addr.region h; simp [p0, extWarpHead, extChannelTail] at this),
               ext_cell_putCell_of_ne _ _ _ _ (fun h => by have := congrArg Addr.region h; simp [p0, extWarpHead, extSharedTail] at this),
               ext_cell_putCell_of_ne _ _ _ _ (fun h => by have := congrArg Addr.region h; simp [p0, extWarpHead, extChannelHead] at this)⟩
          have hNoSyncW : ∀ (q : Addr), q.region ≠ "warp_channel_head_idx" →
              ∀ kd mo, occ.access q kd mo → kd.writes = false := by
            intro q hreg kd mo ha
            simp only [occ, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
            exact absurd (ha.2.1 ▸ rfl) hreg
          refine {
            wellTyped := extWellTyped_snoc H.wellTyped (fun p kd mo ha => by
              simp only [occ, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
              obtain ⟨_, rfl, rfl⟩ := ha
              exact .ctaSync c0 s0 (Or.inr rfl) rfl rfl .release rfl)
            slotOrd := fun c s d sl h => extSlotOrd_noAccess (H.slotOrd c s d sl h) (hnoS c s d sl h)
            noReadBefore := fun c s d w k h hST hk =>
              extNoReadBefore_snoc H c s d w k h (by rw [(hSyncMem c s d).2.1]) hST hk
                (fun _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
            tailHB := fun c s d hpos =>
              extTailHB_snoc H c s d (by rw [(hSyncMem c s d).1]) (by rw [(hSyncMem c s d).2.2])
                (hNoSyncW _ (by simp [extChannelTail]))
                (fun r h _ _ _ => hnoS c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            coordTailHB := fun c s d b' hC =>
              extCoordTailHB_snoc H c s d b'
                (by simpa [coordAt, Function.update_of_ne (extCoordAgent_ne_red _ _ _ _ _ _)] using hC)
                (by rw [(hSyncMem c s d).2.2])
                (fun r h _ _ _ => hnoS c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
            sharedTailHB := fun c s d hpos =>
              extSharedTailHB_snoc H c s d (by rw [(hSyncMem c s d).2.1]) (by rw [(hSyncMem c s d).2.2])
                (hNoSyncW _ (by simp [extSharedTail]))
                (fun r h _ _ _ => hnoS c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            redWaitHB := fun c s d w sl hR => by
              by_cases hEq : (c, s, w) = (c0, s0, w0)
              · simp only [Prod.mk.injEq] at hEq; obtain ⟨rfl, rfl, rfl⟩ := hEq
                rcases hR with ⟨_, _, _, _, _, _, _, hA⟩
                have := ext_redAt_ready_pc hA
                split_ifs at this <;> simp at this
              · rcases hR with ⟨t', h1, acc', sh', e', hh1, hSl, hA⟩
                exact extRedWaitHB_snoc H c s d w sl ⟨t', h1, acc', sh', e', hh1, hSl, (ext_redAt_upd_ne hEq).mp hA⟩
                  (fun h _ => hnoS c s d sl h)
            warpHeadHB := fun c s d w hpos => by
              by_cases hEq : (c, s, w, d) = (c0, s0, w0, dFin)
              · simp only [Prod.mk.injEq] at hEq; obtain ⟨rfl, rfl, rfl, rfl⟩ := hEq
                refine ⟨cfg.history.length, by simp, occ, by simp [occ, p0, valWH], rfl, extNoWriteAfter_self cfg.history occ p0,
                  fun k h _ _ j y kd mo hjy hp ha => ?_⟩
                rcases extGetElem?_snoc_cases hjy with ⟨hjlt, hjy'⟩ | ⟨_, rfl⟩
                · exact extSimpleHB_po hjlt hjy' hp rfl
                · exact absurd ha (hnoS c s dFin ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h kd mo)
              · have hpNe : p0 ≠ extWarpHead c.val s.val w.val d.val := fun he => hEq (by
                  obtain ⟨h1, h2, h3, h4⟩ := extWarpHead_inj he
                  exact Prod.ext (Fin.ext h1.symm) (Prod.ext (Fin.ext h2.symm) (Prod.ext (Fin.ext h3.symm) (Fin.ext h4.symm))))
                exact extWarpHeadHB_snoc H c s d w (by rw [ext_cell_putCell_of_ne _ _ _ _ hpNe.symm])
                  (by rw [(hSyncMem c s d).2.1])
                  (ext_occ_store_no_write_of_ne hpNe)
                  (fun k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            coordHeadHB := fun c s d b' w hC =>
              extCoordHeadHB_snoc H c s d b' w
                (by simpa [coordAt, Function.update_of_ne (extCoordAgent_ne_red _ _ _ _ _ _)] using hC)
                (by rw [(hSyncMem c s d).2.1])
                (fun k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
            headHB := fun c s d hpos =>
              extHeadHB_snoc H c s d (by rw [(hSyncMem c s d).2.2]) (by rw [(hSyncMem c s d).2.1])
                (hNoSyncW _ (by simp [extChannelHead]))
                (fun w k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            senderWaitHB := fun c s d b' hcapB hS =>
              extSenderWaitHB_snoc H c s d b' hcapB
                (by simpa [senderAt, Function.update_of_ne (extSenderAgent_ne_red _ _ _ _ _ _)] using hS)
                (fun w k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
          }
      | retireWH d0 =>
        simp only [redWaitingGuard] at hGR
        simp only [extRedNext, hGR, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
        obtain ⟨rfl, rfl, rfl⟩ := hW
        obtain ⟨mem', pend', v, f1, rfl, rfl⟩ := fireGroup_singleton_inv events
        cases f1 with
        | store _ _ _ _ =>
          simp only [ext_writes_put, Bool.false_eq_true, ↓reduceIte]
          let dFin : Fin E.n := ⟨d0, hGR⟩
          let valWH : Nat := E.chCount c0 s0 dFin
          let p0 : Addr := extWarpHead c0.val s0.val w0.val d0
          let occ : Occurrence := .issued (extRedAgent c0.val s0.val w0.val)
            ⟨extRedAgent c0.val s0.val w0.val, .access .store p0 (.atomic .cta .release), .store (.of .nat valWH)⟩
          have hnoS : ∀ (c : Fin E.numChannels) (s d : Fin E.n) (sl : Fin E.cap) (h : Fin E.hidden) kd mo,
              ¬ occ.access (extChannelSlot E.cap E.hidden c.val s.val d.val sl.val h.val) kd mo :=
            fun _ _ _ _ _ => ext_occ_issued_no_access_of_ne_reg (by simp [p0, extWarpHead, extChannelSlot])
          have hSyncMem : ∀ (c : Fin E.numChannels) (s d : Fin E.n),
              (cfg.mem.putCell p0 (.of .nat valWH)).cell (extChannelTail c.val s.val d.val) = cfg.mem.cell (extChannelTail c.val s.val d.val) ∧
              (cfg.mem.putCell p0 (.of .nat valWH)).cell (extSharedTail c.val s.val d.val) = cfg.mem.cell (extSharedTail c.val s.val d.val) ∧
              (cfg.mem.putCell p0 (.of .nat valWH)).cell (extChannelHead c.val s.val d.val) = cfg.mem.cell (extChannelHead c.val s.val d.val) :=
            fun c s d =>
              ⟨ext_cell_putCell_of_ne _ _ _ _ (fun h => by have := congrArg Addr.region h; simp [p0, extWarpHead, extChannelTail] at this),
               ext_cell_putCell_of_ne _ _ _ _ (fun h => by have := congrArg Addr.region h; simp [p0, extWarpHead, extSharedTail] at this),
               ext_cell_putCell_of_ne _ _ _ _ (fun h => by have := congrArg Addr.region h; simp [p0, extWarpHead, extChannelHead] at this)⟩
          have hNoSyncW : ∀ (q : Addr), q.region ≠ "warp_channel_head_idx" →
              ∀ kd mo, occ.access q kd mo → kd.writes = false := by
            intro q hreg kd mo ha
            simp only [occ, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
            exact absurd (ha.2.1 ▸ rfl) hreg
          refine {
            wellTyped := extWellTyped_snoc H.wellTyped (fun p kd mo ha => by
              simp only [occ, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
              obtain ⟨_, rfl, rfl⟩ := ha
              exact .ctaSync c0 s0 (Or.inr rfl) rfl rfl .release rfl)
            slotOrd := fun c s d sl h => extSlotOrd_noAccess (H.slotOrd c s d sl h) (hnoS c s d sl h)
            noReadBefore := fun c s d w k h hST hk =>
              extNoReadBefore_snoc H c s d w k h (by rw [(hSyncMem c s d).2.1]) hST hk
                (fun _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
            tailHB := fun c s d hpos =>
              extTailHB_snoc H c s d (by rw [(hSyncMem c s d).1]) (by rw [(hSyncMem c s d).2.2])
                (hNoSyncW _ (by simp [extChannelTail]))
                (fun r h _ _ _ => hnoS c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            coordTailHB := fun c s d b' hC =>
              extCoordTailHB_snoc H c s d b'
                (by simpa [coordAt, Function.update_of_ne (extCoordAgent_ne_red _ _ _ _ _ _)] using hC)
                (by rw [(hSyncMem c s d).2.2])
                (fun r h _ _ _ => hnoS c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
            sharedTailHB := fun c s d hpos =>
              extSharedTailHB_snoc H c s d (by rw [(hSyncMem c s d).2.1]) (by rw [(hSyncMem c s d).2.2])
                (hNoSyncW _ (by simp [extSharedTail]))
                (fun r h _ _ _ => hnoS c s d ⟨r % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            redWaitHB := fun c s d w sl hR => by
              by_cases hEq : (c, s, w) = (c0, s0, w0)
              · simp only [Prod.mk.injEq] at hEq; obtain ⟨rfl, rfl, rfl⟩ := hEq
                rcases hR with ⟨_, _, _, _, _, _, _, hA⟩
                have := ext_redAt_ready_eq hA; cases this
              · rcases hR with ⟨t', h1, acc', sh', e', hh1, hSl, hA⟩
                exact extRedWaitHB_snoc H c s d w sl ⟨t', h1, acc', sh', e', hh1, hSl, (ext_redAt_upd_ne hEq).mp hA⟩
                  (fun h _ => hnoS c s d sl h)
            warpHeadHB := fun c s d w hpos => by
              by_cases hEq : (c, s, w, d) = (c0, s0, w0, dFin)
              · simp only [Prod.mk.injEq] at hEq; obtain ⟨rfl, rfl, rfl, rfl⟩ := hEq
                refine ⟨cfg.history.length, by simp, occ, by simp [occ, p0, valWH, dFin], rfl, extNoWriteAfter_self cfg.history occ p0,
                  fun k h _ _ j y kd mo hjy hp ha => ?_⟩
                rcases extGetElem?_snoc_cases hjy with ⟨hjlt, hjy'⟩ | ⟨_, rfl⟩
                · exact extSimpleHB_po hjlt hjy' hp rfl
                · exact absurd ha (hnoS c s dFin ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h kd mo)
              · have hpNe : p0 ≠ extWarpHead c.val s.val w.val d.val := fun he => hEq (by
                  obtain ⟨h1, h2, h3, h4⟩ := extWarpHead_inj he
                  exact Prod.ext (Fin.ext h1.symm) (Prod.ext (Fin.ext h2.symm) (Prod.ext (Fin.ext h3.symm) (Fin.ext h4.symm))))
                exact extWarpHeadHB_snoc H c s d w (by rw [ext_cell_putCell_of_ne _ _ _ _ hpNe.symm])
                  (by rw [(hSyncMem c s d).2.1])
                  (ext_occ_store_no_write_of_ne hpNe)
                  (fun k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            coordHeadHB := fun c s d b' w hC =>
              extCoordHeadHB_snoc H c s d b' w
                (by simpa [coordAt, Function.update_of_ne (extCoordAgent_ne_red _ _ _ _ _ _)] using hC)
                (by rw [(hSyncMem c s d).2.1])
                (fun k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
            headHB := fun c s d hpos =>
              extHeadHB_snoc H c s d (by rw [(hSyncMem c s d).2.2]) (by rw [(hSyncMem c s d).2.1])
                (hNoSyncW _ (by simp [extChannelHead]))
                (fun w k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h) hpos
            senderWaitHB := fun c s d b' hcapB hS =>
              extSenderWaitHB_snoc H c s d b' hcapB
                (by simpa [senderAt, Function.update_of_ne (extSenderAgent_ne_red _ _ _ _ _ _)] using hS)
                (fun w k h _ _ _ => hnoS c s d ⟨k % E.cap, Nat.mod_lt _ E.cap_pos⟩ h)
          }

private theorem extHBInv_step {E : ExtendedCombineParams}
    {back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)} {σ₀ : DistState}
    {cfg cfg' : Config ExtCombinePC} {ch : Choice}
    (inv : ExtExecInv E back false false σ₀ cfg) (H : ExtHBInv E cfg)
    (hst : step (extendedCombineS4Launch E) cfg ch cfg') :
    ExtHBInv E cfg' := by
  cases hst with
  | @segment a pc seg mem atPC hseg _ _ hmem =>
    exact extHBInv_step_segment inv H atPC hseg hmem
  | @fire a h t k final values atPC _ events =>
    by_cases hs : (extendedCombineStart E a).isSome
    · rcases ext_start_isSome_cases E hs with ⟨c0, s0, d0, rfl⟩ | ⟨c0, s0, d0, rfl⟩ | ⟨c0, s0, w0, rfl⟩
      · exact extHBInv_step_fire_sender inv H atPC events
      · exact extHBInv_step_fire_coord inv H atPC events
      · exact extHBInv_step_fire_red inv H atPC events
    · have hnone : extendedCombineStart E a = none := by cases h0 : extendedCombineStart E a <;> simp_all
      rw [inv.other_none a hnone] at atPC; cases atPC
  | @deliver pre post o _ _ hEq =>
    rw [inv.pending_nil] at hEq; cases pre <;> cases hEq

private theorem extHBInv_run {E : ExtendedCombineParams}
    {back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)} {σ₀ : DistState}
    (hAN : ExtAfterNotifyS4 E σ₀) (hRL : ExtRowLayoutS4 E back σ₀) (hST : ExtStartS4 E σ₀)
    {sched : Schedule} {f : Config ExtCombinePC}
    (hRun : Run (extendedCombineS4Launch E) ((extendedCombineS4Launch E).initial σ₀) sched f) :
    ExtHBInv E f := by
  suffices ∀ {u w : Config ExtCombinePC} {sc : Schedule},
      ExtExecInv E back false false σ₀ u → ExtHBInv E u →
      Run (extendedCombineS4Launch E) u sc w → ExtHBInv E w from
    this (extExecInv_initial E back false false σ₀ hAN hST) (extHBInv_initial E σ₀ hAN hST) hRun
  intro u w sc hInv hH hr
  induction hr with
  | nil => exact hH
  | cons hst _ ih =>
    exact ih (extExecInv_step hRL hInv hst) (extHBInv_step hInv hH hst)

/-- **N-agent Data-Race Freedom (`DRF`)** for the repaired extended multi-channel, multi-hidden,
chunked, multi-reduction-warp K28 S4 launch (`extendedCombineS4Launch E`). -/
theorem extendedCombineS4_drf (E : ExtendedCombineParams)
    (back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)) (σ₀ : DistState)
    (hAN : ExtAfterNotifyS4 E σ₀) (hRL : ExtRowLayoutS4 E back σ₀) (hST : ExtStartS4 E σ₀) :
    DRF (extendedCombineS4Launch E) σ₀ := by
  intro sched f hRun
  have H := extHBInv_run hAN hRL hST hRun
  rintro ⟨i, j, x, y, p, kd1, kd2, m1, m2, hij, hix, hjy, hax, hay, hwrite, hna, hnohb⟩
  apply hnohb
  cases H.wellTyped i x hix p kd1 m1 hax with
  | readOnly hreg1 hnw1 =>
    cases H.wellTyped j y hjy p kd2 m2 hay with
    | readOnly _ hnw2 => rcases hwrite with hw | hw <;> simp [hnw1, hnw2] at hw
    | sysSync hreg2 _ _ => rcases hreg1 with h1 | h1 <;> rcases hreg2 with h2 | h2 <;> simp [h1] at h2
    | ctaSync _ _ hreg2 _ _ _ _ => rcases hreg1 with h1 | h1 <;> rcases hreg2 with h2 | h2 <;> simp [h1] at h2
    | recvOut _ _ _ hp2 _ => rcases hreg1 with h1 | h1 <;> simp [hp2, extRecvOut] at h1
    | slot _ _ _ _ _ hp2 _ _ => rcases hreg1 with h1 | h1 <;> simp [hp2, extChannelSlot] at h1
  | sysSync hreg1 o1 hm1 =>
    cases H.wellTyped j y hjy p kd2 m2 hay with
    | readOnly hreg2 _ => rcases hreg1 with h1 | h1 <;> rcases hreg2 with h2 | h2 <;> simp [h1] at h2
    | sysSync _ o2 hm2 =>
      exfalso; apply hna; rw [hm1, hm2]; simp [Mode.AtomicFor, Scope.covers]
    | ctaSync _ _ hreg2 _ _ _ _ => rcases hreg1 with h1 | h1 <;> rcases hreg2 with h2 | h2 <;> simp [h1] at h2
    | recvOut _ _ _ hp2 _ => rcases hreg1 with h1 | h1 <;> simp [hp2, extRecvOut] at h1
    | slot _ _ _ _ _ hp2 _ _ => rcases hreg1 with h1 | h1 <;> simp [hp2, extChannelSlot] at h1
  | ctaSync c1 s1 hreg1 hsp1 hcta1 o1 hm1 =>
    cases H.wellTyped j y hjy p kd2 m2 hay with
    | readOnly hreg2 _ => rcases hreg1 with h1 | h1 <;> rcases hreg2 with h2 | h2 <;> simp [h1] at h2
    | sysSync hreg2 _ _ => rcases hreg1 with h1 | h1 <;> rcases hreg2 with h2 | h2 <;> simp [h1] at h2
    | ctaSync c2 s2 _ hsp2 hcta2 o2 hm2 =>
      have hCtaEq : extRecvCta c1.val s1.val = extRecvCta c2.val s2.val := by
        have := hsp1.symm.trans hsp2; injection this
      exfalso; apply hna; rw [hm1, hm2]
      refine ⟨?_, ?_⟩ <;> simp [Mode.AtomicFor, Scope.covers, hcta1, hcta2, hCtaEq]
    | recvOut _ _ _ hp2 _ => rcases hreg1 with h1 | h1 <;> simp [hp2, extRecvOut] at h1
    | slot _ _ _ _ _ hp2 _ _ => rcases hreg1 with h1 | h1 <;> simp [hp2, extChannelSlot] at h1
  | recvOut s1 t1 h1 hp1 hprog1 =>
    cases H.wellTyped j y hjy p kd2 m2 hay with
    | readOnly hreg2 _ => rcases hreg2 with h2 | h2 <;> simp [hp1, extRecvOut] at h2
    | sysSync hreg2 _ _ => rcases hreg2 with h2 | h2 <;> simp [hp1, extRecvOut] at h2
    | ctaSync _ _ hreg2 _ _ _ _ => rcases hreg2 with h2 | h2 <;> simp [hp1, extRecvOut] at h2
    | recvOut s2 t2 h2 hp2 hprog2 =>
      have hInj := extRecvOut_inj h1.isLt h2.isLt (hp1.symm.trans hp2)
      have hsEq : s1 = s2 := Fin.ext hInj.1
      have htEq : t1 = t2 := Fin.ext hInj.2.1
      subst hsEq; subst htEq
      exact .single ⟨x, y, hix, hjy, hij, Or.inl ⟨_, hprog1, hprog2⟩⟩
    | slot _ _ _ _ _ hp2 _ _ => have := congrArg Addr.region (hp1.symm.trans hp2); simp [extRecvOut, extChannelSlot] at this
  | slot c1 s1 d1 sl1 h1 hp1 _ _ =>
    subst hp1
    exact extSimpleHB_to_hb (H.slotOrd c1 s1 d1 sl1 h1 i j x y kd1 kd2 m1 m2 hij hix hjy hax hay hwrite)

/-- **Full `Safe` (`SoundLaunch ∧ DRF ∧ NoFault`)** for `extendedCombineS4Launch E`. -/
theorem extendedCombineS4_safe (E : ExtendedCombineParams)
    (back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)) (σ₀ : DistState)
    (hAN : ExtAfterNotifyS4 E σ₀) (hRL : ExtRowLayoutS4 E back σ₀) (hST : ExtStartS4 E σ₀) :
    Safe (extendedCombineS4Launch E) σ₀ :=
  ⟨extendedCombineS4_soundLaunch E,
   extendedCombineS4_drf E back σ₀ hAN hRL hST,
   fun sched f hRun => extendedCombineS4_noFault E back σ₀ hAN hRL hST sched f hRun⟩

/-- Postcondition of `extendedCombineS4Launch E`: exact `moeCombine` output across every
`(s, t, h)` for every covering `ReduceOrder`, and every channel `(c, s, d)` fully drained. -/
def ExtCombineS4Post (E : ExtendedCombineParams)
    (back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)) (f : Config ExtCombinePC) : Prop :=
  (∀ order : Fin E.n → Fin E.T → ReduceOrder (Fin E.n),
    (∀ s t, (order s t).CoversOn (E.R.dest s t)) →
    ∀ (s : Fin E.n) (t : Fin E.T) (h : Fin E.hidden),
      combineOfExtS4State E f.mem s (t, h) = moeCombine order back s (t, h)) ∧
  ∀ (c : Fin E.numChannels) (s d : Fin E.n),
    readNatCell (f.mem.cell (extChannelTail c.val s.val d.val)) = E.chCount c s d

/-- **Full `Completes`** for `extendedCombineS4Launch E`. -/
theorem extendedCombineS4_completes (E : ExtendedCombineParams)
    (back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)) (σ₀ : DistState)
    (hAN : ExtAfterNotifyS4 E σ₀) (hRL : ExtRowLayoutS4 E back σ₀) (hST : ExtStartS4 E σ₀) :
    Completes (extendedCombineS4Launch E) σ₀ := by
  obtain ⟨sched, f, hRun, hComp⟩ :=
    extendedCombineS4_canCompleteFromEveryPrefix E back σ₀ hAN hRL hST [] _ (.nil _)
  exact ⟨sched, f, hRun, hComp, extendedCombineS4_drf E back σ₀ hAN hRL hST sched f hRun⟩

/-- **Full `ImplementsAll` (`Safe` + exact `MoECombine` output across every hidden coordinate
`h : Fin E.hidden` on every complete schedule)** for `extendedCombineS4Launch E`. -/
theorem extendedCombineS4_implementsAll (E : ExtendedCombineParams)
    (back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)) (σ₀ : DistState)
    (hAN : ExtAfterNotifyS4 E σ₀) (hRL : ExtRowLayoutS4 E back σ₀) (hST : ExtStartS4 E σ₀) :
    ImplementsAll (extendedCombineS4Launch E) σ₀ (ExtCombineS4Post E back) :=
  ⟨extendedCombineS4_safe E back σ₀ hAN hRL hST,
   fun _ _ hRun hComp =>
     extendedCombineS4_complete_post E back σ₀ hAN hRL hST hRun hComp⟩


/-! ## Section 8: Fixed-Parameter Specialization and Single-Change Negative Controls -/

/-- Construct an `ExtendedCombineParams` matching the fixed-parameter slice
(`numChannels = 1`, `hidden = 1`, `chunk = 1`, `numRedWarps = 1`) for any `n, T, cap ≥ 1, R, off`. -/
def extendedCombineParamsOfFixed (n T cap : Nat) (hcap : 0 < cap) (hSent : T ≤ k27Sentinel)
    (R : MoERouting n T) (off : Fin n → Fin n → Nat) : ExtendedCombineParams where
  n := n
  T := T
  cap := cap
  numChannels := 1
  hidden := 1
  chunk := 1
  numRedWarps := 1
  hChannels := Nat.zero_lt_one
  hHidden := Nat.zero_lt_one
  hChunk := Nat.zero_lt_one
  hRedWarps := Nat.zero_lt_one
  hCap := by omega
  hSentinel := hSent
  R := R
  off := fun _ s d => off s d

/-- **Instantiation of the extended K28 theorems at the fixed parameters
(`numChannels = 1, hidden = 1, chunk = 1, numRedWarps = 1`; not linked to `ParametricS4`):**
the single channel covers all tokens `[0, T)`, `chCount 0 s d = count R s d`,
`chPos 0 s d t = pos R s d t`, and `extendedCombineS4Launch` satisfies
`SoundLaunch ∧ DRF ∧ Safe ∧ Completes ∧ ImplementsAll`. This does not imply or replace the
unsigned K28 sign-package rows (467–480) in `ParametricS4.lean`. -/
theorem extendedCombineS4_specializes_fixedParams (n T cap : Nat) (hcap : 0 < cap)
    (hSent : T ≤ k27Sentinel) (R : MoERouting n T) (off : Fin n → Fin n → Nat)
    (back : Fin n → RankTensor n (Fin T × Fin 1)) (σ₀ : DistState)
    (hAN : ExtAfterNotifyS4 (extendedCombineParamsOfFixed n T cap hcap hSent R off) σ₀)
    (hRL : ExtRowLayoutS4 (extendedCombineParamsOfFixed n T cap hcap hSent R off) back σ₀)
    (hST : ExtStartS4 (extendedCombineParamsOfFixed n T cap hcap hSent R off) σ₀) :
    let E := extendedCombineParamsOfFixed n T cap hcap hSent R off
    E.chTokenStart ⟨0, Nat.zero_lt_one⟩ = 0 ∧
    E.chTokenEnd ⟨0, Nat.zero_lt_one⟩ = T ∧
    (∀ s d : Fin n, E.chCount ⟨0, Nat.zero_lt_one⟩ s d = count R s d) ∧
    (∀ (s d : Fin n) (t : Nat), E.chPos ⟨0, Nat.zero_lt_one⟩ s d t = pos R s d t) ∧
    SoundLaunch (extendedCombineS4Launch E) ∧
    DRF (extendedCombineS4Launch E) σ₀ ∧
    Safe (extendedCombineS4Launch E) σ₀ ∧
    Completes (extendedCombineS4Launch E) σ₀ ∧
    ImplementsAll (extendedCombineS4Launch E) σ₀ (ExtCombineS4Post E back) := by
  let E := extendedCombineParamsOfFixed n T cap hcap hSent R off
  have hStart : E.chTokenStart ⟨0, Nat.zero_lt_one⟩ = 0 := by
    simp [E, extendedCombineParamsOfFixed, ExtendedCombineParams.chTokenStart]
  have hEnd : E.chTokenEnd ⟨0, Nat.zero_lt_one⟩ = T := by
    simp [E, extendedCombineParamsOfFixed, ExtendedCombineParams.chTokenEnd,
      ExtendedCombineParams.chTokenStart, ExtendedCombineParams.tokensPerChannel]
  have hPosGe : ∀ (s d : Fin n) (t : Nat), T ≤ t → pos R s d t = pos R s d T := by
    intro s d t ht
    obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le ht
    induction k with
    | zero => simp
    | succ k ih =>
      change pos R s d ((T + k) + 1) = pos R s d T
      rw [pos, dif_neg (by omega), Nat.add_zero]; exact ih (Nat.le_add_right T k)
  have hPos : ∀ (s d : Fin n) (t : Nat), E.chPos ⟨0, Nat.zero_lt_one⟩ s d t = pos R s d t := by
    intro s d t
    rw [ExtendedCombineParams.chPos, hStart, hEnd]
    change pos R s d (min t T) - pos R s d 0 = pos R s d t
    rw [show pos R s d 0 = 0 from rfl, Nat.sub_zero]
    by_cases ht : t ≤ T
    · rw [Nat.min_eq_left ht]
    · rw [Nat.min_eq_right (by omega), hPosGe s d t (by omega)]
  have hCnt : ∀ s d : Fin n, E.chCount ⟨0, Nat.zero_lt_one⟩ s d = count R s d := by
    intro s d; unfold ExtendedCombineParams.chCount count; rw [hEnd, hPos]
  exact ⟨hStart, hEnd, hCnt, hPos,
    extendedCombineS4_soundLaunch E,
    extendedCombineS4_drf E back σ₀ hAN hRL hST,
    extendedCombineS4_safe E back σ₀ hAN hRL hST,
    extendedCombineS4_completes E back σ₀ hAN hRL hST,
    extendedCombineS4_implementsAll E back σ₀ hAN hRL hST⟩

/-- **Single-change negative control (symmetric heap `symmOn := false`):**
Setting `symmOn := false` causes a 1-step `Fault` (and hence `¬ Safe`) whenever any channel
`(c0, s0, d0)` routes at least one cross-rank token (`s0 ≠ d0` and `0 < E.chCount c0 s0 d0`). -/
theorem extendedCombineS4_nonSymm_fault (E : ExtendedCombineParams) (σ₀ : DistState)
    (c0 : Fin E.numChannels) (s0 d0 : Fin E.n) (hne : s0 ≠ d0) (hcnt : 0 < E.chCount c0 s0 d0) :
    let Lns := extendedCombineS4LaunchWith E false false false
    (∃ sched f, Run Lns (Lns.initial σ₀) sched f ∧ Fault Lns f) ∧ ¬ Safe Lns σ₀ := by
  let Lns := extendedCombineS4LaunchWith E false false false
  let a := extSenderAgent c0.val s0.val d0.val
  let init := Lns.initial σ₀
  have hat0 : init.pc a = some (.ready (.sender (.waitRoom 0))) := by
    simp [init, Launch.initial, Lns, extendedCombineS4LaunchWith, extendedCombineStart,
      a, extSenderAgent, extSendCta, c0.isLt, s0.isLt, d0.isLt]
  let em : Emission := ⟨a, .wait (.word (extChannelHead c0.val s0.val d0.val)) .ge
    (E.chChunkEnd c0 s0 d0 0 - E.cap) (.atomic .sys .acquire), .noValue⟩
  let kcont : List (Option MemCell) → ExtCombinePC := fun _ => .sender (.loadSrc 0 0 0)
  let f : Config ExtCombinePC := {
    mem := σ₀
    history := [.segment a ∅ ∅]
    pending := []
    pc := Function.update init.pc a (some (.waiting em [] kcont)) }
  have hcur : ((Lns.program a).next (.sender (.waitRoom 0)) σ₀).cursor =
      some (.waiting em [] kcont) := by
    simp [Lns, extendedCombineS4LaunchWith, extendedCombineProgram, a, extSenderAgent, extSendCta,
      c0.isLt, s0.isLt, d0.isLt, extSenderNext, hcnt, Next.cursor, em, kcont]
  have hstep1 : step Lns init (.agent a) f := by
    have hs := step.segment (l := Lns) (s := init) (a := a) (pc := .sender (.waitRoom 0))
      (seg := Protocol.idleSegment a) (mem := σ₀) hat0 rfl rfl
      (fun p hp => by simp [Protocol.idleSegment] at hp) rfl
    simpa [f, init, Launch.initial, Protocol.idleSegment, hcur, List.nil_append] using hs
  have hnotAcc : ¬ em.event.AccessibleBy Lns.symm em.actor := by
    intro hacc
    have ha := hacc .load (extChannelHead c0.val s0.val d0.val) (.atomic .sys .acquire) (by simp [em, Event.accesses])
    simp only [AccessibleAt, Accessible, extChannelHead, em, a, extSenderAgent, extSendCta, Agent.rankOf,
      Lns, extendedCombineS4LaunchWith, Bool.false_eq_true, or_false] at ha
    exact hne (Fin.ext ha.2)
  have hfault : Fault Lns f := by
    refine Or.inl ⟨a, .waiting em [] kcont, by simp [f], ?_, ?_⟩
    · rintro ⟨next, hst⟩
      cases hst with
      | segment hat => simp [f] at hat
      | fire hat _ hgrp =>
        simp only [f, Function.update_self, Option.some.injEq, Cursor.waiting.injEq] at hat
        obtain ⟨rfl, rfl, _⟩ := hat
        cases hgrp with
        | cons hacc _ _ _ _ => exact hnotAcc hacc
    · rintro ⟨_, pre, x, post, mid, vs, heq, _, hblk⟩
      cases pre with
      | nil =>
        simp only [List.nil_append, List.cons.injEq] at heq
        obtain ⟨rfl, _⟩ := heq
        exact hnotAcc hblk.1
      | cons _ rest =>
        simp only [List.cons_append, List.cons.injEq] at heq
        exact List.append_ne_nil_of_right_ne_nil rest (List.cons_ne_nil x post) heq.2.symm
  have hrun : Run Lns init [.agent a] f := .cons hstep1 (.nil f)
  exact ⟨⟨[.agent a], f, hrun, hfault⟩, fun hsafe => hsafe.2.2 [.agent a] f hrun hfault⟩

/-! ### HB non-escapement and slot-0 ring-reuse witness for memory-mode negative controls -/

private theorem ext_no_hb_out_of_pred {l : Launch ExtCombinePC} {h : History} {p : Addr}
    (P : Agent → Prop)
    (hActor : ∀ y ∈ h, ∀ eb, y.event? = some eb → y.program? = some eb.1)
    (hClosed : ∀ x ∈ h, ∀ a, x.program? = some a → P a →
      (∀ ea, x.event? = some ea →
        ea.1 = a ∧ ea.2.bump? = none ∧ (∀ tr, ea.2 ≠ .initiate tr) ∧
        (∀ (c : Counter) (m m' : Mode) (eb : Agent × Event),
          ea.2.releaseOf? = some (c, m) → Mode.Pairs l.reach p ea.1 eb.1 m m' → P eb.1)) ∧
      (∀ b tr st, x ≠ .delivered b tr st))
    {i j : Nat} {xi xj : Occurrence} {a : Agent}
    (hi : h[i]? = some xi) (hpi : xi.program? = some a) (hPa : P a)
    (hj : h[j]? = some xj) (hHB : HB l h p i j) :
    ∃ b, xj.program? = some b ∧ P b := by
  have step_closed : ∀ {u v : Nat} {xu xv : Occurrence} {au : Agent},
      h[u]? = some xu → xu.program? = some au → P au → h[v]? = some xv →
      DirectHB l h p u v → ∃ av, xv.program? = some av ∧ P av := by
    intro u v xu xv au hu hpu hPau hv d
    rcases d with ⟨x, y, hx, hy, -, hEdge⟩
    rw [hu] at hx; cases hx
    rw [hv] at hy; cases hy
    have hcl := hClosed xu (List.mem_of_getElem? hu) au hpu hPau
    rcases hEdge with ⟨c, hpx, hpy⟩ | hRound | ⟨c, tr, hInit, _⟩ |
      ⟨ea, eb, c, m, hEv, hEvY, hRel, _, hSync⟩ | hCount | hBar | hQuiet
    · rw [hpu] at hpx; cases hpx; exact ⟨au, hpy, hPau⟩
    · rcases hRound with ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hAt, _⟩
      rw [hu] at hAt; have hBump := (hcl.1 _ hAt).2.1; simp [Event.bump?] at hBump
    · exact absurd rfl ((hcl.1 _ hInit).2.2.1 tr)
    · obtain ⟨_, m1, m2, hr1, _, hPairs⟩ := hSync
      have hPb := (hcl.1 ea hEv).2.2.2 _ m1 m2 eb hr1 hPairs
      exact ⟨eb.1, hActor xv (List.mem_of_getElem? hv) eb hEvY, hPb⟩
    · rcases hCount with ⟨_, _, _, _, _, _, _, _, _, _, hAt, hBump, _⟩
      rw [hu] at hAt; have := (hcl.1 _ hAt).2.1; rw [hBump] at this; cases this
    · rcases hBar with ⟨ca, tr, st, _, _, _, hDel, _⟩
      rw [hu] at hDel; cases hDel; exact absurd rfl (hcl.2 ca tr st)
    · rcases hQuiet with ⟨ca, tr, st, _, _, _, _, _, hDel, _⟩
      rw [hu] at hDel; cases hDel; exact absurd rfl (hcl.2 ca tr st)
  induction hHB generalizing xj with
  | single d => exact step_closed hi hpi hPa hj d
  | @tail u _ _ dstep ih =>
    have ⟨xu, hxu⟩ : ∃ xu, h[u]? = some xu := by rcases dstep with ⟨xu, _, hxu, _⟩; exact ⟨xu, hxu⟩
    obtain ⟨au, hpu, hPau⟩ := ih hxu
    exact step_closed hxu hpu hPau hj dstep

private def ExtHistChar (E : ExtendedCombineParams) (hr cp : Bool)
    (c0 : Fin E.numChannels) (s0 : Fin E.n) (w0 : Fin E.numRedWarps) (cfg : Config ExtCombinePC) : Prop :=
  ∀ x ∈ cfg.history,
    (∀ eb, x.event? = some eb → x.program? = some eb.1) ∧
    (∀ b tr st, x ≠ .delivered b tr st) ∧
    (∀ a ea, x.program? = some a → x.event? = some ea →
      ea.1 = a ∧ ea.2.bump? = none ∧ (∀ tr, ea.2 ≠ .initiate tr) ∧
      (hr = true → a.cta? = some (extRecvCta c0.val s0.val) →
        ∀ c m, ea.2.releaseOf? = some (c, m) →
          m = .plain ∨ m = .atomic .sys .relaxed ∨ ∃ o, m = .atomic .cta o) ∧
      (cp = true → a = extRedAgent c0.val s0.val w0.val →
        ∀ c m, ea.2.releaseOf? = some (c, m) → m = .plain))

private theorem extHistChar_run {E : ExtendedCombineParams}
    {back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)} {hr cp : Bool}
    {σ₀ : DistState} (hAN : ExtAfterNotifyS4 E σ₀) (hRL : ExtRowLayoutS4 E back σ₀)
    (hST : ExtStartS4 E σ₀) (c0 : Fin E.numChannels) (s0 : Fin E.n) (w0 : Fin E.numRedWarps)
    {sched : Schedule} {f : Config ExtCombinePC}
    (hRun : Run (ExtLW E hr cp) ((ExtLW E hr cp).initial σ₀) sched f) :
    ExtHistChar E hr cp c0 s0 w0 f := by
  suffices ∀ {u w : Config ExtCombinePC} {sc : Schedule},
      ExtExecInv E back hr cp σ₀ u → ExtHistChar E hr cp c0 s0 w0 u →
      Run (ExtLW E hr cp) u sc w → ExtHistChar E hr cp c0 s0 w0 w from
    this (extExecInv_initial E back hr cp σ₀ hAN hST) (fun _ hx => by simp [Launch.initial] at hx) hRun
  intro u w sc hInv hHC hR
  induction hR with
  | nil => exact hHC
  | @cons u v _ _ _ hst _ ih =>
    apply ih (extExecInv_step hRL hInv hst)
    cases hst with
    | @segment a pc seg mem atPC =>
      intro x hx; rw [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact hHC x hx
      · refine ⟨(fun _ he => by cases he), (fun _ _ _ hd => by cases hd), (fun _ _ _ he => by cases he)⟩
    | @deliver pre post o _ _ hEq =>
      rw [hInv.pending_nil] at hEq; cases pre <;> cases hEq
    | @fire a h t k final values atPC _ events =>
      have hOne : t = [] ∧ h.actor = a ∧
          h.event.bump? = none ∧ (∀ tr, h.event ≠ .initiate tr) ∧
          (hr = true → a.cta? = some (extRecvCta c0.val s0.val) →
            ∀ c m, h.event.releaseOf? = some (c, m) →
              m = .plain ∨ m = .atomic .sys .relaxed ∨ ∃ o, m = .atomic .cta o) ∧
          (cp = true → a = extRedAgent c0.val s0.val w0.val →
            ∀ c m, h.event.releaseOf? = some (c, m) → m = .plain) := by
        by_cases hs : (extendedCombineStart E a).isSome
        · rcases ext_start_isSome_cases E hs with ⟨c, s, d, rfl⟩ | ⟨c, s, d, rfl⟩ | ⟨c, s, w1, rfl⟩
          · rcases hInv.sender c s d with ⟨oS, hpcS, _, _⟩
            cases oS with
            | none => rw [hpcS] at atPC; cases atPC
            | some phS =>
              rcases hpcS with hRd | ⟨hW, hGS⟩
              · rw [hRd] at atPC; cases atPC
              · rw [atPC] at hW; cases phS with
                | waitRoom _ =>
                  simp [senderWaitingGuard] at hGS
                  simp only [extSenderNext, hGS, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                  obtain ⟨rfl, rfl, _⟩ := hW
                  refine ⟨rfl, rfl, rfl, (fun _ h => by cases h),
                    (fun _ hCta => by simp [extSenderAgent, extSendCta, extRecvCta, Agent.cta?] at hCta; omega),
                    fun _ hEq => absurd hEq (extSenderAgent_ne_red _ _ _ _ _ _)⟩
                | loadSrc _ _ _ | storeSlot _ _ _ _ | pubTail _ =>
                  simp only [extSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                  obtain ⟨rfl, rfl, _⟩ := hW
                  refine ⟨rfl, rfl, rfl, (fun _ h => by cases h),
                    (fun _ hCta => by simp [extSenderAgent, extSendCta, extRecvCta, Agent.cta?] at hCta; omega),
                    fun _ hEq => absurd hEq (extSenderAgent_ne_red _ _ _ _ _ _)⟩
          · rcases hInv.coord c s d with ⟨oC, hpcC, _⟩
            cases oC with
            | none => rw [hpcC] at atPC; cases atPC
            | some phC =>
              rcases hpcC with hRd | ⟨hW, hGC⟩
              · rw [hRd] at atPC; cases atPC
              · rw [atPC] at hW; cases phC with
                | waitTail _ =>
                  simp [coordWaitingGuard] at hGC
                  simp only [extCoordNext, hGC, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                  obtain ⟨rfl, rfl, _⟩ := hW
                  exact ⟨rfl, rfl, rfl, (fun _ h => by cases h),
                    (fun _ _ _ _ hRel => by simp [Event.releaseOf?] at hRel),
                    fun _ hEq => absurd hEq (extCoordAgent_ne_red _ _ _ _ _ _)⟩
                | pubShared _ =>
                  simp only [extCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                  obtain ⟨rfl, rfl, _⟩ := hW
                  refine ⟨rfl, rfl, rfl, (fun _ h => by cases h), fun _ _ _ _ hRel => ?_,
                    fun _ hEq => absurd hEq (extCoordAgent_ne_red _ _ _ _ _ _)⟩
                  simp only [Event.releaseOf?, AccessKind.writes, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hRel
                  cases cp <;> simp at hRel
                  · exact Or.inr (Or.inr ⟨.release, hRel.2.symm⟩)
                  · exact Or.inl hRel.2.symm
                | waitWarpHead _ _ =>
                  simp only [extCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                  obtain ⟨rfl, rfl, _⟩ := hW
                  exact ⟨rfl, rfl, rfl, (fun _ h => by cases h),
                    (fun _ _ _ _ hRel => by simp [Event.releaseOf?] at hRel),
                    fun _ hEq => absurd hEq (extCoordAgent_ne_red _ _ _ _ _ _)⟩
                | pubHead _ =>
                  simp only [extCoordNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                  obtain ⟨rfl, rfl, _⟩ := hW
                  refine ⟨rfl, rfl, rfl, (fun _ h => by cases h), fun hHr _ _ _ hRel => ?_,
                    fun _ hEq => absurd hEq (extCoordAgent_ne_red _ _ _ _ _ _)⟩
                  simp only [hHr, ↓reduceIte, Event.releaseOf?, AccessKind.writes, Option.some.injEq, Prod.mk.injEq] at hRel
                  exact Or.inr (Or.inl hRel.2.symm)
          · rcases hInv.red c s w1 with ⟨oR, hpcR, _, _, _⟩
            cases oR with
            | none => rw [hpcR] at atPC; cases atPC
            | some phR =>
              rcases hpcR with hRd | ⟨hW, hGR⟩
              · rw [hRd] at atPC; cases atPC
              · rw [atPC] at hW; cases phR with
                | loadSH _ _ _ _ =>
                  simp [redWaitingGuard] at hGR
                  simp only [extRedNext, hGR.1, hGR.2, and_self, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                  obtain ⟨rfl, rfl, _⟩ := hW
                  exact ⟨rfl, rfl, rfl, (fun _ h => by cases h),
                    (fun _ _ _ _ hRel => by simp [Event.releaseOf?, AccessKind.writes] at hRel),
                    fun _ _ _ _ hRel => by simp [Event.releaseOf?, AccessKind.writes] at hRel⟩
                | waitST _ _ _ _ _ =>
                  simp only [extRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                  obtain ⟨rfl, rfl, _⟩ := hW
                  exact ⟨rfl, rfl, rfl, (fun _ h => by cases h),
                    (fun _ _ _ _ hRel => by simp [Event.releaseOf?] at hRel),
                    fun _ _ _ _ hRel => by simp [Event.releaseOf?] at hRel⟩
                | loadSlot _ _ _ _ _ _ =>
                  simp only [extRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                  obtain ⟨rfl, rfl, _⟩ := hW
                  exact ⟨rfl, rfl, rfl, (fun _ h => by cases h),
                    (fun _ _ _ _ hRel => by simp [Event.releaseOf?, AccessKind.writes] at hRel),
                    fun _ _ _ _ hRel => by simp [Event.releaseOf?, AccessKind.writes] at hRel⟩
                | storeOut _ _ _ _ =>
                  simp only [extRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                  obtain ⟨rfl, rfl, _⟩ := hW
                  exact ⟨rfl, rfl, rfl, (fun _ h => by cases h),
                    fun _ _ _ _ hRel => by simp [Event.releaseOf?, AccessKind.writes] at hRel; exact Or.inl hRel.2.symm,
                    fun _ _ _ _ hRel => by simp [Event.releaseOf?, AccessKind.writes] at hRel; exact hRel.2.symm⟩
                | storeWH _ _ _ =>
                  simp only [extRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                  obtain ⟨rfl, rfl, _⟩ := hW
                  refine ⟨rfl, rfl, rfl, (fun _ h => by cases h), fun _ _ _ _ hRel => ?_, fun hCp _ _ _ hRel => ?_⟩
                  · simp only [Event.releaseOf?, AccessKind.writes, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hRel
                    cases cp <;> simp at hRel
                    · exact Or.inr (Or.inr ⟨.release, hRel.2.symm⟩)
                    · exact Or.inl hRel.2.symm
                  · simp only [hCp, ↓reduceIte, Event.releaseOf?, AccessKind.writes, Option.some.injEq, Prod.mk.injEq] at hRel
                    exact hRel.2.symm
                | retireWH _ =>
                  simp [redWaitingGuard] at hGR
                  simp only [extRedNext, hGR, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                  obtain ⟨rfl, rfl, _⟩ := hW
                  refine ⟨rfl, rfl, rfl, (fun _ h => by cases h), fun _ _ _ _ hRel => ?_, fun hCp _ _ _ hRel => ?_⟩
                  · simp only [Event.releaseOf?, AccessKind.writes, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hRel
                    cases cp <;> simp at hRel
                    · exact Or.inr (Or.inr ⟨.release, hRel.2.symm⟩)
                    · exact Or.inl hRel.2.symm
                  · simp only [hCp, ↓reduceIte, Event.releaseOf?, AccessKind.writes, Option.some.injEq, Prod.mk.injEq] at hRel
                    exact hRel.2.symm
        · have hnone : extendedCombineStart E a = none := by cases h0 : extendedCombineStart E a <;> simp_all
          rw [hInv.other_none a hnone] at atPC; cases atPC
      obtain ⟨rfl, hAct, hBump, hNI, hHr, hCp⟩ := hOne
      obtain ⟨mem', pend', v0, _, rfl, rfl⟩ := fireGroup_singleton_inv events
      intro x hx; rw [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact hHC x hx
      · refine ⟨(fun eb he => by simp [Occurrence.event?] at he; rcases he with rfl; simp [Occurrence.program?, hAct]),
          (fun _ _ _ hd => by cases hd), fun a' ea hp he => ?_⟩
        simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp
        simp only [Occurrence.event?, Option.some.injEq] at he; subst he
        exact ⟨hAct, hBump, hNI, hHr, hCp⟩

private theorem ext_exists_first_routed_token (E : ExtendedCombineParams)
    (c0 : Fin E.numChannels) (s0 d0 : Fin E.n) (hcnt : 0 < E.chCount c0 s0 d0) :
    ∃ t0 : Fin E.T, E.chTokenStart c0 ≤ t0.val ∧ t0.val < E.chTokenEnd c0 ∧
      d0 ∈ E.R.dest s0 t0 ∧ E.chPos c0 s0 d0 t0.val = 0 := by
  have hPosStep : ∀ a b, a ≤ b → b ≤ E.chTokenEnd c0 →
      (∀ t : Nat, a ≤ t → t < b → ∀ ht : t < E.T, d0 ∉ E.R.dest s0 ⟨t, ht⟩) →
      pos E.R s0 d0 b = pos E.R s0 d0 a := by
    intro a b hab hle hNone
    obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le hab
    induction k with
    | zero => simp
    | succ k ih =>
      have htT : a + k < E.T := Nat.lt_of_lt_of_le (by omega) (E.chTokenEnd_le_T c0)
      change pos E.R s0 d0 ((a + k) + 1) = pos E.R s0 d0 a
      rw [pos, dif_pos htT, if_neg (hNone (a + k) (by omega) (by omega) htT), Nat.add_zero]
      exact ih (Nat.le_add_right a k) (by omega) (fun t h1 h2 ht => hNone t h1 (by omega) ht)
  have hEx : ∃ t : Nat, E.chTokenStart c0 ≤ t ∧ t < E.chTokenEnd c0 ∧
      ∃ ht : t < E.T, d0 ∈ E.R.dest s0 ⟨t, ht⟩ := by
    by_contra hAll
    push Not at hAll
    have hEq := hPosStep (E.chTokenStart c0) (E.chTokenEnd c0) (E.chTokenStart_le_end c0) le_rfl hAll
    unfold ExtendedCombineParams.chCount ExtendedCombineParams.chPos at hcnt
    rw [Nat.min_self, hEq, Nat.sub_self] at hcnt; omega
  classical
  let t0Nat := Nat.find hEx
  obtain ⟨hLo, hHi, ht0T, hRt⟩ := Nat.find_spec hEx
  refine ⟨⟨t0Nat, ht0T⟩, hLo, hHi, hRt, ?_⟩
  unfold ExtendedCombineParams.chPos
  rw [Nat.min_eq_left (Nat.le_of_lt hHi)]
  have hNone : ∀ t : Nat, E.chTokenStart c0 ≤ t → t < t0Nat → ∀ ht : t < E.T, d0 ∉ E.R.dest s0 ⟨t, ht⟩ := by
    intro t h1 h2 ht hIn
    exact Nat.find_min hEx h2 ⟨h1, Nat.lt_trans h2 hHi, ht, hIn⟩
  rw [hPosStep (E.chTokenStart c0) t0Nat hLo (Nat.le_of_lt hHi) hNone, Nat.sub_self]

private def extRedPhaseBefore0 (W t0 d0 : Nat) : ExtRedPhase → Prop
  | .loadSH t d _ _ => t < t0 ∨ (t = t0 ∧ d ≤ d0)
  | .waitST t d _ _ _ => t < t0 ∨ (t = t0 ∧ d ≤ d0)
  | .loadSlot t d h0 _ _ _ => t < t0 ∨ (t = t0 ∧ (d < d0 ∨ (d = d0 ∧ h0 = 0)))
  | .storeOut t _ _ _ => t < t0
  | .storeWH t _ _ => t < t0 ∧ t + W ≤ t0
  | .retireWH _ => False

private def extSenderPhaseBeforeCap0 (E : ExtendedCombineParams) : ExtSenderPhase → Prop
  | .waitRoom b => b * E.chunk ≤ E.cap
  | .loadSrc _ k h0 => k < E.cap ∨ (k = E.cap ∧ h0 = 0)
  | .storeSlot _ k h0 _ => k < E.cap ∨ (k = E.cap ∧ h0 = 0)
  | .pubTail b => (b + 1) * E.chunk ≤ E.cap

set_option maxHeartbeats 1200000 in
/-- Two-disjunct ring-reuse witness invariant for slot `(0, 0)` on `(c0, s0, d0)`:
on ANY complete run of `ExtLW E hr cp` with `E.cap < E.chCount c0 s0 d0`, exhibits indices `i < j`
where `x_i` is a `.plain` load of slot `(0, 0)` by `extRedAgent c0 s0 w0` and `x_j` is a `.plain`
store of slot `(0, 0)` by `extSenderAgent c0 s0 d0`. -/
private theorem ext_complete_has_reuse_pair {E : ExtendedCombineParams}
    {back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)} {hr cp : Bool}
    {σ₀ : DistState} (hAN : ExtAfterNotifyS4 E σ₀) (hRL : ExtRowLayoutS4 E back σ₀)
    (hST : ExtStartS4 E σ₀) (c0 : Fin E.numChannels) (s0 d0 : Fin E.n)
    (hreuse : E.cap < E.chCount c0 s0 d0)
    (t0 : Fin E.T) (hLo0 : E.chTokenStart c0 ≤ t0.val) (hHi0 : t0.val < E.chTokenEnd c0)
    (hRt0 : d0 ∈ E.R.dest s0 t0) (hPos0 : E.chPos c0 s0 d0 t0.val = 0)
    {sched : Schedule} {f : Config ExtCombinePC}
    (hRun : Run (ExtLW E hr cp) ((ExtLW E hr cp).initial σ₀) sched f) (hComp : Complete f) :
    let w0 := E.tokenWarp c0 t0.val
    let p0 := extChannelSlot E.cap E.hidden c0.val s0.val d0.val 0 0
    ∃ (i j : Nat) (xi xj : Occurrence), i < j ∧ f.history[i]? = some xi ∧ f.history[j]? = some xj ∧
      xi.program? = some (extRedAgent c0.val s0.val w0.val) ∧ xi.access p0 .load .plain ∧
      xj.program? = some (extSenderAgent c0.val s0.val d0.val) ∧ xj.access p0 .store .plain := by
  let w0 : Fin E.numRedWarps := E.tokenWarp c0 t0.val
  have hMod0 : (t0.val - E.chTokenStart c0) % E.numRedWarps = w0.val := rfl
  let p0 := extChannelSlot E.cap E.hidden c0.val s0.val d0.val 0 0
  let HasRedLoad (cfg : Config ExtCombinePC) : Prop :=
    ∃ (i : Nat) (xi : Occurrence), cfg.history[i]? = some xi ∧
      xi.program? = some (extRedAgent c0.val s0.val w0.val) ∧ xi.access p0 .load .plain
  let HasPair (cfg : Config ExtCombinePC) : Prop :=
    ∃ (i j : Nat) (xi xj : Occurrence), i < j ∧ cfg.history[i]? = some xi ∧ cfg.history[j]? = some xj ∧
      xi.program? = some (extRedAgent c0.val s0.val w0.val) ∧ xi.access p0 .load .plain ∧
      xj.program? = some (extSenderAgent c0.val s0.val d0.val) ∧ xj.access p0 .store .plain
  let InvR (cfg : Config ExtCombinePC) : Prop :=
    HasRedLoad cfg ∨
    ∃ ph, (cfg.pc (extRedAgent c0.val s0.val w0.val) = some (.ready (.red ph)) ∨
      (cfg.pc (extRedAgent c0.val s0.val w0.val) = (extRedNext E cp c0 s0 w0 ph).cursor ∧ redWaitingGuard E c0 ph)) ∧
      extRedPhaseBefore0 E.numRedWarps t0.val d0.val ph
  let InvS (cfg : Config ExtCombinePC) : Prop :=
    HasPair cfg ∨
    ∃ ph, (cfg.pc (extSenderAgent c0.val s0.val d0.val) = some (.ready (.sender ph)) ∨
      (cfg.pc (extSenderAgent c0.val s0.val d0.val) = (extSenderNext E c0 s0 d0 ph).cursor ∧ senderWaitingGuard E c0 s0 d0 ph)) ∧
      extSenderPhaseBeforeCap0 E ph
  have hInvR_of_headPos : ∀ (cfg : Config ExtCombinePC),
      ExtExecInv E back hr cp σ₀ cfg → InvR cfg →
      0 < readNatCell (cfg.mem.cell (extChannelHead c0.val s0.val d0.val)) → HasRedLoad cfg := by
    intro cfg inv hR hPos
    rcases hR with hL | ⟨ph, hpc, hBef⟩
    · exact hL
    · exfalso
      rcases inv.red c0 s0 w0 with ⟨oR, hpcR, _, hHeadLe, _⟩
      cases oR with
      | none =>
        rcases hpc with h1 | ⟨h2, hG⟩ <;> rw [hpcR] at *
        · cases h1
        · cases ph with
          | loadSH _ _ _ _ => simp [redWaitingGuard] at hG; simp [extRedNext, hG.1, hG.2, Next.cursor] at h2
          | retireWH _ => exact hBef
          | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ _ | storeOut _ _ _ _ | storeWH _ _ _ => simp [extRedNext, Next.cursor] at h2
      | some phR =>
        have hNotRel : redNotReleasedTok d0.val (some phR) t0.val := by
          have hLtOr : match phR with
            | .loadSH t _ _ _ => t ≤ t0.val
            | .waitST t _ _ _ _ => t ≤ t0.val
            | .loadSlot t _ _ _ _ _ => t ≤ t0.val
            | .storeOut t _ _ _ => t < t0.val
            | .storeWH t _ _ => t < t0.val
            | .retireWH _ => False := by
            rcases hpc with h1 | ⟨h2, hG⟩ <;> rcases hpcR with h1' | ⟨h2', hG'⟩
            · rw [h1] at h1'; simp only [Option.some.injEq, Cursor.ready.injEq, ExtCombinePC.red.injEq] at h1'; subst ph
              cases phR <;> simp [extRedPhaseBefore0] at hBef ⊢ <;> omega
            · rw [h1] at h2'; cases phR with
              | loadSH _ _ _ _ => simp [redWaitingGuard] at hG'; simp [extRedNext, hG'.1, hG'.2, Next.cursor] at h2'
              | retireWH _ => simp [redWaitingGuard] at hG'; simp [extRedNext, hG', Next.cursor] at h2'
              | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ _ | storeOut _ _ _ _ | storeWH _ _ _ => simp [extRedNext, Next.cursor] at h2'
            · rw [h1'] at h2; cases ph with
              | loadSH _ _ _ _ => simp [redWaitingGuard] at hG; simp [extRedNext, hG.1, hG.2, Next.cursor] at h2
              | retireWH _ => exact False.elim hBef
              | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ _ | storeOut _ _ _ _ | storeWH _ _ _ => simp [extRedNext, Next.cursor] at h2
            · rw [h2] at h2'
              cases ph <;> cases phR
              all_goals
                try exact False.elim hBef
                try (simp [redWaitingGuard] at hG; simp [extRedNext, hG.1, hG.2, Next.cursor] at h2')
                try (simp [redWaitingGuard] at hG'; simp [extRedNext, hG'.1, hG'.2, Next.cursor] at h2')
                try (simp [redWaitingGuard] at hG'; simp [extRedNext, hG', Next.cursor] at h2')
                try (simp [extRedNext, Next.cursor, extSendHeadAddr, extSharedTail, extChannelSlot, extRecvOut, extWarpHead] at h2')
              · have hk := congrFun h2'.2 [none]; simp [extRedAdvancePeer] at hk
                split_ifs at hk <;> simp at hk <;> (have : _ = _ := hk.1; simp [extRedPhaseBefore0] at hBef; omega)
              · have hk := congrFun h2'.2 []; simp at hk; simp [extRedPhaseBefore0] at hBef; omega
              · have hk := congrFun h2'.2 [none]
                split_ifs at hk <;> simp [extRedAdvancePeer] at hk
                · simp [extRedPhaseBefore0] at hBef; omega
                · split_ifs at hk <;> simp at hk
                · split_ifs at hk <;> simp at hk
                · split_ifs at hk <;> simp at hk <;> (simp [extRedPhaseBefore0] at hBef; omega)
              · have hk := congrFun h2'.2 [none]
                split_ifs at hk <;> simp at hk <;> (simp [extRedPhaseBefore0] at hBef; omega)
              · have hk := congrFun h2'.2 [none]
                simp [extRedPhaseBefore0] at hBef
                have hLtNext : ∀ x, x + E.numRedWarps ≤ t0.val → x + E.numRedWarps < E.chTokenEnd c0 := fun _ hx => by omega
                split_ifs at hk <;> simp [hLtNext _ hBef.2] at hk <;> omega
              · have hk := congrFun h2'.2 [none]
                simp [extRedPhaseBefore0] at hBef
                have hLtNext : ∀ x, x + E.numRedWarps ≤ t0.val → x + E.numRedWarps < E.chTokenEnd c0 := fun _ hx => by omega
                split_ifs at hk <;> simp [hLtNext _ hBef.2] at hk
          cases phR with
          | loadSH _ _ _ _ | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ _ => exact hLtOr
          | storeOut _ _ _ _ => exact Nat.le_of_lt hLtOr
          | storeWH _ _ _ => simp only [redNotReleasedTok]; split_ifs <;> omega
          | retireWH _ => exact False.elim hLtOr
        have hLe := hHeadLe d0 t0 hLo0 hHi0 hMod0 hRt0 hNotRel
        omega
  -- Inductively prove `InvR ∧ InvS` along `hRun`
  have hInit : InvR ((ExtLW E hr cp).initial σ₀) ∧ InvS ((ExtLW E hr cp).initial σ₀) := by
    constructor
    · right
      have hDiv : (2 * c0.val + 1) / 2 < E.numChannels := by rw [two_mul_add_one_div_two]; exact c0.isLt
      have hFin : (⟨(2 * c0.val + 1) / 2, hDiv⟩ : Fin E.numChannels) = c0 := fin_two_mul_add_one_div_two c0
      have hModLe : w0.val ≤ t0.val - E.chTokenStart c0 := Nat.mod_le _ _
      have hLtEnd : E.chTokenStart c0 + w0.val < E.chTokenEnd c0 := by omega
      refine ⟨.loadSH (E.chTokenStart c0 + w0.val) 0 (fun _ => 0) (fun _ => 0), Or.inl ?_, ?_⟩
      · simp only [Launch.initial, ExtLW, extendedCombineS4LaunchWith, extendedCombineStart,
          extRedAgent, extRecvCta, Nat.mul_add_mod_self_left, show (1 : Nat) % 2 = 0 ↔ False from by decide,
          ↓reduceIte, hDiv, ↓reduceDIte, s0.isLt, w0.isLt, and_self, hFin, hLtEnd, Option.map_some]
      · dsimp only [extRedPhaseBefore0]; omega
    · right
      refine ⟨.waitRoom 0, Or.inl ?_, by simp [extSenderPhaseBeforeCap0]⟩
      simp [Launch.initial, ExtLW, extendedCombineS4LaunchWith, extendedCombineStart,
        extSenderAgent, extSendCta, c0.isLt, s0.isLt, d0.isLt]
  have hBoth : ∀ {u w : Config ExtCombinePC} {sc : Schedule},
      ExtExecInv E back hr cp σ₀ u → (InvR u ∧ InvS u) → Run (ExtLW E hr cp) u sc w → (InvR w ∧ InvS w) := by
    intro u w sc hInv hIS hR
    induction hR with
    | nil => exact hIS
    | @cons u v _ _ _ hst _ ih =>
      apply ih (extExecInv_step hRL hInv hst)
      have liftR : ∀ {m : DistState} {p : List Outstanding} {pc' : Agent → Option (Cursor ExtCombinePC)} {occ : Occurrence}, HasRedLoad u →
          HasRedLoad { mem := m, history := u.history ++ [occ], pending := p, pc := pc' } := by
        rintro m p pc' occ ⟨i, xi, hi, hp, ha⟩
        have hlt := (List.getElem?_eq_some_iff.mp hi).1
        exact ⟨i, xi, by rw [List.getElem?_append_left hlt]; exact hi, hp, ha⟩
      have liftS : ∀ {m : DistState} {p : List Outstanding} {pc' : Agent → Option (Cursor ExtCombinePC)} {occ : Occurrence}, HasPair u →
          HasPair { mem := m, history := u.history ++ [occ], pending := p, pc := pc' } := by
        rintro m p pc' occ ⟨i, j, xi, xj, hij, hi, hj, hpi, hai, hpj, haj⟩
        have hli := (List.getElem?_eq_some_iff.mp hi).1
        have hlj := (List.getElem?_eq_some_iff.mp hj).1
        exact ⟨i, j, xi, xj, hij, by rw [List.getElem?_append_left hli]; exact hi,
          by rw [List.getElem?_append_left hlj]; exact hj, hpi, hai, hpj, haj⟩
      cases hst with
      | @deliver pre post o _ _ hEq => rw [hInv.pending_nil] at hEq; cases pre <;> cases hEq
      | @segment a pc seg mem atPC =>
        constructor
        · rcases hIS.1 with hL | ⟨ph, hpc, hBef⟩
          · exact Or.inl (liftR hL)
          · by_cases hEq : a = extRedAgent c0.val s0.val w0.val
            · subst hEq
              have hDiv : (2 * c0.val + 1) / 2 < E.numChannels := by rw [two_mul_add_one_div_two]; exact c0.isLt
              have hFin : (⟨(2 * c0.val + 1) / 2, hDiv⟩ : Fin E.numChannels) = c0 := fin_two_mul_add_one_div_two c0
              rcases hpc with h1 | ⟨h2, hG⟩
              · rw [atPC] at h1; simp only [Option.some.injEq, Cursor.ready.injEq] at h1; subst h1
                have hNextEq : ((ExtLW E hr cp).program (extRedAgent c0.val s0.val w0.val)).next (.red ph) u.mem =
                    extRedNext E cp c0 s0 w0 ph := by
                  simp only [ExtLW, extendedCombineS4LaunchWith, extendedCombineProgram, extRedAgent,
                    extRecvCta, Nat.mul_add_mod_self_left, ↓reduceDIte, hDiv, hFin, s0.isLt, w0.isLt]
                -- Extract `redWaitingGuard` from `hInv.red`!
                rcases hInv.red c0 s0 w0 with ⟨oR, hpcR, _, _, hBodyR⟩
                have hoR : oR = some ph := by
                  cases oR with
                  | none => rw [atPC] at hpcR; cases hpcR
                  | some ph' =>
                    rcases hpcR with h1' | ⟨h2', hG'⟩
                    · rw [atPC] at h1'; simp only [Option.some.injEq, Cursor.ready.injEq, ExtCombinePC.red.injEq] at h1'; rw [h1']
                    · rw [atPC] at h2'; cases ph' with
                      | loadSH _ _ _ _ => simp [redWaitingGuard] at hG'; simp [extRedNext, hG'.1, hG'.2, Next.cursor] at h2'
                      | retireWH _ => simp [redWaitingGuard] at hG'; simp [extRedNext, hG', Next.cursor] at h2'
                      | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ _ | storeOut _ _ _ _ | storeWH _ _ _ => simp [extRedNext, Next.cursor] at h2'
                subst hoR
                have hG : redWaitingGuard E c0 ph := by
                  cases ph with
                  | loadSH _ _ _ _ => exact ⟨hBodyR.2.2.2.1, hBodyR.2.2.1⟩
                  | retireWH _ => exact False.elim hBef
                  | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ _ | storeOut _ _ _ _ | storeWH _ _ _ => trivial
                exact Or.inr ⟨ph, Or.inr ⟨by simp [Function.update_self, hNextEq], hG⟩, hBef⟩
              · rw [atPC] at h2; cases ph with
                | loadSH _ _ _ _ => simp [redWaitingGuard] at hG; simp [extRedNext, hG.1, hG.2, Next.cursor] at h2
                | retireWH _ => exact False.elim hBef
                | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ _ | storeOut _ _ _ _ | storeWH _ _ _ => simp [extRedNext, Next.cursor] at h2
            · exact Or.inr ⟨ph, by simpa [Function.update_of_ne (Ne.symm hEq)] using hpc, hBef⟩
        · rcases hIS.2 with hP | ⟨ph, hpc, hBef⟩
          · exact Or.inl (liftS hP)
          · by_cases hEq : a = extSenderAgent c0.val s0.val d0.val
            · subst hEq
              rcases hpc with h1 | ⟨h2, hG⟩
              · rw [atPC] at h1; simp only [Option.some.injEq, Cursor.ready.injEq] at h1; subst h1
                have hNextEq : ((ExtLW E hr cp).program (extSenderAgent c0.val s0.val d0.val)).next (.sender ph) u.mem =
                    extSenderNext E c0 s0 d0 ph := by
                  have hDiv : 2 * c0.val / 2 < E.numChannels := by rw [Nat.mul_div_cancel_left _ (by decide : 0 < 2)]; exact c0.isLt
                  have hFin : (⟨2 * c0.val / 2, hDiv⟩ : Fin E.numChannels) = c0 := Fin.ext (Nat.mul_div_cancel_left _ (by decide : 0 < 2))
                  simp [ExtLW, extendedCombineS4LaunchWith, extendedCombineProgram, extSenderAgent, extSendCta,
                    Nat.mul_mod_right, hDiv, hFin, s0.isLt, d0.isLt]
                have hG : senderWaitingGuard E c0 s0 d0 ph := by
                  cases ph with
                  | waitRoom b => simp [extSenderPhaseBeforeCap0] at hBef; simp [senderWaitingGuard]; omega
                  | loadSrc _ _ _ | storeSlot _ _ _ _ | pubTail _ => trivial
                exact Or.inr ⟨ph, Or.inr ⟨by simp [Function.update_self, hNextEq], hG⟩, hBef⟩
              · rw [atPC] at h2; cases ph with
                | waitRoom _ => simp [senderWaitingGuard] at hG; simp [extSenderNext, hG, Next.cursor] at h2
                | loadSrc _ _ _ | storeSlot _ _ _ _ | pubTail _ => simp [extSenderNext, Next.cursor] at h2
            · exact Or.inr ⟨ph, by simpa [Function.update_of_ne (Ne.symm hEq)] using hpc, hBef⟩
      | @fire a h t k final values atPC _ events =>
        have htNil : t = [] := by
          by_cases hs : (extendedCombineStart E a).isSome
          · rcases ext_start_isSome_cases E hs with ⟨c, s, d, rfl⟩ | ⟨c, s, d, rfl⟩ | ⟨c, s, w1, rfl⟩
            · rcases hInv.sender c s d with ⟨oS, hpcS, _, _⟩
              cases oS with
              | none => rw [hpcS] at atPC; cases atPC
              | some phS =>
                rcases hpcS with hRd | ⟨hW, hG⟩
                · rw [hRd] at atPC; cases atPC
                · rw [atPC] at hW; cases phS with
                  | waitRoom _ => simp [senderWaitingGuard] at hG; simp [extSenderNext, hG, Next.cursor] at hW; exact hW.2.1
                  | loadSrc _ _ _ | storeSlot _ _ _ _ | pubTail _ => simp [extSenderNext, Next.cursor] at hW; exact hW.2.1
            · rcases hInv.coord c s d with ⟨oC, hpcC, _⟩
              cases oC with
              | none => rw [hpcC] at atPC; cases atPC
              | some phC =>
                rcases hpcC with hRd | ⟨hW, hG⟩
                · rw [hRd] at atPC; cases atPC
                · rw [atPC] at hW; cases phC with
                  | waitTail _ => simp [coordWaitingGuard] at hG; simp [extCoordNext, hG, Next.cursor] at hW; exact hW.2.1
                  | pubShared _ | waitWarpHead _ _ | pubHead _ => simp [extCoordNext, Next.cursor] at hW; exact hW.2.1
            · rcases hInv.red c s w1 with ⟨oR, hpcR, _, _, _⟩
              cases oR with
              | none => rw [hpcR] at atPC; cases atPC
              | some phR =>
                rcases hpcR with hRd | ⟨hW, hG⟩
                · rw [hRd] at atPC; cases atPC
                · rw [atPC] at hW; cases phR with
                  | loadSH _ _ _ _ => simp [redWaitingGuard] at hG; simp [extRedNext, hG.1, hG.2, Next.cursor] at hW; exact hW.2.1
                  | retireWH _ => simp [redWaitingGuard] at hG; simp [extRedNext, hG, Next.cursor] at hW; exact hW.2.1
                  | waitST _ _ _ _ _ | loadSlot _ _ _ _ _ _ | storeOut _ _ _ _ | storeWH _ _ _ => simp [extRedNext, Next.cursor] at hW; exact hW.2.1
          · have hnone : extendedCombineStart E a = none := by cases h0 : extendedCombineStart E a <;> simp_all
            rw [hInv.other_none a hnone] at atPC; cases atPC
        subst htNil
        obtain ⟨mem', pend', v0, f1, rfl, rfl⟩ := fireGroup_singleton_inv events
        constructor
        · -- Preserve `InvR`
          rcases hIS.1 with hL | ⟨ph, hpc, hBef⟩
          · exact Or.inl (liftR hL)
          · by_cases hEq : a = extRedAgent c0.val s0.val w0.val
            · subst hEq
              rcases hInv.red c0 s0 w0 with ⟨oR, hpcR, _, _, hBodyR⟩
              cases oR with
              | none => rw [hpcR] at atPC; cases atPC
              | some phR =>
                rcases hpcR with hRd | ⟨hW, hGR⟩
                · rw [hRd] at atPC; cases atPC
                · rw [atPC] at hW
                  -- Since `hpc` also holds at `atPC`, `phR` satisfies `extRedPhaseBefore0` as well (or wait: we only need `phR`'s `t ≤ t0`!)
                  have hBefR : extRedPhaseBefore0 E.numRedWarps t0.val d0.val phR := by
                    rcases hpc with h1 | ⟨h2, hG⟩
                    · rw [atPC] at h1; cases h1
                    · rw [atPC] at h2; rw [hW] at h2
                      cases ph <;> cases phR
                      all_goals
                        try exact False.elim hBef
                        try (simp [redWaitingGuard] at hG; simp [extRedNext, hG.1, hG.2, Next.cursor] at h2)
                        try (simp [redWaitingGuard] at hGR; simp [extRedNext, hGR.1, hGR.2, Next.cursor] at h2)
                        try (simp [redWaitingGuard] at hGR; simp [extRedNext, hGR, Next.cursor] at h2)
                        try (simp [extRedNext, Next.cursor, extSendHeadAddr, extSharedTail, extChannelSlot, extRecvOut, extWarpHead] at h2)
                      · have hk := congrFun h2.2 [none]; simp [extRedAdvancePeer] at hk
                        split_ifs at hk <;> simp at hk <;> (simp [extRedPhaseBefore0] at hBef ⊢; omega)
                      · have hk := congrFun h2.2 []; simp at hk; simp [extRedPhaseBefore0] at hBef ⊢; omega
                      · have hk := congrFun h2.2 [none]
                        split_ifs at hk <;> simp [extRedAdvancePeer] at hk
                        · simp [extRedPhaseBefore0] at hBef ⊢; omega
                        · split_ifs at hk <;> simp at hk
                        · split_ifs at hk <;> simp at hk
                        · split_ifs at hk <;> simp at hk <;> (simp [extRedPhaseBefore0] at hBef ⊢; omega)
                      · have hk := congrFun h2.2 [none]; split_ifs at hk <;> simp at hk <;> (simp [extRedPhaseBefore0] at hBef ⊢; omega)
                      · have hk := congrFun h2.2 [none]
                        simp [extRedPhaseBefore0] at hBef ⊢
                        have hLtNext : ∀ x, x + E.numRedWarps ≤ t0.val → x + E.numRedWarps < E.chTokenEnd c0 := fun _ hx => by omega
                        split_ifs at hk <;> simp [hLtNext _ hBef.2] at hk <;> omega
                      · have hk := congrFun h2.2 [none]
                        simp [extRedPhaseBefore0] at hBef
                        have hLtNext : ∀ x, x + E.numRedWarps ≤ t0.val → x + E.numRedWarps < E.chTokenEnd c0 := fun _ hx => by omega
                        split_ifs at hk <;> simp [hLtNext _ hBef.2] at hk
                  cases phR with
                  | loadSH t1 d1 acc1 sh1 =>
                    simp only [redWaitingGuard] at hGR
                    simp only [extRedNext, hGR.1, hGR.2, and_self, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                    obtain ⟨rfl, _, rfl⟩ := hW
                    cases f1 with
                    | load _ _ _ =>
                      have hCell := hInv.mem_sh c0 s0 ⟨t1, Nat.lt_of_lt_of_le hGR.1 (E.chTokenEnd_le_T c0)⟩ ⟨d1, hGR.2⟩ hBodyR.1 hGR.1
                      have hRead : readIntCellOpt (some (u.mem.cell (extSendHeadAddr E.n s0.val t1 d1))) =
                          E.chSendHead c0 s0 ⟨t1, Nat.lt_of_lt_of_le hGR.1 (E.chTokenEnd_le_T c0)⟩ ⟨d1, hGR.2⟩ := by
                        rw [hCell]; rfl
                      let eRead := readIntCellOpt (some (u.mem.cell (extSendHeadAddr E.n s0.val t1 d1)))
                      let shNext := Function.update sh1 d1 eRead
                      right
                      by_cases hNN : 0 ≤ eRead
                      · refine ⟨.waitST t1 d1 acc1 shNext eRead, Or.inl (by simp [Function.update_self, hNN, eRead, shNext]), hBefR⟩
                      · -- Must NOT be `(t0, d0)` since `d0 ∈ E.R.dest s0 t0` implies `0 ≤ chSendHead c0 s0 t0 d0`!
                        have hNeT0D0 : ¬ (t1 = t0.val ∧ d1 = d0.val) := by
                          rintro ⟨rfl, rfl⟩
                          have : (⟨t0.val, _⟩ : Fin E.T) = t0 := Fin.ext rfl
                          have : (⟨d0.val, _⟩ : Fin E.n) = d0 := Fin.ext rfl
                          have hNonneg := (E.chSendHead_nonneg c0 s0 t0 d0).mpr hRt0
                          dsimp only [eRead] at hNN
                          rw [hRead] at hNN; exact hNN (by simpa using hNonneg)
                        by_cases hdNext : d1 + 1 < E.n
                        · refine ⟨.loadSH t1 (d1 + 1) acc1 shNext, Or.inl (by simp [Function.update_self, hNN, extRedAdvancePeer, hdNext, eRead, shNext]), ?_⟩
                          simp [extRedPhaseBefore0] at hBefR ⊢; omega
                        · refine ⟨.storeOut t1 0 acc1 shNext, Or.inl (by simp [Function.update_self, hNN, extRedAdvancePeer, hdNext, eRead, shNext]), ?_⟩
                          simp [extRedPhaseBefore0] at hBefR ⊢; have := d0.isLt; omega
                  | waitST t1 d1 acc1 sh1 e1 =>
                    simp only [extRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                    obtain ⟨rfl, _, rfl⟩ := hW
                    right; refine ⟨.loadSlot t1 d1 0 acc1 sh1 e1, Or.inl (by simp [Function.update_self]), ?_⟩
                    simp [extRedPhaseBefore0] at hBefR ⊢; omega
                  | loadSlot t1 d1 h1 acc1 sh1 e1 =>
                    simp only [extRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                    obtain ⟨rfl, _, rfl⟩ := hW
                    cases f1 with
                    | load _ _ _ =>
                      by_cases hHit : t1 = t0.val ∧ d1 = d0.val ∧ h1 = 0
                      · obtain ⟨rfl, rfl, rfl⟩ := hHit
                        left
                        have heEq : e1 = E.chSendHead c0 s0 t0 d0 := by
                          have := hBodyR.2.2.2.2.2.1; simpa using this
                        have heNat : e1.toNat = 0 := by
                          rw [heEq, E.chSendHead_toNat c0 s0 t0 d0 hRt0, hPos0]
                        let occ : Occurrence := .issued (extRedAgent c0.val s0.val w0.val)
                          ⟨extRedAgent c0.val s0.val w0.val,
                            .access .load (extChannelSlot E.cap E.hidden c0.val s0.val d0.val (e1.toNat % E.cap) 0) .plain, .noValue⟩
                        refine ⟨u.history.length, occ, by simp [occ], rfl, ?_⟩
                        simp [occ, Occurrence.access, Event.accesses, p0, heNat]
                      · right
                        let accNext := Function.update acc1 h1 (acc1 h1 + readRealCellOpt (some (u.mem.cell (extChannelSlot E.cap E.hidden c0.val s0.val d1 (e1.toNat % E.cap) h1))))
                        by_cases hhNext : h1 + 1 < E.hidden
                        · refine ⟨.loadSlot t1 d1 (h1 + 1) accNext sh1 e1, Or.inl (by simp [Function.update_self, hhNext, accNext]), ?_⟩
                          simp [extRedPhaseBefore0] at hBefR ⊢; omega
                        · by_cases hdNext : d1 + 1 < E.n
                          · refine ⟨.loadSH t1 (d1 + 1) accNext sh1, Or.inl (by simp [Function.update_self, hhNext, extRedAdvancePeer, hdNext, accNext]), ?_⟩
                            simp [extRedPhaseBefore0] at hBefR ⊢; omega
                          · refine ⟨.storeOut t1 0 accNext sh1, Or.inl (by simp [Function.update_self, hhNext, extRedAdvancePeer, hdNext, accNext]), ?_⟩
                            simp [extRedPhaseBefore0] at hBefR ⊢; have := d0.isLt; omega
                  | storeOut t1 h1 acc1 sh1 =>
                    simp only [extRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                    obtain ⟨rfl, _, rfl⟩ := hW
                    right
                    by_cases hhNext : h1 + 1 < E.hidden
                    · exact ⟨.storeOut t1 (h1 + 1) acc1 sh1, Or.inl (by simp [Function.update_self, hhNext]), hBefR⟩
                    · refine ⟨.storeWH t1 0 sh1, Or.inl (by simp [Function.update_self, hhNext]), hBefR, ?_⟩
                      have hSameMod : (t1 - E.chTokenStart c0) % E.numRedWarps = (t0.val - E.chTokenStart c0) % E.numRedWarps :=
                        hBodyR.2.1.trans hMod0.symm
                      simp [extRedPhaseBefore0] at hBefR
                      have h1 := Nat.div_add_mod (t1 - E.chTokenStart c0) E.numRedWarps
                      have h2 := Nat.div_add_mod (t0.val - E.chTokenStart c0) E.numRedWarps
                      have hq : (t1 - E.chTokenStart c0) / E.numRedWarps < (t0.val - E.chTokenStart c0) / E.numRedWarps := by
                        by_contra hge; have := Nat.mul_le_mul_left E.numRedWarps (by omega : (t0.val - E.chTokenStart c0) / E.numRedWarps ≤ (t1 - E.chTokenStart c0) / E.numRedWarps); omega
                      have := Nat.mul_le_mul_left E.numRedWarps (by omega : (t1 - E.chTokenStart c0) / E.numRedWarps + 1 ≤ (t0.val - E.chTokenStart c0) / E.numRedWarps)
                      rw [Nat.mul_add, Nat.mul_one] at this; omega
                  | storeWH t1 d1 sh1 =>
                    simp only [extRedNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                    obtain ⟨rfl, _, rfl⟩ := hW
                    right
                    by_cases hdNext : d1 + 1 < E.n
                    · exact ⟨.storeWH t1 (d1 + 1) sh1, Or.inl (by simp [Function.update_self, hdNext]), hBefR⟩
                    · have hSameMod : (t1 - E.chTokenStart c0) % E.numRedWarps = (t0.val - E.chTokenStart c0) % E.numRedWarps :=
                        hBodyR.2.1.trans hMod0.symm
                      have hStepLe : t1 + E.numRedWarps ≤ t0.val := by
                        simp [extRedPhaseBefore0] at hBefR
                        have h1 := Nat.div_add_mod (t1 - E.chTokenStart c0) E.numRedWarps
                        have h2 := Nat.div_add_mod (t0.val - E.chTokenStart c0) E.numRedWarps
                        have hq : (t1 - E.chTokenStart c0) / E.numRedWarps < (t0.val - E.chTokenStart c0) / E.numRedWarps := by
                          by_contra hge; have := Nat.mul_le_mul_left E.numRedWarps (by omega : (t0.val - E.chTokenStart c0) / E.numRedWarps ≤ (t1 - E.chTokenStart c0) / E.numRedWarps); omega
                        have := Nat.mul_le_mul_left E.numRedWarps (by omega : (t1 - E.chTokenStart c0) / E.numRedWarps + 1 ≤ (t0.val - E.chTokenStart c0) / E.numRedWarps)
                        rw [Nat.mul_add, Nat.mul_one] at this; omega
                      have hNextLt : t1 + E.numRedWarps < E.chTokenEnd c0 := by omega
                      refine ⟨.loadSH (t1 + E.numRedWarps) 0 (fun _ => 0) (fun _ => 0),
                        Or.inl (by simp [Function.update_self, hdNext, hNextLt]), ?_⟩
                      dsimp only [extRedPhaseBefore0]; omega
                  | retireWH _ => exact False.elim hBefR
            · exact Or.inr ⟨ph, by simpa [Function.update_of_ne (Ne.symm hEq)] using hpc, hBef⟩
        · -- Preserve `InvS`
          rcases hIS.2 with hP | ⟨ph, hpc, hBef⟩
          · exact Or.inl (liftS hP)
          · by_cases hEq : a = extSenderAgent c0.val s0.val d0.val
            · subst hEq
              rcases hInv.sender c0 s0 d0 with ⟨oS, hpcS, _, hBodyS⟩
              cases oS with
              | none => rw [hpcS] at atPC; cases atPC
              | some phS =>
                rcases hpcS with hRd | ⟨hW, hGS⟩
                · rw [hRd] at atPC; cases atPC
                · rw [atPC] at hW
                  have hBefS : extSenderPhaseBeforeCap0 E phS := by
                    rcases hpc with h1 | ⟨h2, hG⟩
                    · rw [atPC] at h1; cases h1
                    · rw [atPC] at h2; rw [hW] at h2
                      cases ph <;> cases phS
                      all_goals
                        try (simp [senderWaitingGuard] at hG; simp [extSenderNext, hG, Next.cursor] at h2)
                        try (simp [senderWaitingGuard] at hGS; simp [extSenderNext, hGS, Next.cursor] at h2)
                        try (simp [extSenderNext, Next.cursor, extChannelHead, extXAddr, extChannelSlot, extChannelTail] at h2)
                      · have hk := congrFun h2.2 []
                        simp only [ExtCombinePC.sender.injEq, ExtSenderPhase.loadSrc.injEq] at hk
                        simp [extSenderPhaseBeforeCap0] at hBef ⊢; rw [hk.1]; exact hBef
                      · have hk := congrFun h2.2 [none]; simp at hk; simp [extSenderPhaseBeforeCap0] at hBef ⊢; omega
                      · have hk := congrFun h2.2 [none]
                        rcases hBodyS with ⟨_, hLtEndS, hhS, _⟩
                        simp only [extSenderPhaseBeforeCap0] at hBef ⊢
                        split_ifs at hk <;> simp at hk <;>
                          first
                          | (obtain ⟨rfl, rfl, rfl⟩ := hk; exact hBef)
                          | (obtain ⟨rfl, rfl⟩ := hk; omega)
                          | (subst hk; omega)
                      · have hk := congrFun h2.2 [none]
                        simp only [ExtCombinePC.sender.injEq, ExtSenderPhase.waitRoom.injEq, Nat.add_right_cancel_iff] at hk
                        simp [extSenderPhaseBeforeCap0] at hBef ⊢; rw [hk]; exact hBef
                  cases phS with
                  | waitRoom b =>
                    simp only [senderWaitingGuard] at hGS
                    simp only [extSenderNext, hGS, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                    obtain ⟨rfl, _, rfl⟩ := hW
                    right; refine ⟨.loadSrc b (b * E.chunk) 0, Or.inl (by simp [Function.update_self]), ?_⟩
                    simp [extSenderPhaseBeforeCap0] at hBefS ⊢; omega
                  | loadSrc b k1 h1 =>
                    simp only [extSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                    obtain ⟨rfl, _, rfl⟩ := hW
                    right; refine ⟨.storeSlot b k1 h1 (readRealCellOpt ([v0].head?.join)), Or.inl (by simp [Function.update_self]), hBefS⟩
                  | storeSlot b k1 h1 val1 =>
                    simp only [extSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                    obtain ⟨rfl, _, rfl⟩ := hW
                    cases f1 with
                    | store _ _ _ _ =>
                      by_cases hHit : k1 = E.cap ∧ h1 = 0
                      · obtain ⟨rfl, rfl⟩ := hHit
                        left
                        have hEndGtCap : E.cap < E.chChunkEnd c0 s0 d0 b := hBodyS.2.1
                        have hHeadLeCap := hBodyS.2.2.2.2.1
                        have hHeadPos : 0 < readNatCell (u.mem.cell (extChannelHead c0.val s0.val d0.val)) := by omega
                        obtain ⟨i, xi, hi, hpi, hai⟩ := hInvR_of_headPos u hInv hIS.1 hHeadPos
                        have hli := (List.getElem?_eq_some_iff.mp hi).1
                        let occ : Occurrence := .issued (extSenderAgent c0.val s0.val d0.val)
                          ⟨extSenderAgent c0.val s0.val d0.val,
                            .access .store (extChannelSlot E.cap E.hidden c0.val s0.val d0.val (E.cap % E.cap) 0) .plain,
                            .store (MemCell.real val1)⟩
                        refine ⟨i, u.history.length, xi, occ, hli, by rw [List.getElem?_append_left hli]; exact hi, by simp [occ],
                          hpi, hai, rfl, ?_⟩
                        simp [occ, Occurrence.access, Event.accesses, p0, Nat.mod_self]
                      · right
                        by_cases hhNext : h1 + 1 < E.hidden
                        · refine ⟨.loadSrc b k1 (h1 + 1), Or.inl (by simp [Function.update_self, hhNext]), ?_⟩
                          simp [extSenderPhaseBeforeCap0] at hBefS ⊢; omega
                        · by_cases hkNext : k1 + 1 < E.chChunkEnd c0 s0 d0 b
                          · refine ⟨.loadSrc b (k1 + 1) 0, Or.inl (by simp [Function.update_self, hhNext, hkNext]), ?_⟩
                            simp [extSenderPhaseBeforeCap0] at hBefS ⊢; omega
                          · refine ⟨.pubTail b, Or.inl (by simp [Function.update_self, hhNext, hkNext]), ?_⟩
                            simp [extSenderPhaseBeforeCap0] at hBefS ⊢
                            have hEndEq : E.chChunkEnd c0 s0 d0 b = min ((b + 1) * E.chunk) (E.chCount c0 s0 d0) := rfl
                            omega
                  | pubTail b =>
                    simp only [extSenderNext, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hW
                    obtain ⟨rfl, _, rfl⟩ := hW
                    right; exact ⟨.waitRoom (b + 1), Or.inl (by simp [Function.update_self]), hBefS⟩
            · exact Or.inr ⟨ph, by simpa [Function.update_of_ne (Ne.symm hEq)] using hpc, hBef⟩
  have hFin := (hBoth (extExecInv_initial E back hr cp σ₀ hAN hST) hInit hRun).2
  rcases hFin with hPair | ⟨ph, hpc, _⟩
  · exact hPair
  · exfalso; rcases hpc with h1 | ⟨h2, hG⟩
    · rw [hComp.1 _] at h1; cases h1
    · rw [hComp.1 _] at h2; cases ph with
      | waitRoom _ => simp [senderWaitingGuard] at hG; simp [extSenderNext, hG, Next.cursor] at h2
      | loadSrc _ _ _ | storeSlot _ _ _ _ | pubTail _ => simp [extSenderNext, Next.cursor] at h2

/-- **Parametric single-change G2(a) negative control (`headStoreRelaxed := true`):**
Changing ONLY `channel_head_idx` store from `.atomic .sys .release` to `.atomic .sys .relaxed`
(`hr = true`, `cp = false`, `symmOn = true`) breaks `DRF` for every `ExtendedCombineParams`
having any channel `(c0, s0, d0)` with ring wraparound reuse (`E.cap < E.chCount c0 s0 d0`). -/
theorem extendedCombineS4_relaxedHead_not_drf (E : ExtendedCombineParams)
    (back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)) (σ₀ : DistState)
    (hAN : ExtAfterNotifyS4 E σ₀) (hRL : ExtRowLayoutS4 E back σ₀) (hST : ExtStartS4 E σ₀)
    (c0 : Fin E.numChannels) (s0 d0 : Fin E.n) (hreuse : E.cap < E.chCount c0 s0 d0) :
    ¬ DRF (extendedCombineS4LaunchWith E true false true) σ₀ := by
  intro hdrf
  obtain ⟨t0, hLo0, hHi0, hRt0, hPos0⟩ := ext_exists_first_routed_token E c0 s0 d0 (by have := E.cap_pos; omega)
  let w0 : Fin E.numRedWarps := E.tokenWarp c0 t0.val
  obtain ⟨sched, f, hRun, hComp⟩ :=
    extExecInv_canCompleteFromEveryPrefix (hr := true) (cp := false) hAN hRL hST [] _ (.nil _)
  have hHC := extHistChar_run hAN hRL hST c0 s0 w0 hRun
  obtain ⟨i, j, xi, xj, hij, hix, hjy, hpi, hai, hpj, haj⟩ :=
    ext_complete_has_reuse_pair hAN hRL hST c0 s0 d0 hreuse t0 hLo0 hHi0 hRt0 hPos0 hRun hComp
  apply hdrf sched f hRun
  refine ⟨i, j, xi, xj, extChannelSlot E.cap E.hidden c0.val s0.val d0.val 0 0,
    .load, .store, .plain, .plain, hij, hix, hjy, hai, haj, Or.inr rfl, by simp [Mode.AtomicFor], ?_⟩
  intro hHB
  obtain ⟨b, hpb, hCtaB⟩ := ext_no_hb_out_of_pred (fun a => a.cta? = some (extRecvCta c0.val s0.val))
    (fun y hy eb he => (hHC y hy).1 eb he)
    (fun x hx a hpa hcta =>
      ⟨fun ea he => by
        obtain ⟨h1, h2, h3, hHr, _⟩ := (hHC x hx).2.2 a ea hpa he
        refine ⟨h1, h2, h3, fun c m m' eb hrel hpairs => ?_⟩
        rcases hHr rfl hcta c m hrel with rfl | rfl | ⟨o, rfl⟩
        · cases m' <;> simp [Mode.Pairs] at hpairs
        · cases m' <;> simp [Mode.Pairs, MemOrder.releases] at hpairs
        · cases m' with
          | plain => simp [Mode.Pairs] at hpairs
          | shmem _ => simp [Mode.Pairs] at hpairs
          | atomic sc' o' =>
            simp only [Mode.Pairs, Scope.covers] at hpairs
            have hEqCta := hpairs.2.2.1.2
            rw [h1, hcta] at hEqCta; exact hEqCta.symm,
       fun b tr st => (hHC x hx).2.1 b tr st⟩)
    hix hpi rfl hjy hHB
  rw [hpj] at hpb; cases hpb
  simp [extSenderAgent, extSendCta, extRecvCta, Agent.cta?] at hCtaB

/-- **Parametric G3 negative control (`ctaSharedPlain := true`, for any `hr : Bool`):**
Downgrading intra-CTA shared-memory sync (`shared_channel_tail_idx` / `warp_channel_head_idx`) to
`.plain` (`cp = true`, `symmOn = true`) breaks `DRF` for every `ExtendedCombineParams` having any
channel `(c0, s0, d0)` with ring wraparound reuse (`E.cap < E.chCount c0 s0 d0`). -/
theorem extendedCombineS4_ctaSharedPlain_anyHead_not_drf (hr : Bool) (E : ExtendedCombineParams)
    (back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)) (σ₀ : DistState)
    (hAN : ExtAfterNotifyS4 E σ₀) (hRL : ExtRowLayoutS4 E back σ₀) (hST : ExtStartS4 E σ₀)
    (c0 : Fin E.numChannels) (s0 d0 : Fin E.n) (hreuse : E.cap < E.chCount c0 s0 d0) :
    ¬ DRF (extendedCombineS4LaunchWith E hr true true) σ₀ := by
  intro hdrf
  obtain ⟨t0, hLo0, hHi0, hRt0, hPos0⟩ := ext_exists_first_routed_token E c0 s0 d0 (by have := E.cap_pos; omega)
  let w0 : Fin E.numRedWarps := E.tokenWarp c0 t0.val
  obtain ⟨sched, f, hRun, hComp⟩ :=
    extExecInv_canCompleteFromEveryPrefix (hr := hr) (cp := true) hAN hRL hST [] _ (.nil _)
  have hHC := extHistChar_run hAN hRL hST c0 s0 w0 hRun
  obtain ⟨i, j, xi, xj, hij, hix, hjy, hpi, hai, hpj, haj⟩ :=
    ext_complete_has_reuse_pair hAN hRL hST c0 s0 d0 hreuse t0 hLo0 hHi0 hRt0 hPos0 hRun hComp
  apply hdrf sched f hRun
  refine ⟨i, j, xi, xj, extChannelSlot E.cap E.hidden c0.val s0.val d0.val 0 0,
    .load, .store, .plain, .plain, hij, hix, hjy, hai, haj, Or.inr rfl, by simp [Mode.AtomicFor], ?_⟩
  intro hHB
  obtain ⟨b, hpb, hEqB⟩ := ext_no_hb_out_of_pred (fun a => a = extRedAgent c0.val s0.val w0.val)
    (fun y hy eb he => (hHC y hy).1 eb he)
    (fun x hx a hpa hEqA =>
      ⟨fun ea he => by
        obtain ⟨h1, h2, h3, _, hCp⟩ := (hHC x hx).2.2 a ea hpa he
        refine ⟨h1, h2, h3, fun c m m' eb hrel hpairs => ?_⟩
        rw [hCp rfl hEqA c m hrel] at hpairs
        cases m' <;> simp [Mode.Pairs] at hpairs,
       fun b tr st => (hHC x hx).2.1 b tr st⟩)
    hix hpi rfl hjy hHB
  rw [hpj] at hpb; cases hpb
  exact extSenderAgent_ne_red _ _ _ _ _ _ hEqB

/-- Single-change G3 negative control (`headStoreRelaxed := false`, `ctaSharedPlain := true`). -/
theorem extendedCombineS4_ctaSharedPlain_not_drf (E : ExtendedCombineParams)
    (back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)) (σ₀ : DistState)
    (hAN : ExtAfterNotifyS4 E σ₀) (hRL : ExtRowLayoutS4 E back σ₀) (hST : ExtStartS4 E σ₀)
    (c0 : Fin E.numChannels) (s0 d0 : Fin E.n) (hreuse : E.cap < E.chCount c0 s0 d0) :
    ¬ DRF (extendedCombineS4LaunchWith E false true true) σ₀ :=
  extendedCombineS4_ctaSharedPlain_anyHead_not_drf false E back σ₀ hAN hRL hST c0 s0 d0 hreuse

/-- Two-flag negative control (`headStoreRelaxed := true`, `ctaSharedPlain := true`). -/
theorem extendedCombineS4_twoFlag_not_drf (E : ExtendedCombineParams)
    (back : Fin E.n → RankTensor E.n (Fin E.T × Fin E.hidden)) (σ₀ : DistState)
    (hAN : ExtAfterNotifyS4 E σ₀) (hRL : ExtRowLayoutS4 E back σ₀) (hST : ExtStartS4 E σ₀)
    (c0 : Fin E.numChannels) (s0 d0 : Fin E.n) (hreuse : E.cap < E.chCount c0 s0 d0) :
    ¬ DRF (extendedCombineS4LaunchWith E true true true) σ₀ :=
  extendedCombineS4_ctaSharedPlain_anyHead_not_drf true E back σ₀ hAN hRL hST c0 s0 d0 hreuse

/-! ## Section 9: Concrete Non-Vacuous Multi-Channel/Multi-Hidden/Chunked/Multi-Warp Witness & Audits -/

/-- All-to-all routing for the concrete extended K28 witness (`n = 2`, `T = 8`). -/
def extAllToAllRouting (n T : Nat) : MoERouting n T where
  dest _ _ := Finset.univ
  weight _ _ _ := 1

/-- **Concrete witness (quantified over `back`) exercising all four relaxed K28 parameters
simultaneously:** `n = 2` ranks, `T = 8` tokens, `numChannels = 2` (4 tokens/channel),
`hidden = 2`, `chunk = 2`, `numRedWarps = 2`, `cap = 3` (tight `hCap` equality
`chunk + (numRedWarps - 1) = 2 + 1 = 3`, AND ring wraparound reuse `chCount = 4 > cap = 3` on
every channel).

Simultaneously witnesses:
1. Satisfiability of all premises (`ExtAfterNotifyS4`, `ExtRowLayoutS4`, `ExtStartS4`);
2. Positive repaired launch: `SoundLaunch ∧ DRF ∧ Safe ∧ Completes ∧ ImplementsAll`;
3. Single-change G2(a) negative control (`headStoreRelaxed := true`): `¬ DRF`;
4. Single-change G3 negative control (`ctaSharedPlain := true`): `¬ DRF`;
5. Two-flag negative control (`headStoreRelaxed := true, ctaSharedPlain := true`): `¬ DRF`;
6. Single-change symmetric-heap negative control (`symmOn := false`): `Fault ∧ ¬ Safe`. -/
theorem witness_extended_2rank_2ch_2h_2chunk_2warp_cap3
    (back : Fin 2 → RankTensor 2 (Fin 8 × Fin 2)) :
    let R := extAllToAllRouting 2 8
    ∃ (off : Fin 2 → Fin 2 → Fin 2 → Nat) (σ₀ : DistState),
      let E : ExtendedCombineParams :=
        { n := 2, T := 8, cap := 3, numChannels := 2, hidden := 2, chunk := 2, numRedWarps := 2
          hChannels := by decide, hHidden := by decide, hChunk := by decide, hRedWarps := by decide
          hCap := by decide, hSentinel := by decide, R := R, off := off }
      ExtAfterNotifyS4 E σ₀ ∧ ExtRowLayoutS4 E back σ₀ ∧ ExtStartS4 E σ₀ ∧
      SoundLaunch (extendedCombineS4Launch E) ∧
      DRF (extendedCombineS4Launch E) σ₀ ∧
      Safe (extendedCombineS4Launch E) σ₀ ∧
      Completes (extendedCombineS4Launch E) σ₀ ∧
      ImplementsAll (extendedCombineS4Launch E) σ₀ (ExtCombineS4Post E back) ∧
      ¬ DRF (extendedCombineS4LaunchWith E true false true) σ₀ ∧
      ¬ DRF (extendedCombineS4LaunchWith E false true true) σ₀ ∧
      ¬ DRF (extendedCombineS4LaunchWith E true true true) σ₀ ∧
      ((∃ sched f, Run (extendedCombineS4LaunchWith E false false false)
          ((extendedCombineS4LaunchWith E false false false).initial σ₀) sched f ∧
          Fault (extendedCombineS4LaunchWith E false false false) f) ∧
        ¬ Safe (extendedCombineS4LaunchWith E false false false) σ₀) := by
  let R := extAllToAllRouting 2 8
  obtain ⟨off, σ₀, hAN, hRL, hST⟩ :=
    extPremises_satisfiable 2 8 3 2 2 2 2
      (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) R back
  let E : ExtendedCombineParams :=
    { n := 2, T := 8, cap := 3, numChannels := 2, hidden := 2, chunk := 2, numRedWarps := 2
      hChannels := by decide, hHidden := by decide, hChunk := by decide, hRedWarps := by decide
      hCap := by decide, hSentinel := by decide, R := R, off := off }
  let c0 : Fin E.numChannels := ⟨0, Nat.zero_lt_two⟩
  let s0 : Fin E.n := ⟨0, Nat.zero_lt_two⟩
  let d0 : Fin E.n := ⟨1, Nat.one_lt_two⟩
  have hCnt4 : E.chCount c0 s0 d0 = 4 := by
    simp only [ExtendedCombineParams.chCount, ExtendedCombineParams.chPos, ExtendedCombineParams.chTokenEnd,
      ExtendedCombineParams.chTokenStart, ExtendedCombineParams.tokensPerChannel, E, c0, s0, d0]
    decide
  have hReuse : E.cap < E.chCount c0 s0 d0 := by
    rw [hCnt4]; exact Nat.lt_succ_self 3
  have hNe01 : s0 ≠ d0 := by
    intro h; have := congrArg Fin.val h; exact Nat.zero_ne_one this
  exact ⟨off, σ₀, hAN, hRL, hST,
    extendedCombineS4_soundLaunch E,
    extendedCombineS4_drf E back σ₀ hAN hRL hST,
    extendedCombineS4_safe E back σ₀ hAN hRL hST,
    extendedCombineS4_completes E back σ₀ hAN hRL hST,
    extendedCombineS4_implementsAll E back σ₀ hAN hRL hST,
    extendedCombineS4_relaxedHead_not_drf E back σ₀ hAN hRL hST c0 s0 d0 hReuse,
    extendedCombineS4_ctaSharedPlain_not_drf E back σ₀ hAN hRL hST c0 s0 d0 hReuse,
    extendedCombineS4_twoFlag_not_drf E back σ₀ hAN hRL hST c0 s0 d0 hReuse,
    extendedCombineS4_nonSymm_fault E σ₀ c0 s0 d0 hNe01 (by rw [hCnt4]; omega)⟩

/-! ### Axiom and Trust Audits -/

#axiomsClean extendedCombineS4_soundLaunchWith
#axiomsClean extendedCombineS4_soundLaunch
#axiomsClean extendedCombineS4_noFault
#axiomsClean extendedCombineS4_complete_post
#axiomsClean extPremises_satisfiable
#axiomsClean extendedCombineS4_canCompleteFromEveryPrefix
#axiomsClean extendedCombineS4_drf
#axiomsClean extendedCombineS4_safe
#axiomsClean extendedCombineS4_completes
#axiomsClean extendedCombineS4_implementsAll
#axiomsClean extendedCombineS4_specializes_fixedParams
#axiomsClean extendedCombineS4_nonSymm_fault
#axiomsClean extendedCombineS4_relaxedHead_not_drf
#axiomsClean extendedCombineS4_ctaSharedPlain_not_drf
#axiomsClean extendedCombineS4_twoFlag_not_drf
#axiomsClean witness_extended_2rank_2ch_2h_2chunk_2warp_cap3

/--
info: Trust assumptions used by extendedCombineS4_soundLaunch:
  none
-/
#guard_msgs in #print_trust_assumptions extendedCombineS4_soundLaunch

/--
info: Trust assumptions used by extPremises_satisfiable:
  none
-/
#guard_msgs in #print_trust_assumptions extPremises_satisfiable

/--
info: Trust assumptions used by extendedCombineS4_drf:
  none
-/
#guard_msgs in #print_trust_assumptions extendedCombineS4_drf

/--
info: Trust assumptions used by extendedCombineS4_safe:
  none
-/
#guard_msgs in #print_trust_assumptions extendedCombineS4_safe

/--
info: Trust assumptions used by extendedCombineS4_completes:
  none
-/
#guard_msgs in #print_trust_assumptions extendedCombineS4_completes

/--
info: Trust assumptions used by extendedCombineS4_implementsAll:
  none
-/
#guard_msgs in #print_trust_assumptions extendedCombineS4_implementsAll

/--
info: Trust assumptions used by extendedCombineS4_specializes_fixedParams:
  none
-/
#guard_msgs in #print_trust_assumptions extendedCombineS4_specializes_fixedParams

/--
info: Trust assumptions used by extendedCombineS4_nonSymm_fault:
  none
-/
#guard_msgs in #print_trust_assumptions extendedCombineS4_nonSymm_fault

/--
info: Trust assumptions used by extendedCombineS4_relaxedHead_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions extendedCombineS4_relaxedHead_not_drf

/--
info: Trust assumptions used by extendedCombineS4_ctaSharedPlain_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions extendedCombineS4_ctaSharedPlain_not_drf

/--
info: Trust assumptions used by extendedCombineS4_twoFlag_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions extendedCombineS4_twoFlag_not_drf

/--
info: Trust assumptions used by witness_extended_2rank_2ch_2h_2chunk_2warp_cap3:
  none
-/
#guard_msgs in #print_trust_assumptions witness_extended_2rank_2ch_2h_2chunk_2warp_cap3

end VeriTile.Bench.TileScaleDeepEPV1Combine.ParametricS4Extended
