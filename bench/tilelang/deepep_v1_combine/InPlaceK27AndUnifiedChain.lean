/-
Copyright (c) 2026 VeriInfra-Lab. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.tilelang.deepep_v1_combine.K24CtrlNatAndAddrTransport

/-!
# DeepEP v1 Concurrent Multi-CTA In-Place K27 & Unified-Map 6-Stage End-to-End Chains (`#2600`)

UNSIGNED. Additive hand-side composition module closing Interface Table `8059652563` §5 items
1, 2, 3, 6, and 8 (Gap 5 in-place `send_head`, ONE unified chain-wide row-major address map
`deepepUnifiedAddrMap`, K24 option (a) `ctrlNat` + `K24ExtraCleared` consumption, and
`barrier_signal` word carry-over across multi-iteration chains), without modifying any existing
Lean file or any signed/frozen table:

1. **Concurrent Multi-CTA In-Place K27 Launch (`inPlaceExtK27Launch`, `DC:39–69`):**
   - Block `bx == 0` (`.group ⟨r, [0]⟩ 0`): clears all multi-channel `extChannelHead` /
     `extChannelTail`, increments `barrier_signal[r, t]` by `+1` via atomic `.discardAddResult`
     (tracking `K24BarrierCounting` and decrementing `K24BarrierHeadroom N (k + 1) → k`), and
     synchronizes across all `numRanks` ranks with repaired `T.barrier_blocks` (`DC:39`).
   - Channel CTAs `bx = 1..numChannels` (`.group ⟨r, [c + 1]⟩ d`): execute **concurrently** with
     block `0` and with one another on disjoint channel token slices `[lo c, hi c)`, reading and
     writing `send_head` **IN PLACE** at row-major `extSendHeadAddr numRanks r t d` (`t * N + d`,
     matching `DC:51–69`).
   - Proves `SoundLaunch`, `NoFault`, `DRF`, `Safe`, `CanCompleteFromEveryPrefix`, `Completes`,
     `ImplementsAll` (`InPlaceExtK27Post`), and `inPlaceExtK27_discharges_generalCombine`.
   - Includes two single-change negative controls:
     - `neg_inPlaceExtK27_overlapChannel_not_drf`: overlapping channel 1 onto token 0 causes an
       explicit concurrent write-write data race (`¬ DRF`);
     - `neg_inPlaceExtK27_nonNatBarrier_not_completes`: non-`.nat` `barrier_signal[0, 0]` blocks
       CTA 0's `discardAdd` (`¬ Completes`).

2. **ONE Unified Chain-Wide Row-Major Address Map & Unbroken 6-Stage / 2-Iteration Chains:**
   - `deepep_unified_fresh_chain_repaired` & `_completes`:
     `k22MultiRankLaunch` → `memRoutedExtK23Launch` → `rowMajorSHDispatchLaunch` →
     `applyLocalExpertsExt` → `inPlaceExtK27Launch` → `generalCombineS4Launch`
     = exact `moeCombine` / `topkExpertEvalExt` for every schedule and every `ReduceOrder`,
     with **ONE** injective chain-wide row-major address map `deepepUnifiedAddrMap E.numRanks E.numChannels`
     across all six stages and `barrier_signal` headroom carried from `σ₀` to `f28.mem`.
   - `deepep_unified_cached_k24_ctrlNat_chain_repaired` & `_completes`:
     Iteration 1 → `resetK28GeneralSharedMem` → K24 option (a) (`K24WrapPostContract` read through
     `k24CtrlNat` + `K24ExtraClearedIntZero`, decrementing `barrier_signal` headroom `k + 1 → k`)
     → `rowMajorSHCachedDispatchLaunch` → `applyLocalExpertsExt` → `inPlaceExtK27Launch`
     (decrementing headroom `k → k - 1`) → `generalCombineS4Launch`
     = exact `moeCombine` / `topkExpertEvalExt` on any fresh second-iteration payload!

3. **Zero-Binder Concrete Witnesses (`N = 2` and `N = 3`) & Negative-Control Witnesses:**
   - `deepep_unified_twoRank_k24_ctrlNat_concrete_witness` (`N = 2`, full 2-iteration fresh +
     K24 `ctrlNat` cached chain with real concurrent runs and `barrier_signal` carry-over `0 → 1 → 2 → 3`).
   - `deepep_unified_threeRank_concrete_witness` (`N = 3`, full 6-stage unified-map fresh chain).
   - `deepep_inplace_k27_negative_controls_witness` (all 5 new negative controls: overlapping channel
     CTAs, non-`.nat` `barrier_signal`, omitted `ctrlNat`, missing `K24ExtraCleared`, exhausted
     headroom).
-/

namespace VeriTile.Bench.TileScaleDeepEPV1Combine.InPlaceK27AndUnifiedChain

open VeriTile.Dist
open VeriTile.Dist.Protocol
open VeriTile.Triton (MemCell RegionName)
open VeriTile.Bench.TileScaleDeepEPV1.Parametric (DispatchParams canonicalCellWrites recvSrcIdxAddr rankPrefixAddr recvTopkIdxAddr recvTopkWeightAddr)
open VeriTile.Bench.TileScaleDeepEPV1.ParametricLink
open VeriTile.Bench.TileScaleDeepEPV1.Layout
open VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract (AfterNotifyCachedDispatchFrame notifyBarrierCounter notifyRoster mkGarbageSendHeadState mkNotifyState agent_within_self IsChannelCtrlAddr ctrlAddr startOff endOff headAddr tailAddr ctrlAddr_ne_rankPrefixAddr ctrlAddr_ne_recvTopkIdxAddr ctrlAddr_ne_recvTopkWeightAddr)
open VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric
open VeriTile.Bench.TileScaleDeepEPV1Combine.ParametricS4
open VeriTile.Bench.TileScaleDeepEPV1Combine.ParametricS4Extended
open VeriTile.Bench.TileScaleDeepEPV1Combine.ParametricS4General
open VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEnd
open VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEndK22Extended
open VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEndMultiChannelChain
open VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEndGeneralK28
open VeriTile.Bench.TileScaleDeepEPV1Combine.MemoryRoutedK23K25
open VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEndMemoryRouted
open VeriTile.Bench.TileScaleDeepEPV1Combine.MultiRankGenK22Bridge
open VeriTile.Bench.TileScaleDeepEPV1Combine.K24CtrlNatAndAddrTransport

/-! ## Section 1: Concurrent Multi-CTA In-Place K27 (`inPlaceExtK27Launch`) -/

/-- Variant knobs for `inPlaceExtK27Launch`. -/
structure InPlaceK27Variant where
  droppedExitAcquire : Bool := Bool.false
  overlapChannel : Bool := Bool.false
  deriving DecidableEq

/-- Default repaired concurrent multi-CTA in-place K27 variant. -/
def repairedInPlaceK27Variant : InPlaceK27Variant := {}

/-- Program counter for `inPlaceExtK27Launch`:
- Block `bx == 0` (`.group ⟨r, [0]⟩ 0`): `notifyZero` → `notifyBarrierWord` → `notifyBarArrive` → `notifyBarWait` → `notifyDone`;
- Channel CTAs `bx = c + 1` (`.group ⟨r, [c + 1]⟩ d`): `scanLoad` ↔ `scanStore` → `scanDone`. -/
inductive InPlaceK27PC where
  | notifyZero (k : Nat)
  | notifyBarrierWord (t : Nat)
  | notifyBarArrive
  | notifyBarWait
  | notifyDone
  | scanLoad (rem lastHead : Nat)
  | scanStore (rem lastHead : Nat) (val : Int)
  | scanDone
  deriving DecidableEq

/-- Notify block-0 agent on rank `r` (`.group ⟨r, [0]⟩ 0`). -/
def inPlaceK27NotifyAgent (r : Nat) : Agent := .group ⟨r, [0]⟩ 0

/-- Barrier roster for `inPlaceExtK27Launch`: the `numRanks` notify agents `inPlaceK27NotifyAgent r`. -/
def inPlaceK27NotifyRoster (numRanks : Nat) : List Agent :=
  (List.range numRanks).map inPlaceK27NotifyAgent

private theorem inPlaceK27NotifyRoster_nodup (numRanks : Nat) :
    (inPlaceK27NotifyRoster numRanks).Nodup := by
  unfold inPlaceK27NotifyRoster
  exact List.nodup_range.map (fun _ _ h => by simp [inPlaceK27NotifyAgent] at h; exact h)

private theorem inPlaceK27NotifyRoster_length (numRanks : Nat) :
    (inPlaceK27NotifyRoster numRanks).length = numRanks := by
  simp [inPlaceK27NotifyRoster]

private theorem mem_inPlaceK27NotifyRoster {numRanks r : Nat} (hr : r < numRanks) :
    inPlaceK27NotifyAgent r ∈ inPlaceK27NotifyRoster numRanks := by
  simp only [inPlaceK27NotifyRoster, List.mem_map, List.mem_range]
  exact ⟨r, hr, rfl⟩

/-- Channel scan CTA agent for rank `r`, channel `c` (`bx = c + 1`), destination `d`. -/
def inPlaceK27ScanAgent (r c d : Nat) : Agent := .group ⟨r, [c + 1]⟩ d

/-- Start token index for channel `c` under variant `v` (`overlapChannel = true` shifts channel 1
back to `0` to trigger a concurrent channel write-write race). -/
def inPlaceScanLo (numChannels numTokens c : Nat) (v : InPlaceK27Variant) : Nat :=
  if v.overlapChannel && c = 1 then 0 else extChTokenStart numChannels numTokens c

/-- End token index (exclusive) for channel `c` under variant `v`. -/
def inPlaceScanHi (numChannels numTokens c : Nat) (v : InPlaceK27Variant) : Nat :=
  if v.overlapChannel && c = 1 then max 1 (extChTokenEnd numChannels numTokens c)
  else extChTokenEnd numChannels numTokens c

/-- Step function for notify CTA `bx == 0` on rank `r`. -/
def inPlaceK27NotifyNext (numRanks numChannels : Nat) (v : InPlaceK27Variant) (r : Nat) :
    InPlaceK27PC → Next InPlaceK27PC
  | .notifyZero k =>
    let total := 2 * numChannels * numRanks
    if k < total then
      let pair := k / 2
      let c := pair / numRanks
      let d := pair % numRanks
      let addr := if k % 2 = 0 then extChannelHead c r d else extChannelTail c r d
      .emitGroup ⟨inPlaceK27NotifyAgent r, .access .store addr .plain, .store (.of .nat 0)⟩ []
        (fun _ => if k + 1 < total then .notifyZero (k + 1)
                  else if 0 < numRanks then .notifyBarrierWord 0 else .notifyBarArrive)
    else if 0 < numRanks then
      .emitGroup ⟨inPlaceK27NotifyAgent r,
        .bump ⟨.word ⟨.global r, ⟨"barrier_signal"⟩, 0⟩, .add, 1, .atomic .sys .release⟩,
        .discardAddResult⟩ []
        (fun _ => if 1 < numRanks then .notifyBarrierWord 1 else .notifyBarArrive)
    else .finish
  | .notifyBarrierWord t =>
    if t < numRanks then
      .emitGroup ⟨inPlaceK27NotifyAgent r,
        .bump ⟨.word ⟨.global r, ⟨"barrier_signal"⟩, t⟩, .add, 1, .atomic .sys .release⟩,
        .discardAddResult⟩ []
        (fun _ => if t + 1 < numRanks then .notifyBarrierWord (t + 1) else .notifyBarArrive)
    else .finish
  | .notifyBarArrive =>
    .emitGroup ⟨inPlaceK27NotifyAgent r,
      .bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩, .noValue⟩ []
      (fun _ => .notifyBarWait)
  | .notifyBarWait =>
    let waitMode : Mode := if v.droppedExitAcquire then .plain else .atomic .sys .acquire
    .emitGroup ⟨inPlaceK27NotifyAgent r,
      .wait notifyBarrierCounter .ge numRanks waitMode, .noValue⟩ []
      (fun _ => .notifyDone)
  | .notifyDone => .finish
  | .scanLoad _ _ | .scanStore _ _ _ | .scanDone => .finish

/-- Step function for concurrent channel scan CTA `bx = c + 1` (agent `.group ⟨r, [c + 1]⟩ d`):
scans `t = lo + rem - 1` down to `lo` **IN PLACE** on `extSendHeadAddr numRanks r t d`. -/
def inPlaceK27ScanNext (numRanks numChannels numTokens : Nat) (v : InPlaceK27Variant)
    (r c d : Nat) : InPlaceK27PC → Next InPlaceK27PC
  | .scanLoad rem lastHead =>
    match rem with
    | 0 => .finish
    | k + 1 =>
      let lo := inPlaceScanLo numChannels numTokens c v
      let t := lo + k
      .emitGroup ⟨inPlaceK27ScanAgent r c d,
        .access .load (extSendHeadAddr numRanks r t d) .plain, .noValue⟩ []
        (fun vs =>
          let val := readIntCellOpt vs.head?.join
          .scanStore k lastHead val)
  | .scanStore k lastHead val =>
    let lo := inPlaceScanLo numChannels numTokens c v
    let t := lo + k
    let outVal : Int := if 0 ≤ val then val else -(lastHead : Int) - 1
    let nextLH : Nat := if 0 ≤ val then val.toNat else lastHead
    .emitGroup ⟨inPlaceK27ScanAgent r c d,
      .access .store (extSendHeadAddr numRanks r t d) .plain, .store (.of .int outVal)⟩ []
      (fun _ => if k = 0 then .scanDone else .scanLoad k nextLH)
  | .scanDone => .finish
  | .notifyZero _ | .notifyBarrierWord _ | .notifyBarArrive | .notifyBarWait | .notifyDone => .finish

/-- UNSIGNED. **Concurrent Multi-CTA In-Place K27 S4 Launch (`inPlaceExtK27Launch`):**
block `0` clears combine channel heads/tails, increments `barrier_signal[r, t]` by `+1`, and runs
repaired `T.barrier_blocks`; channel CTAs `bx = 1..numChannels` concurrently scan `send_head`
**IN PLACE** at row-major `extSendHeadAddr numRanks r t d`. -/
def inPlaceExtK27Launch (numRanks numChannels numTokens : Nat)
    (v : InPlaceK27Variant := repairedInPlaceK27Variant) : Launch InPlaceK27PC where
  program a :=
    { segment := fun _ => idleSegment a
      next := fun pc _ =>
        match a with
        | .group ⟨r, [0]⟩ 0 =>
          if r < numRanks then inPlaceK27NotifyNext numRanks numChannels v r pc else .finish
        | .group ⟨r, [bx]⟩ d =>
          if 0 < bx then
            let c := bx - 1
            if r < numRanks ∧ c < numChannels ∧ d < numRanks then
              inPlaceK27ScanNext numRanks numChannels numTokens v r c d pc
            else .finish
          else .finish
        | _ => .finish }
  start a :=
    match a with
    | .group ⟨r, [0]⟩ 0 =>
      if r < numRanks then
        some (if 0 < 2 * numChannels * numRanks then .notifyZero 0
              else if 0 < numRanks then .notifyBarrierWord 0
              else .notifyBarArrive)
      else none
    | .group ⟨r, [bx]⟩ d =>
      if 0 < bx then
        let c := bx - 1
        if r < numRanks ∧ c < numChannels ∧ d < numRanks then
          let lo := inPlaceScanLo numChannels numTokens c v
          let hi := inPlaceScanHi numChannels numTokens c v
          some (if lo < hi then .scanLoad (hi - lo) k27Sentinel else .scanDone)
        else none
      else none
    | _ => none
  symm := fun _ => Bool.true
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster c := if c = notifyBarrierCounter then some (inPlaceK27NotifyRoster numRanks) else none
  cells := canonicalCellWrites

/-- Regions modified by `inPlaceExtK27Launch`. -/
def IsInPlaceK27WrittenRegion (reg : RegionName) : Prop :=
  reg = ⟨"channel_head_idx"⟩ ∨ reg = ⟨"channel_tail_idx"⟩ ∨
  reg = ⟨"send_head"⟩ ∨ reg = ⟨"barrier_signal"⟩

/-- Exact postcondition of `inPlaceExtK27Launch`:
1. `numRanks` preserved;
2. All `extChannelHead` and `extChannelTail` zeroed across all channels `(c, s, d)`;
3. All `extSendHeadAddr` cells hold the IN-PLACE per-channel backward scan of `σ₀`'s `extSendHeadAddr` cells;
4. Every `barrier_signal[r, t]` (`r, t < numRanks`) incremented by `+1` from `σ₀`;
5. Every address outside `IsInPlaceK27WrittenRegion` preserved verbatim from `σ₀`! -/
def InPlaceExtK27Post (numRanks numChannels numTokens : Nat) (σ₀ : DistState)
    (f : Config InPlaceK27PC) : Prop :=
  f.mem.numRanks = σ₀.numRanks ∧
  (∀ (c : Fin numChannels) (s d : Fin numRanks),
    f.mem.cell (extChannelHead c.val s.val d.val) = .of .nat 0 ∧
    f.mem.cell (extChannelTail c.val s.val d.val) = .of .nat 0) ∧
  (∀ (s : Fin numRanks) (t : Fin numTokens) (d : Fin numRanks),
    f.mem.cell (extSendHeadAddr numRanks s.val t.val d.val) =
      .of .int (extK27PureScan numChannels numTokens
        (fun t' d' => ParametricS4.readIntCell (σ₀.cell (extSendHeadAddr numRanks s.val t' d'))) t.val d.val)) ∧
  (∀ r t n : Nat, r < numRanks → t < numRanks →
    σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat n →
    f.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat (n + 1)) ∧
  (∀ p, ¬ IsInPlaceK27WrittenRegion p.region → f.mem.cell p = σ₀.cell p)

/-! ### 1.1 Disjointness of Channel Token Slices & Address-Ownership Lemmas -/

private theorem extChToken_disjoint {C T c₁ c₂ t : Nat}
    (h1Lo : extChTokenStart C T c₁ ≤ t) (h1Hi : t < extChTokenEnd C T c₁)
    (h2Lo : extChTokenStart C T c₂ ≤ t) (h2Hi : t < extChTokenEnd C T c₂) :
    c₁ = c₂ := by
  simp only [extChTokenStart, extChTokenEnd] at h1Lo h1Hi h2Lo h2Hi
  set p := extTokensPerChannel C T
  have h1a : p * c₁ ≤ t := by omega
  have h1b : t < p * c₁ + p := by omega
  have h2a : p * c₂ ≤ t := by omega
  have h2b : t < p * c₂ + p := by omega
  have hp : 0 < p := by omega
  have hlt1 : c₁ < c₂ + 1 := by
    by_contra h
    have : p * (c₂ + 1) ≤ p * c₁ := Nat.mul_le_mul_left p (by omega)
    rw [Nat.mul_add, Nat.mul_one] at this; omega
  have hlt2 : c₂ < c₁ + 1 := by
    by_contra h
    have : p * (c₁ + 1) ≤ p * c₂ := Nat.mul_le_mul_left p (by omega)
    rw [Nat.mul_add, Nat.mul_one] at this; omega
  omega

private theorem extChToken_cover {C T t : Nat} (hC : 0 < C) (ht : t < T) :
    let p := extTokensPerChannel C T
    let c := t / p
    c < C ∧ extChTokenStart C T c ≤ t ∧ t < extChTokenEnd C T c := by
  have hT : 0 < T := Nat.lt_of_le_of_lt (Nat.zero_le _) ht
  have hp : 0 < extTokensPerChannel C T := by
    unfold extTokensPerChannel
    have : C ≤ T + C - 1 := by omega
    exact Nat.div_pos this hC
  have hMul : T ≤ extTokensPerChannel C T * C := by
    unfold extTokensPerChannel
    have hdiv := Nat.div_add_mod (T + C - 1) C
    have hmod := Nat.mod_lt (T + C - 1) hC
    have hcomm : C * ((T + C - 1) / C) = (T + C - 1) / C * C := Nat.mul_comm _ _
    omega
  have hcLt : t / extTokensPerChannel C T < C := by
    rw [Nat.div_lt_iff_lt_mul hp]
    rw [Nat.mul_comm]; exact Nat.lt_of_lt_of_le ht hMul
  have hLo : extTokensPerChannel C T * (t / extTokensPerChannel C T) ≤ t := Nat.mul_div_le t _
  have hHi : t < extTokensPerChannel C T * (t / extTokensPerChannel C T) + extTokensPerChannel C T := by
    have := Nat.div_add_mod t (extTokensPerChannel C T)
    have := Nat.mod_lt t hp
    omega
  refine ⟨hcLt, ?_, ?_⟩
  · unfold extChTokenStart; omega
  · unfold extChTokenEnd extChTokenStart; omega

private theorem extSendHeadAddr_inj_inPlace {N r₁ t₁ d₁ r₂ t₂ d₂ : Nat}
    (hd₁ : d₁ < N) (hd₂ : d₂ < N)
    (hEq : extSendHeadAddr N r₁ t₁ d₁ = extSendHeadAddr N r₂ t₂ d₂) :
    r₁ = r₂ ∧ t₁ = t₂ ∧ d₁ = d₂ := by
  simp only [extSendHeadAddr, Addr.mk.injEq, Space.global.injEq, true_and, and_true] at hEq
  obtain ⟨rfl, hoff⟩ := hEq
  have hN : 0 < N := Nat.lt_of_le_of_lt (Nat.zero_le _) hd₁
  have h1 := Nat.div_add_mod (t₁ * N + d₁) N
  have hdiv1 : (t₁ * N + d₁) / N = t₁ := by rw [Nat.mul_comm, Nat.mul_add_div hN, Nat.div_eq_of_lt hd₁, Nat.add_zero]
  have hdiv2 : (t₂ * N + d₂) / N = t₂ := by rw [Nat.mul_comm, Nat.mul_add_div hN, Nat.div_eq_of_lt hd₂, Nat.add_zero]
  have hmod1 : (t₁ * N + d₁) % N = d₁ := by rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hd₁]
  have hmod2 : (t₂ * N + d₂) % N = d₂ := by rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hd₂]
  have ht : t₁ = t₂ := by rw [← hdiv1, hoff, hdiv2]
  have hd : d₁ = d₂ := by rw [← hmod1, hoff, hmod2]
  exact ⟨rfl, ht, hd⟩

/-! ### 1.2 Invariant & Complete S4 Verification of `inPlaceExtK27Launch` -/

private def InPlaceOwnerOk (N C T : Nat) (a : Agent) (p : Addr) : Prop :=
  match a with
  | .group ⟨r, [0]⟩ 0 =>
    r < N ∧
    ((∃ c d, c < C ∧ d < N ∧ (p = extChannelHead c r d ∨ p = extChannelTail c r d)) ∨
     (∃ t, t < N ∧ p = ⟨.global r, ⟨"barrier_signal"⟩, t⟩))
  | .group ⟨r, [bx]⟩ d =>
    0 < bx ∧ r < N ∧ bx - 1 < C ∧ d < N ∧
    ∃ t, extChTokenStart C T (bx - 1) ≤ t ∧ t < extChTokenEnd C T (bx - 1) ∧
      p = extSendHeadAddr N r t d
  | _ => False

private theorem inPlaceOwner_unique {N C T : Nat} {a₁ a₂ : Agent} {p : Addr}
    (h1 : InPlaceOwnerOk N C T a₁ p) (h2 : InPlaceOwnerOk N C T a₂ p) : a₁ = a₂ := by
  cases a₁ with
  | rank _ | cta _ | thread _ _ _ => exact False.elim h1
  | group c1 d1 =>
    cases c1 with
    | mk r1 pid1 =>
      cases pid1 with
      | nil => exact False.elim h1
      | cons bx1 tl1 =>
        cases tl1 with
        | cons _ _ => simp [InPlaceOwnerOk] at h1
        | nil =>
          cases a₂ with
          | rank _ | cta _ | thread _ _ _ => exact False.elim h2
          | group c2 d2 =>
            cases c2 with
            | mk r2 pid2 =>
              cases pid2 with
              | nil => exact False.elim h2
              | cons bx2 tl2 =>
                cases tl2 with
                | cons _ _ => simp [InPlaceOwnerOk] at h2
                | nil =>
                  cases bx1 with
                  | zero =>
                    cases d1 with
                    | succ _ => simp [InPlaceOwnerOk] at h1
                    | zero =>
                      cases bx2 with
                      | zero =>
                        cases d2 with
                        | succ _ => simp [InPlaceOwnerOk] at h2
                        | zero =>
                          simp only [InPlaceOwnerOk] at h1 h2
                          have hr : r1 = r2 := by
                            rcases h1.2 with ⟨c1, d1', _, _, rfl | rfl⟩ | ⟨t1, _, rfl⟩ <;>
                            rcases h2.2 with ⟨c2, d2', _, _, hEq | hEq⟩ | ⟨t2, _, hEq⟩ <;>
                            simp [extChannelHead, extChannelTail] at hEq <;> exact hEq.1
                          subst hr; rfl
                      | succ bx2' =>
                        simp only [InPlaceOwnerOk] at h1 h2
                        obtain ⟨_, _, _, _, t2, _, _, hEq2⟩ := h2
                        rcases h1.2 with ⟨c1, d1', _, _, rfl | rfl⟩ | ⟨t1, _, rfl⟩ <;>
                        simp [extChannelHead, extChannelTail, extSendHeadAddr] at hEq2
                  | succ bx1' =>
                    cases bx2 with
                    | zero =>
                      cases d2 with
                      | succ _ => simp [InPlaceOwnerOk] at h2
                      | zero =>
                        simp only [InPlaceOwnerOk] at h1 h2
                        obtain ⟨_, _, _, _, t1, _, _, hEq1⟩ := h1
                        rcases h2.2 with ⟨c2, d2', _, _, hEq2 | hEq2⟩ | ⟨t2, _, hEq2⟩ <;>
                        rw [hEq1] at hEq2 <;> simp [extChannelHead, extChannelTail, extSendHeadAddr] at hEq2
                    | succ bx2' =>
                      simp only [InPlaceOwnerOk, Nat.add_sub_cancel] at h1 h2
                      obtain ⟨_, hr1, hc1, hd1, t1, h1Lo, h1Hi, hEq1⟩ := h1
                      obtain ⟨_, hr2, hc2, hd2, t2, h2Lo, h2Hi, hEq2⟩ := h2
                      rw [hEq1] at hEq2
                      obtain ⟨rfl, rfl, rfl⟩ := extSendHeadAddr_inj_inPlace hd1 hd2 hEq2
                      have hc : bx1' = bx2' := extChToken_disjoint h1Lo h1Hi h2Lo h2Hi
                      subst hc; rfl

/-- Scan-loop prefix agreement helper: scanning from `(rem, lh)` matches scanning from `(hi - lo, k27Sentinel)`
when `lh` and the already-written suffix `[lo + rem, hi)` agree with the pure fold. -/
private def InPlaceScanStateOk (N C T r c d : Nat) (σ₀ m : DistState) (rem lh : Nat) : Prop :=
  let lo := extChTokenStart C T c
  let hi := extChTokenEnd C T c
  let sh0 := fun t' => ParametricS4.readIntCell (σ₀.cell (extSendHeadAddr N r t' d))
  rem ≤ hi - lo ∧
  (∀ t, lo ≤ t → t < lo + rem →
    m.cell (extSendHeadAddr N r t d) = σ₀.cell (extSendHeadAddr N r t d)) ∧
  (∀ t, lo + rem ≤ t → t < hi →
    m.cell (extSendHeadAddr N r t d) =
      .of .int ((extK27ChannelScanGo lo (hi - lo) k27Sentinel sh0).2 t)) ∧
  (∀ t, lo ≤ t → t < lo + rem →
    (extK27ChannelScanGo lo rem lh sh0).2 t =
      (extK27ChannelScanGo lo (hi - lo) k27Sentinel sh0).2 t)

private theorem scanGo_preserves_ge {lo k lh : Nat} {sh : Nat → Int} {t : Nat} (ht : lo + k ≤ t) :
    (extK27ChannelScanGo lo k lh sh).2 t = sh t := by
  induction k generalizing lh sh with
  | zero => rfl
  | succ k ih =>
    simp only [extK27ChannelScanGo]
    split_ifs
    · exact ih (by omega)
    · rw [ih (by omega), Function.update_of_ne (by omega)]

private theorem scanGo_step_inv {lo k lh : Nat} {sh : Nat → Int} :
    let t := lo + k
    let v := sh t
    let outVal : Int := if 0 ≤ v then v else -(lh : Int) - 1
    let nextLH : Nat := if 0 ≤ v then v.toNat else lh
    (extK27ChannelScanGo lo (k + 1) lh sh).2 t = outVal ∧
    (∀ t', lo ≤ t' → t' < lo + k →
      (extK27ChannelScanGo lo k nextLH sh).2 t' = (extK27ChannelScanGo lo (k + 1) lh sh).2 t') := by
  dsimp only
  simp only [extK27ChannelScanGo]
  split_ifs with hv
  · refine ⟨scanGo_preserves_ge (Nat.le_refl _), fun t' _ _ => rfl⟩
  · refine ⟨by rw [scanGo_preserves_ge (Nat.le_refl _), Function.update_self], fun t' h1 h2 => ?_⟩
    -- Notice `extK27ChannelScanGo lo k lh` only ever reads `sh` on `[lo, lo + k)`, so updating at `lo + k` does not affect `[lo, lo + k)`!
    have hLocal : ∀ (m : Nat) (lh' : Nat) (f g : Nat → Int),
        (∀ x, lo ≤ x → x < lo + m → f x = g x) →
        ∀ x, lo ≤ x → x < lo + m →
          (extK27ChannelScanGo lo m lh' f).2 x = (extK27ChannelScanGo lo m lh' g).2 x := by
      intro m
      induction m with
      | zero => intro _ _ _ _ x h1 h2; omega
      | succ m ihm =>
        intro lh' f g hfg x hx1 hx2
        have hEqAt : f (lo + m) = g (lo + m) := hfg (lo + m) (Nat.le_add_right _ _) (by omega)
        simp only [extK27ChannelScanGo, hEqAt]
        split_ifs with hge
        · by_cases hxm : x = lo + m
          · subst hxm; rw [scanGo_preserves_ge (Nat.le_refl _), scanGo_preserves_ge (Nat.le_refl _), hEqAt]
          · exact ihm _ f g (fun y hy1 hy2 => hfg y hy1 (by omega)) x hx1 (by omega)
        · by_cases hxm : x = lo + m
          · subst hxm; rw [scanGo_preserves_ge (Nat.le_refl _), scanGo_preserves_ge (Nat.le_refl _),
              Function.update_self, Function.update_self]
          · exact ihm _ (Function.update f (lo + m) _) (Function.update g (lo + m) _)
              (fun y hy1 hy2 => by rw [Function.update_of_ne (by omega), Function.update_of_ne (by omega)]; exact hfg y hy1 (by omega))
              x hx1 (by omega)
    exact hLocal k lh sh (Function.update sh (lo + k) (-(lh : Int) - 1))
      (fun x _ hx2 => by rw [Function.update_of_ne (by omega)]) t' h1 h2

open private bumpMem from VeriTile.Dist.Exec

/-- Full reachable invariant of `inPlaceExtK27Launch N C T repairedInPlaceK27Variant`. -/
private structure InPlaceK27Inv (N C T : Nat) (σ₀ : DistState) (s : Config InPlaceK27PC) : Prop where
  numRanks_eq : s.mem.numRanks = σ₀.numRanks
  pending_nil : s.pending = []
  frame_other : ∀ p, ¬ IsInPlaceK27WrittenRegion p.region → s.mem.cell p = σ₀.cell p
  hist_owner : ∀ o ∈ s.history, ∀ p k m, o.access p k m →
    ∃ a, o.program? = some a ∧ InPlaceOwnerOk N C T a p
  hist_bar : ∀ o ∈ s.history, ∀ a b, o.event? = some (a, .bump b) → b.counter.IsBarrier →
    b = ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩ ∧ ∃ r < N, a = inPlaceK27NotifyAgent r
  hist_bar_wait : ∀ o ∈ s.history, ∀ a c cmp n m, o.event? = some (a, .wait c cmp n m) →
    c = notifyBarrierCounter ∧ cmp = .ge ∧ n = N ∧ ∃ r < N, a = inPlaceK27NotifyAgent r
  pc_inactive : ∀ a, (∀ r < N, a ≠ inPlaceK27NotifyAgent r) →
    (∀ r c d, r < N → c < C → d < N → a ≠ inPlaceK27ScanAgent r c d) → s.pc a = none
  notify_ok : ∀ r (hr : r < N),
    let a := inPlaceK27NotifyAgent r
    let tr := s.trace
    match s.pc a with
    | none =>
      tr.arrivals a notifyBarrierCounter = 1 ∧
      (∀ c < C, ∀ d < N, s.mem.cell (extChannelHead c r d) = .of .nat 0 ∧
        s.mem.cell (extChannelTail c r d) = .of .nat 0) ∧
      (∀ t < N, ∀ n, σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat n →
        s.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat (n + 1))
    | some (.ready (.notifyZero k)) =>
      k < 2 * C * N ∧ tr.arrivals a notifyBarrierCounter = 0 ∧
      (∀ j < k,
        let pair := j / 2; let c := pair / N; let d := pair % N
        s.mem.cell (if j % 2 = 0 then extChannelHead c r d else extChannelTail c r d) = .of .nat 0) ∧
      (∀ t < N, s.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩)
    | some (.ready (.notifyBarrierWord t0)) =>
      t0 < N ∧ tr.arrivals a notifyBarrierCounter = 0 ∧
      (∀ c < C, ∀ d < N, s.mem.cell (extChannelHead c r d) = .of .nat 0 ∧
        s.mem.cell (extChannelTail c r d) = .of .nat 0) ∧
      (∀ t < t0, ∀ n, σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat n →
        s.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat (n + 1)) ∧
      (∀ t, t0 ≤ t → t < N → s.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩)
    | some (.ready .notifyBarArrive) =>
      tr.arrivals a notifyBarrierCounter = 0 ∧
      (∀ c < C, ∀ d < N, s.mem.cell (extChannelHead c r d) = .of .nat 0 ∧
        s.mem.cell (extChannelTail c r d) = .of .nat 0) ∧
      (∀ t < N, ∀ n, σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat n →
        s.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat (n + 1))
    | some (.ready .notifyBarWait) =>
      tr.arrivals a notifyBarrierCounter = 1 ∧
      (∀ c < C, ∀ d < N, s.mem.cell (extChannelHead c r d) = .of .nat 0 ∧
        s.mem.cell (extChannelTail c r d) = .of .nat 0) ∧
      (∀ t < N, ∀ n, σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat n →
        s.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat (n + 1))
    | some (.ready .notifyDone) =>
      tr.arrivals a notifyBarrierCounter = 1 ∧
      (∀ c < C, ∀ d < N, s.mem.cell (extChannelHead c r d) = .of .nat 0 ∧
        s.mem.cell (extChannelTail c r d) = .of .nat 0) ∧
      (∀ t < N, ∀ n, σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat n →
        s.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat (n + 1))
    | some (.waiting h tl k) =>
      tl = [] ∧
      ∃ pc, ((inPlaceExtK27Launch N C T).program a).next pc s.mem = .emitGroup h [] k ∧
      (match pc with
       | .notifyZero k0 =>
         k0 < 2 * C * N ∧ tr.arrivals a notifyBarrierCounter = 0 ∧
         (∀ j < k0,
           let pair := j / 2; let c := pair / N; let d := pair % N
           s.mem.cell (if j % 2 = 0 then extChannelHead c r d else extChannelTail c r d) = .of .nat 0) ∧
         (∀ t < N, s.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩)
       | .notifyBarrierWord t0 =>
         t0 < N ∧ tr.arrivals a notifyBarrierCounter = 0 ∧
         (∀ c < C, ∀ d < N, s.mem.cell (extChannelHead c r d) = .of .nat 0 ∧
           s.mem.cell (extChannelTail c r d) = .of .nat 0) ∧
         (∀ t < t0, ∀ n, σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat n →
           s.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat (n + 1)) ∧
         (∀ t, t0 ≤ t → t < N → s.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩)
       | .notifyBarArrive =>
         tr.arrivals a notifyBarrierCounter = 0 ∧
         (∀ c < C, ∀ d < N, s.mem.cell (extChannelHead c r d) = .of .nat 0 ∧
           s.mem.cell (extChannelTail c r d) = .of .nat 0) ∧
         (∀ t < N, ∀ n, σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat n →
           s.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat (n + 1))
       | .notifyBarWait =>
         tr.arrivals a notifyBarrierCounter = 1 ∧
         (∀ c < C, ∀ d < N, s.mem.cell (extChannelHead c r d) = .of .nat 0 ∧
           s.mem.cell (extChannelTail c r d) = .of .nat 0) ∧
         (∀ t < N, ∀ n, σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat n →
           s.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat (n + 1))
       | _ => False)
    | some (.ready _) => False
  scan_ok : ∀ r c d, r < N → c < C → d < N →
    let a := inPlaceK27ScanAgent r c d
    let lo := extChTokenStart C T c
    let hi := extChTokenEnd C T c
    match s.pc a with
    | none => InPlaceScanStateOk N C T r c d σ₀ s.mem 0 0
    | some (.ready .scanDone) => InPlaceScanStateOk N C T r c d σ₀ s.mem 0 0
    | some (.ready (.scanLoad rem lh)) =>
      0 < rem ∧ InPlaceScanStateOk N C T r c d σ₀ s.mem rem lh
    | some (.ready (.scanStore k lh val)) =>
      InPlaceScanStateOk N C T r c d σ₀ s.mem (k + 1) lh ∧
      val = ParametricS4.readIntCell (σ₀.cell (extSendHeadAddr N r (lo + k) d))
    | some (.waiting h tl cont) =>
      tl = [] ∧
      ((∃ k lh, h = ⟨a, .access .load (extSendHeadAddr N r (lo + k) d) .plain, .noValue⟩ ∧
         cont = (fun vs => .scanStore k lh (readIntCellOpt vs.head?.join)) ∧
         InPlaceScanStateOk N C T r c d σ₀ s.mem (k + 1) lh) ∨
       (∃ (k lh : Nat) (val : Int),
         let outVal : Int := if 0 ≤ val then val else -(lh : Int) - 1
         let nextLH : Nat := if 0 ≤ val then val.toNat else lh
         h = ⟨a, .access .store (extSendHeadAddr N r (lo + k) d) .plain, .store (.of .int outVal)⟩ ∧
         cont = (fun _ => if k = 0 then .scanDone else .scanLoad k nextLH) ∧
         InPlaceScanStateOk N C T r c d σ₀ s.mem (k + 1) lh ∧
         val = ParametricS4.readIntCell (σ₀.cell (extSendHeadAddr N r (lo + k) d))))
    | some (.ready _) => False

private theorem inPlaceK27_agent_disjoint {r₁ r₂ c d : Nat} :
    inPlaceK27NotifyAgent r₁ ≠ inPlaceK27ScanAgent r₂ c d := by
  intro h; simp [inPlaceK27NotifyAgent, inPlaceK27ScanAgent] at h

private theorem inPlaceK27_notify_inj {r₁ r₂ : Nat}
    (h : inPlaceK27NotifyAgent r₁ = inPlaceK27NotifyAgent r₂) : r₁ = r₂ := by
  simp [inPlaceK27NotifyAgent] at h; exact h

private theorem inPlaceK27_scan_inj {r₁ c₁ d₁ r₂ c₂ d₂ : Nat}
    (h : inPlaceK27ScanAgent r₁ c₁ d₁ = inPlaceK27ScanAgent r₂ c₂ d₂) :
    r₁ = r₂ ∧ c₁ = c₂ ∧ d₁ = d₂ := by
  simp [inPlaceK27ScanAgent] at h; exact ⟨h.1.1, h.1.2, h.2⟩

private theorem zeroCtrl_all_of_lt {N C r : Nat} {m : DistState}
    (hAll : ∀ j < 2 * C * N,
      let pair := j / 2; let c := pair / N; let d := pair % N
      m.cell (if j % 2 = 0 then extChannelHead c r d else extChannelTail c r d) = .of .nat 0)
    (c : Nat) (hc : c < C) (d : Nat) (hd : d < N) :
    m.cell (extChannelHead c r d) = .of .nat 0 ∧ m.cell (extChannelTail c r d) = .of .nat 0 := by
  have hN : 0 < N := Nat.lt_of_le_of_lt (Nat.zero_le _) hd
  have hPair : c * N + d < C * N := by nlinarith
  have h0 : 2 * (c * N + d) < 2 * C * N := by nlinarith
  have h1 : 2 * (c * N + d) + 1 < 2 * C * N := by nlinarith
  have hDiv0 : (2 * (c * N + d)) / 2 = c * N + d := by omega
  have hMod0 : (2 * (c * N + d)) % 2 = 0 := by omega
  have hDiv1 : (2 * (c * N + d) + 1) / 2 = c * N + d := by omega
  have hMod1 : (2 * (c * N + d) + 1) % 2 = 1 := by omega
  have hDivN : (c * N + d) / N = c := by rw [Nat.mul_comm, Nat.mul_add_div hN, Nat.div_eq_of_lt hd, Nat.add_zero]
  have hModN : (c * N + d) % N = d := by rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hd]
  refine ⟨?_, ?_⟩
  · have := hAll (2 * (c * N + d)) h0
    simpa only [hDiv0, hMod0, hDivN, hModN, ↓reduceIte] using this
  · have := hAll (2 * (c * N + d) + 1) h1
    simpa only [hDiv1, hMod1, hDivN, hModN, one_ne_zero, ↓reduceIte] using this

private theorem inPlaceK27_inv_init (N C T : Nat) (σ₀ : DistState) :
    InPlaceK27Inv N C T σ₀ ((inPlaceExtK27Launch N C T).initial σ₀) where
  numRanks_eq := rfl
  pending_nil := rfl
  frame_other _ _ := rfl
  hist_owner _ ho := nomatch ho
  hist_bar _ ho := nomatch ho
  hist_bar_wait _ ho := nomatch ho
  pc_inactive a hN hS := by
    simp only [Launch.initial, inPlaceExtK27Launch]
    cases a with
    | rank _ | cta _ | thread _ _ _ => rfl
    | group cta g =>
      cases cta with
      | mk r pid =>
        cases pid with
        | nil => rfl
        | cons bx tl =>
          cases tl with
          | cons _ _ => simp [inPlaceExtK27Launch]
          | nil =>
            cases bx with
            | zero =>
              cases g with
              | zero =>
                by_cases hr : r < N
                · exact absurd rfl (hN r hr)
                · simp [hr]
              | succ _ => simp
            | succ c =>
              by_cases hcond : r < N ∧ c < C ∧ g < N
              · exact absurd rfl (hS r c g hcond.1 hcond.2.1 hcond.2.2)
              · simp [hcond]
  notify_ok r hr := by
    simp only [Launch.initial, inPlaceExtK27Launch, inPlaceK27NotifyAgent, hr, ↓reduceIte,
      Option.map_some, Machine.trace, List.filterMap_nil, Trace.arrivals, List.countP_nil]
    split_ifs with h1 h2
    · exact ⟨h1, trivial, fun _ hj => absurd hj (Nat.not_lt_zero _), fun _ _ => trivial⟩
    · refine ⟨Nat.lt_of_le_of_lt (Nat.zero_le _) hr, trivial, fun c hc d hd => ?_, fun _ ht => absurd ht (Nat.not_lt_zero _), fun _ _ _ => trivial⟩
      have : 0 < 2 * C * N := by
        have : 0 < C := Nat.lt_of_le_of_lt (Nat.zero_le _) hc
        have : 0 < N := Nat.lt_of_le_of_lt (Nat.zero_le _) hd
        nlinarith
      exact absurd this h1
    · exact absurd (Nat.lt_of_le_of_lt (Nat.zero_le _) hr) h2
  scan_ok r c d hr hc hd := by
    simp only [Launch.initial, inPlaceExtK27Launch, inPlaceK27ScanAgent, Nat.succ_pos, ↓reduceIte,
      Nat.add_sub_cancel, hr, hc, hd, and_self, inPlaceScanLo, inPlaceScanHi,
      repairedInPlaceK27Variant, Bool.false_and, Bool.false_eq_true, Option.map_some]
    split_ifs with hlt
    · refine ⟨Nat.sub_pos_of_lt hlt, Nat.le_refl _, fun _ _ _ => rfl, ?_, fun _ _ _ => rfl⟩
      intro t ht1 ht2; omega
    · have hEq : extChTokenEnd C T c - extChTokenStart C T c = 0 := by omega
      refine ⟨Nat.zero_le _, fun t h1 h2 => by omega, ?_, fun t h1 h2 => by omega⟩
      intro t h1 h2; omega

private theorem inPlaceK27_arrivals_append_nonBump {hist : List Occurrence} {o : Occurrence} {a' : Agent}
    (hnb : ∀ ag e, o.event? = some (ag, e) → ¬ (ag = a' ∧ e.bump?.map Bump.counter = some notifyBarrierCounter)) :
    Trace.arrivals (List.filterMap Occurrence.event? (hist ++ [o])) a' notifyBarrierCounter =
    Trace.arrivals (List.filterMap Occurrence.event? hist) a' notifyBarrierCounter := by
  simp only [List.filterMap_append, Trace.arrivals, List.countP_append]
  cases ho : o.event? with
  | none => simp [ho]
  | some ae =>
    rcases ae with ⟨ag, e⟩
    have h := hnb ag e ho
    simp only [List.filterMap_cons, List.filterMap_nil, ho, List.countP_cons, List.countP_nil]
    simp
    intro h1 b hb h2
    exact h ⟨h1, by simp [hb, h2]⟩

private theorem inPlaceK27_arrivals_append_selfBump {hist : List Occurrence} {p a : Agent} {e : Event}
    (hb : e.bump?.map Bump.counter = some notifyBarrierCounter) :
    Trace.arrivals (List.filterMap Occurrence.event? (hist ++ [.issued p ⟨a, e, .noValue⟩])) a notifyBarrierCounter =
    Trace.arrivals (List.filterMap Occurrence.event? hist) a notifyBarrierCounter + 1 := by
  simp only [List.filterMap_append, List.filterMap_cons, List.filterMap_nil, Occurrence.event?,
    Trace.arrivals, List.countP_append, List.countP_cons, List.countP_nil, hb]
  simp

private theorem inPlaceK27_inv_step {N C T : Nat} {σ₀ : DistState} {s t : Config InPlaceK27PC} {ch : Choice}
    (hInv : InPlaceK27Inv N C T σ₀ s) (hStep : step (inPlaceExtK27Launch N C T) s ch t) :
    InPlaceK27Inv N C T σ₀ t := by
  cases hStep with
  | @segment a pc seg mem atPC hCode hOwner _ hSuccess =>
    have hIdle : seg = idleSegment a := by
      rw [hCode]; rfl
    subst hIdle
    simp only [idleSegment, Option.some.injEq] at hSuccess
    subst hSuccess
    -- Classify `a` as either a notify agent or a scan agent
    by_cases hNot : ∃ r < N, a = inPlaceK27NotifyAgent r
    · obtain ⟨r, hr, rfl⟩ := hNot
      have hNok := hInv.notify_ok r hr
      dsimp only at hNok
      simp only [atPC] at hNok
      refine ⟨hInv.numRanks_eq, hInv.pending_nil, hInv.frame_other, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · intro o ho p k m hAcc
        simp only [List.mem_append, List.mem_singleton] at ho
        rcases ho with ho | rfl
        · exact hInv.hist_owner o ho p k m hAcc
        · cases k <;> cases m <;> simp [Occurrence.access, idleSegment] at hAcc
      · intro o ho a' b hEv hBar
        simp only [List.mem_append, List.mem_singleton] at ho
        rcases ho with ho | rfl
        · exact hInv.hist_bar o ho a' b hEv hBar
        · simp [Occurrence.event?] at hEv
      · intro o ho a' c' cmp n m hEv
        simp only [List.mem_append, List.mem_singleton] at ho
        rcases ho with ho | rfl
        · exact hInv.hist_bar_wait o ho a' c' cmp n m hEv
        · simp [Occurrence.event?] at hEv
      · intro b hBN hBS
        simp only [Function.update_of_ne (hBN r hr)]
        exact hInv.pc_inactive b hBN hBS
      · intro r' hr'
        have hTrEq : ∀ a', Trace.arrivals (List.filterMap Occurrence.event? (s.history ++ [.segment (inPlaceK27NotifyAgent r) ∅ ∅])) a' notifyBarrierCounter =
            s.trace.arrivals a' notifyBarrierCounter := fun _ =>
          inPlaceK27_arrivals_append_nonBump (fun _ _ h => by simp [Occurrence.event?] at h)
        by_cases hrr : r' = r
        · subst hrr
          dsimp only
          simp only [Function.update_self, Machine.trace, idleSegment]
          simp only [hTrEq]
          cases pc with
          | notifyZero k0 =>
            dsimp only at hNok
            simp only [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hr', ↓reduceIte, inPlaceK27NotifyNext,
              hNok.1, Next.cursor]
            exact ⟨trivial, .notifyZero k0, by simp [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hr', inPlaceK27NotifyNext, hNok.1], hNok⟩
          | notifyBarrierWord t0 =>
            dsimp only at hNok
            simp only [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hr', ↓reduceIte, inPlaceK27NotifyNext,
              hNok.1, Next.cursor]
            exact ⟨trivial, .notifyBarrierWord t0, by simp [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hr', inPlaceK27NotifyNext, hNok.1], hNok⟩
          | notifyBarArrive =>
            dsimp only at hNok
            simp only [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hr', ↓reduceIte, inPlaceK27NotifyNext, Next.cursor]
            exact ⟨trivial, .notifyBarArrive, by simp [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hr', inPlaceK27NotifyNext], hNok⟩
          | notifyBarWait =>
            dsimp only at hNok
            simp only [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hr', ↓reduceIte, inPlaceK27NotifyNext, Next.cursor]
            exact ⟨trivial, .notifyBarWait, by simp [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hr', inPlaceK27NotifyNext], hNok⟩
          | notifyDone =>
            dsimp only at hNok
            simp only [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hr', ↓reduceIte, inPlaceK27NotifyNext, Next.cursor]
            exact hNok
          | scanLoad _ _ | scanStore _ _ _ | scanDone => exact False.elim hNok
        · have hne : inPlaceK27NotifyAgent r' ≠ inPlaceK27NotifyAgent r := fun h => hrr (inPlaceK27_notify_inj h)
          have hOld := hInv.notify_ok r' hr'
          dsimp only at hOld ⊢
          simp only [Function.update_of_ne hne, Machine.trace, idleSegment]
          simp only [hTrEq]
          exact hOld
      · intro r' c' d' hr' hc' hd'
        have hne : inPlaceK27ScanAgent r' c' d' ≠ inPlaceK27NotifyAgent r := inPlaceK27_agent_disjoint.symm
        simpa only [Function.update_of_ne hne] using hInv.scan_ok r' c' d' hr' hc' hd'
    · by_cases hSc : ∃ r c d, r < N ∧ c < C ∧ d < N ∧ a = inPlaceK27ScanAgent r c d
      · obtain ⟨r, c, d, hr, hc, hd, rfl⟩ := hSc
        have hSok := hInv.scan_ok r c d hr hc hd
        dsimp only at hSok
        simp only [atPC] at hSok
        refine ⟨hInv.numRanks_eq, hInv.pending_nil, hInv.frame_other, ?_, ?_, ?_, ?_, ?_, ?_⟩
        · intro o ho p k m hAcc
          simp only [List.mem_append, List.mem_singleton] at ho
          rcases ho with ho | rfl
          · exact hInv.hist_owner o ho p k m hAcc
          · cases k <;> cases m <;> simp [Occurrence.access, idleSegment] at hAcc
        · intro o ho a' b hEv hBar
          simp only [List.mem_append, List.mem_singleton] at ho
          rcases ho with ho | rfl
          · exact hInv.hist_bar o ho a' b hEv hBar
          · simp [Occurrence.event?] at hEv
        · intro o ho a' c' cmp n m hEv
          simp only [List.mem_append, List.mem_singleton] at ho
          rcases ho with ho | rfl
          · exact hInv.hist_bar_wait o ho a' c' cmp n m hEv
          · simp [Occurrence.event?] at hEv
        · intro b hBN hBS
          simp only [Function.update_of_ne (hBS r c d hr hc hd)]
          exact hInv.pc_inactive b hBN hBS
        · intro r' hr'
          have hTrEq : ∀ a', Trace.arrivals (List.filterMap Occurrence.event? (s.history ++ [.segment (inPlaceK27ScanAgent r c d) ∅ ∅])) a' notifyBarrierCounter =
              s.trace.arrivals a' notifyBarrierCounter := fun _ =>
            inPlaceK27_arrivals_append_nonBump (fun _ _ h => by simp [Occurrence.event?] at h)
          have hne : inPlaceK27NotifyAgent r' ≠ inPlaceK27ScanAgent r c d := inPlaceK27_agent_disjoint
          have hOld := hInv.notify_ok r' hr'
          dsimp only at hOld ⊢
          simp only [Function.update_of_ne hne, Machine.trace, idleSegment]
          simp only [hTrEq]
          exact hOld
        · intro r' c' d' hr' hc' hd'
          by_cases hEqA : inPlaceK27ScanAgent r' c' d' = inPlaceK27ScanAgent r c d
          · obtain ⟨rfl, rfl, rfl⟩ := inPlaceK27_scan_inj hEqA
            dsimp only
            simp only [Function.update_self]
            cases pc with
            | scanLoad rem lh =>
              dsimp only at hSok
              cases rem with
              | zero => exact absurd hSok.1 (Nat.lt_irrefl 0)
              | succ k =>
                simp only [inPlaceExtK27Launch, inPlaceK27ScanAgent, Nat.succ_pos, ↓reduceIte,
                  Nat.add_sub_cancel, hr', hc', hd', and_self, inPlaceK27ScanNext,
                  inPlaceScanLo, repairedInPlaceK27Variant, Bool.false_and, Bool.false_eq_true, ↓reduceIte, Next.cursor]
                exact ⟨trivial, Or.inl ⟨k, lh, rfl, rfl, hSok.2⟩⟩
            | scanStore k lh val =>
              dsimp only at hSok
              simp only [inPlaceExtK27Launch, inPlaceK27ScanAgent, Nat.succ_pos, ↓reduceIte,
                Nat.add_sub_cancel, hr', hc', hd', and_self, inPlaceK27ScanNext,
                inPlaceScanLo, repairedInPlaceK27Variant, Bool.false_and, Bool.false_eq_true, ↓reduceIte, Next.cursor]
              exact ⟨trivial, Or.inr ⟨k, lh, val, rfl, rfl, hSok.1, hSok.2⟩⟩
            | scanDone =>
              dsimp only at hSok
              simp only [inPlaceExtK27Launch, inPlaceK27ScanAgent, Nat.succ_pos, ↓reduceIte,
                Nat.add_sub_cancel, hr', hc', hd', and_self, inPlaceK27ScanNext, Next.cursor]
              exact hSok
            | notifyZero _ | notifyBarrierWord _ | notifyBarArrive | notifyBarWait | notifyDone =>
              exact False.elim hSok
          · simpa only [Function.update_of_ne hEqA] using hInv.scan_ok r' c' d' hr' hc' hd'
      · have hInact := hInv.pc_inactive a (fun r hr hEq => hNot ⟨r, hr, hEq⟩)
          (fun r c d hr hc hd hEq => hSc ⟨r, c, d, hr, hc, hd, hEq⟩)
        rw [hInact] at atPC; cases atPC
  | @fire a h tl cont final values atPC hOwned hFG =>
    by_cases hNot : ∃ r < N, a = inPlaceK27NotifyAgent r
    · obtain ⟨r, hr, rfl⟩ := hNot
      have hNok := hInv.notify_ok r hr
      simp only [atPC] at hNok
      obtain ⟨rfl, pc, hNext, hState⟩ := hNok
      cases hFG with
      | cons _ _ _ hFire hRest =>
        cases hRest with
        | nil =>
          cases pc with
          | notifyZero k0 =>
            have hk0 : k0 < 2 * C * N := hState.1
            simp only [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hr, ↓reduceIte, inPlaceK27NotifyNext,
              hk0, Next.emitGroup.injEq] at hNext
            obtain ⟨rfl, _, rfl⟩ := hNext
            cases hFire with
            | store =>
              let pair := k0 / 2; let c0 := pair / N; let d0 := pair % N
              let addr0 := if k0 % 2 = 0 then extChannelHead c0 r d0 else extChannelTail c0 r d0
              have hc0 : c0 < C := by
                have hN : 0 < N := Nat.lt_of_le_of_lt (Nat.zero_le _) hr
                have hPair : pair < C * N := by
                  dsimp only [pair]
                  have hMul : 2 * C * N = 2 * (C * N) := by ring
                  omega
                exact (Nat.div_lt_iff_lt_mul hN).mpr (by simpa [Nat.mul_comm] using hPair)
              have hd0 : d0 < N := Nat.mod_lt _ (Nat.lt_of_le_of_lt (Nat.zero_le _) hr)
              have hAddrOwn : InPlaceOwnerOk N C T (inPlaceK27NotifyAgent r) addr0 := by
                refine ⟨hr, Or.inl ⟨c0, d0, hc0, hd0, ?_⟩⟩
                dsimp only [addr0]; split_ifs <;> simp
              have hAddrNeSH : ∀ r' t' d', addr0 ≠ extSendHeadAddr N r' t' d' := by
                intro r' t' d'; dsimp only [addr0]; split_ifs <;> simp [extChannelHead, extChannelTail, extSendHeadAddr]
              have hAddrNeBS : ∀ r' t', addr0 ≠ ⟨.global r', ⟨"barrier_signal"⟩, t'⟩ := by
                intro r' t'; dsimp only [addr0]; split_ifs <;> simp [extChannelHead, extChannelTail]
              have hAddrNeOther : ∀ r' c' d', r' ≠ r → addr0 ≠ extChannelHead c' r' d' ∧ addr0 ≠ extChannelTail c' r' d' := by
                intro r' c' d' hne; dsimp only [addr0]; split_ifs <;> simp [extChannelHead, extChannelTail, Ne.symm hne]
              have hTrArr : ∀ a' p ag addr v, Trace.arrivals (List.filterMap Occurrence.event?
                  (s.history ++ [.issued p ⟨ag, .access .store addr .plain, .store v⟩])) a' notifyBarrierCounter =
                  s.trace.arrivals a' notifyBarrierCounter := fun _ _ _ _ _ =>
                inPlaceK27_arrivals_append_nonBump (fun _ _ h => by
                  simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at h
                  obtain ⟨_, rfl⟩ := h; simp [Event.bump?])
              refine ⟨hInv.numRanks_eq, hInv.pending_nil, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
              · intro p hp
                have hne : p ≠ addr0 := by
                  intro hEq; subst hEq; apply hp
                  dsimp only [addr0]; split_ifs <;> simp [IsInPlaceK27WrittenRegion, extChannelHead, extChannelTail]
                dsimp only [addr0, c0, d0, pair] at hne
                simpa [inPlaceExtK27Launch, canonicalCellWrites, DistState.putCell, Function.update_of_ne hne] using hInv.frame_other p hp
              · intro o ho p k m hAcc
                simp only [List.mem_append, List.mem_singleton] at ho
                rcases ho with ho | rfl
                · exact hInv.hist_owner o ho p k m hAcc
                · simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hAcc
                  obtain ⟨_, rfl, _⟩ := hAcc
                  exact ⟨inPlaceK27NotifyAgent r, rfl, hAddrOwn⟩
              · intro o ho a' b hEv hBar
                simp only [List.mem_append, List.mem_singleton] at ho
                rcases ho with ho | rfl
                · exact hInv.hist_bar o ho a' b hEv hBar
                · simp [Occurrence.event?] at hEv
              · intro o ho a' c' cmp n m hEv
                simp only [List.mem_append, List.mem_singleton] at ho
                rcases ho with ho | rfl
                · exact hInv.hist_bar_wait o ho a' c' cmp n m hEv
                · simp [Occurrence.event?] at hEv
              · intro b hBN hBS
                simp only [Function.update_of_ne (hBN r hr)]
                exact hInv.pc_inactive b hBN hBS
              · intro r' hr'
                by_cases hrr : r' = r
                · subst hrr
                  dsimp only
                  simp only [Function.update_self, Machine.trace]
                  simp only [hTrArr]
                  have hUpd : ∀ j < k0 + 1,
                      let pj := j / 2; let cj := pj / N; let dj := pj % N
                      ((inPlaceExtK27Launch N C T).cells.put s.mem addr0 (.of .nat 0)).cell
                        (if j % 2 = 0 then extChannelHead cj r' dj else extChannelTail cj r' dj) = .of .nat 0 := by
                    intro j hj
                    dsimp only
                    by_cases hjk : j = k0
                    · subst hjk; simp [inPlaceExtK27Launch, canonicalCellWrites, DistState.putCell, addr0, pair, c0, d0]
                    · have hlt : j < k0 := by omega
                      by_cases hEqA : (if j % 2 = 0 then extChannelHead (j / 2 / N) r' (j / 2 % N) else extChannelTail (j / 2 / N) r' (j / 2 % N)) = addr0
                      · rw [hEqA]; simp [inPlaceExtK27Launch, canonicalCellWrites, DistState.putCell]
                      · simp only [inPlaceExtK27Launch, canonicalCellWrites, DistState.putCell, Function.update_of_ne hEqA]
                        exact hState.2.2.1 j hlt
                  by_cases hNextK : k0 + 1 < 2 * C * N
                  · simp only [hNextK, ↓reduceIte]
                    refine ⟨trivial, hState.2.1, hUpd, ?_⟩
                    intro t1 ht1
                    have hneB : (⟨.global r', ⟨"barrier_signal"⟩, t1⟩ : Addr) ≠ addr0 := (hAddrNeBS r' t1).symm
                    dsimp only [addr0, c0, d0, pair] at hneB
                    simp only [inPlaceExtK27Launch, canonicalCellWrites, DistState.putCell, Function.update_of_ne hneB]
                    exact hState.2.2.2 t1 ht1
                  · have hNPos : 0 < N := Nat.lt_of_le_of_lt (Nat.zero_le _) hr'
                    simp only [hNextK, hNPos, ↓reduceIte]
                    refine ⟨trivial, hState.2.1,
                      fun c hc d hd => zeroCtrl_all_of_lt (fun j hj => hUpd j (by omega)) c hc d hd,
                      fun _ ht => absurd ht (Nat.not_lt_zero _), ?_⟩
                    intro t1 _ ht1
                    have hneB : (⟨.global r', ⟨"barrier_signal"⟩, t1⟩ : Addr) ≠ addr0 := (hAddrNeBS r' t1).symm
                    dsimp only [addr0, c0, d0, pair] at hneB
                    simp only [inPlaceExtK27Launch, canonicalCellWrites, DistState.putCell, Function.update_of_ne hneB]
                    exact hState.2.2.2 t1 ht1
                · have hne : inPlaceK27NotifyAgent r' ≠ inPlaceK27NotifyAgent r := fun h => hrr (inPlaceK27_notify_inj h)
                  have hOld := hInv.notify_ok r' hr'
                  dsimp only at hOld ⊢
                  simp only [Function.update_of_ne hne, Machine.trace]
                  simp only [hTrArr]
                  -- Memory write was on rank `r ≠ r'`, so all of `r'`'s cells are unchanged!
                  have hMemEq : ∀ p, (∃ c d, p = extChannelHead c r' d ∨ p = extChannelTail c r' d) ∨
                      (∃ t, p = ⟨.global r', ⟨"barrier_signal"⟩, t⟩) →
                      ((inPlaceExtK27Launch N C T).cells.put s.mem addr0 (.of .nat 0)).cell p = s.mem.cell p := by
                    intro p hp
                    have hneP : p ≠ addr0 := by
                      rcases hp with ⟨c, d, rfl | rfl⟩ | ⟨t1, rfl⟩
                      · exact (hAddrNeOther r' c d hrr).1.symm
                      · exact (hAddrNeOther r' c d hrr).2.symm
                      · exact (hAddrNeBS r' t1).symm
                    simp [inPlaceExtK27Launch, canonicalCellWrites, DistState.putCell, Function.update_of_ne hneP]
                  have hNextEq : ∀ pc', ((inPlaceExtK27Launch N C T).program (inPlaceK27NotifyAgent r')).next pc'
                      ((inPlaceExtK27Launch N C T).cells.put s.mem addr0 (.of .nat 0)) =
                      ((inPlaceExtK27Launch N C T).program (inPlaceK27NotifyAgent r')).next pc' s.mem := fun _ => rfl
                  cases hpc' : s.pc (inPlaceK27NotifyAgent r') with
                  | none =>
                    rw [hpc'] at hOld
                    refine ⟨hOld.1,
                      fun c hc d hd => ⟨by rw [hMemEq _ (Or.inl ⟨c, d, Or.inl rfl⟩)]; exact (hOld.2.1 c hc d hd).1,
                        by rw [hMemEq _ (Or.inl ⟨c, d, Or.inr rfl⟩)]; exact (hOld.2.1 c hc d hd).2⟩,
                      fun t1 ht1 n hn => by rw [hMemEq _ (Or.inr ⟨t1, rfl⟩)]; exact hOld.2.2 t1 ht1 n hn⟩
                  | some cur =>
                    rw [hpc'] at hOld
                    cases cur with
                    | ready pcr =>
                      cases pcr with
                      | notifyZero k1 =>
                        refine ⟨hOld.1, hOld.2.1, fun j hj => ?_, fun t1 ht1 => ?_⟩
                        · have hCell : (if j % 2 = 0 then extChannelHead (j / 2 / N) r' (j / 2 % N) else extChannelTail (j / 2 / N) r' (j / 2 % N)) ≠ addr0 := by
                            split_ifs
                            · exact (hAddrNeOther r' _ _ hrr).1.symm
                            · exact (hAddrNeOther r' _ _ hrr).2.symm
                          dsimp only [addr0, c0, d0, pair] at hCell
                          simpa [inPlaceExtK27Launch, canonicalCellWrites, DistState.putCell, Function.update_of_ne hCell] using hOld.2.2.1 j hj
                        · rw [hMemEq _ (Or.inr ⟨t1, rfl⟩)]; exact hOld.2.2.2 t1 ht1
                      | notifyBarrierWord t1 =>
                        refine ⟨hOld.1, hOld.2.1,
                          fun c hc d hd => ⟨by rw [hMemEq _ (Or.inl ⟨c, d, Or.inl rfl⟩)]; exact (hOld.2.2.1 c hc d hd).1,
                            by rw [hMemEq _ (Or.inl ⟨c, d, Or.inr rfl⟩)]; exact (hOld.2.2.1 c hc d hd).2⟩,
                          fun t2 ht2 n hn => by rw [hMemEq _ (Or.inr ⟨t2, rfl⟩)]; exact hOld.2.2.2.1 t2 ht2 n hn,
                          fun t2 hlo hhi => by rw [hMemEq _ (Or.inr ⟨t2, rfl⟩)]; exact hOld.2.2.2.2 t2 hlo hhi⟩
                      | notifyBarArrive | notifyBarWait | notifyDone =>
                        refine ⟨hOld.1,
                          fun c hc d hd => ⟨by rw [hMemEq _ (Or.inl ⟨c, d, Or.inl rfl⟩)]; exact (hOld.2.1 c hc d hd).1,
                            by rw [hMemEq _ (Or.inl ⟨c, d, Or.inr rfl⟩)]; exact (hOld.2.1 c hc d hd).2⟩,
                          fun t1 ht1 n hn => by rw [hMemEq _ (Or.inr ⟨t1, rfl⟩)]; exact hOld.2.2 t1 ht1 n hn⟩
                      | scanLoad _ _ | scanStore _ _ _ | scanDone => exact False.elim hOld
                    | waiting hw tlw kw =>
                      obtain ⟨rfl, pcw, hNw, hSw⟩ := hOld
                      refine ⟨rfl, pcw, by rw [hNextEq]; exact hNw, ?_⟩
                      cases pcw with
                      | notifyZero k1 =>
                        refine ⟨hSw.1, hSw.2.1, fun j hj => ?_, fun t1 ht1 => ?_⟩
                        · have hCell : (if j % 2 = 0 then extChannelHead (j / 2 / N) r' (j / 2 % N) else extChannelTail (j / 2 / N) r' (j / 2 % N)) ≠ addr0 := by
                            split_ifs
                            · exact (hAddrNeOther r' _ _ hrr).1.symm
                            · exact (hAddrNeOther r' _ _ hrr).2.symm
                          dsimp only [addr0, c0, d0, pair] at hCell
                          simpa [inPlaceExtK27Launch, canonicalCellWrites, DistState.putCell, Function.update_of_ne hCell] using hSw.2.2.1 j hj
                        · rw [hMemEq _ (Or.inr ⟨t1, rfl⟩)]; exact hSw.2.2.2 t1 ht1
                      | notifyBarrierWord t1 =>
                        refine ⟨hSw.1, hSw.2.1,
                          fun c hc d hd => ⟨by rw [hMemEq _ (Or.inl ⟨c, d, Or.inl rfl⟩)]; exact (hSw.2.2.1 c hc d hd).1,
                            by rw [hMemEq _ (Or.inl ⟨c, d, Or.inr rfl⟩)]; exact (hSw.2.2.1 c hc d hd).2⟩,
                          fun t2 ht2 n hn => by rw [hMemEq _ (Or.inr ⟨t2, rfl⟩)]; exact hSw.2.2.2.1 t2 ht2 n hn,
                          fun t2 hlo hhi => by rw [hMemEq _ (Or.inr ⟨t2, rfl⟩)]; exact hSw.2.2.2.2 t2 hlo hhi⟩
                      | notifyBarArrive | notifyBarWait =>
                        refine ⟨hSw.1,
                          fun c hc d hd => ⟨by rw [hMemEq _ (Or.inl ⟨c, d, Or.inl rfl⟩)]; exact (hSw.2.1 c hc d hd).1,
                            by rw [hMemEq _ (Or.inl ⟨c, d, Or.inr rfl⟩)]; exact (hSw.2.1 c hc d hd).2⟩,
                          fun t1 ht1 n hn => by rw [hMemEq _ (Or.inr ⟨t1, rfl⟩)]; exact hSw.2.2 t1 ht1 n hn⟩
                      | _ => exact False.elim hSw
              · intro r' c' d' hr' hc' hd'
                have hne : inPlaceK27ScanAgent r' c' d' ≠ inPlaceK27NotifyAgent r := inPlaceK27_agent_disjoint.symm
                have hOld := hInv.scan_ok r' c' d' hr' hc' hd'
                dsimp only at hOld
                simp only [Function.update_of_ne hne]
                have hSH : ∀ t', ((inPlaceExtK27Launch N C T).cells.put s.mem addr0 (.of .nat 0)).cell (extSendHeadAddr N r' t' d') =
                    s.mem.cell (extSendHeadAddr N r' t' d') := fun t' => by
                  simp [inPlaceExtK27Launch, canonicalCellWrites, DistState.putCell, Function.update_of_ne (Ne.symm (hAddrNeSH r' t' d'))]
                have hPres : ∀ rem lh, InPlaceScanStateOk N C T r' c' d' σ₀ s.mem rem lh →
                    InPlaceScanStateOk N C T r' c' d' σ₀ ((inPlaceExtK27Launch N C T).cells.put s.mem addr0 (.of .nat 0)) rem lh := by
                  intro rem lh hS
                  exact ⟨hS.1, fun t1 h1 h2 => (hSH t1).trans (hS.2.1 t1 h1 h2),
                    fun t1 h1 h2 => (hSH t1).trans (hS.2.2.1 t1 h1 h2), hS.2.2.2⟩
                cases hpc' : s.pc (inPlaceK27ScanAgent r' c' d') with
                | none => rw [hpc'] at hOld; exact hPres _ _ hOld
                | some cur =>
                  rw [hpc'] at hOld
                  cases cur with
                  | ready pcr =>
                    cases pcr with
                    | scanDone => exact hPres _ _ hOld
                    | scanLoad rem lh => exact ⟨hOld.1, hPres _ _ hOld.2⟩
                    | scanStore k lh val => exact ⟨hPres _ _ hOld.1, hOld.2⟩
                    | _ => exact False.elim hOld
                  | waiting hw tlw kw =>
                    obtain ⟨rfl, hDisj⟩ := hOld
                    refine ⟨rfl, ?_⟩
                    rcases hDisj with ⟨k, lh, rfl, rfl, hS⟩ | ⟨k, lh, val, rfl, rfl, hS, hV⟩
                    · exact Or.inl ⟨k, lh, rfl, rfl, hPres _ _ hS⟩
                    · exact Or.inr ⟨k, lh, val, rfl, rfl, hPres _ _ hS, hV⟩
          | notifyBarrierWord t0 =>
            have ht0 : t0 < N := hState.1
            simp only [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hr, ↓reduceIte, inPlaceK27NotifyNext,
              ht0, Next.emitGroup.injEq] at hNext
            obtain ⟨rfl, _, rfl⟩ := hNext
            cases hFire with
            | discardAdd _ _ _ _ old hRead =>
              let addr0 : Addr := ⟨.global r, ⟨"barrier_signal"⟩, t0⟩
              have hCellOld : s.mem.cell addr0 = .of .nat old := by
                simp only [Machine.count?] at hRead
                cases hC : s.mem.cell addr0 with
                | mk ty v =>
                  rw [hC] at hRead
                  cases ty <;> simp [MemCell.readAs] at hRead
                  subst hRead; rfl
              have hAddrOwn : InPlaceOwnerOk N C T (inPlaceK27NotifyAgent r) addr0 :=
                ⟨hr, Or.inr ⟨t0, ht0, rfl⟩⟩
              have hTrArr : ∀ a' p ag addr, Trace.arrivals (List.filterMap Occurrence.event?
                  (s.history ++ [.issued p ⟨ag, .bump ⟨.word addr, .add, 1, .atomic .sys .release⟩, .discardAddResult⟩])) a' notifyBarrierCounter =
                  s.trace.arrivals a' notifyBarrierCounter := fun _ _ _ _ =>
                inPlaceK27_arrivals_append_nonBump (fun _ _ h => by
                  simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at h
                  obtain ⟨_, rfl⟩ := h; simp [Event.bump?, notifyBarrierCounter])
              refine ⟨hInv.numRanks_eq, hInv.pending_nil, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
              · intro p hp
                have hne : p ≠ addr0 := by
                  intro hEq; subst hEq; exact hp (by simp [IsInPlaceK27WrittenRegion, addr0])
                dsimp only [addr0] at hne
                simpa [inPlaceExtK27Launch, canonicalCellWrites, DistState.putCell, Function.update_of_ne hne] using hInv.frame_other p hp
              · intro o ho p k m hAcc
                simp only [List.mem_append, List.mem_singleton] at ho
                rcases ho with ho | rfl
                · exact hInv.hist_owner o ho p k m hAcc
                · simp only [Occurrence.access, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hAcc
                  obtain ⟨_, rfl, _⟩ := hAcc
                  exact ⟨inPlaceK27NotifyAgent r, rfl, hAddrOwn⟩
              · intro o ho a' b hEv hBar
                simp only [List.mem_append, List.mem_singleton] at ho
                rcases ho with ho | rfl
                · exact hInv.hist_bar o ho a' b hEv hBar
                · simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq, Event.bump.injEq] at hEv
                  obtain ⟨_, rfl⟩ := hEv
                  simp [Counter.IsBarrier] at hBar
              · intro o ho a' c' cmp n m hEv
                simp only [List.mem_append, List.mem_singleton] at ho
                rcases ho with ho | rfl
                · exact hInv.hist_bar_wait o ho a' c' cmp n m hEv
                · simp [Occurrence.event?] at hEv
              · intro b hBN hBS
                simp only [Function.update_of_ne (hBN r hr)]
                exact hInv.pc_inactive b hBN hBS
              · intro r' hr'
                by_cases hrr : r' = r
                · subst hrr
                  dsimp only
                  simp only [Function.update_self, Machine.trace]
                  simp only [hTrArr]
                  have hCtrl : ∀ c < C, ∀ d < N,
                      ((inPlaceExtK27Launch N C T).cells.put s.mem addr0 (.of .nat (old + 1))).cell (extChannelHead c r' d) = .of .nat 0 ∧
                      ((inPlaceExtK27Launch N C T).cells.put s.mem addr0 (.of .nat (old + 1))).cell (extChannelTail c r' d) = .of .nat 0 := by
                    intro c hc d hd
                    exact ⟨by simp [inPlaceExtK27Launch, canonicalCellWrites, DistState.putCell, extChannelHead, addr0]; exact (hState.2.2.1 c hc d hd).1,
                           by simp [inPlaceExtK27Launch, canonicalCellWrites, DistState.putCell, extChannelTail, addr0]; exact (hState.2.2.1 c hc d hd).2⟩
                  have hBSUp : ∀ t1 < t0 + 1, ∀ n,
                      σ₀.cell ⟨.global r', ⟨"barrier_signal"⟩, t1⟩ = .of .nat n →
                      ((inPlaceExtK27Launch N C T).cells.put s.mem addr0 (.of .nat (old + 1))).cell ⟨.global r', ⟨"barrier_signal"⟩, t1⟩ = .of .nat (n + 1) := by
                    intro t1 ht1 n hn
                    by_cases hEq : t1 = t0
                    · subst hEq
                      have hOldEq : s.mem.cell addr0 = .of .nat n := (hState.2.2.2.2 t1 (Nat.le_refl _) ht0).trans hn
                      rw [hCellOld] at hOldEq
                      have hnEq : old = n := Option.some.inj (by simpa [MemCell.readAs, MemCell.of] using congrArg (fun c => c.readAs .nat) hOldEq)
                      subst hnEq
                      simp [inPlaceExtK27Launch, canonicalCellWrites, DistState.putCell, addr0]
                    · have hne : (⟨.global r', ⟨"barrier_signal"⟩, t1⟩ : Addr) ≠ addr0 := by simp [addr0, hEq]
                      simp only [inPlaceExtK27Launch, canonicalCellWrites, DistState.putCell, Function.update_of_ne hne]
                      exact hState.2.2.2.1 t1 (by omega) n hn
                  by_cases hNextT : t0 + 1 < N
                  · simp only [hNextT, ↓reduceIte]
                    refine ⟨trivial, hState.2.1, hCtrl, hBSUp, ?_⟩
                    intro t1 hlo hhi
                    have hne : (⟨.global r', ⟨"barrier_signal"⟩, t1⟩ : Addr) ≠ addr0 := by simp [addr0]; omega
                    dsimp only [addr0] at hne
                    simp only [inPlaceExtK27Launch, canonicalCellWrites, DistState.putCell, Function.update_of_ne hne]
                    exact hState.2.2.2.2 t1 (by omega) hhi
                  · simp only [hNextT, ↓reduceIte]
                    have hAll : t0 + 1 = N := by omega
                    exact ⟨hState.2.1, hCtrl, by rwa [hAll] at hBSUp⟩
                · have hne : inPlaceK27NotifyAgent r' ≠ inPlaceK27NotifyAgent r := fun h => hrr (inPlaceK27_notify_inj h)
                  have hOld := hInv.notify_ok r' hr'
                  dsimp only at hOld ⊢
                  simp only [Function.update_of_ne hne, Machine.trace]
                  simp only [hTrArr]
                  have hMemEq : ∀ p, (∃ c d, p = extChannelHead c r' d ∨ p = extChannelTail c r' d) ∨
                      (∃ t, p = ⟨.global r', ⟨"barrier_signal"⟩, t⟩) →
                      ((inPlaceExtK27Launch N C T).cells.put s.mem addr0 (.of .nat (old + 1))).cell p = s.mem.cell p := by
                    intro p hp
                    have hneP : p ≠ addr0 := by
                      rcases hp with ⟨c, d, rfl | rfl⟩ | ⟨t1, rfl⟩
                      · simp [extChannelHead, addr0]
                      · simp [extChannelTail, addr0]
                      · simp [addr0, hrr]
                    simp [inPlaceExtK27Launch, canonicalCellWrites, DistState.putCell, Function.update_of_ne hneP]
                  cases hpc' : s.pc (inPlaceK27NotifyAgent r') with
                  | none =>
                    rw [hpc'] at hOld
                    refine ⟨hOld.1,
                      fun c hc d hd => ⟨by rw [hMemEq _ (Or.inl ⟨c, d, Or.inl rfl⟩)]; exact (hOld.2.1 c hc d hd).1,
                        by rw [hMemEq _ (Or.inl ⟨c, d, Or.inr rfl⟩)]; exact (hOld.2.1 c hc d hd).2⟩,
                      fun t1 ht1 n hn => by rw [hMemEq _ (Or.inr ⟨t1, rfl⟩)]; exact hOld.2.2 t1 ht1 n hn⟩
                  | some cur =>
                    rw [hpc'] at hOld
                    cases cur with
                    | ready pcr =>
                      cases pcr with
                      | notifyZero k1 =>
                        refine ⟨hOld.1, hOld.2.1, fun j hj => ?_, fun t1 ht1 => ?_⟩
                        · have hCell : (if j % 2 = 0 then extChannelHead (j / 2 / N) r' (j / 2 % N) else extChannelTail (j / 2 / N) r' (j / 2 % N)) ≠ addr0 := by
                            split_ifs <;> simp [extChannelHead, extChannelTail, addr0]
                          dsimp only [addr0] at hCell
                          simpa [inPlaceExtK27Launch, canonicalCellWrites, DistState.putCell, Function.update_of_ne hCell] using hOld.2.2.1 j hj
                        · rw [hMemEq _ (Or.inr ⟨t1, rfl⟩)]; exact hOld.2.2.2 t1 ht1
                      | notifyBarrierWord t1 =>
                        refine ⟨hOld.1, hOld.2.1,
                          fun c hc d hd => ⟨by rw [hMemEq _ (Or.inl ⟨c, d, Or.inl rfl⟩)]; exact (hOld.2.2.1 c hc d hd).1,
                            by rw [hMemEq _ (Or.inl ⟨c, d, Or.inr rfl⟩)]; exact (hOld.2.2.1 c hc d hd).2⟩,
                          fun t2 ht2 n hn => by rw [hMemEq _ (Or.inr ⟨t2, rfl⟩)]; exact hOld.2.2.2.1 t2 ht2 n hn,
                          fun t2 hlo hhi => by rw [hMemEq _ (Or.inr ⟨t2, rfl⟩)]; exact hOld.2.2.2.2 t2 hlo hhi⟩
                      | notifyBarArrive | notifyBarWait | notifyDone =>
                        refine ⟨hOld.1,
                          fun c hc d hd => ⟨by rw [hMemEq _ (Or.inl ⟨c, d, Or.inl rfl⟩)]; exact (hOld.2.1 c hc d hd).1,
                            by rw [hMemEq _ (Or.inl ⟨c, d, Or.inr rfl⟩)]; exact (hOld.2.1 c hc d hd).2⟩,
                          fun t1 ht1 n hn => by rw [hMemEq _ (Or.inr ⟨t1, rfl⟩)]; exact hOld.2.2 t1 ht1 n hn⟩
                      | _ => exact False.elim hOld
                    | waiting hw tlw kw =>
                      obtain ⟨rfl, pcw, hNw, hSw⟩ := hOld
                      refine ⟨rfl, pcw, hNw, ?_⟩
                      cases pcw with
                      | notifyZero k1 =>
                        refine ⟨hSw.1, hSw.2.1, fun j hj => ?_, fun t1 ht1 => ?_⟩
                        · have hCell : (if j % 2 = 0 then extChannelHead (j / 2 / N) r' (j / 2 % N) else extChannelTail (j / 2 / N) r' (j / 2 % N)) ≠ addr0 := by
                            split_ifs <;> simp [extChannelHead, extChannelTail, addr0]
                          dsimp only [addr0] at hCell
                          simpa [inPlaceExtK27Launch, canonicalCellWrites, DistState.putCell, Function.update_of_ne hCell] using hSw.2.2.1 j hj
                        · rw [hMemEq _ (Or.inr ⟨t1, rfl⟩)]; exact hSw.2.2.2 t1 ht1
                      | notifyBarrierWord t1 =>
                        refine ⟨hSw.1, hSw.2.1,
                          fun c hc d hd => ⟨by rw [hMemEq _ (Or.inl ⟨c, d, Or.inl rfl⟩)]; exact (hSw.2.2.1 c hc d hd).1,
                            by rw [hMemEq _ (Or.inl ⟨c, d, Or.inr rfl⟩)]; exact (hSw.2.2.1 c hc d hd).2⟩,
                          fun t2 ht2 n hn => by rw [hMemEq _ (Or.inr ⟨t2, rfl⟩)]; exact hSw.2.2.2.1 t2 ht2 n hn,
                          fun t2 hlo hhi => by rw [hMemEq _ (Or.inr ⟨t2, rfl⟩)]; exact hSw.2.2.2.2 t2 hlo hhi⟩
                      | notifyBarArrive | notifyBarWait =>
                        refine ⟨hSw.1,
                          fun c hc d hd => ⟨by rw [hMemEq _ (Or.inl ⟨c, d, Or.inl rfl⟩)]; exact (hSw.2.1 c hc d hd).1,
                            by rw [hMemEq _ (Or.inl ⟨c, d, Or.inr rfl⟩)]; exact (hSw.2.1 c hc d hd).2⟩,
                          fun t1 ht1 n hn => by rw [hMemEq _ (Or.inr ⟨t1, rfl⟩)]; exact hSw.2.2 t1 ht1 n hn⟩
                      | _ => exact False.elim hSw
              · intro r' c' d' hr' hc' hd'
                have hne : inPlaceK27ScanAgent r' c' d' ≠ inPlaceK27NotifyAgent r := inPlaceK27_agent_disjoint.symm
                have hOld := hInv.scan_ok r' c' d' hr' hc' hd'
                dsimp only at hOld
                simp only [Function.update_of_ne hne]
                have hSH : ∀ t', ((inPlaceExtK27Launch N C T).cells.put s.mem addr0 (.of .nat (old + 1))).cell (extSendHeadAddr N r' t' d') =
                    s.mem.cell (extSendHeadAddr N r' t' d') := fun t' => by
                  simp [inPlaceExtK27Launch, canonicalCellWrites, DistState.putCell, extSendHeadAddr, addr0]
                have hPres : ∀ rem lh, InPlaceScanStateOk N C T r' c' d' σ₀ s.mem rem lh →
                    InPlaceScanStateOk N C T r' c' d' σ₀ ((inPlaceExtK27Launch N C T).cells.put s.mem addr0 (.of .nat (old + 1))) rem lh :=
                  fun _ _ hS => ⟨hS.1, fun t1 h1 h2 => (hSH t1).trans (hS.2.1 t1 h1 h2),
                    fun t1 h1 h2 => (hSH t1).trans (hS.2.2.1 t1 h1 h2), hS.2.2.2⟩
                cases hpc' : s.pc (inPlaceK27ScanAgent r' c' d') with
                | none => rw [hpc'] at hOld; exact hPres _ _ hOld
                | some cur =>
                  rw [hpc'] at hOld
                  cases cur with
                  | ready pcr =>
                    cases pcr with
                    | scanDone => exact hPres _ _ hOld
                    | scanLoad rem lh => exact ⟨hOld.1, hPres _ _ hOld.2⟩
                    | scanStore k lh val => exact ⟨hPres _ _ hOld.1, hOld.2⟩
                    | _ => exact False.elim hOld
                  | waiting hw tlw kw =>
                    obtain ⟨rfl, hDisj⟩ := hOld
                    refine ⟨rfl, ?_⟩
                    rcases hDisj with ⟨k, lh, rfl, rfl, hS⟩ | ⟨k, lh, val, rfl, rfl, hS, hV⟩
                    · exact Or.inl ⟨k, lh, rfl, rfl, hPres _ _ hS⟩
                    · exact Or.inr ⟨k, lh, val, rfl, rfl, hPres _ _ hS, hV⟩
          | notifyBarArrive =>
            simp only [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hr, ↓reduceIte, inPlaceK27NotifyNext,
              Next.emitGroup.injEq] at hNext
            obtain ⟨rfl, _, rfl⟩ := hNext
            cases hFire with
            | bump _ _ old _ =>
              have hMemSame : bumpMem canonicalCellWrites s.mem ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩ old = s.mem := rfl
              have hTrArrSelf : ∀ p, Trace.arrivals (List.filterMap Occurrence.event?
                  (s.history ++ [.issued p ⟨.group ⟨r, [0]⟩ 0, .bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩, .noValue⟩])) (inPlaceK27NotifyAgent r) notifyBarrierCounter =
                  s.trace.arrivals (inPlaceK27NotifyAgent r) notifyBarrierCounter + 1 := fun _ =>
                inPlaceK27_arrivals_append_selfBump (by simp [Event.bump?])
              have hTrArrOther : ∀ r', r' ≠ r → ∀ p,
                  Trace.arrivals (List.filterMap Occurrence.event?
                    (s.history ++ [.issued p ⟨.group ⟨r, [0]⟩ 0, .bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩, .noValue⟩])) (inPlaceK27NotifyAgent r') notifyBarrierCounter =
                  s.trace.arrivals (inPlaceK27NotifyAgent r') notifyBarrierCounter := fun r' hne _ =>
                inPlaceK27_arrivals_append_nonBump (fun _ _ h => by
                  simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at h
                  obtain ⟨rfl, rfl⟩ := h
                  rintro ⟨hEq, _⟩
                  exact hne (inPlaceK27_notify_inj hEq).symm)
              refine ⟨hInv.numRanks_eq, hInv.pending_nil, hInv.frame_other, ?_, ?_, ?_, ?_, ?_, ?_⟩
              · intro o ho p k m hAcc
                simp only [List.mem_append, List.mem_singleton] at ho
                rcases ho with ho | rfl
                · exact hInv.hist_owner o ho p k m hAcc
                · simp [Occurrence.access, Event.accesses, Bump.accesses, notifyBarrierCounter] at hAcc
              · intro o ho a' b hEv hBar
                simp only [List.mem_append, List.mem_singleton] at ho
                rcases ho with ho | rfl
                · exact hInv.hist_bar o ho a' b hEv hBar
                · simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq, Event.bump.injEq] at hEv
                  obtain ⟨rfl, rfl⟩ := hEv
                  exact ⟨rfl, r, hr, rfl⟩
              · intro o ho a' c' cmp n m hEv
                simp only [List.mem_append, List.mem_singleton] at ho
                rcases ho with ho | rfl
                · exact hInv.hist_bar_wait o ho a' c' cmp n m hEv
                · simp [Occurrence.event?] at hEv
              · intro b hBN hBS
                simp only [Function.update_of_ne (hBN r hr)]
                exact hInv.pc_inactive b hBN hBS
              · intro r' hr'
                by_cases hrr : r' = r
                · subst hrr
                  dsimp only
                  simp only [Function.update_self, Machine.trace]
                  simp only [hTrArrSelf]
                  exact ⟨by rw [hState.1], hState.2.1, hState.2.2⟩
                · have hne : inPlaceK27NotifyAgent r' ≠ inPlaceK27NotifyAgent r := fun h => hrr (inPlaceK27_notify_inj h)
                  have hOld := hInv.notify_ok r' hr'
                  dsimp only at hOld ⊢
                  simp only [Function.update_of_ne hne, Machine.trace]
                  simp only [hTrArrOther r' hrr]
                  exact hOld
              · intro r' c' d' hr' hc' hd'
                have hne : inPlaceK27ScanAgent r' c' d' ≠ inPlaceK27NotifyAgent r := inPlaceK27_agent_disjoint.symm
                simpa only [Function.update_of_ne hne] using hInv.scan_ok r' c' d' hr' hc' hd'
          | notifyBarWait =>
            simp only [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hr, ↓reduceIte, inPlaceK27NotifyNext,
              repairedInPlaceK27Variant, Next.emitGroup.injEq] at hNext
            obtain ⟨rfl, _, rfl⟩ := hNext
            cases hFire with
            | wait =>
              have hTrArr : ∀ a' p ag m, Trace.arrivals (List.filterMap Occurrence.event?
                  (s.history ++ [.issued p ⟨ag, .wait notifyBarrierCounter .ge N m, .noValue⟩])) a' notifyBarrierCounter =
                  s.trace.arrivals a' notifyBarrierCounter := fun _ _ _ _ =>
                inPlaceK27_arrivals_append_nonBump (fun _ _ h => by
                  simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at h
                  obtain ⟨_, rfl⟩ := h; simp [Event.bump?])
              refine ⟨hInv.numRanks_eq, hInv.pending_nil, hInv.frame_other, ?_, ?_, ?_, ?_, ?_, ?_⟩
              · intro o ho p k m hAcc
                simp only [List.mem_append, List.mem_singleton] at ho
                rcases ho with ho | rfl
                · exact hInv.hist_owner o ho p k m hAcc
                · simp [Occurrence.access, Event.accesses, notifyBarrierCounter] at hAcc
              · intro o ho a' b hEv hBar
                simp only [List.mem_append, List.mem_singleton] at ho
                rcases ho with ho | rfl
                · exact hInv.hist_bar o ho a' b hEv hBar
                · simp [Occurrence.event?] at hEv
              · intro o ho a' c' cmp n m hEv
                simp only [List.mem_append, List.mem_singleton] at ho
                rcases ho with ho | rfl
                · exact hInv.hist_bar_wait o ho a' c' cmp n m hEv
                · simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq, Event.wait.injEq] at hEv
                  obtain ⟨rfl, rfl, rfl, rfl, _⟩ := hEv
                  exact ⟨rfl, rfl, rfl, r, hr, rfl⟩
              · intro b hBN hBS
                simp only [Function.update_of_ne (hBN r hr)]
                exact hInv.pc_inactive b hBN hBS
              · intro r' hr'
                by_cases hrr : r' = r
                · subst hrr
                  dsimp only
                  simp only [Function.update_self, Machine.trace]
                  simp only [hTrArr]
                  exact ⟨hState.1, hState.2.1, hState.2.2⟩
                · have hne : inPlaceK27NotifyAgent r' ≠ inPlaceK27NotifyAgent r := fun h => hrr (inPlaceK27_notify_inj h)
                  have hOld := hInv.notify_ok r' hr'
                  dsimp only at hOld ⊢
                  simp only [Function.update_of_ne hne, Machine.trace]
                  simp only [hTrArr]
                  exact hOld
              · intro r' c' d' hr' hc' hd'
                have hne : inPlaceK27ScanAgent r' c' d' ≠ inPlaceK27NotifyAgent r := inPlaceK27_agent_disjoint.symm
                simpa only [Function.update_of_ne hne] using hInv.scan_ok r' c' d' hr' hc' hd'
          | _ => exact False.elim hState
    · by_cases hSc : ∃ r c d, r < N ∧ c < C ∧ d < N ∧ a = inPlaceK27ScanAgent r c d
      · obtain ⟨r, c, d, hr, hc, hd, rfl⟩ := hSc
        have hSok := hInv.scan_ok r c d hr hc hd
        simp only [atPC] at hSok
        obtain ⟨rfl, hDisj⟩ := hSok
        cases hFG with
        | cons _ _ _ hFire hRest =>
          cases hRest with
          | nil =>
            rcases hDisj with ⟨k, lh, rfl, rfl, hS⟩ | ⟨k, lh, val, rfl, rfl, hS, hV⟩
            · -- Load step (`scanLoad (k + 1) lh → scanStore k lh val`)
              cases hFire with
              | load =>
                let lo := extChTokenStart C T c
                let hi := extChTokenEnd C T c
                have hkHi : lo + k < hi := by have := hS.1; omega
                have hCellEq : s.mem.cell (extSendHeadAddr N r (lo + k) d) =
                    σ₀.cell (extSendHeadAddr N r (lo + k) d) :=
                  hS.2.1 (lo + k) (Nat.le_add_right _ _) (by omega)
                have hValEq : readIntCellOpt (some (s.mem.cell (extSendHeadAddr N r (lo + k) d))) =
                    ParametricS4.readIntCell (σ₀.cell (extSendHeadAddr N r (lo + k) d)) := by
                  rw [hCellEq]; rfl
                have hTrArr : ∀ a' p ag addr, Trace.arrivals (List.filterMap Occurrence.event?
                    (s.history ++ [.issued p ⟨ag, .access .load addr .plain, .noValue⟩])) a' notifyBarrierCounter =
                    s.trace.arrivals a' notifyBarrierCounter := fun _ _ _ _ =>
                  inPlaceK27_arrivals_append_nonBump (fun _ _ h => by
                    simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at h
                    obtain ⟨_, rfl⟩ := h; simp [Event.bump?])
                refine ⟨hInv.numRanks_eq, hInv.pending_nil, hInv.frame_other, ?_, ?_, ?_, ?_, ?_, ?_⟩
                · intro o ho p k' m hAcc
                  simp only [List.mem_append, List.mem_singleton] at ho
                  rcases ho with ho | rfl
                  · exact hInv.hist_owner o ho p k' m hAcc
                  · simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hAcc
                    obtain ⟨_, rfl, _⟩ := hAcc
                    exact ⟨inPlaceK27ScanAgent r c d, rfl, ⟨Nat.succ_pos _, hr, hc, hd, lo + k, Nat.le_add_right _ _, hkHi, rfl⟩⟩
                · intro o ho a' b hEv hBar
                  simp only [List.mem_append, List.mem_singleton] at ho
                  rcases ho with ho | rfl
                  · exact hInv.hist_bar o ho a' b hEv hBar
                  · simp [Occurrence.event?] at hEv
                · intro o ho a' c' cmp n m hEv
                  simp only [List.mem_append, List.mem_singleton] at ho
                  rcases ho with ho | rfl
                  · exact hInv.hist_bar_wait o ho a' c' cmp n m hEv
                  · simp [Occurrence.event?] at hEv
                · intro b hBN hBS
                  simp only [Function.update_of_ne (hBS r c d hr hc hd)]
                  exact hInv.pc_inactive b hBN hBS
                · intro r' hr'
                  have hne : inPlaceK27NotifyAgent r' ≠ inPlaceK27ScanAgent r c d := inPlaceK27_agent_disjoint
                  have hOld := hInv.notify_ok r' hr'
                  dsimp only at hOld ⊢
                  simp only [Function.update_of_ne hne, Machine.trace]
                  simp only [hTrArr]
                  exact hOld
                · intro r' c' d' hr' hc' hd'
                  by_cases hEqA : inPlaceK27ScanAgent r' c' d' = inPlaceK27ScanAgent r c d
                  · obtain ⟨rfl, rfl, rfl⟩ := inPlaceK27_scan_inj hEqA
                    simp only [Function.update_self, List.head?_cons, Option.join_some]
                    exact ⟨hS, hValEq⟩
                  · simpa only [Function.update_of_ne hEqA] using hInv.scan_ok r' c' d' hr' hc' hd'
            · -- Store step (`scanStore k lh val → scanLoad k nextLH` or `scanDone`)
              cases hFire with
              | store =>
                let lo := extChTokenStart C T c
                let hi := extChTokenEnd C T c
                let sh0 := fun t' => ParametricS4.readIntCell (σ₀.cell (extSendHeadAddr N r t' d))
                let outVal : Int := if 0 ≤ val then val else -(lh : Int) - 1
                let nextLH : Nat := if 0 ≤ val then val.toNat else lh
                let addr0 := extSendHeadAddr N r (lo + k) d
                have hkHi : lo + k < hi := by have := hS.1; omega
                have hStepSpec := scanGo_step_inv (lo := lo) (k := k) (lh := lh) (sh := sh0)
                have hValOut : outVal = (extK27ChannelScanGo lo (hi - lo) k27Sentinel sh0).2 (lo + k) := by
                  have h1 : (extK27ChannelScanGo lo (k + 1) lh sh0).2 (lo + k) = outVal := by
                    simpa [outVal, hV, sh0] using hStepSpec.1
                  exact h1.symm.trans (hS.2.2.2 (lo + k) (Nat.le_add_right _ _) (by omega))
                have hNextS : InPlaceScanStateOk N C T r c d σ₀
                    ((inPlaceExtK27Launch N C T).cells.put s.mem addr0 (.of .int outVal)) k nextLH := by
                  refine ⟨by have := hS.1; omega, ?_, ?_, ?_⟩
                  · intro t1 h1 h2
                    have hne : extSendHeadAddr N r t1 d ≠ addr0 := by
                      intro hEq
                      obtain ⟨_, ht, _⟩ := extSendHeadAddr_inj_inPlace hd hd hEq
                      omega
                    simp only [inPlaceExtK27Launch, canonicalCellWrites, DistState.putCell, Function.update_of_ne hne]
                    exact hS.2.1 t1 h1 (by omega)
                  · intro t1 h1 h2
                    by_cases hEq : t1 = lo + k
                    · subst hEq
                      simp only [inPlaceExtK27Launch, canonicalCellWrites, DistState.putCell, addr0, Function.update_self]
                      exact congrArg (MemCell.of .int) hValOut
                    · have hne : extSendHeadAddr N r t1 d ≠ addr0 := by
                        intro hEqA
                        obtain ⟨_, ht, _⟩ := extSendHeadAddr_inj_inPlace hd hd hEqA
                        exact hEq ht
                      simp only [inPlaceExtK27Launch, canonicalCellWrites, DistState.putCell, Function.update_of_ne hne]
                      exact hS.2.2.1 t1 (by omega) h2
                  · intro t1 h1 h2
                    have hStep2 : (extK27ChannelScanGo lo k nextLH sh0).2 t1 =
                        (extK27ChannelScanGo lo (k + 1) lh sh0).2 t1 := by
                      simpa [nextLH, hV, sh0] using hStepSpec.2 t1 h1 h2
                    exact hStep2.trans (hS.2.2.2 t1 h1 (by omega))
                have hTrArr : ∀ a' p ag addr v, Trace.arrivals (List.filterMap Occurrence.event?
                    (s.history ++ [.issued p ⟨ag, .access .store addr .plain, .store v⟩])) a' notifyBarrierCounter =
                    s.trace.arrivals a' notifyBarrierCounter := fun _ _ _ _ _ =>
                  inPlaceK27_arrivals_append_nonBump (fun _ _ h => by
                    simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at h
                    obtain ⟨_, rfl⟩ := h; simp [Event.bump?])
                refine ⟨hInv.numRanks_eq, hInv.pending_nil, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
                · intro p hp
                  have hne : p ≠ extSendHeadAddr N r (extChTokenStart C T c + k) d := by
                    intro hEq; subst hEq; exact hp (by simp [IsInPlaceK27WrittenRegion, extSendHeadAddr])
                  simpa [inPlaceExtK27Launch, canonicalCellWrites, DistState.putCell, Function.update_of_ne hne] using hInv.frame_other p hp
                · intro o ho p k' m hAcc
                  simp only [List.mem_append, List.mem_singleton] at ho
                  rcases ho with ho | rfl
                  · exact hInv.hist_owner o ho p k' m hAcc
                  · simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hAcc
                    obtain ⟨_, rfl, _⟩ := hAcc
                    exact ⟨inPlaceK27ScanAgent r c d, rfl, ⟨Nat.succ_pos _, hr, hc, hd, lo + k, Nat.le_add_right _ _, hkHi, rfl⟩⟩
                · intro o ho a' b hEv hBar
                  simp only [List.mem_append, List.mem_singleton] at ho
                  rcases ho with ho | rfl
                  · exact hInv.hist_bar o ho a' b hEv hBar
                  · simp [Occurrence.event?] at hEv
                · intro o ho a' c' cmp n m hEv
                  simp only [List.mem_append, List.mem_singleton] at ho
                  rcases ho with ho | rfl
                  · exact hInv.hist_bar_wait o ho a' c' cmp n m hEv
                  · simp [Occurrence.event?] at hEv
                · intro b hBN hBS
                  simp only [Function.update_of_ne (hBS r c d hr hc hd)]
                  exact hInv.pc_inactive b hBN hBS
                · intro r' hr'
                  have hne : inPlaceK27NotifyAgent r' ≠ inPlaceK27ScanAgent r c d := inPlaceK27_agent_disjoint
                  have hOld := hInv.notify_ok r' hr'
                  dsimp only at hOld ⊢
                  simp only [Function.update_of_ne hne, Machine.trace]
                  simp only [hTrArr]
                  have hMemEq : ∀ p, (∃ c1 d1, p = extChannelHead c1 r' d1 ∨ p = extChannelTail c1 r' d1) ∨
                      (∃ t1, p = ⟨.global r', ⟨"barrier_signal"⟩, t1⟩) →
                      ((inPlaceExtK27Launch N C T).cells.put s.mem addr0 (.of .int outVal)).cell p = s.mem.cell p := by
                    intro p hp
                    have hneP : p ≠ addr0 := by
                      rcases hp with ⟨c1, d1, rfl | rfl⟩ | ⟨t1, rfl⟩ <;>
                        simp [extChannelHead, extChannelTail, addr0, extSendHeadAddr]
                    simp [inPlaceExtK27Launch, canonicalCellWrites, DistState.putCell, Function.update_of_ne hneP]
                  cases hpc' : s.pc (inPlaceK27NotifyAgent r') with
                  | none =>
                    rw [hpc'] at hOld
                    refine ⟨hOld.1,
                      fun c1 hc1 d1 hd1 => ⟨by rw [hMemEq _ (Or.inl ⟨c1, d1, Or.inl rfl⟩)]; exact (hOld.2.1 c1 hc1 d1 hd1).1,
                        by rw [hMemEq _ (Or.inl ⟨c1, d1, Or.inr rfl⟩)]; exact (hOld.2.1 c1 hc1 d1 hd1).2⟩,
                      fun t1 ht1 n hn => by rw [hMemEq _ (Or.inr ⟨t1, rfl⟩)]; exact hOld.2.2 t1 ht1 n hn⟩
                  | some cur =>
                    rw [hpc'] at hOld
                    cases cur with
                    | ready pcr =>
                      cases pcr with
                      | notifyZero k1 =>
                        refine ⟨hOld.1, hOld.2.1, fun j hj => ?_, fun t1 ht1 => ?_⟩
                        · have hCell : (if j % 2 = 0 then extChannelHead (j / 2 / N) r' (j / 2 % N) else extChannelTail (j / 2 / N) r' (j / 2 % N)) ≠ addr0 := by
                            split_ifs <;> simp [extChannelHead, extChannelTail, addr0, extSendHeadAddr]
                          dsimp only [addr0, lo] at hCell
                          simpa [inPlaceExtK27Launch, canonicalCellWrites, DistState.putCell, Function.update_of_ne hCell] using hOld.2.2.1 j hj
                        · rw [hMemEq _ (Or.inr ⟨t1, rfl⟩)]; exact hOld.2.2.2 t1 ht1
                      | notifyBarrierWord t1 =>
                        refine ⟨hOld.1, hOld.2.1,
                          fun c1 hc1 d1 hd1 => ⟨by rw [hMemEq _ (Or.inl ⟨c1, d1, Or.inl rfl⟩)]; exact (hOld.2.2.1 c1 hc1 d1 hd1).1,
                            by rw [hMemEq _ (Or.inl ⟨c1, d1, Or.inr rfl⟩)]; exact (hOld.2.2.1 c1 hc1 d1 hd1).2⟩,
                          fun t2 ht2 n hn => by rw [hMemEq _ (Or.inr ⟨t2, rfl⟩)]; exact hOld.2.2.2.1 t2 ht2 n hn,
                          fun t2 hlo hhi => by rw [hMemEq _ (Or.inr ⟨t2, rfl⟩)]; exact hOld.2.2.2.2 t2 hlo hhi⟩
                      | notifyBarArrive | notifyBarWait | notifyDone =>
                        refine ⟨hOld.1,
                          fun c1 hc1 d1 hd1 => ⟨by rw [hMemEq _ (Or.inl ⟨c1, d1, Or.inl rfl⟩)]; exact (hOld.2.1 c1 hc1 d1 hd1).1,
                            by rw [hMemEq _ (Or.inl ⟨c1, d1, Or.inr rfl⟩)]; exact (hOld.2.1 c1 hc1 d1 hd1).2⟩,
                          fun t1 ht1 n hn => by rw [hMemEq _ (Or.inr ⟨t1, rfl⟩)]; exact hOld.2.2 t1 ht1 n hn⟩
                      | _ => exact False.elim hOld
                    | waiting hw tlw kw =>
                      obtain ⟨rfl, pcw, hNw, hSw⟩ := hOld
                      refine ⟨rfl, pcw, hNw, ?_⟩
                      cases pcw with
                      | notifyZero k1 =>
                        refine ⟨hSw.1, hSw.2.1, fun j hj => ?_, fun t1 ht1 => ?_⟩
                        · have hCell : (if j % 2 = 0 then extChannelHead (j / 2 / N) r' (j / 2 % N) else extChannelTail (j / 2 / N) r' (j / 2 % N)) ≠ addr0 := by
                            split_ifs <;> simp [extChannelHead, extChannelTail, addr0, extSendHeadAddr]
                          dsimp only [addr0, lo] at hCell
                          simpa [inPlaceExtK27Launch, canonicalCellWrites, DistState.putCell, Function.update_of_ne hCell] using hSw.2.2.1 j hj
                        · rw [hMemEq _ (Or.inr ⟨t1, rfl⟩)]; exact hSw.2.2.2 t1 ht1
                      | notifyBarrierWord t1 =>
                        refine ⟨hSw.1, hSw.2.1,
                          fun c1 hc1 d1 hd1 => ⟨by rw [hMemEq _ (Or.inl ⟨c1, d1, Or.inl rfl⟩)]; exact (hSw.2.2.1 c1 hc1 d1 hd1).1,
                            by rw [hMemEq _ (Or.inl ⟨c1, d1, Or.inr rfl⟩)]; exact (hSw.2.2.1 c1 hc1 d1 hd1).2⟩,
                          fun t2 ht2 n hn => by rw [hMemEq _ (Or.inr ⟨t2, rfl⟩)]; exact hSw.2.2.2.1 t2 ht2 n hn,
                          fun t2 hlo hhi => by rw [hMemEq _ (Or.inr ⟨t2, rfl⟩)]; exact hSw.2.2.2.2 t2 hlo hhi⟩
                      | notifyBarArrive | notifyBarWait =>
                        refine ⟨hSw.1,
                          fun c1 hc1 d1 hd1 => ⟨by rw [hMemEq _ (Or.inl ⟨c1, d1, Or.inl rfl⟩)]; exact (hSw.2.1 c1 hc1 d1 hd1).1,
                            by rw [hMemEq _ (Or.inl ⟨c1, d1, Or.inr rfl⟩)]; exact (hSw.2.1 c1 hc1 d1 hd1).2⟩,
                          fun t1 ht1 n hn => by rw [hMemEq _ (Or.inr ⟨t1, rfl⟩)]; exact hSw.2.2 t1 ht1 n hn⟩
                      | _ => exact False.elim hSw
                · intro r' c' d' hr' hc' hd'
                  by_cases hEqA : inPlaceK27ScanAgent r' c' d' = inPlaceK27ScanAgent r c d
                  · obtain ⟨rfl, rfl, rfl⟩ := inPlaceK27_scan_inj hEqA
                    dsimp only
                    simp only [Function.update_self]
                    by_cases hk0 : k = 0
                    · simp only [hk0, ↓reduceIte]
                      subst hk0
                      exact ⟨hNextS.1, fun t1 h1 h2 => by omega, by simpa [Nat.add_zero] using hNextS.2.2.1, fun t1 h1 h2 => by omega⟩
                    · simp only [hk0, ↓reduceIte]
                      exact ⟨Nat.pos_of_ne_zero hk0, hNextS⟩
                  · have hOld := hInv.scan_ok r' c' d' hr' hc' hd'
                    dsimp only at hOld
                    simp only [Function.update_of_ne hEqA]
                    have hSH : ∀ t', extChTokenStart C T c' ≤ t' → t' < extChTokenEnd C T c' →
                        ((inPlaceExtK27Launch N C T).cells.put s.mem addr0 (.of .int outVal)).cell (extSendHeadAddr N r' t' d') =
                        s.mem.cell (extSendHeadAddr N r' t' d') := by
                      intro t' h1 h2
                      have hneP : extSendHeadAddr N r' t' d' ≠ addr0 := by
                        intro hEqP
                        obtain ⟨rfl, rfl, rfl⟩ := extSendHeadAddr_inj_inPlace hd' hd hEqP
                        have hcEq := extChToken_disjoint h1 h2 (Nat.le_add_right _ _) hkHi
                        subst hcEq; exact hEqA rfl
                      simp [inPlaceExtK27Launch, canonicalCellWrites, DistState.putCell, Function.update_of_ne hneP]
                    have hPres : ∀ rem lh, InPlaceScanStateOk N C T r' c' d' σ₀ s.mem rem lh →
                        InPlaceScanStateOk N C T r' c' d' σ₀ ((inPlaceExtK27Launch N C T).cells.put s.mem addr0 (.of .int outVal)) rem lh := by
                      intro rem lh hS'
                      refine ⟨hS'.1, fun t1 h1 h2 => ?_, fun t1 h1 h2 => ?_, hS'.2.2.2⟩
                      · have hltHi : t1 < extChTokenEnd C T c' := by have := hS'.1; omega
                        exact (hSH t1 h1 hltHi).trans (hS'.2.1 t1 h1 h2)
                      · exact (hSH t1 (by omega) h2).trans (hS'.2.2.1 t1 h1 h2)
                    cases hpc' : s.pc (inPlaceK27ScanAgent r' c' d') with
                    | none => rw [hpc'] at hOld; exact hPres _ _ hOld
                    | some cur =>
                      rw [hpc'] at hOld
                      cases cur with
                      | ready pcr =>
                        cases pcr with
                        | scanDone => exact hPres _ _ hOld
                        | scanLoad rem lh => exact ⟨hOld.1, hPres _ _ hOld.2⟩
                        | scanStore k' lh' val' => exact ⟨hPres _ _ hOld.1, hOld.2⟩
                        | _ => exact False.elim hOld
                      | waiting hw tlw kw =>
                        obtain ⟨rfl, hDisj'⟩ := hOld
                        refine ⟨rfl, ?_⟩
                        rcases hDisj' with ⟨k', lh', rfl, rfl, hS'⟩ | ⟨k', lh', val', rfl, rfl, hS', hV'⟩
                        · exact Or.inl ⟨k', lh', rfl, rfl, hPres _ _ hS'⟩
                        · exact Or.inr ⟨k', lh', val', rfl, rfl, hPres _ _ hS', hV'⟩
      · have hInact := hInv.pc_inactive a (fun r hr hEq => hNot ⟨r, hr, hEq⟩)
          (fun r c d hr hc hd hEq => hSc ⟨r, c, d, hr, hc, hd, hEq⟩)
        rw [hInact] at atPC; cases atPC
  | @deliver pre post o b old outstanding _ _ _ _ _ _ =>
    rw [hInv.pending_nil] at outstanding
    cases pre with
    | nil => cases outstanding
    | cons _ _ => cases outstanding

private theorem inPlaceK27_inv_run {N C T : Nat} {σ₀ : DistState} {sched : Schedule} {f : Config InPlaceK27PC}
    (hRun : Run (inPlaceExtK27Launch N C T) ((inPlaceExtK27Launch N C T).initial σ₀) sched f) :
    InPlaceK27Inv N C T σ₀ f := by
  have hAux : ∀ {s g : Config InPlaceK27PC} {sc : Schedule},
      Run (inPlaceExtK27Launch N C T) s sc g → InPlaceK27Inv N C T σ₀ s → InPlaceK27Inv N C T σ₀ g := by
    intro s g sc hr
    induction hr with
    | nil => exact id
    | cons hst _ ih => intro hi; exact ih (inPlaceK27_inv_step hi hst)
  exact hAux hRun (inPlaceK27_inv_init N C T σ₀)

/-- UNSIGNED. Concurrent multi-CTA in-place K27 is `DRF` for every `(N, C, T)` and every `σ₀`!
Because block `0` and channel CTAs `1..C` own strictly disjoint cell families, every two accesses
to the same cell come from the same agent and are ordered by program order. -/
theorem inPlaceExtK27_drf (N C T : Nat) (σ₀ : DistState) :
    DRF (inPlaceExtK27Launch N C T) σ₀ := by
  intro sched f hRun ⟨i, j, x, y, p, k, k', m, m', hij, hxi, hyj, hax, hay, _, _, hNoHB⟩
  have hInv := inPlaceK27_inv_run hRun
  obtain ⟨ax, hpx, hOx⟩ := hInv.hist_owner x (List.mem_of_getElem? hxi) p k m hax
  obtain ⟨ay, hpy, hOy⟩ := hInv.hist_owner y (List.mem_of_getElem? hyj) p k' m' hay
  have hEq : ax = ay := inPlaceOwner_unique hOx hOy
  subst hEq
  exact hNoHB (.single ⟨x, y, hxi, hyj, hij, Or.inl ⟨ax, hpx, hpy⟩⟩)

private theorem inPlaceIdleSegment_sound (a : Agent) : (idleSegment a).FootprintSound where
  frame σ σ' hRun p _ := by
    simp only [idleSegment, Option.some.injEq] at hRun
    subst hRun; rfl
  confined σ σ' hRun := by
    simp only [idleSegment, Option.some.injEq] at hRun
    subst hRun
    refine ⟨⟨σ.view a, ?_⟩, fun _ _ _ => rfl⟩
    cases a with
    | rank _ => rfl
    | cta c => exact (DistState.setBlock_block σ c.rank c.pid).symm
    | group c g => exact (DistState.setSubView_subView σ (.group c g)).symm
    | thread c g t => exact (DistState.setSubView_subView σ (.thread c g t)).symm
  reads_determine σ₁ σ₂ _ hLoc :=
    ⟨rfl, rfl, fun σ₁' h1 => by
      simp only [idleSegment, Option.some.injEq] at h1
      subst h1
      exact ⟨σ₂, rfl, fun _ hp => absurd hp (by simp [idleSegment]), hLoc⟩⟩

private theorem inPlaceK27_no_complete {N C T : Nat} {σ₀ : DistState} {sched : Schedule} {f : Config InPlaceK27PC}
    (hRun : Run (inPlaceExtK27Launch N C T) ((inPlaceExtK27Launch N C T).initial σ₀) sched f) :
    ∀ o ∈ f.history, ∀ a tr, o.event? ≠ some (a, .complete tr) := by
  have hAux : ∀ {u v : Config InPlaceK27PC} {sc : Schedule},
      Run (inPlaceExtK27Launch N C T) u sc v →
      InPlaceK27Inv N C T σ₀ u →
      (∀ o ∈ u.history, ∀ a tr, o.event? ≠ some (a, .complete tr)) →
      (∀ a' h' t' k', u.pc a' = some (.waiting h' t' k') → (∀ tr, h'.event ≠ .complete tr) ∧ t' = []) →
      (∀ o ∈ v.history, ∀ a tr, o.event? ≠ some (a, .complete tr)) := by
    intro u v sc hr
    induction hr with
    | nil => intro _ hO _; exact hO
    | @cons u' v' w' c' cs' hst _ ih =>
      intro hIu hO hW
      have hIv := inPlaceK27_inv_step hIu hst
      cases hst with
      | @segment a' pc' seg' mem' atPC' _ _ _ _ =>
        apply ih hIv
        · intro o ho a tr hEv
          simp only [List.mem_append, List.mem_singleton] at ho
          rcases ho with ho | rfl
          · exact hO o ho a tr hEv
          · simp [Occurrence.event?] at hEv
        · intro b h2 t2 k2 hpc2
          by_cases hba : b = a'
          · subst hba
            simp only [Function.update_self] at hpc2
            cases hn : ((inPlaceExtK27Launch N C T).program b).next pc' u'.mem with
            | finish => rw [hn] at hpc2; cases hpc2
            | emitGroup hd tl kt =>
              rw [hn] at hpc2; simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc2
              obtain ⟨rfl, rfl, _⟩ := hpc2
              cases b with
              | rank _ | cta _ | thread _ _ _ => simp [inPlaceExtK27Launch] at hn
              | group cg gg =>
                cases cg with
                | mk r pid =>
                  cases pid with
                  | nil => simp [inPlaceExtK27Launch] at hn
                  | cons bx tl0 =>
                    cases tl0 with
                    | cons _ _ => simp [inPlaceExtK27Launch] at hn
                    | nil =>
                      cases bx with
                      | zero =>
                        cases gg with
                        | succ _ => simp [inPlaceExtK27Launch] at hn
                        | zero =>
                          simp only [inPlaceExtK27Launch] at hn; split_ifs at hn
                          cases pc' <;> simp only [inPlaceK27NotifyNext] at hn <;>
                            (try split_ifs at hn) <;>
                            (try simp only [Next.emitGroup.injEq] at hn) <;>
                            (try (obtain ⟨rfl, rfl, _⟩ := hn; exact ⟨fun _ h => (by cases h), rfl⟩)) <;>
                            (try cases hn)
                      | succ c0 =>
                        simp only [inPlaceExtK27Launch, Nat.succ_pos, ↓reduceIte, Nat.add_sub_cancel] at hn
                        split_ifs at hn
                        cases pc' with
                        | scanLoad rem lh =>
                          cases rem <;> simp [inPlaceK27ScanNext] at hn
                          obtain ⟨rfl, rfl, _⟩ := hn; exact ⟨fun _ h => (by cases h), rfl⟩
                        | scanStore k0 lh val =>
                          simp [inPlaceK27ScanNext] at hn
                          obtain ⟨rfl, rfl, _⟩ := hn; exact ⟨fun _ h => (by cases h), rfl⟩
                        | _ => simp [inPlaceK27ScanNext] at hn
          · simp only [Function.update_of_ne hba] at hpc2; exact hW b h2 t2 k2 hpc2
      | @fire a' h' t' k' final' vals' atPC' _ hFG' =>
        obtain ⟨hNC, rfl⟩ := hW a' h' t' k' atPC'
        cases hFG' with
        | cons _ _ _ _ hRest' =>
          cases hRest' with
          | nil =>
            apply ih hIv
            · intro o ho a tr hEv
              simp only [List.mem_append, List.mem_singleton] at ho
              rcases ho with ho | rfl
              · exact hO o ho a tr hEv
              · simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hEv
                exact hNC tr hEv.2
            · intro b h2 t2 k2 hpc2
              by_cases hba : b = a'
              · subst hba; simp [Function.update_self] at hpc2
              · simp only [Function.update_of_ne hba] at hpc2; exact hW b h2 t2 k2 hpc2
      | @deliver pre post o b old hOut _ _ _ _ _ _ =>
        rw [hIu.pending_nil] at hOut; cases pre <;> cases hOut
  exact hAux hRun (inPlaceK27_inv_init N C T σ₀) (fun _ ho => nomatch ho)
    (fun a' h' t' k' hpc' => by simp [Launch.initial] at hpc')

/-- UNSIGNED. Concurrent multi-CTA in-place K27 satisfies `SoundLaunch` unconditionally. -/
theorem inPlaceExtK27_soundLaunch (N C T : Nat) :
    SoundLaunch (inPlaceExtK27Launch N C T) where
  localNext _ _ _ _ _ _ := rfl
  footprints a _ := inPlaceIdleSegment_sound a
  pidLength a cta hStart hCta := by
    cases a with
    | rank _ | cta _ | thread _ _ _ => simp [inPlaceExtK27Launch] at hStart
    | group c g =>
      cases c with
      | mk r pid =>
        cases pid with
        | nil => simp [inPlaceExtK27Launch] at hStart
        | cons bx tl =>
          cases tl with
          | cons _ _ => simp [inPlaceExtK27Launch] at hStart
          | nil =>
            simp only [Agent.cta?, Option.some.injEq] at hCta
            subst hCta; rfl
  groups a pc s h t k hNext := by
    cases a with
    | rank _ | cta _ | thread _ _ _ => simp [inPlaceExtK27Launch] at hNext
    | group c g =>
      cases c with
      | mk r pid =>
        cases pid with
        | nil => simp [inPlaceExtK27Launch] at hNext
        | cons bx tl =>
          cases tl with
          | cons _ _ => simp [inPlaceExtK27Launch] at hNext
          | nil =>
            cases bx with
            | zero =>
              cases g with
              | succ _ => simp [inPlaceExtK27Launch] at hNext
              | zero =>
                simp only [inPlaceExtK27Launch] at hNext
                split_ifs at hNext with hr
                cases pc with
                | notifyZero k0 =>
                  simp only [inPlaceK27NotifyNext] at hNext
                  split_ifs at hNext <;> simp only [Next.emitGroup.injEq] at hNext <;>
                    obtain ⟨rfl, rfl, rfl⟩ := hNext <;>
                    exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact ⟨rfl, rfl⟩⟩
                | notifyBarrierWord t0 =>
                  simp only [inPlaceK27NotifyNext] at hNext
                  split_ifs at hNext <;> simp only [Next.emitGroup.injEq] at hNext <;>
                    obtain ⟨rfl, rfl, rfl⟩ := hNext <;>
                    exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact ⟨rfl, rfl⟩⟩
                | notifyBarArrive =>
                  simp only [inPlaceK27NotifyNext, Next.emitGroup.injEq] at hNext
                  obtain ⟨rfl, rfl, rfl⟩ := hNext
                  exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact ⟨rfl, rfl⟩⟩
                | notifyBarWait =>
                  simp only [inPlaceK27NotifyNext, Next.emitGroup.injEq] at hNext
                  obtain ⟨rfl, rfl, rfl⟩ := hNext
                  exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact ⟨rfl, rfl⟩⟩
                | _ => simp [inPlaceK27NotifyNext] at hNext
            | succ c0 =>
              simp only [inPlaceExtK27Launch, Nat.succ_pos, ↓reduceIte, Nat.add_sub_cancel] at hNext
              split_ifs at hNext
              cases pc with
              | scanLoad rem lh =>
                cases rem with
                | zero => simp [inPlaceK27ScanNext] at hNext
                | succ k0 =>
                  simp only [inPlaceK27ScanNext, Next.emitGroup.injEq] at hNext
                  obtain ⟨rfl, rfl, rfl⟩ := hNext
                  exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact ⟨rfl, rfl⟩⟩
              | scanStore k0 lh val =>
                simp only [inPlaceK27ScanNext, Next.emitGroup.injEq] at hNext
                obtain ⟨rfl, rfl, rfl⟩ := hNext
                exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact ⟨rfl, rfl⟩⟩
              | _ => simp [inPlaceK27ScanNext] at hNext
  nestedPath s sched f hRun x hx y hy a hxa hya := by
    -- Every occurrence's owner equals its program agent in `inPlaceExtK27Launch`!
    have hEqOwner : ∀ o ∈ f.history, ∀ b, o.program? = some b → o.owner = b := by
      have hAux : ∀ {u v : Config InPlaceK27PC} {sc : Schedule},
          Run (inPlaceExtK27Launch N C T) u sc v →
          (∀ o ∈ u.history, ∀ b, o.program? = some b → o.owner = b) →
          (∀ a' h' t' k', u.pc a' = some (.waiting h' t' k') → h'.actor = a' ∧ t' = []) →
          (∀ o ∈ v.history, ∀ b, o.program? = some b → o.owner = b) := by
        intro u v sc hr
        induction hr with
        | nil => intro hO _; exact hO
        | @cons u' v' w' c' cs' hst _ ih =>
          intro hO hW
          cases hst with
          | @segment a' pc' seg' mem' atPC' hCode' _ _ _ =>
            apply ih
            · intro o ho b hb
              simp only [List.mem_append, List.mem_singleton] at ho
              rcases ho with ho | rfl
              · exact hO o ho b hb
              · simp [Occurrence.program?] at hb; subst hb; rfl
            · intro b h' t' k' hpc'
              by_cases hba : b = a'
              · subst hba
                simp only [Function.update_self] at hpc'
                cases hn : ((inPlaceExtK27Launch N C T).program b).next pc' u'.mem with
                | finish => rw [hn] at hpc'; cases hpc'
                | emitGroup hd tl kt =>
                  rw [hn] at hpc'; simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc'
                  obtain ⟨rfl, rfl, _⟩ := hpc'
                  -- Check `hd.actor = b ∧ tl = []` from `groups` / definition
                  cases b with
                  | rank _ | cta _ | thread _ _ _ => simp [inPlaceExtK27Launch] at hn
                  | group cg gg =>
                    cases cg with
                    | mk r pid =>
                      cases pid with
                      | nil => simp [inPlaceExtK27Launch] at hn
                      | cons bx tl0 =>
                        cases tl0 with
                        | cons _ _ => simp [inPlaceExtK27Launch] at hn
                        | nil =>
                          cases bx with
                          | zero =>
                            cases gg with
                            | succ _ => simp [inPlaceExtK27Launch] at hn
                            | zero =>
                              simp only [inPlaceExtK27Launch] at hn; split_ifs at hn
                              cases pc' <;> simp only [inPlaceK27NotifyNext] at hn <;>
                                (try split_ifs at hn) <;>
                                (try simp only [Next.emitGroup.injEq] at hn) <;>
                                (try (obtain ⟨rfl, rfl, _⟩ := hn; exact ⟨rfl, rfl⟩)) <;>
                                (try cases hn)
                          | succ c0 =>
                            simp only [inPlaceExtK27Launch, Nat.succ_pos, ↓reduceIte, Nat.add_sub_cancel] at hn
                            split_ifs at hn
                            cases pc' with
                            | scanLoad rem lh =>
                              cases rem <;> simp [inPlaceK27ScanNext] at hn
                              obtain ⟨rfl, rfl, _⟩ := hn; exact ⟨rfl, rfl⟩
                            | scanStore k0 lh val =>
                              simp [inPlaceK27ScanNext] at hn
                              obtain ⟨rfl, rfl, _⟩ := hn; exact ⟨rfl, rfl⟩
                            | _ => simp [inPlaceK27ScanNext] at hn
              · simp only [Function.update_of_ne hba] at hpc'; exact hW b h' t' k' hpc'
          | @fire a' h' t' k' final' vals' atPC' _ hFG' =>
            obtain ⟨hAct, rfl⟩ := hW a' h' t' k' atPC'
            cases hFG' with
            | cons _ _ _ hFire' hRest' =>
              cases hRest' with
              | nil =>
                apply ih
                · intro o ho b hb
                  simp only [List.mem_append, List.mem_singleton] at ho
                  rcases ho with ho | rfl
                  · exact hO o ho b hb
                  · simp [Occurrence.program?] at hb; subst hb; exact hAct
                · intro b h2 t2 k2 hpc2
                  by_cases hba : b = a'
                  · subst hba; simp [Function.update_self] at hpc2
                  · simp only [Function.update_of_ne hba] at hpc2; exact hW b h2 t2 k2 hpc2
          | @deliver pre post o b old hOut _ _ _ _ _ _ =>
            -- Never happens since `pending = []`
            exact ih (fun o' ho' b' hb' => by
              simp only [List.mem_append, List.mem_singleton] at ho'
              rcases ho' with ho' | rfl
              · exact hO o' ho' b' hb'
              · simp [Occurrence.program?] at hb') (fun b' h2 t2 k2 hpc2 => hW b' h2 t2 k2 hpc2)
      exact hAux hRun (fun _ ho => nomatch ho) (fun a' h' t' k' hpc' => by
        simp [Launch.initial] at hpc')
    have h1 := hEqOwner x hx a hxa
    have h2 := hEqOwner y hy a hya
    rw [h1, h2]
    exact Or.inl (agent_within_self a)
  uniqueThreadPath s sched f hRun x hx y hy cta g t hxo hyo a b hxa hyb := by
    -- No thread agents exist in `inPlaceExtK27Launch`!
    have hNoThread : ∀ o ∈ f.history, ∀ a', o.program? = some a' → o.owner = a' ∧ ∀ c' g' t', a' ≠ .thread c' g' t' := by
      have hInv := inPlaceK27_inv_run hRun
      have hAux : ∀ {u v : Config InPlaceK27PC} {sc : Schedule},
          Run (inPlaceExtK27Launch N C T) u sc v →
          (∀ o ∈ u.history, ∀ a', o.program? = some a' → o.owner = a' ∧ ∀ c' g' t', a' ≠ .thread c' g' t') →
          (∀ c' g' t', u.pc (.thread c' g' t') = none) →
          (∀ a' h' t' k', u.pc a' = some (.waiting h' t' k') → h'.actor = a' ∧ t' = []) →
          (∀ o ∈ v.history, ∀ a', o.program? = some a' → o.owner = a' ∧ ∀ c' g' t', a' ≠ .thread c' g' t') := by
        intro u v sc hr
        induction hr with
        | nil => intro hO _ _; exact hO
        | @cons u' v' w' c' cs' hst _ ih =>
          intro hO hNT hW
          cases hst with
          | @segment a' pc' seg' mem' atPC' _ _ _ _ =>
            have haNT : ∀ c1 g1 t1, a' ≠ .thread c1 g1 t1 := fun c1 g1 t1 hEq => by
              rw [hEq, hNT] at atPC'; cases atPC'
            apply ih
            · intro o ho b' hb'
              simp only [List.mem_append, List.mem_singleton] at ho
              rcases ho with ho | rfl
              · exact hO o ho b' hb'
              · simp [Occurrence.program?] at hb'; subst hb'; exact ⟨rfl, haNT⟩
            · intro c1 g1 t1; simp only [Function.update_of_ne (Ne.symm (haNT c1 g1 t1))]; exact hNT c1 g1 t1
            · intro b h2 t2 k2 hpc2
              by_cases hba : b = a'
              · subst hba
                simp only [Function.update_self] at hpc2
                cases hn : ((inPlaceExtK27Launch N C T).program b).next pc' u'.mem with
                | finish => rw [hn] at hpc2; cases hpc2
                | emitGroup hd tl kt =>
                  rw [hn] at hpc2; simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc2
                  obtain ⟨rfl, rfl, _⟩ := hpc2
                  cases b with
                  | rank _ | cta _ | thread _ _ _ => simp [inPlaceExtK27Launch] at hn
                  | group cg gg =>
                    cases cg with
                    | mk r pid =>
                      cases pid with
                      | nil => simp [inPlaceExtK27Launch] at hn
                      | cons bx tl0 =>
                        cases tl0 with
                        | cons _ _ => simp [inPlaceExtK27Launch] at hn
                        | nil =>
                          cases bx with
                          | zero =>
                            cases gg with
                            | succ _ => simp [inPlaceExtK27Launch] at hn
                            | zero =>
                              simp only [inPlaceExtK27Launch] at hn; split_ifs at hn
                              cases pc' <;> simp only [inPlaceK27NotifyNext] at hn <;>
                                (try split_ifs at hn) <;>
                                (try simp only [Next.emitGroup.injEq] at hn) <;>
                                (try (obtain ⟨rfl, rfl, _⟩ := hn; exact ⟨rfl, rfl⟩)) <;>
                                (try cases hn)
                          | succ c0 =>
                            simp only [inPlaceExtK27Launch, Nat.succ_pos, ↓reduceIte, Nat.add_sub_cancel] at hn
                            split_ifs at hn
                            cases pc' with
                            | scanLoad rem lh =>
                              cases rem <;> simp [inPlaceK27ScanNext] at hn
                              obtain ⟨rfl, rfl, _⟩ := hn; exact ⟨rfl, rfl⟩
                            | scanStore k0 lh val =>
                              simp [inPlaceK27ScanNext] at hn
                              obtain ⟨rfl, rfl, _⟩ := hn; exact ⟨rfl, rfl⟩
                            | _ => simp [inPlaceK27ScanNext] at hn
              · simp only [Function.update_of_ne hba] at hpc2; exact hW b h2 t2 k2 hpc2
          | @fire a' h' t' k' final' vals' atPC' _ hFG' =>
            have haNT : ∀ c1 g1 t1, a' ≠ .thread c1 g1 t1 := fun c1 g1 t1 hEq => by
              rw [hEq, hNT] at atPC'; cases atPC'
            obtain ⟨hAct, rfl⟩ := hW a' h' t' k' atPC'
            cases hFG' with
            | cons _ _ _ _ hRest' =>
              cases hRest' with
              | nil =>
                apply ih
                · intro o ho b' hb'
                  simp only [List.mem_append, List.mem_singleton] at ho
                  rcases ho with ho | rfl
                  · exact hO o ho b' hb'
                  · simp [Occurrence.program?] at hb'; subst hb'; exact ⟨hAct, haNT⟩
                · intro c1 g1 t1; simp only [Function.update_of_ne (Ne.symm (haNT c1 g1 t1))]; exact hNT c1 g1 t1
                · intro b h2 t2 k2 hpc2
                  by_cases hba : b = a'
                  · subst hba; simp [Function.update_self] at hpc2
                  · simp only [Function.update_of_ne hba] at hpc2; exact hW b h2 t2 k2 hpc2
          | @deliver _ _ _ _ _ _ _ _ _ _ _ _ =>
            exact ih (fun o' ho' b' hb' => by
              simp only [List.mem_append, List.mem_singleton] at ho'
              rcases ho' with ho' | rfl
              · exact hO o' ho' b' hb'
              · simp [Occurrence.program?] at hb') hNT hW
      exact hAux hRun (fun _ ho => nomatch ho)
        (fun c' g' t' => by simp [Launch.initial, inPlaceExtK27Launch])
        (fun a' h' t' k' hpc' => by simp [Launch.initial] at hpc')
    have h1 := hNoThread x hx a hxa
    exact absurd (h1.1.symm.trans hxo) (h1.2 cta g t)
  rosters s sched f hRun := by
    -- Every notify agent arrives at `notifyBarrierCounter` at most once (so prior-round arrival condition is vacuous!)
    have hInv := inPlaceK27_inv_run hRun
    have hArrLe1 : ∀ a', f.trace.arrivals a' notifyBarrierCounter ≤ 1 := by
      intro a'
      by_cases hNot : ∃ r < N, a' = inPlaceK27NotifyAgent r
      · obtain ⟨r, hr, rfl⟩ := hNot
        have hNok := hInv.notify_ok r hr
        cases hpc : f.pc (inPlaceK27NotifyAgent r) with
        | none => simp only [hpc] at hNok; omega
        | some cur =>
          simp only [hpc] at hNok
          cases cur with
          | ready pcr =>
            cases pcr <;> try (exact False.elim hNok)
            all_goals omega
          | waiting hw tlw kw =>
            obtain ⟨rfl, pcw, _, hSw⟩ := hNok
            cases pcw <;> try (exact False.elim hSw)
            all_goals omega
      · -- Non-notify agents never arrive at `notifyBarrierCounter`!
        have hZero : Trace.arrivals f.trace a' notifyBarrierCounter = 0 := by
          unfold Trace.arrivals
          rw [List.countP_eq_zero]
          intro ⟨ag, ev⟩ hmem
          simp only [Machine.trace, List.mem_filterMap] at hmem
          obtain ⟨o, ho, hEv⟩ := hmem
          simp only [decide_eq_true_eq, not_and]
          intro rfl hBump
          cases hb : ev.bump? with
          | none => rw [hb] at hBump; cases hBump
          | some b =>
            rw [hb] at hBump; simp only [Option.map_some, Option.some.injEq] at hBump
            have hBar : b.counter.IsBarrier := by rw [hBump]; trivial
            have hEqB : ev = .bump b := by
              cases ev <;> simp [Event.bump?] at hb
              · subst hb; rfl
              · exact absurd hEv (inPlaceK27_no_complete hRun o ho ag _)
            obtain ⟨_, r, hr, hEqA⟩ := hInv.hist_bar o ho ag b (by rwa [← hEqB]) hBar
            exact hNot ⟨r, hr, hEqA⟩
        omega
    -- Every `.wait` in `f.trace` occurs strictly after that notify agent's arrival (arrivals in prefix = 1)!
    have hWaitPref : ∀ pre a c cmp n m post, f.trace = pre ++ (a, .wait c cmp n m) :: post →
        Trace.arrivals pre a notifyBarrierCounter = 1 := by
      have hAuxW : ∀ {u v : Config InPlaceK27PC} {sc : Schedule},
          Run (inPlaceExtK27Launch N C T) u sc v →
          InPlaceK27Inv N C T s u →
          (∀ pre a c cmp n m post, u.trace = pre ++ (a, .wait c cmp n m) :: post →
            Trace.arrivals pre a notifyBarrierCounter = 1) →
          (∀ pre a c cmp n m post, v.trace = pre ++ (a, .wait c cmp n m) :: post →
            Trace.arrivals pre a notifyBarrierCounter = 1) := by
        intro u v sc hr
        induction hr with
        | nil => intro _ hP; exact hP
        | @cons u' v' w' ch' cs' hSt _ ih =>
          intro hInv' hP
          apply ih (inPlaceK27_inv_step hInv' hSt)
          cases hSt with
          | @segment a' pc' seg' mem' atPC' _ _ _ _ =>
            intro pre a c cmp n m post hEq
            have hTr : (Config.mk (Machine.mk mem'
                (u'.history ++ [.segment a' (seg'.reads u'.mem) (seg'.writes u'.mem)])
                u'.pending)
                (Function.update u'.pc a' (((inPlaceExtK27Launch N C T).program a').next pc' u'.mem).cursor)).trace = u'.trace := by
              simp [Machine.trace, List.filterMap_append, Occurrence.event?]
            rw [hTr] at hEq
            exact hP pre a c cmp n m post hEq
          | @fire a' h' t' k' final' vals' atPC' _ hFG' =>
            intro pre a c cmp n m post hEq
            have hTrPre : ∀ {m1 m2 : Machine} {es : List Emission} {vs : List (Option MemCell)},
                FireGroup (inPlaceExtK27Launch N C T) a' m1 es m2 vs →
                (es = [h'] → m2.trace = m1.trace ++ [(h'.actor, h'.event)]) := by
              intro m1 m2 es vs hfg hes; subst hes
              cases hfg with
              | cons _ _ _ _ hRest =>
                cases hRest with
                | nil => simp [Machine.trace, Occurrence.event?]
            by_cases hN' : ∃ r < N, a' = inPlaceK27NotifyAgent r
            · obtain ⟨r, hr', rfl⟩ := hN'
              have hNok' := hInv'.notify_ok r hr'
              simp only [atPC'] at hNok'
              obtain ⟨rfl, pc', hNext', hSw'⟩ := hNok'
              have hTrEq : final'.trace = u'.trace ++ [(h'.actor, h'.event)] := hTrPre hFG' rfl
              change final'.trace = pre ++ (a, .wait c cmp n m) :: post at hEq
              rw [hTrEq] at hEq
              cases post with
              | nil =>
                have hLast := List.append_inj_right' hEq rfl
                simp only [List.cons.injEq, Prod.mk.injEq, and_true] at hLast
                have hPreEq : pre = u'.trace := (List.append_inj_left' hEq rfl).symm
                rw [hPreEq]
                obtain ⟨hAEq, hEvEq⟩ := hLast
                cases pc' with
                | notifyZero k0 =>
                  simp only [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hr', ↓reduceIte, inPlaceK27NotifyNext, hSw'.1, Next.emitGroup.injEq] at hNext'
                  obtain ⟨rfl, _, _⟩ := hNext'; cases hEvEq
                | notifyBarrierWord t0 =>
                  simp only [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hr', ↓reduceIte, inPlaceK27NotifyNext, hSw'.1, Next.emitGroup.injEq] at hNext'
                  obtain ⟨rfl, _, _⟩ := hNext'; cases hEvEq
                | notifyBarArrive =>
                  simp only [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hr', ↓reduceIte, inPlaceK27NotifyNext, Next.emitGroup.injEq] at hNext'
                  obtain ⟨rfl, _, _⟩ := hNext'; cases hEvEq
                | notifyBarWait =>
                  simp only [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hr', ↓reduceIte, inPlaceK27NotifyNext, Next.emitGroup.injEq] at hNext'
                  obtain ⟨rfl, _, _⟩ := hNext'; subst hAEq; exact hSw'.1
                | _ => exact False.elim hSw'
              | cons y ys =>
                have hne : (y :: ys) ≠ [] := by simp
                have hEq2 : u'.trace ++ [(h'.actor, h'.event)] = (pre ++ (a, .wait c cmp n m) :: (y :: ys).dropLast) ++ [(y :: ys).getLast hne] := by
                  rw [hEq, List.append_assoc, List.cons_append, List.dropLast_append_getLast hne]
                exact hP pre a c cmp n m (y :: ys).dropLast (List.append_inj_left' hEq2 rfl)
            · by_cases hS' : ∃ r c' d', r < N ∧ c' < C ∧ d' < N ∧ a' = inPlaceK27ScanAgent r c' d'
              · obtain ⟨r, c', d', hr', hc', hd', rfl⟩ := hS'
                have hSok' := hInv'.scan_ok r c' d' hr' hc' hd'
                simp only [atPC'] at hSok'
                obtain ⟨rfl, hDisj'⟩ := hSok'
                have hTrEq : final'.trace = u'.trace ++ [(h'.actor, h'.event)] := hTrPre hFG' rfl
                change final'.trace = pre ++ (a, .wait c cmp n m) :: post at hEq
                rw [hTrEq] at hEq
                cases post with
                | nil =>
                  have hLast := List.append_inj_right' hEq rfl
                  simp only [List.cons.injEq, Prod.mk.injEq, and_true] at hLast
                  rcases hDisj' with ⟨_, _, rfl, _, _⟩ | ⟨_, _, _, rfl, _, _, _⟩ <;> cases hLast.2
                | cons y ys =>
                  have hne : (y :: ys) ≠ [] := by simp
                  have hEq2 : u'.trace ++ [(h'.actor, h'.event)] = (pre ++ (a, .wait c cmp n m) :: (y :: ys).dropLast) ++ [(y :: ys).getLast hne] := by
                    rw [hEq, List.append_assoc, List.cons_append, List.dropLast_append_getLast hne]
                  exact hP pre a c cmp n m (y :: ys).dropLast (List.append_inj_left' hEq2 rfl)
              · have hIn := hInv'.pc_inactive a' (fun r hr' h => hN' ⟨r, hr', h⟩) (fun r c' d' hr' hc' hd' h => hS' ⟨r, c', d', hr', hc', hd', h⟩)
                rw [hIn] at atPC'; cases atPC'
          | @deliver pre0 post0 o0 _ _ hOut =>
            rw [hInv'.pending_nil] at hOut; cases pre0 <;> cases hOut
      exact hAuxW hRun (inPlaceK27_inv_init N C T s) (fun _ _ _ _ _ _ _ hEq => by simp [Launch.initial, Machine.trace] at hEq)
    intro pre x post hSplit c hBar
    rcases x with ⟨x1, x2⟩
    have hMemTr : (x1, x2) ∈ f.trace := by rw [hSplit]; simp
    simp only [Machine.trace, List.mem_filterMap] at hMemTr
    obtain ⟨o, ho, hEv⟩ := hMemTr
    refine ⟨?_, ?_⟩
    · intro b hBump hBC
      subst hBC
      have hIsBump : x2 = .bump b := by
        cases hx2 : x2 <;> simp [hx2, Event.bump?] at hBump
        · subst hBump; rfl
        · exact absurd (by rwa [hx2] at hEv) (inPlaceK27_no_complete hRun o ho x1 _)
      obtain ⟨rfl, r, hr, hEqX1⟩ := hInv.hist_bar o ho x1 b (by rw [← hIsBump]; exact hEv) hBar
      refine ⟨inPlaceK27NotifyRoster N, .atomic .sys .release, by simp [inPlaceExtK27Launch], inPlaceK27NotifyRoster_nodup N, rfl,
        by rw [hEqX1]; exact mem_inPlaceK27NotifyRoster hr, rfl, Or.inl ?_⟩
      have hTot := hArrLe1 x1
      rw [hSplit] at hTot
      simp only [Trace.arrivals, List.countP_append, List.countP_cons, hBump, Option.map_some,
        and_true, decide_true, ↓reduceIte] at hTot ⊢
      omega
    · intro cmp n m members hWait hRost
      obtain ⟨rfl, rfl, hN_eq, r, hr, hEqX1⟩ := hInv.hist_bar_wait o ho x1 c cmp n m (by rw [← hWait]; exact hEv)
      rw [hN_eq] at hWait ⊢
      simp only [inPlaceExtK27Launch, ↓reduceIte, Option.some.injEq] at hRost
      subst hRost
      dsimp only at hWait
      have hArr1 : Trace.arrivals pre x1 notifyBarrierCounter = 1 :=
        hWaitPref pre x1 notifyBarrierCounter .ge N m post (by rw [← hWait]; exact hSplit)
      refine ⟨by rw [hEqX1]; exact mem_inPlaceK27NotifyRoster hr, rfl, by dsimp only; rw [hArr1]; exact Nat.zero_lt_one, ?_⟩
      rw [hArr1, Nat.one_mul, inPlaceK27NotifyRoster_length]

private theorem inPlaceK27_no_initiate {N C T : Nat} {σ₀ : DistState} {sched : Schedule} {f : Config InPlaceK27PC}
    (hRun : Run (inPlaceExtK27Launch N C T) ((inPlaceExtK27Launch N C T).initial σ₀) sched f) :
    ∀ o ∈ f.history, ∀ a tr, o.event? ≠ some (a, .initiate tr) := by
  have hAux : ∀ {u v : Config InPlaceK27PC} {sc : Schedule},
      Run (inPlaceExtK27Launch N C T) u sc v →
      (∀ o ∈ u.history, ∀ a tr, o.event? ≠ some (a, .initiate tr)) →
      (∀ a' h' t' k', u.pc a' = some (.waiting h' t' k') → (∀ tr, h'.event ≠ .initiate tr) ∧ t' = []) →
      (∀ o ∈ v.history, ∀ a tr, o.event? ≠ some (a, .initiate tr)) := by
    intro u v sc hr
    induction hr with
    | nil => intro hO _; exact hO
    | @cons u' v' w' c' cs' hst _ ih =>
      intro hO hW
      cases hst with
      | @segment a' pc' seg' mem' atPC' _ _ _ _ =>
        apply ih
        · intro o ho a tr hEv
          simp only [List.mem_append, List.mem_singleton] at ho
          rcases ho with ho | rfl
          · exact hO o ho a tr hEv
          · simp [Occurrence.event?] at hEv
        · intro b h2 t2 k2 hpc2
          by_cases hba : b = a'
          · subst hba
            simp only [Function.update_self] at hpc2
            cases hn : ((inPlaceExtK27Launch N C T).program b).next pc' u'.mem with
            | finish => rw [hn] at hpc2; cases hpc2
            | emitGroup hd tl kt =>
              rw [hn] at hpc2; simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc2
              obtain ⟨rfl, rfl, _⟩ := hpc2
              cases b with
              | rank _ | cta _ | thread _ _ _ => simp [inPlaceExtK27Launch] at hn
              | group cg gg =>
                cases cg with
                | mk r pid =>
                  cases pid with
                  | nil => simp [inPlaceExtK27Launch] at hn
                  | cons bx tl0 =>
                    cases tl0 with
                    | cons _ _ => simp [inPlaceExtK27Launch] at hn
                    | nil =>
                      cases bx with
                      | zero =>
                        cases gg with
                        | succ _ => simp [inPlaceExtK27Launch] at hn
                        | zero =>
                          simp only [inPlaceExtK27Launch] at hn; split_ifs at hn
                          cases pc' <;> simp only [inPlaceK27NotifyNext] at hn <;>
                            (try split_ifs at hn) <;>
                            (try simp only [Next.emitGroup.injEq] at hn) <;>
                            (try (obtain ⟨rfl, rfl, _⟩ := hn; exact ⟨fun _ h => (by cases h), rfl⟩)) <;>
                            (try cases hn)
                      | succ c0 =>
                        simp only [inPlaceExtK27Launch, Nat.succ_pos, ↓reduceIte, Nat.add_sub_cancel] at hn
                        split_ifs at hn
                        cases pc' with
                        | scanLoad rem lh =>
                          cases rem <;> simp [inPlaceK27ScanNext] at hn
                          obtain ⟨rfl, rfl, _⟩ := hn; exact ⟨fun _ h => (by cases h), rfl⟩
                        | scanStore k0 lh val =>
                          simp [inPlaceK27ScanNext] at hn
                          obtain ⟨rfl, rfl, _⟩ := hn; exact ⟨fun _ h => (by cases h), rfl⟩
                        | _ => simp [inPlaceK27ScanNext] at hn
          · simp only [Function.update_of_ne hba] at hpc2; exact hW b h2 t2 k2 hpc2
      | @fire a' h' t' k' final' vals' atPC' _ hFG' =>
        obtain ⟨hNI, rfl⟩ := hW a' h' t' k' atPC'
        cases hFG' with
        | cons _ _ _ _ hRest' =>
          cases hRest' with
          | nil =>
            apply ih
            · intro o ho a tr hEv
              simp only [List.mem_append, List.mem_singleton] at ho
              rcases ho with ho | rfl
              · exact hO o ho a tr hEv
              · simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hEv
                exact hNI tr hEv.2
            · intro b h2 t2 k2 hpc2
              by_cases hba : b = a'
              · subst hba; simp [Function.update_self] at hpc2
              · simp only [Function.update_of_ne hba] at hpc2; exact hW b h2 t2 k2 hpc2
      | @deliver _ _ _ _ _ _ _ _ _ _ _ _ =>
        exact ih (fun o' ho' a tr hEv => by
          simp only [List.mem_append, List.mem_singleton] at ho'
          rcases ho' with ho' | rfl
          · exact hO o' ho' a tr hEv
          · simp [Occurrence.event?] at hEv) hW
  exact hAux hRun (fun _ ho => nomatch ho) (fun a' h' t' k' hpc' => by
    simp [Launch.initial] at hpc')

private theorem inPlaceK27_no_inFlight {N C T : Nat} {σ₀ : DistState} {sched : Schedule} {f : Config InPlaceK27PC}
    (hRun : Run (inPlaceExtK27Launch N C T) ((inPlaceExtK27Launch N C T).initial σ₀) sched f) (p : Addr) :
    ¬ InFlight f.trace p := by
  have hNI := inPlaceK27_no_initiate hRun
  rintro ⟨t, hPend, _⟩
  have hZ : f.trace.countP (fun x => decide (x.2 = .initiate t)) = 0 := by
    rw [List.countP_eq_zero]
    intro ⟨a, e⟩ hmem
    simp only [Machine.trace, List.mem_filterMap] at hmem
    obtain ⟨o, ho, hEv⟩ := hmem
    cases e <;> try simp
    rename_i tr
    exact absurd hEv (hNI o ho a tr)
  simp only [Transfer.pending, hZ, Nat.zero_sub] at hPend
  exact Nat.lt_irrefl 0 hPend

private theorem inPlaceK27_ev_acc_global {N C T : Nat} {v : InPlaceK27Variant}
    {a : Agent} {e : Event}
    (h : ∀ k p m, (k, p, m) ∈ e.accesses → ∃ r, p.space = .global r) :
    e.AccessibleBy (inPlaceExtK27Launch N C T v).symm a := fun k p m hA => by
  obtain ⟨r, hr⟩ := h k p m hA
  cases p with
  | mk sp reg off =>
    subst hr
    exact ⟨trivial, Or.inr rfl⟩

private def inPlaceK27StepReadyCfg (N C T : Nat) (s : Config InPlaceK27PC)
    (a : Agent) (pc : InPlaceK27PC) : Config InPlaceK27PC :=
  Config.mk (Machine.mk s.mem (s.history ++ [.segment a ∅ ∅]) s.pending)
    (Function.update s.pc a (((inPlaceExtK27Launch N C T).program a).next pc s.mem).cursor)

private theorem inPlaceK27_step_ready_cfg {N C T : Nat} {s : Config InPlaceK27PC}
    {a : Agent} {pc : InPlaceK27PC} (atPC : s.pc a = some (.ready pc)) :
    step (inPlaceExtK27Launch N C T) s (.agent a) (inPlaceK27StepReadyCfg N C T s a pc) := by
  have h := step.segment (l := inPlaceExtK27Launch N C T) atPC rfl rfl
    (fun _ hp => by simp [inPlaceExtK27Launch, idleSegment] at hp) rfl
  simpa [inPlaceK27StepReadyCfg, inPlaceExtK27Launch, idleSegment] using h

private theorem inPlaceK27_step_ready {N C T : Nat} {σ₀ : DistState} {sched : Schedule} {f : Config InPlaceK27PC}
    (_hRun : Run (inPlaceExtK27Launch N C T) ((inPlaceExtK27Launch N C T).initial σ₀) sched f)
    {a : Agent} {pc : InPlaceK27PC} (atPC : f.pc a = some (.ready pc)) :
    ∃ next, step (inPlaceExtK27Launch N C T) f (.agent a) next :=
  ⟨inPlaceK27StepReadyCfg N C T f a pc, inPlaceK27_step_ready_cfg atPC⟩

/-- UNSIGNED. Concurrent multi-CTA in-place K27 never faults under `K24BarrierCounting N σ₀`! -/
theorem inPlaceExtK27_noFault (N C T : Nat) (σ₀ : DistState) (hCnt : K24BarrierCounting N σ₀) :
    ∀ sched f, Run (inPlaceExtK27Launch N C T) ((inPlaceExtK27Launch N C T).initial σ₀) sched f →
      ¬ Fault (inPlaceExtK27Launch N C T) f := by
  intro sched f hRun hFault
  have hInv := inPlaceK27_inv_run hRun
  have hNoIF := inPlaceK27_no_inFlight hRun
  rcases hFault with ⟨a, cur, hpc, hNoStep, hNoBlock⟩ | ⟨o, ho, _⟩
  · cases cur with
    | ready pc =>
      obtain ⟨next, hSt⟩ := inPlaceK27_step_ready hRun hpc
      exact hNoStep ⟨next, hSt⟩
    | waiting h tl cont =>
      have hNoPF : ∀ x, ¬ PendingFence f.toMachine x := fun x hPF => by
        unfold PendingFence PendingArrival at hPF
        simp [hInv.pending_nil] at hPF
      by_cases hNot : ∃ r < N, a = inPlaceK27NotifyAgent r
      · obtain ⟨r, hr, rfl⟩ := hNot
        have hNok := hInv.notify_ok r hr
        simp only [hpc] at hNok
        obtain ⟨rfl, pc, hNext, hState⟩ := hNok
        cases pc with
        | notifyZero k0 =>
          have hk0 : k0 < 2 * C * N := hState.1
          simp only [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hr, ↓reduceIte, inPlaceK27NotifyNext,
            hk0, Next.emitGroup.injEq] at hNext
          obtain ⟨rfl, _, rfl⟩ := hNext
          have hAcc : (Event.access .store (if k0 % 2 = 0 then extChannelHead (k0 / 2 / N) r (k0 / 2 % N) else extChannelTail (k0 / 2 / N) r (k0 / 2 % N)) .plain).AccessibleBy
              (inPlaceExtK27Launch N C T).symm (inPlaceK27NotifyAgent r) :=
            inPlaceK27_ev_acc_global (fun _ p _ hA => by
              simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hA; obtain ⟨_, rfl, _⟩ := hA
              split_ifs <;> exact ⟨_, rfl⟩)
          exact hNoStep ⟨_, step.fire hpc (fun x hx => by simp at hx; subst hx; exact ⟨rfl, rfl⟩)
            (FireGroup.cons hAcc (fun _ p _ _ => hNoIF p) (hNoPF _)
              (Fire.store _ _ _ _) (FireGroup.nil _))⟩
        | notifyBarrierWord t0 =>
          have ht0 : t0 < N := hState.1
          simp only [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hr, ↓reduceIte, inPlaceK27NotifyNext,
            ht0, Next.emitGroup.injEq] at hNext
          obtain ⟨rfl, _, rfl⟩ := hNext
          obtain ⟨n0, hn0⟩ := hCnt r t0 hr ht0
          have hCell : f.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t0⟩ = .of .nat n0 :=
            (hState.2.2.2.2 t0 (Nat.le_refl _) ht0).trans hn0
          have hRead : f.toMachine.count? (inPlaceExtK27Launch N C T).initialCount
              (.word ⟨.global r, ⟨"barrier_signal"⟩, t0⟩) = some n0 := by
            change (f.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t0⟩).readAs .nat = some n0
            rw [hCell]; rfl
          have hAcc : (Event.bump ⟨.word ⟨.global r, ⟨"barrier_signal"⟩, t0⟩, .add, 1, .atomic .sys .release⟩).AccessibleBy
              (inPlaceExtK27Launch N C T).symm (inPlaceK27NotifyAgent r) :=
            inPlaceK27_ev_acc_global (fun _ p _ hA => by simp [Event.accesses, Bump.accesses] at hA; obtain ⟨_, rfl, _⟩ := hA; exact ⟨r, rfl⟩)
          exact hNoStep ⟨_, step.fire hpc (fun x hx => by simp at hx; subst hx; exact ⟨rfl, rfl⟩)
            (FireGroup.cons hAcc (fun _ p _ _ => hNoIF p) (hNoPF _)
              (Fire.discardAdd _ _ _ _ n0 hRead) (FireGroup.nil _))⟩
        | notifyBarArrive =>
          simp only [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hr, ↓reduceIte, inPlaceK27NotifyNext,
            Next.emitGroup.injEq] at hNext
          obtain ⟨rfl, _, rfl⟩ := hNext
          have hRead : SignalOp.add = .add →
              f.toMachine.count? (inPlaceExtK27Launch N C T).initialCount notifyBarrierCounter =
              some (Counter.value (inPlaceExtK27Launch N C T).initialCount f.trace notifyBarrierCounter) :=
            fun _ => rfl
          have hAcc : (Event.bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩).AccessibleBy
              (inPlaceExtK27Launch N C T).symm (inPlaceK27NotifyAgent r) :=
            inPlaceK27_ev_acc_global (fun _ _ _ hA => by simp [Event.accesses, Bump.accesses, notifyBarrierCounter] at hA)
          exact hNoStep ⟨_, step.fire hpc (fun x hx => by simp at hx; subst hx; exact ⟨rfl, rfl⟩)
            (FireGroup.cons hAcc (fun _ p _ _ => hNoIF p) (hNoPF _)
              (Fire.bump _ _ _ hRead) (FireGroup.nil _))⟩
        | notifyBarWait =>
          simp only [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hr, ↓reduceIte, inPlaceK27NotifyNext,
            Next.emitGroup.injEq] at hNext
          obtain ⟨rfl, _, rfl⟩ := hNext
          have hAcc : (Event.wait notifyBarrierCounter .ge N (.atomic .sys .acquire)).AccessibleBy
              (inPlaceExtK27Launch N C T).symm (inPlaceK27NotifyAgent r) :=
            inPlaceK27_ev_acc_global (fun _ _ _ hA => by simp [Event.accesses, Bump.accesses, notifyBarrierCounter] at hA)
          let curVal := Counter.value (inPlaceExtK27Launch N C T).initialCount f.trace notifyBarrierCounter
          by_cases hEn : Cmp.ge.holds curVal N
          · exact hNoStep ⟨_, step.fire hpc (fun x hx => by simp at hx; subst hx; exact ⟨rfl, rfl⟩)
              (FireGroup.cons hAcc (fun _ p _ _ => hNoIF p) (hNoPF _)
                (Fire.wait _ _ _ _ _ curVal rfl hEn) (FireGroup.nil _))⟩
          · exact hNoBlock ⟨fun x hx => by simp at hx; subst hx; exact ⟨rfl, rfl⟩,
              [], _, [], f.toMachine, [], rfl, FireGroup.nil _,
              ⟨hAcc, fun _ p _ _ => hNoIF p,
                Or.inr ⟨notifyBarrierCounter, .ge, N, .atomic .sys .acquire, curVal, rfl, rfl, rfl, hEn⟩⟩⟩
        | _ => exact False.elim hState
      · by_cases hSc : ∃ r c d, r < N ∧ c < C ∧ d < N ∧ a = inPlaceK27ScanAgent r c d
        · obtain ⟨r, c, d, hr, hc, hd, rfl⟩ := hSc
          have hSok := hInv.scan_ok r c d hr hc hd
          simp only [hpc] at hSok
          obtain ⟨rfl, hDisj⟩ := hSok
          rcases hDisj with ⟨k, lh, rfl, rfl, _⟩ | ⟨k, lh, val, rfl, rfl, _, _⟩
          · have hAcc : (Event.access .load (extSendHeadAddr N r (extChTokenStart C T c + k) d) .plain).AccessibleBy
                (inPlaceExtK27Launch N C T).symm (inPlaceK27ScanAgent r c d) :=
              inPlaceK27_ev_acc_global (fun _ p _ hA => by simp [Event.accesses, extSendHeadAddr] at hA; obtain ⟨_, rfl, _⟩ := hA; exact ⟨r, rfl⟩)
            exact hNoStep ⟨_, step.fire hpc (fun x hx => by simp at hx; subst hx; exact ⟨rfl, rfl⟩)
              (FireGroup.cons hAcc (fun _ p _ _ => hNoIF p) (hNoPF _)
                (Fire.load _ _ _) (FireGroup.nil _))⟩
          · have hAcc : (Event.access .store (extSendHeadAddr N r (extChTokenStart C T c + k) d) .plain).AccessibleBy
                (inPlaceExtK27Launch N C T).symm (inPlaceK27ScanAgent r c d) :=
              inPlaceK27_ev_acc_global (fun _ p _ hA => by simp [Event.accesses, extSendHeadAddr] at hA; obtain ⟨_, rfl, _⟩ := hA; exact ⟨r, rfl⟩)
            exact hNoStep ⟨_, step.fire hpc (fun x hx => by simp at hx; subst hx; exact ⟨rfl, rfl⟩)
              (FireGroup.cons hAcc (fun _ p _ _ => hNoIF p) (hNoPF _)
                (Fire.store _ _ _ _) (FireGroup.nil _))⟩
        · have hInact := hInv.pc_inactive a (fun r hr hEq => hNot ⟨r, hr, hEq⟩)
            (fun r c d hr hc hd hEq => hSc ⟨r, c, d, hr, hc, hd, hEq⟩)
          rw [hInact] at hpc; cases hpc
  · rw [hInv.pending_nil] at ho; cases ho

/-- UNSIGNED. Concurrent multi-CTA in-place K27 satisfies `Safe` under `K24BarrierCounting N σ₀`. -/
theorem inPlaceExtK27_safe (N C T : Nat) (σ₀ : DistState) (hCnt : K24BarrierCounting N σ₀) :
    Safe (inPlaceExtK27Launch N C T) σ₀ :=
  ⟨inPlaceExtK27_soundLaunch N C T, inPlaceExtK27_drf N C T σ₀, inPlaceExtK27_noFault N C T σ₀ hCnt⟩

/-- UNSIGNED. **Exact Postcondition (`ImplementsAll`) for Concurrent Multi-CTA In-Place K27:**
under `0 < C` and `K24BarrierCounting N σ₀`, every complete run ends in `InPlaceExtK27Post N C T σ₀ f`
(zeroed combine heads/tails, IN-PLACE per-channel backward scan on `extSendHeadAddr`, `+1` on
every `barrier_signal[r, t]`, and full frame outside `IsInPlaceK27WrittenRegion`). -/
theorem inPlaceExtK27_implementsAll (N C T : Nat) (hC : 0 < C) (σ₀ : DistState)
    (hCnt : K24BarrierCounting N σ₀) :
    ImplementsAll (inPlaceExtK27Launch N C T) σ₀ (InPlaceExtK27Post N C T σ₀) := by
  refine ⟨inPlaceExtK27_safe N C T σ₀ hCnt, fun sched f hRun hComp => ?_⟩
  have hInv := inPlaceK27_inv_run hRun
  refine ⟨hInv.numRanks_eq, ?_, ?_, ?_, hInv.frame_other⟩
  · intro c s d
    have hNok := hInv.notify_ok s.val s.isLt
    simp only [hComp.1 (inPlaceK27NotifyAgent s.val)] at hNok
    exact hNok.2.1 c.val c.isLt d.val d.isLt
  · intro s t d
    obtain ⟨hcLt, hLo, hHi⟩ := extChToken_cover hC t.isLt
    let c := t.val / extTokensPerChannel C T
    have hSok := hInv.scan_ok s.val c d.val s.isLt hcLt d.isLt
    simp only [hComp.1 (inPlaceK27ScanAgent s.val c d.val)] at hSok
    have hCell := hSok.2.2.1 t.val (by omega) hHi
    have hP : 0 < extTokensPerChannel C T := by
      unfold extTokensPerChannel
      have : C ≤ T + C - 1 := by have := Nat.lt_of_le_of_lt (Nat.zero_le _) t.isLt; omega
      exact Nat.div_pos this hC
    simpa [extK27PureScan, hC, hP, c] using hCell
  · intro r t n hr ht hn
    have hNok := hInv.notify_ok r hr
    simp only [hComp.1 (inPlaceK27NotifyAgent r)] at hNok
    exact hNok.2.2 t ht n hn

/-! ### 1.3 `CanCompleteFromEveryPrefix` & `Completes` for `inPlaceExtK27Launch` -/

private theorem inPlaceK27_run_trans {L : Launch InPlaceK27PC} {u v w : Config InPlaceK27PC}
    {s1 s2 : Schedule} (h1 : Run L u s1 v) (h2 : Run L v s2 w) : Run L u (s1 ++ s2) w := by
  induction h1 with
  | nil => exact h2
  | cons hst _ ih => exact Run.cons hst (ih h2)

private theorem counter_value_notify_eq_sum_arrivals (N C T : Nat) (tr : Trace)
    (hBar : ∀ a e, (a, e) ∈ tr → ∀ b, e.bump? = some b → b.counter = notifyBarrierCounter →
      b.op = .add ∧ b.amount = 1 ∧ ∃ r < N, a = inPlaceK27NotifyAgent r) :
    Counter.value (inPlaceExtK27Launch N C T).initialCount tr notifyBarrierCounter =
      (List.range N).foldl (fun acc r => acc + tr.arrivals (inPlaceK27NotifyAgent r) notifyBarrierCounter) 0 := by
  induction tr using List.reverseRecOn with
  | nil =>
    have hZ : ∀ (xs : List Nat) (acc : Nat),
        xs.foldl (fun a r => a + Trace.arrivals ([] : Trace) (inPlaceK27NotifyAgent r) notifyBarrierCounter) acc = acc := by
      intro xs; induction xs with
      | nil => intro _; rfl
      | cons x xs ih => intro acc; simpa [Trace.arrivals] using ih acc
    simpa [Counter.value, inPlaceExtK27Launch, Launch.initialCount] using (hZ (List.range N) 0).symm
  | append_singleton xs ae ih =>
    rcases ae with ⟨a, e⟩
    have hPrev := ih (fun a' e' hmem => hBar a' e' (List.mem_append_left _ hmem))
    have hFoldAdd : ∀ (rs : List Nat) (acc : Nat) (f g : Nat → Nat),
        rs.foldl (fun s r => s + (f r + g r)) acc =
        rs.foldl (fun s r => s + f r) acc + rs.foldl (fun s r => s + g r) 0 := by
      intro rs
      induction rs with
      | nil => intro acc f g; simp
      | cons r rs ihr =>
        intro acc f g
        simp only [List.foldl_cons, Nat.zero_add]
        have h1 := ihr (acc + (f r + g r)) f g
        have hShift : ∀ (l : List Nat) (k : Nat) (h : Nat → Nat),
            l.foldl (fun s x => s + h x) k = k + l.foldl (fun s x => s + h x) 0 := by
          intro l; induction l with
          | nil => intro k h; simp
          | cons y ys ihl =>
            intro k h
            simp only [List.foldl_cons, Nat.zero_add]
            rw [ihl (k + h y) h, ihl (h y) h]; omega
        rw [h1, hShift rs (acc + f r) f, hShift rs (g r) g, hShift rs (acc + (f r + g r)) f]
        omega
    have hArrStep : ∀ r, Trace.arrivals (xs ++ [(a, e)]) (inPlaceK27NotifyAgent r) notifyBarrierCounter =
        Trace.arrivals xs (inPlaceK27NotifyAgent r) notifyBarrierCounter +
        Trace.arrivals ([(a, e)] : Trace) (inPlaceK27NotifyAgent r) notifyBarrierCounter := by
      intro r; simp [Trace.arrivals, List.countP_append]
    simp_rw [hArrStep]
    rw [hFoldAdd]
    simp only [Counter.value, List.foldl_append, List.foldl_cons, List.foldl_nil]
    unfold Counter.value at hPrev
    rw [hPrev]
    cases hb : e.bump? with
    | none =>
      dsimp only
      have hZero : (List.range N).foldl (fun acc r => acc + Trace.arrivals ([(a, e)] : Trace) (inPlaceK27NotifyAgent r) notifyBarrierCounter) 0 = 0 := by
        have hEach : ∀ r, Trace.arrivals ([(a, e)] : Trace) (inPlaceK27NotifyAgent r) notifyBarrierCounter = 0 := fun r => by
          simp [Trace.arrivals, hb]
        simp_rw [hEach]
        clear hEach
        induction List.range N with
        | nil => rfl
        | cons _ _ ih0 => simpa using ih0
      omega
    | some b =>
      by_cases hC : b.counter = notifyBarrierCounter
      · obtain ⟨hop, hamt, r0, hr0, rfl⟩ := hBar a e (List.mem_append_right _ List.mem_cons_self) b hb hC
        simp only [hC, ↓reduceIte, hop, hamt, SignalOp.apply]
        have hOne : (List.range N).foldl (fun acc r => acc + Trace.arrivals ([(inPlaceK27NotifyAgent r0, e)] : Trace) (inPlaceK27NotifyAgent r) notifyBarrierCounter) 0 = 1 := by
          have hEach : ∀ r, Trace.arrivals ([(inPlaceK27NotifyAgent r0, e)] : Trace) (inPlaceK27NotifyAgent r) notifyBarrierCounter =
              if r = r0 then 1 else 0 := by
            intro r
            by_cases hEq : r = r0
            · subst hEq; simp [Trace.arrivals, hb, hC]
            · have hneA : inPlaceK27NotifyAgent r0 ≠ inPlaceK27NotifyAgent r := fun h => hEq (inPlaceK27_notify_inj h).symm
              simp [Trace.arrivals, hb, hC, hneA, hEq]
          simp_rw [hEach]
          have hFoldDelta : ∀ (l : List Nat) (acc : Nat), l.Nodup →
              l.foldl (fun s r => s + if r = r0 then 1 else 0) acc = acc + if r0 ∈ l then 1 else 0 := by
            intro l; induction l with
            | nil => intro acc _; simp
            | cons x xs ihl =>
              intro acc hnd
              obtain ⟨hxNot, hnd'⟩ := List.nodup_cons.mp hnd
              simp only [List.foldl_cons, List.mem_cons]
              rw [ihl _ hnd']
              by_cases hxr : x = r0
              · subst hxr; simp [hxNot]
              · have hne : r0 ≠ x := Ne.symm hxr
                simp [hxr, hne]
          have hMem : r0 ∈ List.range N := List.mem_range.mpr hr0
          rw [hFoldDelta (List.range N) 0 List.nodup_range, if_pos hMem]
        rw [hOne]
      · simp only [hC, ↓reduceIte]
        have hZero : (List.range N).foldl (fun acc r => acc + Trace.arrivals ([(a, e)] : Trace) (inPlaceK27NotifyAgent r) notifyBarrierCounter) 0 = 0 := by
          have hEach : ∀ r, Trace.arrivals ([(a, e)] : Trace) (inPlaceK27NotifyAgent r) notifyBarrierCounter = 0 := fun r => by
            simp [Trace.arrivals, hb, hC]
          simp_rw [hEach]
          clear hEach
          induction List.range N with
          | nil => rfl
          | cons _ _ ih0 => simpa using ih0
        omega

/-- Remaining pre-barrier steps for notify agent `r` (0 once at `notifyBarWait`/`notifyDone`/`none`). -/
private def notifyPreMeasure (N C : Nat) (cur : Option (Cursor InPlaceK27PC)) : Nat :=
  match cur with
  | none => 0
  | some (.ready (.notifyZero k)) => 2 * (2 * C * N - k) + 2 * N + 2
  | some (.waiting _ _ _) => 1
  | some (.ready (.notifyBarrierWord t)) => 2 * (N - t) + 2
  | some (.ready .notifyBarArrive) => 2
  | some (.ready .notifyBarWait) => 0
  | some (.ready .notifyDone) => 0
  | some (.ready _) => 0

/-- Step any notify agent `r` to `ready .notifyBarWait` (or `none` / `ready .notifyDone`),
strictly advancing to `arrivals = 1`. -/
private theorem inPlaceK27_advance_notify_to_wait {N C T : Nat} {σ₀ : DistState}
    (hCnt : K24BarrierCounting N σ₀) (r : Nat) (hr : r < N) :
    ∀ {sc0 : Schedule} {s : Config InPlaceK27PC},
      Run (inPlaceExtK27Launch N C T) ((inPlaceExtK27Launch N C T).initial σ₀) sc0 s →
      ∃ rest g, Run (inPlaceExtK27Launch N C T) s rest g ∧
        (g.pc (inPlaceK27NotifyAgent r) = none ∨
         g.pc (inPlaceK27NotifyAgent r) = some (.ready .notifyDone) ∨
         g.pc (inPlaceK27NotifyAgent r) = some (.ready .notifyBarWait) ∨
         ∃ h tl k, g.pc (inPlaceK27NotifyAgent r) = some (.waiting h tl k) ∧
           g.trace.arrivals (inPlaceK27NotifyAgent r) notifyBarrierCounter = 1) := by
  -- Direct step-by-step helper per phase:
  have hFromArrive : ∀ {sc0 : Schedule} {s : Config InPlaceK27PC},
      Run (inPlaceExtK27Launch N C T) ((inPlaceExtK27Launch N C T).initial σ₀) sc0 s →
      s.pc (inPlaceK27NotifyAgent r) = some (.ready .notifyBarArrive) →
      ∃ rest g, Run (inPlaceExtK27Launch N C T) s rest g ∧
        g.pc (inPlaceK27NotifyAgent r) = some (.ready .notifyBarWait) := by
    intro sc0 s hRun hpc
    let s1 := inPlaceK27StepReadyCfg N C T s (inPlaceK27NotifyAgent r) .notifyBarArrive
    have hSt1 : step (inPlaceExtK27Launch N C T) s (.agent (inPlaceK27NotifyAgent r)) s1 :=
      inPlaceK27_step_ready_cfg hpc
    have hpc1 : s1.pc (inPlaceK27NotifyAgent r) =
        some (.waiting ⟨inPlaceK27NotifyAgent r, .bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩, .noValue⟩
          [] (fun _ => .notifyBarWait)) := by
      simp [s1, inPlaceK27StepReadyCfg, Function.update_self, inPlaceExtK27Launch, inPlaceK27NotifyAgent, hr, inPlaceK27NotifyNext, Next.cursor]
    have hRun1 := inPlaceK27_run_trans hRun (Run.cons hSt1 (Run.nil _))
    have hNoIF1 := inPlaceK27_no_inFlight hRun1
    have hAcc1 : (Event.bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩).AccessibleBy
        (inPlaceExtK27Launch N C T).symm (inPlaceK27NotifyAgent r) :=
      inPlaceK27_ev_acc_global (fun _ _ _ hA => by simp [Event.accesses, Bump.accesses, notifyBarrierCounter] at hA)
    have hSt2 : step (inPlaceExtK27Launch N C T) s1 (.agent (inPlaceK27NotifyAgent r)) _ :=
      step.fire hpc1 (fun x hx => by simp at hx; subst hx; exact ⟨rfl, rfl⟩)
        (FireGroup.cons hAcc1 (fun _ p _ _ => hNoIF1 p) (fun hPF => by simp [PendingFence] at hPF)
          (Fire.bump _ _ _ (fun _ => rfl)) (FireGroup.nil _))
    exact ⟨[_, _], _, Run.cons hSt1 (Run.cons hSt2 (Run.nil _)), by simp [Function.update_self]⟩
  have hFromBW : ∀ (rem : Nat) {sc0 : Schedule} {s : Config InPlaceK27PC},
      Run (inPlaceExtK27Launch N C T) ((inPlaceExtK27Launch N C T).initial σ₀) sc0 s →
      ∀ t, t < N → N - t = rem →
      s.pc (inPlaceK27NotifyAgent r) = some (.ready (.notifyBarrierWord t)) →
      ∃ rest g, Run (inPlaceExtK27Launch N C T) s rest g ∧
        g.pc (inPlaceK27NotifyAgent r) = some (.ready .notifyBarWait) := by
    intro rem
    induction rem with
    | zero => intro _ _ _ t ht hEq; omega
    | succ rem ih =>
      intro sc0 s hRun t ht hEq hpc
      let s1 := inPlaceK27StepReadyCfg N C T s (inPlaceK27NotifyAgent r) (.notifyBarrierWord t)
      have hSt1 : step (inPlaceExtK27Launch N C T) s (.agent (inPlaceK27NotifyAgent r)) s1 :=
        inPlaceK27_step_ready_cfg hpc
      have hRun1 := inPlaceK27_run_trans hRun (Run.cons hSt1 (Run.nil _))
      have hNoIF1 := inPlaceK27_no_inFlight hRun1
      have hpc1 : s1.pc (inPlaceK27NotifyAgent r) =
          some (.waiting ⟨inPlaceK27NotifyAgent r,
              .bump ⟨.word ⟨.global r, ⟨"barrier_signal"⟩, t⟩, .add, 1, .atomic .sys .release⟩, .discardAddResult⟩
            [] (fun _ => if t + 1 < N then .notifyBarrierWord (t + 1) else .notifyBarArrive)) := by
        simp [s1, inPlaceK27StepReadyCfg, Function.update_self, inPlaceExtK27Launch, inPlaceK27NotifyAgent, hr, inPlaceK27NotifyNext, ht, Next.cursor]
      obtain ⟨n0, hn0⟩ := hCnt r t hr ht
      have hInv0 := inPlaceK27_inv_run hRun
      have hNok0 := hInv0.notify_ok r hr
      dsimp only at hNok0
      rw [hpc] at hNok0
      have hCell1 : s1.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat n0 :=
        (hNok0.2.2.2.2 t (Nat.le_refl _) ht).trans hn0
      have hRead1 : s1.toMachine.count? (inPlaceExtK27Launch N C T).initialCount
          (.word ⟨.global r, ⟨"barrier_signal"⟩, t⟩) = some n0 := by
        change (s1.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩).readAs .nat = some n0
        rw [hCell1]; rfl
      have hAcc1 : (Event.bump ⟨.word ⟨.global r, ⟨"barrier_signal"⟩, t⟩, .add, 1, .atomic .sys .release⟩).AccessibleBy
          (inPlaceExtK27Launch N C T).symm (inPlaceK27NotifyAgent r) :=
        inPlaceK27_ev_acc_global (fun _ p _ hA => by simp [Event.accesses, Bump.accesses] at hA; obtain ⟨_, rfl, _⟩ := hA; exact ⟨r, rfl⟩)
      have hSt2 : step (inPlaceExtK27Launch N C T) s1 (.agent (inPlaceK27NotifyAgent r)) _ :=
        step.fire hpc1 (fun x hx => by simp at hx; subst hx; exact ⟨rfl, rfl⟩)
          (FireGroup.cons hAcc1 (fun _ p _ _ => hNoIF1 p) (fun hPF => by simp [PendingFence] at hPF)
            (Fire.discardAdd _ _ _ _ n0 hRead1) (FireGroup.nil _))
      have hRun2 := inPlaceK27_run_trans hRun1 (Run.cons hSt2 (Run.nil _))
      by_cases hNextT : t + 1 < N
      · obtain ⟨rest, g, hRest, hDone⟩ := ih hRun2 (t + 1) hNextT (by omega) (by simp [Function.update_self, hNextT])
        exact ⟨_ :: _ :: rest, g, Run.cons hSt1 (Run.cons hSt2 hRest), hDone⟩
      · obtain ⟨rest, g, hRest, hDone⟩ := hFromArrive hRun2 (by simp [Function.update_self, hNextT])
        exact ⟨_ :: _ :: rest, g, Run.cons hSt1 (Run.cons hSt2 hRest), hDone⟩
  have hFromZero : ∀ (rem : Nat) {sc0 : Schedule} {s : Config InPlaceK27PC},
      Run (inPlaceExtK27Launch N C T) ((inPlaceExtK27Launch N C T).initial σ₀) sc0 s →
      ∀ k, k < 2 * C * N → 2 * C * N - k = rem →
      s.pc (inPlaceK27NotifyAgent r) = some (.ready (.notifyZero k)) →
      ∃ rest g, Run (inPlaceExtK27Launch N C T) s rest g ∧
        g.pc (inPlaceK27NotifyAgent r) = some (.ready .notifyBarWait) := by
    intro rem
    induction rem with
    | zero => intro _ _ _ k hk hEq; omega
    | succ rem ih =>
      intro sc0 s hRun k hk hEq hpc
      let s1 := inPlaceK27StepReadyCfg N C T s (inPlaceK27NotifyAgent r) (.notifyZero k)
      have hSt1 : step (inPlaceExtK27Launch N C T) s (.agent (inPlaceK27NotifyAgent r)) s1 :=
        inPlaceK27_step_ready_cfg hpc
      have hRun1 := inPlaceK27_run_trans hRun (Run.cons hSt1 (Run.nil _))
      have hNoIF1 := inPlaceK27_no_inFlight hRun1
      let pair := k / 2; let c0 := pair / N; let d0 := pair % N
      let addr0 := if k % 2 = 0 then extChannelHead c0 r d0 else extChannelTail c0 r d0
      have hpc1 : s1.pc (inPlaceK27NotifyAgent r) =
          some (.waiting ⟨inPlaceK27NotifyAgent r, .access .store addr0 .plain, .store (.of .nat 0)⟩
            [] (fun _ => if k + 1 < 2 * C * N then .notifyZero (k + 1)
                         else if 0 < N then .notifyBarrierWord 0 else .notifyBarArrive)) := by
        simp [s1, inPlaceK27StepReadyCfg, Function.update_self, inPlaceExtK27Launch, inPlaceK27NotifyAgent, hr, inPlaceK27NotifyNext, hk, Next.cursor, addr0, pair, c0, d0]
      have hAcc1 : (Event.access .store addr0 .plain).AccessibleBy
          (inPlaceExtK27Launch N C T).symm (inPlaceK27NotifyAgent r) :=
        inPlaceK27_ev_acc_global (fun _ p _ hA => by
          simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hA; obtain ⟨_, rfl, _⟩ := hA
          dsimp only [addr0]; split_ifs <;> exact ⟨_, rfl⟩)
      have hSt2 : step (inPlaceExtK27Launch N C T) s1 (.agent (inPlaceK27NotifyAgent r)) _ :=
        step.fire hpc1 (fun x hx => by simp at hx; subst hx; exact ⟨rfl, rfl⟩)
          (FireGroup.cons hAcc1 (fun _ p _ _ => hNoIF1 p) (fun hPF => by simp [PendingFence] at hPF)
            (Fire.store _ _ _ _) (FireGroup.nil _))
      have hRun2 := inPlaceK27_run_trans hRun1 (Run.cons hSt2 (Run.nil _))
      by_cases hNextK : k + 1 < 2 * C * N
      · obtain ⟨rest, g, hRest, hDone⟩ := ih hRun2 (k + 1) hNextK (by omega) (by simp [Function.update_self, hNextK])
        exact ⟨_ :: _ :: rest, g, Run.cons hSt1 (Run.cons hSt2 hRest), hDone⟩
      · have hNPos : 0 < N := Nat.lt_of_le_of_lt (Nat.zero_le _) hr
        obtain ⟨rest, g, hRest, hDone⟩ := hFromBW N hRun2 0 hNPos (by omega) (by simp [Function.update_self, hNextK, hNPos])
        exact ⟨_ :: _ :: rest, g, Run.cons hSt1 (Run.cons hSt2 hRest), hDone⟩
  intro sc0 s hRun
  have hInv := inPlaceK27_inv_run hRun
  have hNoIF := inPlaceK27_no_inFlight hRun
  have hNok := hInv.notify_ok r hr
  dsimp only at hNok
  cases hpc : s.pc (inPlaceK27NotifyAgent r) with
  | none => exact ⟨[], s, Run.nil _, Or.inl hpc⟩
  | some cur =>
    rw [hpc] at hNok
    cases cur with
    | ready pc =>
      cases pc with
      | notifyDone => exact ⟨[], s, Run.nil _, Or.inr (Or.inl hpc)⟩
      | notifyBarWait => exact ⟨[], s, Run.nil _, Or.inr (Or.inr (Or.inl hpc))⟩
      | notifyBarArrive =>
        obtain ⟨rest, g, hR, hW⟩ := hFromArrive hRun hpc
        exact ⟨rest, g, hR, Or.inr (Or.inr (Or.inl hW))⟩
      | notifyBarrierWord t =>
        obtain ⟨rest, g, hR, hW⟩ := hFromBW (N - t) hRun t hNok.1 rfl hpc
        exact ⟨rest, g, hR, Or.inr (Or.inr (Or.inl hW))⟩
      | notifyZero k =>
        obtain ⟨rest, g, hR, hW⟩ := hFromZero (2 * C * N - k) hRun k hNok.1 rfl hpc
        exact ⟨rest, g, hR, Or.inr (Or.inr (Or.inl hW))⟩
      | _ => exact False.elim hNok
    | waiting h tl cont =>
      obtain ⟨rfl, pc, hNext, hState⟩ := hNok
      cases pc with
      | notifyBarWait =>
        exact ⟨[], s, Run.nil _, Or.inr (Or.inr (Or.inr ⟨h, [], cont, hpc, hState.1⟩))⟩
      | notifyBarArrive =>
        simp only [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hr, ↓reduceIte, inPlaceK27NotifyNext, Next.emitGroup.injEq] at hNext
        obtain ⟨rfl, _, rfl⟩ := hNext
        have hAcc : (Event.bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩).AccessibleBy
            (inPlaceExtK27Launch N C T).symm (inPlaceK27NotifyAgent r) :=
          inPlaceK27_ev_acc_global (fun _ _ _ hA => by simp [Event.accesses, Bump.accesses, notifyBarrierCounter] at hA)
        have hSt : step (inPlaceExtK27Launch N C T) s (.agent (inPlaceK27NotifyAgent r)) _ :=
          step.fire hpc (fun x hx => by simp at hx; subst hx; exact ⟨rfl, rfl⟩)
            (FireGroup.cons hAcc (fun _ p _ _ => hNoIF p) (fun hPF => by simp [PendingFence] at hPF)
              (Fire.bump _ _ _ (fun _ => rfl)) (FireGroup.nil _))
        exact ⟨[_], _, Run.cons hSt (Run.nil _), Or.inr (Or.inr (Or.inl (by simp [Function.update_self])))⟩
      | notifyBarrierWord t =>
        have ht := hState.1
        simp only [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hr, ↓reduceIte, inPlaceK27NotifyNext, ht, Next.emitGroup.injEq] at hNext
        obtain ⟨rfl, _, rfl⟩ := hNext
        obtain ⟨n0, hn0⟩ := hCnt r t hr ht
        have hCell : s.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat n0 :=
          (hState.2.2.2.2 t (Nat.le_refl _) ht).trans hn0
        have hRead : s.toMachine.count? (inPlaceExtK27Launch N C T).initialCount
            (.word ⟨.global r, ⟨"barrier_signal"⟩, t⟩) = some n0 := by
          change (s.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩).readAs .nat = some n0
          rw [hCell]; rfl
        have hAcc : (Event.bump ⟨.word ⟨.global r, ⟨"barrier_signal"⟩, t⟩, .add, 1, .atomic .sys .release⟩).AccessibleBy
            (inPlaceExtK27Launch N C T).symm (inPlaceK27NotifyAgent r) :=
          inPlaceK27_ev_acc_global (fun _ p _ hA => by simp [Event.accesses, Bump.accesses] at hA; obtain ⟨_, rfl, _⟩ := hA; exact ⟨r, rfl⟩)
        have hSt : step (inPlaceExtK27Launch N C T) s (.agent (inPlaceK27NotifyAgent r)) _ :=
          step.fire hpc (fun x hx => by simp at hx; subst hx; exact ⟨rfl, rfl⟩)
            (FireGroup.cons hAcc (fun _ p _ _ => hNoIF p) (fun hPF => by simp [PendingFence] at hPF)
              (Fire.discardAdd _ _ _ _ n0 hRead) (FireGroup.nil _))
        have hRun1 := inPlaceK27_run_trans hRun (Run.cons hSt (Run.nil _))
        by_cases hNextT : t + 1 < N
        · obtain ⟨rest, g, hR, hW⟩ := hFromBW (N - (t + 1)) hRun1 (t + 1) hNextT rfl (by simp [Function.update_self, hNextT])
          exact ⟨_ :: rest, g, Run.cons hSt hR, Or.inr (Or.inr (Or.inl hW))⟩
        · obtain ⟨rest, g, hR, hW⟩ := hFromArrive hRun1 (by simp [Function.update_self, hNextT])
          exact ⟨_ :: rest, g, Run.cons hSt hR, Or.inr (Or.inr (Or.inl hW))⟩
      | notifyZero k =>
        have hk := hState.1
        simp only [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hr, ↓reduceIte, inPlaceK27NotifyNext, hk, Next.emitGroup.injEq] at hNext
        obtain ⟨rfl, _, rfl⟩ := hNext
        have hAcc : (Event.access .store (if k % 2 = 0 then extChannelHead (k / 2 / N) r (k / 2 % N) else extChannelTail (k / 2 / N) r (k / 2 % N)) .plain).AccessibleBy
            (inPlaceExtK27Launch N C T).symm (inPlaceK27NotifyAgent r) :=
          inPlaceK27_ev_acc_global (fun _ p _ hA => by
            simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hA; obtain ⟨_, rfl, _⟩ := hA
            split_ifs <;> exact ⟨_, rfl⟩)
        have hSt : step (inPlaceExtK27Launch N C T) s (.agent (inPlaceK27NotifyAgent r)) _ :=
          step.fire hpc (fun x hx => by simp at hx; subst hx; exact ⟨rfl, rfl⟩)
            (FireGroup.cons hAcc (fun _ p _ _ => hNoIF p) (fun hPF => by simp [PendingFence] at hPF)
              (Fire.store _ _ _ _) (FireGroup.nil _))
        have hRun1 := inPlaceK27_run_trans hRun (Run.cons hSt (Run.nil _))
        by_cases hNextK : k + 1 < 2 * C * N
        · obtain ⟨rest, g, hR, hW⟩ := hFromZero (2 * C * N - (k + 1)) hRun1 (k + 1) hNextK rfl (by simp [Function.update_self, hNextK])
          exact ⟨_ :: rest, g, Run.cons hSt hR, Or.inr (Or.inr (Or.inl hW))⟩
        · have hNPos : 0 < N := Nat.lt_of_le_of_lt (Nat.zero_le _) hr
          obtain ⟨rest, g, hR, hW⟩ := hFromBW N hRun1 0 hNPos (by omega) (by simp [Function.update_self, hNextK, hNPos])
          exact ⟨_ :: rest, g, Run.cons hSt hR, Or.inr (Or.inr (Or.inl hW))⟩
      | _ => exact False.elim hState

/-- Finish a single scan agent `(r, c, d)` from ANY reachable state (affecting only `a`'s PC). -/
private theorem inPlaceK27_finish_scan {N C T : Nat} {σ₀ : DistState}
    (r c d : Nat) (hr : r < N) (hc : c < C) (hd : d < N) :
    ∀ {sc0 : Schedule} {s : Config InPlaceK27PC},
      Run (inPlaceExtK27Launch N C T) ((inPlaceExtK27Launch N C T).initial σ₀) sc0 s →
      ∃ rest g, Run (inPlaceExtK27Launch N C T) s rest g ∧
        g.pc (inPlaceK27ScanAgent r c d) = none ∧
        ∀ b, b ≠ inPlaceK27ScanAgent r c d → g.pc b = s.pc b := by
  have hFromDone : ∀ {sc0 : Schedule} {s : Config InPlaceK27PC},
      Run (inPlaceExtK27Launch N C T) ((inPlaceExtK27Launch N C T).initial σ₀) sc0 s →
      s.pc (inPlaceK27ScanAgent r c d) = some (.ready .scanDone) →
      ∃ rest g, Run (inPlaceExtK27Launch N C T) s rest g ∧
        g.pc (inPlaceK27ScanAgent r c d) = none ∧
        ∀ b, b ≠ inPlaceK27ScanAgent r c d → g.pc b = s.pc b := by
    intro sc0 s _ hpc
    let s1 := inPlaceK27StepReadyCfg N C T s (inPlaceK27ScanAgent r c d) .scanDone
    have hSt1 : step (inPlaceExtK27Launch N C T) s (.agent (inPlaceK27ScanAgent r c d)) s1 :=
      inPlaceK27_step_ready_cfg hpc
    refine ⟨[_], s1, Run.cons hSt1 (Run.nil _), ?_, ?_⟩
    · simp [s1, inPlaceK27StepReadyCfg, Function.update_self, inPlaceExtK27Launch, inPlaceK27ScanAgent, hr, hc, hd, inPlaceK27ScanNext, Next.cursor]
    · intro b hb; simp [s1, inPlaceK27StepReadyCfg, Function.update_of_ne hb]
  have hFromLoad : ∀ (rem : Nat) {sc0 : Schedule} {s : Config InPlaceK27PC},
      Run (inPlaceExtK27Launch N C T) ((inPlaceExtK27Launch N C T).initial σ₀) sc0 s →
      ∀ lh, s.pc (inPlaceK27ScanAgent r c d) = some (.ready (.scanLoad rem lh)) →
      ∃ rest g, Run (inPlaceExtK27Launch N C T) s rest g ∧
        g.pc (inPlaceK27ScanAgent r c d) = none ∧
        ∀ b, b ≠ inPlaceK27ScanAgent r c d → g.pc b = s.pc b := by
    intro rem
    induction rem with
    | zero =>
      intro sc0 s hRun lh hpc
      have hInv := inPlaceK27_inv_run hRun
      have hSok := hInv.scan_ok r c d hr hc hd
      dsimp only at hSok
      rw [hpc] at hSok; exact absurd hSok.1 (Nat.lt_irrefl 0)
    | succ k ih =>
      intro sc0 s hRun lh hpc
      -- 4 steps: segment (load) → fire (load) → segment (store) → fire (store)
      let s1 := inPlaceK27StepReadyCfg N C T s (inPlaceK27ScanAgent r c d) (.scanLoad (k + 1) lh)
      have hSt1 : step (inPlaceExtK27Launch N C T) s (.agent (inPlaceK27ScanAgent r c d)) s1 :=
        inPlaceK27_step_ready_cfg hpc
      have hRun1 := inPlaceK27_run_trans hRun (Run.cons hSt1 (Run.nil _))
      have hNoIF1 := inPlaceK27_no_inFlight hRun1
      have hpc1 : s1.pc (inPlaceK27ScanAgent r c d) =
          some (.waiting ⟨inPlaceK27ScanAgent r c d, .access .load (extSendHeadAddr N r (extChTokenStart C T c + k) d) .plain, .noValue⟩
            [] (fun vs => .scanStore k lh (readIntCellOpt vs.head?.join))) := by
        simp [s1, inPlaceK27StepReadyCfg, Function.update_self, inPlaceExtK27Launch, inPlaceK27ScanAgent, hr, hc, hd,
          inPlaceK27ScanNext, inPlaceScanLo, repairedInPlaceK27Variant, Next.cursor]
      have hAccL : (Event.access .load (extSendHeadAddr N r (extChTokenStart C T c + k) d) .plain).AccessibleBy
          (inPlaceExtK27Launch N C T).symm (inPlaceK27ScanAgent r c d) :=
        inPlaceK27_ev_acc_global (fun _ p _ hA => by simp [Event.accesses, extSendHeadAddr] at hA; obtain ⟨_, rfl, _⟩ := hA; exact ⟨r, rfl⟩)
      let v0 := readIntCellOpt (some (s1.mem.cell (extSendHeadAddr N r (extChTokenStart C T c + k) d)))
      let s2 : Config InPlaceK27PC :=
        Config.mk (Machine.mk s1.mem (s1.history ++ [.issued (inPlaceK27ScanAgent r c d) ⟨inPlaceK27ScanAgent r c d, .access .load (extSendHeadAddr N r (extChTokenStart C T c + k) d) .plain, .noValue⟩]) s1.pending)
          (Function.update s1.pc (inPlaceK27ScanAgent r c d) (some (Cursor.ready (InPlaceK27PC.scanStore k lh v0))))
      have hSt2 : step (inPlaceExtK27Launch N C T) s1 (.agent (inPlaceK27ScanAgent r c d)) s2 :=
        step.fire hpc1 (fun x hx => by simp at hx; subst hx; exact ⟨rfl, rfl⟩)
          (FireGroup.cons hAccL (fun _ p _ _ => hNoIF1 p) (fun hPF => by simp [PendingFence] at hPF)
            (Fire.load _ _ _) (FireGroup.nil _))
      have hRun2 := inPlaceK27_run_trans hRun1 (Run.cons hSt2 (Run.nil _))
      have hpc2 : s2.pc (inPlaceK27ScanAgent r c d) = some (Cursor.ready (InPlaceK27PC.scanStore k lh v0)) := by simp [s2, Function.update_self]
      let s3 := inPlaceK27StepReadyCfg N C T s2 (inPlaceK27ScanAgent r c d) (.scanStore k lh v0)
      have hSt3 : step (inPlaceExtK27Launch N C T) s2 (.agent (inPlaceK27ScanAgent r c d)) s3 :=
        inPlaceK27_step_ready_cfg hpc2
      have hRun3 := inPlaceK27_run_trans hRun2 (Run.cons hSt3 (Run.nil _))
      have hNoIF3 := inPlaceK27_no_inFlight hRun3
      have hpc3 : s3.pc (inPlaceK27ScanAgent r c d) =
          some (.waiting ⟨inPlaceK27ScanAgent r c d, .access .store (extSendHeadAddr N r (extChTokenStart C T c + k) d) .plain,
              .store (.of .int (if 0 ≤ v0 then v0 else -(lh : Int) - 1))⟩
            [] (fun _ => if k = 0 then .scanDone else .scanLoad k (if 0 ≤ v0 then v0.toNat else lh))) := by
        simp [s3, inPlaceK27StepReadyCfg, Function.update_self, inPlaceExtK27Launch, inPlaceK27ScanAgent, hr, hc, hd,
          inPlaceK27ScanNext, inPlaceScanLo, repairedInPlaceK27Variant, Next.cursor]
      have hAccS : (Event.access .store (extSendHeadAddr N r (extChTokenStart C T c + k) d) .plain).AccessibleBy
          (inPlaceExtK27Launch N C T).symm (inPlaceK27ScanAgent r c d) :=
        inPlaceK27_ev_acc_global (fun _ p _ hA => by simp [Event.accesses, extSendHeadAddr] at hA; obtain ⟨_, rfl, _⟩ := hA; exact ⟨r, rfl⟩)
      have hSt4 : step (inPlaceExtK27Launch N C T) s3 (.agent (inPlaceK27ScanAgent r c d)) _ :=
        step.fire hpc3 (fun x hx => by simp at hx; subst hx; exact ⟨rfl, rfl⟩)
          (FireGroup.cons hAccS (fun _ p _ _ => hNoIF3 p) (fun hPF => by simp [PendingFence] at hPF)
            (Fire.store _ _ _ _) (FireGroup.nil _))
      have hRun4 := inPlaceK27_run_trans hRun3 (Run.cons hSt4 (Run.nil _))
      by_cases hk0 : k = 0
      · obtain ⟨rest, g, hR, hNone, hO⟩ := hFromDone hRun4 (by simp [Function.update_self, hk0])
        exact ⟨_ :: _ :: _ :: _ :: rest, g, Run.cons hSt1 (Run.cons hSt2 (Run.cons hSt3 (Run.cons hSt4 hR))),
          hNone, fun b hb => (hO b hb).trans (by simp [s3, s2, s1, inPlaceK27StepReadyCfg, Function.update_of_ne hb])⟩
      · obtain ⟨rest, g, hR, hNone, hO⟩ := ih hRun4 (if 0 ≤ v0 then v0.toNat else lh) (by simp [Function.update_self, hk0])
        exact ⟨_ :: _ :: _ :: _ :: rest, g, Run.cons hSt1 (Run.cons hSt2 (Run.cons hSt3 (Run.cons hSt4 hR))),
          hNone, fun b hb => (hO b hb).trans (by simp [s3, s2, s1, inPlaceK27StepReadyCfg, Function.update_of_ne hb])⟩
  intro sc0 s hRun
  have hInv := inPlaceK27_inv_run hRun
  have hNoIF := inPlaceK27_no_inFlight hRun
  have hSok := hInv.scan_ok r c d hr hc hd
  dsimp only at hSok
  cases hpc : s.pc (inPlaceK27ScanAgent r c d) with
  | none => exact ⟨[], s, Run.nil _, hpc, fun _ _ => rfl⟩
  | some cur =>
    rw [hpc] at hSok
    cases cur with
    | ready pc =>
      cases pc with
      | scanDone => exact hFromDone hRun hpc
      | scanLoad rem lh => exact hFromLoad rem hRun lh hpc
      | scanStore k lh val =>
        let s1 := inPlaceK27StepReadyCfg N C T s (inPlaceK27ScanAgent r c d) (.scanStore k lh val)
        have hSt1 : step (inPlaceExtK27Launch N C T) s (.agent (inPlaceK27ScanAgent r c d)) s1 :=
          inPlaceK27_step_ready_cfg hpc
        have hRun1 := inPlaceK27_run_trans hRun (Run.cons hSt1 (Run.nil _))
        have hNoIF1 := inPlaceK27_no_inFlight hRun1
        have hpc1 : s1.pc (inPlaceK27ScanAgent r c d) =
            some (.waiting ⟨inPlaceK27ScanAgent r c d, .access .store (extSendHeadAddr N r (extChTokenStart C T c + k) d) .plain,
                .store (.of .int (if 0 ≤ val then val else -(lh : Int) - 1))⟩
              [] (fun _ => if k = 0 then .scanDone else .scanLoad k (if 0 ≤ val then val.toNat else lh))) := by
          simp [s1, inPlaceK27StepReadyCfg, Function.update_self, inPlaceExtK27Launch, inPlaceK27ScanAgent, hr, hc, hd,
            inPlaceK27ScanNext, inPlaceScanLo, repairedInPlaceK27Variant, Next.cursor]
        have hAccS : (Event.access .store (extSendHeadAddr N r (extChTokenStart C T c + k) d) .plain).AccessibleBy
            (inPlaceExtK27Launch N C T).symm (inPlaceK27ScanAgent r c d) :=
          inPlaceK27_ev_acc_global (fun _ p _ hA => by simp [Event.accesses, extSendHeadAddr] at hA; obtain ⟨_, rfl, _⟩ := hA; exact ⟨r, rfl⟩)
        have hSt2 : step (inPlaceExtK27Launch N C T) s1 (.agent (inPlaceK27ScanAgent r c d)) _ :=
          step.fire hpc1 (fun x hx => by simp at hx; subst hx; exact ⟨rfl, rfl⟩)
            (FireGroup.cons hAccS (fun _ p _ _ => hNoIF1 p) (fun hPF => by simp [PendingFence] at hPF)
              (Fire.store _ _ _ _) (FireGroup.nil _))
        have hRun2 := inPlaceK27_run_trans hRun1 (Run.cons hSt2 (Run.nil _))
        by_cases hk0 : k = 0
        · obtain ⟨rest, g, hR, hNone, hO⟩ := hFromDone hRun2 (by simp [Function.update_self, hk0])
          exact ⟨_ :: _ :: rest, g, Run.cons hSt1 (Run.cons hSt2 hR), hNone, fun b hb => (hO b hb).trans (by simp [s1, inPlaceK27StepReadyCfg, Function.update_of_ne hb])⟩
        · obtain ⟨rest, g, hR, hNone, hO⟩ := hFromLoad k hRun2 (if 0 ≤ val then val.toNat else lh) (by simp [Function.update_self, hk0])
          exact ⟨_ :: _ :: rest, g, Run.cons hSt1 (Run.cons hSt2 hR), hNone, fun b hb => (hO b hb).trans (by simp [s1, inPlaceK27StepReadyCfg, Function.update_of_ne hb])⟩
      | _ => exact False.elim hSok
    | waiting h tl cont =>
      obtain ⟨rfl, hDisj⟩ := hSok
      rcases hDisj with ⟨k, lh, rfl, rfl, _⟩ | ⟨k, lh, val, rfl, rfl, _, _⟩
      · have hAccL : (Event.access .load (extSendHeadAddr N r (extChTokenStart C T c + k) d) .plain).AccessibleBy
            (inPlaceExtK27Launch N C T).symm (inPlaceK27ScanAgent r c d) :=
          inPlaceK27_ev_acc_global (fun _ p _ hA => by simp [Event.accesses, extSendHeadAddr] at hA; obtain ⟨_, rfl, _⟩ := hA; exact ⟨r, rfl⟩)
        let v0 := readIntCellOpt (some (s.mem.cell (extSendHeadAddr N r (extChTokenStart C T c + k) d)))
        let s1 : Config InPlaceK27PC :=
          Config.mk (Machine.mk s.mem (s.history ++ [.issued (inPlaceK27ScanAgent r c d) ⟨inPlaceK27ScanAgent r c d, .access .load (extSendHeadAddr N r (extChTokenStart C T c + k) d) .plain, .noValue⟩]) s.pending)
            (Function.update s.pc (inPlaceK27ScanAgent r c d) (some (Cursor.ready (InPlaceK27PC.scanStore k lh v0))))
        have hSt : step (inPlaceExtK27Launch N C T) s (.agent (inPlaceK27ScanAgent r c d)) s1 :=
          step.fire hpc (fun x hx => by simp at hx; subst hx; exact ⟨rfl, rfl⟩)
            (FireGroup.cons hAccL (fun _ p _ _ => hNoIF p) (fun hPF => by simp [PendingFence] at hPF)
              (Fire.load _ _ _) (FireGroup.nil _))
        have hRun1 := inPlaceK27_run_trans hRun (Run.cons hSt (Run.nil _))
        have hpc1 : s1.pc (inPlaceK27ScanAgent r c d) = some (Cursor.ready (InPlaceK27PC.scanStore k lh v0)) := by simp [s1, Function.update_self]
        let s2 := inPlaceK27StepReadyCfg N C T s1 (inPlaceK27ScanAgent r c d) (.scanStore k lh v0)
        have hSt2 : step (inPlaceExtK27Launch N C T) s1 (.agent (inPlaceK27ScanAgent r c d)) s2 :=
          inPlaceK27_step_ready_cfg hpc1
        have hRun2 := inPlaceK27_run_trans hRun1 (Run.cons hSt2 (Run.nil _))
        have hNoIF2 := inPlaceK27_no_inFlight hRun2
        have hpc2 : s2.pc (inPlaceK27ScanAgent r c d) =
            some (.waiting ⟨inPlaceK27ScanAgent r c d, .access .store (extSendHeadAddr N r (extChTokenStart C T c + k) d) .plain,
                .store (.of .int (if 0 ≤ v0 then v0 else -(lh : Int) - 1))⟩
              [] (fun _ => if k = 0 then .scanDone else .scanLoad k (if 0 ≤ v0 then v0.toNat else lh))) := by
          simp [s2, inPlaceK27StepReadyCfg, Function.update_self, inPlaceExtK27Launch, inPlaceK27ScanAgent, hr, hc, hd,
            inPlaceK27ScanNext, inPlaceScanLo, repairedInPlaceK27Variant, Next.cursor]
        have hAccS : (Event.access .store (extSendHeadAddr N r (extChTokenStart C T c + k) d) .plain).AccessibleBy
            (inPlaceExtK27Launch N C T).symm (inPlaceK27ScanAgent r c d) :=
          inPlaceK27_ev_acc_global (fun _ p _ hA => by simp [Event.accesses, extSendHeadAddr] at hA; obtain ⟨_, rfl, _⟩ := hA; exact ⟨r, rfl⟩)
        have hSt3 : step (inPlaceExtK27Launch N C T) s2 (.agent (inPlaceK27ScanAgent r c d)) _ :=
          step.fire hpc2 (fun x hx => by simp at hx; subst hx; exact ⟨rfl, rfl⟩)
            (FireGroup.cons hAccS (fun _ p _ _ => hNoIF2 p) (fun hPF => by simp [PendingFence] at hPF)
              (Fire.store _ _ _ _) (FireGroup.nil _))
        have hRun3 := inPlaceK27_run_trans hRun2 (Run.cons hSt3 (Run.nil _))
        by_cases hk0 : k = 0
        · obtain ⟨rest, g, hR, hNone, hO⟩ := hFromDone hRun3 (by simp [Function.update_self, hk0])
          exact ⟨_ :: _ :: _ :: rest, g, Run.cons hSt (Run.cons hSt2 (Run.cons hSt3 hR)), hNone, fun b hb => (hO b hb).trans (by simp [s2, s1, inPlaceK27StepReadyCfg, Function.update_of_ne hb])⟩
        · obtain ⟨rest, g, hR, hNone, hO⟩ := hFromLoad k hRun3 (if 0 ≤ v0 then v0.toNat else lh) (by simp [Function.update_self, hk0])
          exact ⟨_ :: _ :: _ :: rest, g, Run.cons hSt (Run.cons hSt2 (Run.cons hSt3 hR)), hNone, fun b hb => (hO b hb).trans (by simp [s2, s1, inPlaceK27StepReadyCfg, Function.update_of_ne hb])⟩
      · have hAccS : (Event.access .store (extSendHeadAddr N r (extChTokenStart C T c + k) d) .plain).AccessibleBy
            (inPlaceExtK27Launch N C T).symm (inPlaceK27ScanAgent r c d) :=
          inPlaceK27_ev_acc_global (fun _ p _ hA => by simp [Event.accesses, extSendHeadAddr] at hA; obtain ⟨_, rfl, _⟩ := hA; exact ⟨r, rfl⟩)
        have hSt : step (inPlaceExtK27Launch N C T) s (.agent (inPlaceK27ScanAgent r c d)) _ :=
          step.fire hpc (fun x hx => by simp at hx; subst hx; exact ⟨rfl, rfl⟩)
            (FireGroup.cons hAccS (fun _ p _ _ => hNoIF p) (fun hPF => by simp [PendingFence] at hPF)
              (Fire.store _ _ _ _) (FireGroup.nil _))
        have hRun1 := inPlaceK27_run_trans hRun (Run.cons hSt (Run.nil _))
        by_cases hk0 : k = 0
        · obtain ⟨rest, g, hR, hNone, hO⟩ := hFromDone hRun1 (by simp [Function.update_self, hk0])
          exact ⟨_ :: rest, g, Run.cons hSt hR, hNone, fun b hb => (hO b hb).trans (by simp [Function.update_of_ne hb])⟩
        · obtain ⟨rest, g, hR, hNone, hO⟩ := hFromLoad k hRun1 (if 0 ≤ val then val.toNat else lh) (by simp [Function.update_self, hk0])
          exact ⟨_ :: rest, g, Run.cons hSt hR, hNone, fun b hb => (hO b hb).trans (by simp [Function.update_of_ne hb])⟩

/-- UNSIGNED. Concurrent multi-CTA in-place K27 can complete from EVERY reachable prefix under
`K24BarrierCounting N σ₀` (deadlock-freedom)! -/
theorem inPlaceExtK27_canCompleteFromEveryPrefix (N C T : Nat) (σ₀ : DistState)
    (hCnt : K24BarrierCounting N σ₀) :
    CanCompleteFromEveryPrefix (inPlaceExtK27Launch N C T) σ₀ := by
  intro sched f hRun
  -- Phase 1: advance all `N` notify agents to arrival = 1
  have hPhase1 : ∀ k ≤ N, ∀ {sc : Schedule} {s : Config InPlaceK27PC},
      Run (inPlaceExtK27Launch N C T) ((inPlaceExtK27Launch N C T).initial σ₀) sc s →
      (∀ r < k, s.trace.arrivals (inPlaceK27NotifyAgent r) notifyBarrierCounter = 1) →
      ∃ rest g, Run (inPlaceExtK27Launch N C T) s rest g ∧
        ∀ r < N, g.trace.arrivals (inPlaceK27NotifyAgent r) notifyBarrierCounter = 1 := by
    intro k hk
    have hRem : ∀ rem, ∀ k0, k0 + rem = N → ∀ {sc : Schedule} {s : Config InPlaceK27PC},
        Run (inPlaceExtK27Launch N C T) ((inPlaceExtK27Launch N C T).initial σ₀) sc s →
        (∀ r < k0, s.trace.arrivals (inPlaceK27NotifyAgent r) notifyBarrierCounter = 1) →
        ∃ rest g, Run (inPlaceExtK27Launch N C T) s rest g ∧
          ∀ r < N, g.trace.arrivals (inPlaceK27NotifyAgent r) notifyBarrierCounter = 1 := by
      intro rem
      induction rem with
      | zero => intro k0 hEq _ s _ hAll; exact ⟨[], s, Run.nil _, by rwa [← hEq]⟩
      | succ rem ih =>
        intro k0 hEq sc s hR hPrev
        have hk0 : k0 < N := by omega
        obtain ⟨rest1, g1, hR1, hG1⟩ := inPlaceK27_advance_notify_to_wait hCnt k0 hk0 hR
        have hRunG1 := inPlaceK27_run_trans hR hR1
        have hInvG1 := inPlaceK27_inv_run hRunG1
        have hMono : ∀ a, s.trace.arrivals a notifyBarrierCounter ≤ g1.trace.arrivals a notifyBarrierCounter := by
          intro a
          have hPref : ∃ ext, g1.history = s.history ++ ext := by
            clear hRunG1 hInvG1 hG1 hPrev hR
            induction hR1 with
            | nil => exact ⟨[], by simp⟩
            | @cons u v w ch cs hst _ ihr =>
              obtain ⟨e1, he1⟩ : ∃ e1, v.history = u.history ++ e1 := by
                cases hst with
                | segment => exact ⟨_, rfl⟩
                | @fire aF _ _ _ _ _ _ _ hfg =>
                  have hFG : ∀ {m m' : Machine} {es vs}, FireGroup (inPlaceExtK27Launch N C T) aF m es m' vs →
                      ∃ e, m'.history = m.history ++ e := by
                    intro m m' es vs hg; induction hg with
                    | nil => exact ⟨[], by simp⟩
                    | cons _ _ _ _ _ ihg => obtain ⟨e, he⟩ := ihg; exact ⟨_ :: e, by simpa [List.append_assoc] using he⟩
                  exact hFG hfg
                | deliver => exact ⟨_, rfl⟩
              obtain ⟨e2, he2⟩ := ihr
              exact ⟨e1 ++ e2, by rw [he2, he1, List.append_assoc]⟩
          obtain ⟨ext, hext⟩ := hPref
          simp only [Machine.trace, hext, List.filterMap_append, Trace.arrivals, List.countP_append]
          omega
        have hAllK1 : ∀ r < k0 + 1, g1.trace.arrivals (inPlaceK27NotifyAgent r) notifyBarrierCounter = 1 := by
          intro r hr
          by_cases hEqr : r = k0
          · subst hEqr
            have hNok := hInvG1.notify_ok r hk0
            dsimp only at hNok
            rcases hG1 with hNone | hDone | hWait | ⟨_, _, _, _, hArr⟩
            · rw [hNone] at hNok; exact hNok.1
            · rw [hDone] at hNok; exact hNok.1
            · rw [hWait] at hNok; exact hNok.1
            · exact hArr
          · have hlt : r < k0 := by omega
            have hGe : 1 ≤ g1.trace.arrivals (inPlaceK27NotifyAgent r) notifyBarrierCounter := by
              rw [← hPrev r hlt]; exact hMono _
            have hNok := hInvG1.notify_ok r (by omega)
            dsimp only at hNok
            cases hpc : g1.pc (inPlaceK27NotifyAgent r) with
            | none => rw [hpc] at hNok; exact hNok.1
            | some cur =>
              rw [hpc] at hNok
              cases cur with
              | ready pcr =>
                cases pcr <;> first | exact False.elim hNok | omega
              | waiting _ _ _ =>
                obtain ⟨rfl, pcw, _, hSw⟩ := hNok
                cases pcw <;> first | exact False.elim hSw | omega
        obtain ⟨rest2, g2, hR2, hAll2⟩ := ih (k0 + 1) (by omega) hRunG1 hAllK1
        exact ⟨rest1 ++ rest2, g2, inPlaceK27_run_trans hR1 hR2, hAll2⟩
    exact @hRem (N - k) k (by omega)
  obtain ⟨rest1, g1, hR1, hArr1⟩ := hPhase1 0 (Nat.zero_le _) hRun (fun _ h => absurd h (Nat.not_lt_zero _))
  have hRun1 := inPlaceK27_run_trans hRun hR1
  -- Phase 2: finish all `N` notify agents (barrier counter is now ≥ N!)
  have hPhase2 : ∀ rem, ∀ k0, k0 + rem = N → ∀ {sc : Schedule} {s : Config InPlaceK27PC},
      Run (inPlaceExtK27Launch N C T) ((inPlaceExtK27Launch N C T).initial σ₀) sc s →
      (∀ r < N, s.trace.arrivals (inPlaceK27NotifyAgent r) notifyBarrierCounter = 1) →
      (∀ r < k0, s.pc (inPlaceK27NotifyAgent r) = none) →
      ∃ rest g, Run (inPlaceExtK27Launch N C T) s rest g ∧
        ∀ r < N, g.pc (inPlaceK27NotifyAgent r) = none := by
    intro rem
    induction rem with
    | zero => intro k0 hEq _ s _ _ hAll; exact ⟨[], s, Run.nil _, by rwa [← hEq]⟩
    | succ rem ih =>
      intro k0 hEq sc s hR hArr hPrev
      have hk0 : k0 < N := by omega
      have hInv := inPlaceK27_inv_run hR
      have hNoIF := inPlaceK27_no_inFlight hR
      have hBarCount : Counter.value (inPlaceExtK27Launch N C T).initialCount s.trace notifyBarrierCounter = N := by
        rw [counter_value_notify_eq_sum_arrivals N C T s.trace]
        · have hFold1 : ∀ (l : List Nat) (acc : Nat), (∀ r ∈ l, r < N) →
              l.foldl (fun a r => a + s.trace.arrivals (inPlaceK27NotifyAgent r) notifyBarrierCounter) acc = acc + l.length := by
            intro l; induction l with
            | nil => intro acc _; simp
            | cons x xs ihl =>
              intro acc hmem
              simp only [List.foldl_cons, List.length_cons, hArr x (hmem x List.mem_cons_self)]
              rw [ihl _ (fun y hy => hmem y (List.mem_cons_of_mem _ hy))]; omega
          rw [hFold1 (List.range N) 0 (fun _ hr => List.mem_range.mp hr), List.length_range, Nat.zero_add]
        · intro a e hmem b hb hC
          simp only [Machine.trace, List.mem_filterMap] at hmem
          obtain ⟨o, ho, hEv⟩ := hmem
          have hIsBump : e = .bump b := by
            cases e <;> simp [Event.bump?] at hb
            · subst hb; rfl
            · exact absurd hEv (inPlaceK27_no_complete hR o ho a _)
          have hBarB : b.counter.IsBarrier := by rw [hC]; trivial
          obtain ⟨rfl, r, hr, rfl⟩ := hInv.hist_bar o ho a b (by rwa [← hIsBump]) hBarB
          exact ⟨rfl, rfl, r, hr, rfl⟩
      have hStepWait : ∀ {sc' : Schedule} {s' : Config InPlaceK27PC},
          Run (inPlaceExtK27Launch N C T) ((inPlaceExtK27Launch N C T).initial σ₀) sc' s' →
          (∀ r < N, s'.trace.arrivals (inPlaceK27NotifyAgent r) notifyBarrierCounter = 1) →
          Counter.value (inPlaceExtK27Launch N C T).initialCount s'.trace notifyBarrierCounter = N →
          s'.pc (inPlaceK27NotifyAgent k0) = some (.ready .notifyBarWait) →
          ∃ rest g, Run (inPlaceExtK27Launch N C T) s' rest g ∧
            g.pc (inPlaceK27NotifyAgent k0) = none ∧
            (∀ b, b ≠ inPlaceK27NotifyAgent k0 → g.pc b = s'.pc b) ∧
            (∀ r < N, g.trace.arrivals (inPlaceK27NotifyAgent r) notifyBarrierCounter = 1) := by
        intro sc' s' hR' hArr' hBC' hpc'
        let s1 := inPlaceK27StepReadyCfg N C T s' (inPlaceK27NotifyAgent k0) .notifyBarWait
        have hSt1 : step (inPlaceExtK27Launch N C T) s' (.agent (inPlaceK27NotifyAgent k0)) s1 :=
          inPlaceK27_step_ready_cfg hpc'
        have hR1' := inPlaceK27_run_trans hR' (Run.cons hSt1 (Run.nil _))
        have hNoIF1 := inPlaceK27_no_inFlight hR1'
        have hpc1 : s1.pc (inPlaceK27NotifyAgent k0) =
            some (.waiting ⟨inPlaceK27NotifyAgent k0, .wait notifyBarrierCounter .ge N (.atomic .sys .acquire), .noValue⟩
              [] (fun _ => .notifyDone)) := by
          simp [s1, inPlaceK27StepReadyCfg, Function.update_self, inPlaceExtK27Launch, inPlaceK27NotifyAgent, hk0, inPlaceK27NotifyNext, repairedInPlaceK27Variant, Next.cursor]
        have hTr1 : s1.trace = s'.trace := by simp [s1, inPlaceK27StepReadyCfg, Machine.trace, List.filterMap_append, Occurrence.event?]
        have hAccW : (Event.wait notifyBarrierCounter .ge N (.atomic .sys .acquire)).AccessibleBy
            (inPlaceExtK27Launch N C T).symm (inPlaceK27NotifyAgent k0) :=
          inPlaceK27_ev_acc_global (fun _ _ _ hA => by simp [Event.accesses, Bump.accesses, notifyBarrierCounter] at hA)
        let s2 : Config InPlaceK27PC :=
          Config.mk (Machine.mk s1.mem (s1.history ++ [.issued (inPlaceK27NotifyAgent k0) ⟨inPlaceK27NotifyAgent k0, .wait notifyBarrierCounter .ge N (.atomic .sys .acquire), .noValue⟩]) s1.pending)
            (Function.update s1.pc (inPlaceK27NotifyAgent k0) (some (.ready .notifyDone)))
        have hSt2 : step (inPlaceExtK27Launch N C T) s1 (.agent (inPlaceK27NotifyAgent k0)) s2 :=
          step.fire hpc1 (fun x hx => by simp at hx; subst hx; exact ⟨rfl, rfl⟩)
            (FireGroup.cons hAccW (fun _ p _ _ => hNoIF1 p) (fun hPF => by simp [PendingFence] at hPF)
              (Fire.wait _ _ _ _ _ N (by change some (Counter.value _ s1.trace _) = some N; rw [hTr1, hBC']) (Nat.le_refl N))
              (FireGroup.nil _))
        let s3 := inPlaceK27StepReadyCfg N C T s2 (inPlaceK27NotifyAgent k0) .notifyDone
        have hSt3 : step (inPlaceExtK27Launch N C T) s2 (.agent (inPlaceK27NotifyAgent k0)) s3 :=
          inPlaceK27_step_ready_cfg (by simp [s2, Function.update_self] : s2.pc (inPlaceK27NotifyAgent k0) = some (.ready .notifyDone))
        refine ⟨[_, _, _], s3, Run.cons hSt1 (Run.cons hSt2 (Run.cons hSt3 (Run.nil _))), ?_, ?_, ?_⟩
        · simp [s3, inPlaceK27StepReadyCfg, Function.update_self, inPlaceExtK27Launch, inPlaceK27NotifyAgent, hk0, inPlaceK27NotifyNext, Next.cursor]
        · intro b hb; simp [s3, s2, s1, inPlaceK27StepReadyCfg, Function.update_of_ne hb]
        · intro r hr
          have hTr3 : s3.trace = s'.trace ++ [(inPlaceK27NotifyAgent k0, .wait notifyBarrierCounter .ge N (.atomic .sys .acquire))] := by
            simp [s3, s2, s1, inPlaceK27StepReadyCfg, Machine.trace, List.filterMap_append, List.append_assoc, Occurrence.event?]
          rw [hTr3]; simpa [Trace.arrivals, List.countP_append, Event.bump?] using hArr' r hr
      have hNok := hInv.notify_ok k0 hk0
      dsimp only at hNok
      cases hpc : s.pc (inPlaceK27NotifyAgent k0) with
      | none =>
        refine ih (k0 + 1) (by omega) hR hArr (fun r hr => if h : r = k0 then h ▸ hpc else hPrev r (by omega))
      | some cur =>
        rw [hpc] at hNok
        cases cur with
        | ready pc =>
          cases pc with
          | notifyDone =>
            let s1 := inPlaceK27StepReadyCfg N C T s (inPlaceK27NotifyAgent k0) .notifyDone
            have hSt1 : step (inPlaceExtK27Launch N C T) s (.agent (inPlaceK27NotifyAgent k0)) s1 :=
              inPlaceK27_step_ready_cfg hpc
            have hR1' := inPlaceK27_run_trans hR (Run.cons hSt1 (Run.nil _))
            have hNone1 : s1.pc (inPlaceK27NotifyAgent k0) = none := by
              simp [s1, inPlaceK27StepReadyCfg, Function.update_self, inPlaceExtK27Launch, inPlaceK27NotifyAgent, hk0, inPlaceK27NotifyNext, Next.cursor]
            have hArr1' : ∀ r < N, s1.trace.arrivals (inPlaceK27NotifyAgent r) notifyBarrierCounter = 1 := by
              intro r hr; simpa [s1, inPlaceK27StepReadyCfg, Machine.trace, List.filterMap_append, Occurrence.event?] using hArr r hr
            have hPrev1 : ∀ r < k0 + 1, s1.pc (inPlaceK27NotifyAgent r) = none := by
              intro r hr
              by_cases hEqr : r = k0
              · subst hEqr; exact hNone1
              · have hne : inPlaceK27NotifyAgent r ≠ inPlaceK27NotifyAgent k0 := fun h => hEqr (inPlaceK27_notify_inj h)
                simp [s1, inPlaceK27StepReadyCfg, Function.update_of_ne hne, hPrev r (by omega)]
            obtain ⟨rest, g, hRest, hAll⟩ := ih (k0 + 1) (by omega) hR1' hArr1' hPrev1
            exact ⟨_ :: rest, g, Run.cons hSt1 hRest, hAll⟩
          | notifyBarWait =>
            obtain ⟨rest1, g1, hR1', hNone1, hO1, hArr1'⟩ := hStepWait hR hArr hBarCount hpc
            have hRunG1 := inPlaceK27_run_trans hR hR1'
            have hPrev1 : ∀ r < k0 + 1, g1.pc (inPlaceK27NotifyAgent r) = none := by
              intro r hr
              by_cases hEqr : r = k0
              · subst hEqr; exact hNone1
              · have hne : inPlaceK27NotifyAgent r ≠ inPlaceK27NotifyAgent k0 := fun h => hEqr (inPlaceK27_notify_inj h)
                rw [hO1 _ hne]; exact hPrev r (by omega)
            obtain ⟨rest2, g2, hR2', hAll2⟩ := ih (k0 + 1) (by omega) hRunG1 hArr1' hPrev1
            exact ⟨rest1 ++ rest2, g2, inPlaceK27_run_trans hR1' hR2', hAll2⟩
          | notifyZero _ | notifyBarrierWord _ | notifyBarArrive =>
            have := hArr k0 hk0; omega
          | _ => exact False.elim hNok
        | waiting h tl cont =>
          obtain ⟨rfl, pc, hNext, hState⟩ := hNok
          cases pc with
          | notifyBarWait =>
            simp only [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hk0, ↓reduceIte, inPlaceK27NotifyNext, Next.emitGroup.injEq] at hNext
            obtain ⟨rfl, _, rfl⟩ := hNext
            have hAccW : (Event.wait notifyBarrierCounter .ge N (.atomic .sys .acquire)).AccessibleBy
                (inPlaceExtK27Launch N C T).symm (inPlaceK27NotifyAgent k0) :=
              inPlaceK27_ev_acc_global (fun _ _ _ hA => by simp [Event.accesses, Bump.accesses, notifyBarrierCounter] at hA)
            let s1 : Config InPlaceK27PC :=
              Config.mk (Machine.mk s.mem (s.history ++ [.issued (inPlaceK27NotifyAgent k0) ⟨.group ⟨k0, [0]⟩ 0, .wait notifyBarrierCounter .ge N (.atomic .sys .acquire), .noValue⟩]) s.pending)
                (Function.update s.pc (inPlaceK27NotifyAgent k0) (some (.ready .notifyDone)))
            have hSt1 : step (inPlaceExtK27Launch N C T) s (.agent (inPlaceK27NotifyAgent k0)) s1 :=
              step.fire hpc (fun x hx => by simp at hx; subst hx; exact ⟨rfl, rfl⟩)
                (FireGroup.cons hAccW (fun _ p _ _ => hNoIF p) (fun hPF => by simp [PendingFence] at hPF)
                  (Fire.wait _ _ _ _ _ N (by change some (Counter.value _ s.trace _) = some N; rw [hBarCount]) (Nat.le_refl N))
                  (FireGroup.nil _))
            have hR1' := inPlaceK27_run_trans hR (Run.cons hSt1 (Run.nil _))
            let s2 := inPlaceK27StepReadyCfg N C T s1 (inPlaceK27NotifyAgent k0) .notifyDone
            have hSt2 : step (inPlaceExtK27Launch N C T) s1 (.agent (inPlaceK27NotifyAgent k0)) s2 :=
              inPlaceK27_step_ready_cfg (by simp [s1, Function.update_self] : s1.pc (inPlaceK27NotifyAgent k0) = some (.ready .notifyDone))
            have hR2' := inPlaceK27_run_trans hR1' (Run.cons hSt2 (Run.nil _))
            have hNone2 : s2.pc (inPlaceK27NotifyAgent k0) = none := by
              simp [s2, inPlaceK27StepReadyCfg, Function.update_self, inPlaceExtK27Launch, inPlaceK27NotifyAgent, hk0, inPlaceK27NotifyNext, Next.cursor]
            have hArr2' : ∀ r < N, s2.trace.arrivals (inPlaceK27NotifyAgent r) notifyBarrierCounter = 1 := by
              intro r hr
              simpa [s2, s1, inPlaceK27StepReadyCfg, Machine.trace, List.filterMap_append, Occurrence.event?, Trace.arrivals, List.countP_append, Event.bump?] using hArr r hr
            have hPrev2 : ∀ r < k0 + 1, s2.pc (inPlaceK27NotifyAgent r) = none := by
              intro r hr
              by_cases hEqr : r = k0
              · subst hEqr; exact hNone2
              · have hne : inPlaceK27NotifyAgent r ≠ inPlaceK27NotifyAgent k0 := fun h => hEqr (inPlaceK27_notify_inj h)
                simp [s2, s1, inPlaceK27StepReadyCfg, Function.update_of_ne hne, hPrev r (by omega)]
            obtain ⟨rest, g, hRest, hAll⟩ := ih (k0 + 1) (by omega) hR2' hArr2' hPrev2
            exact ⟨_ :: _ :: rest, g, Run.cons hSt1 (Run.cons hSt2 hRest), hAll⟩
          | notifyZero _ | notifyBarrierWord _ | notifyBarArrive =>
            have := hArr k0 hk0; omega
          | _ => exact False.elim hState
  obtain ⟨rest2, g2, hR2, hNotNone⟩ := hPhase2 N 0 (by omega) hRun1 hArr1 (fun _ h => absurd h (Nat.not_lt_zero _))
  have hRun2 := inPlaceK27_run_trans hRun1 hR2
  -- Phase 3: finish all `N * C * N` scan agents sequentially (leaving notify agents `none`)
  let scanList : List (Nat × Nat × Nat) :=
    (List.range N).flatMap (fun r => (List.range C).flatMap (fun c => (List.range N).map (fun d => (r, c, d))))
  have hScanMem : ∀ r c d, r < N → c < C → d < N → (r, c, d) ∈ scanList := by
    intro r c d hr hc hd
    simp [scanList, List.mem_flatMap, List.mem_range, hr, hc, hd]
  have hPhase3 : ∀ (xs : List (Nat × Nat × Nat)),
      (∀ t ∈ xs, t.1 < N ∧ t.2.1 < C ∧ t.2.2 < N) →
      ∀ {sc : Schedule} {s : Config InPlaceK27PC},
        Run (inPlaceExtK27Launch N C T) ((inPlaceExtK27Launch N C T).initial σ₀) sc s →
        ∃ rest g, Run (inPlaceExtK27Launch N C T) s rest g ∧
          (∀ t ∈ xs, g.pc (inPlaceK27ScanAgent t.1 t.2.1 t.2.2) = none) ∧
          (∀ a, (∀ t ∈ xs, a ≠ inPlaceK27ScanAgent t.1 t.2.1 t.2.2) → g.pc a = s.pc a) := by
    intro xs
    induction xs with
    | nil => intro _ _ s _; exact ⟨[], s, Run.nil _, fun _ h => by simp at h, fun _ _ => rfl⟩
    | cons x0 tl ih =>
      intro hMem sc s hR
      have hH := hMem x0 List.mem_cons_self
      obtain ⟨rest1, g1, hR1, hNone1, hO1⟩ := inPlaceK27_finish_scan x0.1 x0.2.1 x0.2.2 hH.1 hH.2.1 hH.2.2 hR
      obtain ⟨rest2, g2, hR2, hTl, hO2⟩ := ih (fun t ht => hMem t (List.mem_cons_of_mem _ ht)) (inPlaceK27_run_trans hR hR1)
      refine ⟨rest1 ++ rest2, g2, inPlaceK27_run_trans hR1 hR2, ?_, ?_⟩
      · intro t ht
        rcases List.mem_cons.mp ht with rfl | htl
        · by_cases hInTl : ∃ t' ∈ tl, inPlaceK27ScanAgent t.1 t.2.1 t.2.2 = inPlaceK27ScanAgent t'.1 t'.2.1 t'.2.2
          · obtain ⟨t', ht', hEq⟩ := hInTl; rw [hEq]; exact hTl t' ht'
          · rw [hO2 _ (fun t' ht' hEq => hInTl ⟨t', ht', hEq⟩)]; exact hNone1
        · exact hTl t htl
      · intro a ha
        rw [hO2 a (fun t ht => ha t (List.mem_cons_of_mem _ ht)),
            hO1 a (ha x0 List.mem_cons_self)]
  obtain ⟨rest3, g3, hR3, hScNone, hPres⟩ := hPhase3 scanList
    (fun t ht => by simp [scanList, List.mem_flatMap, List.mem_range] at ht; obtain ⟨r, hr, c, hc, d, hd, rfl⟩ := ht; exact ⟨hr, hc, hd⟩)
    hRun2
  have hRun3 := inPlaceK27_run_trans hRun2 hR3
  have hInv3 := inPlaceK27_inv_run hRun3
  refine ⟨rest1 ++ rest2 ++ rest3, g3, inPlaceK27_run_trans (inPlaceK27_run_trans hR1 hR2) hR3, ?_, ?_⟩
  · intro a
    by_cases hNot : ∃ r < N, a = inPlaceK27NotifyAgent r
    · obtain ⟨r, hr, rfl⟩ := hNot
      rw [hPres _ (fun _ _ => inPlaceK27_agent_disjoint)]; exact hNotNone r hr
    · by_cases hSc : ∃ r c d, r < N ∧ c < C ∧ d < N ∧ a = inPlaceK27ScanAgent r c d
      · obtain ⟨r, c, d, hr, hc, hd, rfl⟩ := hSc
        exact hScNone (r, c, d) (hScanMem r c d hr hc hd)
      · exact hInv3.pc_inactive a (fun r hr hEq => hNot ⟨r, hr, hEq⟩)
          (fun r c d hr hc hd hEq => hSc ⟨r, c, d, hr, hc, hd, hEq⟩)
  · intro o ho; rw [hInv3.pending_nil] at ho; cases ho

/-- UNSIGNED. Concurrent multi-CTA in-place K27 satisfies `Completes` under `K24BarrierCounting N σ₀`. -/
theorem inPlaceExtK27_completes (N C T : Nat) (σ₀ : DistState) (hCnt : K24BarrierCounting N σ₀) :
    Completes (inPlaceExtK27Launch N C T) σ₀ := by
  obtain ⟨sched, f, hRun, hComp⟩ :=
    inPlaceExtK27_canCompleteFromEveryPrefix N C T σ₀ hCnt [] _ (Run.nil _)
  exact ⟨sched, f, hRun, hComp, inPlaceExtK27_drf N C T σ₀ sched f hRun⟩

/-- UNSIGNED. Concurrent multi-CTA in-place K27 directly discharges `GenAfterNotifyS4`,
`GenRowLayoutS4`, `GenStartS4`, AND decrements `barrier_signal` headroom `k + 1 → k`! -/
theorem inPlaceExtK27_discharges_generalCombine (E : ExtendedDispatchParams)
    (k28Cap k28Chunk numRedWarps : Nat)
    (hChunk : 0 < k28Chunk) (hRedWarps : 0 < numRedWarps)
    (hChunkLeCap : k28Chunk ≤ k28Cap)
    (hSentinel : E.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel)
    (back : Fin E.numRanks → RankTensor E.numRanks (Fin E.numTokens × Fin E.hidden))
    {k : Nat} (σ₀ : DistState)
    (hCnt : K24BarrierCounting E.numRanks σ₀)
    (hHead : K24BarrierHeadroom E.numRanks (k + 1) σ₀)
    (hSH : ∀ (s d : Fin E.numRanks) (t : Fin E.numTokens),
      σ₀.cell (extSendHeadAddr E.numRanks s.val t.val d.val) =
        .of .int (E.sendHeadVal (E.tokenChannel t) s t d))
    (hRL : GenRowLayoutS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
        k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) back σ₀)
    (hStart : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
        k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) σ₀)
    {sched : Schedule} {f27 : Config InPlaceK27PC}
    (run : Run (inPlaceExtK27Launch E.numRanks E.numChannels E.numTokens)
      ((inPlaceExtK27Launch E.numRanks E.numChannels E.numTokens).initial σ₀) sched f27)
    (hComp : Dist.Complete f27) :
    let G := genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel
    GenAfterNotifyS4 G f27.mem ∧ GenRowLayoutS4 G back f27.mem ∧ GenStartS4 G f27.mem ∧
    K24BarrierCounting E.numRanks f27.mem ∧ K24BarrierHeadroom E.numRanks k f27.mem := by
  intro G
  obtain ⟨-, hCtrl, hSHOut, hBS, hFrame⟩ :=
    (inPlaceExtK27_implementsAll E.numRanks E.numChannels E.numTokens E.hChannels σ₀ hCnt).2 sched f27 run hComp
  have hEc_sh : ∀ (c : Fin G.numChannels) (s : Fin G.n) (t : Fin G.T) (d : Fin G.n),
      G.chTokenStart c ≤ t.val → t.val < G.chTokenEnd c →
      f27.mem.cell (extSendHeadAddr G.n s.val t.val d.val) = .of .int (G.chSendHead c s t d) := by
    intro c s t d hLo hHi
    let Ec := extCombineParamsOfDispatch E E.toDispatchParams.routing
      (k28Cap + numRedWarps) k28Chunk numRedWarps hChunk hRedWarps (by omega) hSentinel
    have hScan := extK27PureScan_correct Ec s d
      (fun t' d' => ParametricS4.readIntCell (σ₀.cell (extSendHeadAddr E.numRanks s.val t' d')))
      (fun t' => by
        dsimp only
        rw [hSH s d t']
        simpa [ParametricS4.readIntCell, MemCell.readAs_of_same] using
          extDispatch_sendHeadVal_matches_chPos E (k28Cap + numRedWarps) k28Chunk numRedWarps
            hChunk hRedWarps (by omega) hSentinel s d t')
      c t hLo hHi
    exact (hSHOut s t d).trans (congrArg (MemCell.of .int) hScan)
  refine ⟨⟨fun c s d => (hCtrl c s d).1, fun c s d => (hCtrl c s d).2, hEc_sh⟩,
    fun c s d t h hLo hHi hd => (hFrame _ (by simp [IsInPlaceK27WrittenRegion, extXAddr])).trans (hRL c s d t h hLo hHi hd),
    ⟨fun c s d => (hFrame _ (by simp [IsInPlaceK27WrittenRegion, extSharedTail])).trans (hStart.sharedTail c s d),
     fun c s d w => (hFrame _ (by simp [IsInPlaceK27WrittenRegion, extWarpHead])).trans (hStart.warpHead c s d w),
     fun c s w => (hFrame _ (by simp [IsInPlaceK27WrittenRegion, extWarpRetired])).trans (hStart.warpRetired c s w)⟩,
    fun r t hr ht => by obtain ⟨n0, hn0⟩ := hCnt r t hr ht; exact ⟨n0 + 1, hBS r t n0 hr ht hn0⟩,
    fun r t n hr ht hc => by
      obtain ⟨n0, hn0⟩ := hCnt r t hr ht
      have hPost := hBS r t n0 hr ht hn0
      rw [hPost] at hc
      have hEq : n0 + 1 = n := Option.some.inj (by simpa [MemCell.readAs, MemCell.of] using congrArg (fun c => c.readAs .nat) hc)
      have hB := hHead r t n0 hr ht hn0
      omega⟩

/-! ### 1.4 Single-Change Negative Controls for `inPlaceExtK27Launch` -/

/-- UNSIGNED (Single-change negative control 4). Overlapping channel CTA `c = 1` onto token `0`
(`overlapChannel := true`) makes `inPlaceExtK27Launch` NOT `DRF` at `(N = 2, C = 2, T = 2)` due to
an unordered concurrent write-write data race between CTA `(0, 1, 0)` and CTA `(0, 2, 0)` on
`extSendHeadAddr 2 0 0 0`! -/
theorem neg_inPlaceExtK27_overlapChannel_not_drf (σ₀ : DistState) :
    ¬ DRF (inPlaceExtK27Launch 2 2 2 { overlapChannel := Bool.true }) σ₀ := by
  intro hDRF
  let v : InPlaceK27Variant := { overlapChannel := Bool.true }
  let L := inPlaceExtK27Launch 2 2 2 v
  let a0 := inPlaceK27ScanAgent 0 0 0
  let a1 := inPlaceK27ScanAgent 0 1 0
  let p0 := extSendHeadAddr 2 0 0 0
  let s0 : Config InPlaceK27PC := L.initial σ₀
  -- Channel 0 has lo = 0, hi = 1 (rem = 1 → k = 0 → token 0); channel 1 has lo = 0, hi = 2 (rem = 2 → k = 1 → token 1, then k = 0 → token 0!)
  have ha0 : s0.pc a0 = some (.ready (.scanLoad 1 k27Sentinel)) := by
    simp [s0, L, Launch.initial, inPlaceExtK27Launch, a0, inPlaceK27ScanAgent, inPlaceScanLo, inPlaceScanHi, v,
      extChTokenStart, extChTokenEnd, extTokensPerChannel]
  have ha1 : s0.pc a1 = some (.ready (.scanLoad 2 k27Sentinel)) := by
    simp [s0, L, Launch.initial, inPlaceExtK27Launch, a1, inPlaceK27ScanAgent, inPlaceScanLo, inPlaceScanHi, v,
      extChTokenStart, extChTokenEnd, extTokensPerChannel]
  -- Helper to prove `AccessibleBy` for global accesses on `L`
  have hAccG : ∀ (a : Agent) (k : AccessKind) (p : Addr) (m : Mode), (∃ r, p.space = .global r) →
      (Event.access k p m).AccessibleBy L.symm a := fun a k p m hp =>
    inPlaceK27_ev_acc_global (fun _ q _ hA => by simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hA; obtain ⟨_, rfl, _⟩ := hA; exact hp)
  -- Run CTA 0: load token 0, store token 0 (writes `p0` with `.plain`)
  let e0L : Emission := ⟨a0, .access .load p0 .plain, .noValue⟩
  let s1 : Config InPlaceK27PC :=
    Config.mk (Machine.mk s0.mem (s0.history ++ [.segment a0 ∅ ∅]) s0.pending)
      (Function.update s0.pc a0 (some (.waiting e0L [] (fun vs => .scanStore 0 k27Sentinel (readIntCellOpt vs.head?.join)))))
  have hst1 : step L s0 (.agent a0) s1 := by
    have h := step.segment (l := L) (s := s0) ha0 rfl rfl (fun _ hp => by simp [L, inPlaceExtK27Launch, idleSegment] at hp) rfl
    simpa [s1, e0L, L, inPlaceExtK27Launch, a0, inPlaceK27ScanAgent, inPlaceK27ScanNext,
      inPlaceScanLo, v, extChTokenStart, extTokensPerChannel, p0, idleSegment, Next.cursor] using h
  let v0 := readIntCellOpt (some (s0.mem.cell p0))
  let s2 : Config InPlaceK27PC :=
    Config.mk (Machine.mk s0.mem (s1.history ++ [.issued a0 e0L]) [])
      (Function.update s1.pc a0 (some (.ready (.scanStore 0 k27Sentinel v0))))
  have hs1_a0 : s1.pc a0 = some (.waiting e0L [] (fun vs => .scanStore 0 k27Sentinel (readIntCellOpt vs.head?.join))) := by
    simp [s1, Function.update_self]
  have hst2 : step L s1 (.agent a0) s2 :=
    step.fire (s := s1) hs1_a0 (fun x hx => by simp at hx; subst hx; exact ⟨rfl, rfl⟩)
      (FireGroup.cons (hAccG a0 .load p0 .plain ⟨0, rfl⟩) (fun _ _ _ _ ⟨t, hPend, _⟩ => by simp [Transfer.pending, s1, s0, Launch.initial, Machine.trace, Occurrence.event?] at hPend)
        (by simp [PendingFence]) (Fire.load a0 p0 .plain) (FireGroup.nil _))
  let out0 : Int := if 0 ≤ v0 then v0 else -(k27Sentinel : Int) - 1
  let e0S : Emission := ⟨a0, .access .store p0 .plain, .store (.of .int out0)⟩
  let s3 : Config InPlaceK27PC :=
    Config.mk (Machine.mk s2.mem (s2.history ++ [.segment a0 ∅ ∅]) s2.pending)
      (Function.update s2.pc a0 (some (.waiting e0S [] (fun _ => .scanDone))))
  have hs2_a0 : s2.pc a0 = some (.ready (.scanStore 0 k27Sentinel v0)) := by simp [s2]
  have hst3 : step L s2 (.agent a0) s3 := by
    have h := step.segment (l := L) (s := s2) hs2_a0 rfl rfl (fun _ hp => by simp [L, inPlaceExtK27Launch, idleSegment] at hp) rfl
    simpa [s3, e0S, out0, L, inPlaceExtK27Launch, a0, inPlaceK27ScanAgent, inPlaceK27ScanNext,
      inPlaceScanLo, v, extChTokenStart, extTokensPerChannel, p0, idleSegment, Next.cursor] using h
  let s4 : Config InPlaceK27PC :=
    Config.mk (Machine.mk (L.cells.put s2.mem p0 (.of .int out0)) (s3.history ++ [.issued a0 e0S]) [])
      (Function.update s3.pc a0 (some (.ready .scanDone)))
  have hs3_a0 : s3.pc a0 = some (.waiting e0S [] (fun _ => .scanDone)) := by
    simp [s3, Function.update_self]
  have hst4 : step L s3 (.agent a0) s4 :=
    step.fire (s := s3) hs3_a0 (fun x hx => by simp at hx; subst hx; exact ⟨rfl, rfl⟩)
      (FireGroup.cons (hAccG a0 .store p0 .plain ⟨0, rfl⟩) (fun _ _ _ _ ⟨t, hPend, _⟩ => by simp [Transfer.pending, s3, s2, s1, s0, Launch.initial, Machine.trace, Occurrence.event?, e0L] at hPend)
        (by simp [PendingFence]) (Fire.store a0 p0 .plain (.of .int out0)) (FireGroup.nil _))
  -- Now run CTA 1: load token 1, store token 1, load token 0 (races with CTA 0's `.plain` store at `p0`!)
  have hne : a1 ≠ a0 := by intro h; simp [a0, a1, inPlaceK27ScanAgent] at h
  have hs4_a1 : s4.pc a1 = some (.ready (.scanLoad 2 k27Sentinel)) := by
    simp [s4, s3, s2, s1, Function.update_of_ne hne, ha1]
  let p1 := extSendHeadAddr 2 0 1 0
  let e1L1 : Emission := ⟨a1, .access .load p1 .plain, .noValue⟩
  let s5 : Config InPlaceK27PC :=
    Config.mk (Machine.mk s4.mem (s4.history ++ [.segment a1 ∅ ∅]) s4.pending)
      (Function.update s4.pc a1 (some (.waiting e1L1 [] (fun vs => .scanStore 1 k27Sentinel (readIntCellOpt vs.head?.join)))))
  have hst5 : step L s4 (.agent a1) s5 := by
    have h := step.segment (l := L) (s := s4) hs4_a1 rfl rfl (fun _ hp => by simp [L, inPlaceExtK27Launch, idleSegment] at hp) rfl
    simpa [s5, e1L1, L, inPlaceExtK27Launch, a1, inPlaceK27ScanAgent, inPlaceK27ScanNext,
      inPlaceScanLo, v, p1, idleSegment, Next.cursor] using h
  let v1 := readIntCellOpt (some (s4.mem.cell p1))
  let s6 : Config InPlaceK27PC :=
    Config.mk (Machine.mk s4.mem (s5.history ++ [.issued a1 e1L1]) [])
      (Function.update s5.pc a1 (some (.ready (.scanStore 1 k27Sentinel v1))))
  have hs5_a1 : s5.pc a1 = some (.waiting e1L1 [] (fun vs => .scanStore 1 k27Sentinel (readIntCellOpt vs.head?.join))) := by
    simp [s5, Function.update_self]
  have hst6 : step L s5 (.agent a1) s6 :=
    step.fire (s := s5) hs5_a1 (fun x hx => by simp at hx; subst hx; exact ⟨rfl, rfl⟩)
      (FireGroup.cons (hAccG a1 .load p1 .plain ⟨0, rfl⟩) (fun _ _ _ _ ⟨t, hPend, _⟩ => by simp [Transfer.pending, s5, s4, s3, s2, s1, s0, Launch.initial, Machine.trace, Occurrence.event?, e0L, e0S] at hPend)
        (by simp [PendingFence]) (Fire.load a1 p1 .plain) (FireGroup.nil _))
  let out1 : Int := if 0 ≤ v1 then v1 else -(k27Sentinel : Int) - 1
  let lh1 : Nat := if 0 ≤ v1 then v1.toNat else k27Sentinel
  let e1S1 : Emission := ⟨a1, .access .store p1 .plain, .store (.of .int out1)⟩
  let s7 : Config InPlaceK27PC :=
    Config.mk (Machine.mk s6.mem (s6.history ++ [.segment a1 ∅ ∅]) s6.pending)
      (Function.update s6.pc a1 (some (.waiting e1S1 [] (fun _ => .scanLoad 1 lh1))))
  have hs6_a1 : s6.pc a1 = some (.ready (.scanStore 1 k27Sentinel v1)) := by simp [s6]
  have hst7 : step L s6 (.agent a1) s7 := by
    have h := step.segment (l := L) (s := s6) hs6_a1 rfl rfl (fun _ hp => by simp [L, inPlaceExtK27Launch, idleSegment] at hp) rfl
    simpa [s7, e1S1, out1, lh1, L, inPlaceExtK27Launch, a1, inPlaceK27ScanAgent, inPlaceK27ScanNext,
      inPlaceScanLo, v, p1, idleSegment, Next.cursor] using h
  let s8 : Config InPlaceK27PC :=
    Config.mk (Machine.mk (L.cells.put s6.mem p1 (.of .int out1)) (s7.history ++ [.issued a1 e1S1]) [])
      (Function.update s7.pc a1 (some (.ready (.scanLoad 1 lh1))))
  have hs7_a1 : s7.pc a1 = some (.waiting e1S1 [] (fun _ => .scanLoad 1 lh1)) := by
    simp [s7, Function.update_self]
  have hst8 : step L s7 (.agent a1) s8 :=
    step.fire (s := s7) hs7_a1 (fun x hx => by simp at hx; subst hx; exact ⟨rfl, rfl⟩)
      (FireGroup.cons (hAccG a1 .store p1 .plain ⟨0, rfl⟩) (fun _ _ _ _ ⟨t, hPend, _⟩ => by simp [Transfer.pending, s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial, Machine.trace, Occurrence.event?, e0L, e0S, e1L1] at hPend)
        (by simp [PendingFence]) (Fire.store a1 p1 .plain (.of .int out1)) (FireGroup.nil _))
  let e1L0 : Emission := ⟨a1, .access .load p0 .plain, .noValue⟩
  let s9 : Config InPlaceK27PC :=
    Config.mk (Machine.mk s8.mem (s8.history ++ [.segment a1 ∅ ∅]) s8.pending)
      (Function.update s8.pc a1 (some (.waiting e1L0 [] (fun vs => .scanStore 0 lh1 (readIntCellOpt vs.head?.join)))))
  have hs8_a1 : s8.pc a1 = some (.ready (.scanLoad 1 lh1)) := by simp [s8]
  have hst9 : step L s8 (.agent a1) s9 := by
    have h := step.segment (l := L) (s := s8) hs8_a1 rfl rfl (fun _ hp => by simp [L, inPlaceExtK27Launch, idleSegment] at hp) rfl
    simpa [s9, e1L0, L, inPlaceExtK27Launch, a1, inPlaceK27ScanAgent, inPlaceK27ScanNext,
      inPlaceScanLo, v, p0, idleSegment, Next.cursor] using h
  let s10 : Config InPlaceK27PC :=
    Config.mk (Machine.mk s8.mem (s9.history ++ [.issued a1 e1L0]) [])
      (Function.update s9.pc a1 (some (.ready (.scanStore 0 lh1 (readIntCellOpt (some (s8.mem.cell p0)))))))
  have hs9_a1 : s9.pc a1 = some (.waiting e1L0 [] (fun vs => .scanStore 0 lh1 (readIntCellOpt vs.head?.join))) := by
    simp [s9, Function.update_self]
  have hst10 : step L s9 (.agent a1) s10 :=
    step.fire (s := s9) hs9_a1 (fun x hx => by simp at hx; subst hx; exact ⟨rfl, rfl⟩)
      (FireGroup.cons (hAccG a1 .load p0 .plain ⟨0, rfl⟩) (fun _ _ _ _ ⟨t, hPend, _⟩ => by simp [Transfer.pending, s9, s8, s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial, Machine.trace, Occurrence.event?, e0L, e0S, e1L1, e1S1] at hPend)
        (by simp [PendingFence]) (Fire.load a1 p0 .plain) (FireGroup.nil _))
  have hRun : Run L s0 [.agent a0, .agent a0, .agent a0, .agent a0, .agent a1, .agent a1, .agent a1, .agent a1, .agent a1, .agent a1] s10 :=
    Run.cons hst1 (Run.cons hst2 (Run.cons hst3 (Run.cons hst4 (Run.cons hst5
      (Run.cons hst6 (Run.cons hst7 (Run.cons hst8 (Run.cons hst9 (Run.cons hst10 (Run.nil _))))))))))
  apply hDRF _ _ hRun
  have hHist : s10.history =
      [.segment a0 ∅ ∅, .issued a0 e0L, .segment a0 ∅ ∅, .issued a0 e0S,
       .segment a1 ∅ ∅, .issued a1 e1L1, .segment a1 ∅ ∅, .issued a1 e1S1,
       .segment a1 ∅ ∅, .issued a1 e1L0] := by
    simp [s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial]
  -- Index 3 is `.issued a0 e0S` (plain store to `p0`); index 9 is `.issued a1 e1L0` (plain load from `p0`)!
  refine ⟨3, 9, .issued a0 e0S, .issued a1 e1L0, p0, .store, .load, .plain, .plain,
    by decide, by simp [hHist], by simp [hHist],
    by simp [Occurrence.access, e0S, Event.accesses],
    by simp [Occurrence.access, e1L0, Event.accesses],
    Or.inl rfl, by simp [Mode.AtomicFor], ?_⟩
  intro hHB
  have hStepStay : ∀ {u w : Nat}, DirectHB L s10.history p0 u w → u < 4 → w < 4 := by
    intro u w d hu
    obtain ⟨x, y, hxu, hyw, _, hCase⟩ := d
    have hInfo : x.program? = some a0 ∧ (∀ e, x.event? = some e → (∀ c m, e.2.releaseOf? = some (c, m) → m = .plain) ∧ e.2.bump? = none) ∧
        (∀ a t st, x ≠ .delivered a t st) ∧ (∀ a t, x.event? ≠ some (a, .initiate t)) := by
      rcases (show u = 0 ∨ u = 1 ∨ u = 2 ∨ u = 3 by omega) with rfl | rfl | rfl | rfl
      · simp [hHist] at hxu; subst hxu
        exact ⟨rfl, fun _ he => (by simp [Occurrence.event?] at he), fun _ _ _ h => (by cases h), fun _ _ h => (by simp [Occurrence.event?] at h)⟩
      · simp [hHist] at hxu; subst hxu
        exact ⟨rfl, fun e he => (by simp only [Occurrence.event?, Option.some.injEq] at he; subst he; exact ⟨fun c m hR => (by simp [e0L, Event.releaseOf?] at hR; exact hR.2.2.symm), rfl⟩),
          fun _ _ _ h => (by cases h), fun _ _ h => (by simp [Occurrence.event?, e0L] at h)⟩
      · simp [hHist] at hxu; subst hxu
        exact ⟨rfl, fun _ he => (by simp [Occurrence.event?] at he), fun _ _ _ h => (by cases h), fun _ _ h => (by simp [Occurrence.event?] at h)⟩
      · simp [hHist] at hxu; subst hxu
        exact ⟨rfl, fun e he => (by simp only [Occurrence.event?, Option.some.injEq] at he; subst he; exact ⟨fun c m hR => (by simp [e0S, Event.releaseOf?] at hR; exact hR.2.2.symm), rfl⟩),
          fun _ _ _ h => (by cases h), fun _ _ h => (by simp [Occurrence.event?, e0S] at h)⟩
    rcases hCase with ⟨a, hxa, hya⟩ | hRound | ⟨a, t, hxi, _⟩ | ⟨a, b, c, m, hxa, _, hRel, _, hSync⟩ | hRest
    · rw [hInfo.1] at hxa; cases hxa
      by_contra hw
      have hw' : w = 4 ∨ w = 5 ∨ w = 6 ∨ w = 7 ∨ w = 8 ∨ w = 9 := by
        have hlt : w < s10.history.length := by
          by_contra hge; rw [List.getElem?_eq_none (by omega)] at hyw; cases hyw
        simp [hHist] at hlt; omega
      rcases hw' with rfl | rfl | rfl | rfl | rfl | rfl <;>
      · simp [hHist] at hyw; subst hyw; simp [Occurrence.program?] at hya; exact hne hya
    · obtain ⟨c, a, b, m, m', members, k, _, _, _, _, _, _, _, _, hSrc, _⟩ := hRound
      rw [hxu] at hSrc
      have hSrc' : x.event? = some (a, .bump ⟨c, .add, 1, m⟩) := by simpa using hSrc
      have hB := (hInfo.2.1 _ hSrc').2
      simp [Event.bump?] at hB
    · exact absurd hxi (hInfo.2.2.2 a t)
    · rcases hSync with ⟨c', m1, m2, hR1, _, hP⟩
      have hm1 : m1 = .plain := (hInfo.2.1 _ hxa).1 c' m1 hR1
      subst hm1; cases m2 <;> simp [Mode.Pairs] at hP
    · rcases hRest with hCount | hBar | hQuiet
      · obtain ⟨a, ev, _, _, _, _, _, _, _, _, hSrc, hBump, _, _⟩ := hCount
        rw [hxu] at hSrc
        have hSrc' : x.event? = some (a, ev) := by simpa using hSrc
        rw [(hInfo.2.1 _ hSrc').2] at hBump; cases hBump
      · obtain ⟨a, t, st, _, _, _, hDel, _⟩ := hBar; rw [hxu] at hDel; cases hDel; exact False.elim (hInfo.2.2.1 a t st rfl)
      · obtain ⟨a, t, st, _, _, _, _, _, hDel, _⟩ := hQuiet; rw [hxu] at hDel; cases hDel; exact False.elim (hInfo.2.2.1 a t st rfl)
  have hStay : ∀ {u w : Nat}, HB L s10.history p0 u w → u < 4 → w < 4 := by
    intro u w hEdge
    induction hEdge with
    | single d => exact hStepStay d
    | tail _ d ih => intro hu; exact hStepStay d (ih hu)
  exact absurd (hStay hHB (by decide)) (by decide)

/-- UNSIGNED (Single-change negative control 5). Non-`.nat` `barrier_signal[0, 0]` (`.of .int 0`)
violates `K24BarrierCounting` and prevents `inPlaceExtK27Launch` from ever completing (`¬ Completes`)
because block 0's `.discardAddResult` cannot fire on a non-`.nat` word! -/
theorem neg_inPlaceExtK27_nonNatBarrier_not_completes (N C T : Nat) (hN : 0 < N) (σ₀ : DistState)
    (hBad : σ₀.cell ⟨.global 0, ⟨"barrier_signal"⟩, 0⟩ = .of .int 0) :
    ¬ Completes (inPlaceExtK27Launch N C T) σ₀ := by
  rintro ⟨sched, f, hRun, hComp, _⟩
  let stuckPC : Option (Cursor InPlaceK27PC) → Prop
    | some (.ready (.notifyZero _)) => True
    | some (.ready (.notifyBarrierWord 0)) => True
    | some (.waiting h tl k) =>
      tl = [] ∧
      ((∃ k0, k0 < 2 * C * N ∧
          ((inPlaceExtK27Launch N C T).program (inPlaceK27NotifyAgent 0)).next (.notifyZero k0) σ₀ = .emitGroup h [] k) ∨
       ((inPlaceExtK27Launch N C T).program (inPlaceK27NotifyAgent 0)).next (.notifyBarrierWord 0) σ₀ = .emitGroup h [] k)
    | _ => False
  have hNeverPass : ∀ {u v : Config InPlaceK27PC} {sc : Schedule},
      Run (inPlaceExtK27Launch N C T) u sc v →
      InPlaceK27Inv N C T σ₀ u →
      u.mem.cell ⟨.global 0, ⟨"barrier_signal"⟩, 0⟩ = .of .int 0 →
      stuckPC (u.pc (inPlaceK27NotifyAgent 0)) →
      stuckPC (v.pc (inPlaceK27NotifyAgent 0)) ∧
      v.mem.cell ⟨.global 0, ⟨"barrier_signal"⟩, 0⟩ = .of .int 0 := by
    intro u v sc hr
    induction hr with
    | nil => intro _ hm hst; exact ⟨hst, hm⟩
    | @cons u' v' w' ch cs hst _ ih =>
      intro hIu hmu hstu
      have hIv := inPlaceK27_inv_step hIu hst
      have hStepPres : stuckPC (v'.pc (inPlaceK27NotifyAgent 0)) ∧
          v'.mem.cell ⟨.global 0, ⟨"barrier_signal"⟩, 0⟩ = .of .int 0 := by
        cases hst with
        | @segment a pc seg mem atPC hCode _ _ hSuc =>
          have hmeq : mem = u'.mem := by
            rw [hCode] at hSuc
            simp only [inPlaceExtK27Launch, idleSegment, Option.some.injEq] at hSuc
            exact hSuc.symm
          subst hmeq
          refine ⟨?_, hmu⟩
          by_cases ha : a = inPlaceK27NotifyAgent 0
          · subst ha
            rw [atPC] at hstu
            simp only [Function.update_self]
            have hNok := hIu.notify_ok 0 hN
            dsimp only at hNok
            rw [atPC] at hNok
            cases pc with
            | notifyZero k0 =>
              simp only [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hN, ↓reduceIte, inPlaceK27NotifyNext, hNok.1, Next.cursor]
              exact ⟨rfl, Or.inl ⟨k0, hNok.1, by simp [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hN, inPlaceK27NotifyNext, hNok.1]⟩⟩
            | notifyBarrierWord t0 =>
              cases t0 with
              | zero =>
                simp only [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hN, ↓reduceIte, inPlaceK27NotifyNext, hN, Next.cursor]
                exact ⟨rfl, Or.inr (by simp [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hN, inPlaceK27NotifyNext])⟩
              | succ _ => exact False.elim hstu
            | _ => exact False.elim hstu
          · simp only [Function.update_of_ne (Ne.symm ha)]; exact hstu
        | @fire a h tl cont final vals atPC _ hFG =>
          by_cases ha : a = inPlaceK27NotifyAgent 0
          · subst ha
            rw [atPC] at hstu
            obtain ⟨rfl, hDisj⟩ := hstu
            cases hFG with
            | cons _ _ _ hFire hRest =>
              cases hRest with
              | nil =>
                rcases hDisj with ⟨k0, hk0, hNext⟩ | hNext
                · simp only [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hN, ↓reduceIte, inPlaceK27NotifyNext,
                    hk0, Next.emitGroup.injEq] at hNext
                  obtain ⟨rfl, _, rfl⟩ := hNext
                  cases hFire with
                  | store =>
                    refine ⟨?_, ?_⟩
                    · simp only [Function.update_self]
                      split_ifs with h1 <;> exact trivial
                    · have hne : (⟨.global 0, ⟨"barrier_signal"⟩, 0⟩ : Addr) ≠
                          (if k0 % 2 = 0 then extChannelHead (k0 / 2 / N) 0 (k0 / 2 % N) else extChannelTail (k0 / 2 / N) 0 (k0 / 2 % N)) := by
                        split_ifs <;> simp [extChannelHead, extChannelTail]
                      simpa [inPlaceExtK27Launch, canonicalCellWrites, DistState.putCell, Function.update_of_ne hne] using hmu
                · simp only [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hN, ↓reduceIte, inPlaceK27NotifyNext,
                    hN, Next.emitGroup.injEq] at hNext
                  obtain ⟨rfl, _, rfl⟩ := hNext
                  cases hFire with
                  | discardAdd _ _ _ _ old hRead =>
                    -- Impossible! `u'.mem.cell barrier = .of .int 0`, so `count? = none`!
                    simp [Machine.count?, hmu, MemCell.readAs, MemCell.of] at hRead
          · -- Another agent `a ≠ notify 0` never modifies `barrier_signal[0, 0]`!
            have hStayMem : final.mem.cell ⟨.global 0, ⟨"barrier_signal"⟩, 0⟩ = .of .int 0 := by
              have hNok := hIv.notify_ok 0 hN
              -- Directly use `hIu.notify_ok` or `hIv.notify_ok`: `v'.pc (notify 0) = u'.pc (notify 0)`!
              dsimp only at hNok
              rw [Function.update_of_ne (Ne.symm ha)] at hNok
              cases hpc0 : u'.pc (inPlaceK27NotifyAgent 0) with
              | none => rw [hpc0] at hstu; exact False.elim hstu
              | some cur =>
                rw [hpc0] at hstu hNok
                cases cur with
                | ready pcr =>
                  cases pcr with
                  | notifyZero _ => exact (hNok.2.2.2 0 hN).trans hBad
                  | notifyBarrierWord t0 =>
                    cases t0 with
                    | zero => exact (hNok.2.2.2.2 0 (Nat.le_refl _) hN).trans hBad
                    | succ _ => exact False.elim hstu
                  | _ => exact False.elim hstu
                | waiting hw tlw kw =>
                  obtain ⟨rfl, pcw, hNw, hSw⟩ := hNok
                  cases pcw with
                  | notifyZero _ => exact (hSw.2.2.2 0 hN).trans hBad
                  | notifyBarrierWord t0 =>
                    cases t0 with
                    | zero => exact (hSw.2.2.2.2 0 (Nat.le_refl _) hN).trans hBad
                    | succ t1 =>
                      obtain ⟨_, hDisj⟩ := hstu
                      rcases hDisj with ⟨k0, hk0, hN0⟩ | hN0
                      · simp only [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hN, ↓reduceIte, inPlaceK27NotifyNext, hk0, hSw.1, Next.emitGroup.injEq] at hNw hN0
                        rw [← hNw.1] at hN0; cases hN0.1
                      · simp only [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hN, ↓reduceIte, inPlaceK27NotifyNext, hSw.1, Next.emitGroup.injEq] at hNw hN0
                        rw [← hNw.1] at hN0; cases hN0.1
                  | notifyBarArrive =>
                    obtain ⟨_, hDisj⟩ := hstu
                    rcases hDisj with ⟨k0, hk0, hN0⟩ | hN0
                    · simp only [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hN, ↓reduceIte, inPlaceK27NotifyNext, hk0, Next.emitGroup.injEq] at hNw hN0
                      rw [← hNw.1] at hN0; cases hN0.1
                    · simp only [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hN, ↓reduceIte, inPlaceK27NotifyNext, Next.emitGroup.injEq] at hNw hN0
                      rw [← hNw.1] at hN0; cases hN0.1
                  | notifyBarWait =>
                    obtain ⟨_, hDisj⟩ := hstu
                    rcases hDisj with ⟨k0, hk0, hN0⟩ | hN0
                    · simp only [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hN, ↓reduceIte, inPlaceK27NotifyNext, hk0, Next.emitGroup.injEq] at hNw hN0
                      rw [← hNw.1] at hN0; cases hN0.1
                    · simp only [inPlaceExtK27Launch, inPlaceK27NotifyAgent, hN, ↓reduceIte, inPlaceK27NotifyNext, Next.emitGroup.injEq] at hNw hN0
                      rw [← hNw.1] at hN0; cases hN0.1
                  | _ => exact False.elim hSw
            exact ⟨by simp only [Function.update_of_ne (Ne.symm ha)]; exact hstu, hStayMem⟩
        | @deliver pre post o b old hOut _ _ _ _ _ _ =>
          rw [hIu.pending_nil] at hOut; cases pre <;> cases hOut
      exact ih hIv hStepPres.2 hStepPres.1
  have hInitStuck : stuckPC (((inPlaceExtK27Launch N C T).initial σ₀).pc (inPlaceK27NotifyAgent 0)) := by
    simp only [Launch.initial, inPlaceExtK27Launch, inPlaceK27NotifyAgent, hN, ↓reduceIte, Option.map_some]
    split_ifs <;> exact trivial
  have hFinalStuck := (hNeverPass hRun (inPlaceK27_inv_init N C T σ₀) hBad hInitStuck).1
  rw [hComp.1 (inPlaceK27NotifyAgent 0)] at hFinalStuck
  exact hFinalStuck

/-! ## Section 2: Unbroken Unified-Map 6-Stage Fresh & 2-Iteration `K24 ctrlNat` End-to-End Chains -/

/-- Helper: `k22MultiRankLaunch` preserves `barrier_signal` cells verbatim. -/
private theorem k22MultiRank_preserves_barrier_signal (P : DispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads) (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (hDL85 : DL85CompilerBarrier cfg)
    (clearCfg : K22ClearCfg) (hClear : DL85ClearOrdering clearCfg)
    (σ₀ : DistState) {sched : Schedule} {f22 : Config K22PC}
    (run22 : Run (k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg)
      ((k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg).initial σ₀) sched f22)
    (comp22 : Dist.Complete f22) (r t : Nat) :
    f22.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ := by
  have hPost := (k22MultiRank_correct P threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear σ₀).2.2.2.2.2.2
    sched f22 run22 comp22
  exact hPost.2.2.2.2.2 ⟨.global r, ⟨"barrier_signal"⟩, t⟩ (by
    rintro ⟨s, hW⟩
    simp [IsK22WrittenAddr, numTokensPerRankAddr, numTokensPerExpertAddr, isTokenInRankAddr, shExpertAddr, shRankAddr] at hW)

/-- Helper: `k22MultiRankLaunch` preserves `GenStartS4` verbatim. -/
private theorem k22MultiRank_preserves_genStart (P : DispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads) (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (hDL85 : DL85CompilerBarrier cfg)
    (clearCfg : K22ClearCfg) (hClear : DL85ClearOrdering clearCfg)
    (G : GeneralCombineParams) (σ₀ : DistState) (hStart : GenStartS4 G σ₀)
    {sched : Schedule} {f22 : Config K22PC}
    (run22 : Run (k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg)
      ((k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg).initial σ₀) sched f22)
    (comp22 : Dist.Complete f22) :
    GenStartS4 G f22.mem := by
  have hPost := (k22MultiRank_correct P threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear σ₀).2.2.2.2.2.2
    sched f22 run22 comp22
  have hFr := hPost.2.2.2.2.2
  refine ⟨fun c s d => (hFr _ (by rintro ⟨r, hW⟩; simp [IsK22WrittenAddr, extSharedTail, numTokensPerRankAddr, numTokensPerExpertAddr, isTokenInRankAddr, shExpertAddr, shRankAddr] at hW)).trans (hStart.sharedTail c s d),
    fun c s d w => (hFr _ (by rintro ⟨r, hW⟩; simp [IsK22WrittenAddr, extWarpHead, numTokensPerRankAddr, numTokensPerExpertAddr, isTokenInRankAddr, shExpertAddr, shRankAddr] at hW)).trans (hStart.warpHead c s d w),
    fun c s w => (hFr _ (by rintro ⟨r, hW⟩; simp [IsK22WrittenAddr, extWarpRetired, numTokensPerRankAddr, numTokensPerExpertAddr, isTokenInRankAddr, shExpertAddr, shRankAddr] at hW)).trans (hStart.warpRetired c s w)⟩

/-- Helper: `memRoutedExtK23Launch` preserves `barrier_signal` cells verbatim. -/
private theorem memRoutedExtK23_preserves_barrier_signal (N C T : Nat) (σ₀ : DistState)
    {sched : Schedule} {f23 : Config MemK23PC}
    (run23 : Run (memRoutedExtK23Launch N C T) ((memRoutedExtK23Launch N C T).initial σ₀) sched f23)
    (comp23 : Dist.Complete f23) (r t : Nat) :
    f23.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ := by
  have hPost := (memRoutedExtK23_implementsAll N C T σ₀).2 sched f23 run23 comp23
  exact hPost.2.2.2.2 ⟨.global r, ⟨"barrier_signal"⟩, t⟩ (by simp [IsMemK23WrittenRegion, IsExtCtrlRegion])

private theorem evalLocalExpertsExt_eq_of_rowMajorSHK25 (E : ExtendedDispatchParams)
    (expertFn : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ))
    (σ₀ : DistState) {f25 : Config (MemExtPC E.numTokens)}
    (hPost : RowMajorSHK25Post E σ₀ f25)
    (d : Fin E.numRanks) (row : Nat) (s : Fin E.numRanks) (t : Fin E.numTokens)
    (hRow : E.toDispatchParams.rows d row = some (s, t)) (h : Fin E.hidden) :
    evalLocalExpertsExt E expertFn f25.mem d row h =
      rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h := by
  let σDummy : DistState :=
    { numRanks := f25.mem.numRanks
      cell := fun p =>
        if p.region = ⟨"send_head"⟩ then
          match p.space with
          | .global s0 =>
            let td := Nat.unpair p.offset
            if hs : s0 < E.numRanks then
              if ht : td.1 < E.numTokens then
                if hd : td.2 < E.numRanks then
                  .of .int (E.sendHeadVal (E.tokenChannel ⟨td.1, ht⟩) ⟨s0, hs⟩ ⟨td.1, ht⟩ ⟨td.2, hd⟩)
                else f25.mem.cell p
              else f25.mem.cell p
            else f25.mem.cell p
          | _ => f25.mem.cell p
        else if p.region = ⟨"channel_tail_idx"⟩ ∨ p.region = ⟨"channel_head_idx"⟩ then
          match p.space with
          | .global d0 =>
            let cs := Nat.unpair p.offset
            if hch : cs.1 < E.numChannels then
              if hs : cs.2 < E.numRanks then
                if hd : d0 < E.numRanks then
                  .of .nat (E.chRouteLen ⟨cs.1, hch⟩ ⟨cs.2, hs⟩ ⟨d0, hd⟩)
                else f25.mem.cell p
              else f25.mem.cell p
            else f25.mem.cell p
          | _ => f25.mem.cell p
        else f25.mem.cell p
      context := f25.mem.context }
  have hSameEval : evalLocalExpertsExt E expertFn f25.mem d row h =
      evalLocalExpertsExt E expertFn σDummy d row h := by
    unfold evalLocalExpertsExt extRecvXOfState
    have hX : ∀ h' : Fin E.hidden, σDummy.cell (extRecvXAddr d.val row h'.val) =
        f25.mem.cell (extRecvXAddr d.val row h'.val) := fun h' => by
      simp [σDummy, extRecvXAddr]
    have hI : ∀ j : Fin E.topK, σDummy.cell (recvTopkIdxAddr d.val row j.val) =
        f25.mem.cell (recvTopkIdxAddr d.val row j.val) := fun j => by
      simp [σDummy, recvTopkIdxAddr]
    have hW : ∀ j : Fin E.topK, σDummy.cell (recvTopkWeightAddr d.val row j.val) =
        f25.mem.cell (recvTopkWeightAddr d.val row j.val) := fun j => by
      simp [σDummy, recvTopkWeightAddr]
    simp only [hX, hI, hW]
  rw [hSameEval]
  let fDummy : Config ExtPC := { mem := σDummy, history := [], pending := [], pc := fun _ => none }
  have hExt : ExtK25DispatchPost E σ₀ fDummy :=
    ⟨by simpa [fDummy, σDummy, extRecvXOfState, extRecvXAddr] using hPost.2.1,
     fun ch s' d' k hk => by simpa [fDummy, σDummy, recvSrcIdxAddr] using hPost.2.2.1 ch s' d' k hk,
     fun ch s' d' k hk j => by simpa [fDummy, σDummy, recvTopkIdxAddr] using hPost.2.2.2.1 ch s' d' k hk j,
     fun ch s' d' k hk j => by simpa [fDummy, σDummy, recvTopkWeightAddr] using hPost.2.2.2.2.1 ch s' d' k hk j,
     fun ch s' d' => by simpa [fDummy, σDummy, chRecvOffsetAddr] using hPost.2.2.2.2.2.1 ch s' d',
     fun s' d' t' => by simp [fDummy, σDummy, chSendHeadAddr, Nat.unpair_pair, s'.isLt, t'.isLt, d'.isLt],
     fun s' d' => by simpa [fDummy, σDummy, rankPrefixAddr] using hPost.2.2.2.2.2.2.2.1 s' d',
     fun ch s' d' => by simp [fDummy, σDummy, chTailAddr, chHeadAddr, Nat.unpair_pair, ch.isLt, s'.isLt, d'.isLt]⟩
  exact evalLocalExpertsExt_eq_of_extK25 E expertFn σ₀ hExt d row s t hRow h

private theorem memView_unified_to_chain {N C T : Nat} (σ : DistState) :
    MemViewUnderMap (deepepChainAddrMap N C) σ (transportStateUnderMap (deepepUnifiedAddrMapInv N C) σ)
      (fun p => DeepepUnifiedHLayoutDom N C p ∧ p.region.name ≠ "send_head") := by
  refine ⟨rfl, fun p hp => ?_⟩
  simp only [transportStateUnderMap]
  rw [← deepepUnifiedAddrMap_eq_chain_off_sendHead N C p hp.2, deepepUnifiedAddrMap_leftInv N C hp.1]

private theorem k22RowMajorCorePost_of_unified (P : DispatchParams) (C : Nat)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads) (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (σ₀ : DistState) (hNR : σ₀.numRanks = P.numRanks) (f22 : Config K22PC)
    (hPost : K22MultiRankPost P threads expertsPerSM ranksPerSM hThreads hExpertsPerSM hExpertsPerSMLe
      hRanksPerSM hRanksPerSMLe σ₀ f22) :
    K22RowMajorCorePost P (transportStateUnderMap (deepepUnifiedAddrMapInv P.numRanks C) f22.mem) := by
  refine ⟨hPost.1.trans hNR, fun s d => ?_, fun s t d => ?_⟩
  · simp only [transportStateUnderMap, deepepUnifiedAddrMapInv, numTokensPerRankAddr]
    exact (hPost.2.1 s d).1
  · have hEq : deepepUnifiedAddrMapInv P.numRanks C ⟨.global s.val, ⟨"is_token_in_rank"⟩, t.val * P.numRanks + d.val⟩ =
        isTokenInRankAddr s.val t.val d.val := by
      have hU : DeepepUnifiedHLayoutDom P.numRanks C (isTokenInRankAddr s.val t.val d.val) := by
        simp [DeepepUnifiedHLayoutDom, isTokenInRankAddr, d.isLt]
      have hApp : deepepUnifiedAddrMap P.numRanks C (isTokenInRankAddr s.val t.val d.val) =
          ⟨.global s.val, ⟨"is_token_in_rank"⟩, t.val * P.numRanks + d.val⟩ := by
        simp [deepepUnifiedAddrMap, isTokenInRankAddr]
      rw [← hApp]; exact deepepUnifiedAddrMap_leftInv P.numRanks C hU
    simp only [transportStateUnderMap, rowMajorIsTokenInRankAddr, hEq]
    exact (hPost.2.2.1 s t d).1

private theorem afterNotifyK23RowMajor_of_unified (E : ExtendedDispatchParams) (σ : DistState)
    (hAfter : AfterNotifyExtDispatchWithChPrefix E σ) :
    AfterNotifyExtDispatchWithChPrefixRowMajor E
      (transportStateUnderMap (deepepUnifiedAddrMapInv E.numRanks E.numChannels) σ) := by
  have hInv : ∀ p, DeepepUnifiedHLayoutDom E.numRanks E.numChannels p →
      (transportStateUnderMap (deepepUnifiedAddrMapInv E.numRanks E.numChannels) σ).cell
        (deepepUnifiedAddrMap E.numRanks E.numChannels p) = σ.cell p := fun p hp => by
    simp [transportStateUnderMap, deepepUnifiedAddrMap_leftInv E.numRanks E.numChannels hp]
  refine ⟨hAfter.base.numRanksEq,
    fun c s d => ⟨by
      have h := hInv (chStartOff c.val s.val d.val) (by simp [DeepepUnifiedHLayoutDom, chStartOff, s.isLt])
      simpa [deepepUnifiedAddrMap, chStartOff, rowMajorChCtrlAddr] using h.trans (hAfter.base.ringInit.startOffZero c s d),
      by
      have h := hInv (chEndOff c.val s.val d.val) (by simp [DeepepUnifiedHLayoutDom, chEndOff, s.isLt])
      simpa [deepepUnifiedAddrMap, chEndOff, rowMajorChCtrlAddr] using h.trans (hAfter.base.ringInit.endOffZero c s d),
      by
      have h := hInv (chTailAddr c.val s.val d.val) (by simp [DeepepUnifiedHLayoutDom, chTailAddr, s.isLt])
      simpa [deepepUnifiedAddrMap, chTailAddr, rowMajorChCtrlAddr] using h.trans (hAfter.base.ringInit.tailZero c s d),
      by
      have h := hInv (chHeadAddr c.val s.val d.val) (by simp [DeepepUnifiedHLayoutDom, chHeadAddr, s.isLt])
      simpa [deepepUnifiedAddrMap, chHeadAddr, rowMajorChCtrlAddr] using h.trans (hAfter.base.ringInit.headZero c s d)⟩,
    fun s d => by
      have h := hInv (rankPrefixAddr s.val d.val) (by simp [DeepepUnifiedHLayoutDom, rankPrefixAddr, d.isLt])
      simpa [deepepUnifiedAddrMap, rankPrefixAddr, rowMajorRankPrefixAddr] using h.trans (hAfter.base.ringInit.rankPrefix s d),
    fun c s d => by
      have h := hInv (chPrefixAddr s.val d.val c.val) (by simp [DeepepUnifiedHLayoutDom, chPrefixAddr, c.isLt])
      simpa [deepepUnifiedAddrMap, chPrefixAddr, rowMajorChPrefixAddr] using h.trans (hAfter.chPrefix c s d),
    fun s t d => by
      have h := hInv (isTokenInRankAddr s.val t.val d.val) (by simp [DeepepUnifiedHLayoutDom, isTokenInRankAddr, d.isLt])
      simpa [deepepUnifiedAddrMap, isTokenInRankAddr, rowMajorIsTokenInRankAddr] using h.trans (hAfter.isTokenInRank s t d)⟩

private theorem genAfterNotifyRowMajor_of_unified (G : GeneralCombineParams) (σ : DistState)
    (hAN : GenAfterNotifyS4 G σ) :
    GenAfterNotifyS4RowMajor G (transportStateUnderMap (deepepUnifiedAddrMapInv G.n G.numChannels) σ) := by
  have hInv : ∀ p, DeepepUnifiedHLayoutDom G.n G.numChannels p →
      (transportStateUnderMap (deepepUnifiedAddrMapInv G.n G.numChannels) σ).cell
        (deepepUnifiedAddrMap G.n G.numChannels p) = σ.cell p := fun p hp => by
    simp [transportStateUnderMap, deepepUnifiedAddrMap_leftInv G.n G.numChannels hp]
  refine ⟨fun c s d => by
      have h := hInv (extChannelHead c.val s.val d.val) (by simp [DeepepUnifiedHLayoutDom, extChannelHead, d.isLt])
      simpa [deepepUnifiedAddrMap, extChannelHead] using h.trans (hAN.head c s d),
    fun c s d => by
      have h := hInv (extChannelTail c.val s.val d.val) (by simp [DeepepUnifiedHLayoutDom, extChannelTail, d.isLt])
      simpa [deepepUnifiedAddrMap, extChannelTail] using h.trans (hAN.tail c s d),
    fun c s t d hLo hHi => by
      have h := hInv (extSendHeadAddr G.n s.val t.val d.val) (by simp [DeepepUnifiedHLayoutDom, extSendHeadAddr])
      simpa [deepepUnifiedAddrMap, extSendHeadAddr] using h.trans (hAN.sendHead c s t d hLo hHi)⟩

/-- Helper: `generalCombineS4Launch` preserves any global cell outside combine's 4 written global
regions (`channel_x_buffers`, `channel_tail_idx`, `channel_head_idx`, `recv_x`), delegating directly
to `generalCombineS4_preserves_numRanks_and_frame`. -/
private theorem genDispatch_chPos_chRouteToken_eq (E : ExtendedDispatchParams)
    (k28Cap k28Chunk numRedWarps : Nat)
    (hChunk : 0 < k28Chunk) (hRedWarps : 0 < numRedWarps)
    (hChunkLeCap : k28Chunk ≤ k28Cap)
    (hSentinel : E.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel)
    (c : Fin E.numChannels) (s d : Fin E.numRanks) (k : Nat) (hk : k < E.chRouteLen c s d) :
    (genCombineParamsOfDispatch E E.toDispatchParams.routing k28Cap k28Chunk numRedWarps
        hChunk hRedWarps hChunkLeCap hSentinel).chPos c s d (E.chRouteToken c s d k hk).val = k :=
  extDispatch_chPos_chRouteToken_eq E (k28Chunk + numRedWarps) k28Chunk numRedWarps
    hChunk hRedWarps (by omega) hSentinel c s d k hk

private theorem applyLocalExpertsExt_discharges_genRowLayoutS4 (E : ExtendedDispatchParams)
    (expertFn : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ))
    (k28Cap k28Chunk numRedWarps : Nat)
    (hChunk : 0 < k28Chunk) (hRedWarps : 0 < numRedWarps)
    (hChunkLeCap : k28Chunk ≤ k28Cap)
    (hSentinel : E.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel)
    (σ_disp : DistState)
    (hEval : ∀ (d : Fin E.numRanks) (row : Nat) (s : Fin E.numRanks) (t : Fin E.numTokens)
      (h : Fin E.hidden),
      E.toDispatchParams.rows d row = some (s, t) →
        evalLocalExpertsExt E expertFn σ_disp d row h =
          rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h) :
    let G := genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel
    GenRowLayoutS4 G
      (fun s' d i => rankExpertContributionExt E expertFn s' i.1 d (fun h' => E.payloadH s' i.1 h') i.2)
      (applyLocalExpertsExt E expertFn σ_disp) := by
  intro G c s d t h hLo hHi hd
  have hChEq : c = E.tokenChannel t := E.token_channel_unique t c hLo hHi
  have hMemSlice : t ∈ E.chSliceTokens c := (E.mem_chSliceTokens_iff c t).mpr hChEq
  have hRouted : E.toDispatchParams.tokenToRank s t d = Bool.true :=
    (E.toDispatchParams.mem_routing_dest s t d).mp hd
  have hMemCh : t ∈ E.chRouteTokens c s d := List.mem_filter.mpr ⟨hMemSlice, hRouted⟩
  obtain ⟨k, hk, hGet⟩ := List.mem_iff_getElem.mp hMemCh
  have hPos : G.chPos c s d t.val = k := by
    have hTok : E.chRouteToken c s d k hk = t := hGet
    rw [← hTok]
    exact genDispatch_chPos_chRouteToken_eq E k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel c s d k hk
  obtain ⟨hGlob, hGlobTok⟩ := E.chRouteToken_eq_global c s d k hk
  have hRow : E.toDispatchParams.rows d (E.rankOffset s d + E.chStartOffset c s d + k) = some (s, t) := by
    have hAdd : E.rankOffset s d + E.chStartOffset c s d + k =
        E.toDispatchParams.startOffset s d + (E.chStartOffset c s d + k) := by
      unfold ExtendedDispatchParams.rankOffset; omega
    rw [hAdd, E.toDispatchParams.rows_at s d (E.chStartOffset c s d + k) hGlob, hGlobTok]
    exact congrArg (fun x => some (s, x)) hGet
  change (applyLocalExpertsExt E expertFn σ_disp).cell
    (extXAddr E.hidden d.val (E.rankOffset s d + E.chStartOffset c s d + G.chPos c s d t.val) h.val) = _
  rw [hPos, applyLocalExpertsExt_cell_x, hEval d _ s t h hRow]

private theorem genCombineS4_preserves_cell_outside (G : GeneralCombineParams) (σ₀ : DistState)
    {sched : Schedule} {f28 : Config GenCombinePC}
    (run28 : Run (generalCombineS4Launch G) ((generalCombineS4Launch G).initial σ₀) sched f28)
    (r : Rank) (reg : RegionName) (off : Nat)
    (h1 : reg ≠ "channel_x_buffers") (h2 : reg ≠ "channel_tail_idx")
    (h3 : reg ≠ "channel_head_idx") (h4 : reg ≠ "recv_x") :
    f28.mem.cell ⟨.global r, reg, off⟩ = σ₀.cell ⟨.global r, reg, off⟩ :=
  (generalCombineS4_preserves_numRanks_and_frame G Bool.false Bool.false Bool.false Bool.true σ₀ run28).2 r reg off h1 h2 h3 h4

/-- UNSIGNED (`#2600` Gap 5 + §5 items 2, 6, 8). **Unbroken 6-Stage Unified-Map Fresh End-to-End S4 Chain:**
composes:
`k22MultiRankLaunch` → `memRoutedExtK23Launch` (ZERO `R`!) → `rowMajorSHDispatchLaunch` (writes
row-major `send_head` directly at `extSendHeadAddr`!) → `applyLocalExpertsExt` →
**`inPlaceExtK27Launch`** (concurrent multi-CTA in-place `send_head` scan + `barrier_signal` `+1`!) →
`generalCombineS4Launch`,
under **ONE single injective chain-wide row-major address map `deepepUnifiedAddrMap E.numRanks E.numChannels`**,
carrying `barrier_signal` headroom `k + 1 → k`, under `hChunkLeCap : k28Chunk ≤ k28Cap` alone! -/
theorem deepep_unified_fresh_chain_repaired
    (E : ExtendedDispatchParams)
    (k28Cap k28Chunk numRedWarps : Nat)
    (hChunk : 0 < k28Chunk) (hRedWarps : 0 < numRedWarps)
    (hChunkLeCap : k28Chunk ≤ k28Cap)
    (hSentinel : E.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel)
    (expertFn : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ))
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (hDL85 : DL85CompilerBarrier cfg)
    (clearCfg : K22ClearCfg) (hClear : DL85ClearOrdering clearCfg)
    {k : Nat} (σ₀ : DistState) (hNR : σ₀.numRanks = E.numRanks)
    (hCnt : K24BarrierCounting E.numRanks σ₀)
    (hHead : K24BarrierHeadroom E.numRanks (k + 1) σ₀)
    (hStart0 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) σ₀)
    {sched22 : Schedule} {f22 : Config K22PC}
    (run22 : Run (k22MultiRankLaunch E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg)
      ((k22MultiRankLaunch E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg).initial σ₀) sched22 f22)
    (comp22 : Dist.Complete f22)
    {sched23 : Schedule} {f23 : Config MemK23PC}
    (run23 : Run (memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens)
      ((memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens).initial f22.mem)
      sched23 f23)
    (comp23 : Dist.Complete f23)
    {sched25 : Schedule} {f25 : Config (MemExtPC E.numTokens)}
    (run25 : Run (rowMajorSHDispatchLaunch E repairedExtVariant)
      ((rowMajorSHDispatchLaunch E repairedExtVariant).initial f23.mem) sched25 f25)
    (comp25 : Dist.Complete f25)
    {sched27 : Schedule} {f27 : Config InPlaceK27PC}
    (run27 : Run (inPlaceExtK27Launch E.numRanks E.numChannels E.numTokens)
      ((inPlaceExtK27Launch E.numRanks E.numChannels E.numTokens).initial
        (applyLocalExpertsExt E expertFn f25.mem)) sched27 f27)
    (comp27 : Dist.Complete f27)
    {sched28 : Schedule} {f28 : Config GenCombinePC}
    (run28 : Run (generalCombineS4Launch
        (genCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
          k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel))
      ((generalCombineS4Launch
        (genCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
          k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel)).initial f27.mem)
      sched28 f28)
    (comp28 : Dist.Complete f28) :
    let G := genCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel
    let φInv := deepepUnifiedAddrMapInv E.numRanks E.numChannels
    routingOfK22State E.toDispatchParams f22.mem = E.toDispatchParams.routing ∧
    K22RowMajorCorePost E.toDispatchParams (transportStateUnderMap φInv f22.mem) ∧
    AfterNotifyExtDispatchWithChPrefixRowMajor E (transportStateUnderMap φInv f23.mem) ∧
    GenAfterNotifyS4RowMajor G (transportStateUnderMap φInv f27.mem) ∧
    K24BarrierCounting E.numRanks f28.mem ∧ K24BarrierHeadroom E.numRanks k f28.mem ∧
    CachedExtMetadataG E (transportStateUnderMap φInv f28.mem) ∧
    (∀ order : Fin E.numRanks → Fin E.numTokens → ReduceOrder (Fin E.numRanks),
      (∀ s t, (order s t).CoversOn ((routingOfK22State E.toDispatchParams f22.mem).dest s t)) →
      ∀ (s : Fin E.numRanks) (t : Fin E.numTokens) (h : Fin E.hidden),
        combineOfGenS4State G f28.mem s (t, h) =
          moeCombine order
            (fun s' d i => rankExpertContributionExt E expertFn s' i.1 d
              (fun h' => E.payloadH s' i.1 h') i.2) s (t, h) ∧
        combineOfGenS4State G f28.mem s (t, h) =
          ∑ d ∈ (routingOfK22State E.toDispatchParams f22.mem).dest s t,
            rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h ∧
        (E.numRanks ∣ E.numExperts →
          combineOfGenS4State G f28.mem s (t, h) =
            topkExpertEvalExt E expertFn s t (fun h' => E.payloadH s t h') h)) := by
  let _ := hClear
  have hK22_all := k22MultiRank_correct E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear σ₀
  have hPost22 := hK22_all.2.2.2.2.2.2 sched22 f22 run22 comp22
  have hReq : routingOfK22State E.toDispatchParams f22.mem = E.toDispatchParams.routing :=
    hPost22.2.2.2.2.1
  have hStart22 := k22MultiRank_preserves_genStart E.toDispatchParams threads expertsPerSM ranksPerSM
    hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear _ σ₀ hStart0 run22 comp22
  have hAfter23 : AfterNotifyExtDispatchWithChPrefix E f23.mem :=
    memRoutedExtK23_discharges_of_k22MultiRankPost E threads expertsPerSM ranksPerSM
      hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe σ₀ hNR hPost22 run23 comp23
  have hPost23 := (memRoutedExtK23_implementsAll E.numRanks E.numChannels E.numTokens f22.mem).2
    sched23 f23 run23 comp23
  have hStart23 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) f23.mem :=
    ⟨fun c s d => (hPost23.2.2.2.2 _ (by simp [IsMemK23WrittenRegion, IsExtCtrlRegion, extSharedTail])).trans (hStart22.sharedTail c s d),
     fun c s d w => (hPost23.2.2.2.2 _ (by simp [IsMemK23WrittenRegion, IsExtCtrlRegion, extWarpHead])).trans (hStart22.warpHead c s d w),
     fun c s w => (hPost23.2.2.2.2 _ (by simp [IsMemK23WrittenRegion, IsExtCtrlRegion, extWarpRetired])).trans (hStart22.warpRetired c s w)⟩
  have hPost25 : RowMajorSHK25Post E f23.mem f25 :=
    (rowMajorSHDispatch_implementsAll E f23.mem hAfter23).2 sched25 f25 run25 comp25
  have hNG25 := hPost25.2.2.2.2.2.2.2.2.2.2.1
  have hStart25 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) f25.mem :=
    ⟨fun c s d => (hNG25 _ (fun r h => by simp [extSharedTail] at h)).trans (hStart23.sharedTail c s d),
     fun c s d w => (hNG25 _ (fun r h => by simp [extWarpHead] at h)).trans (hStart23.warpHead c s d w),
     fun c s w => (hNG25 _ (fun r h => by simp [extWarpRetired] at h)).trans (hStart23.warpRetired c s w)⟩
  let back : Fin E.numRanks → RankTensor E.numRanks (Fin E.numTokens × Fin E.hidden) :=
    fun s' d i => rankExpertContributionExt E expertFn s' i.1 d (fun h' => E.payloadH s' i.1 h') i.2
  have hRL_exp := applyLocalExpertsExt_discharges_genRowLayoutS4 E expertFn k28Cap k28Chunk numRedWarps
    hChunk hRedWarps hChunkLeCap hSentinel f25.mem
    (fun d row s t h hRow => evalLocalExpertsExt_eq_of_rowMajorSHK25 E expertFn f23.mem hPost25 d row s t hRow h)
  have hStart_exp : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) (applyLocalExpertsExt E expertFn f25.mem) :=
    ⟨fun c s d => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [extSharedTail])).trans (hStart25.sharedTail c s d),
     fun c s d w => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [extWarpHead])).trans (hStart25.warpHead c s d w),
     fun c s w => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [extWarpRetired])).trans (hStart25.warpRetired c s w)⟩
  have hSH_exp : ∀ (s d : Fin E.numRanks) (t : Fin E.numTokens),
      (applyLocalExpertsExt E expertFn f25.mem).cell (extSendHeadAddr E.numRanks s.val t.val d.val) =
        .of .int (E.sendHeadVal (E.tokenChannel t) s t d) :=
    fun s d t => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [extSendHeadAddr])).trans
      (hPost25.2.2.2.2.2.2.1 s d t)
  have hBS_exp : ∀ r t, r < E.numRanks → t < E.numRanks →
      (applyLocalExpertsExt E expertFn f25.mem).cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ =
      σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ := by
    intro r t hr ht
    rw [applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp),
        hPost25.2.2.2.2.2.2.2.2.2.2.2 r t hr ht,
        memRoutedExtK23_preserves_barrier_signal E.numRanks E.numChannels E.numTokens f22.mem run23 comp23 r t,
        k22MultiRank_preserves_barrier_signal E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
          hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear σ₀ run22 comp22 r t]
  have hCnt_exp : K24BarrierCounting E.numRanks (applyLocalExpertsExt E expertFn f25.mem) :=
    fun r t hr ht => by rw [hBS_exp r t hr ht]; exact hCnt r t hr ht
  have hHead_exp : K24BarrierHeadroom E.numRanks (k + 1) (applyLocalExpertsExt E expertFn f25.mem) :=
    fun r t n hr ht hc => hHead r t n hr ht (by rwa [hBS_exp r t hr ht] at hc)
  obtain ⟨hAN27, hRL27, hST27, hCnt27, hHead27⟩ :=
    inPlaceExtK27_discharges_generalCombine E k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel
      back (applyLocalExpertsExt E expertFn f25.mem) hCnt_exp hHead_exp hSH_exp hRL_exp hStart_exp run27 comp27
  have hPost27 := (inPlaceExtK27_implementsAll E.numRanks E.numChannels E.numTokens E.hChannels
    (applyLocalExpertsExt E expertFn f25.mem) hCnt_exp).2 sched27 f27 run27 comp27
  dsimp only
  rw [hReq] at run28 ⊢
  let G := genCombineParamsOfDispatch E E.toDispatchParams.routing
    k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel
  have hPost28 : GenCombineS4Post G back f28 :=
    (generalCombineS4_implementsAll G back f27.mem hAN27 hRL27 hST27).2 sched28 f28 run28 comp28
  have hBS28 : ∀ r t, f28.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = f27.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ :=
    fun r t => genCombineS4_preserves_cell_outside G f27.mem run28 r ⟨"barrier_signal"⟩ t (by decide) (by decide) (by decide) (by decide)
  have hPresMeta : ∀ (r : Rank) (reg : RegionName) (off : Nat),
      (reg = ⟨"rank_prefix_matrix"⟩ ∨ reg = ⟨"recv_topk_idx"⟩ ∨
       reg = ⟨"recv_topk_weights"⟩ ∨ reg = ⟨"channel_prefix_matrix"⟩ ∨
       reg = ⟨"is_token_in_rank"⟩) →
      f28.mem.cell ⟨.global r, reg, off⟩ = f25.mem.cell ⟨.global r, reg, off⟩ := by
    intro r reg off hp
    have h28 : f28.mem.cell ⟨.global r, reg, off⟩ = f27.mem.cell ⟨.global r, reg, off⟩ :=
      genCombineS4_preserves_cell_outside G f27.mem run28 r reg off
        (by rcases hp with h | h | h | h | h <;> simp [h])
        (by rcases hp with h | h | h | h | h <;> simp [h])
        (by rcases hp with h | h | h | h | h <;> simp [h])
        (by rcases hp with h | h | h | h | h <;> simp [h])
    have h27 : f27.mem.cell ⟨.global r, reg, off⟩ = (applyLocalExpertsExt E expertFn f25.mem).cell ⟨.global r, reg, off⟩ :=
      hPost27.2.2.2.2 ⟨.global r, reg, off⟩ (by rcases hp with h | h | h | h | h <;> simp [IsInPlaceK27WrittenRegion, h])
    have hExp : (applyLocalExpertsExt E expertFn f25.mem).cell ⟨.global r, reg, off⟩ = f25.mem.cell ⟨.global r, reg, off⟩ :=
      applyLocalExpertsExt_cell_ne_x E expertFn f25.mem ⟨.global r, reg, off⟩ (by rcases hp with h | h | h | h | h <;> simp [h])
    exact h28.trans (h27.trans hExp)
  have hCachedG : CachedExtMetadataG E (transportStateUnderMap (deepepUnifiedAddrMapInv E.numRanks E.numChannels) f28.mem) := by
    have hInv : ∀ p, DeepepUnifiedHLayoutDom E.numRanks E.numChannels p →
        (transportStateUnderMap (deepepUnifiedAddrMapInv E.numRanks E.numChannels) f28.mem).cell
          (deepepUnifiedAddrMap E.numRanks E.numChannels p) = f28.mem.cell p := fun p hp => by
      simp [transportStateUnderMap, deepepUnifiedAddrMap_leftInv E.numRanks E.numChannels hp]
    refine ⟨fun s d => (hInv (rankPrefixAddr s.val d.val) (by simp [DeepepUnifiedHLayoutDom, rankPrefixAddr, d.isLt])).trans
        ((hPresMeta _ _ _ (Or.inl rfl)).trans (hPost25.2.2.2.2.2.2.2.1 s d).2),
      fun ch s d k hk j => by
        have hEq := hInv (recvTopkIdxAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val)
          (by simp [DeepepUnifiedHLayoutDom, recvTopkIdxAddr])
        simp only [deepepUnifiedAddrMap, recvTopkIdxAddr] at hEq
        exact hEq.trans ((hPresMeta _ _ _ (Or.inr (Or.inl rfl))).trans (hPost25.2.2.2.1 ch s d k hk j)),
      fun ch s d k hk j => by
        have hEq := hInv (recvTopkWeightAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val)
          (by simp [DeepepUnifiedHLayoutDom, recvTopkWeightAddr])
        simp only [deepepUnifiedAddrMap, recvTopkWeightAddr] at hEq
        exact hEq.trans ((hPresMeta _ _ _ (Or.inr (Or.inr (Or.inl rfl)))).trans (hPost25.2.2.2.2.1 ch s d k hk j)),
      fun ch s d => (hInv (chPrefixAddr s.val d.val ch.val) (by simp [DeepepUnifiedHLayoutDom, chPrefixAddr, ch.isLt])).trans
        ((hPresMeta _ _ _ (Or.inr (Or.inr (Or.inr (Or.inl rfl))))).trans (hPost25.2.2.2.2.2.2.2.2.1 ch s d)),
      fun s t d => (hInv (isTokenInRankAddr s.val t.val d.val) (by simp [DeepepUnifiedHLayoutDom, isTokenInRankAddr, d.isLt])).trans
        ((hPresMeta _ _ _ (by simp)).trans (hPost25.2.2.2.2.2.2.2.2.2.1 s t d))⟩
  refine ⟨rfl,
    k22RowMajorCorePost_of_unified E.toDispatchParams E.numChannels threads expertsPerSM ranksPerSM
      hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe σ₀ hNR f22 hPost22,
    afterNotifyK23RowMajor_of_unified E f23.mem hAfter23,
    genAfterNotifyRowMajor_of_unified G f27.mem hAN27,
    fun r t hr ht => by rw [hBS28 r t]; exact hCnt27 r t hr ht,
    fun r t n hr ht hc => hHead27 r t n hr ht (by rwa [hBS28 r t] at hc),
    hCachedG, ?_⟩
  intro order hCov s t h
  have hComb := hPost28.1 order hCov s t h
  have hSumEq : moeCombine order back s (t, h) =
      ∑ d ∈ E.toDispatchParams.routing.dest s t,
        rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h :=
    ReduceOrder.eval_eq_sum_of_coversOn
      (fun d => rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h) (hCov s t)
  refine ⟨hComb, hComb.trans hSumEq, fun hDiv => ?_⟩
  exact (hComb.trans hSumEq).trans
    (sum_rankExpertContributionExt_eq_topk_sum E hDiv expertFn s t (fun h' => E.payloadH s t h') h)

private theorem withPayloadH_tokenToRank_eq (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
    (s : Fin E.numRanks) (t : Fin E.numTokens) (d : Fin E.numRanks) :
    (E.withPayloadH np).toDispatchParams.tokenToRank s t d = E.toDispatchParams.tokenToRank s t d := by
  unfold VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.tokenToRank
  congr 1; funext j
  dsimp only [ExtendedDispatchParams.toDispatchParams, ExtendedDispatchParams.withPayloadH,
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.ownsExpert,
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.numLocalExperts]
  cases E.topkIdx s t j <;> rfl

private theorem withPayloadH_routing_eq (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ) :
    (E.withPayloadH np).toDispatchParams.routing = E.toDispatchParams.routing := by
  unfold VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.routing
  dsimp only [ExtendedDispatchParams.toDispatchParams, ExtendedDispatchParams.withPayloadH]
  congr 1
  · funext s t; ext d
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    exact iff_of_eq (congrArg (· = Bool.true) (withPayloadH_tokenToRank_eq E np s t d))
  · funext s t d
    refine Finset.sum_congr rfl fun j _ => ?_
    dsimp only [ExtendedDispatchParams.toDispatchParams, ExtendedDispatchParams.withPayloadH,
      VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.ownsExpert,
      VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.numLocalExperts]
    cases E.topkIdx s t j <;> rfl

private theorem withPayloadH_endOffset_eq (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ) (s d : Fin E.numRanks) :
    (E.withPayloadH np).toDispatchParams.endOffset s d = E.toDispatchParams.endOffset s d := by
  unfold VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.endOffset
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.startOffset
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.routeLen
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.routeTokens
  dsimp only [ExtendedDispatchParams.toDispatchParams, ExtendedDispatchParams.withPayloadH]
  congr 1
  · refine Finset.sum_congr rfl fun s' _ => ?_
    congr 1; apply List.filter_congr; intro t _; exact withPayloadH_tokenToRank_eq E np s' t d
  · congr 1; apply List.filter_congr; intro t _; exact withPayloadH_tokenToRank_eq E np s t d

private theorem withPayloadH_rankOffset_eq (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ) (s d : Fin E.numRanks) :
    (E.withPayloadH np).rankOffset s d = E.rankOffset s d := by
  unfold ExtendedDispatchParams.rankOffset
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.startOffset
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.routeLen
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.routeTokens
  dsimp only [ExtendedDispatchParams.toDispatchParams, ExtendedDispatchParams.withPayloadH]
  refine Finset.sum_congr rfl fun s' _ => ?_
  congr 1; apply List.filter_congr; intro t _; exact withPayloadH_tokenToRank_eq E np s' t d

private theorem withPayloadH_chRouteTokens_eq (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
    (ch : Fin E.numChannels) (s d : Fin E.numRanks) :
    (E.withPayloadH np).chRouteTokens ch s d = E.chRouteTokens ch s d := by
  unfold ExtendedDispatchParams.chRouteTokens
  apply List.filter_congr; intro t _; exact withPayloadH_tokenToRank_eq E np s t d

private theorem withPayloadH_chRouteLen_eq (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
    (ch : Fin E.numChannels) (s d : Fin E.numRanks) :
    (E.withPayloadH np).chRouteLen ch s d = E.chRouteLen ch s d :=
  congrArg List.length (withPayloadH_chRouteTokens_eq E np ch s d)

private theorem withPayloadH_chStartOffset_eq (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
    (ch : Fin E.numChannels) (s d : Fin E.numRanks) :
    (E.withPayloadH np).chStartOffset ch s d = E.chStartOffset ch s d := by
  unfold ExtendedDispatchParams.chStartOffset
  refine Finset.sum_congr rfl fun c' _ => withPayloadH_chRouteLen_eq E np c' s d

private theorem withPayloadH_chEndOffset_eq (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
    (ch : Fin E.numChannels) (s d : Fin E.numRanks) :
    (E.withPayloadH np).chEndOffset ch s d = E.chEndOffset ch s d := by
  unfold ExtendedDispatchParams.chEndOffset
  rw [withPayloadH_chStartOffset_eq, withPayloadH_chRouteLen_eq]

private theorem withPayloadH_chRouteToken_eq (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
    (ch : Fin E.numChannels) (s d : Fin E.numRanks) (k : Nat)
    (hk : k < (E.withPayloadH np).chRouteLen ch s d) :
    (E.withPayloadH np).chRouteToken ch s d k hk =
      E.chRouteToken ch s d k (withPayloadH_chRouteLen_eq E np ch s d ▸ hk) := by
  unfold ExtendedDispatchParams.chRouteToken
  have hEq := withPayloadH_chRouteTokens_eq E np ch s d
  have hgo : ∀ (l₁ l₂ : List (Fin E.numTokens)) (hl : l₁ = l₂) (h1 : k < l₁.length),
      l₁[k]'h1 = l₂[k]'(hl ▸ h1) := by intro l₁ l₂ hl h1; subst hl; rfl
  exact hgo _ _ hEq hk

private theorem withPayloadH_localExpertIdx_eq (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
    (s : Fin E.numRanks) (t : Fin E.numTokens) (d : Fin E.numRanks) (j : Fin E.topK) :
    (E.withPayloadH np).toDispatchParams.localExpertIdx s t d j =
      E.toDispatchParams.localExpertIdx s t d j := by
  unfold VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.localExpertIdx
  dsimp only [ExtendedDispatchParams.toDispatchParams, ExtendedDispatchParams.withPayloadH,
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.ownsExpert,
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.numLocalExperts]
  cases E.topkIdx s t j <;> rfl

private theorem withPayloadH_localExpertWeight_eq (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
    (s : Fin E.numRanks) (t : Fin E.numTokens) (d : Fin E.numRanks) (j : Fin E.topK) :
    (E.withPayloadH np).toDispatchParams.localExpertWeight s t d j =
      E.toDispatchParams.localExpertWeight s t d j := by
  unfold VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.localExpertWeight
  dsimp only [ExtendedDispatchParams.toDispatchParams, ExtendedDispatchParams.withPayloadH,
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.ownsExpert,
    VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.numLocalExperts]
  cases E.topkIdx s t j <;> rfl

/-- UNSIGNED (`#2600` Gap 5 + §5 items 1, 2, 3, 6, 8). **Headline 2-Iteration Unified-Map + K24
Option (a) `ctrlNat` Cached Chain Completion Theorem:**
from `σ₀` with `K24BarrierCounting E.numRanks σ₀` and `K24BarrierHeadroom E.numRanks (k + 3) σ₀`,
constructs complete, race-free, fault-free concurrent runs across:
- Iteration 1: `K22 → memRoutedExtK23 → rowMajorSHDispatch → expert → inPlaceExtK27 (+1) → generalCombineS4`,
- Transition: `resetK28GeneralSharedMem` + ANY K24 option (a) post-state `m24_G` satisfying
  `K24WrapPostContract E.numChannels E.numRanks (transportStateUnderMap (deepepUnifiedAddrMapInv ...) (resetK28GeneralSharedMem f28.mem)) m24_G`
  (carrying `ctrlNat` + `K24ExtraClearedIntZero` + `barrier_signal` `+1`),
- Iteration 2: `k24CtrlToExtState m24_G → rowMajorSHCachedDispatch → expert → inPlaceExtK27 (+1) → generalCombineS4`,
proving exact `moeCombine` / `topkExpertEvalExt` on the fresh payload AND carried `K24BarrierHeadroom E.numRanks k f28_2.mem`! -/
theorem deepep_unified_twoIter_k24_ctrlNat_chain_completes
    (E : ExtendedDispatchParams)
    (newPayload : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
    (k28Cap k28Chunk numRedWarps : Nat)
    (hChunk : 0 < k28Chunk) (hRedWarps : 0 < numRedWarps)
    (hCap : k28Chunk + (numRedWarps - 1) ≤ k28Cap)
    (hSentinel : E.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel)
    (expertFn : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ))
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (hDL85 : DL85CompilerBarrier cfg)
    (clearCfg : K22ClearCfg) (hClear : DL85ClearOrdering clearCfg)
    {k : Nat} (σ₀ : DistState) (hNR : σ₀.numRanks = E.numRanks)
    (hCnt : K24BarrierCounting E.numRanks σ₀)
    (hHead : K24BarrierHeadroom E.numRanks (k + 3) σ₀)
    (hStart0 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps (by omega) hSentinel) σ₀) :
    let E' := E.withPayloadH newPayload
    let φInv := deepepUnifiedAddrMapInv E.numRanks E.numChannels
    ∃ (sched22 : Schedule) (f22 : Config K22PC)
      (sched23 : Schedule) (f23 : Config MemK23PC)
      (sched25 : Schedule) (f25 : Config (MemExtPC E.numTokens))
      (sched27 : Schedule) (f27 : Config InPlaceK27PC)
      (sched28 : Schedule) (f28 : Config GenCombinePC),
      let G1 := genCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
        k28Cap k28Chunk numRedWarps hChunk hRedWarps (by omega) hSentinel
      Run (k22MultiRankLaunch E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
          hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg)
        ((k22MultiRankLaunch E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
          hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg).initial σ₀) sched22 f22 ∧
      Dist.Complete f22 ∧
      Run (memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens)
        ((memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens).initial f22.mem) sched23 f23 ∧
      Dist.Complete f23 ∧
      Run (rowMajorSHDispatchLaunch E repairedExtVariant)
        ((rowMajorSHDispatchLaunch E repairedExtVariant).initial f23.mem) sched25 f25 ∧
      Dist.Complete f25 ∧
      Run (inPlaceExtK27Launch E.numRanks E.numChannels E.numTokens)
        ((inPlaceExtK27Launch E.numRanks E.numChannels E.numTokens).initial
          (applyLocalExpertsExt E expertFn f25.mem)) sched27 f27 ∧
      Dist.Complete f27 ∧
      Run (generalCombineS4Launch G1) ((generalCombineS4Launch G1).initial f27.mem) sched28 f28 ∧
      Dist.Complete f28 ∧
      K22RowMajorCorePost E.toDispatchParams (transportStateUnderMap φInv f22.mem) ∧
      AfterNotifyExtDispatchWithChPrefixRowMajor E (transportStateUnderMap φInv f23.mem) ∧
      GenAfterNotifyS4RowMajor G1 (transportStateUnderMap φInv f27.mem) ∧
      K24BarrierCounting E.numRanks f28.mem ∧ K24BarrierHeadroom E.numRanks (k + 2) f28.mem ∧
      (∀ (m24_G : DistState),
        K24WrapPostContract E.numChannels E.numRanks
          (transportStateUnderMap φInv (resetK28GeneralSharedMem f28.mem)) m24_G →
        let σ26 := k24CtrlToExtState E.numRanks E.numChannels m24_G
        ∃ (sched26 : Schedule) (f26 : Config (MemExtPC E.numTokens))
          (sched27_2 : Schedule) (f27_2 : Config InPlaceK27PC)
          (sched28_2 : Schedule) (f28_2 : Config GenCombinePC),
          let G2 := genCombineParamsOfDispatch E' (routingOfK22State E.toDispatchParams f22.mem)
            k28Cap k28Chunk numRedWarps hChunk hRedWarps (by omega) hSentinel
          Run (rowMajorSHCachedDispatchLaunch E' repairedExtVariant)
            ((rowMajorSHCachedDispatchLaunch E' repairedExtVariant).initial σ26) sched26 f26 ∧
          Dist.Complete f26 ∧ ¬ DataRace (rowMajorSHCachedDispatchLaunch E' repairedExtVariant) f26.history ∧
          Run (inPlaceExtK27Launch E.numRanks E.numChannels E.numTokens)
            ((inPlaceExtK27Launch E.numRanks E.numChannels E.numTokens).initial
              (applyLocalExpertsExt E' expertFn f26.mem)) sched27_2 f27_2 ∧
          Dist.Complete f27_2 ∧ ¬ DataRace (inPlaceExtK27Launch E.numRanks E.numChannels E.numTokens) f27_2.history ∧
          Run (generalCombineS4Launch G2) ((generalCombineS4Launch G2).initial f27_2.mem) sched28_2 f28_2 ∧
          Dist.Complete f28_2 ∧ ¬ DataRace (generalCombineS4Launch G2) f28_2.history ∧
          K24BarrierCounting E.numRanks f28_2.mem ∧ K24BarrierHeadroom E.numRanks k f28_2.mem ∧
          (E.numRanks ∣ E.numExperts →
            ∀ (s : Fin E.numRanks) (t : Fin E.numTokens) (h : Fin E.hidden),
              combineOfGenS4State G2 f28_2.mem s (t, h) =
                topkExpertEvalExt E' expertFn s t (fun h' => newPayload s t h') h)) := by
  intro E' φInv
  have hChunkLeCap : k28Chunk ≤ k28Cap := by omega
  have hK22_all := k22MultiRank_correct E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear σ₀
  obtain ⟨sched22, f22, run22, comp22, _⟩ := hK22_all.2.2.2.2.1
  have hPost22 := hK22_all.2.2.2.2.2.2 sched22 f22 run22 comp22
  have hReq := hPost22.2.2.2.2.1
  obtain ⟨sched23, f23, run23, comp23, _⟩ := memRoutedExtK23_completes E.numRanks E.numChannels E.numTokens f22.mem
  have hAfter23 := memRoutedExtK23_discharges_of_k22MultiRankPost E threads expertsPerSM ranksPerSM
    hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe σ₀ hNR hPost22 run23 comp23
  obtain ⟨sched25, f25, run25, comp25, _⟩ := rowMajorSHDispatch_completes E f23.mem hAfter23
  have hPost25 := (rowMajorSHDispatch_implementsAll E f23.mem hAfter23).2 sched25 f25 run25 comp25
  have hBS_exp : ∀ r t, r < E.numRanks → t < E.numRanks →
      (applyLocalExpertsExt E expertFn f25.mem).cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ =
      σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ := by
    intro r t hr ht
    rw [applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp),
        hPost25.2.2.2.2.2.2.2.2.2.2.2 r t hr ht,
        memRoutedExtK23_preserves_barrier_signal E.numRanks E.numChannels E.numTokens f22.mem run23 comp23 r t,
        k22MultiRank_preserves_barrier_signal E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
          hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear σ₀ run22 comp22 r t]
  have hCnt_exp : K24BarrierCounting E.numRanks (applyLocalExpertsExt E expertFn f25.mem) :=
    fun r t hr ht => by rw [hBS_exp r t hr ht]; exact hCnt r t hr ht
  have hHead_exp : K24BarrierHeadroom E.numRanks (k + 3) (applyLocalExpertsExt E expertFn f25.mem) :=
    fun r t n hr ht hc => hHead r t n hr ht (by rwa [hBS_exp r t hr ht] at hc)
  obtain ⟨sched27, f27, run27, comp27, _⟩ :=
    inPlaceExtK27_completes E.numRanks E.numChannels E.numTokens (applyLocalExpertsExt E expertFn f25.mem) hCnt_exp
  -- Discharge K28 preconditions for Iteration 1
  have hStart22 := k22MultiRank_preserves_genStart E.toDispatchParams threads expertsPerSM ranksPerSM
    hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear _ σ₀ hStart0 run22 comp22
  have hPost23 := (memRoutedExtK23_implementsAll E.numRanks E.numChannels E.numTokens f22.mem).2 sched23 f23 run23 comp23
  have hStart23 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) f23.mem :=
    ⟨fun c s d => (hPost23.2.2.2.2 _ (by simp [IsMemK23WrittenRegion, IsExtCtrlRegion, extSharedTail])).trans (hStart22.sharedTail c s d),
     fun c s d w => (hPost23.2.2.2.2 _ (by simp [IsMemK23WrittenRegion, IsExtCtrlRegion, extWarpHead])).trans (hStart22.warpHead c s d w),
     fun c s w => (hPost23.2.2.2.2 _ (by simp [IsMemK23WrittenRegion, IsExtCtrlRegion, extWarpRetired])).trans (hStart22.warpRetired c s w)⟩
  have hStart25 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) f25.mem :=
    ⟨fun c s d => (hPost25.2.2.2.2.2.2.2.2.2.2.1 _ (fun r h => by simp [extSharedTail] at h)).trans (hStart23.sharedTail c s d),
     fun c s d w => (hPost25.2.2.2.2.2.2.2.2.2.2.1 _ (fun r h => by simp [extWarpHead] at h)).trans (hStart23.warpHead c s d w),
     fun c s w => (hPost25.2.2.2.2.2.2.2.2.2.2.1 _ (fun r h => by simp [extWarpRetired] at h)).trans (hStart23.warpRetired c s w)⟩
  let back1 : Fin E.numRanks → RankTensor E.numRanks (Fin E.numTokens × Fin E.hidden) :=
    fun s' d i => rankExpertContributionExt E expertFn s' i.1 d (fun h' => E.payloadH s' i.1 h') i.2
  have hRL_exp1 := applyLocalExpertsExt_discharges_genRowLayoutS4 E expertFn k28Cap k28Chunk numRedWarps
    hChunk hRedWarps hChunkLeCap hSentinel f25.mem
    (fun d row s t h hRow => evalLocalExpertsExt_eq_of_rowMajorSHK25 E expertFn f23.mem hPost25 d row s t hRow h)
  have hStart_exp1 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) (applyLocalExpertsExt E expertFn f25.mem) :=
    ⟨fun c s d => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [extSharedTail])).trans (hStart25.sharedTail c s d),
     fun c s d w => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [extWarpHead])).trans (hStart25.warpHead c s d w),
     fun c s w => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [extWarpRetired])).trans (hStart25.warpRetired c s w)⟩
  have hSH_exp1 : ∀ (s d : Fin E.numRanks) (t : Fin E.numTokens),
      (applyLocalExpertsExt E expertFn f25.mem).cell (extSendHeadAddr E.numRanks s.val t.val d.val) =
        .of .int (E.sendHeadVal (E.tokenChannel t) s t d) :=
    fun s d t => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [extSendHeadAddr])).trans
      (hPost25.2.2.2.2.2.2.1 s d t)
  obtain ⟨hAN27_1, hRL27_1, hST27_1, _, _⟩ :=
    inPlaceExtK27_discharges_generalCombine E k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel
      back1 (applyLocalExpertsExt E expertFn f25.mem) hCnt_exp hHead_exp hSH_exp1 hRL_exp1 hStart_exp1 run27 comp27
  let G1 := genCombineParamsOfDispatch E E.toDispatchParams.routing
    k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel
  obtain ⟨sched28, f28, run28, comp28, _⟩ :=
    generalCombineS4_completes G1 back1 f27.mem hCap hAN27_1 hRL27_1 hST27_1
  have hChain1 := deepep_unified_fresh_chain_repaired E k28Cap k28Chunk numRedWarps hChunk hRedWarps
    hChunkLeCap hSentinel expertFn threads expertsPerSM ranksPerSM hThreads hExpertsPerSM hExpertsPerSMLe
    hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear σ₀ hNR hCnt hHead hStart0
    run22 comp22 run23 comp23 run25 comp25 run27 comp27 (by rw [hReq]; exact run28) comp28
  refine ⟨sched22, f22, sched23, f23, sched25, f25, sched27, f27, sched28, f28,
    run22, comp22, run23, comp23, run25, comp25, run27, comp27, by rw [hReq]; exact run28, comp28,
    hChain1.2.1, hChain1.2.2.1, hChain1.2.2.2.1, hChain1.2.2.2.2.1, hChain1.2.2.2.2.2.1, ?_⟩
  -- Iteration 2 from ANY K24 option (a) `K24WrapPostContract` state `m24_G`!
  intro m24_G hK24
  let σ_pre_G := transportStateUnderMap φInv (resetK28GeneralSharedMem f28.mem)
  have hResetNeGlobal : ∀ p : Addr, (∃ r, p.space = .global r) → (resetK28GeneralSharedMem f28.mem).cell p = f28.mem.cell p := by
    intro p ⟨r, hr⟩
    simp [resetK28GeneralSharedMem, hr]
  have hMetaG' : CachedExtMetadataG E' σ_pre_G := by
    have hM := hChain1.2.2.2.2.2.2.1
    refine ⟨fun s d => by
        rw [show E'.toDispatchParams.endOffset s d = E.toDispatchParams.endOffset s d from
          withPayloadH_endOffset_eq E newPayload s d]
        have h := hM.rankPrefix s d
        simpa [σ_pre_G, φInv, E', transportStateUnderMap, deepepUnifiedAddrMap,
          deepepUnifiedAddrMapInv, rankPrefixAddr, resetK28GeneralSharedMem] using h,
      fun ch s d k0 hk0 j => by
        have hk0' : k0 < E.chRouteLen ch s d := withPayloadH_chRouteLen_eq E newPayload ch s d ▸ hk0
        rw [show E'.rankOffset s d = E.rankOffset s d from withPayloadH_rankOffset_eq E newPayload s d,
            show E'.chStartOffset ch s d = E.chStartOffset ch s d from withPayloadH_chStartOffset_eq E newPayload ch s d,
            show E'.chRouteToken ch s d k0 hk0 = E.chRouteToken ch s d k0 hk0' from withPayloadH_chRouteToken_eq E newPayload ch s d k0 hk0,
            show E'.toDispatchParams.localExpertIdx s _ d j = E.toDispatchParams.localExpertIdx s _ d j from withPayloadH_localExpertIdx_eq E newPayload s _ d j]
        have h := hM.cachedRecvTopkIdx ch s d k0 hk0' j
        simpa [σ_pre_G, φInv, transportStateUnderMap, deepepUnifiedAddrMapInv,
          recvTopkIdxAddr, resetK28GeneralSharedMem] using h,
      fun ch s d k0 hk0 j => by
        have hk0' : k0 < E.chRouteLen ch s d := withPayloadH_chRouteLen_eq E newPayload ch s d ▸ hk0
        rw [show E'.rankOffset s d = E.rankOffset s d from withPayloadH_rankOffset_eq E newPayload s d,
            show E'.chStartOffset ch s d = E.chStartOffset ch s d from withPayloadH_chStartOffset_eq E newPayload ch s d,
            show E'.chRouteToken ch s d k0 hk0 = E.chRouteToken ch s d k0 hk0' from withPayloadH_chRouteToken_eq E newPayload ch s d k0 hk0,
            show E'.toDispatchParams.localExpertWeight s _ d j = E.toDispatchParams.localExpertWeight s _ d j from withPayloadH_localExpertWeight_eq E newPayload s _ d j]
        have h := hM.cachedRecvTopkWeight ch s d k0 hk0' j
        simpa [σ_pre_G, φInv, transportStateUnderMap, deepepUnifiedAddrMapInv,
          recvTopkWeightAddr, resetK28GeneralSharedMem] using h,
      fun ch s d => by
        rw [show E'.chEndOffset ch s d = E.chEndOffset ch s d from withPayloadH_chEndOffset_eq E newPayload ch s d]
        have h := hM.chPrefix ch s d
        simpa [σ_pre_G, φInv, E', transportStateUnderMap, deepepUnifiedAddrMap,
          deepepUnifiedAddrMapInv, chPrefixAddr, resetK28GeneralSharedMem] using h,
      fun s t d => by
        rw [show E'.toDispatchParams.tokenToRank s t d = E.toDispatchParams.tokenToRank s t d from withPayloadH_tokenToRank_eq E newPayload s t d]
        have h := hM.isTokenInRank s t d
        simpa [σ_pre_G, φInv, E', transportStateUnderMap, deepepUnifiedAddrMap,
          deepepUnifiedAddrMapInv, isTokenInRankAddr, resetK28GeneralSharedMem] using h⟩
  have hCntPre : K24BarrierCounting E'.numRanks σ_pre_G := fun r t hr ht => by
    simpa [σ_pre_G, transportStateUnderMap, deepepUnifiedAddrMapInv, resetK28GeneralSharedMem]
      using hChain1.2.2.2.2.1 r t hr ht
  have hHeadPre : K24BarrierHeadroom E'.numRanks (k + 2) σ_pre_G := fun r t n hr ht hc =>
    hChain1.2.2.2.2.2.1 r t n hr ht
      (by simpa [σ_pre_G, transportStateUnderMap, deepepUnifiedAddrMapInv, resetK28GeneralSharedMem] using hc)
  obtain ⟨hImpl26, hComp26, hCnt26, hHead26⟩ :=
    k24WrapPost_runs_rowMajorSHCachedDispatch E' hMetaG' hK24 hCntPre hHeadPre
  obtain ⟨sched26, f26, run26, comp26, drf26⟩ := hComp26
  have hPost26 := hImpl26.2 sched26 f26 run26 comp26
  have hBS_exp2 : ∀ r t, r < E'.numRanks → t < E'.numRanks →
      (applyLocalExpertsExt E' expertFn f26.mem).cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ =
      (k24CtrlToExtState E.numRanks E.numChannels m24_G).cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ := by
    intro r t hr ht
    rw [applyLocalExpertsExt_cell_ne_x E' expertFn f26.mem _ (by simp)]
    exact hPost26.2.2.2.2.2.2.2.2.2.2.2 r t hr ht
  have hCnt_exp2 : K24BarrierCounting E'.numRanks (applyLocalExpertsExt E' expertFn f26.mem) :=
    fun r t hr ht => by rw [hBS_exp2 r t hr ht]; exact hCnt26 r t hr ht
  have hHead_exp2 : K24BarrierHeadroom E'.numRanks (k + 1) (applyLocalExpertsExt E' expertFn f26.mem) :=
    fun r t n hr ht hc => hHead26 r t n hr ht (by rwa [hBS_exp2 r t hr ht] at hc)
  obtain ⟨sched27_2, f27_2, run27_2, comp27_2, drf27_2⟩ :=
    inPlaceExtK27_completes E.numRanks E.numChannels E.numTokens (applyLocalExpertsExt E' expertFn f26.mem) hCnt_exp2
  let back2 : Fin E'.numRanks → RankTensor E'.numRanks (Fin E'.numTokens × Fin E'.hidden) :=
    fun s' d i => rankExpertContributionExt E' expertFn s' i.1 d (fun h' => newPayload s' i.1 h') i.2
  have hRL_exp2 := applyLocalExpertsExt_discharges_genRowLayoutS4 E' expertFn k28Cap k28Chunk numRedWarps
    hChunk hRedWarps hChunkLeCap hSentinel f26.mem
    (fun d row s t h hRow => evalLocalExpertsExt_eq_of_rowMajorSHK25 E' expertFn _ hPost26 d row s t hRow h)
  have hStart26 : GenStartS4 (genCombineParamsOfDispatch E' E'.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) (k24CtrlToExtState E.numRanks E.numChannels m24_G) := by
    refine ⟨fun c s d => ?_, fun c s d w => ?_, fun c s w => ?_⟩
    · have hP := hK24.preserveMeta (extSharedTail c.val s.val d.val) (by simp [extSharedTail])
      simpa [k24CtrlToExtState, deepepUnifiedAddrMap, isCtrlRegionName, extSharedTail,
        σ_pre_G, transportStateUnderMap, deepepUnifiedAddrMapInv, resetK28GeneralSharedMem] using hP
    · have hP := hK24.preserveMeta (extWarpHead c.val s.val w.val d.val) (by simp [extWarpHead])
      simpa [k24CtrlToExtState, deepepUnifiedAddrMap, isCtrlRegionName, extWarpHead,
        σ_pre_G, transportStateUnderMap, deepepUnifiedAddrMapInv, resetK28GeneralSharedMem] using hP
    · have hP := hK24.preserveMeta (extWarpRetired c.val s.val w.val) (by simp [extWarpRetired])
      simpa [k24CtrlToExtState, deepepUnifiedAddrMap, isCtrlRegionName, extWarpRetired,
        σ_pre_G, transportStateUnderMap, deepepUnifiedAddrMapInv, resetK28GeneralSharedMem] using hP
  have hStart_exp2 : GenStartS4 (genCombineParamsOfDispatch E' E'.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) (applyLocalExpertsExt E' expertFn f26.mem) :=
    ⟨fun c s d => (applyLocalExpertsExt_cell_ne_x E' expertFn f26.mem _ (by simp [extSharedTail])).trans
        ((hPost26.2.2.2.2.2.2.2.2.2.2.1 _ (fun r h => by simp [extSharedTail] at h)).trans (hStart26.sharedTail c s d)),
     fun c s d w => (applyLocalExpertsExt_cell_ne_x E' expertFn f26.mem _ (by simp [extWarpHead])).trans
        ((hPost26.2.2.2.2.2.2.2.2.2.2.1 _ (fun r h => by simp [extWarpHead] at h)).trans (hStart26.warpHead c s d w)),
     fun c s w => (applyLocalExpertsExt_cell_ne_x E' expertFn f26.mem _ (by simp [extWarpRetired])).trans
        ((hPost26.2.2.2.2.2.2.2.2.2.2.1 _ (fun r h => by simp [extWarpRetired] at h)).trans (hStart26.warpRetired c s w))⟩
  have hSH_exp2 : ∀ (s d : Fin E'.numRanks) (t : Fin E'.numTokens),
      (applyLocalExpertsExt E' expertFn f26.mem).cell (extSendHeadAddr E'.numRanks s.val t.val d.val) =
        .of .int (E'.sendHeadVal (E'.tokenChannel t) s t d) :=
    fun s d t => (applyLocalExpertsExt_cell_ne_x E' expertFn f26.mem _ (by simp [extSendHeadAddr])).trans
      (hPost26.2.2.2.2.2.2.1 s d t)
  obtain ⟨hAN27_2, hRL27_2, hST27_2, hCnt27_2, hHead27_2⟩ :=
    inPlaceExtK27_discharges_generalCombine E' k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel
      back2 (applyLocalExpertsExt E' expertFn f26.mem) hCnt_exp2 hHead_exp2 hSH_exp2 hRL_exp2 hStart_exp2 run27_2 comp27_2
  let G2 := genCombineParamsOfDispatch E' E'.toDispatchParams.routing
    k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel
  obtain ⟨sched28_2, f28_2, run28_2, comp28_2, drf28_2⟩ :=
    generalCombineS4_completes G2 back2 f27_2.mem hCap hAN27_2 hRL27_2 hST27_2
  have hPost28_2 := (generalCombineS4_implementsAll G2 back2 f27_2.mem hAN27_2 hRL27_2 hST27_2).2 sched28_2 f28_2 run28_2 comp28_2
  have hBS28_2 : ∀ r t, f28_2.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = f27_2.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ :=
    fun r t => genCombineS4_preserves_cell_outside G2 f27_2.mem run28_2 r ⟨"barrier_signal"⟩ t (by decide) (by decide) (by decide) (by decide)
  have hR2_eq : E'.toDispatchParams.routing = E.toDispatchParams.routing := withPayloadH_routing_eq E newPayload
  refine ⟨sched26, f26, sched27_2, f27_2, sched28_2, f28_2,
    run26, comp26, drf26, run27_2, comp27_2, drf27_2,
    by rw [hReq]; simpa [G2, hR2_eq] using run28_2, comp28_2,
    by rw [hReq]; simpa [G2, hR2_eq] using drf28_2,
    fun r t hr ht => by rw [hBS28_2 r t]; exact hCnt27_2 r t hr ht,
    fun r t n hr ht hc => hHead27_2 r t n hr ht (by rwa [hBS28_2 r t] at hc), ?_⟩
  intro hDiv s t h
  rw [hReq]
  have hComb := hPost28_2.1 (fun s' t' => ReduceOrder.ofList (E'.toDispatchParams.routing.dest s' t').toList)
    (fun s' t' => ReduceOrder.ofList_finset_coversOn _) s t h
  have hSumEq := ReduceOrder.eval_eq_sum_of_coversOn
    (fun d => rankExpertContributionExt E' expertFn s t d (fun h' => newPayload s t h') h)
    (ReduceOrder.ofList_finset_coversOn (E'.toDispatchParams.routing.dest s t))
  have hGoal : combineOfGenS4State G2 f28_2.mem s (t, h) =
      topkExpertEvalExt E' expertFn s t (fun h' => newPayload s t h') h :=
    (hComb.trans hSumEq).trans
      (sum_rankExpertContributionExt_eq_topk_sum E' hDiv expertFn s t (fun h' => newPayload s t h') h)
  simpa [G2, hR2_eq] using hGoal

/-! ## Section 3: Zero-Binder Concrete Witnesses (`N = 2` & `N = 3`) & Negative-Control Witnesses -/

/-- Canonical reference K24 option (a) post-state transition on G-layout memory: zeroes all
channel control words (`0 ≤ c < C`, `r, s < N`) to `.of .int 0` (matching `#2834`'s `ctrlNat`
and `K24ExtraClearedIntZero`), increments `barrier_signal[r, t]` by `+1`, and preserves all
other cells verbatim! -/
private def mkRefK24OptionAPostG (C N : Nat) (σ_G : DistState) : DistState where
  numRanks := N
  cell p :=
    match p.space with
    | .global r =>
      if r < N ∧ isCtrlRegionName p.region.name ∧ p.offset < C * N then
        .of .int 0
      else if r < N ∧ p.region.name = "barrier_signal" ∧ p.offset < N then
        match σ_G.cell p with
        | ⟨.nat, n⟩ => .of .nat (n + 1)
        | c => c
      else σ_G.cell p
    | _ => σ_G.cell p
  context := σ_G.context

private theorem mkRefK24OptionAPostG_satisfies (C N : Nat) (hC : 0 < C) (σ_G : DistState) :
    K24WrapPostContract C N σ_G (mkRefK24OptionAPostG C N σ_G) := by
  have hC0 : ∀ (s d : Fin N) (slot : Fin 4),
      (k24CtrlNat N (mkRefK24OptionAPostG C N σ_G)).cell (ctrlAddr s.val d.val slot) = .of .nat 0 := by
    intro s d slot
    have hIs : IsChannelCtrlAddr N (ctrlAddr s.val d.val slot) := ⟨s, d, slot, rfl⟩
    have hslt : s.val < C * N := Nat.lt_of_lt_of_le s.isLt (Nat.le_mul_of_pos_left N hC)
    rw [k24CtrlNat]; dsimp only; rw [if_pos hIs]
    fin_cases slot <;>
      simp [mkRefK24OptionAPostG, ctrlAddr, startOff, endOff, headAddr, tailAddr,
        isCtrlRegionName, d.isLt, hslt, k24NatOfIntCell, MemCell.of]
  refine ⟨⟨rfl,
    fun s d =>
      ⟨by simpa [ctrlAddr] using hC0 s d ⟨0, by decide⟩,
       by simpa [ctrlAddr] using hC0 s d ⟨1, by decide⟩,
       by simpa [ctrlAddr] using hC0 s d ⟨2, by decide⟩,
       by simpa [ctrlAddr] using hC0 s d ⟨3, by decide⟩⟩,
    fun s d => by
      have hNot : ¬ IsChannelCtrlAddr N (TileScaleDeepEPV1.NotifyRepairContract.rankPrefixAddr s.val d.val) := by
        rintro ⟨s', d', sl, h⟩
        fin_cases sl <;> simp [ctrlAddr, startOff, endOff, headAddr, tailAddr, TileScaleDeepEPV1.NotifyRepairContract.rankPrefixAddr] at h
      rw [k24CtrlNat]; dsimp only; rw [if_neg hNot]
      simp [mkRefK24OptionAPostG, TileScaleDeepEPV1.NotifyRepairContract.rankPrefixAddr, isCtrlRegionName],
    fun d row j => by
      have hNot : ¬ IsChannelCtrlAddr N (TileScaleDeepEPV1.NotifyRepairContract.recvTopkIdxAddr d.val row j) := by
        rintro ⟨s', d', sl, h⟩
        fin_cases sl <;> simp [ctrlAddr, startOff, endOff, headAddr, tailAddr, TileScaleDeepEPV1.NotifyRepairContract.recvTopkIdxAddr] at h
      rw [k24CtrlNat]; dsimp only; rw [if_neg hNot]
      simp [mkRefK24OptionAPostG, TileScaleDeepEPV1.NotifyRepairContract.recvTopkIdxAddr, isCtrlRegionName],
    fun d row j => by
      have hNot : ¬ IsChannelCtrlAddr N (TileScaleDeepEPV1.NotifyRepairContract.recvTopkWeightAddr d.val row j) := by
        rintro ⟨s', d', sl, h⟩
        fin_cases sl <;> simp [ctrlAddr, startOff, endOff, headAddr, tailAddr, TileScaleDeepEPV1.NotifyRepairContract.recvTopkWeightAddr] at h
      rw [k24CtrlNat]; dsimp only; rw [if_neg hNot]
      simp [mkRefK24OptionAPostG, TileScaleDeepEPV1.NotifyRepairContract.recvTopkWeightAddr, isCtrlRegionName]⟩,
    fun r c s hr _ hc hs slot => by
      have hOff : c * N + s < C * N := by nlinarith
      fin_cases slot <;>
        simp [mkRefK24OptionAPostG, k24CtrlSlotRegion, isCtrlRegionName, hr, hOff],
    fun r t n hr ht hn => by
      simp [mkRefK24OptionAPostG, isCtrlRegionName, hr, ht, hn, MemCell.of],
    fun p hp => by
      cases p with | mk sp reg off =>
        cases sp with
        | shared _ | fragment _ | «local» _ _ | barrier _ | tmem _ => rfl
        | global r =>
          dsimp only at hp
          rcases hp with h | h | h | h | h | h | h | h <;>
            simp [mkRefK24OptionAPostG, isCtrlRegionName, h]⟩

/-- Helper numeric proofs hoisted above concrete witnesses (avoiding repeated unary `decide`). -/
private theorem u_h256 : 0 < 256 := by decide
private theorem u_h4 : 0 < 4 := by decide
private theorem u_h4le : 4 ≤ 256 := by decide
private theorem u_h8 : 0 < 8 := by decide
private theorem u_h8le : 8 ≤ 256 := by decide
private theorem u_h2 : 0 < 2 := by decide
private theorem u_hCap : 2 + (2 - 1) ≤ 3 := by decide
private theorem u_hSent6 : 6 ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel := by
  norm_num [VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel]
private theorem u_hSent4 : 4 ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel := by
  norm_num [VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel]
private theorem u_hBSBound : 0 + (1 + 3) < 2 ^ 32 := by norm_num

private theorem mkGarbageSendHeadState_barrier_counting (N : Nat) :
    K24BarrierCounting N (mkGarbageSendHeadState N) :=
  fun r t _ _ => ⟨0, by simp [mkGarbageSendHeadState, mkNotifyState]⟩

private theorem mkGarbageSendHeadState_barrier_headroom (N : Nat) :
    K24BarrierHeadroom N (1 + 3) (mkGarbageSendHeadState N) := by
  intro r t n _ _ hc
  simp only [mkGarbageSendHeadState, mkNotifyState] at hc
  have hn : 0 = n := Option.some.inj (by simpa [MemCell.readAs, MemCell.of] using congrArg (fun c => c.readAs .nat) hc)
  subst hn; exact u_hBSBound

/-- UNSIGNED. **Zero-binder concrete witness 1 (`N = 2` Unified-Map 2-Iteration Chain with K24
Option (a) `ctrlNat` + In-Place Multi-CTA K27 + `barrier_signal` Carry-Over `0 → 1 → 2 → 3`):**
instantiates `deepep_unified_twoIter_k24_ctrlNat_chain_completes` at `N = 2, C = 2, T = 6, hidden = 2`! -/
theorem deepep_unified_twoRank_k24_ctrlNat_concrete_witness :
    let E := concreteExtWitnessParams
    let E' := E.withPayloadH witnessCachedPayload2H
    let φInv := deepepUnifiedAddrMapInv 2 2
    ∃ (sched22 : Schedule) (f22 : Config K22PC)
      (sched23 : Schedule) (f23 : Config MemK23PC)
      (sched25 : Schedule) (f25 : Config (MemExtPC 6))
      (sched27 : Schedule) (f27 : Config InPlaceK27PC)
      (sched28 : Schedule) (f28 : Config GenCombinePC)
      (sched26 : Schedule) (f26 : Config (MemExtPC 6))
      (sched27_2 : Schedule) (f27_2 : Config InPlaceK27PC)
      (sched28_2 : Schedule) (f28_2 : Config GenCombinePC),
      let m24_G := mkRefK24OptionAPostG 2 2 (transportStateUnderMap φInv (resetK28GeneralSharedMem f28.mem))
      let σ26 := k24CtrlToExtState 2 2 m24_G
      let G1 := genCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
        3 2 2 u_h2 u_h2 (by decide) u_hSent6
      let G2 := genCombineParamsOfDispatch E' (routingOfK22State E.toDispatchParams f22.mem)
        3 2 2 u_h2 u_h2 (by decide) u_hSent6
      Run (k22MultiRankLaunch E.toDispatchParams 256 4 8 u_h256 u_h4 u_h4le u_h8 u_h8le {})
        ((k22MultiRankLaunch E.toDispatchParams 256 4 8 u_h256 u_h4 u_h4le u_h8 u_h8le {}).initial
          (mkGarbageSendHeadState 2)) sched22 f22 ∧ Dist.Complete f22 ∧
      Run (memRoutedExtK23Launch 2 2 6) ((memRoutedExtK23Launch 2 2 6).initial f22.mem) sched23 f23 ∧ Dist.Complete f23 ∧
      Run (rowMajorSHDispatchLaunch E repairedExtVariant)
        ((rowMajorSHDispatchLaunch E repairedExtVariant).initial f23.mem) sched25 f25 ∧ Dist.Complete f25 ∧
      Run (inPlaceExtK27Launch 2 2 6)
        ((inPlaceExtK27Launch 2 2 6).initial (applyLocalExpertsExt E (witnessVecExpert2H 4) f25.mem))
        sched27 f27 ∧ Dist.Complete f27 ∧
      Run (generalCombineS4Launch G1) ((generalCombineS4Launch G1).initial f27.mem) sched28 f28 ∧ Dist.Complete f28 ∧
      Run (rowMajorSHCachedDispatchLaunch E' repairedExtVariant)
        ((rowMajorSHCachedDispatchLaunch E' repairedExtVariant).initial σ26) sched26 f26 ∧ Dist.Complete f26 ∧
      Run (inPlaceExtK27Launch 2 2 6)
        ((inPlaceExtK27Launch 2 2 6).initial (applyLocalExpertsExt E' (witnessVecExpert2H 4) f26.mem))
        sched27_2 f27_2 ∧ Dist.Complete f27_2 ∧
      Run (generalCombineS4Launch G2) ((generalCombineS4Launch G2).initial f27_2.mem) sched28_2 f28_2 ∧ Dist.Complete f28_2 ∧
      K22RowMajorCorePost E.toDispatchParams (transportStateUnderMap φInv f22.mem) ∧
      AfterNotifyExtDispatchWithChPrefixRowMajor E (transportStateUnderMap φInv f23.mem) ∧
      GenAfterNotifyS4RowMajor G1 (transportStateUnderMap φInv f27.mem) ∧
      K24BarrierCounting 2 f28_2.mem ∧ K24BarrierHeadroom 2 1 f28_2.mem := by
  intro E E' φInv
  have hStart0 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      3 2 2 u_h2 u_h2 (by decide) u_hSent6) (mkGarbageSendHeadState 2) :=
    ⟨fun _ _ _ => by simp [mkGarbageSendHeadState, mkNotifyState, extSharedTail],
     fun _ _ _ _ => by simp [mkGarbageSendHeadState, mkNotifyState, extWarpHead],
     fun _ _ _ => by simp [mkGarbageSendHeadState, mkNotifyState, extWarpRetired]⟩
  obtain ⟨s22, f22, s23, f23, s25, f25, s27, f27, s28, f28,
    r22, c22, r23, c23, r25, c25, r27, c27, r28, c28,
    hK22RM, hK23RM, hK27RM, _, _, hIter2⟩ :=
    deepep_unified_twoIter_k24_ctrlNat_chain_completes E witnessCachedPayload2H
      3 2 2 u_h2 u_h2 u_hCap u_hSent6 (witnessVecExpert2H 4)
      256 4 8 u_h256 u_h4 u_h4le u_h8 u_h8le
      {} dl85CompilerBarrier_satisfiable {} dl85ClearOrdering_satisfiable
      (k := 1) (mkGarbageSendHeadState 2) rfl
      (mkGarbageSendHeadState_barrier_counting 2)
      (mkGarbageSendHeadState_barrier_headroom 2) hStart0
  obtain ⟨s26, f26, s27_2, f27_2, s28_2, f28_2,
    r26, c26, _, r27_2, c27_2, _, r28_2, c28_2, _, hCnt2, hHead2, _⟩ :=
    hIter2 _ (mkRefK24OptionAPostG_satisfies 2 2 u_h2 _)
  exact ⟨s22, f22, s23, f23, s25, f25, s27, f27, s28, f28, s26, f26, s27_2, f27_2, s28_2, f28_2,
    r22, c22, r23, c23, r25, c25, r27, c27, r28, c28,
    r26, c26, r27_2, c27_2, r28_2, c28_2, hK22RM, hK23RM, hK27RM, hCnt2, hHead2⟩

/-- UNSIGNED. **Zero-binder concrete witness 2 (`N = 3` Unified-Map 6-Stage Fresh Chain with
In-Place Multi-CTA K27 & `barrier_signal` Carry-Over):** -/
theorem deepep_unified_threeRank_concrete_witness :
    let E := threeRankExtWitnessParams
    let φInv := deepepUnifiedAddrMapInv 3 2
    ∃ (sched22 : Schedule) (f22 : Config K22PC)
      (sched23 : Schedule) (f23 : Config MemK23PC)
      (sched25 : Schedule) (f25 : Config (MemExtPC 4))
      (sched27 : Schedule) (f27 : Config InPlaceK27PC)
      (sched28 : Schedule) (f28 : Config GenCombinePC),
      let G := genCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
        3 2 2 u_h2 u_h2 (by decide) u_hSent4
      Run (k22MultiRankLaunch E.toDispatchParams 256 4 8 u_h256 u_h4 u_h4le u_h8 u_h8le {})
        ((k22MultiRankLaunch E.toDispatchParams 256 4 8 u_h256 u_h4 u_h4le u_h8 u_h8le {}).initial
          (mkGarbageSendHeadState 3)) sched22 f22 ∧ Dist.Complete f22 ∧
      Run (memRoutedExtK23Launch 3 2 4) ((memRoutedExtK23Launch 3 2 4).initial f22.mem) sched23 f23 ∧ Dist.Complete f23 ∧
      Run (rowMajorSHDispatchLaunch E repairedExtVariant)
        ((rowMajorSHDispatchLaunch E repairedExtVariant).initial f23.mem) sched25 f25 ∧ Dist.Complete f25 ∧
      Run (inPlaceExtK27Launch 3 2 4)
        ((inPlaceExtK27Launch 3 2 4).initial (applyLocalExpertsExt E (witnessVecExpert2H 6) f25.mem))
        sched27 f27 ∧ Dist.Complete f27 ∧
      Run (generalCombineS4Launch G) ((generalCombineS4Launch G).initial f27.mem) sched28 f28 ∧ Dist.Complete f28 ∧
      K22RowMajorCorePost E.toDispatchParams (transportStateUnderMap φInv f22.mem) ∧
      AfterNotifyExtDispatchWithChPrefixRowMajor E (transportStateUnderMap φInv f23.mem) ∧
      GenAfterNotifyS4RowMajor G (transportStateUnderMap φInv f27.mem) ∧
      K24BarrierCounting 3 f28.mem ∧ K24BarrierHeadroom 3 3 f28.mem := by
  intro E φInv
  have hStart0 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      3 2 2 u_h2 u_h2 (by decide) u_hSent4) (mkGarbageSendHeadState 3) :=
    ⟨fun _ _ _ => by simp [mkGarbageSendHeadState, mkNotifyState, extSharedTail],
     fun _ _ _ _ => by simp [mkGarbageSendHeadState, mkNotifyState, extWarpHead],
     fun _ _ _ => by simp [mkGarbageSendHeadState, mkNotifyState, extWarpRetired]⟩
  obtain ⟨s22, f22, s23, f23, s25, f25, s27, f27, s28, f28,
    r22, c22, r23, c23, r25, c25, r27, c27, r28, c28,
    hK22RM, hK23RM, hK27RM, hCnt1, hHead1, _⟩ :=
    deepep_unified_twoIter_k24_ctrlNat_chain_completes E E.payloadH
      3 2 2 u_h2 u_h2 u_hCap u_hSent4 (witnessVecExpert2H 6)
      256 4 8 u_h256 u_h4 u_h4le u_h8 u_h8le
      {} dl85CompilerBarrier_satisfiable {} dl85ClearOrdering_satisfiable
      (k := 1) (mkGarbageSendHeadState 3) rfl
      (mkGarbageSendHeadState_barrier_counting 3)
      (mkGarbageSendHeadState_barrier_headroom 3) hStart0
  exact ⟨s22, f22, s23, f23, s25, f25, s27, f27, s28, f28,
    r22, c22, r23, c23, r25, c25, r27, c27, r28, c28,
    hK22RM, hK23RM, hK27RM, hCnt1, hHead1⟩

/-- UNSIGNED. **Zero-binder concrete witness 3 (All 5 New Negative Controls):**
1. Overlapping channel CTAs in `inPlaceExtK27Launch` → `¬ DRF`;
2. Non-`.nat` `barrier_signal[0, 0]` in `inPlaceExtK27Launch` → `¬ Completes`;
3. Omitting `ctrlNat` (raw `.of .int 0` on channel 0) → `¬ AfterNotifyExtCachedDispatchWithChPrefix`;
4. Missing `K24ExtraCleared` on channel 1 (`.of .int 7`) → `¬ AfterNotifyExtCachedDispatchWithChPrefix`;
5. Exhausted `barrier_signal` headroom (`2 ^ 32 - 1`) → `¬ K24BarrierBound1`. -/
theorem deepep_inplace_k27_negative_controls_witness :
    ¬ DRF (inPlaceExtK27Launch 2 2 2 { overlapChannel := Bool.true }) (mkGarbageSendHeadState 2) ∧
    ¬ Completes (inPlaceExtK27Launch 2 2 2)
      ((mkGarbageSendHeadState 2).putCell ⟨.global 0, ⟨"barrier_signal"⟩, 0⟩ (.of .int 0)) ∧
    ¬ AfterNotifyExtCachedDispatchWithChPrefix concreteExtWitnessParams
      ((mkGarbageSendHeadState 2).putCell (chStartOff 0 0 0) (.of .int 0)) ∧
    ¬ AfterNotifyExtCachedDispatchWithChPrefix concreteExtWitnessParams
      (k24CtrlToExtState 2 2 ((mkGarbageSendHeadState 2).putCell ⟨.global 0, ⟨"channel_head_idx"⟩, 2⟩ (.of .int 7))) ∧
    ¬ K24BarrierBound1 2
      ((mkGarbageSendHeadState 2).putCell ⟨.global 0, ⟨"barrier_signal"⟩, 0⟩ (.of .nat (2 ^ 32 - 1))) :=
  ⟨neg_inPlaceExtK27_overlapChannel_not_drf (mkGarbageSendHeadState 2),
   neg_inPlaceExtK27_nonNatBarrier_not_completes 2 2 2 (by decide) _ (by simp [DistState.putCell]),
   (neg_k26_raw_int32_ctrl_without_ctrlNat concreteExtWitnessParams (by decide) _ (by simp [DistState.putCell])).1,
   neg_k24_missing_extraCleared_ch1 concreteExtWitnessParams (by decide) (by decide) _ (by simp [DistState.putCell, concreteExtWitnessParams]),
   (neg_barrier_signal_exhausted_headroom (N := 2) (by decide) _ (by simp [DistState.putCell])).1⟩

end VeriTile.Bench.TileScaleDeepEPV1Combine.InPlaceK27AndUnifiedChain

#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.InPlaceK27AndUnifiedChain.inPlaceExtK27_soundLaunch
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.InPlaceK27AndUnifiedChain.inPlaceExtK27_drf
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.InPlaceK27AndUnifiedChain.inPlaceExtK27_noFault
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.InPlaceK27AndUnifiedChain.inPlaceExtK27_canCompleteFromEveryPrefix
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.InPlaceK27AndUnifiedChain.inPlaceExtK27_completes
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.InPlaceK27AndUnifiedChain.inPlaceExtK27_implementsAll
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.InPlaceK27AndUnifiedChain.inPlaceExtK27_discharges_generalCombine
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.InPlaceK27AndUnifiedChain.neg_inPlaceExtK27_overlapChannel_not_drf
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.InPlaceK27AndUnifiedChain.neg_inPlaceExtK27_nonNatBarrier_not_completes
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.InPlaceK27AndUnifiedChain.deepep_unified_fresh_chain_repaired
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.InPlaceK27AndUnifiedChain.deepep_unified_twoIter_k24_ctrlNat_chain_completes
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.InPlaceK27AndUnifiedChain.deepep_unified_twoRank_k24_ctrlNat_concrete_witness
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.InPlaceK27AndUnifiedChain.deepep_unified_threeRank_concrete_witness
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.InPlaceK27AndUnifiedChain.deepep_inplace_k27_negative_controls_witness

#print_trust_assumptions VeriTile.Bench.TileScaleDeepEPV1Combine.InPlaceK27AndUnifiedChain.inPlaceExtK27_implementsAll
#print_trust_assumptions VeriTile.Bench.TileScaleDeepEPV1Combine.InPlaceK27AndUnifiedChain.deepep_unified_fresh_chain_repaired
#print_trust_assumptions VeriTile.Bench.TileScaleDeepEPV1Combine.InPlaceK27AndUnifiedChain.deepep_unified_twoIter_k24_ctrlNat_chain_completes
#print_trust_assumptions VeriTile.Bench.TileScaleDeepEPV1Combine.InPlaceK27AndUnifiedChain.deepep_unified_twoRank_k24_ctrlNat_concrete_witness
#print_trust_assumptions VeriTile.Bench.TileScaleDeepEPV1Combine.InPlaceK27AndUnifiedChain.deepep_unified_threeRank_concrete_witness
#print_trust_assumptions VeriTile.Bench.TileScaleDeepEPV1Combine.InPlaceK27AndUnifiedChain.deepep_inplace_k27_negative_controls_witness

