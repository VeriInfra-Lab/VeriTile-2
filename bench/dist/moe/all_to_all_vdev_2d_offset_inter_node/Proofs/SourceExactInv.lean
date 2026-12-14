-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fdb71c60a python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:69-311
-- Licence: MIT
-- Changes: step-by-step invariant ExactInv and preservation proof exactInv_run for sourceExactRepLaunch (unified signal_pad and recv_splits_offsets, SET 1 / EQ 1 forward signal, single exchange_meta_signal ADD 1 x 8 / EQ 8 counter) (#1534)
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.SourceExactLaunch

/-! # Step-by-Step Invariant (`ExactInv`) for `sourceExactRepLaunch` (`#1534`)

Proves `exactInv_run`: every reachable configuration of `sourceExactRepLaunch K reach p w`
(from arbitrary `ValidInit p init`, with arbitrary dirty initial `"signal_pad"` words) maintains:
- exact per-CTA segment/emit history indices and strict monotonicity,
- exact pending-transfer correspondence to `TxTag`,
- exact barrier (`peBar`, `gridBar 0..3`) and delivery (`pushDelivCnt`, `fwdDelivCnt`) counter values,
- exact synchronization ordering witnesses (`ordPeOpen`, `ordPeClose`, `ordGr1..3`,
  `ordC3MetaWait`, `ordC14MetaWaitM`, `ordC14MetaWaitP`, `ordPushQuiet0..1`, `ordRelayWait`,
  `ordFwdQuiet`, `ordFwdWaitM`, `ordFwdWaitP`),
- exact `"signal_pad"` values:
  - `metaSigPad r = signal_pad[0]` equals `metaDelivInLaunch g r (z - 1) ∈ [0..8]` after launch `z-1`'s C8 `SET 0`,
  - `relaySigPad r sn = signal_pad[1+sn]` in lockstep `{0, 1}` (`ADD 1` / `GE 1`),
  - `fwdSigPad d lr = signal_pad[5+lr]` in lockstep `{0, 1}` (`SET 1` / `EQ 1`),
- exact metadata, staging (`"recv_splits_offsets"`, `"transfer_buffer"`, `"fwd_buffer"`),
  `"output"`, and exterior framing invariants (`ExactWrittenCell`). -/

namespace VeriTile.Bench.MoeAllToAllInterNode.SourceExactInv
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingNoIntraBar
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactLaunch
open private deliverMemory bumpMem from VeriTile.Dist.Exec
attribute [local instance] Classical.propDecidable

private theorem or_inr4 {A B C D E : Prop} (h : E) : A ∨ B ∨ C ∨ D ∨ E :=
  let h' : C ∨ D ∨ E := Or.inr (Or.inr h)
  Or.inr (Or.inr h')

/-! ## 1. Transfer Tags, Ghost State, and Pure Counters -/

def exactTxTransfer (p : Params) : TxTag → Transfer
  | .split l s d => exactSplitPut l s d
  | .offset l s d => exactOffsetPut l s d
  | .data l s d => dataPut l p s d
  | .fwd l s d => fwdPut l p s d

def exactTxInitStep : TxTag → Nat
  | .split l _ d => l * 42 + 12 + 2 * d.val
  | .offset l _ d => l * 42 + 13 + 2 * d.val
  | .data l _ d => l * 26 + (if nodeOf d = 0 then 4 else 10) + (localRankOf d).val
  | .fwd l s d => l * 42 + 23 + 2 * (nodeOf s).val + (localRankOf d).val

theorem exactTxInitStep_div_mod (tag : TxTag) :
    (tag.isMeta = true → exactTxInitStep tag / 42 = tag.launch) ∧
    (tag.isMeta = false → exactTxInitStep tag / 26 = tag.launch) := by
  cases tag with
  | split l s d => simp [TxTag.isMeta, exactTxInitStep, TxTag.launch]; omega
  | offset l s d => simp [TxTag.isMeta, exactTxInitStep, TxTag.launch]; omega
  | data l s d =>
    simp only [TxTag.isMeta, exactTxInitStep, TxTag.launch, Bool.false_eq_true, false_implies, true_implies, true_and]
    fin_cases d <;> simp [nodeOf, localRankOf] <;> omega
  | fwd l s d =>
    simp only [TxTag.isMeta, exactTxInitStep, TxTag.launch, true_implies, Bool.true_eq_false, false_implies, and_true]
    fin_cases s <;> fin_cases d <;> simp [nodeOf, localRankOf] <;> omega

theorem exactTxInitStep_lt {K : Nat} (tag : TxTag) (hl : tag.launch < K) :
    (tag.isMeta = true → exactTxInitStep tag < K * 42) ∧
    (tag.isMeta = false → exactTxInitStep tag < K * 26) := by
  cases tag with
  | split l s d => simp [TxTag.isMeta, exactTxInitStep, TxTag.launch] at hl ⊢; omega
  | offset l s d => simp [TxTag.isMeta, exactTxInitStep, TxTag.launch] at hl ⊢; omega
  | data l s d =>
    simp only [TxTag.isMeta, exactTxInitStep, TxTag.launch, Bool.false_eq_true, false_implies, true_implies, true_and] at hl ⊢
    fin_cases d <;> simp [nodeOf, localRankOf] <;> omega
  | fwd l s d =>
    simp only [TxTag.isMeta, exactTxInitStep, TxTag.launch, true_implies, Bool.true_eq_false, false_implies, and_true] at hl ⊢
    fin_cases s <;> fin_cases d <;> simp [nodeOf, localRankOf] <;> omega

theorem exactTxTag_inj_of_owner_step {t₁ t₂ : TxTag}
    (hm : t₁.isMeta = t₂.isMeta) (hr : t₁.rank = t₂.rank) (hs : exactTxInitStep t₁ = exactTxInitStep t₂) :
    t₁ = t₂ := by
  have hl : t₁.launch = t₂.launch := by
    cases h : t₁.isMeta
    · rw [← (exactTxInitStep_div_mod t₁).2 h, ← (exactTxInitStep_div_mod t₂).2 (hm.symm.trans h), hs]
    · rw [← (exactTxInitStep_div_mod t₁).1 h, ← (exactTxInitStep_div_mod t₂).1 (hm.symm.trans h), hs]
  cases t₁ with
  | split l₁ s₁ d₁ =>
    cases t₂ with
    | split l₂ s₂ d₂ =>
      simp only [TxTag.launch, TxTag.rank, exactTxInitStep] at hl hr hs
      subst hl; subst hr; exact congrArg (TxTag.split l₁ s₁) (Fin.ext (by omega))
    | offset l₂ s₂ d₂ => simp only [TxTag.launch, exactTxInitStep] at hl hs; subst hl; omega
    | data _ _ _ => simp [TxTag.isMeta] at hm
    | fwd l₂ s₂ d₂ =>
      simp only [TxTag.launch, exactTxInitStep] at hl hs; subst hl
      fin_cases s₂ <;> fin_cases d₂ <;> simp [nodeOf, localRankOf] at hs <;> omega
  | offset l₁ s₁ d₁ =>
    cases t₂ with
    | split l₂ s₂ d₂ => simp only [TxTag.launch, exactTxInitStep] at hl hs; subst hl; omega
    | offset l₂ s₂ d₂ =>
      simp only [TxTag.launch, TxTag.rank, exactTxInitStep] at hl hr hs
      subst hl; subst hr; exact congrArg (TxTag.offset l₁ s₁) (Fin.ext (by omega))
    | data _ _ _ => simp [TxTag.isMeta] at hm
    | fwd l₂ s₂ d₂ =>
      simp only [TxTag.launch, exactTxInitStep] at hl hs; subst hl
      fin_cases s₂ <;> fin_cases d₂ <;> simp [nodeOf, localRankOf] at hs <;> omega
  | data l₁ s₁ d₁ =>
    cases t₂ with
    | split _ _ _ | offset _ _ _ | fwd _ _ _ => simp [TxTag.isMeta] at hm
    | data l₂ s₂ d₂ =>
      simp only [TxTag.launch, TxTag.rank, exactTxInitStep] at hl hr hs
      subst hl; subst hr
      have hd : d₁ = d₂ := by
        fin_cases d₁ <;> fin_cases d₂ <;> simp [nodeOf, localRankOf] at hs <;> rfl
      subst hd; rfl
  | fwd l₁ s₁ d₁ =>
    cases t₂ with
    | split l₂ s₂ d₂ =>
      simp only [TxTag.launch, exactTxInitStep] at hl hs; subst hl
      fin_cases s₁ <;> fin_cases d₁ <;> simp [nodeOf, localRankOf] at hs <;> omega
    | offset l₂ s₂ d₂ =>
      simp only [TxTag.launch, exactTxInitStep] at hl hs; subst hl
      fin_cases s₁ <;> fin_cases d₁ <;> simp [nodeOf, localRankOf] at hs <;> omega
    | data _ _ _ => simp [TxTag.isMeta] at hm
    | fwd l₂ s₂ d₂ =>
      simp only [TxTag.launch, TxTag.rank, exactTxInitStep] at hl hr hs
      subst hl
      obtain ⟨hnd, hlrs⟩ := relayOf_eq_iff.mp hr
      have hpair : nodeOf s₁ = nodeOf s₂ ∧ localRankOf d₁ = localRankOf d₂ := by
        fin_cases s₁ <;> fin_cases d₁ <;> fin_cases s₂ <;> fin_cases d₂ <;>
          simp [nodeOf, localRankOf] at hs ⊢
      have hsEq : s₁ = s₂ := by rw [← rankOf_node_local s₁, ← rankOf_node_local s₂, hpair.1, hlrs]
      have hdEq : d₁ = d₂ := by rw [← rankOf_node_local d₁, ← rankOf_node_local d₂, hnd, hpair.2]
      subst hsEq; subst hdEq; rfl

theorem exactTxInitStep_step_emit (p : Params) (tag : TxTag) :
    (tag.isMeta = true →
      (exactMetaRepStep p tag.rank tag.launch ⟨exactTxInitStep tag % 42, Nat.mod_lt _ (by decide)⟩).emit =
        ⟨tag.owner, .initiate (exactTxTransfer p tag), .noValue⟩) ∧
    (tag.isMeta = false →
      (exactPushRepStep p tag.rank tag.launch ⟨exactTxInitStep tag % 26, Nat.mod_lt _ (by decide)⟩).emit =
        ⟨tag.owner, .initiate (exactTxTransfer p tag), .noValue⟩) := by
  cases tag with
  | split l s d =>
    refine ⟨fun _ => ?_, fun h => by cases h⟩
    have hm : (l * 42 + 12 + 2 * d.val) % 42 = 12 + 2 * d.val := by omega
    simp only [TxTag.rank, TxTag.launch, exactTxInitStep, TxTag.owner, TxTag.isMeta, exactTxTransfer, hm, ↓reduceIte]
    fin_cases d <;> simp [exactMetaRepStep, exactMetaStep, exactMetaStepKind, mkStep]
  | offset l s d =>
    refine ⟨fun _ => ?_, fun h => by cases h⟩
    have hm : (l * 42 + 13 + 2 * d.val) % 42 = 13 + 2 * d.val := by omega
    simp only [TxTag.rank, TxTag.launch, exactTxInitStep, TxTag.owner, TxTag.isMeta, exactTxTransfer, hm, ↓reduceIte]
    fin_cases d <;> simp [exactMetaRepStep, exactMetaStep, exactMetaStepKind, mkStep]
  | data l s d =>
    refine ⟨(fun h => by cases h), fun _ => ?_⟩
    simp only [TxTag.rank, TxTag.launch, exactTxInitStep, TxTag.owner, TxTag.isMeta, exactTxTransfer,
      Bool.false_eq_true, ↓reduceIte]
    have hmod : ∀ b : Nat, b < 26 → (l * 26 + b) % 26 = b := fun b hb => by omega
    fin_cases d <;> simp [nodeOf, localRankOf, rankOf, Nat.add_assoc, hmod,
      exactPushRepStep, exactPushStep, exactPushStepKind]
  | fwd l s d =>
    refine ⟨fun _ => ?_, fun h => by cases h⟩
    simp only [TxTag.rank, TxTag.launch, exactTxInitStep, TxTag.owner, TxTag.isMeta, exactTxTransfer, ↓reduceIte]
    have hmod : ∀ b : Nat, b < 42 → (l * 42 + b) % 42 = b := fun b hb => by omega
    fin_cases s <;> fin_cases d <;>
      simp [relayOf, nodeOf, localRankOf, rankOf, Nat.add_assoc, hmod,
        exactMetaRepStep, exactMetaStep, exactMetaStepKind, mkStep]

structure ExactGhost where
  mSeg : Fin 4 → Nat
  mEmit : Fin 4 → Nat
  pSeg : Fin 4 → Nat
  pEmit : Fin 4 → Nat
  mSegIdx : Fin 4 → Nat → Nat
  mEmitIdx : Fin 4 → Nat → Nat
  pSegIdx : Fin 4 → Nat → Nat
  pEmitIdx : Fin 4 → Nat → Nat
  deliv : TxTag → Bool
  delivIdx : TxTag → Nat
  pushDelivCnt : Fin 4 → Nat
  fwdDelivCnt : Fin 4 → Nat

def ExactGhost.init : ExactGhost where
  mSeg := fun _ => 0
  mEmit := fun _ => 0
  pSeg := fun _ => 0
  pEmit := fun _ => 0
  mSegIdx := fun _ _ => 0
  mEmitIdx := fun _ _ => 0
  pSegIdx := fun _ _ => 0
  pEmitIdx := fun _ _ => 0
  deliv := fun _ => false
  delivIdx := fun _ => 0
  pushDelivCnt := fun _ => 0
  fwdDelivCnt := fun _ => 0

def eb2n (b : Bool) : Nat := if b then 1 else 0

def exactTagInit (g : ExactGhost) (tag : TxTag) : Bool :=
  if tag.isMeta then decide (exactTxInitStep tag < g.mEmit tag.rank)
  else decide (exactTxInitStep tag < g.pEmit tag.rank)

def exactTagInitIdx (g : ExactGhost) (tag : TxTag) : Nat :=
  if tag.isMeta then g.mEmitIdx tag.rank (exactTxInitStep tag)
  else g.pEmitIdx tag.rank (exactTxInitStep tag)

/-- Number of metadata put deliveries (`split` + `offset`, out of 8) completed for rank `d` in launch `l`. -/
def metaDelivInLaunch (g : ExactGhost) (d : Fin 4) (l : Nat) : Nat :=
  eb2n (g.deliv (.split l 0 d)) + eb2n (g.deliv (.offset l 0 d)) +
  eb2n (g.deliv (.split l 1 d)) + eb2n (g.deliv (.offset l 1 d)) +
  eb2n (g.deliv (.split l 2 d)) + eb2n (g.deliv (.offset l 2 d)) +
  eb2n (g.deliv (.split l 3 d)) + eb2n (g.deliv (.offset l 3 d))

private theorem eb2n_le_one (b : Bool) : eb2n b ≤ 1 := by cases b <;> decide
private theorem eb2n_eq_one_iff (b : Bool) : eb2n b = 1 ↔ b = true := by cases b <;> decide
private theorem fin4_cases (r : Fin 4) : r = 0 ∨ r = 1 ∨ r = 2 ∨ r = 3 := by fin_cases r <;> simp

theorem metaDelivInLaunch_le_eight (g : ExactGhost) (d : Fin 4) (l : Nat) :
    metaDelivInLaunch g d l ≤ 8 := by
  unfold metaDelivInLaunch
  have := eb2n_le_one (g.deliv (.split l 0 d))
  have := eb2n_le_one (g.deliv (.offset l 0 d))
  have := eb2n_le_one (g.deliv (.split l 1 d))
  have := eb2n_le_one (g.deliv (.offset l 1 d))
  have := eb2n_le_one (g.deliv (.split l 2 d))
  have := eb2n_le_one (g.deliv (.offset l 2 d))
  have := eb2n_le_one (g.deliv (.split l 3 d))
  have := eb2n_le_one (g.deliv (.offset l 3 d))
  omega

theorem metaDelivInLaunch_eq_eight_iff (g : ExactGhost) (d : Fin 4) (l : Nat) :
    metaDelivInLaunch g d l = 8 ↔ ∀ (s0 : Fin 4) (k : Fin 2), g.deliv (metaTag l s0 d k) = true := by
  constructor
  · intro h8 s0 k
    unfold metaDelivInLaunch at h8
    have h0 := eb2n_le_one (g.deliv (.split l 0 d))
    have h1 := eb2n_le_one (g.deliv (.offset l 0 d))
    have h2 := eb2n_le_one (g.deliv (.split l 1 d))
    have h3 := eb2n_le_one (g.deliv (.offset l 1 d))
    have h4 := eb2n_le_one (g.deliv (.split l 2 d))
    have h5 := eb2n_le_one (g.deliv (.offset l 2 d))
    have h6 := eb2n_le_one (g.deliv (.split l 3 d))
    have h7 := eb2n_le_one (g.deliv (.offset l 3 d))
    rw [← eb2n_eq_one_iff]
    rcases fin4_cases s0 with rfl | rfl | rfl | rfl <;> rcases fin2_cases k with rfl | rfl <;>
      simp only [metaTag, ↓reduceIte, show (1 : Fin 2) ≠ 0 by decide] <;> omega
  · intro hall
    have h0 := hall 0 0; have h1 := hall 0 1
    have h2 := hall 1 0; have h3 := hall 1 1
    have h4 := hall 2 0; have h5 := hall 2 1
    have h6 := hall 3 0; have h7 := hall 3 1
    simp only [metaTag, ↓reduceIte, show (1 : Fin 2) ≠ 0 by decide] at h0 h1 h2 h3 h4 h5 h6 h7
    simp [metaDelivInLaunch, eb2n, h0, h1, h2, h3, h4, h5, h6, h7]

def metaZeroCnt (em : Nat) : Nat := em / 42 + if 0 < em % 42 then 1 else 0
def relayZeroCnt (em : Nat) (sn : Fin 2) : Nat := em / 42 + if 1 + sn.val < em % 42 then 1 else 0
def fwdZeroCnt (em : Nat) (lr : Fin 2) : Nat := em / 42 + if 3 + lr.val < em % 42 then 1 else 0
def exactRelayBumpCnt (em : Nat) (tn : Fin 2) : Nat := em / 26 + if (if tn = 0 then 9 else 15) < em % 26 then 1 else 0
def exactFwdBumpCnt (em : Nat) (dLr : Fin 2) : Nat := em / 42 + if 28 + dLr.val < em % 42 then 1 else 0

def exactPeBarCount (g : ExactGhost) : Nat :=
  exactMetaPeArr (g.mEmit 0) + exactMetaPeArr (g.mEmit 1) +
  exactMetaPeArr (g.mEmit 2) + exactMetaPeArr (g.mEmit 3)

def exactGridBarCount (g : ExactGhost) (r : Fin 4) : Nat :=
  exactMetaGridArr (g.mEmit r) + exactPushGridArr (g.pEmit r)

def exactPushDelivSum (K : Nat) (g : ExactGhost) (s : Fin 4) : Nat :=
  ((List.range K).map fun l =>
    eb2n (g.deliv (.data l s 0)) + eb2n (g.deliv (.data l s 1)) +
    eb2n (g.deliv (.data l s 2)) + eb2n (g.deliv (.data l s 3))).sum

def exactFwdDelivSum (K : Nat) (g : ExactGhost) (rl : Fin 4) : Nat :=
  let s0 := rankOf 0 (localRankOf rl)
  let s1 := rankOf 1 (localRankOf rl)
  let d0 := rankOf (nodeOf rl) 0
  let d1 := rankOf (nodeOf rl) 1
  ((List.range K).map fun l =>
    eb2n (g.deliv (.fwd l s0 d0)) + eb2n (g.deliv (.fwd l s1 d0)) +
    eb2n (g.deliv (.fwd l s0 d1)) + eb2n (g.deliv (.fwd l s1 d1))).sum

/-! ## 2. Master Step-by-Step Invariant `ExactInv` -/

structure ExactInv (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (init : DistState) (g : ExactGhost) (s : Config Nat) : Prop where
  mBounds : ∀ r : Fin 4, g.mEmit r ≤ g.mSeg r ∧ g.mSeg r ≤ g.mEmit r + 1 ∧ g.mEmit r ≤ K * 42
  pBounds : ∀ r : Fin 4, g.pEmit r ≤ g.pSeg r ∧ g.pSeg r ≤ g.pEmit r + 1 ∧ g.pEmit r ≤ K * 26
  pcMeta : ∀ r : Fin 4,
    (g.mSeg r = g.mEmit r ∧ s.pc (metaCta r) = some (.ready (g.mEmit r))) ∨
    (g.mEmit r < K * 42 ∧ g.mSeg r = g.mEmit r + 1 ∧
      s.pc (metaCta r) = some (.waiting
        (exactMetaRepStep p r (g.mEmit r / 42) ⟨g.mEmit r % 42, Nat.mod_lt _ (by decide)⟩).emit
        [] (fun _ => g.mEmit r + 1))) ∨
    (g.mEmit r = K * 42 ∧ g.mSeg r = K * 42 + 1 ∧ s.pc (metaCta r) = none)
  pcPush : ∀ r : Fin 4,
    (g.pSeg r = g.pEmit r ∧ s.pc (pushCta r) = some (.ready (g.pEmit r))) ∨
    (g.pEmit r < K * 26 ∧ g.pSeg r = g.pEmit r + 1 ∧
      s.pc (pushCta r) = some (.waiting
        (exactPushRepStep p r (g.pEmit r / 26) ⟨g.pEmit r % 26, Nat.mod_lt _ (by decide)⟩).emit
        [] (fun _ => g.pEmit r + 1))) ∨
    (g.pEmit r = K * 26 ∧ g.pSeg r = K * 26 + 1 ∧ s.pc (pushCta r) = none)
  pcNone : ∀ a, agentRole a = none → s.pc a = none
  mSegAt : ∀ (r : Fin 4) (k : Nat), k < g.mSeg r →
    g.mSegIdx r k < s.history.length ∧
    ∃ R W, s.history[g.mSegIdx r k]? = some (.segment (metaCta r) R W) ∧
      ((k < K * 42 ∧
        R = (exactMetaRepStep p r (k / 42) ⟨k % 42, Nat.mod_lt _ (by decide)⟩).seg.reads s.mem ∧
        W = (exactMetaRepStep p r (k / 42) ⟨k % 42, Nat.mod_lt _ (by decide)⟩).seg.writes s.mem) ∨
       (k = K * 42 ∧ R = ∅ ∧ W = ∅))
  mEmitAt : ∀ (r : Fin 4) (k : Nat), k < g.mEmit r →
    g.mEmitIdx r k < s.history.length ∧
    s.history[g.mEmitIdx r k]? =
      some (.issued (metaCta r) (exactMetaRepStep p r (k / 42) ⟨k % 42, Nat.mod_lt _ (by decide)⟩).emit)
  pSegAt : ∀ (r : Fin 4) (k : Nat), k < g.pSeg r →
    g.pSegIdx r k < s.history.length ∧
    ∃ R W, s.history[g.pSegIdx r k]? = some (.segment (pushCta r) R W) ∧
      ((k < K * 26 ∧
        R = (exactPushRepStep p r (k / 26) ⟨k % 26, Nat.mod_lt _ (by decide)⟩).seg.reads s.mem ∧
        W = (exactPushRepStep p r (k / 26) ⟨k % 26, Nat.mod_lt _ (by decide)⟩).seg.writes s.mem) ∨
       (k = K * 26 ∧ R = ∅ ∧ W = ∅))
  pEmitAt : ∀ (r : Fin 4) (k : Nat), k < g.pEmit r →
    g.pEmitIdx r k < s.history.length ∧
    s.history[g.pEmitIdx r k]? =
      some (.issued (pushCta r) (exactPushRepStep p r (k / 26) ⟨k % 26, Nat.mod_lt _ (by decide)⟩).emit)
  delivAt : ∀ tag : TxTag, g.deliv tag = true →
    tag.launch < K ∧ exactTagInit g tag = true ∧
    g.delivIdx tag < s.history.length ∧ exactTagInitIdx g tag < g.delivIdx tag ∧
    s.history[g.delivIdx tag]? = some (.delivered tag.owner (exactTxTransfer p tag) (exactTagInitIdx g tag))
  mMono : ∀ r : Fin 4,
    (∀ k, k < g.mEmit r → g.mSegIdx r k < g.mEmitIdx r k) ∧
    (∀ k, k + 1 < g.mSeg r → g.mEmitIdx r k < g.mSegIdx r (k + 1))
  pMono : ∀ r : Fin 4,
    (∀ k, k < g.pEmit r → g.pSegIdx r k < g.pEmitIdx r k) ∧
    (∀ k, k + 1 < g.pSeg r → g.pEmitIdx r k < g.pSegIdx r (k + 1))
  histExhaust : ∀ idx x, s.history[idx]? = some x →
    (∃ r k, k < g.mSeg r ∧ idx = g.mSegIdx r k) ∨
    (∃ r k, k < g.mEmit r ∧ idx = g.mEmitIdx r k) ∨
    (∃ r k, k < g.pSeg r ∧ idx = g.pSegIdx r k) ∨
    (∃ r k, k < g.pEmit r ∧ idx = g.pEmitIdx r k) ∨
    (∃ tag, g.deliv tag = true ∧ idx = g.delivIdx tag)
  pendingAll : ∀ o ∈ s.pending,
    ∃ tag : TxTag, tag.launch < K ∧ exactTagInit g tag = true ∧ g.deliv tag = false ∧
      o.owner = tag.owner ∧ o.transfer = exactTxTransfer p tag ∧
      o.start = exactTagInitIdx g tag ∧ o.values = none
  pendingOfTag : ∀ tag : TxTag, tag.launch < K → exactTagInit g tag = true → g.deliv tag = false →
    ∃ o ∈ s.pending, o.owner = tag.owner ∧ o.transfer = exactTxTransfer p tag ∧ o.start = exactTagInitIdx g tag
  pendingNodup : ∀ pre o mid o' post,
    s.pending = pre ++ o :: mid ++ o' :: post → o.start ≠ o'.start
  cntPeBar : Counter.value (sourceExactRepLaunch K reach p w).initialCount s.trace peBar = exactPeBarCount g
  cntGridBar : ∀ r : Fin 4,
    Counter.value (sourceExactRepLaunch K reach p w).initialCount s.trace (gridBar r) = exactGridBarCount g r
  cntPushDeliv : ∀ r : Fin 4,
    Counter.value (sourceExactRepLaunch K reach p w).initialCount s.trace (.delivered (pushCta r)) = g.pushDelivCnt r
  cntFwdDeliv : ∀ r : Fin 4,
    Counter.value (sourceExactRepLaunch K reach p w).initialCount s.trace (.delivered (metaCta r)) = g.fwdDelivCnt r
  pushDelivEq : ∀ r : Fin 4, g.pushDelivCnt r = exactPushDelivSum K g r
  fwdDelivEq : ∀ r : Fin 4, g.fwdDelivCnt r = exactFwdDelivSum K g r
  -- Ordering witnesses
  ordPeOpen : ∀ l r₁ r₂, l * 42 + 7 < g.mEmit r₁ →
    l * 42 + 6 < g.mEmit r₂ ∧ g.mEmitIdx r₂ (l * 42 + 6) < g.mEmitIdx r₁ (l * 42 + 7)
  ordPeClose : ∀ l r₁ r₂, l * 42 + 41 < g.mEmit r₁ →
    l * 42 + 40 < g.mEmit r₂ ∧ g.mEmitIdx r₂ (l * 42 + 40) < g.mEmitIdx r₁ (l * 42 + 41)
  ordGr1M : ∀ l r, l * 42 + 10 < g.mEmit r →
    l * 26 + 1 < g.pEmit r ∧ g.pEmitIdx r (l * 26 + 1) < g.mEmitIdx r (l * 42 + 10)
  ordGr1P : ∀ l r, l * 26 + 2 < g.pEmit r →
    l * 42 + 9 < g.mEmit r ∧ g.mEmitIdx r (l * 42 + 9) < g.pEmitIdx r (l * 26 + 2)
  ordGr2M : ∀ l r, l * 42 + 32 < g.mEmit r →
    l * 26 + 17 < g.pEmit r ∧ g.pEmitIdx r (l * 26 + 17) < g.mEmitIdx r (l * 42 + 32)
  ordGr2P : ∀ l r, l * 26 + 18 < g.pEmit r →
    l * 42 + 31 < g.mEmit r ∧ g.mEmitIdx r (l * 42 + 31) < g.pEmitIdx r (l * 26 + 18)
  ordGr3M : ∀ l r, l * 42 + 39 < g.mEmit r →
    l * 26 + 24 < g.pEmit r ∧ g.pEmitIdx r (l * 26 + 24) < g.mEmitIdx r (l * 42 + 39)
  ordGr3P : ∀ l r, l * 26 + 25 < g.pEmit r →
    l * 42 + 38 < g.mEmit r ∧ g.mEmitIdx r (l * 42 + 38) < g.pEmitIdx r (l * 26 + 25)
  ordC3MetaWait : ∀ l (d s0 : Fin 4) (k : Fin 2),
    l * 42 + 20 < g.mEmit d →
    g.deliv (metaTag l s0 d k) = true ∧ g.delivIdx (metaTag l s0 d k) < g.mEmitIdx d (l * 42 + 20)
  ordC14MetaWaitP : ∀ l (d s0 : Fin 4) (k : Fin 2),
    l * 26 + 22 < g.pEmit d →
    g.deliv (metaTag l s0 d k) = true ∧ g.delivIdx (metaTag l s0 d k) < g.pEmitIdx d (l * 26 + 22)
  ordPushQuiet0 : ∀ l (s0 d : Fin 4), nodeOf d = 0 → l * 26 + 7 < g.pEmit s0 →
    g.deliv (.data l s0 d) = true ∧ g.delivIdx (.data l s0 d) < g.pEmitIdx s0 (l * 26 + 7)
  ordPushQuiet1 : ∀ l (s0 d : Fin 4), nodeOf d = 1 → l * 26 + 13 < g.pEmit s0 →
    g.deliv (.data l s0 d) = true ∧ g.delivIdx (.data l s0 d) < g.pEmitIdx s0 (l * 26 + 13)
  ordRelayWait : ∀ l (rl : Fin 4) (sn : Fin 2),
    l * 42 + 21 + sn.val < g.mEmit rl →
    let s0 := rankOf sn (localRankOf rl)
    let st := l * 26 + (if nodeOf rl = 0 then 9 else 15)
    st < g.pEmit s0 ∧ g.pEmitIdx s0 st < g.mEmitIdx rl (l * 42 + 21 + sn.val)
  ordFwdQuiet : ∀ l (rl : Fin 4) (sn dLr : Fin 2),
    l * 42 + 27 < g.mEmit rl →
    let s0 := rankOf sn (localRankOf rl)
    let d := rankOf (nodeOf rl) dLr
    g.deliv (.fwd l s0 d) = true ∧ g.delivIdx (.fwd l s0 d) < g.mEmitIdx rl (l * 42 + 27)
  ordFwdWaitM : ∀ l (d : Fin 4) (srcLr : Fin 2),
    l * 42 + 34 + srcLr.val < g.mEmit d →
    let rl := rankOf (nodeOf d) srcLr
    let st := l * 42 + 28 + (localRankOf d).val
    st < g.mEmit rl ∧ g.mEmitIdx rl st < g.mEmitIdx d (l * 42 + 34 + srcLr.val)
  ordFwdWaitP : ∀ l (d : Fin 4) (srcLr : Fin 2),
    l * 26 + 20 + srcLr.val < g.pEmit d →
    let rl := rankOf (nodeOf d) srcLr
    let st := l * 42 + 28 + (localRankOf d).val
    st < g.mEmit rl ∧ g.mEmitIdx rl st < g.pEmitIdx d (l * 26 + 20 + srcLr.val)
  -- Signal pad invariants (unified "signal_pad")
  memMetaSig : ∀ r : Fin 4,
    s.mem.cell (metaSigPad r) =
      if metaZeroCnt (g.mEmit r) = 0 then init.cell (metaSigPad r)
      else .of .nat (metaDelivInLaunch g r (metaZeroCnt (g.mEmit r) - 1))
  relayLockstep : ∀ (r : Fin 4) (sn : Fin 2),
    exactRelayBumpCnt (g.pEmit (rankOf sn (localRankOf r))) (nodeOf r) ≤ relayZeroCnt (g.mEmit r) sn ∧
    relayZeroCnt (g.mEmit r) sn ≤ exactRelayBumpCnt (g.pEmit (rankOf sn (localRankOf r))) (nodeOf r) + 1
  memRelaySig : ∀ (r : Fin 4) (sn : Fin 2),
    s.mem.cell (relaySigPad r sn) =
      if relayZeroCnt (g.mEmit r) sn = 0 then init.cell (relaySigPad r sn)
      else .of .nat (if exactRelayBumpCnt (g.pEmit (rankOf sn (localRankOf r))) (nodeOf r) = relayZeroCnt (g.mEmit r) sn then 1 else 0)
  fwdLockstep : ∀ (d : Fin 4) (lr : Fin 2),
    exactFwdBumpCnt (g.mEmit (rankOf (nodeOf d) lr)) (localRankOf d) ≤ fwdZeroCnt (g.mEmit d) lr ∧
    fwdZeroCnt (g.mEmit d) lr ≤ exactFwdBumpCnt (g.mEmit (rankOf (nodeOf d) lr)) (localRankOf d) + 1
  memFwdSig : ∀ (d : Fin 4) (lr : Fin 2),
    s.mem.cell (fwdSigPad d lr) =
      if fwdZeroCnt (g.mEmit d) lr = 0 then init.cell (fwdSigPad d lr)
      else .of .nat (if exactFwdBumpCnt (g.mEmit (rankOf (nodeOf d) lr)) (localRankOf d) = fwdZeroCnt (g.mEmit d) lr then 1 else 0)
  -- Data & metadata memory invariants
  memInSplits : ∀ s0 d : Fin 4, s.mem.cell (inSplitsCell s0 d) = .of .nat (p.count s0 d)
  memInput : ∀ s0 : Fin 4, ∀ idx : Nat, s.mem.cell (inputCell s0 idx) = init.cell (inputCell s0 idx)
  memPerNodeOff : ∀ r d : Fin 4, 8 < g.mSeg r → s.mem.cell (perNodeOffCell r d) = .of .nat (p.perNodeOffset r d)
  memInOff : ∀ r d : Fin 4, 8 < g.mSeg r → s.mem.cell (inOffCell r d) = .of .nat (p.sendOffset r d)
  memRecvSplits : ∀ l (d s0 : Fin 4), g.deliv (.split l s0 d) = true →
    s.mem.cell (exactRecvSplitsCell l d s0) = .of .nat (p.count s0 d)
  memRecvOffsets : ∀ l (d s0 : Fin 4), g.deliv (.offset l s0 d) = true →
    s.mem.cell (exactRecvOffsetsCell l d s0) = .of .nat (p.perNodeOffset s0 d)
  memOutSplits : ∀ d s0 : Fin 4, 21 < g.mSeg d → s.mem.cell (outSplitsCell d s0) = .of .nat (p.count s0 d)
  memOutOff : ∀ d s0 : Fin 4, 21 < g.mSeg d → s.mem.cell (outOffCell d s0) = .of .nat (p.recvOffset d s0)
  memRelayData : ∀ l (s0 d : Fin 4), ∀ k < p.count s0 d * p.H,
    g.deliv (.data l s0 d) = true → s.mem.cell (p.relayDataCell l s0 d k) = init.cell (p.sendDataCell s0 d k)
  memRecvData : ∀ l (s0 d : Fin 4), ∀ k < p.count s0 d * p.H,
    g.deliv (.fwd l s0 d) = true → s.mem.cell (p.recvDataCell l s0 d k) = init.cell (p.sendDataCell s0 d k)
  memOutputData : ∀ (s0 d : Fin 4), ∀ k < p.count s0 d * p.H,
    ((localRankOf s0 = 0 ∧ 37 < g.mSeg d) ∨ (localRankOf s0 = 1 ∧ 23 < g.pSeg d)) →
    s.mem.cell (p.outputDataCell s0 d k) = init.cell (p.sendDataCell s0 d k)
  memFrame : ∀ q, ¬ ExactWrittenCell K p q → s.mem.cell q = init.cell q

/-! ## 3. Basic Monotonicity, Arithmetic, and List Helpers -/

theorem exact_mEmitIdx_mono {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hk₂ : k₂ < g.mEmit r) :
    g.mEmitIdx r k₁ < g.mEmitIdx r k₂ := by
  induction k₂ with
  | zero => omega
  | succ n ih =>
    have hns : n + 1 < g.mSeg r := by have := (inv.mBounds r).1; omega
    have hstep : g.mEmitIdx r n < g.mEmitIdx r (n + 1) :=
      Nat.lt_trans ((inv.mMono r).2 n hns) ((inv.mMono r).1 (n + 1) hk₂)
    by_cases heq : k₁ = n
    · subst heq; exact hstep
    · exact Nat.lt_trans (ih (by omega) (by omega)) hstep

theorem exact_pEmitIdx_mono {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hk₂ : k₂ < g.pEmit r) :
    g.pEmitIdx r k₁ < g.pEmitIdx r k₂ := by
  induction k₂ with
  | zero => omega
  | succ n ih =>
    have hns : n + 1 < g.pSeg r := by have := (inv.pBounds r).1; omega
    have hstep : g.pEmitIdx r n < g.pEmitIdx r (n + 1) :=
      Nat.lt_trans ((inv.pMono r).2 n hns) ((inv.pMono r).1 (n + 1) hk₂)
    by_cases heq : k₁ = n
    · subst heq; exact hstep
    · exact Nat.lt_trans (ih (by omega) (by omega)) hstep

theorem exact_mSegIdx_lt_mEmitIdx {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    {r : Fin 4} {k₁ k₂ : Nat} (hle : k₁ ≤ k₂) (hk₂ : k₂ < g.mEmit r) :
    g.mSegIdx r k₁ < g.mEmitIdx r k₂ := by
  by_cases heq : k₁ = k₂
  · subst heq; exact (inv.mMono r).1 k₁ hk₂
  · exact Nat.lt_trans ((inv.mMono r).1 k₁ (by omega)) (exact_mEmitIdx_mono inv (by omega) hk₂)

theorem exact_mEmitIdx_lt_mSegIdx {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hk₂ : k₂ < g.mSeg r) :
    g.mEmitIdx r k₁ < g.mSegIdx r k₂ := by
  have hk₁e : k₁ < g.mEmit r := by have := (inv.mBounds r).2.1; omega
  by_cases heq : k₁ + 1 = k₂
  · subst heq; exact (inv.mMono r).2 k₁ hk₂
  · have hlt' : k₁ < k₂ - 1 := by omega
    have hke : k₂ - 1 < g.mEmit r := by have := (inv.mBounds r).2.1; omega
    have hs' : (k₂ - 1) + 1 = k₂ := by omega
    exact Nat.lt_trans (exact_mEmitIdx_mono inv hlt' hke) (hs' ▸ (inv.mMono r).2 (k₂ - 1) (hs'.symm ▸ hk₂))

theorem exact_pSegIdx_lt_pEmitIdx {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    {r : Fin 4} {k₁ k₂ : Nat} (hle : k₁ ≤ k₂) (hk₂ : k₂ < g.pEmit r) :
    g.pSegIdx r k₁ < g.pEmitIdx r k₂ := by
  by_cases heq : k₁ = k₂
  · subst heq; exact (inv.pMono r).1 k₁ hk₂
  · exact Nat.lt_trans ((inv.pMono r).1 k₁ (by omega)) (exact_pEmitIdx_mono inv (by omega) hk₂)

theorem exact_pEmitIdx_lt_pSegIdx {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hk₂ : k₂ < g.pSeg r) :
    g.pEmitIdx r k₁ < g.pSegIdx r k₂ := by
  have hk₁e : k₁ < g.pEmit r := by have := (inv.pBounds r).2.1; omega
  by_cases heq : k₁ + 1 = k₂
  · subst heq; exact (inv.pMono r).2 k₁ hk₂
  · have hlt' : k₁ < k₂ - 1 := by omega
    have hke : k₂ - 1 < g.pEmit r := by have := (inv.pBounds r).2.1; omega
    have hs' : (k₂ - 1) + 1 = k₂ := by omega
    exact Nat.lt_trans (exact_pEmitIdx_mono inv hlt' hke) (hs' ▸ (inv.pMono r).2 (k₂ - 1) (hs'.symm ▸ hk₂))

theorem exact_ordC14MetaWaitM {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    {l : Nat} {d s0 : Fin 4} {k : Fin 2} (h36 : l * 42 + 36 < g.mEmit d) :
    g.deliv (metaTag l s0 d k) = true ∧ g.delivIdx (metaTag l s0 d k) < g.mEmitIdx d (l * 42 + 36) := by
  obtain ⟨hd, hlt⟩ := inv.ordC3MetaWait l d s0 k (by omega)
  exact ⟨hd, Nat.lt_trans hlt (exact_mEmitIdx_mono inv (by omega) h36)⟩

/-! ### Counter update & sum lemmas -/

private theorem exact_counter_value_append_no_set (init : Counter → Nat) (tr : Trace) (a : Agent)
    (e : Event) (c : Counter) (hno : ∀ b, e.bump? = some b → b.counter = c → b.op = .add) :
    Counter.value init (tr ++ [(a, e)]) c =
      Counter.value init tr c + match e.bump? with
        | some b => if b.counter = c then b.amount else 0
        | none => 0 := by
  unfold Counter.value
  rw [List.foldl_append, List.foldl_cons, List.foldl_nil]
  cases hb : e.bump? with
  | none => simp
  | some b =>
    dsimp only
    by_cases hc : b.counter = c
    · have ha := hno b hb hc
      simp [hc, ha, SignalOp.apply]
    · simp [hc]

private theorem list_sum_map_update_nat {K : Nat} (f : Nat → Nat) (l₀ : Nat) (hl : l₀ < K) (δ : Nat) :
    ((List.range K).map fun l => if l = l₀ then f l + δ else f l).sum =
      ((List.range K).map f).sum + δ := by
  induction K with
  | zero => omega
  | succ n ih =>
    rw [List.range_succ, List.map_append, List.map_append, List.sum_append, List.sum_append]
    simp only [List.map_singleton, List.sum_singleton]
    by_cases h : n = l₀
    · subst h
      have hne : ((List.range n).map fun l => if l = n then f l + δ else f l) = (List.range n).map f := by
        apply List.map_congr_left
        intro l hl'; simp [Nat.ne_of_lt (List.mem_range.mp hl')]
      rw [hne, if_pos rfl]; omega
    · rw [if_neg h, ih (by omega)]; omega

private theorem list_sum_map_le {K : Nat} (f g : Nat → Nat) (h : ∀ l < K, f l ≤ g l) :
    ((List.range K).map f).sum ≤ ((List.range K).map g).sum := by
  induction K with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.map_append, List.map_append, List.sum_append, List.sum_append]
    simp only [List.map_singleton, List.sum_singleton]
    have h1 := ih (fun l hl => h l (by omega))
    have h2 := h n (by omega)
    omega

private theorem list_sum_const_four (K : Nat) : ((List.range K).map fun _ => 4).sum = 4 * K := by
  induction K with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.map_append, List.sum_append, ih]
    simp; omega

private theorem list_sum_prefix_four (K k : Nat) (hk : k ≤ K) (f : Nat → Nat)
    (hle : ∀ l < K, f l ≤ 4) (hzero : ∀ l, k ≤ l → l < K → f l = 0) :
    ((List.range K).map f).sum ≤ 4 * k ∧
    (((List.range K).map f).sum = 4 * k → ∀ l < k, f l = 4) := by
  have hsplit : ((List.range K).map f).sum = ((List.range k).map f).sum := by
    have hK : K = k + (K - k) := by omega
    conv_lhs => rw [hK, List.range_add, List.map_append, List.sum_append]
    have hz : ((List.range (K - k)).map (fun i => k + i)).map f = (List.range (K - k)).map (fun _ => 0) := by
      rw [List.map_map]; apply List.map_congr_left
      intro i hi; simp [hzero (k + i) (by omega) (by have := List.mem_range.mp hi; omega)]
    rw [hz]; simp
  rw [hsplit]
  have hle' : ∀ l < k, f l ≤ 4 := fun l hl => hle l (by omega)
  clear hsplit hzero hle hk K
  induction k with
  | zero => exact ⟨by simp, fun _ _ h => by omega⟩
  | succ n ih =>
    rw [List.range_succ, List.map_append, List.sum_append]
    simp only [List.map_singleton, List.sum_singleton]
    obtain ⟨ih1, ih2⟩ := ih (fun l hl => hle' l (by omega))
    have hn := hle' n (by omega)
    refine ⟨by omega, fun heq l hl => ?_⟩
    by_cases hln : l = n
    · subst hln; omega
    · exact ih2 (by omega) l (by omega)

private theorem list_sum_prefix_plus_two (K l₀ : Nat) (hl : l₀ < K) (f : Nat → Nat)
    (hle : ∀ l < K, f l ≤ 4) (hl₀ : f l₀ ≤ 2) (hzero : ∀ l, l₀ < l → l < K → f l = 0) :
    ((List.range K).map f).sum ≤ 4 * l₀ + 2 ∧
    (((List.range K).map f).sum = 4 * l₀ + 2 → f l₀ = 2 ∧ ∀ l < l₀, f l = 4) := by
  have hsplit : ((List.range K).map f).sum = ((List.range l₀).map f).sum + f l₀ := by
    have hK : K = (l₀ + 1) + (K - (l₀ + 1)) := by omega
    conv_lhs => rw [hK, List.range_add, List.map_append, List.sum_append]
    have hz : ((List.range (K - (l₀ + 1))).map (fun i => (l₀ + 1) + i)).map f =
        (List.range (K - (l₀ + 1))).map (fun _ => 0) := by
      rw [List.map_map]; apply List.map_congr_left
      intro i hi; simp [hzero ((l₀ + 1) + i) (by omega) (by have := List.mem_range.mp hi; omega)]
    rw [hz, List.range_succ, List.map_append, List.sum_append]
    simp
  rw [hsplit]
  obtain ⟨h1, h2⟩ := list_sum_prefix_four l₀ l₀ (Nat.le_refl _) f (fun l h => hle l (by omega)) (fun l h1 h2 => by omega)
  exact ⟨by omega, fun heq => ⟨by omega, h2 (by omega)⟩⟩

private theorem exactMetaPeArr_le (k : Nat) (r : Nat) :
    (k ≤ r * 42 + 6 → exactMetaPeArr k ≤ 2 * r) ∧
    (k ≤ r * 42 + 40 → exactMetaPeArr k ≤ 2 * r + 1) ∧
    (2 * r < exactMetaPeArr k → r * 42 + 6 < k) ∧
    (2 * r + 1 < exactMetaPeArr k → r * 42 + 40 < k) := by
  unfold exactMetaPeArr
  refine ⟨fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_⟩ <;> (split_ifs at h ⊢ <;> omega)

private theorem exactMetaGridArr_bounds (k : Nat) (r : Nat) :
    (k ≤ r * 42 + 9 → exactMetaGridArr k ≤ 3 * r) ∧
    (k ≤ r * 42 + 31 → exactMetaGridArr k ≤ 3 * r + 1) ∧
    (k ≤ r * 42 + 38 → exactMetaGridArr k ≤ 3 * r + 2) ∧
    (3 * r < exactMetaGridArr k → r * 42 + 9 < k) ∧
    (3 * r + 1 < exactMetaGridArr k → r * 42 + 31 < k) ∧
    (3 * r + 2 < exactMetaGridArr k → r * 42 + 38 < k) := by
  unfold exactMetaGridArr
  refine ⟨fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_⟩ <;>
    (split_ifs at h ⊢ <;> omega)

private theorem exactPushGridArr_bounds (k : Nat) (r : Nat) :
    (k ≤ r * 26 + 1 → exactPushGridArr k ≤ 3 * r) ∧
    (k ≤ r * 26 + 17 → exactPushGridArr k ≤ 3 * r + 1) ∧
    (k ≤ r * 26 + 24 → exactPushGridArr k ≤ 3 * r + 2) ∧
    (3 * r < exactPushGridArr k → r * 26 + 1 < k) ∧
    (3 * r + 1 < exactPushGridArr k → r * 26 + 17 < k) ∧
    (3 * r + 2 < exactPushGridArr k → r * 26 + 24 < k) := by
  unfold exactPushGridArr
  refine ⟨fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_⟩ <;>
    (split_ifs at h ⊢ <;> omega)

private theorem peBar_all_le_open {g : ExactGhost} (l : Nat)
    (hle : ∀ r : Fin 4, g.mEmit r ≤ l * 42 + 7) :
    ∀ r : Fin 4, exactMetaPeArr (g.mEmit r) ≤ 2 * l + 1 := by
  intro r; have := hle r; exact (exactMetaPeArr_le _ l).2.1 (by omega)

private theorem peBar_all_le_close {g : ExactGhost} (l : Nat)
    (hle : ∀ r : Fin 4, g.mEmit r ≤ l * 42 + 41) :
    ∀ r : Fin 4, exactMetaPeArr (g.mEmit r) ≤ 2 * l + 2 := by
  intro r; have := hle r; unfold exactMetaPeArr; split_ifs <;> omega

private theorem peBar_sync_open {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    (l : Nat) (hcnt : (2 * l + 1) * 4 ≤ exactPeBarCount g) :
    ∀ r₂ : Fin 4, l * 42 + 6 < g.mEmit r₂ := by
  by_cases hex : ∃ r₁ : Fin 4, l * 42 + 7 < g.mEmit r₁
  · obtain ⟨r₁, hr₁⟩ := hex
    exact fun r₂ => (inv.ordPeOpen l r₁ r₂ hr₁).1
  · push Not at hex
    have hub : ∀ r₁ : Fin 4, exactMetaPeArr (g.mEmit r₁) ≤ 2 * l + 1 := fun r₁ =>
      (exactMetaPeArr_le _ l).2.1 (by have := hex r₁; omega)
    have h0 := hub 0; have h1 := hub 1; have h2 := hub 2; have h3 := hub 3
    unfold exactPeBarCount at hcnt
    intro r₂
    have hge : 2 * l + 1 ≤ exactMetaPeArr (g.mEmit r₂) := by
      rcases fin4_cases r₂ with rfl | rfl | rfl | rfl <;> omega
    exact (exactMetaPeArr_le _ l).2.2.1 (by omega)

private theorem peBar_sync_close {K reach p w init g s} (inv : ExactInv K reach p w init g s)
    (l : Nat) (hcnt : (2 * l + 2) * 4 ≤ exactPeBarCount g) :
    ∀ r₂ : Fin 4, l * 42 + 40 < g.mEmit r₂ := by
  by_cases hex : ∃ r₁ : Fin 4, l * 42 + 41 < g.mEmit r₁
  · obtain ⟨r₁, hr₁⟩ := hex
    exact fun r₂ => (inv.ordPeClose l r₁ r₂ hr₁).1
  · push Not at hex
    have hub : ∀ r₁ : Fin 4, exactMetaPeArr (g.mEmit r₁) ≤ 2 * l + 2 := fun r₁ => by
      have := hex r₁; unfold exactMetaPeArr; split_ifs <;> omega
    have h0 := hub 0; have h1 := hub 1; have h2 := hub 2; have h3 := hub 3
    unfold exactPeBarCount at hcnt
    intro r₂
    have hge : 2 * l + 2 ≤ exactMetaPeArr (g.mEmit r₂) := by
      rcases fin4_cases r₂ with rfl | rfl | rfl | rfl <;> omega
    exact (exactMetaPeArr_le _ l).2.2.2 (by omega)

private theorem gr1_sync_m {K reach p w init g s} (_inv : ExactInv K reach p w init g s)
    (l : Nat) (r : Fin 4) (hm : g.mEmit r = l * 42 + 10)
    (hcnt : (3 * l + 1) * 2 ≤ exactGridBarCount g r) :
    l * 26 + 1 < g.pEmit r := by
  have hmArr : exactMetaGridArr (g.mEmit r) = 3 * l + 1 := by
    rw [hm]; unfold exactMetaGridArr; simp [show (l * 42 + 10) / 42 = l by omega, show (l * 42 + 10) % 42 = 10 by omega]
  unfold exactGridBarCount at hcnt
  exact (exactPushGridArr_bounds _ l).2.2.2.1 (by omega)

private theorem gr2_sync_m {K reach p w init g s} (_inv : ExactInv K reach p w init g s)
    (l : Nat) (r : Fin 4) (hm : g.mEmit r = l * 42 + 32)
    (hcnt : (3 * l + 2) * 2 ≤ exactGridBarCount g r) :
    l * 26 + 17 < g.pEmit r := by
  have hmArr : exactMetaGridArr (g.mEmit r) = 3 * l + 2 := by
    rw [hm]; unfold exactMetaGridArr; simp [show (l * 42 + 32) / 42 = l by omega, show (l * 42 + 32) % 42 = 32 by omega]
  unfold exactGridBarCount at hcnt
  exact (exactPushGridArr_bounds _ l).2.2.2.2.1 (by omega)

private theorem gr3_sync_m {K reach p w init g s} (_inv : ExactInv K reach p w init g s)
    (l : Nat) (r : Fin 4) (hm : g.mEmit r = l * 42 + 39)
    (hcnt : (3 * l + 3) * 2 ≤ exactGridBarCount g r) :
    l * 26 + 24 < g.pEmit r := by
  have hmArr : exactMetaGridArr (g.mEmit r) = 3 * l + 3 := by
    rw [hm]; unfold exactMetaGridArr; simp [show (l * 42 + 39) / 42 = l by omega, show (l * 42 + 39) % 42 = 39 by omega]
  unfold exactGridBarCount at hcnt
  exact (exactPushGridArr_bounds _ l).2.2.2.2.2 (by omega)

private theorem gr1_sync_p {K reach p w init g s} (_inv : ExactInv K reach p w init g s)
    (l : Nat) (r : Fin 4) (hp : g.pEmit r = l * 26 + 2)
    (hcnt : (3 * l + 1) * 2 ≤ exactGridBarCount g r) :
    l * 42 + 9 < g.mEmit r := by
  have hpArr : exactPushGridArr (g.pEmit r) = 3 * l + 1 := by
    rw [hp]; unfold exactPushGridArr; simp [show (l * 26 + 2) / 26 = l by omega, show (l * 26 + 2) % 26 = 2 by omega]
  unfold exactGridBarCount at hcnt
  exact (exactMetaGridArr_bounds _ l).2.2.2.1 (by omega)

private theorem gr2_sync_p {K reach p w init g s} (_inv : ExactInv K reach p w init g s)
    (l : Nat) (r : Fin 4) (hp : g.pEmit r = l * 26 + 18)
    (hcnt : (3 * l + 2) * 2 ≤ exactGridBarCount g r) :
    l * 42 + 31 < g.mEmit r := by
  have hpArr : exactPushGridArr (g.pEmit r) = 3 * l + 2 := by
    rw [hp]; unfold exactPushGridArr; simp [show (l * 26 + 18) / 26 = l by omega, show (l * 26 + 18) % 26 = 18 by omega]
  unfold exactGridBarCount at hcnt
  exact (exactMetaGridArr_bounds _ l).2.2.2.2.1 (by omega)

private theorem gr3_sync_p {K reach p w init g s} (_inv : ExactInv K reach p w init g s)
    (l : Nat) (r : Fin 4) (hp : g.pEmit r = l * 26 + 25)
    (hcnt : (3 * l + 3) * 2 ≤ exactGridBarCount g r) :
    l * 42 + 38 < g.mEmit r := by
  have hpArr : exactPushGridArr (g.pEmit r) = 3 * l + 3 := by
    rw [hp]; unfold exactPushGridArr; simp [show (l * 26 + 25) / 26 = l by omega, show (l * 26 + 25) % 26 = 25 by omega]
  unfold exactGridBarCount at hcnt
  exact (exactMetaGridArr_bounds _ l).2.2.2.2.2 (by omega)

/-! ### Memory foldl & `CellWrites` helpers for `step.deliver` -/

private theorem foldl_put_other (w : CellWrites) (xs : List (Addr × MemCell)) (σ : DistState)
    {q : Addr} (hq : ∀ pv ∈ xs, pv.1 ≠ q) :
    (xs.foldl (fun acc pv => w.put acc pv.1 pv.2) σ).cell q = σ.cell q := by
  induction xs generalizing σ with
  | nil => rfl
  | cons pv rest ih =>
    rw [List.foldl_cons, ih _ (fun pv' h => hq pv' (List.mem_cons_of_mem _ h)),
      w.read_other _ _ _ _ (Ne.symm (hq pv List.mem_cons_self))]

private theorem foldl_put_nodup_mem (w : CellWrites) (xs : List (Addr × MemCell)) (σ : DistState)
    (hnd : (xs.map Prod.fst).Nodup) {p : Addr} {v : MemCell} (hmem : (p, v) ∈ xs) :
    (xs.foldl (fun acc pv => w.put acc pv.1 pv.2) σ).cell p = v := by
  induction xs generalizing σ with
  | nil => cases hmem
  | cons pv rest ih =>
    rw [List.map_cons, List.nodup_cons] at hnd
    rcases List.mem_cons.mp hmem with rfl | hrest
    · rw [List.foldl_cons, foldl_put_other w rest _ (fun pv' h' heq =>
        hnd.1 (List.mem_map.mpr ⟨pv', h', heq⟩)), w.read_same]
    · rw [List.foldl_cons]; exact ih _ hnd.2 hrest

private theorem zip_map_fst_nodup {α β : Type _} (as : List α) (bs : List β) (hlen : as.length = bs.length)
    (hnd : as.Nodup) : ((as.zip bs).map Prod.fst).Nodup := by
  rw [List.map_fst_zip (Nat.le_of_eq hlen)]; exact hnd

private theorem zip_map_mem_iff {α β : Type _} {f : Nat → α} {g : Nat → β} {n : Nat} {a : α} {b : β} :
    (a, b) ∈ ((List.range n).map f).zip ((List.range n).map g) ↔ ∃ k < n, f k = a ∧ g k = b := by
  rw [List.zip_map, List.mem_map]
  constructor
  · rintro ⟨⟨k₁, k₂⟩, hzip, hpair⟩
    have hdiag : ∀ m, ∀ x ∈ (List.range m).zip (List.range m), x.1 = x.2 ∧ x.1 < m := by
      intro m
      induction m with
      | zero => simp
      | succ m ih =>
        intro x hx
        rw [List.range_succ, List.zip_append (by simp)] at hx
        rcases List.mem_append.mp hx with h1 | h2
        · obtain ⟨heq, hlt⟩ := ih x h1; exact ⟨heq, by omega⟩
        · simp at h2; subst h2; exact ⟨rfl, by omega⟩
    obtain ⟨heq, hlt⟩ := hdiag n (k₁, k₂) hzip
    dsimp only at heq hlt; subst heq
    have hpair' : (f k₁, g k₁) = (a, b) := hpair
    exact ⟨k₁, hlt, Prod.mk.inj hpair'⟩
  · rintro ⟨k, hk, rfl, rfl⟩
    have hmem : (k, k) ∈ (List.range n).zip (List.range n) := by
      rw [List.mem_iff_getElem]
      refine ⟨k, by simp [hk], by simp⟩
    exact ⟨(k, k), hmem, rfl⟩

private theorem exact_bumpMem_other (w : CellWrites) (σ : DistState) (b : Bump) (old : Nat)
    {q : Addr} (hne : ∀ p, b.counter = .word p → p ≠ q) :
    (bumpMem w σ b old).cell q = σ.cell q := by
  unfold bumpMem
  cases hc : b.counter with
  | word p => exact w.read_other _ _ _ _ (Ne.symm (hne p hc))
  | _ => rfl

private theorem exact_bumpMem_word (w : CellWrites) (σ : DistState) (p : Addr) (op : SignalOp)
    (amt : Nat) (m : Mode) (old : Nat) :
    (bumpMem w σ ⟨.word p, op, amt, m⟩ old).cell p =
      .of .nat (match op with | .add => old + amt | .set => amt) := by
  cases op <;> simp [bumpMem, SignalOp.apply, w.read_same]

private theorem metaDelivInLaunch_update (g : ExactGhost) (d s0 : Fin 4) (l : Nat) (k : Fin 2)
    (hfalse : g.deliv (metaTag l s0 d k) = false) :
    metaDelivInLaunch
      { g with deliv := Function.update g.deliv (metaTag l s0 d k) true } d l =
      metaDelivInLaunch g d l + 1 := by
  unfold metaDelivInLaunch eb2n
  rcases fin4_cases s0 with rfl | rfl | rfl | rfl <;> rcases fin2_cases k with rfl | rfl <;>
    simp only [metaTag, ↓reduceIte, show (1 : Fin 2) ≠ 0 by decide] at hfalse ⊢ <;>
    simp [Function.update, hfalse,
      show (0 : Fin 4) ≠ 1 by decide, show (0 : Fin 4) ≠ 2 by decide, show (0 : Fin 4) ≠ 3 by decide,
      show (1 : Fin 4) ≠ 0 by decide, show (1 : Fin 4) ≠ 2 by decide, show (1 : Fin 4) ≠ 3 by decide,
      show (2 : Fin 4) ≠ 0 by decide, show (2 : Fin 4) ≠ 1 by decide, show (2 : Fin 4) ≠ 3 by decide,
      show (3 : Fin 4) ≠ 0 by decide, show (3 : Fin 4) ≠ 1 by decide, show (3 : Fin 4) ≠ 2 by decide] <;>
    omega

private theorem metaDelivInLaunch_update_other (g : ExactGhost) (d : Fin 4) (l : Nat) (tag : TxTag)
    (hne : ∀ s0 : Fin 4, ∀ k : Fin 2, tag ≠ metaTag l s0 d k) :
    metaDelivInLaunch { g with deliv := Function.update g.deliv tag true } d l =
      metaDelivInLaunch g d l := by
  unfold metaDelivInLaunch
  have h00 : tag ≠ .split l 0 d := by simpa [metaTag] using hne 0 0
  have h01 : tag ≠ .offset l 0 d := by simpa [metaTag] using hne 0 1
  have h10 : tag ≠ .split l 1 d := by simpa [metaTag] using hne 1 0
  have h11 : tag ≠ .offset l 1 d := by simpa [metaTag] using hne 1 1
  have h20 : tag ≠ .split l 2 d := by simpa [metaTag] using hne 2 0
  have h21 : tag ≠ .offset l 2 d := by simpa [metaTag] using hne 2 1
  have h30 : tag ≠ .split l 3 d := by simpa [metaTag] using hne 3 0
  have h31 : tag ≠ .offset l 3 d := by simpa [metaTag] using hne 3 1
  simp [Function.update, Ne.symm h00, Ne.symm h01, Ne.symm h10, Ne.symm h11,
    Ne.symm h20, Ne.symm h21, Ne.symm h30, Ne.symm h31]

private theorem exactPushDelivSum_update {K : Nat} (g : ExactGhost) {l : Nat} (hl : l < K)
    (s d : Fin 4) (hfalse : g.deliv (.data l s d) = false) :
    exactPushDelivSum K { g with deliv := Function.update g.deliv (.data l s d) true } s =
      exactPushDelivSum K g s + 1 := by
  unfold exactPushDelivSum
  have hmap : ((List.range K).map fun l' =>
      eb2n (Function.update g.deliv (.data l s d) true (.data l' s 0)) +
      eb2n (Function.update g.deliv (.data l s d) true (.data l' s 1)) +
      eb2n (Function.update g.deliv (.data l s d) true (.data l' s 2)) +
      eb2n (Function.update g.deliv (.data l s d) true (.data l' s 3))) =
    (List.range K).map fun l' =>
      if l' = l then
        (eb2n (g.deliv (.data l' s 0)) + eb2n (g.deliv (.data l' s 1)) +
         eb2n (g.deliv (.data l' s 2)) + eb2n (g.deliv (.data l' s 3))) + 1
      else
        eb2n (g.deliv (.data l' s 0)) + eb2n (g.deliv (.data l' s 1)) +
        eb2n (g.deliv (.data l' s 2)) + eb2n (g.deliv (.data l' s 3)) := by
    apply List.map_congr_left; intro l' _
    by_cases hll : l' = l
    · subst hll; rw [if_pos rfl]
      rcases fin4_cases d with rfl | rfl | rfl | rfl <;> simp [Function.update, eb2n, hfalse,
        show (0 : Fin 4) ≠ 1 by decide, show (0 : Fin 4) ≠ 2 by decide, show (0 : Fin 4) ≠ 3 by decide,
        show (1 : Fin 4) ≠ 0 by decide, show (1 : Fin 4) ≠ 2 by decide, show (1 : Fin 4) ≠ 3 by decide,
        show (2 : Fin 4) ≠ 0 by decide, show (2 : Fin 4) ≠ 1 by decide, show (2 : Fin 4) ≠ 3 by decide,
        show (3 : Fin 4) ≠ 0 by decide, show (3 : Fin 4) ≠ 1 by decide, show (3 : Fin 4) ≠ 2 by decide] <;>
      omega
    · rw [if_neg hll]
      simp [Function.update, hll]
  rw [hmap, list_sum_map_update_nat _ l hl 1]

private theorem metaDelivInLaunch_congr {g₁ g₂ : ExactGhost} {d : Fin 4} {l : Nat}
    (h : g₁.deliv = g₂.deliv) : metaDelivInLaunch g₁ d l = metaDelivInLaunch g₂ d l := by
  unfold metaDelivInLaunch; rw [h]

private theorem exactPushDelivSum_congr {K : Nat} {g₁ g₂ : ExactGhost} {s : Fin 4}
    (h : g₁.deliv = g₂.deliv) : exactPushDelivSum K g₁ s = exactPushDelivSum K g₂ s := by
  unfold exactPushDelivSum; rw [h]

private theorem exactFwdDelivSum_congr {K : Nat} {g₁ g₂ : ExactGhost} {rl : Fin 4}
    (h : g₁.deliv = g₂.deliv) : exactFwdDelivSum K g₁ rl = exactFwdDelivSum K g₂ rl := by
  unfold exactFwdDelivSum; rw [h]

private theorem exactPushDelivSum_update_other {K : Nat} (g : ExactGhost) (s : Fin 4) (tag : TxTag)
    (hne : ∀ l d, tag ≠ .data l s d) :
    exactPushDelivSum K { g with deliv := Function.update g.deliv tag true } s =
      exactPushDelivSum K g s := by
  unfold exactPushDelivSum
  congr 1; apply List.map_congr_left; intro l _
  simp [Function.update, Ne.symm (hne l 0), Ne.symm (hne l 1), Ne.symm (hne l 2), Ne.symm (hne l 3)]

private theorem exactFwdDelivSum_update {K : Nat} (g : ExactGhost) {l : Nat} (hl : l < K)
    (s d : Fin 4) (hfalse : g.deliv (.fwd l s d) = false) :
    exactFwdDelivSum K { g with deliv := Function.update g.deliv (.fwd l s d) true } (relayOf s (nodeOf d)) =
      exactFwdDelivSum K g (relayOf s (nodeOf d)) + 1 := by
  unfold exactFwdDelivSum
  dsimp only
  have hmap : ((List.range K).map fun l' =>
      eb2n (Function.update g.deliv (.fwd l s d) true (.fwd l' (rankOf 0 (localRankOf (relayOf s (nodeOf d)))) (rankOf (nodeOf (relayOf s (nodeOf d))) 0))) +
      eb2n (Function.update g.deliv (.fwd l s d) true (.fwd l' (rankOf 1 (localRankOf (relayOf s (nodeOf d)))) (rankOf (nodeOf (relayOf s (nodeOf d))) 0))) +
      eb2n (Function.update g.deliv (.fwd l s d) true (.fwd l' (rankOf 0 (localRankOf (relayOf s (nodeOf d)))) (rankOf (nodeOf (relayOf s (nodeOf d))) 1))) +
      eb2n (Function.update g.deliv (.fwd l s d) true (.fwd l' (rankOf 1 (localRankOf (relayOf s (nodeOf d)))) (rankOf (nodeOf (relayOf s (nodeOf d))) 1)))) =
    (List.range K).map fun l' =>
      if l' = l then
        (eb2n (g.deliv (.fwd l' (rankOf 0 (localRankOf (relayOf s (nodeOf d)))) (rankOf (nodeOf (relayOf s (nodeOf d))) 0))) +
         eb2n (g.deliv (.fwd l' (rankOf 1 (localRankOf (relayOf s (nodeOf d)))) (rankOf (nodeOf (relayOf s (nodeOf d))) 0))) +
         eb2n (g.deliv (.fwd l' (rankOf 0 (localRankOf (relayOf s (nodeOf d)))) (rankOf (nodeOf (relayOf s (nodeOf d))) 1))) +
         eb2n (g.deliv (.fwd l' (rankOf 1 (localRankOf (relayOf s (nodeOf d)))) (rankOf (nodeOf (relayOf s (nodeOf d))) 1)))) + 1
      else
        eb2n (g.deliv (.fwd l' (rankOf 0 (localRankOf (relayOf s (nodeOf d)))) (rankOf (nodeOf (relayOf s (nodeOf d))) 0))) +
        eb2n (g.deliv (.fwd l' (rankOf 1 (localRankOf (relayOf s (nodeOf d)))) (rankOf (nodeOf (relayOf s (nodeOf d))) 0))) +
        eb2n (g.deliv (.fwd l' (rankOf 0 (localRankOf (relayOf s (nodeOf d)))) (rankOf (nodeOf (relayOf s (nodeOf d))) 1))) +
        eb2n (g.deliv (.fwd l' (rankOf 1 (localRankOf (relayOf s (nodeOf d)))) (rankOf (nodeOf (relayOf s (nodeOf d))) 1))) := by
    apply List.map_congr_left; intro l' _
    by_cases hll : l' = l
    · subst hll; rw [if_pos rfl]
      fin_cases s <;> fin_cases d <;>
        simp [relayOf, nodeOf, localRankOf, rankOf, Function.update, eb2n] at hfalse ⊢ <;>
        simp [hfalse] <;> omega
    · rw [if_neg hll]
      simp [Function.update, hll]
  rw [hmap, list_sum_map_update_nat _ l hl 1]

private theorem exactFwdDelivSum_update_other {K : Nat} (g : ExactGhost) (rl : Fin 4) (tag : TxTag)
    (hne : ∀ l s d, relayOf s (nodeOf d) = rl → tag ≠ .fwd l s d) :
    exactFwdDelivSum K { g with deliv := Function.update g.deliv tag true } rl =
      exactFwdDelivSum K g rl := by
  unfold exactFwdDelivSum
  dsimp only
  congr 1; apply List.map_congr_left; intro l _
  have h1 : tag ≠ .fwd l (rankOf 0 (localRankOf rl)) (rankOf (nodeOf rl) 0) :=
    hne l _ _ (by simp [relayOf])
  have h2 : tag ≠ .fwd l (rankOf 1 (localRankOf rl)) (rankOf (nodeOf rl) 0) :=
    hne l _ _ (by simp [relayOf])
  have h3 : tag ≠ .fwd l (rankOf 0 (localRankOf rl)) (rankOf (nodeOf rl) 1) :=
    hne l _ _ (by simp [relayOf])
  have h4 : tag ≠ .fwd l (rankOf 1 (localRankOf rl)) (rankOf (nodeOf rl) 1) :=
    hne l _ _ (by simp [relayOf])
  simp [Function.update, Ne.symm h1, Ne.symm h2, Ne.symm h3, Ne.symm h4]

/-! ## 4. Initial Invariant & Step Preservation (`exactInv_init`, `exactInv_step`, `exactInv_run`) -/

theorem exactInv_init (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    {init : DistState} (hinit : ValidInit p init) :
    ExactInv K reach p w init ExactGhost.init ((sourceExactRepLaunch K reach p w).initial init) where
  mBounds _ := ⟨Nat.le_refl _, by simp [ExactGhost.init], Nat.zero_le _⟩
  pBounds _ := ⟨Nat.le_refl _, by simp [ExactGhost.init], Nat.zero_le _⟩
  pcMeta r := Or.inl ⟨rfl, by simp [Launch.initial, sourceExactRepLaunch, sourceExactLaunch, agentRole_metaCta, ExactGhost.init]⟩
  pcPush r := Or.inl ⟨rfl, by simp [Launch.initial, sourceExactRepLaunch, sourceExactLaunch, agentRole_pushCta, ExactGhost.init]⟩
  pcNone a ha := by simp [Launch.initial, sourceExactRepLaunch, sourceExactLaunch, ha]
  mSegAt _ _ h := absurd h (Nat.not_lt_zero _)
  mEmitAt _ _ h := absurd h (Nat.not_lt_zero _)
  pSegAt _ _ h := absurd h (Nat.not_lt_zero _)
  pEmitAt _ _ h := absurd h (Nat.not_lt_zero _)
  delivAt _ h := by cases h
  mMono _ := ⟨fun _ h => absurd h (Nat.not_lt_zero _), fun _ h => absurd h (Nat.not_lt_zero _)⟩
  pMono _ := ⟨fun _ h => absurd h (Nat.not_lt_zero _), fun _ h => absurd h (Nat.not_lt_zero _)⟩
  histExhaust _ _ h := by simp [Launch.initial] at h
  pendingAll _ h := by simp [Launch.initial] at h
  pendingOfTag tag _ hti _ := by cases tag <;> simp [exactTagInit, ExactGhost.init] at hti
  pendingNodup _ _ _ _ _ h := by simp [Launch.initial] at h
  cntPeBar := by simp [Launch.initial, Machine.trace, Counter.value, Launch.initialCount, sourceExactRepLaunch, sourceExactLaunch, peBar, exactPeBarCount, exactMetaPeArr, ExactGhost.init]
  cntGridBar r := by simp [Launch.initial, Machine.trace, Counter.value, Launch.initialCount, sourceExactRepLaunch, sourceExactLaunch, gridBar, exactGridBarCount, exactMetaGridArr, exactPushGridArr, ExactGhost.init]
  cntPushDeliv r := by simp [Launch.initial, Machine.trace, Counter.value, Launch.initialCount, sourceExactRepLaunch, sourceExactLaunch, ExactGhost.init]
  cntFwdDeliv r := by simp [Launch.initial, Machine.trace, Counter.value, Launch.initialCount, sourceExactRepLaunch, sourceExactLaunch, ExactGhost.init]
  pushDelivEq r := by simp [ExactGhost.init, exactPushDelivSum, eb2n]
  fwdDelivEq r := by simp [ExactGhost.init, exactFwdDelivSum, eb2n]
  ordPeOpen _ _ _ h := absurd h (Nat.not_lt_zero _)
  ordPeClose _ _ _ h := absurd h (Nat.not_lt_zero _)
  ordGr1M _ _ h := absurd h (Nat.not_lt_zero _)
  ordGr1P _ _ h := absurd h (Nat.not_lt_zero _)
  ordGr2M _ _ h := absurd h (Nat.not_lt_zero _)
  ordGr2P _ _ h := absurd h (Nat.not_lt_zero _)
  ordGr3M _ _ h := absurd h (Nat.not_lt_zero _)
  ordGr3P _ _ h := absurd h (Nat.not_lt_zero _)
  ordC3MetaWait _ _ _ _ h := absurd h (Nat.not_lt_zero _)
  ordC14MetaWaitP _ _ _ _ h := absurd h (Nat.not_lt_zero _)
  ordPushQuiet0 _ _ _ _ h := absurd h (Nat.not_lt_zero _)
  ordPushQuiet1 _ _ _ _ h := absurd h (Nat.not_lt_zero _)
  ordRelayWait _ _ _ h := absurd h (Nat.not_lt_zero _)
  ordFwdQuiet _ _ _ _ h := absurd h (Nat.not_lt_zero _)
  ordFwdWaitM _ _ _ h := absurd h (Nat.not_lt_zero _)
  ordFwdWaitP _ _ _ h := absurd h (Nat.not_lt_zero _)
  memMetaSig _ := by simp [ExactGhost.init, metaZeroCnt, Launch.initial]
  relayLockstep _ _ := by simp [ExactGhost.init, relayZeroCnt, exactRelayBumpCnt]
  memRelaySig _ _ := by simp [ExactGhost.init, relayZeroCnt, Launch.initial]
  fwdLockstep _ _ := by simp [ExactGhost.init, fwdZeroCnt, exactFwdBumpCnt]
  memFwdSig _ _ := by simp [ExactGhost.init, fwdZeroCnt, Launch.initial]
  memInSplits s0 d := hinit s0 d
  memInput _ _ := rfl
  memPerNodeOff _ _ h := absurd h (Nat.not_lt_zero _)
  memInOff _ _ h := absurd h (Nat.not_lt_zero _)
  memRecvSplits _ _ _ h := by cases h
  memRecvOffsets _ _ _ h := by cases h
  memOutSplits _ _ h := absurd h (Nat.not_lt_zero _)
  memOutOff _ _ h := absurd h (Nat.not_lt_zero _)
  memRelayData _ _ _ _ _ h := by cases h
  memRecvData _ _ _ _ _ h := by cases h
  memOutputData _ _ _ _ h := by rcases h with ⟨_, h⟩ | ⟨_, h⟩ <;> exact absurd h (Nat.not_lt_zero _)
  memFrame _ _ := rfl

private theorem seg_reads_writes_indep_meta (p : Params) (r : Fin 4) (l : Nat) (s : Fin 42) (σ₁ σ₂ : DistState) :
    (exactMetaRepStep p r l s).seg.reads σ₁ = (exactMetaRepStep p r l s).seg.reads σ₂ ∧
    (exactMetaRepStep p r l s).seg.writes σ₁ = (exactMetaRepStep p r l s).seg.writes σ₂ := by
  rw [exactMetaStep_seg_eq]
  split_ifs <;> exact ⟨rfl, rfl⟩

private theorem seg_reads_writes_indep_push (p : Params) (r : Fin 4) (l : Nat) (s : Fin 26) (σ₁ σ₂ : DistState) :
    (exactPushRepStep p r l s).seg.reads σ₁ = (exactPushRepStep p r l s).seg.reads σ₂ ∧
    (exactPushRepStep p r l s).seg.writes σ₁ = (exactPushRepStep p r l s).seg.writes σ₂ := by
  rw [exactPushStep_seg_eq]
  split_ifs <;> exact ⟨rfl, rfl⟩

private theorem getElem?_append_of_lt {α : Type _} {xs : List α} {x : α} {i : Nat} (hi : i < xs.length) :
    (xs ++ [x])[i]? = xs[i]? := by
  rw [List.getElem?_append_left hi]

private theorem getElem?_append_self {α : Type _} {xs : List α} {x : α} :
    (xs ++ [x])[xs.length]? = some x := by
  rw [List.getElem?_append_right (Nat.le_refl _)]; simp

private theorem exactMetaPeArr_succ_eq (k : Nat) :
    exactMetaPeArr (k + 1) = exactMetaPeArr k + if k % 42 = 6 ∨ k % 42 = 40 then 1 else 0 := by
  unfold exactMetaPeArr
  have h1 : (k + 1) / 42 = if k % 42 = 41 then k / 42 + 1 else k / 42 := by split_ifs <;> omega
  have h2 : (k + 1) % 42 = if k % 42 = 41 then 0 else k % 42 + 1 := by split_ifs <;> omega
  rw [h1, h2]; split_ifs <;> omega

private theorem exactMetaGridArr_succ_eq (k : Nat) :
    exactMetaGridArr (k + 1) = exactMetaGridArr k + if k % 42 = 9 ∨ k % 42 = 31 ∨ k % 42 = 38 then 1 else 0 := by
  unfold exactMetaGridArr
  have h1 : (k + 1) / 42 = if k % 42 = 41 then k / 42 + 1 else k / 42 := by split_ifs <;> omega
  have h2 : (k + 1) % 42 = if k % 42 = 41 then 0 else k % 42 + 1 := by split_ifs <;> omega
  rw [h1, h2]; split_ifs <;> omega

private theorem exactPushGridArr_succ_eq (k : Nat) :
    exactPushGridArr (k + 1) = exactPushGridArr k + if k % 26 = 1 ∨ k % 26 = 17 ∨ k % 26 = 24 then 1 else 0 := by
  unfold exactPushGridArr
  have h1 : (k + 1) / 26 = if k % 26 = 25 then k / 26 + 1 else k / 26 := by split_ifs <;> omega
  have h2 : (k + 1) % 26 = if k % 26 = 25 then 0 else k % 26 + 1 := by split_ifs <;> omega
  rw [h1, h2]; split_ifs <;> omega

private theorem metaZeroCnt_succ (k : Nat) :
    metaZeroCnt (k + 1) = metaZeroCnt k + if k % 42 = 0 then 1 else 0 := by
  unfold metaZeroCnt
  have h1 : (k + 1) / 42 = if k % 42 = 41 then k / 42 + 1 else k / 42 := by split_ifs <;> omega
  have h2 : (k + 1) % 42 = if k % 42 = 41 then 0 else k % 42 + 1 := by split_ifs <;> omega
  rw [h1, h2]; split_ifs <;> omega

private theorem relayZeroCnt_succ (k : Nat) (sn : Fin 2) :
    relayZeroCnt (k + 1) sn = relayZeroCnt k sn + if k % 42 = 1 + sn.val then 1 else 0 := by
  unfold relayZeroCnt
  have h1 : (k + 1) / 42 = if k % 42 = 41 then k / 42 + 1 else k / 42 := by split_ifs <;> omega
  have h2 : (k + 1) % 42 = if k % 42 = 41 then 0 else k % 42 + 1 := by split_ifs <;> omega
  rw [h1, h2]; fin_cases sn <;> (split_ifs <;> omega)

private theorem fwdZeroCnt_succ (k : Nat) (lr : Fin 2) :
    fwdZeroCnt (k + 1) lr = fwdZeroCnt k lr + if k % 42 = 3 + lr.val then 1 else 0 := by
  unfold fwdZeroCnt
  have h1 : (k + 1) / 42 = if k % 42 = 41 then k / 42 + 1 else k / 42 := by split_ifs <;> omega
  have h2 : (k + 1) % 42 = if k % 42 = 41 then 0 else k % 42 + 1 := by split_ifs <;> omega
  rw [h1, h2]; fin_cases lr <;> (split_ifs <;> omega)

private theorem exactRelayBumpCnt_succ (k : Nat) (tn : Fin 2) :
    exactRelayBumpCnt (k + 1) tn = exactRelayBumpCnt k tn + if k % 26 = (if tn = 0 then 9 else 15) then 1 else 0 := by
  unfold exactRelayBumpCnt
  have h1 : (k + 1) / 26 = if k % 26 = 25 then k / 26 + 1 else k / 26 := by split_ifs <;> omega
  have h2 : (k + 1) % 26 = if k % 26 = 25 then 0 else k % 26 + 1 := by split_ifs <;> omega
  rw [h1, h2]; fin_cases tn <;> (split_ifs <;> omega)

private theorem exactFwdBumpCnt_succ (k : Nat) (dLr : Fin 2) :
    exactFwdBumpCnt (k + 1) dLr = exactFwdBumpCnt k dLr + if k % 42 = 28 + dLr.val then 1 else 0 := by
  unfold exactFwdBumpCnt
  have h1 : (k + 1) / 42 = if k % 42 = 41 then k / 42 + 1 else k / 42 := by split_ifs <;> omega
  have h2 : (k + 1) % 42 = if k % 42 = 41 then 0 else k % 42 + 1 := by split_ifs <;> omega
  rw [h1, h2]; fin_cases dLr <;> (split_ifs <;> omega)

private def bumpPushDelivCnt (f : Fin 4 → Nat) : TxTag → (Fin 4 → Nat)
  | .data _ s0 _ => Function.update f s0 (f s0 + 1)
  | _ => f

private def bumpFwdDelivCnt (f : Fin 4 → Nat) : TxTag → (Fin 4 → Nat)
  | .fwd _ s0 d => Function.update f (relayOf s0 (nodeOf d)) (f (relayOf s0 (nodeOf d)) + 1)
  | _ => f

private noncomputable def delivMemSpec (p : Params) (init σ : DistState) (g : ExactGhost)
    (tag : TxTag) (q : Addr) : MemCell :=
  match tag with
  | .split l s0 d =>
    if q = metaSigPad d then .of .nat (metaDelivInLaunch g d l + 1)
    else if q = exactRecvSplitsCell l d s0 then .of .nat (p.count s0 d)
    else σ.cell q
  | .offset l s0 d =>
    if q = metaSigPad d then .of .nat (metaDelivInLaunch g d l + 1)
    else if q = exactRecvOffsetsCell l d s0 then .of .nat (p.perNodeOffset s0 d)
    else σ.cell q
  | .data l s0 d =>
    if h : ∃ k < p.count s0 d * p.H, q = p.relayDataCell l s0 d k then
      init.cell (p.sendDataCell s0 d h.choose)
    else σ.cell q
  | .fwd l s0 d =>
    if h : ∃ k < p.count s0 d * p.H, q = p.recvDataCell l s0 d k then
      init.cell (p.sendDataCell s0 d h.choose)
    else σ.cell q

private theorem peBar_ne_gridBar' (r : Fin 4) : peBar ≠ gridBar r := by
  simp [peBar, gridBar]; omega

private theorem gridBar_inj' {r₁ r₂ : Fin 4} (h : gridBar r₁ = gridBar r₂) : r₁ = r₂ := by
  simp only [gridBar, Counter.rendezvous.injEq] at h
  exact Fin.ext (by omega)

private theorem fire_wait_extract {P} {l : Launch P} {s : Machine} {x : Emission} {m' pend' v}
    {c : Counter} {cmp : Cmp} {n : Nat} {mode : Mode}
    (hf : Fire l s x m' pend' v) (hev : x.event = .wait c cmp n mode) :
    ∃ old, s.count? l.initialCount c = some old ∧ cmp.holds old n := by
  cases hf <;> simp at hev
  rcases hev with ⟨rfl, rfl, rfl, rfl⟩
  exact ⟨_, ‹_›, ‹_›⟩

private theorem fire_mem_eq_of_bump_guard {P} {l : Launch P} {s : Machine} {x : Emission} {m' pend' v}
    (hf : Fire l s x m' pend' v) (q : Addr)
    (hdata : x.data = .noValue)
    (hnb : ∀ b, x.event = .bump b → b.counter ≠ .word q) :
    m'.cell q = s.mem.cell q := by
  cases hf with
  | load | fence | wait | initiate => rfl
  | store | update | discardAdd => cases hdata
  | bump a b old _ =>
    exact exact_bumpMem_other l.cells s.mem b old (fun p' hp' heq => by subst heq; exact hnb b rfl hp')

private theorem fire_bump_word_mem {P} {l : Launch P} {s : Machine} {x : Emission} {m' pend' v}
    {q : Addr} {op : SignalOp} {amt : Nat} {mode : Mode}
    (hf : Fire l s x m' pend' v) (hdata : x.data = .noValue)
    (hev : x.event = .bump ⟨.word q, op, amt, mode⟩) :
    ∃ old, (op = .add → s.count? l.initialCount (.word q) = some old) ∧
      m'.cell q = .of .nat (match op with | .add => old + amt | .set => amt) := by
  cases hf with
  | bump a b old read =>
    simp only [Event.bump.injEq] at hev
    cases hev
    cases op <;> exact ⟨old, read, exact_bumpMem_word l.cells s.mem q _ amt mode old⟩
  | discardAdd => cases hdata
  | load | store | update | fence | wait | initiate => simp at hev

private theorem fire_pending_eq_of_not_init {P} {l : Launch P} {s : Machine} {x : Emission} {m' pend' v}
    (hf : Fire l s x m' pend' v) (hni : ∀ tr, x.event ≠ .initiate tr) :
    pend' = s.pending := by
  cases hf with
  | load | store | update | fence | wait | bump | discardAdd => rfl
  | initiate _ tr _ => exact absurd rfl (hni tr)

private theorem fire_pending_eq_of_init {P} {l : Launch P} {s : Machine} {x : Emission} {m' pend' v}
    {tr : Transfer} (hf : Fire l s x m' pend' v) (hi : x.event = .initiate tr) (hnbi : tr.nbi = true) :
    pend' = ⟨x.actor, tr, s.history.length, none⟩ :: s.pending := by
  cases hf <;> simp at hi
  subst hi
  simp [hnbi]

private theorem exactPushRepStep_data (p : Params) (r : Fin 4) (l : Nat) (s : Fin 26) :
    (exactPushRepStep p r l s).emit.data = .noValue := by
  fin_cases s <;> rfl

private theorem exactPushRepStep_word_bump (p : Params) (r : Fin 4) (l : Nat) (s : Fin 26)
    (b : Bump) (hb : (exactPushRepStep p r l s).emit.event = .bump b) (q : Addr) (hq : b.counter = .word q) :
    ∃ tn : Fin 2, s.val = (if tn = 0 then 9 else 15) ∧ q = relaySigPad (relayOf r tn) (nodeOf r) := by
  fin_cases s <;> simp [exactPushRepStep, exactPushStep, exactPushStepKind, SourceExactFlags.repaired, mkStep] at hb
  all_goals subst hb; simp [gridBar] at hq
  · exact ⟨0, rfl, hq.symm⟩
  · exact ⟨1, rfl, hq.symm⟩

private theorem exactPushRepStep_not_deliv_bump (p : Params) (r : Fin 4) (l : Nat) (s : Fin 26)
    (a : Agent) (b : Bump) (hb : (exactPushRepStep p r l s).emit.event.bump? = some b) :
    b.counter ≠ .delivered a := by
  fin_cases s <;> simp [exactPushRepStep, exactPushStep, exactPushStepKind, SourceExactFlags.repaired, mkStep, Event.bump?] at hb
  all_goals subst hb; simp [gridBar, relaySigPad]

private theorem exactPushRepStep_gridBar_bump_amt (p : Params) (r : Fin 4) (l : Nat) (s : Fin 26) :
    (match (exactPushRepStep p r l s).emit.event.bump? with
     | some b => if b.counter = gridBar r then b.amount else 0
     | none => 0) = if s.val = 1 ∨ s.val = 17 ∨ s.val = 24 then 1 else 0 := by
  fin_cases s <;> simp [exactPushRepStep, exactPushStep, exactPushStepKind, SourceExactFlags.repaired, mkStep, Event.bump?, gridBar, relaySigPad]

private theorem exactPushRepStep_init_classify (p : Params) (r : Fin 4) (l : Nat) (s : Fin 26) :
    (∀ tr, (exactPushRepStep p r l s).emit.event ≠ .initiate tr) ∨
    (∃ d : Fin 4, (exactPushRepStep p r l s).emit.event = .initiate (dataPut l p r d) ∧
      exactTxInitStep (.data l r d) = l * 26 + s.val) := by
  fin_cases s <;> simp [exactPushRepStep, exactPushStep, exactPushStepKind, SourceExactFlags.repaired, mkStep]
  · exact ⟨rankOf 0 0, rfl, by simp [exactTxInitStep, nodeOf, localRankOf, rankOf]⟩
  · exact ⟨rankOf 0 1, rfl, by simp [exactTxInitStep, nodeOf, localRankOf, rankOf]⟩
  · exact ⟨rankOf 1 0, rfl, by simp [exactTxInitStep, nodeOf, localRankOf, rankOf]⟩
  · exact ⟨rankOf 1 1, rfl, by simp [exactTxInitStep, nodeOf, localRankOf, rankOf]⟩

private theorem exactMetaRepStep_data (p : Params) (r : Fin 4) (l : Nat) (s : Fin 42) :
    (exactMetaRepStep p r l s).emit.data = .noValue := by
  fin_cases s <;> rfl

private theorem exactMetaRepStep_word_bump (p : Params) (r : Fin 4) (l : Nat) (s : Fin 42)
    (b : Bump) (hb : (exactMetaRepStep p r l s).emit.event = .bump b) (q : Addr) (hq : b.counter = .word q) :
    (∃ idx : Fin 5, s.val = idx.val ∧ q = exactSigCellOf r idx) ∨
    (∃ dLr : Fin 2, s.val = 28 + dLr.val ∧ q = fwdSigPad (rankOf (nodeOf r) dLr) (localRankOf r)) := by
  fin_cases s <;> simp [exactMetaRepStep, exactMetaStep, exactMetaStepKind, SourceExactFlags.repaired, mkStep] at hb
  all_goals subst hb; simp [peBar, gridBar] at hq
  · exact Or.inl ⟨0, rfl, hq.symm⟩
  · exact Or.inl ⟨1, rfl, hq.symm⟩
  · exact Or.inl ⟨2, rfl, hq.symm⟩
  · exact Or.inl ⟨3, rfl, hq.symm⟩
  · exact Or.inl ⟨4, rfl, hq.symm⟩
  · exact Or.inr ⟨0, rfl, hq.symm⟩
  · exact Or.inr ⟨1, rfl, hq.symm⟩

private theorem exactMetaRepStep_not_deliv_bump (p : Params) (r : Fin 4) (l : Nat) (s : Fin 42)
    (a : Agent) (b : Bump) (hb : (exactMetaRepStep p r l s).emit.event.bump? = some b) :
    b.counter ≠ .delivered a := by
  fin_cases s <;> simp [exactMetaRepStep, exactMetaStep, exactMetaStepKind, SourceExactFlags.repaired, mkStep, Event.bump?] at hb
  all_goals subst hb; simp [peBar, gridBar, exactSigCellOf, fwdSigPad]

private theorem exactMetaRepStep_peBar_bump_amt (p : Params) (r : Fin 4) (l : Nat) (s : Fin 42) :
    (match (exactMetaRepStep p r l s).emit.event.bump? with
     | some b => if b.counter = peBar then b.amount else 0
     | none => 0) = if s.val = 6 ∨ s.val = 40 then 1 else 0 := by
  fin_cases s <;> simp [exactMetaRepStep, exactMetaStep, exactMetaStepKind, SourceExactFlags.repaired, mkStep, Event.bump?, peBar, gridBar, exactSigCellOf, fwdSigPad]

private theorem exactMetaRepStep_gridBar_bump_amt (p : Params) (r : Fin 4) (l : Nat) (s : Fin 42) :
    (match (exactMetaRepStep p r l s).emit.event.bump? with
     | some b => if b.counter = gridBar r then b.amount else 0
     | none => 0) = if s.val = 9 ∨ s.val = 31 ∨ s.val = 38 then 1 else 0 := by
  fin_cases s <;> simp [exactMetaRepStep, exactMetaStep, exactMetaStepKind, SourceExactFlags.repaired, mkStep, Event.bump?, peBar, gridBar, exactSigCellOf, fwdSigPad] <;> omega

private theorem exactMetaRepStep_init_classify (p : Params) (r : Fin 4) (l : Nat) (s : Fin 42) :
    (∀ tr, (exactMetaRepStep p r l s).emit.event ≠ .initiate tr) ∨
    (∃ tag : TxTag, tag.launch = l ∧ tag.isMeta = true ∧ tag.rank = r ∧
      (exactMetaRepStep p r l s).emit.event = .initiate (exactTxTransfer p tag) ∧
      exactTxInitStep tag = l * 42 + s.val ∧ (exactTxTransfer p tag).nbi = true) := by
  fin_cases s <;> simp [exactMetaRepStep, exactMetaStep, exactMetaStepKind, SourceExactFlags.repaired, mkStep]
  · exact ⟨.split l r 0, rfl, rfl, rfl, rfl, by simp [exactTxInitStep], rfl⟩
  · exact ⟨.offset l r 0, rfl, rfl, rfl, rfl, by simp [exactTxInitStep], rfl⟩
  · exact ⟨.split l r 1, rfl, rfl, rfl, rfl, by simp [exactTxInitStep], rfl⟩
  · exact ⟨.offset l r 1, rfl, rfl, rfl, rfl, by simp [exactTxInitStep], rfl⟩
  · exact ⟨.split l r 2, rfl, rfl, rfl, rfl, by simp [exactTxInitStep], rfl⟩
  · exact ⟨.offset l r 2, rfl, rfl, rfl, rfl, by simp [exactTxInitStep], rfl⟩
  · exact ⟨.split l r 3, rfl, rfl, rfl, rfl, by simp [exactTxInitStep], rfl⟩
  · exact ⟨.offset l r 3, rfl, rfl, rfl, rfl, by simp [exactTxInitStep], rfl⟩
  · exact ⟨.fwd l (rankOf 0 (localRankOf r)) (rankOf (nodeOf r) 0), rfl, rfl, by simp [TxTag.rank, relayOf], rfl, by simp [exactTxInitStep], rfl⟩
  · exact ⟨.fwd l (rankOf 0 (localRankOf r)) (rankOf (nodeOf r) 1), rfl, rfl, by simp [TxTag.rank, relayOf], rfl, by simp [exactTxInitStep], rfl⟩
  · exact ⟨.fwd l (rankOf 1 (localRankOf r)) (rankOf (nodeOf r) 0), rfl, rfl, by simp [TxTag.rank, relayOf], rfl, by simp [exactTxInitStep], rfl⟩
  · exact ⟨.fwd l (rankOf 1 (localRankOf r)) (rankOf (nodeOf r) 1), rfl, rfl, by simp [TxTag.rank, relayOf], rfl, by simp [exactTxInitStep], rfl⟩

private theorem exactInv_step_segment {K : Nat} {reach : ShmemReach} {p : Params} {w : CellWrites}
    (hH : 0 < p.H)
    {init : DistState} {g : ExactGhost} {s : Config Nat}
    {a : Agent} {pc : Nat} {seg : Segment} {mem : DistState}
    (inv : ExactInv K reach p w init g s)
    (atPC : s.pc a = some (.ready pc))
    (code : seg = ((sourceExactRepLaunch K reach p w).program a).segment pc)
    (success : seg.run s.mem = some mem) :
    ∃ g', ExactInv K reach p w init g' { s with
      mem := mem
      history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]
      pc := Function.update s.pc a (((sourceExactRepLaunch K reach p w).program a).next pc s.mem).cursor } := by
  let L := sourceExactRepLaunch K reach p w
  have htr : ({ s with
      mem := mem
      history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]
      pc := Function.update s.pc a (((L.program a).next pc s.mem).cursor) } : Config Nat).trace = s.trace := by
    simp [Machine.trace, List.filterMap_append, Occurrence.event?]
  cases hr : agentRole a with
    | none => have := inv.pcNone a hr; rw [atPC] at this; cases this
    | some pair =>
      rcases pair with ⟨isMeta, r⟩
      have ha := agentRole_eq_some_iff.mp hr
      cases isMeta
      · -- pushCta r segment
        simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
        rcases inv.pcPush r with ⟨hse, hpc⟩ | ⟨_, _, hpc⟩ | ⟨_, _, hpc⟩
        · rw [atPC] at hpc; cases hpc
          have hmem : mem.cell = (if g.pEmit r < K * 26 ∧ g.pEmit r % 26 = 23 then
              (localCopyState (g.pEmit r / 26) p r 1 s.mem).cell else s.mem.cell) := by
            have hcode' : seg = match (exactPushPlan K .repaired p r)[g.pEmit r]? with
                | some st => st.seg | none => idleSeg (pushCta r) := by
              simpa [sourceExactRepLaunch, sourceExactLaunch, exactPlanOf, agentRole_pushCta] using code
            rw [exactPushPlan_getElem?] at hcode'
            by_cases hlt : g.pEmit r < K * 26
            · rw [if_pos hlt] at hcode'
              dsimp only at hcode'
              rw [exactPushStep_seg_eq] at hcode'
              dsimp only at hcode'
              by_cases c23 : g.pEmit r % 26 = 23
              · rw [if_pos ⟨hlt, c23⟩]
                have : seg = localCopySeg (g.pEmit r / 26) p r 1 := by
                  rw [hcode']; split_ifs <;> first | rfl | omega
                rw [this] at success; simp [localCopySeg] at success; rw [← success]
              · rw [if_neg (by tauto)]
                have hrun_id : seg.run s.mem = some s.mem := by
                  rw [hcode', if_neg c23]; split_ifs <;> rfl
                rw [hrun_id] at success; cases success; rfl
            · rw [if_neg hlt] at hcode'; rw [if_neg (by tauto)]
              rw [hcode'] at success; cases success; rfl
          let g' : ExactGhost :=
            { g with
              pSeg := Function.update g.pSeg r (g.pEmit r + 1)
              pSegIdx := Function.update g.pSegIdx r (Function.update (g.pSegIdx r) (g.pEmit r) s.history.length) }
          have hcellOther : ∀ q, q.region ≠ ("output" : VeriTile.Triton.RegionName) → mem.cell q = s.mem.cell q := by
            intro q hq; rw [congrFun hmem q]; split_ifs
            · rw [localCopyState_cell]; simp [hq]
            · rfl
          refine ⟨g', {
            mBounds := inv.mBounds
            pBounds := fun r' => by
              by_cases h : r' = r
              · subst h; simp only [g', Function.update_self]; have := inv.pBounds r'; omega
              · simp only [g', Function.update_of_ne h]; exact inv.pBounds r'
            pcMeta := fun r' => by
              simp only [Function.update_of_ne (metaCta_ne_pushCta r' r)]
              exact inv.pcMeta r'
            pcPush := fun r' => by
              by_cases h : r' = r
              · subst h
                simp only [g', Function.update_self, sourceExactRepLaunch, sourceExactLaunch,
                  exactPlanOf, agentRole_pushCta, exactPushPlan_getElem?, Next.cursor]
                by_cases hlt : g.pEmit r' < K * 26
                · rw [if_pos hlt]; dsimp only [Next.cursor]; exact Or.inr (Or.inl ⟨hlt, trivial, rfl⟩)
                · rw [if_neg hlt]; dsimp only [Next.cursor]; have := (inv.pBounds r').2.2
                  exact Or.inr (Or.inr ⟨by omega, by omega, rfl⟩)
              · simp only [g', Function.update_of_ne h, Function.update_of_ne (fun heq => h (pushCta_inj heq))]
                exact inv.pcPush r'
            pcNone := fun a' ha' => by
              dsimp only
              rw [Function.update_of_ne (fun h => by subst h; simp [agentRole_pushCta] at ha')]
              exact inv.pcNone a' ha'
            mSegAt := fun r' k hk => by
              obtain ⟨hlt, R, W, hat, hspec⟩ := inv.mSegAt r' k hk
              refine ⟨by dsimp only [g']; simp; omega, R, W, by dsimp only [g']; rw [getElem?_append_of_lt hlt, hat], ?_⟩
              rcases hspec with ⟨hltK, hR, hW⟩ | ⟨heq, hR, hW⟩
              · have hind := seg_reads_writes_indep_meta p r' (k / 42) ⟨k % 42, Nat.mod_lt _ (by decide)⟩ s.mem mem
                exact Or.inl ⟨hltK, hR.trans hind.1, hW.trans hind.2⟩
              · exact Or.inr ⟨heq, hR, hW⟩
            mEmitAt := fun r' k hk => by
              obtain ⟨hlt, hat⟩ := inv.mEmitAt r' k hk
              exact ⟨by dsimp only [g']; simp; omega, by dsimp only [g']; rw [getElem?_append_of_lt hlt, hat]⟩
            pSegAt := fun r' k hk => by
              by_cases hr' : r' = r
              · subst hr'
                simp only [g', Function.update_self] at hk ⊢
                by_cases hke : k = g.pEmit r'
                · subst hke
                  simp only [Function.update_self]
                  refine ⟨by simp, seg.reads s.mem, seg.writes s.mem, getElem?_append_self, ?_⟩
                  have hcode' : seg = match (exactPushPlan K .repaired p r')[g.pEmit r']? with
                      | some st => st.seg | none => idleSeg (pushCta r') := by
                    simpa [sourceExactRepLaunch, sourceExactLaunch, exactPlanOf, agentRole_pushCta] using code
                  rw [exactPushPlan_getElem?] at hcode'
                  by_cases hltK : g.pEmit r' < K * 26
                  · rw [if_pos hltK] at hcode'; rw [hcode']
                    have hind := seg_reads_writes_indep_push p r' (g.pEmit r' / 26) ⟨g.pEmit r' % 26, Nat.mod_lt _ (by decide)⟩ s.mem mem
                    exact Or.inl ⟨hltK, hind.1, hind.2⟩
                  · rw [if_neg hltK] at hcode'; rw [hcode']
                    have := (inv.pBounds r').2.2
                    exact Or.inr ⟨by omega, rfl, rfl⟩
                · simp only [Function.update_of_ne hke]
                  obtain ⟨hlt, R, W, hat, hspec⟩ := inv.pSegAt r' k (by omega)
                  refine ⟨by simp; omega, R, W, by rw [getElem?_append_of_lt hlt, hat], ?_⟩
                  rcases hspec with ⟨hltK, hR, hW⟩ | ⟨heq, hR, hW⟩
                  · have hind := seg_reads_writes_indep_push p r' (k / 26) ⟨k % 26, Nat.mod_lt _ (by decide)⟩ s.mem mem
                    exact Or.inl ⟨hltK, hR.trans hind.1, hW.trans hind.2⟩
                  · exact Or.inr ⟨heq, hR, hW⟩
              · simp only [g', Function.update_of_ne hr'] at hk ⊢
                obtain ⟨hlt, R, W, hat, hspec⟩ := inv.pSegAt r' k hk
                refine ⟨by simp; omega, R, W, by rw [getElem?_append_of_lt hlt, hat], ?_⟩
                rcases hspec with ⟨hltK, hR, hW⟩ | ⟨heq, hR, hW⟩
                · have hind := seg_reads_writes_indep_push p r' (k / 26) ⟨k % 26, Nat.mod_lt _ (by decide)⟩ s.mem mem
                  exact Or.inl ⟨hltK, hR.trans hind.1, hW.trans hind.2⟩
                · exact Or.inr ⟨heq, hR, hW⟩
            pEmitAt := fun r' k hk => by
              obtain ⟨hlt, hat⟩ := inv.pEmitAt r' k hk
              exact ⟨by dsimp only [g']; simp; omega, by dsimp only [g']; rw [getElem?_append_of_lt hlt, hat]⟩
            delivAt := fun tag hd => by
              obtain ⟨h1, h2, h3, h4, h5⟩ := inv.delivAt tag hd
              exact ⟨h1, h2, by dsimp only [g']; simp; omega, h4,
                by dsimp only [g']; rw [getElem?_append_of_lt h3, h5]; rfl⟩
            mMono := inv.mMono
            pMono := fun r' => by
              by_cases hr' : r' = r
              · subst hr'
                simp only [g', Function.update_self]
                refine ⟨fun k hk => ?_, fun k hk => ?_⟩
                · rw [Function.update_of_ne (by omega)]; exact (inv.pMono r').1 k hk
                · by_cases hke : k + 1 = g.pEmit r'
                  · rw [hke, Function.update_self]; exact (inv.pEmitAt r' k (by omega)).1
                  · rw [Function.update_of_ne hke]; exact (inv.pMono r').2 k (by omega)
              · simp only [g', Function.update_of_ne hr']; exact inv.pMono r'
            histExhaust := fun idx x hx => by
              by_cases hlt : idx < s.history.length
              · rw [getElem?_append_of_lt hlt] at hx
                rcases inv.histExhaust idx x hx with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd, rfl⟩
                · exact Or.inl ⟨r', k, hk, rfl⟩
                · exact Or.inr (Or.inl ⟨r', k, hk, rfl⟩)
                · refine Or.inr (Or.inr (Or.inl ⟨r', k, ?_, ?_⟩))
                  · by_cases h : r' = r
                    · subst h; simp only [g', Function.update_self]; omega
                    · simp only [g', Function.update_of_ne h]; exact hk
                  · by_cases h : r' = r
                    · subst h; simp only [g', Function.update_self, Function.update_of_ne (by omega : k ≠ g.pEmit r')]
                    · simp [g', h]
                · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨r', k, hk, rfl⟩)))
                · exact or_inr4 ⟨tag, hd, rfl⟩
              · have heq : idx = s.history.length := by
                  have hlen := (List.getElem?_eq_some_iff.mp hx).1; simp at hlen; omega
                subst heq
                exact Or.inr (Or.inr (Or.inl ⟨r, g.pEmit r, by simp [g'], by simp [g']⟩))
            pendingAll := inv.pendingAll
            pendingOfTag := inv.pendingOfTag
            pendingNodup := inv.pendingNodup
            cntPeBar := by rw [htr]; exact inv.cntPeBar
            cntGridBar := fun r' => by rw [htr]; exact inv.cntGridBar r'
            cntPushDeliv := fun r' => by rw [htr]; exact inv.cntPushDeliv r'
            cntFwdDeliv := fun r' => by rw [htr]; exact inv.cntFwdDeliv r'
            pushDelivEq := inv.pushDelivEq
            fwdDelivEq := inv.fwdDelivEq
            ordPeOpen := inv.ordPeOpen
            ordPeClose := inv.ordPeClose
            ordGr1M := inv.ordGr1M
            ordGr1P := inv.ordGr1P
            ordGr2M := inv.ordGr2M
            ordGr2P := inv.ordGr2P
            ordGr3M := inv.ordGr3M
            ordGr3P := inv.ordGr3P
            ordC3MetaWait := inv.ordC3MetaWait
            ordC14MetaWaitP := inv.ordC14MetaWaitP
            ordPushQuiet0 := inv.ordPushQuiet0
            ordPushQuiet1 := inv.ordPushQuiet1
            ordRelayWait := inv.ordRelayWait
            ordFwdQuiet := inv.ordFwdQuiet
            ordFwdWaitM := inv.ordFwdWaitM
            ordFwdWaitP := inv.ordFwdWaitP
            memMetaSig := fun r' => by rw [hcellOther _ (by simp [metaSigPad])]; exact inv.memMetaSig r'
            relayLockstep := inv.relayLockstep
            memRelaySig := fun r' sn => by rw [hcellOther _ (by simp [relaySigPad])]; exact inv.memRelaySig r' sn
            fwdLockstep := inv.fwdLockstep
            memFwdSig := fun d lr => by rw [hcellOther _ (by simp [fwdSigPad])]; exact inv.memFwdSig d lr
            memInSplits := fun s0 d => by rw [hcellOther _ (by simp [inSplitsCell])]; exact inv.memInSplits s0 d
            memInput := fun s0 idx => by rw [hcellOther _ (by simp [inputCell])]; exact inv.memInput s0 idx
            memPerNodeOff := fun r' d h => by rw [hcellOther _ (by simp [perNodeOffCell])]; exact inv.memPerNodeOff r' d h
            memInOff := fun r' d h => by rw [hcellOther _ (by simp [inOffCell])]; exact inv.memInOff r' d h
            memRecvSplits := fun l d s0 hd => by rw [hcellOther _ (by simp [exactRecvSplitsCell])]; exact inv.memRecvSplits l d s0 hd
            memRecvOffsets := fun l d s0 hd => by rw [hcellOther _ (by simp [exactRecvOffsetsCell])]; exact inv.memRecvOffsets l d s0 hd
            memOutSplits := fun d s0 h => by rw [hcellOther _ (by simp [outSplitsCell])]; exact inv.memOutSplits d s0 h
            memOutOff := fun d s0 h => by rw [hcellOther _ (by simp [outOffCell])]; exact inv.memOutOff d s0 h
            memRelayData := fun l s0 d k hk hd => by rw [hcellOther _ (by simp [Params.relayDataCell, relayCell])]; exact inv.memRelayData l s0 d k hk hd
            memRecvData := fun l s0 d k hk hd => by rw [hcellOther _ (by simp [Params.recvDataCell, recvCell])]; exact inv.memRecvData l s0 d k hk hd
            memOutputData := fun s0 d k hk hcond => by
              rw [hmem]
              by_cases hc : g.pEmit r < K * 26 ∧ g.pEmit r % 26 = 23
              · rw [if_pos hc]
                by_cases hwrite : d = r ∧ localRankOf s0 = 1
                · rcases hwrite with ⟨rfl, hlr⟩
                  have hsEq : s0 = rankOf (nodeOf s0) 1 := by rw [← hlr, rankOf_node_local]
                  rw [hsEq, localCopyState_output _ p d (nodeOf s0) 1 s.mem (by rwa [← hsEq])]
                  have h21 : (g.pEmit d / 26) * 26 + 20 + (1 : Fin 2).val < g.pEmit d := by omega
                  obtain ⟨hst, _⟩ := inv.ordFwdWaitP (g.pEmit d / 26) d 1 h21
                  have h27 : (g.pEmit d / 26) * 42 + 27 < g.mEmit (rankOf (nodeOf d) 1) := by omega
                  obtain ⟨hd, _⟩ := inv.ordFwdQuiet (g.pEmit d / 26) (rankOf (nodeOf d) 1) (nodeOf s0) (localRankOf d) h27
                  simp only [localRankOf_rankOf, nodeOf_rankOf, rankOf_node_local] at hd
                  exact inv.memRecvData (g.pEmit d / 26) (rankOf (nodeOf s0) 1) d k (by rwa [← hsEq]) hd
                · rw [localCopyState_frame _ p r 1 s.mem]
                  · apply inv.memOutputData s0 d k hk
                    rcases hcond with ⟨h0, hm⟩ | ⟨h1, hp⟩
                    · exact Or.inl ⟨h0, hm⟩
                    · right; refine ⟨h1, ?_⟩
                      by_cases hdr : d = r
                      · exact absurd ⟨hdr, h1⟩ hwrite
                      · simpa [g', Function.update_of_ne hdr] using hp
                  · intro hmemW
                    rcases hmemW with ⟨sn, k', hk', heq⟩
                    have hinj := p.outputDataCell_inj hH hk hk' heq
                    exact hwrite ⟨hinj.2.1, by rw [hinj.1]; exact localRankOf_rankOf sn 1⟩
              · rw [if_neg hc]
                apply inv.memOutputData s0 d k hk
                rcases hcond with ⟨h0, hm⟩ | ⟨h1, hp⟩
                · exact Or.inl ⟨h0, hm⟩
                · right; refine ⟨h1, ?_⟩
                  by_cases hdr : d = r
                  · subst hdr; simp only [g', Function.update_self] at hp
                    have := (inv.pBounds d).2.2
                    by_cases hlt : g.pEmit d < K * 26
                    · have hne23 : g.pEmit d % 26 ≠ 23 := fun h23 => hc ⟨hlt, h23⟩
                      omega
                    · omega
                  · simpa [g', Function.update_of_ne hdr] using hp
            memFrame := fun q hnw => by
              rw [hmem]; split_ifs with hc
              · rw [localCopyState_frame _ p r 1 s.mem]
                · exact inv.memFrame q hnw
                · intro hmemW; apply hnw
                  rcases hmemW with ⟨sn, k', hk', rfl⟩
                  exact or_inr4 ⟨rankOf sn 1, r, k', hk', rfl⟩
              · exact inv.memFrame q hnw }⟩
        · rw [atPC] at hpc; cases hpc
        · rw [atPC] at hpc; cases hpc
      · -- metaCta r segment
        simp only [↓reduceIte] at ha; subst ha
        rcases inv.pcMeta r with ⟨hse, hpc⟩ | ⟨_, _, hpc⟩ | ⟨_, _, hpc⟩
        · rw [atPC] at hpc; cases hpc
          have hmem : mem.cell =
              (if g.mEmit r < K * 42 then
                if g.mEmit r % 42 = 8 then (buildMetaState r s.mem).cell
                else if g.mEmit r % 42 = 21 then (exactComputeOutMetaState (g.mEmit r / 42) r s.mem).cell
                else if g.mEmit r % 42 = 37 then (localCopyState (g.mEmit r / 42) p r 0 s.mem).cell
                else s.mem.cell
              else s.mem.cell) := by
            have hcode' : seg = match (exactMetaPlan K .repaired p r)[g.mEmit r]? with
                | some st => st.seg | none => idleSeg (metaCta r) := by
              simpa [sourceExactRepLaunch, sourceExactLaunch, exactPlanOf, agentRole_metaCta] using code
            rw [exactMetaPlan_getElem?] at hcode'
            by_cases hlt : g.mEmit r < K * 42
            · rw [if_pos hlt] at hcode' ⊢
              dsimp only at hcode'
              rw [exactMetaStep_seg_eq] at hcode'
              by_cases c8 : g.mEmit r % 42 = 8
              · rw [if_pos c8] at hcode' ⊢; rw [hcode'] at success; simp [buildMetaSeg] at success; rw [← success]
              · rw [if_neg c8] at hcode' ⊢
                by_cases c21 : g.mEmit r % 42 = 21
                · rw [if_pos c21] at hcode' ⊢; rw [hcode'] at success; simp [exactComputeOutMetaSeg] at success; rw [← success]
                · rw [if_neg c21] at hcode' ⊢
                  by_cases c37 : g.mEmit r % 42 = 37
                  · rw [if_pos c37] at hcode' ⊢; rw [hcode'] at success; simp [localCopySeg] at success; rw [← success]
                  · rw [if_neg c37] at hcode' ⊢; rw [hcode'] at success; cases success; rfl
            · rw [if_neg hlt] at hcode' ⊢; rw [hcode'] at success; cases success; rfl
          let g' : ExactGhost :=
            { g with
              mSeg := Function.update g.mSeg r (g.mEmit r + 1)
              mSegIdx := Function.update g.mSegIdx r (Function.update (g.mSegIdx r) (g.mEmit r) s.history.length) }
          have hcellPres : ∀ q,
              q.region ≠ ("per_node_offsets" : VeriTile.Triton.RegionName) →
              q.region ≠ ("in_offsets" : VeriTile.Triton.RegionName) →
              q.region ≠ ("out_splits" : VeriTile.Triton.RegionName) →
              q.region ≠ ("out_offsets" : VeriTile.Triton.RegionName) →
              q.region ≠ ("output" : VeriTile.Triton.RegionName) →
              mem.cell q = s.mem.cell q := by
            intro q h1 h2 h3 h4 h5; rw [congrFun hmem q]
            split_ifs
            · rw [buildMetaState_cell]; simp [h1, h2]
            · rw [exactComputeOutMetaState_cell]; simp [h3, h4]
            · rw [localCopyState_cell]; simp [h5]
            · rfl
            · rfl
          refine ⟨g', {
            mBounds := fun r' => by
              by_cases h : r' = r
              · subst h; simp only [g', Function.update_self]; have := inv.mBounds r'; omega
              · simp only [g', Function.update_of_ne h]; exact inv.mBounds r'
            pBounds := inv.pBounds
            pcMeta := fun r' => by
              by_cases h : r' = r
              · subst h
                simp only [g', Function.update_self, sourceExactRepLaunch, sourceExactLaunch,
                  exactPlanOf, agentRole_metaCta, exactMetaPlan_getElem?, Next.cursor]
                by_cases hlt : g.mEmit r' < K * 42
                · rw [if_pos hlt]; dsimp only [Next.cursor]; exact Or.inr (Or.inl ⟨hlt, trivial, rfl⟩)
                · rw [if_neg hlt]; dsimp only [Next.cursor]; have := (inv.mBounds r').2.2
                  exact Or.inr (Or.inr ⟨by omega, by omega, rfl⟩)
              · simp only [g', Function.update_of_ne h, Function.update_of_ne (fun heq => h (metaCta_inj heq))]
                exact inv.pcMeta r'
            pcPush := fun r' => by
              simp only [Function.update_of_ne (fun h => metaCta_ne_pushCta r r' h.symm)]
              exact inv.pcPush r'
            pcNone := fun a' ha' => by
              dsimp only
              rw [Function.update_of_ne (fun h => by subst h; simp [agentRole_metaCta] at ha')]
              exact inv.pcNone a' ha'
            mSegAt := fun r' k hk => by
              by_cases hr' : r' = r
              · subst hr'
                simp only [g', Function.update_self] at hk ⊢
                by_cases hke : k = g.mEmit r'
                · subst hke
                  simp only [Function.update_self]
                  refine ⟨by simp, seg.reads s.mem, seg.writes s.mem, getElem?_append_self, ?_⟩
                  have hcode' : seg = match (exactMetaPlan K .repaired p r')[g.mEmit r']? with
                      | some st => st.seg | none => idleSeg (metaCta r') := by
                    simpa [sourceExactRepLaunch, sourceExactLaunch, exactPlanOf, agentRole_metaCta] using code
                  rw [exactMetaPlan_getElem?] at hcode'
                  by_cases hltK : g.mEmit r' < K * 42
                  · rw [if_pos hltK] at hcode'; rw [hcode']
                    have hind := seg_reads_writes_indep_meta p r' (g.mEmit r' / 42) ⟨g.mEmit r' % 42, Nat.mod_lt _ (by decide)⟩ s.mem mem
                    exact Or.inl ⟨hltK, hind.1, hind.2⟩
                  · rw [if_neg hltK] at hcode'; rw [hcode']
                    have := (inv.mBounds r').2.2
                    exact Or.inr ⟨by omega, rfl, rfl⟩
                · simp only [Function.update_of_ne hke]
                  obtain ⟨hlt, R, W, hat, hspec⟩ := inv.mSegAt r' k (by omega)
                  refine ⟨by simp; omega, R, W, by rw [getElem?_append_of_lt hlt, hat], ?_⟩
                  rcases hspec with ⟨hltK, hR, hW⟩ | ⟨heq, hR, hW⟩
                  · have hind := seg_reads_writes_indep_meta p r' (k / 42) ⟨k % 42, Nat.mod_lt _ (by decide)⟩ s.mem mem
                    exact Or.inl ⟨hltK, hR.trans hind.1, hW.trans hind.2⟩
                  · exact Or.inr ⟨heq, hR, hW⟩
              · simp only [g', Function.update_of_ne hr'] at hk ⊢
                obtain ⟨hlt, R, W, hat, hspec⟩ := inv.mSegAt r' k hk
                refine ⟨by simp; omega, R, W, by rw [getElem?_append_of_lt hlt, hat], ?_⟩
                rcases hspec with ⟨hltK, hR, hW⟩ | ⟨heq, hR, hW⟩
                · have hind := seg_reads_writes_indep_meta p r' (k / 42) ⟨k % 42, Nat.mod_lt _ (by decide)⟩ s.mem mem
                  exact Or.inl ⟨hltK, hR.trans hind.1, hW.trans hind.2⟩
                · exact Or.inr ⟨heq, hR, hW⟩
            mEmitAt := fun r' k hk => by
              obtain ⟨hlt, hat⟩ := inv.mEmitAt r' k hk
              exact ⟨by dsimp only [g']; simp; omega, by dsimp only [g']; rw [getElem?_append_of_lt hlt, hat]⟩
            pSegAt := fun r' k hk => by
              obtain ⟨hlt, R, W, hat, hspec⟩ := inv.pSegAt r' k hk
              refine ⟨by dsimp only [g']; simp; omega, R, W, by dsimp only [g']; rw [getElem?_append_of_lt hlt, hat], ?_⟩
              rcases hspec with ⟨hltK, hR, hW⟩ | ⟨heq, hR, hW⟩
              · have hind := seg_reads_writes_indep_push p r' (k / 26) ⟨k % 26, Nat.mod_lt _ (by decide)⟩ s.mem mem
                exact Or.inl ⟨hltK, hR.trans hind.1, hW.trans hind.2⟩
              · exact Or.inr ⟨heq, hR, hW⟩
            pEmitAt := fun r' k hk => by
              obtain ⟨hlt, hat⟩ := inv.pEmitAt r' k hk
              exact ⟨by dsimp only [g']; simp; omega, by dsimp only [g']; rw [getElem?_append_of_lt hlt, hat]⟩
            delivAt := fun tag hd => by
              obtain ⟨h1, h2, h3, h4, h5⟩ := inv.delivAt tag hd
              exact ⟨h1, h2, by dsimp only [g']; simp; omega, h4,
                by dsimp only [g']; rw [getElem?_append_of_lt h3, h5]; rfl⟩
            mMono := fun r' => by
              by_cases hr' : r' = r
              · subst hr'
                simp only [g', Function.update_self]
                refine ⟨fun k hk => ?_, fun k hk => ?_⟩
                · rw [Function.update_of_ne (by omega)]; exact (inv.mMono r').1 k hk
                · by_cases hke : k + 1 = g.mEmit r'
                  · rw [hke, Function.update_self]; exact (inv.mEmitAt r' k (by omega)).1
                  · rw [Function.update_of_ne hke]; exact (inv.mMono r').2 k (by omega)
              · simp only [g', Function.update_of_ne hr']; exact inv.mMono r'
            pMono := inv.pMono
            histExhaust := fun idx x hx => by
              by_cases hlt : idx < s.history.length
              · rw [getElem?_append_of_lt hlt] at hx
                rcases inv.histExhaust idx x hx with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd, rfl⟩
                · refine Or.inl ⟨r', k, ?_, ?_⟩
                  · by_cases h : r' = r
                    · subst h; simp only [g', Function.update_self]; omega
                    · simp only [g', Function.update_of_ne h]; exact hk
                  · by_cases h : r' = r
                    · subst h; simp only [g', Function.update_self, Function.update_of_ne (by omega : k ≠ g.mEmit r')]
                    · simp [g', h]
                · exact Or.inr (Or.inl ⟨r', k, hk, rfl⟩)
                · exact Or.inr (Or.inr (Or.inl ⟨r', k, hk, rfl⟩))
                · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨r', k, hk, rfl⟩)))
                · exact or_inr4 ⟨tag, hd, rfl⟩
              · have heq : idx = s.history.length := by
                  have hlen := (List.getElem?_eq_some_iff.mp hx).1; simp at hlen; omega
                subst heq
                exact Or.inl ⟨r, g.mEmit r, by simp [g'], by simp [g']⟩
            pendingAll := inv.pendingAll
            pendingOfTag := inv.pendingOfTag
            pendingNodup := inv.pendingNodup
            cntPeBar := by rw [htr]; exact inv.cntPeBar
            cntGridBar := fun r' => by rw [htr]; exact inv.cntGridBar r'
            cntPushDeliv := fun r' => by rw [htr]; exact inv.cntPushDeliv r'
            cntFwdDeliv := fun r' => by rw [htr]; exact inv.cntFwdDeliv r'
            pushDelivEq := inv.pushDelivEq
            fwdDelivEq := inv.fwdDelivEq
            ordPeOpen := inv.ordPeOpen
            ordPeClose := inv.ordPeClose
            ordGr1M := inv.ordGr1M
            ordGr1P := inv.ordGr1P
            ordGr2M := inv.ordGr2M
            ordGr2P := inv.ordGr2P
            ordGr3M := inv.ordGr3M
            ordGr3P := inv.ordGr3P
            ordC3MetaWait := inv.ordC3MetaWait
            ordC14MetaWaitP := inv.ordC14MetaWaitP
            ordPushQuiet0 := inv.ordPushQuiet0
            ordPushQuiet1 := inv.ordPushQuiet1
            ordRelayWait := inv.ordRelayWait
            ordFwdQuiet := inv.ordFwdQuiet
            ordFwdWaitM := inv.ordFwdWaitM
            ordFwdWaitP := inv.ordFwdWaitP
            memMetaSig := fun r' => by rw [hcellPres _ (by simp [metaSigPad]) (by simp [metaSigPad]) (by simp [metaSigPad]) (by simp [metaSigPad]) (by simp [metaSigPad])]; exact inv.memMetaSig r'
            relayLockstep := inv.relayLockstep
            memRelaySig := fun r' sn => by rw [hcellPres _ (by simp [relaySigPad]) (by simp [relaySigPad]) (by simp [relaySigPad]) (by simp [relaySigPad]) (by simp [relaySigPad])]; exact inv.memRelaySig r' sn
            fwdLockstep := inv.fwdLockstep
            memFwdSig := fun d lr => by rw [hcellPres _ (by simp [fwdSigPad]) (by simp [fwdSigPad]) (by simp [fwdSigPad]) (by simp [fwdSigPad]) (by simp [fwdSigPad])]; exact inv.memFwdSig d lr
            memInSplits := fun s0 d => by rw [hcellPres _ (by simp [inSplitsCell]) (by simp [inSplitsCell]) (by simp [inSplitsCell]) (by simp [inSplitsCell]) (by simp [inSplitsCell])]; exact inv.memInSplits s0 d
            memInput := fun s0 idx => by rw [hcellPres _ (by simp [inputCell]) (by simp [inputCell]) (by simp [inputCell]) (by simp [inputCell]) (by simp [inputCell])]; exact inv.memInput s0 idx
            memPerNodeOff := fun r' d h8 => by
              rw [hmem]
              by_cases hc : g.mEmit r < K * 42 ∧ g.mEmit r % 42 = 8
              · rw [if_pos hc.1, if_pos hc.2]
                by_cases hr' : r' = r
                · subst hr'; exact buildMetaState_perNodeOff p r' d s.mem (inv.memInSplits r')
                · rw [buildMetaState_frame r s.mem]
                  · exact inv.memPerNodeOff r' d (by simpa [g', Function.update_of_ne hr'] using h8)
                  · rintro ⟨d', heq | heq⟩
                    · simp [perNodeOffCell] at heq; exact hr' (Fin.ext heq.1)
                    · simp [perNodeOffCell, inOffCell] at heq
              · have hsame : mem.cell (perNodeOffCell r' d) = s.mem.cell (perNodeOffCell r' d) := by
                  rw [hmem]; split_ifs with hlt c8 c21 c37
                  · exact absurd ⟨hlt, c8⟩ hc
                  · rw [exactComputeOutMetaState_cell]; simp [perNodeOffCell]
                  · rw [localCopyState_cell]; simp [perNodeOffCell]
                  · rfl
                  · rfl
                rw [← hmem, hsame]
                apply inv.memPerNodeOff r' d
                by_cases hr' : r' = r
                · subst hr'; simp only [g', Function.update_self] at h8
                  have := (inv.mBounds r').2.2
                  by_cases hlt : g.mEmit r' < K * 42
                  · have hne8 : g.mEmit r' % 42 ≠ 8 := fun h => hc ⟨hlt, h⟩; omega
                  · omega
                · simpa [g', Function.update_of_ne hr'] using h8
            memInOff := fun r' d h8 => by
              rw [hmem]
              by_cases hc : g.mEmit r < K * 42 ∧ g.mEmit r % 42 = 8
              · rw [if_pos hc.1, if_pos hc.2]
                by_cases hr' : r' = r
                · subst hr'; exact buildMetaState_inOff p r' d s.mem (inv.memInSplits r')
                · rw [buildMetaState_frame r s.mem]
                  · exact inv.memInOff r' d (by simpa [g', Function.update_of_ne hr'] using h8)
                  · rintro ⟨d', heq | heq⟩
                    · simp [inOffCell, perNodeOffCell] at heq
                    · simp [inOffCell] at heq; exact hr' (Fin.ext heq.1)
              · have hsame : mem.cell (inOffCell r' d) = s.mem.cell (inOffCell r' d) := by
                  rw [hmem]; split_ifs with hlt c8 c21 c37
                  · exact absurd ⟨hlt, c8⟩ hc
                  · rw [exactComputeOutMetaState_cell]; simp [inOffCell]
                  · rw [localCopyState_cell]; simp [inOffCell]
                  · rfl
                  · rfl
                rw [← hmem, hsame]
                apply inv.memInOff r' d
                by_cases hr' : r' = r
                · subst hr'; simp only [g', Function.update_self] at h8
                  have := (inv.mBounds r').2.2
                  by_cases hlt : g.mEmit r' < K * 42
                  · have hne8 : g.mEmit r' % 42 ≠ 8 := fun h => hc ⟨hlt, h⟩; omega
                  · omega
                · simpa [g', Function.update_of_ne hr'] using h8
            memRecvSplits := fun l d s0 hd => by rw [hcellPres _ (by simp [exactRecvSplitsCell]) (by simp [exactRecvSplitsCell]) (by simp [exactRecvSplitsCell]) (by simp [exactRecvSplitsCell]) (by simp [exactRecvSplitsCell])]; exact inv.memRecvSplits l d s0 hd
            memRecvOffsets := fun l d s0 hd => by rw [hcellPres _ (by simp [exactRecvOffsetsCell]) (by simp [exactRecvOffsetsCell]) (by simp [exactRecvOffsetsCell]) (by simp [exactRecvOffsetsCell]) (by simp [exactRecvOffsetsCell])]; exact inv.memRecvOffsets l d s0 hd
            memOutSplits := fun d s0 h21 => by
              rw [hmem]
              by_cases hc : g.mEmit r < K * 42 ∧ g.mEmit r % 42 = 21
              · rw [if_pos hc.1, if_neg (by omega), if_pos hc.2]
                by_cases hdr : d = r
                · subst hdr
                  apply exactComputeOutMetaState_outSplits (g.mEmit d / 42) p d s0 s.mem
                  intro k
                  have h20 : (g.mEmit d / 42) * 42 + 20 < g.mEmit d := by omega
                  obtain ⟨hd, _⟩ := inv.ordC3MetaWait (g.mEmit d / 42) d k 0 h20
                  exact inv.memRecvSplits (g.mEmit d / 42) d k (by simpa [metaTag] using hd)
                · rw [exactComputeOutMetaState_frame _ r s.mem]
                  · exact inv.memOutSplits d s0 (by simpa [g', Function.update_of_ne hdr] using h21)
                  · rintro ⟨s', heq | heq⟩
                    · simp [outSplitsCell] at heq; exact hdr (Fin.ext heq.1)
                    · simp [outSplitsCell, outOffCell] at heq
              · have hsame : mem.cell (outSplitsCell d s0) = s.mem.cell (outSplitsCell d s0) := by
                  rw [hmem]; split_ifs with hlt c8 c21 c37
                  · rw [buildMetaState_cell]; simp [outSplitsCell]
                  · exact absurd ⟨hlt, c21⟩ hc
                  · rw [localCopyState_cell]; simp [outSplitsCell]
                  · rfl
                  · rfl
                rw [← hmem, hsame]
                apply inv.memOutSplits d s0
                by_cases hdr : d = r
                · subst hdr; simp only [g', Function.update_self] at h21
                  have := (inv.mBounds d).2.2
                  by_cases hlt : g.mEmit d < K * 42
                  · have hne21 : g.mEmit d % 42 ≠ 21 := fun h => hc ⟨hlt, h⟩; omega
                  · omega
                · simpa [g', Function.update_of_ne hdr] using h21
            memOutOff := fun d s0 h21 => by
              rw [hmem]
              by_cases hc : g.mEmit r < K * 42 ∧ g.mEmit r % 42 = 21
              · rw [if_pos hc.1, if_neg (by omega), if_pos hc.2]
                by_cases hdr : d = r
                · subst hdr
                  apply exactComputeOutMetaState_outOff (g.mEmit d / 42) p d s0 s.mem
                  intro k
                  have h20 : (g.mEmit d / 42) * 42 + 20 < g.mEmit d := by omega
                  obtain ⟨hd, _⟩ := inv.ordC3MetaWait (g.mEmit d / 42) d k 0 h20
                  exact inv.memRecvSplits (g.mEmit d / 42) d k (by simpa [metaTag] using hd)
                · rw [exactComputeOutMetaState_frame _ r s.mem]
                  · exact inv.memOutOff d s0 (by simpa [g', Function.update_of_ne hdr] using h21)
                  · rintro ⟨s', heq | heq⟩
                    · simp [outOffCell, outSplitsCell] at heq
                    · simp [outOffCell] at heq; exact hdr (Fin.ext heq.1)
              · have hsame : mem.cell (outOffCell d s0) = s.mem.cell (outOffCell d s0) := by
                  rw [hmem]; split_ifs with hlt c8 c21 c37
                  · rw [buildMetaState_cell]; simp [outOffCell]
                  · exact absurd ⟨hlt, c21⟩ hc
                  · rw [localCopyState_cell]; simp [outOffCell]
                  · rfl
                  · rfl
                rw [← hmem, hsame]
                apply inv.memOutOff d s0
                by_cases hdr : d = r
                · subst hdr; simp only [g', Function.update_self] at h21
                  have := (inv.mBounds d).2.2
                  by_cases hlt : g.mEmit d < K * 42
                  · have hne21 : g.mEmit d % 42 ≠ 21 := fun h => hc ⟨hlt, h⟩; omega
                  · omega
                · simpa [g', Function.update_of_ne hdr] using h21
            memRelayData := fun l s0 d k hk hd => by rw [hcellPres _ (by simp [Params.relayDataCell, relayCell]) (by simp [Params.relayDataCell, relayCell]) (by simp [Params.relayDataCell, relayCell]) (by simp [Params.relayDataCell, relayCell]) (by simp [Params.relayDataCell, relayCell])]; exact inv.memRelayData l s0 d k hk hd
            memRecvData := fun l s0 d k hk hd => by rw [hcellPres _ (by simp [Params.recvDataCell, recvCell]) (by simp [Params.recvDataCell, recvCell]) (by simp [Params.recvDataCell, recvCell]) (by simp [Params.recvDataCell, recvCell]) (by simp [Params.recvDataCell, recvCell])]; exact inv.memRecvData l s0 d k hk hd
            memOutputData := fun s0 d k hk hcond => by
              rw [hmem]
              by_cases hc : g.mEmit r < K * 42 ∧ g.mEmit r % 42 = 37
              · rw [if_pos hc.1, if_neg (by omega), if_neg (by omega), if_pos hc.2]
                by_cases hwrite : d = r ∧ localRankOf s0 = 0
                · rcases hwrite with ⟨rfl, hlr⟩
                  have hsEq : s0 = rankOf (nodeOf s0) 0 := by rw [← hlr, rankOf_node_local]
                  rw [hsEq, localCopyState_output _ p d (nodeOf s0) 0 s.mem (by rwa [← hsEq])]
                  have h34 : (g.mEmit d / 42) * 42 + 34 + (0 : Fin 2).val < g.mEmit d := by omega
                  obtain ⟨hst, _⟩ := inv.ordFwdWaitM (g.mEmit d / 42) d 0 h34
                  have h27 : (g.mEmit d / 42) * 42 + 27 < g.mEmit (rankOf (nodeOf d) 0) := by omega
                  obtain ⟨hd, _⟩ := inv.ordFwdQuiet (g.mEmit d / 42) (rankOf (nodeOf d) 0) (nodeOf s0) (localRankOf d) h27
                  simp only [localRankOf_rankOf, nodeOf_rankOf, rankOf_node_local] at hd
                  exact inv.memRecvData (g.mEmit d / 42) (rankOf (nodeOf s0) 0) d k (by rwa [← hsEq]) hd
                · rw [localCopyState_frame _ p r 0 s.mem]
                  · apply inv.memOutputData s0 d k hk
                    rcases hcond with ⟨h0, hm⟩ | ⟨h1, hp⟩
                    · left; refine ⟨h0, ?_⟩
                      by_cases hdr : d = r
                      · exact absurd ⟨hdr, h0⟩ hwrite
                      · simpa [g', Function.update_of_ne hdr] using hm
                    · exact Or.inr ⟨h1, hp⟩
                  · intro hmemW
                    rcases hmemW with ⟨sn, k', hk', heq⟩
                    have hinj := p.outputDataCell_inj hH hk hk' heq
                    exact hwrite ⟨hinj.2.1, by rw [hinj.1]; exact localRankOf_rankOf sn 0⟩
              · have hsame : mem.cell (p.outputDataCell s0 d k) = s.mem.cell (p.outputDataCell s0 d k) := by
                  rw [hmem]; split_ifs with hlt c8 c21 c37
                  · rw [buildMetaState_cell]; simp [Params.outputDataCell, outputCell]
                  · rw [exactComputeOutMetaState_cell]; simp [Params.outputDataCell, outputCell]
                  · exact absurd ⟨hlt, c37⟩ hc
                  · rfl
                  · rfl
                rw [← hmem, hsame]
                apply inv.memOutputData s0 d k hk
                rcases hcond with ⟨h0, hm⟩ | ⟨h1, hp⟩
                · left; refine ⟨h0, ?_⟩
                  by_cases hdr : d = r
                  · subst hdr; simp only [g', Function.update_self] at hm
                    have := (inv.mBounds d).2.2
                    by_cases hlt : g.mEmit d < K * 42
                    · have hne37 : g.mEmit d % 42 ≠ 37 := fun h => hc ⟨hlt, h⟩; omega
                    · omega
                  · simpa [g', Function.update_of_ne hdr] using hm
                · exact Or.inr ⟨h1, hp⟩
            memFrame := fun q hnw => by
              rw [hmem]; split_ifs with hlt c8 c21 c37
              · rw [buildMetaState_frame r s.mem]
                · exact inv.memFrame q hnw
                · rintro ⟨d, rfl | rfl⟩
                  · exact hnw (Or.inl ⟨r, d, Or.inl rfl⟩)
                  · exact hnw (Or.inl ⟨r, d, Or.inr (Or.inl rfl)⟩)
              · rw [exactComputeOutMetaState_frame _ r s.mem]
                · exact inv.memFrame q hnw
                · rintro ⟨s0, rfl | rfl⟩
                  · exact hnw (Or.inl ⟨r, s0, Or.inr (Or.inr (Or.inl rfl))⟩)
                  · exact hnw (Or.inl ⟨r, s0, Or.inr (Or.inr (Or.inr rfl))⟩)
              · rw [localCopyState_frame _ p r 0 s.mem]
                · exact inv.memFrame q hnw
                · rintro ⟨sn, k', hk', rfl⟩
                  exact hnw (or_inr4 ⟨rankOf sn 0, r, k', hk', rfl⟩)
              · exact inv.memFrame q hnw
              · exact inv.memFrame q hnw }⟩
        · rw [atPC] at hpc; cases hpc
        · rw [atPC] at hpc; cases hpc

private theorem exactInv_step_fire_push {K : Nat} {reach : ShmemReach} {p : Params} {w : CellWrites}
    {init : DistState} {g : ExactGhost} {s : Config Nat}
    {r : Fin 4} {h : Emission} {t : List Emission} {k : List (Option MemCell) → Nat}
    {final : Machine} {vs : List (Option MemCell)}
    (inv : ExactInv K reach p w init g s)
    (atPC : s.pc (pushCta r) = some (.waiting h t k))
    (fg : FireGroup (sourceExactRepLaunch K reach p w) (pushCta r) s.toMachine (h :: t) final vs) :
    ∃ g', ExactInv K reach p w init g' { final with pc := Function.update s.pc (pushCta r) (some (.ready (k vs))) } := by
  let L := sourceExactRepLaunch K reach p w
  rcases inv.pcPush r with ⟨_, hpc⟩ | ⟨hlt, hse, hpc⟩ | ⟨_, _, hpc⟩
  · rw [atPC] at hpc; cases hpc
  · rw [atPC] at hpc; cases hpc
    cases fg with
    | @cons _ _ m' pend' _ _ _ _ _ _ _ fire rest =>
      cases rest with
      | nil _ =>
              let st : Fin 26 := ⟨g.pEmit r % 26, Nat.mod_lt _ (by decide)⟩
              let l : Nat := g.pEmit r / 26
              let ev := (exactPushRepStep p r l st).emit
              have hhl : l < K := by dsimp only [l]; omega
              have hge_eq : g.pEmit r = l * 26 + st.val := by dsimp only [l, st]; omega
              have hact : ev.actor = pushCta r := exactPushStep_actor .repaired p r l st
              have htr : ∀ (m' : DistState) (pend' : List Outstanding),
                  ({ mem := m', history := s.history ++ [.issued (pushCta r) ev], pending := pend' } : Machine).trace =
                  s.trace ++ [(pushCta r, ev.event)] := fun _ _ => by
                simp [Machine.trace, List.filterMap_append, Occurrence.event?, hact]
              let g' : ExactGhost :=
                { g with
                  pEmit := Function.update g.pEmit r (g.pEmit r + 1)
                  pEmitIdx := Function.update g.pEmitIdx r (Function.update (g.pEmitIdx r) (g.pEmit r) s.history.length) }
              have hmemEq : ∀ q,
                  (∀ tn : Fin 2, st.val = (if tn = 0 then 9 else 15) → q ≠ relaySigPad (relayOf r tn) (nodeOf r)) →
                  m'.cell q = s.mem.cell q := fun q hne =>
                fire_mem_eq_of_bump_guard fire q (exactPushRepStep_data p r l st) fun b hb hbq => by
                  obtain ⟨tn, hst, hqEq⟩ := exactPushRepStep_word_bump p r l st b hb q hbq
                  exact hne tn hst hqEq
              -- Extract wait/bump/init facts depending on st
              have hWaitGr1 : st.val = 2 → l * 42 + 9 < g.mEmit r := fun hs2 => by
                have hev : ev.event = .wait (gridBar r) .ge ((3 * l + 1) * 2) (.atomic .gpu .acquire) := by
                  simp [ev, exactPushRepStep, exactPushStep, exactPushStepKind, hs2, mkStep]
                obtain ⟨old, hread, hen⟩ := fire_wait_extract fire hev
                have hcnt : old = exactGridBarCount g r := by
                  have hc := inv.cntGridBar r
                  simp only [gridBar] at hc; simp only [Machine.count?, gridBar] at hread
                  rw [hc] at hread; cases hread; rfl
                exact gr1_sync_p inv l r (by omega) (by rw [← hcnt]; exact hen)
              have hWaitGr2 : st.val = 18 → l * 42 + 31 < g.mEmit r := fun hs18 => by
                have hev : ev.event = .wait (gridBar r) .ge ((3 * l + 2) * 2) (.atomic .gpu .acquire) := by
                  simp [ev, exactPushRepStep, exactPushStep, exactPushStepKind, hs18, mkStep]
                obtain ⟨old, hread, hen⟩ := fire_wait_extract fire hev
                have hcnt : old = exactGridBarCount g r := by
                  have hc := inv.cntGridBar r
                  simp only [gridBar] at hc; simp only [Machine.count?, gridBar] at hread
                  rw [hc] at hread; cases hread; rfl
                exact gr2_sync_p inv l r (by omega) (by rw [← hcnt]; exact hen)
              have hWaitGr3 : st.val = 25 → l * 42 + 38 < g.mEmit r := fun hs25 => by
                have hev : ev.event = .wait (gridBar r) .ge ((3 * l + 3) * 2) (.atomic .gpu .acquire) := by
                  simp [ev, exactPushRepStep, exactPushStep, exactPushStepKind, hs25, mkStep]
                obtain ⟨old, hread, hen⟩ := fire_wait_extract fire hev
                have hcnt : old = exactGridBarCount g r := by
                  have hc := inv.cntGridBar r
                  simp only [gridBar] at hc; simp only [Machine.count?, gridBar] at hread
                  rw [hc] at hread; cases hread; rfl
                exact gr3_sync_p inv l r (by omega) (by rw [← hcnt]; exact hen)
              have hWaitQ0 : st.val = 7 → ∀ d : Fin 4, nodeOf d = 0 → g.deliv (.data l r d) = true := fun hs7 d hnd => by
                have hev : ev.event = .wait (.delivered (pushCta r)) .ge (4 * l + 2) (.shmem .acquire) := by
                  simp [ev, exactPushRepStep, exactPushStep, exactPushStepKind, SourceExactFlags.repaired, hs7, mkStep]
                obtain ⟨old, hread, hen⟩ := fire_wait_extract fire hev
                have hcnt : old = exactPushDelivSum K g r := by
                  have hc := inv.cntPushDeliv r
                  simp only [Machine.count?] at hread
                  rw [hc] at hread; cases hread; exact inv.pushDelivEq r
                have hle4 : ∀ l' < K, eb2n (g.deliv (.data l' r 0)) + eb2n (g.deliv (.data l' r 1)) +
                    eb2n (g.deliv (.data l' r 2)) + eb2n (g.deliv (.data l' r 3)) ≤ 4 := fun _ _ => by
                  unfold eb2n; repeat (split_ifs <;> try omega)
                have hnotDeliv : ∀ l' d', l * 26 + 7 ≤ exactTxInitStep (.data l' r d') → g.deliv (.data l' r d') = false := by
                  intro l' d' hge
                  cases hd : g.deliv (.data l' r d') with
                  | false => rfl
                  | true =>
                    obtain ⟨_, hti, _, _, _⟩ := inv.delivAt (.data l' r d') hd
                    simp [exactTagInit, TxTag.isMeta, TxTag.rank] at hti; omega
                have hl2 : eb2n (g.deliv (.data l r 0)) + eb2n (g.deliv (.data l r 1)) +
                    eb2n (g.deliv (.data l r 2)) + eb2n (g.deliv (.data l r 3)) ≤ 2 := by
                  have h2 := hnotDeliv l 2 (by simp [exactTxInitStep, nodeOf, localRankOf])
                  have h3 := hnotDeliv l 3 (by simp [exactTxInitStep, nodeOf, localRankOf])
                  simp [h2, h3, eb2n]; split_ifs <;> omega
                have hzero : ∀ l', l < l' → l' < K →
                    eb2n (g.deliv (.data l' r 0)) + eb2n (g.deliv (.data l' r 1)) +
                    eb2n (g.deliv (.data l' r 2)) + eb2n (g.deliv (.data l' r 3)) = 0 := by
                  intro l' hlt' _
                  have h0 := hnotDeliv l' 0 (by simp [exactTxInitStep, nodeOf, localRankOf]; omega)
                  have h1 := hnotDeliv l' 1 (by simp [exactTxInitStep, nodeOf, localRankOf]; omega)
                  have h2 := hnotDeliv l' 2 (by simp [exactTxInitStep, nodeOf, localRankOf]; omega)
                  have h3 := hnotDeliv l' 3 (by simp [exactTxInitStep, nodeOf, localRankOf]; omega)
                  simp [h0, h1, h2, h3, eb2n]
                obtain ⟨hle, heq2⟩ := list_sum_prefix_plus_two K l hhl _ hle4 hl2 hzero
                have hsumEq : exactPushDelivSum K g r = 4 * l + 2 := by
                  unfold exactPushDelivSum at hcnt ⊢; exact Nat.le_antisymm hle (hcnt ▸ hen)
                have hfl := (heq2 hsumEq).1
                have h2 := hnotDeliv l 2 (by simp [exactTxInitStep, nodeOf, localRankOf])
                have h3 := hnotDeliv l 3 (by simp [exactTxInitStep, nodeOf, localRankOf])
                fin_cases d <;> simp [nodeOf] at hnd <;>
                  (cases hd0 : g.deliv (.data l r 0) <;> cases hd1 : g.deliv (.data l r 1) <;>
                   simp [hd0, hd1, h2, h3, eb2n] at hfl ⊢)
              have hWaitQ1 : st.val = 13 → ∀ d : Fin 4, nodeOf d = 1 → g.deliv (.data l r d) = true := fun hs13 d hnd => by
                have hev : ev.event = .wait (.delivered (pushCta r)) .ge (4 * l + 4) (.shmem .acquire) := by
                  simp [ev, exactPushRepStep, exactPushStep, exactPushStepKind, SourceExactFlags.repaired, hs13, mkStep]
                obtain ⟨old, hread, hen⟩ := fire_wait_extract fire hev
                have hcnt : old = exactPushDelivSum K g r := by
                  have hc := inv.cntPushDeliv r
                  simp only [Machine.count?] at hread
                  rw [hc] at hread; cases hread; exact inv.pushDelivEq r
                have hle4 : ∀ l' < K, eb2n (g.deliv (.data l' r 0)) + eb2n (g.deliv (.data l' r 1)) +
                    eb2n (g.deliv (.data l' r 2)) + eb2n (g.deliv (.data l' r 3)) ≤ 4 := fun _ _ => by
                  unfold eb2n; repeat (split_ifs <;> try omega)
                have hzero : ∀ l', l + 1 ≤ l' → l' < K →
                    eb2n (g.deliv (.data l' r 0)) + eb2n (g.deliv (.data l' r 1)) +
                    eb2n (g.deliv (.data l' r 2)) + eb2n (g.deliv (.data l' r 3)) = 0 := by
                  intro l' hle' _
                  have hn : ∀ d' : Fin 4, g.deliv (.data l' r d') = false := fun d' => by
                    cases hd : g.deliv (.data l' r d') with
                    | false => rfl
                    | true =>
                      obtain ⟨_, hti, _, _, _⟩ := inv.delivAt (.data l' r d') hd
                      simp [exactTagInit, TxTag.isMeta, TxTag.rank, exactTxInitStep] at hti
                      fin_cases d' <;> simp [nodeOf, localRankOf] at hti <;> omega
                  simp [hn 0, hn 1, hn 2, hn 3, eb2n]
                obtain ⟨hle, heq4⟩ := list_sum_prefix_four K (l + 1) (by omega) _ hle4 hzero
                have hsumEq : exactPushDelivSum K g r = 4 * (l + 1) := by
                  unfold exactPushDelivSum at hcnt ⊢; exact Nat.le_antisymm hle (hcnt ▸ hen)
                have hfl := heq4 hsumEq l (by omega)
                fin_cases d <;> simp [nodeOf] at hnd <;>
                  (cases hd0 : g.deliv (.data l r 0) <;> cases hd1 : g.deliv (.data l r 1) <;>
                   cases hd2 : g.deliv (.data l r 2) <;> cases hd3 : g.deliv (.data l r 3) <;>
                   simp [hd0, hd1, hd2, hd3, eb2n] at hfl ⊢)
              have hMetaBracketP : (st.val = 20 ∨ st.val = 21 ∨ st.val = 22) →
                  l * 42 + 31 < g.mEmit r ∧ g.mEmit r ≤ l * 42 + 39 := fun hst => by
                have h18 : l * 26 + 18 < g.pEmit r := by omega
                have hlo := (inv.ordGr2P l r h18).1
                have hhi : g.mEmit r ≤ l * 42 + 39 := by
                  by_contra hgt
                  have := (inv.ordGr3M l r (by omega)).1
                  omega
                exact ⟨hlo, hhi⟩
              have hWaitFwdP : ∀ srcLr : Fin 2, st.val = 20 + srcLr.val →
                  l * 42 + 28 + (localRankOf r).val < g.mEmit (rankOf (nodeOf r) srcLr) := fun srcLr hst => by
                obtain ⟨hlo, hhi⟩ := hMetaBracketP (by fin_cases srcLr <;> omega)
                have hfzc : fwdZeroCnt (g.mEmit r) srcLr = l + 1 := by
                  unfold fwdZeroCnt; fin_cases srcLr <;> (split_ifs <;> omega)
                have hev : ev.event = .wait (.word (fwdSigPad r srcLr)) .eq 1 (.shmem .acquire) := by
                  rcases fin2_cases srcLr with rfl | rfl <;>
                    (simp only [Fin.val_zero, Fin.val_one, Nat.add_zero] at hst;
                     simp [ev, exactPushRepStep, exactPushStep, exactPushStepKind, SourceExactFlags.repaired, hst, mkStep])
                obtain ⟨old, hread, hen⟩ := fire_wait_extract fire hev
                have hmemF := inv.memFwdSig r srcLr
                rw [hfzc] at hmemF
                simp only [Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceIte] at hmemF
                simp only [Machine.count?, hmemF] at hread
                cases hread
                have hbc : exactFwdBumpCnt (g.mEmit (rankOf (nodeOf r) srcLr)) (localRankOf r) = l + 1 := by
                  split_ifs at hen with h
                  · exact h
                  · simp [Cmp.holds] at hen
                unfold exactFwdBumpCnt at hbc
                split_ifs at hbc <;> omega
              have hWaitC14P : st.val = 22 → ∀ s0 : Fin 4, ∀ k : Fin 2, g.deliv (metaTag l s0 r k) = true := fun hst => by
                obtain ⟨hlo, hhi⟩ := hMetaBracketP (Or.inr (Or.inr hst))
                have hmzc : metaZeroCnt (g.mEmit r) = l + 1 := by
                  unfold metaZeroCnt; split_ifs <;> omega
                have hev : ev.event = .wait (.word (metaSigPad r)) .eq 8 (.shmem .acquire) := by
                  simp [ev, exactPushRepStep, exactPushStep, exactPushStepKind, hst, mkStep]
                obtain ⟨old, hread, hen⟩ := fire_wait_extract fire hev
                have hmemM := inv.memMetaSig r
                rw [hmzc] at hmemM
                simp only [Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceIte, Nat.add_sub_cancel] at hmemM
                simp only [Machine.count?, hmemM] at hread
                cases hread
                exact (metaDelivInLaunch_eq_eight_iff g r l).mp (by simpa using hen)
              have hRelaySigBracket : ∀ tn : Fin 2, st.val = (if tn = 0 then 9 else 15) →
                  relayZeroCnt (g.mEmit (relayOf r tn)) (nodeOf r) = l + 1 := fun tn hst => by
                have hgr1 : l * 42 + 9 < g.mEmit r := (inv.ordGr1P l r (by split_ifs at hst <;> omega)).1
                have hpeO : l * 42 + 6 < g.mEmit (relayOf r tn) := (inv.ordPeOpen l r (relayOf r tn) (by omega)).1
                have hhi : g.mEmit (relayOf r tn) ≤ l * 42 + 41 := by
                  by_contra hgt
                  have h40 := (inv.ordPeClose l (relayOf r tn) r (by omega)).1
                  have h24 := (inv.ordGr3M l r (by omega)).1
                  split_ifs at hst <;> omega
                unfold relayZeroCnt
                have := (nodeOf r).isLt
                split_ifs <;> omega
              -- Pending preservation for pushCta fire
              have hPending :
                  (∀ o ∈ pend', ∃ tag : TxTag, tag.launch < K ∧ exactTagInit g' tag = true ∧ g'.deliv tag = false ∧
                    o.owner = tag.owner ∧ o.transfer = exactTxTransfer p tag ∧ o.start = exactTagInitIdx g' tag ∧ o.values = none) ∧
                  (∀ tag : TxTag, tag.launch < K → exactTagInit g' tag = true → g'.deliv tag = false →
                    ∃ o ∈ pend', o.owner = tag.owner ∧ o.transfer = exactTxTransfer p tag ∧ o.start = exactTagInitIdx g' tag) ∧
                  (∀ pre o mid o' post, pend' = pre ++ o :: mid ++ o' :: post → o.start ≠ o'.start) := by
                rcases exactPushRepStep_init_classify p r l st with hni | ⟨d, hinitEv, hstepEq'⟩
                · have hpendEq : pend' = s.pending := fire_pending_eq_of_not_init fire hni
                  rw [hpendEq]
                  have hnotInit : ∀ tag : TxTag, exactTagInit g' tag = exactTagInit g tag ∧
                      (exactTagInit g tag = true → exactTagInitIdx g' tag = exactTagInitIdx g tag) := by
                    intro tag
                    have hneStep : tag.isMeta = false → tag.rank = r → exactTxInitStep tag ≠ g.pEmit r := by
                      intro hm htr heq
                      have hstepEmit := (exactTxInitStep_step_emit p tag).2 hm
                      have hdiv := (exactTxInitStep_div_mod tag).2 hm
                      rw [htr] at hstepEmit
                      rw [heq] at hstepEmit hdiv
                      have : ev.event = .initiate (exactTxTransfer p tag) := by
                        simp only [ev, st, l, hdiv]; exact congrArg Emission.event hstepEmit
                      exact hni (exactTxTransfer p tag) this
                    cases hm : tag.isMeta with
                    | true => simp [exactTagInit, exactTagInitIdx, hm, g']
                    | false =>
                      by_cases htr : tag.rank = r
                      · have hne := hneStep hm htr
                        have hup : g'.pEmit tag.rank = g.pEmit r + 1 := by dsimp only [g']; rw [htr, Function.update_self]
                        refine ⟨?_, fun h => ?_⟩
                        · simp only [exactTagInit, hm, Bool.false_eq_true, ↓reduceIte]; rw [hup, htr]
                          apply Bool.eq_iff_iff.mpr; simp only [decide_eq_true_eq]; constructor <;> intro <;> omega
                        · simp only [exactTagInit, hm, Bool.false_eq_true, ↓reduceIte, htr, decide_eq_true_eq] at h
                          dsimp only [exactTagInitIdx, g']; rw [hm, if_neg Bool.false_ne_true, if_neg Bool.false_ne_true, htr, Function.update_self, Function.update_of_ne (by omega)]
                      · simp [exactTagInit, exactTagInitIdx, hm, htr, g']
                  refine ⟨fun o ho => ?_, fun tag hl hti hd => ?_, inv.pendingNodup⟩
                  · obtain ⟨tag, h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingAll o ho
                    exact ⟨tag, h1, (hnotInit tag).1.trans h2, h3, h4, h5, h6.trans ((hnotInit tag).2 h2).symm, h7⟩
                  · have hti' : exactTagInit g tag = true := (hnotInit tag).1.symm.trans hti
                    obtain ⟨o, ho, h1, h2, h3⟩ := inv.pendingOfTag tag hl hti' hd
                    exact ⟨o, ho, h1, h2, h3.trans ((hnotInit tag).2 hti').symm⟩
                · have hstepEq : exactTxInitStep (.data l r d) = g.pEmit r := by omega
                  have hnbi : (dataPut l p r d).nbi = true := rfl
                  have hpendEq : pend' = ⟨ev.actor, dataPut l p r d, s.history.length, none⟩ :: s.pending :=
                    fire_pending_eq_of_init fire hinitEv hnbi
                  rw [hpendEq]
                  have hndel : g.deliv (.data l r d) = false := by
                    cases hd : g.deliv (.data l r d) with
                    | false => rfl
                    | true =>
                      obtain ⟨_, hti, _, _, _⟩ := inv.delivAt (.data l r d) hd
                      simp [exactTagInit, TxTag.isMeta, TxTag.rank, hstepEq] at hti
                  have hti_other : ∀ tag : TxTag, tag ≠ .data l r d →
                      exactTagInit g' tag = exactTagInit g tag ∧
                      (exactTagInit g tag = true → exactTagInitIdx g' tag = exactTagInitIdx g tag) := by
                    intro tag hne
                    cases hm : tag.isMeta with
                    | true => simp [exactTagInit, exactTagInitIdx, hm, g']
                    | false =>
                      by_cases htr : tag.rank = r
                      · have hneS : exactTxInitStep tag ≠ g.pEmit r := fun heq =>
                          hne (exactTxTag_inj_of_owner_step hm htr (heq.trans hstepEq.symm))
                        have hup : g'.pEmit tag.rank = g.pEmit r + 1 := by dsimp only [g']; rw [htr, Function.update_self]
                        refine ⟨?_, fun h => ?_⟩
                        · simp only [exactTagInit, hm, Bool.false_eq_true, ↓reduceIte]; rw [hup, htr]
                          apply Bool.eq_iff_iff.mpr; simp only [decide_eq_true_eq]; constructor <;> intro <;> omega
                        · simp only [exactTagInit, hm, Bool.false_eq_true, ↓reduceIte, htr, decide_eq_true_eq] at h
                          dsimp only [exactTagInitIdx, g']; rw [hm, if_neg Bool.false_ne_true, if_neg Bool.false_ne_true, htr, Function.update_self, Function.update_of_ne (by omega)]
                      · simp [exactTagInit, exactTagInitIdx, hm, htr, g']
                  refine ⟨fun o ho => ?_, fun tag hl hti hd => ?_, fun pre o mid o' post heq => ?_⟩
                  · rcases List.mem_cons.mp ho with rfl | hmem
                    · refine ⟨.data l r d, hhl, ?_, hndel, hact, rfl, ?_, rfl⟩
                      · simp [exactTagInit, TxTag.isMeta, TxTag.rank, hstepEq, g']
                      · simp [exactTagInitIdx, TxTag.isMeta, TxTag.rank, hstepEq, g']
                    · obtain ⟨tag, h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingAll o hmem
                      have hne : tag ≠ .data l r d := fun heq => by
                        subst heq; simp [exactTagInit, TxTag.isMeta, TxTag.rank, hstepEq] at h2
                      exact ⟨tag, h1, (hti_other tag hne).1.trans h2, h3, h4, h5,
                        h6.trans ((hti_other tag hne).2 h2).symm, h7⟩
                  · by_cases hte : tag = .data l r d
                    · subst hte
                      refine ⟨_, List.mem_cons_self, hact, rfl, ?_⟩
                      simp [exactTagInitIdx, TxTag.isMeta, TxTag.rank, hstepEq, g']
                    · have hti' := (hti_other tag hte).1.symm.trans hti
                      obtain ⟨o, ho, h1, h2, h3⟩ := inv.pendingOfTag tag hl hti' hd
                      exact ⟨o, List.mem_cons_of_mem _ ho, h1, h2, h3.trans ((hti_other tag hte).2 hti').symm⟩
                  · cases pre with
                    | nil =>
                      simp only [List.nil_append, List.cons_append, List.cons.injEq] at heq
                      have hoEq := heq.1; have htail := heq.2
                      have ho' : o' ∈ s.pending := by rw [htail]; simp
                      obtain ⟨tag', _, hti', _, _, _, hst', _⟩ := inv.pendingAll o' ho'
                      have hltLen : o'.start < s.history.length := by
                        rw [hst']; unfold exactTagInitIdx
                        cases hm : tag'.isMeta
                        · simp [exactTagInit, hm] at hti'; exact (inv.pEmitAt tag'.rank _ hti').1
                        · simp [exactTagInit, hm] at hti'; exact (inv.mEmitAt tag'.rank _ hti').1
                      rw [← hoEq]; dsimp only; omega
                    | cons x pre' =>
                      simp only [List.cons_append, List.cons.injEq] at heq
                      exact inv.pendingNodup pre' o mid o' post heq.2
              refine ⟨g', {
                mBounds := inv.mBounds
                pBounds := fun r' => by
                  by_cases h : r' = r
                  · subst h; simp only [g', Function.update_self]; omega
                  · simp only [g', Function.update_of_ne h]; exact inv.pBounds r'
                pcMeta := fun r' => by
                  simp only [Function.update_of_ne (metaCta_ne_pushCta r' r)]; exact inv.pcMeta r'
                pcPush := fun r' => by
                  by_cases h : r' = r
                  · subst h; simp only [g', Function.update_self]; exact Or.inl ⟨hse, trivial⟩
                  · simp only [g', Function.update_of_ne h, Function.update_of_ne (fun heq => h (pushCta_inj heq))]
                    exact inv.pcPush r'
                pcNone := fun a' ha' => by
                  dsimp only
                  rw [Function.update_of_ne (fun h => by subst h; simp [agentRole_pushCta] at ha')]
                  exact inv.pcNone a' ha'
                mSegAt := fun r' k hk => by
                  obtain ⟨h1, R, W, h2, h3⟩ := inv.mSegAt r' k hk
                  refine ⟨by dsimp only [g']; simp; omega, R, W, by dsimp only [g']; rw [getElem?_append_of_lt h1, h2], ?_⟩
                  rcases h3 with ⟨h3a, hR, hW⟩ | ⟨h3a, hR, hW⟩
                  · have hind := seg_reads_writes_indep_meta p r' (k / 42) ⟨k % 42, Nat.mod_lt _ (by decide)⟩ s.mem m'
                    exact Or.inl ⟨h3a, hR.trans hind.1, hW.trans hind.2⟩
                  · exact Or.inr ⟨h3a, hR, hW⟩
                mEmitAt := fun r' k hk => by
                  obtain ⟨h1, h2⟩ := inv.mEmitAt r' k hk
                  exact ⟨by dsimp only [g']; simp; omega, by dsimp only [g']; rw [getElem?_append_of_lt h1, h2]⟩
                pSegAt := fun r' k hk => by
                  obtain ⟨h1, R, W, h2, h3⟩ := inv.pSegAt r' k hk
                  refine ⟨by dsimp only [g']; simp; omega, R, W, by dsimp only [g']; rw [getElem?_append_of_lt h1, h2], ?_⟩
                  rcases h3 with ⟨h3a, hR, hW⟩ | ⟨h3a, hR, hW⟩
                  · have hind := seg_reads_writes_indep_push p r' (k / 26) ⟨k % 26, Nat.mod_lt _ (by decide)⟩ s.mem m'
                    exact Or.inl ⟨h3a, hR.trans hind.1, hW.trans hind.2⟩
                  · exact Or.inr ⟨h3a, hR, hW⟩
                pEmitAt := fun r' k hk => by
                  by_cases hr' : r' = r
                  · subst hr'; simp only [g', Function.update_self] at hk ⊢
                    by_cases hke : k = g.pEmit r'
                    · subst hke; simp only [Function.update_self]
                      exact ⟨by simp, getElem?_append_self⟩
                    · simp only [Function.update_of_ne hke]
                      obtain ⟨h1, h2⟩ := inv.pEmitAt r' k (by omega)
                      exact ⟨by simp; omega, by rw [getElem?_append_of_lt h1, h2]⟩
                  · simp only [g', Function.update_of_ne hr'] at hk ⊢
                    obtain ⟨h1, h2⟩ := inv.pEmitAt r' k hk
                    exact ⟨by simp; omega, by rw [getElem?_append_of_lt h1, h2]⟩
                delivAt := fun tag hd => by
                  obtain ⟨h1, h2, h3, h4, h5⟩ := inv.delivAt tag hd
                  have hne : tag.isMeta = false → tag.rank = r → exactTxInitStep tag < g.pEmit r := fun hm htr => by
                    simp [exactTagInit, hm, htr] at h2; exact h2
                  have hti' : exactTagInit g' tag = true := by
                    cases hm : tag.isMeta
                    · by_cases htr : tag.rank = r
                      · have := hne hm htr
                        have hup : g'.pEmit tag.rank = g.pEmit r + 1 := by dsimp only [g']; rw [htr, Function.update_self]
                        simp only [exactTagInit, hm, Bool.false_eq_true, ↓reduceIte, hup, decide_eq_true_eq]; omega
                      · simp [exactTagInit, hm, htr, g'] at h2 ⊢; exact h2
                    · simpa [exactTagInit, hm, g'] using h2
                  have hidxEq : exactTagInitIdx g' tag = exactTagInitIdx g tag := by
                    cases hm : tag.isMeta
                    · by_cases htr : tag.rank = r
                      · have := hne hm htr
                        simp [exactTagInitIdx, hm, htr, g', Function.update_of_ne (by omega : exactTxInitStep tag ≠ g.pEmit r)]
                      · simp [exactTagInitIdx, hm, htr, g']
                    · simp [exactTagInitIdx, hm, g']
                  rw [hidxEq]
                  exact ⟨h1, hti', by dsimp only [g']; simp; omega, h4, by dsimp only [g']; rw [getElem?_append_of_lt h3, h5]⟩
                mMono := inv.mMono
                pMono := fun r' => by
                  by_cases hr' : r' = r
                  · subst hr'; simp only [g', Function.update_self]
                    refine ⟨fun k hk => ?_, fun k hk => ?_⟩
                    · by_cases hke : k = g.pEmit r'
                      · subst hke; simp only [Function.update_self]; exact (inv.pSegAt r' (g.pEmit r') (by omega)).1
                      · rw [Function.update_of_ne hke]; exact (inv.pMono r').1 k (by omega)
                    · rw [Function.update_of_ne (by omega)]; exact (inv.pMono r').2 k hk
                  · simp only [g', Function.update_of_ne hr']; exact inv.pMono r'
                histExhaust := fun idx x hx => by
                  by_cases hlt' : idx < s.history.length
                  · rw [getElem?_append_of_lt hlt'] at hx
                    rcases inv.histExhaust idx x hx with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd, rfl⟩
                    · exact Or.inl ⟨r', k, hk, rfl⟩
                    · exact Or.inr (Or.inl ⟨r', k, hk, rfl⟩)
                    · exact Or.inr (Or.inr (Or.inl ⟨r', k, hk, rfl⟩))
                    · refine Or.inr (Or.inr (Or.inr (Or.inl ⟨r', k, ?_, ?_⟩)))
                      · by_cases h : r' = r
                        · subst h; simp only [g', Function.update_self]; omega
                        · simp only [g', Function.update_of_ne h]; exact hk
                      · by_cases h : r' = r
                        · subst h; simp only [g', Function.update_self, Function.update_of_ne (by omega : k ≠ g.pEmit r')]
                        · simp [g', h]
                    · exact or_inr4 ⟨tag, hd, rfl⟩
                  · have heq : idx = s.history.length := by
                      have hlen := (List.getElem?_eq_some_iff.mp hx).1; simp at hlen; omega
                    subst heq
                    exact Or.inr (Or.inr (Or.inr (Or.inl ⟨r, g.pEmit r, by simp [g'], by simp [g']⟩)))
                pendingAll := hPending.1
                pendingOfTag := hPending.2.1
                pendingNodup := hPending.2.2
                cntPeBar := by
                  rw [htr, exact_counter_value_append_no_set _ _ _ _ _ (fun b hb hbc => by
                    have := exactPushStep_bar_bump .repaired p r l st (c := peBar) trivial hb hbc
                    exact absurd this.1 (peBar_ne_gridBar' r))]
                  rw [inv.cntPeBar]
                  have hnb : ∀ b, ev.event.bump? = some b → b.counter ≠ peBar := fun b hb hbc =>
                    peBar_ne_gridBar' r (exactPushStep_bar_bump .repaired p r l st (c := peBar) trivial hb hbc).1
                  cases hb : ev.event.bump? with
                  | none => simp [g']; rfl
                  | some b => simp [g', hnb b hb]; rfl
                cntGridBar := fun r' => by
                  rw [htr, exact_counter_value_append_no_set _ _ _ _ _ (fun b hb hbc => by
                    obtain ⟨_, rfl, _⟩ := exactPushStep_bar_bump .repaired p r l st (c := gridBar r') trivial hb hbc
                    rfl)]
                  rw [inv.cntGridBar r']
                  unfold exactGridBarCount
                  by_cases hr' : r' = r
                  · subst hr'; simp only [g', Function.update_self, exactPushGridArr_succ_eq]
                    rw [exactPushRepStep_gridBar_bump_amt p r' l st]; dsimp only [st]; omega
                  · simp only [g', Function.update_of_ne hr']
                    have hne : ∀ b, ev.event.bump? = some b → b.counter ≠ gridBar r' := fun b hb hbc => by
                      obtain ⟨hgr, _, _⟩ := exactPushStep_bar_bump .repaired p r l st (c := gridBar r') trivial hb hbc
                      exact hr' (gridBar_inj' hgr)
                    cases hb : ev.event.bump? with
                    | none => simp
                    | some b => simp [hne b hb]
                cntPushDeliv := fun r' => by
                  rw [htr, exact_counter_value_append_no_set _ _ _ _ _ (fun b hb hbc =>
                    absurd hbc (exactPushRepStep_not_deliv_bump p r l st (pushCta r') b hb))]
                  rw [inv.cntPushDeliv r']
                  cases hb : ev.event.bump? with
                  | none => simp [g']
                  | some b => simp [g', exactPushRepStep_not_deliv_bump p r l st (pushCta r') b hb]
                cntFwdDeliv := fun r' => by
                  rw [htr, exact_counter_value_append_no_set _ _ _ _ _ (fun b hb hbc =>
                    absurd hbc (exactPushRepStep_not_deliv_bump p r l st (metaCta r') b hb))]
                  rw [inv.cntFwdDeliv r']
                  cases hb : ev.event.bump? with
                  | none => simp [g']
                  | some b => simp [g', exactPushRepStep_not_deliv_bump p r l st (metaCta r') b hb]
                pushDelivEq := inv.pushDelivEq
                fwdDelivEq := inv.fwdDelivEq
                ordPeOpen := inv.ordPeOpen
                ordPeClose := inv.ordPeClose
                ordGr1M := fun l' r' h => by
                  obtain ⟨h1, h2⟩ := inv.ordGr1M l' r' h
                  by_cases hr' : r' = r
                  · subst hr'; exact ⟨by simp [g']; omega, by simp [g', Function.update_of_ne (by omega : l' * 26 + 1 ≠ g.pEmit r'), h2]⟩
                  · simp [g', Function.update_of_ne hr']; exact ⟨h1, h2⟩
                ordGr1P := fun l' r' h => by
                  by_cases hr' : r' = r
                  · subst hr'; simp only [g', Function.update_self] at h ⊢
                    by_cases hke : l' * 26 + 2 = g.pEmit r'
                    · have hl' : l' = l := by omega
                      have hs2 : st.val = 2 := by omega
                      subst hl'
                      have h9 := hWaitGr1 hs2
                      rw [hke, Function.update_self]
                      exact ⟨h9, (inv.mEmitAt r' (l * 42 + 9) h9).1⟩
                    · rw [Function.update_of_ne hke]; exact inv.ordGr1P l' r' (by omega)
                  · simp only [g', Function.update_of_ne hr'] at h ⊢; exact inv.ordGr1P l' r' h
                ordGr2M := fun l' r' h => by
                  obtain ⟨h1, h2⟩ := inv.ordGr2M l' r' h
                  by_cases hr' : r' = r
                  · subst hr'; exact ⟨by simp [g']; omega, by simp [g', Function.update_of_ne (by omega : l' * 26 + 17 ≠ g.pEmit r'), h2]⟩
                  · simp [g', Function.update_of_ne hr']; exact ⟨h1, h2⟩
                ordGr2P := fun l' r' h => by
                  by_cases hr' : r' = r
                  · subst hr'; simp only [g', Function.update_self] at h ⊢
                    by_cases hke : l' * 26 + 18 = g.pEmit r'
                    · have hl' : l' = l := by omega
                      have hs18 : st.val = 18 := by omega
                      subst hl'
                      have h31 := hWaitGr2 hs18
                      rw [hke, Function.update_self]
                      exact ⟨h31, (inv.mEmitAt r' (l * 42 + 31) h31).1⟩
                    · rw [Function.update_of_ne hke]; exact inv.ordGr2P l' r' (by omega)
                  · simp only [g', Function.update_of_ne hr'] at h ⊢; exact inv.ordGr2P l' r' h
                ordGr3M := fun l' r' h => by
                  obtain ⟨h1, h2⟩ := inv.ordGr3M l' r' h
                  by_cases hr' : r' = r
                  · subst hr'; exact ⟨by simp [g']; omega, by simp [g', Function.update_of_ne (by omega : l' * 26 + 24 ≠ g.pEmit r'), h2]⟩
                  · simp [g', Function.update_of_ne hr']; exact ⟨h1, h2⟩
                ordGr3P := fun l' r' h => by
                  by_cases hr' : r' = r
                  · subst hr'; simp only [g', Function.update_self] at h ⊢
                    by_cases hke : l' * 26 + 25 = g.pEmit r'
                    · have hl' : l' = l := by omega
                      have hs25 : st.val = 25 := by omega
                      subst hl'
                      have h38 := hWaitGr3 hs25
                      rw [hke, Function.update_self]
                      exact ⟨h38, (inv.mEmitAt r' (l * 42 + 38) h38).1⟩
                    · rw [Function.update_of_ne hke]; exact inv.ordGr3P l' r' (by omega)
                  · simp only [g', Function.update_of_ne hr'] at h ⊢; exact inv.ordGr3P l' r' h
                ordC3MetaWait := inv.ordC3MetaWait
                ordC14MetaWaitP := fun l' d s0 k h => by
                  by_cases hdr : d = r
                  · subst hdr; simp only [g', Function.update_self] at h ⊢
                    by_cases hke : l' * 26 + 22 = g.pEmit d
                    · have hl' : l' = l := by omega
                      have hs22 : st.val = 22 := by omega
                      subst hl'
                      have hd := hWaitC14P hs22 s0 k
                      rw [hke, Function.update_self]
                      exact ⟨hd, (inv.delivAt _ hd).2.2.1⟩
                    · rw [Function.update_of_ne hke]; exact inv.ordC14MetaWaitP l' d s0 k (by omega)
                  · simp only [g', Function.update_of_ne hdr] at h ⊢; exact inv.ordC14MetaWaitP l' d s0 k h
                ordPushQuiet0 := fun l' s0 d hnd h => by
                  by_cases hsr : s0 = r
                  · subst hsr; simp only [g', Function.update_self] at h ⊢
                    by_cases hke : l' * 26 + 7 = g.pEmit s0
                    · have hl' : l' = l := by omega
                      have hs7 : st.val = 7 := by omega
                      subst hl'
                      have hd := hWaitQ0 hs7 d hnd
                      rw [hke, Function.update_self]
                      exact ⟨hd, (inv.delivAt _ hd).2.2.1⟩
                    · rw [Function.update_of_ne hke]; exact inv.ordPushQuiet0 l' s0 d hnd (by omega)
                  · simp only [g', Function.update_of_ne hsr] at h ⊢; exact inv.ordPushQuiet0 l' s0 d hnd h
                ordPushQuiet1 := fun l' s0 d hnd h => by
                  by_cases hsr : s0 = r
                  · subst hsr; simp only [g', Function.update_self] at h ⊢
                    by_cases hke : l' * 26 + 13 = g.pEmit s0
                    · have hl' : l' = l := by omega
                      have hs13 : st.val = 13 := by omega
                      subst hl'
                      have hd := hWaitQ1 hs13 d hnd
                      rw [hke, Function.update_self]
                      exact ⟨hd, (inv.delivAt _ hd).2.2.1⟩
                    · rw [Function.update_of_ne hke]; exact inv.ordPushQuiet1 l' s0 d hnd (by omega)
                  · simp only [g', Function.update_of_ne hsr] at h ⊢; exact inv.ordPushQuiet1 l' s0 d hnd h
                ordRelayWait := fun l' rl sn h => by
                  obtain ⟨h1, h2⟩ := inv.ordRelayWait l' rl sn h
                  dsimp only at h1 h2 ⊢
                  by_cases hsr : rankOf sn (localRankOf rl) = r
                  · have hup : g'.pEmit (rankOf sn (localRankOf rl)) = g.pEmit r + 1 := by dsimp only [g']; rw [hsr, Function.update_self]
                    have hne : l' * 26 + (if nodeOf rl = 0 then 9 else 15) ≠ g.pEmit r := by
                      rw [hsr] at h1; omega
                    rw [hsr] at h1 h2
                    exact ⟨by rw [hup]; omega, by simp only [g', hsr, Function.update_self, Function.update_of_ne hne]; exact h2⟩
                  · simp only [g', Function.update_of_ne hsr]; exact ⟨h1, h2⟩
                ordFwdQuiet := inv.ordFwdQuiet
                ordFwdWaitM := inv.ordFwdWaitM
                ordFwdWaitP := fun l' d srcLr h => by
                  by_cases hdr : d = r
                  · subst hdr; simp only [g', Function.update_self] at h ⊢
                    by_cases hke : l' * 26 + 20 + srcLr.val = g.pEmit d
                    · have hl' : l' = l := by fin_cases srcLr <;> omega
                      have hst : st.val = 20 + srcLr.val := by fin_cases srcLr <;> omega
                      subst hl'
                      have h28 := hWaitFwdP srcLr hst
                      rw [hke, Function.update_self]
                      exact ⟨h28, (inv.mEmitAt _ _ h28).1⟩
                    · rw [Function.update_of_ne hke]; exact inv.ordFwdWaitP l' d srcLr (by omega)
                  · simp only [g', Function.update_of_ne hdr] at h ⊢; exact inv.ordFwdWaitP l' d srcLr h
                memMetaSig := fun r' => by
                  rw [hmemEq _ (fun tn _ => metaSigPad_ne_relaySigPad r' _ _)]; exact inv.memMetaSig r'
                relayLockstep := fun r' sn => by
                  by_cases hsr : rankOf sn (localRankOf r') = r
                  · have hup : g'.pEmit (rankOf sn (localRankOf r')) = g.pEmit r + 1 := by dsimp only [g']; rw [hsr, Function.update_self]
                    rw [hup, exactRelayBumpCnt_succ]
                    by_cases hst : g.pEmit r % 26 = (if nodeOf r' = 0 then 9 else 15)
                    · have hr'Eq : r' = relayOf r (nodeOf r') := by
                        rw [← hsr, relayOf, localRankOf_rankOf, rankOf_node_local]
                      have hsnEq : sn = nodeOf r := by rw [← hsr, nodeOf_rankOf]
                      have hzc := hRelaySigBracket (nodeOf r') hst
                      rw [← hr'Eq, ← hsnEq] at hzc
                      have hbc : exactRelayBumpCnt (g.pEmit r) (nodeOf r') = l := by
                        unfold exactRelayBumpCnt; dsimp only [l]
                        rcases fin2_cases (nodeOf r') with hn | hn <;> rw [hn] at hst ⊢ <;>
                          (simp only [↓reduceIte, show (1 : Fin 2) ≠ 0 by decide] at hst ⊢; split_ifs <;> omega)
                      rw [if_pos hst, hzc, hbc]; omega
                    · rw [if_neg hst, Nat.add_zero]; simpa [hsr] using inv.relayLockstep r' sn
                  · have hup : g'.pEmit (rankOf sn (localRankOf r')) = g.pEmit (rankOf sn (localRankOf r')) := by simp [g', Function.update_of_ne hsr]
                    rw [hup]; exact inv.relayLockstep r' sn
                memRelaySig := fun r' sn => by
                  by_cases hhit : r' = relayOf r (nodeOf r') ∧ sn = nodeOf r ∧ g.pEmit r % 26 = (if nodeOf r' = 0 then 9 else 15)
                  · rcases hhit with ⟨hr'Eq, hsnEq, hst⟩
                    have hsr : rankOf sn (localRankOf r') = r := by rw [hr'Eq, hsnEq, relayOf, localRankOf_rankOf, rankOf_node_local]
                    have hzc := hRelaySigBracket (nodeOf r') hst
                    rw [← hr'Eq, ← hsnEq] at hzc
                    have hbc : exactRelayBumpCnt (g.pEmit r) (nodeOf r') = l := by
                      unfold exactRelayBumpCnt; dsimp only [l]
                      rcases fin2_cases (nodeOf r') with hn | hn <;> rw [hn] at hst ⊢ <;>
                        (simp only [↓reduceIte, show (1 : Fin 2) ≠ 0 by decide] at hst ⊢; split_ifs <;> omega)
                    have hev : ev.event = .bump ⟨.word (relaySigPad r' sn), .add, 1, .shmem .release⟩ := by
                      rw [hr'Eq, hsnEq]
                      have hst' : st.val = (if nodeOf r' = 0 then 9 else 15) := hst
                      rcases fin2_cases (nodeOf r') with hn | hn <;> rw [hn] at hst' ⊢ <;>
                        (simp only [↓reduceIte, show (1 : Fin 2) ≠ 0 by decide] at hst';
                         simp [ev, exactPushRepStep, exactPushStep, exactPushStepKind, hst', mkStep])
                    obtain ⟨old, hreadF, hcellM⟩ := fire_bump_word_mem fire (exactPushRepStep_data p r l st) hev
                    have hread := hreadF rfl
                    have hmemOld := inv.memRelaySig r' sn
                    rw [hzc, hsr, hbc] at hmemOld
                    rw [if_neg (by omega : l + 1 ≠ 0), if_neg (by omega : l ≠ l + 1)] at hmemOld
                    simp only [Machine.count?, hmemOld] at hread
                    cases hread
                    rw [hcellM]
                    have hup : exactRelayBumpCnt (g'.pEmit (rankOf sn (localRankOf r'))) (nodeOf r') = l + 1 := by
                      have hp : g'.pEmit (rankOf sn (localRankOf r')) = g.pEmit r + 1 := by dsimp only [g']; rw [hsr, Function.update_self]
                      rw [hp, exactRelayBumpCnt_succ, if_pos hst, hbc]
                    have hzc' : relayZeroCnt (g'.mEmit r') sn = l + 1 := hzc
                    dsimp only
                    simp only [hzc', hup, Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceIte, cast_eq, Nat.zero_add]
                  · have hneCell : ∀ tn : Fin 2, st.val = (if tn = 0 then 9 else 15) →
                        relaySigPad r' sn ≠ relaySigPad (relayOf r tn) (nodeOf r) := by
                      intro tn hst heq
                      obtain ⟨hrEq, hsnEq⟩ := relaySigPad_inj heq
                      have htn : nodeOf r' = tn := by rw [hrEq, relayOf, nodeOf_rankOf]
                      subst htn; exact hhit ⟨hrEq, hsnEq, hst⟩
                    rw [hmemEq _ hneCell]
                    by_cases hsr : rankOf sn (localRankOf r') = r
                    · have hneSt : g.pEmit r % 26 ≠ (if nodeOf r' = 0 then 9 else 15) := fun hst =>
                        hhit ⟨by rw [← hsr, relayOf, localRankOf_rankOf, rankOf_node_local],
                              by rw [← hsr, nodeOf_rankOf], hst⟩
                      have hbcEq : exactRelayBumpCnt (g'.pEmit (rankOf sn (localRankOf r'))) (nodeOf r') =
                          exactRelayBumpCnt (g.pEmit (rankOf sn (localRankOf r'))) (nodeOf r') := by
                        have hp : g'.pEmit (rankOf sn (localRankOf r')) = g.pEmit r + 1 := by dsimp only [g']; rw [hsr, Function.update_self]
                        rw [hp, exactRelayBumpCnt_succ, if_neg hneSt, Nat.add_zero, hsr]
                      have hzc' : relayZeroCnt (g'.mEmit r') sn = relayZeroCnt (g.mEmit r') sn := rfl
                      simp only [hzc', hbcEq]; exact inv.memRelaySig r' sn
                    · have hup : g'.pEmit (rankOf sn (localRankOf r')) = g.pEmit (rankOf sn (localRankOf r')) := by simp [g', Function.update_of_ne hsr]
                      have hzc' : relayZeroCnt (g'.mEmit r') sn = relayZeroCnt (g.mEmit r') sn := rfl
                      simp only [hzc', hup]; exact inv.memRelaySig r' sn
                fwdLockstep := inv.fwdLockstep
                memFwdSig := fun d lr => by
                  rw [hmemEq _ (fun tn _ => (relaySigPad_ne_fwdSigPad _ d _ lr).symm)]; exact inv.memFwdSig d lr
                memInSplits := fun s0 d => by rw [hmemEq _ (fun _ _ => by simp [inSplitsCell, relaySigPad])]; exact inv.memInSplits s0 d
                memInput := fun s0 idx => by rw [hmemEq _ (fun _ _ => by simp [inputCell, relaySigPad])]; exact inv.memInput s0 idx
                memPerNodeOff := fun r' d h => by rw [hmemEq _ (fun _ _ => by simp [perNodeOffCell, relaySigPad])]; exact inv.memPerNodeOff r' d h
                memInOff := fun r' d h => by rw [hmemEq _ (fun _ _ => by simp [inOffCell, relaySigPad])]; exact inv.memInOff r' d h
                memRecvSplits := fun l' d s0 hd => by rw [hmemEq _ (fun _ _ => by simp [exactRecvSplitsCell, relaySigPad])]; exact inv.memRecvSplits l' d s0 hd
                memRecvOffsets := fun l' d s0 hd => by rw [hmemEq _ (fun _ _ => by simp [exactRecvOffsetsCell, relaySigPad])]; exact inv.memRecvOffsets l' d s0 hd
                memOutSplits := fun d s0 h => by rw [hmemEq _ (fun _ _ => by simp [outSplitsCell, relaySigPad])]; exact inv.memOutSplits d s0 h
                memOutOff := fun d s0 h => by rw [hmemEq _ (fun _ _ => by simp [outOffCell, relaySigPad])]; exact inv.memOutOff d s0 h
                memRelayData := fun l' s0 d k hk hd => by rw [hmemEq _ (fun _ _ => by simp [Params.relayDataCell, relayCell, relaySigPad])]; exact inv.memRelayData l' s0 d k hk hd
                memRecvData := fun l' s0 d k hk hd => by rw [hmemEq _ (fun _ _ => by simp [Params.recvDataCell, recvCell, relaySigPad])]; exact inv.memRecvData l' s0 d k hk hd
                memOutputData := fun s0 d k hk h => by rw [hmemEq _ (fun _ _ => by simp [Params.outputDataCell, outputCell, relaySigPad])]; exact inv.memOutputData s0 d k hk h
                memFrame := fun q hnw => by
                  rw [hmemEq _ (fun tn _ heq => hnw (Or.inr (Or.inr (Or.inl ⟨relayOf r tn, ⟨1 + (nodeOf r).val, by have := (nodeOf r).isLt; omega⟩, by rw [heq, exactSigCellOf_relay]⟩))))]
                  exact inv.memFrame q hnw }⟩
  · rw [atPC] at hpc; cases hpc

private theorem exactInv_step_fire_meta {K : Nat} {reach : ShmemReach} {p : Params} {w : CellWrites}
    {init : DistState} {g : ExactGhost} {s : Config Nat}
    {r : Fin 4} {h : Emission} {t : List Emission} {k : List (Option MemCell) → Nat}
    {final : Machine} {vs : List (Option MemCell)}
    (inv : ExactInv K reach p w init g s)
    (atPC : s.pc (metaCta r) = some (.waiting h t k))
    (fg : FireGroup (sourceExactRepLaunch K reach p w) (metaCta r) s.toMachine (h :: t) final vs) :
    ∃ g', ExactInv K reach p w init g' { final with pc := Function.update s.pc (metaCta r) (some (.ready (k vs))) } := by
  let L := sourceExactRepLaunch K reach p w
  rcases inv.pcMeta r with ⟨_, hpc⟩ | ⟨hlt, hse, hpc⟩ | ⟨_, _, hpc⟩
  · rw [atPC] at hpc; cases hpc
  · rw [atPC] at hpc; cases hpc
    cases fg with
    | @cons _ _ m' pend' _ _ _ _ _ _ _ fire rest =>
      cases rest with
      | nil _ =>
              let st : Fin 42 := ⟨g.mEmit r % 42, Nat.mod_lt _ (by decide)⟩
              let l : Nat := g.mEmit r / 42
              let ev := (exactMetaRepStep p r l st).emit
              have hhl : l < K := by dsimp only [l]; omega
              have hge_eq : g.mEmit r = l * 42 + st.val := by dsimp only [l, st]; omega
              have hact : ev.actor = metaCta r := exactMetaStep_actor .repaired p r l st
              have htr : ∀ (m' : DistState) (pend' : List Outstanding),
                  ({ mem := m', history := s.history ++ [.issued (metaCta r) ev], pending := pend' } : Machine).trace =
                  s.trace ++ [(metaCta r, ev.event)] := fun _ _ => by
                simp [Machine.trace, List.filterMap_append, Occurrence.event?, hact]
              let g' : ExactGhost :=
                { g with
                  mEmit := Function.update g.mEmit r (g.mEmit r + 1)
                  mEmitIdx := Function.update g.mEmitIdx r (Function.update (g.mEmitIdx r) (g.mEmit r) s.history.length) }
              have hmemEq : ∀ q,
                  (∀ idx : Fin 5, st.val = idx.val → q ≠ exactSigCellOf r idx) →
                  (∀ dLr : Fin 2, st.val = 28 + dLr.val → q ≠ fwdSigPad (rankOf (nodeOf r) dLr) (localRankOf r)) →
                  m'.cell q = s.mem.cell q := fun q hneZ hneF =>
                fire_mem_eq_of_bump_guard fire q (exactMetaRepStep_data p r l st) fun b hb hbq => by
                  rcases exactMetaRepStep_word_bump p r l st b hb q hbq with ⟨idx, hst, hqEq⟩ | ⟨dLr, hst, hqEq⟩
                  · exact hneZ idx hst hqEq
                  · exact hneF dLr hst hqEq
              -- Wait/C8/fwdSig helper facts
              have hC8ZeroMetaEmpty : st.val = 0 → metaDelivInLaunch g r l = 0 := fun hs0 => by
                have hnone : ∀ (s0 : Fin 4) (k : Fin 2), g.deliv (metaTag l s0 r k) = false := fun s0 k => by
                  cases hd : g.deliv (metaTag l s0 r k) with
                  | false => rfl
                  | true =>
                    obtain ⟨_, hti, _, _, _⟩ := inv.delivAt (metaTag l s0 r k) hd
                    have hmGt : l * 42 + 7 < g.mEmit s0 := by
                      rcases fin2_cases k with rfl | rfl <;>
                        simp [metaTag, exactTagInit, TxTag.isMeta, TxTag.rank, exactTxInitStep] at hti <;> omega
                    have := (inv.ordPeOpen l s0 r hmGt).1; omega
                have h0 := hnone 0 0; have h1 := hnone 0 1; have h2 := hnone 1 0; have h3 := hnone 1 1
                have h4 := hnone 2 0; have h5 := hnone 2 1; have h6 := hnone 3 0; have h7 := hnone 3 1
                simp only [metaTag, ↓reduceIte, show (1 : Fin 2) ≠ 0 by decide] at h0 h1 h2 h3 h4 h5 h6 h7
                simp [metaDelivInLaunch, eb2n, h0, h1, h2, h3, h4, h5, h6, h7]
              have hC8ZeroRelayCnt : ∀ sn : Fin 2, st.val = 1 + sn.val →
                  exactRelayBumpCnt (g.pEmit (rankOf sn (localRankOf r))) (nodeOf r) = l := fun sn hs => by
                have hle : exactRelayBumpCnt (g.pEmit (rankOf sn (localRankOf r))) (nodeOf r) ≤ l := by
                  by_contra hgt
                  have hp : l * 26 + (if nodeOf r = 0 then 9 else 15) < g.pEmit (rankOf sn (localRankOf r)) := by
                    unfold exactRelayBumpCnt at hgt; split_ifs at hgt ⊢ <;> omega
                  have hm9 := (inv.ordGr1P l (rankOf sn (localRankOf r)) (by split_ifs at hp <;> omega)).1
                  have hr6 := (inv.ordPeOpen l (rankOf sn (localRankOf r)) r (by omega)).1
                  omega
                have hge : l ≤ exactRelayBumpCnt (g.pEmit (rankOf sn (localRankOf r))) (nodeOf r) := by
                  cases hl : l with
                  | zero => exact Nat.zero_le _
                  | succ l' =>
                    have hprev := (inv.ordRelayWait l' r sn (by have := sn.isLt; omega)).1
                    unfold exactRelayBumpCnt; split_ifs at hprev ⊢ <;> omega
                omega
              have hC8ZeroFwdCnt : ∀ lr : Fin 2, st.val = 3 + lr.val →
                  exactFwdBumpCnt (g.mEmit (rankOf (nodeOf r) lr)) (localRankOf r) = l := fun lr hs => by
                have hle : exactFwdBumpCnt (g.mEmit (rankOf (nodeOf r) lr)) (localRankOf r) ≤ l := by
                  by_contra hgt
                  have hm28 : l * 42 + 28 + (localRankOf r).val < g.mEmit (rankOf (nodeOf r) lr) := by
                    unfold exactFwdBumpCnt at hgt; split_ifs at hgt <;> omega
                  have hr6 := (inv.ordPeOpen l (rankOf (nodeOf r) lr) r (by omega)).1
                  omega
                have hge : l ≤ exactFwdBumpCnt (g.mEmit (rankOf (nodeOf r) lr)) (localRankOf r) := by
                  cases hl : l with
                  | zero => exact Nat.zero_le _
                  | succ l' =>
                    have hprev := (inv.ordFwdWaitM l' r lr (by have := lr.isLt; omega)).1
                    unfold exactFwdBumpCnt; split_ifs <;> omega
                omega
              have hFwdSigBracket : ∀ dLr : Fin 2, st.val = 28 + dLr.val →
                  fwdZeroCnt (g.mEmit (rankOf (nodeOf r) dLr)) (localRankOf r) = l + 1 := fun dLr hs => by
                have hlo := (inv.ordPeOpen l r (rankOf (nodeOf r) dLr) (by omega)).1
                have hhi : g.mEmit (rankOf (nodeOf r) dLr) ≤ l * 42 + 41 := by
                  by_contra hgt
                  have := (inv.ordPeClose l (rankOf (nodeOf r) dLr) r (by omega)).1; omega
                unfold fwdZeroCnt; have := (localRankOf r).isLt; split_ifs <;> omega
              have hWaitPeOpen : st.val = 7 → ∀ r₂ : Fin 4, l * 42 + 6 < g.mEmit r₂ := fun hs7 => by
                have hev : ev.event = .wait peBar .ge ((2 * l + 1) * 4) (.shmem .acquire) := by
                  simp [ev, exactMetaRepStep, exactMetaStep, exactMetaStepKind, hs7, mkStep]
                obtain ⟨old, hread, hen⟩ := fire_wait_extract fire hev
                have hcnt : old = exactPeBarCount g := by
                  have hc := inv.cntPeBar; simp only [peBar] at hc; simp only [Machine.count?, peBar] at hread
                  rw [hc] at hread; cases hread; rfl
                exact peBar_sync_open inv l (by rw [← hcnt]; exact hen)
              have hWaitPeClose : st.val = 41 → ∀ r₂ : Fin 4, l * 42 + 40 < g.mEmit r₂ := fun hs41 => by
                have hev : ev.event = .wait peBar .ge ((2 * l + 2) * 4) (.shmem .acquire) := by
                  simp [ev, exactMetaRepStep, exactMetaStep, exactMetaStepKind, hs41, mkStep]
                obtain ⟨old, hread, hen⟩ := fire_wait_extract fire hev
                have hcnt : old = exactPeBarCount g := by
                  have hc := inv.cntPeBar; simp only [peBar] at hc; simp only [Machine.count?, peBar] at hread
                  rw [hc] at hread; cases hread; rfl
                exact peBar_sync_close inv l (by rw [← hcnt]; exact hen)
              have hWaitGr1M : st.val = 10 → l * 26 + 1 < g.pEmit r := fun hs10 => by
                have hev : ev.event = .wait (gridBar r) .ge ((3 * l + 1) * 2) (.atomic .gpu .acquire) := by
                  simp [ev, exactMetaRepStep, exactMetaStep, exactMetaStepKind, hs10, mkStep]
                obtain ⟨old, hread, hen⟩ := fire_wait_extract fire hev
                have hcnt : old = exactGridBarCount g r := by
                  have hc := inv.cntGridBar r; simp only [gridBar] at hc; simp only [Machine.count?, gridBar] at hread
                  rw [hc] at hread; cases hread; rfl
                exact gr1_sync_m inv l r (by omega) (by rw [← hcnt]; exact hen)
              have hWaitGr2M : st.val = 32 → l * 26 + 17 < g.pEmit r := fun hs32 => by
                have hev : ev.event = .wait (gridBar r) .ge ((3 * l + 2) * 2) (.atomic .gpu .acquire) := by
                  simp [ev, exactMetaRepStep, exactMetaStep, exactMetaStepKind, hs32, mkStep]
                obtain ⟨old, hread, hen⟩ := fire_wait_extract fire hev
                have hcnt : old = exactGridBarCount g r := by
                  have hc := inv.cntGridBar r; simp only [gridBar] at hc; simp only [Machine.count?, gridBar] at hread
                  rw [hc] at hread; cases hread; rfl
                exact gr2_sync_m inv l r (by omega) (by rw [← hcnt]; exact hen)
              have hWaitGr3M : st.val = 39 → l * 26 + 24 < g.pEmit r := fun hs39 => by
                have hev : ev.event = .wait (gridBar r) .ge ((3 * l + 3) * 2) (.atomic .gpu .acquire) := by
                  simp [ev, exactMetaRepStep, exactMetaStep, exactMetaStepKind, hs39, mkStep]
                obtain ⟨old, hread, hen⟩ := fire_wait_extract fire hev
                have hcnt : old = exactGridBarCount g r := by
                  have hc := inv.cntGridBar r; simp only [gridBar] at hc; simp only [Machine.count?, gridBar] at hread
                  rw [hc] at hread; cases hread; rfl
                exact gr3_sync_m inv l r (by omega) (by rw [← hcnt]; exact hen)
              have hWaitC3 : st.val = 20 → ∀ (s0 : Fin 4) (k : Fin 2), g.deliv (metaTag l s0 r k) = true := fun hs20 => by
                have hev : ev.event = .wait (.word (metaSigPad r)) .eq 8 (.shmem .acquire) := by
                  simp [ev, exactMetaRepStep, exactMetaStep, exactMetaStepKind, hs20, mkStep]
                obtain ⟨old, hread, hen⟩ := fire_wait_extract fire hev
                have hmzc : metaZeroCnt (g.mEmit r) = l + 1 := by unfold metaZeroCnt; split_ifs <;> omega
                have hmemM := inv.memMetaSig r; rw [hmzc] at hmemM
                simp only [Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceIte, Nat.add_sub_cancel] at hmemM
                simp only [Machine.count?, hmemM] at hread; cases hread
                exact (metaDelivInLaunch_eq_eight_iff g r l).mp (by simpa using hen)
              have hWaitRelay : ∀ sn : Fin 2, st.val = 21 + sn.val →
                  l * 26 + (if nodeOf r = 0 then 9 else 15) < g.pEmit (rankOf sn (localRankOf r)) := fun sn hs => by
                have hev : ev.event = .wait (.word (relaySigPad r sn)) .ge 1 (.shmem .acquire) := by
                  rcases fin2_cases sn with rfl | rfl <;>
                    (simp only [Fin.val_zero, Fin.val_one, Nat.add_zero] at hs;
                     simp [ev, exactMetaRepStep, exactMetaStep, exactMetaStepKind, SourceExactFlags.repaired, hs, mkStep])
                obtain ⟨old, hread, hen⟩ := fire_wait_extract fire hev
                have hrzc : relayZeroCnt (g.mEmit r) sn = l + 1 := by
                  unfold relayZeroCnt; fin_cases sn <;> (split_ifs <;> omega)
                have hmemR := inv.memRelaySig r sn; rw [hrzc] at hmemR
                simp only [Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceIte] at hmemR
                simp only [Machine.count?, hmemR] at hread; cases hread
                have hbc : exactRelayBumpCnt (g.pEmit (rankOf sn (localRankOf r))) (nodeOf r) = l + 1 := by
                  split_ifs at hen with h
                  · exact h
                  · simp [Cmp.holds] at hen
                unfold exactRelayBumpCnt at hbc; dsimp only [l]
                rcases fin2_cases (nodeOf r) with hn | hn <;> rw [hn] at hbc ⊢ <;>
                  (simp only [↓reduceIte, show (1 : Fin 2) ≠ 0 by decide] at hbc ⊢; split_ifs at hbc <;> omega)
              have hWaitFwdQ : st.val = 27 → ∀ sn dLr : Fin 2,
                  g.deliv (.fwd l (rankOf sn (localRankOf r)) (rankOf (nodeOf r) dLr)) = true := fun hs27 sn dLr => by
                have hev : ev.event = .wait (.delivered (metaCta r)) .ge (4 * l + 4) (.shmem .acquire) := by
                  simp [ev, exactMetaRepStep, exactMetaStep, exactMetaStepKind, SourceExactFlags.repaired, hs27, mkStep]
                obtain ⟨old, hread, hen⟩ := fire_wait_extract fire hev
                have hcnt : old = exactFwdDelivSum K g r := by
                  have hc := inv.cntFwdDeliv r; simp only [Machine.count?] at hread; rw [hc] at hread; cases hread
                  exact inv.fwdDelivEq r
                have hle4 : ∀ l' < K,
                    let s0 := rankOf 0 (localRankOf r); let s1 := rankOf 1 (localRankOf r)
                    let d0 := rankOf (nodeOf r) 0; let d1 := rankOf (nodeOf r) 1
                    eb2n (g.deliv (.fwd l' s0 d0)) + eb2n (g.deliv (.fwd l' s1 d0)) +
                    eb2n (g.deliv (.fwd l' s0 d1)) + eb2n (g.deliv (.fwd l' s1 d1)) ≤ 4 := fun _ _ => by
                  dsimp only; unfold eb2n; repeat (split_ifs <;> try omega)
                have hzero : ∀ l', l + 1 ≤ l' → l' < K →
                    let s0 := rankOf 0 (localRankOf r); let s1 := rankOf 1 (localRankOf r)
                    let d0 := rankOf (nodeOf r) 0; let d1 := rankOf (nodeOf r) 1
                    eb2n (g.deliv (.fwd l' s0 d0)) + eb2n (g.deliv (.fwd l' s1 d0)) +
                    eb2n (g.deliv (.fwd l' s0 d1)) + eb2n (g.deliv (.fwd l' s1 d1)) = 0 := by
                  intro l' hle' _; dsimp only
                  have hn : ∀ sn' dLr' : Fin 2, g.deliv (.fwd l' (rankOf sn' (localRankOf r)) (rankOf (nodeOf r) dLr')) = false := fun sn' dLr' => by
                    cases hd : g.deliv (.fwd l' (rankOf sn' (localRankOf r)) (rankOf (nodeOf r) dLr')) with
                    | false => rfl
                    | true =>
                      obtain ⟨_, hti, _, _, _⟩ := inv.delivAt _ hd
                      simp [exactTagInit, TxTag.isMeta, TxTag.rank, relayOf, exactTxInitStep] at hti
                      have := sn'.isLt; have := dLr'.isLt; omega
                  simp [hn 0 0, hn 1 0, hn 0 1, hn 1 1, eb2n]
                obtain ⟨hle, heq4⟩ := list_sum_prefix_four K (l + 1) (by omega) _ hle4 hzero
                have hsumEq : exactFwdDelivSum K g r = 4 * (l + 1) := by
                  unfold exactFwdDelivSum at hcnt ⊢; exact Nat.le_antisymm hle (hcnt ▸ hen)
                have hfl := heq4 hsumEq l (by omega)
                fin_cases sn <;> fin_cases dLr <;>
                  (cases hd0 : g.deliv (.fwd l (rankOf 0 (localRankOf r)) (rankOf (nodeOf r) 0)) <;>
                   cases hd1 : g.deliv (.fwd l (rankOf 1 (localRankOf r)) (rankOf (nodeOf r) 0)) <;>
                   cases hd2 : g.deliv (.fwd l (rankOf 0 (localRankOf r)) (rankOf (nodeOf r) 1)) <;>
                   cases hd3 : g.deliv (.fwd l (rankOf 1 (localRankOf r)) (rankOf (nodeOf r) 1)) <;>
                   simp [hd0, hd1, hd2, hd3, eb2n] at hfl ⊢)
              have hWaitFwdM : ∀ srcLr : Fin 2, st.val = 34 + srcLr.val →
                  l * 42 + 28 + (localRankOf r).val < g.mEmit (rankOf (nodeOf r) srcLr) := fun srcLr hs => by
                have hev : ev.event = .wait (.word (fwdSigPad r srcLr)) .eq 1 (.shmem .acquire) := by
                  rcases fin2_cases srcLr with rfl | rfl <;>
                    (simp only [Fin.val_zero, Fin.val_one, Nat.add_zero] at hs;
                     simp [ev, exactMetaRepStep, exactMetaStep, exactMetaStepKind, SourceExactFlags.repaired, hs, mkStep])
                obtain ⟨old, hread, hen⟩ := fire_wait_extract fire hev
                have hfzc : fwdZeroCnt (g.mEmit r) srcLr = l + 1 := by
                  unfold fwdZeroCnt; fin_cases srcLr <;> (split_ifs <;> omega)
                have hmemF := inv.memFwdSig r srcLr; rw [hfzc] at hmemF
                simp only [Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceIte] at hmemF
                simp only [Machine.count?, hmemF] at hread; cases hread
                have hbc : exactFwdBumpCnt (g.mEmit (rankOf (nodeOf r) srcLr)) (localRankOf r) = l + 1 := by
                  split_ifs at hen with h
                  · exact h
                  · simp [Cmp.holds] at hen
                unfold exactFwdBumpCnt at hbc; dsimp only [l]; split_ifs at hbc <;> omega
              -- Pending preservation for metaCta fire
              have hPending :
                  (∀ o ∈ pend', ∃ tag : TxTag, tag.launch < K ∧ exactTagInit g' tag = true ∧ g'.deliv tag = false ∧
                    o.owner = tag.owner ∧ o.transfer = exactTxTransfer p tag ∧ o.start = exactTagInitIdx g' tag ∧ o.values = none) ∧
                  (∀ tag : TxTag, tag.launch < K → exactTagInit g' tag = true → g'.deliv tag = false →
                    ∃ o ∈ pend', o.owner = tag.owner ∧ o.transfer = exactTxTransfer p tag ∧ o.start = exactTagInitIdx g' tag) ∧
                  (∀ pre o mid o' post, pend' = pre ++ o :: mid ++ o' :: post → o.start ≠ o'.start) := by
                rcases exactMetaRepStep_init_classify p r l st with hni | ⟨tag0, htl0, htm0, htr0, hinitEv, hstepEq', hnbi⟩
                · have hpendEq : pend' = s.pending := fire_pending_eq_of_not_init fire hni
                  rw [hpendEq]
                  have hnotInit : ∀ tag : TxTag, exactTagInit g' tag = exactTagInit g tag ∧
                      (exactTagInit g tag = true → exactTagInitIdx g' tag = exactTagInitIdx g tag) := by
                    intro tag
                    have hneStep : tag.isMeta = true → tag.rank = r → exactTxInitStep tag ≠ g.mEmit r := by
                      intro hm htr heq
                      have hstepEmit := (exactTxInitStep_step_emit p tag).1 hm
                      have hdiv := (exactTxInitStep_div_mod tag).1 hm
                      rw [htr] at hstepEmit
                      rw [heq] at hstepEmit hdiv
                      have : ev.event = .initiate (exactTxTransfer p tag) := by
                        simp only [ev, st, l, hdiv]; exact congrArg Emission.event hstepEmit
                      exact hni (exactTxTransfer p tag) this
                    cases hm : tag.isMeta with
                    | false => simp [exactTagInit, exactTagInitIdx, hm, g']
                    | true =>
                      by_cases htr : tag.rank = r
                      · have hne := hneStep hm htr
                        have hup : g'.mEmit tag.rank = g.mEmit r + 1 := by dsimp only [g']; rw [htr, Function.update_self]
                        refine ⟨?_, fun h => ?_⟩
                        · simp only [exactTagInit, hm, ↓reduceIte]; rw [hup, htr]
                          apply Bool.eq_iff_iff.mpr; simp only [decide_eq_true_eq]; constructor <;> intro <;> omega
                        · simp only [exactTagInit, hm, ↓reduceIte, htr, decide_eq_true_eq] at h
                          dsimp only [exactTagInitIdx, g']; rw [hm, if_pos rfl, if_pos rfl, htr, Function.update_self, Function.update_of_ne (by omega)]
                      · simp [exactTagInit, exactTagInitIdx, hm, htr, g']
                  refine ⟨fun o ho => ?_, fun tag hl hti hd => ?_, inv.pendingNodup⟩
                  · obtain ⟨tag, h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingAll o ho
                    exact ⟨tag, h1, (hnotInit tag).1.trans h2, h3, h4, h5, h6.trans ((hnotInit tag).2 h2).symm, h7⟩
                  · have hti' := (hnotInit tag).1.symm.trans hti
                    obtain ⟨o, ho, h1, h2, h3⟩ := inv.pendingOfTag tag hl hti' hd
                    exact ⟨o, ho, h1, h2, h3.trans ((hnotInit tag).2 hti').symm⟩
                · have hstepEq : exactTxInitStep tag0 = g.mEmit r := by omega
                  have hpendEq : pend' = ⟨ev.actor, exactTxTransfer p tag0, s.history.length, none⟩ :: s.pending :=
                    fire_pending_eq_of_init fire hinitEv hnbi
                  rw [hpendEq]
                  have hndel : g.deliv tag0 = false := by
                    cases hd : g.deliv tag0 with
                    | false => rfl
                    | true =>
                      obtain ⟨_, hti, _, _, _⟩ := inv.delivAt tag0 hd
                      simp [exactTagInit, htm0, htr0, hstepEq] at hti
                  have hti_other : ∀ tag : TxTag, tag ≠ tag0 →
                      exactTagInit g' tag = exactTagInit g tag ∧
                      (exactTagInit g tag = true → exactTagInitIdx g' tag = exactTagInitIdx g tag) := by
                    intro tag hne
                    cases hm : tag.isMeta with
                    | false => simp [exactTagInit, exactTagInitIdx, hm, g']
                    | true =>
                      by_cases htr : tag.rank = r
                      · have hneS : exactTxInitStep tag ≠ g.mEmit r := fun heq =>
                          hne (exactTxTag_inj_of_owner_step (hm.trans htm0.symm) (htr.trans htr0.symm) (heq.trans hstepEq.symm))
                        have hup : g'.mEmit tag.rank = g.mEmit r + 1 := by dsimp only [g']; rw [htr, Function.update_self]
                        refine ⟨?_, fun h => ?_⟩
                        · simp only [exactTagInit, hm, ↓reduceIte]; rw [hup, htr]
                          apply Bool.eq_iff_iff.mpr; simp only [decide_eq_true_eq]; constructor <;> intro <;> omega
                        · simp only [exactTagInit, hm, ↓reduceIte, htr, decide_eq_true_eq] at h
                          dsimp only [exactTagInitIdx, g']; rw [hm, if_pos rfl, if_pos rfl, htr, Function.update_self, Function.update_of_ne (by omega)]
                      · simp [exactTagInit, exactTagInitIdx, hm, htr, g']
                  refine ⟨fun o ho => ?_, fun tag hl hti hd => ?_, fun pre o mid o' post heq => ?_⟩
                  · rcases List.mem_cons.mp ho with rfl | hmem
                    · refine ⟨tag0, htl0 ▸ hhl, ?_, hndel, by simp [hact, TxTag.owner, htm0, htr0], rfl, ?_, rfl⟩
                      · have hup : g'.mEmit tag0.rank = g.mEmit r + 1 := by dsimp only [g']; rw [htr0, Function.update_self]
                        simp only [exactTagInit, htm0, ↓reduceIte, hup, hstepEq, decide_eq_true_eq]; omega
                      · simp [exactTagInitIdx, htm0, htr0, hstepEq, g']
                    · obtain ⟨tag, h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingAll o hmem
                      have hne : tag ≠ tag0 := fun heq => by
                        subst heq; simp [exactTagInit, htm0, htr0, hstepEq] at h2
                      exact ⟨tag, h1, (hti_other tag hne).1.trans h2, h3, h4, h5,
                        h6.trans ((hti_other tag hne).2 h2).symm, h7⟩
                  · by_cases hte : tag = tag0
                    · subst hte
                      refine ⟨_, List.mem_cons_self, by simp [hact, TxTag.owner, htm0, htr0], rfl, ?_⟩
                      simp [exactTagInitIdx, htm0, htr0, hstepEq, g']
                    · have hti' := (hti_other tag hte).1.symm.trans hti
                      obtain ⟨o, ho, h1, h2, h3⟩ := inv.pendingOfTag tag hl hti' hd
                      exact ⟨o, List.mem_cons_of_mem _ ho, h1, h2, h3.trans ((hti_other tag hte).2 hti').symm⟩
                  · cases pre with
                    | nil =>
                      simp only [List.nil_append, List.cons_append, List.cons.injEq] at heq
                      have hoEq := heq.1; have htail := heq.2
                      have ho' : o' ∈ s.pending := by rw [htail]; simp
                      obtain ⟨tag', _, hti', _, _, _, hst', _⟩ := inv.pendingAll o' ho'
                      have hltLen : o'.start < s.history.length := by
                        rw [hst']; unfold exactTagInitIdx
                        cases hm : tag'.isMeta
                        · simp [exactTagInit, hm] at hti'; exact (inv.pEmitAt tag'.rank _ hti').1
                        · simp [exactTagInit, hm] at hti'; exact (inv.mEmitAt tag'.rank _ hti').1
                      rw [← hoEq]; dsimp only; omega
                    | cons x pre' =>
                      simp only [List.cons_append, List.cons.injEq] at heq
                      exact inv.pendingNodup pre' o mid o' post heq.2
              refine ⟨g', {
                mBounds := fun r' => by
                  by_cases h : r' = r
                  · subst h; simp only [g', Function.update_self]; omega
                  · simp only [g', Function.update_of_ne h]; exact inv.mBounds r'
                pBounds := inv.pBounds
                pcMeta := fun r' => by
                  by_cases h : r' = r
                  · subst h; simp only [g', Function.update_self]; exact Or.inl ⟨hse, trivial⟩
                  · simp only [g', Function.update_of_ne h, Function.update_of_ne (fun heq => h (metaCta_inj heq))]
                    exact inv.pcMeta r'
                pcPush := fun r' => by
                  simp only [Function.update_of_ne (fun h => metaCta_ne_pushCta r r' h.symm)]; exact inv.pcPush r'
                pcNone := fun a' ha' => by
                  dsimp only
                  rw [Function.update_of_ne (fun h => by subst h; simp [agentRole_metaCta] at ha')]
                  exact inv.pcNone a' ha'
                mSegAt := fun r' k hk => by
                  obtain ⟨h1, R, W, h2, h3⟩ := inv.mSegAt r' k hk
                  refine ⟨by dsimp only [g']; simp; omega, R, W, by dsimp only [g']; rw [getElem?_append_of_lt h1, h2], ?_⟩
                  rcases h3 with ⟨h3a, hR, hW⟩ | ⟨h3a, hR, hW⟩
                  · have hind := seg_reads_writes_indep_meta p r' (k / 42) ⟨k % 42, Nat.mod_lt _ (by decide)⟩ s.mem m'
                    exact Or.inl ⟨h3a, hR.trans hind.1, hW.trans hind.2⟩
                  · exact Or.inr ⟨h3a, hR, hW⟩
                mEmitAt := fun r' k hk => by
                  by_cases hr' : r' = r
                  · subst hr'; simp only [g', Function.update_self] at hk ⊢
                    by_cases hke : k = g.mEmit r'
                    · subst hke; simp only [Function.update_self]
                      exact ⟨by simp, getElem?_append_self⟩
                    · simp only [Function.update_of_ne hke]
                      obtain ⟨h1, h2⟩ := inv.mEmitAt r' k (by omega)
                      exact ⟨by simp; omega, by rw [getElem?_append_of_lt h1, h2]⟩
                  · simp only [g', Function.update_of_ne hr'] at hk ⊢
                    obtain ⟨h1, h2⟩ := inv.mEmitAt r' k hk
                    exact ⟨by simp; omega, by rw [getElem?_append_of_lt h1, h2]⟩
                pSegAt := fun r' k hk => by
                  obtain ⟨h1, R, W, h2, h3⟩ := inv.pSegAt r' k hk
                  refine ⟨by dsimp only [g']; simp; omega, R, W, by dsimp only [g']; rw [getElem?_append_of_lt h1, h2], ?_⟩
                  rcases h3 with ⟨h3a, hR, hW⟩ | ⟨h3a, hR, hW⟩
                  · have hind := seg_reads_writes_indep_push p r' (k / 26) ⟨k % 26, Nat.mod_lt _ (by decide)⟩ s.mem m'
                    exact Or.inl ⟨h3a, hR.trans hind.1, hW.trans hind.2⟩
                  · exact Or.inr ⟨h3a, hR, hW⟩
                pEmitAt := fun r' k hk => by
                  obtain ⟨h1, h2⟩ := inv.pEmitAt r' k hk
                  exact ⟨by dsimp only [g']; simp; omega, by dsimp only [g']; rw [getElem?_append_of_lt h1, h2]⟩
                delivAt := fun tag hd => by
                  obtain ⟨h1, h2, h3, h4, h5⟩ := inv.delivAt tag hd
                  have hne : tag.isMeta = true → tag.rank = r → exactTxInitStep tag < g.mEmit r := fun hm htr => by
                    simp [exactTagInit, hm, htr] at h2; exact h2
                  have hti' : exactTagInit g' tag = true := by
                    cases hm : tag.isMeta
                    · simpa [exactTagInit, hm, g'] using h2
                    · by_cases htr : tag.rank = r
                      · have := hne hm htr
                        have hup : g'.mEmit tag.rank = g.mEmit r + 1 := by dsimp only [g']; rw [htr, Function.update_self]
                        simp only [exactTagInit, hm, ↓reduceIte, hup, decide_eq_true_eq]; omega
                      · simp [exactTagInit, hm, htr, g'] at h2 ⊢; exact h2
                  have hidxEq : exactTagInitIdx g' tag = exactTagInitIdx g tag := by
                    cases hm : tag.isMeta
                    · simp [exactTagInitIdx, hm, g']
                    · by_cases htr : tag.rank = r
                      · have := hne hm htr
                        simp [exactTagInitIdx, hm, htr, g', Function.update_of_ne (by omega : exactTxInitStep tag ≠ g.mEmit r)]
                      · simp [exactTagInitIdx, hm, htr, g']
                  rw [hidxEq]
                  exact ⟨h1, hti', by dsimp only [g']; simp; omega, h4, by dsimp only [g']; rw [getElem?_append_of_lt h3, h5]⟩
                mMono := fun r' => by
                  by_cases hr' : r' = r
                  · subst hr'; simp only [g', Function.update_self]
                    refine ⟨fun k hk => ?_, fun k hk => ?_⟩
                    · by_cases hke : k = g.mEmit r'
                      · subst hke; simp only [Function.update_self]; exact (inv.mSegAt r' (g.mEmit r') (by omega)).1
                      · rw [Function.update_of_ne hke]; exact (inv.mMono r').1 k (by omega)
                    · rw [Function.update_of_ne (by omega)]; exact (inv.mMono r').2 k hk
                  · simp only [g', Function.update_of_ne hr']; exact inv.mMono r'
                pMono := inv.pMono
                histExhaust := fun idx x hx => by
                  by_cases hlt' : idx < s.history.length
                  · rw [getElem?_append_of_lt hlt'] at hx
                    rcases inv.histExhaust idx x hx with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd, rfl⟩
                    · exact Or.inl ⟨r', k, hk, rfl⟩
                    · refine Or.inr (Or.inl ⟨r', k, ?_, ?_⟩)
                      · by_cases h : r' = r
                        · subst h; simp only [g', Function.update_self]; omega
                        · simp only [g', Function.update_of_ne h]; exact hk
                      · by_cases h : r' = r
                        · subst h; simp only [g', Function.update_self, Function.update_of_ne (by omega : k ≠ g.mEmit r')]
                        · simp [g', h]
                    · exact Or.inr (Or.inr (Or.inl ⟨r', k, hk, rfl⟩))
                    · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨r', k, hk, rfl⟩)))
                    · exact or_inr4 ⟨tag, hd, rfl⟩
                  · have heq : idx = s.history.length := by
                      have hlen := (List.getElem?_eq_some_iff.mp hx).1; simp at hlen; omega
                    subst heq
                    exact Or.inr (Or.inl ⟨r, g.mEmit r, by simp [g'], by simp [g']⟩)
                pendingAll := hPending.1
                pendingOfTag := hPending.2.1
                pendingNodup := hPending.2.2
                cntPeBar := by
                  rw [htr, exact_counter_value_append_no_set _ _ _ _ _ (fun b hb hbc => by
                    rcases exactMetaStep_bar_bump .repaired p r l st (c := peBar) trivial hb hbc with ⟨_, rfl, _⟩ | ⟨hne, _, _⟩
                    · rfl
                    · exact absurd hne (peBar_ne_gridBar' r))]
                  rw [inv.cntPeBar]
                  unfold exactPeBarCount
                  have hupd : exactMetaPeArr (g'.mEmit 0) + exactMetaPeArr (g'.mEmit 1) +
                      exactMetaPeArr (g'.mEmit 2) + exactMetaPeArr (g'.mEmit 3) =
                      exactMetaPeArr (g.mEmit 0) + exactMetaPeArr (g.mEmit 1) +
                      exactMetaPeArr (g.mEmit 2) + exactMetaPeArr (g.mEmit 3) +
                      if g.mEmit r % 42 = 6 ∨ g.mEmit r % 42 = 40 then 1 else 0 := by
                    rcases fin4_cases r with rfl | rfl | rfl | rfl <;>
                      simp [g', exactMetaPeArr_succ_eq,
                        show (0 : Fin 4) ≠ 1 by decide, show (0 : Fin 4) ≠ 2 by decide, show (0 : Fin 4) ≠ 3 by decide,
                        show (1 : Fin 4) ≠ 0 by decide, show (1 : Fin 4) ≠ 2 by decide, show (1 : Fin 4) ≠ 3 by decide,
                        show (2 : Fin 4) ≠ 0 by decide, show (2 : Fin 4) ≠ 1 by decide, show (2 : Fin 4) ≠ 3 by decide,
                        show (3 : Fin 4) ≠ 0 by decide, show (3 : Fin 4) ≠ 1 by decide, show (3 : Fin 4) ≠ 2 by decide] <;>
                      omega
                  rw [hupd, exactMetaRepStep_peBar_bump_amt p r l st]
                cntGridBar := fun r' => by
                  rw [htr, exact_counter_value_append_no_set _ _ _ _ _ (fun b hb hbc => by
                    rcases exactMetaStep_bar_bump .repaired p r l st (c := gridBar r') trivial hb hbc with ⟨hne, _, _⟩ | ⟨_, rfl, _⟩
                    · exact absurd hne (peBar_ne_gridBar' r').symm
                    · rfl)]
                  rw [inv.cntGridBar r']
                  unfold exactGridBarCount
                  by_cases hr' : r' = r
                  · subst hr'; simp only [g', Function.update_self, exactMetaGridArr_succ_eq]
                    rw [exactMetaRepStep_gridBar_bump_amt p r' l st]; dsimp only [st]; omega
                  · simp only [g', Function.update_of_ne hr']
                    have hne : ∀ b, ev.event.bump? = some b → b.counter ≠ gridBar r' := fun b hb hbc => by
                      rcases exactMetaStep_bar_bump .repaired p r l st (c := gridBar r') trivial hb hbc with ⟨hne', _, _⟩ | ⟨hgr, _, _⟩
                      · exact peBar_ne_gridBar' r' hne'.symm
                      · exact hr' (gridBar_inj' hgr)
                    cases hb : ev.event.bump? with
                    | none => simp
                    | some b => simp [hne b hb]
                cntPushDeliv := fun r' => by
                  rw [htr, exact_counter_value_append_no_set _ _ _ _ _ (fun b hb hbc =>
                    absurd hbc (exactMetaRepStep_not_deliv_bump p r l st (pushCta r') b hb))]
                  rw [inv.cntPushDeliv r']
                  cases hb : ev.event.bump? with
                  | none => simp [g']
                  | some b => simp [g', exactMetaRepStep_not_deliv_bump p r l st (pushCta r') b hb]
                cntFwdDeliv := fun r' => by
                  rw [htr, exact_counter_value_append_no_set _ _ _ _ _ (fun b hb hbc =>
                    absurd hbc (exactMetaRepStep_not_deliv_bump p r l st (metaCta r') b hb))]
                  rw [inv.cntFwdDeliv r']
                  cases hb : ev.event.bump? with
                  | none => simp [g']
                  | some b => simp [g', exactMetaRepStep_not_deliv_bump p r l st (metaCta r') b hb]
                pushDelivEq := inv.pushDelivEq
                fwdDelivEq := inv.fwdDelivEq
                ordPeOpen := fun l' r₁ r₂ h => by
                  by_cases hr₁ : r₁ = r
                  · subst hr₁; simp only [g', Function.update_self] at h ⊢
                    by_cases hke : l' * 42 + 7 = g.mEmit r₁
                    · have hl' : l' = l := by omega
                      have hs7 : st.val = 7 := by omega
                      subst hl'
                      have h6 := hWaitPeOpen hs7 r₂
                      rw [hke, Function.update_self]
                      by_cases hr₂ : r₂ = r₁
                      · subst hr₂; simp only [Function.update_self, Function.update_of_ne (by omega : l * 42 + 6 ≠ g.mEmit r₂)]
                        exact ⟨by omega, (inv.mEmitAt r₂ (l * 42 + 6) h6).1⟩
                      · simp only [Function.update_of_ne hr₂]
                        exact ⟨h6, (inv.mEmitAt r₂ (l * 42 + 6) h6).1⟩
                    · obtain ⟨h6, hidx⟩ := inv.ordPeOpen l' r₁ r₂ (by omega)
                      rw [Function.update_of_ne hke]
                      by_cases hr₂ : r₂ = r₁
                      · subst hr₂; simp only [Function.update_self, Function.update_of_ne (by omega : l' * 42 + 6 ≠ g.mEmit r₂)]
                        exact ⟨by omega, hidx⟩
                      · simp only [Function.update_of_ne hr₂]; exact ⟨h6, hidx⟩
                  · simp only [g', Function.update_of_ne hr₁] at h ⊢
                    obtain ⟨h6, hidx⟩ := inv.ordPeOpen l' r₁ r₂ h
                    by_cases hr₂ : r₂ = r
                    · subst hr₂; simp only [Function.update_self, Function.update_of_ne (by omega : l' * 42 + 6 ≠ g.mEmit r₂)]
                      exact ⟨by omega, hidx⟩
                    · simp only [Function.update_of_ne hr₂]; exact ⟨h6, hidx⟩
                ordPeClose := fun l' r₁ r₂ h => by
                  by_cases hr₁ : r₁ = r
                  · subst hr₁; simp only [g', Function.update_self] at h ⊢
                    by_cases hke : l' * 42 + 41 = g.mEmit r₁
                    · have hl' : l' = l := by omega
                      have hs41 : st.val = 41 := by omega
                      subst hl'
                      have h40 := hWaitPeClose hs41 r₂
                      rw [hke, Function.update_self]
                      by_cases hr₂ : r₂ = r₁
                      · subst hr₂; simp only [Function.update_self, Function.update_of_ne (by omega : l * 42 + 40 ≠ g.mEmit r₂)]
                        exact ⟨by omega, (inv.mEmitAt r₂ (l * 42 + 40) h40).1⟩
                      · simp only [Function.update_of_ne hr₂]
                        exact ⟨h40, (inv.mEmitAt r₂ (l * 42 + 40) h40).1⟩
                    · obtain ⟨h40, hidx⟩ := inv.ordPeClose l' r₁ r₂ (by omega)
                      rw [Function.update_of_ne hke]
                      by_cases hr₂ : r₂ = r₁
                      · subst hr₂; simp only [Function.update_self, Function.update_of_ne (by omega : l' * 42 + 40 ≠ g.mEmit r₂)]
                        exact ⟨by omega, hidx⟩
                      · simp only [Function.update_of_ne hr₂]; exact ⟨h40, hidx⟩
                  · simp only [g', Function.update_of_ne hr₁] at h ⊢
                    obtain ⟨h40, hidx⟩ := inv.ordPeClose l' r₁ r₂ h
                    by_cases hr₂ : r₂ = r
                    · subst hr₂; simp only [Function.update_self, Function.update_of_ne (by omega : l' * 42 + 40 ≠ g.mEmit r₂)]
                      exact ⟨by omega, hidx⟩
                    · simp only [Function.update_of_ne hr₂]; exact ⟨h40, hidx⟩
                ordGr1M := fun l' r' h => by
                  by_cases hr' : r' = r
                  · subst hr'; simp only [g', Function.update_self] at h ⊢
                    by_cases hke : l' * 42 + 10 = g.mEmit r'
                    · have hl' : l' = l := by omega
                      have hs10 : st.val = 10 := by omega
                      subst hl'
                      have h1 := hWaitGr1M hs10
                      rw [hke, Function.update_self]; exact ⟨h1, (inv.pEmitAt r' (l * 26 + 1) h1).1⟩
                    · rw [Function.update_of_ne hke]; exact inv.ordGr1M l' r' (by omega)
                  · simp only [g', Function.update_of_ne hr'] at h ⊢; exact inv.ordGr1M l' r' h
                ordGr1P := fun l' r' h => by
                  obtain ⟨h1, h2⟩ := inv.ordGr1P l' r' h
                  by_cases hr' : r' = r
                  · subst hr'; exact ⟨by simp [g']; omega, by simp [g', Function.update_of_ne (by omega : l' * 42 + 9 ≠ g.mEmit r'), h2]⟩
                  · simp [g', Function.update_of_ne hr']; exact ⟨h1, h2⟩
                ordGr2M := fun l' r' h => by
                  by_cases hr' : r' = r
                  · subst hr'; simp only [g', Function.update_self] at h ⊢
                    by_cases hke : l' * 42 + 32 = g.mEmit r'
                    · have hl' : l' = l := by omega
                      have hs32 : st.val = 32 := by omega
                      subst hl'
                      have h17 := hWaitGr2M hs32
                      rw [hke, Function.update_self]; exact ⟨h17, (inv.pEmitAt r' (l * 26 + 17) h17).1⟩
                    · rw [Function.update_of_ne hke]; exact inv.ordGr2M l' r' (by omega)
                  · simp only [g', Function.update_of_ne hr'] at h ⊢; exact inv.ordGr2M l' r' h
                ordGr2P := fun l' r' h => by
                  obtain ⟨h1, h2⟩ := inv.ordGr2P l' r' h
                  by_cases hr' : r' = r
                  · subst hr'; exact ⟨by simp [g']; omega, by simp [g', Function.update_of_ne (by omega : l' * 42 + 31 ≠ g.mEmit r'), h2]⟩
                  · simp [g', Function.update_of_ne hr']; exact ⟨h1, h2⟩
                ordGr3M := fun l' r' h => by
                  by_cases hr' : r' = r
                  · subst hr'; simp only [g', Function.update_self] at h ⊢
                    by_cases hke : l' * 42 + 39 = g.mEmit r'
                    · have hl' : l' = l := by omega
                      have hs39 : st.val = 39 := by omega
                      subst hl'
                      have h24 := hWaitGr3M hs39
                      rw [hke, Function.update_self]; exact ⟨h24, (inv.pEmitAt r' (l * 26 + 24) h24).1⟩
                    · rw [Function.update_of_ne hke]; exact inv.ordGr3M l' r' (by omega)
                  · simp only [g', Function.update_of_ne hr'] at h ⊢; exact inv.ordGr3M l' r' h
                ordGr3P := fun l' r' h => by
                  obtain ⟨h1, h2⟩ := inv.ordGr3P l' r' h
                  by_cases hr' : r' = r
                  · subst hr'; exact ⟨by simp [g']; omega, by simp [g', Function.update_of_ne (by omega : l' * 42 + 38 ≠ g.mEmit r'), h2]⟩
                  · simp [g', Function.update_of_ne hr']; exact ⟨h1, h2⟩
                ordC3MetaWait := fun l' d s0 k h => by
                  by_cases hdr : d = r
                  · subst hdr; simp only [g', Function.update_self] at h ⊢
                    by_cases hke : l' * 42 + 20 = g.mEmit d
                    · have hl' : l' = l := by omega
                      have hs20 : st.val = 20 := by omega
                      subst hl'
                      have hd := hWaitC3 hs20 s0 k
                      rw [hke, Function.update_self]; exact ⟨hd, (inv.delivAt _ hd).2.2.1⟩
                    · rw [Function.update_of_ne hke]; exact inv.ordC3MetaWait l' d s0 k (by omega)
                  · simp only [g', Function.update_of_ne hdr] at h ⊢; exact inv.ordC3MetaWait l' d s0 k h
                ordC14MetaWaitP := inv.ordC14MetaWaitP
                ordPushQuiet0 := inv.ordPushQuiet0
                ordPushQuiet1 := inv.ordPushQuiet1
                ordRelayWait := fun l' rl sn h => by
                  by_cases hrl : rl = r
                  · subst hrl; simp only [g', Function.update_self] at h ⊢
                    by_cases hke : l' * 42 + 21 + sn.val = g.mEmit rl
                    · have hl' : l' = l := by fin_cases sn <;> omega
                      have hsn : st.val = 21 + sn.val := by fin_cases sn <;> omega
                      subst hl'
                      have hp := hWaitRelay sn hsn
                      rw [hke, Function.update_self]; exact ⟨hp, (inv.pEmitAt _ _ hp).1⟩
                    · rw [Function.update_of_ne hke]; exact inv.ordRelayWait l' rl sn (by omega)
                  · simp only [g', Function.update_of_ne hrl] at h ⊢; exact inv.ordRelayWait l' rl sn h
                ordFwdQuiet := fun l' rl sn dLr h => by
                  by_cases hrl : rl = r
                  · subst hrl; simp only [g', Function.update_self] at h ⊢
                    by_cases hke : l' * 42 + 27 = g.mEmit rl
                    · have hl' : l' = l := by omega
                      have hs27 : st.val = 27 := by omega
                      subst hl'
                      have hd := hWaitFwdQ hs27 sn dLr
                      rw [hke, Function.update_self]; exact ⟨hd, (inv.delivAt _ hd).2.2.1⟩
                    · rw [Function.update_of_ne hke]; exact inv.ordFwdQuiet l' rl sn dLr (by omega)
                  · simp only [g', Function.update_of_ne hrl] at h ⊢; exact inv.ordFwdQuiet l' rl sn dLr h
                ordFwdWaitM := fun l' d srcLr h => by
                  by_cases hdr : d = r
                  · subst hdr; simp only [g', Function.update_self] at h ⊢
                    by_cases hke : l' * 42 + 34 + srcLr.val = g.mEmit d
                    · have hl' : l' = l := by fin_cases srcLr <;> omega
                      have hst : st.val = 34 + srcLr.val := by fin_cases srcLr <;> omega
                      subst hl'
                      have h28 := hWaitFwdM srcLr hst
                      rw [hke, Function.update_self]
                      by_cases hrl : rankOf (nodeOf d) srcLr = d
                      · rw [hrl] at h28
                        have hne : l * 42 + 28 + (localRankOf d).val ≠ g.mEmit d := by omega
                        rw [hrl, Function.update_self, Function.update_self, Function.update_of_ne hne]
                        exact ⟨by omega, (inv.mEmitAt d _ h28).1⟩
                      · simp only [Function.update_of_ne hrl]; exact ⟨h28, (inv.mEmitAt _ _ h28).1⟩
                    · obtain ⟨h28, hidx⟩ := inv.ordFwdWaitM l' d srcLr (by omega)
                      rw [Function.update_of_ne hke]
                      by_cases hrl : rankOf (nodeOf d) srcLr = d
                      · rw [hrl] at h28 hidx
                        have hne : l' * 42 + 28 + (localRankOf d).val ≠ g.mEmit d := by omega
                        rw [hrl, Function.update_self, Function.update_self, Function.update_of_ne hne]
                        exact ⟨by omega, hidx⟩
                      · simp only [Function.update_of_ne hrl]; exact ⟨h28, hidx⟩
                  · simp only [g', Function.update_of_ne hdr] at h ⊢
                    obtain ⟨h28, hidx⟩ := inv.ordFwdWaitM l' d srcLr h
                    by_cases hrl : rankOf (nodeOf d) srcLr = r
                    · rw [hrl] at h28 hidx
                      have hne : l' * 42 + 28 + (localRankOf d).val ≠ g.mEmit r := by omega
                      rw [hrl, Function.update_self, Function.update_self, Function.update_of_ne hne]
                      exact ⟨by omega, hidx⟩
                    · simp only [Function.update_of_ne hrl]; exact ⟨h28, hidx⟩
                ordFwdWaitP := fun l' d srcLr h => by
                  obtain ⟨h28, hidx⟩ := inv.ordFwdWaitP l' d srcLr h
                  dsimp only at h28 hidx ⊢
                  by_cases hrl : rankOf (nodeOf d) srcLr = r
                  · rw [hrl] at h28 hidx
                    have hne : l' * 42 + 28 + (localRankOf d).val ≠ g.mEmit r := by omega
                    have hup : g'.mEmit (rankOf (nodeOf d) srcLr) = g.mEmit r + 1 := by dsimp only [g']; rw [hrl, Function.update_self]
                    exact ⟨by rw [hup]; omega, by dsimp only [g']; rw [hrl, Function.update_self, Function.update_of_ne hne]; exact hidx⟩
                  · simp only [g', Function.update_of_ne hrl]; exact ⟨h28, hidx⟩
                memMetaSig := fun r' => by
                  by_cases hhit : r' = r ∧ g.mEmit r % 42 = 0
                  · rcases hhit with ⟨rfl, hs0⟩
                    have hempty := hC8ZeroMetaEmpty hs0
                    have hs0' : st.val = 0 := hs0
                    have hev : ev.event = .bump ⟨.word (metaSigPad r'), .set, 0, .shmem .release⟩ := by
                      simp [ev, exactMetaRepStep, exactMetaStep, exactMetaStepKind, hs0', mkStep, exactSigCellOf]
                    obtain ⟨_, _, hcellM⟩ := fire_bump_word_mem fire (exactMetaRepStep_data p r' l st) hev
                    rw [hcellM]
                    have hmzc : metaZeroCnt (g'.mEmit r') = l + 1 := by
                      have hup : g'.mEmit r' = g.mEmit r' + 1 := by simp [g']
                      rw [hup, metaZeroCnt_succ, if_pos hs0]; unfold metaZeroCnt; dsimp only [l]; split_ifs <;> omega
                    have hdel : metaDelivInLaunch g' r' l = 0 := hempty
                    simp only [hmzc, Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceIte, Nat.add_sub_cancel, hdel]
                  · have hneZ : ∀ idx : Fin 5, st.val = idx.val → metaSigPad r' ≠ exactSigCellOf r idx := by
                      intro idx hst heq
                      rw [← exactSigCellOf_0] at heq
                      obtain ⟨rfl, hi⟩ := exactSigCellOf_inj heq
                      have : idx.val = 0 := congrArg Fin.val hi.symm
                      exact hhit ⟨rfl, by dsimp only [st] at hst; omega⟩
                    rw [hmemEq _ hneZ (fun dLr _ => metaSigPad_ne_fwdSigPad _ _ _)]
                    by_cases hr' : r' = r
                    · subst hr'
                      have hne0 : g.mEmit r' % 42 ≠ 0 := fun h0 => hhit ⟨rfl, h0⟩
                      simpa [g', Function.update_self, metaZeroCnt_succ, if_neg hne0] using inv.memMetaSig r'
                    · simpa [g', Function.update_of_ne hr'] using inv.memMetaSig r'
                relayLockstep := fun r' sn => by
                  by_cases hr' : r' = r
                  · subst hr'; simp only [g', Function.update_self, relayZeroCnt_succ]
                    by_cases hs : g.mEmit r' % 42 = 1 + sn.val
                    · have hbc := hC8ZeroRelayCnt sn hs
                      have hzc : relayZeroCnt (g.mEmit r') sn = l := by
                        unfold relayZeroCnt; fin_cases sn <;> (split_ifs <;> omega)
                      rw [if_pos hs, hbc, hzc]; omega
                    · rw [if_neg hs, Nat.add_zero]; exact inv.relayLockstep r' sn
                  · simp only [g', Function.update_of_ne hr']; exact inv.relayLockstep r' sn
                memRelaySig := fun r' sn => by
                  by_cases hhit : r' = r ∧ g.mEmit r % 42 = 1 + sn.val
                  · rcases hhit with ⟨rfl, hs⟩
                    have hbc := hC8ZeroRelayCnt sn hs
                    have hzc : relayZeroCnt (g.mEmit r') sn = l := by
                      unfold relayZeroCnt; fin_cases sn <;> (split_ifs <;> omega)
                    have hs' : st.val = 1 + sn.val := hs
                    have hev : ev.event = .bump ⟨.word (relaySigPad r' sn), .set, 0, .shmem .release⟩ := by
                      rcases fin2_cases sn with rfl | rfl <;>
                        simp [ev, exactMetaRepStep, exactMetaStep, exactMetaStepKind, hs', mkStep, exactSigCellOf]
                    obtain ⟨_, _, hcellM⟩ := fire_bump_word_mem fire (exactMetaRepStep_data p r' l st) hev
                    rw [hcellM]
                    simp [g', relayZeroCnt_succ, if_pos hs, hzc, hbc]
                  · have hneZ : ∀ idx : Fin 5, st.val = idx.val → relaySigPad r' sn ≠ exactSigCellOf r idx := by
                      intro idx hst heq
                      rw [← exactSigCellOf_relay] at heq
                      obtain ⟨rfl, hi⟩ := exactSigCellOf_inj heq
                      have : idx.val = 1 + sn.val := congrArg Fin.val hi.symm
                      exact hhit ⟨rfl, by dsimp only [st] at hst; omega⟩
                    rw [hmemEq _ hneZ (fun dLr _ => relaySigPad_ne_fwdSigPad _ _ _ _)]
                    by_cases hr' : r' = r
                    · subst hr'
                      have hne : g.mEmit r' % 42 ≠ 1 + sn.val := fun h => hhit ⟨rfl, h⟩
                      simpa [g', Function.update_self, relayZeroCnt_succ, if_neg hne] using inv.memRelaySig r' sn
                    · simpa [g', Function.update_of_ne hr'] using inv.memRelaySig r' sn
                fwdLockstep := fun d lr => by
                  by_cases hzero : d = r ∧ g.mEmit r % 42 = 3 + lr.val
                  · rcases hzero with ⟨rfl, hs⟩
                    have hbc := hC8ZeroFwdCnt lr hs
                    have hzc : fwdZeroCnt (g.mEmit d) lr = l := by
                      unfold fwdZeroCnt; fin_cases lr <;> (split_ifs <;> omega)
                    have hbcEq : exactFwdBumpCnt (g'.mEmit (rankOf (nodeOf d) lr)) (localRankOf d) = l := by
                      by_cases hrl : rankOf (nodeOf d) lr = d
                      · have hup : g'.mEmit (rankOf (nodeOf d) lr) = g.mEmit d + 1 := by dsimp only [g']; rw [hrl, Function.update_self]
                        rw [hup, exactFwdBumpCnt_succ, if_neg (by have := lr.isLt; have := (localRankOf d).isLt; omega), Nat.add_zero]
                        simpa [hrl] using hbc
                      · have hup : g'.mEmit (rankOf (nodeOf d) lr) = g.mEmit (rankOf (nodeOf d) lr) := by simp [g', Function.update_of_ne hrl]
                        rw [hup]; exact hbc
                    have hzcEq : fwdZeroCnt (g'.mEmit d) lr = l + 1 := by
                      have hup : g'.mEmit d = g.mEmit d + 1 := by simp [g']
                      rw [hup, fwdZeroCnt_succ, if_pos hs, hzc]
                    rw [hbcEq, hzcEq]; omega
                  · by_cases hsig : rankOf (nodeOf d) lr = r ∧ g.mEmit r % 42 = 28 + (localRankOf d).val
                    · rcases hsig with ⟨hrl, hs⟩
                      have hdEq : d = rankOf (nodeOf r) (localRankOf d) := by
                        rw [← hrl, nodeOf_rankOf, rankOf_node_local]
                      have hlrEq : lr = localRankOf r := by rw [← hrl, localRankOf_rankOf]
                      have hzc := hFwdSigBracket (localRankOf d) hs
                      rw [← hdEq, ← hlrEq] at hzc
                      have hbc : exactFwdBumpCnt (g.mEmit r) (localRankOf d) = l := by
                        unfold exactFwdBumpCnt; dsimp only [l]
                        have := (localRankOf d).isLt; split_ifs <;> omega
                      have hzcEq : fwdZeroCnt (g'.mEmit d) lr = l + 1 := by
                        by_cases hdr : d = r
                        · subst hdr
                          have hup : g'.mEmit d = g.mEmit d + 1 := by simp [g']
                          rw [hup, fwdZeroCnt_succ, if_neg (by have := lr.isLt; have := (localRankOf d).isLt; omega), Nat.add_zero]; exact hzc
                        · have hup : g'.mEmit d = g.mEmit d := by simp [g', Function.update_of_ne hdr]
                          rw [hup]; exact hzc
                      have hbcEq : exactFwdBumpCnt (g'.mEmit (rankOf (nodeOf d) lr)) (localRankOf d) = l + 1 := by
                        have hup : g'.mEmit (rankOf (nodeOf d) lr) = g.mEmit r + 1 := by dsimp only [g']; rw [hrl, Function.update_self]
                        rw [hup, exactFwdBumpCnt_succ, if_pos hs, hbc]
                      rw [hzcEq, hbcEq]; omega
                    · have hzcEq : fwdZeroCnt (g'.mEmit d) lr = fwdZeroCnt (g.mEmit d) lr := by
                        by_cases hdr : d = r
                        · subst hdr
                          have hup : g'.mEmit d = g.mEmit d + 1 := by simp [g']
                          rw [hup, fwdZeroCnt_succ, if_neg (fun h => hzero ⟨rfl, h⟩), Nat.add_zero]
                        · have hup : g'.mEmit d = g.mEmit d := by simp [g', Function.update_of_ne hdr]
                          rw [hup]
                      have hbcEq : exactFwdBumpCnt (g'.mEmit (rankOf (nodeOf d) lr)) (localRankOf d) =
                          exactFwdBumpCnt (g.mEmit (rankOf (nodeOf d) lr)) (localRankOf d) := by
                        by_cases hrl : rankOf (nodeOf d) lr = r
                        · have hup : g'.mEmit (rankOf (nodeOf d) lr) = g.mEmit r + 1 := by dsimp only [g']; rw [hrl, Function.update_self]
                          rw [hup, exactFwdBumpCnt_succ, if_neg (fun h => hsig ⟨hrl, h⟩), Nat.add_zero, hrl]
                        · have hup : g'.mEmit (rankOf (nodeOf d) lr) = g.mEmit (rankOf (nodeOf d) lr) := by simp [g', Function.update_of_ne hrl]
                          rw [hup]
                      rw [hzcEq, hbcEq]; exact inv.fwdLockstep d lr
                memFwdSig := fun d lr => by
                  by_cases hzero : d = r ∧ g.mEmit r % 42 = 3 + lr.val
                  · rcases hzero with ⟨rfl, hs⟩
                    have hbc := hC8ZeroFwdCnt lr hs
                    have hzc : fwdZeroCnt (g.mEmit d) lr = l := by
                      unfold fwdZeroCnt; fin_cases lr <;> (split_ifs <;> omega)
                    have hs' : st.val = 3 + lr.val := hs
                    have hev : ev.event = .bump ⟨.word (fwdSigPad d lr), .set, 0, .shmem .release⟩ := by
                      rcases fin2_cases lr with rfl | rfl <;>
                        (simp only [Fin.val_zero, Fin.val_one, Nat.add_zero] at hs';
                         simp [ev, exactMetaRepStep, exactMetaStep, exactMetaStepKind, hs', mkStep, exactSigCellOf])
                    obtain ⟨_, _, hcellM⟩ := fire_bump_word_mem fire (exactMetaRepStep_data p d l st) hev
                    rw [hcellM]
                    have hbcEq : exactFwdBumpCnt (g'.mEmit (rankOf (nodeOf d) lr)) (localRankOf d) = l := by
                      by_cases hrl : rankOf (nodeOf d) lr = d
                      · have hup : g'.mEmit (rankOf (nodeOf d) lr) = g.mEmit d + 1 := by dsimp only [g']; rw [hrl, Function.update_self]
                        rw [hup, exactFwdBumpCnt_succ, if_neg (by have := lr.isLt; have := (localRankOf d).isLt; omega), Nat.add_zero]
                        simpa [hrl] using hbc
                      · have hup : g'.mEmit (rankOf (nodeOf d) lr) = g.mEmit (rankOf (nodeOf d) lr) := by simp [g', Function.update_of_ne hrl]
                        rw [hup]; exact hbc
                    have hzcEq : fwdZeroCnt (g'.mEmit d) lr = l + 1 := by
                      have hup : g'.mEmit d = g.mEmit d + 1 := by simp [g']
                      rw [hup, fwdZeroCnt_succ, if_pos hs, hzc]
                    simp only [hzcEq, hbcEq, Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceIte,
                      show l ≠ l + 1 by omega]
                  · by_cases hsig : rankOf (nodeOf d) lr = r ∧ g.mEmit r % 42 = 28 + (localRankOf d).val
                    · rcases hsig with ⟨hrl, hs⟩
                      have hdEq : d = rankOf (nodeOf r) (localRankOf d) := by
                        rw [← hrl, nodeOf_rankOf, rankOf_node_local]
                      have hlrEq : lr = localRankOf r := by rw [← hrl, localRankOf_rankOf]
                      have hzc := hFwdSigBracket (localRankOf d) hs
                      rw [← hdEq, ← hlrEq] at hzc
                      have hbc : exactFwdBumpCnt (g.mEmit r) (localRankOf d) = l := by
                        unfold exactFwdBumpCnt; dsimp only [l]
                        have := (localRankOf d).isLt; split_ifs <;> omega
                      have hs' : st.val = 28 + (localRankOf d).val := hs
                      have hev : ev.event = .bump ⟨.word (fwdSigPad d lr), .set, 1, .shmem .release⟩ := by
                        rw [hdEq, hlrEq]
                        rcases fin2_cases (localRankOf d) with hlr' | hlr' <;> rw [hlr'] at hs' ⊢ <;>
                          (simp only [Fin.val_zero, Fin.val_one, Nat.add_zero] at hs';
                           simp [ev, exactMetaRepStep, exactMetaStep, exactMetaStepKind, hs', mkStep])
                      obtain ⟨_, _, hcellM⟩ := fire_bump_word_mem fire (exactMetaRepStep_data p r l st) hev
                      rw [hcellM]
                      have hzcEq : fwdZeroCnt (g'.mEmit d) lr = l + 1 := by
                        by_cases hdr : d = r
                        · subst hdr
                          have hup : g'.mEmit d = g.mEmit d + 1 := by simp [g']
                          rw [hup, fwdZeroCnt_succ, if_neg (by have := lr.isLt; have := (localRankOf d).isLt; omega), Nat.add_zero]; exact hzc
                        · have hup : g'.mEmit d = g.mEmit d := by simp [g', Function.update_of_ne hdr]
                          rw [hup]; exact hzc
                      have hbcEq : exactFwdBumpCnt (g'.mEmit (rankOf (nodeOf d) lr)) (localRankOf d) = l + 1 := by
                        have hup : g'.mEmit (rankOf (nodeOf d) lr) = g.mEmit r + 1 := by dsimp only [g']; rw [hrl, Function.update_self]
                        rw [hup, exactFwdBumpCnt_succ, if_pos hs, hbc]
                      simp only [hzcEq, hbcEq, Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceIte]
                    · have hneZ : ∀ idx : Fin 5, st.val = idx.val → fwdSigPad d lr ≠ exactSigCellOf r idx := by
                        intro idx hst heq
                        rw [← exactSigCellOf_fwd] at heq
                        obtain ⟨rfl, hi⟩ := exactSigCellOf_inj heq
                        have : idx.val = 3 + lr.val := congrArg Fin.val hi.symm
                        exact hzero ⟨rfl, by dsimp only [st] at hst; omega⟩
                      have hneF : ∀ dLr : Fin 2, st.val = 28 + dLr.val →
                          fwdSigPad d lr ≠ fwdSigPad (rankOf (nodeOf r) dLr) (localRankOf r) := by
                        intro dLr hst heq
                        obtain ⟨hdEq, hlrEq⟩ := fwdSigPad_inj heq
                        have hrl : rankOf (nodeOf d) lr = r := by rw [hdEq, hlrEq, nodeOf_rankOf, rankOf_node_local]
                        have hdlr : localRankOf d = dLr := by rw [hdEq, localRankOf_rankOf]
                        exact hsig ⟨hrl, by rw [hdlr]; exact hst⟩
                      rw [hmemEq _ hneZ hneF]
                      have hzcEq : fwdZeroCnt (g'.mEmit d) lr = fwdZeroCnt (g.mEmit d) lr := by
                        by_cases hdr : d = r
                        · subst hdr
                          have hup : g'.mEmit d = g.mEmit d + 1 := by simp [g']
                          rw [hup, fwdZeroCnt_succ, if_neg (fun h => hzero ⟨rfl, h⟩), Nat.add_zero]
                        · have hup : g'.mEmit d = g.mEmit d := by simp [g', Function.update_of_ne hdr]
                          rw [hup]
                      have hbcEq : exactFwdBumpCnt (g'.mEmit (rankOf (nodeOf d) lr)) (localRankOf d) =
                          exactFwdBumpCnt (g.mEmit (rankOf (nodeOf d) lr)) (localRankOf d) := by
                        by_cases hrl : rankOf (nodeOf d) lr = r
                        · have hup : g'.mEmit (rankOf (nodeOf d) lr) = g.mEmit r + 1 := by dsimp only [g']; rw [hrl, Function.update_self]
                          rw [hup, exactFwdBumpCnt_succ, if_neg (fun h => hsig ⟨hrl, h⟩), Nat.add_zero, hrl]
                        · have hup : g'.mEmit (rankOf (nodeOf d) lr) = g.mEmit (rankOf (nodeOf d) lr) := by simp [g', Function.update_of_ne hrl]
                          rw [hup]
                      simp only [hzcEq, hbcEq]; exact inv.memFwdSig d lr
                memInSplits := fun s0 d => by rw [hmemEq _ (fun _ _ => by intro h; have := congrArg Addr.region h; rw [exactSigCellOf_region] at this; simp [inSplitsCell] at this) (fun _ _ => by simp [inSplitsCell, fwdSigPad])]; exact inv.memInSplits s0 d
                memInput := fun s0 idx => by rw [hmemEq _ (fun _ _ => by intro h; have := congrArg Addr.region h; rw [exactSigCellOf_region] at this; simp [inputCell] at this) (fun _ _ => by simp [inputCell, fwdSigPad])]; exact inv.memInput s0 idx
                memPerNodeOff := fun r' d h => by rw [hmemEq _ (fun _ _ => by intro h'; have := congrArg Addr.region h'; rw [exactSigCellOf_region] at this; simp [perNodeOffCell] at this) (fun _ _ => by simp [perNodeOffCell, fwdSigPad])]; exact inv.memPerNodeOff r' d h
                memInOff := fun r' d h => by rw [hmemEq _ (fun _ _ => by intro h'; have := congrArg Addr.region h'; rw [exactSigCellOf_region] at this; simp [inOffCell] at this) (fun _ _ => by simp [inOffCell, fwdSigPad])]; exact inv.memInOff r' d h
                memRecvSplits := fun l' d s0 hd => by rw [hmemEq _ (fun _ _ => by intro h'; have := congrArg Addr.region h'; rw [exactSigCellOf_region] at this; simp [exactRecvSplitsCell] at this) (fun _ _ => by simp [exactRecvSplitsCell, fwdSigPad])]; exact inv.memRecvSplits l' d s0 hd
                memRecvOffsets := fun l' d s0 hd => by rw [hmemEq _ (fun _ _ => by intro h'; have := congrArg Addr.region h'; rw [exactSigCellOf_region] at this; simp [exactRecvOffsetsCell] at this) (fun _ _ => by simp [exactRecvOffsetsCell, fwdSigPad])]; exact inv.memRecvOffsets l' d s0 hd
                memOutSplits := fun d s0 h => by rw [hmemEq _ (fun _ _ => by intro h'; have := congrArg Addr.region h'; rw [exactSigCellOf_region] at this; simp [outSplitsCell] at this) (fun _ _ => by simp [outSplitsCell, fwdSigPad])]; exact inv.memOutSplits d s0 h
                memOutOff := fun d s0 h => by rw [hmemEq _ (fun _ _ => by intro h'; have := congrArg Addr.region h'; rw [exactSigCellOf_region] at this; simp [outOffCell] at this) (fun _ _ => by simp [outOffCell, fwdSigPad])]; exact inv.memOutOff d s0 h
                memRelayData := fun l' s0 d k hk hd => by rw [hmemEq _ (fun _ _ => by intro h'; have := congrArg Addr.region h'; rw [exactSigCellOf_region] at this; simp [Params.relayDataCell, relayCell] at this) (fun _ _ => by simp [Params.relayDataCell, relayCell, fwdSigPad])]; exact inv.memRelayData l' s0 d k hk hd
                memRecvData := fun l' s0 d k hk hd => by rw [hmemEq _ (fun _ _ => by intro h'; have := congrArg Addr.region h'; rw [exactSigCellOf_region] at this; simp [Params.recvDataCell, recvCell] at this) (fun _ _ => by simp [Params.recvDataCell, recvCell, fwdSigPad])]; exact inv.memRecvData l' s0 d k hk hd
                memOutputData := fun s0 d k hk h => by rw [hmemEq _ (fun _ _ => by intro h'; have := congrArg Addr.region h'; rw [exactSigCellOf_region] at this; simp [Params.outputDataCell, outputCell] at this) (fun _ _ => by simp [Params.outputDataCell, outputCell, fwdSigPad])]; exact inv.memOutputData s0 d k hk h
                memFrame := fun q hnw => by
                  rw [hmemEq _
                    (fun idx _ heq => hnw (Or.inr (Or.inr (Or.inl ⟨r, idx, heq⟩))))
                    (fun dLr _ heq => hnw (Or.inr (Or.inr (Or.inl ⟨rankOf (nodeOf r) dLr, ⟨3 + (localRankOf r).val, by have := (localRankOf r).isLt; omega⟩, by rw [heq, exactSigCellOf_fwd]⟩))))]
                  exact inv.memFrame q hnw }⟩
  · rw [atPC] at hpc; cases hpc

private theorem exactInv_step_deliver {K : Nat} {reach : ShmemReach} {p : Params} {w : CellWrites}
    (hfits : p.FitsRelay) (hH : 0 < p.H) {init : DistState} {g : ExactGhost} {s : Config Nat}
    {pre post : List Outstanding} {o : Outstanding} {b : Bump} {old : Nat}
    (inv : ExactInv K reach p w init g s)
    (outstanding : s.pending = pre ++ o :: post)
    (bound : o.transfer.completion = some b)
    (counter : b.op = .add → s.count? (sourceExactRepLaunch K reach p w).initialCount b.counter = some old) :
    ∃ g', ExactInv K reach p w init g' { s with
      mem := deliverMemory (sourceExactRepLaunch K reach p w).cells s.toMachine o b old
      pending := pre ++ post
      history := s.history ++ [.delivered o.owner o.transfer o.start] } := by
    have hoMem : o ∈ s.pending := by rw [outstanding]; simp
    obtain ⟨tag, htl, hti, hndel, hown, htrEq, hstart, hvals⟩ := inv.pendingAll o hoMem
    have htr : ({ s with
        mem := deliverMemory (sourceExactRepLaunch K reach p w).cells s.toMachine o b old
        history := s.history ++ [.delivered o.owner o.transfer o.start]
        pending := pre ++ post } : Config Nat).trace = s.trace ++ [(o.owner, .complete o.transfer)] := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    have hstartLt : o.start < s.history.length := by
      rw [hstart]; unfold exactTagInitIdx
      cases hm : tag.isMeta
      · simp [exactTagInit, hm] at hti; exact (inv.pEmitAt tag.rank _ hti).1
      · simp [exactTagInit, hm] at hti; exact (inv.mEmitAt tag.rank _ hti).1
    let g' : ExactGhost :=
      { g with
        deliv := Function.update g.deliv tag true
        delivIdx := Function.update g.delivIdx tag s.history.length
        pushDelivCnt := bumpPushDelivCnt g.pushDelivCnt tag
        fwdDelivCnt := bumpFwdDelivCnt g.fwdDelivCnt tag }
    -- Pending preservation after removing o
    have hPend :
        (∀ o' ∈ pre ++ post, ∃ tag' : TxTag, tag'.launch < K ∧ exactTagInit g' tag' = true ∧ g'.deliv tag' = false ∧
          o'.owner = tag'.owner ∧ o'.transfer = exactTxTransfer p tag' ∧ o'.start = exactTagInitIdx g' tag' ∧ o'.values = none) ∧
        (∀ tag' : TxTag, tag'.launch < K → exactTagInit g' tag' = true → g'.deliv tag' = false →
          ∃ o' ∈ pre ++ post, o'.owner = tag'.owner ∧ o'.transfer = exactTxTransfer p tag' ∧ o'.start = exactTagInitIdx g' tag') ∧
        (∀ pre' o₁ mid o₂ post', pre ++ post = pre' ++ o₁ :: mid ++ o₂ :: post' → o₁.start ≠ o₂.start) := by
      have hneStart : ∀ o' ∈ pre ++ post, o'.start ≠ o.start := by
        intro o' ho'
        rcases List.mem_append.mp ho' with hpre | hpost
        · obtain ⟨a, b, rfl⟩ := List.append_of_mem hpre
          exact inv.pendingNodup a o' b o post (by simpa [List.append_assoc] using outstanding)
        · obtain ⟨a, b, rfl⟩ := List.append_of_mem hpost
          exact (inv.pendingNodup pre o a o' b (by simpa [List.append_assoc] using outstanding)).symm
      refine ⟨fun o' ho' => ?_, fun tag' hl' hti' hd' => ?_, fun pre' o₁ mid o₂ post' heq => ?_⟩
      · have ho's : o' ∈ s.pending := by rw [outstanding]; rcases List.mem_append.mp ho' with h | h <;> simp [h]
        obtain ⟨tag', h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingAll o' ho's
        have hneTag : tag' ≠ tag := fun heq => hneStart o' ho' (by rw [h6, heq, hstart])
        exact ⟨tag', h1, h2, by simp [g', Function.update_of_ne hneTag, h3], h4, h5, h6, h7⟩
      · have hneTag : tag' ≠ tag := fun heq => by subst heq; simp [g'] at hd'
        have hd'' : g.deliv tag' = false := by simpa [g', Function.update_of_ne hneTag] using hd'
        obtain ⟨o', ho's, h1, h2, h3⟩ := inv.pendingOfTag tag' hl' hti' hd''
        rw [outstanding] at ho's
        rcases List.mem_append.mp ho's with hpre | hcons
        · exact ⟨o', List.mem_append_left _ hpre, h1, h2, h3⟩
        · rcases List.mem_cons.mp hcons with rfl | hpost
          · exfalso
            have hstEq : exactTagInitIdx g tag' = exactTagInitIdx g tag := h3.symm.trans hstart
            have hownEq : tag'.owner = tag.owner := h1.symm.trans hown
            have hmEq : tag'.isMeta = tag.isMeta := by
              unfold TxTag.owner at hownEq
              cases h1m : tag'.isMeta <;> cases h2m : tag.isMeta <;> simp [h1m, h2m] at hownEq ⊢
              · exact absurd hownEq.symm (metaCta_ne_pushCta _ _)
              · exact absurd hownEq (metaCta_ne_pushCta _ _)
            have hrEq : tag'.rank = tag.rank := by
              unfold TxTag.owner at hownEq
              cases h1m : tag'.isMeta
              · exact pushCta_inj (by simpa [h1m, hmEq.symm.trans h1m] using hownEq)
              · exact metaCta_inj (by simpa [h1m, hmEq.symm.trans h1m] using hownEq)
            have hstepEq : exactTxInitStep tag' = exactTxInitStep tag := by
              cases h1m : tag'.isMeta
              · have h1lt : exactTxInitStep tag' < g.pEmit tag'.rank := by simpa [exactTagInit, h1m] using hti'
                have h2lt : exactTxInitStep tag < g.pEmit tag.rank := by simpa [exactTagInit, hmEq.symm.trans h1m] using hti
                have hidx : g.pEmitIdx tag'.rank (exactTxInitStep tag') = g.pEmitIdx tag'.rank (exactTxInitStep tag) := by
                  simpa [exactTagInitIdx, h1m, hmEq.symm.trans h1m, hrEq] using hstEq
                by_contra hneS
                rcases Nat.lt_or_gt_of_ne hneS with hlt' | hgt'
                · exact Nat.ne_of_lt (exact_pEmitIdx_mono inv hlt' (hrEq ▸ h2lt)) hidx
                · exact Nat.ne_of_gt (exact_pEmitIdx_mono inv hgt' h1lt) hidx
              · have h1lt : exactTxInitStep tag' < g.mEmit tag'.rank := by simpa [exactTagInit, h1m] using hti'
                have h2lt : exactTxInitStep tag < g.mEmit tag.rank := by simpa [exactTagInit, hmEq.symm.trans h1m] using hti
                have hidx : g.mEmitIdx tag'.rank (exactTxInitStep tag') = g.mEmitIdx tag'.rank (exactTxInitStep tag) := by
                  simpa [exactTagInitIdx, h1m, hmEq.symm.trans h1m, hrEq] using hstEq
                by_contra hneS
                rcases Nat.lt_or_gt_of_ne hneS with hlt' | hgt'
                · exact Nat.ne_of_lt (exact_mEmitIdx_mono inv hlt' (hrEq ▸ h2lt)) hidx
                · exact Nat.ne_of_gt (exact_mEmitIdx_mono inv hgt' h1lt) hidx
            exact hneTag (exactTxTag_inj_of_owner_step hmEq hrEq hstepEq)
          · exact ⟨o', List.mem_append_right _ hpost, h1, h2, h3⟩
      · have hsplit : ∀ (A B C D : List Outstanding) (x y : Outstanding),
            A ++ B = C ++ x :: D →
            (∃ C', A = C ++ x :: C' ∧ D = C' ++ B) ∨ (∃ C', B = C' ++ x :: D ∧ C = A ++ C') := by
          intro A B C D x y heq'
          induction A generalizing C with
          | nil => exact Or.inr ⟨C, by simpa using heq', rfl⟩
          | cons a A' ih =>
            cases C with
            | nil =>
              simp only [List.nil_append, List.cons_append, List.cons.injEq] at heq'
              obtain ⟨rfl, rfl⟩ := heq'
              exact Or.inl ⟨A', rfl, rfl⟩
            | cons c C' =>
              simp only [List.cons_append, List.cons.injEq] at heq'
              obtain ⟨rfl, htail⟩ := heq'
              rcases ih C' htail with ⟨C'', rfl, rfl⟩ | ⟨C'', rfl, rfl⟩
              · exact Or.inl ⟨C'', rfl, rfl⟩
              · exact Or.inr ⟨C'', rfl, rfl⟩
        rcases hsplit pre post pre' (mid ++ o₂ :: post') o₁ o₂ (by simpa [List.append_assoc] using heq) with
          ⟨C', rfl, hD⟩ | ⟨C', rfl, rfl⟩
        · rcases hsplit C' post mid post' o₂ o₁ hD.symm with ⟨M', rfl, rfl⟩ | ⟨M', rfl, rfl⟩
          · exact inv.pendingNodup pre' o₁ mid o₂ (M' ++ o :: post) (by rw [outstanding]; simp [List.append_assoc])
          · exact inv.pendingNodup pre' o₁ (C' ++ o :: M') o₂ post' (by rw [outstanding]; simp [List.append_assoc])
        · exact inv.pendingNodup (pre ++ o :: C') o₁ mid o₂ post' (by rw [outstanding]; simp [List.append_assoc])
    -- Key fact for meta tags: when .split/.offset delivers, metaZeroCnt (g.mEmit d) = l + 1
    have hMetaDelivZero : ∀ (l : Nat) (s0 d : Fin 4) (k : Fin 2), tag = metaTag l s0 d k →
        metaZeroCnt (g.mEmit d) = l + 1 := fun l s0 d k htag => by
      subst htag
      have hm12 : l * 42 + 12 ≤ exactTxInitStep (metaTag l s0 d k) := by
        rcases fin2_cases k with rfl | rfl
        · simp [metaTag, exactTxInitStep]
        · simp [metaTag, exactTxInitStep]; omega
      have hsGt : l * 42 + 7 < g.mEmit s0 := by
        rcases fin2_cases k with rfl | rfl <;>
          simp [metaTag, exactTagInit, TxTag.isMeta, TxTag.rank, exactTxInitStep] at hti <;> omega
      have hdLo := (inv.ordPeOpen l s0 d hsGt).1
      have hdHi : g.mEmit d ≤ l * 42 + 20 := by
        by_contra hgt
        have := (inv.ordC3MetaWait l d s0 k (by omega)).1
        rw [this] at hndel; cases hndel
      unfold metaZeroCnt; split_ifs <;> omega
    -- Compute cell values of deliverMemory (sourceExactRepLaunch K reach p w).cells s.toMachine o b old for each tag kind
    have hDelivMem : ∀ q,
        (deliverMemory (sourceExactRepLaunch K reach p w).cells s.toMachine o b old).cell q =
          delivMemSpec p init s.mem g tag q := by
      intro q
      change (deliverMemory w s.toMachine o b old).cell q = delivMemSpec p init s.mem g tag q
      unfold deliverMemory
      rw [hvals, Option.getD_none, htrEq]
      cases htag : tag with
      | split l s0 d =>
        simp only [delivMemSpec]
        have hbEq : b = ⟨.word (metaSigPad d), .add, 1, .shmem .release⟩ := by
          rw [htrEq, htag] at bound; simp [exactTxTransfer, exactSplitPut] at bound; exact bound.symm
        subst hbEq
        have hmzc := hMetaDelivZero l s0 d 0 (by simp [metaTag, htag])
        have hread := counter rfl
        have hmemM := inv.memMetaSig d; rw [hmzc] at hmemM
        simp only [Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceIte, Nat.add_sub_cancel] at hmemM
        simp only [Machine.count?, hmemM] at hread; cases hread
        simp only [exactTxTransfer, exactSplitPut, List.map_cons, List.map_nil, List.zip_cons_cons,
          List.zip_nil_right, List.foldl_cons, List.foldl_nil]
        by_cases hqm : q = metaSigPad d
        · subst hqm; rw [if_pos rfl, exact_bumpMem_word]; rfl
        · rw [if_neg hqm, exact_bumpMem_other _ _ _ _ (fun p' hp' => by cases hp'; exact Ne.symm hqm)]
          by_cases hqr : q = exactRecvSplitsCell l d s0
          · subst hqr; rw [if_pos rfl, w.read_same, inv.memInSplits s0 d]
          · rw [if_neg hqr, w.read_other _ _ _ _ hqr]
      | offset l s0 d =>
        simp only [delivMemSpec]
        have hbEq : b = ⟨.word (metaSigPad d), .add, 1, .shmem .release⟩ := by
          rw [htrEq, htag] at bound; simp [exactTxTransfer, exactOffsetPut] at bound; exact bound.symm
        subst hbEq
        have hmzc := hMetaDelivZero l s0 d 1 (by simp [metaTag, htag])
        have hread := counter rfl
        have hmemM := inv.memMetaSig d; rw [hmzc] at hmemM
        simp only [Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceIte, Nat.add_sub_cancel] at hmemM
        simp only [Machine.count?, hmemM] at hread; cases hread
        have h8 : 8 < g.mSeg s0 := by
          subst htag; simp [exactTagInit, TxTag.isMeta, TxTag.rank, exactTxInitStep] at hti
          have := (inv.mBounds s0).1; omega
        simp only [exactTxTransfer, exactOffsetPut, List.map_cons, List.map_nil, List.zip_cons_cons,
          List.zip_nil_right, List.foldl_cons, List.foldl_nil]
        by_cases hqm : q = metaSigPad d
        · subst hqm; rw [if_pos rfl, exact_bumpMem_word]; rfl
        · rw [if_neg hqm, exact_bumpMem_other _ _ _ _ (fun p' hp' => by cases hp'; exact Ne.symm hqm)]
          by_cases hqr : q = exactRecvOffsetsCell l d s0
          · subst hqr; rw [if_pos rfl, w.read_same, inv.memPerNodeOff s0 d h8]
          · rw [if_neg hqr, w.read_other _ _ _ _ hqr]
      | data l s0 d =>
        simp only [delivMemSpec]
        have hbEq : b = ⟨.delivered (pushCta s0), .add, 1, .shmem .release⟩ := by
          rw [htrEq, htag] at bound; simp [exactTxTransfer, dataPut] at bound; exact bound.symm
        subst hbEq
        rw [exact_bumpMem_other _ _ _ _ (fun _ hp' => by cases hp')]
        simp only [exactTxTransfer, dataPut, List.map_map]
        by_cases hex : ∃ k < p.count s0 d * p.H, q = p.relayDataCell l s0 d k
        · rw [dif_pos hex]
          have hk := hex.choose_spec.1
          have hqEq := hex.choose_spec.2
          have hnd : ((List.range (p.count s0 d * p.H)).map (p.relayDataCell l s0 d)).Nodup := by
            rw [List.nodup_map_iff_inj_on (List.nodup_range)]
            intro k₁ hk₁ k₂ hk₂ heq
            exact (p.relayDataCell_inj hfits hH (List.mem_range.mp hk₁) (List.mem_range.mp hk₂) heq).2.2.2
          have hmem : (q, init.cell (p.sendDataCell s0 d hex.choose)) ∈
              ((List.range (p.count s0 d * p.H)).map (p.relayDataCell l s0 d)).zip
              ((List.range (p.count s0 d * p.H)).map (s.mem.cell ∘ p.sendDataCell s0 d)) := by
            rw [zip_map_mem_iff]
            exact ⟨hex.choose, hk, hqEq.symm, by simp [Function.comp, Params.sendDataCell, inv.memInput]⟩
          exact foldl_put_nodup_mem w _ s.mem (zip_map_fst_nodup _ _ (by simp) hnd) hmem
        · rw [dif_neg hex]
          apply foldl_put_other w _ s.mem
          rintro ⟨q', v'⟩ hmem rfl
          obtain ⟨k, hk, hqEq, _⟩ := zip_map_mem_iff.mp hmem
          exact hex ⟨k, hk, hqEq.symm⟩
      | fwd l s0 d =>
        simp only [delivMemSpec]
        have hbEq : b = ⟨.delivered (metaCta (relayOf s0 (nodeOf d))), .add, 1, .shmem .release⟩ := by
          rw [htrEq, htag] at bound; simp [exactTxTransfer, fwdPut] at bound; exact bound.symm
        subst hbEq
        rw [exact_bumpMem_other _ _ _ _ (fun _ hp' => by cases hp')]
        simp only [exactTxTransfer, fwdPut, List.map_map]
        have hDataDeliv : g.deliv (.data l s0 d) = true := by
          subst htag
          simp [exactTagInit, TxTag.isMeta, TxTag.rank, exactTxInitStep] at hti
          have hrel := inv.ordRelayWait l (relayOf s0 (nodeOf d)) (nodeOf s0) (by omega)
          dsimp only at hrel
          simp only [relayOf, localRankOf_rankOf, nodeOf_rankOf, rankOf_node_local] at hrel
          by_cases hn0 : nodeOf d = 0
          · rw [if_pos hn0] at hrel
            exact (inv.ordPushQuiet0 l s0 d hn0 (by omega)).1
          · rw [if_neg hn0] at hrel
            have hn1 : nodeOf d = 1 := by
              rcases fin2_cases (nodeOf d) with h | h
              · exact absurd h hn0
              · exact h
            exact (inv.ordPushQuiet1 l s0 d hn1 (by omega)).1
        by_cases hex : ∃ k < p.count s0 d * p.H, q = p.recvDataCell l s0 d k
        · rw [dif_pos hex]
          have hk := hex.choose_spec.1
          have hqEq := hex.choose_spec.2
          have hnd : ((List.range (p.count s0 d * p.H)).map (p.recvDataCell l s0 d)).Nodup := by
            rw [List.nodup_map_iff_inj_on (List.nodup_range)]
            intro k₁ hk₁ k₂ hk₂ heq
            exact (p.recvDataCell_inj hfits hH (List.mem_range.mp hk₁) (List.mem_range.mp hk₂) heq).2.2.2
          have hmem : (q, init.cell (p.sendDataCell s0 d hex.choose)) ∈
              ((List.range (p.count s0 d * p.H)).map (p.recvDataCell l s0 d)).zip
              ((List.range (p.count s0 d * p.H)).map (s.mem.cell ∘ p.relayDataCell l s0 d)) := by
            rw [zip_map_mem_iff]
            exact ⟨hex.choose, hk, hqEq.symm, by simp [Function.comp, inv.memRelayData l s0 d _ hk hDataDeliv]⟩
          exact foldl_put_nodup_mem w _ s.mem (zip_map_fst_nodup _ _ (by simp) hnd) hmem
        · rw [dif_neg hex]
          apply foldl_put_other w _ s.mem
          rintro ⟨q', v'⟩ hmem rfl
          obtain ⟨k, hk, hqEq, _⟩ := zip_map_mem_iff.mp hmem
          exact hex ⟨k, hk, hqEq.symm⟩
    refine ⟨g', {
      mBounds := inv.mBounds
      pBounds := inv.pBounds
      pcMeta := inv.pcMeta
      pcPush := inv.pcPush
      pcNone := inv.pcNone
      mSegAt := fun r' k hk => by
        obtain ⟨h1, R, W, h2, h3⟩ := inv.mSegAt r' k hk
        refine ⟨by dsimp only [g']; simp; omega, R, W, by dsimp only [g']; rw [getElem?_append_of_lt h1, h2], ?_⟩
        rcases h3 with ⟨h3a, hR, hW⟩ | ⟨h3a, hR, hW⟩
        · have hind := seg_reads_writes_indep_meta p r' (k / 42) ⟨k % 42, Nat.mod_lt _ (by decide)⟩ s.mem
              (deliverMemory (sourceExactRepLaunch K reach p w).cells s.toMachine o b old)
          exact Or.inl ⟨h3a, hR.trans hind.1, hW.trans hind.2⟩
        · exact Or.inr ⟨h3a, hR, hW⟩
      mEmitAt := fun r' k hk => by
        obtain ⟨h1, h2⟩ := inv.mEmitAt r' k hk
        exact ⟨by dsimp only [g']; simp; omega, by dsimp only [g']; rw [getElem?_append_of_lt h1, h2]⟩
      pSegAt := fun r' k hk => by
        obtain ⟨h1, R, W, h2, h3⟩ := inv.pSegAt r' k hk
        refine ⟨by dsimp only [g']; simp; omega, R, W, by dsimp only [g']; rw [getElem?_append_of_lt h1, h2], ?_⟩
        rcases h3 with ⟨h3a, hR, hW⟩ | ⟨h3a, hR, hW⟩
        · have hind := seg_reads_writes_indep_push p r' (k / 26) ⟨k % 26, Nat.mod_lt _ (by decide)⟩ s.mem
              (deliverMemory (sourceExactRepLaunch K reach p w).cells s.toMachine o b old)
          exact Or.inl ⟨h3a, hR.trans hind.1, hW.trans hind.2⟩
        · exact Or.inr ⟨h3a, hR, hW⟩
      pEmitAt := fun r' k hk => by
        obtain ⟨h1, h2⟩ := inv.pEmitAt r' k hk
        exact ⟨by dsimp only [g']; simp; omega, by dsimp only [g']; rw [getElem?_append_of_lt h1, h2]⟩
      delivAt := fun tag' hd => by
        by_cases hte : tag' = tag
        · subst hte; simp only [g', Function.update_self]
          refine ⟨htl, hti, by simp, ?_, ?_⟩
          · change exactTagInitIdx g tag' < s.history.length; rw [← hstart]; exact hstartLt
          · change (s.history ++ [.delivered o.owner o.transfer o.start])[s.history.length]? =
              some (.delivered tag'.owner (exactTxTransfer p tag') (exactTagInitIdx g tag'))
            rw [getElem?_append_self, hown, htrEq, hstart]
        · simp only [g', Function.update_of_ne hte] at hd ⊢
          obtain ⟨h1, h2, h3, h4, h5⟩ := inv.delivAt tag' hd
          exact ⟨h1, h2, by simp; omega, h4, by rw [getElem?_append_of_lt h3, h5]; rfl⟩
      mMono := inv.mMono
      pMono := inv.pMono
      histExhaust := fun idx x hx => by
        by_cases hlt' : idx < s.history.length
        · rw [getElem?_append_of_lt hlt'] at hx
          rcases inv.histExhaust idx x hx with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag', hd, rfl⟩
          · exact Or.inl ⟨r', k, hk, rfl⟩
          · exact Or.inr (Or.inl ⟨r', k, hk, rfl⟩)
          · exact Or.inr (Or.inr (Or.inl ⟨r', k, hk, rfl⟩))
          · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨r', k, hk, rfl⟩)))
          · have hne : tag' ≠ tag := fun heq => by rw [heq, hndel] at hd; cases hd
            exact or_inr4 ⟨tag', by simp [g', Function.update_of_ne hne, hd], by simp [g', Function.update_of_ne hne]⟩
        · have heq : idx = s.history.length := by
            have hlen := (List.getElem?_eq_some_iff.mp hx).1; simp at hlen; omega
          subst heq
          exact or_inr4 ⟨tag, by simp [g'], by simp [g']⟩
      pendingAll := hPend.1
      pendingOfTag := hPend.2.1
      pendingNodup := hPend.2.2
      cntPeBar := by
        rw [htr, exact_counter_value_append_no_set _ _ _ _ _ (fun b' hb' hbc => by
          rw [htrEq] at hb'; cases tag <;> simp [exactTxTransfer, exactSplitPut, exactOffsetPut, dataPut, fwdPut, Event.bump?] at hb' <;>
            (cases hb'; simp [peBar] at hbc))]
        rw [inv.cntPeBar]
        cases tag <;> (simp [g', htrEq, exactTxTransfer, exactSplitPut, exactOffsetPut, dataPut, fwdPut, Event.bump?, peBar]; rfl)
      cntGridBar := fun r' => by
        rw [htr, exact_counter_value_append_no_set _ _ _ _ _ (fun b' hb' hbc => by
          rw [htrEq] at hb'; cases tag <;> simp [exactTxTransfer, exactSplitPut, exactOffsetPut, dataPut, fwdPut, Event.bump?] at hb' <;>
            (cases hb'; simp [gridBar] at hbc))]
        rw [inv.cntGridBar r']
        cases tag <;> (simp [g', htrEq, exactTxTransfer, exactSplitPut, exactOffsetPut, dataPut, fwdPut, Event.bump?, gridBar]; rfl)
      cntPushDeliv := fun r' => by
        rw [htr, exact_counter_value_append_no_set _ _ _ _ _ (fun b' hb' hbc => by
          rw [htrEq] at hb'; cases tag <;> simp [exactTxTransfer, exactSplitPut, exactOffsetPut, dataPut, fwdPut, Event.bump?] at hb' <;>
            (cases hb'; rfl))]
        rw [inv.cntPushDeliv r']
        cases tag with
        | split l s0 d | offset l s0 d =>
          simp [g', bumpPushDelivCnt, htrEq, exactTxTransfer, exactSplitPut, exactOffsetPut, Event.bump?]
        | fwd l s0 d =>
          simp [g', bumpPushDelivCnt, htrEq, exactTxTransfer, fwdPut, Event.bump?, metaCta_ne_pushCta]
        | data l s0 d =>
          by_cases hsr : r' = s0
          · subst hsr; simp [g', bumpPushDelivCnt, htrEq, exactTxTransfer, dataPut, Event.bump?]
          · simp [g', bumpPushDelivCnt, htrEq, exactTxTransfer, dataPut, Event.bump?, Function.update_of_ne hsr,
              show pushCta s0 ≠ pushCta r' from fun h => hsr (pushCta_inj h).symm]
      cntFwdDeliv := fun r' => by
        rw [htr, exact_counter_value_append_no_set _ _ _ _ _ (fun b' hb' hbc => by
          rw [htrEq] at hb'; cases tag <;> simp [exactTxTransfer, exactSplitPut, exactOffsetPut, dataPut, fwdPut, Event.bump?] at hb' <;>
            (cases hb'; rfl))]
        rw [inv.cntFwdDeliv r']
        cases tag with
        | split l s0 d | offset l s0 d =>
          simp [g', bumpFwdDelivCnt, htrEq, exactTxTransfer, exactSplitPut, exactOffsetPut, Event.bump?]
        | data l s0 d =>
          simp [g', bumpFwdDelivCnt, htrEq, exactTxTransfer, dataPut, Event.bump?,
            show pushCta s0 ≠ metaCta r' from fun h => metaCta_ne_pushCta r' s0 h.symm]
        | fwd l s0 d =>
          by_cases hrl : r' = relayOf s0 (nodeOf d)
          · subst hrl; simp [g', bumpFwdDelivCnt, htrEq, exactTxTransfer, fwdPut, Event.bump?]
          · simp [g', bumpFwdDelivCnt, htrEq, exactTxTransfer, fwdPut, Event.bump?, Function.update_of_ne hrl,
              show metaCta (relayOf s0 (nodeOf d)) ≠ metaCta r' from fun h => hrl (metaCta_inj h).symm]
      pushDelivEq := fun r' => by
        have hcongr : exactPushDelivSum K g' r' =
            exactPushDelivSum K { g with deliv := Function.update g.deliv tag true } r' :=
          exactPushDelivSum_congr rfl
        rw [hcongr]
        cases htag : tag with
        | split l s0 d | offset l s0 d | fwd l s0 d =>
          simp only [g', bumpPushDelivCnt, htag]
          rw [exactPushDelivSum_update_other g r' _ (fun _ _ h => by cases h)]
          exact inv.pushDelivEq r'
        | data l s0 d =>
          simp only [g', bumpPushDelivCnt, htag]
          by_cases hsr : r' = s0
          · subst hsr; rw [Function.update_self, inv.pushDelivEq r']
            exact (exactPushDelivSum_update g (by simpa [htag] using htl) r' d (by simpa [htag] using hndel)).symm
          · rw [Function.update_of_ne hsr]
            rw [exactPushDelivSum_update_other g r' _ (fun _ _ h => by cases h; exact hsr rfl)]
            exact inv.pushDelivEq r'
      fwdDelivEq := fun r' => by
        have hcongr : exactFwdDelivSum K g' r' =
            exactFwdDelivSum K { g with deliv := Function.update g.deliv tag true } r' :=
          exactFwdDelivSum_congr rfl
        rw [hcongr]
        cases htag : tag with
        | split l s0 d | offset l s0 d | data l s0 d =>
          simp only [g', bumpFwdDelivCnt, htag]
          rw [exactFwdDelivSum_update_other g r' _ (fun _ _ _ _ h => by cases h)]
          exact inv.fwdDelivEq r'
        | fwd l s0 d =>
          simp only [g', bumpFwdDelivCnt, htag]
          by_cases hrl : r' = relayOf s0 (nodeOf d)
          · subst hrl; rw [Function.update_self, inv.fwdDelivEq _]
            exact (exactFwdDelivSum_update g (by simpa [htag] using htl) s0 d (by simpa [htag] using hndel)).symm
          · rw [Function.update_of_ne hrl]
            rw [exactFwdDelivSum_update_other g r' _ (fun _ s' d' hrl' h => by cases h; exact hrl hrl'.symm)]
            exact inv.fwdDelivEq r'
      ordPeOpen := inv.ordPeOpen
      ordPeClose := inv.ordPeClose
      ordGr1M := inv.ordGr1M
      ordGr1P := inv.ordGr1P
      ordGr2M := inv.ordGr2M
      ordGr2P := inv.ordGr2P
      ordGr3M := inv.ordGr3M
      ordGr3P := inv.ordGr3P
      ordC3MetaWait := fun l' d s0 k h => by
        obtain ⟨hd, hidx⟩ := inv.ordC3MetaWait l' d s0 k h
        have hne : metaTag l' s0 d k ≠ tag := fun heq => by rw [heq, hndel] at hd; cases hd
        exact ⟨by simp [g', Function.update_of_ne hne, hd], by simp [g', Function.update_of_ne hne, hidx]⟩
      ordC14MetaWaitP := fun l' d s0 k h => by
        obtain ⟨hd, hidx⟩ := inv.ordC14MetaWaitP l' d s0 k h
        have hne : metaTag l' s0 d k ≠ tag := fun heq => by rw [heq, hndel] at hd; cases hd
        exact ⟨by simp [g', Function.update_of_ne hne, hd], by simp [g', Function.update_of_ne hne, hidx]⟩
      ordPushQuiet0 := fun l' s0 d hnd h => by
        obtain ⟨hd, hidx⟩ := inv.ordPushQuiet0 l' s0 d hnd h
        have hne : TxTag.data l' s0 d ≠ tag := fun heq => by rw [heq, hndel] at hd; cases hd
        exact ⟨by simp [g', Function.update_of_ne hne, hd], by simp [g', Function.update_of_ne hne, hidx]⟩
      ordPushQuiet1 := fun l' s0 d hnd h => by
        obtain ⟨hd, hidx⟩ := inv.ordPushQuiet1 l' s0 d hnd h
        have hne : TxTag.data l' s0 d ≠ tag := fun heq => by rw [heq, hndel] at hd; cases hd
        exact ⟨by simp [g', Function.update_of_ne hne, hd], by simp [g', Function.update_of_ne hne, hidx]⟩
      ordRelayWait := inv.ordRelayWait
      ordFwdQuiet := fun l' rl sn dLr h => by
        obtain ⟨hd, hidx⟩ := inv.ordFwdQuiet l' rl sn dLr h
        have hne : TxTag.fwd l' (rankOf sn (localRankOf rl)) (rankOf (nodeOf rl) dLr) ≠ tag := fun heq => by
          rw [heq, hndel] at hd; cases hd
        exact ⟨by simp [g', Function.update_of_ne hne, hd], by simp [g', Function.update_of_ne hne, hidx]⟩
      ordFwdWaitM := inv.ordFwdWaitM
      ordFwdWaitP := inv.ordFwdWaitP
      memMetaSig := fun r' => by
        have hmcongr : ∀ l', metaDelivInLaunch g' r' l' =
            metaDelivInLaunch { g with deliv := Function.update g.deliv tag true } r' l' :=
          fun _ => metaDelivInLaunch_congr rfl
        rw [hDelivMem, hmcongr]
        change delivMemSpec p init s.mem g tag (metaSigPad r') =
          if metaZeroCnt (g.mEmit r') = 0 then init.cell (metaSigPad r')
          else .of .nat (metaDelivInLaunch { g with deliv := Function.update g.deliv tag true } r' (metaZeroCnt (g.mEmit r') - 1))
        cases htag : tag with
        | split l s0 d =>
          dsimp only [delivMemSpec]
          by_cases hdr : r' = d
          · subst hdr
            have hmzc := hMetaDelivZero l s0 r' 0 (by simp [metaTag, htag])
            rw [if_pos rfl, hmzc]
            simp only [Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceIte, Nat.add_sub_cancel]
            have hupd := metaDelivInLaunch_update g r' s0 l 0 (by simpa [metaTag, htag] using hndel)
            simpa [metaTag] using congrArg (MemCell.of .nat) hupd.symm
          · rw [if_neg (fun h => hdr (metaSigPad_inj h)),
                if_neg (by simp [metaSigPad, exactRecvSplitsCell])]
            have heq := metaDelivInLaunch_update_other g r' (metaZeroCnt (g.mEmit r') - 1) (.split l s0 d)
              (fun s' k' h => by rcases fin2_cases k' with rfl | rfl <;> simp [metaTag] at h; exact hdr h.2.2.symm)
            rw [heq]; exact inv.memMetaSig r'
        | offset l s0 d =>
          dsimp only [delivMemSpec]
          by_cases hdr : r' = d
          · subst hdr
            have hmzc := hMetaDelivZero l s0 r' 1 (by simp [metaTag, htag])
            rw [if_pos rfl, hmzc]
            simp only [Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceIte, Nat.add_sub_cancel]
            have hupd := metaDelivInLaunch_update g r' s0 l 1 (by simpa [metaTag, htag] using hndel)
            simpa [metaTag] using congrArg (MemCell.of .nat) hupd.symm
          · rw [if_neg (fun h => hdr (metaSigPad_inj h)),
                if_neg (by simp [metaSigPad, exactRecvOffsetsCell])]
            have heq := metaDelivInLaunch_update_other g r' (metaZeroCnt (g.mEmit r') - 1) (.offset l s0 d)
              (fun s' k' h => by rcases fin2_cases k' with rfl | rfl <;> simp [metaTag] at h; exact hdr h.2.2.symm)
            rw [heq]; exact inv.memMetaSig r'
        | data l s0 d =>
          dsimp only [delivMemSpec]
          rw [dif_neg (by rintro ⟨_, _, h⟩; simp [metaSigPad, Params.relayDataCell, relayCell] at h)]
          have heq := metaDelivInLaunch_update_other g r' (metaZeroCnt (g.mEmit r') - 1) (.data l s0 d)
            (fun s' k' h => by rcases fin2_cases k' with rfl | rfl <;> simp [metaTag] at h)
          rw [heq]; exact inv.memMetaSig r'
        | fwd l s0 d =>
          dsimp only [delivMemSpec]
          rw [dif_neg (by rintro ⟨_, _, h⟩; simp [metaSigPad, Params.recvDataCell, recvCell] at h)]
          have heq := metaDelivInLaunch_update_other g r' (metaZeroCnt (g.mEmit r') - 1) (.fwd l s0 d)
            (fun s' k' h => by rcases fin2_cases k' with rfl | rfl <;> simp [metaTag] at h)
          rw [heq]; exact inv.memMetaSig r'
      relayLockstep := inv.relayLockstep
      memRelaySig := fun r' sn => by
        rw [hDelivMem]
        cases tag with
        | split l s0 d =>
          dsimp only [delivMemSpec]
          rw [if_neg (metaSigPad_ne_relaySigPad d r' sn).symm, if_neg (by simp [relaySigPad, exactRecvSplitsCell])]
          exact inv.memRelaySig r' sn
        | offset l s0 d =>
          dsimp only [delivMemSpec]
          rw [if_neg (metaSigPad_ne_relaySigPad d r' sn).symm, if_neg (by simp [relaySigPad, exactRecvOffsetsCell])]
          exact inv.memRelaySig r' sn
        | data l s0 d =>
          dsimp only [delivMemSpec]
          rw [dif_neg (by rintro ⟨_, _, h⟩; simp [relaySigPad, Params.relayDataCell, relayCell] at h)]
          exact inv.memRelaySig r' sn
        | fwd l s0 d =>
          dsimp only [delivMemSpec]
          rw [dif_neg (by rintro ⟨_, _, h⟩; simp [relaySigPad, Params.recvDataCell, recvCell] at h)]
          exact inv.memRelaySig r' sn
      fwdLockstep := inv.fwdLockstep
      memFwdSig := fun d lr => by
        rw [hDelivMem]
        cases tag with
        | split l s0 d' =>
          dsimp only [delivMemSpec]
          rw [if_neg (metaSigPad_ne_fwdSigPad d' d lr).symm, if_neg (by simp [fwdSigPad, exactRecvSplitsCell])]
          exact inv.memFwdSig d lr
        | offset l s0 d' =>
          dsimp only [delivMemSpec]
          rw [if_neg (metaSigPad_ne_fwdSigPad d' d lr).symm, if_neg (by simp [fwdSigPad, exactRecvOffsetsCell])]
          exact inv.memFwdSig d lr
        | data l s0 d' =>
          dsimp only [delivMemSpec]
          rw [dif_neg (by rintro ⟨_, _, h⟩; simp [fwdSigPad, Params.relayDataCell, relayCell] at h)]
          exact inv.memFwdSig d lr
        | fwd l s0 d' =>
          dsimp only [delivMemSpec]
          rw [dif_neg (by rintro ⟨_, _, h⟩; simp [fwdSigPad, Params.recvDataCell, recvCell] at h)]
          exact inv.memFwdSig d lr
      memInSplits := fun s0 d => by
        rw [hDelivMem]
        cases tag <;> (simp [delivMemSpec, inSplitsCell, metaSigPad, exactRecvSplitsCell, exactRecvOffsetsCell,
          Params.relayDataCell, relayCell, Params.recvDataCell, recvCell]; simpa [inSplitsCell] using inv.memInSplits s0 d)
      memInput := fun s0 idx => by
        rw [hDelivMem]
        cases tag <;> (simp [delivMemSpec, inputCell, metaSigPad, exactRecvSplitsCell, exactRecvOffsetsCell,
          Params.relayDataCell, relayCell, Params.recvDataCell, recvCell]; simpa [inputCell] using inv.memInput s0 idx)
      memPerNodeOff := fun r' d h => by
        rw [hDelivMem]
        cases tag <;> (simp [delivMemSpec, perNodeOffCell, metaSigPad, exactRecvSplitsCell, exactRecvOffsetsCell,
          Params.relayDataCell, relayCell, Params.recvDataCell, recvCell]; simpa [perNodeOffCell] using inv.memPerNodeOff r' d h)
      memInOff := fun r' d h => by
        rw [hDelivMem]
        cases tag <;> (simp [delivMemSpec, inOffCell, metaSigPad, exactRecvSplitsCell, exactRecvOffsetsCell,
          Params.relayDataCell, relayCell, Params.recvDataCell, recvCell]; simpa [inOffCell] using inv.memInOff r' d h)
      memRecvSplits := fun l' d s0 hd => by
        rw [hDelivMem]
        cases htag : tag with
        | split l s' d' =>
          dsimp only [delivMemSpec]
          by_cases heq : l' = l ∧ d = d' ∧ s0 = s'
          · rcases heq with ⟨rfl, rfl, rfl⟩
            rw [if_neg (by simp [exactRecvSplitsCell, metaSigPad]), if_pos rfl]
          · rw [if_neg (by simp [exactRecvSplitsCell, metaSigPad]),
                if_neg (fun h => heq (exactRecvSplitsCell_inj h))]
            have hne : TxTag.split l' s0 d ≠ tag := fun h => by
              rw [htag] at h; cases h; exact heq ⟨rfl, rfl, rfl⟩
            exact inv.memRecvSplits l' d s0 (by simpa [g', Function.update_of_ne hne] using hd)
        | offset l s' d' =>
          dsimp only [delivMemSpec]
          rw [if_neg (by simp [exactRecvSplitsCell, metaSigPad]),
              if_neg (exactRecvSplitsCell_ne_exactRecvOffsetsCell l' l d s0 d' s')]
          have hne : TxTag.split l' s0 d ≠ tag := by simp [htag]
          exact inv.memRecvSplits l' d s0 (by simpa [g', Function.update_of_ne hne] using hd)
        | data l s' d' =>
          dsimp only [delivMemSpec]
          rw [dif_neg (by rintro ⟨_, _, h⟩; simp [exactRecvSplitsCell, Params.relayDataCell, relayCell] at h)]
          have hne : TxTag.split l' s0 d ≠ tag := by simp [htag]
          exact inv.memRecvSplits l' d s0 (by simpa [g', Function.update_of_ne hne] using hd)
        | fwd l s' d' =>
          dsimp only [delivMemSpec]
          rw [dif_neg (by rintro ⟨_, _, h⟩; simp [exactRecvSplitsCell, Params.recvDataCell, recvCell] at h)]
          have hne : TxTag.split l' s0 d ≠ tag := by simp [htag]
          exact inv.memRecvSplits l' d s0 (by simpa [g', Function.update_of_ne hne] using hd)
      memRecvOffsets := fun l' d s0 hd => by
        rw [hDelivMem]
        cases htag : tag with
        | split l s' d' =>
          dsimp only [delivMemSpec]
          rw [if_neg (by simp [exactRecvOffsetsCell, metaSigPad]),
              if_neg (exactRecvSplitsCell_ne_exactRecvOffsetsCell l l' d' s' d s0).symm]
          have hne : TxTag.offset l' s0 d ≠ tag := by simp [htag]
          exact inv.memRecvOffsets l' d s0 (by simpa [g', Function.update_of_ne hne] using hd)
        | offset l s' d' =>
          dsimp only [delivMemSpec]
          by_cases heq : l' = l ∧ d = d' ∧ s0 = s'
          · rcases heq with ⟨rfl, rfl, rfl⟩
            rw [if_neg (by simp [exactRecvOffsetsCell, metaSigPad]), if_pos rfl]
          · rw [if_neg (by simp [exactRecvOffsetsCell, metaSigPad]),
                if_neg (fun h => heq (exactRecvOffsetsCell_inj h))]
            have hne : TxTag.offset l' s0 d ≠ tag := fun h => by
              rw [htag] at h; cases h; exact heq ⟨rfl, rfl, rfl⟩
            exact inv.memRecvOffsets l' d s0 (by simpa [g', Function.update_of_ne hne] using hd)
        | data l s' d' =>
          dsimp only [delivMemSpec]
          rw [dif_neg (by rintro ⟨_, _, h⟩; simp [exactRecvOffsetsCell, Params.relayDataCell, relayCell] at h)]
          have hne : TxTag.offset l' s0 d ≠ tag := by simp [htag]
          exact inv.memRecvOffsets l' d s0 (by simpa [g', Function.update_of_ne hne] using hd)
        | fwd l s' d' =>
          dsimp only [delivMemSpec]
          rw [dif_neg (by rintro ⟨_, _, h⟩; simp [exactRecvOffsetsCell, Params.recvDataCell, recvCell] at h)]
          have hne : TxTag.offset l' s0 d ≠ tag := by simp [htag]
          exact inv.memRecvOffsets l' d s0 (by simpa [g', Function.update_of_ne hne] using hd)
      memOutSplits := fun d s0 h => by
        rw [hDelivMem]
        cases tag <;> (simp [delivMemSpec, outSplitsCell, metaSigPad, exactRecvSplitsCell, exactRecvOffsetsCell,
          Params.relayDataCell, relayCell, Params.recvDataCell, recvCell]; simpa [outSplitsCell] using inv.memOutSplits d s0 h)
      memOutOff := fun d s0 h => by
        rw [hDelivMem]
        cases tag <;> (simp [delivMemSpec, outOffCell, metaSigPad, exactRecvSplitsCell, exactRecvOffsetsCell,
          Params.relayDataCell, relayCell, Params.recvDataCell, recvCell]; simpa [outOffCell] using inv.memOutOff d s0 h)
      memRelayData := fun l' s0 d k hk hd => by
        rw [hDelivMem]
        cases htag : tag with
        | split l s' d' =>
          dsimp only [delivMemSpec]
          rw [if_neg (by simp [Params.relayDataCell, relayCell, metaSigPad]),
              if_neg (by simp [Params.relayDataCell, relayCell, exactRecvSplitsCell])]
          exact inv.memRelayData l' s0 d k hk (by simpa [g', htag] using hd)
        | offset l s' d' =>
          dsimp only [delivMemSpec]
          rw [if_neg (by simp [Params.relayDataCell, relayCell, metaSigPad]),
              if_neg (by simp [Params.relayDataCell, relayCell, exactRecvOffsetsCell])]
          exact inv.memRelayData l' s0 d k hk (by simpa [g', htag] using hd)
        | data l s' d' =>
          dsimp only [delivMemSpec]
          by_cases hex : ∃ k' < p.count s' d' * p.H, p.relayDataCell l' s0 d k = p.relayDataCell l s' d' k'
          · rw [dif_pos hex]
            obtain ⟨rfl, rfl, rfl, hkEq⟩ := p.relayDataCell_inj hfits hH hk hex.choose_spec.1 hex.choose_spec.2
            rw [← hkEq]
          · rw [dif_neg hex]
            have hne : TxTag.data l' s0 d ≠ tag := fun h => by
              rw [htag] at h; cases h; exact hex ⟨k, hk, rfl⟩
            exact inv.memRelayData l' s0 d k hk (by simpa [g', Function.update_of_ne hne] using hd)
        | fwd l s' d' =>
          dsimp only [delivMemSpec]
          rw [dif_neg (by rintro ⟨_, _, h⟩; simp [Params.relayDataCell, relayCell, Params.recvDataCell, recvCell] at h)]
          exact inv.memRelayData l' s0 d k hk (by simpa [g', htag] using hd)
      memRecvData := fun l' s0 d k hk hd => by
        rw [hDelivMem]
        cases htag : tag with
        | split l s' d' =>
          dsimp only [delivMemSpec]
          rw [if_neg (by simp [Params.recvDataCell, recvCell, metaSigPad]),
              if_neg (by simp [Params.recvDataCell, recvCell, exactRecvSplitsCell])]
          exact inv.memRecvData l' s0 d k hk (by simpa [g', htag] using hd)
        | offset l s' d' =>
          dsimp only [delivMemSpec]
          rw [if_neg (by simp [Params.recvDataCell, recvCell, metaSigPad]),
              if_neg (by simp [Params.recvDataCell, recvCell, exactRecvOffsetsCell])]
          exact inv.memRecvData l' s0 d k hk (by simpa [g', htag] using hd)
        | data l s' d' =>
          dsimp only [delivMemSpec]
          rw [dif_neg (by rintro ⟨_, _, h⟩; simp [Params.recvDataCell, recvCell, Params.relayDataCell, relayCell] at h)]
          exact inv.memRecvData l' s0 d k hk (by simpa [g', htag] using hd)
        | fwd l s' d' =>
          dsimp only [delivMemSpec]
          by_cases hex : ∃ k' < p.count s' d' * p.H, p.recvDataCell l' s0 d k = p.recvDataCell l s' d' k'
          · rw [dif_pos hex]
            obtain ⟨rfl, rfl, rfl, hkEq⟩ := p.recvDataCell_inj hfits hH hk hex.choose_spec.1 hex.choose_spec.2
            rw [← hkEq]
          · rw [dif_neg hex]
            have hne : TxTag.fwd l' s0 d ≠ tag := fun h => by
              rw [htag] at h; cases h; exact hex ⟨k, hk, rfl⟩
            exact inv.memRecvData l' s0 d k hk (by simpa [g', Function.update_of_ne hne] using hd)
      memOutputData := fun s0 d k hk h => by
        rw [hDelivMem]
        cases tag <;> (simp [delivMemSpec, Params.outputDataCell, outputCell, metaSigPad, exactRecvSplitsCell, exactRecvOffsetsCell,
          Params.relayDataCell, relayCell, Params.recvDataCell, recvCell]; simpa [Params.outputDataCell, outputCell] using inv.memOutputData s0 d k hk h)
      memFrame := fun q hnw => by
        rw [hDelivMem]
        cases htag : tag with
        | split l s' d' =>
          dsimp only [delivMemSpec]
          rw [if_neg (fun heq => hnw (Or.inr (Or.inr (Or.inl ⟨d', 0, by rw [exactSigCellOf_0]; exact heq⟩)))),
              if_neg (fun heq => hnw (Or.inr (Or.inl ⟨l, by simpa [htag] using htl, d', s', Or.inl heq⟩)))]
          exact inv.memFrame q hnw
        | offset l s' d' =>
          dsimp only [delivMemSpec]
          rw [if_neg (fun heq => hnw (Or.inr (Or.inr (Or.inl ⟨d', 0, by rw [exactSigCellOf_0]; exact heq⟩)))),
              if_neg (fun heq => hnw (Or.inr (Or.inl ⟨l, by simpa [htag] using htl, d', s', Or.inr heq⟩)))]
          exact inv.memFrame q hnw
        | data l s' d' =>
          dsimp only [delivMemSpec]
          rw [dif_neg (fun hex => by obtain ⟨k', hk', heq⟩ := hex; exact hnw (Or.inr (Or.inr (Or.inr (Or.inl ⟨l, by simpa [htag] using htl, s', d', k', hk', Or.inl heq⟩)))))]
          exact inv.memFrame q hnw
        | fwd l s' d' =>
          dsimp only [delivMemSpec]
          rw [dif_neg (fun hex => by obtain ⟨k', hk', heq⟩ := hex; exact hnw (Or.inr (Or.inr (Or.inr (Or.inl ⟨l, by simpa [htag] using htl, s', d', k', hk', Or.inr heq⟩)))))]
          exact inv.memFrame q hnw }⟩

/-- Preservation of `ExactInv` across every `step` of `sourceExactRepLaunch`. -/
theorem exactInv_step {K : Nat} {reach : ShmemReach} {p : Params} {w : CellWrites}
    (hfits : p.FitsRelay) (hH : 0 < p.H) {init : DistState} {g : ExactGhost} {s s' : Config Nat}
    {ch : Choice}
    (inv : ExactInv K reach p w init g s)
    (hstep : step (sourceExactRepLaunch K reach p w) s ch s') :
    ∃ g', ExactInv K reach p w init g' s' := by
  cases hstep with
  | @segment a pc seg mem atPC code _ _ success =>
    exact exactInv_step_segment hH inv atPC code success
  | @fire a h t k final vs atPC _ fg =>
    cases hr : agentRole a with
    | none => have := inv.pcNone a hr; rw [atPC] at this; cases this
    | some pair =>
      rcases pair with ⟨isMeta, r⟩
      have ha := agentRole_eq_some_iff.mp hr
      cases isMeta
      · simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
        exact exactInv_step_fire_push inv atPC fg
      · simp only [↓reduceIte] at ha; subst ha
        exact exactInv_step_fire_meta inv atPC fg
  | @deliver pre post o b old outstanding bound counter _ _ _ _ =>
    exact exactInv_step_deliver hfits hH inv outstanding bound counter

/-- Multi-step invariant preservation across any `Run` of `sourceExactRepLaunch K reach p w`. -/
theorem exactInv_run (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) (hH : 0 < p.H) {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {final : Config Nat}
    (run : Run (sourceExactRepLaunch K reach p w) ((sourceExactRepLaunch K reach p w).initial init) sched final) :
    ∃ g, ExactInv K reach p w init g final := by
  have hgen : ∀ {s₀ s₁ : Config Nat} {cs : Schedule},
      Run (sourceExactRepLaunch K reach p w) s₀ cs s₁ →
      (∃ g, ExactInv K reach p w init g s₀) →
      (∃ g, ExactInv K reach p w init g s₁) := by
    intro s₀ s₁ cs hrun
    induction hrun with
    | nil _ => exact id
    | cons hstep _ ih =>
      rintro ⟨g, hg⟩
      exact ih (exactInv_step hfits hH hg hstep)
  exact hgen run ⟨ExactGhost.init, exactInv_init K reach p w hinit⟩

end VeriTile.Bench.MoeAllToAllInterNode.SourceExactInv
