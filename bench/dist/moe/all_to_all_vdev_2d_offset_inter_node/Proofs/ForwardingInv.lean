import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.ForwardingBase

/-!
# D3 Forwarding Protocol Parameterized Invariant (`FwdInvAt wb`)

Parameterized step-by-step invariant and preservation proof (`fwdInvAt_run`) shared between:
- `wb = true`: `ForwardingModel.fwdLaunch` (`61` `metaCta` steps/round, with L272/L313 `intraBar`),
- `wb = false`: `ForwardingNoIntraBar.fwdNoIntraBarLaunch` (`59` `metaCta` steps/round, zero `intraBar`).
-/

namespace VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Dist VeriTile.Triton
open private deliverMemory bumpMem from VeriTile.Dist.Exec
attribute [local instance] Classical.propDecidable

/-! ## 7. Transfer tags, ghost state, and step-by-step invariant `FwdInv` (`K ≥ 1`, arbitrary `reach`) -/

/-- Unique tag for every transfer initiated across all `K` launches (`4` kinds, zero `get`!). -/
inductive TxTag where
  | split (l : Nat) (s d : Fin 4)
  | offset (l : Nat) (s d : Fin 4)
  | data (l : Nat) (s d : Fin 4)
  | fwd (l : Nat) (s d : Fin 4)
  deriving DecidableEq

def metaTag (l : Nat) (s d : Fin 4) (k : Fin 2) : TxTag :=
  if k = 0 then .split l s d else .offset l s d

def TxTag.launch : TxTag → Nat
  | .split l _ _ | .offset l _ _ | .data l _ _ | .fwd l _ _ => l

def TxTag.isMeta : TxTag → Bool
  | .split _ _ _ | .offset _ _ _ | .fwd _ _ _ => true
  | .data _ _ _ => false

def TxTag.rank : TxTag → Fin 4
  | .split _ s _ | .offset _ s _ | .data _ s _ => s
  | .fwd _ s d => relayOf s (nodeOf d)

def TxTag.owner (tag : TxTag) : Agent :=
  if tag.isMeta then metaCta tag.rank else pushCta tag.rank


def TxTag.transfer (p : Params) : TxTag → Transfer
  | .split l s d => splitPut l s d
  | .offset l s d => offsetPut l s d
  | .data l s d => dataPut l p s d
  | .fwd l s d => fwdPut l p s d


/-- Ghost state tracking exact step progress, history positions, transfer deliveries, and
per-launch/per-signal counts for `multiForwardingLaunch K reach p w`. -/
structure Ghost where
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
  metaDelivCnt : Fin 4 → Fin 4 → Fin 2 → Nat
  pushDelivCnt : Fin 4 → Nat
  fwdDelivCnt : Fin 4 → Nat

def Ghost.init : Ghost where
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
  metaDelivCnt := fun _ _ _ => 0
  pushDelivCnt := fun _ => 0
  fwdDelivCnt := fun _ => 0


/-- Number of times `pushCta s` has bumped `relaySigCell (relayOf s tn) (nodeOf s)`. -/
def relayBumpCnt (em : Nat) (tn : Fin 2) : Nat :=
  em / 27 + if (if tn = 0 then 6 else 11) < em % 27 then 1 else 0


namespace Core

local macro "womega" x:term : tactic =>
  `(tactic| first | omega | (rcases Bool.eq_false_or_eq_true $x with hwb | hwb <;>
    simp only [hwb, metaSteps_true, metaSteps_false, intraShift_true, intraShift_false] at * <;> omega))

def txInitStepAt (wb : Bool) : TxTag → Nat
  | .split l _ d => l * metaSteps wb + 16 + 2 * d.val
  | .offset l _ d => l * metaSteps wb + 17 + 2 * d.val
  | .data l _ d => l * 27 + (if nodeOf d = 0 then 2 else 7) + (localRankOf d).val
  | .fwd l s d => l * metaSteps wb + (if localRankOf d = 0 then 34 else 38) + (nodeOf s).val

theorem txInitStepAt_div_mod (wb : Bool) (tag : TxTag) :
    (tag.isMeta = true → txInitStepAt wb tag / metaSteps wb = tag.launch) ∧
    (tag.isMeta = false → txInitStepAt wb tag / 27 = tag.launch) := by
  cases tag with
  | split l s d => simp [TxTag.isMeta, txInitStepAt, TxTag.launch]; womega wb
  | offset l s d => simp [TxTag.isMeta, txInitStepAt, TxTag.launch]; womega wb
  | data l s d =>
    simp only [TxTag.isMeta, txInitStepAt, TxTag.launch, Bool.false_eq_true, false_implies, true_implies, true_and]
    fin_cases d <;> simp [nodeOf, localRankOf] <;> womega wb
  | fwd l s d =>
    simp only [TxTag.isMeta, txInitStepAt, TxTag.launch, true_implies, Bool.true_eq_false, false_implies, and_true]
    fin_cases s <;> fin_cases d <;> simp [nodeOf, localRankOf] <;> womega wb

theorem txInitStepAt_lt (wb : Bool) {K : Nat} (tag : TxTag) (hl : tag.launch < K) :
    (tag.isMeta = true → txInitStepAt wb tag < K * metaSteps wb) ∧
    (tag.isMeta = false → txInitStepAt wb tag < K * 27) := by
  cases tag with
  | split l s d => simp [TxTag.isMeta, txInitStepAt, TxTag.launch] at hl ⊢; womega wb
  | offset l s d => simp [TxTag.isMeta, txInitStepAt, TxTag.launch] at hl ⊢; womega wb
  | data l s d =>
    simp only [TxTag.isMeta, txInitStepAt, TxTag.launch, Bool.false_eq_true, false_implies, true_implies, true_and] at hl ⊢
    fin_cases d <;> simp [nodeOf, localRankOf] <;> womega wb
  | fwd l s d =>
    simp only [TxTag.isMeta, txInitStepAt, TxTag.launch, true_implies, Bool.true_eq_false, false_implies, and_true] at hl ⊢
    fin_cases s <;> fin_cases d <;> simp [nodeOf, localRankOf] <;> womega wb

theorem txTag_inj_of_owner_step_at (wb : Bool) {t₁ t₂ : TxTag}
    (hm : t₁.isMeta = t₂.isMeta) (hr : t₁.rank = t₂.rank) (hs : txInitStepAt wb t₁ = txInitStepAt wb t₂) :
    t₁ = t₂ := by
  have hl : t₁.launch = t₂.launch := by
    cases h : t₁.isMeta
    · rw [← (txInitStepAt_div_mod wb t₁).2 h, ← (txInitStepAt_div_mod wb t₂).2 (hm.symm.trans h), hs]
    · rw [← (txInitStepAt_div_mod wb t₁).1 h, ← (txInitStepAt_div_mod wb t₂).1 (hm.symm.trans h), hs]
  cases t₁ with
  | split l₁ s₁ d₁ =>
    cases t₂ with
    | split l₂ s₂ d₂ =>
      simp only [TxTag.launch, TxTag.rank, txInitStepAt] at hl hr hs
      subst hl; subst hr; exact congrArg (TxTag.split l₁ s₁) (Fin.ext (by womega wb))
    | offset l₂ s₂ d₂ =>
      simp only [TxTag.launch, txInitStepAt] at hl hs; subst hl; womega wb
    | data _ _ _ => simp [TxTag.isMeta] at hm
    | fwd l₂ s₂ d₂ =>
      simp only [TxTag.launch, txInitStepAt] at hl hs; subst hl
      fin_cases s₂ <;> fin_cases d₂ <;> simp [nodeOf, localRankOf] at hs <;> womega wb
  | offset l₁ s₁ d₁ =>
    cases t₂ with
    | split l₂ s₂ d₂ => simp only [TxTag.launch, txInitStepAt] at hl hs; subst hl; womega wb
    | offset l₂ s₂ d₂ =>
      simp only [TxTag.launch, TxTag.rank, txInitStepAt] at hl hr hs
      subst hl; subst hr; exact congrArg (TxTag.offset l₁ s₁) (Fin.ext (by womega wb))
    | data _ _ _ => simp [TxTag.isMeta] at hm
    | fwd l₂ s₂ d₂ =>
      simp only [TxTag.launch, txInitStepAt] at hl hs; subst hl
      fin_cases s₂ <;> fin_cases d₂ <;> simp [nodeOf, localRankOf] at hs <;> womega wb
  | data l₁ s₁ d₁ =>
    cases t₂ with
    | split _ _ _ | offset _ _ _ | fwd _ _ _ => simp [TxTag.isMeta] at hm
    | data l₂ s₂ d₂ =>
      simp only [TxTag.launch, TxTag.rank, txInitStepAt] at hl hr hs
      subst hl; subst hr
      have hd : d₁ = d₂ := by
        fin_cases d₁ <;> fin_cases d₂ <;> simp [nodeOf, localRankOf] at hs <;> try rfl
        all_goals womega wb
      subst hd; rfl
  | fwd l₁ s₁ d₁ =>
    cases t₂ with
    | split l₂ s₂ d₂ =>
      simp only [TxTag.launch, txInitStepAt] at hl hs; subst hl
      fin_cases s₁ <;> fin_cases d₁ <;> simp [nodeOf, localRankOf] at hs <;> womega wb
    | offset l₂ s₂ d₂ =>
      simp only [TxTag.launch, txInitStepAt] at hl hs; subst hl
      fin_cases s₁ <;> fin_cases d₁ <;> simp [nodeOf, localRankOf] at hs <;> womega wb
    | data _ _ _ => simp [TxTag.isMeta] at hm
    | fwd l₂ s₂ d₂ =>
      simp only [TxTag.launch, TxTag.rank, txInitStepAt] at hl hr hs
      subst hl
      obtain ⟨hnd, hlrs⟩ := relayOf_eq_iff.mp hr
      have hpair : nodeOf s₁ = nodeOf s₂ ∧ localRankOf d₁ = localRankOf d₂ := by
        fin_cases s₁ <;> fin_cases d₁ <;> fin_cases s₂ <;> fin_cases d₂ <;>
          simp [nodeOf, localRankOf] at hs ⊢ <;> womega wb
      have hsEq : s₁ = s₂ := by rw [← rankOf_node_local s₁, ← rankOf_node_local s₂, hpair.1, hlrs]
      have hdEq : d₁ = d₂ := by rw [← rankOf_node_local d₁, ← rankOf_node_local d₂, hnd, hpair.2]
      subst hsEq; subst hdEq; rfl

theorem txInitStepAt_step_emit (wb : Bool) (p : Params) (tag : TxTag) :
    (tag.isMeta = true →
      (metaRepStepAt wb p tag.rank tag.launch ⟨txInitStepAt wb tag % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit =
        ⟨tag.owner, .initiate (tag.transfer p), .noValue⟩) ∧
    (tag.isMeta = false →
      (pushRepStep p tag.rank tag.launch ⟨txInitStepAt wb tag % 27, Nat.mod_lt _ (by decide)⟩).emit =
        ⟨tag.owner, .initiate (tag.transfer p), .noValue⟩) := by
  cases tag with
  | split l s d =>
    refine ⟨fun _ => ?_, fun h => by cases h⟩
    have hm : (l * metaSteps wb + 16 + 2 * d.val) % metaSteps wb = 16 + 2 * d.val := by womega wb
    simp only [TxTag.rank, TxTag.launch, txInitStepAt, TxTag.owner, TxTag.isMeta, TxTag.transfer,
      hm, ↓reduceIte]
    cases wb <;> (fin_cases d <;> simp [metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, mkStep])
  | offset l s d =>
    refine ⟨fun _ => ?_, fun h => by cases h⟩
    have hm : (l * metaSteps wb + 17 + 2 * d.val) % metaSteps wb = 17 + 2 * d.val := by womega wb
    simp only [TxTag.rank, TxTag.launch, txInitStepAt, TxTag.owner, TxTag.isMeta, TxTag.transfer,
      hm, ↓reduceIte]
    cases wb <;> (fin_cases d <;> simp [metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, mkStep])
  | data l s d =>
    refine ⟨(fun h => by cases h), fun _ => ?_⟩
    simp only [TxTag.rank, TxTag.launch, txInitStepAt, TxTag.owner, TxTag.isMeta, TxTag.transfer,
      Bool.false_eq_true, ↓reduceIte]
    have hmod : ∀ b : Nat, b < 27 → (l * 27 + b) % 27 = b := fun b hb => by womega wb
    fin_cases d <;> simp [nodeOf, localRankOf, rankOf, Nat.add_assoc, hmod, pushRepStep, pushFlagStep, pushStepKind, mkStep]
  | fwd l s d =>
    refine ⟨fun _ => ?_, (fun h => by cases h)⟩
    simp only [TxTag.rank, TxTag.launch, txInitStepAt, TxTag.owner, TxTag.isMeta, TxTag.transfer,
      ↓reduceIte]
    have hmod : ∀ b : Nat, b < metaSteps wb → (l * metaSteps wb + b) % metaSteps wb = b := fun b hb => by womega wb
    cases wb <;> (fin_cases s <;> fin_cases d <;>
      simp [relayOf, nodeOf, localRankOf, rankOf, Nat.add_assoc, hmod, metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, mkStep])

def b2n (b : Bool) : Nat := if b then 1 else 0

def tagInitAt (wb : Bool) (g : Ghost) (tag : TxTag) : Bool :=
  if tag.isMeta then decide (txInitStepAt wb tag < g.mEmit tag.rank)
  else decide (txInitStepAt wb tag < g.pEmit tag.rank)

def tagInitIdxAt (wb : Bool) (g : Ghost) (tag : TxTag) : Nat :=
  if tag.isMeta then g.mEmitIdx tag.rank (txInitStepAt wb tag)
  else g.pEmitIdx tag.rank (txInitStepAt wb tag)

def peBarCountAt (wb : Bool) (g : Ghost) : Nat :=
  metaPeArrAt wb true (g.mEmit 0) + metaPeArrAt wb true (g.mEmit 1) +
  metaPeArrAt wb true (g.mEmit 2) + metaPeArrAt wb true (g.mEmit 3)

def intraBarCountAt (wb : Bool) (g : Ghost) (n : Fin 2) : Nat :=
  metaIntraArrAt wb (g.mEmit (rankOf n 0)) + metaIntraArrAt wb (g.mEmit (rankOf n 1))

def gridBarCountAt (wb : Bool) (g : Ghost) (r : Fin 4) : Nat :=
  metaGridArrAt wb (g.mEmit r) + pushGridArrCore (g.pEmit r)

def sigZeroCntAt (wb : Bool) (em : Nat) (idx : Fin 12) : Nat :=
  em / metaSteps wb + if idx.val < em % metaSteps wb then 1 else 0

def fwdBumpCntAt (wb : Bool) (em : Nat) (dLr : Fin 2) : Nat :=
  em / metaSteps wb + if (if dLr = 0 then 37 else 41) < em % metaSteps wb then 1 else 0

def sigWriteCntAt (wb : Bool) (g : Ghost) (r : Fin 4) (idx : Fin 12) : Nat :=
  if h8 : idx.val < 8 then
    g.metaDelivCnt r ⟨idx.val / 2, by womega wb⟩ ⟨idx.val % 2, by womega wb⟩
  else if h10 : idx.val < 10 then
    relayBumpCnt (g.pEmit (rankOf ⟨idx.val - 8, by womega wb⟩ (localRankOf r))) (nodeOf r)
  else
    fwdBumpCntAt wb (g.mEmit (rankOf (nodeOf r) ⟨idx.val - 10, by womega wb⟩)) (localRankOf r)

def pushDelivSum (K : Nat) (g : Ghost) (s : Fin 4) : Nat :=
  ((List.range K).map fun l =>
    b2n (g.deliv (.data l s 0)) + b2n (g.deliv (.data l s 1)) +
    b2n (g.deliv (.data l s 2)) + b2n (g.deliv (.data l s 3))).sum

def fwdDelivSum (K : Nat) (g : Ghost) (rl : Fin 4) : Nat :=
  let s0 := rankOf 0 (localRankOf rl)
  let s1 := rankOf 1 (localRankOf rl)
  let d0 := rankOf (nodeOf rl) 0
  let d1 := rankOf (nodeOf rl) 1
  ((List.range K).map fun l =>
    b2n (g.deliv (.fwd l s0 d0)) + b2n (g.deliv (.fwd l s1 d0)) +
    b2n (g.deliv (.fwd l s0 d1)) + b2n (g.deliv (.fwd l s1 d1))).sum

/-- Master step-by-step invariant for `multiForwardingLaunch K reach p w` (`K ≥ 1`, arbitrary
`reach : ShmemReach`, arbitrary dirty initial signals!). -/
structure FwdInvAt (wb : Bool) (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (L : Launch Nat) (init : DistState) (g : Ghost) (s : Config Nat) : Prop where
  mBounds : ∀ r : Fin 4, g.mEmit r ≤ g.mSeg r ∧ g.mSeg r ≤ g.mEmit r + 1 ∧ g.mEmit r ≤ K * metaSteps wb
  pBounds : ∀ r : Fin 4, g.pEmit r ≤ g.pSeg r ∧ g.pSeg r ≤ g.pEmit r + 1 ∧ g.pEmit r ≤ K * 27
  pcMeta : ∀ r : Fin 4,
    (g.mSeg r = g.mEmit r ∧ s.pc (metaCta r) = some (.ready (g.mEmit r))) ∨
    (g.mEmit r < K * metaSteps wb ∧ g.mSeg r = g.mEmit r + 1 ∧
      s.pc (metaCta r) = some (.waiting
        (metaRepStepAt wb p r (g.mEmit r / metaSteps wb) ⟨g.mEmit r % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit
        [] (fun _ => g.mEmit r + 1))) ∨
    (g.mEmit r = K * metaSteps wb ∧ g.mSeg r = K * metaSteps wb + 1 ∧ s.pc (metaCta r) = none)
  pcPush : ∀ r : Fin 4,
    (g.pSeg r = g.pEmit r ∧ s.pc (pushCta r) = some (.ready (g.pEmit r))) ∨
    (g.pEmit r < K * 27 ∧ g.pSeg r = g.pEmit r + 1 ∧
      s.pc (pushCta r) = some (.waiting
        (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit
        [] (fun _ => g.pEmit r + 1))) ∨
    (g.pEmit r = K * 27 ∧ g.pSeg r = K * 27 + 1 ∧ s.pc (pushCta r) = none)
  pcNone : ∀ a, agentRole a = none → s.pc a = none
  mSegAt : ∀ (r : Fin 4) (k : Nat), k < g.mSeg r →
    g.mSegIdx r k < s.history.length ∧
    ∃ R W, s.history[g.mSegIdx r k]? = some (.segment (metaCta r) R W) ∧
      ((k < K * metaSteps wb ∧
        R = (metaRepStepAt wb p r (k / metaSteps wb) ⟨k % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).seg.reads s.mem ∧
        W = (metaRepStepAt wb p r (k / metaSteps wb) ⟨k % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).seg.writes s.mem) ∨
       (k = K * metaSteps wb ∧ R = ∅ ∧ W = ∅))
  mEmitAt : ∀ (r : Fin 4) (k : Nat), k < g.mEmit r →
    g.mEmitIdx r k < s.history.length ∧
    s.history[g.mEmitIdx r k]? =
      some (.issued (metaCta r) (metaRepStepAt wb p r (k / metaSteps wb) ⟨k % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit)
  pSegAt : ∀ (r : Fin 4) (k : Nat), k < g.pSeg r →
    g.pSegIdx r k < s.history.length ∧
    ∃ R W, s.history[g.pSegIdx r k]? = some (.segment (pushCta r) R W) ∧
      ((k < K * 27 ∧
        R = (pushRepStep p r (k / 27) ⟨k % 27, Nat.mod_lt _ (by decide)⟩).seg.reads s.mem ∧
        W = (pushRepStep p r (k / 27) ⟨k % 27, Nat.mod_lt _ (by decide)⟩).seg.writes s.mem) ∨
       (k = K * 27 ∧ R = ∅ ∧ W = ∅))
  pEmitAt : ∀ (r : Fin 4) (k : Nat), k < g.pEmit r →
    g.pEmitIdx r k < s.history.length ∧
    s.history[g.pEmitIdx r k]? =
      some (.issued (pushCta r) (pushRepStep p r (k / 27) ⟨k % 27, Nat.mod_lt _ (by decide)⟩).emit)
  delivAt : ∀ tag : TxTag, g.deliv tag = true →
    tag.launch < K ∧ tagInitAt wb g tag = true ∧
    g.delivIdx tag < s.history.length ∧ tagInitIdxAt wb g tag < g.delivIdx tag ∧
    s.history[g.delivIdx tag]? = some (.delivered tag.owner (tag.transfer p) (tagInitIdxAt wb g tag))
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
    ∃ tag : TxTag, tag.launch < K ∧ tagInitAt wb g tag = true ∧ g.deliv tag = false ∧
      o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧
      o.start = tagInitIdxAt wb g tag ∧ o.values = none
  pendingOfTag : ∀ tag : TxTag, tag.launch < K → tagInitAt wb g tag = true → g.deliv tag = false →
    ∃ o ∈ s.pending, o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧ o.start = tagInitIdxAt wb g tag
  pendingNodup : ∀ pre o mid o' post,
    s.pending = pre ++ o :: mid ++ o' :: post → o.start ≠ o'.start
  cntPeBar : Counter.value L.initialCount s.trace peBar = peBarCountAt wb g
  cntIntraBar : ∀ n : Fin 2,
    Counter.value L.initialCount s.trace (intraBar n) = intraBarCountAt wb g n
  cntGridBar : ∀ r : Fin 4,
    Counter.value L.initialCount s.trace (gridBar r) = gridBarCountAt wb g r
  cntPushDeliv : ∀ r : Fin 4,
    Counter.value L.initialCount s.trace (.delivered (pushCta r)) = g.pushDelivCnt r
  cntFwdDeliv : ∀ r : Fin 4,
    Counter.value L.initialCount s.trace (.delivered (metaCta r)) = g.fwdDelivCnt r
  metaDelivEq : ∀ d s0 : Fin 4, ∀ k : Fin 2,
    g.metaDelivCnt d s0 k ≤ K ∧
    ∀ l < K, g.deliv (metaTag l s0 d k) = true ↔ l < g.metaDelivCnt d s0 k
  pushDelivEq : ∀ r : Fin 4, g.pushDelivCnt r = pushDelivSum K g r
  fwdDelivEq : ∀ r : Fin 4, g.fwdDelivCnt r = fwdDelivSum K g r
  -- Barrier & synchronization ordering (NOTE: ZERO `ordIntraBar` — `intraBar` carries NO payload!)
  ordPeOpen : ∀ l r₁ r₂, l * metaSteps wb + 13 < g.mEmit r₁ →
    l * metaSteps wb + 12 < g.mEmit r₂ ∧ g.mEmitIdx r₂ (l * metaSteps wb + 12) < g.mEmitIdx r₁ (l * metaSteps wb + 13)
  ordPeClose : ∀ l r₁ r₂, l * metaSteps wb + (58 + intraShift wb) < g.mEmit r₁ →
    l * metaSteps wb + (57 + intraShift wb) < g.mEmit r₂ ∧ g.mEmitIdx r₂ (l * metaSteps wb + (57 + intraShift wb)) < g.mEmitIdx r₁ (l * metaSteps wb + (58 + intraShift wb))
  ordGr1M : ∀ l r, l * metaSteps wb + 15 < g.mEmit r →
    l * 27 + 0 < g.pEmit r ∧ g.pEmitIdx r (l * 27 + 0) < g.mEmitIdx r (l * metaSteps wb + 15)
  ordGr1P : ∀ l r, l * 27 + 1 < g.pEmit r →
    l * metaSteps wb + 14 < g.mEmit r ∧ g.mEmitIdx r (l * metaSteps wb + 14) < g.pEmitIdx r (l * 27 + 1)
  ordGr2M : ∀ l r, l * metaSteps wb + (43 + intraShift wb) < g.mEmit r →
    l * 27 + 12 < g.pEmit r ∧ g.pEmitIdx r (l * 27 + 12) < g.mEmitIdx r (l * metaSteps wb + (43 + intraShift wb))
  ordGr2P : ∀ l r, l * 27 + 13 < g.pEmit r →
    l * metaSteps wb + (42 + intraShift wb) < g.mEmit r ∧ g.mEmitIdx r (l * metaSteps wb + (42 + intraShift wb)) < g.pEmitIdx r (l * 27 + 13)
  ordGr3M : ∀ l r, l * metaSteps wb + (56 + intraShift wb) < g.mEmit r →
    l * 27 + 25 < g.pEmit r ∧ g.pEmitIdx r (l * 27 + 25) < g.mEmitIdx r (l * metaSteps wb + (56 + intraShift wb))
  ordGr3P : ∀ l r, l * 27 + 26 < g.pEmit r →
    l * metaSteps wb + (55 + intraShift wb) < g.mEmit r ∧ g.mEmitIdx r (l * metaSteps wb + (55 + intraShift wb)) < g.pEmitIdx r (l * 27 + 26)
  ordMetaWait : ∀ l (d s0 : Fin 4) (k : Fin 2),
    l * metaSteps wb + 24 + 2 * s0.val + k.val < g.mEmit d →
    g.deliv (metaTag l s0 d k) = true ∧
    g.delivIdx (metaTag l s0 d k) < g.mEmitIdx d (l * metaSteps wb + 24 + 2 * s0.val + k.val)
  ordPushQuiet0 : ∀ l (s0 d : Fin 4), nodeOf d = 0 → l * 27 + 5 < g.pEmit s0 →
    g.deliv (.data l s0 d) = true ∧ g.delivIdx (.data l s0 d) < g.pEmitIdx s0 (l * 27 + 5)
  ordPushQuiet1 : ∀ l (s0 d : Fin 4), nodeOf d = 1 → l * 27 + 10 < g.pEmit s0 →
    g.deliv (.data l s0 d) = true ∧ g.delivIdx (.data l s0 d) < g.pEmitIdx s0 (l * 27 + 10)
  ordRelayWait : ∀ l (rl : Fin 4) (sn : Fin 2),
    l * metaSteps wb + 32 + sn.val < g.mEmit rl →
    let s0 := rankOf sn (localRankOf rl)
    let st := l * 27 + (if nodeOf rl = 0 then 6 else 11)
    st < g.pEmit s0 ∧ g.pEmitIdx s0 st < g.mEmitIdx rl (l * metaSteps wb + 32 + sn.val)
  ordFwdQuiet0 : ∀ l (rl : Fin 4) (sn : Fin 2), l * metaSteps wb + 36 < g.mEmit rl →
    let s0 := rankOf sn (localRankOf rl)
    let d0 := rankOf (nodeOf rl) 0
    g.deliv (.fwd l s0 d0) = true ∧ g.delivIdx (.fwd l s0 d0) < g.mEmitIdx rl (l * metaSteps wb + 36)
  ordFwdQuiet1 : ∀ l (rl : Fin 4) (sn : Fin 2), l * metaSteps wb + 40 < g.mEmit rl →
    let s0 := rankOf sn (localRankOf rl)
    let d1 := rankOf (nodeOf rl) 1
    g.deliv (.fwd l s0 d1) = true ∧ g.delivIdx (.fwd l s0 d1) < g.mEmitIdx rl (l * metaSteps wb + 40)
  ordFwdWait : ∀ l (d : Fin 4) (srcLr : Fin 2),
    l * metaSteps wb + (44 + intraShift wb) + srcLr.val < g.mEmit d →
    let rl := rankOf (nodeOf d) srcLr
    let st := l * metaSteps wb + (if localRankOf d = 0 then 37 else 41)
    st < g.mEmit rl ∧ g.mEmitIdx rl st < g.mEmitIdx d (l * metaSteps wb + (44 + intraShift wb) + srcLr.val)
  ordPushFwdWait : ∀ l (d : Fin 4) (srcLr : Fin 2),
    l * 27 + 14 + srcLr.val < g.pEmit d →
    let rl := rankOf (nodeOf d) srcLr
    let st := l * metaSteps wb + (if localRankOf d = 0 then 37 else 41)
    st < g.mEmit rl ∧ g.mEmitIdx rl st < g.pEmitIdx d (l * 27 + 14 + srcLr.val)
  ordPushMetaWait : ∀ l (d s0 : Fin 4) (k : Fin 2),
    l * 27 + 16 + 2 * s0.val + k.val < g.pEmit d →
    g.deliv (metaTag l s0 d k) = true ∧
    g.delivIdx (metaTag l s0 d k) < g.pEmitIdx d (l * 27 + 16 + 2 * s0.val + k.val)
  -- Lockstep C8 signal invariant + memory invariants
  sigLockstep : ∀ (r : Fin 4) (idx : Fin 12),
    sigWriteCntAt wb g r idx ≤ sigZeroCntAt wb (g.mEmit r) idx ∧
    sigZeroCntAt wb (g.mEmit r) idx ≤ sigWriteCntAt wb g r idx + 1
  memSig : ∀ (r : Fin 4) (idx : Fin 12),
    s.mem.cell (sigCellOf r idx) =
      if sigZeroCntAt wb (g.mEmit r) idx = 0 then init.cell (sigCellOf r idx)
      else .of .nat (if sigWriteCntAt wb g r idx = sigZeroCntAt wb (g.mEmit r) idx then 1 else 0)
  memInSplits : ∀ s0 d : Fin 4, s.mem.cell (inSplitsCell s0 d) = .of .nat (p.count s0 d)
  memInput : ∀ s0 : Fin 4, ∀ idx : Nat, s.mem.cell (inputCell s0 idx) = init.cell (inputCell s0 idx)
  memPerNodeOff : ∀ r d : Fin 4, 14 < g.mSeg r → s.mem.cell (perNodeOffCell r d) = .of .nat (p.perNodeOffset r d)
  memInOff : ∀ r d : Fin 4, 14 < g.mSeg r → s.mem.cell (inOffCell r d) = .of .nat (p.sendOffset r d)
  memRecvSplits : ∀ l (d s0 : Fin 4), g.deliv (.split l s0 d) = true →
    s.mem.cell (recvSplitsCell l d s0) = .of .nat (p.count s0 d)
  memRecvOffsets : ∀ l (d s0 : Fin 4), g.deliv (.offset l s0 d) = true →
    s.mem.cell (recvOffsetsCell l d s0) = .of .nat (p.perNodeOffset s0 d)
  memOutSplits : ∀ d s0 : Fin 4, 32 < g.mSeg d → s.mem.cell (outSplitsCell d s0) = .of .nat (p.count s0 d)
  memOutOff : ∀ d s0 : Fin 4, 32 < g.mSeg d → s.mem.cell (outOffCell d s0) = .of .nat (p.recvOffset d s0)
  memRelayData : ∀ l (s0 d : Fin 4), ∀ k < p.count s0 d * p.H,
    g.deliv (.data l s0 d) = true → s.mem.cell (p.relayDataCell l s0 d k) = init.cell (p.sendDataCell s0 d k)
  memRecvData : ∀ l (s0 d : Fin 4), ∀ k < p.count s0 d * p.H,
    g.deliv (.fwd l s0 d) = true → s.mem.cell (p.recvDataCell l s0 d k) = init.cell (p.sendDataCell s0 d k)
  memOutputData : ∀ (s0 d : Fin 4), ∀ k < p.count s0 d * p.H,
    ((localRankOf s0 = 0 ∧ (54 + intraShift wb) < g.mSeg d) ∨ (localRankOf s0 = 1 ∧ 24 < g.pSeg d)) →
    s.mem.cell (p.outputDataCell s0 d k) = init.cell (p.sendDataCell s0 d k)
  memFrame : ∀ q, ¬ WrittenCell K p q → s.mem.cell q = init.cell q

/-! ### Helper arithmetic & list lemmas for `FwdInv` -/

theorem mEmitIdx_mono {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hk₂ : k₂ < g.mEmit r) :
    g.mEmitIdx r k₁ < g.mEmitIdx r k₂ := by
  induction k₂ with
  | zero => womega wb
  | succ n ih =>
    have hns : n + 1 < g.mSeg r := by have := (inv.mBounds r).1; womega wb
    have hstep : g.mEmitIdx r n < g.mEmitIdx r (n + 1) :=
      Nat.lt_trans ((inv.mMono r).2 n hns) ((inv.mMono r).1 (n + 1) hk₂)
    by_cases heq : k₁ = n
    · subst heq; exact hstep
    · exact Nat.lt_trans (ih (by womega wb) (by womega wb)) hstep

theorem pEmitIdx_mono {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hk₂ : k₂ < g.pEmit r) :
    g.pEmitIdx r k₁ < g.pEmitIdx r k₂ := by
  induction k₂ with
  | zero => womega wb
  | succ n ih =>
    have hns : n + 1 < g.pSeg r := by have := (inv.pBounds r).1; womega wb
    have hstep : g.pEmitIdx r n < g.pEmitIdx r (n + 1) :=
      Nat.lt_trans ((inv.pMono r).2 n hns) ((inv.pMono r).1 (n + 1) hk₂)
    by_cases heq : k₁ = n
    · subst heq; exact hstep
    · exact Nat.lt_trans (ih (by womega wb) (by womega wb)) hstep

theorem mSegIdx_lt_mEmitIdx {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    {r : Fin 4} {k₁ k₂ : Nat} (hle : k₁ ≤ k₂) (hk₂ : k₂ < g.mEmit r) :
    g.mSegIdx r k₁ < g.mEmitIdx r k₂ := by
  by_cases heq : k₁ = k₂
  · subst heq; exact (inv.mMono r).1 k₁ hk₂
  · exact Nat.lt_trans ((inv.mMono r).1 k₁ (by womega wb)) (mEmitIdx_mono inv (by womega wb) hk₂)

theorem mEmitIdx_lt_mSegIdx {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hk₂ : k₂ < g.mSeg r) :
    g.mEmitIdx r k₁ < g.mSegIdx r k₂ := by
  cases k₂ with
  | zero => womega wb
  | succ n =>
    by_cases heq : k₁ = n
    · subst k₁; exact (inv.mMono r).2 n hk₂
    · exact Nat.lt_trans (mEmitIdx_mono inv (by womega wb) (by have := (inv.mBounds r).2.1; womega wb)) ((inv.mMono r).2 n hk₂)

theorem pSegIdx_lt_pEmitIdx {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    {r : Fin 4} {k₁ k₂ : Nat} (hle : k₁ ≤ k₂) (hk₂ : k₂ < g.pEmit r) :
    g.pSegIdx r k₁ < g.pEmitIdx r k₂ := by
  by_cases heq : k₁ = k₂
  · subst heq; exact (inv.pMono r).1 k₁ hk₂
  · exact Nat.lt_trans ((inv.pMono r).1 k₁ (by womega wb)) (pEmitIdx_mono inv (by womega wb) hk₂)

theorem pEmitIdx_lt_pSegIdx {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hk₂ : k₂ < g.pSeg r) :
    g.pEmitIdx r k₁ < g.pSegIdx r k₂ := by
  cases k₂ with
  | zero => womega wb
  | succ n =>
    by_cases heq : k₁ = n
    · subst k₁; exact (inv.pMono r).2 n hk₂
    · exact Nat.lt_trans (pEmitIdx_mono inv (by womega wb) (by have := (inv.pBounds r).2.1; womega wb)) ((inv.pMono r).2 n hk₂)

private theorem hist_getElem?_append_left {h : History} {o : Occurrence} {idx : Nat}
    (hlt : idx < h.length) : (h ++ [o])[idx]? = h[idx]? :=
  List.getElem?_append_left hlt

private theorem hist_getElem?_append_self {h : History} {o : Occurrence} :
    (h ++ [o])[h.length]? = some o := by
  rw [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self]; rfl

private theorem sigZeroCntAt_succ (wb : Bool) (em : Nat) (idx : Fin 12) :
    sigZeroCntAt wb (em + 1) idx = sigZeroCntAt wb em idx + (if em % metaSteps wb = idx.val then 1 else 0) := by
  unfold sigZeroCntAt
  have h12 := idx.isLt
  cases wb <;> simp only [metaSteps_true, metaSteps_false]
  · have hdiv : (em + 1) / 59 = if em % 59 = 58 then em / 59 + 1 else em / 59 := by split_ifs <;> omega
    have hmod : (em + 1) % 59 = if em % 59 = 58 then 0 else em % 59 + 1 := by split_ifs <;> omega
    simp only [hdiv, hmod]; split_ifs <;> omega
  · have hdiv : (em + 1) / 61 = if em % 61 = 60 then em / 61 + 1 else em / 61 := by split_ifs <;> omega
    have hmod : (em + 1) % 61 = if em % 61 = 60 then 0 else em % 61 + 1 := by split_ifs <;> omega
    simp only [hdiv, hmod]; split_ifs <;> omega

private theorem relayBumpCnt_succ (em : Nat) (tn : Fin 2) :
    relayBumpCnt (em + 1) tn =
      relayBumpCnt em tn + (if em % 27 = (if tn = 0 then 6 else 11) then 1 else 0) := by
  unfold relayBumpCnt
  have hdiv : (em + 1) / 27 = if em % 27 = 26 then em / 27 + 1 else em / 27 := by split_ifs <;> omega
  have hmod : (em + 1) % 27 = if em % 27 = 26 then 0 else em % 27 + 1 := by split_ifs <;> omega
  rw [hdiv, hmod]; rcases fin2_cases tn with rfl | rfl <;> (simp only [↓reduceIte, show (1 : Fin 2) ≠ 0 by decide]; split_ifs <;> omega)

private theorem fwdBumpCntAt_succ (wb : Bool) (em : Nat) (dLr : Fin 2) :
    fwdBumpCntAt wb (em + 1) dLr =
      fwdBumpCntAt wb em dLr + (if em % metaSteps wb = (if dLr = 0 then 37 else 41) then 1 else 0) := by
  unfold fwdBumpCntAt
  cases wb <;> simp only [metaSteps_true, metaSteps_false]
  · have hdiv : (em + 1) / 59 = if em % 59 = 58 then em / 59 + 1 else em / 59 := by split_ifs <;> omega
    have hmod : (em + 1) % 59 = if em % 59 = 58 then 0 else em % 59 + 1 := by split_ifs <;> omega
    simp only [hdiv, hmod]; rcases fin2_cases dLr with rfl | rfl <;> (simp only [↓reduceIte, show (1 : Fin 2) ≠ 0 by decide]; split_ifs <;> omega)
  · have hdiv : (em + 1) / 61 = if em % 61 = 60 then em / 61 + 1 else em / 61 := by split_ifs <;> omega
    have hmod : (em + 1) % 61 = if em % 61 = 60 then 0 else em % 61 + 1 := by split_ifs <;> omega
    simp only [hdiv, hmod]; rcases fin2_cases dLr with rfl | rfl <;> (simp only [↓reduceIte, show (1 : Fin 2) ≠ 0 by decide]; split_ifs <;> omega)

private theorem metaPeArrAt_succ_true (wb : Bool) (em : Nat) :
    metaPeArrAt wb true (em + 1) = metaPeArrAt wb true em + (if em % metaSteps wb = 12 ∨ em % metaSteps wb = (57 + intraShift wb) then 1 else 0) := by
  simpa using metaPeArrAt_succ wb true em

private theorem metaGridArrAt_succ (wb : Bool) (em : Nat) :
    metaGridArrAt wb (em + 1) = metaGridArrAt wb em + (if em % metaSteps wb = 14 ∨ em % metaSteps wb = (42 + intraShift wb) ∨ em % metaSteps wb = (55 + intraShift wb) then 1 else 0) :=
  metaGridArrAt_succ_early wb em

private theorem pushGridArrCore_succ (em : Nat) :
    pushGridArrCore (em + 1) = pushGridArrCore em + (if em % 27 = 0 ∨ em % 27 = 12 ∨ em % 27 = 25 then 1 else 0) := by
  unfold pushGridArrCore
  have hdiv : (em + 1) / 27 = if em % 27 = 26 then em / 27 + 1 else em / 27 := by split_ifs <;> omega
  have hmod : (em + 1) % 27 = if em % 27 = 26 then 0 else em % 27 + 1 := by split_ifs <;> omega
  rw [hdiv, hmod]; split_ifs <;> omega

private theorem list_sum_map_update {K l : Nat} (hl : l < K) (f g : Nat → Nat)
    (hother : ∀ j < K, j ≠ l → g j = f j) (hat : g l = f l + 1) :
    ((List.range K).map g).sum = ((List.range K).map f).sum + 1 := by
  induction K with
  | zero => omega
  | succ n ih =>
    rw [List.range_succ, List.map_append, List.map_append, List.sum_append, List.sum_append]
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero]
    by_cases heq : l = n
    · subst heq
      have hmap : (List.range l).map g = (List.range l).map f :=
        List.map_congr_left fun j hj => hother j (by have := List.mem_range.mp hj; omega) (by have := List.mem_range.mp hj; omega)
      rw [hmap, hat]; omega
    · rw [ih (by omega) (fun j hj hne => hother j (by omega) hne), hother n (by omega) (Ne.symm heq)]
      omega

private theorem list_sum_map_le_bound {K : Nat} (f g : Nat → Nat) (h : ∀ j < K, f j ≤ g j) :
    ((List.range K).map f).sum ≤ ((List.range K).map g).sum := by
  induction K with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.map_append, List.map_append, List.sum_append, List.sum_append]
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero]
    exact Nat.add_le_add (ih fun j hj => h j (by omega)) (h n (by omega))

theorem list_sum_range_const (K c : Nat) :
    ((List.range K).map fun _ => c).sum = K * c := by
  induction K with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.map_append, List.sum_append, ih]
    simp [Nat.succ_mul]

private theorem list_sum_split_at {K l : Nat} (hl : l < K) (f : Nat → Nat)
    (hbefore : ∀ j < l, f j ≤ 4) (hafter : ∀ j, l < j → j < K → f j = 0) :
    ((List.range K).map f).sum ≤ 4 * l + f l := by
  have h1 : ∀ j < K, f j ≤ (if j < l then 4 else if j = l then f l else 0) := by
    intro j hj
    split_ifs with hlt heq
    · exact hbefore j hlt
    · subst heq; exact Nat.le_refl _
    · rw [hafter j (by omega) hj]
  have hle := list_sum_map_le_bound f _ h1
  have hval : ∀ n, l < n → ((List.range n).map (fun j => if j < l then 4 else if j = l then f l else 0)).sum = 4 * l + f l := by
    intro n hn
    induction n with
    | zero => omega
    | succ m ih =>
      rw [List.range_succ, List.map_append, List.sum_append]
      simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero]
      by_cases hlm : l < m
      · rw [ih hlm, if_neg (by omega), if_neg (by omega), Nat.add_zero]
      · have heq : m = l := by omega
        subst heq
        rw [if_neg (by omega), if_pos rfl]
        have hpre : (List.range m).map (fun j => if j < m then 4 else if j = m then f m else 0) =
            (List.range m).map (fun _ => 4) :=
          List.map_congr_left fun j hj => by simp [List.mem_range.mp hj]
        rw [hpre, list_sum_range_const]; omega
  rw [hval K hl] at hle; exact hle

private theorem pushDelivSum_le_at {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    {r : Fin 4} {l : Nat} (hl : l < K) (hle : g.pEmit r ≤ l * 27 + 10) :
    g.pushDelivCnt r ≤ 4 * l +
      b2n (g.deliv (.data l r 0)) + b2n (g.deliv (.data l r 1)) +
      b2n (g.deliv (.data l r 2)) + b2n (g.deliv (.data l r 3)) := by
  rw [inv.pushDelivEq r]
  have h := list_sum_split_at (K := K) (l := l) hl
    (fun j => b2n (g.deliv (.data j r 0)) + b2n (g.deliv (.data j r 1)) +
              b2n (g.deliv (.data j r 2)) + b2n (g.deliv (.data j r 3)))
    (fun j _ => by simp [b2n]; split_ifs <;> womega wb)
    (fun j hlj hjK => by
      have hnd : ∀ d : Fin 4, g.deliv (.data j r d) = false := fun d => by
        cases hd : g.deliv (.data j r d) with
        | false => rfl
        | true =>
          have hi := (inv.delivAt (.data j r d) hd).2.1
          simp only [tagInitAt, TxTag.isMeta, TxTag.rank, txInitStepAt,
            Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at hi
          fin_cases d <;> simp [nodeOf, localRankOf] at hi <;> womega wb
      simp [hnd, b2n])
  dsimp only [pushDelivSum] at h ⊢
  womega wb

private theorem fwdDelivSum_le_at {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    {rl : Fin 4} {l : Nat} (hl : l < K) (hle : g.mEmit rl ≤ l * metaSteps wb + 40) :
    let s0 := rankOf 0 (localRankOf rl)
    let s1 := rankOf 1 (localRankOf rl)
    let d0 := rankOf (nodeOf rl) 0
    let d1 := rankOf (nodeOf rl) 1
    g.fwdDelivCnt rl ≤ 4 * l +
      b2n (g.deliv (.fwd l s0 d0)) + b2n (g.deliv (.fwd l s1 d0)) +
      b2n (g.deliv (.fwd l s0 d1)) + b2n (g.deliv (.fwd l s1 d1)) := by
  rw [inv.fwdDelivEq rl]
  have h := list_sum_split_at (K := K) (l := l) hl
    (fun j => b2n (g.deliv (.fwd j (rankOf 0 (localRankOf rl)) (rankOf (nodeOf rl) 0))) +
              b2n (g.deliv (.fwd j (rankOf 1 (localRankOf rl)) (rankOf (nodeOf rl) 0))) +
              b2n (g.deliv (.fwd j (rankOf 0 (localRankOf rl)) (rankOf (nodeOf rl) 1))) +
              b2n (g.deliv (.fwd j (rankOf 1 (localRankOf rl)) (rankOf (nodeOf rl) 1))))
    (fun j _ => by simp [b2n]; split_ifs <;> womega wb)
    (fun j hlj hjK => by
      have hnd : ∀ sn dLr : Fin 2, g.deliv (.fwd j (rankOf sn (localRankOf rl)) (rankOf (nodeOf rl) dLr)) = false := by
        intro sn dLr
        cases hd : g.deliv (.fwd j (rankOf sn (localRankOf rl)) (rankOf (nodeOf rl) dLr)) with
        | false => rfl
        | true =>
          have hi := (inv.delivAt _ hd).2.1
          simp only [tagInitAt, TxTag.isMeta, TxTag.rank, txInitStepAt, relayOf,
            nodeOf_rankOf, localRankOf_rankOf, rankOf_node_local, ↓reduceIte, decide_eq_true_eq] at hi
          fin_cases sn <;> fin_cases dLr <;> simp at hi <;> womega wb
      simp [hnd, b2n])
  dsimp only [fwdDelivSum] at h ⊢
  womega wb

theorem counter_value_append_one (init : Counter → Nat) (tr : Trace) (a : Agent) (e : Event)
    (c : Counter) :
    Counter.value init (tr ++ [(a, e)]) c =
      match e.bump? with
      | some b => if b.counter = c then b.op.apply (Counter.value init tr c) b.amount else Counter.value init tr c
      | none => Counter.value init tr c := by
  unfold Counter.value
  rw [List.foldl_append]
  rfl

private theorem foldl_put_other (w : CellWrites) (xs : List (Addr × MemCell)) (m : DistState)
    {q : Addr} (hnot : ∀ pair ∈ xs, pair.1 ≠ q) :
    (xs.foldl (fun acc (pair : Addr × MemCell) => w.put acc pair.1 pair.2) m).cell q = m.cell q := by
  induction xs generalizing m with
  | nil => rfl
  | cons hd tl ih =>
    simp only [List.foldl_cons]
    rw [ih (w.put m hd.1 hd.2) (fun pair hp => hnot pair (List.mem_cons_of_mem _ hp))]
    exact w.read_other m hd.1 q hd.2 (Ne.symm (hnot hd List.mem_cons_self))

private theorem foldl_put_mem_nodup (w : CellWrites) (xs : List (Addr × MemCell)) (m : DistState)
    (hnd : (xs.map Prod.fst).Nodup) {p0 : Addr} {v0 : MemCell} (hmem : (p0, v0) ∈ xs) :
    (xs.foldl (fun acc (pair : Addr × MemCell) => w.put acc pair.1 pair.2) m).cell p0 = v0 := by
  induction xs generalizing m with
  | nil => cases hmem
  | cons hd tl ih =>
    simp only [List.map_cons, List.nodup_cons] at hnd
    simp only [List.foldl_cons]
    rcases List.mem_cons.mp hmem with rfl | htl
    · rw [foldl_put_other w tl _ (fun pair hp heq => hnd.1 (by rw [← heq]; exact List.mem_map.mpr ⟨pair, hp, rfl⟩))]
      exact w.read_same m p0 v0
    · exact ih (w.put m hd.1 hd.2) hnd.2 htl

private theorem zip_map_mem {α β γ : Type _} (f : α → β) (g : α → γ) (xs : List α) {a : α}
    (ha : a ∈ xs) : (f a, g a) ∈ (xs.map f).zip (xs.map g) := by
  induction xs with
  | nil => cases ha
  | cons x xs ih =>
    rcases List.mem_cons.mp ha with rfl | htl
    · simp
    · exact List.mem_cons_of_mem _ (ih htl)

private theorem zip_map_fst {α β γ : Type _} (f : α → β) (g : α → γ) (xs : List α) :
    ((xs.map f).zip (xs.map g)).map Prod.fst = xs.map f := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [ih]

private theorem zip_map_mem_elim {α β γ : Type _} (f : α → β) (g : α → γ) (xs : List α)
    {pair : β × γ} (hp : pair ∈ (xs.map f).zip (xs.map g)) :
    ∃ a ∈ xs, pair = (f a, g a) := by
  induction xs with
  | nil => simp at hp
  | cons x xs ih =>
    simp only [List.map_cons, List.zip_cons_cons, List.mem_cons] at hp
    rcases hp with rfl | htl
    · exact ⟨x, List.mem_cons_self, rfl⟩
    · obtain ⟨a, ha, rfl⟩ := ih htl
      exact ⟨a, List.mem_cons_of_mem _ ha, rfl⟩

/-! ### Step-by-step preservation of `FwdInv` (`fwdInv_run`) -/

theorem fwdInvAt_init (wb : Bool) (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    {L : Launch Nat} (hL : IsFwdLaunch wb false K .repaired reach p w L)
    {init : DistState} (hinit : ValidInit p init) :
    FwdInvAt wb K reach p w L init Ghost.init (L.initial init) where
  mBounds _ := by simp [Ghost.init]
  pBounds _ := by simp [Ghost.init]
  pcMeta r := Or.inl ⟨rfl, by simp [Launch.initial, hL.start_eq, Ghost.init]⟩
  pcPush r := Or.inl ⟨rfl, by simp [Launch.initial, hL.start_eq, Ghost.init]⟩
  pcNone a ha := by simp [Launch.initial, hL.start_eq, ha]
  mSegAt _ _ hk := by simp [Ghost.init] at hk
  mEmitAt _ _ hk := by simp [Ghost.init] at hk
  pSegAt _ _ hk := by simp [Ghost.init] at hk
  pEmitAt _ _ hk := by simp [Ghost.init] at hk
  delivAt _ hd := by simp [Ghost.init] at hd
  mMono _ := ⟨fun _ hk => by simp [Ghost.init] at hk, fun _ hk => by simp [Ghost.init] at hk⟩
  pMono _ := ⟨fun _ hk => by simp [Ghost.init] at hk, fun _ hk => by simp [Ghost.init] at hk⟩
  histExhaust _ _ hx := by simp [Launch.initial] at hx
  pendingAll _ ho := by simp [Launch.initial] at ho
  pendingOfTag tag _ hi _ := by
    simp [tagInitAt, Ghost.init] at hi
  pendingNodup _ _ _ _ _ h := by simp [Launch.initial] at h
  cntPeBar := by simp [Launch.initial, Machine.trace, Counter.value, Launch.initialCount, hL.abstractInitial_eq, peBar, peBarCountAt, Ghost.init, metaPeArrAt]
  cntIntraBar _ := by simp [Launch.initial, Machine.trace, Counter.value, Launch.initialCount, hL.abstractInitial_eq, intraBar, intraBarCountAt, Ghost.init, metaIntraArrAt]
  cntGridBar _ := by simp [Launch.initial, Machine.trace, Counter.value, Launch.initialCount, hL.abstractInitial_eq, gridBar, gridBarCountAt, Ghost.init, metaGridArrAt, pushGridArrCore]
  cntPushDeliv _ := by simp [Launch.initial, Machine.trace, Counter.value, Launch.initialCount, hL.abstractInitial_eq, Ghost.init]
  cntFwdDeliv _ := by simp [Launch.initial, Machine.trace, Counter.value, Launch.initialCount, hL.abstractInitial_eq, Ghost.init]
  metaDelivEq _ _ _ := ⟨Nat.zero_le _, fun _ _ => by simp [Ghost.init]⟩
  pushDelivEq _ := by
    simp only [Ghost.init, pushDelivSum, b2n, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
    rw [list_sum_range_const]; simp
  fwdDelivEq _ := by
    simp only [Ghost.init, fwdDelivSum, b2n, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
    rw [list_sum_range_const]; simp
  ordPeOpen _ _ _ h := by simp [Ghost.init] at h
  ordPeClose _ _ _ h := by simp [Ghost.init] at h
  ordGr1M _ _ h := by simp [Ghost.init] at h
  ordGr1P _ _ h := by simp [Ghost.init] at h
  ordGr2M _ _ h := by simp [Ghost.init] at h
  ordGr2P _ _ h := by simp [Ghost.init] at h
  ordGr3M _ _ h := by simp [Ghost.init] at h
  ordGr3P _ _ h := by simp [Ghost.init] at h
  ordMetaWait _ _ _ _ h := by simp [Ghost.init] at h
  ordPushQuiet0 _ _ _ _ h := by simp [Ghost.init] at h
  ordPushQuiet1 _ _ _ _ h := by simp [Ghost.init] at h
  ordRelayWait _ _ _ h := by simp [Ghost.init] at h
  ordFwdQuiet0 _ _ _ h := by simp [Ghost.init] at h
  ordFwdQuiet1 _ _ _ h := by simp [Ghost.init] at h
  ordFwdWait _ _ _ h := by simp [Ghost.init] at h
  ordPushFwdWait _ _ _ h := by simp [Ghost.init] at h
  ordPushMetaWait _ _ _ _ h := by simp [Ghost.init] at h
  sigLockstep r idx := by
    unfold sigWriteCntAt sigZeroCntAt
    simp only [Ghost.init, Nat.zero_div, Nat.zero_mod, Nat.not_lt_zero, ↓reduceIte, Nat.add_zero,
      relayBumpCnt, fwdBumpCntAt]
    split_ifs <;> womega wb
  memSig r idx := by simp [Launch.initial, Ghost.init, sigZeroCntAt]
  memInSplits s0 d := hinit s0 d
  memInput _ _ := rfl
  memPerNodeOff _ _ h := by simp [Ghost.init] at h
  memInOff _ _ h := by simp [Ghost.init] at h
  memRecvSplits _ _ _ h := by simp [Ghost.init] at h
  memRecvOffsets _ _ _ h := by simp [Ghost.init] at h
  memOutSplits _ _ h := by simp [Ghost.init] at h
  memOutOff _ _ h := by simp [Ghost.init] at h
  memRelayData _ _ _ _ _ h := by simp [Ghost.init] at h
  memRecvData _ _ _ _ _ h := by simp [Ghost.init] at h
  memOutputData _ _ _ _ h := by rcases h with ⟨_, h⟩ | ⟨_, h⟩ <;> simp [Ghost.init] at h
  memFrame _ _ := rfl

private theorem metaRepStepAt_seg_reads_writes_const wb (p : Params) (r : Fin 4) (l : Nat) (s : Fin (metaSteps wb))
    (σ₁ σ₂ : DistState) :
    (metaRepStepAt wb p r l s).seg.reads σ₁ = (metaRepStepAt wb p r l s).seg.reads σ₂ ∧
    (metaRepStepAt wb p r l s).seg.writes σ₁ = (metaRepStepAt wb p r l s).seg.writes σ₂ := by
  generalize hst : metaRepStepAt wb p r l s = st
  unfold metaRepStepAt metaStepAt metaFlagStep at hst
  simp only [Bool.false_eq_true, ↓reduceIte] at hst
  cases hk : metaStepKind (metaEmbed wb s) <;> rw [hk] at hst <;> dsimp only at hst <;>
    (try split_ifs at hst) <;> subst hst <;>
    simp [mkStep, idleSeg, buildMetaSeg, computeOutMetaSeg, localCopySeg]

private theorem pushRepStep_seg_reads_writes_const (p : Params) (r : Fin 4) (l : Nat) (s : Fin 27)
    (σ₁ σ₂ : DistState) :
    (pushRepStep p r l s).seg.reads σ₁ = (pushRepStep p r l s).seg.reads σ₂ ∧
    (pushRepStep p r l s).seg.writes σ₁ = (pushRepStep p r l s).seg.writes σ₂ := by
  generalize hst : pushRepStep p r l s = st
  unfold pushRepStep pushFlagStep at hst
  cases hk : pushStepKind s <;> rw [hk] at hst <;> dsimp only at hst <;>
    (try split_ifs at hst) <;> subst hst <;>
    simp [mkStep, idleSeg, readMetaForPushSeg, readOnlySeg, localCopySeg]

theorem metaRepStepAt_seg_eq (wb : Bool) (p : Params) (r : Fin 4) (l : Nat) (s : Fin (metaSteps wb)) :
    (metaRepStepAt wb p r l s).seg =
      if s.val = 14 then buildMetaSeg r
      else if s.val = 32 then computeOutMetaSeg l r
      else if s.val = (54 + intraShift wb) then localCopySeg l p r 0
      else idleSeg (metaCta r) := by
  have hval := metaStepKindAt_stepValAt wb s
  generalize hst : metaRepStepAt wb p r l s = st
  unfold metaRepStepAt metaStepAt metaFlagStep at hst
  simp only [Bool.false_eq_true, ↓reduceIte] at hst
  unfold metaStepKindAt at hval
  cases hk : metaStepKind (metaEmbed wb s) <;> rw [hk] at hst hval <;>
    simp only [stepValAt] at hval <;> dsimp only at hst <;>
    (try split_ifs at hst) <;> subst hst <;>
    simp only [mkStep, FwdFlags.repaired] <;>
    (try split_ifs at hval) <;>
    split_ifs <;> first | womega wb | rfl

theorem pushRepStep_seg_eq (p : Params) (r : Fin 4) (l : Nat) (s : Fin 27) :
    (pushRepStep p r l s).seg =
      if s.val = 2 then readMetaForPushSeg r (rankOf 0 0)
      else if s.val = 3 then readMetaForPushSeg r (rankOf 0 1)
      else if s.val = 7 then readMetaForPushSeg r (rankOf 1 0)
      else if s.val = 8 then readMetaForPushSeg r (rankOf 1 1)
      else if s.val = 24 then localCopySeg l p r 1
      else idleSeg (pushCta r) := by
  have hval := pushStepKind_stepVal s
  generalize hst : pushRepStep p r l s = st
  unfold pushRepStep pushFlagStep at hst
  cases hk : pushStepKind s <;> rw [hk] at hst hval <;>
    simp only [PushStepKind.stepVal] at hval <;> dsimp only at hst
  case dataPut tn dLr =>
    subst hst; fin_cases tn <;> fin_cases dLr <;> simp at hval ⊢ <;> split_ifs <;> first | omega | rfl
  all_goals
    (try split_ifs at hst) <;> subst hst <;>
    simp only [mkStep, FwdFlags.repaired] <;>
    (try split_ifs at hval) <;>
    split_ifs <;> first | omega | rfl

private theorem or5_last {A B C D E : Prop} (e : E) : A ∨ B ∨ C ∨ D ∨ E := by
  tauto

private theorem mem_frame_preserve_meta {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    (r : Fin 4) (pc : Nat) (hseg : (metaRepStepAt wb p r (pc / metaSteps wb) ⟨pc % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).seg.run s.mem = some mem)
    (hpc : pc < K * metaSteps wb) (hemEq : g.mEmit r = pc) :
    (∀ r' idx, mem.cell (sigCellOf r' idx) = s.mem.cell (sigCellOf r' idx)) ∧
    (∀ s0 d, mem.cell (inSplitsCell s0 d) = .of .nat (p.count s0 d)) ∧
    (∀ s0 idx, mem.cell (inputCell s0 idx) = init.cell (inputCell s0 idx)) ∧
    (∀ r' d, (r' = r ∧ pc % metaSteps wb = 14) ∨ 14 < g.mSeg r' →
      mem.cell (perNodeOffCell r' d) = .of .nat (p.perNodeOffset r' d)) ∧
    (∀ r' d, (r' = r ∧ pc % metaSteps wb = 14) ∨ 14 < g.mSeg r' →
      mem.cell (inOffCell r' d) = .of .nat (p.sendOffset r' d)) ∧
    (∀ l d s0, g.deliv (.split l s0 d) = true → mem.cell (recvSplitsCell l d s0) = .of .nat (p.count s0 d)) ∧
    (∀ l d s0, g.deliv (.offset l s0 d) = true → mem.cell (recvOffsetsCell l d s0) = .of .nat (p.perNodeOffset s0 d)) ∧
    (∀ d s0, (d = r ∧ pc % metaSteps wb = 32 ∧ g.mEmit r = pc) ∨ 32 < g.mSeg d →
      mem.cell (outSplitsCell d s0) = .of .nat (p.count s0 d)) ∧
    (∀ d s0, (d = r ∧ pc % metaSteps wb = 32 ∧ g.mEmit r = pc) ∨ 32 < g.mSeg d →
      mem.cell (outOffCell d s0) = .of .nat (p.recvOffset d s0)) ∧
    (∀ l s0 d k, k < p.count s0 d * p.H → g.deliv (.data l s0 d) = true →
      mem.cell (p.relayDataCell l s0 d k) = init.cell (p.sendDataCell s0 d k)) ∧
    (∀ l s0 d k, k < p.count s0 d * p.H → g.deliv (.fwd l s0 d) = true →
      mem.cell (p.recvDataCell l s0 d k) = init.cell (p.sendDataCell s0 d k)) ∧
    (∀ s0 d k, k < p.count s0 d * p.H →
      ((localRankOf s0 = 0 ∧ ((d = r ∧ pc % metaSteps wb = (54 + intraShift wb) ∧ g.mEmit r = pc) ∨ (54 + intraShift wb) < g.mSeg d)) ∨
       (localRankOf s0 = 1 ∧ 24 < g.pSeg d)) →
      mem.cell (p.outputDataCell s0 d k) = init.cell (p.sendDataCell s0 d k)) ∧
    (∀ q, ¬ WrittenCell K p q → mem.cell q = init.cell q) := by
  rw [metaRepStepAt_seg_eq wb] at hseg
  by_cases h14 : pc % metaSteps wb = 14
  · simp only [h14, ↓reduceIte, buildMetaSeg, Option.some.injEq] at hseg; subst hseg
    have hnf : ∀ q, q ∉ buildMetaWrites r → (buildMetaState r s.mem).cell q = s.mem.cell q :=
      fun q hq => buildMetaState_frame r s.mem hq
    refine ⟨fun r' idx => hnf _ (by rintro ⟨d, h | h⟩ <;> (unfold sigCellOf at h; split_ifs at h <;> simp [metaSigCell, relaySigCell, fwdSigCell, perNodeOffCell, inOffCell] at h)),
      fun s0 d => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [inSplitsCell, perNodeOffCell, inOffCell] at h)]; exact inv.memInSplits s0 d,
      fun s0 idx => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [inputCell, perNodeOffCell, inOffCell] at h)]; exact inv.memInput s0 idx,
      fun r' d h => by
        by_cases hr : r' = r
        · subst hr; exact buildMetaState_perNodeOff p r' d s.mem (inv.memInSplits r')
        · rw [hnf _ (by rintro ⟨d', h' | h'⟩ <;> simp [perNodeOffCell, inOffCell] at h'; exact hr (Fin.ext h'.1))]
          rcases h with ⟨h1, _⟩ | h2
          · exact absurd h1 hr
          · exact inv.memPerNodeOff r' d h2,
      fun r' d h => by
        by_cases hr : r' = r
        · subst hr; exact buildMetaState_inOff p r' d s.mem (inv.memInSplits r')
        · rw [hnf _ (by rintro ⟨d', h' | h'⟩ <;> simp [perNodeOffCell, inOffCell] at h'; exact hr (Fin.ext h'.1))]
          rcases h with ⟨h1, _⟩ | h2
          · exact absurd h1 hr
          · exact inv.memInOff r' d h2,
      fun l d s0 hd => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [recvSplitsCell, perNodeOffCell, inOffCell] at h)]; exact inv.memRecvSplits l d s0 hd,
      fun l d s0 hd => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [recvOffsetsCell, perNodeOffCell, inOffCell] at h)]; exact inv.memRecvOffsets l d s0 hd,
      fun d s0 h => by
        rw [hnf _ (by rintro ⟨d', h' | h'⟩ <;> simp [outSplitsCell, perNodeOffCell, inOffCell] at h')]
        rcases h with ⟨_, h32, _⟩ | h2
        · womega wb
        · exact inv.memOutSplits d s0 h2,
      fun d s0 h => by
        rw [hnf _ (by rintro ⟨d', h' | h'⟩ <;> simp [outOffCell, perNodeOffCell, inOffCell] at h')]
        rcases h with ⟨_, h32, _⟩ | h2
        · womega wb
        · exact inv.memOutOff d s0 h2,
      fun l s0 d k hk hd => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [Params.relayDataCell, relayCell, perNodeOffCell, inOffCell] at h)]; exact inv.memRelayData l s0 d k hk hd,
      fun l s0 d k hk hd => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [Params.recvDataCell, recvCell, perNodeOffCell, inOffCell] at h)]; exact inv.memRecvData l s0 d k hk hd,
      fun s0 d k hk h => by
        rw [hnf _ (by rintro ⟨d', h' | h'⟩ <;> simp [Params.outputDataCell, outputCell, perNodeOffCell, inOffCell] at h')]
        apply inv.memOutputData s0 d k hk
        rcases h with ⟨h0, ⟨_, h46, _⟩ | h2⟩ | h1
        · womega wb
        · exact Or.inl ⟨h0, h2⟩
        · exact Or.inr h1,
      fun q hq => by
        rw [hnf _ (by rintro ⟨d, h | h⟩ <;> exact hq (Or.inl ⟨r, d, by simp [h]⟩))]
        exact inv.memFrame q hq⟩
  · by_cases h32 : pc % metaSteps wb = 32
    · rw [if_neg h14, if_pos h32] at hseg
      simp only [computeOutMetaSeg, Option.some.injEq] at hseg; subst hseg
      have hnf : ∀ q, q ∉ computeOutMetaWrites r → (computeOutMetaState (pc / metaSteps wb) r s.mem).cell q = s.mem.cell q :=
        fun q hq => computeOutMetaState_frame (pc / metaSteps wb) r s.mem hq
      have hrecv : g.mEmit r = pc → ∀ s0 : Fin 4, s.mem.cell (recvSplitsCell (pc / metaSteps wb) r s0) = .of .nat (p.count s0 r) := by
        intro hem s0
        have hlt : (pc / metaSteps wb) * metaSteps wb + 24 + 2 * s0.val + (0 : Fin 2).val < g.mEmit r := by womega wb
        have hd := (inv.ordMetaWait (pc / metaSteps wb) r s0 0 hlt).1
        exact inv.memRecvSplits (pc / metaSteps wb) r s0 (by simpa [metaTag] using hd)
      refine ⟨fun r' idx => hnf _ (by rintro ⟨d, h | h⟩ <;> (unfold sigCellOf at h; split_ifs at h <;> simp [metaSigCell, relaySigCell, fwdSigCell, outSplitsCell, outOffCell] at h)),
        fun s0 d => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [inSplitsCell, outSplitsCell, outOffCell] at h)]; exact inv.memInSplits s0 d,
        fun s0 idx => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [inputCell, outSplitsCell, outOffCell] at h)]; exact inv.memInput s0 idx,
        fun r' d h => by
          rw [hnf _ (by rintro ⟨d', h' | h'⟩ <;> simp [perNodeOffCell, outSplitsCell, outOffCell] at h')]
          rcases h with ⟨_, h14'⟩ | h2
          · womega wb
          · exact inv.memPerNodeOff r' d h2,
        fun r' d h => by
          rw [hnf _ (by rintro ⟨d', h' | h'⟩ <;> simp [inOffCell, outSplitsCell, outOffCell] at h')]
          rcases h with ⟨_, h14'⟩ | h2
          · womega wb
          · exact inv.memInOff r' d h2,
        fun l d s0 hd => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [recvSplitsCell, outSplitsCell, outOffCell] at h)]; exact inv.memRecvSplits l d s0 hd,
        fun l d s0 hd => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [recvOffsetsCell, outSplitsCell, outOffCell] at h)]; exact inv.memRecvOffsets l d s0 hd,
        fun d s0 h => by
          by_cases hd : d = r
          · subst hd
            rcases h with ⟨_, _, hem⟩ | h32'
            · exact computeOutMetaState_outSplits (pc / metaSteps wb) p d s0 s.mem (hrecv hem)
            · have hrec : ∀ k : Fin 4, s.mem.cell (recvSplitsCell (pc / metaSteps wb) d k) = .of .nat (p.count k d) :=
                fun k => hrecv hemEq k
              exact computeOutMetaState_outSplits (pc / metaSteps wb) p d s0 s.mem hrec
          · rw [hnf _ (by rintro ⟨d', h' | h'⟩ <;> simp [outSplitsCell, outOffCell] at h'; exact hd (Fin.ext h'.1))]
            rcases h with ⟨h1, _⟩ | h2
            · exact absurd h1 hd
            · exact inv.memOutSplits d s0 h2,
        fun d s0 h => by
          by_cases hd : d = r
          · subst hd
            rcases h with ⟨_, _, hem⟩ | h32'
            · exact computeOutMetaState_outOff (pc / metaSteps wb) p d s0 s.mem (hrecv hem)
            · have hrec : ∀ k : Fin 4, s.mem.cell (recvSplitsCell (pc / metaSteps wb) d k) = .of .nat (p.count k d) :=
                fun k => hrecv hemEq k
              exact computeOutMetaState_outOff (pc / metaSteps wb) p d s0 s.mem hrec
          · rw [hnf _ (by rintro ⟨d', h' | h'⟩ <;> simp [outSplitsCell, outOffCell] at h'; exact hd (Fin.ext h'.1))]
            rcases h with ⟨h1, _⟩ | h2
            · exact absurd h1 hd
            · exact inv.memOutOff d s0 h2,
        fun l s0 d k hk hd => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [Params.relayDataCell, relayCell, outSplitsCell, outOffCell] at h)]; exact inv.memRelayData l s0 d k hk hd,
        fun l s0 d k hk hd => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [Params.recvDataCell, recvCell, outSplitsCell, outOffCell] at h)]; exact inv.memRecvData l s0 d k hk hd,
        fun s0 d k hk h => by
          rw [hnf _ (by rintro ⟨d', h' | h'⟩ <;> simp [Params.outputDataCell, outputCell, outSplitsCell, outOffCell] at h')]
          apply inv.memOutputData s0 d k hk
          rcases h with ⟨h0, ⟨_, h48, _⟩ | h2⟩ | h1
          · womega wb
          · exact Or.inl ⟨h0, h2⟩
          · exact Or.inr h1,
        fun q hq => by
          rw [hnf _ (by rintro ⟨d, h | h⟩ <;> exact hq (Or.inl ⟨r, d, by simp [h]⟩))]
          exact inv.memFrame q hq⟩
    · by_cases h48 : pc % metaSteps wb = (54 + intraShift wb)
      · rw [if_neg h14, if_neg h32, if_pos h48] at hseg
        simp only [localCopySeg, Option.some.injEq] at hseg; subst hseg
        have hnf : ∀ q, q ∉ localCopyWrites p r 0 → (localCopyState (pc / metaSteps wb) p r 0 s.mem).cell q = s.mem.cell q :=
          fun q hq => localCopyState_frame (pc / metaSteps wb) p r 0 s.mem hq
        have hfwd0 : g.mEmit r = pc → ∀ sn : Fin 2, g.deliv (.fwd (pc / metaSteps wb) (rankOf sn 0) r) = true := by
          intro hem sn
          have hw : (pc / metaSteps wb) * metaSteps wb + (44 + intraShift wb) + (0 : Fin 2).val < g.mEmit r := by womega wb
          have hrl := inv.ordFwdWait (pc / metaSteps wb) r 0 hw
          dsimp only at hrl
          have hrlEq : rankOf (nodeOf r) 0 = relayOf (rankOf sn 0) (nodeOf r) := by simp [relayOf]
          rcases fin2_cases (localRankOf r) with hlr | hlr
          · simp only [hlr, ↓reduceIte] at hrl
            have hq := (inv.ordFwdQuiet0 (pc / metaSteps wb) (rankOf (nodeOf r) 0) sn (by womega wb)).1
            simpa [localRankOf_rankOf, nodeOf_rankOf, ← hlr, rankOf_node_local] using hq
          · simp only [hlr, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hrl
            have hq := (inv.ordFwdQuiet1 (pc / metaSteps wb) (rankOf (nodeOf r) 0) sn (by womega wb)).1
            simpa [localRankOf_rankOf, nodeOf_rankOf, ← hlr, rankOf_node_local] using hq
        refine ⟨fun r' idx => hnf _ (by rintro ⟨sn, k, _, h⟩; unfold sigCellOf at h; split_ifs at h <;> simp [metaSigCell, relaySigCell, fwdSigCell, Params.outputDataCell, outputCell] at h),
          fun s0 d => by rw [hnf _ (by rintro ⟨sn, k, _, h⟩; simp [inSplitsCell, Params.outputDataCell, outputCell] at h)]; exact inv.memInSplits s0 d,
          fun s0 idx => by rw [hnf _ (by rintro ⟨sn, k, _, h⟩; simp [inputCell, Params.outputDataCell, outputCell] at h)]; exact inv.memInput s0 idx,
          fun r' d h => by
            rw [hnf _ (by rintro ⟨sn, k, _, h'⟩; simp [perNodeOffCell, Params.outputDataCell, outputCell] at h')]
            rcases h with ⟨_, h14'⟩ | h2
            · womega wb
            · exact inv.memPerNodeOff r' d h2,
          fun r' d h => by
            rw [hnf _ (by rintro ⟨sn, k, _, h'⟩; simp [inOffCell, Params.outputDataCell, outputCell] at h')]
            rcases h with ⟨_, h14'⟩ | h2
            · womega wb
            · exact inv.memInOff r' d h2,
          fun l d s0 hd => by rw [hnf _ (by rintro ⟨sn, k, _, h⟩; simp [recvSplitsCell, Params.outputDataCell, outputCell] at h)]; exact inv.memRecvSplits l d s0 hd,
          fun l d s0 hd => by rw [hnf _ (by rintro ⟨sn, k, _, h⟩; simp [recvOffsetsCell, Params.outputDataCell, outputCell] at h)]; exact inv.memRecvOffsets l d s0 hd,
          fun d s0 h => by
            rw [hnf _ (by rintro ⟨sn, k, _, h'⟩; simp [outSplitsCell, Params.outputDataCell, outputCell] at h')]
            rcases h with ⟨_, h32', _⟩ | h2
            · womega wb
            · exact inv.memOutSplits d s0 h2,
          fun d s0 h => by
            rw [hnf _ (by rintro ⟨sn, k, _, h'⟩; simp [outOffCell, Params.outputDataCell, outputCell] at h')]
            rcases h with ⟨_, h32', _⟩ | h2
            · womega wb
            · exact inv.memOutOff d s0 h2,
          fun l s0 d k hk hd => by rw [hnf _ (by rintro ⟨sn, k', _, h⟩; simp [Params.relayDataCell, relayCell, Params.outputDataCell, outputCell] at h)]; exact inv.memRelayData l s0 d k hk hd,
          fun l s0 d k hk hd => by rw [hnf _ (by rintro ⟨sn, k', _, h⟩; simp [Params.recvDataCell, recvCell, Params.outputDataCell, outputCell] at h)]; exact inv.memRecvData l s0 d k hk hd,
          fun s0 d k hk h => by
            by_cases hmem : p.outputDataCell s0 d k ∈ localCopyWrites p r 0
            · rcases hmem with ⟨sn, k', hk', heq⟩
              have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hk | succ _ => womega wb
              obtain ⟨rfl, rfl, rfl⟩ := p.outputDataCell_inj hH hk hk' heq
              rw [localCopyState_output (pc / metaSteps wb) p d sn 0 s.mem hk]
              exact inv.memRecvData (pc / metaSteps wb) (rankOf sn 0) d k hk (hfwd0 hemEq sn)
            · rw [hnf _ hmem]
              apply inv.memOutputData s0 d k hk
              rcases h with ⟨h0, ⟨rfl, _, hem⟩ | h2⟩ | h1
              · exfalso; apply hmem
                refine ⟨nodeOf s0, k, ?_, ?_⟩
                · simpa [← h0, rankOf_node_local] using hk
                · simp [← h0, rankOf_node_local]
              · exact Or.inl ⟨h0, h2⟩
              · exact Or.inr h1,
          fun q hq => by
            rw [hnf _ (by rintro ⟨sn, k, hk, rfl⟩; exact hq (or5_last ⟨rankOf sn 0, r, k, hk, rfl⟩))]
            exact inv.memFrame q hq⟩
      · rw [if_neg h14, if_neg h32, if_neg h48] at hseg
        simp only [idleSeg, Option.some.injEq] at hseg; subst hseg
        refine ⟨fun _ _ => rfl, inv.memInSplits, inv.memInput,
          fun r' d h => inv.memPerNodeOff r' d (h.elim (fun ⟨_, h'⟩ => absurd h' h14) id),
          fun r' d h => inv.memInOff r' d (h.elim (fun ⟨_, h'⟩ => absurd h' h14) id),
          inv.memRecvSplits, inv.memRecvOffsets,
          fun d s0 h => inv.memOutSplits d s0 (h.elim (fun ⟨_, h', _⟩ => absurd h' h32) id),
          fun d s0 h => inv.memOutOff d s0 (h.elim (fun ⟨_, h', _⟩ => absurd h' h32) id),
          inv.memRelayData, inv.memRecvData,
          fun s0 d k hk h => inv.memOutputData s0 d k hk (by
            rcases h with ⟨h0, ⟨_, h', _⟩ | h2⟩ | h1
            · exact absurd h' h48
            · exact Or.inl ⟨h0, h2⟩
            · exact Or.inr h1),
          inv.memFrame⟩

private theorem mem_frame_preserve_push {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    (r : Fin 4) (pc : Nat) (hseg : (pushRepStep p r (pc / 27) ⟨pc % 27, Nat.mod_lt _ (by decide)⟩).seg.run s.mem = some mem)
    (hpc : pc < K * 27) (hem : g.pEmit r = pc) :
    (∀ r' idx, mem.cell (sigCellOf r' idx) = s.mem.cell (sigCellOf r' idx)) ∧
    (∀ s0 d, mem.cell (inSplitsCell s0 d) = .of .nat (p.count s0 d)) ∧
    (∀ s0 idx, mem.cell (inputCell s0 idx) = init.cell (inputCell s0 idx)) ∧
    (∀ r' d, 14 < g.mSeg r' → mem.cell (perNodeOffCell r' d) = .of .nat (p.perNodeOffset r' d)) ∧
    (∀ r' d, 14 < g.mSeg r' → mem.cell (inOffCell r' d) = .of .nat (p.sendOffset r' d)) ∧
    (∀ l d s0, g.deliv (.split l s0 d) = true → mem.cell (recvSplitsCell l d s0) = .of .nat (p.count s0 d)) ∧
    (∀ l d s0, g.deliv (.offset l s0 d) = true → mem.cell (recvOffsetsCell l d s0) = .of .nat (p.perNodeOffset s0 d)) ∧
    (∀ d s0, 32 < g.mSeg d → mem.cell (outSplitsCell d s0) = .of .nat (p.count s0 d)) ∧
    (∀ d s0, 32 < g.mSeg d → mem.cell (outOffCell d s0) = .of .nat (p.recvOffset d s0)) ∧
    (∀ l s0 d k, k < p.count s0 d * p.H → g.deliv (.data l s0 d) = true →
      mem.cell (p.relayDataCell l s0 d k) = init.cell (p.sendDataCell s0 d k)) ∧
    (∀ l s0 d k, k < p.count s0 d * p.H → g.deliv (.fwd l s0 d) = true →
      mem.cell (p.recvDataCell l s0 d k) = init.cell (p.sendDataCell s0 d k)) ∧
    (∀ s0 d k, k < p.count s0 d * p.H →
      ((localRankOf s0 = 0 ∧ (54 + intraShift wb) < g.mSeg d) ∨
       (localRankOf s0 = 1 ∧ ((d = r ∧ pc % 27 = 24) ∨ 24 < g.pSeg d))) →
      mem.cell (p.outputDataCell s0 d k) = init.cell (p.sendDataCell s0 d k)) ∧
    (∀ q, ¬ WrittenCell K p q → mem.cell q = init.cell q) := by
  rw [pushRepStep_seg_eq] at hseg
  by_cases h16 : pc % 27 = 24
  · simp only [h16, ↓reduceIte, show (24 : Nat) ≠ 2 by decide, show (24 : Nat) ≠ 3 by decide,
      show (24 : Nat) ≠ 7 by decide, show (24 : Nat) ≠ 8 by decide, localCopySeg, Option.some.injEq] at hseg
    subst hseg
    have hnf : ∀ q, q ∉ localCopyWrites p r 1 → (localCopyState (pc / 27) p r 1 s.mem).cell q = s.mem.cell q :=
      fun q hq => localCopyState_frame (pc / 27) p r 1 s.mem hq
    have hfwd1 : ∀ sn : Fin 2, g.deliv (.fwd (pc / 27) (rankOf sn 1) r) = true := by
      intro sn
      have hw : (pc / 27) * 27 + 14 + (1 : Fin 2).val < g.pEmit r := by womega wb
      have hrl := inv.ordPushFwdWait (pc / 27) r 1 hw
      dsimp only at hrl
      rcases fin2_cases (localRankOf r) with hlr | hlr
      · simp only [hlr, ↓reduceIte] at hrl
        have hq := (inv.ordFwdQuiet0 (pc / 27) (rankOf (nodeOf r) 1) sn (by womega wb)).1
        simpa [localRankOf_rankOf, nodeOf_rankOf, ← hlr, rankOf_node_local] using hq
      · simp only [hlr, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hrl
        have hq := (inv.ordFwdQuiet1 (pc / 27) (rankOf (nodeOf r) 1) sn (by womega wb)).1
        simpa [localRankOf_rankOf, nodeOf_rankOf, ← hlr, rankOf_node_local] using hq
    refine ⟨fun r' idx => hnf _ (by rintro ⟨sn, k, _, h⟩; unfold sigCellOf at h; split_ifs at h <;> simp [metaSigCell, relaySigCell, fwdSigCell, Params.outputDataCell, outputCell] at h),
      fun s0 d => by rw [hnf _ (by rintro ⟨sn, k, _, h⟩; simp [inSplitsCell, Params.outputDataCell, outputCell] at h)]; exact inv.memInSplits s0 d,
      fun s0 idx => by rw [hnf _ (by rintro ⟨sn, k, _, h⟩; simp [inputCell, Params.outputDataCell, outputCell] at h)]; exact inv.memInput s0 idx,
      fun r' d h => by rw [hnf _ (by rintro ⟨sn, k, _, h'⟩; simp [perNodeOffCell, Params.outputDataCell, outputCell] at h')]; exact inv.memPerNodeOff r' d h,
      fun r' d h => by rw [hnf _ (by rintro ⟨sn, k, _, h'⟩; simp [inOffCell, Params.outputDataCell, outputCell] at h')]; exact inv.memInOff r' d h,
      fun l d s0 hd => by rw [hnf _ (by rintro ⟨sn, k, _, h⟩; simp [recvSplitsCell, Params.outputDataCell, outputCell] at h)]; exact inv.memRecvSplits l d s0 hd,
      fun l d s0 hd => by rw [hnf _ (by rintro ⟨sn, k, _, h⟩; simp [recvOffsetsCell, Params.outputDataCell, outputCell] at h)]; exact inv.memRecvOffsets l d s0 hd,
      fun d s0 h => by rw [hnf _ (by rintro ⟨sn, k, _, h'⟩; simp [outSplitsCell, Params.outputDataCell, outputCell] at h')]; exact inv.memOutSplits d s0 h,
      fun d s0 h => by rw [hnf _ (by rintro ⟨sn, k, _, h'⟩; simp [outOffCell, Params.outputDataCell, outputCell] at h')]; exact inv.memOutOff d s0 h,
      fun l s0 d k hk hd => by rw [hnf _ (by rintro ⟨sn, k', _, h⟩; simp [Params.relayDataCell, relayCell, Params.outputDataCell, outputCell] at h)]; exact inv.memRelayData l s0 d k hk hd,
      fun l s0 d k hk hd => by rw [hnf _ (by rintro ⟨sn, k', _, h⟩; simp [Params.recvDataCell, recvCell, Params.outputDataCell, outputCell] at h)]; exact inv.memRecvData l s0 d k hk hd,
      fun s0 d k hk h => by
        by_cases hmem : p.outputDataCell s0 d k ∈ localCopyWrites p r 1
        · rcases hmem with ⟨sn, k', hk', heq⟩
          have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hk | succ _ => womega wb
          obtain ⟨rfl, rfl, rfl⟩ := p.outputDataCell_inj hH hk hk' heq
          rw [localCopyState_output (pc / 27) p d sn 1 s.mem hk]
          exact inv.memRecvData (pc / 27) (rankOf sn 1) d k hk (hfwd1 sn)
        · rw [hnf _ hmem]
          apply inv.memOutputData s0 d k hk
          rcases h with h0 | ⟨h1, ⟨rfl, _⟩ | h2⟩
          · exact Or.inl h0
          · exfalso; apply hmem
            refine ⟨nodeOf s0, k, ?_, ?_⟩
            · simpa [← h1, rankOf_node_local] using hk
            · simp [← h1, rankOf_node_local]
          · exact Or.inr ⟨h1, h2⟩,
      fun q hq => by
        rw [hnf _ (by rintro ⟨sn, k, hk, rfl⟩; exact hq (or5_last ⟨rankOf sn 1, r, k, hk, rfl⟩))]
        exact inv.memFrame q hq⟩
  · have hmemEq : mem = s.mem := by
      split_ifs at hseg <;> simp [readMetaForPushSeg, readOnlySeg, idleSeg] at hseg <;> exact hseg.symm
    subst hmemEq
    refine ⟨fun _ _ => rfl, inv.memInSplits, inv.memInput, inv.memPerNodeOff, inv.memInOff,
      inv.memRecvSplits, inv.memRecvOffsets, inv.memOutSplits, inv.memOutOff,
      inv.memRelayData, inv.memRecvData,
      fun s0 d k hk h => inv.memOutputData s0 d k hk (by
        rcases h with h0 | ⟨h1, ⟨_, h'⟩ | h2⟩
        · exact Or.inl h0
        · exact absurd h' h16
        · exact Or.inr ⟨h1, h2⟩),
      inv.memFrame⟩

private theorem fwdInv_step_segment {wb K reach p w L init g s u a pc seg mem} (hL : IsFwdLaunch wb false K .repaired reach p w L)
    (inv : FwdInvAt wb K reach p w L init g s)
    (atPC : s.pc a = some (.ready pc))
    (hcode : seg = (L.program a).segment pc)
    (hrun : seg.run s.mem = some mem)
    (hu : u = { s with
      mem := mem
      history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]
      pc := Function.update s.pc a ((L.program a).next pc s.mem).cursor }) :
    ∃ g', FwdInvAt wb K reach p w L init g' u := by
  subst hu
  cases hr : agentRole a with
  | none => rw [inv.pcNone a hr] at atPC; cases atPC
  | some pair =>
    rcases pair with ⟨isMeta, r⟩
    have ha := agentRole_eq_some_iff.mp hr
    cases isMeta with
    | true =>
      simp only [↓reduceIte] at ha; subst ha
      have hpcEq : pc = g.mEmit r ∧ g.mSeg r = g.mEmit r := by
        rcases inv.pcMeta r with ⟨h1, h2⟩ | ⟨_, _, h2⟩ | ⟨_, _, h2⟩
        · rw [h2] at atPC; cases atPC; exact ⟨rfl, h1⟩
        · rw [h2] at atPC; cases atPC
        · rw [h2] at atPC; cases atPC
      obtain ⟨rfl, hsegEq⟩ := hpcEq
      have htrEq : ({ s with
          mem := mem
          history := s.history ++ [.segment (metaCta r) (seg.reads s.mem) (seg.writes s.mem)]
          pc := Function.update s.pc (metaCta r) ((L.program (metaCta r)).next (g.mEmit r) s.mem).cursor } : Config Nat).trace = s.trace := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      let g' : Ghost := { g with
        mSeg := Function.update g.mSeg r (g.mSeg r + 1)
        mSegIdx := Function.update g.mSegIdx r (Function.update (g.mSegIdx r) (g.mSeg r) s.history.length) }
      refine ⟨g', ?_⟩
      by_cases hlt : g.mEmit r < K * metaSteps wb
      · have hplanAt : (planOfAt wb false K .repaired p (metaCta r))[g.mEmit r]? =
            some (metaRepStepAt wb p r (g.mEmit r / metaSteps wb) ⟨g.mEmit r % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩) := by
          simp only [planOfAt, agentRole_metaCta, metaPlanAt_getElem?, hlt, ↓reduceIte]
        have hsegDef : seg = (metaRepStepAt wb p r (g.mEmit r / metaSteps wb) ⟨g.mEmit r % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).seg := by
          simpa [hL.program_eq, hplanAt] using hcode
        subst hsegDef
        have hmemP := mem_frame_preserve_meta inv r (g.mEmit r) hrun hlt rfl
        refine ⟨?_, inv.pBounds, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
          ?_, ?_, ?_, ?_, ?_, inv.metaDelivEq, inv.pushDelivEq, inv.fwdDelivEq,
          inv.ordPeOpen, inv.ordPeClose,
          inv.ordGr1M, inv.ordGr1P, inv.ordGr2M, inv.ordGr2P, inv.ordGr3M, inv.ordGr3P,
          inv.ordMetaWait, inv.ordPushQuiet0, inv.ordPushQuiet1,
          inv.ordRelayWait, inv.ordFwdQuiet0, inv.ordFwdQuiet1, inv.ordFwdWait, inv.ordPushFwdWait, inv.ordPushMetaWait,
          inv.sigLockstep, ?_, hmemP.2.1, hmemP.2.2.1, ?_, ?_, hmemP.2.2.2.2.2.1,
          hmemP.2.2.2.2.2.2.1, ?_, ?_, hmemP.2.2.2.2.2.2.2.2.2.1,
          hmemP.2.2.2.2.2.2.2.2.2.2.1, ?_, hmemP.2.2.2.2.2.2.2.2.2.2.2.2⟩
        · intro r'; by_cases h : r' = r
          · subst h; simp only [g', Function.update_self]; have := inv.mBounds r'; womega wb
          · simp only [g', Function.update_of_ne h]; exact inv.mBounds r'
        · intro r'; by_cases h : r' = r
          · subst h; right; left
            refine ⟨hlt, by simp only [g', Function.update_self]; womega wb, ?_⟩
            simp [g', hL.program_eq, hplanAt, Next.cursor]
          · simp only [g', Function.update_of_ne h, Function.update_of_ne (fun heq => h (metaCta_inj heq))]
            exact inv.pcMeta r'
        · intro r'; simp only [g', Function.update_of_ne (Ne.symm (metaCta_ne_pushCta r r'))]; exact inv.pcPush r'
        · intro a' ha'; dsimp only; rw [Function.update_of_ne (show a' ≠ metaCta r by rintro rfl; simp at ha')]; exact inv.pcNone a' ha'
        · intro r' k hk
          by_cases hr' : r' = r
          · subst hr'
            simp only [g', Function.update_self] at hk ⊢
            by_cases hkEq : k = g.mSeg r'
            · subst hkEq; simp only [Function.update_self, List.length_append, List.length_singleton]
              refine ⟨by womega wb, _, _, hist_getElem?_append_self, Or.inl ⟨by womega wb, ?_, ?_⟩⟩
              · rw [hsegEq]; exact (metaRepStepAt_seg_reads_writes_const wb p r' _ _ s.mem mem).1
              · rw [hsegEq]; exact (metaRepStepAt_seg_reads_writes_const wb p r' _ _ s.mem mem).2
            · simp only [Function.update_of_ne hkEq, List.length_append, List.length_singleton]
              obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k (by womega wb)
              refine ⟨by womega wb, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
              rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
              · exact Or.inl ⟨hkLt, (metaRepStepAt_seg_reads_writes_const wb p r' _ _ s.mem mem).1,
                  (metaRepStepAt_seg_reads_writes_const wb p r' _ _ s.mem mem).2⟩
              · exact Or.inr hEnd
          · simp only [g', Function.update_of_ne hr', List.length_append, List.length_singleton] at hk ⊢
            obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k hk
            refine ⟨by womega wb, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
            rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
            · exact Or.inl ⟨hkLt, (metaRepStepAt_seg_reads_writes_const wb p r' _ _ s.mem mem).1,
                (metaRepStepAt_seg_reads_writes_const wb p r' _ _ s.mem mem).2⟩
            · exact Or.inr hEnd
        · intro r' k hk; obtain ⟨hidx, hat⟩ := inv.mEmitAt r' k hk
          exact ⟨by dsimp only [g']; simp; womega wb, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat]⟩
        · intro r' k hk; obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k hk
          refine ⟨by dsimp only [g']; simp; womega wb, R, W, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat], ?_⟩
          rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
          · exact Or.inl ⟨hkLt, (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem).1,
              (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem).2⟩
          · exact Or.inr hEnd
        · intro r' k hk; obtain ⟨hidx, hat⟩ := inv.pEmitAt r' k hk
          exact ⟨by dsimp only [g']; simp; womega wb, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat]⟩
        · intro tag hd; obtain ⟨h1, h2, h3, h4, h5⟩ := inv.delivAt tag hd
          exact ⟨h1, h2, by dsimp only [g']; simp; womega wb, h4, by dsimp only [g']; rw [hist_getElem?_append_left h3, h5]; rfl⟩
        · intro r'; by_cases hr' : r' = r
          · subst hr'; simp only [g', Function.update_self]; constructor
            · intro k hk; rw [Function.update_of_ne (by womega wb)]; exact (inv.mMono r').1 k hk
            · intro k hk
              by_cases hkn : k + 1 = g.mSeg r'
              · rw [hkn, Function.update_self]; exact (inv.mEmitAt r' k (by womega wb)).1
              · rw [Function.update_of_ne hkn]; exact (inv.mMono r').2 k (by womega wb)
          · simp only [g', Function.update_of_ne hr']; exact inv.mMono r'
        · exact inv.pMono
        · intro idx x hx
          by_cases hlen : idx < s.history.length
          · rw [hist_getElem?_append_left hlen] at hx
            rcases inv.histExhaust idx x hx with ⟨r', k, hk, rfl⟩ | h | h | h | h
            · left; refine ⟨r', k, ?_, ?_⟩
              · by_cases hr' : r' = r
                · subst hr'; simp only [g', Function.update_self]; womega wb
                · simp only [g', Function.update_of_ne hr']; exact hk
              · by_cases hr' : r' = r
                · subst hr'; simp only [g', Function.update_self, Function.update_of_ne (show k ≠ g.mSeg r' by womega wb)]
                · simp only [g', Function.update_of_ne hr']
            · exact Or.inr (Or.inl h)
            · exact Or.inr (Or.inr (Or.inl h))
            · exact Or.inr (Or.inr (Or.inr (Or.inl h)))
            · exact or5_last h
          · have heq : idx = s.history.length := by
              have := (List.getElem?_eq_some_iff.mp hx).1; simp at this; womega wb
            subst heq; left; refine ⟨r, g.mSeg r, by simp [g'], by simp [g']⟩
        · exact inv.pendingAll
        · exact inv.pendingOfTag
        · exact inv.pendingNodup
        · rw [htrEq]; exact inv.cntPeBar
        · intro n; rw [htrEq]; exact inv.cntIntraBar n
        · intro r'; rw [htrEq]; exact inv.cntGridBar r'
        · intro r'; rw [htrEq]; exact inv.cntPushDeliv r'
        · intro r'; rw [htrEq]; exact inv.cntFwdDeliv r'
        · intro r' idx; rw [hmemP.1]; exact inv.memSig r' idx
        · intro r' d h
          apply hmemP.2.2.2.1 r' d
          by_cases hr' : r' = r
          · subst hr'; simp only [g', Function.update_self] at h
            by_cases heq : g.mSeg r' = 14
            · left; exact ⟨rfl, by womega wb⟩
            · right; womega wb
          · simp only [g', Function.update_of_ne hr'] at h; exact Or.inr h
        · intro r' d h
          apply hmemP.2.2.2.2.1 r' d
          by_cases hr' : r' = r
          · subst hr'; simp only [g', Function.update_self] at h
            by_cases heq : g.mSeg r' = 14
            · left; exact ⟨rfl, by womega wb⟩
            · right; womega wb
          · simp only [g', Function.update_of_ne hr'] at h; exact Or.inr h
        · intro d s0 h
          apply hmemP.2.2.2.2.2.2.2.1 d s0
          by_cases hd : d = r
          · subst hd; simp only [g', Function.update_self] at h
            by_cases heq : g.mSeg d = 32
            · left; exact ⟨rfl, by womega wb, rfl⟩
            · right; womega wb
          · simp only [g', Function.update_of_ne hd] at h; exact Or.inr h
        · intro d s0 h
          apply hmemP.2.2.2.2.2.2.2.2.1 d s0
          by_cases hd : d = r
          · subst hd; simp only [g', Function.update_self] at h
            by_cases heq : g.mSeg d = 32
            · left; exact ⟨rfl, by womega wb, rfl⟩
            · right; womega wb
          · simp only [g', Function.update_of_ne hd] at h; exact Or.inr h
        · intro s0 d k hk h
          apply hmemP.2.2.2.2.2.2.2.2.2.2.2.1 s0 d k hk
          rcases h with ⟨h0, hm⟩ | h1
          · left; refine ⟨h0, ?_⟩
            by_cases hd : d = r
            · subst hd; simp only [g', Function.update_self] at hm
              by_cases heq : g.mSeg d = (54 + intraShift wb)
              · left; exact ⟨rfl, by womega wb, rfl⟩
              · right; womega wb
            · simp only [g', Function.update_of_ne hd] at hm; exact Or.inr hm
          · exact Or.inr h1
      · -- Final finish segment (`g.mEmit r = K * metaSteps wb`, `seg = idleSeg`)
        have heqK : g.mEmit r = K * metaSteps wb := by have := (inv.mBounds r).2.2; womega wb
        have hplanAt : (planOfAt wb false K .repaired p (metaCta r))[g.mEmit r]? = none := by
          simp [planOfAt, metaPlanAt_getElem?, heqK]
        have hsegDef : seg = idleSeg (metaCta r) := by simpa [hL.program_eq, hplanAt] using hcode
        subst hsegDef
        simp only [idleSeg, Option.some.injEq] at hrun; subst hrun
        refine ⟨?_, inv.pBounds, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
          ?_, ?_, ?_, ?_, ?_, inv.metaDelivEq, inv.pushDelivEq, inv.fwdDelivEq,
          inv.ordPeOpen, inv.ordPeClose,
          inv.ordGr1M, inv.ordGr1P, inv.ordGr2M, inv.ordGr2P, inv.ordGr3M, inv.ordGr3P,
          inv.ordMetaWait, inv.ordPushQuiet0, inv.ordPushQuiet1,
          inv.ordRelayWait, inv.ordFwdQuiet0, inv.ordFwdQuiet1, inv.ordFwdWait, inv.ordPushFwdWait, inv.ordPushMetaWait,
          inv.sigLockstep, inv.memSig, inv.memInSplits, inv.memInput, ?_, ?_,
          inv.memRecvSplits, inv.memRecvOffsets, ?_, ?_,
          inv.memRelayData, inv.memRecvData, ?_, inv.memFrame⟩
        · intro r'; by_cases h : r' = r
          · subst h; simp only [g', Function.update_self]; womega wb
          · simp only [g', Function.update_of_ne h]; exact inv.mBounds r'
        · intro r'; by_cases h : r' = r
          · subst h; right; right
            refine ⟨heqK, by simp only [g', Function.update_self]; womega wb, ?_⟩
            simp [g', hL.program_eq, hplanAt, Next.cursor]
          · simp only [g', Function.update_of_ne h, Function.update_of_ne (fun heq => h (metaCta_inj heq))]
            exact inv.pcMeta r'
        · intro r'; simp only [g', Function.update_of_ne (Ne.symm (metaCta_ne_pushCta r r'))]; exact inv.pcPush r'
        · intro a' ha'; dsimp only; rw [Function.update_of_ne (show a' ≠ metaCta r by rintro rfl; simp at ha')]; exact inv.pcNone a' ha'
        · intro r' k hk
          by_cases hr' : r' = r
          · subst hr'; simp only [g', Function.update_self] at hk ⊢
            by_cases hkEq : k = g.mSeg r'
            · subst hkEq; simp only [Function.update_self, List.length_append, List.length_singleton]
              exact ⟨by womega wb, ∅, ∅, hist_getElem?_append_self, Or.inr ⟨by womega wb, rfl, rfl⟩⟩
            · simp only [Function.update_of_ne hkEq, List.length_append, List.length_singleton]
              obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k (by womega wb)
              exact ⟨by womega wb, R, W, by rw [hist_getElem?_append_left hidx, hat], hRW⟩
          · simp only [g', Function.update_of_ne hr', List.length_append, List.length_singleton] at hk ⊢
            obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k hk
            exact ⟨by womega wb, R, W, by rw [hist_getElem?_append_left hidx, hat], hRW⟩
        · intro r' k hk; obtain ⟨hidx, hat⟩ := inv.mEmitAt r' k hk
          exact ⟨by dsimp only [g']; simp; womega wb, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat]⟩
        · intro r' k hk; obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k hk
          exact ⟨by dsimp only [g']; simp; womega wb, R, W, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat], hRW⟩
        · intro r' k hk; obtain ⟨hidx, hat⟩ := inv.pEmitAt r' k hk
          exact ⟨by dsimp only [g']; simp; womega wb, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat]⟩
        · intro tag hd; obtain ⟨h1, h2, h3, h4, h5⟩ := inv.delivAt tag hd
          exact ⟨h1, h2, by dsimp only [g']; simp; womega wb, h4, by dsimp only [g']; rw [hist_getElem?_append_left h3, h5]; rfl⟩
        · intro r'; by_cases hr' : r' = r
          · subst hr'; simp only [g', Function.update_self]; constructor
            · intro k hk; rw [Function.update_of_ne (by womega wb)]; exact (inv.mMono r').1 k hk
            · intro k hk
              by_cases hkn : k + 1 = g.mSeg r'
              · rw [hkn, Function.update_self]; exact (inv.mEmitAt r' k (by womega wb)).1
              · rw [Function.update_of_ne hkn]; exact (inv.mMono r').2 k (by womega wb)
          · simp only [g', Function.update_of_ne hr']; exact inv.mMono r'
        · exact inv.pMono
        · intro idx x hx
          by_cases hlen : idx < s.history.length
          · rw [hist_getElem?_append_left hlen] at hx
            rcases inv.histExhaust idx x hx with ⟨r', k, hk, rfl⟩ | h | h | h | h
            · left; refine ⟨r', k, ?_, ?_⟩
              · by_cases hr' : r' = r
                · subst hr'; simp only [g', Function.update_self]; womega wb
                · simp only [g', Function.update_of_ne hr']; exact hk
              · by_cases hr' : r' = r
                · subst hr'; simp only [g', Function.update_self, Function.update_of_ne (show k ≠ g.mSeg r' by womega wb)]
                · simp only [g', Function.update_of_ne hr']
            · exact Or.inr (Or.inl h)
            · exact Or.inr (Or.inr (Or.inl h))
            · exact Or.inr (Or.inr (Or.inr (Or.inl h)))
            · exact or5_last h
          · have heq : idx = s.history.length := by
              have := (List.getElem?_eq_some_iff.mp hx).1; simp at this; womega wb
            subst heq; left; refine ⟨r, g.mSeg r, by simp [g'], by simp [g']⟩
        · exact inv.pendingAll
        · exact inv.pendingOfTag
        · exact inv.pendingNodup
        · rw [htrEq]; exact inv.cntPeBar
        · intro n; rw [htrEq]; exact inv.cntIntraBar n
        · intro r'; rw [htrEq]; exact inv.cntGridBar r'
        · intro r'; rw [htrEq]; exact inv.cntPushDeliv r'
        · intro r'; rw [htrEq]; exact inv.cntFwdDeliv r'
        · intro r' d h
          by_cases hr' : r' = r
          · subst hr'; simp only [g', Function.update_self] at h
            have hKpos : 0 < K := by cases K with | zero => womega wb | succ _ => womega wb
            exact inv.memPerNodeOff r' d (by womega wb)
          · simp only [g', Function.update_of_ne hr'] at h; exact inv.memPerNodeOff r' d h
        · intro r' d h
          by_cases hr' : r' = r
          · subst hr'; simp only [g', Function.update_self] at h
            have hKpos : 0 < K := by cases K with | zero => womega wb | succ _ => womega wb
            exact inv.memInOff r' d (by womega wb)
          · simp only [g', Function.update_of_ne hr'] at h; exact inv.memInOff r' d h
        · intro d s0 h
          by_cases hd : d = r
          · subst hd; simp only [g', Function.update_self] at h
            have hKpos : 0 < K := by cases K with | zero => womega wb | succ _ => womega wb
            exact inv.memOutSplits d s0 (by womega wb)
          · simp only [g', Function.update_of_ne hd] at h; exact inv.memOutSplits d s0 h
        · intro d s0 h
          by_cases hd : d = r
          · subst hd; simp only [g', Function.update_self] at h
            have hKpos : 0 < K := by cases K with | zero => womega wb | succ _ => womega wb
            exact inv.memOutOff d s0 (by womega wb)
          · simp only [g', Function.update_of_ne hd] at h; exact inv.memOutOff d s0 h
        · intro s0 d k hk h
          apply inv.memOutputData s0 d k hk
          rcases h with ⟨h0, hm⟩ | h1
          · left; refine ⟨h0, ?_⟩
            by_cases hd : d = r
            · subst hd; simp only [g', Function.update_self] at hm
              have hKpos : 0 < K := by cases K with | zero => womega wb | succ _ => womega wb
              womega wb
            · simp only [g', Function.update_of_ne hd] at hm; exact hm
          · exact Or.inr h1
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
      have hpcEq : pc = g.pEmit r ∧ g.pSeg r = g.pEmit r := by
        rcases inv.pcPush r with ⟨h1, h2⟩ | ⟨_, _, h2⟩ | ⟨_, _, h2⟩
        · rw [h2] at atPC; cases atPC; exact ⟨rfl, h1⟩
        · rw [h2] at atPC; cases atPC
        · rw [h2] at atPC; cases atPC
      obtain ⟨rfl, hsegEq⟩ := hpcEq
      have htrEq : ({ s with
          mem := mem
          history := s.history ++ [.segment (pushCta r) (seg.reads s.mem) (seg.writes s.mem)]
          pc := Function.update s.pc (pushCta r) ((L.program (pushCta r)).next (g.pEmit r) s.mem).cursor } : Config Nat).trace = s.trace := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      let g' : Ghost := { g with
        pSeg := Function.update g.pSeg r (g.pSeg r + 1)
        pSegIdx := Function.update g.pSegIdx r (Function.update (g.pSegIdx r) (g.pSeg r) s.history.length) }
      refine ⟨g', ?_⟩
      by_cases hlt : g.pEmit r < K * 27
      · have hplanAt : (planOfAt wb false K .repaired p (pushCta r))[g.pEmit r]? =
            some (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩) := by
          simp only [planOfAt, agentRole_pushCta, pushPlan_getElem?, hlt, ↓reduceIte, pushFlagStep_repaired]
        have hsegDef : seg = (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).seg := by
          simpa [hL.program_eq, hplanAt] using hcode
        subst hsegDef
        have hmemP := mem_frame_preserve_push inv r (g.pEmit r) hrun hlt rfl
        refine ⟨inv.mBounds, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, inv.mMono, ?_, ?_,
          inv.pendingAll, inv.pendingOfTag, inv.pendingNodup,
          ?_, ?_, ?_, ?_, ?_, inv.metaDelivEq, inv.pushDelivEq, inv.fwdDelivEq,
          inv.ordPeOpen, inv.ordPeClose,
          inv.ordGr1M, inv.ordGr1P, inv.ordGr2M, inv.ordGr2P, inv.ordGr3M, inv.ordGr3P,
          inv.ordMetaWait, inv.ordPushQuiet0, inv.ordPushQuiet1,
          inv.ordRelayWait, inv.ordFwdQuiet0, inv.ordFwdQuiet1, inv.ordFwdWait, inv.ordPushFwdWait, inv.ordPushMetaWait,
          inv.sigLockstep, ?_, hmemP.2.1, hmemP.2.2.1, hmemP.2.2.2.1, hmemP.2.2.2.2.1,
          hmemP.2.2.2.2.2.1, hmemP.2.2.2.2.2.2.1, hmemP.2.2.2.2.2.2.2.1,
          hmemP.2.2.2.2.2.2.2.2.1, hmemP.2.2.2.2.2.2.2.2.2.1, hmemP.2.2.2.2.2.2.2.2.2.2.1,
          ?_, hmemP.2.2.2.2.2.2.2.2.2.2.2.2⟩
        · intro r'; by_cases h : r' = r
          · subst h; simp only [g', Function.update_self]; have := inv.pBounds r'; womega wb
          · simp only [g', Function.update_of_ne h]; exact inv.pBounds r'
        · intro r'; simp only [g', Function.update_of_ne (metaCta_ne_pushCta r' r)]; exact inv.pcMeta r'
        · intro r'; by_cases h : r' = r
          · subst h; right; left
            refine ⟨hlt, by simp only [g', Function.update_self]; womega wb, ?_⟩
            simp [g', hL.program_eq, hplanAt, Next.cursor]
          · simp only [g', Function.update_of_ne h, Function.update_of_ne (fun heq => h (pushCta_inj heq))]
            exact inv.pcPush r'
        · intro a' ha'; dsimp only; rw [Function.update_of_ne (show a' ≠ pushCta r by rintro rfl; simp at ha')]; exact inv.pcNone a' ha'
        · intro r' k hk; obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k hk
          refine ⟨by dsimp only [g']; simp; womega wb, R, W, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat], ?_⟩
          rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
          · exact Or.inl ⟨hkLt, (metaRepStepAt_seg_reads_writes_const wb p r' _ _ s.mem mem).1,
              (metaRepStepAt_seg_reads_writes_const wb p r' _ _ s.mem mem).2⟩
          · exact Or.inr hEnd
        · intro r' k hk; obtain ⟨hidx, hat⟩ := inv.mEmitAt r' k hk
          exact ⟨by dsimp only [g']; simp; womega wb, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat]⟩
        · intro r' k hk
          by_cases hr' : r' = r
          · subst hr'; simp only [g', Function.update_self] at hk ⊢
            by_cases hkEq : k = g.pSeg r'
            · subst hkEq; simp only [Function.update_self, List.length_append, List.length_singleton]
              refine ⟨by womega wb, _, _, hist_getElem?_append_self, Or.inl ⟨by womega wb, ?_, ?_⟩⟩
              · rw [hsegEq]; exact (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem).1
              · rw [hsegEq]; exact (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem).2
            · simp only [Function.update_of_ne hkEq, List.length_append, List.length_singleton]
              obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k (by womega wb)
              refine ⟨by womega wb, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
              rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
              · exact Or.inl ⟨hkLt, (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem).1,
                  (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem).2⟩
              · exact Or.inr hEnd
          · simp only [g', Function.update_of_ne hr', List.length_append, List.length_singleton] at hk ⊢
            obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k hk
            refine ⟨by womega wb, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
            rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
            · exact Or.inl ⟨hkLt, (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem).1,
                (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem).2⟩
            · exact Or.inr hEnd
        · intro r' k hk; obtain ⟨hidx, hat⟩ := inv.pEmitAt r' k hk
          exact ⟨by dsimp only [g']; simp; womega wb, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat]⟩
        · intro tag hd; obtain ⟨h1, h2, h3, h4, h5⟩ := inv.delivAt tag hd
          exact ⟨h1, h2, by dsimp only [g']; simp; womega wb, h4, by dsimp only [g']; rw [hist_getElem?_append_left h3, h5]; rfl⟩
        · intro r'; by_cases hr' : r' = r
          · subst hr'; simp only [g', Function.update_self]; constructor
            · intro k hk; rw [Function.update_of_ne (by womega wb)]; exact (inv.pMono r').1 k hk
            · intro k hk
              by_cases hkn : k + 1 = g.pSeg r'
              · rw [hkn, Function.update_self]; exact (inv.pEmitAt r' k (by womega wb)).1
              · rw [Function.update_of_ne hkn]; exact (inv.pMono r').2 k (by womega wb)
          · simp only [g', Function.update_of_ne hr']; exact inv.pMono r'
        · intro idx x hx
          by_cases hlen : idx < s.history.length
          · rw [hist_getElem?_append_left hlen] at hx
            rcases inv.histExhaust idx x hx with h | h | ⟨r', k, hk, rfl⟩ | h | h
            · exact Or.inl h
            · exact Or.inr (Or.inl h)
            · right; right; left; refine ⟨r', k, ?_, ?_⟩
              · by_cases hr' : r' = r
                · subst hr'; simp only [g', Function.update_self]; womega wb
                · simp only [g', Function.update_of_ne hr']; exact hk
              · by_cases hr' : r' = r
                · subst hr'; simp only [g', Function.update_self, Function.update_of_ne (show k ≠ g.pSeg r' by womega wb)]
                · simp only [g', Function.update_of_ne hr']
            · exact Or.inr (Or.inr (Or.inr (Or.inl h)))
            · exact or5_last h
          · have heq : idx = s.history.length := by
              have := (List.getElem?_eq_some_iff.mp hx).1; simp at this; womega wb
            subst heq; right; right; left; refine ⟨r, g.pSeg r, by simp [g'], by simp [g']⟩
        · rw [htrEq]; exact inv.cntPeBar
        · intro n; rw [htrEq]; exact inv.cntIntraBar n
        · intro r'; rw [htrEq]; exact inv.cntGridBar r'
        · intro r'; rw [htrEq]; exact inv.cntPushDeliv r'
        · intro r'; rw [htrEq]; exact inv.cntFwdDeliv r'
        · intro r' idx; rw [hmemP.1]; exact inv.memSig r' idx
        · intro s0 d k hk h
          apply hmemP.2.2.2.2.2.2.2.2.2.2.2.1 s0 d k hk
          rcases h with h0 | ⟨h1, hp⟩
          · exact Or.inl h0
          · right; refine ⟨h1, ?_⟩
            by_cases hd : d = r
            · subst hd; simp only [g', Function.update_self] at hp
              by_cases heq : g.pSeg d = 24
              · left; exact ⟨rfl, by womega wb⟩
              · right; womega wb
            · simp only [g', Function.update_of_ne hd] at hp; exact Or.inr hp
      · -- Final finish segment on `pushCta r` (`g.pEmit r = K * 27`)
        have heqK : g.pEmit r = K * 27 := by have := (inv.pBounds r).2.2; womega wb
        have hplanAt : (planOfAt wb false K .repaired p (pushCta r))[g.pEmit r]? = none := by
          simp [planOfAt, pushPlan_getElem?, heqK]
        have hsegDef : seg = idleSeg (pushCta r) := by simpa [hL.program_eq, hplanAt] using hcode
        subst hsegDef
        simp only [idleSeg, Option.some.injEq] at hrun; subst hrun
        refine ⟨inv.mBounds, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, inv.mMono, ?_, ?_,
          inv.pendingAll, inv.pendingOfTag, inv.pendingNodup,
          ?_, ?_, ?_, ?_, ?_, inv.metaDelivEq, inv.pushDelivEq, inv.fwdDelivEq,
          inv.ordPeOpen, inv.ordPeClose,
          inv.ordGr1M, inv.ordGr1P, inv.ordGr2M, inv.ordGr2P, inv.ordGr3M, inv.ordGr3P,
          inv.ordMetaWait, inv.ordPushQuiet0, inv.ordPushQuiet1,
          inv.ordRelayWait, inv.ordFwdQuiet0, inv.ordFwdQuiet1, inv.ordFwdWait, inv.ordPushFwdWait, inv.ordPushMetaWait,
          inv.sigLockstep, inv.memSig, inv.memInSplits, inv.memInput, inv.memPerNodeOff, inv.memInOff,
          inv.memRecvSplits, inv.memRecvOffsets, inv.memOutSplits, inv.memOutOff,
          inv.memRelayData, inv.memRecvData, ?_, inv.memFrame⟩
        · intro r'; by_cases h : r' = r
          · subst h; simp only [g', Function.update_self]; womega wb
          · simp only [g', Function.update_of_ne h]; exact inv.pBounds r'
        · intro r'; simp only [g', Function.update_of_ne (metaCta_ne_pushCta r' r)]; exact inv.pcMeta r'
        · intro r'; by_cases h : r' = r
          · subst h; right; right
            refine ⟨heqK, by simp only [g', Function.update_self]; womega wb, ?_⟩
            simp [g', hL.program_eq, hplanAt, Next.cursor]
          · simp only [g', Function.update_of_ne h, Function.update_of_ne (fun heq => h (pushCta_inj heq))]
            exact inv.pcPush r'
        · intro a' ha'; dsimp only; rw [Function.update_of_ne (show a' ≠ pushCta r by rintro rfl; simp at ha')]; exact inv.pcNone a' ha'
        · intro r' k hk; obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k hk
          exact ⟨by dsimp only [g']; simp; womega wb, R, W, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat], hRW⟩
        · intro r' k hk; obtain ⟨hidx, hat⟩ := inv.mEmitAt r' k hk
          exact ⟨by dsimp only [g']; simp; womega wb, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat]⟩
        · intro r' k hk
          by_cases hr' : r' = r
          · subst hr'; simp only [g', Function.update_self] at hk ⊢
            by_cases hkEq : k = g.pSeg r'
            · subst hkEq; simp only [Function.update_self, List.length_append, List.length_singleton]
              exact ⟨by womega wb, ∅, ∅, hist_getElem?_append_self, Or.inr ⟨by womega wb, rfl, rfl⟩⟩
            · simp only [Function.update_of_ne hkEq, List.length_append, List.length_singleton]
              obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k (by womega wb)
              exact ⟨by womega wb, R, W, by rw [hist_getElem?_append_left hidx, hat], hRW⟩
          · simp only [g', Function.update_of_ne hr', List.length_append, List.length_singleton] at hk ⊢
            obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k hk
            exact ⟨by womega wb, R, W, by rw [hist_getElem?_append_left hidx, hat], hRW⟩
        · intro r' k hk; obtain ⟨hidx, hat⟩ := inv.pEmitAt r' k hk
          exact ⟨by dsimp only [g']; simp; womega wb, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat]⟩
        · intro tag hd; obtain ⟨h1, h2, h3, h4, h5⟩ := inv.delivAt tag hd
          exact ⟨h1, h2, by dsimp only [g']; simp; womega wb, h4, by dsimp only [g']; rw [hist_getElem?_append_left h3, h5]; rfl⟩
        · intro r'; by_cases hr' : r' = r
          · subst hr'; simp only [g', Function.update_self]; constructor
            · intro k hk; rw [Function.update_of_ne (by womega wb)]; exact (inv.pMono r').1 k hk
            · intro k hk
              by_cases hkn : k + 1 = g.pSeg r'
              · rw [hkn, Function.update_self]; exact (inv.pEmitAt r' k (by womega wb)).1
              · rw [Function.update_of_ne hkn]; exact (inv.pMono r').2 k (by womega wb)
          · simp only [g', Function.update_of_ne hr']; exact inv.pMono r'
        · intro idx x hx
          by_cases hlen : idx < s.history.length
          · rw [hist_getElem?_append_left hlen] at hx
            rcases inv.histExhaust idx x hx with h | h | ⟨r', k, hk, rfl⟩ | h | h
            · exact Or.inl h
            · exact Or.inr (Or.inl h)
            · right; right; left; refine ⟨r', k, ?_, ?_⟩
              · by_cases hr' : r' = r
                · subst hr'; simp only [g', Function.update_self]; womega wb
                · simp only [g', Function.update_of_ne hr']; exact hk
              · by_cases hr' : r' = r
                · subst hr'; simp only [g', Function.update_self, Function.update_of_ne (show k ≠ g.pSeg r' by womega wb)]
                · simp only [g', Function.update_of_ne hr']
            · exact Or.inr (Or.inr (Or.inr (Or.inl h)))
            · exact or5_last h
          · have heq : idx = s.history.length := by
              have := (List.getElem?_eq_some_iff.mp hx).1; simp at this; womega wb
            subst heq; right; right; left; refine ⟨r, g.pSeg r, by simp [g'], by simp [g']⟩
        · rw [htrEq]; exact inv.cntPeBar
        · intro n; rw [htrEq]; exact inv.cntIntraBar n
        · intro r'; rw [htrEq]; exact inv.cntGridBar r'
        · intro r'; rw [htrEq]; exact inv.cntPushDeliv r'
        · intro r'; rw [htrEq]; exact inv.cntFwdDeliv r'
        · intro s0 d k hk h
          apply inv.memOutputData s0 d k hk
          rcases h with h0 | ⟨h1, hp⟩
          · exact Or.inl h0
          · right; refine ⟨h1, ?_⟩
            by_cases hd : d = r
            · subst hd; simp only [g', Function.update_self] at hp
              have hKpos : 0 < K := by cases K with | zero => womega wb | succ _ => womega wb
              womega wb
            · simp only [g', Function.update_of_ne hd] at hp; exact hp

private def metaGhostNext (g : Ghost) (r : Fin 4) (histLen : Nat) : Ghost :=
  { g with
    mEmit := Function.update g.mEmit r (g.mEmit r + 1)
    mEmitIdx := Function.update g.mEmitIdx r (Function.update (g.mEmitIdx r) (g.mEmit r) histLen) }

private theorem mEmit_lt_metaGhostNext {g : Ghost} {r r' : Fin 4} {n k : Nat} (h : k < g.mEmit r') :
    k < (metaGhostNext g r n).mEmit r' := by
  by_cases hr : r' = r
  · subst hr; simp only [metaGhostNext, Function.update_self]; omega
  · simp only [metaGhostNext, Function.update_of_ne hr]; exact h

private def pushGhostNext (g : Ghost) (r : Fin 4) (histLen : Nat) : Ghost :=
  { g with
    pEmit := Function.update g.pEmit r (g.pEmit r + 1)
    pEmitIdx := Function.update g.pEmitIdx r (Function.update (g.pEmitIdx r) (g.pEmit r) histLen) }

private theorem meta_fire_cnts {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s) (r : Fin 4) :
    let l := g.mEmit r / metaSteps wb
    let sm : Fin (metaSteps wb) := ⟨g.mEmit r % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩
    let g' := metaGhostNext g r s.history.length
    Counter.value L.initialCount
      (s.trace ++ [(metaCta r, (metaRepStepAt wb p r l sm).emit.event)]) peBar = peBarCountAt wb g' ∧
    (∀ n : Fin 2, Counter.value L.initialCount
      (s.trace ++ [(metaCta r, (metaRepStepAt wb p r l sm).emit.event)]) (intraBar n) = intraBarCountAt wb g' n) ∧
    (∀ r' : Fin 4, Counter.value L.initialCount
      (s.trace ++ [(metaCta r, (metaRepStepAt wb p r l sm).emit.event)]) (gridBar r') = gridBarCountAt wb g' r') ∧
    (∀ r' : Fin 4, Counter.value L.initialCount
      (s.trace ++ [(metaCta r, (metaRepStepAt wb p r l sm).emit.event)]) (.delivered (pushCta r')) = g'.pushDelivCnt r') ∧
    (∀ r' : Fin 4, Counter.value L.initialCount
      (s.trace ++ [(metaCta r, (metaRepStepAt wb p r l sm).emit.event)]) (.delivered (metaCta r')) = g'.fwdDelivCnt r') := by
  dsimp only
  set em := g.mEmit r
  set l := em / metaSteps wb
  set sm : Fin (metaSteps wb) := ⟨em % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩
  set g' := metaGhostNext g r s.history.length
  have hpeUpd : peBarCountAt wb g' = peBarCountAt wb g + (if sm.val = 12 ∨ sm.val = (57 + intraShift wb) then 1 else 0) := by
    unfold peBarCountAt
    have hstep : ∀ q : Fin 4, metaPeArrAt wb true (g'.mEmit q) =
        metaPeArrAt wb true (g.mEmit q) + (if q = r ∧ (sm.val = 12 ∨ sm.val = (57 + intraShift wb)) then 1 else 0) := by
      intro q; by_cases h : q = r
      · subst h; simp only [g', metaGhostNext, Function.update_self, true_and]; exact metaPeArrAt_succ_true wb em
      · simp only [g', metaGhostNext, Function.update_of_ne h, h, false_and, ↓reduceIte, Nat.add_zero]
    rw [hstep 0, hstep 1, hstep 2, hstep 3]; fin_cases r <;> simp <;> womega wb
  have hintraUpd : ∀ n : Fin 2, intraBarCountAt wb g' n = intraBarCountAt wb g n +
      (if n = nodeOf r ∧ wb = true ∧ sm.val = 42 then 1 else 0) := by
    intro n; unfold intraBarCountAt
    have hstep : ∀ q : Fin 4, metaIntraArrAt wb (g'.mEmit q) =
        metaIntraArrAt wb (g.mEmit q) + (if q = r ∧ wb = true ∧ sm.val = 42 then 1 else 0) := by
      intro q; by_cases h : q = r
      · subst h; simp only [g', metaGhostNext, Function.update_self, true_and]; exact metaIntraArrAt_succ wb em
      · simp only [g', metaGhostNext, Function.update_of_ne h, h, false_and, ↓reduceIte, Nat.add_zero]
    rw [hstep (rankOf n 0), hstep (rankOf n 1)]
    fin_cases n <;> fin_cases r <;> simp [rankOf, nodeOf] <;> womega wb
  have hgrUpd : ∀ r', gridBarCountAt wb g' r' = gridBarCountAt wb g r' +
      (if r' = r ∧ (sm.val = 14 ∨ sm.val = (42 + intraShift wb) ∨ sm.val = (55 + intraShift wb)) then 1 else 0) := by
    intro r'; unfold gridBarCountAt
    by_cases hr' : r' = r
    · subst hr'; simp only [g', metaGhostNext, Function.update_self, true_and]
      change metaGridArrAt wb (em + 1) + pushGridArrCore (g.pEmit r') = metaGridArrAt wb em + pushGridArrCore (g.pEmit r') + _
      rw [metaGridArrAt_succ wb em]; dsimp only [sm]; womega wb
    · simp only [g', metaGhostNext, Function.update_of_ne hr', hr', false_and, ↓reduceIte, Nat.add_zero]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rw [counter_value_append_one, inv.cntPeBar, hpeUpd]
    cases hb : (metaRepStepAt wb p r l sm).emit.event.bump? with
    | none =>
      have hne : ¬ (sm.val = 12 ∨ sm.val = (57 + intraShift wb)) := by
        rintro (h12 | h51)
        · cases wb <;>
          · have hsEq : sm = ⟨12, by decide⟩ := Fin.ext h12
            rw [hsEq] at hb; simp [metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
        · cases wb
          · have hsEq : sm = ⟨57, by decide⟩ := Fin.ext h51
            rw [hsEq] at hb; simp [metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
          · have hsEq : sm = ⟨59, by decide⟩ := Fin.ext h51
            rw [hsEq] at hb; simp [metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
      simp [hne]
    | some b =>
      by_cases hbc : b.counter = peBar
      · have hbar := metaStepAt_bar_bump wb false .repaired p r l sm (c := peBar) (by simp [peBar, Counter.IsBarrier]) hb hbc
        rcases hbar with ⟨_, rfl, ⟨_, h12⟩ | h51⟩ | ⟨_, hne, _⟩ | ⟨hne, _⟩
        · simp [SignalOp.apply, h12]
        · simp [SignalOp.apply, h51]
        · exact absurd hne (peBar_ne_intraBar _)
        · exact absurd hne (peBar_ne_gridBar _)
      · have hne : ¬ (sm.val = 12 ∨ sm.val = (57 + intraShift wb)) := by
          rintro (h12 | h51)
          · cases wb <;>
            · have hsEq : sm = ⟨12, by decide⟩ := Fin.ext h12
              rw [hsEq] at hb; simp [metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
              subst hb; exact hbc rfl
          · cases wb
            · have hsEq : sm = ⟨57, by decide⟩ := Fin.ext h51
              rw [hsEq] at hb; simp [metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
              subst hb; exact hbc rfl
            · have hsEq : sm = ⟨59, by decide⟩ := Fin.ext h51
              rw [hsEq] at hb; simp [metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
              subst hb; exact hbc rfl
        simp [hbc, hne]
  · intro n; rw [counter_value_append_one, inv.cntIntraBar n, hintraUpd n]
    cases hb : (metaRepStepAt wb p r l sm).emit.event.bump? with
    | none =>
      have hne : ¬ (n = nodeOf r ∧ wb = true ∧ sm.val = 42) := by
        rintro ⟨_, rfl, h42⟩
        have hsEq : sm = ⟨42, by decide⟩ := Fin.ext h42
        rw [hsEq] at hb; simp [metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
      simp [hne]
    | some b =>
      by_cases hbc : b.counter = intraBar n
      · have hbar := metaStepAt_bar_bump wb false .repaired p r l sm (c := intraBar n) (by simp [intraBar, Counter.IsBarrier]) hb hbc
        rcases hbar with ⟨hne, _⟩ | ⟨hwt, hnEq, rfl, h42⟩ | ⟨hne, _⟩
        · exact absurd hne (peBar_ne_intraBar n).symm
        · have hn : n = nodeOf r := intraBar_inj hnEq
          simp [SignalOp.apply, hn, hwt, h42]
        · exact absurd hne (intraBar_ne_gridBar n r)
      · have hne : ¬ (n = nodeOf r ∧ wb = true ∧ sm.val = 42) := by
          rintro ⟨rfl, rfl, h42⟩
          have hsEq : sm = ⟨42, by decide⟩ := Fin.ext h42
          rw [hsEq] at hb; simp [metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
          subst hb; exact hbc rfl
        simp [hbc, hne]
  · intro r'; rw [counter_value_append_one, inv.cntGridBar r', hgrUpd r']
    cases hb : (metaRepStepAt wb p r l sm).emit.event.bump? with
    | none =>
      have hne : ¬ (r' = r ∧ (sm.val = 14 ∨ sm.val = (42 + intraShift wb) ∨ sm.val = (55 + intraShift wb))) := by
        rintro ⟨_, h14 | h44 | h49⟩
        · cases wb <;>
          · have hsEq : sm = ⟨14, by decide⟩ := Fin.ext h14
            rw [hsEq] at hb; simp [metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
        · cases wb
          · have hsEq : sm = ⟨42, by decide⟩ := Fin.ext h44
            rw [hsEq] at hb; simp [metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
          · have hsEq : sm = ⟨44, by decide⟩ := Fin.ext h44
            rw [hsEq] at hb; simp [metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
        · cases wb
          · have hsEq : sm = ⟨55, by decide⟩ := Fin.ext h49
            rw [hsEq] at hb; simp [metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
          · have hsEq : sm = ⟨57, by decide⟩ := Fin.ext h49
            rw [hsEq] at hb; simp [metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
      simp only [hne, ↓reduceIte, Nat.add_zero]
    | some b =>
      by_cases hbc : b.counter = gridBar r'
      · have hbar := metaStepAt_bar_bump wb false .repaired p r l sm (c := gridBar r') (by simp [gridBar, Counter.IsBarrier]) hb hbc
        rcases hbar with ⟨hne, _⟩ | ⟨_, hne, _⟩ | ⟨hrEq, rfl, h14 | h44 | h49⟩
        · exact absurd hne (peBar_ne_gridBar r').symm
        · exact absurd hne (intraBar_ne_gridBar (nodeOf r) r').symm
        · simp [SignalOp.apply, gridBar_inj hrEq, h14]
        · simp [SignalOp.apply, gridBar_inj hrEq, h44]
        · simp [SignalOp.apply, gridBar_inj hrEq, h49]
      · have hne : ¬ (r' = r ∧ (sm.val = 14 ∨ sm.val = (42 + intraShift wb) ∨ sm.val = (55 + intraShift wb))) := by
          rintro ⟨rfl, h14 | h44 | h49⟩
          · cases wb <;>
            · have hsEq : sm = ⟨14, by decide⟩ := Fin.ext h14
              rw [hsEq] at hb; simp [metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
              subst hb; exact hbc rfl
          · cases wb
            · have hsEq : sm = ⟨42, by decide⟩ := Fin.ext h44
              rw [hsEq] at hb; simp [metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
              subst hb; exact hbc rfl
            · have hsEq : sm = ⟨44, by decide⟩ := Fin.ext h44
              rw [hsEq] at hb; simp [metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
              subst hb; exact hbc rfl
          · cases wb
            · have hsEq : sm = ⟨55, by decide⟩ := Fin.ext h49
              rw [hsEq] at hb; simp [metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
              subst hb; exact hbc rfl
            · have hsEq : sm = ⟨57, by decide⟩ := Fin.ext h49
              rw [hsEq] at hb; simp [metaRepStepAt, metaStepAt, metaEmbed, metaFlagStep, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
              subst hb; exact hbc rfl
        simp only [hbc, ↓reduceIte, hne, Nat.add_zero]
  · intro r'; rw [counter_value_append_one, inv.cntPushDeliv r']
    unfold metaRepStepAt metaStepAt metaFlagStep; simp only [Bool.false_eq_true, ↓reduceIte]
    generalize metaStepKind (metaEmbed wb sm) = kind
    cases kind <;> dsimp only <;> (try split_ifs) <;> simp [mkStep, Event.bump?, peBar, intraBar, gridBar, FwdFlags.repaired, g', metaGhostNext]
  · intro r'; rw [counter_value_append_one, inv.cntFwdDeliv r']
    unfold metaRepStepAt metaStepAt metaFlagStep; simp only [Bool.false_eq_true, ↓reduceIte]
    generalize metaStepKind (metaEmbed wb sm) = kind
    cases kind <;> dsimp only <;> (try split_ifs) <;> simp [mkStep, Event.bump?, peBar, intraBar, gridBar, FwdFlags.repaired, g', metaGhostNext]

private theorem push_fire_cnts {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s) (r : Fin 4) :
    let l := g.pEmit r / 27
    let sp : Fin 27 := ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩
    let g' := pushGhostNext g r s.history.length
    Counter.value L.initialCount
      (s.trace ++ [(pushCta r, (pushRepStep p r l sp).emit.event)]) peBar = peBarCountAt wb g' ∧
    (∀ n : Fin 2, Counter.value L.initialCount
      (s.trace ++ [(pushCta r, (pushRepStep p r l sp).emit.event)]) (intraBar n) = intraBarCountAt wb g' n) ∧
    (∀ r' : Fin 4, Counter.value L.initialCount
      (s.trace ++ [(pushCta r, (pushRepStep p r l sp).emit.event)]) (gridBar r') = gridBarCountAt wb g' r') ∧
    (∀ r' : Fin 4, Counter.value L.initialCount
      (s.trace ++ [(pushCta r, (pushRepStep p r l sp).emit.event)]) (.delivered (pushCta r')) = g'.pushDelivCnt r') ∧
    (∀ r' : Fin 4, Counter.value L.initialCount
      (s.trace ++ [(pushCta r, (pushRepStep p r l sp).emit.event)]) (.delivered (metaCta r')) = g'.fwdDelivCnt r') := by
  dsimp only
  set em := g.pEmit r
  set l := em / 27
  set sp : Fin 27 := ⟨em % 27, Nat.mod_lt _ (by decide)⟩
  set g' := pushGhostNext g r s.history.length
  have hgrUpd : ∀ r', gridBarCountAt wb g' r' = gridBarCountAt wb g r' +
      (if r' = r ∧ (sp.val = 0 ∨ sp.val = 12 ∨ sp.val = 25) then 1 else 0) := by
    intro r'; unfold gridBarCountAt
    by_cases hr' : r' = r
    · subst hr'; simp only [g', pushGhostNext, Function.update_self, true_and]
      change metaGridArrAt wb (g.mEmit r') + pushGridArrCore (em + 1) = metaGridArrAt wb (g.mEmit r') + pushGridArrCore em + _
      rw [pushGridArrCore_succ em]; dsimp only [sp]; womega wb
    · simp only [g', pushGhostNext, Function.update_of_ne hr', hr', false_and, ↓reduceIte, Nat.add_zero]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rw [counter_value_append_one, inv.cntPeBar]
    cases hb : (pushRepStep p r l sp).emit.event.bump? with
    | none => simp [g', pushGhostNext, peBarCountAt]
    | some b =>
      by_cases hbc : b.counter = peBar
      · have hbar := pushFlagStep_bar_bump .repaired p r l sp (c := peBar) (by simp [peBar, Counter.IsBarrier]) hb hbc
        exact absurd hbar.1 (peBar_ne_gridBar r)
      · simp [hbc, g', pushGhostNext, peBarCountAt]
  · intro n; rw [counter_value_append_one, inv.cntIntraBar n]
    cases hb : (pushRepStep p r l sp).emit.event.bump? with
    | none => simp [g', pushGhostNext, intraBarCountAt]
    | some b =>
      by_cases hbc : b.counter = intraBar n
      · have hbar := pushFlagStep_bar_bump .repaired p r l sp (c := intraBar n) (by simp [intraBar, Counter.IsBarrier]) hb hbc
        exact absurd hbar.1 (intraBar_ne_gridBar n r)
      · simp [hbc, g', pushGhostNext, intraBarCountAt]
  · intro r'; rw [counter_value_append_one, inv.cntGridBar r', hgrUpd r']
    cases hb : (pushRepStep p r l sp).emit.event.bump? with
    | none =>
      have hne : ¬ (r' = r ∧ (sp.val = 0 ∨ sp.val = 12 ∨ sp.val = 25)) := by
        rintro ⟨_, h0 | h12 | h17⟩
        · have hsEq : sp = ⟨0, by decide⟩ := Fin.ext h0
          rw [hsEq] at hb; simp [pushRepStep, pushFlagStep, pushStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
        · have hsEq : sp = ⟨12, by decide⟩ := Fin.ext h12
          rw [hsEq] at hb; simp [pushRepStep, pushFlagStep, pushStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
        · have hsEq : sp = ⟨25, by decide⟩ := Fin.ext h17
          rw [hsEq] at hb; simp [pushRepStep, pushFlagStep, pushStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
      simp only [hne, ↓reduceIte, Nat.add_zero]
    | some b =>
      by_cases hbc : b.counter = gridBar r'
      · have hbar := pushFlagStep_bar_bump .repaired p r l sp (c := gridBar r') (by simp [gridBar, Counter.IsBarrier]) hb hbc
        rcases hbar with ⟨hrEq, rfl, h0 | h12 | h17⟩
        · simp [SignalOp.apply, gridBar_inj hrEq, h0]
        · simp [SignalOp.apply, gridBar_inj hrEq, h12]
        · simp [SignalOp.apply, gridBar_inj hrEq, h17]
      · have hne : ¬ (r' = r ∧ (sp.val = 0 ∨ sp.val = 12 ∨ sp.val = 25)) := by
          rintro ⟨rfl, h0 | h12 | h17⟩
          · have hsEq : sp = ⟨0, by decide⟩ := Fin.ext h0
            rw [hsEq] at hb; simp [pushRepStep, pushFlagStep, pushStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
            subst hb; exact hbc rfl
          · have hsEq : sp = ⟨12, by decide⟩ := Fin.ext h12
            rw [hsEq] at hb; simp [pushRepStep, pushFlagStep, pushStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
            subst hb; exact hbc rfl
          · have hsEq : sp = ⟨25, by decide⟩ := Fin.ext h17
            rw [hsEq] at hb; simp [pushRepStep, pushFlagStep, pushStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
            subst hb; exact hbc rfl
        simp only [hbc, ↓reduceIte, hne, Nat.add_zero]
  · intro r'; rw [counter_value_append_one, inv.cntPushDeliv r']
    unfold pushRepStep pushFlagStep; generalize pushStepKind sp = kind
    cases kind <;> dsimp only <;> (try split_ifs) <;> simp [mkStep, Event.bump?, peBar, intraBar, gridBar, FwdFlags.repaired, g', pushGhostNext]
  · intro r'; rw [counter_value_append_one, inv.cntFwdDeliv r']
    unfold pushRepStep pushFlagStep; generalize pushStepKind sp = kind
    cases kind <;> dsimp only <;> (try split_ifs) <;> simp [mkStep, Event.bump?, peBar, intraBar, gridBar, FwdFlags.repaired, g', pushGhostNext]

private theorem fwdInv_meta_step_lift {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    {r : Fin 4} {mem' : DistState} {pend' : List Outstanding}
    (hltK : g.mEmit r < K * metaSteps wb) (hsegEq : g.mSeg r = g.mEmit r + 1)
    (hpendAll : ∀ o ∈ pend', ∃ tag : TxTag, tag.launch < K ∧ tagInitAt wb (metaGhostNext g r s.history.length) tag = true ∧
      g.deliv tag = false ∧ o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧
      o.start = tagInitIdxAt wb (metaGhostNext g r s.history.length) tag ∧ o.values = none)
    (hpendTag : ∀ tag : TxTag, tag.launch < K → tagInitAt wb (metaGhostNext g r s.history.length) tag = true →
      g.deliv tag = false →
      ∃ o ∈ pend', o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧
        o.start = tagInitIdxAt wb (metaGhostNext g r s.history.length) tag)
    (hpendNd : ∀ pre o mid o' post, pend' = pre ++ o :: mid ++ o' :: post → o.start ≠ o'.start)
    (hordPeOpen : ∀ l' r₁ r₂, l' * metaSteps wb + 13 < (metaGhostNext g r s.history.length).mEmit r₁ →
      l' * metaSteps wb + 12 < (metaGhostNext g r s.history.length).mEmit r₂ ∧
      (metaGhostNext g r s.history.length).mEmitIdx r₂ (l' * metaSteps wb + 12) <
        (metaGhostNext g r s.history.length).mEmitIdx r₁ (l' * metaSteps wb + 13))
    (hordPeClose : ∀ l' r₁ r₂, l' * metaSteps wb + (58 + intraShift wb) < (metaGhostNext g r s.history.length).mEmit r₁ →
      l' * metaSteps wb + (57 + intraShift wb) < (metaGhostNext g r s.history.length).mEmit r₂ ∧
      (metaGhostNext g r s.history.length).mEmitIdx r₂ (l' * metaSteps wb + (57 + intraShift wb)) <
        (metaGhostNext g r s.history.length).mEmitIdx r₁ (l' * metaSteps wb + (58 + intraShift wb)))
    (hordGr1M : ∀ l' r', l' * metaSteps wb + 15 < (metaGhostNext g r s.history.length).mEmit r' →
      l' * 27 + 0 < g.pEmit r' ∧ g.pEmitIdx r' (l' * 27 + 0) < (metaGhostNext g r s.history.length).mEmitIdx r' (l' * metaSteps wb + 15))
    (hordGr2M : ∀ l' r', l' * metaSteps wb + (43 + intraShift wb) < (metaGhostNext g r s.history.length).mEmit r' →
      l' * 27 + 12 < g.pEmit r' ∧ g.pEmitIdx r' (l' * 27 + 12) < (metaGhostNext g r s.history.length).mEmitIdx r' (l' * metaSteps wb + (43 + intraShift wb)))
    (hordGr3M : ∀ l' r', l' * metaSteps wb + (56 + intraShift wb) < (metaGhostNext g r s.history.length).mEmit r' →
      l' * 27 + 25 < g.pEmit r' ∧ g.pEmitIdx r' (l' * 27 + 25) < (metaGhostNext g r s.history.length).mEmitIdx r' (l' * metaSteps wb + (56 + intraShift wb)))
    (hordMetaWait : ∀ l' (d s0 : Fin 4) (k' : Fin 2), l' * metaSteps wb + 24 + 2 * s0.val + k'.val < (metaGhostNext g r s.history.length).mEmit d →
      g.deliv (metaTag l' s0 d k') = true ∧
      g.delivIdx (metaTag l' s0 d k') < (metaGhostNext g r s.history.length).mEmitIdx d (l' * metaSteps wb + 24 + 2 * s0.val + k'.val))
    (hordRelayWait : ∀ l' (rl : Fin 4) (sn : Fin 2), l' * metaSteps wb + 32 + sn.val < (metaGhostNext g r s.history.length).mEmit rl →
      let s0 := rankOf sn (localRankOf rl); let st := l' * 27 + (if nodeOf rl = 0 then 6 else 11)
      st < g.pEmit s0 ∧ g.pEmitIdx s0 st < (metaGhostNext g r s.history.length).mEmitIdx rl (l' * metaSteps wb + 32 + sn.val))
    (hordFwdQuiet0 : ∀ l' (rl : Fin 4) (sn : Fin 2), l' * metaSteps wb + 36 < (metaGhostNext g r s.history.length).mEmit rl →
      let s0 := rankOf sn (localRankOf rl); let d0 := rankOf (nodeOf rl) 0
      g.deliv (.fwd l' s0 d0) = true ∧ g.delivIdx (.fwd l' s0 d0) < (metaGhostNext g r s.history.length).mEmitIdx rl (l' * metaSteps wb + 36))
    (hordFwdQuiet1 : ∀ l' (rl : Fin 4) (sn : Fin 2), l' * metaSteps wb + 40 < (metaGhostNext g r s.history.length).mEmit rl →
      let s0 := rankOf sn (localRankOf rl); let d1 := rankOf (nodeOf rl) 1
      g.deliv (.fwd l' s0 d1) = true ∧ g.delivIdx (.fwd l' s0 d1) < (metaGhostNext g r s.history.length).mEmitIdx rl (l' * metaSteps wb + 40))
    (hordFwdWait : ∀ l' (d : Fin 4) (srcLr : Fin 2), l' * metaSteps wb + (44 + intraShift wb) + srcLr.val < (metaGhostNext g r s.history.length).mEmit d →
      let rl := rankOf (nodeOf d) srcLr; let st := l' * metaSteps wb + (if localRankOf d = 0 then 37 else 41)
      st < (metaGhostNext g r s.history.length).mEmit rl ∧
      (metaGhostNext g r s.history.length).mEmitIdx rl st < (metaGhostNext g r s.history.length).mEmitIdx d (l' * metaSteps wb + (44 + intraShift wb) + srcLr.val))
    (hsigLock : ∀ (r' : Fin 4) (idx : Fin 12),
      sigWriteCntAt wb (metaGhostNext g r s.history.length) r' idx ≤ sigZeroCntAt wb ((metaGhostNext g r s.history.length).mEmit r') idx ∧
      sigZeroCntAt wb ((metaGhostNext g r s.history.length).mEmit r') idx ≤ sigWriteCntAt wb (metaGhostNext g r s.history.length) r' idx + 1)
    (hmemSig : ∀ (r' : Fin 4) (idx : Fin 12), mem'.cell (sigCellOf r' idx) =
      if sigZeroCntAt wb ((metaGhostNext g r s.history.length).mEmit r') idx = 0 then init.cell (sigCellOf r' idx)
      else .of .nat (if sigWriteCntAt wb (metaGhostNext g r s.history.length) r' idx = sigZeroCntAt wb ((metaGhostNext g r s.history.length).mEmit r') idx then 1 else 0))
    (hmemNonSig : ∀ q, (∀ r' idx, q ≠ sigCellOf r' idx) → mem'.cell q = s.mem.cell q) :
    FwdInvAt wb K reach p w L init (metaGhostNext g r s.history.length)
      { mem := mem'
        history := s.history ++ [.issued (metaCta r)
          (metaRepStepAt wb p r (g.mEmit r / metaSteps wb) ⟨g.mEmit r % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit]
        pending := pend'
        pc := Function.update s.pc (metaCta r) (some (.ready (g.mEmit r + 1))) } := by
  let g' := metaGhostNext g r s.history.length
  let u : Config Nat :=
    { mem := mem'
      history := s.history ++ [.issued (metaCta r)
        (metaRepStepAt wb p r (g.mEmit r / metaSteps wb) ⟨g.mEmit r % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit]
      pending := pend'
      pc := Function.update s.pc (metaCta r) (some (.ready (g.mEmit r + 1))) }
  have hact : (metaRepStepAt wb p r (g.mEmit r / metaSteps wb) ⟨g.mEmit r % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit.actor = metaCta r :=
    (metaStepAt_props wb false .repaired p r _ _).2.2
  have htr : u.trace = s.trace ++ [(metaCta r, (metaRepStepAt wb p r (g.mEmit r / metaSteps wb) ⟨g.mEmit r % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit.event)] := by
    simp [u, Machine.trace, List.filterMap_append, Occurrence.event?, hact]
  have hcnts := meta_fire_cnts inv r
  have hmEmit_mono : ∀ r' k', k' < g.mEmit r' → k' < g'.mEmit r' := fun r' k' hk' => by
    by_cases hr' : r' = r
    · subst hr'; simp only [g', metaGhostNext, Function.update_self]; womega wb
    · simp only [g', metaGhostNext, Function.update_of_ne hr']; exact hk'
  have hmEmitIdx_of_lt : ∀ r' k', k' < g.mEmit r' → g'.mEmitIdx r' k' = g.mEmitIdx r' k' := fun r' k' hk' => by
    by_cases hr' : r' = r
    · subst hr'; simp only [g', metaGhostNext, Function.update_self, Function.update_of_ne (show k' ≠ g.mEmit r' by womega wb)]
    · simp only [g', metaGhostNext, Function.update_of_ne hr']
  have hdisj : ∀ q, q.region ≠ ("meta_signal" : RegionName) ∧ q.region ≠ ("relay_signal" : RegionName) ∧
      q.region ≠ ("fwd_signal" : RegionName) → mem'.cell q = s.mem.cell q := fun q ⟨h1, h2, h3⟩ =>
    hmemNonSig q fun r' idx heq => by
      have := congrArg Addr.region heq
      unfold sigCellOf at this; split_ifs at this <;> simp [metaSigCell, relaySigCell, fwdSigCell] at this <;> contradiction
  refine ⟨?_, inv.pBounds, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, inv.pMono, ?_,
    hpendAll, hpendTag, hpendNd,
    by rw [htr]; exact hcnts.1, fun n => by rw [htr]; exact hcnts.2.1 n,
    fun r' => by rw [htr]; exact hcnts.2.2.1 r', fun r' => by rw [htr]; exact hcnts.2.2.2.1 r',
    fun r' => by rw [htr]; exact hcnts.2.2.2.2 r',
    inv.metaDelivEq, inv.pushDelivEq, inv.fwdDelivEq,
    hordPeOpen, hordPeClose, hordGr1M,
    fun l' r' hlt => by obtain ⟨h1, h2⟩ := inv.ordGr1P l' r' hlt; exact ⟨hmEmit_mono r' _ h1, by rw [hmEmitIdx_of_lt r' _ h1]; exact h2⟩,
    hordGr2M,
    fun l' r' hlt => by obtain ⟨h1, h2⟩ := inv.ordGr2P l' r' hlt; exact ⟨hmEmit_mono r' _ h1, by rw [hmEmitIdx_of_lt r' _ h1]; exact h2⟩,
    hordGr3M,
    fun l' r' hlt => by obtain ⟨h1, h2⟩ := inv.ordGr3P l' r' hlt; exact ⟨hmEmit_mono r' _ h1, by rw [hmEmitIdx_of_lt r' _ h1]; exact h2⟩,
    hordMetaWait, inv.ordPushQuiet0, inv.ordPushQuiet1, hordRelayWait,
    hordFwdQuiet0, hordFwdQuiet1, hordFwdWait,
    fun l' d lr hlt => by obtain ⟨h1, h2⟩ := inv.ordPushFwdWait l' d lr hlt; exact ⟨hmEmit_mono _ _ h1, by rw [hmEmitIdx_of_lt _ _ h1]; exact h2⟩,
    inv.ordPushMetaWait,
    hsigLock, hmemSig,
    fun s0 d => by rw [hdisj _ (by simp [inSplitsCell])]; exact inv.memInSplits s0 d,
    fun s0 idx => by rw [hdisj _ (by simp [inputCell])]; exact inv.memInput s0 idx,
    fun r' d h => by rw [hdisj _ (by simp [perNodeOffCell])]; exact inv.memPerNodeOff r' d h,
    fun r' d h => by rw [hdisj _ (by simp [inOffCell])]; exact inv.memInOff r' d h,
    fun l' d s0 h => by rw [hdisj _ (by simp [recvSplitsCell])]; exact inv.memRecvSplits l' d s0 h,
    fun l' d s0 h => by rw [hdisj _ (by simp [recvOffsetsCell])]; exact inv.memRecvOffsets l' d s0 h,
    fun d s0 h => by rw [hdisj _ (by simp [outSplitsCell])]; exact inv.memOutSplits d s0 h,
    fun d s0 h => by rw [hdisj _ (by simp [outOffCell])]; exact inv.memOutOff d s0 h,
    fun l' s0 d k' hk' hd => by rw [hdisj _ (by simp [Params.relayDataCell, relayCell])]; exact inv.memRelayData l' s0 d k' hk' hd,
    fun l' s0 d k' hk' hd => by rw [hdisj _ (by simp [Params.recvDataCell, recvCell])]; exact inv.memRecvData l' s0 d k' hk' hd,
    fun s0 d k' hk' h => by rw [hdisj _ (by simp [Params.outputDataCell, outputCell])]; exact inv.memOutputData s0 d k' hk' h,
    fun q hq => by rw [hmemNonSig q (fun r' idx heq => hq (Or.inr (Or.inr (Or.inl ⟨r', idx, heq⟩))))]; exact inv.memFrame q hq⟩
  · intro r'; by_cases hr' : r' = r
    · subst hr'; simp only [g', metaGhostNext, Function.update_self]; womega wb
    · simp only [g', metaGhostNext, Function.update_of_ne hr']; exact inv.mBounds r'
  · intro r'; by_cases hr' : r' = r
    · subst hr'; left; simp [g', metaGhostNext, hsegEq]
    · simp only [g', metaGhostNext, Function.update_of_ne hr', Function.update_of_ne (fun heq => hr' (metaCta_inj heq))]
      exact inv.pcMeta r'
  · intro r'; simp only [g', metaGhostNext, Function.update_of_ne (Ne.symm (metaCta_ne_pushCta r r'))]; exact inv.pcPush r'
  · intro a' ha'; dsimp only; rw [Function.update_of_ne (show a' ≠ metaCta r by rintro rfl; simp at ha')]; exact inv.pcNone a' ha'
  · intro r' k' hk'; dsimp only [g', metaGhostNext] at hk' ⊢
    obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k' hk'
    refine ⟨by simp; womega wb, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
    rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
    · exact Or.inl ⟨hkLt, (metaRepStepAt_seg_reads_writes_const wb p r' _ _ s.mem mem').1,
        (metaRepStepAt_seg_reads_writes_const wb p r' _ _ s.mem mem').2⟩
    · exact Or.inr hEnd
  · intro r' k' hk'; by_cases hr' : r' = r
    · subst hr'; simp only [g', metaGhostNext, Function.update_self] at hk' ⊢
      by_cases heq : k' = g.mEmit r'
      · subst heq; simp only [Function.update_self, List.length_append, List.length_singleton]
        exact ⟨by womega wb, hist_getElem?_append_self⟩
      · simp only [Function.update_of_ne heq, List.length_append, List.length_singleton]
        obtain ⟨hidx, hat⟩ := inv.mEmitAt r' k' (by womega wb)
        exact ⟨by womega wb, by rw [hist_getElem?_append_left hidx, hat]⟩
    · simp only [g', metaGhostNext, Function.update_of_ne hr', List.length_append, List.length_singleton] at hk' ⊢
      obtain ⟨hidx, hat⟩ := inv.mEmitAt r' k' hk'
      exact ⟨by womega wb, by rw [hist_getElem?_append_left hidx, hat]⟩
  · intro r' k' hk'; dsimp only [g', metaGhostNext] at hk' ⊢
    obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k' hk'
    refine ⟨by simp; womega wb, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
    rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
    · exact Or.inl ⟨hkLt, (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem').1,
        (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem').2⟩
    · exact Or.inr hEnd
  · intro r' k' hk'; dsimp only [g', metaGhostNext] at hk' ⊢
    obtain ⟨hidx, hat⟩ := inv.pEmitAt r' k' hk'
    exact ⟨by simp; womega wb, by rw [hist_getElem?_append_left hidx, hat]⟩
  · intro tag hd; obtain ⟨h1, h2, h3, h4, h5⟩ := inv.delivAt tag hd
    have hti : tagInitAt wb g' tag = true := by
      unfold tagInitAt at h2 ⊢; cases hm : tag.isMeta with
      | false => simpa [hm, g', metaGhostNext] using h2
      | true => simp only [hm, ↓reduceIte, decide_eq_true_eq] at h2 ⊢; exact hmEmit_mono _ _ h2
    have htii : tagInitIdxAt wb g' tag = tagInitIdxAt wb g tag := by
      unfold tagInitIdxAt; cases hm : tag.isMeta with
      | false => simp [hm, g', metaGhostNext]
      | true =>
        simp only [hm, ↓reduceIte]
        simp only [tagInitAt, hm, ↓reduceIte, decide_eq_true_eq] at h2
        exact hmEmitIdx_of_lt _ _ h2
    exact ⟨h1, hti, by dsimp only [g', metaGhostNext]; simp; womega wb, by rw [htii]; exact h4, by rw [htii]; dsimp only [g', metaGhostNext]; rw [hist_getElem?_append_left h3, h5]⟩
  · intro r'; by_cases hr' : r' = r
    · subst hr'; simp only [g', metaGhostNext, Function.update_self]; constructor
      · intro k' hk'; by_cases heq : k' = g.mEmit r'
        · subst heq; rw [Function.update_self]; exact (inv.mSegAt r' (g.mEmit r') (by womega wb)).1
        · rw [Function.update_of_ne heq]; exact (inv.mMono r').1 k' (by womega wb)
      · intro k' hk'; rw [Function.update_of_ne (by womega wb)]; exact (inv.mMono r').2 k' hk'
    · simp only [g', metaGhostNext, Function.update_of_ne hr']; exact inv.mMono r'
  · intro idx x hx; by_cases hlen : idx < s.history.length
    · rw [hist_getElem?_append_left hlen] at hx
      rcases inv.histExhaust idx x hx with h | ⟨r', k', hk', rfl⟩ | h | h | h
      · exact Or.inl h
      · right; left; refine ⟨r', k', hmEmit_mono r' k' hk', (hmEmitIdx_of_lt r' k' hk').symm⟩
      · exact Or.inr (Or.inr (Or.inl h))
      · exact Or.inr (Or.inr (Or.inr (Or.inl h)))
      · exact or5_last h
    · have heq : idx = s.history.length := by have := (List.getElem?_eq_some_iff.mp hx).1; simp at this; womega wb
      subst heq; right; left; exact ⟨r, g.mEmit r, by simp [g', metaGhostNext], by simp [g', metaGhostNext]⟩

private theorem fwdInv_push_step_lift {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s)
    {r : Fin 4} {mem' : DistState} {pend' : List Outstanding}
    (hltK : g.pEmit r < K * 27) (hsegEq : g.pSeg r = g.pEmit r + 1)
    (hpendAll : ∀ o ∈ pend', ∃ tag : TxTag, tag.launch < K ∧ tagInitAt wb (pushGhostNext g r s.history.length) tag = true ∧
      g.deliv tag = false ∧ o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧
      o.start = tagInitIdxAt wb (pushGhostNext g r s.history.length) tag ∧ o.values = none)
    (hpendTag : ∀ tag : TxTag, tag.launch < K → tagInitAt wb (pushGhostNext g r s.history.length) tag = true →
      g.deliv tag = false →
      ∃ o ∈ pend', o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧
        o.start = tagInitIdxAt wb (pushGhostNext g r s.history.length) tag)
    (hpendNd : ∀ pre o mid o' post, pend' = pre ++ o :: mid ++ o' :: post → o.start ≠ o'.start)
    (hordGr1P : ∀ l' r', l' * 27 + 1 < (pushGhostNext g r s.history.length).pEmit r' →
      l' * metaSteps wb + 14 < g.mEmit r' ∧ g.mEmitIdx r' (l' * metaSteps wb + 14) < (pushGhostNext g r s.history.length).pEmitIdx r' (l' * 27 + 1))
    (hordGr2P : ∀ l' r', l' * 27 + 13 < (pushGhostNext g r s.history.length).pEmit r' →
      l' * metaSteps wb + (42 + intraShift wb) < g.mEmit r' ∧ g.mEmitIdx r' (l' * metaSteps wb + (42 + intraShift wb)) < (pushGhostNext g r s.history.length).pEmitIdx r' (l' * 27 + 13))
    (hordGr3P : ∀ l' r', l' * 27 + 26 < (pushGhostNext g r s.history.length).pEmit r' →
      l' * metaSteps wb + (55 + intraShift wb) < g.mEmit r' ∧ g.mEmitIdx r' (l' * metaSteps wb + (55 + intraShift wb)) < (pushGhostNext g r s.history.length).pEmitIdx r' (l' * 27 + 26))
    (hordPushQuiet0 : ∀ l' (s0 d : Fin 4), nodeOf d = 0 → l' * 27 + 5 < (pushGhostNext g r s.history.length).pEmit s0 →
      g.deliv (.data l' s0 d) = true ∧ g.delivIdx (.data l' s0 d) < (pushGhostNext g r s.history.length).pEmitIdx s0 (l' * 27 + 5))
    (hordPushQuiet1 : ∀ l' (s0 d : Fin 4), nodeOf d = 1 → l' * 27 + 10 < (pushGhostNext g r s.history.length).pEmit s0 →
      g.deliv (.data l' s0 d) = true ∧ g.delivIdx (.data l' s0 d) < (pushGhostNext g r s.history.length).pEmitIdx s0 (l' * 27 + 10))
    (hordPushFwdWait : ∀ l' (d : Fin 4) (srcLr : Fin 2), l' * 27 + 14 + srcLr.val < (pushGhostNext g r s.history.length).pEmit d →
      let rl := rankOf (nodeOf d) srcLr; let st := l' * metaSteps wb + (if localRankOf d = 0 then 37 else 41)
      st < g.mEmit rl ∧ g.mEmitIdx rl st < (pushGhostNext g r s.history.length).pEmitIdx d (l' * 27 + 14 + srcLr.val))
    (hordPushMetaWait : ∀ l' (d s0 : Fin 4) (k' : Fin 2), l' * 27 + 16 + 2 * s0.val + k'.val < (pushGhostNext g r s.history.length).pEmit d →
      g.deliv (metaTag l' s0 d k') = true ∧
      g.delivIdx (metaTag l' s0 d k') < (pushGhostNext g r s.history.length).pEmitIdx d (l' * 27 + 16 + 2 * s0.val + k'.val))
    (hsigLock : ∀ (r' : Fin 4) (idx : Fin 12),
      sigWriteCntAt wb (pushGhostNext g r s.history.length) r' idx ≤ sigZeroCntAt wb (g.mEmit r') idx ∧
      sigZeroCntAt wb (g.mEmit r') idx ≤ sigWriteCntAt wb (pushGhostNext g r s.history.length) r' idx + 1)
    (hmemSig : ∀ (r' : Fin 4) (idx : Fin 12), mem'.cell (sigCellOf r' idx) =
      if sigZeroCntAt wb (g.mEmit r') idx = 0 then init.cell (sigCellOf r' idx)
      else .of .nat (if sigWriteCntAt wb (pushGhostNext g r s.history.length) r' idx = sigZeroCntAt wb (g.mEmit r') idx then 1 else 0))
    (hmemNonSig : ∀ q, (∀ r' idx, q ≠ sigCellOf r' idx) → mem'.cell q = s.mem.cell q) :
    FwdInvAt wb K reach p w L init (pushGhostNext g r s.history.length)
      { mem := mem'
        history := s.history ++ [.issued (pushCta r)
          (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit]
        pending := pend'
        pc := Function.update s.pc (pushCta r) (some (.ready (g.pEmit r + 1))) } := by
  let g' := pushGhostNext g r s.history.length
  let u : Config Nat :=
    { mem := mem'
      history := s.history ++ [.issued (pushCta r)
        (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit]
      pending := pend'
      pc := Function.update s.pc (pushCta r) (some (.ready (g.pEmit r + 1))) }
  have hact : (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit.actor = pushCta r :=
    (pushFlagStep_props .repaired p r _ _).2.2
  have htr : u.trace = s.trace ++ [(pushCta r, (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit.event)] := by
    simp [u, Machine.trace, List.filterMap_append, Occurrence.event?, hact]
  have hcnts := push_fire_cnts inv r
  have hpEmit_mono : ∀ r' k', k' < g.pEmit r' → k' < g'.pEmit r' := fun r' k' hk' => by
    by_cases hr' : r' = r
    · subst hr'; simp only [g', pushGhostNext, Function.update_self]; womega wb
    · simp only [g', pushGhostNext, Function.update_of_ne hr']; exact hk'
  have hpEmitIdx_of_lt : ∀ r' k', k' < g.pEmit r' → g'.pEmitIdx r' k' = g.pEmitIdx r' k' := fun r' k' hk' => by
    by_cases hr' : r' = r
    · subst hr'; simp only [g', pushGhostNext, Function.update_self, Function.update_of_ne (show k' ≠ g.pEmit r' by womega wb)]
    · simp only [g', pushGhostNext, Function.update_of_ne hr']
  have hdisj : ∀ q, q.region ≠ ("meta_signal" : RegionName) ∧ q.region ≠ ("relay_signal" : RegionName) ∧
      q.region ≠ ("fwd_signal" : RegionName) → mem'.cell q = s.mem.cell q := fun q ⟨h1, h2, h3⟩ =>
    hmemNonSig q fun r' idx heq => by
      have := congrArg Addr.region heq
      unfold sigCellOf at this; split_ifs at this <;> simp [metaSigCell, relaySigCell, fwdSigCell] at this <;> contradiction
  refine ⟨inv.mBounds, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, inv.mMono, ?_, ?_,
    hpendAll, hpendTag, hpendNd,
    by rw [htr]; exact hcnts.1, fun n => by rw [htr]; exact hcnts.2.1 n,
    fun r' => by rw [htr]; exact hcnts.2.2.1 r', fun r' => by rw [htr]; exact hcnts.2.2.2.1 r',
    fun r' => by rw [htr]; exact hcnts.2.2.2.2 r',
    inv.metaDelivEq, inv.pushDelivEq, inv.fwdDelivEq,
    inv.ordPeOpen, inv.ordPeClose,
    fun l' r' hlt => by obtain ⟨h1, h2⟩ := inv.ordGr1M l' r' hlt; exact ⟨hpEmit_mono r' _ h1, by rw [hpEmitIdx_of_lt r' _ h1]; exact h2⟩,
    hordGr1P,
    fun l' r' hlt => by obtain ⟨h1, h2⟩ := inv.ordGr2M l' r' hlt; exact ⟨hpEmit_mono r' _ h1, by rw [hpEmitIdx_of_lt r' _ h1]; exact h2⟩,
    hordGr2P,
    fun l' r' hlt => by obtain ⟨h1, h2⟩ := inv.ordGr3M l' r' hlt; exact ⟨hpEmit_mono r' _ h1, by rw [hpEmitIdx_of_lt r' _ h1]; exact h2⟩,
    hordGr3P,
    inv.ordMetaWait, hordPushQuiet0, hordPushQuiet1,
    fun l' rl sn hlt => by obtain ⟨h1, h2⟩ := inv.ordRelayWait l' rl sn hlt; exact ⟨hpEmit_mono _ _ h1, by rw [hpEmitIdx_of_lt _ _ h1]; exact h2⟩,
    inv.ordFwdQuiet0, inv.ordFwdQuiet1, inv.ordFwdWait, hordPushFwdWait, hordPushMetaWait,
    hsigLock, hmemSig,
    fun s0 d => by rw [hdisj _ (by simp [inSplitsCell])]; exact inv.memInSplits s0 d,
    fun s0 idx => by rw [hdisj _ (by simp [inputCell])]; exact inv.memInput s0 idx,
    fun r' d h => by rw [hdisj _ (by simp [perNodeOffCell])]; exact inv.memPerNodeOff r' d h,
    fun r' d h => by rw [hdisj _ (by simp [inOffCell])]; exact inv.memInOff r' d h,
    fun l' d s0 h => by rw [hdisj _ (by simp [recvSplitsCell])]; exact inv.memRecvSplits l' d s0 h,
    fun l' d s0 h => by rw [hdisj _ (by simp [recvOffsetsCell])]; exact inv.memRecvOffsets l' d s0 h,
    fun d s0 h => by rw [hdisj _ (by simp [outSplitsCell])]; exact inv.memOutSplits d s0 h,
    fun d s0 h => by rw [hdisj _ (by simp [outOffCell])]; exact inv.memOutOff d s0 h,
    fun l' s0 d k' hk' hd => by rw [hdisj _ (by simp [Params.relayDataCell, relayCell])]; exact inv.memRelayData l' s0 d k' hk' hd,
    fun l' s0 d k' hk' hd => by rw [hdisj _ (by simp [Params.recvDataCell, recvCell])]; exact inv.memRecvData l' s0 d k' hk' hd,
    fun s0 d k' hk' h => by rw [hdisj _ (by simp [Params.outputDataCell, outputCell])]; exact inv.memOutputData s0 d k' hk' h,
    fun q hq => by rw [hmemNonSig q (fun r' idx heq => hq (Or.inr (Or.inr (Or.inl ⟨r', idx, heq⟩))))]; exact inv.memFrame q hq⟩
  · intro r'; by_cases hr' : r' = r
    · subst hr'; simp only [g', pushGhostNext, Function.update_self]; womega wb
    · simp only [g', pushGhostNext, Function.update_of_ne hr']; exact inv.pBounds r'
  · intro r'; simp only [g', pushGhostNext, Function.update_of_ne (metaCta_ne_pushCta r' r)]; exact inv.pcMeta r'
  · intro r'; by_cases hr' : r' = r
    · subst hr'; left; simp [g', pushGhostNext, hsegEq]
    · simp only [g', pushGhostNext, Function.update_of_ne hr', Function.update_of_ne (fun heq => hr' (pushCta_inj heq))]
      exact inv.pcPush r'
  · intro a' ha'; dsimp only; rw [Function.update_of_ne (show a' ≠ pushCta r by rintro rfl; simp at ha')]; exact inv.pcNone a' ha'
  · intro r' k' hk'; dsimp only [g', pushGhostNext] at hk' ⊢
    obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k' hk'
    refine ⟨by simp; womega wb, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
    rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
    · exact Or.inl ⟨hkLt, (metaRepStepAt_seg_reads_writes_const wb p r' _ _ s.mem mem').1,
        (metaRepStepAt_seg_reads_writes_const wb p r' _ _ s.mem mem').2⟩
    · exact Or.inr hEnd
  · intro r' k' hk'; dsimp only [g', pushGhostNext] at hk' ⊢
    obtain ⟨hidx, hat⟩ := inv.mEmitAt r' k' hk'
    exact ⟨by simp; womega wb, by rw [hist_getElem?_append_left hidx, hat]⟩
  · intro r' k' hk'; dsimp only [g', pushGhostNext] at hk' ⊢
    obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k' hk'
    refine ⟨by simp; womega wb, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
    rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
    · exact Or.inl ⟨hkLt, (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem').1,
        (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem').2⟩
    · exact Or.inr hEnd
  · intro r' k' hk'; by_cases hr' : r' = r
    · subst hr'; simp only [g', pushGhostNext, Function.update_self] at hk' ⊢
      by_cases heq : k' = g.pEmit r'
      · subst heq; simp only [Function.update_self, List.length_append, List.length_singleton]
        exact ⟨by womega wb, hist_getElem?_append_self⟩
      · simp only [Function.update_of_ne heq, List.length_append, List.length_singleton]
        obtain ⟨hidx, hat⟩ := inv.pEmitAt r' k' (by womega wb)
        exact ⟨by womega wb, by rw [hist_getElem?_append_left hidx, hat]⟩
    · simp only [g', pushGhostNext, Function.update_of_ne hr', List.length_append, List.length_singleton] at hk' ⊢
      obtain ⟨hidx, hat⟩ := inv.pEmitAt r' k' hk'
      exact ⟨by womega wb, by rw [hist_getElem?_append_left hidx, hat]⟩
  · intro tag hd; obtain ⟨h1, h2, h3, h4, h5⟩ := inv.delivAt tag hd
    have hti : tagInitAt wb g' tag = true := by
      unfold tagInitAt at h2 ⊢; cases hm : tag.isMeta with
      | true => simpa [hm, g', pushGhostNext] using h2
      | false => simp only [hm, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at h2 ⊢; exact hpEmit_mono _ _ h2
    have htii : tagInitIdxAt wb g' tag = tagInitIdxAt wb g tag := by
      unfold tagInitIdxAt; cases hm : tag.isMeta with
      | true => simp [hm, g', pushGhostNext]
      | false =>
        simp only [hm, Bool.false_eq_true, ↓reduceIte]
        simp only [tagInitAt, hm, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at h2
        exact hpEmitIdx_of_lt _ _ h2
    exact ⟨h1, hti, by dsimp only [g', pushGhostNext]; simp; womega wb, by rw [htii]; exact h4, by rw [htii]; dsimp only [g', pushGhostNext]; rw [hist_getElem?_append_left h3, h5]⟩
  · intro r'; by_cases hr' : r' = r
    · subst hr'; simp only [g', pushGhostNext, Function.update_self]; constructor
      · intro k' hk'; by_cases heq : k' = g.pEmit r'
        · subst heq; rw [Function.update_self]; exact (inv.pSegAt r' (g.pEmit r') (by womega wb)).1
        · rw [Function.update_of_ne heq]; exact (inv.pMono r').1 k' (by womega wb)
      · intro k' hk'; rw [Function.update_of_ne (by womega wb)]; exact (inv.pMono r').2 k' hk'
    · simp only [g', pushGhostNext, Function.update_of_ne hr']; exact inv.pMono r'
  · intro idx x hx; by_cases hlen : idx < s.history.length
    · rw [hist_getElem?_append_left hlen] at hx
      rcases inv.histExhaust idx x hx with h | h | h | ⟨r', k', hk', rfl⟩ | h
      · exact Or.inl h
      · exact Or.inr (Or.inl h)
      · exact Or.inr (Or.inr (Or.inl h))
      · right; right; right; left; refine ⟨r', k', hpEmit_mono r' k' hk', (hpEmitIdx_of_lt r' k' hk').symm⟩
      · exact or5_last h
    · have heq : idx = s.history.length := by have := (List.getElem?_eq_some_iff.mp hx).1; simp at this; womega wb
      subst heq; right; right; right; left; exact ⟨r, g.pEmit r, by simp [g', pushGhostNext], by simp [g', pushGhostNext]⟩

/-! ### Reusable non-triggering step helpers for `metaCta` and `pushCta` -/

private theorem meta_tagInit_same (wb : Bool) (g : Ghost) (r : Fin 4) (n : Nat)
    (hni : ¬ (16 ≤ g.mEmit r % metaSteps wb ∧ g.mEmit r % metaSteps wb < 24) ∧
           g.mEmit r % metaSteps wb ≠ 34 ∧ g.mEmit r % metaSteps wb ≠ 35 ∧ g.mEmit r % metaSteps wb ≠ 38 ∧ g.mEmit r % metaSteps wb ≠ 39)
    (tag : TxTag) :
    tagInitAt wb (metaGhostNext g r n) tag = tagInitAt wb g tag ∧
    (tagInitAt wb g tag = true → tagInitIdxAt wb (metaGhostNext g r n) tag = tagInitIdxAt wb g tag) := by
  have hne : tag.isMeta = true → tag.rank = r → txInitStepAt wb tag ≠ g.mEmit r := by
    intro hm _ heq
    have hmod : txInitStepAt wb tag % metaSteps wb = g.mEmit r % metaSteps wb := congrArg (· % metaSteps wb) heq
    cases tag with
    | split l _ d => simp only [txInitStepAt] at hmod; have := d.isLt; have hmd : (l * metaSteps wb + 16 + 2 * d.val) % metaSteps wb = 16 + 2 * d.val := (by womega wb); womega wb
    | offset l _ d => simp only [txInitStepAt] at hmod; have := d.isLt; have hmd : (l * metaSteps wb + 17 + 2 * d.val) % metaSteps wb = 17 + 2 * d.val := (by womega wb); womega wb
    | data _ _ _ => simp [TxTag.isMeta] at hm
    | fwd _ s d =>
      simp only [txInitStepAt] at hmod
      rcases fin2_cases (localRankOf d) with h1 | h1 <;> rcases fin2_cases (nodeOf s) with h2 | h2 <;>
        simp [h1, h2] at hmod <;> womega wb
  constructor
  · unfold tagInitAt; cases hm : tag.isMeta with
    | false => simp [hm, metaGhostNext]
    | true =>
      simp only [hm, ↓reduceIte, metaGhostNext]
      by_cases hrk : tag.rank = r
      · rw [decide_eq_decide]
        have hup : Function.update g.mEmit r (g.mEmit r + 1) tag.rank = g.mEmit r + 1 := by rw [hrk, Function.update_self]
        rw [hup, hrk]; have := hne hm hrk; womega wb
      · simp only [Function.update_of_ne hrk]
  · intro hti; unfold tagInitIdxAt; cases hm : tag.isMeta with
    | false => simp [hm, metaGhostNext]
    | true =>
      simp only [hm, ↓reduceIte, metaGhostNext]
      by_cases hrk : tag.rank = r
      · simp only [tagInitAt, hm, hrk, ↓reduceIte, decide_eq_true_eq] at hti
        rw [hrk, Function.update_self, Function.update_of_ne (by womega wb)]
      · rw [Function.update_of_ne hrk]

private theorem meta_pend_same {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s) (r : Fin 4)
    (hni : ¬ (16 ≤ g.mEmit r % metaSteps wb ∧ g.mEmit r % metaSteps wb < 24) ∧
           g.mEmit r % metaSteps wb ≠ 34 ∧ g.mEmit r % metaSteps wb ≠ 35 ∧ g.mEmit r % metaSteps wb ≠ 38 ∧ g.mEmit r % metaSteps wb ≠ 39) :
    (∀ o ∈ s.pending, ∃ tag : TxTag, tag.launch < K ∧ tagInitAt wb (metaGhostNext g r s.history.length) tag = true ∧
      g.deliv tag = false ∧ o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧
      o.start = tagInitIdxAt wb (metaGhostNext g r s.history.length) tag ∧ o.values = none) ∧
    (∀ tag : TxTag, tag.launch < K → tagInitAt wb (metaGhostNext g r s.history.length) tag = true →
      g.deliv tag = false →
      ∃ o ∈ s.pending, o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧
        o.start = tagInitIdxAt wb (metaGhostNext g r s.history.length) tag) := by
  have h := meta_tagInit_same wb g r s.history.length hni
  exact ⟨fun o ho => by
      obtain ⟨tag, h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingAll o ho
      exact ⟨tag, h1, by rw [(h tag).1]; exact h2, h3, h4, h5, by rw [(h tag).2 h2]; exact h6, h7⟩,
    fun tag h1 h2 h3 => by
      rw [(h tag).1] at h2
      obtain ⟨o, ho, h4, h5, h6⟩ := inv.pendingOfTag tag h1 h2 h3
      exact ⟨o, ho, h4, h5, by rw [(h tag).2 h2]; exact h6⟩⟩

private theorem meta_pend_init {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s) (r : Fin 4)
    {tag0 : TxTag} (hK0 : tag0.launch < K) (hm0 : tag0.isMeta = true)
    (hr0 : tag0.rank = r) (hs0 : (txInitStepAt wb tag0) = g.mEmit r) :
    let o0 : Outstanding := ⟨metaCta r, tag0.transfer p, s.history.length, none⟩
    (∀ o ∈ o0 :: s.pending, ∃ tag : TxTag, tag.launch < K ∧ tagInitAt wb (metaGhostNext g r s.history.length) tag = true ∧
      g.deliv tag = false ∧ o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧
      o.start = tagInitIdxAt wb (metaGhostNext g r s.history.length) tag ∧ o.values = none) ∧
    (∀ tag : TxTag, tag.launch < K → tagInitAt wb (metaGhostNext g r s.history.length) tag = true →
      g.deliv tag = false →
      ∃ o ∈ o0 :: s.pending, o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧
        o.start = tagInitIdxAt wb (metaGhostNext g r s.history.length) tag) ∧
    (∀ pre o mid o' post, o0 :: s.pending = pre ++ o :: mid ++ o' :: post → o.start ≠ o'.start) := by
  have hnotDel0 : g.deliv tag0 = false := by
    cases hd : g.deliv tag0 with
    | false => rfl
    | true =>
      have hi := (inv.delivAt tag0 hd).2.1
      simp only [tagInitAt, hm0, hr0, hs0, ↓reduceIte, decide_eq_true_eq] at hi; womega wb
  have hti0 : tagInitAt wb (metaGhostNext g r s.history.length) tag0 = true := by
    simp only [tagInitAt, metaGhostNext, hm0, hr0, hs0, Function.update_self, ↓reduceIte, decide_eq_true_eq]; womega wb
  have htii0 : tagInitIdxAt wb (metaGhostNext g r s.history.length) tag0 = s.history.length := by
    simp only [tagInitIdxAt, metaGhostNext, hm0, hr0, hs0, Function.update_self, ↓reduceIte]
  have hown0 : tag0.owner = metaCta r := by simp [TxTag.owner, hm0, hr0]
  refine ⟨?_, ?_, ?_⟩
  · intro o ho; rcases List.mem_cons.mp ho with rfl | htl
    · exact ⟨tag0, hK0, hti0, hnotDel0, hown0.symm, rfl, htii0.symm, rfl⟩
    · obtain ⟨tag, h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingAll o htl
      have hti' : tagInitAt wb (metaGhostNext g r s.history.length) tag = true := by
        unfold tagInitAt at h2 ⊢; cases hm : tag.isMeta with
        | false => simpa [hm, metaGhostNext] using h2
        | true =>
          simp only [hm, ↓reduceIte, metaGhostNext, decide_eq_true_eq] at h2 ⊢
          by_cases hrk : tag.rank = r
          · rw [hrk, Function.update_self]; rw [hrk] at h2; womega wb
          · rw [Function.update_of_ne hrk]; exact h2
      have htii' : tagInitIdxAt wb (metaGhostNext g r s.history.length) tag = tagInitIdxAt wb g tag := by
        unfold tagInitIdxAt; cases hm : tag.isMeta with
        | false => simp [hm, metaGhostNext]
        | true =>
          simp only [hm, ↓reduceIte, metaGhostNext]
          by_cases hrk : tag.rank = r
          · simp only [tagInitAt, hm, hrk, ↓reduceIte, decide_eq_true_eq] at h2
            rw [hrk, Function.update_self, Function.update_of_ne (by womega wb)]
          · rw [Function.update_of_ne hrk]
      exact ⟨tag, h1, hti', h3, h4, h5, by rw [htii']; exact h6, h7⟩
  · intro tag h1 h2 h3
    by_cases heq : tag = tag0
    · subst heq; exact ⟨_, List.mem_cons_self, hown0.symm, rfl, htii0.symm⟩
    · have hti0' : tagInitAt wb g tag = true := by
        unfold tagInitAt at h2 ⊢; cases hm : tag.isMeta with
        | false => simpa [hm, metaGhostNext] using h2
        | true =>
          simp only [hm, ↓reduceIte, metaGhostNext, decide_eq_true_eq] at h2 ⊢
          by_cases hrk : tag.rank = r
          · rw [hrk, Function.update_self] at h2
            have hneS : txInitStepAt wb tag ≠ g.mEmit r := fun hs =>
              heq (txTag_inj_of_owner_step_at wb (hm.trans hm0.symm) (hrk.trans hr0.symm) (hs.trans hs0.symm))
            rw [hrk]; womega wb
          · rwa [Function.update_of_ne hrk] at h2
      have htii' : tagInitIdxAt wb (metaGhostNext g r s.history.length) tag = tagInitIdxAt wb g tag := by
        unfold tagInitIdxAt; cases hm : tag.isMeta with
        | false => simp [hm, metaGhostNext]
        | true =>
          simp only [hm, ↓reduceIte, metaGhostNext]
          by_cases hrk : tag.rank = r
          · simp only [tagInitAt, hm, hrk, ↓reduceIte, decide_eq_true_eq] at hti0'
            rw [hrk, Function.update_self, Function.update_of_ne (by womega wb)]
          · rw [Function.update_of_ne hrk]
      obtain ⟨o, ho, h4, h5, h6⟩ := inv.pendingOfTag tag h1 hti0' h3
      exact ⟨o, List.mem_cons_of_mem _ ho, h4, h5, by rw [htii']; exact h6⟩
  · intro pre o mid o' post heq
    cases pre with
    | nil =>
      simp only [List.nil_append, List.cons_append, List.cons.injEq] at heq
      obtain ⟨rfl, htail⟩ := heq
      obtain ⟨tag, _, hti, _, _, _, hst, _⟩ := inv.pendingAll o' (by rw [htail]; simp)
      have hlt : o'.start < s.history.length := by
        rw [hst]; unfold tagInitIdxAt
        cases hm : tag.isMeta with
        | false =>
          simp only [tagInitAt, hm, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at hti
          exact (inv.pEmitAt tag.rank (txInitStepAt wb tag) hti).1
        | true =>
          simp only [tagInitAt, hm, ↓reduceIte, decide_eq_true_eq] at hti
          exact (inv.mEmitAt tag.rank (txInitStepAt wb tag) hti).1
      dsimp only; womega wb
    | cons _ tl =>
      simp only [List.cons_append, List.cons.injEq] at heq
      exact inv.pendingNodup tl o mid o' post heq.2

private theorem meta_sigZero_same (wb : Bool) (g : Ghost) (r : Fin 4) (n : Nat) (h12 : 12 ≤ g.mEmit r % metaSteps wb)
    (r' : Fin 4) (idx : Fin 12) :
    sigZeroCntAt wb ((metaGhostNext g r n).mEmit r') idx = sigZeroCntAt wb (g.mEmit r') idx := by
  by_cases hr' : r' = r
  · subst hr'; simp only [metaGhostNext, Function.update_self, sigZeroCntAt_succ wb]
    have := idx.isLt; rw [if_neg (by womega wb), Nat.add_zero]
  · simp only [metaGhostNext, Function.update_of_ne hr']

private theorem meta_sigWrite_same (wb : Bool) (g : Ghost) (r : Fin 4) (n : Nat)
    (hne : g.mEmit r % metaSteps wb ≠ 37 ∧ g.mEmit r % metaSteps wb ≠ 41) (r' : Fin 4) (idx : Fin 12) :
    sigWriteCntAt wb (metaGhostNext g r n) r' idx = sigWriteCntAt wb g r' idx := by
  unfold sigWriteCntAt
  by_cases c8 : idx.val < 8
  · rw [dif_pos c8, dif_pos c8]; rfl
  · rw [dif_neg c8, dif_neg c8]
    by_cases c10 : idx.val < 10
    · rw [dif_pos c10, dif_pos c10]; rfl
    · rw [dif_neg c10, dif_neg c10]
      by_cases hr' : rankOf (nodeOf r') ⟨idx.val - 10, by womega wb⟩ = r
      · simp only [metaGhostNext, hr', Function.update_self, fwdBumpCntAt_succ wb]
        have : ¬ (g.mEmit r % metaSteps wb = (if localRankOf r' = 0 then 37 else 41)) := by
          rcases fin2_cases (localRankOf r') with h | h <;> simp [h] <;> womega wb
        rw [if_neg this, Nat.add_zero]
      · simp only [metaGhostNext, Function.update_of_ne hr']

private theorem meta_ord_noTrigger {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s) (r : Fin 4) :
    let g' := metaGhostNext g r s.history.length
    (g.mEmit r % metaSteps wb ≠ 13 → ∀ l' r₁ r₂, l' * metaSteps wb + 13 < g'.mEmit r₁ →
      l' * metaSteps wb + 12 < g'.mEmit r₂ ∧ g'.mEmitIdx r₂ (l' * metaSteps wb + 12) < g'.mEmitIdx r₁ (l' * metaSteps wb + 13)) ∧
    (g.mEmit r % metaSteps wb ≠ (58 + intraShift wb) → ∀ l' r₁ r₂, l' * metaSteps wb + (58 + intraShift wb) < g'.mEmit r₁ →
      l' * metaSteps wb + (57 + intraShift wb) < g'.mEmit r₂ ∧ g'.mEmitIdx r₂ (l' * metaSteps wb + (57 + intraShift wb)) < g'.mEmitIdx r₁ (l' * metaSteps wb + (58 + intraShift wb))) ∧
    (g.mEmit r % metaSteps wb ≠ 15 → ∀ l' r', l' * metaSteps wb + 15 < g'.mEmit r' →
      l' * 27 + 0 < g.pEmit r' ∧ g.pEmitIdx r' (l' * 27 + 0) < g'.mEmitIdx r' (l' * metaSteps wb + 15)) ∧
    (g.mEmit r % metaSteps wb ≠ (43 + intraShift wb) → ∀ l' r', l' * metaSteps wb + (43 + intraShift wb) < g'.mEmit r' →
      l' * 27 + 12 < g.pEmit r' ∧ g.pEmitIdx r' (l' * 27 + 12) < g'.mEmitIdx r' (l' * metaSteps wb + (43 + intraShift wb))) ∧
    (g.mEmit r % metaSteps wb ≠ (56 + intraShift wb) → ∀ l' r', l' * metaSteps wb + (56 + intraShift wb) < g'.mEmit r' →
      l' * 27 + 25 < g.pEmit r' ∧ g.pEmitIdx r' (l' * 27 + 25) < g'.mEmitIdx r' (l' * metaSteps wb + (56 + intraShift wb))) ∧
    ((g.mEmit r % metaSteps wb < 24 ∨ 32 ≤ g.mEmit r % metaSteps wb) → ∀ l' (d s0 : Fin 4) (k' : Fin 2),
      l' * metaSteps wb + 24 + 2 * s0.val + k'.val < g'.mEmit d →
      g.deliv (metaTag l' s0 d k') = true ∧ g.delivIdx (metaTag l' s0 d k') < g'.mEmitIdx d (l' * metaSteps wb + 24 + 2 * s0.val + k'.val)) ∧
    ((g.mEmit r % metaSteps wb ≠ 32 ∧ g.mEmit r % metaSteps wb ≠ 33) → ∀ l' (rl : Fin 4) (sn : Fin 2),
      l' * metaSteps wb + 32 + sn.val < g'.mEmit rl →
      let s0 := rankOf sn (localRankOf rl); let st := l' * 27 + (if nodeOf rl = 0 then 6 else 11)
      st < g.pEmit s0 ∧ g.pEmitIdx s0 st < g'.mEmitIdx rl (l' * metaSteps wb + 32 + sn.val)) ∧
    (g.mEmit r % metaSteps wb ≠ 36 → ∀ l' (rl : Fin 4) (sn : Fin 2), l' * metaSteps wb + 36 < g'.mEmit rl →
      let s0 := rankOf sn (localRankOf rl); let d0 := rankOf (nodeOf rl) 0
      g.deliv (.fwd l' s0 d0) = true ∧ g.delivIdx (.fwd l' s0 d0) < g'.mEmitIdx rl (l' * metaSteps wb + 36)) ∧
    (g.mEmit r % metaSteps wb ≠ 40 → ∀ l' (rl : Fin 4) (sn : Fin 2), l' * metaSteps wb + 40 < g'.mEmit rl →
      let s0 := rankOf sn (localRankOf rl); let d1 := rankOf (nodeOf rl) 1
      g.deliv (.fwd l' s0 d1) = true ∧ g.delivIdx (.fwd l' s0 d1) < g'.mEmitIdx rl (l' * metaSteps wb + 40)) ∧
    ((g.mEmit r % metaSteps wb ≠ (44 + intraShift wb) ∧ g.mEmit r % metaSteps wb ≠ (45 + intraShift wb)) → ∀ l' (d : Fin 4) (srcLr : Fin 2),
      l' * metaSteps wb + (44 + intraShift wb) + srcLr.val < g'.mEmit d →
      let rl := rankOf (nodeOf d) srcLr; let st := l' * metaSteps wb + (if localRankOf d = 0 then 37 else 41)
      st < g'.mEmit rl ∧ g'.mEmitIdx rl st < g'.mEmitIdx d (l' * metaSteps wb + (44 + intraShift wb) + srcLr.val)) := by
  dsimp only
  have hm_mono : ∀ r' k', k' < g.mEmit r' → k' < (metaGhostNext g r s.history.length).mEmit r' := fun r' k' hk' => by
    by_cases h : r' = r
    · subst h; simp only [metaGhostNext, Function.update_self]; womega wb
    · simp only [metaGhostNext, Function.update_of_ne h]; exact hk'
  have hm_idx : ∀ r' k', k' < g.mEmit r' → (metaGhostNext g r s.history.length).mEmitIdx r' k' = g.mEmitIdx r' k' := fun r' k' hk' => by
    by_cases h : r' = r
    · subst h; simp [metaGhostNext, Function.update_of_ne (show k' ≠ g.mEmit r' by womega wb)]
    · simp [metaGhostNext, h]
  have hlt_prev : ∀ r' k', k' < (metaGhostNext g r s.history.length).mEmit r' →
      (r' = r → k' % metaSteps wb ≠ g.mEmit r % metaSteps wb) → k' < g.mEmit r' := by
    intro r' k' hk' hne; by_cases h : r' = r
    · subst h; simp only [metaGhostNext, Function.update_self] at hk'
      have := hne rfl; womega wb
    · simpa [metaGhostNext, h] using hk'
  refine ⟨fun hne l' r₁ r₂ hlt => ?_, fun hne l' r₁ r₂ hlt => ?_,
    fun hne l' r' hlt => ?_, fun hne l' r' hlt => ?_, fun hne l' r' hlt => ?_,
    fun hne l' d s0 k' hlt => ?_, fun hne l' rl sn hlt => ?_,
    fun hne l' rl sn hlt => ?_, fun hne l' rl sn hlt => ?_, fun hne l' d lr hlt => ?_⟩
  · have h0 := hlt_prev r₁ _ hlt (fun _ => by womega wb)
    obtain ⟨h1, h2⟩ := inv.ordPeOpen l' r₁ r₂ h0
    exact ⟨hm_mono r₂ _ h1, by rw [hm_idx r₂ _ h1, hm_idx r₁ _ h0]; exact h2⟩
  · have h0 := hlt_prev r₁ _ hlt (fun _ => by womega wb)
    obtain ⟨h1, h2⟩ := inv.ordPeClose l' r₁ r₂ h0
    exact ⟨hm_mono r₂ _ h1, by rw [hm_idx r₂ _ h1, hm_idx r₁ _ h0]; exact h2⟩
  · have h0 := hlt_prev r' _ hlt (fun _ => by womega wb)
    obtain ⟨h1, h2⟩ := inv.ordGr1M l' r' h0
    exact ⟨h1, by rw [hm_idx r' _ h0]; exact h2⟩
  · have h0 := hlt_prev r' _ hlt (fun _ => by womega wb)
    obtain ⟨h1, h2⟩ := inv.ordGr2M l' r' h0
    exact ⟨h1, by rw [hm_idx r' _ h0]; exact h2⟩
  · have h0 := hlt_prev r' _ hlt (fun _ => by womega wb)
    obtain ⟨h1, h2⟩ := inv.ordGr3M l' r' h0
    exact ⟨h1, by rw [hm_idx r' _ h0]; exact h2⟩
  · have h0 := hlt_prev d _ hlt (fun _ => by
      have hs0 := s0.isLt; have hk0 := k'.isLt
      have hmod : (l' * metaSteps wb + 24 + 2 * s0.val + k'.val) % metaSteps wb = 24 + 2 * s0.val + k'.val := by womega wb
      womega wb)
    obtain ⟨h1, h2⟩ := inv.ordMetaWait l' d s0 k' h0
    exact ⟨h1, by rw [hm_idx d _ h0]; exact h2⟩
  · have h0 := hlt_prev rl _ hlt (fun _ => by have := sn.isLt; womega wb)
    obtain ⟨h1, h2⟩ := inv.ordRelayWait l' rl sn h0
    exact ⟨h1, by rw [hm_idx rl _ h0]; exact h2⟩
  · have h0 := hlt_prev rl _ hlt (fun _ => by womega wb)
    obtain ⟨h1, h2⟩ := inv.ordFwdQuiet0 l' rl sn h0
    exact ⟨h1, by rw [hm_idx rl _ h0]; exact h2⟩
  · have h0 := hlt_prev rl _ hlt (fun _ => by womega wb)
    obtain ⟨h1, h2⟩ := inv.ordFwdQuiet1 l' rl sn h0
    exact ⟨h1, by rw [hm_idx rl _ h0]; exact h2⟩
  · have h0 := hlt_prev d _ hlt (fun _ => by have := lr.isLt; womega wb)
    obtain ⟨h1, h2⟩ := inv.ordFwdWait l' d lr h0
    exact ⟨hm_mono _ _ h1, by rw [hm_idx _ _ h1, hm_idx d _ h0]; exact h2⟩

private theorem push_tagInit_same (wb : Bool) (g : Ghost) (r : Fin 4) (n : Nat)
    (hni : g.pEmit r % 27 ≠ 2 ∧ g.pEmit r % 27 ≠ 3 ∧ g.pEmit r % 27 ≠ 7 ∧ g.pEmit r % 27 ≠ 8)
    (tag : TxTag) :
    tagInitAt wb (pushGhostNext g r n) tag = tagInitAt wb g tag ∧
    (tagInitAt wb g tag = true → tagInitIdxAt wb (pushGhostNext g r n) tag = tagInitIdxAt wb g tag) := by
  have hne : tag.isMeta = false → tag.rank = r → txInitStepAt wb tag ≠ g.pEmit r := by
    intro hm _ heq
    have hmod : txInitStepAt wb tag % 27 = g.pEmit r % 27 := congrArg (· % 27) heq
    cases tag with
    | split _ _ _ | offset _ _ _ | fwd _ _ _ => simp [TxTag.isMeta] at hm
    | data _ _ d =>
      simp only [txInitStepAt] at hmod
      rcases fin2_cases (nodeOf d) with h1 | h1 <;> rcases fin2_cases (localRankOf d) with h2 | h2 <;>
        simp [h1, h2] at hmod <;> womega wb
  constructor
  · unfold tagInitAt; cases hm : tag.isMeta with
    | true => simp [hm, pushGhostNext]
    | false =>
      simp only [hm, Bool.false_eq_true, ↓reduceIte, pushGhostNext]
      by_cases hrk : tag.rank = r
      · rw [decide_eq_decide]
        have hup : Function.update g.pEmit r (g.pEmit r + 1) tag.rank = g.pEmit r + 1 := by rw [hrk, Function.update_self]
        rw [hup, hrk]; have := hne hm hrk; womega wb
      · simp only [Function.update_of_ne hrk]
  · intro hti; unfold tagInitIdxAt; cases hm : tag.isMeta with
    | true => simp [hm, pushGhostNext]
    | false =>
      simp only [hm, Bool.false_eq_true, ↓reduceIte, pushGhostNext]
      by_cases hrk : tag.rank = r
      · simp only [tagInitAt, hm, hrk, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at hti
        rw [hrk, Function.update_self, Function.update_of_ne (by womega wb)]
      · rw [Function.update_of_ne hrk]

private theorem push_pend_same {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s) (r : Fin 4)
    (hni : g.pEmit r % 27 ≠ 2 ∧ g.pEmit r % 27 ≠ 3 ∧ g.pEmit r % 27 ≠ 7 ∧ g.pEmit r % 27 ≠ 8) :
    (∀ o ∈ s.pending, ∃ tag : TxTag, tag.launch < K ∧ tagInitAt wb (pushGhostNext g r s.history.length) tag = true ∧
      g.deliv tag = false ∧ o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧
      o.start = tagInitIdxAt wb (pushGhostNext g r s.history.length) tag ∧ o.values = none) ∧
    (∀ tag : TxTag, tag.launch < K → tagInitAt wb (pushGhostNext g r s.history.length) tag = true →
      g.deliv tag = false →
      ∃ o ∈ s.pending, o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧
        o.start = tagInitIdxAt wb (pushGhostNext g r s.history.length) tag) := by
  have h := push_tagInit_same wb g r s.history.length hni
  exact ⟨fun o ho => by
      obtain ⟨tag, h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingAll o ho
      exact ⟨tag, h1, by rw [(h tag).1]; exact h2, h3, h4, h5, by rw [(h tag).2 h2]; exact h6, h7⟩,
    fun tag h1 h2 h3 => by
      rw [(h tag).1] at h2
      obtain ⟨o, ho, h4, h5, h6⟩ := inv.pendingOfTag tag h1 h2 h3
      exact ⟨o, ho, h4, h5, by rw [(h tag).2 h2]; exact h6⟩⟩

private theorem push_sigWrite_same (wb : Bool) (g : Ghost) (r : Fin 4) (n : Nat)
    (hne : g.pEmit r % 27 ≠ 6 ∧ g.pEmit r % 27 ≠ 11) (r' : Fin 4) (idx : Fin 12) :
    sigWriteCntAt wb (pushGhostNext g r n) r' idx = sigWriteCntAt wb g r' idx := by
  unfold sigWriteCntAt
  by_cases c8 : idx.val < 8
  · rw [dif_pos c8, dif_pos c8]; rfl
  · rw [dif_neg c8, dif_neg c8]
    by_cases c10 : idx.val < 10
    · rw [dif_pos c10, dif_pos c10]
      by_cases hr' : rankOf ⟨idx.val - 8, by womega wb⟩ (localRankOf r') = r
      · simp only [pushGhostNext, hr', Function.update_self, relayBumpCnt_succ]
        have : ¬ (g.pEmit r % 27 = (if nodeOf r' = 0 then 6 else 11)) := by
          rcases fin2_cases (nodeOf r') with h | h <;> simp [h] <;> womega wb
        rw [if_neg this, Nat.add_zero]
      · simp only [pushGhostNext, Function.update_of_ne hr']
    · rw [dif_neg c10, dif_neg c10]; rfl

private theorem push_ord_noTrigger {wb K reach p w L init g s} (inv : FwdInvAt wb K reach p w L init g s) (r : Fin 4) :
    let g' := pushGhostNext g r s.history.length
    (g.pEmit r % 27 ≠ 1 → ∀ l' r', l' * 27 + 1 < g'.pEmit r' →
      l' * metaSteps wb + 14 < g.mEmit r' ∧ g.mEmitIdx r' (l' * metaSteps wb + 14) < g'.pEmitIdx r' (l' * 27 + 1)) ∧
    (g.pEmit r % 27 ≠ 13 → ∀ l' r', l' * 27 + 13 < g'.pEmit r' →
      l' * metaSteps wb + (42 + intraShift wb) < g.mEmit r' ∧ g.mEmitIdx r' (l' * metaSteps wb + (42 + intraShift wb)) < g'.pEmitIdx r' (l' * 27 + 13)) ∧
    (g.pEmit r % 27 ≠ 26 → ∀ l' r', l' * 27 + 26 < g'.pEmit r' →
      l' * metaSteps wb + (55 + intraShift wb) < g.mEmit r' ∧ g.mEmitIdx r' (l' * metaSteps wb + (55 + intraShift wb)) < g'.pEmitIdx r' (l' * 27 + 26)) ∧
    (g.pEmit r % 27 ≠ 5 → ∀ l' (s0 d : Fin 4), nodeOf d = 0 → l' * 27 + 5 < g'.pEmit s0 →
      g.deliv (.data l' s0 d) = true ∧ g.delivIdx (.data l' s0 d) < g'.pEmitIdx s0 (l' * 27 + 5)) ∧
    (g.pEmit r % 27 ≠ 10 → ∀ l' (s0 d : Fin 4), nodeOf d = 1 → l' * 27 + 10 < g'.pEmit s0 →
      g.deliv (.data l' s0 d) = true ∧ g.delivIdx (.data l' s0 d) < g'.pEmitIdx s0 (l' * 27 + 10)) ∧
    ((g.pEmit r % 27 ≠ 14 ∧ g.pEmit r % 27 ≠ 15) → ∀ l' (d : Fin 4) (srcLr : Fin 2),
      l' * 27 + 14 + srcLr.val < g'.pEmit d →
      let rl := rankOf (nodeOf d) srcLr; let st := l' * metaSteps wb + (if localRankOf d = 0 then 37 else 41)
      st < g.mEmit rl ∧ g.mEmitIdx rl st < g'.pEmitIdx d (l' * 27 + 14 + srcLr.val)) ∧
    ((g.pEmit r % 27 < 16 ∨ 24 ≤ g.pEmit r % 27) → ∀ l' (d s0 : Fin 4) (k' : Fin 2),
      l' * 27 + 16 + 2 * s0.val + k'.val < g'.pEmit d →
      g.deliv (metaTag l' s0 d k') = true ∧
      g.delivIdx (metaTag l' s0 d k') < g'.pEmitIdx d (l' * 27 + 16 + 2 * s0.val + k'.val)) := by
  dsimp only
  have hp_idx : ∀ r' k', k' < g.pEmit r' → (pushGhostNext g r s.history.length).pEmitIdx r' k' = g.pEmitIdx r' k' := fun r' k' hk' => by
    by_cases h : r' = r
    · subst h; simp [pushGhostNext, Function.update_of_ne (show k' ≠ g.pEmit r' by womega wb)]
    · simp [pushGhostNext, h]
  have hlt_prev : ∀ r' k', k' < (pushGhostNext g r s.history.length).pEmit r' →
      (r' = r → k' % 27 ≠ g.pEmit r % 27) → k' < g.pEmit r' := by
    intro r' k' hk' hne; by_cases h : r' = r
    · subst h; simp only [pushGhostNext, Function.update_self] at hk'
      have := hne rfl; womega wb
    · simpa [pushGhostNext, h] using hk'
  refine ⟨fun hne l' r' hlt => ?_, fun hne l' r' hlt => ?_, fun hne l' r' hlt => ?_,
    fun hne l' s0 d hnd hlt => ?_, fun hne l' s0 d hnd hlt => ?_, fun hne l' d lr hlt => ?_,
    fun hne l' d s0 k' hlt => ?_⟩
  · have h0 := hlt_prev r' _ hlt (fun _ => by womega wb)
    obtain ⟨h1, h2⟩ := inv.ordGr1P l' r' h0; exact ⟨h1, by rw [hp_idx r' _ h0]; exact h2⟩
  · have h0 := hlt_prev r' _ hlt (fun _ => by womega wb)
    obtain ⟨h1, h2⟩ := inv.ordGr2P l' r' h0; exact ⟨h1, by rw [hp_idx r' _ h0]; exact h2⟩
  · have h0 := hlt_prev r' _ hlt (fun _ => by womega wb)
    obtain ⟨h1, h2⟩ := inv.ordGr3P l' r' h0; exact ⟨h1, by rw [hp_idx r' _ h0]; exact h2⟩
  · have h0 := hlt_prev s0 _ hlt (fun _ => by womega wb)
    obtain ⟨h1, h2⟩ := inv.ordPushQuiet0 l' s0 d hnd h0; exact ⟨h1, by rw [hp_idx s0 _ h0]; exact h2⟩
  · have h0 := hlt_prev s0 _ hlt (fun _ => by womega wb)
    obtain ⟨h1, h2⟩ := inv.ordPushQuiet1 l' s0 d hnd h0; exact ⟨h1, by rw [hp_idx s0 _ h0]; exact h2⟩
  · have h0 := hlt_prev d _ hlt (fun _ => by have := lr.isLt; womega wb)
    obtain ⟨h1, h2⟩ := inv.ordPushFwdWait l' d lr h0; exact ⟨h1, by rw [hp_idx d _ h0]; exact h2⟩
  · have h0 := hlt_prev d _ hlt (fun _ => by
      have hs0 := s0.isLt; have hk0 := k'.isLt
      have hmd : (l' * 27 + 16 + 2 * s0.val + k'.val) % 27 = 16 + 2 * s0.val + k'.val := by womega wb
      womega wb)
    obtain ⟨h1, h2⟩ := inv.ordPushMetaWait l' d s0 k' h0; exact ⟨h1, by rw [hp_idx d _ h0]; exact h2⟩

/-! ### Phase-split `metaCta` and `pushCta` fire step preservation -/

private theorem meta_fire_p0 {wb K reach p w L init g s mem pending v} (hL : IsFwdLaunch wb false K .repaired reach p w L)
    (inv : FwdInvAt wb K reach p w L init g s) (r : Fin 4)
    (hltK : g.mEmit r < K * metaSteps wb) (hsegEq : g.mSeg r = g.mEmit r + 1)
    (hstep : g.mEmit r % metaSteps wb < 16)
    (fire_ : Fire L s.toMachine
      (metaRepStepAt wb p r (g.mEmit r / metaSteps wb) ⟨g.mEmit r % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit mem pending v) :
    FwdInvAt wb K reach p w L init (metaGhostNext g r s.history.length)
      { mem := mem
        history := s.history ++ [.issued (metaCta r)
          (metaRepStepAt wb p r (g.mEmit r / metaSteps wb) ⟨g.mEmit r % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit]
        pending := pending
        pc := Function.update s.pc (metaCta r) (some (.ready (g.mEmit r + 1))) } := by
  have hord := meta_ord_noTrigger inv r
  have hpnd := meta_pend_same inv r (by womega wb)
  have hval := metaStepKindAt_stepValAt wb ⟨g.mEmit r % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩
  have hfire := fire_
  unfold metaRepStepAt metaStepAt metaFlagStep at hfire
  simp only [Bool.false_eq_true, ↓reduceIte] at hfire
  unfold metaStepKindAt at hval
  cases hk : metaStepKind (metaEmbed wb ⟨g.mEmit r % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩) <;>
    rw [hk] at hval hfire <;> simp only [stepValAt] at hval <;> dsimp only [FwdFlags.repaired] at hfire
  case c8Zero idx =>
    simp only [↓reduceIte, mkStep] at hfire
    cases hfire
    have hzeroUpd : ∀ r' idx', sigZeroCntAt wb ((metaGhostNext g r s.history.length).mEmit r') idx' =
        sigZeroCntAt wb (g.mEmit r') idx' + (if r' = r ∧ idx' = idx then 1 else 0) := by
      intro r' idx'; by_cases hr' : r' = r
      · subst hr'; simp only [metaGhostNext, Function.update_self, sigZeroCntAt_succ wb, true_and]
        by_cases hi : idx' = idx
        · subst hi; rw [if_pos rfl, if_pos (by womega wb)]
        · rw [if_neg hi, if_neg (fun heq => hi (Fin.ext (by womega wb)))]
      · simp only [metaGhostNext, Function.update_of_ne hr', hr', false_and, ↓reduceIte, Nat.add_zero]
    have hwrSame := meta_sigWrite_same wb g r s.history.length (by have := idx.isLt; womega wb)
    have hwrGe : g.mEmit r / metaSteps wb ≤ sigWriteCntAt wb g r idx := by
      cases hl0 : g.mEmit r / metaSteps wb with
      | zero => exact Nat.zero_le _
      | succ l0 =>
        have hltK' : l0 < K := by womega wb
        unfold sigWriteCntAt
        by_cases c8 : idx.val < 8
        · rw [dif_pos c8]
          have hd := (inv.ordMetaWait l0 r ⟨idx.val / 2, by womega wb⟩ ⟨idx.val % 2, by womega wb⟩ (by womega wb)).1
          have hlt0 := ((inv.metaDelivEq r ⟨idx.val / 2, by womega wb⟩ ⟨idx.val % 2, by womega wb⟩).2 l0 hltK').mp hd
          womega wb
        · rw [dif_neg c8]
          by_cases c10 : idx.val < 10
          · rw [dif_pos c10]
            have hrw := (inv.ordRelayWait l0 r ⟨idx.val - 8, by womega wb⟩ (by womega wb)).1
            unfold relayBumpCnt
            rcases fin2_cases (nodeOf r) with hnd | hnd <;> simp [hnd] at hrw ⊢ <;> split_ifs <;> womega wb
          · rw [dif_neg c10]
            have hfw := (inv.ordFwdWait l0 r ⟨idx.val - 10, by womega wb⟩ (by womega wb)).1
            unfold fwdBumpCntAt
            rcases fin2_cases (localRankOf r) with hlr | hlr <;> simp [hlr] at hfw ⊢ <;> split_ifs <;> womega wb
    have hz0 : sigZeroCntAt wb (g.mEmit r) idx = g.mEmit r / metaSteps wb := by
      unfold sigZeroCntAt; rw [if_neg (by womega wb), Nat.add_zero]
    have hwrEq : sigWriteCntAt wb g r idx = g.mEmit r / metaSteps wb := by have := inv.sigLockstep r idx; womega wb
    exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
      (hord.1 (by have := idx.isLt; womega wb)) (hord.2.1 (by have := idx.isLt; womega wb))
      (hord.2.2.1 (by have := idx.isLt; womega wb)) (hord.2.2.2.1 (by have := idx.isLt; womega wb))
      (hord.2.2.2.2.1 (by have := idx.isLt; womega wb)) (hord.2.2.2.2.2.1 (by have := idx.isLt; womega wb))
      (hord.2.2.2.2.2.2.1 (by have := idx.isLt; womega wb)) (hord.2.2.2.2.2.2.2.1 (by have := idx.isLt; womega wb))
      (hord.2.2.2.2.2.2.2.2.1 (by have := idx.isLt; womega wb)) (hord.2.2.2.2.2.2.2.2.2 (by have := idx.isLt; womega wb))
      (fun r' idx' => by
        rw [hwrSame, hzeroUpd]; by_cases heq : r' = r ∧ idx' = idx
        · rcases heq with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; womega wb
        · rw [if_neg heq, Nat.add_zero]; exact inv.sigLockstep r' idx')
      (fun r' idx' => by
        rw [hwrSame, hzeroUpd]; rw [hL.cells_eq]
        by_cases heq : r' = r ∧ idx' = idx
        · rcases heq with ⟨rfl, rfl⟩
          simp only [bumpMem, SignalOp.apply, w.read_same, and_self, ↓reduceIte, hz0, hwrEq]
          rw [if_neg (by womega wb), if_neg (by womega wb)]
        · have hne : sigCellOf r' idx' ≠ sigCellOf r idx := fun h => heq (sigCellOf_inj h)
          simp only [bumpMem, SignalOp.apply, w.read_other _ _ _ _ hne, if_neg heq, Nat.add_zero]
          exact inv.memSig r' idx')
      (fun q hq => by rw [hL.cells_eq]; simp only [bumpMem, SignalOp.apply, w.read_other _ _ _ _ (hq r idx)])
  case peOpenBump | buildMetaGr1Bump =>
    (try simp only [↓reduceIte, mkStep, waitMode] at hfire); cases hfire
    exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
      (hord.1 (by womega wb)) (hord.2.1 (by womega wb)) (hord.2.2.1 (by womega wb)) (hord.2.2.2.1 (by womega wb))
      (hord.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.1 (by womega wb))
      (hord.2.2.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.2.2.2 (by womega wb))
      (fun r' idx => by rw [meta_sigWrite_same wb g r _ (by womega wb), meta_sigZero_same wb g r _ (by womega wb)]; exact inv.sigLockstep r' idx)
      (fun r' idx => by rw [meta_sigWrite_same wb g r _ (by womega wb), meta_sigZero_same wb g r _ (by womega wb)]; exact inv.memSig r' idx)
      (fun _ _ => rfl)
  case peOpenWait =>
    simp only [↓reduceIte, mkStep] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      have hge : (2 * (g.mEmit r / metaSteps wb) + 1) * 4 ≤ peBarCountAt wb g := by
        simp only [Machine.count?, peBar, Option.some.injEq] at hcnt'
        change Counter.value _ s.trace peBar = _ at hcnt'
        rw [inv.cntPeBar] at hcnt'; subst hcnt'; exact hsat
      have hall12 : ∀ r₂ : Fin 4, (g.mEmit r / metaSteps wb) * metaSteps wb + 12 < g.mEmit r₂ := by
        intro r₂; by_contra hle
        have hboundAll : ∀ r' : Fin 4, metaPeArrAt wb true (g.mEmit r') ≤ 2 * (g.mEmit r / metaSteps wb) + 1 := by
          intro r'
          have hle13 : g.mEmit r' ≤ (g.mEmit r / metaSteps wb) * metaSteps wb + 13 := by
            by_contra hgt; exact hle (inv.ordPeOpen (g.mEmit r / metaSteps wb) r' r₂ (by womega wb)).1
          unfold metaPeArrAt; split_ifs <;> womega wb
        have hboundR2 : metaPeArrAt wb true (g.mEmit r₂) ≤ 2 * (g.mEmit r / metaSteps wb) := by
          unfold metaPeArrAt; split_ifs <;> womega wb
        have h0 := hboundAll 0; have h1 := hboundAll 1; have h2 := hboundAll 2; have h3 := hboundAll 3
        unfold peBarCountAt at hge
        fin_cases r₂ <;> (try change metaPeArrAt wb true (g.mEmit 0) ≤ _ at hboundR2) <;>
          (try change metaPeArrAt wb true (g.mEmit 1) ≤ _ at hboundR2) <;>
          (try change metaPeArrAt wb true (g.mEmit 2) ≤ _ at hboundR2) <;>
          (try change metaPeArrAt wb true (g.mEmit 3) ≤ _ at hboundR2) <;> womega wb
      exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (fun l' r₁ r₂ hlt => by
          by_cases hnew : r₁ = r ∧ l' = g.mEmit r / metaSteps wb
          · rcases hnew with ⟨rfl, rfl⟩
            have h12 := hall12 r₂
            refine ⟨mEmit_lt_metaGhostNext h12, ?_⟩
            have hidx2 : (metaGhostNext g r₁ s.history.length).mEmitIdx r₂ ((g.mEmit r₁ / metaSteps wb) * metaSteps wb + 12) =
                g.mEmitIdx r₂ ((g.mEmit r₁ / metaSteps wb) * metaSteps wb + 12) := by
              by_cases h : r₂ = r₁
              · subst h; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by womega wb)]
              · simp [metaGhostNext, h]
            rw [hidx2, show (g.mEmit r₁ / metaSteps wb) * metaSteps wb + 13 = g.mEmit r₁ by womega wb]
            simp only [metaGhostNext, Function.update_self]; exact (inv.mEmitAt r₂ _ h12).1
          · have hlt0 : l' * metaSteps wb + 13 < g.mEmit r₁ := by
              by_cases hr1 : r₁ = r
              · subst hr1; simp only [metaGhostNext, Function.update_self] at hlt
                have hneL : l' ≠ g.mEmit r₁ / metaSteps wb := fun hl' => hnew ⟨rfl, hl'⟩; womega wb
              · simpa [metaGhostNext, hr1] using hlt
            obtain ⟨h1, h2⟩ := inv.ordPeOpen l' r₁ r₂ hlt0
            refine ⟨mEmit_lt_metaGhostNext h1, ?_⟩
            have hi1 : (metaGhostNext g r s.history.length).mEmitIdx r₁ (l' * metaSteps wb + 13) = g.mEmitIdx r₁ (l' * metaSteps wb + 13) := by
              by_cases h : r₁ = r
              · subst h; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by womega wb)]
              · simp [metaGhostNext, h]
            have hi2 : (metaGhostNext g r s.history.length).mEmitIdx r₂ (l' * metaSteps wb + 12) = g.mEmitIdx r₂ (l' * metaSteps wb + 12) := by
              by_cases h : r₂ = r
              · subst h; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by womega wb)]
              · simp [metaGhostNext, h]
            rw [hi1, hi2]; exact h2)
        (hord.2.1 (by womega wb)) (hord.2.2.1 (by womega wb)) (hord.2.2.2.1 (by womega wb))
        (hord.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.1 (by womega wb))
        (hord.2.2.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.2.2.2 (by womega wb))
        (fun r' idx => by rw [meta_sigWrite_same wb g r _ (by womega wb), meta_sigZero_same wb g r _ (by womega wb)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [meta_sigWrite_same wb g r _ (by womega wb), meta_sigZero_same wb g r _ (by womega wb)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  case gr1Wait =>
    simp only [mkStep] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      have hge : (3 * (g.mEmit r / metaSteps wb) + 1) * 2 ≤ gridBarCountAt wb g r := by
        simp only [Machine.count?, gridBar, Option.some.injEq] at hcnt'
        change Counter.value _ s.trace (gridBar r) = _ at hcnt'
        rw [inv.cntGridBar r] at hcnt'; subst hcnt'; exact hsat
      have hp0 : (g.mEmit r / metaSteps wb) * 27 + 0 < g.pEmit r := by
        unfold gridBarCountAt metaGridArrAt pushGridArrCore at hge
        rw [show g.mEmit r % metaSteps wb = 15 by womega wb] at hge; split_ifs at hge <;> womega wb
      exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by womega wb)) (hord.2.1 (by womega wb))
        (fun l' r' hlt => by
          by_cases hnew : r' = r ∧ l' = g.mEmit r / metaSteps wb
          · rcases hnew with ⟨rfl, rfl⟩
            refine ⟨hp0, ?_⟩
            rw [show (g.mEmit r' / metaSteps wb) * metaSteps wb + 15 = g.mEmit r' by womega wb]
            simp only [metaGhostNext, Function.update_self]; exact (inv.pEmitAt r' _ hp0).1
          · have hlt0 : l' * metaSteps wb + 15 < g.mEmit r' := by
              by_cases hr' : r' = r
              · subst hr'; simp only [metaGhostNext, Function.update_self] at hlt
                have hneL : l' ≠ g.mEmit r' / metaSteps wb := fun hl' => hnew ⟨rfl, hl'⟩; womega wb
              · simpa [metaGhostNext, hr'] using hlt
            obtain ⟨h1, h2⟩ := inv.ordGr1M l' r' hlt0
            refine ⟨h1, ?_⟩
            by_cases hr' : r' = r
            · subst hr'; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by womega wb)]; exact h2
            · simp [metaGhostNext, hr']; exact h2)
        (hord.2.2.2.1 (by womega wb)) (hord.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.1 (by womega wb))
        (hord.2.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.2.1 (by womega wb))
        (hord.2.2.2.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.2.2.2 (by womega wb))
        (fun r' idx => by rw [meta_sigWrite_same wb g r _ (by womega wb), meta_sigZero_same wb g r _ (by womega wb)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [meta_sigWrite_same wb g r _ (by womega wb), meta_sigZero_same wb g r _ (by womega wb)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  all_goals ((try split_ifs at hval) <;> (try have := ‹Fin 12›.isLt) <;> (try have := ‹Fin 4›.isLt) <;> (try have := ‹Fin 2›.isLt) <;> womega wb)

private theorem meta_fire_p12 {wb K reach p w L init g s mem pending v} (hL : IsFwdLaunch wb false K .repaired reach p w L)
    (inv : FwdInvAt wb K reach p w L init g s) (r : Fin 4)
    (hltK : g.mEmit r < K * metaSteps wb) (hsegEq : g.mSeg r = g.mEmit r + 1)
    (hstep : 16 ≤ g.mEmit r % metaSteps wb ∧ g.mEmit r % metaSteps wb < 34)
    (fire_ : Fire L s.toMachine
      (metaRepStepAt wb p r (g.mEmit r / metaSteps wb) ⟨g.mEmit r % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit mem pending v) :
    FwdInvAt wb K reach p w L init (metaGhostNext g r s.history.length)
      { mem := mem
        history := s.history ++ [.issued (metaCta r)
          (metaRepStepAt wb p r (g.mEmit r / metaSteps wb) ⟨g.mEmit r % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit]
        pending := pending
        pc := Function.update s.pc (metaCta r) (some (.ready (g.mEmit r + 1))) } := by
  have hord := meta_ord_noTrigger inv r
  have hlLt : g.mEmit r / metaSteps wb < K := by womega wb
  have hval := metaStepKindAt_stepValAt wb ⟨g.mEmit r % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩
  have hfire := fire_
  unfold metaRepStepAt metaStepAt metaFlagStep at hfire
  simp only [Bool.false_eq_true, ↓reduceIte] at hfire
  unfold metaStepKindAt at hval
  cases hk : metaStepKind (metaEmbed wb ⟨g.mEmit r % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩) <;>
    rw [hk] at hval hfire <;> simp only [stepValAt] at hval <;> dsimp only [FwdFlags.repaired] at hfire
  case metaPut d k' =>
    rcases fin2_cases k' with rfl | rfl
    · simp only [↓reduceIte, mkStep] at hfire; cases hfire
      have hp := meta_pend_init inv r (tag0 := .split (g.mEmit r / metaSteps wb) r d) hlLt rfl rfl (by simp only [txInitStepAt]; womega wb)
      exact fwdInv_meta_step_lift inv hltK hsegEq hp.1 hp.2.1 hp.2.2
        (hord.1 (by womega wb)) (hord.2.1 (by womega wb)) (hord.2.2.1 (by womega wb)) (hord.2.2.2.1 (by womega wb))
        (hord.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.1 (by have := d.isLt; womega wb))
        (hord.2.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.2.1 (by womega wb))
        (hord.2.2.2.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.2.2.2 (by womega wb))
        (fun r' idx => by rw [meta_sigWrite_same wb g r _ (by womega wb), meta_sigZero_same wb g r _ (by womega wb)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [meta_sigWrite_same wb g r _ (by womega wb), meta_sigZero_same wb g r _ (by womega wb)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
    · simp only [show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte, mkStep] at hfire; cases hfire
      have hp := meta_pend_init inv r (tag0 := .offset (g.mEmit r / metaSteps wb) r d) hlLt rfl rfl (by simp only [txInitStepAt]; womega wb)
      exact fwdInv_meta_step_lift inv hltK hsegEq hp.1 hp.2.1 hp.2.2
        (hord.1 (by womega wb)) (hord.2.1 (by womega wb)) (hord.2.2.1 (by womega wb)) (hord.2.2.2.1 (by womega wb))
        (hord.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.1 (by have := d.isLt; womega wb))
        (hord.2.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.2.1 (by womega wb))
        (hord.2.2.2.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.2.2.2 (by womega wb))
        (fun r' idx => by rw [meta_sigWrite_same wb g r _ (by womega wb), meta_sigZero_same wb g r _ (by womega wb)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [meta_sigWrite_same wb g r _ (by womega wb), meta_sigZero_same wb g r _ (by womega wb)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  case metaWait src k' =>
    simp only [mkStep, waitMode, ↓reduceIte] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      let idx12 : Fin 12 := ⟨src.val * 2 + k'.val, by womega wb⟩
      have hsc : sigCellOf r idx12 = metaSigCell r src k' := sigCellOf_meta r src k'
      have hzEq : sigZeroCntAt wb (g.mEmit r) idx12 = g.mEmit r / metaSteps wb + 1 := by
        unfold sigZeroCntAt; dsimp only [idx12]; rw [if_pos (by womega wb)]
      have hwr : sigWriteCntAt wb g r idx12 = g.mEmit r / metaSteps wb + 1 := by
        have hcell := inv.memSig r idx12; rw [hsc, hzEq] at hcell
        simp only [show g.mEmit r / metaSteps wb + 1 ≠ 0 by womega wb, ↓reduceIte] at hcell
        have hr0 : (s.mem.cell (metaSigCell r src k')).readAs .nat = some _ := hcnt'
        rw [hcell] at hr0; split_ifs at hr0 with heq
        · exact heq
        · cases hr0; simp [Cmp.holds] at hsat
      have hcntEq : g.metaDelivCnt r src k' = g.mEmit r / metaSteps wb + 1 := by
        unfold sigWriteCntAt at hwr; dsimp only [idx12] at hwr; rw [dif_pos (by womega wb)] at hwr
        have h1 : (src.val * 2 + k'.val) / 2 = src.val := by womega wb
        have h2 : (src.val * 2 + k'.val) % 2 = k'.val := by womega wb
        simpa [h1, h2] using hwr
      have hdel : g.deliv (metaTag (g.mEmit r / metaSteps wb) src r k') = true :=
        ((inv.metaDelivEq r src k').2 (g.mEmit r / metaSteps wb) hlLt).mpr (by womega wb)
      have hpnd := meta_pend_same inv r (by have := src.isLt; have := k'.isLt; womega wb)
      exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by womega wb)) (hord.2.1 (by womega wb)) (hord.2.2.1 (by womega wb)) (hord.2.2.2.1 (by womega wb))
        (hord.2.2.2.2.1 (by womega wb))
        (fun l' d s0 k0 hlt => by
          have hval' : 24 + 2 * src.val + k'.val = g.mEmit r % metaSteps wb := hval
          by_cases hnew : d = r ∧ l' = g.mEmit r / metaSteps wb ∧ s0 = src ∧ k0 = k'
          · rcases hnew with ⟨rfl, rfl, rfl, rfl⟩
            refine ⟨hdel, ?_⟩
            rw [show (g.mEmit d / metaSteps wb) * metaSteps wb + 24 + 2 * s0.val + k0.val = g.mEmit d by womega wb]
            simp only [metaGhostNext, Function.update_self]; exact (inv.delivAt _ hdel).2.2.1
          · have hlt0 : l' * metaSteps wb + 24 + 2 * s0.val + k0.val < g.mEmit d := by
              by_cases hd : d = r
              · subst hd; simp only [metaGhostNext, Function.update_self] at hlt
                have hne : l' * metaSteps wb + 24 + 2 * s0.val + k0.val ≠ g.mEmit d := by
                  intro heq; apply hnew
                  have := s0.isLt; have := k0.isLt; have := src.isLt; have := k'.isLt
                  have hm1 : (l' * metaSteps wb + 24 + 2 * s0.val + k0.val) % metaSteps wb = 24 + 2 * s0.val + k0.val := by womega wb
                  exact ⟨rfl, by womega wb, Fin.ext (by womega wb), Fin.ext (by womega wb)⟩
                womega wb
              · simpa [metaGhostNext, hd] using hlt
            obtain ⟨h1, h2⟩ := inv.ordMetaWait l' d s0 k0 hlt0
            refine ⟨h1, ?_⟩
            by_cases hd : d = r
            · subst hd; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by womega wb)]; exact h2
            · simp [metaGhostNext, hd]; exact h2)
        (hord.2.2.2.2.2.2.1 (by have := src.isLt; have := k'.isLt; womega wb))
        (hord.2.2.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.2.2.1 (by womega wb))
        (hord.2.2.2.2.2.2.2.2.2 (by womega wb))
        (fun r' idx => by rw [meta_sigWrite_same wb g r _ (by womega wb), meta_sigZero_same wb g r _ (by womega wb)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [meta_sigWrite_same wb g r _ (by womega wb), meta_sigZero_same wb g r _ (by womega wb)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  case computeOutRelayWait0 =>
    simp only [waitMode, ↓reduceIte] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      let idx12 : Fin 12 := ⟨8, by decide⟩
      have hsc : sigCellOf r idx12 = relaySigCell r 0 := sigCellOf_relay r 0
      have hzEq : sigZeroCntAt wb (g.mEmit r) idx12 = g.mEmit r / metaSteps wb + 1 := by
        unfold sigZeroCntAt; dsimp only [idx12]; rw [if_pos (by womega wb)]
      have hwr : sigWriteCntAt wb g r idx12 = g.mEmit r / metaSteps wb + 1 := by
        have hcell := inv.memSig r idx12; rw [hsc, hzEq] at hcell
        simp only [show g.mEmit r / metaSteps wb + 1 ≠ 0 by womega wb, ↓reduceIte] at hcell
        have hr0 : (s.mem.cell (relaySigCell r 0)).readAs .nat = some _ := hcnt'
        rw [hcell] at hr0; split_ifs at hr0 with heq
        · exact heq
        · cases hr0; simp [Cmp.holds] at hsat
      have hpLt : (g.mEmit r / metaSteps wb) * 27 + (if nodeOf r = 0 then 6 else 11) < g.pEmit (rankOf 0 (localRankOf r)) := by
        unfold sigWriteCntAt relayBumpCnt at hwr; dsimp only [idx12] at hwr
        rw [dif_neg (by womega wb), dif_pos (by womega wb)] at hwr
        rcases fin2_cases (nodeOf r) with hnd | hnd <;> simp [hnd] at hwr ⊢ <;> split_ifs at hwr <;> womega wb
      have hpnd := meta_pend_same inv r (by womega wb)
      exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by womega wb)) (hord.2.1 (by womega wb)) (hord.2.2.1 (by womega wb)) (hord.2.2.2.1 (by womega wb))
        (hord.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.1 (by womega wb))
        (fun l' rl sn hlt => by
          by_cases hnew : rl = r ∧ l' = g.mEmit r / metaSteps wb ∧ sn = 0
          · rcases hnew with ⟨rfl, rfl, rfl⟩
            refine ⟨hpLt, ?_⟩
            rw [show (g.mEmit rl / metaSteps wb) * metaSteps wb + 32 + (0 : Fin 2).val = g.mEmit rl by womega wb]
            simp only [metaGhostNext, Function.update_self]; exact (inv.pEmitAt _ _ hpLt).1
          · have hlt0 : l' * metaSteps wb + 32 + sn.val < g.mEmit rl := by
              by_cases hrl : rl = r
              · subst hrl; simp only [metaGhostNext, Function.update_self] at hlt
                have hne : l' * metaSteps wb + 32 + sn.val ≠ g.mEmit rl := by
                  intro heq; apply hnew; exact ⟨rfl, by womega wb, Fin.ext (by have := sn.isLt; womega wb)⟩
                womega wb
              · simpa [metaGhostNext, hrl] using hlt
            obtain ⟨h1, h2⟩ := inv.ordRelayWait l' rl sn hlt0
            refine ⟨h1, ?_⟩
            by_cases hrl : rl = r
            · subst hrl; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by womega wb)]; exact h2
            · simp [metaGhostNext, hrl]; exact h2)
        (hord.2.2.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.2.2.2 (by womega wb))
        (fun r' idx => by rw [meta_sigWrite_same wb g r _ (by womega wb), meta_sigZero_same wb g r _ (by womega wb)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [meta_sigWrite_same wb g r _ (by womega wb), meta_sigZero_same wb g r _ (by womega wb)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  case relayWait1 =>
    simp only [mkStep, waitMode, ↓reduceIte] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      let idx12 : Fin 12 := ⟨9, by decide⟩
      have hsc : sigCellOf r idx12 = relaySigCell r 1 := sigCellOf_relay r 1
      have hzEq : sigZeroCntAt wb (g.mEmit r) idx12 = g.mEmit r / metaSteps wb + 1 := by
        unfold sigZeroCntAt; dsimp only [idx12]; rw [if_pos (by womega wb)]
      have hwr : sigWriteCntAt wb g r idx12 = g.mEmit r / metaSteps wb + 1 := by
        have hcell := inv.memSig r idx12; rw [hsc, hzEq] at hcell
        simp only [show g.mEmit r / metaSteps wb + 1 ≠ 0 by womega wb, ↓reduceIte] at hcell
        have hr0 : (s.mem.cell (relaySigCell r 1)).readAs .nat = some _ := hcnt'
        rw [hcell] at hr0; split_ifs at hr0 with heq
        · exact heq
        · cases hr0; simp [Cmp.holds] at hsat
      have hpLt : (g.mEmit r / metaSteps wb) * 27 + (if nodeOf r = 0 then 6 else 11) < g.pEmit (rankOf 1 (localRankOf r)) := by
        unfold sigWriteCntAt relayBumpCnt at hwr; dsimp only [idx12] at hwr
        rw [dif_neg (by womega wb), dif_pos (by womega wb)] at hwr
        rcases fin2_cases (nodeOf r) with hnd | hnd <;> simp [hnd] at hwr ⊢ <;> split_ifs at hwr <;> womega wb
      have hpnd := meta_pend_same inv r (by womega wb)
      exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by womega wb)) (hord.2.1 (by womega wb)) (hord.2.2.1 (by womega wb)) (hord.2.2.2.1 (by womega wb))
        (hord.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.1 (by womega wb))
        (fun l' rl sn hlt => by
          by_cases hnew : rl = r ∧ l' = g.mEmit r / metaSteps wb ∧ sn = 1
          · rcases hnew with ⟨rfl, rfl, rfl⟩
            refine ⟨hpLt, ?_⟩
            rw [show (g.mEmit rl / metaSteps wb) * metaSteps wb + 32 + (1 : Fin 2).val = g.mEmit rl by womega wb]
            simp only [metaGhostNext, Function.update_self]; exact (inv.pEmitAt _ _ hpLt).1
          · have hlt0 : l' * metaSteps wb + 32 + sn.val < g.mEmit rl := by
              by_cases hrl : rl = r
              · subst hrl; simp only [metaGhostNext, Function.update_self] at hlt
                have hne : l' * metaSteps wb + 32 + sn.val ≠ g.mEmit rl := by
                  intro heq; apply hnew; exact ⟨rfl, by womega wb, Fin.ext (by have := sn.isLt; womega wb)⟩
                womega wb
              · simpa [metaGhostNext, hrl] using hlt
            obtain ⟨h1, h2⟩ := inv.ordRelayWait l' rl sn hlt0
            refine ⟨h1, ?_⟩
            by_cases hrl : rl = r
            · subst hrl; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by womega wb)]; exact h2
            · simp [metaGhostNext, hrl]; exact h2)
        (hord.2.2.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.2.2.2 (by womega wb))
        (fun r' idx => by rw [meta_sigWrite_same wb g r _ (by womega wb), meta_sigZero_same wb g r _ (by womega wb)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [meta_sigWrite_same wb g r _ (by womega wb), meta_sigZero_same wb g r _ (by womega wb)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  all_goals ((try split_ifs at hval) <;> (try have := ‹Fin 12›.isLt) <;> (try have := ‹Fin 2›.isLt) <;> womega wb)

private theorem meta_fire_p3 {wb K reach p w L init g s mem pending v} (hL : IsFwdLaunch wb false K .repaired reach p w L)
    (inv : FwdInvAt wb K reach p w L init g s) (r : Fin 4)
    (hltK : g.mEmit r < K * metaSteps wb) (hsegEq : g.mSeg r = g.mEmit r + 1)
    (hstep : 34 ≤ g.mEmit r % metaSteps wb ∧ g.mEmit r % metaSteps wb < 42)
    (fire_ : Fire L s.toMachine
      (metaRepStepAt wb p r (g.mEmit r / metaSteps wb) ⟨g.mEmit r % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit mem pending v) :
    FwdInvAt wb K reach p w L init (metaGhostNext g r s.history.length)
      { mem := mem
        history := s.history ++ [.issued (metaCta r)
          (metaRepStepAt wb p r (g.mEmit r / metaSteps wb) ⟨g.mEmit r % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit]
        pending := pending
        pc := Function.update s.pc (metaCta r) (some (.ready (g.mEmit r + 1))) } := by
  have hord := meta_ord_noTrigger inv r
  have hlLt : g.mEmit r / metaSteps wb < K := by womega wb
  have hval := metaStepKindAt_stepValAt wb ⟨g.mEmit r % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩
  have hfire := fire_
  unfold metaRepStepAt metaStepAt metaFlagStep at hfire
  simp only [Bool.false_eq_true, ↓reduceIte] at hfire
  unfold metaStepKindAt at hval
  cases hk : metaStepKind (metaEmbed wb ⟨g.mEmit r % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩) <;>
    rw [hk] at hval hfire <;> simp only [stepValAt] at hval <;> dsimp only [FwdFlags.repaired] at hfire
  case fwdPut sn dLr =>
    simp only [mkStep] at hfire; cases hfire
    have hmodNe : g.mEmit r % metaSteps wb ≠ 36 ∧ g.mEmit r % metaSteps wb ≠ 37 ∧ g.mEmit r % metaSteps wb ≠ 40 ∧ g.mEmit r % metaSteps wb ≠ 41 := by
      rcases fin2_cases dLr with rfl | rfl <;> rcases fin2_cases sn with rfl | rfl <;> simp at hval <;> womega wb
    have htagRank : (TxTag.fwd (g.mEmit r / metaSteps wb) (rankOf sn (localRankOf r)) (rankOf (nodeOf r) dLr)).rank = r := by
      simp [TxTag.rank, relayOf]
    have htagStep : txInitStepAt wb (TxTag.fwd (g.mEmit r / metaSteps wb) (rankOf sn (localRankOf r)) (rankOf (nodeOf r) dLr)) = g.mEmit r := by
      simp only [txInitStepAt, localRankOf_rankOf, nodeOf_rankOf]
      rcases fin2_cases dLr with rfl | rfl <;> simp at hval ⊢ <;> womega wb
    have hp := meta_pend_init inv r (tag0 := .fwd (g.mEmit r / metaSteps wb) (rankOf sn (localRankOf r)) (rankOf (nodeOf r) dLr)) hlLt rfl htagRank htagStep
    exact fwdInv_meta_step_lift inv hltK hsegEq hp.1 hp.2.1 hp.2.2
      (hord.1 (by womega wb)) (hord.2.1 (by womega wb)) (hord.2.2.1 (by womega wb)) (hord.2.2.2.1 (by womega wb))
      (hord.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.1 (by womega wb))
      (hord.2.2.2.2.2.2.2.1 hmodNe.1) (hord.2.2.2.2.2.2.2.2.1 hmodNe.2.2.1) (hord.2.2.2.2.2.2.2.2.2 (by womega wb))
      (fun r' idx => by rw [meta_sigWrite_same wb g r _ ⟨hmodNe.2.1, hmodNe.2.2.2⟩, meta_sigZero_same wb g r _ (by womega wb)]; exact inv.sigLockstep r' idx)
      (fun r' idx => by rw [meta_sigWrite_same wb g r _ ⟨hmodNe.2.1, hmodNe.2.2.2⟩, meta_sigZero_same wb g r _ (by womega wb)]; exact inv.memSig r' idx)
      (fun _ _ => rfl)
  case fwdQuiet dLr =>
    simp only [↓reduceIte, mkStep] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      have hge : 4 * (g.mEmit r / metaSteps wb) + (if dLr = 0 then 2 else 4) ≤ g.fwdDelivCnt r := by
        simp only [Machine.count?, Option.some.injEq] at hcnt'
        change Counter.value _ s.trace (.delivered (metaCta r)) = _ at hcnt'
        rw [inv.cntFwdDeliv r] at hcnt'; subst hcnt'; exact hsat
      rcases fin2_cases dLr with rfl | rfl
      · simp only [↓reduceIte] at hval hge
        have hle := fwdDelivSum_le_at inv (rl := r) hlLt (by womega wb)
        dsimp only at hle
        have hnotD1 : ∀ sn : Fin 2, g.deliv (.fwd (g.mEmit r / metaSteps wb) (rankOf sn (localRankOf r)) (rankOf (nodeOf r) 1)) = false := by
          intro sn; cases hd : g.deliv (.fwd (g.mEmit r / metaSteps wb) (rankOf sn (localRankOf r)) (rankOf (nodeOf r) 1)) with
          | false => rfl
          | true =>
            have hi := (inv.delivAt _ hd).2.1
            simp only [tagInitAt, TxTag.isMeta, TxTag.rank, txInitStepAt, relayOf,
              nodeOf_rankOf, localRankOf_rankOf, rankOf_node_local, show (1 : Fin 2) ≠ 0 by decide,
              ↓reduceIte, decide_eq_true_eq] at hi; womega wb
        rw [hnotD1 0, hnotD1 1] at hle
        have hdel0 : ∀ sn : Fin 2, g.deliv (.fwd (g.mEmit r / metaSteps wb) (rankOf sn (localRankOf r)) (rankOf (nodeOf r) 0)) = true := by
          intro sn; rcases fin2_cases sn with rfl | rfl <;>
            (cases h0 : g.deliv (.fwd (g.mEmit r / metaSteps wb) (rankOf 0 (localRankOf r)) (rankOf (nodeOf r) 0)) <;>
             cases h1 : g.deliv (.fwd (g.mEmit r / metaSteps wb) (rankOf 1 (localRankOf r)) (rankOf (nodeOf r) 0)) <;>
             simp [h0, h1, b2n] at hle ⊢ <;> womega wb)
        have hpnd := meta_pend_same inv r (by womega wb)
        exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
          (hord.1 (by womega wb)) (hord.2.1 (by womega wb)) (hord.2.2.1 (by womega wb)) (hord.2.2.2.1 (by womega wb))
          (hord.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.1 (by womega wb))
          (fun l' rl sn hlt => by
            by_cases hnew : rl = r ∧ l' = g.mEmit r / metaSteps wb
            · rcases hnew with ⟨rfl, rfl⟩
              refine ⟨hdel0 sn, ?_⟩
              rw [show (g.mEmit rl / metaSteps wb) * metaSteps wb + 36 = g.mEmit rl by womega wb]
              simp only [metaGhostNext, Function.update_self]; exact (inv.delivAt _ (hdel0 sn)).2.2.1
            · have hlt0 : l' * metaSteps wb + 36 < g.mEmit rl := by
                by_cases hrl : rl = r
                · subst hrl; simp only [metaGhostNext, Function.update_self] at hlt
                  have hneL : l' ≠ g.mEmit rl / metaSteps wb := fun hl' => hnew ⟨rfl, hl'⟩; womega wb
                · simpa [metaGhostNext, hrl] using hlt
              obtain ⟨h1, h2⟩ := inv.ordFwdQuiet0 l' rl sn hlt0
              refine ⟨h1, ?_⟩
              by_cases hrl : rl = r
              · subst hrl; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by womega wb)]; exact h2
              · simp [metaGhostNext, hrl]; exact h2)
          (hord.2.2.2.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.2.2.2 (by womega wb))
          (fun r' idx => by rw [meta_sigWrite_same wb g r _ (by womega wb), meta_sigZero_same wb g r _ (by womega wb)]; exact inv.sigLockstep r' idx)
          (fun r' idx => by rw [meta_sigWrite_same wb g r _ (by womega wb), meta_sigZero_same wb g r _ (by womega wb)]; exact inv.memSig r' idx)
          (fun _ _ => rfl)
      · simp only [show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hval hge
        have hle := fwdDelivSum_le_at inv (rl := r) hlLt (by womega wb)
        dsimp only at hle
        have hdel1 : ∀ sn : Fin 2, g.deliv (.fwd (g.mEmit r / metaSteps wb) (rankOf sn (localRankOf r)) (rankOf (nodeOf r) 1)) = true := by
          intro sn; rcases fin2_cases sn with rfl | rfl <;>
            (cases h0 : g.deliv (.fwd (g.mEmit r / metaSteps wb) (rankOf 0 (localRankOf r)) (rankOf (nodeOf r) 0)) <;>
             cases h1 : g.deliv (.fwd (g.mEmit r / metaSteps wb) (rankOf 1 (localRankOf r)) (rankOf (nodeOf r) 0)) <;>
             cases h2 : g.deliv (.fwd (g.mEmit r / metaSteps wb) (rankOf 0 (localRankOf r)) (rankOf (nodeOf r) 1)) <;>
             cases h3 : g.deliv (.fwd (g.mEmit r / metaSteps wb) (rankOf 1 (localRankOf r)) (rankOf (nodeOf r) 1)) <;>
             simp [h0, h1, h2, h3, b2n] at hle ⊢ <;> womega wb)
        have hpnd := meta_pend_same inv r (by womega wb)
        exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
          (hord.1 (by womega wb)) (hord.2.1 (by womega wb)) (hord.2.2.1 (by womega wb)) (hord.2.2.2.1 (by womega wb))
          (hord.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.1 (by womega wb))
          (hord.2.2.2.2.2.2.2.1 (by womega wb))
          (fun l' rl sn hlt => by
            by_cases hnew : rl = r ∧ l' = g.mEmit r / metaSteps wb
            · rcases hnew with ⟨rfl, rfl⟩
              refine ⟨hdel1 sn, ?_⟩
              rw [show (g.mEmit rl / metaSteps wb) * metaSteps wb + 40 = g.mEmit rl by womega wb]
              simp only [metaGhostNext, Function.update_self]; exact (inv.delivAt _ (hdel1 sn)).2.2.1
            · have hlt0 : l' * metaSteps wb + 40 < g.mEmit rl := by
                by_cases hrl : rl = r
                · subst hrl; simp only [metaGhostNext, Function.update_self] at hlt
                  have hneL : l' ≠ g.mEmit rl / metaSteps wb := fun hl' => hnew ⟨rfl, hl'⟩; womega wb
                · simpa [metaGhostNext, hrl] using hlt
              obtain ⟨h1, h2⟩ := inv.ordFwdQuiet1 l' rl sn hlt0
              refine ⟨h1, ?_⟩
              by_cases hrl : rl = r
              · subst hrl; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by womega wb)]; exact h2
              · simp [metaGhostNext, hrl]; exact h2)
          (hord.2.2.2.2.2.2.2.2.2 (by womega wb))
          (fun r' idx => by rw [meta_sigWrite_same wb g r _ (by womega wb), meta_sigZero_same wb g r _ (by womega wb)]; exact inv.sigLockstep r' idx)
          (fun r' idx => by rw [meta_sigWrite_same wb g r _ (by womega wb), meta_sigZero_same wb g r _ (by womega wb)]; exact inv.memSig r' idx)
          (fun _ _ => rfl)
  case fwdSig dLr =>
    simp only [mkStep] at hfire
    cases hfire with
    | bump _ _ old hcnt' =>
      let d := rankOf (nodeOf r) dLr
      let idx12 : Fin 12 := ⟨10 + (localRankOf r).val, by womega wb⟩
      have hsc : sigCellOf d idx12 = fwdSigCell d (localRankOf r) := sigCellOf_fwd d (localRankOf r)
      have hmodVal : g.mEmit r % metaSteps wb = if dLr = 0 then 37 else 41 := hval.symm
      have hmodNe : g.mEmit r % metaSteps wb ≠ 34 ∧ g.mEmit r % metaSteps wb ≠ 35 ∧ g.mEmit r % metaSteps wb ≠ 36 ∧
          g.mEmit r % metaSteps wb ≠ 38 ∧ g.mEmit r % metaSteps wb ≠ 39 ∧ g.mEmit r % metaSteps wb ≠ 40 := by
        rcases fin2_cases dLr with rfl | rfl <;> simp at hmodVal <;> womega wb
      have hpe : (g.mEmit r / metaSteps wb) * metaSteps wb + 12 < g.mEmit d := (inv.ordPeOpen (g.mEmit r / metaSteps wb) r d (by womega wb)).1
      have hwr0 : sigWriteCntAt wb g d idx12 = g.mEmit r / metaSteps wb := by
        unfold sigWriteCntAt fwdBumpCntAt; dsimp only [idx12]
        rw [dif_neg (by womega wb), dif_neg (by womega wb)]
        have h1 : (⟨10 + (localRankOf r).val - 10, by womega wb⟩ : Fin 2) = localRankOf r := Fin.ext (by dsimp only; womega wb)
        have h2 : rankOf (nodeOf d) ⟨10 + (localRankOf r).val - 10, by womega wb⟩ = r := by rw [h1]; simp [d]
        have h3 : localRankOf d = dLr := by simp [d]
        rw [h2, h3]; rcases fin2_cases dLr with rfl | rfl <;> simp at hmodVal ⊢ <;> womega wb
      have hzGe : g.mEmit r / metaSteps wb + 1 ≤ sigZeroCntAt wb (g.mEmit d) idx12 := by
        unfold sigZeroCntAt; dsimp only [idx12]; split_ifs <;> womega wb
      have hzEq : sigZeroCntAt wb (g.mEmit d) idx12 = g.mEmit r / metaSteps wb + 1 := by
        have := inv.sigLockstep d idx12; womega wb
      have hcell := inv.memSig d idx12; rw [hsc, hzEq, hwr0] at hcell
      simp only [show g.mEmit r / metaSteps wb + 1 ≠ 0 by womega wb, show g.mEmit r / metaSteps wb ≠ g.mEmit r / metaSteps wb + 1 by womega wb, ↓reduceIte] at hcell
      have hold0 : old = 0 := by
        have hr0 := hcnt' rfl
        change (s.mem.cell (fwdSigCell d (localRankOf r))).readAs .nat = some _ at hr0
        rw [hcell] at hr0; cases hr0; rfl
      have hzeroSame := meta_sigZero_same wb g r s.history.length (by womega wb)
      have hwrUpd : ∀ r' idx', sigWriteCntAt wb (metaGhostNext g r s.history.length) r' idx' =
          sigWriteCntAt wb g r' idx' + (if r' = d ∧ idx' = idx12 then 1 else 0) := by
        intro r' idx'; unfold sigWriteCntAt
        by_cases c8 : idx'.val < 8
        · rw [dif_pos c8, dif_pos c8]
          have hne : ¬ (r' = d ∧ idx' = idx12) := by rintro ⟨_, rfl⟩; dsimp only [idx12] at c8; womega wb
          rw [if_neg hne, Nat.add_zero]; rfl
        · rw [dif_neg c8, dif_neg c8]
          by_cases c10 : idx'.val < 10
          · rw [dif_pos c10, dif_pos c10]
            have hne : ¬ (r' = d ∧ idx' = idx12) := by rintro ⟨_, rfl⟩; dsimp only [idx12] at c10; womega wb
            rw [if_neg hne, Nat.add_zero]; rfl
          · rw [dif_neg c10, dif_neg c10]
            by_cases hr' : rankOf (nodeOf r') ⟨idx'.val - 10, by womega wb⟩ = r
            · simp only [metaGhostNext, hr', Function.update_self, fwdBumpCntAt_succ wb]
              by_cases heq : r' = d ∧ idx' = idx12
              · rcases heq with ⟨rfl, rfl⟩
                have h3 : localRankOf d = dLr := by simp [d]
                rw [h3, if_pos hmodVal, if_pos ⟨rfl, rfl⟩]
              · rw [if_neg heq, Nat.add_zero, if_neg (by
                  intro hmatch; apply heq
                  have hnr : nodeOf r' = nodeOf r := by have := congrArg nodeOf hr'; simpa using this
                  have hlr : (⟨idx'.val - 10, by womega wb⟩ : Fin 2) = localRankOf r := by have := congrArg localRankOf hr'; simpa using this
                  have hdlr : localRankOf r' = dLr := by
                    rcases fin2_cases dLr with rfl | rfl <;> rcases fin2_cases (localRankOf r') with hlr' | hlr' <;>
                      simp [hlr'] at hmodVal hmatch ⊢ <;> womega wb
                  exact ⟨by rw [← rankOf_node_local r', hnr, hdlr], Fin.ext (by have := congrArg Fin.val hlr; simp [idx12] at this ⊢; womega wb)⟩), Nat.add_zero]
            · simp only [metaGhostNext, Function.update_of_ne hr']
              rw [if_neg (by
                rintro ⟨rfl, rfl⟩; apply hr'
                have h1 : (⟨idx12.val - 10, by womega wb⟩ : Fin 2) = localRankOf r := Fin.ext (by simp [idx12])
                rw [h1]; simp [d]), Nat.add_zero]
      have hpnd := meta_pend_same inv r (by womega wb)
      exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by womega wb)) (hord.2.1 (by womega wb)) (hord.2.2.1 (by womega wb)) (hord.2.2.2.1 (by womega wb))
        (hord.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.1 (by womega wb))
        (hord.2.2.2.2.2.2.2.1 hmodNe.2.2.1) (hord.2.2.2.2.2.2.2.2.1 hmodNe.2.2.2.2.2) (hord.2.2.2.2.2.2.2.2.2 (by womega wb))
        (fun r' idx' => by
          rw [hzeroSame, hwrUpd]; by_cases heq : r' = d ∧ idx' = idx12
          · rcases heq with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; rw [hzEq, hwr0]; womega wb
          · rw [if_neg heq, Nat.add_zero]; exact inv.sigLockstep r' idx')
        (fun r' idx' => by
          rw [hzeroSame, hwrUpd]; rw [hL.cells_eq]
          by_cases heq : r' = d ∧ idx' = idx12
          · rcases heq with ⟨rfl, rfl⟩
            rw [hsc]; simp [bumpMem, hold0, SignalOp.apply, w.read_same, hzEq, hwr0, d]
          · have hne : sigCellOf r' idx' ≠ fwdSigCell (rankOf (nodeOf r) dLr) (localRankOf r) := by
              change sigCellOf r' idx' ≠ fwdSigCell d (localRankOf r)
              rw [← hsc]; exact fun h => heq (sigCellOf_inj h)
            simp only [bumpMem, SignalOp.apply, if_neg heq, Nat.add_zero]
            rw [w.read_other _ _ _ _ hne]
            exact inv.memSig r' idx')
        (fun q hq => by
          rw [hL.cells_eq]; simp only [bumpMem, SignalOp.apply]
          have hne : q ≠ fwdSigCell (rankOf (nodeOf r) dLr) (localRankOf r) := by
            change q ≠ fwdSigCell d (localRankOf r); rw [← hsc]; exact hq d idx12
          rw [w.read_other _ _ _ _ hne])
  all_goals ((try split_ifs at hval) <;> (try have := ‹Fin 12›.isLt) <;> (try have := ‹Fin 4›.isLt) <;> (try have := ‹Fin 2›.isLt) <;> womega wb)

private theorem meta_fire_p4 {wb K reach p w L init g s mem pending v} (hL : IsFwdLaunch wb false K .repaired reach p w L)
    (inv : FwdInvAt wb K reach p w L init g s) (r : Fin 4)
    (hltK : g.mEmit r < K * metaSteps wb) (hsegEq : g.mSeg r = g.mEmit r + 1)
    (hstep : 42 ≤ g.mEmit r % metaSteps wb)
    (fire_ : Fire L s.toMachine
      (metaRepStepAt wb p r (g.mEmit r / metaSteps wb) ⟨g.mEmit r % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit mem pending v) :
    FwdInvAt wb K reach p w L init (metaGhostNext g r s.history.length)
      { mem := mem
        history := s.history ++ [.issued (metaCta r)
          (metaRepStepAt wb p r (g.mEmit r / metaSteps wb) ⟨g.mEmit r % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩).emit]
        pending := pending
        pc := Function.update s.pc (metaCta r) (some (.ready (g.mEmit r + 1))) } := by
  have hord := meta_ord_noTrigger inv r
  have hpnd := meta_pend_same inv r (by womega wb)
  have hval := metaStepKindAt_stepValAt wb ⟨g.mEmit r % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩
  have hfire := fire_
  unfold metaRepStepAt metaStepAt metaFlagStep at hfire
  simp only [Bool.false_eq_true, ↓reduceIte] at hfire
  unfold metaStepKindAt at hval
  cases hk : metaStepKind (metaEmbed wb ⟨g.mEmit r % metaSteps wb, Nat.mod_lt _ (metaSteps_pos wb)⟩) <;>
    rw [hk] at hval hfire <;> simp only [stepValAt] at hval <;> dsimp only [FwdFlags.repaired] at hfire
  case intraBarBump =>
    have hwt : wb = true := metaStepKindAt_eq_intraBarBump_imp hk; subst hwt
    simp only [mkStep] at hfire; cases hfire
    exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
      (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega)) (hord.2.2.2.1 (by omega))
      (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.1 (by omega))
      (hord.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.2 (by omega))
      (fun r' idx => by rw [meta_sigWrite_same true g r _ (by omega), meta_sigZero_same true g r _ (by omega)]; exact inv.sigLockstep r' idx)
      (fun r' idx => by rw [meta_sigWrite_same true g r _ (by omega), meta_sigZero_same true g r _ (by omega)]; exact inv.memSig r' idx)
      (fun _ _ => rfl)
  case intraBarWait =>
    have hwt : wb = true := metaStepKindAt_eq_intraBarWait_imp hk; subst hwt
    simp only [mkStep] at hfire; cases hfire
    exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
      (hord.1 (by omega)) (hord.2.1 (by simp only [metaSteps_true, intraShift_true] at *; omega))
      (hord.2.2.1 (by omega)) (hord.2.2.2.1 (by simp only [metaSteps_true, intraShift_true] at *; omega))
      (hord.2.2.2.2.1 (by simp only [metaSteps_true, intraShift_true] at *; omega)) (hord.2.2.2.2.2.1 (by omega))
      (hord.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.1 (by omega))
      (hord.2.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.2 (by simp only [metaSteps_true, intraShift_true] at *; omega))
      (fun r' idx => by rw [meta_sigWrite_same true g r _ (by omega), meta_sigZero_same true g r _ (by omega)]; exact inv.sigLockstep r' idx)
      (fun r' idx => by rw [meta_sigWrite_same true g r _ (by omega), meta_sigZero_same true g r _ (by omega)]; exact inv.memSig r' idx)
      (fun _ _ => rfl)
  case c14MetaWait | gr2Bump | localCopy0C7Quiet | gr3Bump | peCloseBump =>
    (try simp only [↓reduceIte, mkStep, waitMode] at hfire); cases hfire
    exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
      (hord.1 (by womega wb)) (hord.2.1 (by womega wb)) (hord.2.2.1 (by womega wb)) (hord.2.2.2.1 (by womega wb))
      (hord.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.1 (by womega wb))
      (hord.2.2.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.2.2.2 (by womega wb))
      (fun r' idx => by rw [meta_sigWrite_same wb g r _ (by womega wb), meta_sigZero_same wb g r _ (by womega wb)]; exact inv.sigLockstep r' idx)
      (fun r' idx => by rw [meta_sigWrite_same wb g r _ (by womega wb), meta_sigZero_same wb g r _ (by womega wb)]; exact inv.memSig r' idx)
      (fun _ _ => rfl)
  case gr2Wait =>
    simp only [mkStep] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      have hge : (3 * (g.mEmit r / metaSteps wb) + 2) * 2 ≤ gridBarCountAt wb g r := by
        simp only [Machine.count?, gridBar, Option.some.injEq] at hcnt'
        change Counter.value _ s.trace (gridBar r) = _ at hcnt'
        rw [inv.cntGridBar r] at hcnt'; subst hcnt'; exact hsat
      have hp12 : (g.mEmit r / metaSteps wb) * 27 + 12 < g.pEmit r := by
        unfold gridBarCountAt metaGridArrAt pushGridArrCore at hge
        rw [show g.mEmit r % metaSteps wb = (43 + intraShift wb) by womega wb] at hge; split_ifs at hge <;> womega wb
      exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by womega wb)) (hord.2.1 (by womega wb)) (hord.2.2.1 (by womega wb))
        (fun l' r' hlt => by
          by_cases hnew : r' = r ∧ l' = g.mEmit r / metaSteps wb
          · rcases hnew with ⟨rfl, rfl⟩
            refine ⟨hp12, ?_⟩
            rw [show (g.mEmit r' / metaSteps wb) * metaSteps wb + (43 + intraShift wb) = g.mEmit r' by womega wb]
            simp only [metaGhostNext, Function.update_self]; exact (inv.pEmitAt r' _ hp12).1
          · have hlt0 : l' * metaSteps wb + (43 + intraShift wb) < g.mEmit r' := by
              by_cases hr' : r' = r
              · subst hr'; simp only [metaGhostNext, Function.update_self] at hlt
                have hneL : l' ≠ g.mEmit r' / metaSteps wb := fun hl' => hnew ⟨rfl, hl'⟩; womega wb
              · simpa [metaGhostNext, hr'] using hlt
            obtain ⟨h1, h2⟩ := inv.ordGr2M l' r' hlt0
            refine ⟨h1, ?_⟩
            by_cases hr' : r' = r
            · subst hr'; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by womega wb)]; exact h2
            · simp [metaGhostNext, hr']; exact h2)
        (hord.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.1 (by womega wb))
        (hord.2.2.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.2.2.2 (by womega wb))
        (fun r' idx => by rw [meta_sigWrite_same wb g r _ (by womega wb), meta_sigZero_same wb g r _ (by womega wb)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [meta_sigWrite_same wb g r _ (by womega wb), meta_sigZero_same wb g r _ (by womega wb)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  case fwdWait srcLr =>
    simp only [mkStep, waitMode, ↓reduceIte] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      let idx12 : Fin 12 := ⟨10 + srcLr.val, by womega wb⟩
      have hsc : sigCellOf r idx12 = fwdSigCell r srcLr := sigCellOf_fwd r srcLr
      have hzEq : sigZeroCntAt wb (g.mEmit r) idx12 = g.mEmit r / metaSteps wb + 1 := by
        unfold sigZeroCntAt; dsimp only [idx12]; rw [if_pos (by womega wb)]
      have hwr : sigWriteCntAt wb g r idx12 = g.mEmit r / metaSteps wb + 1 := by
        have hcell := inv.memSig r idx12; rw [hsc, hzEq] at hcell
        simp only [show g.mEmit r / metaSteps wb + 1 ≠ 0 by womega wb, ↓reduceIte] at hcell
        have hr0 : (s.mem.cell (fwdSigCell r srcLr)).readAs .nat = some _ := hcnt'
        rw [hcell] at hr0; split_ifs at hr0 with heq
        · exact heq
        · cases hr0; simp [Cmp.holds] at hsat
      have hmLt : (g.mEmit r / metaSteps wb) * metaSteps wb + (if localRankOf r = 0 then 37 else 41) < g.mEmit (rankOf (nodeOf r) srcLr) := by
        unfold sigWriteCntAt fwdBumpCntAt at hwr; dsimp only [idx12] at hwr
        rw [dif_neg (by womega wb), dif_neg (by womega wb)] at hwr
        have h1 : (⟨10 + srcLr.val - 10, by womega wb⟩ : Fin 2) = srcLr := Fin.ext (by dsimp only; womega wb)
        rw [h1] at hwr
        rcases fin2_cases (localRankOf r) with hlr | hlr <;> simp [hlr] at hwr ⊢ <;> split_ifs at hwr <;> womega wb
      exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by womega wb)) (hord.2.1 (by womega wb)) (hord.2.2.1 (by womega wb))
        (hord.2.2.2.1 (by womega wb)) (hord.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.1 (by womega wb))
        (hord.2.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.2.2.1 (by womega wb))
        (fun l' d lr hlt => by
          by_cases hnew : d = r ∧ l' = g.mEmit r / metaSteps wb ∧ lr = srcLr
          · rcases hnew with ⟨rfl, rfl, rfl⟩
            refine ⟨mEmit_lt_metaGhostNext hmLt, ?_⟩
            have hi : (metaGhostNext g d s.history.length).mEmitIdx (rankOf (nodeOf d) lr)
                ((g.mEmit d / metaSteps wb) * metaSteps wb + (if localRankOf d = 0 then 37 else 41)) =
                g.mEmitIdx (rankOf (nodeOf d) lr) ((g.mEmit d / metaSteps wb) * metaSteps wb + (if localRankOf d = 0 then 37 else 41)) := by
              by_cases h : rankOf (nodeOf d) lr = d
              · rw [h]; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by rcases fin2_cases (localRankOf d) with hlr | hlr <;> simp [hlr] <;> womega wb)]
              · simp [metaGhostNext, h]
            rw [hi, show (g.mEmit d / metaSteps wb) * metaSteps wb + (44 + intraShift wb) + lr.val = g.mEmit d by womega wb]
            simp only [metaGhostNext, Function.update_self]; exact (inv.mEmitAt _ _ hmLt).1
          · have hlt0 : l' * metaSteps wb + (44 + intraShift wb) + lr.val < g.mEmit d := by
              by_cases hd : d = r
              · subst hd; simp only [metaGhostNext, Function.update_self] at hlt
                have hne : l' * metaSteps wb + (44 + intraShift wb) + lr.val ≠ g.mEmit d := by
                  intro heq; apply hnew; have := lr.isLt; have := srcLr.isLt
                  exact ⟨rfl, by womega wb, Fin.ext (by womega wb)⟩
                womega wb
              · simpa [metaGhostNext, hd] using hlt
            obtain ⟨h1, h2⟩ := inv.ordFwdWait l' d lr hlt0
            refine ⟨mEmit_lt_metaGhostNext h1, ?_⟩
            have hi1 : (metaGhostNext g r s.history.length).mEmitIdx (rankOf (nodeOf d) lr) (l' * metaSteps wb + (if localRankOf d = 0 then 37 else 41)) =
                g.mEmitIdx (rankOf (nodeOf d) lr) (l' * metaSteps wb + (if localRankOf d = 0 then 37 else 41)) := by
              by_cases h : rankOf (nodeOf d) lr = r
              · rw [h]; rw [h] at h1; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by womega wb)]
              · simp [metaGhostNext, h]
            have hi2 : (metaGhostNext g r s.history.length).mEmitIdx d (l' * metaSteps wb + (44 + intraShift wb) + lr.val) =
                g.mEmitIdx d (l' * metaSteps wb + (44 + intraShift wb) + lr.val) := by
              by_cases h : d = r
              · subst h; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by womega wb)]
              · simp [metaGhostNext, h]
            rw [hi1, hi2]; exact h2)
        (fun r' idx => by rw [meta_sigWrite_same wb g r _ (by womega wb), meta_sigZero_same wb g r _ (by womega wb)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [meta_sigWrite_same wb g r _ (by womega wb), meta_sigZero_same wb g r _ (by womega wb)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  case gr3Wait =>
    simp only [mkStep] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      have hge : (3 * (g.mEmit r / metaSteps wb) + 3) * 2 ≤ gridBarCountAt wb g r := by
        simp only [Machine.count?, gridBar, Option.some.injEq] at hcnt'
        change Counter.value _ s.trace (gridBar r) = _ at hcnt'
        rw [inv.cntGridBar r] at hcnt'; subst hcnt'; exact hsat
      have hp17 : (g.mEmit r / metaSteps wb) * 27 + 25 < g.pEmit r := by
        unfold gridBarCountAt metaGridArrAt pushGridArrCore at hge
        rw [show g.mEmit r % metaSteps wb = (56 + intraShift wb) by womega wb] at hge; split_ifs at hge <;> womega wb
      exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by womega wb)) (hord.2.1 (by womega wb)) (hord.2.2.1 (by womega wb)) (hord.2.2.2.1 (by womega wb))
        (fun l' r' hlt => by
          by_cases hnew : r' = r ∧ l' = g.mEmit r / metaSteps wb
          · rcases hnew with ⟨rfl, rfl⟩
            refine ⟨hp17, ?_⟩
            rw [show (g.mEmit r' / metaSteps wb) * metaSteps wb + (56 + intraShift wb) = g.mEmit r' by womega wb]
            simp only [metaGhostNext, Function.update_self]; exact (inv.pEmitAt r' _ hp17).1
          · have hlt0 : l' * metaSteps wb + (56 + intraShift wb) < g.mEmit r' := by
              by_cases hr' : r' = r
              · subst hr'; simp only [metaGhostNext, Function.update_self] at hlt
                have hneL : l' ≠ g.mEmit r' / metaSteps wb := fun hl' => hnew ⟨rfl, hl'⟩; womega wb
              · simpa [metaGhostNext, hr'] using hlt
            obtain ⟨h1, h2⟩ := inv.ordGr3M l' r' hlt0
            refine ⟨h1, ?_⟩
            by_cases hr' : r' = r
            · subst hr'; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by womega wb)]; exact h2
            · simp [metaGhostNext, hr']; exact h2)
        (hord.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.1 (by womega wb))
        (hord.2.2.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.2.2.2 (by womega wb))
        (fun r' idx => by rw [meta_sigWrite_same wb g r _ (by womega wb), meta_sigZero_same wb g r _ (by womega wb)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [meta_sigWrite_same wb g r _ (by womega wb), meta_sigZero_same wb g r _ (by womega wb)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  case peCloseWait =>
    simp only [mkStep, peCloseThresh, ↓reduceIte] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      have hge : (2 * (g.mEmit r / metaSteps wb) + 2) * 4 ≤ peBarCountAt wb g := by
        simp only [Machine.count?, peBar, Option.some.injEq] at hcnt'
        change Counter.value _ s.trace peBar = _ at hcnt'
        rw [inv.cntPeBar] at hcnt'; subst hcnt'; exact hsat
      have hall49 : ∀ r₂ : Fin 4, (g.mEmit r / metaSteps wb) * metaSteps wb + (57 + intraShift wb) < g.mEmit r₂ := by
        intro r₂; by_contra hle
        have hboundAll : ∀ r' : Fin 4, metaPeArrAt wb true (g.mEmit r') ≤ 2 * (g.mEmit r / metaSteps wb) + 2 := by
          intro r'
          have hle50 : g.mEmit r' ≤ (g.mEmit r / metaSteps wb) * metaSteps wb + (58 + intraShift wb) := by
            by_contra hgt; exact hle (inv.ordPeClose (g.mEmit r / metaSteps wb) r' r₂ (by womega wb)).1
          unfold metaPeArrAt; split_ifs <;> womega wb
        have hboundR2 : metaPeArrAt wb true (g.mEmit r₂) ≤ 2 * (g.mEmit r / metaSteps wb) + 1 := by
          unfold metaPeArrAt; split_ifs <;> womega wb
        have h0 := hboundAll 0; have h1 := hboundAll 1; have h2 := hboundAll 2; have h3 := hboundAll 3
        unfold peBarCountAt at hge
        fin_cases r₂ <;> (try change metaPeArrAt wb true (g.mEmit 0) ≤ _ at hboundR2) <;>
          (try change metaPeArrAt wb true (g.mEmit 1) ≤ _ at hboundR2) <;>
          (try change metaPeArrAt wb true (g.mEmit 2) ≤ _ at hboundR2) <;>
          (try change metaPeArrAt wb true (g.mEmit 3) ≤ _ at hboundR2) <;> womega wb
      exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by womega wb))
        (fun l' r₁ r₂ hlt => by
          by_cases hnew : r₁ = r ∧ l' = g.mEmit r / metaSteps wb
          · rcases hnew with ⟨rfl, rfl⟩
            have h49 := hall49 r₂
            refine ⟨mEmit_lt_metaGhostNext h49, ?_⟩
            have hi2 : (metaGhostNext g r₁ s.history.length).mEmitIdx r₂ ((g.mEmit r₁ / metaSteps wb) * metaSteps wb + (57 + intraShift wb)) =
                g.mEmitIdx r₂ ((g.mEmit r₁ / metaSteps wb) * metaSteps wb + (57 + intraShift wb)) := by
              by_cases h : r₂ = r₁
              · subst h; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by womega wb)]
              · simp [metaGhostNext, h]
            rw [hi2, show (g.mEmit r₁ / metaSteps wb) * metaSteps wb + (58 + intraShift wb) = g.mEmit r₁ by womega wb]
            simp only [metaGhostNext, Function.update_self]; exact (inv.mEmitAt r₂ _ h49).1
          · have hlt0 : l' * metaSteps wb + (58 + intraShift wb) < g.mEmit r₁ := by
              by_cases hr1 : r₁ = r
              · subst hr1; simp only [metaGhostNext, Function.update_self] at hlt
                have hneL : l' ≠ g.mEmit r₁ / metaSteps wb := fun hl' => hnew ⟨rfl, hl'⟩; womega wb
              · simpa [metaGhostNext, hr1] using hlt
            obtain ⟨h1, h2⟩ := inv.ordPeClose l' r₁ r₂ hlt0
            refine ⟨mEmit_lt_metaGhostNext h1, ?_⟩
            have hi1 : (metaGhostNext g r s.history.length).mEmitIdx r₁ (l' * metaSteps wb + (58 + intraShift wb)) = g.mEmitIdx r₁ (l' * metaSteps wb + (58 + intraShift wb)) := by
              by_cases h : r₁ = r
              · subst h; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by womega wb)]
              · simp [metaGhostNext, h]
            have hi2 : (metaGhostNext g r s.history.length).mEmitIdx r₂ (l' * metaSteps wb + (57 + intraShift wb)) = g.mEmitIdx r₂ (l' * metaSteps wb + (57 + intraShift wb)) := by
              by_cases h : r₂ = r
              · subst h; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by womega wb)]
              · simp [metaGhostNext, h]
            rw [hi1, hi2]; exact h2)
        (hord.2.2.1 (by womega wb)) (hord.2.2.2.1 (by womega wb)) (hord.2.2.2.2.1 (by womega wb))
        (hord.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.1 (by womega wb))
        (hord.2.2.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2.2.2.2 (by womega wb))
        (fun r' idx => by rw [meta_sigWrite_same wb g r _ (by womega wb), meta_sigZero_same wb g r _ (by womega wb)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [meta_sigWrite_same wb g r _ (by womega wb), meta_sigZero_same wb g r _ (by womega wb)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  all_goals ((try split_ifs at hval) <;> (try have := ‹Fin 12›.isLt) <;> (try have := ‹Fin 4›.isLt) <;> (try have := ‹Fin 2›.isLt) <;> womega wb)

private theorem push_fire_p1 {wb K reach p w L init g s mem pending v} (hL : IsFwdLaunch wb false K .repaired reach p w L)
    (inv : FwdInvAt wb K reach p w L init g s) (r : Fin 4)
    (hltK : g.pEmit r < K * 27) (hsegEq : g.pSeg r = g.pEmit r + 1)
    (hstep : g.pEmit r % 27 < 12)
    (fire_ : Fire L s.toMachine
      (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit mem pending v) :
    FwdInvAt wb K reach p w L init (pushGhostNext g r s.history.length)
      { mem := mem
        history := s.history ++ [.issued (pushCta r)
          (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit]
        pending := pending
        pc := Function.update s.pc (pushCta r) (some (.ready (g.pEmit r + 1))) } := by
  have hord := push_ord_noTrigger inv r
  have hlLt : g.pEmit r / 27 < K := by womega wb
  have hval := pushStepKind_stepVal ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩
  have hfire := fire_
  unfold pushRepStep pushFlagStep at hfire
  cases hk : pushStepKind ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩ <;>
    rw [hk] at hval hfire <;> simp only [PushStepKind.stepVal] at hval <;> dsimp only [FwdFlags.repaired] at hfire
  case gr1Bump | fence =>
    simp only [mkStep] at hfire; cases hfire
    have hmodNe : g.pEmit r % 27 ≠ 1 ∧ g.pEmit r % 27 ≠ 2 ∧ g.pEmit r % 27 ≠ 3 ∧ g.pEmit r % 27 ≠ 5 ∧
        g.pEmit r % 27 ≠ 6 ∧ g.pEmit r % 27 ≠ 7 ∧ g.pEmit r % 27 ≠ 8 ∧ g.pEmit r % 27 ≠ 10 ∧ g.pEmit r % 27 ≠ 11 := by
      (try split_ifs at hval) <;> womega wb
    have hpnd := push_pend_same inv r ⟨hmodNe.2.1, hmodNe.2.2.1, hmodNe.2.2.2.2.2.1, hmodNe.2.2.2.2.2.2.1⟩
    exact fwdInv_push_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
      (hord.1 hmodNe.1) (hord.2.1 (by womega wb)) (hord.2.2.1 (by womega wb))
      (hord.2.2.2.1 hmodNe.2.2.2.1) (hord.2.2.2.2.1 hmodNe.2.2.2.2.2.2.2.1) (hord.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2 (by womega wb))
      (fun r' idx => by rw [push_sigWrite_same wb g r _ ⟨hmodNe.2.2.2.2.1, hmodNe.2.2.2.2.2.2.2.2⟩]; exact inv.sigLockstep r' idx)
      (fun r' idx => by rw [push_sigWrite_same wb g r _ ⟨hmodNe.2.2.2.2.1, hmodNe.2.2.2.2.2.2.2.2⟩]; exact inv.memSig r' idx)
      (fun _ _ => rfl)
  case gr1Wait =>
    simp only [mkStep] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      have hge : (3 * (g.pEmit r / 27) + 1) * 2 ≤ gridBarCountAt wb g r := by
        simp only [Machine.count?, gridBar, Option.some.injEq] at hcnt'
        change Counter.value _ s.trace (gridBar r) = _ at hcnt'
        rw [inv.cntGridBar r] at hcnt'; subst hcnt'; exact hsat
      have hm14 : (g.pEmit r / 27) * metaSteps wb + 14 < g.mEmit r := by
        unfold gridBarCountAt metaGridArrAt pushGridArrCore at hge
        rw [show g.pEmit r % 27 = 1 by womega wb] at hge; split_ifs at hge <;> womega wb
      have hpnd := push_pend_same inv r (by womega wb)
      exact fwdInv_push_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (fun l' r' hlt => by
          by_cases hnew : r' = r ∧ l' = g.pEmit r / 27
          · rcases hnew with ⟨rfl, rfl⟩
            refine ⟨hm14, ?_⟩
            rw [show (g.pEmit r' / 27) * 27 + 1 = g.pEmit r' by womega wb]
            simp only [pushGhostNext, Function.update_self]; exact (inv.mEmitAt r' _ hm14).1
          · have hlt0 : l' * 27 + 1 < g.pEmit r' := by
              by_cases hr' : r' = r
              · subst hr'; simp only [pushGhostNext, Function.update_self] at hlt
                have hneL : l' ≠ g.pEmit r' / 27 := fun hl' => hnew ⟨rfl, hl'⟩; womega wb
              · simpa [pushGhostNext, hr'] using hlt
            obtain ⟨h1, h2⟩ := inv.ordGr1P l' r' hlt0
            refine ⟨h1, ?_⟩
            by_cases hr' : r' = r
            · subst hr'; simp only [pushGhostNext, Function.update_self]; rw [Function.update_of_ne (by womega wb)]; exact h2
            · simp [pushGhostNext, hr']; exact h2)
        (hord.2.1 (by womega wb)) (hord.2.2.1 (by womega wb)) (hord.2.2.2.1 (by womega wb))
        (hord.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2 (by womega wb))
        (fun r' idx => by rw [push_sigWrite_same wb g r _ (by womega wb)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [push_sigWrite_same wb g r _ (by womega wb)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  case dataPut tn dLr =>
    cases hfire
    have hmodNe : g.pEmit r % 27 ≠ 1 ∧ g.pEmit r % 27 ≠ 5 ∧ g.pEmit r % 27 ≠ 6 ∧
        g.pEmit r % 27 ≠ 10 ∧ g.pEmit r % 27 ≠ 11 := by
      rcases fin2_cases tn with rfl | rfl <;> rcases fin2_cases dLr with rfl | rfl <;> simp at hval <;> womega wb
    let tag0 : TxTag := .data (g.pEmit r / 27) r (rankOf tn dLr)
    have hs0 : (txInitStepAt wb tag0) = g.pEmit r := by
      simp only [tag0, txInitStepAt, nodeOf_rankOf, localRankOf_rankOf]
      rcases fin2_cases tn with rfl | rfl <;> simp at hval ⊢ <;> womega wb
    have hnotDel0 : g.deliv tag0 = false := by
      cases hd : g.deliv tag0 with
      | false => rfl
      | true =>
        have hi := (inv.delivAt tag0 hd).2.1
        simp only [tagInitAt, tag0, TxTag.isMeta, TxTag.rank, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at hi
        rw [show txInitStepAt wb (TxTag.data (g.pEmit r / 27) r (rankOf tn dLr)) = g.pEmit r from hs0] at hi; womega wb
    have hti0 : tagInitAt wb (pushGhostNext g r s.history.length) tag0 = true := by
      simp only [tagInitAt, pushGhostNext, tag0, TxTag.isMeta, TxTag.rank, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq]
      rw [show txInitStepAt wb (TxTag.data (g.pEmit r / 27) r (rankOf tn dLr)) = g.pEmit r from hs0, Function.update_self]; womega wb
    have htii0 : tagInitIdxAt wb (pushGhostNext g r s.history.length) tag0 = s.history.length := by
      simp only [tagInitIdxAt, pushGhostNext, tag0, TxTag.isMeta, TxTag.rank, Bool.false_eq_true, ↓reduceIte]
      rw [show txInitStepAt wb (TxTag.data (g.pEmit r / 27) r (rankOf tn dLr)) = g.pEmit r from hs0, Function.update_self, Function.update_self]
    exact fwdInv_push_step_lift inv hltK hsegEq
      (fun o ho => by
        rcases List.mem_cons.mp ho with rfl | htl
        · exact ⟨tag0, hlLt, hti0, hnotDel0, rfl, rfl, htii0.symm, rfl⟩
        · obtain ⟨tag, h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingAll o htl
          have hti' : tagInitAt wb (pushGhostNext g r s.history.length) tag = true := by
            unfold tagInitAt at h2 ⊢; cases hm : tag.isMeta with
            | true => simpa [hm, pushGhostNext] using h2
            | false =>
              simp only [hm, Bool.false_eq_true, ↓reduceIte, pushGhostNext, decide_eq_true_eq] at h2 ⊢
              by_cases hrk : tag.rank = r
              · rw [hrk, Function.update_self]; rw [hrk] at h2; womega wb
              · rw [Function.update_of_ne hrk]; exact h2
          have htii' : tagInitIdxAt wb (pushGhostNext g r s.history.length) tag = tagInitIdxAt wb g tag := by
            unfold tagInitIdxAt; cases hm : tag.isMeta with
            | true => simp [hm, pushGhostNext]
            | false =>
              simp only [hm, Bool.false_eq_true, ↓reduceIte, pushGhostNext]
              by_cases hrk : tag.rank = r
              · simp only [tagInitAt, hm, hrk, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at h2
                rw [hrk, Function.update_self, Function.update_of_ne (by womega wb)]
              · rw [Function.update_of_ne hrk]
          exact ⟨tag, h1, hti', h3, h4, h5, by rw [htii']; exact h6, h7⟩)
      (fun tag h1 h2 h3 => by
        by_cases heq : tag = tag0
        · subst heq; exact ⟨_, List.mem_cons_self, rfl, rfl, htii0.symm⟩
        · have hti0' : tagInitAt wb g tag = true := by
            unfold tagInitAt at h2 ⊢; cases hm : tag.isMeta with
            | true => simpa [hm, pushGhostNext] using h2
            | false =>
              simp only [hm, Bool.false_eq_true, ↓reduceIte, pushGhostNext, decide_eq_true_eq] at h2 ⊢
              by_cases hrk : tag.rank = r
              · rw [hrk, Function.update_self] at h2
                have hneS : txInitStepAt wb tag ≠ g.pEmit r := fun hs =>
                  heq (txTag_inj_of_owner_step_at wb hm hrk (hs.trans hs0.symm))
                rw [hrk]; womega wb
              · rwa [Function.update_of_ne hrk] at h2
          have htii' : tagInitIdxAt wb (pushGhostNext g r s.history.length) tag = tagInitIdxAt wb g tag := by
            unfold tagInitIdxAt; cases hm : tag.isMeta with
            | true => simp [hm, pushGhostNext]
            | false =>
              simp only [hm, Bool.false_eq_true, ↓reduceIte, pushGhostNext]
              by_cases hrk : tag.rank = r
              · simp only [tagInitAt, hm, hrk, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at hti0'
                rw [hrk, Function.update_self, Function.update_of_ne (by womega wb)]
              · rw [Function.update_of_ne hrk]
          obtain ⟨o, ho, h4, h5, h6⟩ := inv.pendingOfTag tag h1 hti0' h3
          exact ⟨o, List.mem_cons_of_mem _ ho, h4, h5, by rw [htii']; exact h6⟩)
      (fun pre o mid o' post heq => by
        cases pre with
        | nil =>
          simp only [List.nil_append, List.cons_append, List.cons.injEq] at heq
          obtain ⟨rfl, htail⟩ := heq
          obtain ⟨tag, _, hti, _, _, _, hst, _⟩ := inv.pendingAll o' (by rw [htail]; simp)
          have hlt : o'.start < s.history.length := by
            rw [hst]; unfold tagInitIdxAt
            cases hm : tag.isMeta with
            | false =>
              simp only [tagInitAt, hm, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at hti
              exact (inv.pEmitAt tag.rank (txInitStepAt wb tag) hti).1
            | true =>
              simp only [tagInitAt, hm, ↓reduceIte, decide_eq_true_eq] at hti
              exact (inv.mEmitAt tag.rank (txInitStepAt wb tag) hti).1
          dsimp only; womega wb
        | cons _ tl =>
          simp only [List.cons_append, List.cons.injEq] at heq
          exact inv.pendingNodup tl o mid o' post heq.2)
      (hord.1 hmodNe.1) (hord.2.1 (by womega wb)) (hord.2.2.1 (by womega wb))
      (hord.2.2.2.1 hmodNe.2.1) (hord.2.2.2.2.1 hmodNe.2.2.2.1) (hord.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2 (by womega wb))
      (fun r' idx => by rw [push_sigWrite_same wb g r _ ⟨hmodNe.2.2.1, hmodNe.2.2.2.2⟩]; exact inv.sigLockstep r' idx)
      (fun r' idx => by rw [push_sigWrite_same wb g r _ ⟨hmodNe.2.2.1, hmodNe.2.2.2.2⟩]; exact inv.memSig r' idx)
      (fun _ _ => rfl)
  case hop1Quiet tn =>
    simp only [↓reduceIte, mkStep] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      have hge : 4 * (g.pEmit r / 27) + (if tn = 0 then 2 else 4) ≤ g.pushDelivCnt r := by
        simp only [Machine.count?, Option.some.injEq] at hcnt'
        change Counter.value _ s.trace (.delivered (pushCta r)) = _ at hcnt'
        rw [inv.cntPushDeliv r] at hcnt'; subst hcnt'; exact hsat
      rcases fin2_cases tn with rfl | rfl
      · simp only [↓reduceIte] at hval hge
        have hle := pushDelivSum_le_at inv (r := r) hlLt (by womega wb)
        have hnot2 : g.deliv (.data (g.pEmit r / 27) r 2) = false := by
          cases hd : g.deliv (.data (g.pEmit r / 27) r 2) with
          | false => rfl
          | true =>
            have hi := (inv.delivAt _ hd).2.1
            simp only [tagInitAt, TxTag.isMeta, TxTag.rank, txInitStepAt,
              show nodeOf 2 = 1 by decide, show nodeOf 3 = 1 by decide,
              show localRankOf 2 = 0 by decide, show localRankOf 3 = 1 by decide,
              show (1 : Fin 2) ≠ 0 by decide, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at hi; womega wb
        have hnot3 : g.deliv (.data (g.pEmit r / 27) r 3) = false := by
          cases hd : g.deliv (.data (g.pEmit r / 27) r 3) with
          | false => rfl
          | true =>
            have hi := (inv.delivAt _ hd).2.1
            simp only [tagInitAt, TxTag.isMeta, TxTag.rank, txInitStepAt,
              show nodeOf 2 = 1 by decide, show nodeOf 3 = 1 by decide,
              show localRankOf 2 = 0 by decide, show localRankOf 3 = 1 by decide,
              show (1 : Fin 2) ≠ 0 by decide, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at hi; womega wb
        rw [hnot2, hnot3] at hle
        have hdel0 : ∀ d : Fin 4, nodeOf d = 0 → g.deliv (.data (g.pEmit r / 27) r d) = true := by
          intro d hnd; fin_cases d <;> simp [nodeOf] at hnd <;>
            (cases h0 : g.deliv (.data (g.pEmit r / 27) r 0) <;> cases h1 : g.deliv (.data (g.pEmit r / 27) r 1) <;> simp [h0, h1, b2n] at hle ⊢ <;> womega wb)
        have hpnd := push_pend_same inv r (by womega wb)
        exact fwdInv_push_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
          (hord.1 (by womega wb)) (hord.2.1 (by womega wb)) (hord.2.2.1 (by womega wb))
          (fun l' s0 d hnd hlt => by
            by_cases hnew : s0 = r ∧ l' = g.pEmit r / 27
            · rcases hnew with ⟨rfl, rfl⟩
              refine ⟨hdel0 d hnd, ?_⟩
              rw [show (g.pEmit s0 / 27) * 27 + 5 = g.pEmit s0 by womega wb]
              simp only [pushGhostNext, Function.update_self]; exact (inv.delivAt _ (hdel0 d hnd)).2.2.1
            · have hlt0 : l' * 27 + 5 < g.pEmit s0 := by
                by_cases hs : s0 = r
                · subst hs; simp only [pushGhostNext, Function.update_self] at hlt
                  have hneL : l' ≠ g.pEmit s0 / 27 := fun hl' => hnew ⟨rfl, hl'⟩; womega wb
                · simpa [pushGhostNext, hs] using hlt
              obtain ⟨h1, h2⟩ := inv.ordPushQuiet0 l' s0 d hnd hlt0
              refine ⟨h1, ?_⟩
              by_cases hs : s0 = r
              · subst hs; simp only [pushGhostNext, Function.update_self]; rw [Function.update_of_ne (by womega wb)]; exact h2
              · simp [pushGhostNext, hs]; exact h2)
          (hord.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2 (by womega wb))
          (fun r' idx => by rw [push_sigWrite_same wb g r _ (by womega wb)]; exact inv.sigLockstep r' idx)
          (fun r' idx => by rw [push_sigWrite_same wb g r _ (by womega wb)]; exact inv.memSig r' idx)
          (fun _ _ => rfl)
      · simp only [show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hval hge
        have hle := pushDelivSum_le_at inv (r := r) hlLt (by womega wb)
        have hdel1 : ∀ d : Fin 4, nodeOf d = 1 → g.deliv (.data (g.pEmit r / 27) r d) = true := by
          intro d hnd; fin_cases d <;> simp [nodeOf] at hnd <;>
            (cases h0 : g.deliv (.data (g.pEmit r / 27) r 0) <;> cases h1 : g.deliv (.data (g.pEmit r / 27) r 1) <;>
             cases h2 : g.deliv (.data (g.pEmit r / 27) r 2) <;> cases h3 : g.deliv (.data (g.pEmit r / 27) r 3) <;>
             simp [h0, h1, h2, h3, b2n] at hle ⊢ <;> womega wb)
        have hpnd := push_pend_same inv r (by womega wb)
        exact fwdInv_push_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
          (hord.1 (by womega wb)) (hord.2.1 (by womega wb)) (hord.2.2.1 (by womega wb))
          (hord.2.2.2.1 (by womega wb))
          (fun l' s0 d hnd hlt => by
            by_cases hnew : s0 = r ∧ l' = g.pEmit r / 27
            · rcases hnew with ⟨rfl, rfl⟩
              refine ⟨hdel1 d hnd, ?_⟩
              rw [show (g.pEmit s0 / 27) * 27 + 10 = g.pEmit s0 by womega wb]
              simp only [pushGhostNext, Function.update_self]; exact (inv.delivAt _ (hdel1 d hnd)).2.2.1
            · have hlt0 : l' * 27 + 10 < g.pEmit s0 := by
                by_cases hs : s0 = r
                · subst hs; simp only [pushGhostNext, Function.update_self] at hlt
                  have hneL : l' ≠ g.pEmit s0 / 27 := fun hl' => hnew ⟨rfl, hl'⟩; womega wb
                · simpa [pushGhostNext, hs] using hlt
              obtain ⟨h1, h2⟩ := inv.ordPushQuiet1 l' s0 d hnd hlt0
              refine ⟨h1, ?_⟩
              by_cases hs : s0 = r
              · subst hs; simp only [pushGhostNext, Function.update_self]; rw [Function.update_of_ne (by womega wb)]; exact h2
              · simp [pushGhostNext, hs]; exact h2)
          (hord.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2 (by womega wb))
          (fun r' idx => by rw [push_sigWrite_same wb g r _ (by womega wb)]; exact inv.sigLockstep r' idx)
          (fun r' idx => by rw [push_sigWrite_same wb g r _ (by womega wb)]; exact inv.memSig r' idx)
          (fun _ _ => rfl)
  case relaySig tn =>
    simp only [mkStep] at hfire
    cases hfire with
    | bump _ _ old hcnt' =>
      let rl := relayOf r tn
      let idx12 : Fin 12 := ⟨8 + (nodeOf r).val, by womega wb⟩
      have hsc : sigCellOf rl idx12 = relaySigCell rl (nodeOf r) := sigCellOf_relay rl (nodeOf r)
      have hmodVal : g.pEmit r % 27 = if tn = 0 then 6 else 11 := hval.symm
      have hmodNe : g.pEmit r % 27 ≠ 1 ∧ g.pEmit r % 27 ≠ 2 ∧ g.pEmit r % 27 ≠ 3 ∧
          g.pEmit r % 27 ≠ 5 ∧ g.pEmit r % 27 ≠ 7 ∧ g.pEmit r % 27 ≠ 8 ∧ g.pEmit r % 27 ≠ 10 := by
        rcases fin2_cases tn with rfl | rfl <;> simp at hmodVal <;> womega wb
      have hm14 : (g.pEmit r / 27) * metaSteps wb + 14 < g.mEmit r :=
        (inv.ordGr1P (g.pEmit r / 27) r (by rcases fin2_cases tn with rfl | rfl <;> simp at hmodVal <;> womega wb)).1
      have hpe : (g.pEmit r / 27) * metaSteps wb + 12 < g.mEmit rl := (inv.ordPeOpen (g.pEmit r / 27) r rl (by womega wb)).1
      have hwr0 : sigWriteCntAt wb g rl idx12 = g.pEmit r / 27 := by
        unfold sigWriteCntAt relayBumpCnt; dsimp only [idx12]
        rw [dif_neg (by womega wb), dif_pos (by womega wb)]
        have h1 : (⟨8 + (nodeOf r).val - 8, by womega wb⟩ : Fin 2) = nodeOf r := Fin.ext (by dsimp only; womega wb)
        have h2 : rankOf ⟨8 + (nodeOf r).val - 8, by womega wb⟩ (localRankOf rl) = r := by rw [h1]; simp [rl, relayOf]
        have h3 : nodeOf rl = tn := by simp [rl, relayOf]
        rw [h2, h3]; rcases fin2_cases tn with rfl | rfl <;> simp at hmodVal ⊢ <;> womega wb
      have hzGe : g.pEmit r / 27 + 1 ≤ sigZeroCntAt wb (g.mEmit rl) idx12 := by
        unfold sigZeroCntAt; dsimp only [idx12]; split_ifs <;> womega wb
      have hzEq : sigZeroCntAt wb (g.mEmit rl) idx12 = g.pEmit r / 27 + 1 := by
        have := inv.sigLockstep rl idx12; womega wb
      have hcell := inv.memSig rl idx12; rw [hsc, hzEq, hwr0] at hcell
      simp only [show g.pEmit r / 27 + 1 ≠ 0 by womega wb, show g.pEmit r / 27 ≠ g.pEmit r / 27 + 1 by womega wb, ↓reduceIte] at hcell
      have hold0 : old = 0 := by
        have hr0 := hcnt' rfl
        change (s.mem.cell (relaySigCell rl (nodeOf r))).readAs .nat = some _ at hr0
        rw [hcell] at hr0; cases hr0; rfl
      have hwrUpd : ∀ r' idx', sigWriteCntAt wb (pushGhostNext g r s.history.length) r' idx' =
          sigWriteCntAt wb g r' idx' + (if r' = rl ∧ idx' = idx12 then 1 else 0) := by
        intro r' idx'; unfold sigWriteCntAt
        by_cases c8 : idx'.val < 8
        · rw [dif_pos c8, dif_pos c8]
          have hne : ¬ (r' = rl ∧ idx' = idx12) := by rintro ⟨_, rfl⟩; dsimp only [idx12] at c8; womega wb
          rw [if_neg hne, Nat.add_zero]; rfl
        · rw [dif_neg c8, dif_neg c8]
          by_cases c10 : idx'.val < 10
          · rw [dif_pos c10, dif_pos c10]
            by_cases hr' : rankOf ⟨idx'.val - 8, by womega wb⟩ (localRankOf r') = r
            · simp only [pushGhostNext, hr', Function.update_self, relayBumpCnt_succ]
              by_cases heq : r' = rl ∧ idx' = idx12
              · rcases heq with ⟨rfl, rfl⟩
                have h3 : nodeOf rl = tn := by simp [rl, relayOf]
                rw [h3, if_pos hmodVal, if_pos ⟨rfl, rfl⟩]
              · rw [if_neg heq, Nat.add_zero, if_neg (by
                  intro hmatch; apply heq
                  have hlr : localRankOf r' = localRankOf r := by have := congrArg localRankOf hr'; simpa using this
                  have hnr : (⟨idx'.val - 8, by womega wb⟩ : Fin 2) = nodeOf r := by have := congrArg nodeOf hr'; simpa using this
                  have htn : nodeOf r' = tn := by
                    rcases fin2_cases tn with rfl | rfl <;> rcases fin2_cases (nodeOf r') with hn' | hn' <;>
                      simp [hn'] at hmodVal hmatch ⊢ <;> womega wb
                  exact ⟨by rw [← rankOf_node_local r', htn, hlr]; rfl, Fin.ext (by have := congrArg Fin.val hnr; simp [idx12] at this ⊢; womega wb)⟩), Nat.add_zero]
            · simp only [pushGhostNext, Function.update_of_ne hr']
              rw [if_neg (by
                rintro ⟨rfl, rfl⟩; apply hr'
                have h1 : (⟨idx12.val - 8, by womega wb⟩ : Fin 2) = nodeOf r := Fin.ext (by simp [idx12])
                rw [h1]; simp [rl, relayOf]), Nat.add_zero]
          · rw [dif_neg c10, dif_neg c10]
            have hne : ¬ (r' = rl ∧ idx' = idx12) := by rintro ⟨_, rfl⟩; dsimp only [idx12] at c10; womega wb
            rw [if_neg hne, Nat.add_zero]; rfl
      have hpnd := push_pend_same inv r ⟨hmodNe.2.1, hmodNe.2.2.1, hmodNe.2.2.2.2.1, hmodNe.2.2.2.2.2.1⟩
      exact fwdInv_push_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 hmodNe.1) (hord.2.1 (by womega wb)) (hord.2.2.1 (by womega wb))
        (hord.2.2.2.1 hmodNe.2.2.2.1) (hord.2.2.2.2.1 hmodNe.2.2.2.2.2.2) (hord.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2 (by womega wb))
        (fun r' idx' => by
          rw [hwrUpd]; by_cases heq : r' = rl ∧ idx' = idx12
          · rcases heq with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; rw [hzEq, hwr0]; womega wb
          · rw [if_neg heq, Nat.add_zero]; exact inv.sigLockstep r' idx')
        (fun r' idx' => by
          rw [hwrUpd]; rw [hL.cells_eq]
          by_cases heq : r' = rl ∧ idx' = idx12
          · rcases heq with ⟨rfl, rfl⟩
            rw [hsc]; simp [bumpMem, hold0, SignalOp.apply, w.read_same, hzEq, hwr0, rl]
          · have hne : sigCellOf r' idx' ≠ relaySigCell (relayOf r tn) (nodeOf r) := by
              change sigCellOf r' idx' ≠ relaySigCell rl (nodeOf r)
              rw [← hsc]; exact fun h => heq (sigCellOf_inj h)
            simp only [bumpMem, SignalOp.apply, if_neg heq, Nat.add_zero]
            rw [w.read_other _ _ _ _ hne]
            exact inv.memSig r' idx')
        (fun q hq => by
          rw [hL.cells_eq]; simp only [bumpMem, SignalOp.apply]
          have hne : q ≠ relaySigCell (relayOf r tn) (nodeOf r) := by
            change q ≠ relaySigCell rl (nodeOf r); rw [← hsc]; exact hq rl idx12
          rw [w.read_other _ _ _ _ hne])
  all_goals ((try split_ifs at hval) <;> (try have := ‹Fin 4›.isLt) <;> (try have := ‹Fin 2›.isLt) <;> womega wb)

private theorem push_fire_p2 {wb K reach p w L init g s mem pending v} (hL : IsFwdLaunch wb false K .repaired reach p w L)
    (inv : FwdInvAt wb K reach p w L init g s) (r : Fin 4)
    (hltK : g.pEmit r < K * 27) (hsegEq : g.pSeg r = g.pEmit r + 1)
    (hstep : 12 ≤ g.pEmit r % 27)
    (fire_ : Fire L s.toMachine
      (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit mem pending v) :
    FwdInvAt wb K reach p w L init (pushGhostNext g r s.history.length)
      { mem := mem
        history := s.history ++ [.issued (pushCta r)
          (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit]
        pending := pending
        pc := Function.update s.pc (pushCta r) (some (.ready (g.pEmit r + 1))) } := by
  have hord := push_ord_noTrigger inv r
  have hpnd := push_pend_same inv r (by womega wb)
  have hval := pushStepKind_stepVal ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩
  have hfire := fire_
  unfold pushRepStep pushFlagStep at hfire
  cases hk : pushStepKind ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩ <;>
    rw [hk] at hval hfire <;> simp only [PushStepKind.stepVal] at hval <;> dsimp only [FwdFlags.repaired] at hfire
  case gr2Bump | localCopy1C7Quiet | gr3Bump =>
    (try simp only [↓reduceIte, mkStep, waitMode] at hfire); cases hfire
    exact fwdInv_push_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
      (hord.1 (by womega wb)) (hord.2.1 (by womega wb)) (hord.2.2.1 (by womega wb))
      (hord.2.2.2.1 (by womega wb)) (hord.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2 (by womega wb))
      (fun r' idx => by rw [push_sigWrite_same wb g r _ (by womega wb)]; exact inv.sigLockstep r' idx)
      (fun r' idx => by rw [push_sigWrite_same wb g r _ (by womega wb)]; exact inv.memSig r' idx)
      (fun _ _ => rfl)
  case gr2Wait =>
    simp only [mkStep] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      have hge : (3 * (g.pEmit r / 27) + 2) * 2 ≤ gridBarCountAt wb g r := by
        simp only [Machine.count?, gridBar, Option.some.injEq] at hcnt'
        change Counter.value _ s.trace (gridBar r) = _ at hcnt'
        rw [inv.cntGridBar r] at hcnt'; subst hcnt'; exact hsat
      have hm42 : (g.pEmit r / 27) * metaSteps wb + (42 + intraShift wb) < g.mEmit r := by
        unfold gridBarCountAt metaGridArrAt pushGridArrCore at hge
        rw [show g.pEmit r % 27 = 13 by womega wb] at hge; split_ifs at hge <;> womega wb
      exact fwdInv_push_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by womega wb))
        (fun l' r' hlt => by
          by_cases hnew : r' = r ∧ l' = g.pEmit r / 27
          · rcases hnew with ⟨rfl, rfl⟩
            refine ⟨hm42, ?_⟩
            rw [show (g.pEmit r' / 27) * 27 + 13 = g.pEmit r' by womega wb]
            simp only [pushGhostNext, Function.update_self]; exact (inv.mEmitAt r' _ hm42).1
          · have hlt0 : l' * 27 + 13 < g.pEmit r' := by
              by_cases hr' : r' = r
              · subst hr'; simp only [pushGhostNext, Function.update_self] at hlt
                have hneL : l' ≠ g.pEmit r' / 27 := fun hl' => hnew ⟨rfl, hl'⟩; womega wb
              · simpa [pushGhostNext, hr'] using hlt
            obtain ⟨h1, h2⟩ := inv.ordGr2P l' r' hlt0
            refine ⟨h1, ?_⟩
            by_cases hr' : r' = r
            · subst hr'; simp only [pushGhostNext, Function.update_self]; rw [Function.update_of_ne (by womega wb)]; exact h2
            · simp [pushGhostNext, hr']; exact h2)
        (hord.2.2.1 (by womega wb)) (hord.2.2.2.1 (by womega wb))
        (hord.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2 (by womega wb))
        (fun r' idx => by rw [push_sigWrite_same wb g r _ (by womega wb)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [push_sigWrite_same wb g r _ (by womega wb)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  case fwdWait srcLr =>
    simp only [mkStep, waitMode, ↓reduceIte] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      let idx12 : Fin 12 := ⟨10 + srcLr.val, by womega wb⟩
      have hsc : sigCellOf r idx12 = fwdSigCell r srcLr := sigCellOf_fwd r srcLr
      have hm42 : (g.pEmit r / 27) * metaSteps wb + (42 + intraShift wb) < g.mEmit r :=
        (inv.ordGr2P (g.pEmit r / 27) r (by womega wb)).1
      have hmLe48 : g.mEmit r ≤ (g.pEmit r / 27) * metaSteps wb + (56 + intraShift wb) := by
        by_contra hgt
        have hp17 := (inv.ordGr3M (g.pEmit r / 27) r (by womega wb)).1; womega wb
      have hzEq : sigZeroCntAt wb (g.mEmit r) idx12 = g.pEmit r / 27 + 1 := by
        unfold sigZeroCntAt; dsimp only [idx12]; split_ifs <;> womega wb
      have hwr : sigWriteCntAt wb g r idx12 = g.pEmit r / 27 + 1 := by
        have hcell := inv.memSig r idx12; rw [hsc, hzEq] at hcell
        simp only [show g.pEmit r / 27 + 1 ≠ 0 by womega wb, ↓reduceIte] at hcell
        have hr0 : (s.mem.cell (fwdSigCell r srcLr)).readAs .nat = some _ := hcnt'
        rw [hcell] at hr0; split_ifs at hr0 with heq
        · exact heq
        · cases hr0; simp [Cmp.holds] at hsat
      have hmLt : (g.pEmit r / 27) * metaSteps wb + (if localRankOf r = 0 then 37 else 41) < g.mEmit (rankOf (nodeOf r) srcLr) := by
        unfold sigWriteCntAt fwdBumpCntAt at hwr; dsimp only [idx12] at hwr
        rw [dif_neg (by womega wb), dif_neg (by womega wb)] at hwr
        have h1 : (⟨10 + srcLr.val - 10, by womega wb⟩ : Fin 2) = srcLr := Fin.ext (by dsimp only; womega wb)
        rw [h1] at hwr
        rcases fin2_cases (localRankOf r) with hlr | hlr <;> simp [hlr] at hwr ⊢ <;> split_ifs at hwr <;> womega wb
      exact fwdInv_push_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by womega wb)) (hord.2.1 (by womega wb)) (hord.2.2.1 (by womega wb))
        (hord.2.2.2.1 (by womega wb)) (hord.2.2.2.2.1 (by womega wb))
        (fun l' d lr hlt => by
          by_cases hnew : d = r ∧ l' = g.pEmit r / 27 ∧ lr = srcLr
          · rcases hnew with ⟨rfl, rfl, rfl⟩
            refine ⟨hmLt, ?_⟩
            rw [show (g.pEmit d / 27) * 27 + 14 + lr.val = g.pEmit d by womega wb]
            simp only [pushGhostNext, Function.update_self]; exact (inv.mEmitAt _ _ hmLt).1
          · have hlt0 : l' * 27 + 14 + lr.val < g.pEmit d := by
              by_cases hd : d = r
              · subst hd; simp only [pushGhostNext, Function.update_self] at hlt
                have hne : l' * 27 + 14 + lr.val ≠ g.pEmit d := by
                  intro heq; apply hnew; have := lr.isLt; have := srcLr.isLt
                  exact ⟨rfl, by womega wb, Fin.ext (by womega wb)⟩
                womega wb
              · simpa [pushGhostNext, hd] using hlt
            obtain ⟨h1, h2⟩ := inv.ordPushFwdWait l' d lr hlt0
            refine ⟨h1, ?_⟩
            by_cases hd : d = r
            · subst hd; simp only [pushGhostNext, Function.update_self]; rw [Function.update_of_ne (by womega wb)]; exact h2
            · simp [pushGhostNext, hd]; exact h2)
        (hord.2.2.2.2.2.2 (by womega wb))
        (fun r' idx => by rw [push_sigWrite_same wb g r _ (by womega wb)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [push_sigWrite_same wb g r _ (by womega wb)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  case c14MetaWait src k' =>
    simp only [mkStep, waitMode, ↓reduceIte] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      let idx12 : Fin 12 := ⟨src.val * 2 + k'.val, by have := src.isLt; have := k'.isLt; womega wb⟩
      have hsc : sigCellOf r idx12 = metaSigCell r src k' := sigCellOf_meta r src k'
      have hm44 : (g.pEmit r / 27) * metaSteps wb + (42 + intraShift wb) < g.mEmit r :=
        (inv.ordGr2P (g.pEmit r / 27) r (by have := src.isLt; have := k'.isLt; womega wb)).1
      have hmLe58 : g.mEmit r ≤ (g.pEmit r / 27) * metaSteps wb + (56 + intraShift wb) := by
        by_contra hgt
        have hp25 := (inv.ordGr3M (g.pEmit r / 27) r (by womega wb)).1
        have := src.isLt; have := k'.isLt; womega wb
      have hzEq : sigZeroCntAt wb (g.mEmit r) idx12 = g.pEmit r / 27 + 1 := by
        unfold sigZeroCntAt; dsimp only [idx12]; split_ifs <;> womega wb
      have hwr : sigWriteCntAt wb g r idx12 = g.pEmit r / 27 + 1 := by
        have hcell := inv.memSig r idx12; rw [hsc, hzEq] at hcell
        simp only [show g.pEmit r / 27 + 1 ≠ 0 by womega wb, ↓reduceIte] at hcell
        have hr0 : (s.mem.cell (metaSigCell r src k')).readAs .nat = some _ := hcnt'
        rw [hcell] at hr0; split_ifs at hr0 with heq
        · exact heq
        · cases hr0; simp [Cmp.holds] at hsat
      have hdel : g.deliv (metaTag (g.pEmit r / 27) src r k') = true := by
        unfold sigWriteCntAt at hwr; dsimp only [idx12] at hwr
        rw [dif_pos (by have := src.isLt; have := k'.isLt; womega wb)] at hwr
        have h1 : (⟨(src.val * 2 + k'.val) / 2, by have := src.isLt; have := k'.isLt; womega wb⟩ : Fin 4) = src :=
          Fin.ext (by dsimp only; have := src.isLt; have := k'.isLt; womega wb)
        have h2 : (⟨(src.val * 2 + k'.val) % 2, by womega wb⟩ : Fin 2) = k' :=
          Fin.ext (by dsimp only; have := k'.isLt; womega wb)
        rw [h1, h2] at hwr
        exact ((inv.metaDelivEq r src k').2 (g.pEmit r / 27) (by womega wb)).mpr (by womega wb)
      exact fwdInv_push_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by have := src.isLt; have := k'.isLt; womega wb))
        (hord.2.1 (by have := src.isLt; have := k'.isLt; womega wb))
        (hord.2.2.1 (by have := src.isLt; have := k'.isLt; womega wb))
        (hord.2.2.2.1 (by have := src.isLt; have := k'.isLt; womega wb))
        (hord.2.2.2.2.1 (by have := src.isLt; have := k'.isLt; womega wb))
        (hord.2.2.2.2.2.1 (by have := src.isLt; have := k'.isLt; womega wb))
        (fun l' d s0 k0 hlt => by
          by_cases hnew : d = r ∧ l' = g.pEmit r / 27 ∧ s0 = src ∧ k0 = k'
          · rcases hnew with ⟨rfl, rfl, rfl, rfl⟩
            refine ⟨hdel, ?_⟩
            rw [show (g.pEmit d / 27) * 27 + 16 + 2 * s0.val + k0.val = g.pEmit d by womega wb]
            simp only [pushGhostNext, Function.update_self]; exact (inv.delivAt _ hdel).2.2.1
          · have hlt0 : l' * 27 + 16 + 2 * s0.val + k0.val < g.pEmit d := by
              by_cases hd : d = r
              · subst hd; simp only [pushGhostNext, Function.update_self] at hlt
                have hne : l' * 27 + 16 + 2 * s0.val + k0.val ≠ g.pEmit d := by
                  intro heq; apply hnew
                  have := s0.isLt; have := k0.isLt; have := src.isLt; have := k'.isLt
                  have hm1 : (l' * 27 + 16 + 2 * s0.val + k0.val) % 27 = 16 + 2 * s0.val + k0.val := by womega wb
                  exact ⟨rfl, by womega wb, Fin.ext (by womega wb), Fin.ext (by womega wb)⟩
                womega wb
              · simpa [pushGhostNext, hd] using hlt
            obtain ⟨h1, h2⟩ := inv.ordPushMetaWait l' d s0 k0 hlt0
            refine ⟨h1, ?_⟩
            by_cases hd : d = r
            · subst hd; simp only [pushGhostNext, Function.update_self]; rw [Function.update_of_ne (by womega wb)]; exact h2
            · simp [pushGhostNext, hd]; exact h2)
        (fun r' idx => by rw [push_sigWrite_same wb g r _ (by have := src.isLt; have := k'.isLt; womega wb)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [push_sigWrite_same wb g r _ (by have := src.isLt; have := k'.isLt; womega wb)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  case gr3Wait =>
    simp only [mkStep] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      have hge : (3 * (g.pEmit r / 27) + 3) * 2 ≤ gridBarCountAt wb g r := by
        simp only [Machine.count?, gridBar, Option.some.injEq] at hcnt'
        change Counter.value _ s.trace (gridBar r) = _ at hcnt'
        rw [inv.cntGridBar r] at hcnt'; subst hcnt'; exact hsat
      have hm47 : (g.pEmit r / 27) * metaSteps wb + (55 + intraShift wb) < g.mEmit r := by
        unfold gridBarCountAt metaGridArrAt pushGridArrCore at hge
        rw [show g.pEmit r % 27 = 26 by womega wb] at hge; split_ifs at hge <;> womega wb
      exact fwdInv_push_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by womega wb)) (hord.2.1 (by womega wb))
        (fun l' r' hlt => by
          by_cases hnew : r' = r ∧ l' = g.pEmit r / 27
          · rcases hnew with ⟨rfl, rfl⟩
            refine ⟨hm47, ?_⟩
            rw [show (g.pEmit r' / 27) * 27 + 26 = g.pEmit r' by womega wb]
            simp only [pushGhostNext, Function.update_self]; exact (inv.mEmitAt r' _ hm47).1
          · have hlt0 : l' * 27 + 26 < g.pEmit r' := by
              by_cases hr' : r' = r
              · subst hr'; simp only [pushGhostNext, Function.update_self] at hlt
                have hneL : l' ≠ g.pEmit r' / 27 := fun hl' => hnew ⟨rfl, hl'⟩; womega wb
              · simpa [pushGhostNext, hr'] using hlt
            obtain ⟨h1, h2⟩ := inv.ordGr3P l' r' hlt0
            refine ⟨h1, ?_⟩
            by_cases hr' : r' = r
            · subst hr'; simp only [pushGhostNext, Function.update_self]; rw [Function.update_of_ne (by womega wb)]; exact h2
            · simp [pushGhostNext, hr']; exact h2)
        (hord.2.2.2.1 (by womega wb)) (hord.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.1 (by womega wb)) (hord.2.2.2.2.2.2 (by womega wb))
        (fun r' idx => by rw [push_sigWrite_same wb g r _ (by womega wb)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [push_sigWrite_same wb g r _ (by womega wb)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  all_goals ((try split_ifs at hval) <;> (try have := ‹Fin 4›.isLt) <;> (try have := ‹Fin 2›.isLt) <;> womega wb)

private theorem fwdInv_step_fire {wb K reach p w L init g s u a h tl k final values} (hL : IsFwdLaunch wb false K .repaired reach p w L)
    (inv : FwdInvAt wb K reach p w L init g s)
    (atPC : s.pc a = some (.waiting h tl k))
    (events : FireGroup L a s.toMachine (h :: tl) final values)
    (hu : u = { final with pc := Function.update s.pc a (some (.ready (k values))) }) :
    ∃ g', FwdInvAt wb K reach p w L init g' u := by
  subst hu
  cases events with
  | @cons _ _ mem pending v _ _ _ _ _ _ fire_ rest =>
    cases hr : agentRole a with
    | none => rw [inv.pcNone a hr] at atPC; cases atPC
    | some pair =>
      rcases pair with ⟨isMeta, r⟩
      have ha := agentRole_eq_some_iff.mp hr
      cases isMeta with
      | true =>
        simp only [↓reduceIte] at ha; subst ha
        rcases inv.pcMeta r with ⟨_, hpc⟩ | ⟨hltK, hsegEq, hpc⟩ | ⟨_, _, hpc⟩
        · rw [hpc] at atPC; cases atPC
        · rw [hpc] at atPC; cases atPC; cases rest
          refine ⟨metaGhostNext g r s.history.length, ?_⟩
          by_cases h16 : g.mEmit r % metaSteps wb < 16
          · exact meta_fire_p0 hL inv r hltK hsegEq h16 fire_
          · by_cases h34 : g.mEmit r % metaSteps wb < 34
            · exact meta_fire_p12 hL inv r hltK hsegEq ⟨by womega wb, h34⟩ fire_
            · by_cases h42 : g.mEmit r % metaSteps wb < 42
              · exact meta_fire_p3 hL inv r hltK hsegEq ⟨by womega wb, h42⟩ fire_
              · exact meta_fire_p4 hL inv r hltK hsegEq (by womega wb) fire_
        · rw [hpc] at atPC; cases atPC
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
        rcases inv.pcPush r with ⟨_, hpc⟩ | ⟨hltK, hsegEq, hpc⟩ | ⟨_, _, hpc⟩
        · rw [hpc] at atPC; cases atPC
        · rw [hpc] at atPC; cases atPC; cases rest
          refine ⟨pushGhostNext g r s.history.length, ?_⟩
          by_cases h12 : g.pEmit r % 27 < 12
          · exact push_fire_p1 hL inv r hltK hsegEq h12 fire_
          · exact push_fire_p2 hL inv r hltK hsegEq (by womega wb) fire_
        · rw [hpc] at atPC; cases atPC

theorem fwdInv_step_deliver {wb K reach p w L init g s u pre post o b old} (hL : IsFwdLaunch wb false K .repaired reach p w L)
    (hfits : p.FitsRelay)
    (inv : FwdInvAt wb K reach p w L init g s)
    (hout : s.pending = pre ++ o :: post)
    (hbound : o.transfer.completion = some b)
    (hcnt : b.op = .add → s.toMachine.count? L.initialCount b.counter = some old)
    (hu : u = { s with
      mem := deliverMemory w s.toMachine o b old
      pending := pre ++ post
      history := s.history ++ [.delivered o.owner o.transfer o.start] }) :
    ∃ g', FwdInvAt wb K reach p w L init g' u := by
  subst hu
  obtain ⟨tag, htagK, htagInit, htagNotDeliv, hown, htr, hstart, hvals⟩ :=
    inv.pendingAll o (by rw [hout]; simp)
  have htrApp : ({ s with
      mem := deliverMemory w s.toMachine o b old
      pending := pre ++ post
      history := s.history ++ [.delivered o.owner o.transfer o.start] } : Config Nat).trace =
      s.trace ++ [(o.owner, .complete o.transfer)] := by
    simp [Machine.trace, List.filterMap_append, Occurrence.event?]
  have hstartLt : o.start < s.history.length := by
    rw [hstart]; unfold tagInitIdxAt
    cases hm : tag.isMeta
    · simp only [tagInitAt, hm, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at htagInit
      exact (inv.pEmitAt tag.rank (txInitStepAt wb tag) htagInit).1
    · simp only [tagInitAt, hm, ↓reduceIte, decide_eq_true_eq] at htagInit
      exact (inv.mEmitAt tag.rank (txInitStepAt wb tag) htagInit).1
  -- Update ghost depending on `tag`
  let g' : Ghost :=
    match tag with
    | .split _ s0 d =>
      { g with
        deliv := Function.update g.deliv tag true
        delivIdx := Function.update g.delivIdx tag s.history.length
        metaDelivCnt := fun d' s' k' => if d' = d ∧ s' = s0 ∧ k' = 0 then g.metaDelivCnt d' s' k' + 1 else g.metaDelivCnt d' s' k' }
    | .offset _ s0 d =>
      { g with
        deliv := Function.update g.deliv tag true
        delivIdx := Function.update g.delivIdx tag s.history.length
        metaDelivCnt := fun d' s' k' => if d' = d ∧ s' = s0 ∧ k' = 1 then g.metaDelivCnt d' s' k' + 1 else g.metaDelivCnt d' s' k' }
    | .data _ s0 _ =>
      { g with
        deliv := Function.update g.deliv tag true
        delivIdx := Function.update g.delivIdx tag s.history.length
        pushDelivCnt := Function.update g.pushDelivCnt s0 (g.pushDelivCnt s0 + 1) }
    | .fwd _ s0 d =>
      { g with
        deliv := Function.update g.deliv tag true
        delivIdx := Function.update g.delivIdx tag s.history.length
        fwdDelivCnt := Function.update g.fwdDelivCnt (relayOf s0 (nodeOf d)) (g.fwdDelivCnt (relayOf s0 (nodeOf d)) + 1) }
  have hdelivEq : g'.deliv = Function.update g.deliv tag true := by cases tag <;> rfl
  have hdelivIdxEq : g'.delivIdx = Function.update g.delivIdx tag s.history.length := by cases tag <;> rfl
  have hmSegEq : g'.mSeg = g.mSeg := by cases tag <;> rfl
  have hmEmitEq : g'.mEmit = g.mEmit := by cases tag <;> rfl
  have hpSegEq : g'.pSeg = g.pSeg := by cases tag <;> rfl
  have hpEmitEq : g'.pEmit = g.pEmit := by cases tag <;> rfl
  have hmSegIdxEq : g'.mSegIdx = g.mSegIdx := by cases tag <;> rfl
  have hmEmitIdxEq : g'.mEmitIdx = g.mEmitIdx := by cases tag <;> rfl
  have hpSegIdxEq : g'.pSegIdx = g.pSegIdx := by cases tag <;> rfl
  have hpEmitIdxEq : g'.pEmitIdx = g.pEmitIdx := by cases tag <;> rfl
  have htagInitEq : ∀ t, tagInitAt wb g' t = tagInitAt wb g t := fun t => by simp [tagInitAt, hmEmitEq, hpEmitEq]
  have htagInitIdxEq : ∀ t, tagInitIdxAt wb g' t = tagInitIdxAt wb g t := fun t => by simp [tagInitIdxAt, hmEmitIdxEq, hpEmitIdxEq]
  have hpeEq : peBarCountAt wb g' = peBarCountAt wb g := by simp [peBarCountAt, hmEmitEq]
  have hgrEq : ∀ r', gridBarCountAt wb g' r' = gridBarCountAt wb g r' := fun r' => by simp [gridBarCountAt, hmEmitEq, hpEmitEq]
  -- Pending preservation (exact nodup elimination)
  have hpAll' : ∀ o' ∈ pre ++ post, ∃ t : TxTag, t.launch < K ∧ tagInitAt wb g' t = true ∧ g'.deliv t = false ∧
      o'.owner = t.owner ∧ o'.transfer = t.transfer p ∧ o'.start = tagInitIdxAt wb g' t ∧ o'.values = none := by
    intro o' ho'
    have hmem : o' ∈ s.pending := by
      rw [hout]
      rcases List.mem_append.mp ho' with hpre | hpost
      · exact List.mem_append_left _ hpre
      · exact List.mem_append_right _ (List.mem_cons_of_mem _ hpost)
    obtain ⟨t, h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingAll o' hmem
    have hneStart : o'.start ≠ o.start := by
      rcases List.mem_append.mp ho' with hpre | hpost
      · obtain ⟨a1, a2, rfl⟩ := List.append_of_mem hpre
        exact inv.pendingNodup a1 o' a2 o post (by simpa [List.append_assoc] using hout)
      · obtain ⟨a1, a2, rfl⟩ := List.append_of_mem hpost
        exact (inv.pendingNodup pre o a1 o' a2 (by simpa [List.append_assoc] using hout)).symm
    have hneT : t ≠ tag := fun heq => hneStart (by rw [h6, hstart, heq])
    refine ⟨t, h1, by rw [htagInitEq]; exact h2, by rw [hdelivEq, Function.update_of_ne hneT]; exact h3,
      h4, h5, by rw [htagInitIdxEq]; exact h6, h7⟩
  have hpTag' : ∀ t : TxTag, t.launch < K → tagInitAt wb g' t = true → g'.deliv t = false →
      ∃ o' ∈ pre ++ post, o'.owner = t.owner ∧ o'.transfer = t.transfer p ∧ o'.start = tagInitIdxAt wb g' t := by
    intro t h1 h2 h3
    rw [htagInitEq] at h2
    have hneT : t ≠ tag := fun heq => by rw [hdelivEq, heq, Function.update_self] at h3; cases h3
    rw [hdelivEq, Function.update_of_ne hneT] at h3
    obtain ⟨o', ho', h4, h5, h6⟩ := inv.pendingOfTag t h1 h2 h3
    rw [hout] at ho'
    rcases List.mem_append.mp ho' with hpre | hpost
    · exact ⟨o', List.mem_append_left _ hpre, h4, h5, by rw [htagInitIdxEq]; exact h6⟩
    · rcases List.mem_cons.mp hpost with rfl | htl
      · exfalso; apply hneT
        have hstartEq : tagInitIdxAt wb g t = tagInitIdxAt wb g tag := h6.symm.trans hstart
        -- Distinct tags have distinct history initiation indices!
        cases hm1 : t.isMeta <;> cases hm2 : tag.isMeta
        · simp only [tagInitAt, tagInitIdxAt, hm1, hm2, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at h2 htagInit hstartEq
          have h1' := (inv.pEmitAt t.rank (txInitStepAt wb t) h2).2
          have h2' := (inv.pEmitAt tag.rank (txInitStepAt wb tag) htagInit).2
          rw [hstartEq, h2'] at h1'
          have hrk : t.rank = tag.rank :=
            pushCta_inj (Occurrence.issued.inj (Option.some.inj h1')).1.symm
          have hst : txInitStepAt wb t = txInitStepAt wb tag := by
            by_contra hne
            have hlt : txInitStepAt wb t < txInitStepAt wb tag ∨ txInitStepAt wb tag < txInitStepAt wb t := by womega wb
            rcases hlt with hlt | hlt
            · have hm := pEmitIdx_mono inv hlt (hrk ▸ htagInit); rw [hrk] at hstartEq hm; womega wb
            · have hm := pEmitIdx_mono inv hlt (hrk ▸ h2); rw [hrk] at hstartEq; womega wb
          exact txTag_inj_of_owner_step_at wb (hm1.trans hm2.symm) hrk hst
        · simp only [tagInitAt, tagInitIdxAt, hm1, hm2, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at h2 htagInit hstartEq
          have h1' := (inv.pEmitAt t.rank (txInitStepAt wb t) h2).2
          have h2' := (inv.mEmitAt tag.rank (txInitStepAt wb tag) htagInit).2
          rw [hstartEq, h2'] at h1'
          exact absurd (Occurrence.issued.inj (Option.some.inj h1')).1 (metaCta_ne_pushCta tag.rank t.rank)
        · simp only [tagInitAt, tagInitIdxAt, hm1, hm2, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at h2 htagInit hstartEq
          have h1' := (inv.mEmitAt t.rank (txInitStepAt wb t) h2).2
          have h2' := (inv.pEmitAt tag.rank (txInitStepAt wb tag) htagInit).2
          rw [hstartEq, h2'] at h1'
          exact absurd (Occurrence.issued.inj (Option.some.inj h1')).1.symm (metaCta_ne_pushCta t.rank tag.rank)
        · simp only [tagInitAt, tagInitIdxAt, hm1, hm2, ↓reduceIte, decide_eq_true_eq] at h2 htagInit hstartEq
          have h1' := (inv.mEmitAt t.rank (txInitStepAt wb t) h2).2
          have h2' := (inv.mEmitAt tag.rank (txInitStepAt wb tag) htagInit).2
          rw [hstartEq, h2'] at h1'
          have hrk : t.rank = tag.rank :=
            metaCta_inj (Occurrence.issued.inj (Option.some.inj h1')).1.symm
          have hst : txInitStepAt wb t = txInitStepAt wb tag := by
            by_contra hne
            have hlt : txInitStepAt wb t < txInitStepAt wb tag ∨ txInitStepAt wb tag < txInitStepAt wb t := by womega wb
            rcases hlt with hlt | hlt
            · have hm := mEmitIdx_mono inv hlt (hrk ▸ htagInit); rw [hrk] at hstartEq hm; womega wb
            · have hm := mEmitIdx_mono inv hlt (hrk ▸ h2); rw [hrk] at hstartEq; womega wb
          exact txTag_inj_of_owner_step_at wb (hm1.trans hm2.symm) hrk hst
      · exact ⟨o', List.mem_append_right _ htl, h4, h5, by rw [htagInitIdxEq]; exact h6⟩
  have hpNd' : ∀ pre' o₁ mid o₂ post', pre ++ post = pre' ++ o₁ :: mid ++ o₂ :: post' → o₁.start ≠ o₂.start := by
    intro pre' o₁ mid o₂ post' heq
    have heqR : pre ++ post = pre' ++ (o₁ :: mid ++ o₂ :: post') := by simpa [List.append_assoc] using heq
    have hsplit : ∃ a b c, pre ++ o :: post = a ++ o₁ :: b ++ o₂ :: c := by
      have hlen : pre.length ≤ pre'.length ∨ pre'.length < pre.length ∧ pre.length ≤ pre'.length + 1 + mid.length ∨ pre'.length + 1 + mid.length < pre.length := by womega wb
      rcases hlen with h1 | ⟨h1, h2⟩ | h3
      · have hpostEq : post = pre'.drop pre.length ++ o₁ :: mid ++ o₂ :: post' := by
          have := congrArg (List.drop pre.length) heqR
          rw [List.drop_left, List.drop_append_of_le_length h1] at this
          simpa [List.append_assoc] using this
        refine ⟨pre ++ o :: pre'.drop pre.length, mid, post', ?_⟩
        rw [hpostEq]; simp [List.append_assoc]
      · have h1' : pre' = pre.take pre'.length := by
          have := congrArg (List.take pre'.length) heqR
          rw [List.take_append_of_le_length (Nat.le_of_lt h1), List.take_left] at this; exact this.symm
        have hd1 : pre.drop pre'.length ++ post = o₁ :: mid ++ o₂ :: post' := by
          have := congrArg (List.drop pre'.length) heqR
          rw [List.drop_append_of_le_length (Nat.le_of_lt h1), List.drop_left] at this; exact this
        have hne : pre.drop pre'.length ≠ [] := by simp; womega wb
        obtain ⟨x, xs, hxs⟩ := List.exists_cons_of_ne_nil hne
        rw [hxs] at hd1; simp only [List.cons_append, List.cons.injEq] at hd1
        obtain ⟨rfl, hmidEq⟩ := hd1
        have hxsl : xs.length ≤ mid.length := by
          have := congrArg List.length hxs; simp at this; womega wb
        have hpostEq : post = mid.drop xs.length ++ o₂ :: post' := by
          have := congrArg (List.drop xs.length) hmidEq
          rw [List.drop_left, List.drop_append_of_le_length hxsl] at this; exact this
        refine ⟨pre', xs ++ o :: mid.drop xs.length, post', ?_⟩
        conv_lhs => rw [← List.take_append_drop pre'.length pre, ← h1', hxs, hpostEq]
        simp [List.append_assoc]
      · have hpreEq : pre' ++ o₁ :: mid ++ [o₂] = pre.take (pre'.length + 1 + mid.length + 1) := by
          have hle : pre'.length + 1 + mid.length + 1 ≤ pre.length := by womega wb
          have := congrArg (List.take (pre'.length + 1 + mid.length + 1)) heq
          rw [List.take_append_of_le_length hle] at this
          have htakeR : (pre' ++ o₁ :: mid ++ o₂ :: post').take (pre'.length + 1 + mid.length + 1) = pre' ++ o₁ :: mid ++ [o₂] := by
            have heqA : pre' ++ o₁ :: mid ++ o₂ :: post' = (pre' ++ o₁ :: mid ++ [o₂]) ++ post' := by simp [List.append_assoc]
            rw [heqA, List.take_left' (by simp; womega wb)]
          rw [htakeR] at this; exact this.symm
        refine ⟨pre', mid, pre.drop (pre'.length + 1 + mid.length + 1) ++ o :: post, ?_⟩
        conv_lhs => rw [← List.take_append_drop (pre'.length + 1 + mid.length + 1) pre, ← hpreEq]
        simp [List.append_assoc]
    obtain ⟨a, b', c, hfull⟩ := hsplit
    exact inv.pendingNodup a o₁ b' o₂ c (hout.trans hfull)
  -- Helper: lift deliv-based ordering lemmas
  have hdelivAt' : ∀ t : TxTag, g'.deliv t = true →
      t.launch < K ∧ tagInitAt wb g' t = true ∧
      g'.delivIdx t < (s.history ++ [Occurrence.delivered o.owner o.transfer o.start]).length ∧
      tagInitIdxAt wb g' t < g'.delivIdx t ∧
      (s.history ++ [Occurrence.delivered o.owner o.transfer o.start])[g'.delivIdx t]? =
        some (Occurrence.delivered t.owner (t.transfer p) (tagInitIdxAt wb g' t)) := by
    intro t ht
    rw [hdelivEq] at ht; rw [hdelivIdxEq, htagInitEq, htagInitIdxEq]
    by_cases heq : t = tag
    · subst heq; simp only [Function.update_self, List.length_append, List.length_singleton]
      exact ⟨htagK, htagInit, by womega wb, hstart ▸ hstartLt, by rw [hist_getElem?_append_self, hown, htr, hstart]⟩
    · rw [Function.update_of_ne heq] at ht ⊢
      obtain ⟨h1, h2, h3, h4, h5⟩ := inv.delivAt t ht
      exact ⟨h1, h2, by simp; womega wb, h4, by rw [hist_getElem?_append_left h3, h5]⟩
  have hhistEx' : ∀ idx x, (s.history ++ [.delivered o.owner o.transfer o.start])[idx]? = some x →
      (∃ r' k', k' < g'.mSeg r' ∧ idx = g'.mSegIdx r' k') ∨
      (∃ r' k', k' < g'.mEmit r' ∧ idx = g'.mEmitIdx r' k') ∨
      (∃ r' k', k' < g'.pSeg r' ∧ idx = g'.pSegIdx r' k') ∨
      (∃ r' k', k' < g'.pEmit r' ∧ idx = g'.pEmitIdx r' k') ∨
      (∃ t, g'.deliv t = true ∧ idx = g'.delivIdx t) := by
    intro idx x hx
    by_cases hlen : idx < s.history.length
    · rw [hist_getElem?_append_left hlen] at hx
      rcases inv.histExhaust idx x hx with h | h | h | h | ⟨t, hd, rfl⟩
      · exact Or.inl (by simpa [hmSegEq, hmSegIdxEq] using h)
      · exact Or.inr (Or.inl (by simpa [hmEmitEq, hmEmitIdxEq] using h))
      · exact Or.inr (Or.inr (Or.inl (by simpa [hpSegEq, hpSegIdxEq] using h)))
      · exact Or.inr (Or.inr (Or.inr (Or.inl (by simpa [hpEmitEq, hpEmitIdxEq] using h))))
      · have hne : t ≠ tag := fun heq => by rw [heq, htagNotDeliv] at hd; cases hd
        have h5 : ∃ t', g'.deliv t' = true ∧ g.delivIdx t = g'.delivIdx t' :=
          ⟨t, by rw [hdelivEq, Function.update_of_ne hne]; exact hd,
           by rw [hdelivIdxEq, Function.update_of_ne hne]⟩
        simp [h5]
    · have heq : idx = s.history.length := by
        have := (List.getElem?_eq_some_iff.mp hx).1; simp at this; womega wb
      subst heq
      have h5 : ∃ t', g'.deliv t' = true ∧ s.history.length = g'.delivIdx t' :=
        ⟨tag, by rw [hdelivEq, Function.update_self], by rw [hdelivIdxEq, Function.update_self]⟩
      simp [h5]
  -- Helper: existing deliv order invariants only consult tags with `g.deliv t = true`, so `t ≠ tag`!
  have hdelivOld : ∀ t, g.deliv t = true → g'.deliv t = true ∧ g'.delivIdx t = g.delivIdx t := by
    intro t hd
    have hne : t ≠ tag := fun heq => by rw [heq, htagNotDeliv] at hd; cases hd
    rw [hdelivEq, hdelivIdxEq, Function.update_of_ne hne, Function.update_of_ne hne]; exact ⟨hd, rfl⟩
  -- Now handle each of the 4 `tag` constructors for counts, signals, and memory!
  cases tag with
  | split l s0 d =>
    simp only [TxTag.transfer, splitPut, Option.some.injEq] at htr hbound
    rw [htr] at hbound; cases hbound
    -- Prove `g.metaDelivCnt d s0 0 = l` and `sigZeroCntAt wb (g.mEmit d) idx = l + 1`!
    have hcntEq : g.metaDelivCnt d s0 0 = l := by
      have hnotLt : ¬ (l < g.metaDelivCnt d s0 0) := fun hlt => by
        have hd := ((inv.metaDelivEq d s0 0).2 l htagK).mpr hlt
        simp [metaTag] at hd; rw [hd] at htagNotDeliv; cases htagNotDeliv
      have hle : l ≤ g.metaDelivCnt d s0 0 := by
        cases l with
        | zero => exact Nat.zero_le _
        | succ l0 =>
          have hinit' : (l0 + 1) * metaSteps wb + 16 + 2 * d.val < g.mEmit s0 := by
            simpa [tagInitAt, TxTag.isMeta, TxTag.rank, txInitStepAt] using htagInit
          have hdClose : l0 * metaSteps wb + (57 + intraShift wb) < g.mEmit d := (inv.ordPeClose l0 s0 d (by womega wb)).1
          have hd0 := (inv.ordMetaWait l0 d s0 0 (by womega wb)).1
          have hlK : l0 + 1 < K := htagK
          have hlt0 := ((inv.metaDelivEq d s0 0).2 l0 (by womega wb)).mp hd0
          womega wb
      womega wb
    let idx12 : Fin 12 := ⟨s0.val * 2 + 0, by womega wb⟩
    have hpe : l * metaSteps wb + 12 < g.mEmit d := by
      have hinit' : l * metaSteps wb + 16 + 2 * d.val < g.mEmit s0 := by
        simpa [tagInitAt, TxTag.isMeta, TxTag.rank, txInitStepAt] using htagInit
      exact (inv.ordPeOpen l s0 d (by womega wb)).1
    have hwr0 : sigWriteCntAt wb g d idx12 = l := by
      unfold sigWriteCntAt; dsimp only [idx12]; rw [dif_pos (by womega wb)]
      have h1 : (s0.val * 2 + 0) / 2 = s0.val := by womega wb
      have h2 : (s0.val * 2 + 0) % 2 = 0 := by womega wb
      simp [h1, h2, hcntEq]
    have hzEq : sigZeroCntAt wb (g.mEmit d) idx12 = l + 1 := by
      have hls := inv.sigLockstep d idx12
      have hzGe : l + 1 ≤ sigZeroCntAt wb (g.mEmit d) idx12 := by
        unfold sigZeroCntAt; dsimp only [idx12]; have := s0.isLt; split_ifs <;> womega wb
      womega wb
    have hcell := inv.memSig d idx12
    have hsc : sigCellOf d idx12 = metaSigCell d s0 0 := sigCellOf_meta d s0 0
    rw [hsc, hzEq, hwr0] at hcell
    simp only [show l + 1 ≠ 0 by womega wb, show l ≠ l + 1 by womega wb, ↓reduceIte] at hcell
    have hold0 : old = 0 := by
      have hr0 := hcnt rfl
      change (s.mem.cell (metaSigCell d s0 0)).readAs .nat = some old at hr0
      rw [hcell] at hr0; cases hr0; rfl
    subst hold0
    have hdm : deliverMemory w s.toMachine o ⟨.word (metaSigCell d s0 0), .add, 1, .shmem .release⟩ 0 =
        w.put (w.put s.mem (recvSplitsCell l d s0) (.of .nat (p.count s0 d))) (metaSigCell d s0 0) (.of .nat 1) := by
      unfold deliverMemory; rw [hvals, htr]
      simp [splitPut, bumpMem, SignalOp.apply, inv.memInSplits s0 d]
    have hdmCell : ∀ q, (deliverMemory w s.toMachine o ⟨.word (metaSigCell d s0 0), .add, 1, .shmem .release⟩ 0).cell q =
        if q = metaSigCell d s0 0 then .of .nat 1
        else if q = recvSplitsCell l d s0 then .of .nat (p.count s0 d)
        else s.mem.cell q := by
      intro q; rw [hdm]
      by_cases h1 : q = metaSigCell d s0 0
      · subst h1; rw [w.read_same, if_pos rfl]
      · rw [if_neg h1, w.read_other _ _ _ _ h1]
        by_cases h2 : q = recvSplitsCell l d s0
        · subst h2; rw [w.read_same, if_pos rfl]
        · rw [if_neg h2, w.read_other _ _ _ _ h2]
    refine ⟨g', inv.mBounds, inv.pBounds, inv.pcMeta, inv.pcPush, inv.pcNone,
      fun r' k' hk' => by
        rw [hmSegEq] at hk'; rw [hmSegIdxEq]
        obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k' hk'
        refine ⟨by simp; womega wb, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
        rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
        · exact Or.inl ⟨hkLt, (metaRepStepAt_seg_reads_writes_const wb p r' _ _ s.mem _).1,
            (metaRepStepAt_seg_reads_writes_const wb p r' _ _ s.mem _).2⟩
        · exact Or.inr hEnd,
      fun r' k' hk' => by rw [hmEmitEq] at hk'; rw [hmEmitIdxEq]; obtain ⟨hidx, hat⟩ := inv.mEmitAt r' k' hk'; exact ⟨by simp; womega wb, by rw [hist_getElem?_append_left hidx, hat]⟩,
      fun r' k' hk' => by
        rw [hpSegEq] at hk'; rw [hpSegIdxEq]
        obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k' hk'
        refine ⟨by simp; womega wb, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
        rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
        · exact Or.inl ⟨hkLt, (pushRepStep_seg_reads_writes_const p r' _ _ s.mem _).1,
            (pushRepStep_seg_reads_writes_const p r' _ _ s.mem _).2⟩
        · exact Or.inr hEnd,
      fun r' k' hk' => by rw [hpEmitEq] at hk'; rw [hpEmitIdxEq]; obtain ⟨hidx, hat⟩ := inv.pEmitAt r' k' hk'; exact ⟨by simp; womega wb, by rw [hist_getElem?_append_left hidx, hat]⟩,
      hdelivAt', inv.mMono, inv.pMono, hhistEx', hpAll', hpTag', hpNd',
      by rw [htrApp, counter_value_append_one, inv.cntPeBar, htr]; simp [Event.bump?, splitPut, peBar, hpeEq],
      fun n => by rw [htrApp, counter_value_append_one, inv.cntIntraBar n, htr]; simp [Event.bump?, splitPut, intraBar, intraBarCountAt, g'],
      fun r' => by rw [htrApp, counter_value_append_one, inv.cntGridBar r', htr]; simp [Event.bump?, splitPut, gridBar, hgrEq],
      fun r' => by rw [htrApp, counter_value_append_one, inv.cntPushDeliv r', htr]; simp [Event.bump?, splitPut, g'],
      fun r' => by rw [htrApp, counter_value_append_one, inv.cntFwdDeliv r', htr]; simp [Event.bump?, splitPut, g'],
      ?_, ?_, ?_,
      inv.ordPeOpen, inv.ordPeClose,
      inv.ordGr1M, inv.ordGr1P, inv.ordGr2M, inv.ordGr2P, inv.ordGr3M, inv.ordGr3P,
      fun l' d' s' k' hlt => by obtain ⟨hd, hi⟩ := inv.ordMetaWait l' d' s' k' hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' s' d' hnd hlt => by obtain ⟨hd, hi⟩ := inv.ordPushQuiet0 l' s' d' hnd hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' s' d' hnd hlt => by obtain ⟨hd, hi⟩ := inv.ordPushQuiet1 l' s' d' hnd hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      inv.ordRelayWait,
      fun l' rl sn hlt => by obtain ⟨hd, hi⟩ := inv.ordFwdQuiet0 l' rl sn hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' rl sn hlt => by obtain ⟨hd, hi⟩ := inv.ordFwdQuiet1 l' rl sn hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      inv.ordFwdWait, inv.ordPushFwdWait,
      fun l' d' s' k' hlt => by obtain ⟨hd, hi⟩ := inv.ordPushMetaWait l' d' s' k' hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      ?_, ?_,
      fun s' d' => by rw [hdmCell, if_neg (by simp [inSplitsCell, metaSigCell]), if_neg (by simp [inSplitsCell, recvSplitsCell])]; exact inv.memInSplits s' d',
      fun s' idx => by rw [hdmCell, if_neg (by simp [inputCell, metaSigCell]), if_neg (by simp [inputCell, recvSplitsCell])]; exact inv.memInput s' idx,
      fun r' d' h => by rw [hdmCell, if_neg (by simp [perNodeOffCell, metaSigCell]), if_neg (by simp [perNodeOffCell, recvSplitsCell])]; exact inv.memPerNodeOff r' d' h,
      fun r' d' h => by rw [hdmCell, if_neg (by simp [inOffCell, metaSigCell]), if_neg (by simp [inOffCell, recvSplitsCell])]; exact inv.memInOff r' d' h,
      fun l' d' s' hd => by
        rw [hdmCell]
        by_cases heq : l' = l ∧ d' = d ∧ s' = s0
        · rcases heq with ⟨rfl, rfl, rfl⟩; simp [recvSplitsCell, metaSigCell]
        · have hneT : TxTag.split l' s' d' ≠ .split l s0 d := fun h => heq (by cases h; exact ⟨rfl, rfl, rfl⟩)
          have hneR : recvSplitsCell l' d' s' ≠ recvSplitsCell l d s0 := fun h => heq (by obtain ⟨rfl, rfl, rfl⟩ := recvSplitsCell_inj h; exact ⟨rfl, rfl, rfl⟩)
          rw [if_neg (by simp [recvSplitsCell, metaSigCell]), if_neg hneR]
          simp only [g', Function.update_of_ne hneT] at hd
          exact inv.memRecvSplits l' d' s' hd,
      fun l' d' s' hd => by
        rw [hdmCell]; simp only [recvOffsetsCell, metaSigCell, recvSplitsCell, Addr.mk.injEq,
          show ("recv_offsets" : RegionName) ≠ "meta_signal" by decide,
          show ("recv_offsets" : RegionName) ≠ "recv_splits" by decide, and_false, false_and, ↓reduceIte]
        simp only [g', Function.update_of_ne (by simp : TxTag.offset l' s' d' ≠ .split l s0 d)] at hd
        exact inv.memRecvOffsets l' d' s' hd,
      fun d' s' h => by rw [hdmCell, if_neg (by simp [outSplitsCell, metaSigCell]), if_neg (by simp [outSplitsCell, recvSplitsCell])]; exact inv.memOutSplits d' s' h,
      fun d' s' h => by rw [hdmCell, if_neg (by simp [outOffCell, metaSigCell]), if_neg (by simp [outOffCell, recvSplitsCell])]; exact inv.memOutOff d' s' h,
      fun l' s' d' k' hk' hd => by
        rw [hdmCell]; simp only [Params.relayDataCell, relayCell, metaSigCell, recvSplitsCell, Addr.mk.injEq,
          show ("transfer_buffer" : RegionName) ≠ "meta_signal" by decide,
          show ("transfer_buffer" : RegionName) ≠ "recv_splits" by decide, and_false, false_and, ↓reduceIte]
        simp only [g', Function.update_of_ne (by simp : TxTag.data l' s' d' ≠ .split l s0 d)] at hd
        exact inv.memRelayData l' s' d' k' hk' hd,
      fun l' s' d' k' hk' hd => by
        rw [hdmCell]; simp only [Params.recvDataCell, recvCell, metaSigCell, recvSplitsCell, Addr.mk.injEq,
          show ("fwd_buffer" : RegionName) ≠ "meta_signal" by decide,
          show ("fwd_buffer" : RegionName) ≠ "recv_splits" by decide, and_false, false_and, ↓reduceIte]
        simp only [g', Function.update_of_ne (by simp : TxTag.fwd l' s' d' ≠ .split l s0 d)] at hd
        exact inv.memRecvData l' s' d' k' hk' hd,
      fun s' d' k' hk' h => by rw [hdmCell, if_neg (by simp [Params.outputDataCell, outputCell, metaSigCell]), if_neg (by simp [Params.outputDataCell, outputCell, recvSplitsCell])]; exact inv.memOutputData s' d' k' hk' h,
      fun q hq => by
        rw [hdmCell, if_neg (fun heq => hq (Or.inr (Or.inr (Or.inl ⟨d, idx12, by rw [hsc]; exact heq⟩)))),
          if_neg (fun heq => hq (Or.inr (Or.inl ⟨l, htagK, d, s0, Or.inl heq⟩)))]
        exact inv.memFrame q hq⟩
    · intro d' s' k'
      by_cases heq : d' = d ∧ s' = s0 ∧ k' = 0
      · rcases heq with ⟨rfl, rfl, rfl⟩
        have hlK : l < K := htagK
        simp only [g', metaTag, and_self, ↓reduceIte]
        refine ⟨by womega wb, fun l' hl' => ?_⟩
        by_cases hll : l' = l
        · subst hll; simp [hcntEq]
        · rw [Function.update_of_ne (by intro h; cases h; exact hll rfl)]
          have h0 := (inv.metaDelivEq d' s' 0).2 l' hl'
          simp only [metaTag, ↓reduceIte] at h0 ⊢
          rw [h0, hcntEq]; womega wb
      · simp only [g', heq, ↓reduceIte]
        refine ⟨(inv.metaDelivEq d' s' k').1, fun l' hl' => ?_⟩
        have hne : metaTag l' s' d' k' ≠ .split l s0 d := by
          unfold metaTag; split_ifs with hk0
          · intro h; cases h; exact heq ⟨rfl, rfl, hk0⟩
          · intro h; cases h
        rw [Function.update_of_ne hne]; exact (inv.metaDelivEq d' s' k').2 l' hl'
    · intro r'; simpa [g', pushDelivSum] using inv.pushDelivEq r'
    · intro r'; simpa [g', fwdDelivSum] using inv.fwdDelivEq r'
    · intro r' idx
      have hwrUpd : sigWriteCntAt wb g' r' idx = sigWriteCntAt wb g r' idx + (if r' = d ∧ idx = idx12 then 1 else 0) := by
        unfold sigWriteCntAt
        by_cases c8 : idx.val < 8
        · rw [dif_pos c8, dif_pos c8]; dsimp only [g']
          by_cases heq : r' = d ∧ idx = idx12
          · rcases heq with ⟨rfl, rfl⟩
            have h1 : idx12.val / 2 = s0.val := by dsimp only [idx12]; womega wb
            have h2 : idx12.val % 2 = 0 := by dsimp only [idx12]; womega wb
            simp [h1, h2]
          · rw [if_neg heq, Nat.add_zero, if_neg (by
              rintro ⟨rfl, hs', hk'⟩; apply heq; refine ⟨rfl, Fin.ext ?_⟩
              have h1 := congrArg Fin.val hs'; have h2 := congrArg Fin.val hk'; simp [idx12] at h1 h2 ⊢; womega wb)]
            rfl
        · rw [dif_neg c8, dif_neg c8]
          have hne : ¬ (r' = d ∧ idx = idx12) := by rintro ⟨_, rfl⟩; have := s0.isLt; dsimp only [idx12] at c8; womega wb
          rw [if_neg hne, Nat.add_zero]
      rw [hwrUpd]; by_cases heq : r' = d ∧ idx = idx12
      · rcases heq with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; rw [hzEq, hwr0]; womega wb
      · rw [if_neg heq, Nat.add_zero]; exact inv.sigLockstep r' idx
    · intro r' idx
      have hwrUpd : sigWriteCntAt wb g' r' idx = sigWriteCntAt wb g r' idx + (if r' = d ∧ idx = idx12 then 1 else 0) := by
        unfold sigWriteCntAt
        by_cases c8 : idx.val < 8
        · rw [dif_pos c8, dif_pos c8]; dsimp only [g']
          by_cases heq : r' = d ∧ idx = idx12
          · rcases heq with ⟨rfl, rfl⟩
            have h1 : idx12.val / 2 = s0.val := by dsimp only [idx12]; womega wb
            have h2 : idx12.val % 2 = 0 := by dsimp only [idx12]; womega wb
            simp [h1, h2]
          · rw [if_neg heq, Nat.add_zero, if_neg (by
              rintro ⟨rfl, hs', hk'⟩; apply heq; refine ⟨rfl, Fin.ext ?_⟩
              have h1 := congrArg Fin.val hs'; have h2 := congrArg Fin.val hk'; simp [idx12] at h1 h2 ⊢; womega wb)]
            rfl
        · rw [dif_neg c8, dif_neg c8]
          have hne : ¬ (r' = d ∧ idx = idx12) := by rintro ⟨_, rfl⟩; have := s0.isLt; dsimp only [idx12] at c8; womega wb
          rw [if_neg hne, Nat.add_zero]
      rw [hdmCell, hwrUpd]
      by_cases heq : r' = d ∧ idx = idx12
      · rcases heq with ⟨rfl, rfl⟩
        rw [hsc]; simp [g', hzEq, hwr0]
      · have hne : sigCellOf r' idx ≠ metaSigCell d s0 0 := by
          rw [← hsc]; exact fun h => heq (sigCellOf_inj h)
        have hne2 : sigCellOf r' idx ≠ recvSplitsCell l d s0 := by
          intro h; have := congrArg Addr.region h; unfold sigCellOf at this
          split_ifs at this <;> simp [metaSigCell, relaySigCell, fwdSigCell, recvSplitsCell] at this
        rw [if_neg hne, if_neg hne2, if_neg heq, Nat.add_zero]; exact inv.memSig r' idx
  | offset l s0 d =>
    simp only [TxTag.transfer, offsetPut, Option.some.injEq] at htr hbound
    rw [htr] at hbound; cases hbound
    have hcntEq : g.metaDelivCnt d s0 1 = l := by
      have hnotLt : ¬ (l < g.metaDelivCnt d s0 1) := fun hlt => by
        have hd := ((inv.metaDelivEq d s0 1).2 l htagK).mpr hlt
        simp [metaTag] at hd; rw [hd] at htagNotDeliv; cases htagNotDeliv
      have hle : l ≤ g.metaDelivCnt d s0 1 := by
        cases l with
        | zero => exact Nat.zero_le _
        | succ l0 =>
          have hinit' : (l0 + 1) * metaSteps wb + 17 + 2 * d.val < g.mEmit s0 := by
            simpa [tagInitAt, TxTag.isMeta, TxTag.rank, txInitStepAt] using htagInit
          have hdClose : l0 * metaSteps wb + (57 + intraShift wb) < g.mEmit d := (inv.ordPeClose l0 s0 d (by womega wb)).1
          have hd0 := (inv.ordMetaWait l0 d s0 1 (by womega wb)).1
          have hlK : l0 + 1 < K := htagK
          have hlt0 := ((inv.metaDelivEq d s0 1).2 l0 (by womega wb)).mp hd0
          womega wb
      womega wb
    let idx12 : Fin 12 := ⟨s0.val * 2 + 1, by womega wb⟩
    have hinit' : l * metaSteps wb + 17 + 2 * d.val < g.mEmit s0 := by
      simpa [tagInitAt, TxTag.isMeta, TxTag.rank, txInitStepAt] using htagInit
    have hpe : l * metaSteps wb + 12 < g.mEmit d := (inv.ordPeOpen l s0 d (by womega wb)).1
    have hwr0 : sigWriteCntAt wb g d idx12 = l := by
      unfold sigWriteCntAt; dsimp only [idx12]; rw [dif_pos (by womega wb)]
      have h1 : (s0.val * 2 + 1) / 2 = s0.val := by womega wb
      have h2 : (s0.val * 2 + 1) % 2 = 1 := by womega wb
      simp [h1, h2, hcntEq]
    have hzEq : sigZeroCntAt wb (g.mEmit d) idx12 = l + 1 := by
      have hls := inv.sigLockstep d idx12
      have hzGe : l + 1 ≤ sigZeroCntAt wb (g.mEmit d) idx12 := by
        unfold sigZeroCntAt; dsimp only [idx12]; have := s0.isLt; split_ifs <;> womega wb
      womega wb
    have hcell := inv.memSig d idx12
    have hsc : sigCellOf d idx12 = metaSigCell d s0 1 := sigCellOf_meta d s0 1
    rw [hsc, hzEq, hwr0] at hcell
    simp only [show l + 1 ≠ 0 by womega wb, show l ≠ l + 1 by womega wb, ↓reduceIte] at hcell
    have hold0 : old = 0 := by
      have hr0 := hcnt rfl
      change (s.mem.cell (metaSigCell d s0 1)).readAs .nat = some old at hr0
      rw [hcell] at hr0; cases hr0; rfl
    subst hold0
    have hperNode := inv.memPerNodeOff s0 d (by have := (inv.mBounds s0).1; womega wb)
    have hdm : deliverMemory w s.toMachine o ⟨.word (metaSigCell d s0 1), .add, 1, .shmem .release⟩ 0 =
        w.put (w.put s.mem (recvOffsetsCell l d s0) (.of .nat (p.perNodeOffset s0 d))) (metaSigCell d s0 1) (.of .nat 1) := by
      unfold deliverMemory; rw [hvals, htr]
      simp [offsetPut, bumpMem, SignalOp.apply, hperNode]
    have hdmCell : ∀ q, (deliverMemory w s.toMachine o ⟨.word (metaSigCell d s0 1), .add, 1, .shmem .release⟩ 0).cell q =
        if q = metaSigCell d s0 1 then .of .nat 1
        else if q = recvOffsetsCell l d s0 then .of .nat (p.perNodeOffset s0 d)
        else s.mem.cell q := by
      intro q; rw [hdm]
      by_cases h1 : q = metaSigCell d s0 1
      · subst h1; rw [w.read_same, if_pos rfl]
      · rw [if_neg h1, w.read_other _ _ _ _ h1]
        by_cases h2 : q = recvOffsetsCell l d s0
        · subst h2; rw [w.read_same, if_pos rfl]
        · rw [if_neg h2, w.read_other _ _ _ _ h2]
    refine ⟨g', inv.mBounds, inv.pBounds, inv.pcMeta, inv.pcPush, inv.pcNone,
      fun r' k' hk' => by
        rw [hmSegEq] at hk'; rw [hmSegIdxEq]
        obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k' hk'
        refine ⟨by simp; womega wb, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
        rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
        · exact Or.inl ⟨hkLt, (metaRepStepAt_seg_reads_writes_const wb p r' _ _ s.mem _).1,
            (metaRepStepAt_seg_reads_writes_const wb p r' _ _ s.mem _).2⟩
        · exact Or.inr hEnd,
      fun r' k' hk' => by rw [hmEmitEq] at hk'; rw [hmEmitIdxEq]; obtain ⟨hidx, hat⟩ := inv.mEmitAt r' k' hk'; exact ⟨by simp; womega wb, by rw [hist_getElem?_append_left hidx, hat]⟩,
      fun r' k' hk' => by
        rw [hpSegEq] at hk'; rw [hpSegIdxEq]
        obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k' hk'
        refine ⟨by simp; womega wb, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
        rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
        · exact Or.inl ⟨hkLt, (pushRepStep_seg_reads_writes_const p r' _ _ s.mem _).1,
            (pushRepStep_seg_reads_writes_const p r' _ _ s.mem _).2⟩
        · exact Or.inr hEnd,
      fun r' k' hk' => by rw [hpEmitEq] at hk'; rw [hpEmitIdxEq]; obtain ⟨hidx, hat⟩ := inv.pEmitAt r' k' hk'; exact ⟨by simp; womega wb, by rw [hist_getElem?_append_left hidx, hat]⟩,
      hdelivAt', inv.mMono, inv.pMono, hhistEx', hpAll', hpTag', hpNd',
      by rw [htrApp, counter_value_append_one, inv.cntPeBar, htr]; simp [Event.bump?, offsetPut, peBar, hpeEq],
      fun n => by rw [htrApp, counter_value_append_one, inv.cntIntraBar n, htr]; simp [Event.bump?, offsetPut, intraBar, intraBarCountAt, g'],
      fun r' => by rw [htrApp, counter_value_append_one, inv.cntGridBar r', htr]; simp [Event.bump?, offsetPut, gridBar, hgrEq],
      fun r' => by rw [htrApp, counter_value_append_one, inv.cntPushDeliv r', htr]; simp [Event.bump?, offsetPut, g'],
      fun r' => by rw [htrApp, counter_value_append_one, inv.cntFwdDeliv r', htr]; simp [Event.bump?, offsetPut, g'],
      ?_, ?_, ?_,
      inv.ordPeOpen, inv.ordPeClose,
      inv.ordGr1M, inv.ordGr1P, inv.ordGr2M, inv.ordGr2P, inv.ordGr3M, inv.ordGr3P,
      fun l' d' s' k' hlt => by obtain ⟨hd, hi⟩ := inv.ordMetaWait l' d' s' k' hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' s' d' hnd hlt => by obtain ⟨hd, hi⟩ := inv.ordPushQuiet0 l' s' d' hnd hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' s' d' hnd hlt => by obtain ⟨hd, hi⟩ := inv.ordPushQuiet1 l' s' d' hnd hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      inv.ordRelayWait,
      fun l' rl sn hlt => by obtain ⟨hd, hi⟩ := inv.ordFwdQuiet0 l' rl sn hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' rl sn hlt => by obtain ⟨hd, hi⟩ := inv.ordFwdQuiet1 l' rl sn hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      inv.ordFwdWait, inv.ordPushFwdWait,
      fun l' d' s' k' hlt => by obtain ⟨hd, hi⟩ := inv.ordPushMetaWait l' d' s' k' hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      ?_, ?_,
      fun s' d' => by rw [hdmCell, if_neg (by simp [inSplitsCell, metaSigCell]), if_neg (by simp [inSplitsCell, recvOffsetsCell])]; exact inv.memInSplits s' d',
      fun s' idx => by rw [hdmCell, if_neg (by simp [inputCell, metaSigCell]), if_neg (by simp [inputCell, recvOffsetsCell])]; exact inv.memInput s' idx,
      fun r' d' h => by rw [hdmCell, if_neg (by simp [perNodeOffCell, metaSigCell]), if_neg (by simp [perNodeOffCell, recvOffsetsCell])]; exact inv.memPerNodeOff r' d' h,
      fun r' d' h => by rw [hdmCell, if_neg (by simp [inOffCell, metaSigCell]), if_neg (by simp [inOffCell, recvOffsetsCell])]; exact inv.memInOff r' d' h,
      fun l' d' s' hd => by
        rw [hdmCell]; simp only [recvSplitsCell, metaSigCell, recvOffsetsCell, Addr.mk.injEq,
          show ("recv_splits" : RegionName) ≠ "meta_signal" by decide,
          show ("recv_splits" : RegionName) ≠ "recv_offsets" by decide, and_false, false_and, ↓reduceIte]
        simp only [g', Function.update_of_ne (by simp : TxTag.split l' s' d' ≠ .offset l s0 d)] at hd
        exact inv.memRecvSplits l' d' s' hd,
      fun l' d' s' hd => by
        rw [hdmCell]
        by_cases heq : l' = l ∧ d' = d ∧ s' = s0
        · rcases heq with ⟨rfl, rfl, rfl⟩; simp [recvOffsetsCell, metaSigCell]
        · have hneT : TxTag.offset l' s' d' ≠ .offset l s0 d := fun h => heq (by cases h; exact ⟨rfl, rfl, rfl⟩)
          have hneR : recvOffsetsCell l' d' s' ≠ recvOffsetsCell l d s0 := fun h => heq (by obtain ⟨rfl, rfl, rfl⟩ := recvOffsetsCell_inj h; exact ⟨rfl, rfl, rfl⟩)
          rw [if_neg (by simp [recvOffsetsCell, metaSigCell]), if_neg hneR]
          simp only [g', Function.update_of_ne hneT] at hd
          exact inv.memRecvOffsets l' d' s' hd,
      fun d' s' h => by rw [hdmCell, if_neg (by simp [outSplitsCell, metaSigCell]), if_neg (by simp [outSplitsCell, recvOffsetsCell])]; exact inv.memOutSplits d' s' h,
      fun d' s' h => by rw [hdmCell, if_neg (by simp [outOffCell, metaSigCell]), if_neg (by simp [outOffCell, recvOffsetsCell])]; exact inv.memOutOff d' s' h,
      fun l' s' d' k' hk' hd => by
        rw [hdmCell]; simp only [Params.relayDataCell, relayCell, metaSigCell, recvOffsetsCell, Addr.mk.injEq,
          show ("transfer_buffer" : RegionName) ≠ "meta_signal" by decide,
          show ("transfer_buffer" : RegionName) ≠ "recv_offsets" by decide, and_false, false_and, ↓reduceIte]
        simp only [g', Function.update_of_ne (by simp : TxTag.data l' s' d' ≠ .offset l s0 d)] at hd
        exact inv.memRelayData l' s' d' k' hk' hd,
      fun l' s' d' k' hk' hd => by
        rw [hdmCell]; simp only [Params.recvDataCell, recvCell, metaSigCell, recvOffsetsCell, Addr.mk.injEq,
          show ("fwd_buffer" : RegionName) ≠ "meta_signal" by decide,
          show ("fwd_buffer" : RegionName) ≠ "recv_offsets" by decide, and_false, false_and, ↓reduceIte]
        simp only [g', Function.update_of_ne (by simp : TxTag.fwd l' s' d' ≠ .offset l s0 d)] at hd
        exact inv.memRecvData l' s' d' k' hk' hd,
      fun s' d' k' hk' h => by rw [hdmCell, if_neg (by simp [Params.outputDataCell, outputCell, metaSigCell]), if_neg (by simp [Params.outputDataCell, outputCell, recvOffsetsCell])]; exact inv.memOutputData s' d' k' hk' h,
      fun q hq => by
        rw [hdmCell, if_neg (fun heq => hq (Or.inr (Or.inr (Or.inl ⟨d, idx12, by rw [hsc]; exact heq⟩)))),
          if_neg (fun heq => hq (Or.inr (Or.inl ⟨l, htagK, d, s0, Or.inr heq⟩)))]
        exact inv.memFrame q hq⟩
    · intro d' s' k'
      by_cases heq : d' = d ∧ s' = s0 ∧ k' = 1
      · rcases heq with ⟨rfl, rfl, rfl⟩
        have hlK : l < K := htagK
        simp only [g', metaTag, and_self, ↓reduceIte]
        refine ⟨by womega wb, fun l' hl' => ?_⟩
        by_cases hll : l' = l
        · subst hll; simp [hcntEq]
        · rw [Function.update_of_ne (by intro h; cases h; exact hll rfl)]
          have h0 := (inv.metaDelivEq d' s' 1).2 l' hl'
          simp only [metaTag, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at h0 ⊢
          rw [h0, hcntEq]; womega wb
      · simp only [g', heq, ↓reduceIte]
        refine ⟨(inv.metaDelivEq d' s' k').1, fun l' hl' => ?_⟩
        have hne : metaTag l' s' d' k' ≠ .offset l s0 d := by
          unfold metaTag; split_ifs with hk0
          · intro h; cases h
          · intro h; cases h; apply heq; refine ⟨rfl, rfl, ?_⟩; fin_cases k' <;> simp at hk0 ⊢
        rw [Function.update_of_ne hne]; exact (inv.metaDelivEq d' s' k').2 l' hl'
    · intro r'; simpa [g', pushDelivSum] using inv.pushDelivEq r'
    · intro r'; simpa [g', fwdDelivSum] using inv.fwdDelivEq r'
    · intro r' idx
      have hwrUpd : sigWriteCntAt wb g' r' idx = sigWriteCntAt wb g r' idx + (if r' = d ∧ idx = idx12 then 1 else 0) := by
        unfold sigWriteCntAt
        by_cases c8 : idx.val < 8
        · rw [dif_pos c8, dif_pos c8]; dsimp only [g']
          by_cases heq : r' = d ∧ idx = idx12
          · rcases heq with ⟨rfl, rfl⟩
            have h1 : idx12.val / 2 = s0.val := by dsimp only [idx12]; womega wb
            have h2 : idx12.val % 2 = 1 := by dsimp only [idx12]; womega wb
            simp [h1, h2]
          · rw [if_neg heq, Nat.add_zero, if_neg (by
              rintro ⟨rfl, hs', hk'⟩; apply heq; refine ⟨rfl, Fin.ext ?_⟩
              have h1 := congrArg Fin.val hs'; have h2 := congrArg Fin.val hk'; simp [idx12] at h1 h2 ⊢; womega wb)]
            rfl
        · rw [dif_neg c8, dif_neg c8]
          have hne : ¬ (r' = d ∧ idx = idx12) := by rintro ⟨_, rfl⟩; have := s0.isLt; dsimp only [idx12] at c8; womega wb
          rw [if_neg hne, Nat.add_zero]
      rw [hwrUpd]; by_cases heq : r' = d ∧ idx = idx12
      · rcases heq with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; rw [hzEq, hwr0]; womega wb
      · rw [if_neg heq, Nat.add_zero]; exact inv.sigLockstep r' idx
    · intro r' idx
      have hwrUpd : sigWriteCntAt wb g' r' idx = sigWriteCntAt wb g r' idx + (if r' = d ∧ idx = idx12 then 1 else 0) := by
        unfold sigWriteCntAt
        by_cases c8 : idx.val < 8
        · rw [dif_pos c8, dif_pos c8]; dsimp only [g']
          by_cases heq : r' = d ∧ idx = idx12
          · rcases heq with ⟨rfl, rfl⟩
            have h1 : idx12.val / 2 = s0.val := by dsimp only [idx12]; womega wb
            have h2 : idx12.val % 2 = 1 := by dsimp only [idx12]; womega wb
            simp [h1, h2]
          · rw [if_neg heq, Nat.add_zero, if_neg (by
              rintro ⟨rfl, hs', hk'⟩; apply heq; refine ⟨rfl, Fin.ext ?_⟩
              have h1 := congrArg Fin.val hs'; have h2 := congrArg Fin.val hk'; simp [idx12] at h1 h2 ⊢; womega wb)]
            rfl
        · rw [dif_neg c8, dif_neg c8]
          have hne : ¬ (r' = d ∧ idx = idx12) := by rintro ⟨_, rfl⟩; have := s0.isLt; dsimp only [idx12] at c8; womega wb
          rw [if_neg hne, Nat.add_zero]
      rw [hdmCell, hwrUpd]
      by_cases heq : r' = d ∧ idx = idx12
      · rcases heq with ⟨rfl, rfl⟩
        rw [hsc]; simp [g', hzEq, hwr0]
      · have hne : sigCellOf r' idx ≠ metaSigCell d s0 1 := by
          rw [← hsc]; exact fun h => heq (sigCellOf_inj h)
        have hne2 : sigCellOf r' idx ≠ recvOffsetsCell l d s0 := by
          intro h; have := congrArg Addr.region h; unfold sigCellOf at this
          split_ifs at this <;> simp [metaSigCell, relaySigCell, fwdSigCell, recvOffsetsCell] at this
        rw [if_neg hne, if_neg hne2, if_neg heq, Nat.add_zero]; exact inv.memSig r' idx
  | data l s0 d =>
    simp only [TxTag.transfer, dataPut, Option.some.injEq] at htr hbound
    rw [htr] at hbound; cases hbound
    have hndDst : ((List.range (p.count s0 d * p.H)).map (p.relayDataCell l s0 d)).Nodup := by
      rw [List.nodup_map_iff_inj_on List.nodup_range]
      intro k₁ hk₁ k₂ hk₂ heq
      rw [List.mem_range] at hk₁ hk₂
      have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hk₁ | succ _ => womega wb
      exact (p.relayDataCell_inj hfits hH hk₁ hk₂ heq).2.2.2
    have hdm : deliverMemory w s.toMachine o ⟨.delivered (pushCta s0), .add, 1, .shmem .release⟩ old =
        (((List.range (p.count s0 d * p.H)).map (p.relayDataCell l s0 d)).zip
          ((List.range (p.count s0 d * p.H)).map (fun k => init.cell (p.sendDataCell s0 d k)))).foldl
          (fun acc (pair : Addr × MemCell) => w.put acc pair.1 pair.2) s.mem := by
      unfold deliverMemory; rw [hvals, htr]
      simp only [dataPut, Option.getD_none, bumpMem, List.map_map]
      congr 2; exact List.map_congr_left fun k _ => inv.memInput s0 _
    have hdmOther : ∀ q, (∀ k < p.count s0 d * p.H, q ≠ p.relayDataCell l s0 d k) →
        (deliverMemory w s.toMachine o ⟨.delivered (pushCta s0), .add, 1, .shmem .release⟩ old).cell q = s.mem.cell q := by
      intro q hne; rw [hdm]
      apply foldl_put_other w _ s.mem
      intro pair hp
      obtain ⟨k, hk, rfl⟩ := zip_map_mem_elim _ _ _ hp
      exact (hne k (List.mem_range.mp hk)).symm
    have hdmAt : ∀ k < p.count s0 d * p.H,
        (deliverMemory w s.toMachine o ⟨.delivered (pushCta s0), .add, 1, .shmem .release⟩ old).cell (p.relayDataCell l s0 d k) =
          init.cell (p.sendDataCell s0 d k) := by
      intro k hk; rw [hdm]
      exact foldl_put_mem_nodup w _ s.mem (by rw [zip_map_fst]; exact hndDst)
        (zip_map_mem _ _ _ (List.mem_range.mpr hk))
    have hdmNonRel : ∀ q, q.region ≠ ("transfer_buffer" : RegionName) →
        (deliverMemory w s.toMachine o ⟨.delivered (pushCta s0), .add, 1, .shmem .release⟩ old).cell q = s.mem.cell q :=
      fun q hreg => hdmOther q (fun k _ heq => hreg (by rw [heq]; rfl))
    refine ⟨g', inv.mBounds, inv.pBounds, inv.pcMeta, inv.pcPush, inv.pcNone,
      fun r' k' hk' => by
        rw [hmSegEq] at hk'; rw [hmSegIdxEq]
        obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k' hk'
        refine ⟨by simp; womega wb, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
        rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
        · exact Or.inl ⟨hkLt, (metaRepStepAt_seg_reads_writes_const wb p r' _ _ s.mem _).1,
            (metaRepStepAt_seg_reads_writes_const wb p r' _ _ s.mem _).2⟩
        · exact Or.inr hEnd,
      fun r' k' hk' => by rw [hmEmitEq] at hk'; rw [hmEmitIdxEq]; obtain ⟨hidx, hat⟩ := inv.mEmitAt r' k' hk'; exact ⟨by simp; womega wb, by rw [hist_getElem?_append_left hidx, hat]⟩,
      fun r' k' hk' => by
        rw [hpSegEq] at hk'; rw [hpSegIdxEq]
        obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k' hk'
        refine ⟨by simp; womega wb, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
        rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
        · exact Or.inl ⟨hkLt, (pushRepStep_seg_reads_writes_const p r' _ _ s.mem _).1,
            (pushRepStep_seg_reads_writes_const p r' _ _ s.mem _).2⟩
        · exact Or.inr hEnd,
      fun r' k' hk' => by rw [hpEmitEq] at hk'; rw [hpEmitIdxEq]; obtain ⟨hidx, hat⟩ := inv.pEmitAt r' k' hk'; exact ⟨by simp; womega wb, by rw [hist_getElem?_append_left hidx, hat]⟩,
      hdelivAt', inv.mMono, inv.pMono, hhistEx', hpAll', hpTag', hpNd',
      by rw [htrApp, counter_value_append_one, inv.cntPeBar, htr]; simp [Event.bump?, dataPut, peBar, hpeEq],
      fun n => by rw [htrApp, counter_value_append_one, inv.cntIntraBar n, htr]; simp [Event.bump?, dataPut, intraBar, intraBarCountAt, g'],
      fun r' => by rw [htrApp, counter_value_append_one, inv.cntGridBar r', htr]; simp [Event.bump?, dataPut, gridBar, hgrEq],
      fun r' => by
        rw [htrApp, counter_value_append_one, inv.cntPushDeliv r', htr]
        by_cases hr' : r' = s0
        · subst hr'; simp [g', Event.bump?, dataPut, SignalOp.apply]
        · have hne : pushCta s0 ≠ pushCta r' := fun h => hr' (pushCta_inj h).symm
          simp [g', Function.update_of_ne hr', Event.bump?, dataPut, hne],
      fun r' => by
        rw [htrApp, counter_value_append_one, inv.cntFwdDeliv r', htr]
        simp [g', Event.bump?, dataPut, Ne.symm (metaCta_ne_pushCta r' s0)],
      fun d' s' k' => by
        refine ⟨(inv.metaDelivEq d' s' k').1, fun l' hl' => ?_⟩
        have hne : metaTag l' s' d' k' ≠ .data l s0 d := by unfold metaTag; split_ifs <;> simp
        simpa [g', Function.update_of_ne hne] using (inv.metaDelivEq d' s' k').2 l' hl',
      ?_,
      fun r' => by simpa [g', fwdDelivSum] using inv.fwdDelivEq r',
      inv.ordPeOpen, inv.ordPeClose,
      inv.ordGr1M, inv.ordGr1P, inv.ordGr2M, inv.ordGr2P, inv.ordGr3M, inv.ordGr3P,
      fun l' d' s' k' hlt => by obtain ⟨hd, hi⟩ := inv.ordMetaWait l' d' s' k' hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' s' d' hnd hlt => by obtain ⟨hd, hi⟩ := inv.ordPushQuiet0 l' s' d' hnd hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' s' d' hnd hlt => by obtain ⟨hd, hi⟩ := inv.ordPushQuiet1 l' s' d' hnd hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      inv.ordRelayWait,
      fun l' rl sn hlt => by obtain ⟨hd, hi⟩ := inv.ordFwdQuiet0 l' rl sn hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' rl sn hlt => by obtain ⟨hd, hi⟩ := inv.ordFwdQuiet1 l' rl sn hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      inv.ordFwdWait, inv.ordPushFwdWait,
      fun l' d' s' k' hlt => by obtain ⟨hd, hi⟩ := inv.ordPushMetaWait l' d' s' k' hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      inv.sigLockstep,
      fun r' idx => by
        rw [hdmNonRel _ (by unfold sigCellOf; split_ifs <;> simp [metaSigCell, relaySigCell, fwdSigCell])]
        exact inv.memSig r' idx,
      fun s' d' => by rw [hdmNonRel _ (by simp [inSplitsCell])]; exact inv.memInSplits s' d',
      fun s' idx => by rw [hdmNonRel _ (by simp [inputCell])]; exact inv.memInput s' idx,
      fun r' d' h => by rw [hdmNonRel _ (by simp [perNodeOffCell])]; exact inv.memPerNodeOff r' d' h,
      fun r' d' h => by rw [hdmNonRel _ (by simp [inOffCell])]; exact inv.memInOff r' d' h,
      fun l' d' s' hd => by
        rw [hdmNonRel _ (by simp [recvSplitsCell])]
        simp only [g', Function.update_of_ne (by simp : TxTag.split l' s' d' ≠ .data l s0 d)] at hd
        exact inv.memRecvSplits l' d' s' hd,
      fun l' d' s' hd => by
        rw [hdmNonRel _ (by simp [recvOffsetsCell])]
        simp only [g', Function.update_of_ne (by simp : TxTag.offset l' s' d' ≠ .data l s0 d)] at hd
        exact inv.memRecvOffsets l' d' s' hd,
      fun d' s' h => by rw [hdmNonRel _ (by simp [outSplitsCell])]; exact inv.memOutSplits d' s' h,
      fun d' s' h => by rw [hdmNonRel _ (by simp [outOffCell])]; exact inv.memOutOff d' s' h,
      fun l' s' d' k' hk' hd => by
        by_cases heq : l' = l ∧ s' = s0 ∧ d' = d
        · rcases heq with ⟨rfl, rfl, rfl⟩; exact hdmAt k' hk'
        · have hneT : TxTag.data l' s' d' ≠ .data l s0 d := fun h => heq (by cases h; exact ⟨rfl, rfl, rfl⟩)
          rw [hdmOther _ (fun k'' hk'' hcell => by
            have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hk' | succ _ => womega wb
            obtain ⟨rfl, rfl, rfl, _⟩ := p.relayDataCell_inj hfits hH hk' hk'' hcell
            exact heq ⟨rfl, rfl, rfl⟩)]
          simp only [g', Function.update_of_ne hneT] at hd
          exact inv.memRelayData l' s' d' k' hk' hd,
      fun l' s' d' k' hk' hd => by
        rw [hdmNonRel _ (by simp [Params.recvDataCell, recvCell])]
        simp only [g', Function.update_of_ne (by simp : TxTag.fwd l' s' d' ≠ .data l s0 d)] at hd
        exact inv.memRecvData l' s' d' k' hk' hd,
      fun s' d' k' hk' h => by rw [hdmNonRel _ (by simp [Params.outputDataCell, outputCell])]; exact inv.memOutputData s' d' k' hk' h,
      fun q hq => by
        rw [hdmOther q (fun k hk heq => hq (Or.inr (Or.inr (Or.inr (Or.inl ⟨l, htagK, s0, d, k, hk, Or.inl heq⟩)))))]
        exact inv.memFrame q hq⟩
    · intro r'; by_cases hr' : r' = s0
      · subst hr'; simp only [g', Function.update_self, inv.pushDelivEq r', pushDelivSum]
        symm; apply list_sum_map_update (l := l) htagK
        · intro j _ hne
          simp [Function.update_of_ne (show TxTag.data j r' 0 ≠ .data l r' d by intro h; cases h; exact hne rfl),
            Function.update_of_ne (show TxTag.data j r' 1 ≠ .data l r' d by intro h; cases h; exact hne rfl),
            Function.update_of_ne (show TxTag.data j r' 2 ≠ .data l r' d by intro h; cases h; exact hne rfl),
            Function.update_of_ne (show TxTag.data j r' 3 ≠ .data l r' d by intro h; cases h; exact hne rfl)]
        · obtain rfl | rfl | rfl | rfl : d = 0 ∨ d = 1 ∨ d = 2 ∨ d = 3 := by fin_cases d <;> simp
          all_goals (simp [Function.update, htagNotDeliv, b2n]; try womega wb)
      · simp only [g', Function.update_of_ne hr', inv.pushDelivEq r', pushDelivSum]
        congr 1; exact List.map_congr_left fun j _ => by
          simp [Function.update_of_ne (show TxTag.data j r' 0 ≠ .data l s0 d by intro h; cases h; exact hr' rfl),
            Function.update_of_ne (show TxTag.data j r' 1 ≠ .data l s0 d by intro h; cases h; exact hr' rfl),
            Function.update_of_ne (show TxTag.data j r' 2 ≠ .data l s0 d by intro h; cases h; exact hr' rfl),
            Function.update_of_ne (show TxTag.data j r' 3 ≠ .data l s0 d by intro h; cases h; exact hr' rfl)]
  | fwd l s0 d =>
    simp only [TxTag.transfer, fwdPut, Option.some.injEq] at htr hbound
    rw [htr] at hbound; cases hbound
    set rl := relayOf s0 (nodeOf d)
    -- Prove Hop-1 `dataPut l s0 d` ALREADY delivered before `metaCta rl` initiated `fwdPut l s0 d`!
    have hdataDeliv : g.deliv (.data l s0 d) = true := by
      have hinit' : l * metaSteps wb + (if localRankOf d = 0 then 34 else 38) + (nodeOf s0).val < g.mEmit rl := by
        simpa [tagInitAt, TxTag.isMeta, TxTag.rank, txInitStepAt] using htagInit
      have hrw : l * metaSteps wb + 32 + (nodeOf s0).val < g.mEmit rl := by
        rcases fin2_cases (localRankOf d) with hlr | hlr <;> simp [hlr] at hinit' <;> womega wb
      have hrlW := (inv.ordRelayWait l rl (nodeOf s0) hrw).1
      have hsEq : rankOf (nodeOf s0) (localRankOf rl) = s0 := by simp [rl, relayOf]
      have hndEq : nodeOf rl = nodeOf d := by simp [rl, relayOf]
      rw [hsEq, hndEq] at hrlW
      rcases fin2_cases (nodeOf d) with hnd | hnd
      · simp only [hnd, ↓reduceIte] at hrlW
        exact (inv.ordPushQuiet0 l s0 d hnd (by womega wb)).1
      · simp only [hnd, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hrlW
        exact (inv.ordPushQuiet1 l s0 d hnd (by womega wb)).1
    have hndDst : ((List.range (p.count s0 d * p.H)).map (p.recvDataCell l s0 d)).Nodup := by
      rw [List.nodup_map_iff_inj_on List.nodup_range]
      intro k₁ hk₁ k₂ hk₂ heq
      rw [List.mem_range] at hk₁ hk₂
      have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hk₁ | succ _ => womega wb
      exact (p.recvDataCell_inj hfits hH hk₁ hk₂ heq).2.2.2
    have hdm : deliverMemory w s.toMachine o ⟨.delivered (metaCta rl), .add, 1, .shmem .release⟩ old =
        (((List.range (p.count s0 d * p.H)).map (p.recvDataCell l s0 d)).zip
          ((List.range (p.count s0 d * p.H)).map (fun k => init.cell (p.sendDataCell s0 d k)))).foldl
          (fun acc (pair : Addr × MemCell) => w.put acc pair.1 pair.2) s.mem := by
      unfold deliverMemory; rw [hvals, htr]
      simp only [fwdPut, Option.getD_none, bumpMem, List.map_map]
      congr 2; exact List.map_congr_left fun k hk => inv.memRelayData l s0 d k (List.mem_range.mp hk) hdataDeliv
    have hdmOther : ∀ q, (∀ k < p.count s0 d * p.H, q ≠ p.recvDataCell l s0 d k) →
        (deliverMemory w s.toMachine o ⟨.delivered (metaCta rl), .add, 1, .shmem .release⟩ old).cell q = s.mem.cell q := by
      intro q hne; rw [hdm]
      apply foldl_put_other w _ s.mem
      intro pair hp
      obtain ⟨k, hk, rfl⟩ := zip_map_mem_elim _ _ _ hp
      exact (hne k (List.mem_range.mp hk)).symm
    have hdmAt : ∀ k < p.count s0 d * p.H,
        (deliverMemory w s.toMachine o ⟨.delivered (metaCta rl), .add, 1, .shmem .release⟩ old).cell (p.recvDataCell l s0 d k) =
          init.cell (p.sendDataCell s0 d k) := by
      intro k hk; rw [hdm]
      exact foldl_put_mem_nodup w _ s.mem (by rw [zip_map_fst]; exact hndDst)
        (zip_map_mem _ _ _ (List.mem_range.mpr hk))
    have hdmNonRecv : ∀ q, q.region ≠ ("fwd_buffer" : RegionName) →
        (deliverMemory w s.toMachine o ⟨.delivered (metaCta rl), .add, 1, .shmem .release⟩ old).cell q = s.mem.cell q :=
      fun q hreg => hdmOther q (fun k _ heq => hreg (by rw [heq]; rfl))
    refine ⟨g', inv.mBounds, inv.pBounds, inv.pcMeta, inv.pcPush, inv.pcNone,
      fun r' k' hk' => by
        rw [hmSegEq] at hk'; rw [hmSegIdxEq]
        obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k' hk'
        refine ⟨by simp; womega wb, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
        rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
        · exact Or.inl ⟨hkLt, (metaRepStepAt_seg_reads_writes_const wb p r' _ _ s.mem _).1,
            (metaRepStepAt_seg_reads_writes_const wb p r' _ _ s.mem _).2⟩
        · exact Or.inr hEnd,
      fun r' k' hk' => by rw [hmEmitEq] at hk'; rw [hmEmitIdxEq]; obtain ⟨hidx, hat⟩ := inv.mEmitAt r' k' hk'; exact ⟨by simp; womega wb, by rw [hist_getElem?_append_left hidx, hat]⟩,
      fun r' k' hk' => by
        rw [hpSegEq] at hk'; rw [hpSegIdxEq]
        obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k' hk'
        refine ⟨by simp; womega wb, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
        rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
        · exact Or.inl ⟨hkLt, (pushRepStep_seg_reads_writes_const p r' _ _ s.mem _).1,
            (pushRepStep_seg_reads_writes_const p r' _ _ s.mem _).2⟩
        · exact Or.inr hEnd,
      fun r' k' hk' => by rw [hpEmitEq] at hk'; rw [hpEmitIdxEq]; obtain ⟨hidx, hat⟩ := inv.pEmitAt r' k' hk'; exact ⟨by simp; womega wb, by rw [hist_getElem?_append_left hidx, hat]⟩,
      hdelivAt', inv.mMono, inv.pMono, hhistEx', hpAll', hpTag', hpNd',
      by rw [htrApp, counter_value_append_one, inv.cntPeBar, htr]; simp [Event.bump?, fwdPut, peBar, hpeEq],
      fun n => by rw [htrApp, counter_value_append_one, inv.cntIntraBar n, htr]; simp [Event.bump?, fwdPut, intraBar, intraBarCountAt, g'],
      fun r' => by rw [htrApp, counter_value_append_one, inv.cntGridBar r', htr]; simp [Event.bump?, fwdPut, gridBar, hgrEq],
      fun r' => by
        rw [htrApp, counter_value_append_one, inv.cntPushDeliv r', htr]
        simp [g', Event.bump?, fwdPut, metaCta_ne_pushCta rl r'],
      fun r' => by
        rw [htrApp, counter_value_append_one, inv.cntFwdDeliv r', htr]
        by_cases hr' : r' = rl
        · subst hr'; simp [g', Event.bump?, fwdPut, SignalOp.apply, rl]
        · have hne : metaCta rl ≠ metaCta r' := fun h => hr' (metaCta_inj h).symm
          simp [g', Function.update_of_ne hr', Event.bump?, fwdPut, hne, rl],
      fun d' s' k' => by
        refine ⟨(inv.metaDelivEq d' s' k').1, fun l' hl' => ?_⟩
        have hne : metaTag l' s' d' k' ≠ .fwd l s0 d := by unfold metaTag; split_ifs <;> simp
        simpa [g', Function.update_of_ne hne] using (inv.metaDelivEq d' s' k').2 l' hl',
      fun r' => by simpa [g', pushDelivSum] using inv.pushDelivEq r',
      ?_,
      inv.ordPeOpen, inv.ordPeClose,
      inv.ordGr1M, inv.ordGr1P, inv.ordGr2M, inv.ordGr2P, inv.ordGr3M, inv.ordGr3P,
      fun l' d' s' k' hlt => by obtain ⟨hd, hi⟩ := inv.ordMetaWait l' d' s' k' hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' s' d' hnd hlt => by obtain ⟨hd, hi⟩ := inv.ordPushQuiet0 l' s' d' hnd hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' s' d' hnd hlt => by obtain ⟨hd, hi⟩ := inv.ordPushQuiet1 l' s' d' hnd hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      inv.ordRelayWait,
      fun l' rl' sn hlt => by obtain ⟨hd, hi⟩ := inv.ordFwdQuiet0 l' rl' sn hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' rl' sn hlt => by obtain ⟨hd, hi⟩ := inv.ordFwdQuiet1 l' rl' sn hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      inv.ordFwdWait, inv.ordPushFwdWait,
      fun l' d' s' k' hlt => by obtain ⟨hd, hi⟩ := inv.ordPushMetaWait l' d' s' k' hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      inv.sigLockstep,
      fun r' idx => by
        rw [hdmNonRecv _ (by unfold sigCellOf; split_ifs <;> simp [metaSigCell, relaySigCell, fwdSigCell])]
        exact inv.memSig r' idx,
      fun s' d' => by rw [hdmNonRecv _ (by simp [inSplitsCell])]; exact inv.memInSplits s' d',
      fun s' idx => by rw [hdmNonRecv _ (by simp [inputCell])]; exact inv.memInput s' idx,
      fun r' d' h => by rw [hdmNonRecv _ (by simp [perNodeOffCell])]; exact inv.memPerNodeOff r' d' h,
      fun r' d' h => by rw [hdmNonRecv _ (by simp [inOffCell])]; exact inv.memInOff r' d' h,
      fun l' d' s' hd => by
        rw [hdmNonRecv _ (by simp [recvSplitsCell])]
        simp only [g', Function.update_of_ne (by simp : TxTag.split l' s' d' ≠ .fwd l s0 d)] at hd
        exact inv.memRecvSplits l' d' s' hd,
      fun l' d' s' hd => by
        rw [hdmNonRecv _ (by simp [recvOffsetsCell])]
        simp only [g', Function.update_of_ne (by simp : TxTag.offset l' s' d' ≠ .fwd l s0 d)] at hd
        exact inv.memRecvOffsets l' d' s' hd,
      fun d' s' h => by rw [hdmNonRecv _ (by simp [outSplitsCell])]; exact inv.memOutSplits d' s' h,
      fun d' s' h => by rw [hdmNonRecv _ (by simp [outOffCell])]; exact inv.memOutOff d' s' h,
      fun l' s' d' k' hk' hd => by
        rw [hdmNonRecv _ (by simp [Params.relayDataCell, relayCell])]
        simp only [g', Function.update_of_ne (by simp : TxTag.data l' s' d' ≠ .fwd l s0 d)] at hd
        exact inv.memRelayData l' s' d' k' hk' hd,
      fun l' s' d' k' hk' hd => by
        by_cases heq : l' = l ∧ s' = s0 ∧ d' = d
        · rcases heq with ⟨rfl, rfl, rfl⟩; exact hdmAt k' hk'
        · have hneT : TxTag.fwd l' s' d' ≠ .fwd l s0 d := fun h => heq (by cases h; exact ⟨rfl, rfl, rfl⟩)
          rw [hdmOther _ (fun k'' hk'' hcell => by
            have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hk' | succ _ => womega wb
            obtain ⟨rfl, rfl, rfl, _⟩ := p.recvDataCell_inj hfits hH hk' hk'' hcell
            exact heq ⟨rfl, rfl, rfl⟩)]
          simp only [g', Function.update_of_ne hneT] at hd
          exact inv.memRecvData l' s' d' k' hk' hd,
      fun s' d' k' hk' h => by rw [hdmNonRecv _ (by simp [Params.outputDataCell, outputCell])]; exact inv.memOutputData s' d' k' hk' h,
      fun q hq => by
        rw [hdmOther q (fun k hk heq => hq (Or.inr (Or.inr (Or.inr (Or.inl ⟨l, htagK, s0, d, k, hk, Or.inr heq⟩)))))]
        exact inv.memFrame q hq⟩
    · intro r'; by_cases hr' : r' = rl
      · subst hr'; simp only [g', fwdDelivSum]
        rw [show relayOf s0 (nodeOf d) = rl from rfl, Function.update_self, inv.fwdDelivEq rl]
        symm; apply list_sum_map_update (l := l) htagK
        · intro j _ hne
          have hne00 : TxTag.fwd j (rankOf 0 (localRankOf rl)) (rankOf (nodeOf rl) 0) ≠ .fwd l s0 d := fun h => hne (TxTag.fwd.inj h).1
          have hne10 : TxTag.fwd j (rankOf 1 (localRankOf rl)) (rankOf (nodeOf rl) 0) ≠ .fwd l s0 d := fun h => hne (TxTag.fwd.inj h).1
          have hne01 : TxTag.fwd j (rankOf 0 (localRankOf rl)) (rankOf (nodeOf rl) 1) ≠ .fwd l s0 d := fun h => hne (TxTag.fwd.inj h).1
          have hne11 : TxTag.fwd j (rankOf 1 (localRankOf rl)) (rankOf (nodeOf rl) 1) ≠ .fwd l s0 d := fun h => hne (TxTag.fwd.inj h).1
          rw [Function.update_of_ne hne00, Function.update_of_ne hne10, Function.update_of_ne hne01, Function.update_of_ne hne11]
        · have hpair : (s0 = rankOf 0 (localRankOf rl) ∨ s0 = rankOf 1 (localRankOf rl)) ∧
              (d = rankOf (nodeOf rl) 0 ∨ d = rankOf (nodeOf rl) 1) := by
            constructor
            · rcases fin2_cases (nodeOf s0) with h | h
              · left; rw [← h]; simp [rl, relayOf]
              · right; rw [← h]; simp [rl, relayOf]
            · rcases fin2_cases (localRankOf d) with h | h
              · left; rw [← h]; simp [rl, relayOf]
              · right; rw [← h]; simp [rl, relayOf]
          have hneS : rankOf 0 (localRankOf rl) ≠ rankOf 1 (localRankOf rl) := fun h => by have := (rankOf_inj h).1; cases this
          have hneD : rankOf (nodeOf rl) 0 ≠ rankOf (nodeOf rl) 1 := fun h => by have := (rankOf_inj h).2; cases this
          rcases hpair with ⟨hs | hs, hd | hd⟩
          · have hnd := htagNotDeliv; rw [hs, hd] at hnd ⊢
            simp [Function.update, hnd, b2n, hneS, hneD, hneS.symm, hneD.symm]; try womega wb
          · have hnd := htagNotDeliv; rw [hs, hd] at hnd ⊢
            simp [Function.update, hnd, b2n, hneS, hneD, hneS.symm, hneD.symm]; try womega wb
          · have hnd := htagNotDeliv; rw [hs, hd] at hnd ⊢
            simp [Function.update, hnd, b2n, hneS, hneD, hneS.symm, hneD.symm]; try womega wb
          · have hnd := htagNotDeliv; rw [hs, hd] at hnd ⊢
            simp [Function.update, hnd, b2n, hneS, hneD, hneS.symm, hneD.symm]; try womega wb
      · simp only [g']
        rw [Function.update_of_ne (show r' ≠ relayOf s0 (nodeOf d) from hr'), inv.fwdDelivEq r']
        unfold fwdDelivSum; dsimp only
        congr 1; apply List.map_congr_left; intro j _; dsimp only
        have hne : ∀ sn dLr : Fin 2, TxTag.fwd j (rankOf sn (localRankOf r')) (rankOf (nodeOf r') dLr) ≠ .fwd l s0 d := by
          intro sn dLr h; cases h; apply hr'
          simp [rl, relayOf]
        rw [Function.update_of_ne (hne 0 0), Function.update_of_ne (hne 1 0),
          Function.update_of_ne (hne 0 1), Function.update_of_ne (hne 1 1)]

theorem fwdInvAt_run (wb : Bool) (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    {L : Launch Nat} (hL : IsFwdLaunch wb false K .repaired reach p w L)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {f : Config Nat}
    (run : Run L (L.initial init) sched f) :
    ∃ g, FwdInvAt wb K reach p w L init g f := by
  suffices h : ∀ {s t : Config Nat} {cs},
      Run L s cs t →
      (∃ g, FwdInvAt wb K reach p w L init g s) →
      ∃ g', FwdInvAt wb K reach p w L init g' t from
    h run ⟨Ghost.init, fwdInvAt_init wb K reach p w hL hinit⟩
  intro s t cs r
  induction r with
  | nil => exact id
  | @cons s m u c cs stp _ ih =>
    rintro ⟨g, inv⟩
    apply ih
    cases stp with
    | segment atPC hcode _ _ hrun => exact fwdInv_step_segment hL inv atPC hcode hrun rfl
    | fire atPC _ events => exact fwdInv_step_fire hL inv atPC events rfl
    | deliver hout hbound hcnt _ _ _ _ => exact fwdInv_step_deliver hL hfits inv hout hbound hcnt (by rw [hL.cells_eq])

end Core

/-! ### Backward-compatible public `ForwardingModel` aliases (`wb = true`) -/

abbrev TxTag.initStep (tag : TxTag) : Nat := Core.txInitStepAt true tag
abbrev Ghost.tagInit (g : Ghost) (tag : TxTag) : Bool := Core.tagInitAt true g tag
abbrev Ghost.tagInitIdx (g : Ghost) (tag : TxTag) : Nat := Core.tagInitIdxAt true g tag
abbrev Ghost.peBarCount (g : Ghost) : Nat := Core.peBarCountAt true g
abbrev Ghost.intraBarCount (g : Ghost) (n : Fin 2) : Nat := Core.intraBarCountAt true g n
abbrev Ghost.gridBarCount (g : Ghost) (r : Fin 4) : Nat := Core.gridBarCountAt true g r
abbrev sigZeroCnt (em : Nat) (idx : Fin 12) : Nat := Core.sigZeroCntAt true em idx
abbrev fwdBumpCnt (em : Nat) (dLr : Fin 2) : Nat := Core.fwdBumpCntAt true em dLr
abbrev sigWriteCnt (g : Ghost) (r : Fin 4) (idx : Fin 12) : Nat := Core.sigWriteCntAt true g r idx

end VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
