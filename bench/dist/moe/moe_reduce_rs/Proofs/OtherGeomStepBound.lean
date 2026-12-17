import VeriTile.Dist.FiniteRuns
import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomRingStep
import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomRingProofs
import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomA2AStep
import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomA2AProofs

/-!
# D4 (`moe_reduce_rs`) Issue #1938: Exact Parametric Step Bounds for `OtherGeomRing` and `OtherGeomA2A`

Proves exact, attained scheduler-choice bounds (`cs.length ≤ ...` for every run and
`cs.length = ...` for every completed run) for the signed parametric D4 launches
(`OtherGeomRing.ringLaunch` and `OtherGeomA2A.a2aLaunch`) over arbitrary `G : D4Geom`,
`persist : Bool`, `reach : ShmemReach`, `w : CellWrites`, `vals`, and every initial
`DistState` `s₀` satisfying the signed start condition (`ClearedRingFlags G s₀` /
`ClearedA2AFlags G s₀`).

* **Counter-aware exact ghost measure:** Using the existing all-interleavings invariants
  `RingInv` (`ringInv_init`, `ringInv_step`) and `A2AInv` (`a2aInv_init`, `a2aInv_step`), each
  counter group charges the last-arriver extra steps (`2` per `(r, ch)` producer counter, `4`
  per `(r, ch, rid)` ring `rs_counter`, `2` per rank `r` A2A grid barrier) **at most once**
  across the group, rather than per actor. Every `step` drops the ghost remaining-step measure
  by **exact `1`**, and every `Complete` configuration has measure `0`, yielding the
  closed-form upper bounds (`ringGeom_step_bound`, `a2aGeom_step_bound`), exact equality on
  every completed run (`ringGeom_complete_steps`, `a2aGeom_complete_steps`), and symbolic
  attainment + `bound - 1` refutation at every admissible `G : D4Geom`
  (`ringGeom_step_bound_sharp`, `a2aGeom_step_bound_sharp`).
* **Zero A21/A22 trust assumptions:** `#print_trust_assumptions` prints `none` for every
  theorem in this module.
* **Geometry dependence:** Each tile computation (`prodStoreSeg`, `ringComputeSeg`,
  `a2aScatterSeg`, `a2aHostSumSeg`) is one atomic `Segment` per CTA per chunk/round, so the
  exact choice count is closed in `(G.numRanks, G.nChunks, G.numProdPerChunk, G.numRingCtas)`
  for ring and `(G.numRanks, G.nChunks, G.numProdPerChunk, G.numA2ACtas)` for A2A, independent
  of `G.tokensPerRank`, `G.topk`, `G.nPerChunk`, `G.blockM`, and `G.blockN`.
* **Relation to signed two-rank rows:** These bounds sit beside the gate-checked, unsigned
  `#1802` bound (`120`, `RingConsumerComplete.run_length_le`) on the signed two-rank compiled
  launch (rows `272–274`), beside the gate-checked, unsigned `#1802` bound (`104`,
  `A2AConsumerMeasure.run_length_le`) on the signed two-rank compiled launch (rows `275–277`),
  and beside the signed parametric rows (`303–310`); no launch, memory, event, or execution
  correspondence is claimed between the parametric whole-CTA launches and the compiled
  two-rank slices.
-/

namespace VeriTile.Bench.MoeReduceRS

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeReduceRS.OtherGeom
open scoped BigOperators

/-! ## Shared Finset / FireGroup Helpers -/

private theorem singleton_fireGroup_inv {P : Type} {l : Launch P} {a : Agent} {m m' : Machine}
    {e : Emission} {vs : List (Option MemCell)}
    (fg : FireGroup l a m [e] m' vs) :
    ∃ s' p' v, Fire l m e s' p' v ∧
      m' = ⟨s', m.history ++ [.issued a e], p'⟩ ∧ vs = [v] := by
  cases fg with
  | cons _ _ _ f rest =>
    cases rest with
    | nil _ => exact ⟨_, _, _, f, rfl, rfl⟩

private theorem card_filter_update_true {α : Type} [Fintype α] [DecidableEq α]
    (p q : α → Prop) [DecidablePred p] [DecidablePred q] (x : α)
    (hother : ∀ y, y ≠ x → (q y ↔ p y)) (hpx : ¬ p x) (hqx : q x) :
    (Finset.univ.filter q).card = (Finset.univ.filter p).card + 1 := by
  have heq : Finset.univ.filter q = insert x (Finset.univ.filter p) := by
    ext y
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert]
    by_cases hy : y = x
    · subst hy; simp [hqx]
    · simp [hy, hother y hy]
  rw [heq, Finset.card_insert_of_notMem]
  simp [hpx]

private theorem card_filter_congr {α : Type} [Fintype α]
    (p q : α → Prop) [DecidablePred p] [DecidablePred q]
    (h : ∀ y, q y ↔ p y) :
    (Finset.univ.filter q).card = (Finset.univ.filter p).card := by
  congr 1
  ext y
  simp [h y]

private theorem sum_update_drop {α : Type} [Fintype α] [DecidableEq α]
    (f g : α → Nat) (x : α) (d : Nat)
    (hother : ∀ y, y ≠ x → g y = f y) (hx : g x + d = f x) :
    (∑ y : α, g y) + d = ∑ y : α, f y := by
  have h1 := Finset.add_sum_erase Finset.univ g (Finset.mem_univ x)
  have h2 := Finset.add_sum_erase Finset.univ f (Finset.mem_univ x)
  have herase : ∑ y ∈ Finset.univ.erase x, g y = ∑ y ∈ Finset.univ.erase x, f y :=
    Finset.sum_congr rfl fun y hy => hother y (Finset.ne_of_mem_erase hy)
  omega

private theorem sum_update_add {α : Type} [Fintype α] [DecidableEq α]
    (f g : α → Nat) (x : α) (d : Nat)
    (hother : ∀ y, y ≠ x → g y = f y) (hx : g x = f x + d) :
    (∑ y : α, g y) = (∑ y : α, f y) + d := by
  have h1 := Finset.add_sum_erase Finset.univ g (Finset.mem_univ x)
  have h2 := Finset.add_sum_erase Finset.univ f (Finset.mem_univ x)
  have herase : ∑ y ∈ Finset.univ.erase x, g y = ∑ y ∈ Finset.univ.erase x, f y :=
    Finset.sum_congr rfl fun y hy => hother y (Finset.ne_of_mem_erase hy)
  omega

private theorem forall_of_card_filter_eq {α : Type} [Fintype α]
    (p : α → Prop) [DecidablePred p]
    (hcard : (Finset.univ.filter p).card = Fintype.card α) (x : α) : p x := by
  have hsub : Finset.univ.filter p ⊆ Finset.univ := Finset.filter_subset _ _
  have heq : Finset.univ.filter p = Finset.univ :=
    Finset.eq_of_subset_of_card_le hsub (by rw [hcard]; exact le_rfl)
  have hmem : x ∈ Finset.univ.filter p := by rw [heq]; exact Finset.mem_univ x
  exact (Finset.mem_filter.mp hmem).2

private def prodStepRem : Nat → Nat
  | 0 => 3
  | 1 => 2
  | 2 => 3
  | 3 => 2
  | 4 => 1
  | 5 => 1
  | _ => 0

/-! ## Parametric Ring Exact Step Bound (`OtherGeomRing`) -/

namespace OtherGeomRing

open VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom

noncomputable section

private theorem prodCursorAt_rem_eq {G : D4Geom} {persist : Bool}
    {r : Fin G.numRanks} {ch : Fin G.nChunks} {p : Fin G.numProdPerChunk} {k₁ k₂ : Nat}
    (h : prodCursorAt G persist r ch p k₁ = prodCursorAt G persist r ch p k₂) :
    prodStepRem k₁ = prodStepRem k₂ ∧ (2 ≤ k₁ ↔ 2 ≤ k₂) := by
  rcases k₁ with _ | _ | _ | _ | _ | _ | _ <;>
    rcases k₂ with _ | _ | _ | _ | _ | _ | _ <;>
    simp [prodCursorAt, prodStepRem, cntRmwEm, flagSetEm] at h ⊢

private theorem ringCursorAt_ne_none_of_lt {G : D4Geom} {r : Fin G.numRanks}
    {pid : Fin G.numRingCtas} {k : Nat} (hlt : k < G.nChunks * chunkStride G) :
    ringCursorAt G r pid k ≠ none := by
  intro h
  unfold ringCursorAt at h
  simp only [hlt, ↓reduceDIte] at h
  split at h
  · cases h
  · split at h
    · cases h
    · split at h
      · rcases hsub : (k % chunkStride G - 2) % 8 with _ | _ | _ | _ | _ | _ | _ | _ <;>
          simp [hsub] at h
      · rename_i hneg
        have hrem_lt : k % chunkStride G < 2 + 8 * G.numRanks := by
          have := Nat.mod_lt k (chunkStride_pos G); unfold chunkStride at this; exact this
        exact hneg (Nat.div_lt_of_lt_mul (by omega))

private theorem ringCursorAt_inj {G : D4Geom} (r : Fin G.numRanks) (pid : Fin G.numRingCtas)
    {k₁ k₂ : Nat}
    (hbd₁ : k₁ ≤ G.nChunks * chunkStride G + 1) (hbd₂ : k₂ ≤ G.nChunks * chunkStride G + 1)
    (hnw₁ : ∀ ch : Fin G.nChunks, k₁ ≠ ch.val * chunkStride G + 2 ∧ k₁ ≠ ch.val * chunkStride G + 3)
    (hnw₂ : ∀ ch : Fin G.nChunks, k₂ ≠ ch.val * chunkStride G + 2 ∧ k₂ ≠ ch.val * chunkStride G + 3)
    (hcur : ringCursorAt G r pid k₁ = ringCursorAt G r pid k₂) : k₁ = k₂ := by
  cases hc : ringCursorAt G r pid k₂ with
  | none =>
    rw [hc] at hcur
    have h1e : k₁ = G.nChunks * chunkStride G + 1 := by
      by_contra hne
      by_cases he : k₁ = G.nChunks * chunkStride G
      · rw [he, ringCursorAt_done] at hcur; cases hcur
      · exact ringCursorAt_ne_none_of_lt (by omega) hcur
    have h2e : k₂ = G.nChunks * chunkStride G + 1 := by
      by_contra hne
      by_cases he : k₂ = G.nChunks * chunkStride G
      · rw [he, ringCursorAt_done] at hc; cases hc
      · exact ringCursorAt_ne_none_of_lt (by omega) hc
    omega
  | some cur =>
    cases cur with
    | ready pc =>
      rw [hc] at hcur
      rcases ringCursorAt_ready_cases hbd₁ hnw₁ hcur with
        ⟨ch₁, e₁, hpc₁⟩ | ⟨ch₁, rid₁, ⟨_, e₁, hpc₁⟩ | ⟨e₁, hpc₁⟩ | ⟨e₁, hpc₁⟩ | ⟨e₁, hpc₁⟩⟩ | ⟨e₁, hpc₁⟩ <;>
      rcases ringCursorAt_ready_cases hbd₂ hnw₂ hc with
        ⟨ch₂, e₂, hpc₂⟩ | ⟨ch₂, rid₂, ⟨_, e₂, hpc₂⟩ | ⟨e₂, hpc₂⟩ | ⟨e₂, hpc₂⟩ | ⟨e₂, hpc₂⟩⟩ | ⟨e₂, hpc₂⟩ <;>
      (rw [hpc₁] at hpc₂; cases hpc₂; try omega)
    | waiting e es cont =>
      rw [hc] at hcur
      rcases ringCursorAt_waiting_cases hbd₁ hnw₁ hcur with
        ⟨ch₁, e₁, he₁, _, hc₁⟩ | ⟨ch₁, rid₁, ⟨_, e₁, he₁, _, hc₁⟩ | ⟨e₁, he₁, _, hc₁⟩ | ⟨e₁, he₁, _, hc₁⟩ | ⟨e₁, he₁, _, hc₁⟩⟩ <;>
      rcases ringCursorAt_waiting_cases hbd₂ hnw₂ hc with
        ⟨ch₂, e₂, he₂, _, hc₂⟩ | ⟨ch₂, rid₂, ⟨_, e₂, he₂, _, hc₂⟩ | ⟨e₂, he₂, _, hc₂⟩ | ⟨e₂, he₂, _, hc₂⟩ | ⟨e₂, he₂, _, hc₂⟩⟩
      all_goals
        try (have heq := he₁.symm.trans he₂; simp [waitFlagEm, waitSigEm, rsCntRmwEm, fenceEm, sigSetEm] at heq)
      · have hev := congrArg Emission.event (he₁.symm.trans he₂)
        simp only [waitFlagEm, Event.wait.injEq, Counter.word.injEq] at hev
        obtain ⟨_, rfl⟩ := G.flagAddr_inj hev.1; omega
      · have hev := congrArg Emission.event (he₁.symm.trans he₂)
        simp only [waitSigEm, Event.wait.injEq, Counter.word.injEq] at hev
        obtain ⟨_, rfl, hseg⟩ := G.symmSigAddr_inj hev.1
        have := G.ringSegment_inj_right hseg; subst this; omega
      · have hev := congrArg Emission.event (he₁.symm.trans he₂)
        simp only [rsCntRmwEm, Event.bump.injEq, Bump.mk.injEq, Counter.word.injEq] at hev
        obtain ⟨_, rfl, hseg⟩ := G.rsCntAddr_inj hev.1
        have := G.ringSegment_inj_right hseg; subst this; omega
      · have := congrFun (hc₁.symm.trans hc₂) []
        cases this; omega
      · have hev := congrArg Emission.event (he₁.symm.trans he₂)
        simp only [sigSetEm, Event.bump.injEq, Bump.mk.injEq, Counter.word.injEq] at hev
        obtain ⟨_, rfl, hseg⟩ := G.symmSigAddr_inj hev.1
        have := G.ringSegment_inj_right hseg; subst this; omega

/-- Exact per-group remaining scheduler choices for producers on `(r, ch)`: each producer's
base remaining steps plus `2` before all `G.numProdPerChunk` producers have bumped the counter
(accounting for the unique last arriver's `prodSetFlag` + `flagSetEm` extra 2 steps). -/
private def prodGroupRem (G : D4Geom)
    (ps : Fin G.numRanks → Fin G.nChunks → Fin G.numProdPerChunk → Nat)
    (r : Fin G.numRanks) (ch : Fin G.nChunks) : Nat :=
  (∑ p : Fin G.numProdPerChunk, prodStepRem (ps r ch p)) +
    if (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p).card <
        G.numProdPerChunk then 2 else 0

/-- Exact per-CTA remaining scheduler choices for a ring consumer CTA at linear stage `k`,
excluding the per-`(r, ch, rid)` 4-step bonus for the unique last arriver on `rs_counter`. -/
private def ringStageRem (G : D4Geom) (k : Nat) : Nat :=
  if k < G.nChunks * chunkStride G then
    let ch := k / chunkStride G
    let rem := k % chunkStride G
    let afterChunk := (G.nChunks - 1 - ch) * (4 * G.numRanks) + 1
    if rem = 0 then 4 * G.numRanks + afterChunk
    else if rem = 1 then 4 * G.numRanks - 1 + afterChunk
    else
      let rid := (rem - 2) / 8
      let sub := (rem - 2) % 8
      let afterRound := (G.numRanks - 1 - rid) * 4 + afterChunk
      match sub with
      | 0 => 4 + afterRound
      | 1 => 3 + afterRound
      | 2 => 2 + afterRound
      | 3 => 1 + afterRound
      | 4 => 4 + afterRound
      | 5 => 3 + afterRound
      | 6 => 2 + afterRound
      | _ => 1 + afterRound
  else if k = G.nChunks * chunkStride G then 1
  else 0

private theorem mul_add_div_eq {a b B : Nat} (hb : b < B) : (a * B + b) / B = a := by
  have hB : 0 < B := Nat.lt_of_le_of_lt (Nat.zero_le _) hb
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ hB, Nat.div_eq_of_lt hb, Nat.zero_add]

private theorem mul_add_mod_eq {a b B : Nat} (hb : b < B) : (a * B + b) % B = b := by
  rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hb]

private theorem ringNoWait0_of_rem {G : D4Geom} (ch : Fin G.nChunks) (rem : Nat)
    (hrem : rem < chunkStride G) (hne2 : rem ≠ 2) (hne3 : rem ≠ 3) (ch' : Fin G.nChunks) :
    ch.val * chunkStride G + rem ≠ ch'.val * chunkStride G + 2 ∧
    ch.val * chunkStride G + rem ≠ ch'.val * chunkStride G + 3 := by
  have h2 : 2 < chunkStride G := by unfold chunkStride; have := G.hRanks; omega
  have h3 : 3 < chunkStride G := by unfold chunkStride; have := G.hRanks; omega
  constructor
  · intro heq
    have hm := congrArg (· % chunkStride G) heq; dsimp only at hm
    rw [mul_add_mod_eq hrem, mul_add_mod_eq h2] at hm; omega
  · intro heq
    have hm := congrArg (· % chunkStride G) heq; dsimp only at hm
    rw [mul_add_mod_eq hrem, mul_add_mod_eq h3] at hm; omega

private theorem ringNoWait0_round {G : D4Geom} (ch : Fin G.nChunks) (rid : Fin G.numRanks)
    (sub : Nat) (hsub : sub < 8) (hnot0 : 0 < rid.val ∨ 2 ≤ sub) (ch' : Fin G.nChunks) :
    ch.val * chunkStride G + 2 + rid.val * 8 + sub ≠ ch'.val * chunkStride G + 2 ∧
    ch.val * chunkStride G + 2 + rid.val * 8 + sub ≠ ch'.val * chunkStride G + 3 := by
  have ha : ch.val * chunkStride G + 2 + rid.val * 8 + sub =
      ch.val * chunkStride G + (2 + rid.val * 8 + sub) := by omega
  rw [ha]
  apply ringNoWait0_of_rem ch (2 + rid.val * 8 + sub)
  · unfold chunkStride; have := rid.isLt; omega
  · omega
  · omega

private theorem ringNoWait0_next {G : D4Geom} (ch : Fin G.nChunks) (rid : Fin G.numRanks)
    (ch' : Fin G.nChunks) :
    ringRmwThresh G ch rid + 4 ≠ ch'.val * chunkStride G + 2 ∧
    ringRmwThresh G ch rid + 4 ≠ ch'.val * chunkStride G + 3 := by
  unfold ringRmwThresh
  by_cases hrid : rid.val + 1 < G.numRanks
  · have ha : ch.val * chunkStride G + 2 + rid.val * 8 + 4 + 4 =
        ch.val * chunkStride G + (2 + (rid.val + 1) * 8) := by omega
    rw [ha]
    exact ringNoWait0_of_rem ch (2 + (rid.val + 1) * 8) (by unfold chunkStride; omega)
      (by omega) (by omega) ch'
  · have hridLast : rid.val + 1 = G.numRanks := by have := rid.isLt; omega
    have ha : ch.val * chunkStride G + 2 + rid.val * 8 + 4 + 4 =
        (ch.val + 1) * chunkStride G := by
      unfold chunkStride; rw [Nat.add_mul, Nat.one_mul]; omega
    rw [ha]
    have h2 : 2 < chunkStride G := by unfold chunkStride; have := G.hRanks; omega
    have h3 : 3 < chunkStride G := by unfold chunkStride; have := G.hRanks; omega
    constructor
    · intro heq
      have hm := congrArg (· % chunkStride G) heq; dsimp only at hm
      rw [Nat.mul_mod_left, mul_add_mod_eq h2] at hm; omega
    · intro heq
      have hm := congrArg (· % chunkStride G) heq; dsimp only at hm
      rw [Nat.mul_mod_left, mul_add_mod_eq h3] at hm; omega

private theorem ringStageRem_waitFlag (G : D4Geom) (ch : Fin G.nChunks) :
    ringStageRem G (ch.val * chunkStride G) =
      4 * G.numRanks + ((G.nChunks - 1 - ch.val) * (4 * G.numRanks) + 1) := by
  have hlt : ch.val * chunkStride G < G.nChunks * chunkStride G :=
    Nat.mul_lt_mul_of_pos_right ch.isLt (chunkStride_pos G)
  have hq : ch.val * chunkStride G / chunkStride G = ch.val :=
    Nat.mul_div_cancel ch.val (chunkStride_pos G)
  have hr : ch.val * chunkStride G % chunkStride G = 0 :=
    Nat.mul_mod_left ch.val (chunkStride G)
  simp [ringStageRem, hlt, hq, hr]

private theorem ringStageRem_waitFlagW (G : D4Geom) (ch : Fin G.nChunks) :
    ringStageRem G (ch.val * chunkStride G + 1) =
      4 * G.numRanks - 1 + ((G.nChunks - 1 - ch.val) * (4 * G.numRanks) + 1) := by
  have h1 : 1 < chunkStride G := by unfold chunkStride; have := G.hRanks; omega
  have hlt : ch.val * chunkStride G + 1 < G.nChunks * chunkStride G := by
    have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G :=
      Nat.mul_le_mul_right _ ch.isLt
    rw [Nat.add_mul, Nat.one_mul] at hle; omega
  have hq : (ch.val * chunkStride G + 1) / chunkStride G = ch.val := mul_add_div_eq h1
  have hr : (ch.val * chunkStride G + 1) % chunkStride G = 1 := mul_add_mod_eq h1
  simp [ringStageRem, hlt, hq, hr]

private theorem ringStageRem_round (G : D4Geom) (ch : Fin G.nChunks) (rid : Fin G.numRanks)
    (sub : Nat) (hsub : sub < 8) :
    ringStageRem G (ch.val * chunkStride G + 2 + rid.val * 8 + sub) =
      (match sub with
        | 0 => 4 | 1 => 3 | 2 => 2 | 3 => 1 | 4 => 4 | 5 => 3 | 6 => 2 | _ => 1) +
        ((G.numRanks - 1 - rid.val) * 4 + ((G.nChunks - 1 - ch.val) * (4 * G.numRanks) + 1)) := by
  have hrem_lt : 2 + rid.val * 8 + sub < chunkStride G := by
    unfold chunkStride; have := rid.isLt; omega
  have heq_arg : ch.val * chunkStride G + 2 + rid.val * 8 + sub =
      ch.val * chunkStride G + (2 + rid.val * 8 + sub) := by omega
  have hlt : ch.val * chunkStride G + 2 + rid.val * 8 + sub < G.nChunks * chunkStride G := by
    have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G :=
      Nat.mul_le_mul_right _ ch.isLt
    rw [Nat.add_mul, Nat.one_mul] at hle; omega
  have hq : (ch.val * chunkStride G + 2 + rid.val * 8 + sub) / chunkStride G = ch.val := by
    rw [heq_arg]; exact mul_add_div_eq hrem_lt
  have hr : (ch.val * chunkStride G + 2 + rid.val * 8 + sub) % chunkStride G = 2 + rid.val * 8 + sub := by
    rw [heq_arg]; exact mul_add_mod_eq hrem_lt
  have hdiv8 : (2 + rid.val * 8 + sub - 2) / 8 = rid.val := by
    have : 2 + rid.val * 8 + sub - 2 = rid.val * 8 + sub := by omega
    rw [this]; exact mul_add_div_eq hsub
  have hmod8 : (2 + rid.val * 8 + sub - 2) % 8 = sub := by
    have : 2 + rid.val * 8 + sub - 2 = rid.val * 8 + sub := by omega
    rw [this]; exact mul_add_mod_eq hsub
  have hne0 : 2 + rid.val * 8 + sub ≠ 0 := by omega
  have hne1 : 2 + rid.val * 8 + sub ≠ 1 := by omega
  simp only [ringStageRem, hlt, ↓reduceIte, hq, hr, hne0, hne1, hdiv8, hmod8]
  rcases sub with _ | _ | _ | _ | _ | _ | _ | _ <;> rfl

private theorem ringStageRem_done (G : D4Geom) :
    ringStageRem G (G.nChunks * chunkStride G) = 1 := by
  simp [ringStageRem]

private theorem ringStageRem_none (G : D4Geom) :
    ringStageRem G (G.nChunks * chunkStride G + 1) = 0 := by
  simp [ringStageRem]

private theorem ringStageRem_next (G : D4Geom) (ch : Fin G.nChunks) (rid : Fin G.numRanks) :
    ringStageRem G (ringRmwThresh G ch rid + 4) =
      (G.numRanks - 1 - rid.val) * 4 + ((G.nChunks - 1 - ch.val) * (4 * G.numRanks) + 1) := by
  by_cases hrid : rid.val + 1 < G.numRanks
  · have hidx : ringRmwThresh G ch rid + 4 =
        ch.val * chunkStride G + 2 + (rid.val + 1) * 8 + 0 := by unfold ringRmwThresh; omega
    rw [hidx, ringStageRem_round G ch ⟨rid.val + 1, hrid⟩ 0 (by omega)]
    dsimp only
    have hsub : G.numRanks - 1 - rid.val = (G.numRanks - 1 - (rid.val + 1)) + 1 := by omega
    rw [hsub, Nat.add_mul, Nat.one_mul]; omega
  · have hridLast : rid.val + 1 = G.numRanks := by have := rid.isLt; omega
    have hrid0 : G.numRanks - 1 - rid.val = 0 := by omega
    have hidx : ringRmwThresh G ch rid + 4 = (ch.val + 1) * chunkStride G := by
      unfold ringRmwThresh chunkStride; rw [Nat.add_mul, Nat.one_mul]; omega
    rw [hidx, hrid0, Nat.zero_mul, Nat.zero_add]
    by_cases hch : ch.val + 1 < G.nChunks
    · rw [ringStageRem_waitFlag G ⟨ch.val + 1, hch⟩]
      dsimp only
      have hsub : G.nChunks - 1 - ch.val = (G.nChunks - 1 - (ch.val + 1)) + 1 := by omega
      rw [hsub, Nat.add_mul, Nat.one_mul]; omega
    · have hchLast : ch.val + 1 = G.nChunks := by have := ch.isLt; omega
      have hch0 : G.nChunks - 1 - ch.val = 0 := by omega
      rw [hchLast, hch0, ringStageRem_done]; simp

/-- Per-`(r, ch, rid)` 4-step bonus for the unique last ring CTA arriving at `rsCntRmwEm`. -/
private def ringBonus (G : D4Geom)
    (rs : Fin G.numRanks → Fin G.numRingCtas → Nat)
    (r : Fin G.numRanks) (ch : Fin G.nChunks) (rid : Fin G.numRanks) : Nat :=
  if (Finset.univ.filter fun pid : Fin G.numRingCtas =>
        ringRmwThresh G ch rid ≤ rs r pid).card < G.numRingCtas then 4 else 0

/-- Total exact remaining scheduler choices for `ringLaunch` at stage maps `(ps, rs)`. -/
private def ringExactRem (G : D4Geom)
    (ps : Fin G.numRanks → Fin G.nChunks → Fin G.numProdPerChunk → Nat)
    (rs : Fin G.numRanks → Fin G.numRingCtas → Nat) : Nat :=
  (∑ r : Fin G.numRanks, ∑ ch : Fin G.nChunks, prodGroupRem G ps r ch) +
  (∑ r : Fin G.numRanks, ∑ pid : Fin G.numRingCtas, ringStageRem G (rs r pid)) +
  (∑ r : Fin G.numRanks, ∑ ch : Fin G.nChunks, ∑ rid : Fin G.numRanks, ringBonus G rs r ch rid)

private theorem ringRmwThresh_sep (G : D4Geom) (ch ch' : Fin G.nChunks) (rid rid' : Fin G.numRanks)
    (hne : (ch', rid') ≠ (ch, rid)) :
    ringRmwThresh G ch' rid' + 8 ≤ ringRmwThresh G ch rid ∨
    ringRmwThresh G ch rid + 8 ≤ ringRmwThresh G ch' rid' := by
  unfold ringRmwThresh chunkStride
  have h1 := rid.isLt; have h2 := rid'.isLt
  by_cases hch : ch'.val = ch.val
  · have hrid : rid'.val ≠ rid.val := fun hr => hne (by ext <;> assumption)
    rw [hch]; omega
  · by_cases hlt : ch'.val < ch.val
    · left
      have hmul : (ch'.val + 1) * (2 + 8 * G.numRanks) ≤ ch.val * (2 + 8 * G.numRanks) :=
        Nat.mul_le_mul_right _ hlt
      rw [Nat.add_mul, Nat.one_mul] at hmul; omega
    · right
      have hgt : ch.val < ch'.val := by omega
      have hmul : (ch.val + 1) * (2 + 8 * G.numRanks) ≤ ch'.val * (2 + 8 * G.numRanks) :=
        Nat.mul_le_mul_right _ hgt
      rw [Nat.add_mul, Nat.one_mul] at hmul; omega

private theorem ringExactRem_step {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ}
    {s₀ : DistState} {c₁ c₂ : Config (RingPC G)} {choice : Choice}
    {ps₁ ps₂ : Fin G.numRanks → Fin G.nChunks → Fin G.numProdPerChunk → Nat}
    {rs₁ rs₂ : Fin G.numRanks → Fin G.numRingCtas → Nat}
    (inv₁ : RingInvAt G persist vals s₀ c₁ ps₁ rs₁)
    (inv₂ : RingInvAt G persist vals s₀ c₂ ps₂ rs₂)
    (stp : step (ringLaunch G persist reach w vals) c₁ choice c₂) :
    ringExactRem G ps₂ rs₂ + 1 = ringExactRem G ps₁ rs₁ := by
  have hprod_same (hneq : ∀ r ch p, c₂.pc (prodAgent G r ch p) = c₁.pc (prodAgent G r ch p)) :
      (∑ r : Fin G.numRanks, ∑ ch : Fin G.nChunks, prodGroupRem G ps₂ r ch) =
      (∑ r : Fin G.numRanks, ∑ ch : Fin G.nChunks, prodGroupRem G ps₁ r ch) := by
    refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun ch _ => ?_
    unfold prodGroupRem
    have hall (p : Fin G.numProdPerChunk) :=
      prodCursorAt_rem_eq ((inv₂.prodPC r ch p).symm.trans ((hneq r ch p).trans (inv₁.prodPC r ch p)))
    rw [Finset.sum_congr rfl fun p _ => (hall p).1,
        card_filter_congr (fun p => 2 ≤ ps₁ r ch p) (fun p => 2 ≤ ps₂ r ch p) (fun p => (hall p).2)]
  have hring_same (hneq : ∀ r pid, c₂.pc (ringAgent G r pid) = c₁.pc (ringAgent G r pid)) :
      (∑ r : Fin G.numRanks, ∑ pid : Fin G.numRingCtas, ringStageRem G (rs₂ r pid)) =
        (∑ r : Fin G.numRanks, ∑ pid : Fin G.numRingCtas, ringStageRem G (rs₁ r pid)) ∧
      (∑ r : Fin G.numRanks, ∑ ch : Fin G.nChunks, ∑ rid : Fin G.numRanks, ringBonus G rs₂ r ch rid) =
        (∑ r : Fin G.numRanks, ∑ ch : Fin G.nChunks, ∑ rid : Fin G.numRanks, ringBonus G rs₁ r ch rid) := by
    have hrs : ∀ r pid, rs₂ r pid = rs₁ r pid := fun r pid =>
      ringCursorAt_inj r pid (inv₂.rsBound r pid) (inv₁.rsBound r pid)
        (inv₂.ringNoWait0 r pid) (inv₁.ringNoWait0 r pid)
        ((inv₂.ringPC r pid).symm.trans ((hneq r pid).trans (inv₁.ringPC r pid)))
    constructor
    · refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun pid _ => by rw [hrs r pid]
    · refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun ch _ =>
        Finset.sum_congr rfl fun rid _ => by unfold ringBonus; simp_rw [hrs]
  have hprod_update (r₀ : Fin G.numRanks) (ch₀ : Fin G.nChunks) (p₀ : Fin G.numProdPerChunk)
      (hother : ∀ r ch p, (r, ch, p) ≠ (r₀, ch₀, p₀) →
        c₂.pc (prodAgent G r ch p) = c₁.pc (prodAgent G r ch p))
      (hdrop : prodGroupRem G ps₂ r₀ ch₀ + 1 = prodGroupRem G ps₁ r₀ ch₀) :
      (∑ r : Fin G.numRanks, ∑ ch : Fin G.nChunks, prodGroupRem G ps₂ r ch) + 1 =
      (∑ r : Fin G.numRanks, ∑ ch : Fin G.nChunks, prodGroupRem G ps₁ r ch) := by
    have hgroup_other : ∀ r ch, (r, ch) ≠ (r₀, ch₀) →
        prodGroupRem G ps₂ r ch = prodGroupRem G ps₁ r ch := by
      intro r ch hne
      unfold prodGroupRem
      have hall (p : Fin G.numProdPerChunk) :=
        prodCursorAt_rem_eq ((inv₂.prodPC r ch p).symm.trans
          ((hother r ch p (by intro h; apply hne; cases h; rfl)).trans (inv₁.prodPC r ch p)))
      rw [Finset.sum_congr rfl fun p _ => (hall p).1,
          card_filter_congr (fun p => 2 ≤ ps₁ r ch p) (fun p => 2 ≤ ps₂ r ch p) (fun p => (hall p).2)]
    have hch_sum : (∑ ch : Fin G.nChunks, prodGroupRem G ps₂ r₀ ch) + 1 =
        ∑ ch : Fin G.nChunks, prodGroupRem G ps₁ r₀ ch :=
      sum_update_drop (fun ch => prodGroupRem G ps₁ r₀ ch) (fun ch => prodGroupRem G ps₂ r₀ ch) ch₀ 1
        (fun ch hne => hgroup_other r₀ ch (by intro he; cases he; exact hne rfl)) hdrop
    exact sum_update_drop
      (fun r => ∑ ch : Fin G.nChunks, prodGroupRem G ps₁ r ch)
      (fun r => ∑ ch : Fin G.nChunks, prodGroupRem G ps₂ r ch) r₀ 1
      (fun r hne => Finset.sum_congr rfl fun ch _ => hgroup_other r ch (by intro he; cases he; exact hne rfl))
      hch_sum
  have hring_update_simple (r₀ : Fin G.numRanks) (pid₀ : Fin G.numRingCtas)
      (hother : ∀ r pid, (r, pid) ≠ (r₀, pid₀) →
        c₂.pc (ringAgent G r pid) = c₁.pc (ringAgent G r pid))
      (hrem : ringStageRem G (rs₂ r₀ pid₀) + 1 = ringStageRem G (rs₁ r₀ pid₀))
      (hbon : ∀ ch rid, (ringRmwThresh G ch rid ≤ rs₂ r₀ pid₀ ↔ ringRmwThresh G ch rid ≤ rs₁ r₀ pid₀)) :
      ((∑ r : Fin G.numRanks, ∑ pid : Fin G.numRingCtas, ringStageRem G (rs₂ r pid)) +
        ∑ r : Fin G.numRanks, ∑ ch : Fin G.nChunks, ∑ rid : Fin G.numRanks, ringBonus G rs₂ r ch rid) + 1 =
      ((∑ r : Fin G.numRanks, ∑ pid : Fin G.numRingCtas, ringStageRem G (rs₁ r pid)) +
        ∑ r : Fin G.numRanks, ∑ ch : Fin G.nChunks, ∑ rid : Fin G.numRanks, ringBonus G rs₁ r ch rid) := by
    have hrs_other : ∀ r pid, (r, pid) ≠ (r₀, pid₀) → rs₂ r pid = rs₁ r pid := fun r pid hne =>
      ringCursorAt_inj r pid (inv₂.rsBound r pid) (inv₁.rsBound r pid)
        (inv₂.ringNoWait0 r pid) (inv₁.ringNoWait0 r pid)
        ((inv₂.ringPC r pid).symm.trans ((hother r pid hne).trans (inv₁.ringPC r pid)))
    have hpid_sum : (∑ pid : Fin G.numRingCtas, ringStageRem G (rs₂ r₀ pid)) + 1 =
        ∑ pid : Fin G.numRingCtas, ringStageRem G (rs₁ r₀ pid) :=
      sum_update_drop (fun pid => ringStageRem G (rs₁ r₀ pid)) (fun pid => ringStageRem G (rs₂ r₀ pid)) pid₀ 1
        (fun pid hne => by dsimp only; rw [hrs_other r₀ pid (by intro he; cases he; exact hne rfl)]) hrem
    have hstage_eq : (∑ r : Fin G.numRanks, ∑ pid : Fin G.numRingCtas, ringStageRem G (rs₂ r pid)) + 1 =
        ∑ r : Fin G.numRanks, ∑ pid : Fin G.numRingCtas, ringStageRem G (rs₁ r pid) :=
      sum_update_drop
        (fun r => ∑ pid : Fin G.numRingCtas, ringStageRem G (rs₁ r pid))
        (fun r => ∑ pid : Fin G.numRingCtas, ringStageRem G (rs₂ r pid)) r₀ 1
        (fun r hne => Finset.sum_congr rfl fun pid _ => by
          rw [hrs_other r pid (by intro he; cases he; exact hne rfl)]) hpid_sum
    have hbon_eq : (∑ r : Fin G.numRanks, ∑ ch : Fin G.nChunks, ∑ rid : Fin G.numRanks, ringBonus G rs₂ r ch rid) =
        ∑ r : Fin G.numRanks, ∑ ch : Fin G.nChunks, ∑ rid : Fin G.numRanks, ringBonus G rs₁ r ch rid := by
      refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun ch _ =>
        Finset.sum_congr rfl fun rid _ => ?_
      unfold ringBonus
      have hc := card_filter_congr
        (fun pid : Fin G.numRingCtas => ringRmwThresh G ch rid ≤ rs₁ r pid)
        (fun pid : Fin G.numRingCtas => ringRmwThresh G ch rid ≤ rs₂ r pid)
        (fun pid => by
          dsimp only
          by_cases h : (r, pid) = (r₀, pid₀)
          · cases h; exact hbon ch rid
          · rw [hrs_other r pid h])
      rw [hc]
    omega
  cases stp with
  | @deliver pre post o _ _ pend =>
    have : o ∈ pre ++ o :: post := by simp
    rw [← pend, inv₁.noPending] at this; cases this
  | @segment a pc seg mem atPC =>
    cases hw : ringWho? G a with
    | none => rw [inv₁.otherNone a hw] at atPC; cases atPC
    | some who =>
      have ha := eq_of_ringWho? hw; subst ha
      cases who with
      | prod r₀ ch₀ p₀ =>
        dsimp only [RingWho.agent] at *
        have hring := hring_same fun r pid => by
          simp only [Function.update_of_ne (Ne.symm (prodAgent_ne_ringAgent r₀ ch₀ p₀ r pid))]
        have hprod_other : ∀ r ch p, (r, ch, p) ≠ (r₀, ch₀, p₀) →
            (Function.update c₁.pc (prodAgent G r₀ ch₀ p₀)
              (((ringLaunch G persist reach w vals).program (prodAgent G r₀ ch₀ p₀)).next pc c₁.mem).cursor)
              (prodAgent G r ch p) = c₁.pc (prodAgent G r ch p) := by
          intro r ch p hne
          apply Function.update_of_ne
          intro heq; apply hne
          obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj heq; rfl
        have hpc₁ := (inv₁.prodPC r₀ ch₀ p₀).symm.trans atPC
        have hpc₂ : prodCursorAt G persist r₀ ch₀ p₀ (ps₂ r₀ ch₀ p₀) =
            ((prodProg G persist vals r₀ ch₀ p₀).next pc c₁.mem).cursor := by
          have h := inv₂.prodPC r₀ ch₀ p₀
          simp only [Function.update_self, ringLaunch_prog_prod] at h
          exact h.symm
        have hgroup_drop : prodGroupRem G ps₂ r₀ ch₀ + 1 = prodGroupRem G ps₁ r₀ ch₀ := by
          unfold prodGroupRem
          have hother_p : ∀ p, p ≠ p₀ →
              prodStepRem (ps₂ r₀ ch₀ p) = prodStepRem (ps₁ r₀ ch₀ p) ∧
              (2 ≤ ps₂ r₀ ch₀ p ↔ 2 ≤ ps₁ r₀ ch₀ p) := fun p hne =>
            prodCursorAt_rem_eq ((inv₂.prodPC r₀ ch₀ p).symm.trans
              ((hprod_other r₀ ch₀ p (by intro h; cases h; exact hne rfl)).trans (inv₁.prodPC r₀ ch₀ p)))
          have hpair : prodStepRem (ps₂ r₀ ch₀ p₀) + 1 = prodStepRem (ps₁ r₀ ch₀ p₀) ∧
              (2 ≤ ps₂ r₀ ch₀ p₀ ↔ 2 ≤ ps₁ r₀ ch₀ p₀) := by
            rcases hk : ps₁ r₀ ch₀ p₀ with _ | _ | _ | _ | _ | _ | _
            · rw [hk] at hpc₁; simp [prodCursorAt] at hpc₁; subst hpc₁
              have he := prodCursorAt_rem_eq (hpc₂.trans (show ((prodProg G persist vals r₀ ch₀ p₀).next .prodStore c₁.mem).cursor =
                prodCursorAt G persist r₀ ch₀ p₀ 1 by rfl))
              simp [prodStepRem] at he ⊢; omega
            · rw [hk] at hpc₁; simp [prodCursorAt] at hpc₁
            · rw [hk] at hpc₁; simp [prodCursorAt] at hpc₁; subst hpc₁
              have he := prodCursorAt_rem_eq (hpc₂.trans (show ((prodProg G persist vals r₀ ch₀ p₀).next .prodSetFlag c₁.mem).cursor =
                prodCursorAt G persist r₀ ch₀ p₀ 3 by rfl))
              simp [prodStepRem] at he ⊢; omega
            · rw [hk] at hpc₁; simp [prodCursorAt] at hpc₁
            · rw [hk] at hpc₁; simp [prodCursorAt] at hpc₁; subst hpc₁
              have he := prodCursorAt_rem_eq (hpc₂.trans (show ((prodProg G persist vals r₀ ch₀ p₀).next .prodResetCnt c₁.mem).cursor =
                prodCursorAt G persist r₀ ch₀ p₀ 7 by rfl))
              simp [prodStepRem] at he ⊢; omega
            · rw [hk] at hpc₁; simp [prodCursorAt] at hpc₁; subst hpc₁
              have he := prodCursorAt_rem_eq (hpc₂.trans (show ((prodProg G persist vals r₀ ch₀ p₀).next .prodDone c₁.mem).cursor =
                prodCursorAt G persist r₀ ch₀ p₀ 6 by rfl))
              simp [prodStepRem] at he ⊢; omega
            · rw [hk] at hpc₁; simp [prodCursorAt] at hpc₁
          have hsum : (∑ p : Fin G.numProdPerChunk, prodStepRem (ps₂ r₀ ch₀ p)) + 1 =
              ∑ p : Fin G.numProdPerChunk, prodStepRem (ps₁ r₀ ch₀ p) :=
            sum_update_drop
              (fun p => prodStepRem (ps₁ r₀ ch₀ p)) (fun p => prodStepRem (ps₂ r₀ ch₀ p)) p₀ 1
              (fun p hne => (hother_p p hne).1) hpair.1
          have hcard := card_filter_congr
            (fun p => 2 ≤ ps₁ r₀ ch₀ p) (fun p => 2 ≤ ps₂ r₀ ch₀ p)
            (fun p => by
              by_cases hp : p = p₀
              · subst hp; exact hpair.2
              · exact (hother_p p hp).2)
          rw [hcard]; omega
        have hpd := hprod_update r₀ ch₀ p₀ hprod_other hgroup_drop
        unfold ringExactRem; omega
      | ring r₀ pid₀ =>
        dsimp only [RingWho.agent] at *
        have hprod := hprod_same fun r ch p => by
          simp only [Function.update_of_ne (prodAgent_ne_ringAgent r ch p r₀ pid₀)]
        have hring_other : ∀ r pid, (r, pid) ≠ (r₀, pid₀) →
            (Function.update c₁.pc (ringAgent G r₀ pid₀)
              (((ringLaunch G persist reach w vals).program (ringAgent G r₀ pid₀)).next pc c₁.mem).cursor)
              (ringAgent G r pid) = c₁.pc (ringAgent G r pid) := by
          intro r pid hne
          apply Function.update_of_ne
          intro heq; apply hne
          obtain ⟨rfl, rfl⟩ := ringAgent_inj heq; rfl
        have hpc₁ := (inv₁.ringPC r₀ pid₀).symm.trans atPC
        have hpc₂ : ringCursorAt G r₀ pid₀ (rs₂ r₀ pid₀) =
            ((ringProg G r₀ pid₀).next pc c₁.mem).cursor := by
          have h := inv₂.ringPC r₀ pid₀
          simp only [Function.update_self, ringLaunch_prog_ring] at h
          exact h.symm
        have hrs_step : ringStageRem G (rs₂ r₀ pid₀) + 1 = ringStageRem G (rs₁ r₀ pid₀) ∧
            ∀ ch rid, (ringRmwThresh G ch rid ≤ rs₂ r₀ pid₀ ↔ ringRmwThresh G ch rid ≤ rs₁ r₀ pid₀) := by
          rcases ringCursorAt_ready_cases (inv₁.rsBound r₀ pid₀) (inv₁.ringNoWait0 r₀ pid₀) hpc₁ with
            ⟨ch, hk₁, rfl⟩ |
            ⟨ch, rid, ⟨hpos, hk₁, rfl⟩ | ⟨hk₁, rfl⟩ | ⟨hk₁, rfl⟩ | ⟨hk₁, rfl⟩⟩ |
            ⟨hk₁, rfl⟩
          · have hk₂ : rs₂ r₀ pid₀ = ch.val * chunkStride G + 1 := by
              refine ringCursorAt_inj r₀ pid₀ (inv₂.rsBound r₀ pid₀) ?_ (inv₂.ringNoWait0 r₀ pid₀)
                (ringNoWait0_of_rem ch 1 (by unfold chunkStride; have := G.hRanks; omega) (by omega) (by omega))
                (hpc₂.trans (ringCursorAt_waitFlagW G r₀ pid₀ ch).symm)
              have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G :=
                Nat.mul_le_mul_right _ ch.isLt
              have hcs : 2 ≤ chunkStride G := by unfold chunkStride; have := G.hRanks; omega
              rw [Nat.add_mul, Nat.one_mul] at hle; omega
            rw [hk₁, hk₂, ringStageRem_waitFlag, ringStageRem_waitFlagW]
            have hR := G.hRanks
            refine ⟨by omega, fun ch' rid' => ?_⟩
            unfold ringRmwThresh
            by_cases hlt : ch'.val < ch.val
            · have hle : (ch'.val + 1) * chunkStride G ≤ ch.val * chunkStride G :=
                Nat.mul_le_mul_right _ hlt
              have hrem : 2 + rid'.val * 8 + 4 < chunkStride G := by
                unfold chunkStride; have := rid'.isLt; omega
              rw [Nat.add_mul, Nat.one_mul] at hle; omega
            · have hge : ch.val * chunkStride G ≤ ch'.val * chunkStride G :=
                Nat.mul_le_mul_right _ (by omega)
              omega
          · have hk₂ : rs₂ r₀ pid₀ = ch.val * chunkStride G + 2 + rid.val * 8 + 1 := by
              refine ringCursorAt_inj r₀ pid₀ (inv₂.rsBound r₀ pid₀) ?_ (inv₂.ringNoWait0 r₀ pid₀)
                (ringNoWait0_round ch rid 1 (by omega) (Or.inl hpos))
                (hpc₂.trans (ringCursorAt_round G r₀ pid₀ ch rid 1 (by omega)).symm)
              have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G :=
                Nat.mul_le_mul_right _ ch.isLt
              have hrem : 2 + rid.val * 8 + 1 < chunkStride G := by
                unfold chunkStride; have := rid.isLt; omega
              rw [Nat.add_mul, Nat.one_mul] at hle; omega
            rw [hk₁, hk₂, ringStageRem_round G ch rid 0 (by omega), ringStageRem_round G ch rid 1 (by omega)]
            dsimp only
            refine ⟨by omega, fun ch' rid' => ?_⟩
            by_cases he : (ch', rid') = (ch, rid)
            · cases he; unfold ringRmwThresh; omega
            · rcases ringRmwThresh_sep G ch ch' rid rid' he with h | h <;>
                (unfold ringRmwThresh at h ⊢; omega)
          · have hk₂ : rs₂ r₀ pid₀ = ch.val * chunkStride G + 2 + rid.val * 8 + 3 := by
              refine ringCursorAt_inj r₀ pid₀ (inv₂.rsBound r₀ pid₀) ?_ (inv₂.ringNoWait0 r₀ pid₀)
                (ringNoWait0_round ch rid 3 (by omega) (Or.inr (by omega)))
                (hpc₂.trans (ringCursorAt_round G r₀ pid₀ ch rid 3 (by omega)).symm)
              have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G :=
                Nat.mul_le_mul_right _ ch.isLt
              have hrem : 2 + rid.val * 8 + 3 < chunkStride G := by
                unfold chunkStride; have := rid.isLt; omega
              rw [Nat.add_mul, Nat.one_mul] at hle; omega
            rw [hk₁, hk₂, ringStageRem_round G ch rid 2 (by omega), ringStageRem_round G ch rid 3 (by omega)]
            dsimp only
            refine ⟨by omega, fun ch' rid' => ?_⟩
            by_cases he : (ch', rid') = (ch, rid)
            · cases he; unfold ringRmwThresh; omega
            · rcases ringRmwThresh_sep G ch ch' rid rid' he with h | h <;>
                (unfold ringRmwThresh at h ⊢; omega)
          · have hk₂ : rs₂ r₀ pid₀ = ch.val * chunkStride G + 2 + rid.val * 8 + 5 := by
              refine ringCursorAt_inj r₀ pid₀ (inv₂.rsBound r₀ pid₀) ?_ (inv₂.ringNoWait0 r₀ pid₀)
                (ringNoWait0_round ch rid 5 (by omega) (Or.inr (by omega)))
                (hpc₂.trans (ringCursorAt_round G r₀ pid₀ ch rid 5 (by omega)).symm)
              have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G :=
                Nat.mul_le_mul_right _ ch.isLt
              have hrem : 2 + rid.val * 8 + 5 < chunkStride G := by
                unfold chunkStride; have := rid.isLt; omega
              rw [Nat.add_mul, Nat.one_mul] at hle; omega
            rw [hk₁, hk₂, ringStageRem_round G ch rid 4 (by omega), ringStageRem_round G ch rid 5 (by omega)]
            dsimp only
            refine ⟨by omega, fun ch' rid' => ?_⟩
            by_cases he : (ch', rid') = (ch, rid)
            · cases he; unfold ringRmwThresh; omega
            · rcases ringRmwThresh_sep G ch ch' rid rid' he with h | h <;>
                (unfold ringRmwThresh at h ⊢; omega)
          · have hk₂ : rs₂ r₀ pid₀ = ch.val * chunkStride G + 2 + rid.val * 8 + 7 := by
              refine ringCursorAt_inj r₀ pid₀ (inv₂.rsBound r₀ pid₀) ?_ (inv₂.ringNoWait0 r₀ pid₀)
                (ringNoWait0_round ch rid 7 (by omega) (Or.inr (by omega)))
                (hpc₂.trans (ringCursorAt_round G r₀ pid₀ ch rid 7 (by omega)).symm)
              have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G :=
                Nat.mul_le_mul_right _ ch.isLt
              have hrem : 2 + rid.val * 8 + 7 < chunkStride G := by
                unfold chunkStride; have := rid.isLt; omega
              rw [Nat.add_mul, Nat.one_mul] at hle; omega
            rw [hk₁, hk₂, ringStageRem_round G ch rid 6 (by omega), ringStageRem_round G ch rid 7 (by omega)]
            dsimp only
            refine ⟨by omega, fun ch' rid' => ?_⟩
            by_cases he : (ch', rid') = (ch, rid)
            · cases he; unfold ringRmwThresh; omega
            · rcases ringRmwThresh_sep G ch ch' rid rid' he with h | h <;>
                (unfold ringRmwThresh at h ⊢; omega)
          · have hk₂ : rs₂ r₀ pid₀ = G.nChunks * chunkStride G + 1 := by
              refine ringCursorAt_inj r₀ pid₀ (inv₂.rsBound r₀ pid₀) le_rfl (inv₂.ringNoWait0 r₀ pid₀) ?_
                (hpc₂.trans (ringCursorAt_none G r₀ pid₀).symm)
              intro ch'
              have hle : (ch'.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G :=
                Nat.mul_le_mul_right _ ch'.isLt
              have hcs : 4 < chunkStride G := by unfold chunkStride; have := G.hRanks; omega
              rw [Nat.add_mul, Nat.one_mul] at hle; omega
            rw [hk₁, hk₂, ringStageRem_done, ringStageRem_none]
            refine ⟨by omega, fun ch' rid' => ?_⟩
            have hle : (ch'.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G :=
              Nat.mul_le_mul_right _ ch'.isLt
            have hrem : 2 + rid'.val * 8 + 4 < chunkStride G := by
              unfold chunkStride; have := rid'.isLt; omega
            rw [Nat.add_mul, Nat.one_mul] at hle
            unfold ringRmwThresh; omega
        have hrd := hring_update_simple r₀ pid₀ hring_other hrs_step.1 hrs_step.2
        unfold ringExactRem; omega
  | @fire a e es k final vs atPC _ events =>
    cases hw : ringWho? G a with
    | none => rw [inv₁.otherNone a hw] at atPC; cases atPC
    | some who =>
      have ha := eq_of_ringWho? hw; subst ha
      cases who with
      | prod r₀ ch₀ p₀ =>
        dsimp only [RingWho.agent] at *
        have hring := hring_same fun r pid => by
          simp only [Function.update_of_ne (Ne.symm (prodAgent_ne_ringAgent r₀ ch₀ p₀ r pid))]
        have hprod_other : ∀ r ch p, (r, ch, p) ≠ (r₀, ch₀, p₀) →
            (Function.update c₁.pc (prodAgent G r₀ ch₀ p₀) (some (.ready (k vs))))
              (prodAgent G r ch p) = c₁.pc (prodAgent G r ch p) := by
          intro r ch p hne
          apply Function.update_of_ne
          intro heq; apply hne
          obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj heq; rfl
        have hpc₁ := (inv₁.prodPC r₀ ch₀ p₀).symm.trans atPC
        have hpc₂ : prodCursorAt G persist r₀ ch₀ p₀ (ps₂ r₀ ch₀ p₀) = some (.ready (k vs)) := by
          have h := inv₂.prodPC r₀ ch₀ p₀
          simp only [Function.update_self] at h
          exact h.symm
        have hother_p : ∀ p, p ≠ p₀ →
            prodStepRem (ps₂ r₀ ch₀ p) = prodStepRem (ps₁ r₀ ch₀ p) ∧
            (2 ≤ ps₂ r₀ ch₀ p ↔ 2 ≤ ps₁ r₀ ch₀ p) := fun p hne =>
          prodCursorAt_rem_eq ((inv₂.prodPC r₀ ch₀ p).symm.trans
            ((hprod_other r₀ ch₀ p (by intro h; cases h; exact hne rfl)).trans (inv₁.prodPC r₀ ch₀ p)))
        have hgroup_drop : prodGroupRem G ps₂ r₀ ch₀ + 1 = prodGroupRem G ps₁ r₀ ch₀ := by
          unfold prodGroupRem
          rcases hk : ps₁ r₀ ch₀ p₀ with _ | _ | _ | _ | _ | _ | _
          · rw [hk] at hpc₁; simp [prodCursorAt] at hpc₁
          · rw [hk] at hpc₁; simp only [prodCursorAt, Option.some.injEq, Cursor.waiting.injEq] at hpc₁
            obtain ⟨rfl, rfl, rfl⟩ := hpc₁
            obtain ⟨_, _, vret, fstep, _, hvs⟩ := singleton_fireGroup_inv events
            cases fstep with
            | bump _ _ old hread =>
              rcases inv₁.prodState r₀ ch₀ with ⟨hdone, _, hmc, _, _, _⟩ | ⟨hdone, _⟩
              swap
              · have hall := forall_of_card_filter_eq (fun p : Fin G.numProdPerChunk => 2 ≤ ps₁ r₀ ch₀ p)
                  (by simpa using hdone) p₀
                omega
              have hold : old = (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps₁ r₀ ch₀ p).card := by
                have hr := hread rfl
                simp [Machine.count?, hmc] at hr
                exact hr.symm
              rw [hvs] at hpc₂
              simp only [prodCntCont, hold, MemCell.of] at hpc₂
              by_cases hlast :
                  ((Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps₁ r₀ ch₀ p).card + 1 ==
                    G.numProdPerChunk) = true
              · simp only [hlast, ↓reduceIte] at hpc₂
                have hlast_eq : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps₁ r₀ ch₀ p).card + 1 =
                    G.numProdPerChunk := beq_iff_eq.mp hlast
                have he := prodCursorAt_rem_eq (hpc₂.trans (show some (.ready .prodSetFlag) =
                  prodCursorAt G persist r₀ ch₀ p₀ 2 by rfl))
                simp [prodStepRem] at he
                have hcard := card_filter_update_true
                  (fun p => 2 ≤ ps₁ r₀ ch₀ p) (fun p => 2 ≤ ps₂ r₀ ch₀ p) p₀
                  (fun p hne => (hother_p p hne).2) (by omega) he.2
                have hsum : (∑ p : Fin G.numProdPerChunk, prodStepRem (ps₂ r₀ ch₀ p)) =
                    (∑ p : Fin G.numProdPerChunk, prodStepRem (ps₁ r₀ ch₀ p)) + 1 :=
                  sum_update_add
                    (fun p => prodStepRem (ps₁ r₀ ch₀ p)) (fun p => prodStepRem (ps₂ r₀ ch₀ p)) p₀ 1
                    (fun p hne => (hother_p p hne).1) (by simp only [hk, prodStepRem, he.1])
                have hlt₂ : ¬ (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps₂ r₀ ch₀ p).card <
                    G.numProdPerChunk := by omega
                simp only [hdone, hlt₂, ↓reduceIte]
                omega
              · simp only [hlast, Bool.false_eq_true, ↓reduceIte] at hpc₂
                have hne_last : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps₁ r₀ ch₀ p).card + 1 ≠
                    G.numProdPerChunk := fun h => hlast (beq_iff_eq.mpr h)
                have he := prodCursorAt_rem_eq (hpc₂.trans (show some (.ready .prodDone) =
                  prodCursorAt G persist r₀ ch₀ p₀ 5 by rfl))
                simp [prodStepRem] at he
                have hcard := card_filter_update_true
                  (fun p => 2 ≤ ps₁ r₀ ch₀ p) (fun p => 2 ≤ ps₂ r₀ ch₀ p) p₀
                  (fun p hne => (hother_p p hne).2) (by omega) he.2
                have hsum : (∑ p : Fin G.numProdPerChunk, prodStepRem (ps₂ r₀ ch₀ p)) + 1 =
                    ∑ p : Fin G.numProdPerChunk, prodStepRem (ps₁ r₀ ch₀ p) :=
                  sum_update_drop
                    (fun p => prodStepRem (ps₁ r₀ ch₀ p)) (fun p => prodStepRem (ps₂ r₀ ch₀ p)) p₀ 1
                    (fun p hne => (hother_p p hne).1) (by simp only [hk, prodStepRem, he.1])
                have hlt₂ : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps₂ r₀ ch₀ p).card <
                    G.numProdPerChunk := by omega
                simp only [hdone, hlt₂, ↓reduceIte]
                omega
          · rw [hk] at hpc₁; simp [prodCursorAt] at hpc₁
          · rw [hk] at hpc₁; simp only [prodCursorAt, Option.some.injEq, Cursor.waiting.injEq] at hpc₁
            obtain ⟨rfl, rfl, rfl⟩ := hpc₁
            have he := prodCursorAt_rem_eq (hpc₂.trans (show some (.ready .prodResetCnt) =
              prodCursorAt G persist r₀ ch₀ p₀ 4 by rfl))
            simp [prodStepRem] at he
            have hcard := card_filter_congr
              (fun p => 2 ≤ ps₁ r₀ ch₀ p) (fun p => 2 ≤ ps₂ r₀ ch₀ p)
              (fun p => by
                by_cases hp : p = p₀
                · subst hp; simp [hk, he.2]
                · exact (hother_p p hp).2)
            have hsum : (∑ p : Fin G.numProdPerChunk, prodStepRem (ps₂ r₀ ch₀ p)) + 1 =
                ∑ p : Fin G.numProdPerChunk, prodStepRem (ps₁ r₀ ch₀ p) :=
              sum_update_drop
                (fun p => prodStepRem (ps₁ r₀ ch₀ p)) (fun p => prodStepRem (ps₂ r₀ ch₀ p)) p₀ 1
                (fun p hne => (hother_p p hne).1) (by simp only [hk, prodStepRem, he.1])
            rw [hcard]; omega
          · rw [hk] at hpc₁; simp [prodCursorAt] at hpc₁
          · rw [hk] at hpc₁; simp [prodCursorAt] at hpc₁
          · rw [hk] at hpc₁; simp [prodCursorAt] at hpc₁
        have hpd := hprod_update r₀ ch₀ p₀ hprod_other hgroup_drop
        unfold ringExactRem; omega
      | ring r₀ pid₀ =>
        dsimp only [RingWho.agent] at *
        have hprod := hprod_same fun r ch p => by
          simp only [Function.update_of_ne (prodAgent_ne_ringAgent r ch p r₀ pid₀)]
        have hring_other : ∀ r pid, (r, pid) ≠ (r₀, pid₀) →
            (Function.update c₁.pc (ringAgent G r₀ pid₀) (some (.ready (k vs))))
              (ringAgent G r pid) = c₁.pc (ringAgent G r pid) := by
          intro r pid hne
          apply Function.update_of_ne
          intro heq; apply hne
          obtain ⟨rfl, rfl⟩ := ringAgent_inj heq; rfl
        have hpc₁ := (inv₁.ringPC r₀ pid₀).symm.trans atPC
        have hpc₂ : ringCursorAt G r₀ pid₀ (rs₂ r₀ pid₀) = some (.ready (k vs)) := by
          have h := inv₂.ringPC r₀ pid₀
          simp only [Function.update_self] at h
          exact h.symm
        rcases ringCursorAt_waiting_cases (inv₁.rsBound r₀ pid₀) (inv₁.ringNoWait0 r₀ pid₀) hpc₁ with
          ⟨ch, hk₁, rfl, rfl, rfl⟩ |
          ⟨ch, rid, ⟨hpos, hk₁, rfl, rfl, rfl⟩ | ⟨hk₁, rfl, rfl, rfl⟩ |
            ⟨hk₁, rfl, rfl, rfl⟩ | ⟨hk₁, rfl, rfl, rfl⟩⟩
        · -- waitFlagEm ch → ringCompute ch 0
          have hk₂ : rs₂ r₀ pid₀ = ch.val * chunkStride G + 2 + (⟨0, G.numRanks_pos⟩ : Fin G.numRanks).val * 8 + 2 := by
            refine ringCursorAt_inj r₀ pid₀ (inv₂.rsBound r₀ pid₀) ?_ (inv₂.ringNoWait0 r₀ pid₀)
              (ringNoWait0_round ch ⟨0, G.numRanks_pos⟩ 2 (by omega) (Or.inr (by omega)))
              (hpc₂.trans (ringCursorAt_round G r₀ pid₀ ch ⟨0, G.numRanks_pos⟩ 2 (by omega)).symm)
            have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G :=
              Nat.mul_le_mul_right _ ch.isLt
            have hrem : 4 < chunkStride G := by unfold chunkStride; have := G.hRanks; omega
            rw [Nat.add_mul, Nat.one_mul] at hle; simp; omega
          have hrem : ringStageRem G (rs₂ r₀ pid₀) + 1 = ringStageRem G (rs₁ r₀ pid₀) := by
            rw [hk₁, hk₂, ringStageRem_waitFlagW, ringStageRem_round G ch ⟨0, G.numRanks_pos⟩ 2 (by omega)]
            dsimp only
            have hR := G.hRanks
            simp only [Nat.sub_zero]
            have hmul : 4 * G.numRanks = 4 + (G.numRanks - 1) * 4 := by
              have : G.numRanks = (G.numRanks - 1) + 1 := by omega
              conv_lhs => rw [this, Nat.mul_add, Nat.mul_one, Nat.mul_comm]
              omega
            omega
          have hbon : ∀ ch' rid', (ringRmwThresh G ch' rid' ≤ rs₂ r₀ pid₀ ↔ ringRmwThresh G ch' rid' ≤ rs₁ r₀ pid₀) := by
            intro ch' rid'
            rw [hk₁, hk₂]; simp only [Nat.zero_mul, Nat.add_zero]
            unfold ringRmwThresh
            by_cases hlt : ch'.val < ch.val
            · have hle : (ch'.val + 1) * chunkStride G ≤ ch.val * chunkStride G :=
                Nat.mul_le_mul_right _ hlt
              have hrem : 2 + rid'.val * 8 + 4 < chunkStride G := by
                unfold chunkStride; have := rid'.isLt; omega
              rw [Nat.add_mul, Nat.one_mul] at hle; omega
            · have hge : ch.val * chunkStride G ≤ ch'.val * chunkStride G :=
                Nat.mul_le_mul_right _ (by omega)
              omega
          have hrd := hring_update_simple r₀ pid₀ hring_other hrem hbon
          unfold ringExactRem; omega
        · -- waitSigEm ch rid → ringCompute ch rid
          have hk₂ : rs₂ r₀ pid₀ = ch.val * chunkStride G + 2 + rid.val * 8 + 2 := by
            refine ringCursorAt_inj r₀ pid₀ (inv₂.rsBound r₀ pid₀) ?_ (inv₂.ringNoWait0 r₀ pid₀)
              (ringNoWait0_round ch rid 2 (by omega) (Or.inr (by omega)))
              (hpc₂.trans (ringCursorAt_round G r₀ pid₀ ch rid 2 (by omega)).symm)
            have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G :=
              Nat.mul_le_mul_right _ ch.isLt
            have hrem : 2 + rid.val * 8 + 2 < chunkStride G := by
              unfold chunkStride; have := rid.isLt; omega
            rw [Nat.add_mul, Nat.one_mul] at hle; omega
          have hrem : ringStageRem G (rs₂ r₀ pid₀) + 1 = ringStageRem G (rs₁ r₀ pid₀) := by
            rw [hk₁, hk₂, ringStageRem_round G ch rid 1 (by omega), ringStageRem_round G ch rid 2 (by omega)]
            dsimp only; omega
          have hbon : ∀ ch' rid', (ringRmwThresh G ch' rid' ≤ rs₂ r₀ pid₀ ↔ ringRmwThresh G ch' rid' ≤ rs₁ r₀ pid₀) := by
            intro ch' rid'; rw [hk₁, hk₂]
            by_cases he : (ch', rid') = (ch, rid)
            · cases he; unfold ringRmwThresh; omega
            · rcases ringRmwThresh_sep G ch ch' rid rid' he with h | h <;>
                (unfold ringRmwThresh at h ⊢; omega)
          have hrd := hring_update_simple r₀ pid₀ hring_other hrem hbon
          unfold ringExactRem; omega
        · -- rsCntRmwEm ch rid: last vs non-last
          obtain ⟨_, _, vret, fstep, _, hvs⟩ := singleton_fireGroup_inv events
          cases fstep with
          | bump _ _ old hread =>
            rcases inv₁.ringState r₀ ch rid with ⟨hdone, _, hmc, _, _⟩ | ⟨hdone, _⟩
            swap
            · have hall := forall_of_card_filter_eq
                (fun pid : Fin G.numRingCtas => ringRmwThresh G ch rid ≤ rs₁ r₀ pid)
                (by simpa using hdone) pid₀
              unfold ringRmwThresh at hall; omega
            have hold : old = (Finset.univ.filter fun pid : Fin G.numRingCtas =>
                ringRmwThresh G ch rid ≤ rs₁ r₀ pid).card := by
              have hr := hread rfl
              simp [Machine.count?, hmc] at hr
              exact hr.symm
            rw [hvs] at hpc₂
            simp only [rsCntCont, hold, MemCell.of] at hpc₂
            have hrs_other : ∀ r pid, (r, pid) ≠ (r₀, pid₀) → rs₂ r pid = rs₁ r pid := fun r pid hne =>
              ringCursorAt_inj r pid (inv₂.rsBound r pid) (inv₁.rsBound r pid)
                (inv₂.ringNoWait0 r pid) (inv₁.ringNoWait0 r pid)
                ((inv₂.ringPC r pid).symm.trans ((hring_other r pid hne).trans (inv₁.ringPC r pid)))
            by_cases hlast :
                ((Finset.univ.filter fun pid : Fin G.numRingCtas =>
                    ringRmwThresh G ch rid ≤ rs₁ r₀ pid).card + 1 == G.numRingCtas) = true
            · simp only [hlast, ↓reduceIte] at hpc₂
              have hlast_eq : (Finset.univ.filter fun pid : Fin G.numRingCtas =>
                  ringRmwThresh G ch rid ≤ rs₁ r₀ pid).card + 1 = G.numRingCtas := beq_iff_eq.mp hlast
              have hk₂ : rs₂ r₀ pid₀ = ch.val * chunkStride G + 2 + rid.val * 8 + 4 := by
                refine ringCursorAt_inj r₀ pid₀ (inv₂.rsBound r₀ pid₀) ?_ (inv₂.ringNoWait0 r₀ pid₀)
                  (ringNoWait0_round ch rid 4 (by omega) (Or.inr (by omega)))
                  (hpc₂.trans (ringCursorAt_round G r₀ pid₀ ch rid 4 (by omega)).symm)
                have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G :=
                  Nat.mul_le_mul_right _ ch.isLt
                have hrem : 2 + rid.val * 8 + 4 < chunkStride G := by
                  unfold chunkStride; have := rid.isLt; omega
                rw [Nat.add_mul, Nat.one_mul] at hle; omega
              have hrem : ringStageRem G (rs₂ r₀ pid₀) = ringStageRem G (rs₁ r₀ pid₀) + 3 := by
                rw [hk₁, hk₂, ringStageRem_round G ch rid 3 (by omega), ringStageRem_round G ch rid 4 (by omega)]
                dsimp only; omega
              have hstage_eq :
                  (∑ r : Fin G.numRanks, ∑ pid : Fin G.numRingCtas, ringStageRem G (rs₂ r pid)) =
                  (∑ r : Fin G.numRanks, ∑ pid : Fin G.numRingCtas, ringStageRem G (rs₁ r pid)) + 3 := by
                have hpid := sum_update_add
                  (fun pid => ringStageRem G (rs₁ r₀ pid)) (fun pid => ringStageRem G (rs₂ r₀ pid)) pid₀ 3
                  (fun pid hne => by dsimp only; rw [hrs_other r₀ pid (by intro he; cases he; exact hne rfl)])
                  hrem
                exact sum_update_add
                  (fun r => ∑ pid : Fin G.numRingCtas, ringStageRem G (rs₁ r pid))
                  (fun r => ∑ pid : Fin G.numRingCtas, ringStageRem G (rs₂ r pid)) r₀ 3
                  (fun r hne => Finset.sum_congr rfl fun pid _ => by
                    rw [hrs_other r pid (by intro he; cases he; exact hne rfl)]) hpid
              have hbon_drop : ringBonus G rs₂ r₀ ch rid + 4 = ringBonus G rs₁ r₀ ch rid := by
                unfold ringBonus
                have hcard := card_filter_update_true
                  (fun pid => ringRmwThresh G ch rid ≤ rs₁ r₀ pid)
                  (fun pid => ringRmwThresh G ch rid ≤ rs₂ r₀ pid) pid₀
                  (fun pid hne => by dsimp only; rw [hrs_other r₀ pid (by intro he; cases he; exact hne rfl)])
                  (by dsimp only; rw [hk₁]; unfold ringRmwThresh; omega)
                  (by dsimp only; rw [hk₂]; unfold ringRmwThresh; omega)
                have hlt₂ : ¬ (Finset.univ.filter fun pid : Fin G.numRingCtas =>
                    ringRmwThresh G ch rid ≤ rs₂ r₀ pid).card < G.numRingCtas := by omega
                simp [hdone, hlt₂]
              have hbon_other : ∀ r ch' rid', (r, ch', rid') ≠ (r₀, ch, rid) →
                  ringBonus G rs₂ r ch' rid' = ringBonus G rs₁ r ch' rid' := by
                intro r ch' rid' hne
                unfold ringBonus
                have hcard := card_filter_congr
                  (fun pid => ringRmwThresh G ch' rid' ≤ rs₁ r pid)
                  (fun pid => ringRmwThresh G ch' rid' ≤ rs₂ r pid)
                  (fun pid => by
                    dsimp only
                    by_cases hp : (r, pid) = (r₀, pid₀)
                    · cases hp
                      have hne' : (ch', rid') ≠ (ch, rid) := fun h => hne (by cases h; rfl)
                      rw [hk₁, hk₂]
                      rcases ringRmwThresh_sep G ch ch' rid rid' hne' with h | h <;>
                        (unfold ringRmwThresh at h ⊢; omega)
                    · rw [hrs_other r pid hp])
                rw [hcard]
              have hbon_sum :
                  (∑ r : Fin G.numRanks, ∑ ch' : Fin G.nChunks, ∑ rid' : Fin G.numRanks, ringBonus G rs₂ r ch' rid') + 4 =
                  (∑ r : Fin G.numRanks, ∑ ch' : Fin G.nChunks, ∑ rid' : Fin G.numRanks, ringBonus G rs₁ r ch' rid') := by
                have hrid_s := sum_update_drop
                  (fun rid' => ringBonus G rs₁ r₀ ch rid') (fun rid' => ringBonus G rs₂ r₀ ch rid') rid 4
                  (fun rid' hne => hbon_other r₀ ch rid' (by intro h; cases h; exact hne rfl)) hbon_drop
                have hch_s := sum_update_drop
                  (fun ch' => ∑ rid' : Fin G.numRanks, ringBonus G rs₁ r₀ ch' rid')
                  (fun ch' => ∑ rid' : Fin G.numRanks, ringBonus G rs₂ r₀ ch' rid') ch 4
                  (fun ch' hne => Finset.sum_congr rfl fun rid' _ =>
                    hbon_other r₀ ch' rid' (by intro h; cases h; exact hne rfl)) hrid_s
                exact sum_update_drop
                  (fun r => ∑ ch' : Fin G.nChunks, ∑ rid' : Fin G.numRanks, ringBonus G rs₁ r ch' rid')
                  (fun r => ∑ ch' : Fin G.nChunks, ∑ rid' : Fin G.numRanks, ringBonus G rs₂ r ch' rid') r₀ 4
                  (fun r hne => Finset.sum_congr rfl fun ch' _ => Finset.sum_congr rfl fun rid' _ =>
                    hbon_other r ch' rid' (by intro h; cases h; exact hne rfl)) hch_s
              unfold ringExactRem; omega
            · simp only [hlast, Bool.false_eq_true, ↓reduceIte] at hpc₂
              have hne_last : (Finset.univ.filter fun pid : Fin G.numRingCtas =>
                  ringRmwThresh G ch rid ≤ rs₁ r₀ pid).card + 1 ≠ G.numRingCtas :=
                fun h => hlast (beq_iff_eq.mpr h)
              have hk₂ : rs₂ r₀ pid₀ = ringRmwThresh G ch rid + 4 := by
                refine ringCursorAt_inj r₀ pid₀ (inv₂.rsBound r₀ pid₀) ?_ (inv₂.ringNoWait0 r₀ pid₀)
                  (ringNoWait0_next ch rid)
                  (hpc₂.trans (ringCursorAt_next G r₀ pid₀ ch rid).symm)
                have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G :=
                  Nat.mul_le_mul_right _ ch.isLt
                have hrid_le : rid.val + 1 ≤ G.numRanks := rid.isLt
                unfold ringRmwThresh chunkStride at *
                rw [Nat.add_mul, Nat.one_mul] at hle; omega
              have hrem : ringStageRem G (rs₂ r₀ pid₀) + 1 = ringStageRem G (rs₁ r₀ pid₀) := by
                rw [hk₁, hk₂, ringStageRem_round G ch rid 3 (by omega), ringStageRem_next G ch rid]
                dsimp only; omega
              have hstage_eq :
                  (∑ r : Fin G.numRanks, ∑ pid : Fin G.numRingCtas, ringStageRem G (rs₂ r pid)) + 1 =
                  (∑ r : Fin G.numRanks, ∑ pid : Fin G.numRingCtas, ringStageRem G (rs₁ r pid)) := by
                have hpid := sum_update_drop
                  (fun pid => ringStageRem G (rs₁ r₀ pid)) (fun pid => ringStageRem G (rs₂ r₀ pid)) pid₀ 1
                  (fun pid hne => by dsimp only; rw [hrs_other r₀ pid (by intro he; cases he; exact hne rfl)])
                  hrem
                exact sum_update_drop
                  (fun r => ∑ pid : Fin G.numRingCtas, ringStageRem G (rs₁ r pid))
                  (fun r => ∑ pid : Fin G.numRingCtas, ringStageRem G (rs₂ r pid)) r₀ 1
                  (fun r hne => Finset.sum_congr rfl fun pid _ => by
                    rw [hrs_other r pid (by intro he; cases he; exact hne rfl)]) hpid
              have hbon_eq :
                  (∑ r : Fin G.numRanks, ∑ ch' : Fin G.nChunks, ∑ rid' : Fin G.numRanks, ringBonus G rs₂ r ch' rid') =
                  (∑ r : Fin G.numRanks, ∑ ch' : Fin G.nChunks, ∑ rid' : Fin G.numRanks, ringBonus G rs₁ r ch' rid') := by
                refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun ch' _ =>
                  Finset.sum_congr rfl fun rid' _ => ?_
                unfold ringBonus
                by_cases he : (r, ch', rid') = (r₀, ch, rid)
                · cases he
                  have hcard := card_filter_update_true
                    (fun pid => ringRmwThresh G ch rid ≤ rs₁ r₀ pid)
                    (fun pid => ringRmwThresh G ch rid ≤ rs₂ r₀ pid) pid₀
                    (fun pid hne => by dsimp only; rw [hrs_other r₀ pid (by intro he; cases he; exact hne rfl)])
                    (by dsimp only; rw [hk₁]; unfold ringRmwThresh; omega)
                    (by dsimp only; rw [hk₂]; omega)
                  have hlt₂ : (Finset.univ.filter fun pid : Fin G.numRingCtas =>
                      ringRmwThresh G ch rid ≤ rs₂ r₀ pid).card < G.numRingCtas := by omega
                  simp [hdone, hlt₂]
                · have hcard := card_filter_congr
                    (fun pid => ringRmwThresh G ch' rid' ≤ rs₁ r pid)
                    (fun pid => ringRmwThresh G ch' rid' ≤ rs₂ r pid)
                    (fun pid => by
                      dsimp only
                      by_cases hp : (r, pid) = (r₀, pid₀)
                      · cases hp
                        have hne' : (ch', rid') ≠ (ch, rid) := fun h => he (by cases h; rfl)
                        rw [hk₁, hk₂]
                        rcases ringRmwThresh_sep G ch ch' rid rid' hne' with h | h <;>
                          (unfold ringRmwThresh at h ⊢; omega)
                      · rw [hrs_other r pid hp])
                  rw [hcard]
              unfold ringExactRem; omega
        · -- fenceEm ch rid → ringSignal ch rid
          have hk₂ : rs₂ r₀ pid₀ = ch.val * chunkStride G + 2 + rid.val * 8 + 6 := by
            refine ringCursorAt_inj r₀ pid₀ (inv₂.rsBound r₀ pid₀) ?_ (inv₂.ringNoWait0 r₀ pid₀)
              (ringNoWait0_round ch rid 6 (by omega) (Or.inr (by omega)))
              (hpc₂.trans (ringCursorAt_round G r₀ pid₀ ch rid 6 (by omega)).symm)
            have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G :=
              Nat.mul_le_mul_right _ ch.isLt
            have hrem : 2 + rid.val * 8 + 6 < chunkStride G := by
              unfold chunkStride; have := rid.isLt; omega
            rw [Nat.add_mul, Nat.one_mul] at hle; omega
          have hrem : ringStageRem G (rs₂ r₀ pid₀) + 1 = ringStageRem G (rs₁ r₀ pid₀) := by
            rw [hk₁, hk₂, ringStageRem_round G ch rid 5 (by omega), ringStageRem_round G ch rid 6 (by omega)]
            dsimp only; omega
          have hbon : ∀ ch' rid', (ringRmwThresh G ch' rid' ≤ rs₂ r₀ pid₀ ↔ ringRmwThresh G ch' rid' ≤ rs₁ r₀ pid₀) := by
            intro ch' rid'; rw [hk₁, hk₂]
            by_cases he : (ch', rid') = (ch, rid)
            · cases he; unfold ringRmwThresh; omega
            · rcases ringRmwThresh_sep G ch ch' rid rid' he with h | h <;>
                (unfold ringRmwThresh at h ⊢; omega)
          have hrd := hring_update_simple r₀ pid₀ hring_other hrem hbon
          unfold ringExactRem; omega
        · -- sigSetEm ch rid → ringNextPC ch rid
          have hk₂ : rs₂ r₀ pid₀ = ringRmwThresh G ch rid + 4 := by
            refine ringCursorAt_inj r₀ pid₀ (inv₂.rsBound r₀ pid₀) ?_ (inv₂.ringNoWait0 r₀ pid₀)
              (ringNoWait0_next ch rid)
              (hpc₂.trans (ringCursorAt_next G r₀ pid₀ ch rid).symm)
            have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G :=
              Nat.mul_le_mul_right _ ch.isLt
            have hrid_le : rid.val + 1 ≤ G.numRanks := rid.isLt
            unfold ringRmwThresh chunkStride at *
            rw [Nat.add_mul, Nat.one_mul] at hle; omega
          have hrem : ringStageRem G (rs₂ r₀ pid₀) + 1 = ringStageRem G (rs₁ r₀ pid₀) := by
            rw [hk₁, hk₂, ringStageRem_round G ch rid 7 (by omega), ringStageRem_next G ch rid]
            dsimp only; omega
          have hbon : ∀ ch' rid', (ringRmwThresh G ch' rid' ≤ rs₂ r₀ pid₀ ↔ ringRmwThresh G ch' rid' ≤ rs₁ r₀ pid₀) := by
            intro ch' rid'; rw [hk₁, hk₂]
            by_cases he : (ch', rid') = (ch, rid)
            · cases he; unfold ringRmwThresh; omega
            · rcases ringRmwThresh_sep G ch ch' rid rid' he with h | h <;>
                (unfold ringRmwThresh at h ⊢; omega)
          have hrd := hring_update_simple r₀ pid₀ hring_other hrem hbon
          unfold ringExactRem; omega

private theorem ringExactRem_init (G : D4Geom) :
    ringExactRem G (fun _ _ _ => 0) (fun _ _ => 0) =
      G.numRanks * (G.nChunks * (3 * G.numProdPerChunk + 2) +
        G.numRingCtas * (4 * G.nChunks * G.numRanks + 1) + 4 * G.nChunks * G.numRanks) := by
  unfold ringExactRem
  have hprod :
      (∑ r : Fin G.numRanks, ∑ ch : Fin G.nChunks, prodGroupRem G (fun _ _ _ => 0) r ch) =
      G.numRanks * (G.nChunks * (3 * G.numProdPerChunk + 2)) := by
    have h1 (r : Fin G.numRanks) (ch : Fin G.nChunks) :
        prodGroupRem G (fun _ _ _ => 0) r ch = 3 * G.numProdPerChunk + 2 := by
      unfold prodGroupRem prodStepRem
      simp [G.numProd_pos]; ring
    simp only [h1, Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul]
  have hstage :
      (∑ r : Fin G.numRanks, ∑ pid : Fin G.numRingCtas, ringStageRem G 0) =
      G.numRanks * (G.numRingCtas * (4 * G.nChunks * G.numRanks + 1)) := by
    have h0 : ringStageRem G 0 = 4 * G.nChunks * G.numRanks + 1 := by
      have hwf := ringStageRem_waitFlag G ⟨0, G.nChunks_pos⟩
      simp only [Nat.zero_mul, Nat.sub_zero] at hwf
      rw [hwf]
      have hC := G.hChunks
      have hsub : G.nChunks = (G.nChunks - 1) + 1 := by omega
      calc 4 * G.numRanks + ((G.nChunks - 1) * (4 * G.numRanks) + 1)
          = ((G.nChunks - 1) + 1) * (4 * G.numRanks) + 1 := by ring
        _ = G.nChunks * (4 * G.numRanks) + 1 := by rw [← hsub]
        _ = 4 * G.nChunks * G.numRanks + 1 := by ring
    simp only [h0, Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul]
  have hbon :
      (∑ r : Fin G.numRanks, ∑ ch : Fin G.nChunks, ∑ rid : Fin G.numRanks,
        ringBonus G (fun _ _ => 0) r ch rid) =
      G.numRanks * (4 * G.nChunks * G.numRanks) := by
    have h1 (r : Fin G.numRanks) (ch : Fin G.nChunks) (rid : Fin G.numRanks) :
        ringBonus G (fun _ _ => 0) r ch rid = 4 := by
      unfold ringBonus ringRmwThresh
      have hpos : ¬ (ch.val * chunkStride G + 2 + rid.val * 8 + 4 ≤ 0) := by omega
      simp [hpos, G.numRingCtas_pos]
    simp only [h1, Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul]; ring
  rw [hprod, hstage, hbon]
  ring

private theorem ringExactRem_run {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ}
    {s₀ : DistState} (hclr : ClearedRingFlags G s₀) {cs : Schedule} {f : Config (RingPC G)}
    (run : Run (ringLaunch G persist reach w vals)
      ((ringLaunch G persist reach w vals).initial s₀) cs f) :
    ∃ ps rs, RingInvAt G persist vals s₀ f ps rs ∧
      cs.length + ringExactRem G ps rs =
        G.numRanks * (G.nChunks * (3 * G.numProdPerChunk + 2) +
          G.numRingCtas * (4 * G.nChunks * G.numRanks + 1) + 4 * G.nChunks * G.numRanks) := by
  have go : ∀ {c₁ c₂ sc},
      ∀ {ps₁ rs₁}, RingInvAt G persist vals s₀ c₁ ps₁ rs₁ →
      Run (ringLaunch G persist reach w vals) c₁ sc c₂ →
      ∃ ps₂ rs₂, RingInvAt G persist vals s₀ c₂ ps₂ rs₂ ∧
        sc.length + ringExactRem G ps₂ rs₂ = ringExactRem G ps₁ rs₁ := by
    intro c₁ c₂ sc
    induction sc generalizing c₁ with
    | nil =>
      intro ps₁ rs₁ inv₁ r
      cases r
      exact ⟨ps₁, rs₁, inv₁, by simp⟩
    | cons ch rest ih =>
      intro ps₁ rs₁ inv₁ r
      cases r with
      | cons stp rrest =>
        obtain ⟨psMid, rsMid, invMid⟩ := ringInv_step ⟨ps₁, rs₁, inv₁⟩ stp
        have hstep := ringExactRem_step inv₁ invMid stp
        obtain ⟨ps₂, rs₂, inv₂, hrest⟩ := ih invMid rrest
        exact ⟨ps₂, rs₂, inv₂, by simp only [List.length_cons]; omega⟩
  obtain ⟨ps₀, rs₀, inv₀⟩ := ringInv_init G persist reach w vals s₀ hclr
  have hinit_eq : ringExactRem G ps₀ rs₀ = ringExactRem G (fun _ _ _ => 0) (fun _ _ => 0) := by
    have hps : ∀ r ch p, prodStepRem (ps₀ r ch p) = prodStepRem 0 ∧
        (2 ≤ ps₀ r ch p ↔ 2 ≤ (0 : Nat)) := fun r ch p => by
      apply prodCursorAt_rem_eq
      have h1 := inv₀.prodPC r ch p
      have h2 : ((ringLaunch G persist reach w vals).initial s₀).pc (prodAgent G r ch p) =
          prodCursorAt G persist r ch p 0 := by
        show (Launch.initial (ringLaunch G persist reach w vals) s₀).pc (RingWho.prod r ch p).agent = _
        simp [Launch.initial, ringLaunch, ringWho?_agent, prodCursorAt]
      exact h1.symm.trans h2
    have hrs : ∀ r pid, rs₀ r pid = 0 := fun r pid => by
      refine ringCursorAt_inj r pid (inv₀.rsBound r pid) (by omega) (inv₀.ringNoWait0 r pid)
        (fun _ => ⟨by omega, by omega⟩) ?_
      have h1 := inv₀.ringPC r pid
      have h2 : ((ringLaunch G persist reach w vals).initial s₀).pc (ringAgent G r pid) =
          ringCursorAt G r pid 0 := by
        show (Launch.initial (ringLaunch G persist reach w vals) s₀).pc (RingWho.ring r pid).agent = _
        simp [Launch.initial, ringLaunch, ringWho?_agent]
        simpa using (ringCursorAt_waitFlag G r pid ⟨0, G.nChunks_pos⟩).symm
      exact h1.symm.trans h2
    unfold ringExactRem
    have hp : (∑ r : Fin G.numRanks, ∑ ch : Fin G.nChunks, prodGroupRem G ps₀ r ch) =
        ∑ r : Fin G.numRanks, ∑ ch : Fin G.nChunks, prodGroupRem G (fun _ _ _ => 0) r ch := by
      refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun ch _ => ?_
      unfold prodGroupRem
      rw [Finset.sum_congr rfl fun p _ => (hps r ch p).1,
          card_filter_congr (fun p => 2 ≤ (0 : Nat)) (fun p => 2 ≤ ps₀ r ch p) (fun p => (hps r ch p).2)]
    have hs : (∑ r : Fin G.numRanks, ∑ pid : Fin G.numRingCtas, ringStageRem G (rs₀ r pid)) =
        ∑ r : Fin G.numRanks, ∑ pid : Fin G.numRingCtas, ringStageRem G 0 :=
      Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun pid _ => by rw [hrs r pid]
    have hb : (∑ r : Fin G.numRanks, ∑ ch : Fin G.nChunks, ∑ rid : Fin G.numRanks, ringBonus G rs₀ r ch rid) =
        ∑ r : Fin G.numRanks, ∑ ch : Fin G.nChunks, ∑ rid : Fin G.numRanks, ringBonus G (fun _ _ => 0) r ch rid := by
      refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun ch _ =>
        Finset.sum_congr rfl fun rid _ => by unfold ringBonus; simp_rw [hrs]
    rw [hp, hs, hb]
  obtain ⟨ps, rs, inv, hsum⟩ := go inv₀ run
  exact ⟨ps, rs, inv, by rw [hsum, hinit_eq, ringExactRem_init]⟩

/-- Exact scheduler-choice upper bound for every run of the signed parametric D4 ring launch
`ringLaunch` under the signed cleared-flag start condition `ClearedRingFlags G s₀`. Across all
`G.numRanks` ranks, the `G.numProdPerChunk` producers per `(r, ch)` take `3 * G.numProdPerChunk + 2`
total choices (unique last arriver takes 5, others take 3), each of the `G.numRingCtas` ring CTAs
takes `4 * G.nChunks * G.numRanks + 1` base choices, and the unique last arriver on `rs_counter`
per `(r, ch, rid)` takes 4 additional choices (`ringFence`, `fenceEm`, `ringSignal`, `sigSetEm`).
Holds for every `G : D4Geom`, both `persist` modes, every `reach`, every `CellWrites`, and any
input tensor `vals`, with zero A21/A22 trust assumptions (`none`). -/
theorem ringGeom_step_bound (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (hclr : ClearedRingFlags G s₀) {cs : Schedule} {f : Config (RingPC G)}
    (run : Run (ringLaunch G persist reach w vals)
      ((ringLaunch G persist reach w vals).initial s₀) cs f) :
    cs.length ≤
      G.numRanks * (G.nChunks * (3 * G.numProdPerChunk + 2) +
        G.numRingCtas * (4 * G.nChunks * G.numRanks + 1) + 4 * G.nChunks * G.numRanks) := by
  obtain ⟨_, _, _, hsum⟩ := ringExactRem_run hclr run
  omega

/-- Exactness / sharpness companion (gate-checked, unsigned): every completed run (`Complete f`)
of `ringLaunch` from `ClearedRingFlags G s₀` takes **exact** length equal to `ringGeom_step_bound`. -/
theorem ringGeom_complete_steps (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (hclr : ClearedRingFlags G s₀) {cs : Schedule} {f : Config (RingPC G)}
    (run : Run (ringLaunch G persist reach w vals)
      ((ringLaunch G persist reach w vals).initial s₀) cs f)
    (hcomp : Complete f) :
    cs.length =
      G.numRanks * (G.nChunks * (3 * G.numProdPerChunk + 2) +
        G.numRingCtas * (4 * G.nChunks * G.numRanks + 1) + 4 * G.nChunks * G.numRanks) := by
  obtain ⟨ps, rs, inv, hsum⟩ := ringExactRem_run hclr run
  have hrem0 : ringExactRem G ps rs = 0 := by
    unfold ringExactRem
    have hp0 : ∀ r ch, prodGroupRem G ps r ch = 0 := fun r ch => by
      unfold prodGroupRem
      have hall (p : Fin G.numProdPerChunk) :
          prodStepRem (ps r ch p) = 0 ∧ 2 ≤ ps r ch p := by
        have hnone := (inv.prodPC r ch p).symm.trans (hcomp.1 (prodAgent G r ch p))
        have he := prodCursorAt_rem_eq (hnone.trans (show (none : Option (Cursor (RingPC G))) =
          prodCursorAt G persist r ch p 6 by rfl))
        simp [prodStepRem] at he
        exact he
      have hs : (∑ p : Fin G.numProdPerChunk, prodStepRem (ps r ch p)) = 0 :=
        Finset.sum_eq_zero fun p _ => (hall p).1
      have hc : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p).card =
          G.numProdPerChunk := by
        have hfilt : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p) = Finset.univ := by
          ext p; simp [(hall p).2]
        rw [hfilt]; simp
      simp [hs, hc]
    have hrs_end : ∀ r pid, rs r pid = G.nChunks * chunkStride G + 1 := fun r pid => by
      refine ringCursorAt_inj r pid (inv.rsBound r pid) le_rfl (inv.ringNoWait0 r pid) ?_
        ((inv.ringPC r pid).symm.trans ((hcomp.1 (ringAgent G r pid)).trans (ringCursorAt_none G r pid).symm))
      intro ch'
      have hle : (ch'.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G :=
        Nat.mul_le_mul_right _ ch'.isLt
      have hcs : 4 < chunkStride G := by unfold chunkStride; have := G.hRanks; omega
      rw [Nat.add_mul, Nat.one_mul] at hle; omega
    have hs0 : ∀ r pid, ringStageRem G (rs r pid) = 0 := fun r pid => by
      rw [hrs_end r pid, ringStageRem_none]
    have hb0 : ∀ r ch rid, ringBonus G rs r ch rid = 0 := fun r ch rid => by
      unfold ringBonus
      have hle_all : ∀ pid : Fin G.numRingCtas, ringRmwThresh G ch rid ≤ rs r pid := fun pid => by
        rw [hrs_end r pid]
        have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G :=
          Nat.mul_le_mul_right _ ch.isLt
        have hrem : 2 + rid.val * 8 + 4 < chunkStride G := by
          unfold chunkStride; have := rid.isLt; omega
        rw [Nat.add_mul, Nat.one_mul] at hle
        unfold ringRmwThresh; omega
      have hfilt : (Finset.univ.filter fun pid : Fin G.numRingCtas =>
          ringRmwThresh G ch rid ≤ rs r pid) = Finset.univ := by
        ext pid; simp [hle_all pid]
      rw [hfilt]; simp
    simp [hp0, hs0, hb0]
  omega

/-- Symbolic attainment and sharpness companion (gate-checked, unsigned): for every admissible
`G : D4Geom`, both `persist` modes, every `reach`, every `CellWrites`, any `vals`, and every
cleared initial state `s₀` (`ClearedRingFlags G s₀`), a completed run attains the exact
`ringGeom_step_bound` formula and `bound - 1` is formally refuted (from signed row 304
`ringGeom_can_complete` on the empty prefix together with `ringGeom_complete_steps`). -/
theorem ringGeom_step_bound_sharp (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (hclr : ClearedRingFlags G s₀) :
    (∃ cs f, Run (ringLaunch G persist reach w vals)
      ((ringLaunch G persist reach w vals).initial s₀) cs f ∧
      Complete f ∧
      cs.length =
        G.numRanks * (G.nChunks * (3 * G.numProdPerChunk + 2) +
          G.numRingCtas * (4 * G.nChunks * G.numRanks + 1) + 4 * G.nChunks * G.numRanks)) ∧
    (¬ ∀ cs f, Run (ringLaunch G persist reach w vals)
      ((ringLaunch G persist reach w vals).initial s₀) cs f →
      cs.length ≤
        G.numRanks * (G.nChunks * (3 * G.numProdPerChunk + 2) +
          G.numRingCtas * (4 * G.nChunks * G.numRanks + 1) + 4 * G.nChunks * G.numRanks) - 1) := by
  obtain ⟨cs, f, hrun, hcomp⟩ := ringGeom_can_complete G persist reach w vals s₀ hclr [] _ (.nil _)
  have hexact := ringGeom_complete_steps G persist reach w vals s₀ hclr hrun hcomp
  have hpos : 0 < G.numRanks * (G.nChunks * (3 * G.numProdPerChunk + 2) +
      G.numRingCtas * (4 * G.nChunks * G.numRanks + 1) + 4 * G.nChunks * G.numRanks) :=
    Nat.mul_pos (by have := G.hRanks; omega)
      (Nat.add_pos_left (Nat.add_pos_left (Nat.mul_pos G.hChunks (by omega)) _) _)
  refine ⟨⟨cs, f, hrun, hcomp, hexact⟩, fun hle => ?_⟩
  have := hle cs f hrun
  omega

/-- Two-rank specialization of `ringGeom_step_bound` matching the actor counts of the signed
two-rank compiled ring launch (rows 272–274; `numRanks = 2`, `nChunks = 1`, `numProdPerChunk = 2`,
`numRingCtas = 2`): every run from `ClearedRingFlags G s₀` has at most `68` scheduler choices
(attained by every completed run via `ringGeom_complete_steps`), which is at most the gate-checked,
unsigned `#1802` bound (`120`, `RingConsumerComplete.run_length_le`) on the signed two-rank
compiled launch (rows 272–274). -/
theorem ringGeom_step_bound_twoRanks (G : D4Geom)
    (hR : G.numRanks = 2) (hC : G.nChunks = 1) (hP : G.numProdPerChunk = 2) (hRC : G.numRingCtas = 2)
    (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (hclr : ClearedRingFlags G s₀) {cs : Schedule} {f : Config (RingPC G)}
    (run : Run (ringLaunch G persist reach w vals)
      ((ringLaunch G persist reach w vals).initial s₀) cs f) :
    cs.length ≤ 68 ∧ 68 ≤ 120 := by
  have h := ringGeom_step_bound G persist reach w vals s₀ hclr run
  rw [hR, hC, hP, hRC] at h
  exact ⟨h, by omega⟩

end

#axiomsClean ringGeom_step_bound
#axiomsClean ringGeom_complete_steps
#axiomsClean ringGeom_step_bound_sharp
#axiomsClean ringGeom_step_bound_twoRanks

/--
info: Trust assumptions used by ringGeom_step_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions ringGeom_step_bound

/--
info: Trust assumptions used by ringGeom_complete_steps:
  none
-/
#guard_msgs in
#print_trust_assumptions ringGeom_complete_steps

/--
info: Trust assumptions used by ringGeom_step_bound_sharp:
  none
-/
#guard_msgs in
#print_trust_assumptions ringGeom_step_bound_sharp

/--
info: Trust assumptions used by ringGeom_step_bound_twoRanks:
  none
-/
#guard_msgs in
#print_trust_assumptions ringGeom_step_bound_twoRanks

end OtherGeomRing

/-! ## Parametric All-to-All Exact Step Bound (`OtherGeomA2A`) -/

namespace OtherGeomA2A

open VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom
open VeriTile.Bench.MoeReduceRS.OtherGeomRing (prodAgent prodAgent_inj)

noncomputable section

private theorem a2aProdCursorAt_rem_eq {G : D4Geom} {persist : Bool}
    {r : Fin G.numRanks} {ch : Fin G.nChunks} {p : Fin G.numProdPerChunk} {k₁ k₂ : Nat}
    (h : a2aProdCursorAt G persist r ch p k₁ = a2aProdCursorAt G persist r ch p k₂) :
    prodStepRem k₁ = prodStepRem k₂ ∧ (2 ≤ k₁ ↔ 2 ≤ k₂) := by
  rcases k₁ with _ | _ | _ | _ | _ | _ | _ <;>
    rcases k₂ with _ | _ | _ | _ | _ | _ | _ <;>
    simp [a2aProdCursorAt, prodStepRem, a2aCntRmwEm, a2aFlagSetEm] at h ⊢

private theorem a2aCursorAt_ne_none_of_lt {G : D4Geom} {r : Fin G.numRanks}
    {pid : Fin G.numA2ACtas} {k : Nat} (hlt : k < a2aEndStage G) :
    a2aCursorAt G r pid k ≠ none := by
  intro h
  unfold a2aCursorAt at h
  split at h; · cases h
  split at h; · cases h
  split at h
  · dsimp only at h; split at h
    · cases h
    · split at h <;> cases h
  split at h; · cases h
  split at h; · cases h
  split at h; · cases h
  split at h; · cases h
  split at h
  · dsimp only at h; split at h <;> cases h
  split at h
  · dsimp only at h; split at h <;> cases h
  split at h; · cases h
  split at h; · cases h
  rename_i _ _ _ _ _ _ _ _ _ _ h10
  unfold a2aEndStage at hlt; unfold a2aDoneStage at h10; omega

private theorem a2aCursorAt_inj {G : D4Geom} (r : Fin G.numRanks) (pid : Fin G.numA2ACtas)
    {k₁ k₂ : Nat}
    (h₁ : k₁ ≤ a2aEndStage G) (h₂ : k₂ ≤ a2aEndStage G)
    (heq : a2aCursorAt G r pid k₁ = a2aCursorAt G r pid k₂) : k₁ = k₂ := by
  cases hc : a2aCursorAt G r pid k₁ with
  | none =>
    have hk₁ : k₁ = a2aEndStage G := by
      by_contra hne; exact a2aCursorAt_ne_none_of_lt (by omega) hc
    have hk₂ : k₂ = a2aEndStage G := by
      by_contra hne; exact a2aCursorAt_ne_none_of_lt (by omega) (heq.symm.trans hc)
    exact hk₁.trans hk₂.symm
  | some cur =>
    cases cur with
    | ready pc =>
      rcases a2aCursorAt_ready_cases hc with
        ⟨rfl, rfl⟩ | ⟨ch₁, rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨q₁, rfl, rfl⟩ |
        ⟨q₁, rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
      rcases a2aCursorAt_ready_cases (heq.symm.trans hc) with
        ⟨h', hp⟩ | ⟨ch₂, h', hp⟩ | ⟨h', hp⟩ | ⟨h', hp⟩ | ⟨q₂, h', hp⟩ |
        ⟨q₂, h', hp⟩ | ⟨h', hp⟩ | ⟨h', hp⟩ <;>
      try cases hp
      all_goals omega
    | waiting e es cont =>
      rcases a2aCursorAt_waiting_cases hc with
        ⟨ch₁, rfl, rfl, rfl, _⟩ | ⟨rfl, rfl, rfl, _⟩ | ⟨rfl, rfl, rfl, _⟩ |
        ⟨rfl, rfl, rfl, _⟩ | ⟨q₁, rfl, rfl, rfl, _⟩ | ⟨q₁, rfl, rfl, rfl, _⟩ <;>
      rcases a2aCursorAt_waiting_cases (heq.symm.trans hc) with
        ⟨ch₂, h', he, _, _⟩ | ⟨h', he, _, _⟩ | ⟨h', he, _, _⟩ |
        ⟨h', he, _, _⟩ | ⟨q₂, h', he, _, _⟩ | ⟨q₂, h', he, _, _⟩ <;>
      try simp [a2aWaitFlagEm, a2aBarAddEm, a2aBarSetEm, a2aBarWaitEm, k11SetHead, k11ClrHead] at he
      · obtain ⟨_, rfl⟩ := G.flagAddr_inj he; omega
      · have := congrArg Addr.region he; simp [flagAddr, a2aBarFlagAddr] at this
      · omega
      · omega
      · have := congrArg Addr.region he; simp [a2aBarFlagAddr, flagAddr] at this
      · omega
      · obtain ⟨rfl, _⟩ := G.k11Addr_inj he; omega
      · obtain ⟨_, rfl⟩ := G.k11Addr_inj he; omega

/-- Exact per-group remaining scheduler choices for A2A producers on `(r, ch)`. -/
private def a2aProdGroupRem (G : D4Geom)
    (ps : Fin G.numRanks → Fin G.nChunks → Fin G.numProdPerChunk → Nat)
    (r : Fin G.numRanks) (ch : Fin G.nChunks) : Nat :=
  (∑ p : Fin G.numProdPerChunk, prodStepRem (ps r ch p)) +
    if (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p).card <
        G.numProdPerChunk then 2 else 0

/-- Exact per-CTA remaining scheduler choices for an A2A consumer CTA at linear stage `k`,
excluding the per-rank 2-step bonus for the unique last arriver at `a2aBarAddEm`. -/
private def a2aStageRem (G : D4Geom) (isZero : Bool) (k : Nat) : Nat :=
  if isZero then
    if k < a2aBarThresh G then (a2aBarThresh G - k) + (4 * G.numRanks + 3)
    else if k = a2aBarThresh G then 4 * G.numRanks + 5
    else if k = a2aBarThresh G + 1 then 4 * G.numRanks + 4
    else if k ≤ a2aHostSumStage G then a2aHostSumStage G + 1 - k
    else 0
  else
    if k < a2aBarThresh G then (a2aBarThresh G - k) + 1
    else if k = a2aBarThresh G then 3
    else if k = a2aBarThresh G + 1 then 2
    else if k = a2aDoneStage G then 1
    else 0

private theorem a2aStageRem_lt_bar (G : D4Geom) (isZero : Bool) {k : Nat} (hk : k < a2aBarThresh G) :
    a2aStageRem G isZero k =
      if isZero then (a2aBarThresh G - k) + (4 * G.numRanks + 3) else (a2aBarThresh G - k) + 1 := by
  cases isZero <;> simp [a2aStageRem, hk]

private theorem a2aStageRem_barSet (G : D4Geom) (isZero : Bool) :
    a2aStageRem G isZero (a2aBarThresh G) = if isZero then 4 * G.numRanks + 5 else 3 := by
  cases isZero <;> simp [a2aStageRem]

private theorem a2aStageRem_barSetW (G : D4Geom) (isZero : Bool) :
    a2aStageRem G isZero (a2aBarThresh G + 1) = if isZero then 4 * G.numRanks + 4 else 2 := by
  cases isZero <;> simp [a2aStageRem]

private theorem a2aStageRem_zero_mid (G : D4Geom) {k : Nat}
    (hk1 : a2aBarThresh G + 2 ≤ k) (hk2 : k ≤ a2aHostSumStage G) :
    a2aStageRem G true k = a2aHostSumStage G + 1 - k := by
  unfold a2aStageRem
  have h1 : ¬ k < a2aBarThresh G := by omega
  have h2 : k ≠ a2aBarThresh G := by omega
  have h3 : k ≠ a2aBarThresh G + 1 := by omega
  simp [h1, h2, h3, hk2]

private theorem a2aStageRem_done (G : D4Geom) :
    a2aStageRem G false (a2aDoneStage G) = 1 := by
  unfold a2aStageRem
  have h1 : ¬ a2aDoneStage G < a2aBarThresh G := by unfold a2aDoneStage a2aHostSumStage; omega
  have h2 : a2aDoneStage G ≠ a2aBarThresh G := by unfold a2aDoneStage a2aHostSumStage; omega
  have h3 : a2aDoneStage G ≠ a2aBarThresh G + 1 := by unfold a2aDoneStage a2aHostSumStage; omega
  simp [h1, h2, h3]

private theorem a2aStageRem_end (G : D4Geom) (isZero : Bool) :
    a2aStageRem G isZero (a2aEndStage G) = 0 := by
  unfold a2aStageRem
  have h1 : ¬ a2aEndStage G < a2aBarThresh G := by unfold a2aEndStage a2aHostSumStage; omega
  have h2 : a2aEndStage G ≠ a2aBarThresh G := by unfold a2aEndStage a2aHostSumStage; omega
  have h3 : a2aEndStage G ≠ a2aBarThresh G + 1 := by unfold a2aEndStage a2aHostSumStage; omega
  have h4 : ¬ a2aEndStage G ≤ a2aHostSumStage G := by unfold a2aEndStage; omega
  have h5 : a2aEndStage G ≠ a2aDoneStage G := by unfold a2aEndStage a2aDoneStage; omega
  cases isZero <;> simp [h1, h2, h3, h4, h5]

/-- Per-rank 2-step bonus for the unique last A2A CTA arriving at `a2aBarAddEm`. -/
private def a2aBarBonus (G : D4Geom)
    (as : Fin G.numRanks → Fin G.numA2ACtas → Nat) (r : Fin G.numRanks) : Nat :=
  if (Finset.univ.filter fun pid : Fin G.numA2ACtas =>
        a2aBarThresh G ≤ as r pid).card < G.numA2ACtas then 2 else 0

/-- Total exact remaining scheduler choices for `a2aLaunch` at stage maps `(ps, as)`. -/
private def a2aExactRem (G : D4Geom)
    (ps : Fin G.numRanks → Fin G.nChunks → Fin G.numProdPerChunk → Nat)
    (as : Fin G.numRanks → Fin G.numA2ACtas → Nat) : Nat :=
  (∑ r : Fin G.numRanks, ∑ ch : Fin G.nChunks, a2aProdGroupRem G ps r ch) +
  (∑ r : Fin G.numRanks, ∑ pid : Fin G.numA2ACtas, a2aStageRem G (pid.val == 0) (as r pid)) +
  (∑ r : Fin G.numRanks, a2aBarBonus G as r)

private theorem a2aExactRem_step {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ}
    {s₀ : DistState} {c₁ c₂ : Config (A2APC G)} {choice : Choice}
    {ps₁ ps₂ : Fin G.numRanks → Fin G.nChunks → Fin G.numProdPerChunk → Nat}
    {as₁ as₂ : Fin G.numRanks → Fin G.numA2ACtas → Nat}
    (inv₁ : A2AInvAt G persist vals s₀ c₁ ps₁ as₁)
    (inv₂ : A2AInvAt G persist vals s₀ c₂ ps₂ as₂)
    (stp : step (a2aLaunch G persist reach w vals) c₁ choice c₂) :
    a2aExactRem G ps₂ as₂ + 1 = a2aExactRem G ps₁ as₁ := by
  have hprod_same (hneq : ∀ r ch p, c₂.pc (prodAgent G r ch p) = c₁.pc (prodAgent G r ch p)) :
      (∑ r : Fin G.numRanks, ∑ ch : Fin G.nChunks, a2aProdGroupRem G ps₂ r ch) =
      (∑ r : Fin G.numRanks, ∑ ch : Fin G.nChunks, a2aProdGroupRem G ps₁ r ch) := by
    refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun ch _ => ?_
    unfold a2aProdGroupRem
    have hall (p : Fin G.numProdPerChunk) :=
      a2aProdCursorAt_rem_eq ((inv₂.prodPC r ch p).symm.trans ((hneq r ch p).trans (inv₁.prodPC r ch p)))
    rw [Finset.sum_congr rfl fun p _ => (hall p).1,
        card_filter_congr (fun p => 2 ≤ ps₁ r ch p) (fun p => 2 ≤ ps₂ r ch p) (fun p => (hall p).2)]
  have ha2a_same (hneq : ∀ r pid, c₂.pc (a2aAgent G r pid) = c₁.pc (a2aAgent G r pid)) :
      (∑ r : Fin G.numRanks, ∑ pid : Fin G.numA2ACtas, a2aStageRem G (pid.val == 0) (as₂ r pid)) =
        (∑ r : Fin G.numRanks, ∑ pid : Fin G.numA2ACtas, a2aStageRem G (pid.val == 0) (as₁ r pid)) ∧
      (∑ r : Fin G.numRanks, a2aBarBonus G as₂ r) =
        (∑ r : Fin G.numRanks, a2aBarBonus G as₁ r) := by
    have has : ∀ r pid, as₂ r pid = as₁ r pid := fun r pid =>
      a2aCursorAt_inj r pid (inv₂.asBound r pid) (inv₁.asBound r pid)
        ((inv₂.a2aPC r pid).symm.trans ((hneq r pid).trans (inv₁.a2aPC r pid)))
    constructor
    · refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun pid _ => by rw [has r pid]
    · refine Finset.sum_congr rfl fun r _ => by unfold a2aBarBonus; simp_rw [has]
  have hprod_update (r₀ : Fin G.numRanks) (ch₀ : Fin G.nChunks) (p₀ : Fin G.numProdPerChunk)
      (hother : ∀ r ch p, (r, ch, p) ≠ (r₀, ch₀, p₀) →
        c₂.pc (prodAgent G r ch p) = c₁.pc (prodAgent G r ch p))
      (hdrop : a2aProdGroupRem G ps₂ r₀ ch₀ + 1 = a2aProdGroupRem G ps₁ r₀ ch₀) :
      (∑ r : Fin G.numRanks, ∑ ch : Fin G.nChunks, a2aProdGroupRem G ps₂ r ch) + 1 =
      (∑ r : Fin G.numRanks, ∑ ch : Fin G.nChunks, a2aProdGroupRem G ps₁ r ch) := by
    have hgroup_other : ∀ r ch, (r, ch) ≠ (r₀, ch₀) →
        a2aProdGroupRem G ps₂ r ch = a2aProdGroupRem G ps₁ r ch := by
      intro r ch hne
      unfold a2aProdGroupRem
      have hall (p : Fin G.numProdPerChunk) :=
        a2aProdCursorAt_rem_eq ((inv₂.prodPC r ch p).symm.trans
          ((hother r ch p (by intro h; apply hne; cases h; rfl)).trans (inv₁.prodPC r ch p)))
      rw [Finset.sum_congr rfl fun p _ => (hall p).1,
          card_filter_congr (fun p => 2 ≤ ps₁ r ch p) (fun p => 2 ≤ ps₂ r ch p) (fun p => (hall p).2)]
    have hch_sum := sum_update_drop
      (fun ch => a2aProdGroupRem G ps₁ r₀ ch) (fun ch => a2aProdGroupRem G ps₂ r₀ ch) ch₀ 1
      (fun ch hne => hgroup_other r₀ ch (by intro he; cases he; exact hne rfl)) hdrop
    exact sum_update_drop
      (fun r => ∑ ch : Fin G.nChunks, a2aProdGroupRem G ps₁ r ch)
      (fun r => ∑ ch : Fin G.nChunks, a2aProdGroupRem G ps₂ r ch) r₀ 1
      (fun r hne => Finset.sum_congr rfl fun ch _ =>
        hgroup_other r ch (by intro he; cases he; exact hne rfl)) hch_sum
  have ha2a_update_simple (r₀ : Fin G.numRanks) (pid₀ : Fin G.numA2ACtas)
      (hother : ∀ r pid, (r, pid) ≠ (r₀, pid₀) →
        c₂.pc (a2aAgent G r pid) = c₁.pc (a2aAgent G r pid))
      (hrem : a2aStageRem G (pid₀.val == 0) (as₂ r₀ pid₀) + 1 =
        a2aStageRem G (pid₀.val == 0) (as₁ r₀ pid₀))
      (hbon : a2aBarThresh G ≤ as₂ r₀ pid₀ ↔ a2aBarThresh G ≤ as₁ r₀ pid₀) :
      ((∑ r : Fin G.numRanks, ∑ pid : Fin G.numA2ACtas, a2aStageRem G (pid.val == 0) (as₂ r pid)) +
        ∑ r : Fin G.numRanks, a2aBarBonus G as₂ r) + 1 =
      ((∑ r : Fin G.numRanks, ∑ pid : Fin G.numA2ACtas, a2aStageRem G (pid.val == 0) (as₁ r pid)) +
        ∑ r : Fin G.numRanks, a2aBarBonus G as₁ r) := by
    have has_other : ∀ r pid, (r, pid) ≠ (r₀, pid₀) → as₂ r pid = as₁ r pid := fun r pid hne =>
      a2aCursorAt_inj r pid (inv₂.asBound r pid) (inv₁.asBound r pid)
        ((inv₂.a2aPC r pid).symm.trans ((hother r pid hne).trans (inv₁.a2aPC r pid)))
    have hpid_sum : (∑ pid : Fin G.numA2ACtas, a2aStageRem G (pid.val == 0) (as₂ r₀ pid)) + 1 =
        ∑ pid : Fin G.numA2ACtas, a2aStageRem G (pid.val == 0) (as₁ r₀ pid) :=
      sum_update_drop
        (fun pid => a2aStageRem G (pid.val == 0) (as₁ r₀ pid))
        (fun pid => a2aStageRem G (pid.val == 0) (as₂ r₀ pid)) pid₀ 1
        (fun pid hne => by dsimp only; rw [has_other r₀ pid (by intro he; cases he; exact hne rfl)]) hrem
    have hstage_eq :
        (∑ r : Fin G.numRanks, ∑ pid : Fin G.numA2ACtas, a2aStageRem G (pid.val == 0) (as₂ r pid)) + 1 =
        ∑ r : Fin G.numRanks, ∑ pid : Fin G.numA2ACtas, a2aStageRem G (pid.val == 0) (as₁ r pid) :=
      sum_update_drop
        (fun r => ∑ pid : Fin G.numA2ACtas, a2aStageRem G (pid.val == 0) (as₁ r pid))
        (fun r => ∑ pid : Fin G.numA2ACtas, a2aStageRem G (pid.val == 0) (as₂ r pid)) r₀ 1
        (fun r hne => Finset.sum_congr rfl fun pid _ => by
          rw [has_other r pid (by intro he; cases he; exact hne rfl)]) hpid_sum
    have hbon_eq : (∑ r : Fin G.numRanks, a2aBarBonus G as₂ r) =
        ∑ r : Fin G.numRanks, a2aBarBonus G as₁ r := by
      refine Finset.sum_congr rfl fun r _ => ?_
      unfold a2aBarBonus
      have hc := card_filter_congr
        (fun pid : Fin G.numA2ACtas => a2aBarThresh G ≤ as₁ r pid)
        (fun pid : Fin G.numA2ACtas => a2aBarThresh G ≤ as₂ r pid)
        (fun pid => by
          dsimp only
          by_cases h : (r, pid) = (r₀, pid₀)
          · cases h; exact hbon
          · rw [has_other r pid h])
      rw [hc]
    omega
  cases stp with
  | @deliver pre post o _ _ pend =>
    have : o ∈ pre ++ o :: post := by simp
    rw [← pend, inv₁.noPending] at this; cases this
  | @segment a pc seg mem atPC =>
    cases hw : a2aWho? G a with
    | none => rw [inv₁.otherNone a hw] at atPC; cases atPC
    | some who =>
      have ha := eq_of_a2aWho? hw; subst ha
      cases who with
      | prod r₀ ch₀ p₀ =>
        dsimp only [A2AWho.agent] at *
        have ha2a := ha2a_same fun r pid => by
          simp only [Function.update_of_ne (Ne.symm (prodAgent_ne_a2aAgent r₀ ch₀ p₀ r pid))]
        have hprod_other : ∀ r ch p, (r, ch, p) ≠ (r₀, ch₀, p₀) →
            (Function.update c₁.pc (prodAgent G r₀ ch₀ p₀)
              (((a2aLaunch G persist reach w vals).program (prodAgent G r₀ ch₀ p₀)).next pc c₁.mem).cursor)
              (prodAgent G r ch p) = c₁.pc (prodAgent G r ch p) := by
          intro r ch p hne
          apply Function.update_of_ne
          intro heq; apply hne
          obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj heq; rfl
        have hpc₁ := (inv₁.prodPC r₀ ch₀ p₀).symm.trans atPC
        have hpc₂ : a2aProdCursorAt G persist r₀ ch₀ p₀ (ps₂ r₀ ch₀ p₀) =
            ((a2aProdProg G persist vals r₀ ch₀ p₀).next pc c₁.mem).cursor := by
          have h := inv₂.prodPC r₀ ch₀ p₀
          simp only [Function.update_self, a2aLaunch_prog_prod] at h
          exact h.symm
        have hgroup_drop : a2aProdGroupRem G ps₂ r₀ ch₀ + 1 = a2aProdGroupRem G ps₁ r₀ ch₀ := by
          unfold a2aProdGroupRem
          have hother_p : ∀ p, p ≠ p₀ →
              prodStepRem (ps₂ r₀ ch₀ p) = prodStepRem (ps₁ r₀ ch₀ p) ∧
              (2 ≤ ps₂ r₀ ch₀ p ↔ 2 ≤ ps₁ r₀ ch₀ p) := fun p hne =>
            a2aProdCursorAt_rem_eq ((inv₂.prodPC r₀ ch₀ p).symm.trans
              ((hprod_other r₀ ch₀ p (by intro h; cases h; exact hne rfl)).trans (inv₁.prodPC r₀ ch₀ p)))
          have hpair : prodStepRem (ps₂ r₀ ch₀ p₀) + 1 = prodStepRem (ps₁ r₀ ch₀ p₀) ∧
              (2 ≤ ps₂ r₀ ch₀ p₀ ↔ 2 ≤ ps₁ r₀ ch₀ p₀) := by
            rcases hk : ps₁ r₀ ch₀ p₀ with _ | _ | _ | _ | _ | _ | _
            · rw [hk] at hpc₁; simp [a2aProdCursorAt] at hpc₁; subst hpc₁
              have he := a2aProdCursorAt_rem_eq (hpc₂.trans (show ((a2aProdProg G persist vals r₀ ch₀ p₀).next .prodStore c₁.mem).cursor =
                a2aProdCursorAt G persist r₀ ch₀ p₀ 1 by rfl))
              simp [prodStepRem] at he ⊢; omega
            · rw [hk] at hpc₁; simp [a2aProdCursorAt] at hpc₁
            · rw [hk] at hpc₁; simp [a2aProdCursorAt] at hpc₁; subst hpc₁
              have he := a2aProdCursorAt_rem_eq (hpc₂.trans (show ((a2aProdProg G persist vals r₀ ch₀ p₀).next .prodSetFlag c₁.mem).cursor =
                a2aProdCursorAt G persist r₀ ch₀ p₀ 3 by rfl))
              simp [prodStepRem] at he ⊢; omega
            · rw [hk] at hpc₁; simp [a2aProdCursorAt] at hpc₁
            · rw [hk] at hpc₁; simp [a2aProdCursorAt] at hpc₁; subst hpc₁
              have he := a2aProdCursorAt_rem_eq (hpc₂.trans (show ((a2aProdProg G persist vals r₀ ch₀ p₀).next .prodResetCnt c₁.mem).cursor =
                a2aProdCursorAt G persist r₀ ch₀ p₀ 7 by rfl))
              simp [prodStepRem] at he ⊢; omega
            · rw [hk] at hpc₁; simp [a2aProdCursorAt] at hpc₁; subst hpc₁
              have he := a2aProdCursorAt_rem_eq (hpc₂.trans (show ((a2aProdProg G persist vals r₀ ch₀ p₀).next .prodDone c₁.mem).cursor =
                a2aProdCursorAt G persist r₀ ch₀ p₀ 6 by rfl))
              simp [prodStepRem] at he ⊢; omega
            · rw [hk] at hpc₁; simp [a2aProdCursorAt] at hpc₁
          have hsum : (∑ p : Fin G.numProdPerChunk, prodStepRem (ps₂ r₀ ch₀ p)) + 1 =
              ∑ p : Fin G.numProdPerChunk, prodStepRem (ps₁ r₀ ch₀ p) :=
            sum_update_drop
              (fun p => prodStepRem (ps₁ r₀ ch₀ p)) (fun p => prodStepRem (ps₂ r₀ ch₀ p)) p₀ 1
              (fun p hne => (hother_p p hne).1) hpair.1
          have hcard := card_filter_congr
            (fun p => 2 ≤ ps₁ r₀ ch₀ p) (fun p => 2 ≤ ps₂ r₀ ch₀ p)
            (fun p => by
              by_cases hp : p = p₀
              · subst hp; exact hpair.2
              · exact (hother_p p hp).2)
          rw [hcard]; omega
        have hpd := hprod_update r₀ ch₀ p₀ hprod_other hgroup_drop
        unfold a2aExactRem; omega
      | a2a r₀ pid₀ =>
        dsimp only [A2AWho.agent] at *
        have hprod := hprod_same fun r ch p => by
          simp only [Function.update_of_ne (prodAgent_ne_a2aAgent r ch p r₀ pid₀)]
        have ha2a_other : ∀ r pid, (r, pid) ≠ (r₀, pid₀) →
            (Function.update c₁.pc (a2aAgent G r₀ pid₀)
              (((a2aLaunch G persist reach w vals).program (a2aAgent G r₀ pid₀)).next pc c₁.mem).cursor)
              (a2aAgent G r pid) = c₁.pc (a2aAgent G r pid) := by
          intro r pid hne
          apply Function.update_of_ne
          intro heq; apply hne
          obtain ⟨rfl, rfl⟩ := a2aAgent_inj heq; rfl
        have hpc₁ := (inv₁.a2aPC r₀ pid₀).symm.trans atPC
        have hpc₂ : a2aCursorAt G r₀ pid₀ (as₂ r₀ pid₀) =
            ((a2aConsumerProg G r₀ pid₀).next pc c₁.mem).cursor := by
          have h := inv₂.a2aPC r₀ pid₀
          simp only [Function.update_self, a2aLaunch_prog_a2a] at h
          exact h.symm
        have has_step :
            a2aStageRem G (pid₀.val == 0) (as₂ r₀ pid₀) + 1 =
              a2aStageRem G (pid₀.val == 0) (as₁ r₀ pid₀) ∧
            (a2aBarThresh G ≤ as₂ r₀ pid₀ ↔ a2aBarThresh G ≤ as₁ r₀ pid₀) := by
          rcases a2aCursorAt_ready_cases hpc₁ with
            ⟨hk₁, rfl⟩ | ⟨ch, hk₁, rfl⟩ | ⟨hk₁, rfl⟩ | ⟨hk₁, rfl⟩ |
            ⟨q, hk₁, rfl⟩ | ⟨q, hk₁, rfl⟩ | ⟨hk₁, rfl⟩ | ⟨hk₁, rfl⟩
          · -- a2aInit: 0 → 1
            have hk₂ : as₂ r₀ pid₀ = 1 :=
              a2aCursorAt_inj r₀ pid₀ (inv₂.asBound r₀ pid₀)
                (by unfold a2aEndStage a2aHostSumStage a2aBarThresh; omega)
                (hpc₂.trans (by simp [a2aCursorAt, a2aConsumerProg, Next.cursor]))
            rw [hk₁, hk₂, a2aStageRem_lt_bar G _ (by unfold a2aBarThresh; have := G.hChunks; omega),
                a2aStageRem_lt_bar G _ (by unfold a2aBarThresh; have := G.hChunks; omega)]
            unfold a2aBarThresh; have := G.hChunks
            cases (pid₀.val == 0) <;> (simp; try omega)
          · -- a2aScatter ch: 2*ch + 2 → 2*ch + 3
            have hpc₂' : a2aCursorAt G r₀ pid₀ (as₂ r₀ pid₀) =
                a2aCursorAt G r₀ pid₀ (2 * ch.val + 3) := by
              rw [hpc₂, a2aCursorAt_afterScatter]
              simp only [a2aConsumerProg]
              split <;> rfl
            have hk₂ : as₂ r₀ pid₀ = 2 * ch.val + 3 :=
              a2aCursorAt_inj r₀ pid₀ (inv₂.asBound r₀ pid₀)
                (by unfold a2aEndStage a2aHostSumStage a2aBarThresh; have := ch.isLt; omega) hpc₂'
            rw [hk₁, hk₂, a2aStageRem_lt_bar G _ (by unfold a2aBarThresh; have := ch.isLt; omega),
                a2aStageRem_lt_bar G _ (by unfold a2aBarThresh; have := ch.isLt; omega)]
            unfold a2aBarThresh; have := ch.isLt
            cases (pid₀.val == 0) <;> simp <;> omega
          · -- a2aBarSetFlag: barThresh → barThresh + 1
            have hk₂ : as₂ r₀ pid₀ = a2aBarThresh G + 1 :=
              a2aCursorAt_inj r₀ pid₀ (inv₂.asBound r₀ pid₀)
                (by unfold a2aEndStage a2aHostSumStage; omega)
                (hpc₂.trans (a2aCursorAt_barSetW G r₀ pid₀).symm)
            rw [hk₁, hk₂, a2aStageRem_barSet, a2aStageRem_barSetW]
            cases (pid₀.val == 0) <;> simp
          · -- a2aBarWait: barThresh + 2 → barThresh + 3 (pid₀ = 0)
            have hz : pid₀.val = 0 := by
              by_contra hne
              rcases inv₁.nonZeroNoK11 r₀ pid₀ hne with h1 | h2 | h3 <;>
                (simp only [a2aEndStage, a2aDoneStage, a2aHostSumStage] at *; omega)
            have hk₂ : as₂ r₀ pid₀ = a2aBarThresh G + 3 :=
              a2aCursorAt_inj r₀ pid₀ (inv₂.asBound r₀ pid₀)
                (by unfold a2aEndStage a2aHostSumStage; omega)
                (hpc₂.trans (a2aCursorAt_barWaitW G r₀ pid₀).symm)
            have hz' : (pid₀.val == 0) = true := beq_iff_eq.mpr hz
            rw [hk₁, hk₂, hz',
                a2aStageRem_zero_mid G (by omega) (by unfold a2aHostSumStage; omega),
                a2aStageRem_zero_mid G (by omega) (by unfold a2aHostSumStage; omega)]
            unfold a2aHostSumStage; omega
          · -- a2aK11Set q: barThresh + 4 + 2*q → + 1 (pid₀ = 0)
            have hz : pid₀.val = 0 := by
              by_contra hne
              rcases inv₁.nonZeroNoK11 r₀ pid₀ hne with h1 | h2 | h3 <;>
                (simp only [a2aEndStage, a2aDoneStage, a2aHostSumStage] at *; have := q.isLt; omega)
            have hk₂ : as₂ r₀ pid₀ = a2aBarThresh G + 4 + 2 * q.val + 1 :=
              a2aCursorAt_inj r₀ pid₀ (inv₂.asBound r₀ pid₀)
                (by unfold a2aEndStage a2aHostSumStage; have := q.isLt; omega)
                (hpc₂.trans (a2aCursorAt_k11SetW G r₀ pid₀ q).symm)
            have hz' : (pid₀.val == 0) = true := beq_iff_eq.mpr hz
            have hq := q.isLt
            rw [hk₁, hk₂, hz',
                a2aStageRem_zero_mid G (by omega) (by unfold a2aHostSumStage; omega),
                a2aStageRem_zero_mid G (by omega) (by unfold a2aHostSumStage; omega)]
            unfold a2aHostSumStage; omega
          · -- a2aK11Clear q: barThresh + 4 + 2*R + 2*q → + 1 (pid₀ = 0)
            have hz : pid₀.val = 0 := by
              by_contra hne
              rcases inv₁.nonZeroNoK11 r₀ pid₀ hne with h1 | h2 | h3 <;>
                (simp only [a2aEndStage, a2aDoneStage, a2aHostSumStage] at *; have := q.isLt; omega)
            have hk₂ : as₂ r₀ pid₀ = a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q.val + 1 :=
              a2aCursorAt_inj r₀ pid₀ (inv₂.asBound r₀ pid₀)
                (by unfold a2aEndStage a2aHostSumStage; have := q.isLt; omega)
                (hpc₂.trans (a2aCursorAt_k11ClrW G r₀ pid₀ q).symm)
            have hz' : (pid₀.val == 0) = true := beq_iff_eq.mpr hz
            have hq := q.isLt
            rw [hk₁, hk₂, hz',
                a2aStageRem_zero_mid G (by omega) (by unfold a2aHostSumStage; omega),
                a2aStageRem_zero_mid G (by omega) (by unfold a2aHostSumStage; omega)]
            unfold a2aHostSumStage; omega
          · -- a2aHostSum: hostSumStage → endStage (pid₀ = 0)
            have hz : pid₀.val = 0 := by
              by_contra hne
              rcases inv₁.nonZeroNoK11 r₀ pid₀ hne with h1 | h2 | h3 <;>
                (simp only [a2aEndStage, a2aDoneStage, a2aHostSumStage] at *; omega)
            have hk₂ : as₂ r₀ pid₀ = a2aEndStage G :=
              a2aCursorAt_inj r₀ pid₀ (inv₂.asBound r₀ pid₀) le_rfl
                (hpc₂.trans (a2aCursorAt_none G r₀ pid₀).symm)
            have hz' : (pid₀.val == 0) = true := beq_iff_eq.mpr hz
            rw [hk₁, hk₂, hz', a2aStageRem_end,
                a2aStageRem_zero_mid G (by unfold a2aHostSumStage; omega) le_rfl]
            unfold a2aEndStage a2aHostSumStage; omega
          · -- a2aDone: doneStage → endStage (pid₀ ≠ 0)
            have hnz : pid₀.val ≠ 0 := by
              intro hz
              have hp0 : pid₀ = ⟨0, G.hA2ACtas⟩ := Fin.ext hz
              rw [hp0] at hk₁
              exact inv₁.zeroNoDone r₀ hk₁
            have hk₂ : as₂ r₀ pid₀ = a2aEndStage G :=
              a2aCursorAt_inj r₀ pid₀ (inv₂.asBound r₀ pid₀) le_rfl
                (hpc₂.trans (a2aCursorAt_none G r₀ pid₀).symm)
            have hzf : (pid₀.val == 0) = false := beq_false_of_ne hnz
            rw [hk₁, hk₂, hzf, a2aStageRem_done, a2aStageRem_end]
            unfold a2aEndStage a2aDoneStage a2aHostSumStage; omega
        have had := ha2a_update_simple r₀ pid₀ ha2a_other has_step.1 has_step.2
        unfold a2aExactRem; omega
  | @fire a e es k final vs atPC _ events =>
    cases hw : a2aWho? G a with
    | none => rw [inv₁.otherNone a hw] at atPC; cases atPC
    | some who =>
      have ha := eq_of_a2aWho? hw; subst ha
      cases who with
      | prod r₀ ch₀ p₀ =>
        dsimp only [A2AWho.agent] at *
        have ha2a := ha2a_same fun r pid => by
          simp only [Function.update_of_ne (Ne.symm (prodAgent_ne_a2aAgent r₀ ch₀ p₀ r pid))]
        have hprod_other : ∀ r ch p, (r, ch, p) ≠ (r₀, ch₀, p₀) →
            (Function.update c₁.pc (prodAgent G r₀ ch₀ p₀) (some (.ready (k vs))))
              (prodAgent G r ch p) = c₁.pc (prodAgent G r ch p) := by
          intro r ch p hne
          apply Function.update_of_ne
          intro heq; apply hne
          obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj heq; rfl
        have hpc₁ := (inv₁.prodPC r₀ ch₀ p₀).symm.trans atPC
        have hpc₂ : a2aProdCursorAt G persist r₀ ch₀ p₀ (ps₂ r₀ ch₀ p₀) = some (.ready (k vs)) := by
          have h := inv₂.prodPC r₀ ch₀ p₀
          simp only [Function.update_self] at h
          exact h.symm
        have hother_p : ∀ p, p ≠ p₀ →
            prodStepRem (ps₂ r₀ ch₀ p) = prodStepRem (ps₁ r₀ ch₀ p) ∧
            (2 ≤ ps₂ r₀ ch₀ p ↔ 2 ≤ ps₁ r₀ ch₀ p) := fun p hne =>
          a2aProdCursorAt_rem_eq ((inv₂.prodPC r₀ ch₀ p).symm.trans
            ((hprod_other r₀ ch₀ p (by intro h; cases h; exact hne rfl)).trans (inv₁.prodPC r₀ ch₀ p)))
        have hgroup_drop : a2aProdGroupRem G ps₂ r₀ ch₀ + 1 = a2aProdGroupRem G ps₁ r₀ ch₀ := by
          unfold a2aProdGroupRem
          rcases hk : ps₁ r₀ ch₀ p₀ with _ | _ | _ | _ | _ | _ | _
          · rw [hk] at hpc₁; simp [a2aProdCursorAt] at hpc₁
          · rw [hk] at hpc₁; simp only [a2aProdCursorAt, Option.some.injEq, Cursor.waiting.injEq] at hpc₁
            obtain ⟨rfl, rfl, rfl⟩ := hpc₁
            obtain ⟨_, _, vret, fstep, _, hvs⟩ := singleton_fireGroup_inv events
            cases fstep with
            | bump _ _ old hread =>
              rcases inv₁.prodState r₀ ch₀ with ⟨hdone, _, hmc, _, _, _⟩ | ⟨hdone, _⟩
              swap
              · have hall := forall_of_card_filter_eq (fun p : Fin G.numProdPerChunk => 2 ≤ ps₁ r₀ ch₀ p)
                  (by simpa using hdone) p₀
                omega
              have hold : old = (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps₁ r₀ ch₀ p).card := by
                have hr := hread rfl
                simp [Machine.count?, hmc] at hr
                exact hr.symm
              rw [hvs] at hpc₂
              simp only [a2aProdCntCont, hold, MemCell.of] at hpc₂
              by_cases hlast :
                  ((Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps₁ r₀ ch₀ p).card + 1 ==
                    G.numProdPerChunk) = true
              · simp only [hlast, ↓reduceIte] at hpc₂
                have hlast_eq : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps₁ r₀ ch₀ p).card + 1 =
                    G.numProdPerChunk := beq_iff_eq.mp hlast
                have he := a2aProdCursorAt_rem_eq (hpc₂.trans (show some (.ready .prodSetFlag) =
                  a2aProdCursorAt G persist r₀ ch₀ p₀ 2 by rfl))
                simp [prodStepRem] at he
                have hcard := card_filter_update_true
                  (fun p => 2 ≤ ps₁ r₀ ch₀ p) (fun p => 2 ≤ ps₂ r₀ ch₀ p) p₀
                  (fun p hne => (hother_p p hne).2) (by omega) he.2
                have hsum : (∑ p : Fin G.numProdPerChunk, prodStepRem (ps₂ r₀ ch₀ p)) =
                    (∑ p : Fin G.numProdPerChunk, prodStepRem (ps₁ r₀ ch₀ p)) + 1 :=
                  sum_update_add
                    (fun p => prodStepRem (ps₁ r₀ ch₀ p)) (fun p => prodStepRem (ps₂ r₀ ch₀ p)) p₀ 1
                    (fun p hne => (hother_p p hne).1) (by simp only [hk, prodStepRem, he.1])
                have hlt₂ : ¬ (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps₂ r₀ ch₀ p).card <
                    G.numProdPerChunk := by omega
                simp only [hdone, hlt₂, ↓reduceIte]
                omega
              · simp only [hlast, Bool.false_eq_true, ↓reduceIte] at hpc₂
                have hne_last : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps₁ r₀ ch₀ p).card + 1 ≠
                    G.numProdPerChunk := fun h => hlast (beq_iff_eq.mpr h)
                have he := a2aProdCursorAt_rem_eq (hpc₂.trans (show some (.ready .prodDone) =
                  a2aProdCursorAt G persist r₀ ch₀ p₀ 5 by rfl))
                simp [prodStepRem] at he
                have hcard := card_filter_update_true
                  (fun p => 2 ≤ ps₁ r₀ ch₀ p) (fun p => 2 ≤ ps₂ r₀ ch₀ p) p₀
                  (fun p hne => (hother_p p hne).2) (by omega) he.2
                have hsum : (∑ p : Fin G.numProdPerChunk, prodStepRem (ps₂ r₀ ch₀ p)) + 1 =
                    ∑ p : Fin G.numProdPerChunk, prodStepRem (ps₁ r₀ ch₀ p) :=
                  sum_update_drop
                    (fun p => prodStepRem (ps₁ r₀ ch₀ p)) (fun p => prodStepRem (ps₂ r₀ ch₀ p)) p₀ 1
                    (fun p hne => (hother_p p hne).1) (by simp only [hk, prodStepRem, he.1])
                have hlt₂ : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps₂ r₀ ch₀ p).card <
                    G.numProdPerChunk := by omega
                simp only [hdone, hlt₂, ↓reduceIte]
                omega
          · rw [hk] at hpc₁; simp [a2aProdCursorAt] at hpc₁
          · rw [hk] at hpc₁; simp only [a2aProdCursorAt, Option.some.injEq, Cursor.waiting.injEq] at hpc₁
            obtain ⟨rfl, rfl, rfl⟩ := hpc₁
            have he := a2aProdCursorAt_rem_eq (hpc₂.trans (show some (.ready .prodResetCnt) =
              a2aProdCursorAt G persist r₀ ch₀ p₀ 4 by rfl))
            simp [prodStepRem] at he
            have hcard := card_filter_congr
              (fun p => 2 ≤ ps₁ r₀ ch₀ p) (fun p => 2 ≤ ps₂ r₀ ch₀ p)
              (fun p => by
                by_cases hp : p = p₀
                · subst hp; simp [hk, he.2]
                · exact (hother_p p hp).2)
            have hsum : (∑ p : Fin G.numProdPerChunk, prodStepRem (ps₂ r₀ ch₀ p)) + 1 =
                ∑ p : Fin G.numProdPerChunk, prodStepRem (ps₁ r₀ ch₀ p) :=
              sum_update_drop
                (fun p => prodStepRem (ps₁ r₀ ch₀ p)) (fun p => prodStepRem (ps₂ r₀ ch₀ p)) p₀ 1
                (fun p hne => (hother_p p hne).1) (by simp only [hk, prodStepRem, he.1])
            rw [hcard]; omega
          · rw [hk] at hpc₁; simp [a2aProdCursorAt] at hpc₁
          · rw [hk] at hpc₁; simp [a2aProdCursorAt] at hpc₁
          · rw [hk] at hpc₁; simp [a2aProdCursorAt] at hpc₁
        have hpd := hprod_update r₀ ch₀ p₀ hprod_other hgroup_drop
        unfold a2aExactRem; omega
      | a2a r₀ pid₀ =>
        dsimp only [A2AWho.agent] at *
        have hprod := hprod_same fun r ch p => by
          simp only [Function.update_of_ne (prodAgent_ne_a2aAgent r ch p r₀ pid₀)]
        have ha2a_other : ∀ r pid, (r, pid) ≠ (r₀, pid₀) →
            (Function.update c₁.pc (a2aAgent G r₀ pid₀) (some (.ready (k vs))))
              (a2aAgent G r pid) = c₁.pc (a2aAgent G r pid) := by
          intro r pid hne
          apply Function.update_of_ne
          intro heq; apply hne
          obtain ⟨rfl, rfl⟩ := a2aAgent_inj heq; rfl
        have hpc₁ := (inv₁.a2aPC r₀ pid₀).symm.trans atPC
        have hpc₂ : a2aCursorAt G r₀ pid₀ (as₂ r₀ pid₀) = some (.ready (k vs)) := by
          have h := inv₂.a2aPC r₀ pid₀
          simp only [Function.update_self] at h
          exact h.symm
        rcases a2aCursorAt_waiting_cases hpc₁ with
          ⟨ch, hk₁, rfl, rfl, rfl⟩ | ⟨hk₁, rfl, rfl, rfl⟩ | ⟨hk₁, rfl, rfl, rfl⟩ |
          ⟨hk₁, rfl, rfl, rfl⟩ | ⟨q, hk₁, rfl, rfl, rfl⟩ | ⟨q, hk₁, rfl, rfl, rfl⟩
        · -- a2aWaitFlagEm ch: 2*ch + 1 → 2*ch + 2
          have hk₂ : as₂ r₀ pid₀ = 2 * ch.val + 2 :=
            a2aCursorAt_inj r₀ pid₀ (inv₂.asBound r₀ pid₀)
              (by unfold a2aEndStage a2aHostSumStage a2aBarThresh; have := ch.isLt; omega)
              (hpc₂.trans (a2aCursorAt_scatter G r₀ pid₀ ch).symm)
          have hrem : a2aStageRem G (pid₀.val == 0) (as₂ r₀ pid₀) + 1 =
              a2aStageRem G (pid₀.val == 0) (as₁ r₀ pid₀) := by
            rw [hk₁, hk₂, a2aStageRem_lt_bar G _ (by unfold a2aBarThresh; have := ch.isLt; omega),
                a2aStageRem_lt_bar G _ (by unfold a2aBarThresh; have := ch.isLt; omega)]
            unfold a2aBarThresh; have := ch.isLt
            cases (pid₀.val == 0) <;> simp <;> omega
          have hbon : a2aBarThresh G ≤ as₂ r₀ pid₀ ↔ a2aBarThresh G ≤ as₁ r₀ pid₀ := by
            rw [hk₁, hk₂]; unfold a2aBarThresh; have := ch.isLt; omega
          have had := ha2a_update_simple r₀ pid₀ ha2a_other hrem hbon
          unfold a2aExactRem; omega
        · -- a2aBarAddEm: 2*C + 1 → last (barThresh) vs non-last (barWait / done)
          obtain ⟨_, _, vret, fstep, _, hvs⟩ := singleton_fireGroup_inv events
          cases fstep with
          | bump _ _ old hread =>
            rcases inv₁.barState r₀ with ⟨hdone, _, hmc, _, _⟩ | ⟨hdone, _⟩
            swap
            · have hall := forall_of_card_filter_eq
                (fun pid : Fin G.numA2ACtas => a2aBarThresh G ≤ as₁ r₀ pid)
                (by simpa using hdone) pid₀
              unfold a2aBarThresh at hall; omega
            have hold : old = (Finset.univ.filter fun pid : Fin G.numA2ACtas =>
                a2aBarThresh G ≤ as₁ r₀ pid).card := by
              have hr := hread rfl
              simp [Machine.count?, hmc] at hr
              exact hr.symm
            rw [hvs] at hpc₂
            simp only [a2aBarAddCont, hold, MemCell.of] at hpc₂
            have has_other : ∀ r pid, (r, pid) ≠ (r₀, pid₀) → as₂ r pid = as₁ r pid := fun r pid hne =>
              a2aCursorAt_inj r pid (inv₂.asBound r pid) (inv₁.asBound r pid)
                ((inv₂.a2aPC r pid).symm.trans ((ha2a_other r pid hne).trans (inv₁.a2aPC r pid)))
            by_cases hlast :
                ((Finset.univ.filter fun pid : Fin G.numA2ACtas =>
                    a2aBarThresh G ≤ as₁ r₀ pid).card + 1 == G.numA2ACtas) = true
            · simp only [hlast, ↓reduceIte] at hpc₂
              have hlast_eq : (Finset.univ.filter fun pid : Fin G.numA2ACtas =>
                  a2aBarThresh G ≤ as₁ r₀ pid).card + 1 = G.numA2ACtas := beq_iff_eq.mp hlast
              have hk₂ : as₂ r₀ pid₀ = a2aBarThresh G :=
                a2aCursorAt_inj r₀ pid₀ (inv₂.asBound r₀ pid₀)
                  (by unfold a2aEndStage a2aHostSumStage; omega)
                  (hpc₂.trans (a2aCursorAt_barSet G r₀ pid₀).symm)
              have hrem : a2aStageRem G (pid₀.val == 0) (as₂ r₀ pid₀) =
                  a2aStageRem G (pid₀.val == 0) (as₁ r₀ pid₀) + 1 := by
                rw [hk₁, hk₂, a2aStageRem_barSet,
                    a2aStageRem_lt_bar G _ (by unfold a2aBarThresh; omega)]
                unfold a2aBarThresh
                cases (pid₀.val == 0) <;> (simp; try omega)
              have hstage_eq :
                  (∑ r : Fin G.numRanks, ∑ pid : Fin G.numA2ACtas, a2aStageRem G (pid.val == 0) (as₂ r pid)) =
                  (∑ r : Fin G.numRanks, ∑ pid : Fin G.numA2ACtas, a2aStageRem G (pid.val == 0) (as₁ r pid)) + 1 := by
                have hpid := sum_update_add
                  (fun pid => a2aStageRem G (pid.val == 0) (as₁ r₀ pid))
                  (fun pid => a2aStageRem G (pid.val == 0) (as₂ r₀ pid)) pid₀ 1
                  (fun pid hne => by dsimp only; rw [has_other r₀ pid (by intro he; cases he; exact hne rfl)])
                  hrem
                exact sum_update_add
                  (fun r => ∑ pid : Fin G.numA2ACtas, a2aStageRem G (pid.val == 0) (as₁ r pid))
                  (fun r => ∑ pid : Fin G.numA2ACtas, a2aStageRem G (pid.val == 0) (as₂ r pid)) r₀ 1
                  (fun r hne => Finset.sum_congr rfl fun pid _ => by
                    rw [has_other r pid (by intro he; cases he; exact hne rfl)]) hpid
              have hbon_drop : a2aBarBonus G as₂ r₀ + 2 = a2aBarBonus G as₁ r₀ := by
                unfold a2aBarBonus
                have hcard := card_filter_update_true
                  (fun pid => a2aBarThresh G ≤ as₁ r₀ pid)
                  (fun pid => a2aBarThresh G ≤ as₂ r₀ pid) pid₀
                  (fun pid hne => by dsimp only; rw [has_other r₀ pid (by intro he; cases he; exact hne rfl)])
                  (by dsimp only; rw [hk₁]; unfold a2aBarThresh; omega)
                  (by dsimp only; rw [hk₂])
                have hlt₂ : ¬ (Finset.univ.filter fun pid : Fin G.numA2ACtas =>
                    a2aBarThresh G ≤ as₂ r₀ pid).card < G.numA2ACtas := by omega
                simp [hdone, hlt₂]
              have hbon_sum : (∑ r : Fin G.numRanks, a2aBarBonus G as₂ r) + 2 =
                  ∑ r : Fin G.numRanks, a2aBarBonus G as₁ r :=
                sum_update_drop
                  (fun r => a2aBarBonus G as₁ r) (fun r => a2aBarBonus G as₂ r) r₀ 2
                  (fun r hne => by
                    dsimp only; unfold a2aBarBonus
                    have hc := card_filter_congr
                      (fun pid => a2aBarThresh G ≤ as₁ r pid)
                      (fun pid => a2aBarThresh G ≤ as₂ r pid)
                      (fun pid => by dsimp only; rw [has_other r pid (by intro he; cases he; exact hne rfl)])
                    rw [hc]) hbon_drop
              unfold a2aExactRem; omega
            · simp only [hlast, Bool.false_eq_true, ↓reduceIte] at hpc₂
              have hne_last : (Finset.univ.filter fun pid : Fin G.numA2ACtas =>
                  a2aBarThresh G ≤ as₁ r₀ pid).card + 1 ≠ G.numA2ACtas :=
                fun h => hlast (beq_iff_eq.mpr h)
              have hstage_and_ge :
                  a2aStageRem G (pid₀.val == 0) (as₂ r₀ pid₀) + 1 =
                    a2aStageRem G (pid₀.val == 0) (as₁ r₀ pid₀) ∧
                  a2aBarThresh G ≤ as₂ r₀ pid₀ := by
                by_cases hz : (pid₀.val == 0) = true
                · simp only [hz, ↓reduceIte] at hpc₂
                  have hk₂ : as₂ r₀ pid₀ = a2aBarThresh G + 2 :=
                    a2aCursorAt_inj r₀ pid₀ (inv₂.asBound r₀ pid₀)
                      (by unfold a2aEndStage a2aHostSumStage; omega)
                      (hpc₂.trans (a2aCursorAt_barWait G r₀ pid₀).symm)
                  rw [hk₁, hk₂, hz,
                      a2aStageRem_zero_mid G (by omega) (by unfold a2aHostSumStage; omega),
                      a2aStageRem_lt_bar G true (by unfold a2aBarThresh; omega)]
                  unfold a2aHostSumStage a2aBarThresh
                  simp; omega
                · simp only [hz, Bool.false_eq_true, ↓reduceIte] at hpc₂
                  have hk₂ : as₂ r₀ pid₀ = a2aDoneStage G :=
                    a2aCursorAt_inj r₀ pid₀ (inv₂.asBound r₀ pid₀)
                      (by unfold a2aEndStage a2aDoneStage; omega)
                      (hpc₂.trans (a2aCursorAt_done G r₀ pid₀).symm)
                  have hzf : (pid₀.val == 0) = false := Bool.eq_false_iff.mpr hz
                  rw [hk₁, hk₂, hzf, a2aStageRem_done,
                      a2aStageRem_lt_bar G false (by unfold a2aBarThresh; omega)]
                  unfold a2aDoneStage a2aHostSumStage a2aBarThresh
                  simp; omega
              have hstage_eq :
                  (∑ r : Fin G.numRanks, ∑ pid : Fin G.numA2ACtas, a2aStageRem G (pid.val == 0) (as₂ r pid)) + 1 =
                  (∑ r : Fin G.numRanks, ∑ pid : Fin G.numA2ACtas, a2aStageRem G (pid.val == 0) (as₁ r pid)) := by
                have hpid := sum_update_drop
                  (fun pid => a2aStageRem G (pid.val == 0) (as₁ r₀ pid))
                  (fun pid => a2aStageRem G (pid.val == 0) (as₂ r₀ pid)) pid₀ 1
                  (fun pid hne => by dsimp only; rw [has_other r₀ pid (by intro he; cases he; exact hne rfl)])
                  hstage_and_ge.1
                exact sum_update_drop
                  (fun r => ∑ pid : Fin G.numA2ACtas, a2aStageRem G (pid.val == 0) (as₁ r pid))
                  (fun r => ∑ pid : Fin G.numA2ACtas, a2aStageRem G (pid.val == 0) (as₂ r pid)) r₀ 1
                  (fun r hne => Finset.sum_congr rfl fun pid _ => by
                    rw [has_other r pid (by intro he; cases he; exact hne rfl)]) hpid
              have hbon_eq : (∑ r : Fin G.numRanks, a2aBarBonus G as₂ r) =
                  ∑ r : Fin G.numRanks, a2aBarBonus G as₁ r := by
                refine Finset.sum_congr rfl fun r _ => ?_
                unfold a2aBarBonus
                by_cases hr : r = r₀
                · subst hr
                  have hcard := card_filter_update_true
                    (fun pid => a2aBarThresh G ≤ as₁ r pid)
                    (fun pid => a2aBarThresh G ≤ as₂ r pid) pid₀
                    (fun pid hne => by dsimp only; rw [has_other r pid (by intro he; cases he; exact hne rfl)])
                    (by dsimp only; rw [hk₁]; unfold a2aBarThresh; omega)
                    hstage_and_ge.2
                  have hlt₂ : (Finset.univ.filter fun pid : Fin G.numA2ACtas =>
                      a2aBarThresh G ≤ as₂ r pid).card < G.numA2ACtas := by omega
                  simp [hdone, hlt₂]
                · have hc := card_filter_congr
                    (fun pid => a2aBarThresh G ≤ as₁ r pid)
                    (fun pid => a2aBarThresh G ≤ as₂ r pid)
                    (fun pid => by dsimp only; rw [has_other r pid (by intro he; cases he; exact hr rfl)])
                  rw [hc]
              unfold a2aExactRem; omega
        · -- a2aBarSetEm: barThresh + 1 → barWait (pid 0) / done (pid ≠ 0)
          have hstep :
              a2aStageRem G (pid₀.val == 0) (as₂ r₀ pid₀) + 1 =
                a2aStageRem G (pid₀.val == 0) (as₁ r₀ pid₀) ∧
              (a2aBarThresh G ≤ as₂ r₀ pid₀ ↔ a2aBarThresh G ≤ as₁ r₀ pid₀) := by
            by_cases hz : (pid₀.val == 0) = true
            · simp only [hz, ↓reduceIte] at hpc₂
              have hk₂ : as₂ r₀ pid₀ = a2aBarThresh G + 2 :=
                a2aCursorAt_inj r₀ pid₀ (inv₂.asBound r₀ pid₀)
                  (by unfold a2aEndStage a2aHostSumStage; omega)
                  (hpc₂.trans (a2aCursorAt_barWait G r₀ pid₀).symm)
              rw [hk₁, hk₂, hz, a2aStageRem_barSetW,
                  a2aStageRem_zero_mid G (by omega) (by unfold a2aHostSumStage; omega)]
              unfold a2aHostSumStage; simp; omega
            · simp only [hz, Bool.false_eq_true, ↓reduceIte] at hpc₂
              have hk₂ : as₂ r₀ pid₀ = a2aDoneStage G :=
                a2aCursorAt_inj r₀ pid₀ (inv₂.asBound r₀ pid₀)
                  (by unfold a2aEndStage a2aDoneStage; omega)
                  (hpc₂.trans (a2aCursorAt_done G r₀ pid₀).symm)
              have hzf : (pid₀.val == 0) = false := Bool.eq_false_iff.mpr hz
              rw [hk₁, hk₂, hzf, a2aStageRem_barSetW, a2aStageRem_done]
              unfold a2aDoneStage a2aHostSumStage; simp; omega
          have had := ha2a_update_simple r₀ pid₀ ha2a_other hstep.1 hstep.2
          unfold a2aExactRem; omega
        · -- a2aBarWaitEm: barThresh + 3 → barThresh + 4 (pid₀ = 0)
          have hz : pid₀.val = 0 := by
            by_contra hne
            rcases inv₁.nonZeroNoK11 r₀ pid₀ hne with h1 | h2 | h3 <;>
              (simp only [a2aEndStage, a2aDoneStage, a2aHostSumStage] at *; omega)
          have hk₂ : as₂ r₀ pid₀ = a2aBarThresh G + 4 := by
            have h := a2aCursorAt_k11Set G r₀ pid₀ ⟨0, G.numRanks_pos⟩
            simp only [Nat.mul_zero, Nat.add_zero] at h
            exact a2aCursorAt_inj r₀ pid₀ (inv₂.asBound r₀ pid₀)
              (by unfold a2aEndStage a2aHostSumStage; omega) (hpc₂.trans h.symm)
          have hrem : a2aStageRem G (pid₀.val == 0) (as₂ r₀ pid₀) + 1 =
              a2aStageRem G (pid₀.val == 0) (as₁ r₀ pid₀) := by
            have hz' : (pid₀.val == 0) = true := beq_iff_eq.mpr hz
            rw [hk₁, hk₂, hz',
                a2aStageRem_zero_mid G (by omega) (by unfold a2aHostSumStage; omega),
                a2aStageRem_zero_mid G (by omega) (by unfold a2aHostSumStage; omega)]
            unfold a2aHostSumStage; omega
          have hbon : a2aBarThresh G ≤ as₂ r₀ pid₀ ↔ a2aBarThresh G ≤ as₁ r₀ pid₀ := by
            rw [hk₁, hk₂]; omega
          have had := ha2a_update_simple r₀ pid₀ ha2a_other hrem hbon
          unfold a2aExactRem; omega
        · -- k11Set q: barThresh + 4 + 2*q + 1 → barThresh + 4 + 2*q + 2 (pid₀ = 0)
          have hz : pid₀.val = 0 := by
            by_contra hne
            rcases inv₁.nonZeroNoK11 r₀ pid₀ hne with h1 | h2 | h3 <;>
              (simp only [a2aEndStage, a2aDoneStage, a2aHostSumStage] at *; have := q.isLt; omega)
          have hk₂ : as₂ r₀ pid₀ = a2aBarThresh G + 4 + 2 * q.val + 2 := by
            unfold a2aNextK11SetPC at hpc₂
            by_cases hq : q.val + 1 < G.numRanks
            · simp only [hq, ↓reduceDIte] at hpc₂
              have h := a2aCursorAt_k11Set G r₀ pid₀ ⟨q.val + 1, hq⟩
              have heq : a2aBarThresh G + 4 + 2 * (q.val + 1) = a2aBarThresh G + 4 + 2 * q.val + 2 := by omega
              rw [heq] at h
              exact a2aCursorAt_inj r₀ pid₀ (inv₂.asBound r₀ pid₀)
                (by unfold a2aEndStage a2aHostSumStage; omega) (hpc₂.trans h.symm)
            · simp only [hq, ↓reduceDIte] at hpc₂
              have hql : q.val + 1 = G.numRanks := by have := q.isLt; omega
              have h := a2aCursorAt_k11Clr G r₀ pid₀ ⟨0, G.numRanks_pos⟩
              have heq : a2aBarThresh G + 4 + 2 * G.numRanks + 2 * 0 = a2aBarThresh G + 4 + 2 * q.val + 2 := by omega
              rw [heq] at h
              exact a2aCursorAt_inj r₀ pid₀ (inv₂.asBound r₀ pid₀)
                (by unfold a2aEndStage a2aHostSumStage; omega) (hpc₂.trans h.symm)
          have hrem : a2aStageRem G (pid₀.val == 0) (as₂ r₀ pid₀) + 1 =
              a2aStageRem G (pid₀.val == 0) (as₁ r₀ pid₀) := by
            have hz' : (pid₀.val == 0) = true := beq_iff_eq.mpr hz
            have hq := q.isLt
            rw [hk₁, hk₂, hz',
                a2aStageRem_zero_mid G (by omega) (by unfold a2aHostSumStage; omega),
                a2aStageRem_zero_mid G (by omega) (by unfold a2aHostSumStage; omega)]
            unfold a2aHostSumStage; omega
          have hbon : a2aBarThresh G ≤ as₂ r₀ pid₀ ↔ a2aBarThresh G ≤ as₁ r₀ pid₀ := by
            rw [hk₁, hk₂]; omega
          have had := ha2a_update_simple r₀ pid₀ ha2a_other hrem hbon
          unfold a2aExactRem; omega
        · -- k11Clear q: barThresh + 4 + 2*R + 2*q + 1 → barThresh + 4 + 2*R + 2*q + 2 (pid₀ = 0)
          have hz : pid₀.val = 0 := by
            by_contra hne
            rcases inv₁.nonZeroNoK11 r₀ pid₀ hne with h1 | h2 | h3 <;>
              (simp only [a2aEndStage, a2aDoneStage, a2aHostSumStage] at *; have := q.isLt; omega)
          have hk₂ : as₂ r₀ pid₀ = a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q.val + 2 := by
            unfold a2aNextK11ClrPC at hpc₂
            by_cases hq : q.val + 1 < G.numRanks
            · simp only [hq, ↓reduceDIte] at hpc₂
              have h := a2aCursorAt_k11Clr G r₀ pid₀ ⟨q.val + 1, hq⟩
              have heq : a2aBarThresh G + 4 + 2 * G.numRanks + 2 * (q.val + 1) =
                  a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q.val + 2 := by omega
              rw [heq] at h
              exact a2aCursorAt_inj r₀ pid₀ (inv₂.asBound r₀ pid₀)
                (by unfold a2aEndStage a2aHostSumStage; omega) (hpc₂.trans h.symm)
            · simp only [hq, ↓reduceDIte] at hpc₂
              have hql : q.val + 1 = G.numRanks := by have := q.isLt; omega
              have h := a2aCursorAt_hostSum G r₀ pid₀
              have heq : a2aHostSumStage G = a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q.val + 2 := by
                unfold a2aHostSumStage; omega
              rw [heq] at h
              exact a2aCursorAt_inj r₀ pid₀ (inv₂.asBound r₀ pid₀)
                (by unfold a2aEndStage a2aHostSumStage; omega) (hpc₂.trans h.symm)
          have hrem : a2aStageRem G (pid₀.val == 0) (as₂ r₀ pid₀) + 1 =
              a2aStageRem G (pid₀.val == 0) (as₁ r₀ pid₀) := by
            have hz' : (pid₀.val == 0) = true := beq_iff_eq.mpr hz
            have hq := q.isLt
            rw [hk₁, hk₂, hz',
                a2aStageRem_zero_mid G (by omega) (by unfold a2aHostSumStage; omega),
                a2aStageRem_zero_mid G (by omega) (by unfold a2aHostSumStage; omega)]
            unfold a2aHostSumStage; omega
          have hbon : a2aBarThresh G ≤ as₂ r₀ pid₀ ↔ a2aBarThresh G ≤ as₁ r₀ pid₀ := by
            rw [hk₁, hk₂]; omega
          have had := ha2a_update_simple r₀ pid₀ ha2a_other hrem hbon
          unfold a2aExactRem; omega

private theorem a2aExactRem_init (G : D4Geom) :
    a2aExactRem G (fun _ _ _ => 0) (fun _ _ => 0) =
      G.numRanks * (G.nChunks * (3 * G.numProdPerChunk + 2) +
        G.numA2ACtas * (2 * G.nChunks + 3) + 4 * G.numRanks + 4) := by
  unfold a2aExactRem
  have hprod :
      (∑ r : Fin G.numRanks, ∑ ch : Fin G.nChunks, a2aProdGroupRem G (fun _ _ _ => 0) r ch) =
      G.numRanks * (G.nChunks * (3 * G.numProdPerChunk + 2)) := by
    have h1 (r : Fin G.numRanks) (ch : Fin G.nChunks) :
        a2aProdGroupRem G (fun _ _ _ => 0) r ch = 3 * G.numProdPerChunk + 2 := by
      unfold a2aProdGroupRem prodStepRem
      simp [G.numProd_pos]; ring
    simp only [h1, Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul]
  have hstage :
      (∑ r : Fin G.numRanks, ∑ pid : Fin G.numA2ACtas, a2aStageRem G (pid.val == 0) 0) =
      G.numRanks * (G.numA2ACtas * (2 * G.nChunks + 3) + 4 * G.numRanks + 2) := by
    let p0 : Fin G.numA2ACtas := ⟨0, G.numA2ACtas_pos⟩
    have hrank :
        (∑ pid : Fin G.numA2ACtas, a2aStageRem G (pid.val == 0) 0) =
        G.numA2ACtas * (2 * G.nChunks + 3) + 4 * G.numRanks + 2 := by
      have hsplit (pid : Fin G.numA2ACtas) :
          a2aStageRem G (pid.val == 0) 0 =
            (2 * G.nChunks + 3) + (if pid = p0 then 4 * G.numRanks + 2 else 0) := by
        rw [a2aStageRem_lt_bar G _ (by unfold a2aBarThresh; omega)]
        unfold a2aBarThresh
        by_cases hz : pid = p0
        · subst hz; simp [p0]; omega
        · have hne : pid.val ≠ 0 := fun h => hz (Fin.ext h)
          simp [hz, hne]
      simp_rw [hsplit]
      rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
          smul_eq_mul, Finset.sum_ite_eq' (Finset.univ : Finset (Fin G.numA2ACtas)) p0]
      simp [Nat.add_assoc]
    simp only [hrank, Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul]
  have hbon :
      (∑ r : Fin G.numRanks, a2aBarBonus G (fun _ _ => 0) r) = G.numRanks * 2 := by
    have h1 (r : Fin G.numRanks) : a2aBarBonus G (fun _ _ => 0) r = 2 := by
      unfold a2aBarBonus a2aBarThresh
      have hpos : ¬ (2 * G.nChunks + 2 ≤ 0) := by omega
      simp [hpos, G.numA2ACtas_pos]
    simp only [h1, Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul]
  rw [hprod, hstage, hbon]
  ring

private theorem a2aExactRem_run {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ}
    {s₀ : DistState} (hclr : ClearedA2AFlags G s₀) {cs : Schedule} {f : Config (A2APC G)}
    (run : Run (a2aLaunch G persist reach w vals)
      ((a2aLaunch G persist reach w vals).initial s₀) cs f) :
    ∃ ps as, A2AInvAt G persist vals s₀ f ps as ∧
      cs.length + a2aExactRem G ps as =
        G.numRanks * (G.nChunks * (3 * G.numProdPerChunk + 2) +
          G.numA2ACtas * (2 * G.nChunks + 3) + 4 * G.numRanks + 4) := by
  have go : ∀ {c₁ c₂ sc},
      ∀ {ps₁ as₁}, A2AInvAt G persist vals s₀ c₁ ps₁ as₁ →
      Run (a2aLaunch G persist reach w vals) c₁ sc c₂ →
      ∃ ps₂ as₂, A2AInvAt G persist vals s₀ c₂ ps₂ as₂ ∧
        sc.length + a2aExactRem G ps₂ as₂ = a2aExactRem G ps₁ as₁ := by
    intro c₁ c₂ sc
    induction sc generalizing c₁ with
    | nil =>
      intro ps₁ as₁ inv₁ r
      cases r
      exact ⟨ps₁, as₁, inv₁, by simp⟩
    | cons ch rest ih =>
      intro ps₁ as₁ inv₁ r
      cases r with
      | cons stp rrest =>
        obtain ⟨psMid, asMid, invMid⟩ := a2aInv_step ⟨ps₁, as₁, inv₁⟩ stp
        have hstep := a2aExactRem_step inv₁ invMid stp
        obtain ⟨ps₂, as₂, inv₂, hrest⟩ := ih invMid rrest
        exact ⟨ps₂, as₂, inv₂, by simp only [List.length_cons]; omega⟩
  obtain ⟨ps₀, as₀, inv₀⟩ := a2aInv_init G persist reach w vals s₀ hclr
  have hinit_eq : a2aExactRem G ps₀ as₀ = a2aExactRem G (fun _ _ _ => 0) (fun _ _ => 0) := by
    have hps : ∀ r ch p, prodStepRem (ps₀ r ch p) = prodStepRem 0 ∧
        (2 ≤ ps₀ r ch p ↔ 2 ≤ (0 : Nat)) := fun r ch p => by
      apply a2aProdCursorAt_rem_eq
      have h1 := inv₀.prodPC r ch p
      have h2 : ((a2aLaunch G persist reach w vals).initial s₀).pc (prodAgent G r ch p) =
          a2aProdCursorAt G persist r ch p 0 := by
        show (Launch.initial (a2aLaunch G persist reach w vals) s₀).pc (A2AWho.prod r ch p).agent = _
        simp [Launch.initial, a2aLaunch, a2aWho?_agent, a2aProdCursorAt]
      exact h1.symm.trans h2
    have has : ∀ r pid, as₀ r pid = 0 := fun r pid => by
      refine a2aCursorAt_inj r pid (inv₀.asBound r pid) (by omega) ?_
      have h1 := inv₀.a2aPC r pid
      have h2 : ((a2aLaunch G persist reach w vals).initial s₀).pc (a2aAgent G r pid) =
          a2aCursorAt G r pid 0 := by
        show (Launch.initial (a2aLaunch G persist reach w vals) s₀).pc (A2AWho.a2a r pid).agent = _
        simp [Launch.initial, a2aLaunch, a2aWho?_agent, a2aCursorAt]
      exact h1.symm.trans h2
    unfold a2aExactRem
    have hp : (∑ r : Fin G.numRanks, ∑ ch : Fin G.nChunks, a2aProdGroupRem G ps₀ r ch) =
        ∑ r : Fin G.numRanks, ∑ ch : Fin G.nChunks, a2aProdGroupRem G (fun _ _ _ => 0) r ch := by
      refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun ch _ => ?_
      unfold a2aProdGroupRem
      rw [Finset.sum_congr rfl fun p _ => (hps r ch p).1,
          card_filter_congr (fun p => 2 ≤ (0 : Nat)) (fun p => 2 ≤ ps₀ r ch p) (fun p => (hps r ch p).2)]
    have hs : (∑ r : Fin G.numRanks, ∑ pid : Fin G.numA2ACtas, a2aStageRem G (pid.val == 0) (as₀ r pid)) =
        ∑ r : Fin G.numRanks, ∑ pid : Fin G.numA2ACtas, a2aStageRem G (pid.val == 0) 0 :=
      Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun pid _ => by rw [has r pid]
    have hb : (∑ r : Fin G.numRanks, a2aBarBonus G as₀ r) =
        ∑ r : Fin G.numRanks, a2aBarBonus G (fun _ _ => 0) r := by
      refine Finset.sum_congr rfl fun r _ => by unfold a2aBarBonus; simp_rw [has]
    rw [hp, hs, hb]
  obtain ⟨ps, as, inv, hsum⟩ := go inv₀ run
  exact ⟨ps, as, inv, by rw [hsum, hinit_eq, a2aExactRem_init]⟩

/-- Exact scheduler-choice upper bound for every run of the signed parametric D4 all-to-all
launch `a2aLaunch` under the signed cleared-flag start condition `ClearedA2AFlags G s₀`. Across
all `G.numRanks` ranks, the `G.numProdPerChunk` producers per `(r, ch)` take
`3 * G.numProdPerChunk + 2` total choices (unique last arriver takes 5, others take 3), each of
the `G.numA2ACtas` A2A CTAs takes `2 * G.nChunks + 3` base choices, CTA `0` takes `4 * G.numRanks + 2`
additional choices (`a2aBarWait` + `numRanks` K11 set/clear pairs), and the unique last arriver
on the rank-local grid barrier takes `2` additional choices (`a2aBarSetFlag`, `a2aBarSetEm`).
Holds for every `G : D4Geom`, both `persist` modes, every `reach`, every `CellWrites`, and any
input tensor `vals`, with zero trust assumptions (`none`). -/
theorem a2aGeom_step_bound (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (hclr : ClearedA2AFlags G s₀) {cs : Schedule} {f : Config (A2APC G)}
    (run : Run (a2aLaunch G persist reach w vals)
      ((a2aLaunch G persist reach w vals).initial s₀) cs f) :
    cs.length ≤
      G.numRanks * (G.nChunks * (3 * G.numProdPerChunk + 2) +
        G.numA2ACtas * (2 * G.nChunks + 3) + 4 * G.numRanks + 4) := by
  obtain ⟨_, _, _, hsum⟩ := a2aExactRem_run hclr run
  omega

/-- Exactness / sharpness companion (gate-checked, unsigned): every completed run (`Complete f`)
of `a2aLaunch` from `ClearedA2AFlags G s₀` takes **exact** length equal to `a2aGeom_step_bound`. -/
theorem a2aGeom_complete_steps (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (hclr : ClearedA2AFlags G s₀) {cs : Schedule} {f : Config (A2APC G)}
    (run : Run (a2aLaunch G persist reach w vals)
      ((a2aLaunch G persist reach w vals).initial s₀) cs f)
    (hcomp : Complete f) :
    cs.length =
      G.numRanks * (G.nChunks * (3 * G.numProdPerChunk + 2) +
        G.numA2ACtas * (2 * G.nChunks + 3) + 4 * G.numRanks + 4) := by
  obtain ⟨ps, as, inv, hsum⟩ := a2aExactRem_run hclr run
  have hrem0 : a2aExactRem G ps as = 0 := by
    unfold a2aExactRem
    have hp0 : ∀ r ch, a2aProdGroupRem G ps r ch = 0 := fun r ch => by
      unfold a2aProdGroupRem
      have hall (p : Fin G.numProdPerChunk) :
          prodStepRem (ps r ch p) = 0 ∧ 2 ≤ ps r ch p := by
        have hnone := (inv.prodPC r ch p).symm.trans (hcomp.1 (prodAgent G r ch p))
        have he := a2aProdCursorAt_rem_eq (hnone.trans (show (none : Option (Cursor (A2APC G))) =
          a2aProdCursorAt G persist r ch p 6 by rfl))
        simp [prodStepRem] at he
        exact he
      have hs : (∑ p : Fin G.numProdPerChunk, prodStepRem (ps r ch p)) = 0 :=
        Finset.sum_eq_zero fun p _ => (hall p).1
      have hc : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p).card =
          G.numProdPerChunk := by
        have hfilt : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p) = Finset.univ := by
          ext p; simp [(hall p).2]
        rw [hfilt]; simp
      simp [hs, hc]
    have has_end : ∀ r pid, as r pid = a2aEndStage G := fun r pid =>
      a2aCursorAt_inj r pid (inv.asBound r pid) le_rfl
        ((inv.a2aPC r pid).symm.trans ((hcomp.1 (a2aAgent G r pid)).trans (a2aCursorAt_none G r pid).symm))
    have hs0 : ∀ r pid, a2aStageRem G (pid.val == 0) (as r pid) = 0 := fun r pid => by
      rw [has_end r pid, a2aStageRem_end]
    have hb0 : ∀ r, a2aBarBonus G as r = 0 := fun r => by
      unfold a2aBarBonus
      have hle_all : ∀ pid : Fin G.numA2ACtas, a2aBarThresh G ≤ as r pid := fun pid => by
        rw [has_end r pid]; unfold a2aEndStage a2aHostSumStage; omega
      have hfilt : (Finset.univ.filter fun pid : Fin G.numA2ACtas =>
          a2aBarThresh G ≤ as r pid) = Finset.univ := by
        ext pid; simp [hle_all pid]
      rw [hfilt]; simp
    simp [hp0, hs0, hb0]
  omega

/-- Symbolic attainment and sharpness companion (gate-checked, unsigned): for every admissible
`G : D4Geom`, both `persist` modes, every `reach`, every `CellWrites`, any `vals`, and every
cleared initial state `s₀` (`ClearedA2AFlags G s₀`), a completed run attains the exact
`a2aGeom_step_bound` formula and `bound - 1` is formally refuted (from signed row 308
`a2aGeom_can_complete` on the empty prefix together with `a2aGeom_complete_steps`). -/
theorem a2aGeom_step_bound_sharp (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (hclr : ClearedA2AFlags G s₀) :
    (∃ cs f, Run (a2aLaunch G persist reach w vals)
      ((a2aLaunch G persist reach w vals).initial s₀) cs f ∧
      Complete f ∧
      cs.length =
        G.numRanks * (G.nChunks * (3 * G.numProdPerChunk + 2) +
          G.numA2ACtas * (2 * G.nChunks + 3) + 4 * G.numRanks + 4)) ∧
    (¬ ∀ cs f, Run (a2aLaunch G persist reach w vals)
      ((a2aLaunch G persist reach w vals).initial s₀) cs f →
      cs.length ≤
        G.numRanks * (G.nChunks * (3 * G.numProdPerChunk + 2) +
          G.numA2ACtas * (2 * G.nChunks + 3) + 4 * G.numRanks + 4) - 1) := by
  obtain ⟨cs, f, hrun, hcomp⟩ := a2aGeom_can_complete G persist reach w vals s₀ hclr [] _ (.nil _)
  have hexact := a2aGeom_complete_steps G persist reach w vals s₀ hclr hrun hcomp
  have hpos : 0 < G.numRanks * (G.nChunks * (3 * G.numProdPerChunk + 2) +
      G.numA2ACtas * (2 * G.nChunks + 3) + 4 * G.numRanks + 4) :=
    Nat.mul_pos (by have := G.hRanks; omega) (by omega)
  refine ⟨⟨cs, f, hrun, hcomp, hexact⟩, fun hle => ?_⟩
  have := hle cs f hrun
  omega

/-- Two-rank specialization of `a2aGeom_step_bound` matching the CTA count of the signed
two-rank compiled A2A launch (rows 275–277; `numRanks = 2`, `nChunks = 1`, `numProdPerChunk = 2`,
`numA2ACtas = 1`): every run from `ClearedA2AFlags G s₀` has at most `50` scheduler choices
(attained by every completed run via `a2aGeom_complete_steps`), which is at most the gate-checked,
unsigned `#1802` bound (`104`, `A2AConsumerMeasure.run_length_le`) on the signed two-rank
compiled launch (rows 275–277). -/
theorem a2aGeom_step_bound_twoRanks (G : D4Geom)
    (hR : G.numRanks = 2) (hC : G.nChunks = 1) (hP : G.numProdPerChunk = 2) (hAC : G.numA2ACtas = 1)
    (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (hclr : ClearedA2AFlags G s₀) {cs : Schedule} {f : Config (A2APC G)}
    (run : Run (a2aLaunch G persist reach w vals)
      ((a2aLaunch G persist reach w vals).initial s₀) cs f) :
    cs.length ≤ 50 ∧ 50 ≤ 104 := by
  have h := a2aGeom_step_bound G persist reach w vals s₀ hclr run
  rw [hR, hC, hP, hAC] at h
  exact ⟨h, by omega⟩

end

#axiomsClean a2aGeom_step_bound
#axiomsClean a2aGeom_complete_steps
#axiomsClean a2aGeom_step_bound_sharp
#axiomsClean a2aGeom_step_bound_twoRanks

/--
info: Trust assumptions used by a2aGeom_step_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions a2aGeom_step_bound

/--
info: Trust assumptions used by a2aGeom_complete_steps:
  none
-/
#guard_msgs in
#print_trust_assumptions a2aGeom_complete_steps

/--
info: Trust assumptions used by a2aGeom_step_bound_sharp:
  none
-/
#guard_msgs in
#print_trust_assumptions a2aGeom_step_bound_sharp

/--
info: Trust assumptions used by a2aGeom_step_bound_twoRanks:
  none
-/
#guard_msgs in
#print_trust_assumptions a2aGeom_step_bound_twoRanks

end OtherGeomA2A

end VeriTile.Bench.MoeReduceRS

#stmtSurfaceSubset VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringGeom_step_bound ⊆
  [VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.nChunks,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.nPerChunk,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.numProdPerChunk,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.numRanks,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.numRingCtas,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.tokensPerRank,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.topk,
   VeriTile.Bench.MoeReduceRS.OtherGeomRing.ClearedRingFlags,
   VeriTile.Bench.MoeReduceRS.OtherGeomRing.RingPC,
   VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringLaunch,
   VeriTile.Dist.CellWrites,
   VeriTile.Dist.Choice,
   VeriTile.Dist.Config,
   VeriTile.Dist.DistState,
   VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Run,
   VeriTile.Dist.Schedule,
   VeriTile.Dist.ShmemReach]

#stmtSurfaceSubset VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_step_bound ⊆
  [VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.nChunks,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.nPerChunk,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.numA2ACtas,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.numProdPerChunk,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.numRanks,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.tokensPerRank,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.topk,
   VeriTile.Bench.MoeReduceRS.OtherGeomA2A.A2APC,
   VeriTile.Bench.MoeReduceRS.OtherGeomA2A.ClearedA2AFlags,
   VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aLaunch,
   VeriTile.Dist.CellWrites,
   VeriTile.Dist.Choice,
   VeriTile.Dist.Config,
   VeriTile.Dist.DistState,
   VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Run,
   VeriTile.Dist.Schedule,
   VeriTile.Dist.ShmemReach]
